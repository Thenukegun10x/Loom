#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace loom;

namespace {

constexpr float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// IEEE-style FP8 E4M3FN (no Inf, 0x7F/0xFF are NaN) decode matching RDNA4 cvt_f32_fp8.
float e4m3fn_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0Fu;
    const int mant = b & 0x07u;
    if (exp == 0) {
        return sign * std::ldexp(static_cast<float>(mant), -9);
    }
    if (exp == 15 && mant == 7) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

float softcap_swiglu_ref(float g, float u, float gcap, float ucap) {
    const float gc = (gcap > 0.0f) ? (gcap * std::tanh(g / gcap)) : g;
    const float uc = (ucap > 0.0f) ? (ucap * std::tanh(u / ucap)) : u;
    const float s = 1.0f / (1.0f + std::exp(-g)); // raw gate inside sigmoid (matches Inkling2Loop)
    return gc * s * uc;
}

void compute_err(const std::vector<float>& ref, const std::vector<float>& got, float& rel_l2, float& cos_sim) {
    double dot = 0.0, nr = 0.0, ng = 0.0, diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], g = got[i];
        dot += r * g;
        nr += r * r;
        ng += g * g;
        diff += (r - g) * (r - g);
    }
    rel_l2 = nr > 0.0 ? static_cast<float>(std::sqrt(diff / nr)) : static_cast<float>(std::sqrt(diff));
    cos_sim = (nr > 0.0 && ng > 0.0) ? static_cast<float>(dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0f;
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    const size_t bytes = v.size() * sizeof(T);
    if (hipMalloc(&d, std::max<size_t>(bytes, 16)) != hipSuccess) return nullptr;
    if (bytes > 0 && hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(d);
        return nullptr;
    }
    return d;
}

// Quantize float activation [M, K] into INT8 g32 packed int32 [M, K/4] + fp32 scales [M, K/32].
void quant_act_g32(const std::vector<float>& x, int M, int K,
                   std::vector<int32_t>& xq_out, std::vector<float>& xs_out,
                   std::vector<float>& x_deq_out) {
    const int ng = K / 32;
    xq_out.assign(static_cast<size_t>(M) * (K / 4), 0);
    xs_out.assign(static_cast<size_t>(M) * ng, 0.0f);
    x_deq_out.assign(static_cast<size_t>(M) * K, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < ng; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(x[static_cast<size_t>(m) * K + g * 32 + i]));
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            xs_out[static_cast<size_t>(m) * ng + g] = sc;
            for (int i = 0; i < 32; ++i) {
                const int k = g * 32 + i;
                int32_t q = static_cast<int32_t>(std::nearbyint(x[static_cast<size_t>(m) * K + k] / sc));
                q = std::clamp(q, -127, 127);
                x_deq_out[static_cast<size_t>(m) * K + k] = static_cast<float>(q) * sc;
                const uint32_t byte = static_cast<uint32_t>(q & 0xFF);
                xq_out[static_cast<size_t>(m) * (K / 4) + (k / 4)] |= static_cast<int32_t>(byte << ((k & 3) * 8));
            }
        }
    }
}

void build_random_nvfp4(std::mt19937& rng, int E, int N, int K, bool include_edges,
                        std::vector<uint8_t>& w_pack, std::vector<uint8_t>& ws_e4m3,
                        std::vector<float>& outer_prefolded, std::vector<float>& w_fp32) {
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Use finite positive E4M3FN bytes spanning subnormals and normal exponents (avoid 0x7F NaN).
    std::uniform_int_distribution<int> sc_dist(1, 0x58);
    std::uniform_real_distribution<float> amax_dist(0.10f, 0.64f);

    w_pack.resize(static_cast<size_t>(E) * N * (K / 2));
    ws_e4m3.resize(static_cast<size_t>(E) * N * (K / 16));
    outer_prefolded.resize(static_cast<size_t>(E));
    w_fp32.resize(static_cast<size_t>(E) * N * K);

    for (int e = 0; e < E; ++e) {
        const float amax = amax_dist(rng);
        // Exact pre-folded factor expected by kernels/flydsl/nvfp4.py.
        outer_prefolded[e] = amax / (2.0f * 2688.0f);
        const float raw_outer = amax / 2688.0f;
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; k += 2) {
                int lo = nib_dist(rng);
                int hi = nib_dist(rng);
                if (include_edges && e == 0 && n < 2 && k < 16) {
                    // Explicitly cover 0x0 (+0), 0x8 (-0), 0x7 (+6), 0xF (-6), and all 16 codes.
                    lo = k & 15;
                    hi = (k + 1) & 15;
                }
                w_pack[(static_cast<size_t>(e) * N + n) * (K / 2) + (k / 2)] =
                    static_cast<uint8_t>((hi << 4) | lo);
            }
            for (int g = 0; g < K / 16; ++g) {
                uint8_t sb = static_cast<uint8_t>(sc_dist(rng));
                if (include_edges && e == 0 && n == 0 && g == 0) {
                    sb = 0x01; // smallest positive subnormal E4M3FN
                } else if (include_edges && e == 0 && n == 1 && g == 0) {
                    sb = 0x38; // 1.0 in E4M3FN
                }
                ws_e4m3[(static_cast<size_t>(e) * N + n) * (K / 16) + g] = sb;
                const float sf = e4m3fn_to_f32(sb) * raw_outer;
                for (int i = 0; i < 16; ++i) {
                    const int k = g * 16 + i;
                    const uint8_t pb = w_pack[(static_cast<size_t>(e) * N + n) * (K / 2) + (k / 2)];
                    const int code = (k & 1) ? ((pb >> 4) & 0xF) : (pb & 0xF);
                    // -0.0 * sf is -0.0, numerically equal to 0.0.
                    w_fp32[(static_cast<size_t>(e) * N + n) * K + k] = kE2M1[code] * sf;
                }
            }
        }
    }
}

void test_dtype_metadata() {
    CHECK(dtype_size_bytes(DType::FP8_E4M3) == 1);
    CHECK(dtype_size_bytes(DType::NVFP4) == 0); // sub-byte: use TensorDesc::byte_size()
    CHECK(dtype_name(DType::FP8_E4M3) == "fp8_e4m3");
    CHECK(dtype_name(DType::NVFP4) == "nvfp4");

    DType dt = DType::Invalid;
    CHECK(dtype_from_name("fp8_e4m3", dt) && dt == DType::FP8_E4M3);
    CHECK(dtype_from_name("f8_e4m3", dt) && dt == DType::FP8_E4M3);
    CHECK(dtype_from_name("nvfp4", dt) && dt == DType::NVFP4);

    const TensorDesc w = TensorDesc::make_packed_nvfp4({128, 2304, 2304});
    CHECK(w.is_valid());
    CHECK(w.dtype == DType::NVFP4);
    CHECK(w.layout == LayoutKind::PackedNVFP4K);
    size_t nbytes = 0;
    CHECK(w.byte_size(nbytes).is_ok());
    CHECK(nbytes == static_cast<size_t>(128) * 2304 * 1152);

    const TensorDesc odd_w = TensorDesc::make_packed_nvfp4({2, 4, 24});
    CHECK(!odd_w.is_valid()); // last dim must be divisible by 16

    TensorDesc bad_layout = TensorDesc::make_packed_nvfp4({2, 4, 32});
    bad_layout.layout = LayoutKind::DenseContiguous;
    CHECK(!bad_layout.is_valid());
}

void run_nvfp4_case(OpsetRegistry& opset, KernelRegistry& kernels, hipStream_t stream,
                    const char* label, int E, int H, int I, int M, int top_k,
                    double gcap, double ucap, bool test_ag_reject = false) {
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;

    std::mt19937 rng(12345 + M * 17 + H);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> w13_p, ws13, w2_p, ws2;
    std::vector<float> o13, w13_f, o2, w2_f;
    build_random_nvfp4(rng, E, 2 * I, H, true, w13_p, ws13, o13, w13_f);
    build_random_nvfp4(rng, E, H, I, true, w2_p, ws2, o2, w2_f);

    // BF16 input activations [M, H] quantized via Loom's real act_rwht_quant_a8 (rot_block=0, act_g=32).
    std::vector<uint16_t> hx_bf16(static_cast<size_t>(M) * H);
    std::vector<float> hx_f(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < hx_bf16.size(); ++i) {
        hx_bf16[i] = f32_to_bf16_rn(nd(rng));
        hx_f[i] = bf16_to_f32(hx_bf16[i]);
    }
    std::vector<int32_t> hxq_ref;
    std::vector<float> hxs_ref, hx_deq;
    quant_act_g32(hx_f, M, H, hxq_ref, hxs_ref, hx_deq);

    std::vector<int32_t> hids(static_cast<size_t>(M) * top_k);
    std::vector<float> hwts(static_cast<size_t>(M) * top_k);
    for (int m = 0; m < M; ++m) {
        float sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            hids[static_cast<size_t>(m) * top_k + s] = (m * 3 + s) % E;
            const float v = 0.25f + 0.1f * static_cast<float>(s);
            hwts[static_cast<size_t>(m) * top_k + s] = v;
            sum += v;
        }
        for (int s = 0; s < top_k; ++s) {
            hwts[static_cast<size_t>(m) * top_k + s] /= sum;
        }
    }

    auto* d_x = upload(hx_bf16);
    auto* d_ids = upload(hids);
    auto* d_wts = upload(hwts);
    auto* d_w13 = upload(w13_p);
    auto* d_ws13 = upload(ws13);
    auto* d_o13 = upload(o13);
    auto* d_w2 = upload(w2_p);
    auto* d_ws2 = upload(ws2);
    auto* d_o2 = upload(o2);

    // 1. Test core.act_rwht_quant_a8 (rot_block=0, act_g=32) -> core.moe_nvfp4_w13_silu@v2
    std::vector<uint16_t> hmid(static_cast<size_t>(M) * top_k * I, 0);
    auto* d_mid = upload(hmid);
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t ix = 0, iids = 0, iw13 = 0, iws13 = 0, io13 = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), ix).is_ok());
        CHECK(gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok());
        CHECK(gb.add_input("w13", TensorDesc::make_packed_nvfp4({E, 2 * I, H}), iw13).is_ok());
        CHECK(gb.add_input("ws13", TensorDesc::make_dense(DType::FP8_E4M3, {E, 2 * I, H / 16}), iws13).is_ok());
        CHECK(gb.add_input("o13", TensorDesc::make_dense(DType::FP32, {E}), io13).is_ok());

        AttrMap aq;
        aq.set("group_size", static_cast<int64_t>(32));
        aq.set("act_group_size", static_cast<int64_t>(32));
        aq.set("rot_block", static_cast<int64_t>(0));
        aq.set("rot_seed", static_cast<int64_t>(0));
        std::vector<uint32_t> xq3;
        CHECK(gb.add_node("core", "act_rwht_quant_a8", {ix}, 3, aq, {}, xq3).is_ok());

        AttrMap a13;
        a13.set("act_group_size", static_cast<int64_t>(32));
        a13.set("gate_softcap", gcap);
        a13.set("up_softcap", ucap);
        std::vector<uint32_t> out13;
        CHECK(gb.add_node("core", "moe_nvfp4_w13_silu", {xq3[0], xq3[1], iids, iw13, iws13, io13}, 1, a13, {}, out13).is_ok());
        CHECK(gb.mark_output(out13[0], "mid").is_ok());

        Graph g;
        CHECK(gb.finalize(g).is_ok());
        Executable exec;
        auto st_c = Executable::compile(g, opset, kernels, opts, exec);
        if (!st_c.is_ok()) std::fprintf(stderr, "w13 compile err: %s\n", st_c.message.c_str());
        CHECK(st_c.is_ok());

        Bindings b(exec);
        CHECK(b.set_input(0, d_x).is_ok());
        CHECK(b.set_input(1, d_ids).is_ok());
        CHECK(b.set_input(2, d_w13).is_ok());
        CHECK(b.set_input(3, d_ws13).is_ok());
        CHECK(b.set_input(4, d_o13).is_ok());
        CHECK(b.set_output(0, d_mid).is_ok());
        CHECK(exec.capture(b, stream).is_ok());
        CHECK(exec.run(b, stream).is_ok());
        CHECK(hipMemcpyAsync(hmid.data(), d_mid, hmid.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);

        std::vector<float> ref_mid(hmid.size(), 0.0f), got_mid(hmid.size(), 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < top_k; ++s) {
                const int e = hids[static_cast<size_t>(m) * top_k + s];
                for (int i = 0; i < I; ++i) {
                    float g_acc = 0.0f, u_acc = 0.0f;
                    const size_t gr = (static_cast<size_t>(e) * (2 * I) + (2 * i)) * H;
                    const size_t ur = (static_cast<size_t>(e) * (2 * I) + (2 * i + 1)) * H;
                    for (int k = 0; k < H; ++k) {
                        const float xv = hx_f[static_cast<size_t>(m) * H + k];
                        g_acc += w13_f[gr + k] * xv;
                        u_acc += w13_f[ur + k] * xv;
                    }
                    const size_t idx = (static_cast<size_t>(m) * top_k + s) * I + i;
                    ref_mid[idx] = softcap_swiglu_ref(g_acc, u_acc, static_cast<float>(gcap), static_cast<float>(ucap));
                    got_mid[idx] = bf16_to_f32(hmid[idx]);
                }
            }
        }
        float rel_l2 = 0.0f, cos_sim = 0.0f;
        compute_err(ref_mid, got_mid, rel_l2, cos_sim);
        std::printf("[PASS] nvfp4_w13 %s M=%d cap=(%.1f,%.1f) relL2=%.5f cos=%.6f\n",
                    label, M, gcap, ucap, rel_l2, cos_sim);
        CHECK(rel_l2 < 0.015f);
        CHECK(cos_sim > 0.9998f);
    }

    // 2. Test core.moe_nvfp4_w2_reduce@v2 against FP32 reference using the exact BF16 mid values.
    std::vector<float> mid_f(hmid.size());
    for (size_t i = 0; i < hmid.size(); ++i) mid_f[i] = bf16_to_f32(hmid[i]);
    std::vector<int32_t> mid_q;
    std::vector<float> mid_s, mid_deq;
    quant_act_g32(mid_f, M * top_k, I, mid_q, mid_s, mid_deq);
    auto* d_mq = upload(mid_q);
    auto* d_ms = upload(mid_s);
    std::vector<uint16_t> hout(static_cast<size_t>(M) * H, 0);
    auto* d_out = upload(hout);

    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t imq = 0, ims = 0, iids = 0, iwts = 0, iw2 = 0, iws2 = 0, io2 = 0;
        CHECK(gb.add_input("xq", TensorDesc::make_dense(DType::INT32, {M, top_k, I / 4}), imq).is_ok());
        CHECK(gb.add_input("xs", TensorDesc::make_dense(DType::FP32, {M, top_k, I / 32}), ims).is_ok());
        CHECK(gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok());
        CHECK(gb.add_input("wts", TensorDesc::make_dense(DType::FP32, {M, top_k}), iwts).is_ok());
        CHECK(gb.add_input("w2", TensorDesc::make_packed_nvfp4({E, H, I}), iw2).is_ok());
        CHECK(gb.add_input("ws2", TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / 16}), iws2).is_ok());
        CHECK(gb.add_input("o2", TensorDesc::make_dense(DType::FP32, {E}), io2).is_ok());

        AttrMap a2;
        a2.set("act_group_size", static_cast<int64_t>(32));
        std::vector<uint32_t> out2;
        CHECK(gb.add_node("core", "moe_nvfp4_w2_reduce", {imq, ims, iids, iwts, iw2, iws2, io2}, 1, a2, {}, out2).is_ok());
        CHECK(gb.mark_output(out2[0], "out").is_ok());

        Graph g;
        CHECK(gb.finalize(g).is_ok());
        Executable exec;
        auto st_c = Executable::compile(g, opset, kernels, opts, exec);
        if (!st_c.is_ok()) std::fprintf(stderr, "w2 compile err: %s\n", st_c.message.c_str());
        CHECK(st_c.is_ok());

        Bindings b(exec);
        CHECK(b.set_input(0, d_mq).is_ok());
        CHECK(b.set_input(1, d_ms).is_ok());
        CHECK(b.set_input(2, d_ids).is_ok());
        CHECK(b.set_input(3, d_wts).is_ok());
        CHECK(b.set_input(4, d_w2).is_ok());
        CHECK(b.set_input(5, d_ws2).is_ok());
        CHECK(b.set_input(6, d_o2).is_ok());
        CHECK(b.set_output(0, d_out).is_ok());
        CHECK(exec.capture(b, stream).is_ok());
        CHECK(exec.run(b, stream).is_ok());
        CHECK(hipMemcpyAsync(hout.data(), d_out, hout.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);

        std::vector<float> ref_out(hout.size(), 0.0f), got_out(hout.size(), 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H; ++h) {
                float acc = 0.0f;
                for (int s = 0; s < top_k; ++s) {
                    const int e = hids[static_cast<size_t>(m) * top_k + s];
                    const float rw = hwts[static_cast<size_t>(m) * top_k + s];
                    const size_t wr = (static_cast<size_t>(e) * H + h) * I;
                    const size_t xr = (static_cast<size_t>(m) * top_k + s) * I;
                    float dot = 0.0f;
                    for (int k = 0; k < I; ++k) dot += w2_f[wr + k] * mid_f[xr + k];
                    acc += dot * rw;
                }
                const size_t idx = static_cast<size_t>(m) * H + h;
                ref_out[idx] = acc;
                got_out[idx] = bf16_to_f32(hout[idx]);
            }
        }
        float rel_l2 = 0.0f, cos_sim = 0.0f;
        compute_err(ref_out, got_out, rel_l2, cos_sim);
        std::printf("[PASS] nvfp4_w2_reduce %s M=%d relL2=%.5f cos=%.6f\n", label, M, rel_l2, cos_sim);
        CHECK(rel_l2 < 0.015f);
        CHECK(cos_sim > 0.9998f);
    }

    // 3. Negative test: act_group_size=128 must be rejected cleanly by the use_act_g=32 AOT launcher.
    if (test_ag_reject) {
        std::vector<float> xs128(static_cast<size_t>(M) * (H / 128), 1.0f);
        auto* d_xq = upload(hxq_ref);
        auto* d_xs128 = upload(xs128);
        {
            GraphBuilder gb(opset, "core", 2);
            uint32_t ixq = 0, ixs = 0, iids = 0, iw13 = 0, iws13 = 0, io13 = 0;
            CHECK(gb.add_input("xq", TensorDesc::make_dense(DType::INT32, {M, H / 4}), ixq).is_ok());
            CHECK(gb.add_input("xs", TensorDesc::make_dense(DType::FP32, {M, H / 128}), ixs).is_ok());
            CHECK(gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok());
            CHECK(gb.add_input("w13", TensorDesc::make_packed_nvfp4({E, 2 * I, H}), iw13).is_ok());
            CHECK(gb.add_input("ws13", TensorDesc::make_dense(DType::FP8_E4M3, {E, 2 * I, H / 16}), iws13).is_ok());
            CHECK(gb.add_input("o13", TensorDesc::make_dense(DType::FP32, {E}), io13).is_ok());
            AttrMap a13;
            a13.set("act_group_size", static_cast<int64_t>(128));
            std::vector<uint32_t> out13;
            CHECK(gb.add_node("core", "moe_nvfp4_w13_silu", {ixq, ixs, iids, iw13, iws13, io13}, 1, a13, {}, out13).is_ok());
            CHECK(gb.mark_output(out13[0], "mid").is_ok());
            Graph g;
            CHECK(gb.finalize(g).is_ok());
            Executable exec;
            opts.enable_hip_graph = false;
            CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
            Bindings b(exec);
            CHECK(b.set_input(0, d_xq).is_ok());
            CHECK(b.set_input(1, d_xs128).is_ok());
            CHECK(b.set_input(2, d_ids).is_ok());
            CHECK(b.set_input(3, d_w13).is_ok());
            CHECK(b.set_input(4, d_ws13).is_ok());
            CHECK(b.set_input(5, d_o13).is_ok());
            CHECK(b.set_output(0, d_mid).is_ok());
            Status st = exec.run(b, stream);
            CHECK(st.code == StatusCode::Unsupported);
            std::printf("[PASS] nvfp4_w13 rejects act_group_size=128 (%s)\n", st.message.c_str());
        }
        (void)hipFree(d_xq);
        (void)hipFree(d_xs128);
    }

    (void)hipFree(d_x); (void)hipFree(d_ids); (void)hipFree(d_wts);
    (void)hipFree(d_w13); (void)hipFree(d_ws13); (void)hipFree(d_o13);
    (void)hipFree(d_w2); (void)hipFree(d_ws2); (void)hipFree(d_o2);
    (void)hipFree(d_mid); (void)hipFree(d_mq); (void)hipFree(d_ms); (void)hipFree(d_out);
}

void run_nvfp4_bf16_wmma_case(OpsetRegistry& opset, KernelRegistry& kernels, hipStream_t stream,
                              const char* label, int E, int H, int I, int M, int top_k,
                              double gcap, double ucap) {
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;

    std::mt19937 rng(777 + M * 31 + H);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> w13_p, ws13, w2_p, ws2;
    std::vector<float> o13, w13_f, o2, w2_f;
    build_random_nvfp4(rng, E, 2 * I, H, true, w13_p, ws13, o13, w13_f);
    build_random_nvfp4(rng, E, H, I, true, w2_p, ws2, o2, w2_f);

    std::vector<uint16_t> hx_bf16(static_cast<size_t>(M) * H);
    std::vector<float> hx_f(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < hx_bf16.size(); ++i) {
        hx_bf16[i] = f32_to_bf16_rn(nd(rng));
        hx_f[i] = bf16_to_f32(hx_bf16[i]);
    }
    std::vector<int32_t> hids(static_cast<size_t>(M) * top_k);
    std::vector<float> hwts(static_cast<size_t>(M) * top_k);
    std::uniform_int_distribution<int> ed(0, E - 1);
    for (int m = 0; m < M; ++m) {
        float sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            hids[static_cast<size_t>(m) * top_k + s] = ed(rng);
            const float v = 0.2f + 0.1f * static_cast<float>(s);
            hwts[static_cast<size_t>(m) * top_k + s] = v;
            sum += v;
        }
        for (int s = 0; s < top_k; ++s) hwts[static_cast<size_t>(m) * top_k + s] /= sum;
    }

    auto* d_x = upload(hx_bf16);
    auto* d_ids = upload(hids);
    auto* d_wts = upload(hwts);
    auto* d_w13 = upload(w13_p);
    auto* d_ws13 = upload(ws13);
    auto* d_o13 = upload(o13);
    auto* d_w2 = upload(w2_p);
    auto* d_ws2 = upload(ws2);
    auto* d_o2 = upload(o2);
    std::vector<uint16_t> hout(static_cast<size_t>(M) * H, 0);
    auto* d_out = upload(hout);

    GraphBuilder gb(opset, "core", 2);
    uint32_t ix = 0, iids = 0, iwts = 0, iw13 = 0, iws13 = 0, io13 = 0, iw2 = 0, iws2 = 0, io2 = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), ix).is_ok());
    CHECK(gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok());
    CHECK(gb.add_input("wts", TensorDesc::make_dense(DType::FP32, {M, top_k}), iwts).is_ok());
    CHECK(gb.add_input("w13", TensorDesc::make_packed_nvfp4({E, 2 * I, H}), iw13).is_ok());
    CHECK(gb.add_input("ws13", TensorDesc::make_dense(DType::FP8_E4M3, {E, 2 * I, H / 16}), iws13).is_ok());
    CHECK(gb.add_input("o13", TensorDesc::make_dense(DType::FP32, {E}), io13).is_ok());
    CHECK(gb.add_input("w2", TensorDesc::make_packed_nvfp4({E, H, I}), iw2).is_ok());
    CHECK(gb.add_input("ws2", TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / 16}), iws2).is_ok());
    CHECK(gb.add_input("o2", TensorDesc::make_dense(DType::FP32, {E}), io2).is_ok());
    AttrMap a;
    a.set("gate_softcap", gcap);
    a.set("up_softcap", ucap);
    std::vector<uint32_t> o;
    CHECK(gb.add_node("core", "moe_nvfp4_bf16_wmma",
                      {ix, iids, iwts, iw13, iws13, io13, iw2, iws2, io2}, 1, a, {}, o).is_ok());
    CHECK(gb.mark_output(o[0], "out").is_ok());

    Graph g;
    CHECK(gb.finalize(g).is_ok());
    Executable exec;
    auto st_c = Executable::compile(g, opset, kernels, opts, exec);
    if (!st_c.is_ok()) std::fprintf(stderr, "wmma compile err: %s\n", st_c.message.c_str());
    CHECK(st_c.is_ok());

    Bindings b(exec);
    CHECK(b.set_input(0, d_x).is_ok());
    CHECK(b.set_input(1, d_ids).is_ok());
    CHECK(b.set_input(2, d_wts).is_ok());
    CHECK(b.set_input(3, d_w13).is_ok());
    CHECK(b.set_input(4, d_ws13).is_ok());
    CHECK(b.set_input(5, d_o13).is_ok());
    CHECK(b.set_input(6, d_w2).is_ok());
    CHECK(b.set_input(7, d_ws2).is_ok());
    CHECK(b.set_input(8, d_o2).is_ok());
    CHECK(b.set_output(0, d_out).is_ok());
    CHECK(exec.capture(b, stream).is_ok());
    CHECK(exec.run(b, stream).is_ok());
    CHECK(hipMemcpyAsync(hout.data(), d_out, hout.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    // Check subset of rows for M=400 / large shape to keep CPU ref fast (<0.5 s).
    const int check_m = std::min(M, 32);
    std::vector<float> ref(static_cast<size_t>(check_m) * H, 0.0f);
    std::vector<float> got(static_cast<size_t>(check_m) * H, 0.0f);
    std::vector<float> mid_f(static_cast<size_t>(I), 0.0f);
    for (int m = 0; m < check_m; ++m) {
        for (int s = 0; s < top_k; ++s) {
            const int e = hids[static_cast<size_t>(m) * top_k + s];
            const float rw = hwts[static_cast<size_t>(m) * top_k + s];
            for (int i = 0; i < I; ++i) {
                float ga = 0.0f, ua = 0.0f;
                const size_t gr = (static_cast<size_t>(e) * (2 * I) + (2 * i)) * H;
                const size_t ur = (static_cast<size_t>(e) * (2 * I) + (2 * i + 1)) * H;
                const size_t xr = static_cast<size_t>(m) * H;
                for (int k = 0; k < H; ++k) {
                    ga += hx_f[xr + k] * w13_f[gr + k];
                    ua += hx_f[xr + k] * w13_f[ur + k];
                }
                mid_f[i] = bf16_to_f32(f32_to_bf16_rn(
                    softcap_swiglu_ref(ga, ua, static_cast<float>(gcap), static_cast<float>(ucap))));
            }
            for (int h = 0; h < H; ++h) {
                float da = 0.0f;
                const size_t dr = (static_cast<size_t>(e) * H + h) * I;
                for (int i = 0; i < I; ++i) da += mid_f[i] * w2_f[dr + i];
                ref[static_cast<size_t>(m) * H + h] += rw * da;
            }
        }
        for (int h = 0; h < H; ++h) {
            got[static_cast<size_t>(m) * H + h] = bf16_to_f32(hout[static_cast<size_t>(m) * H + h]);
        }
    }
    float rel_l2 = 0.0f, cos_sim = 0.0f;
    compute_err(ref, got, rel_l2, cos_sim);
    std::printf("[PASS] nvfp4_bf16_wmma[%s] M=%d: relL2=%.6f cos=%.7f\n", label, M, rel_l2, cos_sim);
    CHECK(rel_l2 < 0.006f && cos_sim > 0.9999f);

    (void)hipFree(d_x); (void)hipFree(d_ids); (void)hipFree(d_wts);
    (void)hipFree(d_w13); (void)hipFree(d_ws13); (void)hipFree(d_o13);
    (void)hipFree(d_w2); (void)hipFree(d_ws2); (void)hipFree(d_o2);
    (void)hipFree(d_out);
}

bool pack_scale_test(const std::vector<uint8_t>& raw, const std::vector<int64_t>& shape,
                     std::vector<uint8_t>& out) {
    if (shape.size() != 3 || shape[2] <= 0 || (shape[2] % 4) != 0) return false;
    const size_t rows = static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[1]);
    const size_t rowlen = static_cast<size_t>(shape[2]);
    if (raw.size() != rows * rowlen) return false;
    auto align_up = [](uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); };
    const uint64_t base_off = 64u;
    const uint64_t offs_off = base_off + align_up(rows, 4u);
    const uint64_t data_off = align_up(offs_off + 4u * rows, 256u);
    std::vector<uint8_t> bases(rows, 0), data;
    std::vector<uint32_t> offs(rows, 0);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row = raw.data() + r * rowlen;
        uint8_t mn = 255, mx = 0;
        for (size_t i = 0; i < rowlen; ++i) {
            mn = std::min(mn, row[i]);
            mx = std::max(mx, row[i]);
        }
        const uint32_t range = static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn);
        const uint32_t code = range <= 15u ? 0u : (range <= 63u ? 1u : 2u);
        const size_t nbytes = code == 0u ? rowlen / 2u : (code == 1u ? (rowlen * 6u + 7u) / 8u : rowlen);
        const size_t stride = static_cast<size_t>(align_up(nbytes, 4u));
        const uint64_t off = data.size();
        if (off > 0x3FFFFFFFull || (off & 3u) != 0) return false;
        offs[r] = static_cast<uint32_t>(off) | code;
        bases[r] = mn;
        data.resize(static_cast<size_t>(off + stride), 0u);
        uint8_t* dst = data.data() + off;
        if (code == 0u) {
            for (size_t i = 0; i < rowlen; ++i) {
                const uint8_t d = static_cast<uint8_t>(row[i] - mn);
                dst[i >> 1] = static_cast<uint8_t>(dst[i >> 1] | (d << ((i & 1u) * 4u)));
            }
        } else if (code == 1u) {
            uint32_t acc = 0;
            int nbits = 0;
            size_t o = 0;
            for (size_t i = 0; i < rowlen; ++i) {
                acc |= static_cast<uint32_t>(row[i] - mn) << nbits;
                nbits += 6;
                while (nbits >= 8) {
                    dst[o++] = static_cast<uint8_t>(acc & 0xFFu);
                    acc >>= 8;
                    nbits -= 8;
                }
            }
            if (nbits > 0) dst[o++] = static_cast<uint8_t>(acc & 0xFFu);
        } else {
            std::memcpy(dst, row, rowlen);
        }
    }
    const uint64_t total = align_up(data_off + data.size() + 8u, 4u);
    out.assign(static_cast<size_t>(total), 0u);
    uint32_t hdr[16] = {};
    hdr[0] = 0x31534346u;
    hdr[1] = 1u;
    hdr[2] = static_cast<uint32_t>(rows);
    hdr[3] = static_cast<uint32_t>(rowlen);
    hdr[4] = static_cast<uint32_t>(base_off / 4u);
    hdr[5] = static_cast<uint32_t>(offs_off / 4u);
    hdr[6] = static_cast<uint32_t>(data_off / 4u);
    hdr[7] = static_cast<uint32_t>(total);
    std::memcpy(out.data(), hdr, sizeof(hdr));
    std::memcpy(out.data() + base_off, bases.data(), rows);
    std::memcpy(out.data() + offs_off, offs.data(), offs.size() * sizeof(uint32_t));
    std::memcpy(out.data() + data_off, data.data(), data.size());
    return true;
}

bool run_decode_parity(OpsetRegistry& opset, KernelRegistry& kernels, hipStream_t stream,
                      bool w13, int E, int H, int I, int M, int top_k,
                      double gcap, double ucap) {
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    std::mt19937 rng(4242 + (w13 ? 1 : 2) + M * 13 + H);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> w13_p, ws13, w2_p, ws2;
    std::vector<float> o13, w13_f, o2, w2_f;
    build_random_nvfp4(rng, E, 2 * I, H, false, w13_p, ws13, o13, w13_f);
    build_random_nvfp4(rng, E, H, I, false, w2_p, ws2, o2, w2_f);
    std::vector<uint8_t> ws13_packed, ws2_packed;
    if (!pack_scale_test(ws13, {E, 2 * I, H / 16}, ws13_packed) ||
        !pack_scale_test(ws2, {E, H, I / 16}, ws2_packed)) return false;
    auto run = [&](bool packed, std::vector<uint16_t>& out) -> bool {
        if (w13) {
            std::vector<int32_t> xq(static_cast<size_t>(M) * (H / 4), 0);
            std::vector<float> xs(static_cast<size_t>(M) * (H / 32), 1.0f);
            std::vector<int32_t> ids(static_cast<size_t>(M) * top_k);
            for (int m = 0; m < M; ++m) for (int s = 0; s < top_k; ++s)
                ids[static_cast<size_t>(m) * top_k + s] = (m * 3 + s) % E;
            auto* d_xq = upload(xq);
            auto* d_xs = upload(xs);
            auto* d_ids = upload(ids);
            auto* d_w = upload(w13_p);
            auto* d_ws = upload(packed ? ws13_packed : ws13);
            auto* d_o = upload(o13);
            out.assign(static_cast<size_t>(M) * top_k * I, 0);
            auto* d_out = upload(out);
            GraphBuilder gb(opset, "core", 2);
            uint32_t ixq = 0, ixs = 0, iids = 0, iw = 0, iws = 0, io = 0;
            bool ok = gb.add_input("xq", TensorDesc::make_dense(DType::INT32, {M, H / 4}), ixq).is_ok() &&
                      gb.add_input("xs", TensorDesc::make_dense(DType::FP32, {M, H / 32}), ixs).is_ok() &&
                      gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok() &&
                      gb.add_input("w13", TensorDesc::make_packed_nvfp4({E, 2 * I, H}), iw).is_ok() &&
                      gb.add_input("ws13", packed ? TensorDesc::make_packed_fp8_scale({E, 2 * I, H / 16})
                                                   : TensorDesc::make_dense(DType::FP8_E4M3, {E, 2 * I, H / 16}), iws).is_ok() &&
                      gb.add_input("o13", TensorDesc::make_dense(DType::FP32, {E}), io).is_ok();
            AttrMap a;
            a.set("act_group_size", static_cast<int64_t>(32));
            a.set("gate_softcap", gcap);
            a.set("up_softcap", ucap);
            std::vector<uint32_t> o;
            ok = ok && gb.add_node("core", "moe_nvfp4_w13_silu", {ixq, ixs, iids, iw, iws, io}, 1, a, {}, o).is_ok();
            ok = ok && gb.mark_output(o[0], "out").is_ok();
            Graph g;
            ok = ok && gb.finalize(g).is_ok();
            Executable exec;
            ok = ok && Executable::compile(g, opset, kernels, opts, exec).is_ok();
            Bindings b(exec);
            ok = ok && b.set_input(0, d_xq).is_ok() && b.set_input(1, d_xs).is_ok() && b.set_input(2, d_ids).is_ok() &&
                 b.set_input(3, d_w).is_ok() && b.set_input(4, d_ws).is_ok() && b.set_input(5, d_o).is_ok() &&
                 b.set_output(0, d_out).is_ok() && exec.capture(b, stream).is_ok() && exec.run(b, stream).is_ok();
            if (ok) {
                ok = hipMemcpyAsync(out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                     hipStreamSynchronize(stream) == hipSuccess;
            }
            (void)hipFree(d_xq); (void)hipFree(d_xs); (void)hipFree(d_ids);
            (void)hipFree(d_w); (void)hipFree(d_ws); (void)hipFree(d_o); (void)hipFree(d_out);
            return ok;
        } else {
            std::vector<int32_t> mid_q(static_cast<size_t>(M) * top_k * (I / 4), 0);
            std::vector<float> mid_s(static_cast<size_t>(M) * top_k * (I / 32), 1.0f);
            std::vector<int32_t> ids(static_cast<size_t>(M) * top_k);
            std::vector<float> wts(static_cast<size_t>(M) * top_k, 1.0f / static_cast<float>(top_k));
            for (int m = 0; m < M; ++m) for (int s = 0; s < top_k; ++s)
                ids[static_cast<size_t>(m) * top_k + s] = (m * 3 + s) % E;
            auto* d_mq = upload(mid_q);
            auto* d_ms = upload(mid_s);
            auto* d_ids = upload(ids);
            auto* d_wts = upload(wts);
            auto* d_w = upload(w2_p);
            auto* d_ws = upload(packed ? ws2_packed : ws2);
            auto* d_o = upload(o2);
            out.assign(static_cast<size_t>(M) * H, 0);
            auto* d_out = upload(out);
            GraphBuilder gb(opset, "core", 2);
            uint32_t imq = 0, ims = 0, iids = 0, iwts = 0, iw = 0, iws = 0, io = 0;
            bool ok = gb.add_input("xq", TensorDesc::make_dense(DType::INT32, {M, top_k, I / 4}), imq).is_ok() &&
                      gb.add_input("xs", TensorDesc::make_dense(DType::FP32, {M, top_k, I / 32}), ims).is_ok() &&
                      gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok() &&
                      gb.add_input("wts", TensorDesc::make_dense(DType::FP32, {M, top_k}), iwts).is_ok() &&
                      gb.add_input("w2", TensorDesc::make_packed_nvfp4({E, H, I}), iw).is_ok() &&
                      gb.add_input("ws2", packed ? TensorDesc::make_packed_fp8_scale({E, H, I / 16})
                                                 : TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / 16}), iws).is_ok() &&
                      gb.add_input("o2", TensorDesc::make_dense(DType::FP32, {E}), io).is_ok();
            AttrMap a;
            a.set("act_group_size", static_cast<int64_t>(32));
            std::vector<uint32_t> o;
            ok = ok && gb.add_node("core", "moe_nvfp4_w2_reduce", {imq, ims, iids, iwts, iw, iws, io}, 1, a, {}, o).is_ok();
            ok = ok && gb.mark_output(o[0], "out").is_ok();
            Graph g;
            ok = ok && gb.finalize(g).is_ok();
            Executable exec;
            ok = ok && Executable::compile(g, opset, kernels, opts, exec).is_ok();
            Bindings b(exec);
            ok = ok && b.set_input(0, d_mq).is_ok() && b.set_input(1, d_ms).is_ok() && b.set_input(2, d_ids).is_ok() &&
                 b.set_input(3, d_wts).is_ok() && b.set_input(4, d_w).is_ok() && b.set_input(5, d_ws).is_ok() &&
                 b.set_input(6, d_o).is_ok() && b.set_output(0, d_out).is_ok() && exec.capture(b, stream).is_ok() &&
                 exec.run(b, stream).is_ok();
            if (ok) {
                ok = hipMemcpyAsync(out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                     hipStreamSynchronize(stream) == hipSuccess;
            }
            (void)hipFree(d_mq); (void)hipFree(d_ms); (void)hipFree(d_ids); (void)hipFree(d_wts);
            (void)hipFree(d_w); (void)hipFree(d_ws); (void)hipFree(d_o); (void)hipFree(d_out);
            return ok;
        }
    };
    std::vector<uint16_t> dense_out, packed_out;
    if (!run(false, dense_out) || !run(true, packed_out)) return false;
    const bool exact = dense_out.size() == packed_out.size() &&
                       std::memcmp(dense_out.data(), packed_out.data(), dense_out.size() * 2) == 0;
    std::printf("[%s] packed-scale %s bit-exact M=%d shape H=%d I=%d\n",
                exact ? "PASS" : "FAIL", w13 ? "w13" : "w2", M, H, I);
    return exact;
}

bool run_wmma_packed_parity(OpsetRegistry& opset, KernelRegistry& kernels, hipStream_t stream,
                            int E, int H, int I, int M, int top_k, double gcap, double ucap) {
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    std::mt19937 rng(9090 + M * 7 + H);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> w13_p, ws13, w2_p, ws2;
    std::vector<float> o13, w13_f, o2, w2_f;
    build_random_nvfp4(rng, E, 2 * I, H, false, w13_p, ws13, o13, w13_f);
    build_random_nvfp4(rng, E, H, I, false, w2_p, ws2, o2, w2_f);
    std::vector<uint8_t> ws13_packed, ws2_packed;
    if (!pack_scale_test(ws13, {E, 2 * I, H / 16}, ws13_packed) ||
        !pack_scale_test(ws2, {E, H, I / 16}, ws2_packed)) return false;
    std::vector<uint16_t> hx(static_cast<size_t>(M) * H);
    for (auto& v : hx) v = f32_to_bf16_rn(nd(rng));
    std::vector<int32_t> ids(static_cast<size_t>(M) * top_k);
    std::vector<float> wts(static_cast<size_t>(M) * top_k);
    std::uniform_int_distribution<int> ed(0, E - 1);
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < top_k; ++s) {
            ids[static_cast<size_t>(m) * top_k + s] = ed(rng);
            wts[static_cast<size_t>(m) * top_k + s] = 1.0f / static_cast<float>(top_k);
        }
    }
    auto run = [&](bool packed, std::vector<uint16_t>& out) -> bool {
        auto* d_x = upload(hx);
        auto* d_ids = upload(ids);
        auto* d_wts = upload(wts);
        auto* d_w13 = upload(w13_p);
        auto* d_ws13 = upload(packed ? ws13_packed : ws13);
        auto* d_o13 = upload(o13);
        auto* d_w2 = upload(w2_p);
        auto* d_ws2 = upload(packed ? ws2_packed : ws2);
        auto* d_o2 = upload(o2);
        out.assign(static_cast<size_t>(M) * H, 0);
        auto* d_out = upload(out);
        GraphBuilder gb(opset, "core", 2);
        uint32_t ix = 0, iids = 0, iwts = 0, iw13 = 0, iws13 = 0, io13 = 0, iw2 = 0, iws2 = 0, io2 = 0;
        bool ok = gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), ix).is_ok() &&
                  gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, top_k}), iids).is_ok() &&
                  gb.add_input("wts", TensorDesc::make_dense(DType::FP32, {M, top_k}), iwts).is_ok() &&
                  gb.add_input("w13", TensorDesc::make_packed_nvfp4({E, 2 * I, H}), iw13).is_ok() &&
                  gb.add_input("ws13", packed ? TensorDesc::make_packed_fp8_scale({E, 2 * I, H / 16})
                                               : TensorDesc::make_dense(DType::FP8_E4M3, {E, 2 * I, H / 16}), iws13).is_ok() &&
                  gb.add_input("o13", TensorDesc::make_dense(DType::FP32, {E}), io13).is_ok() &&
                  gb.add_input("w2", TensorDesc::make_packed_nvfp4({E, H, I}), iw2).is_ok() &&
                  gb.add_input("ws2", packed ? TensorDesc::make_packed_fp8_scale({E, H, I / 16})
                                             : TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / 16}), iws2).is_ok() &&
                  gb.add_input("o2", TensorDesc::make_dense(DType::FP32, {E}), io2).is_ok();
        AttrMap a;
        a.set("gate_softcap", gcap);
        a.set("up_softcap", ucap);
        std::vector<uint32_t> o;
        ok = ok && gb.add_node("core", "moe_nvfp4_bf16_wmma",
                               {ix, iids, iwts, iw13, iws13, io13, iw2, iws2, io2}, 1, a, {}, o).is_ok();
        ok = ok && gb.mark_output(o[0], "out").is_ok();
        Graph g;
        ok = ok && gb.finalize(g).is_ok();
        Executable exec;
        ok = ok && Executable::compile(g, opset, kernels, opts, exec).is_ok();
        Bindings b(exec);
        ok = ok && b.set_input(0, d_x).is_ok() && b.set_input(1, d_ids).is_ok() && b.set_input(2, d_wts).is_ok() &&
             b.set_input(3, d_w13).is_ok() && b.set_input(4, d_ws13).is_ok() && b.set_input(5, d_o13).is_ok() &&
             b.set_input(6, d_w2).is_ok() && b.set_input(7, d_ws2).is_ok() && b.set_input(8, d_o2).is_ok() &&
             b.set_output(0, d_out).is_ok() && exec.capture(b, stream).is_ok() && exec.run(b, stream).is_ok();
        if (ok) {
            ok = hipMemcpyAsync(out.data(), d_out, out.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                 hipStreamSynchronize(stream) == hipSuccess;
        }
        (void)hipFree(d_x); (void)hipFree(d_ids); (void)hipFree(d_wts);
        (void)hipFree(d_w13); (void)hipFree(d_ws13); (void)hipFree(d_o13);
        (void)hipFree(d_w2); (void)hipFree(d_ws2); (void)hipFree(d_o2); (void)hipFree(d_out);
        return ok;
    };
    std::vector<uint16_t> dense_out, packed_out;
    if (!run(false, dense_out) || !run(true, packed_out)) return false;
    const bool exact = dense_out.size() == packed_out.size() &&
                       std::memcmp(dense_out.data(), packed_out.data(), dense_out.size() * 2) == 0;
    std::printf("[%s] packed-scale wmma bit-exact M=%d shape H=%d I=%d\n",
                exact ? "PASS" : "FAIL", M, H, I);
    return exact;
}

} // namespace

int main() {
    test_dtype_metadata();

    int dev_count = 0;
    int dev = 0;
    CHECK(hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0);
    for (int i = 0; i < dev_count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            break;
        }
    }
    CHECK(hipSetDevice(dev) == hipSuccess);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    // Small tail-chunk geometry (k_chunks < lane_group=16) + negative act_group_size check.
    run_nvfp4_case(opset, kernels, stream, "tail_edges", 16, 256, 128, 1, 8, 4.0, 25.0, true);
    run_nvfp4_case(opset, kernels, stream, "tail_uncapped", 16, 256, 128, 3, 4, 0.0, 0.0, false);
    // Inkling-2-Mini exact tensor dimensions (exercises ILP=2 main loop + tail chunk).
    run_nvfp4_case(opset, kernels, stream, "inkling_shape", 12, 2304, 1152, 1, 8, 4.0, 25.0, false);

    // Grouped lossless BF16 WMMA prefill (small & large tiles + exact Inkling shape).
    run_nvfp4_bf16_wmma_case(opset, kernels, stream, "small_m73", 16, 256, 128, 73, 4, 4.0, 25.0);
    run_nvfp4_bf16_wmma_case(opset, kernels, stream, "large_m400", 16, 256, 128, 400, 4, 4.0, 25.0);
    run_nvfp4_bf16_wmma_case(opset, kernels, stream, "inkling_m64", 12, 2304, 1152, 64, 8, 4.0, 25.0);

    // Packed-scale (LayoutKind::PackedFP8RowDelta) decode + WMMA vs dense bit-exact parity.
    CHECK(run_decode_parity(opset, kernels, stream, true, 16, 256, 128, 1, 8, 4.0, 25.0));
    CHECK(run_decode_parity(opset, kernels, stream, false, 16, 256, 128, 1, 8, 4.0, 25.0));
    CHECK(run_decode_parity(opset, kernels, stream, true, 12, 2304, 1152, 1, 8, 4.0, 25.0));
    CHECK(run_decode_parity(opset, kernels, stream, false, 12, 2304, 1152, 1, 8, 4.0, 25.0));
    CHECK(run_wmma_packed_parity(opset, kernels, stream, 16, 256, 128, 73, 4, 4.0, 25.0));
    CHECK(run_wmma_packed_parity(opset, kernels, stream, 16, 256, 128, 400, 4, 4.0, 25.0));

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}
