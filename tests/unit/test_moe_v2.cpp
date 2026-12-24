#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace loom;

namespace {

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

uint16_t f32_to_fp16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + round_bit));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    h += round_bit;
    return static_cast<uint16_t>(sign | h);
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fmix32_sign(uint32_t k, uint32_t seed) {
    uint32_t x = seed ^ (k * 0x9E3779B1u);
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x = x ^ (x >> 16);
    return (x & 1u) ? -1.0f : 1.0f;
}

void fwht128_cpu(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) x[i] *= s;
}

void apply_rwht_cpu(std::vector<float>& v, uint32_t seed) {
    const size_t k = v.size();
    for (size_t i = 0; i < k; ++i) v[i] *= fmix32_sign(static_cast<uint32_t>(i), seed);
    for (size_t b = 0; b < k; b += 128) fwht128_cpu(v.data() + b);
}

void pack_i4_row(const std::vector<int32_t>& q, uint32_t* out_words) {
    const size_t k = q.size();
    for (size_t i = 0; i < k; i += 8) {
        uint32_t w = 0;
        w |= static_cast<uint32_t>(q[i + 0] + 8);
        w |= static_cast<uint32_t>(q[i + 4] + 8) << 4;
        w |= static_cast<uint32_t>(q[i + 1] + 8) << 8;
        w |= static_cast<uint32_t>(q[i + 5] + 8) << 12;
        w |= static_cast<uint32_t>(q[i + 2] + 8) << 16;
        w |= static_cast<uint32_t>(q[i + 6] + 8) << 20;
        w |= static_cast<uint32_t>(q[i + 3] + 8) << 24;
        w |= static_cast<uint32_t>(q[i + 7] + 8) << 28;
        out_words[i / 8] = w;
    }
}

void make_quant_experts(std::mt19937& rng, int E, int N, int K, int wg, int rot_block, uint32_t seed,
                        std::vector<float>& w_deq_out, std::vector<uint32_t>& w_pack_out,
                        std::vector<uint16_t>& ws_out) {
    std::normal_distribution<float> dist(0.0f, 0.2f);
    const int ng = K / wg;
    w_deq_out.resize(static_cast<size_t>(E) * N * K);
    w_pack_out.resize(static_cast<size_t>(E) * N * (K / 8));
    ws_out.resize(static_cast<size_t>(E) * N * ng);
    std::vector<float> row(K);
    std::vector<int32_t> qrow(K);
    for (int e = 0; e < E; ++e) {
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) row[k] = dist(rng);
            if (rot_block == 128) apply_rwht_cpu(row, seed);
            for (int g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < wg; ++i) amax = std::max(amax, std::fabs(row[g * wg + i]));
                const uint16_t sc_h = f32_to_fp16_rn(std::max(amax / 7.0f, 1e-6f));
                const float sc = fp16_to_f32(sc_h);
                ws_out[(static_cast<size_t>(e) * N + n) * ng + g] = sc_h;
                for (int i = 0; i < wg; ++i) {
                    const int k = g * wg + i;
                    const int32_t q = std::clamp(static_cast<int32_t>(std::nearbyint(row[k] / sc)), -8, 7);
                    qrow[k] = q;
                    w_deq_out[(static_cast<size_t>(e) * N + n) * K + k] = static_cast<float>(q) * sc;
                }
            }
            pack_i4_row(qrow, w_pack_out.data() + (static_cast<size_t>(e) * N + n) * (K / 8));
        }
    }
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

} // namespace

#define LOOM_CHECK(expr) CHECK(expr)
int main() {
    int dev_count = 0;
    int dev = 0;
    LOOM_CHECK(hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0);
    for (int i = 0; i < dev_count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess && std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            break;
        }
    }
    LOOM_CHECK(hipSetDevice(dev) == hipSuccess);
    hipStream_t stream = nullptr;
    LOOM_CHECK(hipStreamCreate(&stream) == hipSuccess);
    OpsetRegistry opset;
    LOOM_CHECK(register_core_opset_v1(opset).is_ok());
    LOOM_CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    LOOM_CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. split_axis (2-way BF16 + 3-way FP32)
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t x_id = 0;
        LOOM_CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {3, 4, 256}), x_id).is_ok());
        AttrMap a;
        a.set("axis", static_cast<int64_t>(2));
        a.set("sizes", std::vector<int64_t>{128, 128});
        std::vector<uint32_t> outs;
        LOOM_CHECK(gb.add_node("core", "split_axis", {x_id}, 2, a, {}, outs).is_ok());
        LOOM_CHECK(gb.mark_output(outs[0], "q").is_ok());
        LOOM_CHECK(gb.mark_output(outs[1], "g").is_ok());
        Graph g;
        LOOM_CHECK(gb.finalize(g).is_ok());
        Executable exec;
        LOOM_CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        std::vector<uint16_t> hx(3 * 4 * 256), hq(3 * 4 * 128), hg(3 * 4 * 128);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn(nd(rng));
        auto* dx = upload(hx);
        auto* dq = upload(hq);
        auto* dg = upload(hg);
        Bindings b(exec);
        LOOM_CHECK(b.set_input(0, dx).is_ok());
        LOOM_CHECK(b.set_output(0, dq).is_ok());
        LOOM_CHECK(b.set_output(1, dg).is_ok());
        auto st_run = exec.run(b, nullptr);
        if (!st_run.is_ok()) std::fprintf(stderr, "split2 err: %s\n", st_run.message.c_str());
        LOOM_CHECK(st_run.is_ok());
        LOOM_CHECK(hipMemcpy(hq.data(), dq, hq.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        LOOM_CHECK(hipMemcpy(hg.data(), dg, hg.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        for (int o = 0; o < 12; ++o) {
            for (int d = 0; d < 128; ++d) {
                LOOM_CHECK(hq[o * 128 + d] == hx[o * 256 + d]);
                LOOM_CHECK(hg[o * 128 + d] == hx[o * 256 + 128 + d]);
            }
        }
        (void)hipFree(dx); (void)hipFree(dq); (void)hipFree(dg);
        std::printf("[PASS] split_axis 2-way BF16\n");
    }
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t x_id = 0;
        LOOM_CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {2, 9, 4}), x_id).is_ok());
        AttrMap a;
        a.set("axis", static_cast<int64_t>(1));
        a.set("sizes", std::vector<int64_t>{2, 3, 4});
        std::vector<uint32_t> outs;
        LOOM_CHECK(gb.add_node("core", "split_axis", {x_id}, 3, a, {}, outs).is_ok());
        for (int i = 0; i < 3; ++i) LOOM_CHECK(gb.mark_output(outs[i], "y" + std::to_string(i)).is_ok());
        Graph g;
        LOOM_CHECK(gb.finalize(g).is_ok());
        Executable exec;
        LOOM_CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        std::vector<float> hx(72), h0(16), h1(24), h2(32);
        std::iota(hx.begin(), hx.end(), 0.0f);
        auto* dx = upload(hx); auto* d0 = upload(h0); auto* d1 = upload(h1); auto* d2 = upload(h2);
        Bindings b(exec);
        LOOM_CHECK(b.set_input(0, dx).is_ok());
        LOOM_CHECK(b.set_output(0, d0).is_ok());
        LOOM_CHECK(b.set_output(1, d1).is_ok());
        LOOM_CHECK(b.set_output(2, d2).is_ok());
        auto st_run = exec.run(b, nullptr);
        if (!st_run.is_ok()) std::fprintf(stderr, "split2 err: %s\n", st_run.message.c_str());
        LOOM_CHECK(st_run.is_ok());
        LOOM_CHECK(hipMemcpy(h0.data(), d0, h0.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        LOOM_CHECK(hipMemcpy(h1.data(), d1, h1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        LOOM_CHECK(hipMemcpy(h2.data(), d2, h2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (int o = 0; o < 2; ++o) {
            for (int c = 0; c < 4; ++c) {
                for (int i = 0; i < 2; ++i) LOOM_CHECK(h0[(o * 2 + i) * 4 + c] == hx[(o * 9 + i) * 4 + c]);
                for (int i = 0; i < 3; ++i) LOOM_CHECK(h1[(o * 3 + i) * 4 + c] == hx[(o * 9 + 2 + i) * 4 + c]);
                for (int i = 0; i < 4; ++i) LOOM_CHECK(h2[(o * 4 + i) * 4 + c] == hx[(o * 9 + 5 + i) * 4 + c]);
            }
        }
        (void)hipFree(dx); (void)hipFree(d0); (void)hipFree(d1); (void)hipFree(d2);
        std::printf("[PASS] split_axis 3-way FP32\n");
    }

    // 2. sigmoid_mul (elementwise + broadcast)
    for (bool bc : {false, true}) {
        GraphBuilder gb(opset, "core", 2);
        uint32_t a_id = 0, b_id = 0;
        LOOM_CHECK(gb.add_input("a", TensorDesc::make_dense(DType::BF16, {2, 8, 128}), a_id).is_ok());
        LOOM_CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {2, 8, bc ? 1 : 128}), b_id).is_ok());
        std::vector<uint32_t> o;
        LOOM_CHECK(gb.add_node("core", "sigmoid_mul", {a_id, b_id}, 1, AttrMap{}, {}, o).is_ok());
        LOOM_CHECK(gb.mark_output(o[0], "y").is_ok());
        Graph g; LOOM_CHECK(gb.finalize(g).is_ok());
        Executable exec; LOOM_CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        std::vector<uint16_t> ha(2 * 8 * 128), hb(2 * 8 * (bc ? 1 : 128)), hy(ha.size());
        for (auto& v : ha) v = f32_to_bf16_rn(nd(rng));
        for (auto& v : hb) v = f32_to_bf16_rn(nd(rng));
        auto* da = upload(ha); auto* db = upload(hb); auto* dy = upload(hy);
        Bindings b(exec);
        LOOM_CHECK(b.set_input(0, da).is_ok()); LOOM_CHECK(b.set_input(1, db).is_ok()); LOOM_CHECK(b.set_output(0, dy).is_ok());
        auto st_run = exec.run(b, nullptr);
        if (!st_run.is_ok()) std::fprintf(stderr, "split2 err: %s\n", st_run.message.c_str());
        LOOM_CHECK(st_run.is_ok());
        LOOM_CHECK(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        float max_e = 0.0f;
        for (size_t i = 0; i < ha.size(); ++i) {
            const float af = bf16_to_f32(ha[i]);
            const float bf = bf16_to_f32(hb[bc ? (i / 128) : i]);
            const float ref = af / (1.0f + std::exp(-bf));
            max_e = std::max(max_e, std::fabs(bf16_to_f32(hy[i]) - ref));
        }
        LOOM_CHECK(max_e < 0.03f);
        (void)hipFree(da); (void)hipFree(db); (void)hipFree(dy);
        std::printf("[PASS] sigmoid_mul bf16 bc=%d max_err=%.5f\n", bc ? 1 : 0, max_e);
    }

    // 3. moe_topk_route (sigmoid + FP32 e_score_correction_bias~255.34, and softmax nobias)
    {
        const int M = 4, E = 160, K = 16;
        GraphBuilder gb(opset, "core", 2);
        uint32_t l_id = 0, b_id = 0;
        LOOM_CHECK(gb.add_input("logits", TensorDesc::make_dense(DType::BF16, {M, E}), l_id).is_ok());
        LOOM_CHECK(gb.add_input("bias", TensorDesc::make_dense(DType::FP32, {E}), b_id).is_ok());
        AttrMap a;
        a.set("top_k", static_cast<int64_t>(K));
        a.set("score_fn", std::string("sigmoid"));
        a.set("norm_topk_prob", true);
        a.set("route_scale", 3.66);
        std::vector<uint32_t> o;
        LOOM_CHECK(gb.add_node("core", "moe_topk_route", {l_id, b_id}, 2, a, {}, o).is_ok());
        LOOM_CHECK(gb.mark_output(o[0], "ids").is_ok());
        LOOM_CHECK(gb.mark_output(o[1], "w").is_ok());
        Graph g; LOOM_CHECK(gb.finalize(g).is_ok());
        Executable exec; LOOM_CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        std::vector<uint16_t> hl(M * E);
        std::vector<float> hb(E);
        for (auto& v : hl) v = f32_to_bf16_rn(nd(rng));
        for (auto& v : hb) v = 255.34f + nd(rng) * 0.05f;
        std::vector<int32_t> hids(M * K);
        std::vector<float> hw(M * K);
        auto* dl = upload(hl); auto* db = upload(hb); auto* di = upload(hids); auto* dw = upload(hw);
        Bindings b(exec);
        LOOM_CHECK(b.set_input(0, dl).is_ok()); LOOM_CHECK(b.set_input(1, db).is_ok());
        LOOM_CHECK(b.set_output(0, di).is_ok()); LOOM_CHECK(b.set_output(1, dw).is_ok());
        auto st_run = exec.run(b, nullptr);
        if (!st_run.is_ok()) std::fprintf(stderr, "split2 err: %s\n", st_run.message.c_str());
        LOOM_CHECK(st_run.is_ok());
        LOOM_CHECK(hipMemcpy(hids.data(), di, hids.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        LOOM_CHECK(hipMemcpy(hw.data(), dw, hw.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        float max_we = 0.0f;
        for (int m = 0; m < M; ++m) {
            std::vector<float> raw(E), sel(E);
            for (int e = 0; e < E; ++e) {
                raw[e] = 1.0f / (1.0f + std::exp(-bf16_to_f32(hl[m * E + e])));
                sel[e] = raw[e] + hb[e];
            }
            float wsum = 0.0f;
            std::vector<int> ref_id(K);
            std::vector<float> ref_w(K);
            for (int k = 0; k < K; ++k) {
                int be = 0; float bv = -1e38f;
                for (int e = 0; e < E; ++e) if (sel[e] > bv) { bv = sel[e]; be = e; }
                ref_id[k] = be; ref_w[k] = raw[be]; wsum += raw[be]; sel[be] = -1e38f;
                LOOM_CHECK(hids[m * K + k] == be);
            }
            for (int k = 0; k < K; ++k) {
                max_we = std::max(max_we, std::fabs(hw[m * K + k] - ref_w[k] / (wsum + 1e-20f) * 3.66f));
            }
        }
        LOOM_CHECK(max_we < 1e-4f);
        (void)hipFree(dl); (void)hipFree(db); (void)hipFree(di); (void)hipFree(dw);
        std::printf("[PASS] moe_topk_route sigmoid+bias(255.34) E=160 K=16 max_we=%.2e\n", max_we);
    }

    // 4. moe_align_sort
    {
        const int M = 16, K = 4, E = 160;
        std::vector<int32_t> hids(M * K);
        std::uniform_int_distribution<int32_t> ed(0, E - 1);
        for (auto& v : hids) v = ed(rng);
        GraphBuilder gb(opset, "core", 2);
        uint32_t id_in = 0;
        LOOM_CHECK(gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, K}), id_in).is_ok());
        AttrMap a; a.set("num_experts", static_cast<int64_t>(E));
        std::vector<uint32_t> o;
        LOOM_CHECK(gb.add_node("core", "moe_align_sort", {id_in}, 2, a, {}, o).is_ok());
        LOOM_CHECK(gb.mark_output(o[0], "sts").is_ok());
        LOOM_CHECK(gb.mark_output(o[1], "eo").is_ok());
        Graph g; LOOM_CHECK(gb.finalize(g).is_ok());
        Executable exec; LOOM_CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        std::vector<int32_t> hsts(M * K), heo(E + 1);
        auto* di = upload(hids); auto* ds = upload(hsts); auto* de = upload(heo);
        Bindings b(exec);
        LOOM_CHECK(b.set_input(0, di).is_ok()); LOOM_CHECK(b.set_output(0, ds).is_ok()); LOOM_CHECK(b.set_output(1, de).is_ok());
        auto st_run = exec.run(b, nullptr);
        if (!st_run.is_ok()) std::fprintf(stderr, "split2 err: %s\n", st_run.message.c_str());
        LOOM_CHECK(st_run.is_ok());
        LOOM_CHECK(hipMemcpy(hsts.data(), ds, hsts.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        LOOM_CHECK(hipMemcpy(heo.data(), de, heo.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        LOOM_CHECK(heo[0] == 0 && heo[E] == M * K);
        for (int e = 0; e < E; ++e) {
            std::vector<int32_t> ref, got;
            for (int p = 0; p < M * K; ++p) if (hids[p] == e) ref.push_back(p);
            LOOM_CHECK((heo[e + 1] - heo[e]) == static_cast<int32_t>(ref.size()));
            for (size_t i = 0; i < ref.size(); ++i) got.push_back(hsts[heo[e] + static_cast<int>(i)]);
            std::sort(got.begin(), got.end());
            for (size_t i = 0; i < ref.size(); ++i) LOOM_CHECK(got[i] == ref[i]);
        }
        (void)hipFree(di); (void)hipFree(ds); (void)hipFree(de);
        std::printf("[PASS] moe_align_sort deterministic CSR\n");
    }

    // 5. Full MoE INT4 W4A8 block (direct M=1 + grouped M=4) across g32_a128, g32_a32, pc_a128
    struct MoeCfg { const char* name; int wg; int ag; int rot; };
    const MoeCfg cfgs[] = {
        {"g32_a128", 32, 128, 128},
        {"g32_a32",  32,  32,   0},
        {"pc_a128", 256, 128, 128},
    };
    const int E = 8, H = 256, I = 256, K_TOP = 3;
    for (const auto& mc : cfgs) {
        const int dwg = (mc.wg == H) ? I : mc.wg;
        std::vector<float> wg_deq, wu_deq, wd_deq;
        std::vector<uint32_t> wg_pk, wu_pk, wd_pk;
        std::vector<uint16_t> wsg, wsu, wsd;
        make_quant_experts(rng, E, I, H, mc.wg, mc.rot, 1337u, wg_deq, wg_pk, wsg);
        make_quant_experts(rng, E, I, H, mc.wg, mc.rot, 1337u, wu_deq, wu_pk, wsu);
        make_quant_experts(rng, E, H, I, dwg,   mc.rot, 1337u, wd_deq, wd_pk, wsd);
        auto* d_wg = upload(wg_pk); auto* d_wsg = upload(wsg);
        auto* d_wu = upload(wu_pk); auto* d_wsu = upload(wsu);
        auto* d_wd = upload(wd_pk); auto* d_wsd = upload(wsd);

        for (int M : {1, 4, 16}) {
            const bool grouped = (M > 1);
            std::vector<uint16_t> hx(M * H);
            for (auto& v : hx) v = f32_to_bf16_rn(nd(rng) * 0.5f);
            std::vector<int32_t> hids(M * K_TOP);
            std::vector<float> hw(M * K_TOP);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K_TOP; ++k) {
                    hids[m * K_TOP + k] = (m * 3 + k * 2) % E;
                    hw[m * K_TOP + k] = 0.2f * (k + 1);
                }
            }
            auto* d_x = upload(hx); auto* d_ids = upload(hids); auto* d_w = upload(hw);

            GraphBuilder gb(opset, "core", 2);
            uint32_t ix = 0, iids = 0, iw = 0, iwg = 0, iwsg = 0, iwu = 0, iwsu = 0, iwd = 0, iwsd = 0;
            LOOM_CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), ix).is_ok());
            LOOM_CHECK(gb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, K_TOP}), iids).is_ok());
            LOOM_CHECK(gb.add_input("w", TensorDesc::make_dense(DType::FP32, {M, K_TOP}), iw).is_ok());
            LOOM_CHECK(gb.add_input("wg", TensorDesc::make_packed_i4({E, I, H}), iwg).is_ok());
            LOOM_CHECK(gb.add_input("wsg", TensorDesc::make_dense(DType::FP16, {E, I, H / mc.wg}), iwsg).is_ok());
            LOOM_CHECK(gb.add_input("wu", TensorDesc::make_packed_i4({E, I, H}), iwu).is_ok());
            LOOM_CHECK(gb.add_input("wsu", TensorDesc::make_dense(DType::FP16, {E, I, H / mc.wg}), iwsu).is_ok());
            LOOM_CHECK(gb.add_input("wd", TensorDesc::make_packed_i4({E, H, I}), iwd).is_ok());
            LOOM_CHECK(gb.add_input("wsd", TensorDesc::make_dense(DType::FP16, {E, H, I / dwg}), iwsd).is_ok());

            AttrMap aq; aq.set("group_size", static_cast<int64_t>(mc.wg)); aq.set("act_group_size", static_cast<int64_t>(mc.ag));
            aq.set("rot_block", static_cast<int64_t>(mc.rot)); aq.set("rot_seed", static_cast<int64_t>(1337));
            std::vector<uint32_t> xq3;
            LOOM_CHECK(gb.add_node("core", "act_rwht_quant_a8", {ix}, 3, aq, {}, xq3).is_ok());
            std::vector<uint32_t> gu_in = {xq3[0], xq3[1], xq3[2], iids, iwg, iwsg, iwu, iwsu};
            std::vector<uint32_t> eo;
            if (grouped) {
                AttrMap aa; aa.set("num_experts", static_cast<int64_t>(E));
                LOOM_CHECK(gb.add_node("core", "moe_align_sort", {iids}, 2, aa, {}, eo).is_ok());
                gu_in.push_back(eo[0]); gu_in.push_back(eo[1]);
            }
            AttrMap guqa; guqa.set("group_size", static_cast<int64_t>(mc.wg)); guqa.set("act_group_size", static_cast<int64_t>(mc.ag));
            guqa.set("out_group_size", static_cast<int64_t>(dwg)); guqa.set("out_act_group_size", static_cast<int64_t>(mc.ag));
            guqa.set("out_rot_block", static_cast<int64_t>(mc.rot)); guqa.set("out_rot_seed", static_cast<int64_t>(1337));
            std::vector<uint32_t> ox3;
            LOOM_CHECK(gb.add_node("core", "moe_i4_w4a8_gu_silu_q8", gu_in, 3, guqa, {}, ox3).is_ok());
            std::vector<uint32_t> dn_in = {ox3[0], ox3[1], ox3[2], iids, iwd, iwsd};
            if (grouped) { dn_in.push_back(eo[0]); dn_in.push_back(eo[1]); }
            AttrMap da; da.set("group_size", static_cast<int64_t>(dwg)); da.set("act_group_size", static_cast<int64_t>(mc.ag));
            da.set("trans_b", true);
            std::vector<uint32_t> dn_out, y_out;
            LOOM_CHECK(gb.add_node("core", "moe_i4_w4a8_down", dn_in, 1, da, {}, dn_out).is_ok());
            LOOM_CHECK(gb.add_node("core", "moe_weighted_reduce", {dn_out[0], iw}, 1, AttrMap{}, {}, y_out).is_ok());
            LOOM_CHECK(gb.mark_output(y_out[0], "y").is_ok());

            Graph g; LOOM_CHECK(gb.finalize(g).is_ok());
            Executable exec; LOOM_CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
            std::vector<uint16_t> hy(M * H);
            auto* d_y = upload(hy);
            Bindings b(exec);
            LOOM_CHECK(b.set_input(0, d_x).is_ok()); LOOM_CHECK(b.set_input(1, d_ids).is_ok());
            LOOM_CHECK(b.set_input(2, d_w).is_ok());
            LOOM_CHECK(b.set_input(3, d_wg).is_ok()); LOOM_CHECK(b.set_input(4, d_wsg).is_ok());
            LOOM_CHECK(b.set_input(5, d_wu).is_ok()); LOOM_CHECK(b.set_input(6, d_wsu).is_ok());
            LOOM_CHECK(b.set_input(7, d_wd).is_ok()); LOOM_CHECK(b.set_input(8, d_wsd).is_ok());
            LOOM_CHECK(b.set_output(0, d_y).is_ok());
            LOOM_CHECK(exec.capture(b, stream).is_ok());
            auto st_run = exec.run(b, stream);
            if (!st_run.is_ok()) std::fprintf(stderr, "split2 err: %s\n", st_run.message.c_str());
            LOOM_CHECK(st_run.is_ok());
            LOOM_CHECK(hipMemcpyAsync(hy.data(), d_y, hy.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess);
            LOOM_CHECK(hipStreamSynchronize(stream) == hipSuccess);

            // CPU FP32 reference using exact dequantized INT4 weights
            std::vector<float> ref(M * H, 0.0f), got(M * H, 0.0f);
            for (int m = 0; m < M; ++m) {
                std::vector<float> x_rot(H);
                for (int k = 0; k < H; ++k) x_rot[k] = bf16_to_f32(hx[m * H + k]);
                if (mc.rot == 128) apply_rwht_cpu(x_rot, 1337u);
                for (int s = 0; s < K_TOP; ++s) {
                    const int e = hids[m * K_TOP + s];
                    const float ws = hw[m * K_TOP + s];
                    std::vector<float> mid(I);
                    for (int i = 0; i < I; ++i) {
                        double sg = 0.0, su = 0.0;
                        const size_t base = (static_cast<size_t>(e) * I + i) * H;
                        for (int k = 0; k < H; ++k) {
                            sg += static_cast<double>(x_rot[k]) * wg_deq[base + k];
                            su += static_cast<double>(x_rot[k]) * wu_deq[base + k];
                        }
                        const float gv = static_cast<float>(sg);
                        const float uv = static_cast<float>(su);
                        mid[i] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    if (mc.rot == 128) apply_rwht_cpu(mid, 1337u);
                    for (int h = 0; h < H; ++h) {
                        double sd = 0.0;
                        const size_t base = (static_cast<size_t>(e) * H + h) * I;
                        for (int i = 0; i < I; ++i) sd += static_cast<double>(mid[i]) * wd_deq[base + i];
                        ref[m * H + h] += ws * static_cast<float>(sd);
                    }
                }
            }
            for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(hy[i]);
            float rel_l2 = 0.0f, cos_sim = 0.0f;
            compute_err(ref, got, rel_l2, cos_sim);
            std::printf("[PASS] moe_i4 %s M=%d (%s) relL2=%.5f cos=%.6f replays=%llu\n",
                        mc.name, M, grouped ? "grouped" : "direct", rel_l2, cos_sim,
                        static_cast<unsigned long long>(exec.hip_graph_replay_count()));
            LOOM_CHECK(rel_l2 < 0.015f);
            LOOM_CHECK(cos_sim > 0.9998f);
            if (mc.wg == 32 && mc.ag == 128 && M == 1) {
                GraphBuilder fgb(opset, "core", 2);
                uint32_t fx = 0, fids = 0, fw = 0, fwg = 0, fwsg = 0, fwu = 0, fwsu = 0, fwd = 0, fwsd = 0;
                LOOM_CHECK(fgb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), fx).is_ok());
                LOOM_CHECK(fgb.add_input("ids", TensorDesc::make_dense(DType::INT32, {M, K_TOP}), fids).is_ok());
                LOOM_CHECK(fgb.add_input("w", TensorDesc::make_dense(DType::FP32, {M, K_TOP}), fw).is_ok());
                LOOM_CHECK(fgb.add_input("wg", TensorDesc::make_packed_i4({E, I, H}), fwg).is_ok());
                LOOM_CHECK(fgb.add_input("wsg", TensorDesc::make_dense(DType::FP16, {E, I, H / mc.wg}), fwsg).is_ok());
                LOOM_CHECK(fgb.add_input("wu", TensorDesc::make_packed_i4({E, I, H}), fwu).is_ok());
                LOOM_CHECK(fgb.add_input("wsu", TensorDesc::make_dense(DType::FP16, {E, I, H / mc.wg}), fwsu).is_ok());
                LOOM_CHECK(fgb.add_input("wd", TensorDesc::make_packed_i4({E, H, I}), fwd).is_ok());
                LOOM_CHECK(fgb.add_input("wsd", TensorDesc::make_dense(DType::FP16, {E, H, I / dwg}), fwsd).is_ok());
                std::vector<uint32_t> fxq;
                LOOM_CHECK(fgb.add_node("core", "act_rwht_quant_a8", {fx}, 3, aq, {}, fxq).is_ok());
                std::vector<uint32_t> fgu;
                LOOM_CHECK(fgb.add_node("core", "moe_i4_w4a8_gu_silu_q8",
                                        {fxq[0], fxq[1], fxq[2], fids, fwg, fwsg, fwu, fwsu}, 3, guqa, {}, fgu).is_ok());
                AttrMap fd;
                fd.set("group_size", static_cast<int64_t>(dwg));
                fd.set("act_group_size", static_cast<int64_t>(mc.ag));
                fd.set("trans_b", true);
                std::vector<uint32_t> fy;
                LOOM_CHECK(fgb.add_node("core", "moe_i4_w4a8_down_reduce",
                                        {fgu[0], fgu[1], fgu[2], fids, fw, fwd, fwsd}, 1, fd, {}, fy).is_ok());
                LOOM_CHECK(fgb.mark_output(fy[0], "y").is_ok());
                Graph fg;
                LOOM_CHECK(fgb.finalize(fg).is_ok());
                Executable fexec;
                LOOM_CHECK(Executable::compile(fg, opset, kernels, opts, fexec).is_ok());
                std::vector<uint16_t> hy2(M * H);
                auto* d_y2 = upload(hy2);
                Bindings fb(fexec);
                LOOM_CHECK(fb.set_input(0, d_x).is_ok()); LOOM_CHECK(fb.set_input(1, d_ids).is_ok());
                LOOM_CHECK(fb.set_input(2, d_w).is_ok());
                LOOM_CHECK(fb.set_input(3, d_wg).is_ok()); LOOM_CHECK(fb.set_input(4, d_wsg).is_ok());
                LOOM_CHECK(fb.set_input(5, d_wu).is_ok()); LOOM_CHECK(fb.set_input(6, d_wsu).is_ok());
                LOOM_CHECK(fb.set_input(7, d_wd).is_ok()); LOOM_CHECK(fb.set_input(8, d_wsd).is_ok());
                LOOM_CHECK(fb.set_output(0, d_y2).is_ok());
                LOOM_CHECK(fexec.capture(fb, stream).is_ok());
                LOOM_CHECK(fexec.run(fb, stream).is_ok());
                LOOM_CHECK(hipMemcpyAsync(hy2.data(), d_y2, hy2.size() * 2, hipMemcpyDeviceToHost, stream) == hipSuccess);
                LOOM_CHECK(hipStreamSynchronize(stream) == hipSuccess);
                std::vector<float> f_unfused(hy.size()), f_fused(hy.size());
                for (size_t i = 0; i < hy.size(); ++i) {
                    f_unfused[i] = bf16_to_f32(hy[i]);
                    f_fused[i] = bf16_to_f32(hy2[i]);
                }
                float drel = 0.0f, dcos = 0.0f;
                compute_err(f_unfused, f_fused, drel, dcos);
                std::printf("[PASS] moe_i4_down_reduce fused-vs-unfused relL2=%.5f cos=%.6f\n", drel, dcos);
                // Fused keeps FP32 expert outputs until the final write instead of rounding each
                // expert output to BF16 before the weighted sum.
                LOOM_CHECK(drel < 0.005f);
                LOOM_CHECK(dcos > 0.9999f);
                (void)hipFree(d_y2);
            }
            (void)hipFree(d_x); (void)hipFree(d_ids); (void)hipFree(d_w); (void)hipFree(d_y);
        }
        (void)hipFree(d_wg); (void)hipFree(d_wsg);
        (void)hipFree(d_wu); (void)hipFree(d_wsu);
        (void)hipFree(d_wd); (void)hipFree(d_wsd);
    }
    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}
