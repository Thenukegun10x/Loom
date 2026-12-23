#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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
    _Float16 h = static_cast<_Float16>(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float fp16_to_f32(uint16_t b) {
    _Float16 h = 0;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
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

uint32_t pack_interleave8_cpu(const int q[8]) {
    uint32_t u[8];
    for (int i = 0; i < 8; ++i) u[i] = static_cast<uint32_t>(q[i] + 8);
    return u[0] | (u[4] << 4) | (u[1] << 8) | (u[5] << 12) |
           (u[2] << 16) | (u[6] << 20) | (u[3] << 24) | (u[7] << 28);
}

int32_t roundeven_clamp_i8(float v) {
    float r = std::nearbyint(std::max(-127.0f, std::min(127.0f, v)));
    return static_cast<int32_t>(r);
}

void run_case(const OpsetRegistry& opset,
              const KernelRegistry& kernels,
              int M, int N, int K,
              int w_g, int a_g, int rot_block, uint32_t rot_seed,
              bool expect_wmma) {
    const int eff_ag = (a_g == 0) ? K : a_g;
    // Deterministic pseudo-random BF16 activations and signed INT4 weights.
    std::vector<uint16_t> h_x_bf16(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        const float v = std::sin(static_cast<float>(i * 13 + 7) * 0.037f) * 1.5f +
                        ((i % 97 == 0) ? 12.0f : 0.0f);
        h_x_bf16[i] = f32_to_bf16_rn(v);
    }

    const int wg_per_row = K / w_g;
    std::vector<int> h_q(static_cast<size_t>(N) * K);
    std::vector<uint32_t> h_w_pack(static_cast<size_t>(N) * (K / 8));
    std::vector<uint16_t> h_ws_f16(static_cast<size_t>(N) * wg_per_row);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < wg_per_row; ++g) {
            const float sc = 0.01f + 0.003f * static_cast<float>((n * 7 + g * 3) % 19);
            h_ws_f16[n * wg_per_row + g] = f32_to_fp16_rn(sc);
        }
        for (int k = 0; k < K; ++k) {
            h_q[n * K + k] = static_cast<int>((n * 31 + k * 17 + 5) % 16) - 8; // [-8, 7]
        }
        for (int w8 = 0; w8 < K / 8; ++w8) {
            h_w_pack[n * (K / 8) + w8] = pack_interleave8_cpu(&h_q[n * K + w8 * 8]);
        }
    }

    // Exact CPU reference matching kernel math (BF16 x -> RWHT-128 -> A8 quant -> i4*i8 matmul).
    std::vector<float> h_xq_deq(static_cast<size_t>(M) * K);
    std::vector<float> row_tmp(K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float v = bf16_to_f32(h_x_bf16[m * K + k]);
            if (rot_block == 128) v *= fmix32_sign(static_cast<uint32_t>(k), rot_seed);
            row_tmp[k] = v;
        }
        if (rot_block == 128) {
            for (int b = 0; b < K; b += 128) fwht128_cpu(&row_tmp[b]);
        }
        for (int g0 = 0; g0 < K; g0 += eff_ag) {
            float amax = 0.0f;
            for (int i = 0; i < eff_ag; ++i) amax = std::max(amax, std::fabs(row_tmp[g0 + i]));
            const float sc = amax / 127.0f;
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < eff_ag; ++i) {
                const int32_t q = roundeven_clamp_i8(row_tmp[g0 + i] * inv);
                h_xq_deq[m * K + g0 + i] = static_cast<float>(q) * sc;
            }
        }
    }

    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const float ws = fp16_to_f32(h_ws_f16[n * wg_per_row + (k / w_g)]);
                acc += static_cast<double>(h_xq_deq[m * K + k]) * static_cast<double>(h_q[n * K + k]) * static_cast<double>(ws);
            }
            h_ref[m * N + n] = static_cast<float>(acc);
        }
    }

    void *d_x = nullptr, *d_w = nullptr, *d_ws = nullptr, *d_y = nullptr;
    const size_t x_bytes = h_x_bf16.size() * 2;
    const size_t w_bytes = h_w_pack.size() * 4;
    const size_t ws_bytes = h_ws_f16.size() * 2;
    const size_t y_bytes = static_cast<size_t>(M) * N * 2;
    CHECK(hipMalloc(&d_x, x_bytes) == hipSuccess);
    CHECK(hipMalloc(&d_w, w_bytes) == hipSuccess);
    CHECK(hipMalloc(&d_ws, ws_bytes) == hipSuccess);
    CHECK(hipMalloc(&d_y, y_bytes) == hipSuccess);
    CHECK(hipMemcpy(d_x, h_x_bf16.data(), x_bytes, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_w, h_w_pack.data(), w_bytes, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_ws, h_ws_f16.data(), ws_bytes, hipMemcpyHostToDevice) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, tw = 0, tws = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_packed_i4({N, K}), tw).is_ok());
    CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {N, wg_per_row}), tws).is_ok());
    AttrMap attrs;
    attrs.set("group_size", static_cast<int64_t>(w_g));
    attrs.set("act_group_size", static_cast<int64_t>(a_g));
    attrs.set("rot_block", static_cast<int64_t>(rot_block));
    attrs.set("rot_seed", static_cast<int64_t>(rot_seed));
    attrs.set("trans_b", true);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "linear_i4_w4a8", {tx, tw, tws}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    CHECK(st.is_ok());
    const std::string ir = exec.dump();
    if (expect_wmma) {
        CHECK(ir.find("flydsl_linear_i4_w4a8_wmma_bf16") != std::string::npos);
    } else {
        CHECK(ir.find("flydsl_linear_i4_w4a8_gemv_bf16") != std::string::npos);
    }

    Bindings b(exec);
    CHECK(b.set_input(0, d_x).is_ok());
    CHECK(b.set_input(1, d_w).is_ok());
    CHECK(b.set_input(2, d_ws).is_ok());
    CHECK(b.set_output(0, d_y).is_ok());

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(exec.capture(b, stream).is_ok());
    CHECK(exec.run(b, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<uint16_t> h_y_bf16(static_cast<size_t>(M) * N);
    CHECK(hipMemcpy(h_y_bf16.data(), d_y, y_bytes, hipMemcpyDeviceToHost) == hipSuccess);

    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
    float max_rel = 0.0f;
    for (size_t i = 0; i < h_y_bf16.size(); ++i) {
        const float got = bf16_to_f32(h_y_bf16[i]);
        const float ref = h_ref[i];
        const float d = got - ref;
        err2 += static_cast<double>(d) * d;
        dot += static_cast<double>(got) * ref;
        na += static_cast<double>(got) * got;
        nb += static_cast<double>(ref) * ref;
        if (std::fabs(ref) > 1.0f) {
            max_rel = std::max(max_rel, std::fabs(d) / std::fabs(ref));
        }
    }
    const double rel_l2 = std::sqrt(err2) / (std::sqrt(nb) + 1e-12);
    const double csim = dot / (std::sqrt(na * nb) + 1e-12);
    std::fprintf(stderr, "  [M=%3d N=%3d K=%4d wg=%4d ag=%4d rot=%3d %s] relL2=%.6f cos=%.7f max_rel=%.5f\n",
                 M, N, K, w_g, a_g, rot_block, expect_wmma ? "WMMA" : "GEMV", rel_l2, csim, max_rel);
    CHECK(rel_l2 < 0.01);
    CHECK(csim > 0.9999);

    (void)hipStreamDestroy(stream);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
    (void)hipFree(d_ws);
    (void)hipFree(d_y);
}

void check_metrics(const char* tag, const std::vector<uint16_t>& got_bf16, const std::vector<float>& ref) {
    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
    float max_rel = 0.0f;
    CHECK(got_bf16.size() == ref.size());
    for (size_t i = 0; i < got_bf16.size(); ++i) {
        const float got = bf16_to_f32(got_bf16[i]);
        const float r = ref[i];
        const float d = got - r;
        err2 += static_cast<double>(d) * d;
        dot += static_cast<double>(got) * r;
        na += static_cast<double>(got) * got;
        nb += static_cast<double>(r) * r;
        if (std::fabs(r) > 1.0f) {
            max_rel = std::max(max_rel, std::fabs(d) / std::fabs(r));
        }
    }
    const double rel_l2 = std::sqrt(err2) / (std::sqrt(nb) + 1e-12);
    const double csim = dot / (std::sqrt(na * nb) + 1e-12);
    std::fprintf(stderr, "  [%s] relL2=%.6f cos=%.7f max_rel=%.5f\n", tag, rel_l2, csim, max_rel);
    CHECK(rel_l2 < 0.01);
    CHECK(csim > 0.9999);
}

void run_fused_decode_case(const OpsetRegistry& opset,
                           const KernelRegistry& kernels,
                           int NQ, int NK, int NV, int NGU, int K,
                           int w_g, int a_g, int rot_block, uint32_t rot_seed) {
    const int eff_ag = (a_g == 0) ? K : a_g;
    const int wg_per_row = K / w_g;
    const double eps = 1e-6;

    std::vector<uint16_t> h_x(K), h_wn(K);
    for (int k = 0; k < K; ++k) {
        const float v = std::sin(static_cast<float>(k * 11 + 3) * 0.041f) * 1.4f + ((k % 83 == 0) ? 9.0f : 0.0f);
        h_x[k] = f32_to_bf16_rn(v);
        h_wn[k] = f32_to_bf16_rn(0.75f + 0.5f * std::cos(static_cast<float>(k) * 0.13f));
    }

    auto make_w = [&](int N, int seed_off, std::vector<int>& q, std::vector<uint32_t>& wp, std::vector<uint16_t>& ws) {
        q.resize(static_cast<size_t>(N) * K);
        wp.resize(static_cast<size_t>(N) * (K / 8));
        ws.resize(static_cast<size_t>(N) * wg_per_row);
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < wg_per_row; ++g) {
                ws[n * wg_per_row + g] = f32_to_fp16_rn(0.01f + 0.002f * static_cast<float>((n * 5 + g * 3 + seed_off) % 17));
            }
            for (int k = 0; k < K; ++k) {
                q[n * K + k] = static_cast<int>((n * 29 + k * 13 + seed_off) % 16) - 8;
            }
            for (int w8 = 0; w8 < K / 8; ++w8) {
                wp[n * (K / 8) + w8] = pack_interleave8_cpu(&q[n * K + w8 * 8]);
            }
        }
    };

    std::vector<int> q_q, q_k, q_v, q_g, q_u;
    std::vector<uint32_t> wp_q, wp_k, wp_v, wp_g, wp_u;
    std::vector<uint16_t> ws_q, ws_k, ws_v, ws_g, ws_u;
    make_w(NQ, 1, q_q, wp_q, ws_q);
    make_w(NK, 5, q_k, wp_k, ws_k);
    make_w(NV, 9, q_v, wp_v, ws_v);
    make_w(NGU, 13, q_g, wp_g, ws_g);
    make_w(NGU, 19, q_u, wp_u, ws_u);

    // CPU reference: RMSNorm -> optional RWHT-128 -> A8 quant -> Q, K, V, SiLU(G)*U.
    std::vector<float> row(K), xq_deq(K);
    double ss = 0.0;
    for (int k = 0; k < K; ++k) {
        const float v = bf16_to_f32(h_x[k]);
        ss += static_cast<double>(v) * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / K) + static_cast<float>(eps));
    for (int k = 0; k < K; ++k) {
        float v = bf16_to_f32(h_x[k]) * inv_rms * bf16_to_f32(h_wn[k]);
        if (rot_block == 128) v *= fmix32_sign(static_cast<uint32_t>(k), rot_seed);
        row[k] = v;
    }
    if (rot_block == 128) {
        for (int b = 0; b < K; b += 128) fwht128_cpu(&row[b]);
    }
    for (int g0 = 0; g0 < K; g0 += eff_ag) {
        float amax = 0.0f;
        for (int i = 0; i < eff_ag; ++i) amax = std::max(amax, std::fabs(row[g0 + i]));
        const float sc = amax / 127.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int i = 0; i < eff_ag; ++i) {
            xq_deq[g0 + i] = static_cast<float>(roundeven_clamp_i8(row[g0 + i] * inv)) * sc;
        }
    }

    auto ref_mv = [&](int N, const std::vector<int>& q, const std::vector<uint16_t>& ws) {
        std::vector<float> y(N, 0.0f);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(xq_deq[k]) * q[n * K + k] * fp16_to_f32(ws[n * wg_per_row + (k / w_g)]);
            }
            y[n] = static_cast<float>(acc);
        }
        return y;
    };
    std::vector<float> ref_q = ref_mv(NQ, q_q, ws_q);
    std::vector<float> ref_k = ref_mv(NK, q_k, ws_k);
    std::vector<float> ref_v = ref_mv(NV, q_v, ws_v);
    std::vector<float> ref_g = ref_mv(NGU, q_g, ws_g);
    std::vector<float> ref_u = ref_mv(NGU, q_u, ws_u);
    std::vector<float> ref_gu(NGU);
    for (int n = 0; n < NGU; ++n) {
        ref_gu[n] = (ref_g[n] / (1.0f + std::exp(-ref_g[n]))) * ref_u[n];
    }

    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* d_x = alloc_copy(h_x.data(), h_x.size() * 2);
    void* d_wn = alloc_copy(h_wn.data(), h_wn.size() * 2);
    void* d_wq = alloc_copy(wp_q.data(), wp_q.size() * 4);
    void* d_wsq = alloc_copy(ws_q.data(), ws_q.size() * 2);
    void* d_wk = alloc_copy(wp_k.data(), wp_k.size() * 4);
    void* d_wsk = alloc_copy(ws_k.data(), ws_k.size() * 2);
    void* d_wv = alloc_copy(wp_v.data(), wp_v.size() * 4);
    void* d_wsv = alloc_copy(ws_v.data(), ws_v.size() * 2);
    void* d_wg = alloc_copy(wp_g.data(), wp_g.size() * 4);
    void* d_wsg = alloc_copy(ws_g.data(), ws_g.size() * 2);
    void* d_wu = alloc_copy(wp_u.data(), wp_u.size() * 4);
    void* d_wsu = alloc_copy(ws_u.data(), ws_u.size() * 2);
    void *d_yq = nullptr, *d_yk = nullptr, *d_yv = nullptr, *d_ygu = nullptr;
    void *d_yp = nullptr;
    CHECK(hipMalloc(&d_yq, NQ * 2) == hipSuccess);
    CHECK(hipMalloc(&d_yk, NK * 2) == hipSuccess);
    CHECK(hipMalloc(&d_yv, NV * 2) == hipSuccess);
    CHECK(hipMalloc(&d_ygu, NGU * 2) == hipSuccess);
    CHECK(hipMalloc(&d_yp, NQ * 2) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, twn = 0, twq = 0, twsq = 0, twk = 0, twsk = 0, twv = 0, twsv = 0, twg = 0, twsg = 0, twu = 0, twsu = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {1, K}), tx).is_ok());
    CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {K}), twn).is_ok());
    CHECK(gb.add_input("wq", TensorDesc::make_packed_i4({NQ, K}), twq).is_ok());
    CHECK(gb.add_input("wsq", TensorDesc::make_dense(DType::FP16, {NQ, wg_per_row}), twsq).is_ok());
    CHECK(gb.add_input("wk", TensorDesc::make_packed_i4({NK, K}), twk).is_ok());
    CHECK(gb.add_input("wsk", TensorDesc::make_dense(DType::FP16, {NK, wg_per_row}), twsk).is_ok());
    CHECK(gb.add_input("wv", TensorDesc::make_packed_i4({NV, K}), twv).is_ok());
    CHECK(gb.add_input("wsv", TensorDesc::make_dense(DType::FP16, {NV, wg_per_row}), twsv).is_ok());
    CHECK(gb.add_input("wg", TensorDesc::make_packed_i4({NGU, K}), twg).is_ok());
    CHECK(gb.add_input("wsg", TensorDesc::make_dense(DType::FP16, {NGU, wg_per_row}), twsg).is_ok());
    CHECK(gb.add_input("wu", TensorDesc::make_packed_i4({NGU, K}), twu).is_ok());
    CHECK(gb.add_input("wsu", TensorDesc::make_dense(DType::FP16, {NGU, wg_per_row}), twsu).is_ok());

    AttrMap rq;
    rq.set("eps", eps);
    rq.set("group_size", static_cast<int64_t>(w_g));
    rq.set("act_group_size", static_cast<int64_t>(a_g));
    rq.set("rot_block", static_cast<int64_t>(rot_block));
    rq.set("rot_seed", static_cast<int64_t>(rot_seed));
    AttrMap pa;
    pa.set("group_size", static_cast<int64_t>(w_g));
    pa.set("act_group_size", static_cast<int64_t>(a_g));
    AttrMap preq_a = pa;
    preq_a.set("trans_b", true);

    std::vector<uint32_t> q3o, qkvo, guo, po;
    CHECK(gb.add_node("core", "rmsnorm_rwht_quant_a8", {tx, twn}, 3, rq, {}, q3o).is_ok());
    CHECK(gb.add_node("core", "linear_i4_w4a8_qkv", {q3o[0], q3o[1], q3o[2], twq, twsq, twk, twsk, twv, twsv}, 3, pa, {}, qkvo).is_ok());
    CHECK(gb.add_node("core", "linear_i4_w4a8_gu_silu", {q3o[0], q3o[1], q3o[2], twg, twsg, twu, twsu}, 1, pa, {}, guo).is_ok());
    CHECK(gb.add_node("core", "linear_i4_w4a8_preq", {q3o[0], q3o[1], q3o[2], twq, twsq}, 1, preq_a, {}, po).is_ok());
    CHECK(gb.mark_output(qkvo[0], "yq").is_ok());
    CHECK(gb.mark_output(qkvo[1], "yk").is_ok());
    CHECK(gb.mark_output(qkvo[2], "yv").is_ok());
    CHECK(gb.mark_output(guo[0], "ygu").is_ok());
    CHECK(gb.mark_output(po[0], "yp").is_ok());

    Graph g;
    CHECK(gb.finalize(g).is_ok());
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());

    Bindings b(exec);
    void* ins[] = {d_x, d_wn, d_wq, d_wsq, d_wk, d_wsk, d_wv, d_wsv, d_wg, d_wsg, d_wu, d_wsu};
    for (uint32_t i = 0; i < 12; ++i) CHECK(b.set_input(i, ins[i]).is_ok());
    CHECK(b.set_output(0, d_yq).is_ok());
    CHECK(b.set_output(1, d_yk).is_ok());
    CHECK(b.set_output(2, d_yv).is_ok());
    CHECK(b.set_output(3, d_ygu).is_ok());
    CHECK(b.set_output(4, d_yp).is_ok());

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(exec.capture(b, stream).is_ok());
    CHECK(exec.run(b, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<uint16_t> h_yq(NQ), h_yk(NK), h_yv(NV), h_ygu(NGU), h_yp(NQ);
    CHECK(hipMemcpy(h_yq.data(), d_yq, NQ * 2, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h_yk.data(), d_yk, NK * 2, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h_yv.data(), d_yv, NV * 2, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h_ygu.data(), d_ygu, NGU * 2, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h_yp.data(), d_yp, NQ * 2, hipMemcpyDeviceToHost) == hipSuccess);

    char tag[128];
    std::snprintf(tag, sizeof(tag), "FUSED-Q K=%d wg=%d ag=%d rot=%d", K, w_g, a_g, rot_block);
    check_metrics(tag, h_yq, ref_q);
    std::snprintf(tag, sizeof(tag), "FUSED-K K=%d wg=%d ag=%d rot=%d", K, w_g, a_g, rot_block);
    check_metrics(tag, h_yk, ref_k);
    std::snprintf(tag, sizeof(tag), "FUSED-V K=%d wg=%d ag=%d rot=%d", K, w_g, a_g, rot_block);
    check_metrics(tag, h_yv, ref_v);
    std::snprintf(tag, sizeof(tag), "FUSED-GU K=%d N=%d wg=%d ag=%d", K, NGU, w_g, a_g);
    check_metrics(tag, h_ygu, ref_gu);
    std::snprintf(tag, sizeof(tag), "PREQ-Q K=%d N=%d wg=%d ag=%d", K, NQ, w_g, a_g);
    check_metrics(tag, h_yp, ref_q);

    (void)hipStreamDestroy(stream);
    for (void* p : {d_x, d_wn, d_wq, d_wsq, d_wk, d_wsk, d_wv, d_wsv, d_wg, d_wsg, d_wu, d_wsu, d_yq, d_yk, d_yv, d_ygu, d_yp}) {
        (void)hipFree(p);
    }
}

void run_act_quant_preq_wmma_case(const OpsetRegistry& opset, const KernelRegistry& kernels,
                                  int M, int N, int K, int w_g, int a_g, int rot_block, uint32_t rot_seed) {
    const int eff_ag = (a_g == 0) ? K : a_g;
    const int wg_per_row = K / w_g;
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = f32_to_bf16_rn(std::sin(static_cast<float>(i * 7 + 5) * 0.029f) * 1.3f);
    }
    std::vector<int> h_q(static_cast<size_t>(N) * K);
    std::vector<uint32_t> h_wp(static_cast<size_t>(N) * (K / 8));
    std::vector<uint16_t> h_ws(static_cast<size_t>(N) * wg_per_row);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < wg_per_row; ++g) h_ws[n * wg_per_row + g] = f32_to_fp16_rn(0.02f + 0.002f * (g % 7));
        for (int k = 0; k < K; ++k) h_q[n * K + k] = static_cast<int>((n * 19 + k * 7 + 3) % 16) - 8;
        for (int w8 = 0; w8 < K / 8; ++w8) h_wp[n * (K / 8) + w8] = pack_interleave8_cpu(&h_q[n * K + w8 * 8]);
    }
    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f), row(K), xq_d(K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float v = bf16_to_f32(h_x[m * K + k]);
            if (rot_block == 128) v *= fmix32_sign(static_cast<uint32_t>(k), rot_seed);
            row[k] = v;
        }
        if (rot_block == 128) for (int b = 0; b < K; b += 128) fwht128_cpu(&row[b]);
        for (int g0 = 0; g0 < K; g0 += eff_ag) {
            float amax = 0.0f;
            for (int i = 0; i < eff_ag; ++i) amax = std::max(amax, std::fabs(row[g0 + i]));
            const float sc = amax / 127.0f;
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < eff_ag; ++i) xq_d[g0 + i] = static_cast<float>(roundeven_clamp_i8(row[g0 + i] * inv)) * sc;
        }
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(xq_d[k]) * h_q[n * K + k] * fp16_to_f32(h_ws[n * wg_per_row + (k / w_g)]);
            h_ref[m * N + n] = static_cast<float>(acc);
        }
    }
    void *d_x = nullptr, *d_w = nullptr, *d_ws = nullptr, *d_y = nullptr;
    CHECK(hipMalloc(&d_x, h_x.size() * 2) == hipSuccess);
    CHECK(hipMalloc(&d_w, h_wp.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&d_ws, h_ws.size() * 2) == hipSuccess);
    CHECK(hipMalloc(&d_y, h_ref.size() * 2) == hipSuccess);
    CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_w, h_wp.data(), h_wp.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_ws, h_ws.data(), h_ws.size() * 2, hipMemcpyHostToDevice) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, tw = 0, tws = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_packed_i4({N, K}), tw).is_ok());
    CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {N, wg_per_row}), tws).is_ok());
    AttrMap qa;
    qa.set("group_size", static_cast<int64_t>(w_g));
    qa.set("act_group_size", static_cast<int64_t>(a_g));
    qa.set("rot_block", static_cast<int64_t>(rot_block));
    qa.set("rot_seed", static_cast<int64_t>(rot_seed));
    AttrMap pa;
    pa.set("group_size", static_cast<int64_t>(w_g));
    pa.set("act_group_size", static_cast<int64_t>(a_g));
    pa.set("trans_b", true);
    std::vector<uint32_t> q3o, yo;
    CHECK(gb.add_node("core", "act_rwht_quant_a8", {tx}, 3, qa, {}, q3o).is_ok());
    CHECK(gb.add_node("core", "linear_i4_w4a8_preq", {q3o[0], q3o[1], q3o[2], tw, tws}, 1, pa, {}, yo).is_ok());
    CHECK(gb.mark_output(yo[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    if (M >= 64) CHECK(exec.dump().find("flydsl_linear_i4_w4a8_preq_wmma_bf16") != std::string::npos);

    Bindings b(exec);
    CHECK(b.set_input(0, d_x).is_ok());
    CHECK(b.set_input(1, d_w).is_ok());
    CHECK(b.set_input(2, d_ws).is_ok());
    CHECK(b.set_output(0, d_y).is_ok());
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(exec.capture(b, stream).is_ok());
    CHECK(exec.run(b, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<uint16_t> h_y(h_ref.size());
    CHECK(hipMemcpy(h_y.data(), d_y, h_y.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    char tag[128];
    std::snprintf(tag, sizeof(tag), "PREQ-WMMA M=%d K=%d wg=%d ag=%d", M, K, w_g, a_g);
    check_metrics(tag, h_y, h_ref);
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
    (void)hipFree(d_ws);
    (void)hipFree(d_y);
}

} // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "No HIP device; skipping test_linear_i4_w4a8\n");
        return 0;
    }
    int dev = 0;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            break;
        }
    }
    CHECK(hipSetDevice(dev) == hipSuccess);

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    // Decode GEMV (sdot4) matrix covering unrotated, rotated g32, and rotated 4 bpw pc.
    run_case(opset, kernels, 1, 128, 256, 32, 32, 0, 1337, false);
    run_case(opset, kernels, 1, 128, 256, 32, 128, 128, 1337, false);
    run_case(opset, kernels, 1, 128, 256, 32, 32, 128, 1337, false);
    run_case(opset, kernels, 1, 128, 256, 32, 0, 128, 1337, false);
    run_case(opset, kernels, 1, 128, 256, 256, 0, 128, 1337, false);
    run_case(opset, kernels, 1, 128, 256, 256, 128, 128, 1337, false);
    run_case(opset, kernels, 1, 128, 2048, 32, 128, 128, 1337, false);
    run_case(opset, kernels, 1, 128, 2048, 2048, 0, 128, 1337, false);
    run_case(opset, kernels, 1, 129, 256, 256, 0, 128, 1337, false);   // odd N tail for rpw=2
    run_case(opset, kernels, 1, 128, 6144, 6144, 0, 128, 1337, false); // max LDS-cached PT K

    // Fused RMSNorm+RWHT+A8 -> QKV, Gate+Up+SiLU*Mul, and PreQ GEMV (with odd N tail check).
    run_fused_decode_case(opset, kernels, 128, 32, 32, 129, 256, 256, 0, 128, 1337);   // pc_pt + odd N
    run_fused_decode_case(opset, kernels, 128, 32, 32, 128, 2048, 2048, 0, 128, 1337); // pc_pt real K
    run_fused_decode_case(opset, kernels, 128, 32, 32, 128, 2048, 32, 128, 128, 1337); // g32_a128
    run_fused_decode_case(opset, kernels, 128, 32, 32, 128, 2048, 32, 32, 0, 1337);    // g32_a32 unrot
    run_fused_decode_case(opset, kernels, 128, 32, 32, 128, 256, 256, 128, 128, 1337); // fallback any

    // Prefill WMMA (wmma_i32_16x16x16_iu8) matrix + act_rwht_quant_a8 -> preq WMMA.
    run_case(opset, kernels, 64, 128, 256, 32, 32, 0, 1337, true);
    run_case(opset, kernels, 64, 128, 256, 32, 128, 128, 1337, true);
    run_case(opset, kernels, 64, 128, 256, 32, 0, 128, 1337, true);
    run_case(opset, kernels, 128, 128, 256, 256, 0, 128, 1337, true);
    run_case(opset, kernels, 128, 128, 256, 256, 128, 128, 1337, true);
    run_act_quant_preq_wmma_case(opset, kernels, 128, 128, 256, 32, 128, 128, 1337);
    run_act_quant_preq_wmma_case(opset, kernels, 128, 128, 256, 256, 0, 128, 1337);
    run_act_quant_preq_wmma_case(opset, kernels, 6, 512, 2048, 2048, 128, 128, 1337);
    run_act_quant_preq_wmma_case(opset, kernels, 128, 512, 2048, 2048, 128, 128, 1337);

    // Phase-3 fusions: add_rmsnorm_rwht_quant_a8 + linear_i4_w4a8_gu_silu_q8 -> preq down_proj.
    auto run_phase3_fusion = [&](int NGU, int K, int wg, int ag, int rb, int owg, int oag, int orb) {
        const uint32_t seed = 1337;
        const double eps = 1e-6;
        const int wg_r = K / wg;
        const int owg_r = NGU / owg;
        const int eff_ag = (ag == 0) ? K : ag;
        std::vector<uint16_t> h_h(K), h_d(K), h_wn(K);
        for (int k = 0; k < K; ++k) {
            h_h[k] = f32_to_bf16_rn(std::sin(static_cast<float>(k * 5 + 1) * 0.05f) * 1.1f);
            h_d[k] = f32_to_bf16_rn(std::cos(static_cast<float>(k * 9 + 3) * 0.03f) * 0.7f);
            h_wn[k] = f32_to_bf16_rn(0.8f + 0.3f * std::sin(static_cast<float>(k) * 0.11f));
        }
        auto mk = [&](int N, int C, int wgr, int off, std::vector<int>& q, std::vector<uint32_t>& wp, std::vector<uint16_t>& ws) {
            q.resize(static_cast<size_t>(N) * C); wp.resize(static_cast<size_t>(N) * (C / 8)); ws.resize(static_cast<size_t>(N) * wgr);
            for (int n = 0; n < N; ++n) {
                for (int g = 0; g < wgr; ++g) ws[n * wgr + g] = f32_to_fp16_rn(0.015f + 0.002f * ((n + g + off) % 9));
                for (int c = 0; c < C; ++c) q[n * C + c] = static_cast<int>((n * 23 + c * 11 + off) % 16) - 8;
                for (int w8 = 0; w8 < C / 8; ++w8) wp[n * (C / 8) + w8] = pack_interleave8_cpu(&q[n * C + w8 * 8]);
            }
        };
        std::vector<int> qg, qu, qd;
        std::vector<uint32_t> wpg, wpu, wpd;
        std::vector<uint16_t> wsg, wsu, wsd;
        mk(NGU, K, wg_r, 1, qg, wpg, wsg);
        mk(NGU, K, wg_r, 5, qu, wpu, wsu);
        mk(128, NGU, owg_r, 9, qd, wpd, wsd);

        // CPU ref: h_out = h + d -> rmsnorm -> rwht -> a8 -> gu_silu -> rwht -> a8 -> down
        std::vector<float> h_out_ref(K), row(K), xq_d(K);
        double ss = 0.0;
        for (int k = 0; k < K; ++k) {
            h_out_ref[k] = bf16_to_f32(h_h[k]) + bf16_to_f32(h_d[k]);
            ss += static_cast<double>(h_out_ref[k]) * h_out_ref[k];
        }
        const float irms = 1.0f / std::sqrt(static_cast<float>(ss / K) + static_cast<float>(eps));
        for (int k = 0; k < K; ++k) {
            float v = h_out_ref[k] * irms * bf16_to_f32(h_wn[k]);
            if (rb == 128) v *= fmix32_sign(static_cast<uint32_t>(k), seed);
            row[k] = v;
        }
        if (rb == 128) for (int b = 0; b < K; b += 128) fwht128_cpu(&row[b]);
        for (int g0 = 0; g0 < K; g0 += eff_ag) {
            float am = 0.0f;
            for (int i = 0; i < eff_ag; ++i) am = std::max(am, std::fabs(row[g0 + i]));
            const float sc = am / 127.0f, inv = am > 0 ? 127.0f / am : 0.0f;
            for (int i = 0; i < eff_ag; ++i) xq_d[g0 + i] = static_cast<float>(roundeven_clamp_i8(row[g0 + i] * inv)) * sc;
        }
        std::vector<float> mid(NGU), mid_q(NGU);
        for (int n = 0; n < NGU; ++n) {
            double ag_ = 0.0, au_ = 0.0;
            for (int k = 0; k < K; ++k) {
                const float xk = xq_d[k];
                ag_ += static_cast<double>(xk) * qg[n * K + k] * fp16_to_f32(wsg[n * wg_r + (k / wg)]);
                au_ += static_cast<double>(xk) * qu[n * K + k] * fp16_to_f32(wsu[n * wg_r + (k / wg)]);
            }
            const float gv = static_cast<float>(ag_);
            float v = (gv / (1.0f + std::exp(-gv))) * static_cast<float>(au_);
            if (orb == 128) v *= fmix32_sign(static_cast<uint32_t>(n), seed);
            mid[n] = v;
        }
        if (orb == 128) for (int b = 0; b < NGU; b += 128) fwht128_cpu(&mid[b]);
        for (int g0 = 0; g0 < NGU; g0 += oag) {
            float am = 0.0f;
            for (int i = 0; i < oag; ++i) am = std::max(am, std::fabs(mid[g0 + i]));
            const float sc = am / 127.0f, inv = am > 0 ? 127.0f / am : 0.0f;
            for (int i = 0; i < oag; ++i) mid_q[g0 + i] = static_cast<float>(roundeven_clamp_i8(mid[g0 + i] * inv)) * sc;
        }
        std::vector<float> ref_down(128, 0.0f);
        for (int n = 0; n < 128; ++n) {
            double acc = 0.0;
            for (int k = 0; k < NGU; ++k) acc += static_cast<double>(mid_q[k]) * qd[n * NGU + k] * fp16_to_f32(wsd[n * owg_r + (k / owg)]);
            ref_down[n] = static_cast<float>(acc);
        }

        auto ac = [](const void* src, size_t b) { void* p = nullptr; CHECK(hipMalloc(&p, b) == hipSuccess); CHECK(hipMemcpy(p, src, b, hipMemcpyHostToDevice) == hipSuccess); return p; };
        void *dh = ac(h_h.data(), h_h.size() * 2), *dd = ac(h_d.data(), h_d.size() * 2), *dwn = ac(h_wn.data(), h_wn.size() * 2);
        void *dwg = ac(wpg.data(), wpg.size() * 4), *dwsg = ac(wsg.data(), wsg.size() * 2);
        void *dwu = ac(wpu.data(), wpu.size() * 4), *dwsu = ac(wsu.data(), wsu.size() * 2);
        void *dwd = ac(wpd.data(), wpd.size() * 4), *dwsd = ac(wsd.data(), wsd.size() * 2);
        void *dhout = nullptr, *dy = nullptr;
        CHECK(hipMalloc(&dhout, K * 2) == hipSuccess);
        CHECK(hipMalloc(&dy, 128 * 2) == hipSuccess);

        GraphBuilder gb(opset, "core", 2);
        uint32_t th, td, twn, twg, twsg, twu, twsu, twd, twsd;
        CHECK(gb.add_input("h", TensorDesc::make_dense(DType::BF16, {1, K}), th).is_ok());
        CHECK(gb.add_input("d", TensorDesc::make_dense(DType::BF16, {1, K}), td).is_ok());
        CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {K}), twn).is_ok());
        CHECK(gb.add_input("wg", TensorDesc::make_packed_i4({NGU, K}), twg).is_ok());
        CHECK(gb.add_input("wsg", TensorDesc::make_dense(DType::FP16, {NGU, wg_r}), twsg).is_ok());
        CHECK(gb.add_input("wu", TensorDesc::make_packed_i4({NGU, K}), twu).is_ok());
        CHECK(gb.add_input("wsu", TensorDesc::make_dense(DType::FP16, {NGU, wg_r}), twsu).is_ok());
        CHECK(gb.add_input("wd", TensorDesc::make_packed_i4({128, NGU}), twd).is_ok());
        CHECK(gb.add_input("wsd", TensorDesc::make_dense(DType::FP16, {128, owg_r}), twsd).is_ok());
        AttrMap rqa; rqa.set("eps", eps); rqa.set("group_size", (int64_t)wg); rqa.set("act_group_size", (int64_t)ag); rqa.set("rot_block", (int64_t)rb); rqa.set("rot_seed", (int64_t)seed);
        AttrMap guqa; guqa.set("group_size", (int64_t)wg); guqa.set("act_group_size", (int64_t)ag); guqa.set("out_group_size", (int64_t)owg); guqa.set("out_act_group_size", (int64_t)oag); guqa.set("out_rot_block", (int64_t)orb); guqa.set("out_rot_seed", (int64_t)seed);
        AttrMap da; da.set("group_size", (int64_t)owg); da.set("act_group_size", (int64_t)oag); da.set("trans_b", true);
        std::vector<uint32_t> o1, o2, o3;
        CHECK(gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {th, td, twn}, 4, rqa, {}, o1).is_ok());
        CHECK(gb.add_node("core", "linear_i4_w4a8_gu_silu_q8", {o1[1], o1[2], o1[3], twg, twsg, twu, twsu}, 3, guqa, {}, o2).is_ok());
        CHECK(gb.add_node("core", "linear_i4_w4a8_preq", {o2[0], o2[1], o2[2], twd, twsd}, 1, da, {}, o3).is_ok());
        CHECK(gb.mark_output(o1[0], "hout").is_ok());
        CHECK(gb.mark_output(o3[0], "ydown").is_ok());
        Graph g; CHECK(gb.finalize(g).is_ok());
        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
        Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        Bindings b(exec);
        void* ins[] = {dh, dd, dwn, dwg, dwsg, dwu, dwsu, dwd, dwsd};
        for (uint32_t i = 0; i < 9; ++i) CHECK(b.set_input(i, ins[i]).is_ok());
        CHECK(b.set_output(0, dhout).is_ok()); CHECK(b.set_output(1, dy).is_ok());
        hipStream_t st = nullptr; CHECK(hipStreamCreate(&st) == hipSuccess);
        CHECK(exec.capture(b, st).is_ok()); CHECK(exec.run(b, st).is_ok()); CHECK(hipStreamSynchronize(st) == hipSuccess);
        std::vector<uint16_t> gho(K), gdy(128);
        CHECK(hipMemcpy(gho.data(), dhout, K * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(gdy.data(), dy, 128 * 2, hipMemcpyDeviceToHost) == hipSuccess);
        char tag[128];
        std::snprintf(tag, sizeof(tag), "P3-HOUT wg=%d ag=%d rb=%d", wg, ag, rb);
        check_metrics(tag, gho, h_out_ref);
        std::snprintf(tag, sizeof(tag), "P3-DOWN wg=%d ag=%d rb=%d", wg, ag, rb);
        check_metrics(tag, gdy, ref_down);
        (void)hipStreamDestroy(st);
        for (void* p : {dh, dd, dwn, dwg, dwsg, dwu, dwsu, dwd, dwsd, dhout, dy}) (void)hipFree(p);
    };

    run_phase3_fusion(256, 256, 32, 128, 128, 32, 128, 128);
    run_phase3_fusion(256, 256, 32, 32, 0, 32, 32, 0);
    run_phase3_fusion(256, 256, 256, 128, 128, 256, 128, 128);
    run_phase3_fusion(512, 2048, 2048, 128, 128, 512, 128, 128);

    TEST_MAIN_END();
}
