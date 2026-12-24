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

int8_t roundeven_clamp_i8(float v) {
    const float r = std::nearbyint(std::max(-127.0f, std::min(127.0f, v)));
    return static_cast<int8_t>(static_cast<int>(r));
}

void run_case(const OpsetRegistry& opset,
              const KernelRegistry& kernels,
              int M, int N, int K,
              int8_t* out_q = nullptr, uint16_t* out_ws = nullptr, uint16_t* out_x = nullptr) {
    std::vector<uint16_t> h_x_bf16(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        const float v = std::sin(static_cast<float>(i * 13 + 7) * 0.037f) * 1.5f +
                        ((i % 97 == 0) ? 12.0f : 0.0f);
        h_x_bf16[i] = f32_to_bf16_rn(v);
    }

    std::vector<int8_t> h_w(static_cast<size_t>(N) * K);
    std::vector<uint16_t> h_ws_f16(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) {
        const float sc = 0.013f + 0.002f * static_cast<float>((n * 7) % 13);
        h_ws_f16[static_cast<size_t>(n)] = f32_to_fp16_rn(sc);
        for (int k = 0; k < K; ++k) {
            const int q = static_cast<int>((n * 31 + k * 17 + 5) % 255) - 127;
            h_w[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                static_cast<int8_t>(q);
        }
    }

    // Exact CPU reference matching the kernel math: per-token A8 quant (no rotation)
    // followed by W8 dot product with per-row FP16 scales.
    std::vector<float> h_xq_deq(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float v = bf16_to_f32(h_x_bf16[static_cast<size_t>(m) * K + k]);
            amax = std::max(amax, std::fabs(v));
        }
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int k = 0; k < K; ++k) {
            const float v = bf16_to_f32(h_x_bf16[static_cast<size_t>(m) * K + k]);
            h_xq_deq[static_cast<size_t>(m) * K + k] = static_cast<float>(roundeven_clamp_i8(v * inv)) * sc;
        }
    }
    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const float ws = fp16_to_f32(h_ws_f16[static_cast<size_t>(n)]);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(h_xq_deq[static_cast<size_t>(m) * K + k]) *
                       static_cast<double>(h_w[static_cast<size_t>(n) * K + k]) *
                       static_cast<double>(ws);
            }
            h_ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }

    void *d_x = nullptr, *d_w = nullptr, *d_ws = nullptr, *d_y = nullptr;
    const size_t x_bytes = h_x_bf16.size() * 2;
    const size_t w_bytes = h_w.size();
    const size_t ws_bytes = h_ws_f16.size() * 2;
    const size_t y_bytes = static_cast<size_t>(M) * N * 2;
    CHECK(hipMalloc(&d_x, x_bytes) == hipSuccess);
    CHECK(hipMalloc(&d_w, w_bytes) == hipSuccess);
    CHECK(hipMalloc(&d_ws, ws_bytes) == hipSuccess);
    CHECK(hipMalloc(&d_y, y_bytes) == hipSuccess);
    CHECK(hipMemcpy(d_x, h_x_bf16.data(), x_bytes, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_ws, h_ws_f16.data(), ws_bytes, hipMemcpyHostToDevice) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, tw = 0, tws = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_dense(DType::INT8, {N, K}), tw).is_ok());
    CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {N}), tws).is_ok());
    AttrMap attrs;
    attrs.set("trans_b", true);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "linear_i8_w8a8", {tx, tw, tws}, 1, attrs, {}, outs).is_ok());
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
    if (!st.is_ok()) std::fprintf(stderr, "compile failed: %s\n", st.message.c_str());
    const std::string ir = exec.dump();
    CHECK(ir.find("flydsl_linear_i8_w8a8_gemv_bf16") != std::string::npos);

    Bindings b(exec);
    CHECK(b.set_input(0, d_x).is_ok());
    CHECK(b.set_input(1, d_w).is_ok());
    CHECK(b.set_input(2, d_ws).is_ok());
    CHECK(b.set_output(0, d_y).is_ok());

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    if (Status cst = exec.capture(b, stream); !cst) {
        std::fprintf(stderr, "capture failed: %s\n", cst.message.c_str());
        CHECK(false);
    }
    if (Status rst = exec.run(b, stream); !rst) {
        std::fprintf(stderr, "run failed: %s\n", rst.message.c_str());
        CHECK(false);
    }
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
    std::fprintf(stderr, "  [M=%3d N=%4d K=%4d] relL2=%.6f cos=%.7f max_rel=%.5f\n",
                 M, N, K, rel_l2, csim, max_rel);
    CHECK(rel_l2 < 0.01);
    CHECK(csim > 0.9999);

    if (out_q) {
        // Caller-supplied extras are unused placeholders; keep signature simple.
        (void)out_q;
        (void)out_ws;
        (void)out_x;
    }
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
    (void)hipFree(d_ws);
    (void)hipFree(d_y);
}

void run_qkv_case(const OpsetRegistry& opset, const KernelRegistry& kernels,
                  int M, int NQ, int NK, int NV, int K) {
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = f32_to_bf16_rn(std::sin(float(i * 11 + 3) * 0.041f) * 1.4f);
    auto make_w = [&](int N, int seed, std::vector<int8_t>& w, std::vector<uint16_t>& ws) {
        w.resize(static_cast<size_t>(N) * K);
        ws.resize(static_cast<size_t>(N));
        for (int n = 0; n < N; ++n) {
            ws[n] = f32_to_fp16_rn(0.011f + 0.002f * float((n * 5 + seed) % 11));
            for (int k = 0; k < K; ++k)
                w[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(((n * 29 + k * 13 + seed) % 255) - 127);
        }
    };
    std::vector<int8_t> wq, wk, wv;
    std::vector<uint16_t> wsq, wsk, wsv;
    make_w(NQ, 1, wq, wsq);
    make_w(NK, 7, wk, wsk);
    make_w(NV, 19, wv, wsv);

    std::vector<float> xq_deq(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(h_x[m * K + k])));
        float sc = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int k = 0; k < K; ++k)
            xq_deq[m * K + k] = float(roundeven_clamp_i8(bf16_to_f32(h_x[m * K + k]) * inv)) * sc;
    }

    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dx = alloc_copy(h_x.data(), h_x.size() * 2);
    void* dwq = alloc_copy(wq.data(), wq.size()); void* dwsq = alloc_copy(wsq.data(), wsq.size() * 2);
    void* dwk = alloc_copy(wk.data(), wk.size()); void* dwsk = alloc_copy(wsk.data(), wsk.size() * 2);
    void* dwv = alloc_copy(wv.data(), wv.size()); void* dwsv = alloc_copy(wsv.data(), wsv.size() * 2);
    void *dyq = nullptr, *dyk = nullptr, *dyv = nullptr;
    CHECK(hipMalloc(&dyq, size_t(M) * NQ * 2) == hipSuccess);
    CHECK(hipMalloc(&dyk, size_t(M) * NK * 2) == hipSuccess);
    CHECK(hipMalloc(&dyv, size_t(M) * NV * 2) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx=0, tq=0, tsq=0, tk=0, tsk=0, tv=0, tsv=0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx).is_ok());
    CHECK(gb.add_input("wq", TensorDesc::make_dense(DType::INT8, {NQ, K}), tq).is_ok());
    CHECK(gb.add_input("wsq", TensorDesc::make_dense(DType::FP16, {NQ}), tsq).is_ok());
    CHECK(gb.add_input("wk", TensorDesc::make_dense(DType::INT8, {NK, K}), tk).is_ok());
    CHECK(gb.add_input("wsk", TensorDesc::make_dense(DType::FP16, {NK}), tsk).is_ok());
    CHECK(gb.add_input("wv", TensorDesc::make_dense(DType::INT8, {NV, K}), tv).is_ok());
    CHECK(gb.add_input("wsv", TensorDesc::make_dense(DType::FP16, {NV}), tsv).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "linear_i8_w8a8_qkv", {tx, tq, tsq, tk, tsk, tv, tsv}, 3, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "yq").is_ok());
    CHECK(gb.mark_output(outs[1], "yk").is_ok());
    CHECK(gb.mark_output(outs[2], "yv").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    CHECK(exec.dump().find("flydsl_linear_i8_w8a8_qkv_bf16") != std::string::npos);
    Bindings b(exec);
    CHECK(b.set_input(0, dx).is_ok());
    CHECK(b.set_input(1, dwq).is_ok()); CHECK(b.set_input(2, dwsq).is_ok());
    CHECK(b.set_input(3, dwk).is_ok()); CHECK(b.set_input(4, dwsk).is_ok());
    CHECK(b.set_input(5, dwv).is_ok()); CHECK(b.set_input(6, dwsv).is_ok());
    CHECK(b.set_output(0, dyq).is_ok()); CHECK(b.set_output(1, dyk).is_ok()); CHECK(b.set_output(2, dyv).is_ok());
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);
    CHECK(exec.capture(b, s).is_ok());
    CHECK(exec.run(b, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    auto check_part = [&](const char* tag, void* dy, int N, const std::vector<int8_t>& w, const std::vector<uint16_t>& ws) {
        std::vector<uint16_t> hy(size_t(M) * N);
        CHECK(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        double dot = 0, na = 0, nb = 0, err2 = 0;
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double acc = 0; float wsv = fp16_to_f32(ws[n]);
            for (int k = 0; k < K; ++k) acc += double(xq_deq[m * K + k]) * double(w[n * K + k]) * double(wsv);
            double got = bf16_to_f32(hy[m * N + n]), d = got - acc;
            err2 += d * d; dot += got * acc; na += got * got; nb += acc * acc;
        }
        double rel = std::sqrt(err2) / (std::sqrt(nb) + 1e-12);
        double csim = dot / (std::sqrt(na * nb) + 1e-12);
        std::fprintf(stderr, "  [qkv %s M=%d N=%d K=%d] relL2=%.6f cos=%.7f\n", tag, M, N, K, rel, csim);
        CHECK(rel < 0.01); CHECK(csim > 0.9999);
    };
    check_part("Q", dyq, NQ, wq, wsq);
    check_part("K", dyk, NK, wk, wsk);
    check_part("V", dyv, NV, wv, wsv);
    (void)hipStreamDestroy(s);
    for (void* p : {dx, dwq, dwsq, dwk, dwsk, dwv, dwsv, dyq, dyk, dyv}) (void)hipFree(p);
}

void run_qkv4_case(const OpsetRegistry& opset, const KernelRegistry& kernels) {
    constexpr int M = 1, K = 256;
    constexpr int Ns[4] = {128, 64, 32, 32};
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = f32_to_bf16_rn(std::sin(float(i * 11 + 3) * 0.041f) * 1.4f);
    std::vector<int8_t> w[4];
    std::vector<uint16_t> ws[4];
    for (int p = 0; p < 4; ++p) {
        w[p].resize(static_cast<size_t>(Ns[p]) * K);
        ws[p].resize(static_cast<size_t>(Ns[p]));
        for (int n = 0; n < Ns[p]; ++n) {
            ws[p][static_cast<size_t>(n)] = f32_to_fp16_rn(0.011f + 0.002f * float((n * 5 + p + 1) % 11));
            for (int k = 0; k < K; ++k)
                w[p][static_cast<size_t>(n) * K + k] = static_cast<int8_t>(((n * 29 + k * 13 + p * 7 + 1) % 255) - 127);
        }
    }
    std::vector<float> xq_deq(static_cast<size_t>(K));
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(h_x[static_cast<size_t>(k)])));
    float sc = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int k = 0; k < K; ++k)
        xq_deq[static_cast<size_t>(k)] = float(roundeven_clamp_i8(bf16_to_f32(h_x[static_cast<size_t>(k)]) * inv)) * sc;

    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dx = alloc_copy(h_x.data(), h_x.size() * 2);
    void* dw[4]; void* dws[4]; void* dy[4];
    for (int p = 0; p < 4; ++p) {
        dw[p] = alloc_copy(w[p].data(), w[p].size());
        dws[p] = alloc_copy(ws[p].data(), ws[p].size() * 2);
        CHECK(hipMalloc(&dy[p], static_cast<size_t>(M) * Ns[p] * 2) == hipSuccess);
    }
    GraphBuilder gb(opset, "core", 2);
    std::vector<uint32_t> ins;
    auto add_in = [&](const char* name, const TensorDesc& desc, void* ptr) {
        uint32_t t = 0;
        CHECK(gb.add_input(name, desc, t).is_ok());
        ins.push_back(t);
        (void)ptr;
    };
    add_in("x", TensorDesc::make_dense(DType::BF16, {M, K}), dx);
    for (int p = 0; p < 4; ++p) {
        add_in("w", TensorDesc::make_dense(DType::INT8, {Ns[p], K}), dw[p]);
        add_in("ws", TensorDesc::make_dense(DType::FP16, {Ns[p]}), dws[p]);
    }
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "linear_i8_w8a8_qkv4", ins, 4, AttrMap{}, {}, outs).is_ok());
    for (int p = 0; p < 4; ++p) CHECK(gb.mark_output(outs[p], "y").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    CHECK(exec.dump().find("flydsl_linear_i8_w8a8_qkv4_bf16") != std::string::npos);
    Bindings b(exec);
    CHECK(b.set_input(0, dx).is_ok());
    for (int p = 0; p < 4; ++p) {
        CHECK(b.set_input(1 + p * 2, dw[p]).is_ok());
        CHECK(b.set_input(2 + p * 2, dws[p]).is_ok());
        CHECK(b.set_output(p, dy[p]).is_ok());
    }
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);
    CHECK(exec.capture(b, s).is_ok());
    CHECK(exec.run(b, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);
    for (int p = 0; p < 4; ++p) {
        std::vector<uint16_t> hy(static_cast<size_t>(Ns[p]));
        CHECK(hipMemcpy(hy.data(), dy[p], hy.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        double dot = 0, na = 0, nb = 0, err2 = 0;
        for (int n = 0; n < Ns[p]; ++n) {
            double acc = 0; float wsv = fp16_to_f32(ws[p][static_cast<size_t>(n)]);
            for (int k = 0; k < K; ++k) acc += double(xq_deq[static_cast<size_t>(k)]) *
                                               double(w[p][static_cast<size_t>(n) * K + k]) * double(wsv);
            double got = bf16_to_f32(hy[static_cast<size_t>(n)]), d = got - acc;
            err2 += d * d; dot += got * acc; na += got * got; nb += acc * acc;
        }
        double rel = std::sqrt(err2) / (std::sqrt(nb) + 1e-12);
        double csim = dot / (std::sqrt(na * nb) + 1e-12);
        std::fprintf(stderr, "  [qkv4 part%d N=%d K=%d] relL2=%.6f cos=%.7f\n", p, Ns[p], K, rel, csim);
        CHECK(rel < 0.01); CHECK(csim > 0.9999);
    }
    (void)hipStreamDestroy(s);
    for (int p = 0; p < 4; ++p) {
        (void)hipFree(dw[p]); (void)hipFree(dws[p]); (void)hipFree(dy[p]);
    }
    (void)hipFree(dx);
}

void run_norm_qkv4_case(const OpsetRegistry& opset, const KernelRegistry& kernels, int K, int rot_block) {
    constexpr int M = 1;
    constexpr int Ns[4] = {128, 64, 32, 32};
    std::vector<float> h_x(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) h_x[static_cast<size_t>(k)] = std::sin(float(k * 13 + 5) * 0.071f) * 1.3f;
    std::vector<uint16_t> h_wn(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) h_wn[static_cast<size_t>(k)] = f32_to_bf16_rn(0.7f + 0.3f * std::sin(float(k) * 0.13f));
    std::vector<int8_t> w[4];
    std::vector<uint16_t> ws[4];
    for (int p = 0; p < 4; ++p) {
        w[p].resize(static_cast<size_t>(Ns[p]) * K);
        ws[p].resize(static_cast<size_t>(Ns[p]));
        for (int n = 0; n < Ns[p]; ++n) {
            ws[p][static_cast<size_t>(n)] = f32_to_fp16_rn(0.012f + 0.002f * float((n * 7 + p) % 11));
            for (int k = 0; k < K; ++k)
                w[p][static_cast<size_t>(n) * K + k] = static_cast<int8_t>(((n * 29 + k * 13 + p * 5 + 1) % 255) - 127);
        }
    }
    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dx = alloc_copy(h_x.data(), h_x.size() * 4);
    void* dwn = alloc_copy(h_wn.data(), h_wn.size() * 2);
    void* dw[4]; void* dws[4]; void* dy_f[4]; void* dy_u[4];
    for (int p = 0; p < 4; ++p) {
        dw[p] = alloc_copy(w[p].data(), w[p].size());
        dws[p] = alloc_copy(ws[p].data(), ws[p].size() * 2);
        CHECK(hipMalloc(&dy_f[p], static_cast<size_t>(M) * Ns[p] * 2) == hipSuccess);
        CHECK(hipMalloc(&dy_u[p], static_cast<size_t>(M) * Ns[p] * 2) == hipSuccess);
    }
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);

    // Fused norm+quant + prequantized qkv4.
    Graph g_f;
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t tx=0, twn=0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {M, K}), tx).is_ok());
        CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {K}), twn).is_ok());
        std::vector<uint32_t> q4in;
        AttrMap fq; fq.set("eps", 1e-5); fq.set("rot_block", static_cast<int64_t>(rot_block)); fq.set("rot_seed", static_cast<int64_t>(1337));
        std::vector<uint32_t> nqo;
        CHECK(gb.add_node("core", "rmsnorm_mixed_quant_a8", {tx, twn}, 2, fq, {}, nqo).is_ok());
        q4in.push_back(nqo[0]); q4in.push_back(nqo[1]);
        for (int p = 0; p < 4; ++p) {
            uint32_t tw=0, tws=0;
            CHECK(gb.add_input("w", TensorDesc::make_dense(DType::INT8, {Ns[p], K}), tw).is_ok());
            CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {Ns[p]}), tws).is_ok());
            q4in.push_back(tw); q4in.push_back(tws);
        }
        std::vector<uint32_t> outs;
        CHECK(gb.add_node("core", "linear_i8_w8a8_qkv4_preq", q4in, 4, AttrMap{}, {}, outs).is_ok());
        for (int p = 0; p < 4; ++p) CHECK(gb.mark_output(outs[p], "y").is_ok());
        CHECK(gb.finalize(g_f).is_ok());
    }
    Executable exec_f; CHECK(Executable::compile(g_f, opset, kernels, opts, exec_f).is_ok());
    CHECK(exec_f.dump().find("flydsl_rmsnorm_mixed_quant_a8_bf16") != std::string::npos);
    CHECK(exec_f.dump().find("flydsl_linear_i8_w8a8_qkv4_preq_bf16") != std::string::npos);
    Bindings bf(exec_f);
    CHECK(bf.set_input(0, dx).is_ok());
    CHECK(bf.set_input(1, dwn).is_ok());
    for (int p = 0; p < 4; ++p) {
        CHECK(bf.set_input(2 + p * 2, dw[p]).is_ok());
        CHECK(bf.set_input(3 + p * 2, dws[p]).is_ok());
        CHECK(bf.set_output(p, dy_f[p]).is_ok());
    }
    CHECK(exec_f.capture(bf, s).is_ok());
    CHECK(exec_f.run(bf, s).is_ok());

    // Unfused reference: rmsnorm_mixed + four linear_i8_w8a8 nodes.
    Graph g_u;
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t tx=0, twn=0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {M, K}), tx).is_ok());
        CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {K}), twn).is_ok());
        AttrMap na; na.set("eps", 1e-5);
        std::vector<uint32_t> xn;
        CHECK(gb.add_node("core", "rmsnorm_mixed", {tx, twn}, 1, na, {}, xn).is_ok());
        for (int p = 0; p < 4; ++p) {
            uint32_t tw=0, tws=0;
            CHECK(gb.add_input("w", TensorDesc::make_dense(DType::INT8, {Ns[p], K}), tw).is_ok());
            CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {Ns[p]}), tws).is_ok());
            AttrMap la; la.set("rot_block", static_cast<int64_t>(rot_block)); la.set("rot_seed", static_cast<int64_t>(1337));
            std::vector<uint32_t> yo;
            CHECK(gb.add_node("core", "linear_i8_w8a8", {xn[0], tw, tws}, 1, la, {}, yo).is_ok());
            CHECK(gb.mark_output(yo[0], "y").is_ok());
        }
        CHECK(gb.finalize(g_u).is_ok());
    }
    Executable exec_u; CHECK(Executable::compile(g_u, opset, kernels, opts, exec_u).is_ok());
    Bindings bu(exec_u);
    CHECK(bu.set_input(0, dx).is_ok());
    CHECK(bu.set_input(1, dwn).is_ok());
    for (int p = 0; p < 4; ++p) {
        CHECK(bu.set_input(2 + p * 2, dw[p]).is_ok());
        CHECK(bu.set_input(3 + p * 2, dws[p]).is_ok());
        CHECK(bu.set_output(p, dy_u[p]).is_ok());
    }
    CHECK(exec_u.capture(bu, s).is_ok());
    CHECK(exec_u.run(bu, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    std::vector<uint16_t> hf, hu;
    double max_abs = 0.0, err2 = 0.0, nb2 = 0.0;
    for (int p = 0; p < 4; ++p) {
        hf.resize(static_cast<size_t>(Ns[p])); hu.resize(static_cast<size_t>(Ns[p]));
        CHECK(hipMemcpy(hf.data(), dy_f[p], hf.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hu.data(), dy_u[p], hu.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < hf.size(); ++i) {
            const double a = bf16_to_f32(hf[i]), b = bf16_to_f32(hu[i]);
            max_abs = std::max(max_abs, std::fabs(a - b));
            err2 += (a - b) * (a - b); nb2 += b * b;
        }
    }
    const double rel = std::sqrt(err2 / (nb2 + 1e-12));
    std::fprintf(stderr, "  [fused norm+quant/qkv4_preq rot=%d K=%d] relL2=%.7f max_abs=%.7f\n", rot_block, K, rel, max_abs);
    CHECK(rel < 0.002); CHECK(max_abs < 0.05);

    (void)hipStreamDestroy(s);
    for (int p = 0; p < 4; ++p) {
        (void)hipFree(dw[p]); (void)hipFree(dws[p]); (void)hipFree(dy_f[p]); (void)hipFree(dy_u[p]);
    }
    (void)hipFree(dx); (void)hipFree(dwn);
}

void run_norm_moe_gu_case(const OpsetRegistry& opset, const KernelRegistry& kernels,
                          int M, int H, int I, int E) {
    const int N2 = 2 * I;
    std::vector<float> h_x(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = std::sin(float(i * 13 + 5) * 0.041f) * 1.3f;
    std::vector<uint16_t> h_wn(static_cast<size_t>(H));
    for (int h = 0; h < H; ++h)
        h_wn[static_cast<size_t>(h)] = f32_to_bf16_rn(0.7f + 0.3f * std::sin(float(h) * 0.13f));
    std::vector<int8_t> h_w(static_cast<size_t>(E) * N2 * H);
    std::vector<uint16_t> h_ws(static_cast<size_t>(E) * N2);
    for (size_t i = 0; i < h_w.size(); ++i)
        h_w[i] = static_cast<int8_t>(((i * 37 + 11) % 255) - 127);
    for (size_t i = 0; i < h_ws.size(); ++i)
        h_ws[i] = f32_to_fp16_rn(0.0008f + 0.0001f * float((i * 7) % 13));
    std::vector<int32_t> h_idx(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) h_idx[static_cast<size_t>(m)] = m % E;

    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dx = alloc_copy(h_x.data(), h_x.size() * 4);
    void* dwn = alloc_copy(h_wn.data(), h_wn.size() * 2);
    void* dw = alloc_copy(h_w.data(), h_w.size());
    void* dws = alloc_copy(h_ws.data(), h_ws.size() * 2);
    void* didx = alloc_copy(h_idx.data(), h_idx.size() * 4);
    void* dact_f = nullptr; void* dy_f = nullptr;
    void* dact_u = nullptr; void* dy_u = nullptr;
    const size_t act_bytes = static_cast<size_t>(M) * I * 2;
    const size_t y_bytes = static_cast<size_t>(M) * H * 2;
    CHECK(hipMalloc(&dact_f, act_bytes) == hipSuccess);
    CHECK(hipMalloc(&dy_f, y_bytes) == hipSuccess);
    CHECK(hipMalloc(&dact_u, act_bytes) == hipSuccess);
    CHECK(hipMalloc(&dy_u, y_bytes) == hipSuccess);

    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);

    Graph g_f;
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t tx = 0, twn = 0, tw = 0, tws = 0, tidx = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {M, H}), tx).is_ok());
        CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {H}), twn).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::INT8, {E, N2, H}), tw).is_ok());
        CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {E, N2}), tws).is_ok());
        CHECK(gb.add_input("idx", TensorDesc::make_dense(DType::INT32, {M}), tidx).is_ok());
        AttrMap fq; fq.set("eps", 1e-5);
        std::vector<uint32_t> nqo;
        CHECK(gb.add_node("core", "rmsnorm_mixed_quant_a8_out", {tx, twn}, 3, fq, {}, nqo).is_ok());
        std::vector<uint32_t> ao;
        CHECK(gb.add_node("core", "moe_gu_i8_preq", {nqo[1], nqo[2], tw, tws, tidx}, 1, AttrMap{}, {}, ao).is_ok());
        CHECK(gb.mark_output(ao[0], "act").is_ok());
        CHECK(gb.mark_output(nqo[0], "y").is_ok());
        CHECK(gb.finalize(g_f).is_ok());
    }
    Executable exec_f; CHECK(Executable::compile(g_f, opset, kernels, opts, exec_f).is_ok());
    CHECK(exec_f.dump().find("flydsl_rmsnorm_mixed_quant_a8_out_bf16") != std::string::npos);
    CHECK(exec_f.dump().find("flydsl_moe_gu_i8_preq_bf16") != std::string::npos);
    Bindings bf(exec_f);
    CHECK(bf.set_input(0, dx).is_ok());
    CHECK(bf.set_input(1, dwn).is_ok());
    CHECK(bf.set_input(2, dw).is_ok());
    CHECK(bf.set_input(3, dws).is_ok());
    CHECK(bf.set_input(4, didx).is_ok());
    CHECK(bf.set_output(0, dact_f).is_ok());
    CHECK(bf.set_output(1, dy_f).is_ok());
    CHECK(exec_f.capture(bf, s).is_ok());
    CHECK(exec_f.run(bf, s).is_ok());

    Graph g_u;
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t tx = 0, twn = 0, tw = 0, tws = 0, tidx = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::FP32, {M, H}), tx).is_ok());
        CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {H}), twn).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::INT8, {E, N2, H}), tw).is_ok());
        CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {E, N2}), tws).is_ok());
        CHECK(gb.add_input("idx", TensorDesc::make_dense(DType::INT32, {M}), tidx).is_ok());
        AttrMap na; na.set("eps", 1e-5);
        std::vector<uint32_t> yo;
        CHECK(gb.add_node("core", "rmsnorm_mixed", {tx, twn}, 1, na, {}, yo).is_ok());
        std::vector<uint32_t> ao;
        CHECK(gb.add_node("core", "moe_gu_i8", {yo[0], tw, tws, tidx}, 1, AttrMap{}, {}, ao).is_ok());
        CHECK(gb.mark_output(ao[0], "act").is_ok());
        CHECK(gb.mark_output(yo[0], "y").is_ok());
        CHECK(gb.finalize(g_u).is_ok());
    }
    Executable exec_u; CHECK(Executable::compile(g_u, opset, kernels, opts, exec_u).is_ok());
    Bindings bu(exec_u);
    CHECK(bu.set_input(0, dx).is_ok());
    CHECK(bu.set_input(1, dwn).is_ok());
    CHECK(bu.set_input(2, dw).is_ok());
    CHECK(bu.set_input(3, dws).is_ok());
    CHECK(bu.set_input(4, didx).is_ok());
    CHECK(bu.set_output(0, dact_u).is_ok());
    CHECK(bu.set_output(1, dy_u).is_ok());
    CHECK(exec_u.capture(bu, s).is_ok());
    CHECK(exec_u.run(bu, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    std::vector<uint16_t> ayf(static_cast<size_t>(M) * I), ayu(static_cast<size_t>(M) * I);
    std::vector<uint16_t> nyf(static_cast<size_t>(M) * H), nyu(static_cast<size_t>(M) * H);
    CHECK(hipMemcpy(ayf.data(), dact_f, act_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(ayu.data(), dact_u, act_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(nyf.data(), dy_f, y_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(nyu.data(), dy_u, y_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    size_t y_diff = 0, a_diff = 0;
    double a_max = 0.0;
    for (size_t i = 0; i < nyf.size(); ++i) {
        if (nyf[i] != nyu[i]) ++y_diff;
    }
    for (size_t i = 0; i < ayf.size(); ++i) {
        if (ayf[i] != ayu[i]) ++a_diff;
        a_max = std::max(a_max, static_cast<double>(std::fabs(bf16_to_f32(ayf[i]))));
    }
    std::fprintf(stderr, "  [norm_out+moe_gu_preq M=%d H=%d I=%d] y_diff=%zu act_diff=%zu act_max=%.4f\n",
                 M, H, I, y_diff, a_diff, a_max);
    CHECK(y_diff == 0);
    CHECK(a_diff == 0);
    CHECK(a_max > 1e-4);

    (void)hipStreamDestroy(s);
    for (void* p : {dx, dwn, dw, dws, didx, dact_f, dy_f, dact_u, dy_u}) (void)hipFree(p);
}

void run_moe_down_i8_case(const OpsetRegistry& opset, const KernelRegistry& kernels,
                          int M, int H, int I, int E) {
    std::vector<uint16_t> h_act(static_cast<size_t>(M) * I);
    for (size_t i = 0; i < h_act.size(); ++i)
        h_act[i] = f32_to_bf16_rn(std::sin(float(i * 17 + 3) * 0.053f) * 1.1f);
    std::vector<int8_t> h_w(static_cast<size_t>(E) * H * I);
    std::vector<uint16_t> h_ws(static_cast<size_t>(E) * H);
    for (size_t i = 0; i < h_w.size(); ++i)
        h_w[i] = static_cast<int8_t>(((i * 29 + 7) % 255) - 127);
    for (size_t i = 0; i < h_ws.size(); ++i)
        h_ws[i] = f32_to_fp16_rn(0.0007f + 0.0001f * float((i * 5) % 11));
    std::vector<int32_t> h_idx(static_cast<size_t>(M));
    std::vector<float> h_wt(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        h_idx[static_cast<size_t>(m)] = m % E;
        h_wt[static_cast<size_t>(m)] = 0.5f + 0.25f * float(m);
    }

    std::vector<float> h_ref(static_cast<size_t>(M) * H, 0.0f);
    std::vector<int32_t> q(static_cast<size_t>(I));
    for (int m = 0; m < M; ++m) {
        const int e = std::max(0, std::min(E - 1, h_idx[static_cast<size_t>(m)]));
        float amax = 0.0f;
        for (int k = 0; k < I; ++k)
            amax = std::max(amax, std::fabs(bf16_to_f32(h_act[static_cast<size_t>(m) * I + k])));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int k = 0; k < I; ++k)
            q[static_cast<size_t>(k)] = static_cast<int32_t>(
                roundeven_clamp_i8(bf16_to_f32(h_act[static_cast<size_t>(m) * I + k]) * inv));
        for (int n = 0; n < H; ++n) {
            int64_t acc = 0;
            const size_t wbase = (static_cast<size_t>(e) * H + static_cast<size_t>(n)) * static_cast<size_t>(I);
            for (int k = 0; k < I; ++k)
                acc += static_cast<int64_t>(q[static_cast<size_t>(k)]) *
                       static_cast<int64_t>(h_w[wbase + static_cast<size_t>(k)]);
            const float tot = static_cast<float>(static_cast<int32_t>(acc));
            const float val = ((tot * sc) * fp16_to_f32(h_ws[static_cast<size_t>(e) * H + n])) *
                              h_wt[static_cast<size_t>(m)];
            h_ref[static_cast<size_t>(m) * H + n] = val;
        }
    }

    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dact = alloc_copy(h_act.data(), h_act.size() * 2);
    void* dw = alloc_copy(h_w.data(), h_w.size());
    void* dws = alloc_copy(h_ws.data(), h_ws.size() * 2);
    void* didx = alloc_copy(h_idx.data(), h_idx.size() * 4);
    void* dwt = alloc_copy(h_wt.data(), h_wt.size() * 4);
    void* dy = nullptr;
    CHECK(hipMalloc(&dy, static_cast<size_t>(M) * H * 2) == hipSuccess);

    Graph g;
    {
        GraphBuilder gb(opset, "core", 2);
        uint32_t ta = 0, tw = 0, tws = 0, ti = 0, twt = 0;
        CHECK(gb.add_input("act", TensorDesc::make_dense(DType::BF16, {M, I}), ta).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::INT8, {E, H, I}), tw).is_ok());
        CHECK(gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {E, H}), tws).is_ok());
        CHECK(gb.add_input("idx", TensorDesc::make_dense(DType::INT32, {M}), ti).is_ok());
        CHECK(gb.add_input("weight", TensorDesc::make_dense(DType::FP32, {M}), twt).is_ok());
        std::vector<uint32_t> yo;
        CHECK(gb.add_node("core", "moe_down_i8", {ta, tw, tws, ti, twt}, 1, AttrMap{}, {}, yo).is_ok());
        CHECK(gb.mark_output(yo[0], "y").is_ok());
        CHECK(gb.finalize(g).is_ok());
    }
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    CHECK(exec.dump().find("flydsl_moe_down_i8_bf16") != std::string::npos);
    Bindings b(exec);
    CHECK(b.set_input(0, dact).is_ok());
    CHECK(b.set_input(1, dw).is_ok());
    CHECK(b.set_input(2, dws).is_ok());
    CHECK(b.set_input(3, didx).is_ok());
    CHECK(b.set_input(4, dwt).is_ok());
    CHECK(b.set_output(0, dy).is_ok());
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);
    CHECK(exec.capture(b, s).is_ok());
    CHECK(exec.run(b, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    std::vector<uint16_t> hy(static_cast<size_t>(M) * H);
    CHECK(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, nb2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < hy.size(); ++i) {
        const double got = bf16_to_f32(hy[i]);
        const double ref_f = bf16_to_f32(f32_to_bf16_rn(h_ref[i]));
        const double d = got - ref_f;
        err2 += d * d;
        nb2 += ref_f * ref_f;
        max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = std::sqrt(err2 / (nb2 + 1e-12));
    std::fprintf(stderr, "  [moe_down_i8 M=%d H=%d I=%d] relL2=%.7f max_abs=%.7f\n",
                 M, H, I, rel, max_abs);
    CHECK(rel < 0.002);
    CHECK(max_abs < 0.05);

    (void)hipStreamDestroy(s);
    for (void* p : {dact, dw, dws, didx, dwt, dy}) (void)hipFree(p);
}

void run_gu_silu_case(const OpsetRegistry& opset, const KernelRegistry& kernels, int M, int N, int K) {
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = f32_to_bf16_rn(std::sin(float(i * 17 + 9) * 0.029f) * 1.2f);
    std::vector<int8_t> wg(size_t(N) * K), wu(size_t(N) * K);
    std::vector<uint16_t> wsg(N), wsu(N);
    for (int n = 0; n < N; ++n) {
        wsg[n] = f32_to_fp16_rn(0.012f + 0.001f * float(n % 9));
        wsu[n] = f32_to_fp16_rn(0.010f + 0.002f * float(n % 7));
        for (int k = 0; k < K; ++k) {
            wg[size_t(n) * K + k] = static_cast<int8_t>(((n * 23 + k * 11 + 3) % 255) - 127);
            wu[size_t(n) * K + k] = static_cast<int8_t>(((n * 19 + k * 31 + 17) % 255) - 127);
        }
    }
    std::vector<float> xq_deq(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(h_x[m * K + k])));
        float sc = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int k = 0; k < K; ++k)
            xq_deq[m * K + k] = float(roundeven_clamp_i8(bf16_to_f32(h_x[m * K + k]) * inv)) * sc;
    }
    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dx = alloc_copy(h_x.data(), h_x.size() * 2);
    void* dwg = alloc_copy(wg.data(), wg.size()); void* dwsg = alloc_copy(wsg.data(), wsg.size() * 2);
    void* dwu = alloc_copy(wu.data(), wu.size()); void* dwsu = alloc_copy(wsu.data(), wsu.size() * 2);
    void* dy = nullptr; CHECK(hipMalloc(&dy, size_t(M) * N * 2) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx=0, tg=0, tsg=0, tu=0, tsu=0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx).is_ok());
    CHECK(gb.add_input("wg", TensorDesc::make_dense(DType::INT8, {N, K}), tg).is_ok());
    CHECK(gb.add_input("wsg", TensorDesc::make_dense(DType::FP16, {N}), tsg).is_ok());
    CHECK(gb.add_input("wu", TensorDesc::make_dense(DType::INT8, {N, K}), tu).is_ok());
    CHECK(gb.add_input("wsu", TensorDesc::make_dense(DType::FP16, {N}), tsu).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "linear_i8_w8a8_gu_silu", {tx, tg, tsg, tu, tsu}, 1, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    CHECK(exec.dump().find("flydsl_linear_i8_w8a8_gu_silu_bf16") != std::string::npos);
    Bindings b(exec);
    CHECK(b.set_input(0, dx).is_ok());
    CHECK(b.set_input(1, dwg).is_ok()); CHECK(b.set_input(2, dwsg).is_ok());
    CHECK(b.set_input(3, dwu).is_ok()); CHECK(b.set_input(4, dwsu).is_ok());
    CHECK(b.set_output(0, dy).is_ok());
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);
    CHECK(exec.capture(b, s).is_ok());
    CHECK(exec.run(b, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    std::vector<uint16_t> hy(size_t(M) * N);
    CHECK(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    double dot = 0, na = 0, nb = 0, err2 = 0;
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
        double ag = 0, au = 0; float sg = fp16_to_f32(wsg[n]), su = fp16_to_f32(wsu[n]);
        for (int k = 0; k < K; ++k) {
            ag += double(xq_deq[m * K + k]) * double(wg[n * K + k]) * double(sg);
            au += double(xq_deq[m * K + k]) * double(wu[n * K + k]) * double(su);
        }
        double ref = (ag / (1.0 + std::exp(-ag))) * au;
        double got = bf16_to_f32(hy[m * N + n]), d = got - ref;
        err2 += d * d; dot += got * ref; na += got * got; nb += ref * ref;
    }
    double rel = std::sqrt(err2) / (std::sqrt(nb) + 1e-12);
    double csim = dot / (std::sqrt(na * nb) + 1e-12);
    std::fprintf(stderr, "  [gu_silu M=%d N=%d K=%d] relL2=%.6f cos=%.7f\n", M, N, K, rel, csim);
    CHECK(rel < 0.01); CHECK(csim > 0.9999);
    (void)hipStreamDestroy(s);
    for (void* p : {dx, dwg, dwsg, dwu, dwsu, dy}) (void)hipFree(p);
}

void run_markov_chain_case(const OpsetRegistry& opset, const KernelRegistry& kernels,
                           int B, int V, int32_t anchor, bool force_tie = false) {
    const int K = 256;
    std::vector<uint16_t> w1(size_t(V) * K), ws2(V), base(size_t(B) * V);
    std::vector<int8_t> w2(size_t(V) * K);
    for (size_t i = 0; i < w1.size(); ++i)
        w1[i] = f32_to_bf16_rn(std::sin(float((i * 7 + 3) % 997) * 0.017f) * 0.5f);
    for (int n = 0; n < V; ++n) {
        ws2[n] = f32_to_fp16_rn(force_tie ? 0.0f : (0.01f + 0.001f * float(n % 9)));
        for (int k = 0; k < K; ++k)
            w2[size_t(n) * K + k] = static_cast<int8_t>(((n * 17 + k * 13 + 5) % 255) - 127);
    }
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < V; ++n) {
            base[size_t(b) * V + n] = force_tie
                ? f32_to_bf16_rn((n == 17 || n == 99) ? 5.0f : 1.0f)
                : f32_to_bf16_rn(std::sin(float((n * 3 + b * 19) % 503) * 0.05f) * 5.0f +
                                 ((n == (123 + b * 17777) % V) ? 8.0f : 0.0f));
        }
    }
    std::vector<int32_t> ref_tok(B);
    int32_t prev = anchor;
    for (int b = 0; b < B; ++b) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(w1[size_t(prev) * K + k])));
        float sc = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        std::vector<int8_t> xq(K);
        for (int k = 0; k < K; ++k) xq[k] = roundeven_clamp_i8(bf16_to_f32(w1[size_t(prev) * K + k]) * inv);
        int32_t best = 0;
        float best_v = -3.4e38f;
        for (int n = 0; n < V; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += int32_t(xq[k]) * int32_t(w2[size_t(n) * K + k]);
            float bias = bf16_to_f32(f32_to_bf16_rn(float(acc) * sc * fp16_to_f32(ws2[n])));
            float val = bf16_to_f32(f32_to_bf16_rn(bias + bf16_to_f32(base[size_t(b) * V + n])));
            if (val > best_v) { best_v = val; best = n; }
        }
        ref_tok[b] = best;
        prev = best;
    }

    auto alloc_copy = [](const void* src, size_t bytes) {
        void* p = nullptr;
        CHECK(hipMalloc(&p, bytes) == hipSuccess);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* dp = alloc_copy(&anchor, sizeof(int32_t));
    void* db = alloc_copy(base.data(), base.size() * 2);
    void* dw1 = alloc_copy(w1.data(), w1.size() * 2);
    void* dw2 = alloc_copy(w2.data(), w2.size());
    void* dws = alloc_copy(ws2.data(), ws2.size() * 2);
    void* dout = nullptr;
    CHECK(hipMalloc(&dout, size_t(B) * sizeof(int32_t)) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tp=0, tb=0, t1=0, t2=0, ts=0;
    CHECK(gb.add_input("prev_id", TensorDesc::make_dense(DType::INT32, {1}), tp).is_ok());
    CHECK(gb.add_input("base_logits", TensorDesc::make_dense(DType::BF16, {B, V}), tb).is_ok());
    CHECK(gb.add_input("w1", TensorDesc::make_dense(DType::BF16, {V, K}), t1).is_ok());
    CHECK(gb.add_input("w2", TensorDesc::make_dense(DType::INT8, {V, K}), t2).is_ok());
    CHECK(gb.add_input("ws2", TensorDesc::make_dense(DType::FP16, {V}), ts).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "markov_i8_w8a8_chain", {tp, tb, t1, t2, ts}, 1, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "draft_tokens").is_ok());
    Graph g; CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    CHECK(exec.dump().find("flydsl_markov_i8_w8a8_chain_bf16") != std::string::npos);
    Bindings bd(exec);
    CHECK(bd.set_input(0, dp).is_ok());
    CHECK(bd.set_input(1, db).is_ok());
    CHECK(bd.set_input(2, dw1).is_ok());
    CHECK(bd.set_input(3, dw2).is_ok());
    CHECK(bd.set_input(4, dws).is_ok());
    CHECK(bd.set_output(0, dout).is_ok());
    hipStream_t s = nullptr; CHECK(hipStreamCreate(&s) == hipSuccess);
    CHECK(exec.capture(bd, s).is_ok());
    CHECK(exec.run(bd, s).is_ok());
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    std::vector<int32_t> got(B);
    CHECK(hipMemcpy(got.data(), dout, size_t(B) * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
    int mismatches = 0;
    for (int b = 0; b < B; ++b) if (got[b] != ref_tok[b]) ++mismatches;
    std::fprintf(stderr, "  [markov_chain B=%d V=%d tie=%d] mismatches=%d/%d\n", B, V, force_tie ? 1 : 0, mismatches, B);
    CHECK(mismatches == 0);
    if (force_tie) CHECK(got[0] == 17);
    // Confirm input prev_id was not mutated.
    int32_t prev_after = -1;
    CHECK(hipMemcpy(&prev_after, dp, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(prev_after == anchor);
    (void)hipStreamDestroy(s);
    for (void* p : {dp, db, dw1, dw2, dws, dout}) (void)hipFree(p);
}

} // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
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
    if (!register_core_opset_v1(opset) || !register_core_opset_v2(opset)) return 1;
    KernelRegistry kernels;
    if (Status st = register_flydsl_kernels_gfx1201(opset, kernels); !st) {
        std::fprintf(stderr, "register kernels failed: %s\n", st.message.c_str());
        return 1;
    }
    kernels.init_modules();

    run_case(opset, kernels, 1, 2048, 2048);   // decode projection (m1)
    run_case(opset, kernels, 1, 256, 2048);    // K/V projection (m1)
    run_case(opset, kernels, 1, 1027, 256);    // small-K odd N (sk8)
    run_case(opset, kernels, 1, 129, 128);     // min K odd N (m1 tail)
    run_case(opset, kernels, 3, 129, 256);     // odd M, odd N, small W (mt8_u2 tail)
    run_case(opset, kernels, 7, 256, 2048);    // DSpark K/V M=7 (mt8_u2)
    run_case(opset, kernels, 7, 2048, 2048);   // DSpark draft block M=7 (mt8)
    run_case(opset, kernels, 7, 8192, 2048);   // gate/up M=7 (mt8)
    run_case(opset, kernels, 8, 2048, 2048);   // DSpark fc_m8 (mt8)
    run_case(opset, kernels, 9, 129, 2048);    // multi-tile M, odd N (mt8)
    run_case(opset, kernels, 1, 2048, 8192);   // down projection K=8192 (m1)
    run_case(opset, kernels, 1, 2048, 4096);   // o_proj decode (reg32 quant + coalesced gemv)
    run_case(opset, kernels, 1, 2048, 512);    // shared expert down decode (reg4 + coalesced gemv)
    run_case(opset, kernels, 4, 256, 256);     // markov_w2 style small K (mt8_u2)
    run_case(opset, kernels, 16, 512, 512);    // larger M sanity (wmma_s)
    run_case(opset, kernels, 17, 129, 256);    // odd M, odd N tail (wmma_s)
    run_case(opset, kernels, 64, 256, 2048);   // aligned tile (wmma_s)
    run_case(opset, kernels, 128, 257, 128);   // k_tiles=1 odd N tail (wmma_s)
    run_case(opset, kernels, 128, 2048, 4096); // prefill o_proj shape (wmma_s)
    run_case(opset, kernels, 769, 4099, 256);  // large-tile wmma odd M/N tail (128x256x64 kp128_fnf)
    run_case(opset, kernels, 1024, 4096, 256); // large-tile wmma aligned (128x256x64 kp128_fnf)

    run_qkv4_case(opset, kernels);
    run_norm_qkv4_case(opset, kernels, 256, 0);
    run_norm_qkv4_case(opset, kernels, 2048, 128);
    run_norm_moe_gu_case(opset, kernels, 1, 256, 128, 2);
    run_norm_moe_gu_case(opset, kernels, 2, 256, 128, 2);
    run_norm_moe_gu_case(opset, kernels, 128, 256, 128, 2);
    run_norm_moe_gu_case(opset, kernels, 130, 256, 128, 3);
    run_moe_down_i8_case(opset, kernels, 1, 64, 256, 2);
    run_moe_down_i8_case(opset, kernels, 2, 64, 256, 2);
    run_moe_down_i8_case(opset, kernels, 1, 64, 4224, 2);
    run_moe_down_i8_case(opset, kernels, 128, 256, 256, 2);
    run_moe_down_i8_case(opset, kernels, 130, 256, 256, 3);
    run_qkv_case(opset, kernels, 7, 4096, 256, 256, 2048);
    run_qkv_case(opset, kernels, 128, 4096, 256, 256, 2048);
    run_qkv_case(opset, kernels, 17, 129, 65, 33, 128);
    run_qkv_case(opset, kernels, 768, 4096, 256, 256, 256);
    run_qkv_case(opset, kernels, 1, 129, 65, 33, 256);
    run_qkv_case(opset, kernels, 9, 130, 66, 67, 512);
    run_gu_silu_case(opset, kernels, 7, 1024, 2048);
    run_gu_silu_case(opset, kernels, 1, 129, 256);
    run_gu_silu_case(opset, kernels, 9, 257, 512);

    run_markov_chain_case(opset, kernels, 7, 130560, 42);
    run_markov_chain_case(opset, kernels, 1, 129, 11);
    run_markov_chain_case(opset, kernels, 3, 257, 5, true);

    kernels.unload_modules();
    TEST_MAIN_END();
}
