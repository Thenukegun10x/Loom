#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

int select_gfx1201() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            if (std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) return i;
        }
    }
    return 0;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-18));
}

float max_abs(const std::vector<float>& got, const std::vector<float>& ref) {
    float mx = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::fabs(got[i] - ref[i]));
    }
    return mx;
}

void conv1d_ref(
    int M, int C,
    const std::vector<uint16_t>& x_b,
    const std::vector<uint16_t>& w_b,
    const std::vector<int32_t>& pos,
    std::vector<uint16_t>& state_b,
    std::vector<float>& y_ref) {
    y_ref.assign(static_cast<size_t>(M) * C, 0.0f);
    for (int c = 0; c < C; ++c) {
        float s0 = bf16_to_f32(state_b[c]);
        float s1 = bf16_to_f32(state_b[C + c]);
        float s2 = bf16_to_f32(state_b[2 * C + c]);
        float w0 = bf16_to_f32(w_b[c * 4 + 0]);
        float w1 = bf16_to_f32(w_b[c * 4 + 1]);
        float w2 = bf16_to_f32(w_b[c * 4 + 2]);
        float w3 = bf16_to_f32(w_b[c * 4 + 3]);
        for (int m = 0; m < M; ++m) {
            if (pos[m] >= 0) {
                float xv = bf16_to_f32(x_b[static_cast<size_t>(m) * C + c]);
                float cv = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
                y_ref[static_cast<size_t>(m) * C + c] = silu_f32(cv);
                s0 = s1;
                s1 = s2;
                s2 = xv;
            } else {
                y_ref[static_cast<size_t>(m) * C + c] = 0.0f;
            }
        }
        state_b[c] = f32_to_bf16_rn(s0);
        state_b[C + c] = f32_to_bf16_rn(s1);
        state_b[2 * C + c] = f32_to_bf16_rn(s2);
    }
}

void gated_rmsnorm_ref(
    int M, int D, int G, float eps, bool gate_before_norm,
    const std::vector<uint16_t>& x_b,
    const std::vector<uint16_t>& z_b,
    const std::vector<uint16_t>& w_b,
    std::vector<float>& y_ref) {
    y_ref.assign(static_cast<size_t>(M) * D, 0.0f);
    const int n_grp = D / G;
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < n_grp; ++g) {
            double ss = 0.0;
            for (int i = 0; i < G; ++i) {
                int d = g * G + i;
                float xv = bf16_to_f32(x_b[static_cast<size_t>(m) * D + d]);
                float zv = bf16_to_f32(z_b[static_cast<size_t>(m) * D + d]);
                float v = gate_before_norm ? (xv * silu_f32(zv)) : xv;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / G) + eps);
            for (int i = 0; i < G; ++i) {
                int d = g * G + i;
                float xv = bf16_to_f32(x_b[static_cast<size_t>(m) * D + d]);
                float zv = bf16_to_f32(z_b[static_cast<size_t>(m) * D + d]);
                float wv = bf16_to_f32(w_b[d]);
                y_ref[static_cast<size_t>(m) * D + d] = xv * silu_f32(zv) * inv * wv;
            }
        }
    }
}

template <typename T>
T* hip_alloc_copy(const std::vector<T>& v) {
    T* p = nullptr;
    const size_t bytes = std::max<size_t>(1, v.size()) * sizeof(T);
    CHECK(hipMalloc(&p, bytes) == hipSuccess);
    if (!v.empty()) {
        CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
    }
    return p;
}

std::vector<float> hip_download_bf16(const void* d, size_t n) {
    std::vector<uint16_t> b(n);
    CHECK(hipMemcpy(b.data(), d, n * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = bf16_to_f32(b[i]);
    return f;
}

void bench_exec(Executable& exec, Bindings& bind, hipStream_t stream, double& ev_us, double& wall_us) {
    for (int i = 0; i < 10; ++i) CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    hipEvent_t e0{}, e1{};
    CHECK(hipEventCreate(&e0) == hipSuccess);
    CHECK(hipEventCreate(&e1) == hipSuccess);
    constexpr int kReps = 50;
    auto t0 = std::chrono::steady_clock::now();
    CHECK(hipEventRecord(e0, stream) == hipSuccess);
    for (int i = 0; i < kReps; ++i) CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipEventRecord(e1, stream) == hipSuccess);
    CHECK(hipEventSynchronize(e1) == hipSuccess);
    auto t1 = std::chrono::steady_clock::now();
    float ms = 0.0f;
    CHECK(hipEventElapsedTime(&ms, e0, e1) == hipSuccess);
    ev_us = (ms * 1000.0) / kReps;
    wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kReps;
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
}

void test_conv1d_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    const char* label,
    int M, int C,
    const std::vector<int32_t>& pos,
    bool bench,
    uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> x(static_cast<size_t>(M) * C), w(static_cast<size_t>(C) * 4), st0(static_cast<size_t>(3) * C);
    for (auto& v : x) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : w) v = f32_to_bf16_rn(dist(rng) * 0.5f);
    for (auto& v : st0) v = f32_to_bf16_rn(dist(rng));

    std::vector<uint16_t> st_ref = st0;
    std::vector<float> y_ref;
    conv1d_ref(M, C, x, w, pos, st_ref, y_ref);
    std::vector<float> st_ref_f(st_ref.size());
    for (size_t i = 0; i < st_ref.size(); ++i) st_ref_f[i] = bf16_to_f32(st_ref[i]);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, tw = 0, ts = 0, tp = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, C}), tx).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_dense(DType::BF16, {C, 1, 4}), tw).is_ok());
    CHECK(gb.add_input("st", TensorDesc::make_dense(DType::BF16, {3, C}), ts).is_ok());
    CHECK(gb.add_input("pos", TensorDesc::make_dense(DType::INT32, {M}), tp).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "dory2_conv1d_silu", {tx, tw, ts, tp}, 1, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[conv1d %s] compile failed: %s\n", label, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dx = hip_alloc_copy(x);
    uint16_t* dw = hip_alloc_copy(w);
    uint16_t* ds = hip_alloc_copy(st0);
    int32_t* dp = hip_alloc_copy(pos);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, static_cast<size_t>(M) * C * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dx).is_ok());
    CHECK(bind.set_input(1, dw).is_ok());
    CHECK(bind.set_input(2, ds).is_ok());
    CHECK(bind.set_input(3, dp).is_ok());
    CHECK(bind.set_output(0, dy).is_ok());

    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto y_got = hip_download_bf16(dy, static_cast<size_t>(M) * C);
    auto st_got = hip_download_bf16(ds, static_cast<size_t>(3) * C);
    double y_rel = rel_l2(y_got, y_ref);
    double s_rel = rel_l2(st_got, st_ref_f);
    CHECK(y_rel < 1.5e-2);
    CHECK(s_rel < 1e-5);

    double ev_us = 0.0, wall_us = 0.0;
    if (bench) bench_exec(exec, bind, stream, ev_us, wall_us);

    const double bytes = (2.0 * M * C + 4.0 * C + 6.0 * C) * 2.0 + 4.0 * M;
    const double gbps = (ev_us > 0.0) ? (bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[conv1d %s M=%d C=%d] y_rel=%.3e st_rel=%.3e ev=%.2fus wall=%.2fus (%.1f GB/s)\n",
                label, M, C, y_rel, s_rel, ev_us, wall_us, gbps);

    (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(ds); (void)hipFree(dp); (void)hipFree(dy);
}

void test_conv1d_state_carry(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream) {
    constexpr int C = 11264;
    std::mt19937 rng(777u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> w(static_cast<size_t>(C) * 4), st_init(static_cast<size_t>(3) * C);
    for (auto& v : w) v = f32_to_bf16_rn(dist(rng) * 0.5f);
    for (auto& v : st_init) v = f32_to_bf16_rn(dist(rng));
    std::vector<uint16_t> x64(static_cast<size_t>(64) * C), x1a(C), x1b(C);
    for (auto& v : x64) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : x1a) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : x1b) v = f32_to_bf16_rn(dist(rng));

    std::vector<int32_t> p64(64), p1(1, 64), p1b(1, 65);
    for (int i = 0; i < 64; ++i) p64[i] = i;

    std::vector<uint16_t> st_ref = st_init;
    std::vector<float> y64_ref, y1a_ref, y1b_ref;
    conv1d_ref(64, C, x64, w, p64, st_ref, y64_ref);
    conv1d_ref(1, C, x1a, w, p1, st_ref, y1a_ref);
    conv1d_ref(1, C, x1b, w, p1b, st_ref, y1b_ref);

    uint16_t* dw = hip_alloc_copy(w);
    uint16_t* ds = hip_alloc_copy(st_init);
    auto run_step = [&](int M, const std::vector<uint16_t>& x, const std::vector<int32_t>& pos, const std::vector<float>& y_ref) {
        GraphBuilder gb(opset, "core", 2);
        uint32_t tx = 0, tw = 0, ts = 0, tp = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, C}), tx).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::BF16, {C, 1, 4}), tw).is_ok());
        CHECK(gb.add_input("st", TensorDesc::make_dense(DType::BF16, {3, C}), ts).is_ok());
        CHECK(gb.add_input("pos", TensorDesc::make_dense(DType::INT32, {M}), tp).is_ok());
        std::vector<uint32_t> outs;
        CHECK(gb.add_node("core", "dory2_conv1d_silu", {tx, tw, ts, tp}, 1, AttrMap{}, {}, outs).is_ok());
        CHECK(gb.mark_output(outs[0], "y").is_ok());
        Graph g;
        CHECK(gb.finalize(g).is_ok());
        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        uint16_t* dx = hip_alloc_copy(x);
        int32_t* dp = hip_alloc_copy(pos);
        uint16_t* dy = nullptr;
        CHECK(hipMalloc(&dy, static_cast<size_t>(M) * C * sizeof(uint16_t)) == hipSuccess);
        Bindings bind(exec);
        CHECK(bind.set_input(0, dx).is_ok());
        CHECK(bind.set_input(1, dw).is_ok());
        CHECK(bind.set_input(2, ds).is_ok());
        CHECK(bind.set_input(3, dp).is_ok());
        CHECK(bind.set_output(0, dy).is_ok());
        CHECK(exec.run(bind, stream).is_ok());
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto y_got = hip_download_bf16(dy, static_cast<size_t>(M) * C);
        double yr = rel_l2(y_got, y_ref);
        CHECK(yr < 1.5e-2);
        (void)hipFree(dx); (void)hipFree(dp); (void)hipFree(dy);
        return yr;
    };
    double r64 = run_step(64, x64, p64, y64_ref);
    double r1a = run_step(1, x1a, p1, y1a_ref);
    double r1b = run_step(1, x1b, p1b, y1b_ref);
    std::printf("[conv1d carry 64+1+1] rel=(%.3e, %.3e, %.3e)\n", r64, r1a, r1b);
    (void)hipFree(dw); (void)hipFree(ds);
}

void test_gated_rmsnorm_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    int M, int D, int G, bool gate_before_norm,
    bool bench, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.7f);
    std::vector<uint16_t> x(static_cast<size_t>(M) * D), z(static_cast<size_t>(M) * D), w(D);
    for (auto& v : x) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : z) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : w) v = f32_to_bf16_rn(0.5f + dist(rng) * 0.25f);

    const float eps = 1e-5f;
    std::vector<float> y_ref;
    gated_rmsnorm_ref(M, D, G, eps, gate_before_norm, x, z, w, y_ref);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, tz = 0, tw = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, D}), tx).is_ok());
    CHECK(gb.add_input("z", TensorDesc::make_dense(DType::BF16, {M, D}), tz).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_dense(DType::BF16, {D}), tw).is_ok());
    AttrMap attrs;
    attrs.set("eps", static_cast<double>(eps));
    attrs.set("group_size", static_cast<int64_t>(G));
    attrs.set("gate_before_norm", gate_before_norm);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "dory2_gated_rmsnorm", {tx, tz, tw}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[gated_rmsnorm M=%d G=%d] compile failed: %s\n", M, G, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dx = hip_alloc_copy(x);
    uint16_t* dz = hip_alloc_copy(z);
    uint16_t* dw = hip_alloc_copy(w);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, static_cast<size_t>(M) * D * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dx).is_ok());
    CHECK(bind.set_input(1, dz).is_ok());
    CHECK(bind.set_input(2, dw).is_ok());
    CHECK(bind.set_output(0, dy).is_ok());

    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto y_got = hip_download_bf16(dy, static_cast<size_t>(M) * D);
    double y_rel = rel_l2(y_got, y_ref);
    CHECK(y_rel < 1e-2);

    double ev_us = 0.0, wall_us = 0.0;
    if (bench) bench_exec(exec, bind, stream, ev_us, wall_us);

    const double bytes = (3.0 * M * D + D) * 2.0;
    const double gbps = (ev_us > 0.0) ? (bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[gated_rmsnorm M=%d D=%d G=%d gf=%d] rel=%.3e mx=%.3e ev=%.2fus wall=%.2fus (%.1f GB/s)\n",
                M, D, G, gate_before_norm ? 1 : 0, y_rel, max_abs(y_got, y_ref), ev_us, wall_us, gbps);

    (void)hipFree(dx); (void)hipFree(dz); (void)hipFree(dw); (void)hipFree(dy);
}

void test_relu2_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    int64_t N, bool bench, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        x[i] = f32_to_bf16_rn(dist(rng));
        float r = std::max(0.0f, bf16_to_f32(x[i]));
        y_ref[i] = r * r;
    }

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {N}), tx).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "relu2", {tx}, 1, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[relu2 N=%lld] compile failed: %s\n", static_cast<long long>(N), st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dx = hip_alloc_copy(x);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, static_cast<size_t>(N) * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dx).is_ok());
    CHECK(bind.set_output(0, dy).is_ok());

    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto y_got = hip_download_bf16(dy, static_cast<size_t>(N));
    double y_rel = rel_l2(y_got, y_ref);
    CHECK(y_rel < 5e-3);

    double ev_us = 0.0, wall_us = 0.0;
    if (bench) bench_exec(exec, bind, stream, ev_us, wall_us);

    const double bytes = 2.0 * N * 2.0;
    const double gbps = (ev_us > 0.0) ? (bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[relu2 N=%lld] rel=%.3e mx=%.3e ev=%.2fus wall=%.2fus (%.1f GB/s)\n",
                static_cast<long long>(N), y_rel, max_abs(y_got, y_ref), ev_us, wall_us, gbps);

    (void)hipFree(dx); (void)hipFree(dy);
}

void test_adaln_adapter_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream) {
    constexpr int D = 3072;
    constexpr int R = 256;
    constexpr float eps = 1e-5f;
    std::mt19937 rng(801u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::normal_distribution<float> wdist(0.0f, 0.04f);

    std::vector<uint16_t> x(D), wn(D), sc(D), be(D), wd(static_cast<size_t>(R) * D), ad(R), wu(static_cast<size_t>(D) * R);
    for (auto& v : x) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : wn) v = f32_to_bf16_rn(0.8f + wdist(rng));
    for (auto& v : sc) v = f32_to_bf16_rn(1.0f + wdist(rng));
    for (auto& v : be) v = f32_to_bf16_rn(wdist(rng));
    for (auto& v : wd) v = f32_to_bf16_rn(wdist(rng));
    for (auto& v : ad) v = f32_to_bf16_rn(0.3f + dist(rng) * 0.2f);
    for (auto& v : wu) v = f32_to_bf16_rn(wdist(rng));

    // Reference matching Dory2RMSNorm + AdaLN + gated low-rank adapter + residual.
    double ss = 0.0;
    for (int i = 0; i < D; ++i) {
        const float xf = bf16_to_f32(x[i]);
        ss += static_cast<double>(xf) * xf;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
    std::vector<float> ao(D);
    for (int i = 0; i < D; ++i) {
        const float n1 = bf16_to_f32(f32_to_bf16_rn(bf16_to_f32(x[i]) * inv_rms));
        const float n2 = bf16_to_f32(f32_to_bf16_rn(n1 * bf16_to_f32(wn[i])));
        ao[i] = bf16_to_f32(f32_to_bf16_rn(n2 * bf16_to_f32(sc[i]) + bf16_to_f32(be[i])));
    }
    std::vector<float> mg(R);
    for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        const size_t base = static_cast<size_t>(r) * D;
        for (int c = 0; c < D; ++c) acc += static_cast<double>(ao[c]) * bf16_to_f32(wd[base + c]);
        const float dn = bf16_to_f32(f32_to_bf16_rn(static_cast<float>(acc)));
        mg[r] = bf16_to_f32(f32_to_bf16_rn(dn * bf16_to_f32(ad[r])));
    }
    std::vector<float> y_ref(D);
    for (int o = 0; o < D; ++o) {
        double acc = 0.0;
        const size_t base = static_cast<size_t>(o) * R;
        for (int r = 0; r < R; ++r) acc += static_cast<double>(mg[r]) * bf16_to_f32(wu[base + r]);
        y_ref[o] = ao[o] + static_cast<float>(acc);
    }

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, twn = 0, tsc = 0, tbe = 0, twd = 0, tad = 0, twu = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {1, D}), tx).is_ok());
    CHECK(gb.add_input("wn", TensorDesc::make_dense(DType::BF16, {D}), twn).is_ok());
    CHECK(gb.add_input("sc", TensorDesc::make_dense(DType::BF16, {D}), tsc).is_ok());
    CHECK(gb.add_input("be", TensorDesc::make_dense(DType::BF16, {D}), tbe).is_ok());
    CHECK(gb.add_input("wd", TensorDesc::make_dense(DType::BF16, {R, D}), twd).is_ok());
    CHECK(gb.add_input("ad", TensorDesc::make_dense(DType::BF16, {R}), tad).is_ok());
    CHECK(gb.add_input("wu", TensorDesc::make_dense(DType::BF16, {D, R}), twu).is_ok());
    AttrMap attrs;
    attrs.set("eps", static_cast<double>(eps));
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "dory2_adaln_adapter", {tx, twn, tsc, tbe, twd, tad, twu}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[adaln_adapter] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dx = hip_alloc_copy(x);
    uint16_t* dwn = hip_alloc_copy(wn);
    uint16_t* dsc = hip_alloc_copy(sc);
    uint16_t* dbe = hip_alloc_copy(be);
    uint16_t* dwd = hip_alloc_copy(wd);
    uint16_t* dad = hip_alloc_copy(ad);
    uint16_t* dwu = hip_alloc_copy(wu);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, static_cast<size_t>(D) * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dx).is_ok());
    CHECK(bind.set_input(1, dwn).is_ok());
    CHECK(bind.set_input(2, dsc).is_ok());
    CHECK(bind.set_input(3, dbe).is_ok());
    CHECK(bind.set_input(4, dwd).is_ok());
    CHECK(bind.set_input(5, dad).is_ok());
    CHECK(bind.set_input(6, dwu).is_ok());
    CHECK(bind.set_output(0, dy).is_ok());

    // Stress-test 200 consecutive back-to-back launches (verifies race-free barrier generation reset).
    for (int i = 0; i < 200; ++i) {
        CHECK(exec.run(bind, stream).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto y_got = hip_download_bf16(dy, D);
    double y_rel = rel_l2(y_got, y_ref);
    double y_mx = max_abs(y_got, y_ref);
    CHECK(y_rel < 1e-2);

    double ev_us = 0.0, wall_us = 0.0;
    bench_exec(exec, bind, stream, ev_us, wall_us);
    const double bytes = (2.0 * R * D + 5.0 * D + R) * 2.0; // ~3.18 MB (weights L2-warm in bench loop)
    const double gbps = (ev_us > 0.0) ? (bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[adaln_adapter M=1 D=3072 R=256] rel=%.3e mx=%.3e ev=%.2fus wall=%.2fus (%.1f GB/s)\n",
                y_rel, y_mx, ev_us, wall_us, gbps);

    (void)hipFree(dx); (void)hipFree(dwn); (void)hipFree(dsc); (void)hipFree(dbe);
    (void)hipFree(dwd); (void)hipFree(dad); (void)hipFree(dwu); (void)hipFree(dy);
}

void test_adapter_epilogue_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    int M,
    uint32_t seed) {
    constexpr int D = 3072;
    constexpr int R = 256;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::normal_distribution<float> wdist(0.0f, 0.04f);

    std::vector<uint16_t> ao(static_cast<size_t>(M) * D), wd(static_cast<size_t>(R) * D), ad(R);
    std::vector<uint16_t> wu(static_cast<size_t>(D) * R);
    for (auto& v : ao) v = f32_to_bf16_rn(dist(rng));
    for (auto& v : wd) v = f32_to_bf16_rn(wdist(rng));
    for (auto& v : ad) v = f32_to_bf16_rn(0.3f + dist(rng) * 0.2f);
    for (auto& v : wu) v = f32_to_bf16_rn(wdist(rng));

    // Reference: down BF16 matmul -> BF16 gate multiply -> up BF16 matmul -> BF16 residual add.
    std::vector<float> mg_ref(static_cast<size_t>(M) * R);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            const size_t wb = static_cast<size_t>(r) * D;
            const size_t ab = static_cast<size_t>(m) * D;
            for (int c = 0; c < D; ++c) acc += static_cast<double>(bf16_to_f32(ao[ab + c])) * bf16_to_f32(wd[wb + c]);
            const float dn = bf16_to_f32(f32_to_bf16_rn(static_cast<float>(acc)));
            mg_ref[static_cast<size_t>(m) * R + r] = bf16_to_f32(f32_to_bf16_rn(dn * bf16_to_f32(ad[r])));
        }
    }
    std::vector<float> y_ref(static_cast<size_t>(M) * D);
    for (int m = 0; m < M; ++m) {
        for (int o = 0; o < D; ++o) {
            double acc = 0.0;
            const size_t wb = static_cast<size_t>(o) * R;
            const size_t mb = static_cast<size_t>(m) * R;
            for (int r = 0; r < R; ++r) acc += static_cast<double>(mg_ref[mb + r]) * bf16_to_f32(wu[wb + r]);
            const float up = bf16_to_f32(f32_to_bf16_rn(static_cast<float>(acc)));
            y_ref[static_cast<size_t>(m) * D + o] = bf16_to_f32(f32_to_bf16_rn(bf16_to_f32(ao[static_cast<size_t>(m) * D + o]) + up));
        }
    }

    GraphBuilder gb(opset, "core", 2);
    uint32_t tao = 0, twd = 0, tad = 0, twu = 0;
    CHECK(gb.add_input("ao", TensorDesc::make_dense(DType::BF16, {M, D}), tao).is_ok());
    CHECK(gb.add_input("wd", TensorDesc::make_dense(DType::BF16, {R, D}), twd).is_ok());
    CHECK(gb.add_input("ad", TensorDesc::make_dense(DType::BF16, {R}), tad).is_ok());
    CHECK(gb.add_input("wu", TensorDesc::make_dense(DType::BF16, {D, R}), twu).is_ok());
    AttrMap attrs; attrs.set("trans_b", true);
    std::vector<uint32_t> dn, y;
    CHECK(gb.add_node("core", "dory2_adapter_down", {tao, twd, tad}, 1, attrs, {}, dn).is_ok());
    CHECK(gb.add_node("core", "dory2_adapter_up", {dn[0], twu, tao}, 1, attrs, {}, y).is_ok());
    CHECK(gb.mark_output(y[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[adapter_epilogue M=%d] compile failed: %s\n", M, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dao = hip_alloc_copy(ao);
    uint16_t* dwd = hip_alloc_copy(wd);
    uint16_t* dad = hip_alloc_copy(ad);
    uint16_t* dwu = hip_alloc_copy(wu);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, static_cast<size_t>(M) * D * sizeof(uint16_t)) == hipSuccess);
    Bindings bind(exec);
    CHECK(bind.set_input(0, dao).is_ok() && bind.set_input(1, dwd).is_ok() &&
          bind.set_input(2, dad).is_ok() && bind.set_input(3, dwu).is_ok() &&
          bind.set_output(0, dy).is_ok());
    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto y_got = hip_download_bf16(dy, static_cast<size_t>(M) * D);
    const double y_rel = rel_l2(y_got, y_ref);
    const float y_mx = max_abs(y_got, y_ref);
    std::printf("[adapter_epilogue M=%d] rel=%.3e mx=%.3e\n", M, y_rel, y_mx);
    CHECK(y_rel < 5e-3);

    (void)hipFree(dao); (void)hipFree(dwd); (void)hipFree(dad); (void)hipFree(dwu); (void)hipFree(dy);
}

float fmix32_sign_flip_f32(float v, uint32_t k, uint32_t seed) {
    uint32_t x = seed ^ (k * 0x9E3779B1u);
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x = x ^ (x >> 16);
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits ^= ((x & 1u) << 31);
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

void relu2_rwht_quant_a8_ref(
    int M, int rot_block, int32_t rot_seed,
    const std::vector<uint16_t>& x_b,
    std::vector<int8_t>& xq_ref,
    std::vector<float>& xs_ref) {
    constexpr int K = 12288;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    xq_ref.assign(static_cast<size_t>(M) * K, 0);
    xs_ref.assign(static_cast<size_t>(M), 0.0f);
    std::vector<float> row(K);
    for (int m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float r = std::max(0.0f, bf16_to_f32(x_b[base + k]));
            float v = bf16_to_f32(f32_to_bf16_rn(r * r));
            if (rot_block == 128) {
                v = fmix32_sign_flip_f32(v, static_cast<uint32_t>(k), static_cast<uint32_t>(rot_seed));
            }
            row[k] = v;
        }
        if (rot_block == 128) {
            for (int c = 0; c < K; c += 128) {
                for (int stride = 1; stride < 128; stride <<= 1) {
                    for (int i = 0; i < 128; i += stride * 2) {
                        for (int j = 0; j < stride; ++j) {
                            float a = row[c + i + j];
                            float b = row[c + i + j + stride];
                            row[c + i + j] = a + b;
                            row[c + i + j + stride] = a - b;
                        }
                    }
                }
                for (int i = 0; i < 128; ++i) row[c + i] *= kInvSqrt128;
            }
        }
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
        const float scale = amax * (1.0f / 127.0f);
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs_ref[m] = scale;
        for (int k = 0; k < K; ++k) {
            float qf = std::nearbyint(row[k] * inv_scale);
            int qi = static_cast<int>(std::max(-127.0f, std::min(127.0f, qf)));
            xq_ref[base + k] = static_cast<int8_t>(qi);
        }
    }
}

void test_relu2_rwht_quant_a8_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    int M, int rot_block, int32_t rot_seed,
    bool bench, uint32_t seed) {
    constexpr int K = 12288;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(M) * K);
    for (auto& v : x) v = f32_to_bf16_rn(dist(rng));

    std::vector<int8_t> xq_ref;
    std::vector<float> xs_ref;
    relu2_rwht_quant_a8_ref(M, rot_block, rot_seed, x, xq_ref, xs_ref);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx).is_ok());
    AttrMap attrs;
    attrs.set("rot_block", static_cast<int64_t>(rot_block));
    attrs.set("rot_seed", static_cast<int64_t>(rot_seed));
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "relu2_rwht_quant_a8", {tx}, 2, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "xq").is_ok());
    CHECK(gb.mark_output(outs[1], "xs").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[relu2_rwht_quant_a8 M=%d rb=%d] compile failed: %s\n", M, rot_block, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dx = hip_alloc_copy(x);
    int32_t* dxq = nullptr;
    float* dxs = nullptr;
    CHECK(hipMalloc(&dxq, static_cast<size_t>(M) * (K / 4) * sizeof(int32_t)) == hipSuccess);
    CHECK(hipMalloc(&dxs, static_cast<size_t>(M) * sizeof(float)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dx).is_ok());
    CHECK(bind.set_output(0, dxq).is_ok());
    CHECK(bind.set_output(1, dxs).is_ok());

    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<int8_t> xq_got(static_cast<size_t>(M) * K);
    std::vector<float> xs_got(static_cast<size_t>(M));
    CHECK(hipMemcpy(xq_got.data(), dxq, xq_got.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(xs_got.data(), dxs, xs_got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

    double xs_rel = rel_l2(xs_got, xs_ref);
    int max_qdiff = 0;
    size_t mismatch_cnt = 0;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < xq_ref.size(); ++i) {
        const int d = std::abs(static_cast<int>(xq_got[i]) - static_cast<int>(xq_ref[i]));
        if (d > 0) ++mismatch_cnt;
        if (d > max_qdiff) max_qdiff = d;
        const double gr = static_cast<double>(xq_got[i]) * xs_got[i / K];
        const double rr = static_cast<double>(xq_ref[i]) * xs_ref[i / K];
        num += (gr - rr) * (gr - rr);
        den += rr * rr;
    }
    const double deq_rel = std::sqrt(num / std::max(den, 1e-18));
    CHECK(xs_rel < 1e-5);
    CHECK(max_qdiff <= 1);
    CHECK(deq_rel < 1e-3);

    double ev_us = 0.0, wall_us = 0.0;
    if (bench) bench_exec(exec, bind, stream, ev_us, wall_us);

    const double bytes = static_cast<double>(M) * (K * 2.0 + K * 1.0 + 4.0);
    const double gbps = (ev_us > 0.0) ? (bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[relu2_rwht_quant_a8 M=%d rb=%d] xs_rel=%.3e max_qdiff=%d mis=%zu deq_rel=%.3e ev=%.2fus wall=%.2fus (%.1f GB/s)\n",
                M, rot_block, xs_rel, max_qdiff, mismatch_cnt, deq_rel, ev_us, wall_us, gbps);

    (void)hipFree(dx); (void)hipFree(dxq); (void)hipFree(dxs);
}

void test_conv1d_vkq_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    const char* label,
    int M, int CV, int CK, int CQ,
    const std::vector<int32_t>& pos,
    bool bench, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto gen_bf16 = [&](size_t n) {
        std::vector<uint16_t> out(n);
        for (auto& v : out) v = f32_to_bf16_rn(dist(rng));
        return out;
    };
    auto hv = gen_bf16(static_cast<size_t>(M) * CV);
    auto hk = gen_bf16(static_cast<size_t>(M) * CK);
    auto hq = gen_bf16(static_cast<size_t>(M) * CQ);
    auto hw = gen_bf16(static_cast<size_t>(CV + CK + CQ) * 4);
    auto hsv = gen_bf16(static_cast<size_t>(3) * CV);
    auto hsk = gen_bf16(static_cast<size_t>(3) * CK);
    auto hsq = gen_bf16(static_cast<size_t>(3) * CQ);

    std::vector<uint16_t> wv(hw.begin(), hw.begin() + static_cast<size_t>(CV) * 4);
    std::vector<uint16_t> wk(hw.begin() + static_cast<size_t>(CV) * 4, hw.begin() + static_cast<size_t>(CV + CK) * 4);
    std::vector<uint16_t> wq(hw.begin() + static_cast<size_t>(CV + CK) * 4, hw.end());
    std::vector<uint16_t> sv_ref = hsv, sk_ref = hsk, sq_ref = hsq;
    std::vector<float> yv_ref, yk_ref, yq_ref;
    conv1d_ref(M, CV, hv, wv, pos, sv_ref, yv_ref);
    conv1d_ref(M, CK, hk, wk, pos, sk_ref, yk_ref);
    conv1d_ref(M, CQ, hq, wq, pos, sq_ref, yq_ref);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tv = 0, tk = 0, tq = 0, tw = 0, tsv = 0, tsk = 0, tsq = 0, tp = 0;
    CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {M, CV}), tv).is_ok());
    CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {M, CK}), tk).is_ok());
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, CQ}), tq).is_ok());
    CHECK(gb.add_input("w", TensorDesc::make_dense(DType::BF16, {CV + CK + CQ, 1, 4}), tw).is_ok());
    CHECK(gb.add_input("sv", TensorDesc::make_dense(DType::BF16, {3, CV}), tsv).is_ok());
    CHECK(gb.add_input("sk", TensorDesc::make_dense(DType::BF16, {3, CK}), tsk).is_ok());
    CHECK(gb.add_input("sq", TensorDesc::make_dense(DType::BF16, {3, CQ}), tsq).is_ok());
    CHECK(gb.add_input("pos", TensorDesc::make_dense(DType::INT32, {M}), tp).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "dory2_conv1d_silu_vkq", {tv, tk, tq, tw, tsv, tsk, tsq, tp}, 3, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "yv").is_ok());
    CHECK(gb.mark_output(outs[1], "yk").is_ok());
    CHECK(gb.mark_output(outs[2], "yq").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[conv1d_vkq %s M=%d] compile failed: %s\n", label, M, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dv = hip_alloc_copy(hv);
    uint16_t* dk = hip_alloc_copy(hk);
    uint16_t* dq = hip_alloc_copy(hq);
    uint16_t* dw = hip_alloc_copy(hw);
    uint16_t* dsv = hip_alloc_copy(hsv);
    uint16_t* dsk = hip_alloc_copy(hsk);
    uint16_t* dsq = hip_alloc_copy(hsq);
    int32_t* dpos = hip_alloc_copy(pos);
    uint16_t *dyv = nullptr, *dyk = nullptr, *dyq = nullptr;
    CHECK(hipMalloc(&dyv, static_cast<size_t>(M) * CV * sizeof(uint16_t)) == hipSuccess);
    CHECK(hipMalloc(&dyk, static_cast<size_t>(M) * CK * sizeof(uint16_t)) == hipSuccess);
    CHECK(hipMalloc(&dyq, static_cast<size_t>(M) * CQ * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dv).is_ok());
    CHECK(bind.set_input(1, dk).is_ok());
    CHECK(bind.set_input(2, dq).is_ok());
    CHECK(bind.set_input(3, dw).is_ok());
    CHECK(bind.set_input(4, dsv).is_ok());
    CHECK(bind.set_input(5, dsk).is_ok());
    CHECK(bind.set_input(6, dsq).is_ok());
    CHECK(bind.set_input(7, dpos).is_ok());
    CHECK(bind.set_output(0, dyv).is_ok());
    CHECK(bind.set_output(1, dyk).is_ok());
    CHECK(bind.set_output(2, dyq).is_ok());

    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto yv_got = hip_download_bf16(dyv, static_cast<size_t>(M) * CV);
    auto yk_got = hip_download_bf16(dyk, static_cast<size_t>(M) * CK);
    auto yq_got = hip_download_bf16(dyq, static_cast<size_t>(M) * CQ);
    auto sv_got = hip_download_bf16(dsv, static_cast<size_t>(3) * CV);
    auto sk_got = hip_download_bf16(dsk, static_cast<size_t>(3) * CK);
    auto sq_got = hip_download_bf16(dsq, static_cast<size_t>(3) * CQ);
    auto to_f = [](const std::vector<uint16_t>& b) {
        std::vector<float> f(b.size());
        for (size_t i = 0; i < b.size(); ++i) f[i] = bf16_to_f32(b[i]);
        return f;
    };
    const double rv = rel_l2(yv_got, yv_ref), rk = rel_l2(yk_got, yk_ref), rq = rel_l2(yq_got, yq_ref);
    const double rsv = rel_l2(sv_got, to_f(sv_ref)), rsk = rel_l2(sk_got, to_f(sk_ref)), rsq = rel_l2(sq_got, to_f(sq_ref));
    CHECK(rv < 1e-2 && rk < 1e-2 && rq < 1e-2);
    CHECK(rsv < 1e-6 && rsk < 1e-6 && rsq < 1e-6);

    double ev_us = 0.0, wall_us = 0.0;
    if (bench) bench_exec(exec, bind, stream, ev_us, wall_us);
    const double bytes = (2.0 * M * (CV + CK + CQ) + 4.0 * (CV + CK + CQ) + 6.0 * (CV + CK + CQ)) * 2.0;
    const double gbps = (ev_us > 0.0) ? (bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[conv1d_vkq %s M=%d] rel=(%.2e,%.2e,%.2e) st=(%.1e,%.1e,%.1e) ev=%.2fus wall=%.2fus (%.1f GB/s)\n",
                label, M, rv, rk, rq, rsv, rsk, rsq, ev_us, wall_us, gbps);

    (void)hipFree(dv); (void)hipFree(dk); (void)hipFree(dq); (void)hipFree(dw);
    (void)hipFree(dsv); (void)hipFree(dsk); (void)hipFree(dsq); (void)hipFree(dpos);
    (void)hipFree(dyv); (void)hipFree(dyk); (void)hipFree(dyq);
}

} // namespace

int main() {
    const int dev = select_gfx1201();
    CHECK(dev >= 0);
    CHECK(hipSetDevice(dev) == hipSuccess);
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, dev) == hipSuccess);
    std::printf("[test_dory2_ops] using dev %d: %s (%s)\n", dev, prop.name, prop.gcnArchName);

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    constexpr int C = 11264;
    auto seq_pos = [](int M) {
        std::vector<int32_t> p(M);
        for (int i = 0; i < M; ++i) p[i] = i;
        return p;
    };

    test_conv1d_case(opset, kernels, stream, "dec", 1, C, seq_pos(1), true, 101u);
    test_conv1d_case(opset, kernels, stream, "dec", 7, C, seq_pos(7), true, 107u);
    test_conv1d_case(opset, kernels, stream, "dec", 15, C, seq_pos(15), true, 115u);
    test_conv1d_case(opset, kernels, stream, "pf", 16, C, seq_pos(16), true, 116u);
    test_conv1d_case(opset, kernels, stream, "pf", 47, C, seq_pos(47), true, 147u);
    test_conv1d_case(opset, kernels, stream, "pf", 1024, C, seq_pos(1024), true, 1024u);

    // Padded pos < 0 checks (leading, middle, and trailing pads)
    {
        auto p = seq_pos(47);
        p[0] = -1; p[1] = -1; p[30] = -1; p[31] = -1; p[45] = -1; p[46] = -1;
        test_conv1d_case(opset, kernels, stream, "pf_pad", 47, C, p, false, 247u);
    }
    test_conv1d_state_carry(opset, kernels, stream);

    constexpr int D = 3072;
    for (int G : {384, 32, 3072}) {
        test_gated_rmsnorm_case(opset, kernels, stream, 1, D, G, true, (G != 3072), 300u + G);
        test_gated_rmsnorm_case(opset, kernels, stream, 16, D, G, false, false, 400u + G);
        test_gated_rmsnorm_case(opset, kernels, stream, 256, D, G, true, false, 500u + G);
        test_gated_rmsnorm_case(opset, kernels, stream, 1024, D, G, true, (G != 3072), 600u + G);
    }

    test_relu2_case(opset, kernels, stream, 12288, true, 701u);
    test_relu2_case(opset, kernels, stream, 12293, false, 702u); // tail check with N >= 64
    test_relu2_case(opset, kernels, stream, 12288LL * 1024, true, 703u);

    test_adaln_adapter_case(opset, kernels, stream);
    test_adapter_epilogue_case(opset, kernels, stream, 128, 1201u);
    test_adapter_epilogue_case(opset, kernels, stream, 256, 1202u);

    test_relu2_rwht_quant_a8_case(opset, kernels, stream, 1, 0, 1337, true, 901u);
    test_relu2_rwht_quant_a8_case(opset, kernels, stream, 1, 128, 1337, true, 902u);
    test_relu2_rwht_quant_a8_case(opset, kernels, stream, 16, 128, 1337, true, 903u);
    test_relu2_rwht_quant_a8_case(opset, kernels, stream, 1024, 128, 1337, true, 904u);
    test_relu2_rwht_quant_a8_case(opset, kernels, stream, 2048, 128, 1337, true, 905u);

    test_conv1d_vkq_case(opset, kernels, stream, "dec", 1, 9216, 1536, 512, seq_pos(1), true, 1001u);
    test_conv1d_vkq_case(opset, kernels, stream, "dec", 7, 9216, 1536, 512, seq_pos(7), true, 1007u);
    test_conv1d_vkq_case(opset, kernels, stream, "dec", 15, 9216, 1536, 512, seq_pos(15), true, 1015u);
    test_conv1d_vkq_case(opset, kernels, stream, "pf", 16, 9216, 1536, 512, seq_pos(16), true, 1016u);
    {
        auto p = seq_pos(47);
        p[0] = -1; p[1] = -1; p[30] = -1; p[31] = -1; p[45] = -1; p[46] = -1;
        test_conv1d_vkq_case(opset, kernels, stream, "pf_pad", 47, 9216, 1536, 512, p, false, 1047u);
    }
    test_conv1d_vkq_case(opset, kernels, stream, "pf", 1024, 9216, 1536, 512, seq_pos(1024), true, 11024u);
    test_conv1d_vkq_case(opset, kernels, stream, "pf", 2048, 9216, 1536, 512, seq_pos(2048), true, 12048u);

    // Snapshot parity: dory2_conv1d_silu_vkq_snap(M=4, snap_toks=3, slot=2, n_slots=4) == exact per-step states
    {
        constexpr int M = 4, CV = 9216, CK = 1536, CQ = 512, n_slots = 4, slot = 2, snap_toks = 3;
        auto a256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t{255}; };
        const int64_t cv_e = a256(3LL * CV * 2) / 2;
        const int64_t ck_e = a256(3LL * CK * 2) / 2;
        const int64_t cq_e = a256(3LL * CQ * 2) / 2;
        const int64_t slot_e = cv_e + ck_e + cq_e;
        std::mt19937 rng(19001u);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        auto fill = [&](size_t n) {
            std::vector<uint16_t> b(n);
            for (auto& x : b) x = f32_to_bf16_rn(dist(rng));
            return b;
        };
        auto hv = fill(static_cast<size_t>(M) * CV);
        auto hk = fill(static_cast<size_t>(M) * CK);
        auto hq = fill(static_cast<size_t>(M) * CQ);
        auto hw = fill(static_cast<size_t>(CV + CK + CQ) * 4);
        auto hsv = fill(3u * CV), hsk = fill(3u * CK), hsq = fill(3u * CQ);
        auto pos = seq_pos(M);
        std::vector<uint16_t> wv(hw.begin(), hw.begin() + static_cast<ptrdiff_t>(CV) * 4);
        std::vector<uint16_t> wk(hw.begin() + static_cast<ptrdiff_t>(CV) * 4, hw.begin() + static_cast<ptrdiff_t>(CV + CK) * 4);
        std::vector<uint16_t> wq(hw.begin() + static_cast<ptrdiff_t>(CV + CK) * 4, hw.end());
        std::vector<std::vector<uint16_t>> rsv(snap_toks), rsk(snap_toks), rsq(snap_toks);
        std::vector<uint16_t> sv_cur = hsv, sk_cur = hsk, sq_cur = hsq;
        for (int t = 0; t < snap_toks; ++t) {
            std::vector<float> dummy;
            std::vector<int32_t> p1 = {pos[t]};
            std::vector<uint16_t> v1(hv.begin() + t * CV, hv.begin() + (t + 1) * CV);
            std::vector<uint16_t> k1(hk.begin() + t * CK, hk.begin() + (t + 1) * CK);
            std::vector<uint16_t> q1(hq.begin() + t * CQ, hq.begin() + (t + 1) * CQ);
            conv1d_ref(1, CV, v1, wv, p1, sv_cur, dummy);
            conv1d_ref(1, CK, k1, wk, p1, sk_cur, dummy);
            conv1d_ref(1, CQ, q1, wq, p1, sq_cur, dummy);
            rsv[t] = sv_cur; rsk[t] = sk_cur; rsq[t] = sq_cur;
        }
        GraphBuilder gb(opset, "core", 2);
        uint32_t tv=0, tk=0, tq=0, tw=0, tsv=0, tsk=0, tsq=0, tp=0, tsn=0;
        CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {M, CV}), tv).is_ok());
        CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {M, CK}), tk).is_ok());
        CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, CQ}), tq).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(DType::BF16, {CV + CK + CQ, 1, 4}), tw).is_ok());
        CHECK(gb.add_input("sv", TensorDesc::make_dense(DType::BF16, {3, CV}), tsv).is_ok());
        CHECK(gb.add_input("sk", TensorDesc::make_dense(DType::BF16, {3, CK}), tsk).is_ok());
        CHECK(gb.add_input("sq", TensorDesc::make_dense(DType::BF16, {3, CQ}), tsq).is_ok());
        CHECK(gb.add_input("pos", TensorDesc::make_dense(DType::INT32, {M}), tp).is_ok());
        CHECK(gb.add_input("sn", TensorDesc::make_dense(DType::BF16, {snap_toks, n_slots * slot_e}), tsn).is_ok());
        AttrMap attrs; attrs.set("slot", static_cast<int64_t>(slot)); attrs.set("n_slots", static_cast<int64_t>(n_slots));
        std::vector<uint32_t> outs;
        CHECK(gb.add_node("core", "dory2_conv1d_silu_vkq_snap", {tv, tk, tq, tw, tsv, tsk, tsq, tp, tsn}, 3, attrs, {}, outs).is_ok());
        CHECK(gb.mark_output(outs[0], "yv").is_ok() && gb.mark_output(outs[1], "yk").is_ok() && gb.mark_output(outs[2], "yq").is_ok());
        Graph g; CHECK(gb.finalize(g).is_ok());
        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
        Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        uint16_t *dv=hip_alloc_copy(hv), *dk=hip_alloc_copy(hk), *dq=hip_alloc_copy(hq), *dw=hip_alloc_copy(hw);
        uint16_t *dsv=hip_alloc_copy(hsv), *dsk=hip_alloc_copy(hsk), *dsq=hip_alloc_copy(hsq);
        int32_t* dpos=hip_alloc_copy(pos);
        uint16_t *dyv=nullptr, *dyk=nullptr, *dyq=nullptr, *dsn=nullptr;
        const size_t sn_elems = static_cast<size_t>(snap_toks) * n_slots * slot_e;
        CHECK(hipMalloc(&dyv, static_cast<size_t>(M)*CV*2) == hipSuccess);
        CHECK(hipMalloc(&dyk, static_cast<size_t>(M)*CK*2) == hipSuccess);
        CHECK(hipMalloc(&dyq, static_cast<size_t>(M)*CQ*2) == hipSuccess);
        CHECK(hipMalloc(&dsn, sn_elems*2) == hipSuccess && hipMemset(dsn, 0, sn_elems*2) == hipSuccess);
        Bindings bind(exec);
        CHECK(bind.set_input(0,dv).is_ok() && bind.set_input(1,dk).is_ok() && bind.set_input(2,dq).is_ok() &&
              bind.set_input(3,dw).is_ok() && bind.set_input(4,dsv).is_ok() && bind.set_input(5,dsk).is_ok() &&
              bind.set_input(6,dsq).is_ok() && bind.set_input(7,dpos).is_ok() && bind.set_input(8,dsn).is_ok() &&
              bind.set_output(0,dyv).is_ok() && bind.set_output(1,dyk).is_ok() && bind.set_output(2,dyq).is_ok());
        CHECK(exec.run(bind, stream).is_ok());
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        std::vector<uint16_t> hsn(sn_elems);
        CHECK(hipMemcpy(hsn.data(), dsn, sn_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
        for (int t = 0; t < snap_toks; ++t) {
            for (int sl = 0; sl < n_slots; ++sl) {
                const uint16_t* p = hsn.data() + (static_cast<size_t>(t) * n_slots + sl) * slot_e;
                if (sl == slot) {
                    CHECK(std::memcmp(p, rsv[t].data(), 3u * CV * 2) == 0);
                    CHECK(std::memcmp(p + cv_e, rsk[t].data(), 3u * CK * 2) == 0);
                    CHECK(std::memcmp(p + cv_e + ck_e, rsq[t].data(), 3u * CQ * 2) == 0);
                    std::printf("[conv1d_vkq_snap t=%d slot=%d] BIT-EXACT OK\n", t, sl);
                } else {
                    uint32_t nz = 0;
                    for (int64_t i = 0; i < slot_e; ++i) nz |= p[i];
                    CHECK(nz == 0);
                }
            }
        }
        (void)hipFree(dv); (void)hipFree(dk); (void)hipFree(dq); (void)hipFree(dw);
        (void)hipFree(dsv); (void)hipFree(dsk); (void)hipFree(dsq); (void)hipFree(dpos);
        (void)hipFree(dyv); (void)hipFree(dyk); (void)hipFree(dyq); (void)hipFree(dsn);
    }

    (void)hipStreamDestroy(stream);
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
