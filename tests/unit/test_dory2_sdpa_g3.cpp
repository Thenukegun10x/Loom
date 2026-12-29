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

constexpr int kHQ = 24;
constexpr int kHKV = 8;
constexpr int kD = 128;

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

uint16_t f32_to_f16(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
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

template <typename T>
T* hip_alloc_copy(const std::vector<T>& v) {
    T* p = nullptr;
    CHECK(hipMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)) == hipSuccess);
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

void sdpa_ref(
    int M, int KV, bool causal,
    const std::vector<uint16_t>& q_b,
    const std::vector<float>& k_f,
    const std::vector<float>& v_f,
    std::vector<float>& out_ref) {
    out_ref.assign(static_cast<size_t>(M) * kHQ * kD, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    const int gqa = kHQ / kHKV;
    const int kv_off = causal ? (KV - M) : 0;
    std::vector<float> scores(KV);

    for (int m = 0; m < M; ++m) {
        const int max_t = causal ? (kv_off + m) : (KV - 1);
        for (int hq = 0; hq < kHQ; ++hq) {
            const int hkv = hq / gqa;
            const size_t qb = (static_cast<size_t>(m) * kHQ + hq) * kD;
            float mx = -1e30f;
            for (int t = 0; t <= max_t; ++t) {
                const size_t kb = (static_cast<size_t>(t) * kHKV + hkv) * kD;
                float dot = 0.0f;
                for (int d = 0; d < kD; ++d) dot += bf16_to_f32(q_b[qb + d]) * k_f[kb + d];
                float s = dot * scale;
                scores[t] = s;
                mx = std::max(mx, s);
            }
            float sum = 0.0f;
            for (int t = 0; t <= max_t; ++t) {
                float p = std::exp(scores[t] - mx);
                scores[t] = p;
                sum += p;
            }
            float inv = 1.0f / sum;
            for (int d = 0; d < kD; ++d) {
                float acc = 0.0f;
                for (int t = 0; t <= max_t; ++t) {
                    const size_t vb = (static_cast<size_t>(t) * kHKV + hkv) * kD;
                    acc += scores[t] * v_f[vb + d];
                }
                out_ref[qb + d] = acc * inv;
            }
        }
    }
}

void quantize_kv_i8_g32(
    int KV,
    const std::vector<uint16_t>& src_b,
    std::vector<int8_t>& dst_q,
    std::vector<uint16_t>& dst_s,
    std::vector<float>& deq_f) {
    dst_q.resize(src_b.size());
    dst_s.resize(static_cast<size_t>(KV) * kHKV * 4);
    deq_f.resize(src_b.size());
    for (int t = 0; t < KV; ++t) {
        for (int h = 0; h < kHKV; ++h) {
            for (int g = 0; g < 4; ++g) {
                size_t base = (static_cast<size_t>(t) * kHKV + h) * kD + g * 32;
                float amax = 0.0f;
                for (int d = 0; d < 32; ++d) amax = std::max(amax, std::fabs(bf16_to_f32(src_b[base + d])));
                float sc = std::max(amax / 127.0f, 1e-8f);
                uint16_t sc_h = f32_to_f16(sc);
                float sc_f = f16_to_f32(sc_h);
                dst_s[(static_cast<size_t>(t) * kHKV + h) * 4 + g] = sc_h;
                for (int d = 0; d < 32; ++d) {
                    float v = bf16_to_f32(src_b[base + d]);
                    int q = static_cast<int>(std::nearbyint(std::clamp(v / sc_f, -127.0f, 127.0f)));
                    dst_q[base + d] = static_cast<int8_t>(q);
                    deq_f[base + d] = static_cast<float>(q) * sc_f;
                }
            }
        }
    }
}

void bench_exec(Executable& exec, Bindings& bind, hipStream_t stream, double& ev_us, double& wall_us) {
    for (int i = 0; i < 8; ++i) CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    hipEvent_t e0{}, e1{};
    CHECK(hipEventCreate(&e0) == hipSuccess);
    CHECK(hipEventCreate(&e1) == hipSuccess);
    constexpr int kReps = 30;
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

void test_bf16_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    int M, int KV, bool check_ref, double tol, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> q(static_cast<size_t>(M) * kHQ * kD);
    std::vector<uint16_t> k(static_cast<size_t>(KV) * kHKV * kD);
    std::vector<uint16_t> v(static_cast<size_t>(KV) * kHKV * kD);
    for (auto& x : q) x = f32_to_bf16_rn(dist(rng));
    for (auto& x : k) x = f32_to_bf16_rn(dist(rng));
    for (auto& x : v) x = f32_to_bf16_rn(dist(rng));

    std::vector<float> out_ref;
    if (check_ref) {
        std::vector<float> kf(k.size()), vf(v.size());
        for (size_t i = 0; i < k.size(); ++i) { kf[i] = bf16_to_f32(k[i]); vf[i] = bf16_to_f32(v[i]); }
        sdpa_ref(M, KV, true, q, kf, vf, out_ref);
    }

    GraphBuilder gb(opset, "core", 2);
    uint32_t tq = 0, tk = 0, tv = 0;
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, kHQ, kD}), tq).is_ok());
    CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {KV, kHKV, kD}), tk).is_ok());
    CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {KV, kHKV, kD}), tv).is_ok());
    AttrMap attrs;
    attrs.set("causal", true);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "sdpa", {tq, tk, tv}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[sdpa_g3 bf16 M=%d KV=%d] compile failed: %s\n", M, KV, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dq = hip_alloc_copy(q);
    uint16_t* dk = hip_alloc_copy(k);
    uint16_t* dv = hip_alloc_copy(v);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, q.size() * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dq).is_ok());
    CHECK(bind.set_input(1, dk).is_ok());
    CHECK(bind.set_input(2, dv).is_ok());
    CHECK(bind.set_output(0, dy).is_ok());
    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    double err = 0.0;
    if (check_ref) {
        auto got = hip_download_bf16(dy, q.size());
        err = rel_l2(got, out_ref);
        CHECK(err < tol);
    }
    double ev_us = 0.0, wall_us = 0.0;
    bench_exec(exec, bind, stream, ev_us, wall_us);
    const double kv_bytes = 2.0 * KV * kHKV * kD * 2.0;
    const double gbps = (M == 1) ? (kv_bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[sdpa_g3 bf16 M=%d KV=%d] rel=%.3e ev=%.2fus wall=%.2fus%s\n",
                M, KV, err, ev_us, wall_us,
                (M == 1) ? (" (" + std::to_string(static_cast<int>(gbps)) + " GB/s)").c_str() : "");

    (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dy);
}

void test_i8_case(
    const OpsetRegistry& opset,
    const KernelRegistry& kernels,
    hipStream_t stream,
    int M, int KV, bool check_ref, double tol, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> q(static_cast<size_t>(M) * kHQ * kD);
    std::vector<uint16_t> k(static_cast<size_t>(KV) * kHKV * kD);
    std::vector<uint16_t> v(static_cast<size_t>(KV) * kHKV * kD);
    for (auto& x : q) x = f32_to_bf16_rn(dist(rng));
    for (auto& x : k) x = f32_to_bf16_rn(dist(rng));
    for (auto& x : v) x = f32_to_bf16_rn(dist(rng));

    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs;
    std::vector<float> kd, vd;
    quantize_kv_i8_g32(KV, k, kq, ks, kd);
    quantize_kv_i8_g32(KV, v, vq, vs, vd);

    std::vector<float> out_ref;
    if (check_ref) sdpa_ref(M, KV, true, q, kd, vd, out_ref);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tq = 0, tk = 0, tv = 0, tks = 0, tvs = 0;
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, kHQ, kD}), tq).is_ok());
    CHECK(gb.add_input("kc", TensorDesc::make_dense(DType::INT8, {KV, kHKV, kD}), tk).is_ok());
    CHECK(gb.add_input("vc", TensorDesc::make_dense(DType::INT8, {KV, kHKV, kD}), tv).is_ok());
    CHECK(gb.add_input("ks", TensorDesc::make_dense(DType::FP16, {KV, kHKV, 4}), tks).is_ok());
    CHECK(gb.add_input("vs", TensorDesc::make_dense(DType::FP16, {KV, kHKV, 4}), tvs).is_ok());
    AttrMap attrs;
    attrs.set("causal", true);
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "sdpa_kv_i8", {tq, tk, tv, tks, tvs}, 1, attrs, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "y").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[sdpa_g3 i8 M=%d KV=%d] compile failed: %s\n", M, KV, st.message.c_str());
    CHECK(st.is_ok());

    uint16_t* dq = hip_alloc_copy(q);
    int8_t* dk = hip_alloc_copy(kq);
    int8_t* dv = hip_alloc_copy(vq);
    uint16_t* dks = hip_alloc_copy(ks);
    uint16_t* dvs = hip_alloc_copy(vs);
    uint16_t* dy = nullptr;
    CHECK(hipMalloc(&dy, q.size() * sizeof(uint16_t)) == hipSuccess);

    Bindings bind(exec);
    CHECK(bind.set_input(0, dq).is_ok());
    CHECK(bind.set_input(1, dk).is_ok());
    CHECK(bind.set_input(2, dv).is_ok());
    CHECK(bind.set_input(3, dks).is_ok());
    CHECK(bind.set_input(4, dvs).is_ok());
    CHECK(bind.set_output(0, dy).is_ok());
    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    double err = 0.0;
    if (check_ref) {
        auto got = hip_download_bf16(dy, q.size());
        err = rel_l2(got, out_ref);
        CHECK(err < tol);
    }
    double ev_us = 0.0, wall_us = 0.0;
    bench_exec(exec, bind, stream, ev_us, wall_us);
    const double kv_bytes = 2.0 * (KV * kHKV * kD + KV * kHKV * 4 * 2);
    const double gbps = (M == 1) ? (kv_bytes / (ev_us * 1e3)) : 0.0;
    std::printf("[sdpa_g3 i8   M=%d KV=%d] rel=%.3e ev=%.2fus wall=%.2fus%s\n",
                M, KV, err, ev_us, wall_us,
                (M == 1) ? (" (" + std::to_string(static_cast<int>(gbps)) + " GB/s)").c_str() : "");

    (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dks); (void)hipFree(dvs); (void)hipFree(dy);
}

} // namespace

int main() {
    const int dev = select_gfx1201();
    CHECK(dev >= 0);
    CHECK(hipSetDevice(dev) == hipSuccess);
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, dev) == hipSuccess);
    std::printf("[test_dory2_sdpa_g3] using dev %d: %s (%s)\n", dev, prop.name, prop.gcnArchName);

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    // BF16 KV decode (M=1, tile_k=24 -> single-split <=32 and splitk >32)
    test_bf16_case(opset, kernels, stream, 1, 24, true, 1e-2, 101u);
    test_bf16_case(opset, kernels, stream, 1, 31, true, 1e-2, 102u);
    test_bf16_case(opset, kernels, stream, 1, 128, true, 1e-2, 103u);
    test_bf16_case(opset, kernels, stream, 1, 1024, true, 1e-2, 104u);
    test_bf16_case(opset, kernels, stream, 1, 4096, false, 1e-2, 105u);
    test_bf16_case(opset, kernels, stream, 1, 16384, false, 1e-2, 106u);

    // BF16 KV multi-token verify & prefill (auto-dispatches loom_prefill_i8)
    test_bf16_case(opset, kernels, stream, 7, 128, true, 6e-2, 201u);
    test_bf16_case(opset, kernels, stream, 16, 128, true, 6e-2, 202u);
    test_bf16_case(opset, kernels, stream, 64, 128, true, 6e-2, 203u);
    test_bf16_case(opset, kernels, stream, 1024, 1024, false, 6e-2, 204u);

    // INT8 KV decode (M=1, tile_k=24)
    test_i8_case(opset, kernels, stream, 1, 24, true, 4e-2, 301u);
    test_i8_case(opset, kernels, stream, 1, 31, true, 4e-2, 302u);
    test_i8_case(opset, kernels, stream, 1, 128, true, 4e-2, 303u);
    test_i8_case(opset, kernels, stream, 1, 1024, true, 4e-2, 304u);
    test_i8_case(opset, kernels, stream, 1, 4096, false, 4e-2, 305u);
    test_i8_case(opset, kernels, stream, 1, 16384, false, 4e-2, 306u);

    // INT8 KV prefill
    test_i8_case(opset, kernels, stream, 16, 128, true, 6e-2, 401u);
    test_i8_case(opset, kernels, stream, 64, 128, true, 6e-2, 402u);
    test_i8_case(opset, kernels, stream, 1024, 1024, false, 6e-2, 403u);

    (void)hipStreamDestroy(stream);
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
