#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "flydsl_dory2_gdp_decode_bf16.h"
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

constexpr int kKH = 8;
constexpr int kVH = 96;
constexpr int kDK = 64;
constexpr int kDV = 32;
constexpr int kM = 3; // Householder steps per token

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

void gdp_ref_fp32(
    int M, int KH, int VH,
    const std::vector<uint16_t>& q_bf16,
    const std::vector<uint16_t>& k_bf16,
    const std::vector<uint16_t>& v_bf16,
    const std::vector<uint16_t>& a_bf16,
    const std::vector<uint16_t>& b_bf16,
    const std::vector<uint16_t>& alog_bf16,
    const std::vector<uint16_t>& dtb_bf16,
    std::vector<float>& state,
    std::vector<float>& out_ref) {
    const int groups = VH / KH;
    out_ref.assign(static_cast<size_t>(M) * VH * kDV, 0.0f);
    std::vector<float> qn(kDK), kn(kDK), err(kDV);

    for (int t = 0; t < M; ++t) {
        for (int vh = 0; vh < VH; ++vh) {
            const int kh = vh / groups;
            // Decay gate: -exp(A_log) * softplus(a + dt_bias)
            const float al = bf16_to_f32(alog_bf16[vh]);
            const float db = bf16_to_f32(dtb_bf16[vh]);
            const float av = bf16_to_f32(a_bf16[static_cast<size_t>(t) * VH + vh]);
            const float x = av + db;
            const float sp = (x > 20.0f) ? x : std::log1pf(std::exp(x));
            const float decay = std::exp(-std::exp(al) * sp);

            float* S = state.data() + static_cast<size_t>(vh) * kDK * kDV;
            for (int i = 0; i < kDK * kDV; ++i) S[i] *= decay;

            // L2-norm q * DK^-0.5
            const size_t qb = (static_cast<size_t>(t) * KH + kh) * kDK;
            float qss = 0.0f;
            for (int d = 0; d < kDK; ++d) {
                const float qv = bf16_to_f32(q_bf16[qb + d]);
                qn[d] = qv;
                qss += qv * qv;
            }
            const float qscale = (1.0f / std::sqrt(qss + 1e-6f)) * 0.125f;
            for (int d = 0; d < kDK; ++d) qn[d] *= qscale;

            // m=3 sequential Householder delta-rule updates
            for (int s = 0; s < kM; ++s) {
                const size_t kb = ((static_cast<size_t>(t) * kM + s) * KH + kh) * kDK;
                float kss = 0.0f;
                for (int d = 0; d < kDK; ++d) {
                    const float kv = bf16_to_f32(k_bf16[kb + d]);
                    kn[d] = kv;
                    kss += kv * kv;
                }
                const float kinv = 1.0f / std::sqrt(kss + 1e-6f);
                for (int d = 0; d < kDK; ++d) kn[d] *= kinv;

                const float bv = bf16_to_f32(b_bf16[(static_cast<size_t>(t) * kM + s) * VH + vh]);
                const float beta = 1.0f / (1.0f + std::exp(-bv));
                const size_t vb = ((static_cast<size_t>(t) * kM + s) * VH + vh) * kDV;
                for (int dv = 0; dv < kDV; ++dv) {
                    float dot = 0.0f;
                    for (int d = 0; d < kDK; ++d) dot += kn[d] * S[d * kDV + dv];
                    err[dv] = beta * (bf16_to_f32(v_bf16[vb + dv]) - dot);
                }
                for (int d = 0; d < kDK; ++d) {
                    const float kd = kn[d];
                    for (int dv = 0; dv < kDV; ++dv) S[d * kDV + dv] += kd * err[dv];
                }
            }

            const size_t ob = (static_cast<size_t>(t) * VH + vh) * kDV;
            for (int dv = 0; dv < kDV; ++dv) {
                float dot = 0.0f;
                for (int d = 0; d < kDK; ++d) dot += qn[d] * S[d * kDV + dv];
                out_ref[ob + dv] = dot;
            }
        }
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
};

ErrStats compute_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        ma = std::max(ma, d);
        num += static_cast<double>(d) * d;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    return {ma, den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num))};
}

struct CaseVectors {
    std::vector<uint16_t> q, k, v, a, b, alog, dtb;
    std::vector<float> s0;
};

CaseVectors make_case(int M, uint32_t seed, bool adversarial) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    CaseVectors c;
    c.q.resize(static_cast<size_t>(M) * kKH * kDK);
    c.k.resize(static_cast<size_t>(M) * kM * kKH * kDK);
    c.v.resize(static_cast<size_t>(M) * kM * kVH * kDV);
    c.a.resize(static_cast<size_t>(M) * kVH);
    c.b.resize(static_cast<size_t>(M) * kM * kVH);
    c.alog.resize(kVH);
    c.dtb.resize(kVH);
    c.s0.resize(static_cast<size_t>(kVH) * kDK * kDV);

    for (auto& x : c.q) x = f32_to_bf16_rn(nd(rng));
    if (adversarial) {
        // Near-collinear keys + high beta + slow decay stress-test WY triangular inverse!
        std::vector<float> base(static_cast<size_t>(kKH) * kDK);
        for (auto& x : base) x = nd(rng);
        for (int t = 0; t < M; ++t) {
            for (int s = 0; s < kM; ++s) {
                for (int kh = 0; kh < kKH; ++kh) {
                    const size_t off = ((static_cast<size_t>(t) * kM + s) * kKH + kh) * kDK;
                    for (int d = 0; d < kDK; ++d) {
                        c.k[off + d] = f32_to_bf16_rn(base[static_cast<size_t>(kh) * kDK + d] + 0.05f * nd(rng));
                    }
                }
            }
        }
        for (auto& x : c.a) x = f32_to_bf16_rn(-5.0f + 0.5f * nd(rng));
        for (auto& x : c.b) x = f32_to_bf16_rn(4.0f + 0.5f * nd(rng)); // sigmoid(4) ~ 0.982
        for (auto& x : c.alog) x = f32_to_bf16_rn(-2.0f + 0.1f * nd(rng));
        for (auto& x : c.dtb) x = f32_to_bf16_rn(-1.0f + 0.1f * nd(rng));
    } else {
        for (auto& x : c.k) x = f32_to_bf16_rn(nd(rng));
        for (auto& x : c.a) x = f32_to_bf16_rn(nd(rng));
        for (auto& x : c.b) x = f32_to_bf16_rn(nd(rng));
        for (auto& x : c.alog) x = f32_to_bf16_rn(-1.5f + 0.2f * nd(rng));
        for (auto& x : c.dtb) x = f32_to_bf16_rn(-1.0f + 0.5f * nd(rng));
    }
    for (auto& x : c.v) x = f32_to_bf16_rn(nd(rng));
    for (auto& x : c.s0) x = 0.05f * nd(rng);
    return c;
}

template <typename T>
void* upload(const std::vector<T>& v) {
    void* p = nullptr;
    CHECK(hipMalloc(&p, v.size() * sizeof(T)) == hipSuccess);
    CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
    return p;
}

void run_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
              int M, const std::string& force_variant, bool adversarial, bool bench,
              float out_tol, float st_tol, uint32_t seed) {
    const auto cv = make_case(M, seed, adversarial);
    std::vector<float> s_ref = cv.s0;
    std::vector<float> o_ref;
    gdp_ref_fp32(M, kKH, kVH, cv.q, cv.k, cv.v, cv.a, cv.b, cv.alog, cv.dtb, s_ref, o_ref);

    void* dq = upload(cv.q);
    void* dk = upload(cv.k);
    void* dv = upload(cv.v);
    void* da = upload(cv.a);
    void* db = upload(cv.b);
    void* dal = upload(cv.alog);
    void* ddtb = upload(cv.dtb);
    void* dst = upload(cv.s0);
    void* dout = nullptr;
    const size_t o_elems = static_cast<size_t>(M) * kVH * kDV;
    CHECK(hipMalloc(&dout, o_elems * sizeof(uint16_t)) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tq, tk, tv, ta, tb, tal, tdt, tst;
    CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, kKH, kDK}), tq).is_ok());
    CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {M, kM, kKH, kDK}), tk).is_ok());
    CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {M, kM, kVH, kDV}), tv).is_ok());
    CHECK(gb.add_input("a", TensorDesc::make_dense(DType::BF16, {M, kVH}), ta).is_ok());
    CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {M, kM, kVH}), tb).is_ok());
    CHECK(gb.add_input("a_log", TensorDesc::make_dense(DType::BF16, {kVH}), tal).is_ok());
    CHECK(gb.add_input("dt_bias", TensorDesc::make_dense(DType::BF16, {kVH}), tdt).is_ok());
    CHECK(gb.add_input("state", TensorDesc::make_dense(DType::FP32, {kVH, kDK, kDV}), tst).is_ok());
    std::vector<uint32_t> outs;
    CHECK(gb.add_node("core", "dory2_gdp", {tq, tk, tv, ta, tb, tal, tdt, tst}, 1, AttrMap{}, {}, outs).is_ok());
    CHECK(gb.mark_output(outs[0], "out").is_ok());
    Graph g;
    CHECK(gb.finalize(g).is_ok());

    if (force_variant == "flydsl_dory2_gdp_decode_bf16") {
        auto launch_fn = [&]() -> int32_t {
            return loom_aot_flydsl_dory2_gdp_decode_bf16_gfx1201_call(
                dq, dk, dv, da, db, dal, ddtb, dst, dout, M, kKH, kVH, stream);
        };
        CHECK(launch_fn() == 0);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);

        std::vector<uint16_t> o_bf16(o_elems);
        std::vector<float> s_got(cv.s0.size());
        CHECK(hipMemcpy(o_bf16.data(), dout, o_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(s_got.data(), dst, s_got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        std::vector<float> o_got(o_elems);
        for (size_t i = 0; i < o_elems; ++i) o_got[i] = bf16_to_f32(o_bf16[i]);

        const ErrStats eo = compute_err(o_got, o_ref);
        const ErrStats es = compute_err(s_got, s_ref);

        float avg_us = 0.0f;
        double wall_us = 0.0;
        if (bench) {
            const int warmup = 15;
            const int reps = (M >= 512) ? 30 : 100;
            for (int i = 0; i < warmup; ++i) {
                CHECK(hipMemcpyAsync(dst, cv.s0.data(), cv.s0.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess);
                CHECK(launch_fn() == 0);
            }
            CHECK(hipStreamSynchronize(stream) == hipSuccess);
            hipEvent_t e0{}, e1{};
            CHECK(hipEventCreate(&e0) == hipSuccess);
            CHECK(hipEventCreate(&e1) == hipSuccess);
            auto t0 = std::chrono::steady_clock::now();
            CHECK(hipEventRecord(e0, stream) == hipSuccess);
            for (int i = 0; i < reps; ++i) CHECK(launch_fn() == 0);
            CHECK(hipEventRecord(e1, stream) == hipSuccess);
            CHECK(hipStreamSynchronize(stream) == hipSuccess);
            auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            CHECK(hipEventElapsedTime(&ms, e0, e1) == hipSuccess);
            avg_us = (ms * 1000.0f) / static_cast<float>(reps);
            wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(reps);
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }

        std::printf("[GDP M=%4d %-30s adv=%d] out_rel=%.3e out_max=%.3e | st_rel=%.3e st_max=%.3e",
                    M, force_variant.c_str(), adversarial ? 1 : 0, eo.rel_l2, eo.max_abs, es.rel_l2, es.max_abs);
        if (bench) {
            const double bytes = static_cast<double>(
                (cv.q.size() + cv.k.size() + cv.v.size() + cv.a.size() + cv.b.size() + cv.alog.size() + cv.dtb.size() + o_elems) * 2u
                + cv.s0.size() * 8u);
            const double gbps = (bytes / 1e9) / (avg_us / 1e6);
            std::printf(" | ev=%.2f us wall=%.2f us (%.1f GB/s)", avg_us, wall_us, gbps);
        }
        std::printf("\n");

        CHECK(eo.rel_l2 < out_tol);
        CHECK(es.rel_l2 < st_tol);
        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(da);
        (void)hipFree(db); (void)hipFree(dal); (void)hipFree(ddtb); (void)hipFree(dst); (void)hipFree(dout);
        return;
    }

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(g, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[dory2_gdp M=%d %s] compile failed: %s\n", M, force_variant.c_str(), st.message.c_str());
    CHECK(st.is_ok());

    Bindings bind(exec);
    CHECK(bind.set_input(0, dq).is_ok());
    CHECK(bind.set_input(1, dk).is_ok());
    CHECK(bind.set_input(2, dv).is_ok());
    CHECK(bind.set_input(3, da).is_ok());
    CHECK(bind.set_input(4, db).is_ok());
    CHECK(bind.set_input(5, dal).is_ok());
    CHECK(bind.set_input(6, ddtb).is_ok());
    CHECK(bind.set_input(7, dst).is_ok());
    CHECK(bind.set_output(0, dout).is_ok());

    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<uint16_t> o_bf16(o_elems);
    std::vector<float> s_got(cv.s0.size());
    CHECK(hipMemcpy(o_bf16.data(), dout, o_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s_got.data(), dst, s_got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    std::vector<float> o_got(o_elems);
    for (size_t i = 0; i < o_elems; ++i) o_got[i] = bf16_to_f32(o_bf16[i]);

    const ErrStats eo = compute_err(o_got, o_ref);
    const ErrStats es = compute_err(s_got, s_ref);

    float avg_us = 0.0f;
    double wall_us = 0.0;
    if (bench) {
        const int warmup = 15;
        const int reps = (M >= 512) ? 30 : 80;
        for (int i = 0; i < warmup; ++i) {
            CHECK(hipMemcpyAsync(dst, cv.s0.data(), cv.s0.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess);
            CHECK(exec.run(bind, stream).is_ok());
        }
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        hipEvent_t e0{}, e1{};
        CHECK(hipEventCreate(&e0) == hipSuccess);
        CHECK(hipEventCreate(&e1) == hipSuccess);
        auto t0 = std::chrono::steady_clock::now();
        CHECK(hipEventRecord(e0, stream) == hipSuccess);
        for (int i = 0; i < reps; ++i) {
            CHECK(exec.run(bind, stream).is_ok());
        }
        CHECK(hipEventRecord(e1, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        auto t1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        CHECK(hipEventElapsedTime(&ms, e0, e1) == hipSuccess);
        avg_us = (ms * 1000.0f) / static_cast<float>(reps);
        wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(reps);
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    }

    const char* tag = force_variant.empty() ? "auto" : force_variant.c_str();
    std::printf("[GDP M=%4d %-30s adv=%d] out_rel=%.3e out_max=%.3e | st_rel=%.3e st_max=%.3e",
                M, tag, adversarial ? 1 : 0, eo.rel_l2, eo.max_abs, es.rel_l2, es.max_abs);
    if (bench) {
        const double bytes = static_cast<double>(
            (cv.q.size() + cv.k.size() + cv.v.size() + cv.a.size() + cv.b.size() + cv.alog.size() + cv.dtb.size() + o_elems) * 2u
            + cv.s0.size() * 8u);
        const double gbps = (bytes / 1e9) / (avg_us / 1e6);
        std::printf(" | ev=%.2f us wall=%.2f us (%.1f GB/s)", avg_us, wall_us, gbps);
    }
    std::printf("\n");

    CHECK(eo.rel_l2 < out_tol);
    CHECK(es.rel_l2 < st_tol);

    (void)hipFree(dq);
    (void)hipFree(dk);
    (void)hipFree(dv);
    (void)hipFree(da);
    (void)hipFree(db);
    (void)hipFree(dal);
    (void)hipFree(ddtb);
    (void)hipFree(dst);
    (void)hipFree(dout);
}

void run_state_carry_test(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    constexpr int M_PF = 64;
    constexpr int M_DC = 2;
    const auto cv = make_case(M_PF + M_DC, 9001u, false);
    std::vector<float> s_ref = cv.s0;
    std::vector<float> o_ref;
    gdp_ref_fp32(M_PF + M_DC, kKH, kVH, cv.q, cv.k, cv.v, cv.a, cv.b, cv.alog, cv.dtb, s_ref, o_ref);

    void* dst = upload(cv.s0);
    auto run_slice = [&](int t0, int len, std::vector<float>& o_got) {
        std::vector<uint16_t> q(cv.q.begin() + static_cast<ptrdiff_t>(t0) * kKH * kDK,
                                cv.q.begin() + static_cast<ptrdiff_t>(t0 + len) * kKH * kDK);
        std::vector<uint16_t> k(cv.k.begin() + static_cast<ptrdiff_t>(t0) * kM * kKH * kDK,
                                cv.k.begin() + static_cast<ptrdiff_t>(t0 + len) * kM * kKH * kDK);
        std::vector<uint16_t> v(cv.v.begin() + static_cast<ptrdiff_t>(t0) * kM * kVH * kDV,
                                cv.v.begin() + static_cast<ptrdiff_t>(t0 + len) * kM * kVH * kDV);
        std::vector<uint16_t> a(cv.a.begin() + static_cast<ptrdiff_t>(t0) * kVH,
                                cv.a.begin() + static_cast<ptrdiff_t>(t0 + len) * kVH);
        std::vector<uint16_t> b(cv.b.begin() + static_cast<ptrdiff_t>(t0) * kM * kVH,
                                cv.b.begin() + static_cast<ptrdiff_t>(t0 + len) * kM * kVH);
        void* dq = upload(q);
        void* dk = upload(k);
        void* dv = upload(v);
        void* da = upload(a);
        void* db = upload(b);
        void* dal = upload(cv.alog);
        void* ddtb = upload(cv.dtb);
        void* dout = nullptr;
        const size_t o_elems = static_cast<size_t>(len) * kVH * kDV;
        CHECK(hipMalloc(&dout, o_elems * sizeof(uint16_t)) == hipSuccess);

        GraphBuilder gb(opset, "core", 2);
        uint32_t tq, tk, tv, ta, tb, tal, tdt, tst;
        CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {len, kKH, kDK}), tq).is_ok());
        CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {len, kM, kKH, kDK}), tk).is_ok());
        CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {len, kM, kVH, kDV}), tv).is_ok());
        CHECK(gb.add_input("a", TensorDesc::make_dense(DType::BF16, {len, kVH}), ta).is_ok());
        CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {len, kM, kVH}), tb).is_ok());
        CHECK(gb.add_input("a_log", TensorDesc::make_dense(DType::BF16, {kVH}), tal).is_ok());
        CHECK(gb.add_input("dt_bias", TensorDesc::make_dense(DType::BF16, {kVH}), tdt).is_ok());
        CHECK(gb.add_input("state", TensorDesc::make_dense(DType::FP32, {kVH, kDK, kDV}), tst).is_ok());
        std::vector<uint32_t> outs;
        CHECK(gb.add_node("core", "dory2_gdp", {tq, tk, tv, ta, tb, tal, tdt, tst}, 1, AttrMap{}, {}, outs).is_ok());
        CHECK(gb.mark_output(outs[0], "out").is_ok());
        Graph g;
        CHECK(gb.finalize(g).is_ok());

        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        Executable exec;
        CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        Bindings bind(exec);
        bind.set_input(0, dq); bind.set_input(1, dk); bind.set_input(2, dv);
        bind.set_input(3, da); bind.set_input(4, db); bind.set_input(5, dal);
        bind.set_input(6, ddtb); bind.set_input(7, dst);
        bind.set_output(0, dout);
        CHECK(exec.run(bind, stream).is_ok());
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        std::vector<uint16_t> ob(o_elems);
        CHECK(hipMemcpy(ob.data(), dout, o_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < o_elems; ++i) o_got.push_back(bf16_to_f32(ob[i]));
        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv);
        (void)hipFree(da); (void)hipFree(db); (void)hipFree(dal); (void)hipFree(ddtb);
        (void)hipFree(dout);
    };

    std::vector<float> o_got;
    run_slice(0, M_PF, o_got);
    run_slice(M_PF, 1, o_got);
    run_slice(M_PF + 1, 1, o_got);
    std::vector<float> s_got(cv.s0.size());
    CHECK(hipMemcpy(s_got.data(), dst, s_got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    (void)hipFree(dst);

    const ErrStats eo = compute_err(o_got, o_ref);
    const ErrStats es = compute_err(s_got, s_ref);
    std::printf("[GDP state-carry 64+1+1] out_rel=%.3e out_max=%.3e | st_rel=%.3e st_max=%.3e\n",
                eo.rel_l2, eo.max_abs, es.rel_l2, es.max_abs);
    CHECK(eo.rel_l2 < 1.5e-2f);
    CHECK(es.rel_l2 < 1.5e-2f);
}

} // namespace

int main() {
    const int dev = select_gfx1201();
    CHECK(dev >= 0);
    CHECK(hipSetDevice(dev) == hipSuccess);
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, dev) == hipSuccess);
    std::printf("[test_dory2_gdp] using dev %d: %s (%s)\n", dev, prop.name, prop.gcnArchName);

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    // Auto-dispatch graph check (M=1 -> decode, M>=2 -> 3-stage T_WS WY prefill w/ workspace)
    run_case(opset, kernels, stream, 1, "", false, true, 1e-2f, 2e-3f, 1337u);
    run_case(opset, kernels, stream, 7, "", false, true, 2e-2f, 2e-2f, 1338u);
    run_case(opset, kernels, stream, 15, "", false, true, 2e-2f, 2e-2f, 1339u);

    // Forced decode parity & timing (including multi-token race check & adversarial)
    run_case(opset, kernels, stream, 1, "flydsl_dory2_gdp_decode_bf16", false, true, 1e-2f, 2e-3f, 1337u);
    run_case(opset, kernels, stream, 4, "flydsl_dory2_gdp_decode_bf16", false, true, 1e-2f, 2e-3f, 1345u);
    run_case(opset, kernels, stream, 64, "flydsl_dory2_gdp_decode_bf16", true, false, 1e-2f, 1e-2f, 4242u);

    // Auto-dispatched 3-stage L3-windowed WY prefill (exercises workspace_fn + outer window loop!)
    run_case(opset, kernels, stream, 16, "", false, true, 2e-2f, 2e-2f, 1340u);
    run_case(opset, kernels, stream, 47, "", false, true, 2e-2f, 2e-2f, 1344u);
    run_case(opset, kernels, stream, 64, "", false, true, 2e-2f, 2e-2f, 1341u);
    run_case(opset, kernels, stream, 256, "", false, true, 2e-2f, 2e-2f, 1342u);
    run_case(opset, kernels, stream, 513, "", false, true, 2e-2f, 2e-2f, 1346u);
    run_case(opset, kernels, stream, 1024, "", false, true, 2e-2f, 2e-2f, 1343u);
    run_case(opset, kernels, stream, 2048, "", false, true, 2e-2f, 2e-2f, 1347u);

    // Adversarial near-collinear keys + high beta + slow decay
    run_case(opset, kernels, stream, 64, "", true, false, 4e-2f, 4e-2f, 4242u);

    // State continuity: prefill(64) -> decode(1) -> decode(1)
    run_state_carry_test(opset, kernels, stream);

    // Snapshot parity: dory2_gdp_snap(M=4, snap_toks=3, slot=2, n_slots=4) == sequential M=1 states
    {
        constexpr int M = 4, n_slots = 4, slot = 2, snap_toks = 3;
        constexpr int64_t stride = (static_cast<int64_t>(kVH) * kDK * kDV + 63) & ~int64_t{63};
        const auto cv = make_case(M, 7777u, false);
        std::vector<std::vector<float>> ref_snaps(snap_toks);
        std::vector<float> s_seq = cv.s0;
        std::vector<float> o_seq_all(static_cast<size_t>(M) * kVH * kDV);
        for (int t = 0; t < M; ++t) {
            std::vector<uint16_t> qt(cv.q.begin() + static_cast<ptrdiff_t>(t) * kKH * kDK,
                                     cv.q.begin() + static_cast<ptrdiff_t>(t + 1) * kKH * kDK);
            std::vector<uint16_t> kt(cv.k.begin() + static_cast<ptrdiff_t>(t) * kM * kKH * kDK,
                                     cv.k.begin() + static_cast<ptrdiff_t>(t + 1) * kM * kKH * kDK);
            std::vector<uint16_t> vt(cv.v.begin() + static_cast<ptrdiff_t>(t) * kM * kVH * kDV,
                                     cv.v.begin() + static_cast<ptrdiff_t>(t + 1) * kM * kVH * kDV);
            std::vector<uint16_t> at(cv.a.begin() + static_cast<ptrdiff_t>(t) * kVH,
                                     cv.a.begin() + static_cast<ptrdiff_t>(t + 1) * kVH);
            std::vector<uint16_t> bt(cv.b.begin() + static_cast<ptrdiff_t>(t) * kM * kVH,
                                     cv.b.begin() + static_cast<ptrdiff_t>(t + 1) * kM * kVH);
            std::vector<float> ot;
            gdp_ref_fp32(1, kKH, kVH, qt, kt, vt, at, bt, cv.alog, cv.dtb, s_seq, ot);
            if (t < snap_toks) ref_snaps[t] = s_seq;
            std::copy(ot.begin(), ot.end(), o_seq_all.begin() + static_cast<ptrdiff_t>(t) * kVH * kDV);
        }
        GraphBuilder gb(opset, "core", 2);
        uint32_t tq=0, tk=0, tv=0, ta=0, tb=0, tal=0, tdt=0, tst=0, tsn=0;
        CHECK(gb.add_input("q", TensorDesc::make_dense(DType::BF16, {M, kKH, kDK}), tq).is_ok());
        CHECK(gb.add_input("k", TensorDesc::make_dense(DType::BF16, {M, kM, kKH, kDK}), tk).is_ok());
        CHECK(gb.add_input("v", TensorDesc::make_dense(DType::BF16, {M, kM, kVH, kDV}), tv).is_ok());
        CHECK(gb.add_input("a", TensorDesc::make_dense(DType::BF16, {M, kVH}), ta).is_ok());
        CHECK(gb.add_input("b", TensorDesc::make_dense(DType::BF16, {M, kM, kVH}), tb).is_ok());
        CHECK(gb.add_input("al", TensorDesc::make_dense(DType::BF16, {kVH}), tal).is_ok());
        CHECK(gb.add_input("dt", TensorDesc::make_dense(DType::BF16, {kVH}), tdt).is_ok());
        CHECK(gb.add_input("st", TensorDesc::make_dense(DType::FP32, {kVH, kDK, kDV}), tst).is_ok());
        CHECK(gb.add_input("sn", TensorDesc::make_dense(DType::FP32, {snap_toks, n_slots * stride}), tsn).is_ok());
        AttrMap attrs;
        attrs.set("slot", static_cast<int64_t>(slot));
        attrs.set("n_slots", static_cast<int64_t>(n_slots));
        std::vector<uint32_t> outs;
        CHECK(gb.add_node("core", "dory2_gdp_snap", {tq, tk, tv, ta, tb, tal, tdt, tst, tsn}, 1, attrs, {}, outs).is_ok());
        CHECK(gb.mark_output(outs[0], "out").is_ok());
        Graph g; CHECK(gb.finalize(g).is_ok());
        CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201";
        Executable exec; CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
        void* dq=upload(cv.q); void* dk=upload(cv.k); void* dv=upload(cv.v);
        void* da=upload(cv.a); void* db=upload(cv.b); void* dal=upload(cv.alog);
        void* ddtb=upload(cv.dtb); void* dst=upload(cv.s0);
        void* dsn=nullptr; void* dout=nullptr;
        const size_t sn_elems = static_cast<size_t>(snap_toks) * n_slots * stride;
        CHECK(hipMalloc(&dsn, sn_elems * sizeof(float)) == hipSuccess);
        CHECK(hipMemset(dsn, 0, sn_elems * sizeof(float)) == hipSuccess);
        CHECK(hipMalloc(&dout, o_seq_all.size() * sizeof(uint16_t)) == hipSuccess);
        Bindings bind(exec);
        CHECK(bind.set_input(0,dq).is_ok() && bind.set_input(1,dk).is_ok() && bind.set_input(2,dv).is_ok() &&
              bind.set_input(3,da).is_ok() && bind.set_input(4,db).is_ok() && bind.set_input(5,dal).is_ok() &&
              bind.set_input(6,ddtb).is_ok() && bind.set_input(7,dst).is_ok() && bind.set_input(8,dsn).is_ok() &&
              bind.set_output(0,dout).is_ok());
        CHECK(exec.run(bind, stream).is_ok());
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        std::vector<float> hsn(sn_elems);
        CHECK(hipMemcpy(hsn.data(), dsn, sn_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        for (int t = 0; t < snap_toks; ++t) {
            for (int sl = 0; sl < n_slots; ++sl) {
                const float* p = hsn.data() + (static_cast<size_t>(t) * n_slots + sl) * stride;
                if (sl == slot) {
                    std::vector<float> got(p, p + cv.s0.size());
                    const ErrStats es = compute_err(got, ref_snaps[t]);
                    std::printf("[GDP SNAP t=%d slot=%d] st_rel=%.3e st_max=%.3e\n", t, sl, es.rel_l2, es.max_abs);
                    CHECK(es.rel_l2 < 2e-3f);
                } else {
                    float nz = 0.0f;
                    for (int64_t i = 0; i < stride; ++i) nz += std::fabs(p[i]);
                    CHECK(nz == 0.0f);
                }
            }
        }
        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(da);
        (void)hipFree(db); (void)hipFree(dal); (void)hipFree(ddtb); (void)hipFree(dst);
        (void)hipFree(dsn); (void)hipFree(dout);
    }

    (void)hipStreamDestroy(stream);
    kernels.unload_modules();
    TEST_MAIN_END();
}
