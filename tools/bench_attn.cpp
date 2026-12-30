// bench_attn: deterministic, fixed-shape attention kernel benchmark for Loom.
//
// Zero model files, zero tokenizer drift, zero `shape Δ`.
// Allocates synthetic BF16 / INT8 (g32_fp16) Q/K/V buffers, runs warmup +
// back-to-back GPU-event-timed batches across multiple rounds, verifies finite
// non-zero outputs, and reports median µs, spread %, exact TFLOP/s, and GB/s.

#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace loom;

namespace {

bool hip_check(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "[bench_attn] HIP error (%s): %s\n", msg, hipGetErrorString(e));
        return false;
    }
    return true;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    mant += 0x1000u;
    if (mant & 0x800000u) { mant = 0; return static_cast<uint16_t>(sign | ((exp + 1) << 10)); }
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

struct CaseSpec {
    const char* id;
    const char* op;         // "sdpa_kv" or "sdpa_kv_i8"
    const char* shape_str;
    const char* note;
    int32_t M;
    int32_t S_k;
    int32_t kv_cap;
    int32_t HQ;
    int32_t HKV;
    int32_t D;
    bool causal;
    int32_t sliding_window;
    int32_t calls;
    int32_t iters;          // launches per timed batch
};

struct CaseResult {
    const CaseSpec* spec = nullptr;
    std::string variant_id;
    double med_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    double spread_pct = 0.0;   // (max-min)/median*100 (raw range, backward-compatible)
    double noise_pct = 0.0;    // 95% CI half-width of the median, % of median
    double se_pct = 0.0;       // standard error of the median, % of median
    double iqr_pct = 0.0;      // sample dispersion (not the median CI)
    double mad_pct = 0.0;      // sample MAD (not the median CI)
    int rounds_done = 0;
    double tflops = 0.0;
    double gbs = 0.0;
    bool finite_ok = false;
    double out_l2 = 0.0;
};

double median_sorted(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

double quantile_sorted(const std::vector<double>& v, double q) {
    if (v.empty()) return 0.0;
    if (v.size() == 1u) return v[0];
    const double pos = q * static_cast<double>(v.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(v.size() - 1u, lo + 1u);
    const double frac = pos - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// Two-sided 95% Student-t critical value for df = n-1.
double t95_for_n(size_t n) {
    static const double kT95[] = {
        0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
        2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    };
    if (n < 2u) return 0.0;
    if (n <= 21u) return kT95[n - 1u];
    return 1.96 + 2.0 / static_cast<double>(n);
}

void compute_case_stats(const std::vector<double>& unsorted, CaseResult& res) {
    std::vector<double> v = unsorted;
    std::sort(v.begin(), v.end());
    res.min_us = v.front();
    res.max_us = v.back();
    res.med_us = median_sorted(v);
    const size_t n = v.size();
    const double p25 = quantile_sorted(v, 0.25);
    const double p75 = quantile_sorted(v, 0.75);
    std::vector<double> devs;
    devs.reserve(n);
    for (double x : v) devs.push_back(std::fabs(x - res.med_us));
    std::sort(devs.begin(), devs.end());
    const double mad = median_sorted(devs);
    if (res.med_us > 0.0) {
        res.spread_pct = (res.max_us - res.min_us) / res.med_us * 100.0;
        res.iqr_pct = (p75 - p25) / res.med_us * 100.0;
        res.mad_pct = mad / res.med_us * 100.0;
        // Standard error of the sample median (robust normal approximation):
        // SE(median) ~= 1.2533 * sigma / sqrt(n), with sigma ~= 1.4826 * MAD.
        if (n >= 3u) {
            res.se_pct = 1.2533 * 1.4826 * res.mad_pct / std::sqrt(static_cast<double>(n));
            const double ci95_mad = t95_for_n(n) * res.se_pct;
            // Guard against sparse-but-large outliers (MAD can collapse when
            // >50% of samples are identical): add a range-based uncertainty floor.
            const double ci95_range = res.spread_pct / (1.5 * std::sqrt(static_cast<double>(n)));
            res.noise_pct = std::max(ci95_mad, ci95_range);
        } else {
            res.se_pct = 0.0;
            res.noise_pct = 0.0;
        }
    } else {
        res.spread_pct = res.iqr_pct = res.mad_pct = res.se_pct = res.noise_pct = 0.0;
    }
    res.rounds_done = static_cast<int>(n);
}

bool verify_bf16_finite(void* d_ptr, size_t n, hipStream_t stream, double& out_l2) {
    const size_t check_n = std::min<size_t>(n, 4096u);
    std::vector<uint16_t> h(check_n);
    if (!hip_check(hipMemcpyAsync(h.data(), d_ptr, check_n * 2u, hipMemcpyDeviceToHost, stream), "D2H check")) return false;
    if (!hip_check(hipStreamSynchronize(stream), "sync check")) return false;
    double s2 = 0.0;
    for (uint16_t v : h) {
        const float f = bf16_to_f32(v);
        if (!std::isfinite(f)) return false;
        s2 += static_cast<double>(f) * static_cast<double>(f);
    }
    out_l2 = std::sqrt(s2);
    return out_l2 > 0.0;
}

bool run_case(const OpsetRegistry& opset, const KernelRegistry& kernels,
              hipStream_t stream, const CaseSpec& c, bool is_i8,
              void* d_k, void* d_v, void* d_ks, void* d_vs,
              void* d_q, void* d_y, void* d_seq, void* d_ws, size_t ws_bytes,
              int warmup, int min_rounds, int max_rounds, double target_noise_pct,
              CaseResult& res) {
    res.spec = &c;
    const OpSchema* schema = opset.resolve("core", c.op, 2);
    if (!schema) {
        std::fprintf(stderr, "[bench_attn] missing schema core.%s@v2\n", c.op);
        return false;
    }

    TensorDesc qd = TensorDesc::make_dense(DType::BF16, {c.M, c.HQ, c.D});
    TensorDesc kd = TensorDesc::make_dense(is_i8 ? DType::INT8 : DType::BF16, {c.kv_cap, c.HKV, c.D});
    TensorDesc vd = kd;
    TensorDesc sd = TensorDesc::make_dense(DType::INT32, {1});
    TensorDesc yd = qd;

    AttrMap attrs;
    attrs.set("scale", 1.0 / std::sqrt(static_cast<double>(c.D)));
    attrs.set("causal", c.causal);
    attrs.set("sliding_window", static_cast<int64_t>(c.sliding_window));
    if (!is_i8) attrs.set("tiled", true);

    std::vector<TensorDesc> in_descs;
    std::vector<TensorDesc> out_descs = {yd};
    std::vector<void*> bufs;
    if (is_i8) {
        const int64_t groups = c.D / 32;
        TensorDesc scd = TensorDesc::make_dense(DType::FP16, {c.kv_cap, c.HKV, groups});
        in_descs = {qd, kd, vd, scd, scd, sd};
        bufs = {d_q, d_k, d_v, d_ks, d_vs, d_seq, d_y};
    } else {
        in_descs = {qd, kd, vd, sd};
        bufs = {d_q, d_k, d_v, d_seq, d_y};
    }

    KernelMatchQuery q;
    q.op_id = schema->id;
    q.arch = "gfx1201";
    q.device = DeviceType::Hip;
    q.inputs = &in_descs;
    q.outputs = &out_descs;
    q.attrs = &attrs;
    const KernelEntry* ke = kernels.select(q);
    if (!ke) {
        std::fprintf(stderr, "[bench_attn] no kernel matched for %s (core.%s@v2)\n", c.id, c.op);
        return false;
    }
    res.variant_id = ke->variant_id;
    size_t need_ws = ke->workspace_fn ? ke->workspace_fn(q) : 0;
    if (need_ws > ws_bytes) {
        std::fprintf(stderr, "[bench_attn] workspace too small for %s: need %zu, have %zu\n", c.id, need_ws, ws_bytes);
        return false;
    }

    const int32_t seq_val = c.S_k;
    if (!hip_check(hipMemcpyAsync(d_seq, &seq_val, sizeof(int32_t), hipMemcpyHostToDevice, stream), "H2D seq")) return false;
    if (!hip_check(hipStreamSynchronize(stream), "sync seq")) return false;

    LaunchContext ctx;
    ctx.stream = stream;
    ctx.workspace = d_ws;
    ctx.workspace_bytes = ws_bytes;
    ctx.inputs = in_descs.data();
    ctx.num_inputs = static_cast<uint32_t>(in_descs.size());
    ctx.outputs = out_descs.data();
    ctx.num_outputs = 1;
    ctx.attrs = &attrs;

    for (int i = 0; i < warmup; ++i) {
        Status st = ke->launch(bufs.data(), ctx);
        if (!st) {
            std::fprintf(stderr, "[bench_attn] warmup launch failed for %s: %s\n", c.id, st.message.c_str());
            return false;
        }
    }
    if (!hip_check(hipStreamSynchronize(stream), "sync warmup")) return false;

    res.finite_ok = verify_bf16_finite(d_y, static_cast<size_t>(c.M) * c.HQ * c.D, stream, res.out_l2);
    if (!res.finite_ok) {
        std::fprintf(stderr, "[bench_attn] FAILED finite/non-zero check for %s (l2=%.4g)\n", c.id, res.out_l2);
        return false;
    }

    hipEvent_t e0 = nullptr, e1 = nullptr;
    if (!hip_check(hipEventCreate(&e0), "create e0") || !hip_check(hipEventCreate(&e1), "create e1")) return false;

    std::vector<double> samples_us;
    samples_us.reserve(static_cast<size_t>(max_rounds));
    for (int r = 0; r < max_rounds; ++r) {
        if (!hip_check(hipEventRecord(e0, stream), "rec e0")) return false;
        for (int i = 0; i < c.iters; ++i) {
            Status st = ke->launch(bufs.data(), ctx);
            if (!st) {
                std::fprintf(stderr, "[bench_attn] launch failed for %s: %s\n", c.id, st.message.c_str());
                return false;
            }
        }
        if (!hip_check(hipEventRecord(e1, stream), "rec e1") ||
            !hip_check(hipEventSynchronize(e1), "sync e1")) return false;
        float ms = 0.0f;
        if (!hip_check(hipEventElapsedTime(&ms, e0, e1), "elapsed")) return false;
        samples_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(c.iters));
        // Adaptive rounds: after the minimum sample count, keep going until the
        // 95% CI half-width of the median is <= target (up to max_rounds).
        // This measures uncertainty of the reported median, not single-sample
        // dispersion, and averages through clock/power drift.
        if (r + 1 >= min_rounds) {
            compute_case_stats(samples_us, res);
            if (res.noise_pct <= target_noise_pct) break;
        }
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);

    compute_case_stats(samples_us, res);

    // Effective KV length per query row (causal/sliding aware).
    double eff_sk = static_cast<double>(c.S_k);
    if (c.sliding_window > 0) eff_sk = std::min(eff_sk, static_cast<double>(c.sliding_window));
    if (c.causal && c.M > 1) {
        const double start = std::max(0.0, static_cast<double>(c.S_k) - static_cast<double>(c.M));
        double sum = 0.0;
        for (int32_t m = 0; m < c.M; ++m) {
            double hi = std::min<double>(c.S_k, start + m + 1.0);
            double lo = (c.sliding_window > 0) ? std::max(0.0, hi - c.sliding_window) : 0.0;
            sum += (hi - lo);
        }
        eff_sk = sum / static_cast<double>(c.M);
    }

    // QK^T + PV FLOPs: 4 * M * HQ * eff_sk * D.
    const double flops = 4.0 * static_cast<double>(c.M) * c.HQ * eff_sk * c.D;
    res.tflops = flops / (res.med_us * 1e-6) / 1e12;

    // Minimum KV traffic (unique keys/values read across all Q rows) + Q + O.
    const double kv_span = (c.sliding_window > 0 && c.M == 1)
                               ? std::min<double>(c.S_k, c.sliding_window)
                               : static_cast<double>(c.S_k);
    const double bytes_per_kv_elem = is_i8 ? (1.0 + 2.0 / 32.0) : 2.0;
    const double kv_bytes = 2.0 * kv_span * c.HKV * c.D * bytes_per_kv_elem;
    const double qo_bytes = 2.0 * static_cast<double>(c.M) * c.HQ * c.D * 2.0;
    res.gbs = (kv_bytes + qo_bytes) / (res.med_us * 1e-6) / 1e9;
    return true;
}

// Optional steady-state warm-up: keep the GPU busy for a fixed duration before
// running any timed cases so boost clocks / power state settle (and idle->boost
// transients do not land on the first case).
bool stabilize_gpu(const OpsetRegistry& opset, const KernelRegistry& kernels,
                   hipStream_t stream, void* d_k, void* d_v, void* d_q, void* d_y,
                   void* d_seq, void* d_ws, size_t ws_bytes, int ms_total) {
    if (ms_total <= 0) return true;
    const CaseSpec burn = {"burn", "sdpa_kv", "burn", "stabilize", 768, 768, 4096, 16, 4, 128, true, 0, 1, 1};
    const OpSchema* schema = opset.resolve("core", burn.op, 2);
    if (!schema) return true;
    TensorDesc qd = TensorDesc::make_dense(DType::BF16, {burn.M, burn.HQ, burn.D});
    TensorDesc kd = TensorDesc::make_dense(DType::BF16, {burn.kv_cap, burn.HKV, burn.D});
    TensorDesc vd = kd;
    TensorDesc sd = TensorDesc::make_dense(DType::INT32, {1});
    TensorDesc yd = qd;
    AttrMap attrs;
    attrs.set("scale", 1.0 / std::sqrt(static_cast<double>(burn.D)));
    attrs.set("causal", burn.causal);
    attrs.set("sliding_window", static_cast<int64_t>(burn.sliding_window));
    attrs.set("tiled", true);
    std::vector<TensorDesc> in_descs = {qd, kd, vd, sd};
    std::vector<TensorDesc> out_descs = {yd};
    std::vector<void*> bufs = {d_q, d_k, d_v, d_seq, d_y};
    KernelMatchQuery q;
    q.op_id = schema->id;
    q.arch = "gfx1201";
    q.device = DeviceType::Hip;
    q.inputs = &in_descs;
    q.outputs = &out_descs;
    q.attrs = &attrs;
    const KernelEntry* ke = kernels.select(q);
    if (!ke) return true;
    const size_t need_ws = ke->workspace_fn ? ke->workspace_fn(q) : 0;
    if (need_ws > ws_bytes) return true;
    const int32_t seq_val = burn.S_k;
    if (hipMemcpyAsync(d_seq, &seq_val, sizeof(int32_t), hipMemcpyHostToDevice, stream) != hipSuccess) return false;
    LaunchContext ctx;
    ctx.stream = stream;
    ctx.workspace = d_ws;
    ctx.workspace_bytes = ws_bytes;
    ctx.inputs = in_descs.data();
    ctx.num_inputs = static_cast<uint32_t>(in_descs.size());
    ctx.outputs = out_descs.data();
    ctx.num_outputs = 1;
    ctx.attrs = &attrs;
    const auto t0 = std::chrono::steady_clock::now();
    size_t launches = 0;
    while (true) {
        for (int i = 0; i < 32; ++i) {
            Status st = ke->launch(bufs.data(), ctx);
            if (!st) return false;
            ++launches;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (elapsed_ms >= static_cast<double>(ms_total)) break;
    }
    std::fprintf(stderr, "[bench_attn] stabilized GPU for %d ms (%zu launches)\n", ms_total, launches);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool json = false;
    int warmup = 10;
    int rounds = 7;
    int max_rounds = 21;
    double target_noise = 1.0;  // target 95% CI half-width of the median (%)
    int stabilize_ms = 1500;
    int dev_idx = 0;
    std::string json_out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(1, std::atoi(argv[++i]));
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(3, std::atoi(argv[++i]));
        else if (a == "--max-rounds" && i + 1 < argc) max_rounds = std::max(rounds, std::atoi(argv[++i]));
        else if ((a == "--target-ci" || a == "--target-noise") && i + 1 < argc) target_noise = std::max(0.0, std::atof(argv[++i]));
        else if (a == "--stabilize-ms" && i + 1 < argc) stabilize_ms = std::max(0, std::atoi(argv[++i]));
        else if (a == "--device" && i + 1 < argc) dev_idx = std::atoi(argv[++i]);
        else if (a == "--json-out" && i + 1 < argc) { json_out_path = argv[++i]; json = true; }
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: bench_attn [--json] [--json-out FILE] [--warmup N] [--rounds N] [--max-rounds N] [--target-ci PCT] [--stabilize-ms N] [--device IDX]\n"
                        "  noise_pct in JSON = 95%% CI half-width of the median (%% of median); adaptive rounds stop when <= --target-ci.\n");
            return 0;
        }
    }
    if (max_rounds < rounds) max_rounds = rounds;

    int ndev = 0;
    if (!hip_check(hipGetDeviceCount(&ndev), "getDeviceCount") || ndev <= 0) return 1;
    // Prefer discrete GPU when device 0 is an iGPU.
    if (dev_idx == 0 && ndev > 1) {
        hipDeviceProp_t p0{};
        if (hipGetDeviceProperties(&p0, 0) == hipSuccess && p0.integrated) dev_idx = 1;
    }
    if (!hip_check(hipSetDevice(dev_idx), "setDevice")) return 1;

    OpsetRegistry opset;
    if (Status st = register_core_opset_v1(opset); !st) { std::fprintf(stderr, "%s\n", st.message.c_str()); return 1; }
    if (Status st = register_core_opset_v2(opset); !st) { std::fprintf(stderr, "%s\n", st.message.c_str()); return 1; }
    KernelRegistry kernels;
    if (Status st = register_flydsl_kernels_gfx1201(opset, kernels); !st) {
        std::fprintf(stderr, "%s\n", st.message.c_str());
        return 1;
    }
    kernels.init_modules();

    hipStream_t stream = nullptr;
    if (!hip_check(hipStreamCreate(&stream), "streamCreate")) return 1;

    constexpr int32_t MAX_CAP = 131072;
    constexpr int32_t MAX_HKV = 4;
    constexpr int32_t D = 128;
    constexpr int32_t MAX_M = 1024;
    constexpr int32_t MAX_HQ = 16;

    const size_t bf16_kv_bytes = static_cast<size_t>(MAX_CAP) * MAX_HKV * D * sizeof(uint16_t);
    const size_t i8_kv_bytes = static_cast<size_t>(MAX_CAP) * MAX_HKV * D * sizeof(int8_t);
    const size_t i8_sc_bytes = static_cast<size_t>(MAX_CAP) * MAX_HKV * (D / 32) * sizeof(uint16_t);
    const size_t q_bytes = static_cast<size_t>(MAX_M) * MAX_HQ * D * sizeof(uint16_t);
    const size_t ws_bytes = 160ull * 1024ull * 1024ull;

    void *d_q = nullptr, *d_y = nullptr, *d_seq = nullptr, *d_ws = nullptr;
    void *d_k = nullptr, *d_v = nullptr, *d_ks = nullptr, *d_vs = nullptr;
    if (!hip_check(hipMalloc(&d_q, q_bytes), "alloc q") ||
        !hip_check(hipMalloc(&d_y, q_bytes), "alloc y") ||
        !hip_check(hipMalloc(&d_seq, sizeof(int32_t)), "alloc seq") ||
        !hip_check(hipMalloc(&d_ws, ws_bytes), "alloc ws") ||
        !hip_check(hipMalloc(&d_k, bf16_kv_bytes), "alloc k") ||
        !hip_check(hipMalloc(&d_v, bf16_kv_bytes), "alloc v") ||
        !hip_check(hipMalloc(&d_ks, i8_sc_bytes), "alloc ks") ||
        !hip_check(hipMalloc(&d_vs, i8_sc_bytes), "alloc vs")) return 1;

    // Deterministic synthetic fill on host (fast small pattern tiled across GPU buffers).
    {
        constexpr size_t PAT = 4096u;
        std::vector<uint16_t> hq(PAT);
        std::vector<int8_t> hk8(PAT);
        std::vector<uint16_t> hsc(PAT);
        for (size_t i = 0; i < PAT; ++i) {
            const float x = std::sin(static_cast<float>(i) * 0.173f) * 0.5f;
            hq[i] = f32_to_bf16(x);
            hk8[i] = static_cast<int8_t>(std::lround(x * 100.0f));
            hsc[i] = f32_to_fp16(0.01f);
        }
        auto tile_copy = [&](void* dst, size_t total_bytes, const void* pat, size_t pat_bytes) {
            size_t off = 0;
            while (off < total_bytes) {
                size_t n = std::min(pat_bytes, total_bytes - off);
                if (hipMemcpyAsync(static_cast<uint8_t*>(dst) + off, pat, n, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
                off += n;
            }
            return true;
        };
        if (!tile_copy(d_q, q_bytes, hq.data(), hq.size() * 2u) ||
            !tile_copy(d_k, bf16_kv_bytes, hq.data(), hq.size() * 2u) ||
            !tile_copy(d_v, bf16_kv_bytes, hq.data(), hq.size() * 2u) ||
            !tile_copy(d_ks, i8_sc_bytes, hsc.data(), hsc.size() * 2u) ||
            !tile_copy(d_vs, i8_sc_bytes, hsc.data(), hsc.size() * 2u) ||
            !hip_check(hipStreamSynchronize(stream), "sync fill")) return 1;
    }

    if (!stabilize_gpu(opset, kernels, stream, d_k, d_v, d_q, d_y, d_seq, d_ws, ws_bytes, stabilize_ms)) {
        std::fprintf(stderr, "[bench_attn] GPU stabilization failed\n");
        return 1;
    }

    const std::vector<CaseSpec> bf16_cases = {
        {"pf_sdpa_wmma_768_short", "sdpa_kv", "M=768, S_k=768 (BF16)", "fixed S_k=768 causal", 768, 768, 4096, 16, 4, 128, true, 0, 11, 40},
        {"pf_sdpa_wmma_768_128k",  "sdpa_kv", "M=768, S_k=131072 (BF16)", "fixed S_k=128k causal", 768, 131072, 131072, 16, 4, 128, true, 0, 11, 15},
        {"pf_sdpa_wmma_zaya_1024", "sdpa_kv", "M=1024, S_k=1024 (BF16)", "Zaya fixed S_k=1024", 1024, 1024, 4096, 16, 2, 128, true, 0, 40, 40},
        {"pf_sdpa_splitk_16_128k", "sdpa_kv", "M=16, S_k=131072 (BF16)", "DFlash2 Split-K 128k", 16, 131072, 131072, 16, 4, 128, false, 0, 11, 20},
        {"dec_sdpa_bf16_128k",     "sdpa_kv", "M=1, S_k=131072 (BF16)", "LFM3 decode 128k BF16", 1, 131072, 131072, 16, 4, 128, true, 0, 6, 20},
        {"dec_sdpa_slide_short",   "sdpa_kv", "M=1, S_k=256 (BF16)", "LFM3 sliding=256", 1, 256, 4096, 16, 4, 128, true, 256, 5, 60},
    };
    const std::vector<CaseSpec> i8_cases = {
        {"pf_sdpa_i8_128k",  "sdpa_kv_i8", "M=768, S_k=131072 (INT8)", "fixed S_k=128k INT8", 768, 131072, 131072, 16, 4, 128, true, 0, 11, 20},
        {"dec_sdpa_i8_128k", "sdpa_kv_i8", "M=1, S_k=131072 (INT8)", "LFM3 decode 128k INT8", 1, 131072, 131072, 16, 4, 128, true, 0, 11, 30},
    };

    std::vector<CaseResult> results;
    for (const auto& c : bf16_cases) {
        CaseResult r;
        if (!run_case(opset, kernels, stream, c, false, d_k, d_v, d_ks, d_vs, d_q, d_y, d_seq, d_ws, ws_bytes,
                      warmup, rounds, max_rounds, target_noise, r)) return 1;
        results.push_back(std::move(r));
    }

    // Re-fill K/V as INT8 pattern for the INT8 KV cases.
    {
        constexpr size_t PAT = 4096u;
        std::vector<int8_t> hk8(PAT);
        for (size_t i = 0; i < PAT; ++i) hk8[i] = static_cast<int8_t>(std::lround(std::sin(static_cast<float>(i) * 0.173f) * 60.0f));
        size_t off = 0;
        while (off < i8_kv_bytes) {
            size_t n = std::min(hk8.size(), i8_kv_bytes - off);
            if (!hip_check(hipMemcpyAsync(static_cast<uint8_t*>(d_k) + off, hk8.data(), n, hipMemcpyHostToDevice, stream), "fill k8") ||
                !hip_check(hipMemcpyAsync(static_cast<uint8_t*>(d_v) + off, hk8.data(), n, hipMemcpyHostToDevice, stream), "fill v8")) return 1;
            off += n;
        }
        if (!hip_check(hipStreamSynchronize(stream), "sync fill i8")) return 1;
    }
    for (const auto& c : i8_cases) {
        CaseResult r;
        if (!run_case(opset, kernels, stream, c, true, d_k, d_v, d_ks, d_vs, d_q, d_y, d_seq, d_ws, ws_bytes,
                      warmup, rounds, max_rounds, target_noise, r)) return 1;
        results.push_back(std::move(r));
    }

    if (json) {
        FILE* jf = stdout;
        if (!json_out_path.empty()) {
            jf = nullptr;
            if (fopen_s(&jf, json_out_path.c_str(), "wb") != 0 || !jf) {
                std::fprintf(stderr, "[bench_attn] failed to open --json-out: %s\n", json_out_path.c_str());
                return 1;
            }
        }
        std::fprintf(jf, "[\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            std::fprintf(jf, "  {\"id\":\"%s\",\"phase\":\"Attention\",\"op\":\"core.%s@v2\",\"variant\":\"%s\",\"shape\":\"%s\",\"calls\":%d,\"us\":%.2f,\"min_us\":%.2f,\"max_us\":%.2f,\"spread_pct\":%.2f,\"noise_pct\":%.2f,\"se_pct\":%.3f,\"iqr_pct\":%.2f,\"mad_pct\":%.2f,\"rounds\":%d,\"tflops\":%.2f,\"gbs\":%.1f,\"note\":\"%s (spread %.1f%%)\"}%s\n",
                         r.spec->id, r.spec->op, r.variant_id.c_str(), r.spec->shape_str, r.spec->calls,
                         r.med_us, r.min_us, r.max_us, r.spread_pct, r.noise_pct, r.se_pct, r.iqr_pct, r.mad_pct, r.rounds_done,
                         r.tflops, r.gbs, r.spec->note, r.spread_pct, (i + 1 < results.size()) ? "," : "");
        }
        std::fprintf(jf, "]\n");
        if (jf != stdout) std::fclose(jf);
    } else {
        std::printf("%-24s %-34s %9s %16s %7s %9s %7s %s\n",
                    "ID", "Variant", "Median us", "Min-Max us", "Spread", "CI95 +/-", "TFLOP/s", "GB/s");
        for (const auto& r : results) {
            std::printf("%-24s %-34s %9.2f [%6.2f-%6.2f] %6.1f%% +/-%5.2f%% (%2d rnd) %7.2f %7.1f OK(l2=%.2f)\n",
                        r.spec->id, r.variant_id.c_str(), r.med_us, r.min_us, r.max_us,
                        r.spread_pct, r.noise_pct, r.rounds_done, r.tflops, r.gbs, r.out_l2);
        }
    }

    (void)hipFree(d_q); (void)hipFree(d_y); (void)hipFree(d_seq); (void)hipFree(d_ws);
    (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_ks); (void)hipFree(d_vs);
    (void)hipStreamDestroy(stream);
    kernels.unload_modules();
    return 0;
}
