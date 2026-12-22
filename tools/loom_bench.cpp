// loom_bench: native C++20 HIP kernel microbenchmark & ABBA harness.
//
// Zero Python, zero PyTorch. Dynamically loads candidate FlyDSL AOT DLLs
// exported with the standard 4-symbol ABI:
//   int32_t loom_cand_init(void);
//   int32_t loom_cand_load(int32_t device);
//   int32_t loom_cand_unload(void);
//   int32_t loom_cand_entry(void** args);
//
// Modes:
//   Single: --dll <path> --op <copy|add|rmsnorm> --dtype <fp32|fp16|bf16>
//           --rows <R> --cols <C> [--eps <E>] [--warmup W] [--reps N]
//           [--batch B] [--l2-flush-mb MB] [--hip-graph]
//           [--input-dir DIR] [--out-file FILE] [--json]
//   ABBA:   --dll-a <path> --dll-b <path> ... (runs A, B, B, A in same session)

#include "loom/types.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

using InitFn = int32_t (*)();
using LoadFn = int32_t (*)(int32_t);
using UnloadFn = int32_t (*)();
using EntryFn = int32_t (*)(void**);

struct CandDll {
#if defined(_WIN32)
    HMODULE mod = nullptr;
#else
    void* mod = nullptr;
#endif
    InitFn init = nullptr;
    LoadFn load = nullptr;
    UnloadFn unload = nullptr;
    EntryFn entry = nullptr;
    std::string path;

    bool open(const std::string& p, std::string& err) {
        path = p;
#if defined(_WIN32)
        mod = LoadLibraryA(p.c_str());
        if (!mod) {
            err = "LoadLibraryA failed for " + p + " (err=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        init = reinterpret_cast<InitFn>(GetProcAddress(mod, "loom_cand_init"));
        load = reinterpret_cast<LoadFn>(GetProcAddress(mod, "loom_cand_load"));
        unload = reinterpret_cast<UnloadFn>(GetProcAddress(mod, "loom_cand_unload"));
        entry = reinterpret_cast<EntryFn>(GetProcAddress(mod, "loom_cand_entry"));
        if (!init || !load || !unload || !entry) {
            err = "missing required loom_cand_* exports in " + p;
            close();
            return false;
        }
        if (init() != 0) {
            err = "loom_cand_init failed in " + p;
            close();
            return false;
        }
        if (load(-1) != 0) {
            err = "loom_cand_load failed in " + p;
            close();
            return false;
        }
        return true;
#else
        err = "non-Windows dynamic load not implemented yet";
        return false;
#endif
    }

    void close() {
        if (unload) {
            (void)unload();
            unload = nullptr;
        }
#if defined(_WIN32)
        if (mod) {
            FreeLibrary(mod);
            mod = nullptr;
        }
#endif
        init = nullptr;
        load = nullptr;
        entry = nullptr;
    }

    ~CandDll() { close(); }
};

struct Options {
    std::string dll;
    std::string dll_a;
    std::string dll_b;
    std::string op;
    std::string dtype = "fp32";
    std::string arch = "gfx1201";
    std::string input_dir;
    std::string out_file;
    std::string power_label = "n/a";
    int64_t rows = 4;
    int64_t cols = 2048;
    int64_t n_dim = 0; // For linear/linear_wmma: output N dimension (rows=M, cols=K, n_dim=N).
    double eps = 1e-6;
    int warmup = 10;
    int reps = 40;
    int batch = 1;
    int l2_flush_mb = 0;
    bool hip_graph = false;
    bool json = false;
};

struct Stats {
    double median_us = 0.0;
    double p10_us = 0.0;
    double p90_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    double iqr_us = 0.0;
    double mean_us = 0.0;
    double cv = 0.0;
    double gb_s = 0.0;
    double tflops = 0.0;
    double ms_per_window = 0.0;
    double passes_per_s = 0.0;
};

bool read_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    return static_cast<bool>(out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)));
}

int select_device(const std::string& target_arch, hipDeviceProp_t& out_prop) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, i) == hipSuccess) {
            std::string arch(p.gcnArchName);
            if (arch.rfind(target_arch, 0) == 0) {
                out_prop = p;
                return i;
            }
        }
    }
    return -1;
}

double effective_bytes(const std::string& op, size_t elem_size, int64_t rows, int64_t cols, int64_t n_dim) {
    const double n = static_cast<double>(rows) * static_cast<double>(cols);
    const double eb = static_cast<double>(elem_size);
    if (op == "copy") return 2.0 * n * eb;                       // read X, write Y
    if (op == "add" || op == "silu_mul") return 3.0 * n * eb;    // read A, read B, write Y
    if (op == "rmsnorm") return (2.0 * n + static_cast<double>(cols)) * eb; // read X, write Y, read W
    if (op == "linear" || op == "linear_wmma") {
        const double m = static_cast<double>(rows);
        const double k = static_cast<double>(cols);
        const double nd = static_cast<double>(n_dim);
        return (m * k + nd * k + m * nd) * eb;
    }
    return 0.0;
}

double effective_flops(const std::string& op, int64_t rows, int64_t cols, int64_t n_dim) {
    if (op == "linear" || op == "linear_wmma") {
        return 2.0 * static_cast<double>(rows) * static_cast<double>(cols) * static_cast<double>(n_dim);
    }
    return 0.0;
}

Stats compute_stats(std::vector<double> samples_us, double bytes_per_call, double flops_per_call) {
    Stats st;
    if (samples_us.empty()) return st;
    std::sort(samples_us.begin(), samples_us.end());
    const size_t n = samples_us.size();
    auto pct = [&](double p) {
        const double pos = p * static_cast<double>(n - 1);
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, n - 1);
        const double frac = pos - static_cast<double>(lo);
        return samples_us[lo] * (1.0 - frac) + samples_us[hi] * frac;
    };
    st.min_us = samples_us.front();
    st.max_us = samples_us.back();
    st.p10_us = pct(0.10);
    st.median_us = pct(0.50);
    st.p90_us = pct(0.90);
    st.iqr_us = pct(0.75) - pct(0.25);

    double sum = 0.0;
    for (double x : samples_us) sum += x;
    st.mean_us = sum / static_cast<double>(n);
    double var = 0.0;
    for (double x : samples_us) {
        const double d = x - st.mean_us;
        var += d * d;
    }
    if (n > 1 && st.mean_us > 0.0) {
        st.cv = std::sqrt(var / static_cast<double>(n - 1)) / st.mean_us;
    }
    st.ms_per_window = st.median_us / 1000.0;
    if (st.median_us > 0.0) {
        st.passes_per_s = 1e6 / st.median_us;
        st.gb_s = (bytes_per_call / 1e9) / (st.median_us / 1e6);
        st.tflops = (flops_per_call / 1e12) / (st.median_us / 1e6);
    }
    return st;
}

int launch_once(CandDll& cand, const std::string& op,
                void* d_a, void* d_b, void* d_y,
                int32_t rows, int32_t cols, int32_t n_dim, float eps, hipStream_t stream) {
    int32_t n = rows * cols;
    void* st_ptr = static_cast<void*>(stream);
    if (op == "copy") {
        void* args[4] = {&d_a, &d_y, &n, &st_ptr};
        return cand.entry(args);
    }
    if (op == "add" || op == "silu_mul") {
        void* args[5] = {&d_a, &d_b, &d_y, &n, &st_ptr};
        return cand.entry(args);
    }
    if (op == "rmsnorm") {
        void* args[7] = {&d_a, &d_b, &d_y, &rows, &cols, &eps, &st_ptr};
        return cand.entry(args);
    }
    if (op == "linear" || op == "linear_wmma") {
        void* args[7] = {&d_a, &d_b, &d_y, &rows, &n_dim, &cols, &st_ptr};
        return cand.entry(args);
    }
    return -99;
}

bool bench_one(CandDll& cand, const Options& o, size_t elem_size,
               void* d_a, void* d_b, void* d_y, void* d_flush, size_t flush_bytes,
               hipStream_t stream, Stats& out_stats, std::string& err) {
    const int32_t rows = static_cast<int32_t>(o.rows);
    const int32_t cols = static_cast<int32_t>(o.cols);
    const int32_t n_dim = static_cast<int32_t>(o.n_dim);
    const float eps_f = static_cast<float>(o.eps);

    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;

    auto run_batch = [&]() -> bool {
        for (int b = 0; b < o.batch; ++b) {
            const int rc = launch_once(cand, o.op, d_a, d_b, d_y, rows, cols, n_dim, eps_f, stream);
            if (rc != 0) {
                err = "kernel launch returned rc=" + std::to_string(rc);
                return false;
            }
        }
        return true;
    };

    // Warmup + correctness sanity check before timing.
    for (int w = 0; w < o.warmup; ++w) {
        if (!run_batch()) return false;
    }
    hipError_t he = hipStreamSynchronize(stream);
    if (he != hipSuccess) {
        err = std::string("warmup sync failed: ") + hipGetErrorString(he);
        return false;
    }
    he = hipGetLastError();
    if (he != hipSuccess) {
        err = std::string("HIP error after warmup: ") + hipGetErrorString(he);
        return false;
    }

    if (o.hip_graph) {
        he = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (he != hipSuccess) {
            err = std::string("hipStreamBeginCapture failed: ") + hipGetErrorString(he);
            return false;
        }
        const bool ok = run_batch();
        he = hipStreamEndCapture(stream, &graph);
        if (!ok || he != hipSuccess) {
            if (graph) (void)hipGraphDestroy(graph);
            err = ok ? (std::string("hipStreamEndCapture failed: ") + hipGetErrorString(he)) : err;
            return false;
        }
        he = hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
        if (he != hipSuccess) {
            (void)hipGraphDestroy(graph);
            err = std::string("hipGraphInstantiate failed: ") + hipGetErrorString(he);
            return false;
        }
        // Graph warmup.
        for (int w = 0; w < 5; ++w) {
            if (hipGraphLaunch(graph_exec, stream) != hipSuccess) {
                err = "hipGraphLaunch warmup failed";
                (void)hipGraphExecDestroy(graph_exec);
                (void)hipGraphDestroy(graph);
                return false;
            }
        }
        (void)hipStreamSynchronize(stream);
    }

    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    (void)hipEventCreate(&ev_s);
    (void)hipEventCreate(&ev_e);

    std::vector<double> samples_us;
    samples_us.reserve(static_cast<size_t>(o.reps));
    for (int r = 0; r < o.reps; ++r) {
        if (d_flush && flush_bytes > 0) {
            (void)hipMemsetAsync(d_flush, r & 0xFF, flush_bytes, stream);
        }
        (void)hipEventRecord(ev_s, stream);
        if (graph_exec) {
            if (hipGraphLaunch(graph_exec, stream) != hipSuccess) {
                err = "hipGraphLaunch failed";
                break;
            }
        } else {
            if (!run_batch()) break;
        }
        (void)hipEventRecord(ev_e, stream);
        he = hipEventSynchronize(ev_e);
        if (he != hipSuccess) {
            err = std::string("hipEventSynchronize failed: ") + hipGetErrorString(he);
            break;
        }
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, ev_s, ev_e);
        samples_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(o.batch));
    }

    (void)hipEventDestroy(ev_s);
    (void)hipEventDestroy(ev_e);
    if (graph_exec) (void)hipGraphExecDestroy(graph_exec);
    if (graph) (void)hipGraphDestroy(graph);

    if (!err.empty()) return false;
    out_stats = compute_stats(
        std::move(samples_us),
        effective_bytes(o.op, elem_size, o.rows, o.cols, o.n_dim),
        effective_flops(o.op, o.rows, o.cols, o.n_dim));
    return true;
}

void print_stats_json(const char* key, const Stats& s) {
    std::printf("\"%s\":{\"median_us\":%.4f,\"p10_us\":%.4f,\"p90_us\":%.4f,"
                "\"min_us\":%.4f,\"max_us\":%.4f,\"iqr_us\":%.4f,\"mean_us\":%.4f,"
                "\"cv\":%.5f,\"gb_s\":%.3f,\"tflops\":%.3f,\"ms_per_window\":%.6f,\"passes_per_s\":%.2f}",
                key, s.median_us, s.p10_us, s.p90_us, s.min_us, s.max_us, s.iqr_us,
                s.mean_us, s.cv, s.gb_s, s.tflops, s.ms_per_window, s.passes_per_s);
}

bool parse_args(int argc, char** argv, Options& o, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                err = std::string("missing value for ") + flag;
                return {};
            }
            return argv[++i];
        };
        if (a == "--dll") o.dll = need("--dll");
        else if (a == "--dll-a") o.dll_a = need("--dll-a");
        else if (a == "--dll-b") o.dll_b = need("--dll-b");
        else if (a == "--op") o.op = need("--op");
        else if (a == "--dtype") o.dtype = need("--dtype");
        else if (a == "--arch") o.arch = need("--arch");
        else if (a == "--input-dir") o.input_dir = need("--input-dir");
        else if (a == "--out-file") o.out_file = need("--out-file");
        else if (a == "--power-label") o.power_label = need("--power-label");
        else if (a == "--rows") o.rows = std::stoll(need("--rows"));
        else if (a == "--cols") o.cols = std::stoll(need("--cols"));
        else if (a == "--n-dim") o.n_dim = std::stoll(need("--n-dim"));
        else if (a == "--eps") o.eps = std::stod(need("--eps"));
        else if (a == "--warmup") o.warmup = std::stoi(need("--warmup"));
        else if (a == "--reps") o.reps = std::stoi(need("--reps"));
        else if (a == "--batch") o.batch = std::stoi(need("--batch"));
        else if (a == "--l2-flush-mb") o.l2_flush_mb = std::stoi(need("--l2-flush-mb"));
        else if (a == "--hip-graph") o.hip_graph = true;
        else if (a == "--json") o.json = true;
        else { err = "unknown flag: " + a; return false; }
        if (!err.empty()) return false;
    }
    if (o.op != "copy" && o.op != "add" && o.op != "silu_mul" && o.op != "rmsnorm" &&
        o.op != "linear" && o.op != "linear_wmma") {
        err = "--op must be copy, add, silu_mul, rmsnorm, linear, or linear_wmma";
        return false;
    }
    if ((o.op == "linear" || o.op == "linear_wmma") && o.n_dim <= 0) {
        err = "--n-dim must be positive for linear/linear_wmma";
        return false;
    }
    if (o.rows <= 0 || o.cols <= 0 || o.batch <= 0 || o.reps <= 0) {
        err = "rows, cols, batch, reps must be positive";
        return false;
    }
    const bool abba = !o.dll_a.empty() && !o.dll_b.empty();
    if (!abba && o.dll.empty()) {
        err = "provide --dll or both --dll-a and --dll-b";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    std::string err;
    if (!parse_args(argc, argv, o, err)) {
        std::fprintf(stderr, "loom_bench arg error: %s\n", err.c_str());
        return 4;
    }

    loom::DType dt = loom::DType::Invalid;
    if (!loom::dtype_from_name(o.dtype, dt)) {
        std::fprintf(stderr, "loom_bench invalid dtype: %s\n", o.dtype.c_str());
        return 4;
    }
    const size_t elem_size = loom::dtype_size_bytes(dt);
    const size_t n = static_cast<size_t>(o.rows) * static_cast<size_t>(o.cols);
    const bool is_linear = (o.op == "linear" || o.op == "linear_wmma");
    const size_t x_bytes = n * elem_size;
    const size_t b_bytes = (o.op == "rmsnorm")
        ? static_cast<size_t>(o.cols) * elem_size
        : is_linear ? (static_cast<size_t>(o.n_dim) * static_cast<size_t>(o.cols) * elem_size) : x_bytes;
    const size_t y_bytes = is_linear
        ? (static_cast<size_t>(o.rows) * static_cast<size_t>(o.n_dim) * elem_size)
        : x_bytes;

    hipDeviceProp_t prop{};
    const int dev = select_device(o.arch, prop);
    if (dev < 0) {
        std::fprintf(stderr, "loom_bench: no HIP device matching %s\n", o.arch.c_str());
        return 3;
    }
    if (hipSetDevice(dev) != hipSuccess) {
        std::fprintf(stderr, "loom_bench: hipSetDevice(%d) failed\n", dev);
        return 3;
    }

    void *d_a = nullptr, *d_b = nullptr, *d_y = nullptr, *d_flush = nullptr;
    const size_t flush_bytes = (o.l2_flush_mb > 0) ? static_cast<size_t>(o.l2_flush_mb) * 1024u * 1024u : 0u;
    if (hipMalloc(&d_a, x_bytes) != hipSuccess ||
        hipMalloc(&d_b, b_bytes) != hipSuccess ||
        hipMalloc(&d_y, y_bytes) != hipSuccess ||
        (flush_bytes > 0 && hipMalloc(&d_flush, flush_bytes) != hipSuccess)) {
        std::fprintf(stderr, "loom_bench: hipMalloc failed\n");
        return 3;
    }

    if (!o.input_dir.empty()) {
        std::vector<uint8_t> buf_a, buf_b;
        if (!read_bytes(o.input_dir + "/a.bin", buf_a) || buf_a.size() != x_bytes) {
            std::fprintf(stderr, "loom_bench: failed reading %s/a.bin\n", o.input_dir.c_str());
            return 4;
        }
        (void)hipMemcpy(d_a, buf_a.data(), x_bytes, hipMemcpyHostToDevice);
        if (o.op != "copy") {
            if (!read_bytes(o.input_dir + "/b.bin", buf_b) || buf_b.size() != b_bytes) {
                std::fprintf(stderr, "loom_bench: failed reading %s/b.bin\n", o.input_dir.c_str());
                return 4;
            }
            (void)hipMemcpy(d_b, buf_b.data(), b_bytes, hipMemcpyHostToDevice);
        }
    } else {
        (void)hipMemset(d_a, 0x3c, x_bytes);
        (void)hipMemset(d_b, 0x3c, b_bytes);
    }
    (void)hipMemset(d_y, 0, y_bytes);

    hipStream_t stream = nullptr;
    (void)hipStreamCreate(&stream);

    const bool abba = !o.dll_a.empty() && !o.dll_b.empty();
    int rc = 0;

    if (!abba) {
        CandDll cand;
        if (!cand.open(o.dll, err)) {
            std::fprintf(stderr, "loom_bench load error: %s\n", err.c_str());
            rc = 2;
        } else {
            Stats st;
            if (!bench_one(cand, o, elem_size, d_a, d_b, d_y, d_flush, flush_bytes, stream, st, err)) {
                std::fprintf(stderr, "loom_bench run error: %s\n", err.c_str());
                rc = 3;
            } else {
                if (!o.out_file.empty()) {
                    std::vector<uint8_t> out(y_bytes);
                    (void)hipMemcpy(out.data(), d_y, y_bytes, hipMemcpyDeviceToHost);
                    if (!write_bytes(o.out_file, out.data(), out.size())) {
                        std::fprintf(stderr, "loom_bench: failed writing %s\n", o.out_file.c_str());
                        rc = 4;
                    }
                }
                if (o.json) {
                    std::printf("{\"mode\":\"single\",\"device\":\"%s\",\"arch\":\"%s\","
                                "\"sm_mhz\":%d,\"mem_mhz\":%d,\"l2_bytes\":%d,\"wgp_or_cu\":%d,"
                                "\"power_limit\":\"%s\",\"l2_flush_mb\":%d,\"hip_graph\":%s,\"batch\":%d,\"reps\":%d,",
                                prop.name, prop.gcnArchName, prop.clockRate / 1000,
                                prop.memoryClockRate / 1000, prop.l2CacheSize, prop.multiProcessorCount,
                                o.power_label.c_str(), o.l2_flush_mb, o.hip_graph ? "true" : "false",
                                o.batch, o.reps);
                    print_stats_json("stats", st);
                    std::printf("}\n");
                } else {
                    std::printf("%s %s %lldx%lld  median=%.2f us  p10=%.2f  p90=%.2f  iqr=%.2f  cv=%.3f  %.1f GB/s  %.2f passes/s\n",
                                o.op.c_str(), o.dtype.c_str(),
                                static_cast<long long>(o.rows), static_cast<long long>(o.cols),
                                st.median_us, st.p10_us, st.p90_us, st.iqr_us, st.cv,
                                st.gb_s, st.passes_per_s);
                }
            }
        }
    } else {
        // Same-session ABBA interleaved comparison: A1, B1, B2, A2.
        CandDll ca, cb;
        if (!ca.open(o.dll_a, err) || !cb.open(o.dll_b, err)) {
            std::fprintf(stderr, "loom_bench load error: %s\n", err.c_str());
            rc = 2;
        } else {
            Stats a1, b1, b2, a2;
            if (!bench_one(ca, o, elem_size, d_a, d_b, d_y, d_flush, flush_bytes, stream, a1, err) ||
                !bench_one(cb, o, elem_size, d_a, d_b, d_y, d_flush, flush_bytes, stream, b1, err) ||
                !bench_one(cb, o, elem_size, d_a, d_b, d_y, d_flush, flush_bytes, stream, b2, err) ||
                !bench_one(ca, o, elem_size, d_a, d_b, d_y, d_flush, flush_bytes, stream, a2, err)) {
                std::fprintf(stderr, "loom_bench ABBA error: %s\n", err.c_str());
                rc = 3;
            } else {
                const double a_med = 0.5 * (a1.median_us + a2.median_us);
                const double b_med = 0.5 * (b1.median_us + b2.median_us);
                const double a_iqr = std::max(a1.iqr_us, a2.iqr_us);
                const double b_iqr = std::max(b1.iqr_us, b2.iqr_us);
                const double rel_gain = (a_med > 0.0) ? ((a_med - b_med) / a_med) : 0.0;
                std::printf("{\"mode\":\"abba\",\"device\":\"%s\",\"arch\":\"%s\","
                            "\"sm_mhz\":%d,\"mem_mhz\":%d,\"power_limit\":\"%s\","
                            "\"l2_flush_mb\":%d,\"hip_graph\":%s,\"batch\":%d,\"reps\":%d,",
                            prop.name, prop.gcnArchName, prop.clockRate / 1000,
                            prop.memoryClockRate / 1000, o.power_label.c_str(),
                            o.l2_flush_mb, o.hip_graph ? "true" : "false", o.batch, o.reps);
                print_stats_json("a1", a1); std::printf(",");
                print_stats_json("b1", b1); std::printf(",");
                print_stats_json("b2", b2); std::printf(",");
                print_stats_json("a2", a2);
                std::printf(",\"a_median_us\":%.4f,\"b_median_us\":%.4f,"
                            "\"a_max_iqr_us\":%.4f,\"b_max_iqr_us\":%.4f,"
                            "\"b_vs_a_rel_gain\":%.6f}\n",
                            a_med, b_med, a_iqr, b_iqr, rel_gain);
            }
        }
    }

    (void)hipStreamDestroy(stream);
    if (d_flush) (void)hipFree(d_flush);
    (void)hipFree(d_y);
    (void)hipFree(d_b);
    (void)hipFree(d_a);
    return rc;
}
