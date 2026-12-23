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
//   Legacy: --dll <path> --op <copy|add|silu_mul|rmsnorm|linear|linear_wmma> ...
//   Spec:   --spec <json> --dll <path> [--dll-a A --dll-b B] [--out-file FILE] ...
//           Declarative multi-buffer, ring-buffered, multi-launch ABI that supports
//           any FlyDSL kernel (v1/v2 linear, INT4/INT8, MoE, Markov, attention)
//           without recompiling loom_bench.

#include "loom/types.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <variant>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Minimal self-contained JSON parser for --spec
// ---------------------------------------------------------------------------
struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data = nullptr;

    bool is_object() const { return std::holds_alternative<Object>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }

    const Object& as_obj() const { return std::get<Object>(data); }
    const Array& as_arr() const { return std::get<Array>(data); }
    const std::string& as_str() const { return std::get<std::string>(data); }
    double as_num() const { return std::get<double>(data); }
    int64_t as_i64() const { return static_cast<int64_t>(std::llround(std::get<double>(data))); }
    bool as_bool() const { return std::get<bool>(data); }

    const JsonValue* find(const std::string& k) const {
        if (!is_object()) return nullptr;
        const auto& o = as_obj();
        auto it = o.find(k);
        return (it == o.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const auto* v = find(k);
        return (v && v->is_string()) ? v->as_str() : def;
    }
    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        const auto* v = find(k);
        return (v && v->is_number()) ? v->as_i64() : def;
    }
    double get_f64(const std::string& k, double def = 0.0) const {
        const auto* v = find(k);
        return (v && v->is_number()) ? v->as_num() : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const auto* v = find(k);
        return (v && v->is_bool()) ? v->as_bool() : def;
    }
};

struct JsonParser {
    const std::string& s;
    size_t p = 0;

    void skip_ws() {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_val(out, err)) return false;
        skip_ws();
        return true;
    }

    bool parse_str(std::string& out, std::string& err) {
        if (p >= s.size() || s[p] != '"') { err = "expected '\"'"; return false; }
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) { err = "unterminated escape"; return false; }
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_val(JsonValue& out, std::string& err) {
        skip_ws();
        if (p >= s.size()) { err = "unexpected EOF"; return false; }
        char c = s[p];
        if (c == '{') {
            ++p;
            JsonValue::Object obj;
            skip_ws();
            if (p < s.size() && s[p] == '}') { ++p; out.data = std::move(obj); return true; }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (p >= s.size() || s[p] != ':') { err = "expected ':'"; return false; }
                ++p;
                JsonValue v;
                if (!parse_val(v, err)) return false;
                obj[std::move(k)] = std::move(v);
                skip_ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; out.data = std::move(obj); return true; }
                err = "expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++p;
            JsonValue::Array arr;
            skip_ws();
            if (p < s.size() && s[p] == ']') { ++p; out.data = std::move(arr); return true; }
            while (true) {
                JsonValue v;
                if (!parse_val(v, err)) return false;
                arr.push_back(std::move(v));
                skip_ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; out.data = std::move(arr); return true; }
                err = "expected ',' or ']'";
                return false;
            }
        }
        if (c == '"') {
            std::string str;
            if (!parse_str(str, err)) return false;
            out.data = std::move(str);
            return true;
        }
        if (c == 't' && s.compare(p, 4, "true") == 0) { p += 4; out.data = true; return true; }
        if (c == 'f' && s.compare(p, 5, "false") == 0) { p += 5; out.data = false; return true; }
        if (c == 'n' && s.compare(p, 4, "null") == 0) { p += 4; out.data = nullptr; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            char* endp = nullptr;
            const double val = std::strtod(s.c_str() + p, &endp);
            if (endp == s.c_str() + p) { err = "invalid number"; return false; }
            p = static_cast<size_t>(endp - s.c_str());
            out.data = val;
            return true;
        }
        err = std::string("unexpected char: ") + c;
        return false;
    }
};

// ---------------------------------------------------------------------------
// Dynamic DLL loader (4-symbol FlyDSL candidate ABI)
// ---------------------------------------------------------------------------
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
    std::string spec_path;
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
    int64_t n_dim = 0;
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
    if (op == "copy") return 2.0 * n * eb;
    if (op == "add" || op == "silu_mul") return 3.0 * n * eb;
    if (op == "rmsnorm") return (2.0 * n + static_cast<double>(cols)) * eb;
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

// ---------------------------------------------------------------------------
// Generic --spec execution plan
// ---------------------------------------------------------------------------
struct SpecBuf {
    std::string name;
    size_t bytes = 0;
    int ring = 1;
    std::vector<void*> ptrs; // length == ring
};

struct SpecArg {
    enum Kind { Ptr, I32, F32, Stream } kind = Ptr;
    int buf_idx = -1;
    size_t offset = 0;
    bool use_ring = false;
    int32_t i_val = 0;
    float f_val = 0.0f;
};

struct SpecLaunch {
    int dll_slot = 0;
    std::vector<SpecArg> args;
    // Scratch argument storage for zero-allocation calls.
    std::vector<void*> ptr_vals;
    std::vector<int32_t> i32_vals;
    std::vector<float> f32_vals;
    std::vector<void*> arg_ptrs;
};

struct SpecOutput {
    int buf_idx = -1;
    size_t offset = 0;
    size_t bytes = 0;
    std::string file;
};

struct SpecPlan {
    double bytes_per_call = 0.0;
    double flops_per_call = 0.0;
    std::vector<SpecBuf> bufs;
    std::map<std::string, int> buf_map;
    std::map<int, std::string> helper_dll_paths;
    std::vector<SpecLaunch> launches;
    std::vector<SpecOutput> outputs;

    ~SpecPlan() {
        for (auto& b : bufs) {
            for (void* p : b.ptrs) {
                if (p) (void)hipFree(p);
            }
        }
    }

    int launch_all(CandDll& cand0, std::map<int, CandDll*>& helpers, int call_idx, hipStream_t stream) {
        void* st_ptr = static_cast<void*>(stream);
        for (auto& l : launches) {
            CandDll* dll = (l.dll_slot == 0) ? &cand0 : helpers[l.dll_slot];
            if (!dll || !dll->entry) return -98;
            const size_t n = l.args.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = l.args[i];
                if (a.kind == SpecArg::Ptr) {
                    const auto& b = bufs[static_cast<size_t>(a.buf_idx)];
                    const int slot = a.use_ring ? (call_idx % b.ring) : 0;
                    l.ptr_vals[i] = static_cast<uint8_t*>(b.ptrs[static_cast<size_t>(slot)]) + a.offset;
                    l.arg_ptrs[i] = &l.ptr_vals[i];
                } else if (a.kind == SpecArg::I32) {
                    l.i32_vals[i] = a.i_val;
                    l.arg_ptrs[i] = &l.i32_vals[i];
                } else if (a.kind == SpecArg::F32) {
                    l.f32_vals[i] = a.f_val;
                    l.arg_ptrs[i] = &l.f32_vals[i];
                } else {
                    l.arg_ptrs[i] = &st_ptr;
                }
            }
            const int rc = dll->entry(l.arg_ptrs.data());
            if (rc != 0) return rc;
        }
        return 0;
    }
};

bool load_spec(const std::string& path, SpecPlan& plan, std::string& err) {
    std::ifstream in(path);
    if (!in) { err = "cannot open spec file: " + path; return false; }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    JsonValue root;
    JsonParser parser{text};
    if (!parser.parse(root, err) || !root.is_object()) {
        if (err.empty()) err = "spec root must be JSON object";
        return false;
    }
    plan.bytes_per_call = root.get_f64("bytes_per_call", 0.0);
    plan.flops_per_call = root.get_f64("flops_per_call", 0.0);

    if (const auto* darr = root.find("dlls"); darr && darr->is_array()) {
        for (const auto& dv : darr->as_arr()) {
            const int slot = static_cast<int>(dv.get_i64("slot", -1));
            const std::string dp = dv.get_str("path");
            if (slot <= 0 || dp.empty()) { err = "helper dll requires slot > 0 and path"; return false; }
            plan.helper_dll_paths[slot] = dp;
        }
    }

    const auto* barr = root.find("buffers");
    if (!barr || !barr->is_array()) { err = "spec missing buffers array"; return false; }
    for (const auto& bv : barr->as_arr()) {
        SpecBuf sb;
        sb.name = bv.get_str("name");
        sb.bytes = static_cast<size_t>(std::max<int64_t>(bv.get_i64("bytes", 0), 16));
        sb.ring = std::max(1, static_cast<int>(bv.get_i64("ring", 1)));
        const std::string file = bv.get_str("file");
        const bool zero = bv.get_bool("zero", false);
        const bool has_fill = bv.find("fill_byte") != nullptr;
        const int fill_byte = static_cast<int>(bv.get_i64("fill_byte", 0));

        std::vector<uint8_t> host_data;
        if (!file.empty()) {
            if (!read_bytes(file, host_data)) { err = "failed reading buffer file: " + file; return false; }
            if (host_data.size() > sb.bytes) {
                err = "buffer file larger than declared bytes: " + sb.name;
                return false;
            }
        }
        sb.ptrs.resize(static_cast<size_t>(sb.ring), nullptr);
        for (int r = 0; r < sb.ring; ++r) {
            if (hipMalloc(&sb.ptrs[static_cast<size_t>(r)], sb.bytes) != hipSuccess) {
                err = "hipMalloc failed for buffer " + sb.name + " (" + std::to_string(sb.bytes) + "B)";
                return false;
            }
            if (!host_data.empty()) {
                if (host_data.size() < sb.bytes) (void)hipMemset(sb.ptrs[static_cast<size_t>(r)], 0, sb.bytes);
                (void)hipMemcpy(sb.ptrs[static_cast<size_t>(r)], host_data.data(), host_data.size(), hipMemcpyHostToDevice);
            } else if (has_fill) {
                (void)hipMemset(sb.ptrs[static_cast<size_t>(r)], (fill_byte + r) & 0xFF, sb.bytes);
            } else if (zero) {
                (void)hipMemset(sb.ptrs[static_cast<size_t>(r)], 0, sb.bytes);
            }
        }
        const int idx = static_cast<int>(plan.bufs.size());
        plan.buf_map[sb.name] = idx;
        plan.bufs.push_back(std::move(sb));
    }

    const auto* larr = root.find("launches");
    if (!larr || !larr->is_array() || larr->as_arr().empty()) {
        err = "spec missing launches array";
        return false;
    }
    for (const auto& lv : larr->as_arr()) {
        SpecLaunch sl;
        sl.dll_slot = static_cast<int>(lv.get_i64("dll_slot", 0));
        const auto* aarr = lv.find("args");
        if (!aarr || !aarr->is_array()) { err = "launch missing args array"; return false; }
        for (const auto& av : aarr->as_arr()) {
            SpecArg sa;
            const std::string kind = av.get_str("kind");
            if (kind == "ptr") {
                sa.kind = SpecArg::Ptr;
                const std::string bn = av.get_str("buffer");
                auto it = plan.buf_map.find(bn);
                if (it == plan.buf_map.end()) { err = "unknown buffer in launch arg: " + bn; return false; }
                sa.buf_idx = it->second;
                sa.offset = static_cast<size_t>(std::max<int64_t>(av.get_i64("offset", 0), 0));
                sa.use_ring = av.get_bool("use_ring", true);
            } else if (kind == "i32") {
                sa.kind = SpecArg::I32;
                sa.i_val = static_cast<int32_t>(av.get_i64("val", 0));
            } else if (kind == "f32") {
                sa.kind = SpecArg::F32;
                sa.f_val = static_cast<float>(av.get_f64("val", 0.0));
            } else if (kind == "stream") {
                sa.kind = SpecArg::Stream;
            } else {
                err = "unknown arg kind: " + kind;
                return false;
            }
            sl.args.push_back(sa);
        }
        const size_t na = sl.args.size();
        sl.ptr_vals.resize(na, nullptr);
        sl.i32_vals.resize(na, 0);
        sl.f32_vals.resize(na, 0.0f);
        sl.arg_ptrs.resize(na, nullptr);
        plan.launches.push_back(std::move(sl));
    }

    if (const auto* oarr = root.find("outputs"); oarr && oarr->is_array()) {
        for (const auto& ov : oarr->as_arr()) {
            SpecOutput so;
            const std::string bn = ov.get_str("buffer");
            auto it = plan.buf_map.find(bn);
            if (it == plan.buf_map.end()) { err = "unknown output buffer: " + bn; return false; }
            so.buf_idx = it->second;
            so.offset = static_cast<size_t>(std::max<int64_t>(ov.get_i64("offset", 0), 0));
            so.bytes = static_cast<size_t>(ov.get_i64("bytes", static_cast<int64_t>(plan.bufs[static_cast<size_t>(so.buf_idx)].bytes - so.offset)));
            so.file = ov.get_str("file");
            plan.outputs.push_back(std::move(so));
        }
    }
    return true;
}

template <typename LaunchFn>
bool bench_loop(const Options& o, double bytes_per_call, double flops_per_call,
                void* d_flush, size_t flush_bytes, hipStream_t stream,
                LaunchFn&& launch_fn, Stats& out_stats, std::string& err) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    int call_counter = 0;

    auto run_batch = [&](int base_idx) -> bool {
        for (int b = 0; b < o.batch; ++b) {
            const int rc = launch_fn(base_idx + b, stream);
            if (rc != 0) {
                err = "kernel launch returned rc=" + std::to_string(rc);
                return false;
            }
        }
        return true;
    };

    for (int w = 0; w < o.warmup; ++w) {
        if (!run_batch(w * o.batch)) return false;
    }
    hipError_t he = hipStreamSynchronize(stream);
    if (he != hipSuccess) { err = std::string("warmup sync failed: ") + hipGetErrorString(he); return false; }
    he = hipGetLastError();
    if (he != hipSuccess) { err = std::string("HIP error after warmup: ") + hipGetErrorString(he); return false; }

    if (o.hip_graph) {
        he = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (he != hipSuccess) { err = std::string("hipStreamBeginCapture failed: ") + hipGetErrorString(he); return false; }
        const bool ok = run_batch(0);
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
            if (!run_batch(call_counter)) break;
            call_counter += o.batch;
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
    out_stats = compute_stats(std::move(samples_us), bytes_per_call, flops_per_call);
    return true;
}

int launch_legacy(CandDll& cand, const std::string& op,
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
        if (a == "--spec") o.spec_path = need("--spec");
        else if (a == "--dll") o.dll = need("--dll");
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
    if (o.spec_path.empty()) {
        if (o.op != "copy" && o.op != "add" && o.op != "silu_mul" && o.op != "rmsnorm" &&
            o.op != "linear" && o.op != "linear_wmma") {
            err = "--op must be copy, add, silu_mul, rmsnorm, linear, or linear_wmma (or use --spec)";
            return false;
        }
        if ((o.op == "linear" || o.op == "linear_wmma") && o.n_dim <= 0) {
            err = "--n-dim must be positive for linear/linear_wmma";
            return false;
        }
        if (o.rows <= 0 || o.cols <= 0) {
            err = "rows, cols must be positive";
            return false;
        }
    }
    if (o.batch <= 0 || o.reps <= 0) {
        err = "batch, reps must be positive";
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

    void* d_flush = nullptr;
    const size_t flush_bytes = (o.l2_flush_mb > 0) ? static_cast<size_t>(o.l2_flush_mb) * 1024u * 1024u : 0u;
    if (flush_bytes > 0 && hipMalloc(&d_flush, flush_bytes) != hipSuccess) {
        std::fprintf(stderr, "loom_bench: hipMalloc flush buffer failed\n");
        return 3;
    }

    hipStream_t stream = nullptr;
    (void)hipStreamCreate(&stream);
    const bool abba = !o.dll_a.empty() && !o.dll_b.empty();
    int rc = 0;

    if (!o.spec_path.empty()) {
        SpecPlan plan;
        if (!load_spec(o.spec_path, plan, err)) {
            std::fprintf(stderr, "loom_bench spec error: %s\n", err.c_str());
            if (d_flush) (void)hipFree(d_flush);
            (void)hipStreamDestroy(stream);
            return 4;
        }
        std::vector<CandDll> helper_storage(plan.helper_dll_paths.size());
        std::map<int, CandDll*> helpers;
        size_t hi = 0;
        for (const auto& [slot, dp] : plan.helper_dll_paths) {
            if (!helper_storage[hi].open(dp, err)) {
                std::fprintf(stderr, "loom_bench helper load error: %s\n", err.c_str());
                if (d_flush) (void)hipFree(d_flush);
                (void)hipStreamDestroy(stream);
                return 2;
            }
            helpers[slot] = &helper_storage[hi];
            ++hi;
        }

        if (!abba) {
            CandDll cand;
            if (!cand.open(o.dll, err)) {
                std::fprintf(stderr, "loom_bench load error: %s\n", err.c_str());
                rc = 2;
            } else {
                // Run once at ring slot 0 for clean accuracy dump before timing loop.
                if (!plan.outputs.empty()) {
                    const int lrc = plan.launch_all(cand, helpers, 0, stream);
                    if (lrc != 0 || hipStreamSynchronize(stream) != hipSuccess || hipGetLastError() != hipSuccess) {
                        std::fprintf(stderr, "loom_bench accuracy pass failed (rc=%d)\n", lrc);
                        rc = 3;
                    } else {
                        for (const auto& so : plan.outputs) {
                            if (so.file.empty() || so.bytes == 0) continue;
                            std::vector<uint8_t> out(so.bytes);
                            uint8_t* src = static_cast<uint8_t*>(plan.bufs[static_cast<size_t>(so.buf_idx)].ptrs[0]) + so.offset;
                            (void)hipMemcpy(out.data(), src, so.bytes, hipMemcpyDeviceToHost);
                            if (!write_bytes(so.file, out.data(), out.size())) {
                                std::fprintf(stderr, "loom_bench: failed writing %s\n", so.file.c_str());
                                rc = 4;
                                break;
                            }
                        }
                    }
                }
                if (rc == 0) {
                    Stats st;
                    auto fn = [&](int idx, hipStream_t s) { return plan.launch_all(cand, helpers, idx, s); };
                    if (!bench_loop(o, plan.bytes_per_call, plan.flops_per_call, d_flush, flush_bytes, stream, fn, st, err)) {
                        std::fprintf(stderr, "loom_bench run error: %s\n", err.c_str());
                        rc = 3;
                    } else if (o.json) {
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
                        std::printf("spec  median=%.2f us  p10=%.2f  p90=%.2f  iqr=%.2f  cv=%.3f  %.1f GB/s  %.2f TF\n",
                                    st.median_us, st.p10_us, st.p90_us, st.iqr_us, st.cv, st.gb_s, st.tflops);
                    }
                }
            }
        } else {
            CandDll ca, cb;
            if (!ca.open(o.dll_a, err) || !cb.open(o.dll_b, err)) {
                std::fprintf(stderr, "loom_bench load error: %s\n", err.c_str());
                rc = 2;
            } else {
                Stats a1, b1, b2, a2;
                auto fa = [&](int idx, hipStream_t s) { return plan.launch_all(ca, helpers, idx, s); };
                auto fb = [&](int idx, hipStream_t s) { return plan.launch_all(cb, helpers, idx, s); };
                if (!bench_loop(o, plan.bytes_per_call, plan.flops_per_call, d_flush, flush_bytes, stream, fa, a1, err) ||
                    !bench_loop(o, plan.bytes_per_call, plan.flops_per_call, d_flush, flush_bytes, stream, fb, b1, err) ||
                    !bench_loop(o, plan.bytes_per_call, plan.flops_per_call, d_flush, flush_bytes, stream, fb, b2, err) ||
                    !bench_loop(o, plan.bytes_per_call, plan.flops_per_call, d_flush, flush_bytes, stream, fa, a2, err)) {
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
        return rc;
    }

    // Legacy fixed-op CLI mode (kept intact for backwards compatibility).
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

    void *d_a = nullptr, *d_b = nullptr, *d_y = nullptr;
    if (hipMalloc(&d_a, x_bytes) != hipSuccess ||
        hipMalloc(&d_b, b_bytes) != hipSuccess ||
        hipMalloc(&d_y, y_bytes) != hipSuccess) {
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

    const double bpc = effective_bytes(o.op, elem_size, o.rows, o.cols, o.n_dim);
    const double fpc = effective_flops(o.op, o.rows, o.cols, o.n_dim);
    const int32_t rows32 = static_cast<int32_t>(o.rows);
    const int32_t cols32 = static_cast<int32_t>(o.cols);
    const int32_t n32 = static_cast<int32_t>(o.n_dim);
    const float eps_f = static_cast<float>(o.eps);

    if (!abba) {
        CandDll cand;
        if (!cand.open(o.dll, err)) {
            std::fprintf(stderr, "loom_bench load error: %s\n", err.c_str());
            rc = 2;
        } else {
            Stats st;
            auto fn = [&](int, hipStream_t s) { return launch_legacy(cand, o.op, d_a, d_b, d_y, rows32, cols32, n32, eps_f, s); };
            if (!bench_loop(o, bpc, fpc, d_flush, flush_bytes, stream, fn, st, err)) {
                std::fprintf(stderr, "loom_bench run error: %s\n", err.c_str());
                rc = 3;
            } else {
                if (!o.out_file.empty()) {
                    std::vector<uint8_t> out(y_bytes);
                    (void)hipMemcpy(out.data(), d_y, y_bytes, hipMemcpyDeviceToHost);
                    if (!write_bytes(o.out_file, out.data(), out.size())) rc = 4;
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
        CandDll ca, cb;
        if (!ca.open(o.dll_a, err) || !cb.open(o.dll_b, err)) {
            std::fprintf(stderr, "loom_bench load error: %s\n", err.c_str());
            rc = 2;
        } else {
            Stats a1, b1, b2, a2;
            auto fa = [&](int, hipStream_t s) { return launch_legacy(ca, o.op, d_a, d_b, d_y, rows32, cols32, n32, eps_f, s); };
            auto fb = [&](int, hipStream_t s) { return launch_legacy(cb, o.op, d_a, d_b, d_y, rows32, cols32, n32, eps_f, s); };
            if (!bench_loop(o, bpc, fpc, d_flush, flush_bytes, stream, fa, a1, err) ||
                !bench_loop(o, bpc, fpc, d_flush, flush_bytes, stream, fb, b1, err) ||
                !bench_loop(o, bpc, fpc, d_flush, flush_bytes, stream, fb, b2, err) ||
                !bench_loop(o, bpc, fpc, d_flush, flush_bytes, stream, fa, a2, err)) {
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
