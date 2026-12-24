#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace loom;

namespace {

int select_gfx1201_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            std::string arch(prop.gcnArchName);
            if (arch.rfind("gfx1201", 0) == 0) {
                std::printf("Selected HIP device %d: %s (%s)\n", i, prop.name, prop.gcnArchName);
                return i;
            }
        }
    }
    return -1;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool write_file_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    return static_cast<bool>(out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)));
}

size_t count_occurrences(const std::string& text, const std::string& needle) {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

Status build_transformer_block(const OpsetRegistry& opset,
                               DType dt,
                               int64_t M,
                               int64_t H,
                               int64_t I,
                               int64_t HQ,
                               int64_t HKV,
                               int64_t D,
                               int64_t cos_len,
                               double eps,
                               Graph& out_graph,
                               std::vector<uint32_t>& out_reshape_tensor_ids) {
    out_reshape_tensor_ids.clear();
    GraphBuilder gb(opset, "core", 2);

    uint32_t x = 0, nw1 = 0, wq = 0, wk = 0, wv = 0, wo = 0;
    uint32_t cos_t = 0, sin_t = 0, pos_ids = 0;
    uint32_t nw2 = 0, wg = 0, wu = 0, wd = 0;

    if (Status st = gb.add_input("x", TensorDesc::make_dense(dt, {M, H}), x); !st) return st;
    if (Status st = gb.add_input("nw1", TensorDesc::make_dense(dt, {H}), nw1); !st) return st;
    if (Status st = gb.add_input("wq", TensorDesc::make_dense(dt, {HQ * D, H}), wq); !st) return st;
    if (Status st = gb.add_input("wk", TensorDesc::make_dense(dt, {HKV * D, H}), wk); !st) return st;
    if (Status st = gb.add_input("wv", TensorDesc::make_dense(dt, {HKV * D, H}), wv); !st) return st;
    if (Status st = gb.add_input("wo", TensorDesc::make_dense(dt, {H, HQ * D}), wo); !st) return st;
    if (Status st = gb.add_input("cos", TensorDesc::make_dense(dt, {cos_len, D / 2}), cos_t); !st) return st;
    if (Status st = gb.add_input("sin", TensorDesc::make_dense(dt, {cos_len, D / 2}), sin_t); !st) return st;
    if (Status st = gb.add_input("pos_ids", TensorDesc::make_dense(DType::INT32, {M}), pos_ids); !st) return st;
    if (Status st = gb.add_input("nw2", TensorDesc::make_dense(dt, {H}), nw2); !st) return st;
    if (Status st = gb.add_input("wg", TensorDesc::make_dense(dt, {I, H}), wg); !st) return st;
    if (Status st = gb.add_input("wu", TensorDesc::make_dense(dt, {I, H}), wu); !st) return st;
    if (Status st = gb.add_input("wd", TensorDesc::make_dense(dt, {H, I}), wd); !st) return st;

    AttrMap nrm_attrs;
    nrm_attrs.set("eps", eps);
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", D);
    rope_attrs.set("interleaved", false);
    AttrMap sdpa_attrs;
    sdpa_attrs.set("causal", true);
    sdpa_attrs.set("scale", 0.0);

    auto reshape_attrs = [](std::vector<int64_t> shape) {
        AttrMap a;
        a.set("shape", std::move(shape));
        return a;
    };

    std::vector<uint32_t> norm1, q2d, k2d, v2d, q3d, k3d, v3d, qkr, attn3d, attn2d, o, h;
    std::vector<uint32_t> norm2, gate, up, act, down, out;

    if (Status st = gb.add_node("core", "rmsnorm", {x, nw1}, 1, nrm_attrs, {}, norm1); !st) return st;
    if (Status st = gb.add_node("core", "linear", {norm1[0], wq}, 1, lin_attrs, {}, q2d); !st) return st;
    if (Status st = gb.add_node("core", "linear", {norm1[0], wk}, 1, lin_attrs, {}, k2d); !st) return st;
    if (Status st = gb.add_node("core", "linear", {norm1[0], wv}, 1, lin_attrs, {}, v2d); !st) return st;

    if (Status st = gb.add_node("core", "reshape", {q2d[0]}, 1, reshape_attrs({M, HQ, D}), {}, q3d); !st) return st;
    if (Status st = gb.add_node("core", "reshape", {k2d[0]}, 1, reshape_attrs({M, HKV, D}), {}, k3d); !st) return st;
    if (Status st = gb.add_node("core", "reshape", {v2d[0]}, 1, reshape_attrs({M, HKV, D}), {}, v3d); !st) return st;

    if (Status st = gb.add_node("core", "rope", {q3d[0], k3d[0], cos_t, sin_t, pos_ids}, 2, rope_attrs, {}, qkr); !st) return st;
    if (Status st = gb.add_node("core", "sdpa", {qkr[0], qkr[1], v3d[0]}, 1, sdpa_attrs, {}, attn3d); !st) return st;
    if (Status st = gb.add_node("core", "reshape", {attn3d[0]}, 1, reshape_attrs({M, HQ * D}), {}, attn2d); !st) return st;
    if (Status st = gb.add_node("core", "linear", {attn2d[0], wo}, 1, lin_attrs, {}, o); !st) return st;
    if (Status st = gb.add_node("core", "add", {x, o[0]}, 1, {}, {}, h); !st) return st;

    if (Status st = gb.add_node("core", "rmsnorm", {h[0], nw2}, 1, nrm_attrs, {}, norm2); !st) return st;
    if (Status st = gb.add_node("core", "linear", {norm2[0], wg}, 1, lin_attrs, {}, gate); !st) return st;
    if (Status st = gb.add_node("core", "linear", {norm2[0], wu}, 1, lin_attrs, {}, up); !st) return st;
    if (Status st = gb.add_node("core", "silu_mul", {gate[0], up[0]}, 1, {}, {}, act); !st) return st;
    if (Status st = gb.add_node("core", "linear", {act[0], wd}, 1, lin_attrs, {}, down); !st) return st;
    if (Status st = gb.add_node("core", "add", {h[0], down[0]}, 1, {}, {}, out); !st) return st;
    if (Status st = gb.mark_output(out[0], "out"); !st) return st;

    out_reshape_tensor_ids = {q3d[0], k3d[0], v3d[0], attn2d[0]};
    return gb.finalize(out_graph);
}

bool verify_reshape_aliases(const Executable& exec, const std::vector<uint32_t>& reshape_tids) {
    const ArenaPlan& plan = exec.arena_plan();
    size_t aliased = 0;
    for (uint32_t tid : reshape_tids) {
        for (const TensorInterval& iv : plan.intervals) {
            if (iv.tensor_id == tid && iv.alias_of != kInvalidId) {
                ++aliased;
                break;
            }
        }
    }
    if (aliased != reshape_tids.size()) {
        std::fprintf(stderr, "Expected %zu zero-copy reshape aliases, got %zu\n", reshape_tids.size(), aliased);
        return false;
    }
    const std::string ir = exec.dump();
    return count_occurrences(ir, "alias %") >= reshape_tids.size();
}

int run_parity_mode(const std::string& dir, const OpsetRegistry& opset, const KernelRegistry& kernels) {
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) {
        std::fprintf(stderr, "Failed to open %s/meta.txt\n", dir.c_str());
        return 1;
    }

    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreate(&stream), "hipStreamCreate")) return 1;
    hipEvent_t ev_start = nullptr, ev_end = nullptr;
    CHECK(hip_ok(hipEventCreate(&ev_start), "hipEventCreate start"));
    CHECK(hip_ok(hipEventCreate(&ev_end), "hipEventCreate end"));

    std::string tag, dt_str;
    int64_t M = 0, H = 0, I = 0, HQ = 0, HKV = 0, D = 0, cos_len = 0;
    double eps = 1e-6;
    int warmup = 3, reps = 10;

    while (meta >> tag >> dt_str >> M >> H >> I >> HQ >> HKV >> D >> cos_len >> eps >> warmup >> reps) {
        DType dt = DType::Invalid;
        CHECK(dtype_from_name(dt_str, dt));
        const std::string prefix = dir + "/" + tag;

        const char* names[15] = {
            "x1", "x2", "nw1", "wq", "wk", "wv", "wo",
            "cos", "sin", "pos1", "pos2", "nw2", "wg", "wu", "wd"
        };
        std::vector<uint8_t> host_bufs[15];
        for (int i = 0; i < 15; ++i) {
            CHECK(read_file_bytes(prefix + "_" + names[i] + ".bin", host_bufs[i]));
        }

        // Upload static weights/tables and mutable x/pos1 into device buffers.
        void* d_in[13]{};
        void* d_x = nullptr;
        void* d_pos = nullptr;
        void* d_out_lin = nullptr;
        void* d_out_grp = nullptr;
        const size_t x_bytes = host_bufs[0].size();
        const size_t pos_bytes = host_bufs[9].size();

        auto alloc_copy = [&](void** dst, const std::vector<uint8_t>& src, const char* label) {
            CHECK(hip_ok(hipMalloc(dst, src.size()), label));
            CHECK(hip_ok(hipMemcpy(*dst, src.data(), src.size(), hipMemcpyHostToDevice), label));
        };

        alloc_copy(&d_x, host_bufs[0], "x1");
        alloc_copy(&d_in[1], host_bufs[2], "nw1");
        alloc_copy(&d_in[2], host_bufs[3], "wq");
        alloc_copy(&d_in[3], host_bufs[4], "wk");
        alloc_copy(&d_in[4], host_bufs[5], "wv");
        alloc_copy(&d_in[5], host_bufs[6], "wo");
        alloc_copy(&d_in[6], host_bufs[7], "cos");
        alloc_copy(&d_in[7], host_bufs[8], "sin");
        alloc_copy(&d_pos, host_bufs[9], "pos1");
        alloc_copy(&d_in[9], host_bufs[11], "nw2");
        alloc_copy(&d_in[10], host_bufs[12], "wg");
        alloc_copy(&d_in[11], host_bufs[13], "wu");
        alloc_copy(&d_in[12], host_bufs[14], "wd");
        d_in[0] = d_x;
        d_in[8] = d_pos;

        CHECK(hip_ok(hipMalloc(&d_out_lin, x_bytes), "d_out_lin"));
        CHECK(hip_ok(hipMalloc(&d_out_grp, x_bytes), "d_out_grp"));

        Graph g;
        std::vector<uint32_t> reshape_tids;
        CHECK(build_transformer_block(opset, dt, M, H, I, HQ, HKV, D, cos_len, eps, g, reshape_tids).is_ok());

        CompileOptions opts_lin;
        opts_lin.device = DeviceType::Hip;
        opts_lin.target_arch = "gfx1201";
        opts_lin.enable_hip_graph = false;

        Executable exec_lin;
        CHECK(Executable::compile(g, opset, kernels, opts_lin, exec_lin).is_ok());
        CHECK(verify_reshape_aliases(exec_lin, reshape_tids));

        Bindings b_lin(exec_lin);
        for (uint32_t i = 0; i < 13; ++i) CHECK(b_lin.set_input(i, d_in[i]).is_ok());
        CHECK(b_lin.set_output(0, d_out_lin).is_ok());
        CHECK(exec_lin.run(b_lin, stream).is_ok());
        CHECK(hip_ok(hipStreamSynchronize(stream), "sync lin"));

        std::vector<uint8_t> out_lin1(x_bytes);
        CHECK(hip_ok(hipMemcpy(out_lin1.data(), d_out_lin, x_bytes, hipMemcpyDeviceToHost), "D2H lin1"));
        CHECK(write_file_bytes(prefix + "_out_lin1.bin", out_lin1.data(), out_lin1.size()));

        // HIP Graph capture + replay #1 (x1, pos1).
        CompileOptions opts_grp = opts_lin;
        opts_grp.enable_hip_graph = true;
        Executable exec_grp;
        CHECK(Executable::compile(g, opset, kernels, opts_grp, exec_grp).is_ok());
        CHECK(exec_grp.hip_graph_eligible());
        CHECK(verify_reshape_aliases(exec_grp, reshape_tids));

        Bindings b_grp(exec_grp);
        for (uint32_t i = 0; i < 13; ++i) CHECK(b_grp.set_input(i, d_in[i]).is_ok());
        CHECK(b_grp.set_output(0, d_out_grp).is_ok());
        CHECK(exec_grp.capture(b_grp, stream).is_ok());
        CHECK(exec_grp.hip_graph_captured());
        CHECK(exec_grp.run(b_grp, stream).is_ok());
        CHECK(exec_grp.hip_graph_replay_count() == 1);

        std::vector<uint8_t> out_grp1(x_bytes);
        CHECK(hip_ok(hipMemcpy(out_grp1.data(), d_out_grp, x_bytes, hipMemcpyDeviceToHost), "D2H grp1"));
        CHECK(out_lin1 == out_grp1);
        CHECK(write_file_bytes(prefix + "_out_grp1.bin", out_grp1.data(), out_grp1.size()));

        // Replay #2: mutate x and device pos_ids in-place with ZERO re-capture.
        CHECK(hip_ok(hipMemcpy(d_x, host_bufs[1].data(), x_bytes, hipMemcpyHostToDevice), "H2D x2"));
        CHECK(hip_ok(hipMemcpy(d_pos, host_bufs[10].data(), pos_bytes, hipMemcpyHostToDevice), "H2D pos2"));
        CHECK(exec_grp.run(b_grp, stream).is_ok());
        CHECK(exec_grp.hip_graph_replay_count() == 2);

        std::vector<uint8_t> out_grp2(x_bytes);
        CHECK(hip_ok(hipMemcpy(out_grp2.data(), d_out_grp, x_bytes, hipMemcpyDeviceToHost), "D2H grp2"));
        CHECK(write_file_bytes(prefix + "_out_grp2.bin", out_grp2.data(), out_grp2.size()));

        // Timing window over HIP Graph replays (baseline un-tuned linear & sdpa).
        for (int i = 0; i < warmup; ++i) {
            CHECK(exec_grp.run(b_grp, stream).is_ok());
        }
        CHECK(hip_ok(hipStreamSynchronize(stream), "sync warmup"));
        CHECK(hip_ok(hipEventRecord(ev_start, stream), "event start"));
        for (int i = 0; i < reps; ++i) {
            CHECK(exec_grp.run(b_grp, stream).is_ok());
        }
        CHECK(hip_ok(hipEventRecord(ev_end, stream), "event end"));
        CHECK(hip_ok(hipEventSynchronize(ev_end), "event sync"));
        float window_ms = 0.0f;
        CHECK(hip_ok(hipEventElapsedTime(&window_ms, ev_start, ev_end), "event elapsed"));
        const double ms_per_pass = static_cast<double>(window_ms) / static_cast<double>(reps);
        const double passes_per_s = ms_per_pass > 0.0 ? (1000.0 / ms_per_pass) : 0.0;
        std::printf("[TIMING] %-20s  arena=%zu B  nodes=%zu  window=%.3f ms (%d reps)  ms/pass=%.3f  passes/s=%.2f\n",
                    tag.c_str(), exec_grp.arena_bytes(), exec_grp.node_count(),
                    static_cast<double>(window_ms), reps, ms_per_pass, passes_per_s);

        for (uint32_t i = 0; i < 13; ++i) (void)hipFree(d_in[i]);
        (void)hipFree(d_out_lin);
        (void)hipFree(d_out_grp);
    }

    (void)hipEventDestroy(ev_start);
    (void)hipEventDestroy(ev_end);
    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

int run_profile_mode(const OpsetRegistry& opset, const KernelRegistry& kernels, int64_t M, int reps, bool flush_mall) {
    constexpr int64_t H = 2048, I = 6144, HQ = 16, HKV = 2, D = 128, cos_len = 256;
    constexpr double eps = 1e-6;
    const DType dt = DType::BF16;

    auto alloc_fill = [](size_t bytes, uint32_t seed) -> void* {
        void* p = nullptr;
        CHECK(hip_ok(hipMalloc(&p, bytes), "hipMalloc profile"));
        // Deterministic pseudo-random BF16-safe pattern (exponent in [0x3B..0x3D], ~0.1..0.5)
        // so RDNA4 delta compression cannot fake bandwidth on uniform hipMemset buffers.
        const size_t n16 = (bytes + 1) / 2;
        std::vector<uint16_t> h(n16);
        uint32_t s = seed ? seed : 1u;
        for (size_t i = 0; i < n16; ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t sign = static_cast<uint16_t>((s >> 31) & 1u);
            const uint16_t exp = static_cast<uint16_t>(0x7Au + ((s >> 24) & 3u)); // ~0.03..0.25
            const uint16_t mant = static_cast<uint16_t>((s >> 16) & 0x7Fu);
            h[i] = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
        }
        CHECK(hip_ok(hipMemcpy(p, h.data(), bytes, hipMemcpyHostToDevice), "hipMemcpy profile"));
        return p;
    };

    const size_t eb = dtype_size_bytes(dt);
    void* d_x = alloc_fill(static_cast<size_t>(M * H) * eb, 11u);
    void* d_nw1 = alloc_fill(static_cast<size_t>(H) * eb, 12u);
    void* d_wq = alloc_fill(static_cast<size_t>(HQ * D * H) * eb, 13u);
    void* d_wk = alloc_fill(static_cast<size_t>(HKV * D * H) * eb, 14u);
    void* d_wv = alloc_fill(static_cast<size_t>(HKV * D * H) * eb, 15u);
    void* d_wo = alloc_fill(static_cast<size_t>(H * HQ * D) * eb, 16u);
    void* d_cos = alloc_fill(static_cast<size_t>(cos_len * (D / 2)) * eb, 17u);
    void* d_sin = alloc_fill(static_cast<size_t>(cos_len * (D / 2)) * eb, 18u);
    std::vector<int32_t> h_pos(static_cast<size_t>(M));
    for (int64_t i = 0; i < M; ++i) h_pos[static_cast<size_t>(i)] = static_cast<int32_t>(i % cos_len);
    void* d_pos = nullptr;
    CHECK(hip_ok(hipMalloc(&d_pos, h_pos.size() * sizeof(int32_t)), "hipMalloc pos"));
    CHECK(hip_ok(hipMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), hipMemcpyHostToDevice), "H2D pos"));
    void* d_nw2 = alloc_fill(static_cast<size_t>(H) * eb, 19u);
    void* d_wg = alloc_fill(static_cast<size_t>(I * H) * eb, 20u);
    void* d_wu = alloc_fill(static_cast<size_t>(I * H) * eb, 21u);
    void* d_wd = alloc_fill(static_cast<size_t>(H * I) * eb, 22u);
    void* d_out = alloc_fill(static_cast<size_t>(M * H) * eb, 23u);
    const size_t flush_bytes = flush_mall ? (128u * 1024u * 1024u) : 0u;
    void* d_flush = flush_bytes ? alloc_fill(flush_bytes, 24u) : nullptr;

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));
    hipEvent_t ev_s = nullptr, ev_e = nullptr;
    CHECK(hip_ok(hipEventCreate(&ev_s), "ev_s"));
    CHECK(hip_ok(hipEventCreate(&ev_e), "ev_e"));

    // Profile each distinct kernel/shape via EagerRunner so we isolate per-op cost cleanly.
    EagerRunner eager(opset, kernels, "gfx1201");
    void* d_h = alloc_fill(static_cast<size_t>(M * H) * eb, 25u);
    void* d_q = alloc_fill(static_cast<size_t>(M * HQ * D) * eb, 26u);
    void* d_k = alloc_fill(static_cast<size_t>(M * HKV * D) * eb, 27u);
    void* d_v = alloc_fill(static_cast<size_t>(M * HKV * D) * eb, 28u);
    void* d_qo = alloc_fill(static_cast<size_t>(M * HQ * D) * eb, 29u);
    void* d_ko = alloc_fill(static_cast<size_t>(M * HKV * D) * eb, 30u);
    void* d_g = alloc_fill(static_cast<size_t>(M * I) * eb, 31u);
    void* d_u = alloc_fill(static_cast<size_t>(M * I) * eb, 32u);

    AttrMap nrm_a; nrm_a.set("eps", eps);
    AttrMap lin_a; lin_a.set("trans_b", true);
    AttrMap rope_a; rope_a.set("head_dim", D); rope_a.set("interleaved", false);
    AttrMap sdpa_a; sdpa_a.set("causal", true); sdpa_a.set("scale", 0.0);

    auto measure = [&](const char* label, const std::string& op, const AttrMap& attrs,
                       const std::vector<TensorDesc>& in_d, std::vector<void*> in_p,
                       const std::vector<TensorDesc>& out_d, std::vector<void*> out_p,
                       double bytes, double flops) {
        // Warmup.
        for (int i = 0; i < 3; ++i) {
            CHECK(eager.run_op("core", op, 1, DeviceType::Hip, Backend::FlyDsl, attrs,
                               in_d, in_p.data(), out_d, out_p.data(), stream).is_ok());
        }
        CHECK(hip_ok(hipStreamSynchronize(stream), "warmup sync"));

        // Capture a single op batch (or flush between reps for cold weights).
        float total_ms = 0.0f;
        for (int r = 0; r < reps; ++r) {
            if (d_flush) CHECK(hip_ok(hipMemsetAsync(d_flush, r & 0xFF, flush_bytes, stream), "flush"));
            CHECK(hip_ok(hipEventRecord(ev_s, stream), "ev_s"));
            CHECK(eager.run_op("core", op, 1, DeviceType::Hip, Backend::FlyDsl, attrs,
                               in_d, in_p.data(), out_d, out_p.data(), stream).is_ok());
            CHECK(hip_ok(hipEventRecord(ev_e, stream), "ev_e"));
            CHECK(hip_ok(hipEventSynchronize(ev_e), "ev_e sync"));
            float ms = 0.0f;
            CHECK(hip_ok(hipEventElapsedTime(&ms, ev_s, ev_e), "elapsed"));
            total_ms += ms;
        }
        const double avg_us = (static_cast<double>(total_ms) * 1000.0) / static_cast<double>(reps);
        const double gb_s = bytes > 0.0 ? ((bytes / 1e9) / (avg_us / 1e6)) : 0.0;
        const double tflops = flops > 0.0 ? ((flops / 1e12) / (avg_us / 1e6)) : 0.0;
        std::printf("  %-26s  %8.2f us  %7.1f GB/s  %6.2f TFLOP/s\n", label, avg_us, gb_s, tflops);
        return avg_us;
    };

    std::printf("\n=== MiniCPM5 Block Profile (bf16, M=%lld, reps=%d, flush_mall=%d) ===\n",
                static_cast<long long>(M), reps, flush_mall ? 1 : 0);
    const auto d_mh = TensorDesc::make_dense(dt, {M, H});
    const auto d_h_1d = TensorDesc::make_dense(dt, {H});
    const auto d_mi = TensorDesc::make_dense(dt, {M, I});
    const auto d_mq = TensorDesc::make_dense(dt, {M, HQ * D});
    const auto d_mk = TensorDesc::make_dense(dt, {M, HKV * D});
    const auto d_q3 = TensorDesc::make_dense(dt, {M, HQ, D});
    const auto d_k3 = TensorDesc::make_dense(dt, {M, HKV, D});
    const auto d_cs = TensorDesc::make_dense(dt, {cos_len, D / 2});
    const auto d_p = TensorDesc::make_dense(DType::INT32, {M});

    double sum_us = 0.0;
    sum_us += 2.0 * measure("rmsnorm [M,2048] x2", "rmsnorm", nrm_a, {d_mh, d_h_1d}, {d_x, d_nw1}, {d_mh}, {d_h},
                            static_cast<double>((2 * M * H + H) * eb), 0.0);
    sum_us += measure("linear Q [M,2048]x[2048,2048]", "linear", lin_a, {d_mh, TensorDesc::make_dense(dt, {HQ * D, H})}, {d_h, d_wq}, {d_mq}, {d_q},
                      static_cast<double>((M * H + HQ * D * H + M * HQ * D) * eb), 2.0 * M * HQ * D * H);
    sum_us += 2.0 * measure("linear K/V [M,2048]x[256,2048] x2", "linear", lin_a, {d_mh, TensorDesc::make_dense(dt, {HKV * D, H})}, {d_h, d_wk}, {d_mk}, {d_k},
                            static_cast<double>((M * H + HKV * D * H + M * HKV * D) * eb), 2.0 * M * HKV * D * H);
    sum_us += measure("rope [M,16/2,128]", "rope", rope_a, {d_q3, d_k3, d_cs, d_cs, d_p}, {d_q, d_k, d_cos, d_sin, d_pos}, {d_q3, d_k3}, {d_qo, d_ko},
                      static_cast<double>(2 * M * (HQ + HKV) * D * eb), 0.0);
    sum_us += measure("sdpa [M,16/2,128]", "sdpa", sdpa_a, {d_q3, d_k3, d_k3}, {d_qo, d_ko, d_v}, {d_q3}, {d_q},
                      static_cast<double>(2 * M * (HQ + HKV) * D * eb), 4.0 * HQ * 0.5 * M * M * D);
    sum_us += measure("linear O [M,2048]x[2048,2048]", "linear", lin_a, {d_mh, TensorDesc::make_dense(dt, {H, HQ * D})}, {d_q, d_wo}, {d_mh}, {d_h},
                      static_cast<double>((M * HQ * D + H * HQ * D + M * H) * eb), 2.0 * M * H * HQ * D);
    sum_us += 2.0 * measure("add [M,2048] x2", "add", {}, {d_mh, d_mh}, {d_x, d_h}, {d_mh}, {d_out},
                            static_cast<double>(3 * M * H * eb), 0.0);
    sum_us += 2.0 * measure("linear G/U [M,2048]x[6144,2048] x2", "linear", lin_a, {d_mh, TensorDesc::make_dense(dt, {I, H})}, {d_h, d_wg}, {d_mi}, {d_g},
                            static_cast<double>((M * H + I * H + M * I) * eb), 2.0 * M * I * H);
    sum_us += measure("silu_mul [M,6144]", "silu_mul", {}, {d_mi, d_mi}, {d_g, d_u}, {d_mi}, {d_g},
                      static_cast<double>(3 * M * I * eb), 0.0);
    sum_us += measure("linear D [M,6144]x[2048,6144]", "linear", lin_a, {d_mi, TensorDesc::make_dense(dt, {H, I})}, {d_g, d_wd}, {d_mh}, {d_h},
                      static_cast<double>((M * I + H * I + M * H) * eb), 2.0 * M * H * I);
    std::printf("  TOTAL summed op time:       %8.2f us  (%.3f ms)\n", sum_us, sum_us / 1000.0);

    // Also measure async back-to-back HIP Graph replay (no per-step host wait).
    Graph g;
    std::vector<uint32_t> rtids;
    CHECK(build_transformer_block(opset, dt, M, H, I, HQ, HKV, D, cos_len, eps, g, rtids).is_ok());
    CompileOptions opts; opts.device = DeviceType::Hip; opts.target_arch = "gfx1201"; opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    Bindings b(exec);
    void* d_in[13] = {d_x, d_nw1, d_wq, d_wk, d_wv, d_wo, d_cos, d_sin, d_pos, d_nw2, d_wg, d_wu, d_wd};
    for (uint32_t i = 0; i < 13; ++i) CHECK(b.set_input(i, d_in[i]).is_ok());
    CHECK(b.set_output(0, d_out).is_ok());
    CHECK(exec.capture(b, stream).is_ok());
    for (int i = 0; i < 3; ++i) CHECK(exec.run(b, stream).is_ok());
    CHECK(hip_ok(hipStreamSynchronize(stream), "sync grp"));
    CHECK(hip_ok(hipEventRecord(ev_s, stream), "ev_s grp"));
    for (int i = 0; i < reps; ++i) CHECK(exec.run(b, stream).is_ok());
    CHECK(hip_ok(hipEventRecord(ev_e, stream), "ev_e grp"));
    CHECK(hip_ok(hipEventSynchronize(ev_e), "ev_e grp sync"));
    float grp_ms = 0.0f;
    CHECK(hip_ok(hipEventElapsedTime(&grp_ms, ev_s, ev_e), "grp elapsed"));
    const double grp_us = (static_cast<double>(grp_ms) * 1000.0) / static_cast<double>(reps);
    std::printf("  HIP Graph (run() w/ sync):  %8.2f us  (%.3f ms, %.2f passes/s)\n",
                grp_us, grp_us / 1000.0, grp_us > 0.0 ? 1e6 / grp_us : 0.0);

    for (void* p : {d_x, d_nw1, d_wq, d_wk, d_wv, d_wo, d_cos, d_sin, d_pos, d_nw2, d_wg, d_wu, d_wd, d_out,
                    d_h, d_q, d_k, d_v, d_qo, d_ko, d_g, d_u}) {
        (void)hipFree(p);
    }
    if (d_flush) (void)hipFree(d_flush);
    (void)hipEventDestroy(ev_s);
    (void)hipEventDestroy(ev_e);
    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}

int run_smoke_test(const OpsetRegistry& opset, const KernelRegistry& kernels) {
    constexpr int64_t M = 4, H = 64, I = 128, HQ = 4, HKV = 2, D = 16, cos_len = 32;
    constexpr double eps = 1e-6;

    auto fill_f = [](size_t n, float scale, float offset, float phase) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = offset + scale * std::sin(phase + 0.17f * static_cast<float>(i));
        }
        return v;
    };

    const auto h_x1 = fill_f(M * H, 0.5f, 0.0f, 0.1f);
    const auto h_x2 = fill_f(M * H, 0.5f, 0.0f, 1.3f);
    const auto h_nw1 = fill_f(H, 0.1f, 1.0f, 0.2f);
    const auto h_wq = fill_f(HQ * D * H, 0.125f, 0.0f, 0.3f);
    const auto h_wk = fill_f(HKV * D * H, 0.125f, 0.0f, 0.4f);
    const auto h_wv = fill_f(HKV * D * H, 0.125f, 0.0f, 0.5f);
    const auto h_wo = fill_f(H * HQ * D, 0.125f, 0.0f, 0.6f);
    const auto h_nw2 = fill_f(H, 0.1f, 1.0f, 0.7f);
    const auto h_wg = fill_f(I * H, 0.125f, 0.0f, 0.8f);
    const auto h_wu = fill_f(I * H, 0.125f, 0.0f, 0.9f);
    const auto h_wd = fill_f(H * I, 0.088f, 0.0f, 1.0f);
    std::vector<float> h_cos(cos_len * (D / 2)), h_sin(cos_len * (D / 2));
    for (int64_t p = 0; p < cos_len; ++p) {
        for (int64_t d = 0; d < D / 2; ++d) {
            const double inv_freq = 1.0 / std::pow(10000.0, static_cast<double>(2 * d) / static_cast<double>(D));
            const double ang = static_cast<double>(p) * inv_freq;
            h_cos[static_cast<size_t>(p * (D / 2) + d)] = static_cast<float>(std::cos(ang));
            h_sin[static_cast<size_t>(p * (D / 2) + d)] = static_cast<float>(std::sin(ang));
        }
    }
    const std::vector<int32_t> h_pos1 = {0, 1, 2, 3};
    const std::vector<int32_t> h_pos2 = {5, 6, 7, 8};

    auto upload = [](const auto& vec, const char* label) -> void* {
        void* p = nullptr;
        const size_t bytes = vec.size() * sizeof(vec[0]);
        CHECK(hip_ok(hipMalloc(&p, bytes), label));
        CHECK(hip_ok(hipMemcpy(p, vec.data(), bytes, hipMemcpyHostToDevice), label));
        return p;
    };

    void* d_in[13] = {
        upload(h_x1, "x1"), upload(h_nw1, "nw1"),
        upload(h_wq, "wq"), upload(h_wk, "wk"), upload(h_wv, "wv"), upload(h_wo, "wo"),
        upload(h_cos, "cos"), upload(h_sin, "sin"), upload(h_pos1, "pos1"),
        upload(h_nw2, "nw2"), upload(h_wg, "wg"), upload(h_wu, "wu"), upload(h_wd, "wd"),
    };
    const size_t x_bytes = h_x1.size() * sizeof(float);
    void* d_out_lin = nullptr;
    void* d_out_grp = nullptr;
    CHECK(hip_ok(hipMalloc(&d_out_lin, x_bytes), "d_out_lin"));
    CHECK(hip_ok(hipMalloc(&d_out_grp, x_bytes), "d_out_grp"));

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    Graph g;
    std::vector<uint32_t> reshape_tids;
    CHECK(build_transformer_block(opset, DType::FP32, M, H, I, HQ, HKV, D, cos_len, eps, g, reshape_tids).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = false;

    Executable exec_lin;
    CHECK(Executable::compile(g, opset, kernels, opts, exec_lin).is_ok());
    CHECK(verify_reshape_aliases(exec_lin, reshape_tids));
    Bindings b_lin(exec_lin);
    for (uint32_t i = 0; i < 13; ++i) CHECK(b_lin.set_input(i, d_in[i]).is_ok());
    CHECK(b_lin.set_output(0, d_out_lin).is_ok());
    CHECK(exec_lin.run(b_lin, stream).is_ok());
    CHECK(hip_ok(hipStreamSynchronize(stream), "sync lin"));

    opts.enable_hip_graph = true;
    Executable exec_grp;
    CHECK(Executable::compile(g, opset, kernels, opts, exec_grp).is_ok());
    CHECK(exec_grp.hip_graph_eligible());
    CHECK(verify_reshape_aliases(exec_grp, reshape_tids));
    std::printf("\n%s\n", exec_grp.dump().c_str());

    Bindings b_grp(exec_grp);
    for (uint32_t i = 0; i < 13; ++i) CHECK(b_grp.set_input(i, d_in[i]).is_ok());
    CHECK(b_grp.set_output(0, d_out_grp).is_ok());
    CHECK(exec_grp.capture(b_grp, stream).is_ok());
    CHECK(exec_grp.run(b_grp, stream).is_ok());

    // Profiler sanity: zero-GPU-work reshape views must be flagged host-only and
    // excluded from event sums, while event-free graph wall time is reported.
    {
        std::vector<Executable::NodeProfile> prof;
        double wall_ms = 0.0;
        CHECK(exec_grp.profile_nodes(b_grp, stream, 5, prof, &wall_ms).is_ok());
        CHECK(wall_ms > 0.0);
        size_t host_views = 0;
        double timed_sum = 0.0;
        for (const auto& np : prof) {
            if (np.label.find("hip_reshape_view") != std::string::npos) {
                CHECK(np.host_only);
                CHECK(np.total_ms == 0.0);
                host_views += np.count;
            } else {
                CHECK(!np.host_only);
                timed_sum += np.total_ms;
            }
        }
        CHECK(host_views == reshape_tids.size());
        CHECK(timed_sum > 0.0);
        const int reps = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) CHECK(exec_grp.run(b_grp, stream).is_ok());
        CHECK(hip_ok(hipStreamSynchronize(stream), "sync manual profile wall"));
        const auto t1 = std::chrono::steady_clock::now();
        const double manual_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        CHECK(manual_ms > 0.0);
        CHECK(wall_ms <= manual_ms * 5.0 + 0.01);
        CHECK(manual_ms <= wall_ms * 5.0 + 0.01);
    }

    std::vector<float> out_lin(M * H), out_grp1(M * H), out_grp2(M * H);
    CHECK(hip_ok(hipMemcpy(out_lin.data(), d_out_lin, x_bytes, hipMemcpyDeviceToHost), "D2H lin"));
    CHECK(hip_ok(hipMemcpy(out_grp1.data(), d_out_grp, x_bytes, hipMemcpyDeviceToHost), "D2H grp1"));
    for (size_t i = 0; i < out_lin.size(); ++i) {
        CHECK(std::isfinite(out_lin[i]));
        CHECK(out_lin[i] == out_grp1[i]);
    }

    // Mutate x and pos_ids inside the captured device buffers and replay.
    CHECK(hip_ok(hipMemcpy(d_in[0], h_x2.data(), x_bytes, hipMemcpyHostToDevice), "H2D x2"));
    CHECK(hip_ok(hipMemcpy(d_in[8], h_pos2.data(), h_pos2.size() * sizeof(int32_t), hipMemcpyHostToDevice), "H2D pos2"));
    CHECK(exec_grp.run(b_grp, stream).is_ok());
    CHECK(hip_ok(hipMemcpy(out_grp2.data(), d_out_grp, x_bytes, hipMemcpyDeviceToHost), "D2H grp2"));
    double diff_sum = 0.0;
    for (size_t i = 0; i < out_grp2.size(); ++i) {
        CHECK(std::isfinite(out_grp2[i]));
        diff_sum += std::abs(static_cast<double>(out_grp2[i]) - static_cast<double>(out_grp1[i]));
    }
    CHECK(diff_sum > 1e-2);

    (void)hipStreamDestroy(stream);
    for (uint32_t i = 0; i < 13; ++i) (void)hipFree(d_in[i]);
    (void)hipFree(d_out_lin);
    (void)hipFree(d_out_grp);
    TEST_MAIN_END();
}

} // namespace

int main(int argc, char** argv) {
    const int dev = select_gfx1201_device();
    if (dev < 0) {
        std::fprintf(stderr, "No gfx1201 HIP device found\n");
        return 1;
    }
    if (!hip_ok(hipSetDevice(dev), "hipSetDevice")) return 1;

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());

    KernelRegistry kernels;
    Status rst = register_flydsl_kernels_gfx1201(opset, kernels);
    if (!rst.is_ok()) {
        std::fprintf(stderr, "register_flydsl_kernels_gfx1201 failed: %s\n", rst.message.c_str());
        return 1;
    }
    kernels.init_modules();

    if (argc == 3 && std::string(argv[1]) == "--parity-dir") {
        return run_parity_mode(argv[2], opset, kernels);
    }
    if (argc >= 2 && std::string(argv[1]) == "--profile") {
        const int64_t M = (argc >= 3) ? std::stoll(argv[2]) : 128;
        const int reps = (argc >= 4) ? std::stoi(argv[3]) : 10;
        const bool flush_mall = (argc >= 5) && (std::string(argv[4]) == "--flush");
        return run_profile_mode(opset, kernels, M, reps, flush_mall);
    }
    return run_smoke_test(opset, kernels);
}
