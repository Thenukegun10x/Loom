#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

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
    return run_smoke_test(opset, kernels);
}
