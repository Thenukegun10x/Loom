#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"

#include "flydsl_act_rwht_quant_a8_g_bf16.h"
#include "flydsl_act_rwht_quant_a8_pt_bf16.h"
#include "flydsl_linear_i4_w4a8_gemv_bf16.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace loom;

namespace {

bool hip_ok(hipError_t e, const char* w) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", w, hipGetErrorString(e));
        std::exit(1);
    }
    return true;
}

struct ShapeCase {
    const char* name;
    int N;
    int K;
};

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Measures pure GDDR6 read bandwidth across a ring of weight buffers >= 128 MB.
void bench_raw_memcpy_bw(hipStream_t stream) {
    const size_t bytes = 128ull * 1024ull * 1024ull;
    void *src = nullptr, *dst = nullptr;
    hip_ok(hipMalloc(&src, bytes), "malloc src");
    hip_ok(hipMalloc(&dst, bytes), "malloc dst");
    hip_ok(hipMemset(src, 1, bytes), "memset src");
    hip_ok(hipMemset(dst, 0, bytes), "memset dst");
    hipEvent_t s, e;
    hip_ok(hipEventCreate(&s), "ev s");
    hip_ok(hipEventCreate(&e), "ev e");
    for (int i = 0; i < 5; ++i) {
        hip_ok(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream), "warmup d2d");
    }
    hip_ok(hipStreamSynchronize(stream), "sync");
    std::vector<double> times;
    for (int r = 0; r < 20; ++r) {
        hip_ok(hipEventRecord(s, stream), "rec s");
        hip_ok(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream), "d2d");
        hip_ok(hipEventRecord(e, stream), "rec e");
        hip_ok(hipEventSynchronize(e), "sync e");
        float ms = 0.0f;
        hip_ok(hipEventElapsedTime(&ms, s, e), "elapsed");
        times.push_back(static_cast<double>(ms));
    }
    const double med_ms = median_of(times);
    const double gbs = (2.0 * static_cast<double>(bytes)) / (med_ms * 1e6);
    std::printf("RAW D2D 128MB (R+W): %.3f ms  ->  %.1f GB/s\n\n", med_ms, gbs);
    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    (void)hipFree(src);
    (void)hipFree(dst);
}

void bench_i4_shape(const ShapeCase& sc, int w_g_req, int a_g_req, int rot_block,
                    hipStream_t stream, bool stage2_only, const OpsetRegistry& opset, const KernelRegistry& kernels) {
    const int M = 1;
    const int N = sc.N;
    const int K = sc.K;
    const int w_g = (w_g_req == 0) ? K : w_g_req;
    const int eff_ag = (a_g_req == 0) ? K : a_g_req;
    const int sum_g = std::min(w_g, eff_ag);

    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
    const size_t ws_bytes = static_cast<size_t>(N) * static_cast<size_t>(K / w_g) * 2u;
    const size_t mat_bytes = w_bytes + ws_bytes;
    // Ring >= 96 MB so every replay streams strictly from GDDR6 (L2 is 8 MB).
    const int ring = std::max(1, static_cast<int>((96ull * 1024ull * 1024ull + mat_bytes - 1) / mat_bytes));
    const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * 2u;
    const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * 2u;

    std::vector<void*> d_ws(ring, nullptr), d_wss(ring, nullptr);
    for (int i = 0; i < ring; ++i) {
        hip_ok(hipMalloc(&d_ws[i], w_bytes), "malloc w");
        hip_ok(hipMalloc(&d_wss[i], ws_bytes), "malloc ws");
        hip_ok(hipMemset(d_ws[i], 0x35 + (i & 7), w_bytes), "memset w");
        hip_ok(hipMemset(d_wss[i], 0x20, ws_bytes), "memset ws");
    }
    void *d_x = nullptr, *d_y = nullptr, *d_xq = nullptr, *d_xs = nullptr, *d_xsum = nullptr;
    hip_ok(hipMalloc(&d_x, x_bytes), "malloc x");
    hip_ok(hipMalloc(&d_y, y_bytes), "malloc y");
    hip_ok(hipMalloc(&d_xq, static_cast<size_t>(M) * (K / 4) * 4u), "malloc xq");
    hip_ok(hipMalloc(&d_xs, static_cast<size_t>(M) * (K / eff_ag) * 4u), "malloc xs");
    hip_ok(hipMalloc(&d_xsum, static_cast<size_t>(M) * (K / sum_g) * 4u), "malloc xsum");
    hip_ok(hipMemset(d_x, 0x3C, x_bytes), "memset x");

    hipEvent_t s, e;
    hip_ok(hipEventCreate(&s), "ev s");
    hip_ok(hipEventCreate(&e), "ev e");

    if (stage2_only) {
        if (eff_ag == 32 || eff_ag == 128) {
            loom_aot_flydsl_act_rwht_quant_a8_g_bf16_gfx1201_call(d_x, d_xq, d_xs, d_xsum, M, K, eff_ag, sum_g, rot_block, 1337, stream);
        } else {
            loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(d_x, d_xq, d_xs, d_xsum, M, K, sum_g, rot_block, 1337, stream);
        }
        hip_ok(hipStreamSynchronize(stream), "sync init");

        // Capture ring in a HIP Graph to remove CPU launch overhead (matches loom_run steady state).
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "cap begin");
        for (int i = 0; i < ring; ++i) {
            loom_aot_flydsl_linear_i4_w4a8_gemv_bf16_gfx1201_call(
                d_xq, d_xs, d_xsum, d_ws[i], d_wss[i], d_y, M, N, K, w_g, eff_ag, sum_g, stream);
        }
        hip_ok(hipStreamEndCapture(stream, &g), "cap end");
        hip_ok(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "cap inst");

        for (int w = 0; w < 5; ++w) hip_ok(hipGraphLaunch(ge, stream), "warmup");
        hip_ok(hipStreamSynchronize(stream), "sync w");

        std::vector<double> times;
        for (int r = 0; r < 25; ++r) {
            hip_ok(hipEventRecord(s, stream), "rec s");
            hip_ok(hipGraphLaunch(ge, stream), "launch");
            hip_ok(hipEventRecord(e, stream), "rec e");
            hip_ok(hipEventSynchronize(e), "sync e");
            float ms = 0.0f;
            hip_ok(hipEventElapsedTime(&ms, s, e), "elapsed");
            times.push_back(static_cast<double>(ms) * 1000.0 / ring);
        }
        const double med_us = median_of(times);
        const double total_b = static_cast<double>(mat_bytes + x_bytes + y_bytes);
        const double w_gbs = static_cast<double>(mat_bytes) / (med_us * 1e3);
        const double tot_gbs = total_b / (med_us * 1e3);
        std::printf("  [S2 %6s N=%4d K=%4d wg=%4d ag=%4d rot=%3d] ring=%2d | %6.2f us/call | w=%.1f GB/s | tot=%.1f GB/s\n",
                    sc.name, N, K, w_g, eff_ag, rot_block, ring, med_us, w_gbs, tot_gbs);

        (void)hipGraphExecDestroy(ge);
        (void)hipGraphDestroy(g);
    } else {
        // Full Stage1 + Stage2 via Loom graph executor.
        GraphBuilder gb(opset, "core", 2);
        uint32_t tx = 0, tw = 0, tws = 0;
        (void)gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, K}), tx);
        (void)gb.add_input("w", TensorDesc::make_packed_i4({N, K}), tw);
        (void)gb.add_input("ws", TensorDesc::make_dense(DType::FP16, {N, K / w_g}), tws);
        AttrMap a;
        a.set("trans_b", true);
        a.set("group_size", static_cast<int64_t>(w_g));
        a.set("act_group_size", static_cast<int64_t>(a_g_req));
        a.set("rot_block", static_cast<int64_t>(rot_block));
        a.set("rot_seed", static_cast<int64_t>(1337));
        std::vector<uint32_t> o;
        (void)gb.add_node("core", "linear_i4_w4a8", {tx, tw, tws}, 1, a, {}, o);
        (void)gb.mark_output(o[0], "y");
        Graph graph;
        (void)gb.finalize(graph);
        CompileOptions opts;
        opts.device = DeviceType::Hip;
        opts.target_arch = "gfx1201";
        opts.enable_hip_graph = true;
        Executable exec;
        (void)Executable::compile(graph, opset, kernels, opts, exec);

        // Capture full ring in one graph using raw AOT calls (matches steady-state 42-layer graph).
        void* d_ws_area = nullptr;
        hip_ok(hipMalloc(&d_ws_area, 1024ull * 1024ull), "ws");
        void* pxq = d_ws_area;
        void* pxs = static_cast<uint8_t*>(d_ws_area) + align_up(static_cast<size_t>(M) * (K / 4) * 4u, 256);
        void* pxsum = static_cast<uint8_t*>(pxs) + align_up(static_cast<size_t>(M) * (K / eff_ag) * 4u, 256);
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "cap begin");
        for (int i = 0; i < ring; ++i) {
            if (eff_ag == 32 || eff_ag == 128) {
                loom_aot_flydsl_act_rwht_quant_a8_g_bf16_gfx1201_call(d_x, pxq, pxs, pxsum, M, K, eff_ag, sum_g, rot_block, 1337, stream);
            } else {
                loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(d_x, pxq, pxs, pxsum, M, K, sum_g, rot_block, 1337, stream);
            }
            loom_aot_flydsl_linear_i4_w4a8_gemv_bf16_gfx1201_call(
                pxq, pxs, pxsum, d_ws[i], d_wss[i], d_y, M, N, K, w_g, eff_ag, sum_g, stream);
        }
        hip_ok(hipStreamEndCapture(stream, &g), "cap end");
        hip_ok(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "cap inst");
        for (int w = 0; w < 5; ++w) hip_ok(hipGraphLaunch(ge, stream), "warmup");
        hip_ok(hipStreamSynchronize(stream), "sync w");
        std::vector<double> times;
        for (int r = 0; r < 25; ++r) {
            hip_ok(hipEventRecord(s, stream), "rec s");
            hip_ok(hipGraphLaunch(ge, stream), "launch");
            hip_ok(hipEventRecord(e, stream), "rec e");
            hip_ok(hipEventSynchronize(e), "sync e");
            float ms = 0.0f;
            hip_ok(hipEventElapsedTime(&ms, s, e), "elapsed");
            times.push_back(static_cast<double>(ms) * 1000.0 / ring);
        }
        const double med_us = median_of(times);
        const double w_gbs = static_cast<double>(mat_bytes) / (med_us * 1e3);
        std::printf("  [12 %6s N=%4d K=%4d wg=%4d ag=%4d rot=%3d] ring=%2d | %6.2f us/call | w=%.1f GB/s\n",
                    sc.name, N, K, w_g, eff_ag, rot_block, ring, med_us, w_gbs);
        (void)hipGraphExecDestroy(ge);
        (void)hipGraphDestroy(g);
        (void)hipFree(d_ws_area);
    }

    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    (void)hipFree(d_x);
    (void)hipFree(d_y);
    (void)hipFree(d_xq);
    (void)hipFree(d_xs);
    (void)hipFree(d_xsum);
    for (int i = 0; i < ring; ++i) {
        (void)hipFree(d_ws[i]);
        (void)hipFree(d_wss[i]);
    }
}

void bench_stage1(int K, int a_g_req, int rot_block, hipStream_t stream) {
    const int M = 1;
    const int eff_ag = (a_g_req == 0) ? K : a_g_req;
    void *d_x = nullptr, *d_xq = nullptr, *d_xs = nullptr, *d_xsum = nullptr;
    hip_ok(hipMalloc(&d_x, static_cast<size_t>(K) * 2u), "x");
    hip_ok(hipMalloc(&d_xq, static_cast<size_t>(K / 4) * 4u), "xq");
    hip_ok(hipMalloc(&d_xs, static_cast<size_t>(K / eff_ag) * 4u), "xs");
    hip_ok(hipMalloc(&d_xsum, static_cast<size_t>(K / 32) * 4u), "xsum");
    hip_ok(hipMemset(d_x, 0x3C, static_cast<size_t>(K) * 2u), "memset");

    hipGraph_t g = nullptr;
    hipGraphExec_t ge = nullptr;
    const int reps_in_graph = 100;
    hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "cap begin");
    for (int i = 0; i < reps_in_graph; ++i) {
        if (eff_ag == 32 || eff_ag == 128) {
            loom_aot_flydsl_act_rwht_quant_a8_g_bf16_gfx1201_call(d_x, d_xq, d_xs, d_xsum, M, K, eff_ag, eff_ag, rot_block, 1337, stream);
        } else {
            loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(d_x, d_xq, d_xs, d_xsum, M, K, eff_ag, rot_block, 1337, stream);
        }
    }
    hip_ok(hipStreamEndCapture(stream, &g), "cap end");
    hip_ok(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "cap inst");
    hipEvent_t s, e;
    hip_ok(hipEventCreate(&s), "s");
    hip_ok(hipEventCreate(&e), "e");
    for (int w = 0; w < 5; ++w) hip_ok(hipGraphLaunch(ge, stream), "w");
    hip_ok(hipStreamSynchronize(stream), "sw");
    std::vector<double> times;
    for (int r = 0; r < 20; ++r) {
        hip_ok(hipEventRecord(s, stream), "rs");
        hip_ok(hipGraphLaunch(ge, stream), "l");
        hip_ok(hipEventRecord(e, stream), "re");
        hip_ok(hipEventSynchronize(e), "se");
        float ms = 0.0f;
        hip_ok(hipEventElapsedTime(&ms, s, e), "el");
        times.push_back(static_cast<double>(ms) * 1000.0 / reps_in_graph);
    }
    std::printf("  [S1 K=%4d ag=%4d rot=%3d] %.2f us/call\n", K, eff_ag, rot_block, median_of(times));
    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    (void)hipGraphExecDestroy(ge);
    (void)hipGraphDestroy(g);
    (void)hipFree(d_x);
    (void)hipFree(d_xq);
    (void)hipFree(d_xs);
    (void)hipFree(d_xsum);
}

} // namespace

int main() {
    int count = 0;
    hip_ok(hipGetDeviceCount(&count), "getDeviceCount");
    int dev = 0;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            std::printf("Device %d: %s (%s)\n", i, prop.name, prop.gcnArchName);
            break;
        }
    }
    hip_ok(hipSetDevice(dev), "setDevice");

    OpsetRegistry opset;
    (void)register_core_opset_v1(opset);
    (void)register_core_opset_v2(opset);
    KernelRegistry kernels;
    (void)register_flydsl_kernels_gfx1201(opset, kernels);
    kernels.init_modules();

    hipStream_t stream = nullptr;
    hip_ok(hipStreamCreate(&stream), "streamCreate");

    bench_raw_memcpy_bw(stream);

    std::printf("=== Stage 1 Only (HIP Graph 100x, L2-hot) ===\n");
    bench_stage1(2048, 32, 0, stream);
    bench_stage1(2048, 128, 128, stream);
    bench_stage1(2048, 0, 128, stream);
    bench_stage1(6144, 128, 128, stream);
    bench_stage1(6144, 0, 128, stream);

    const ShapeCase shapes[] = {
        {"q/o", 2048, 2048},
        {"k/v", 256, 2048},
        {"gate", 6144, 2048},
        {"down", 2048, 6144},
    };

    std::printf("\n=== Stage 2 Only (cold DRAM >=96MB ring, HIP Graph) ===\n");
    for (const auto& sc : shapes) {
        bench_i4_shape(sc, 32, 32, 0, stream, true, opset, kernels);
        bench_i4_shape(sc, 32, 128, 128, stream, true, opset, kernels);
        bench_i4_shape(sc, 0, 0, 128, stream, true, opset, kernels);
        bench_i4_shape(sc, 0, 128, 128, stream, true, opset, kernels);
    }

    std::printf("\n=== Stage 1 + Stage 2 (cold DRAM >=96MB ring, HIP Graph) ===\n");
    for (const auto& sc : shapes) {
        bench_i4_shape(sc, 32, 32, 0, stream, false, opset, kernels);
        bench_i4_shape(sc, 32, 128, 128, stream, false, opset, kernels);
        bench_i4_shape(sc, 0, 0, 128, stream, false, opset, kernels);
    }

    (void)hipStreamDestroy(stream);
    return 0;
}
