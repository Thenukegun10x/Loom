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

    run_case(opset, kernels, 1, 2048, 2048);   // decode projection
    run_case(opset, kernels, 1, 256, 2048);    // K/V projection
    run_case(opset, kernels, 7, 2048, 2048);   // DSpark draft block M=7
    run_case(opset, kernels, 7, 8192, 2048);   // gate/up M=7
    run_case(opset, kernels, 1, 2048, 8192);   // down projection K=8192
    run_case(opset, kernels, 4, 256, 256);     // markov_w2 style small K
    run_case(opset, kernels, 16, 512, 512);    // larger M sanity

    kernels.unload_modules();
    TEST_MAIN_END();
}
