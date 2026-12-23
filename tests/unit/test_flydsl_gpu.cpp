#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

int run_parity_mode(const std::string& dir, const OpsetRegistry& opset, const KernelRegistry& kernels) {
    // Expects meta.txt with lines: <dtype> <rows> <cols> <eps>
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) {
        std::fprintf(stderr, "Failed to open %s/meta.txt\n", dir.c_str());
        return 1;
    }

    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreate(&stream), "hipStreamCreate")) return 1;

    std::string dt_str;
    int64_t rows = 0, cols = 0;
    double eps = 1e-6;
    while (meta >> dt_str >> rows >> cols >> eps) {
        DType dt = DType::Invalid;
        CHECK(dtype_from_name(dt_str, dt));
        const std::string prefix = dir + "/" + dt_str + "_" + std::to_string(rows) + "x" + std::to_string(cols);

        std::vector<uint8_t> h_x, h_w, h_b;
        CHECK(read_file_bytes(prefix + "_x.bin", h_x));
        CHECK(read_file_bytes(prefix + "_w.bin", h_w));
        CHECK(read_file_bytes(prefix + "_b.bin", h_b));

        const size_t x_bytes = h_x.size();
        const size_t w_bytes = h_w.size();
        void *d_x = nullptr, *d_w = nullptr, *d_b = nullptr, *d_y_lin = nullptr, *d_y_grp = nullptr;
        CHECK(hip_ok(hipMalloc(&d_x, x_bytes), "hipMalloc d_x"));
        CHECK(hip_ok(hipMalloc(&d_w, w_bytes), "hipMalloc d_w"));
        CHECK(hip_ok(hipMalloc(&d_b, x_bytes), "hipMalloc d_b"));
        CHECK(hip_ok(hipMalloc(&d_y_lin, x_bytes), "hipMalloc d_y_lin"));
        CHECK(hip_ok(hipMalloc(&d_y_grp, x_bytes), "hipMalloc d_y_grp"));
        CHECK(hip_ok(hipMemcpy(d_x, h_x.data(), x_bytes, hipMemcpyHostToDevice), "H2D x"));
        CHECK(hip_ok(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice), "H2D w"));
        CHECK(hip_ok(hipMemcpy(d_b, h_b.data(), x_bytes, hipMemcpyHostToDevice), "H2D b"));

        // Build graph: y = copy(add(rmsnorm(x, w, eps), b))
        GraphBuilder gb(opset, "core", 1);
        uint32_t tx = 0, tw = 0, tb = 0;
        CHECK(gb.add_input("x", TensorDesc::make_dense(dt, {rows, cols}), tx).is_ok());
        CHECK(gb.add_input("w", TensorDesc::make_dense(dt, {cols}), tw).is_ok());
        CHECK(gb.add_input("b", TensorDesc::make_dense(dt, {rows, cols}), tb).is_ok());
        AttrMap nrm_attrs;
        nrm_attrs.set("eps", eps);
        std::vector<uint32_t> t1, t2, t3;
        CHECK(gb.add_node("core", "rmsnorm", {tx, tw}, 1, nrm_attrs, {}, t1).is_ok());
        CHECK(gb.add_node("core", "add", {t1[0], tb}, 1, {}, {}, t2).is_ok());
        CHECK(gb.add_node("core", "copy", {t2[0]}, 1, {}, {}, t3).is_ok());
        CHECK(gb.mark_output(t3[0], "y").is_ok());

        Graph g;
        CHECK(gb.finalize(g).is_ok());

        // Linear compiled run.
        CompileOptions opts_lin;
        opts_lin.device = DeviceType::Hip;
        opts_lin.target_arch = "gfx1201";
        opts_lin.enable_hip_graph = false;
        Executable exec_lin;
        CHECK(Executable::compile(g, opset, kernels, opts_lin, exec_lin).is_ok());
        Bindings b_lin(exec_lin);
        CHECK(b_lin.set_input(0, d_x).is_ok());
        CHECK(b_lin.set_input(1, d_w).is_ok());
        CHECK(b_lin.set_input(2, d_b).is_ok());
        CHECK(b_lin.set_output(0, d_y_lin).is_ok());
        CHECK(exec_lin.run(b_lin, stream).is_ok());
        CHECK(hip_ok(hipStreamSynchronize(stream), "sync lin"));

        // HIP Graph capture + replay run.
        CompileOptions opts_grp = opts_lin;
        opts_grp.enable_hip_graph = true;
        Executable exec_grp;
        CHECK(Executable::compile(g, opset, kernels, opts_grp, exec_grp).is_ok());
        CHECK(exec_grp.hip_graph_eligible());
        Bindings b_grp(exec_grp);
        CHECK(b_grp.set_input(0, d_x).is_ok());
        CHECK(b_grp.set_input(1, d_w).is_ok());
        CHECK(b_grp.set_input(2, d_b).is_ok());
        CHECK(b_grp.set_output(0, d_y_grp).is_ok());
        CHECK(exec_grp.capture(b_grp, stream).is_ok());
        CHECK(exec_grp.hip_graph_captured());
        CHECK(exec_grp.run(b_grp, stream).is_ok());
        CHECK(exec_grp.hip_graph_replay_count() == 1);

        std::vector<uint8_t> out_lin(x_bytes), out_grp(x_bytes);
        CHECK(hip_ok(hipMemcpy(out_lin.data(), d_y_lin, x_bytes, hipMemcpyDeviceToHost), "D2H lin"));
        CHECK(hip_ok(hipMemcpy(out_grp.data(), d_y_grp, x_bytes, hipMemcpyDeviceToHost), "D2H grp"));
        CHECK(out_lin == out_grp);
        CHECK(write_file_bytes(prefix + "_out.bin", out_grp.data(), out_grp.size()));

        (void)hipFree(d_x);
        (void)hipFree(d_w);
        (void)hipFree(d_b);
        (void)hipFree(d_y_lin);
        (void)hipFree(d_y_grp);
    }

    (void)hipStreamDestroy(stream);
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

    KernelRegistry kernels;
    Status rst = register_flydsl_kernels_gfx1201(opset, kernels);
    if (!rst.is_ok()) {
        std::fprintf(stderr, "register_flydsl_kernels_gfx1201 failed: %s\n", rst.message.c_str());
        return 1;
    }
    kernels.init_modules();

    // Dispatch selection regression: the small-M wmma tile must not hijack
    // 128-row tiles, while still covering genuine small-M prefill shapes.
    {
        const OpSchema* lin = opset.resolve("core", "linear", 1);
        CHECK(lin != nullptr);
        auto select_variant = [&](int64_t M, int64_t N, int64_t K) -> std::string {
            const std::vector<TensorDesc> ins = {
                TensorDesc::make_dense(DType::BF16, {M, K}),
                TensorDesc::make_dense(DType::BF16, {N, K}),
            };
            const std::vector<TensorDesc> outs = {
                TensorDesc::make_dense(DType::BF16, {M, N}),
            };
            AttrMap attrs;
            attrs.set("trans_b", true);
            KernelMatchQuery q;
            q.op_id = lin->id;
            q.arch = "gfx1201";
            q.device = DeviceType::Hip;
            q.preferred_backend = Backend::Auto;
            q.inputs = &ins;
            q.outputs = &outs;
            q.attrs = &attrs;
            const KernelEntry* picked = kernels.select(q, lin->qualified_name());
            return picked ? picked->variant_id : std::string();
        };
        CHECK(select_variant(128, 8192, 2048) == "flydsl_linear_bf16_wmma_128");
        CHECK(select_variant(128, 2048, 2048) == "flydsl_linear_bf16_wmma");
        CHECK(select_variant(64, 8192, 2048) == "flydsl_linear_bf16_wmma_m16");
        CHECK(select_variant(16, 8192, 2048) == "flydsl_linear_bf16_wmma_m16");
        CHECK(select_variant(144, 8192, 2048) == "flydsl_linear_bf16_wmma_m16");
        CHECK(select_variant(192, 8192, 2048) == "flydsl_linear_bf16_wmma");
        CHECK(select_variant(128, 512, 2048) == "flydsl_linear_bf16_wmma_small");
        CHECK(select_variant(1, 6144, 2048) == "flydsl_linear_bf16");
    }

    if (argc == 3 && std::string(argv[1]) == "--parity-dir") {
        return run_parity_mode(argv[2], opset, kernels);
    }

    // Standalone smoke test: FP32 rmsnorm -> add -> copy with Eager, Linear, and HIP Graph replay.
    constexpr int64_t rows = 4;
    constexpr int64_t cols = 300; // Deliberately not a multiple of 256.
    constexpr size_t n = static_cast<size_t>(rows * cols);
    constexpr double eps = 1e-6;

    std::vector<float> h_x1(n), h_x2(n), h_w(cols), h_b(n);
    for (size_t i = 0; i < n; ++i) {
        h_x1[i] = std::sin(0.13f * static_cast<float>(i));
        h_x2[i] = std::cos(0.07f * static_cast<float>(i)) * 1.5f;
        h_b[i] = 0.01f * static_cast<float>(static_cast<int>(i % 19) - 9);
    }
    for (int64_t c = 0; c < cols; ++c) {
        h_w[static_cast<size_t>(c)] = 0.5f + 0.002f * static_cast<float>(c);
    }

    auto cpu_ref = [&](const std::vector<float>& x) {
        std::vector<float> y(n);
        for (int64_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int64_t c = 0; c < cols; ++c) {
                const double v = x[static_cast<size_t>(r * cols + c)];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + eps);
            for (int64_t c = 0; c < cols; ++c) {
                const size_t idx = static_cast<size_t>(r * cols + c);
                y[idx] = static_cast<float>(x[idx] * inv * h_w[static_cast<size_t>(c)] + h_b[idx]);
            }
        }
        return y;
    };

    float *d_x = nullptr, *d_w = nullptr, *d_b = nullptr, *d_y = nullptr, *d_tmp1 = nullptr, *d_tmp2 = nullptr;
    CHECK(hip_ok(hipMalloc(&d_x, n * sizeof(float)), "hipMalloc d_x"));
    CHECK(hip_ok(hipMalloc(&d_w, cols * sizeof(float)), "hipMalloc d_w"));
    CHECK(hip_ok(hipMalloc(&d_b, n * sizeof(float)), "hipMalloc d_b"));
    CHECK(hip_ok(hipMalloc(&d_y, n * sizeof(float)), "hipMalloc d_y"));
    CHECK(hip_ok(hipMalloc(&d_tmp1, n * sizeof(float)), "hipMalloc d_tmp1"));
    CHECK(hip_ok(hipMalloc(&d_tmp2, n * sizeof(float)), "hipMalloc d_tmp2"));
    CHECK(hip_ok(hipMemcpy(d_x, h_x1.data(), n * sizeof(float), hipMemcpyHostToDevice), "H2D x1"));
    CHECK(hip_ok(hipMemcpy(d_w, h_w.data(), cols * sizeof(float), hipMemcpyHostToDevice), "H2D w"));
    CHECK(hip_ok(hipMemcpy(d_b, h_b.data(), n * sizeof(float), hipMemcpyHostToDevice), "H2D b"));

    hipStream_t stream = nullptr;
    CHECK(hip_ok(hipStreamCreate(&stream), "hipStreamCreate"));

    // 1. Eager run.
    EagerRunner eager(opset, kernels, "gfx1201");
    const TensorDesc d_rc = TensorDesc::make_dense(DType::FP32, {rows, cols});
    const TensorDesc d_c = TensorDesc::make_dense(DType::FP32, {cols});
    AttrMap nrm_attrs;
    nrm_attrs.set("eps", eps);
    void* ein1[] = {d_x, d_w}; void* eout1[] = {d_tmp1};
    CHECK(eager.run_op("core", "rmsnorm", 1, DeviceType::Hip, Backend::FlyDsl, nrm_attrs,
                       {d_rc, d_c}, ein1, {d_rc}, eout1, stream).is_ok());
    void* ein2[] = {d_tmp1, d_b}; void* eout2[] = {d_tmp2};
    CHECK(eager.run_op("core", "add", 1, DeviceType::Hip, Backend::FlyDsl, {},
                       {d_rc, d_rc}, ein2, {d_rc}, eout2, stream).is_ok());
    void* ein3[] = {d_tmp2}; void* eout3[] = {d_y};
    CHECK(eager.run_op("core", "copy", 1, DeviceType::Hip, Backend::FlyDsl, {},
                       {d_rc}, ein3, {d_rc}, eout3, stream).is_ok());
    CHECK(hip_ok(hipStreamSynchronize(stream), "sync eager"));
    std::vector<float> h_eager(n);
    CHECK(hip_ok(hipMemcpy(h_eager.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost), "D2H eager"));

    const auto ref1 = cpu_ref(h_x1);
    for (size_t i = 0; i < n; ++i) CHECK_NEAR(h_eager[i], ref1[i], 1e-5);

    // 2. Compiled graph + HIP Graph capture & replay (mutating input data between replays!).
    GraphBuilder gb(opset, "core", 1);
    uint32_t tx = 0, tw = 0, tb = 0;
    CHECK(gb.add_input("x", d_rc, tx).is_ok());
    CHECK(gb.add_input("w", d_c, tw).is_ok());
    CHECK(gb.add_input("b", d_rc, tb).is_ok());
    std::vector<uint32_t> t1, t2, t3;
    CHECK(gb.add_node("core", "rmsnorm", {tx, tw}, 1, nrm_attrs, {}, t1).is_ok());
    CHECK(gb.add_node("core", "add", {t1[0], tb}, 1, {}, {}, t2).is_ok());
    CHECK(gb.add_node("core", "copy", {t2[0]}, 1, {}, {}, t3).is_ok());
    CHECK(gb.mark_output(t3[0], "y").is_ok());

    Graph g;
    CHECK(gb.finalize(g).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    opts.enable_hip_graph = true;
    Executable exec;
    CHECK(Executable::compile(g, opset, kernels, opts, exec).is_ok());
    CHECK(exec.hip_graph_eligible());

    Bindings b(exec);
    CHECK(b.set_input(0, d_x).is_ok());
    CHECK(b.set_input(1, d_w).is_ok());
    CHECK(b.set_input(2, d_b).is_ok());
    CHECK(b.set_output(0, d_y).is_ok());

    CHECK(exec.capture(b, stream).is_ok());
    CHECK(exec.hip_graph_captured());
    std::printf("\n%s\n", exec.dump().c_str());

    // Replay #1 with x1.
    CHECK(exec.run(b, stream).is_ok());
    std::vector<float> h_r1(n);
    CHECK(hip_ok(hipMemcpy(h_r1.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost), "D2H r1"));
    for (size_t i = 0; i < n; ++i) CHECK_NEAR(h_r1[i], ref1[i], 1e-5);

    // Replay #2 with x2 in the SAME device buffer (no re-capture!).
    CHECK(hip_ok(hipMemcpy(d_x, h_x2.data(), n * sizeof(float), hipMemcpyHostToDevice), "H2D x2"));
    CHECK(exec.run(b, stream).is_ok());
    CHECK(exec.hip_graph_replay_count() == 2);
    std::vector<float> h_r2(n);
    CHECK(hip_ok(hipMemcpy(h_r2.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost), "D2H r2"));
    const auto ref2 = cpu_ref(h_x2);
    for (size_t i = 0; i < n; ++i) CHECK_NEAR(h_r2[i], ref2[i], 1e-5);

    (void)hipStreamDestroy(stream);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
    (void)hipFree(d_b);
    (void)hipFree(d_y);
    (void)hipFree(d_tmp1);
    (void)hipFree(d_tmp2);
    TEST_MAIN_END();
}
