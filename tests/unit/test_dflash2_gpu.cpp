#include "loom/graph.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

void run_dflash2_dconv_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
                            int M, int H, int GS, int side) {
    const int NG = H / GS;
    std::mt19937 rng(1234u + static_cast<unsigned>(M * 31 + H + side * 7));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(M) * H);
    std::vector<uint16_t> dyn(static_cast<size_t>(M) * 4 * NG);
    std::vector<uint16_t> base(static_cast<size_t>(2) * 2 * H);
    for (auto& v : x) v = f32_to_bf16_rn(nd(rng) * 0.5f);
    for (auto& v : dyn) v = f32_to_bf16_rn(nd(rng) * 0.25f);
    for (auto& v : base) v = f32_to_bf16_rn(1.0f + 0.25f * nd(rng));

    std::vector<uint16_t> ref(static_cast<size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < H; ++c) {
            const int g = c / GS;
            const size_t xoff = static_cast<size_t>(m) * H + c;
            const float x0 = bf16_to_f32(x[xoff]);
            const float xp = (m > 0) ? bf16_to_f32(x[xoff - H]) : 0.0f;
            const float b0 = bf16_to_f32(base[static_cast<size_t>(side) * 2 * H + c]);
            const float b1 = bf16_to_f32(base[static_cast<size_t>(side) * 2 * H + H + c]);
            const size_t doff = static_cast<size_t>(m) * 4 * NG + static_cast<size_t>(side) * 2 * NG;
            const float d0 = bf16_to_f32(dyn[doff + g]);
            const float d1 = bf16_to_f32(dyn[doff + NG + g]);
            const float y = (b0 + d0) * x0 + (b1 + d1) * xp;
            ref[xoff] = f32_to_bf16_rn(y);
        }
    }

    auto make_dev = [](const std::vector<uint16_t>& v) -> void* {
        void* p = nullptr;
        CHECK(hipMalloc(&p, v.size() * sizeof(uint16_t)) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    void* d_x = make_dev(x);
    void* d_dyn = make_dev(dyn);
    void* d_base = make_dev(base);
    void* d_y = nullptr;
    CHECK(hipMalloc(&d_y, ref.size() * sizeof(uint16_t)) == hipSuccess);

    GraphBuilder gb(opset, "core", 2);
    uint32_t tx = 0, td = 0, tb = 0;
    CHECK(gb.add_input("x", TensorDesc::make_dense(DType::BF16, {M, H}), tx).is_ok());
    CHECK(gb.add_input("dyn", TensorDesc::make_dense(DType::BF16, {M, 4 * NG}), td).is_ok());
    CHECK(gb.add_input("base", TensorDesc::make_dense(DType::BF16, {2, 2, H}), tb).is_ok());
    AttrMap a;
    a.set("group_size", static_cast<int64_t>(GS));
    a.set("side", static_cast<int64_t>(side));
    std::vector<uint32_t> out;
    CHECK(gb.add_node("core", "dflash2_dconv", {tx, td, tb}, 1, a, {}, out).is_ok());
    CHECK(gb.mark_output(out[0], "y").is_ok());
    Graph graph;
    CHECK(gb.finalize(graph).is_ok());

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = "gfx1201";
    Executable exec;
    Status st = Executable::compile(graph, opset, kernels, opts, exec);
    if (!st) std::fprintf(stderr, "[dflash2_dconv] compile failed: %s\n", st.message.c_str());
    CHECK(st.is_ok());
    Bindings bind(exec);
    CHECK(bind.set_input(0, d_x).is_ok());
    CHECK(bind.set_input(1, d_dyn).is_ok());
    CHECK(bind.set_input(2, d_base).is_ok());
    CHECK(bind.set_output(0, d_y).is_ok());
    CHECK(exec.run(bind, stream).is_ok());
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<uint16_t> got(ref.size());
    CHECK(hipMemcpy(got.data(), d_y, got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
    double err2 = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = bf16_to_f32(got[i]);
        const double r = bf16_to_f32(ref[i]);
        err2 += (g - r) * (g - r);
        den += r * r;
        max_abs = std::max(max_abs, std::fabs(g - r));
    }
    const double rel = std::sqrt(err2) / (std::sqrt(den) + 1e-12);
    std::fprintf(stderr, "  [dflash2_dconv M=%d H=%d GS=%d side=%d] relL2=%.7f max_abs=%.6f\n",
                 M, H, GS, side, rel, max_abs);
    CHECK(rel < 0.002);
    CHECK(max_abs < 0.05);

    (void)hipFree(d_x);
    (void)hipFree(d_dyn);
    (void)hipFree(d_base);
    (void)hipFree(d_y);
}

} // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 0;
    }
    int dev = -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            break;
        }
    }
    if (dev < 0) {
        std::printf("SKIP: no gfx1201 device\n");
        return 0;
    }
    CHECK(hipSetDevice(dev) == hipSuccess);
    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    run_dflash2_dconv_case(opset, kernels, stream, 5, 64, 16, 0);
    run_dflash2_dconv_case(opset, kernels, stream, 5, 64, 16, 1);
    run_dflash2_dconv_case(opset, kernels, stream, 1, 64, 16, 0);
    run_dflash2_dconv_case(opset, kernels, stream, 16, 256, 16, 0);
    run_dflash2_dconv_case(opset, kernels, stream, 16, 256, 16, 1);

    (void)hipStreamDestroy(stream);
    kernels.unload_modules();
    TEST_MAIN_END();
}
