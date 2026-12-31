#include "loom/loom_quant.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace loom;

namespace {

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

double rel_l2(const std::vector<float>& ref, const std::vector<float>& got) {
    double diff = 0.0, norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        diff += d * d;
        norm += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    const size_t bytes = v.size() * sizeof(T);
    const size_t alloc = (bytes < 16u) ? 16u : bytes;
    CHECK(hipMalloc(&d, alloc) == hipSuccess);
    if (bytes > 0) CHECK(hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
    return d;
}

template <typename T>
std::vector<T> download(const T* d, size_t count) {
    std::vector<T> out(count);
    if (count > 0) CHECK(hipMemcpy(out.data(), d, count * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
    return out;
}

std::vector<float> matmul_nt(const std::vector<float>& x, const std::vector<float>& w,
                             int64_t M, int64_t N, int64_t K) {
    std::vector<float> y(static_cast<size_t>(M * N), 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += static_cast<double>(x[static_cast<size_t>(m * K + k)]) *
                       static_cast<double>(w[static_cast<size_t>(n * K + k)]);
            }
            y[static_cast<size_t>(m * N + n)] = static_cast<float>(acc);
        }
    }
    return y;
}

void run_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
              int64_t M, int64_t N, int64_t K, uint32_t group_size, uint32_t rot_block,
              bool use_smooth, const char* expected_variant) {
    std::mt19937 rng(static_cast<uint32_t>(1000 + M * 7 + N * 13 + K + group_size + rot_block + (use_smooth ? 1 : 0)));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> w_f32(static_cast<size_t>(N * K));
    std::vector<float> x_f32(static_cast<size_t>(M * K));
    std::vector<uint16_t> x_bf16(static_cast<size_t>(M * K));
    for (float& v : w_f32) v = dist(rng);
    for (size_t i = 0; i < x_f32.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(dist(rng));
        x_bf16[i] = b;
        x_f32[i] = bf16_to_f32(b);
    }

    std::vector<uint16_t> smooth_f16;
    const uint16_t* sm_ptr = nullptr;
    if (use_smooth) {
        CHECK(lloyd3nz_fit_smooth_diag(x_f32.data(), M, K, 0.2f, smooth_f16).is_ok());
        sm_ptr = smooth_f16.data();
    }

    Lloyd3nzQuantOptions opt;
    opt.group_size = group_size;
    opt.rot_block = rot_block;
    opt.rot_seed = 1337u;
    std::vector<uint32_t> words;
    std::vector<uint8_t> scales;
    std::array<float, 4> cb_arr{};
    CHECK(lloyd3nz_quantize_chunk(w_f32.data(), DType::FP32, N, K, opt, sm_ptr, words, scales, cb_arr).is_ok());
    std::vector<float> cb_vec(cb_arr.begin(), cb_arr.end());

    // CPU reference
    std::vector<float> x_prep_ref_f32;
    CHECK(lloyd3nz_apply_act_prep(x_f32.data(), M, K, sm_ptr, rot_block, opt.rot_seed, x_prep_ref_f32).is_ok());
    std::vector<float> x_prep_ref_bf16_f32(x_prep_ref_f32.size());
    for (size_t i = 0; i < x_prep_ref_f32.size(); ++i) {
        x_prep_ref_bf16_f32[i] = bf16_to_f32(f32_to_bf16_rn(x_prep_ref_f32[i]));
    }
    std::vector<float> w_dec;
    CHECK(lloyd3nz_dequantize_chunk(words.data(), scales.data(), cb_arr.data(), N, K, group_size, w_dec).is_ok());
    const std::vector<float> y_ref = matmul_nt(x_prep_ref_bf16_f32, w_dec, M, N, K);

    // Upload buffers
    uint16_t* d_x = upload(x_bf16);
    uint16_t* d_smooth = use_smooth ? upload(smooth_f16) : nullptr;
    uint16_t* d_x_prep = nullptr;
    CHECK(hipMalloc(&d_x_prep, static_cast<size_t>(M * K) * 2u) == hipSuccess);
    uint32_t* d_w = upload(words);
    uint8_t* d_ws = upload(scales);
    float* d_cb = upload(cb_vec);
    uint16_t* d_y = nullptr;
    CHECK(hipMalloc(&d_y, static_cast<size_t>(M * N) * 2u) == hipSuccess);

    // Launch act_prep via KernelRegistry
    const OpSchema* ap_schema = opset.resolve("core", "lloyd3nz_act_prep", 2);
    CHECK(ap_schema != nullptr);
    AttrMap ap_attrs;
    ap_attrs.set("rot_block", static_cast<int64_t>(rot_block));
    ap_attrs.set("rot_seed", static_cast<int64_t>(opt.rot_seed));
    std::vector<TensorDesc> ap_in = {TensorDesc::make_dense(DType::BF16, {M, K})};
    if (use_smooth) ap_in.push_back(TensorDesc::make_dense(DType::FP16, {K}));
    std::vector<TensorDesc> ap_out = {TensorDesc::make_dense(DType::BF16, {M, K})};
    KernelMatchQuery ap_q;
    ap_q.op_id = ap_schema->id;
    ap_q.arch = "gfx1201";
    ap_q.device = DeviceType::Hip;
    ap_q.preferred_backend = Backend::Auto;
    ap_q.inputs = &ap_in;
    ap_q.outputs = &ap_out;
    ap_q.attrs = &ap_attrs;
    const KernelEntry* ap_ke = kernels.select(ap_q, ap_schema->qualified_name());
    CHECK(ap_ke != nullptr);
    const std::string expected_ap = (rot_block == 128u) ? "flydsl_lloyd3nz_act_prep_r128_bf16"
                                                        : "flydsl_lloyd3nz_act_prep_r0_bf16";
    if (ap_ke) CHECK(ap_ke->variant_id == expected_ap);
    if (ap_ke) {
        std::vector<void*> ap_bufs = {d_x};
        if (use_smooth) ap_bufs.push_back(d_smooth);
        ap_bufs.push_back(d_x_prep);
        LaunchContext ap_ctx;
        ap_ctx.stream = stream;
        ap_ctx.inputs = ap_in.data();
        ap_ctx.num_inputs = static_cast<uint32_t>(ap_in.size());
        ap_ctx.outputs = ap_out.data();
        ap_ctx.num_outputs = 1u;
        ap_ctx.attrs = &ap_attrs;
        CHECK(ap_ke->launch(ap_bufs.data(), ap_ctx).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    const std::vector<uint16_t> got_prep_b = download(d_x_prep, static_cast<size_t>(M * K));
    std::vector<float> got_prep_f(got_prep_b.size());
    for (size_t i = 0; i < got_prep_b.size(); ++i) got_prep_f[i] = bf16_to_f32(got_prep_b[i]);
    const double prep_err = rel_l2(x_prep_ref_bf16_f32, got_prep_f);
    CHECK(prep_err < 1e-2);

    // Launch linear_lloyd3nz (either exact requested variant or registry default)
    const OpSchema* ln_schema = opset.resolve("core", "linear_lloyd3nz", 2);
    CHECK(ln_schema != nullptr);
    AttrMap ln_attrs;
    ln_attrs.set("group_size", static_cast<int64_t>(group_size));
    std::vector<TensorDesc> ln_in = {
        TensorDesc::make_dense(DType::BF16, {M, K}),
        TensorDesc::make_packed_lloyd3nz({N, K}),
        TensorDesc::make_dense(DType::FP8_E4M3, {N, K / static_cast<int64_t>(group_size)}),
        TensorDesc::make_dense(DType::FP32, {4}),
    };
    std::vector<TensorDesc> ln_out = {TensorDesc::make_dense(DType::BF16, {M, N})};
    KernelMatchQuery ln_q;
    ln_q.op_id = ln_schema->id;
    ln_q.arch = "gfx1201";
    ln_q.device = DeviceType::Hip;
    ln_q.preferred_backend = Backend::Auto;
    ln_q.inputs = &ln_in;
    ln_q.outputs = &ln_out;
    ln_q.attrs = &ln_attrs;
    const KernelEntry* ln_ke = kernels.select(ln_q, ln_schema->qualified_name());
    CHECK(ln_ke != nullptr);
    if (ln_ke && expected_variant != nullptr) {
        CHECK(ln_ke->variant_id == expected_variant);
    }
    if (ln_ke) {
        void* ln_bufs[5] = {d_x_prep, d_w, d_ws, d_cb, d_y};
        LaunchContext ln_ctx;
        ln_ctx.stream = stream;
        ln_ctx.inputs = ln_in.data();
        ln_ctx.num_inputs = 4u;
        ln_ctx.outputs = ln_out.data();
        ln_ctx.num_outputs = 1u;
        ln_ctx.attrs = &ln_attrs;
        CHECK(ln_ke->launch(ln_bufs, ln_ctx).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    const std::vector<uint16_t> got_y_b = download(d_y, static_cast<size_t>(M * N));
    std::vector<float> got_y_f(got_y_b.size());
    for (size_t i = 0; i < got_y_b.size(); ++i) got_y_f[i] = bf16_to_f32(got_y_b[i]);
    const double out_err = rel_l2(y_ref, got_y_f);
    std::printf("[%s] %s g=%u rot=%u smooth=%d M=%lld N=%lld K=%lld prep_rel=%.5f out_rel=%.5f\n",
                (prep_err < 1e-2 && out_err < 1e-2) ? "PASS" : "FAIL",
                ln_ke ? ln_ke->variant_id.c_str() : "null",
                group_size, rot_block, use_smooth ? 1 : 0,
                static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                prep_err, out_err);
    CHECK(out_err < 1e-2);

    (void)hipFree(d_x);
    if (d_smooth) (void)hipFree(d_smooth);
    (void)hipFree(d_x_prep);
    (void)hipFree(d_w);
    (void)hipFree(d_ws);
    (void)hipFree(d_cb);
    (void)hipFree(d_y);
}

} // namespace

int main() {
    int dev_count = 0;
    int dev = 0;
    CHECK(hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0);
    for (int i = 0; i < dev_count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            dev = i;
            break;
        }
    }
    CHECK(hipSetDevice(dev) == hipSuccess);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    KernelRegistry kernels;
    CHECK(register_flydsl_kernels_gfx1201(opset, kernels).is_ok());
    kernels.init_modules();

    // Decode GEMV: all 4 modes + smooth on/off + odd N + non-128 K (unrotated).
    run_case(opset, kernels, stream, 1, 70, 256, 32, 0, false, "flydsl_lloyd3nz_gemv_g32_bf16");
    run_case(opset, kernels, stream, 1, 70, 256, 32, 0, true, "flydsl_lloyd3nz_gemv_g32_bf16");
    run_case(opset, kernels, stream, 1, 128, 512, 32, 128, true, "flydsl_lloyd3nz_gemv_g32_bf16");
    run_case(opset, kernels, stream, 5, 100, 256, 32, 128, false, "flydsl_lloyd3nz_gemv_g32_bf16");
    run_case(opset, kernels, stream, 1, 70, 192, 64, 0, true, "flydsl_lloyd3nz_gemv_g64_bf16");
    run_case(opset, kernels, stream, 1, 128, 512, 64, 128, true, "flydsl_lloyd3nz_gemv_g64_bf16");
    run_case(opset, kernels, stream, 3, 99, 256, 64, 128, false, "flydsl_lloyd3nz_gemv_g64_bf16");

    // Prefill WMMA: aligned & tail M/N, both g32/g64, rot=0/128, smooth=0/1.
    run_case(opset, kernels, stream, 33, 70, 256, 32, 0, true, "flydsl_lloyd3nz_wmma_g32_bf16");
    run_case(opset, kernels, stream, 64, 128, 512, 32, 128, true, "flydsl_lloyd3nz_wmma_g32_bf16");
    run_case(opset, kernels, stream, 128, 256, 2048, 32, 128, false, "flydsl_lloyd3nz_wmma_g32_bf16");
    run_case(opset, kernels, stream, 33, 70, 192, 64, 0, true, "flydsl_lloyd3nz_wmma_g64_bf16");
    run_case(opset, kernels, stream, 64, 128, 512, 64, 128, true, "flydsl_lloyd3nz_wmma_g64_bf16");
    run_case(opset, kernels, stream, 16, 100, 256, 64, 128, false, "flydsl_lloyd3nz_wmma_g64_bf16");

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}
