#include "loom/loom_quant.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"
#include "register_kernels_gfx1201.hpp"
#include "test_framework.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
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

void run_i8_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
                 int64_t M, int64_t N, int64_t K, uint32_t group_size, uint32_t rot_block,
                 bool use_smooth) {
    std::mt19937 rng(static_cast<uint32_t>(5000 + M * 3 + N * 7 + K + group_size + rot_block + (use_smooth ? 1 : 0)));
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

    const int64_t G = K / static_cast<int64_t>(group_size);
    const int64_t M_pad = ((M + 127) / 128) * 128;

    // CPU reference: fp32 prep -> per-group INT8 quant; CB -> INT8 codes with global cb_scale.
    std::vector<float> x_prep;
    CHECK(lloyd3nz_apply_act_prep(x_f32.data(), M, K, sm_ptr, rot_block, opt.rot_seed, x_prep).is_ok());
    std::vector<float> x_qdeq(static_cast<size_t>(M * K));
    std::vector<float> xs_ref(static_cast<size_t>(G * M_pad), 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t gi = 0; gi < G; ++gi) {
            const size_t base = static_cast<size_t>(m * K + gi * group_size);
            float amax = 0.0f;
            for (uint32_t j = 0; j < group_size; ++j) amax = std::max(amax, std::fabs(x_prep[base + j]));
            const float scale = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xs_ref[static_cast<size_t>(gi * M_pad + m)] = scale;
            for (uint32_t j = 0; j < group_size; ++j) {
                float v = x_prep[base + j] * inv;
                v = std::max(-127.0f, std::min(127.0f, v));
                const float q = std::nearbyint(v);
                x_qdeq[base + j] = q * scale;
            }
        }
    }
    float cmax = 0.0f;
    for (float c : cb_arr) cmax = std::max(cmax, c);
    const float cb_scale = (cmax > 0.0f) ? (cmax / 127.0f) : 1.0f;
    const float inv_cb = (cmax > 0.0f) ? (127.0f / cmax) : 0.0f;
    std::array<float, 4> cb_q{};
    for (int i = 0; i < 4; ++i) {
        float v = cb_arr[static_cast<size_t>(i)] * inv_cb;
        v = std::max(0.0f, std::min(127.0f, v));
        cb_q[static_cast<size_t>(i)] = std::nearbyint(v) * cb_scale;
    }
    std::vector<float> w_dec_q;
    CHECK(lloyd3nz_dequantize_chunk(words.data(), scales.data(), cb_q.data(), N, K, group_size, w_dec_q).is_ok());
    const std::vector<float> y_ref = matmul_nt(x_qdeq, w_dec_q, M, N, K);

    uint16_t* d_x = upload(x_bf16);
    uint16_t* d_smooth = use_smooth ? upload(smooth_f16) : nullptr;
    int8_t* d_xq = nullptr;
    float* d_xs = nullptr;
    CHECK(hipMalloc(&d_xq, static_cast<size_t>(M * K) + 16u) == hipSuccess);
    CHECK(hipMalloc(&d_xs, static_cast<size_t>(G * M_pad) * sizeof(float)) == hipSuccess);
    uint32_t* d_w = upload(words);
    uint8_t* d_ws = upload(scales);
    std::vector<float> cb_vec(cb_arr.begin(), cb_arr.end());
    float* d_cb = upload(cb_vec);
    uint16_t* d_y = nullptr;
    CHECK(hipMalloc(&d_y, static_cast<size_t>(M * N) * 2u) == hipSuccess);

    // 1. lloyd3nz_act_quant
    const OpSchema* aq_schema = opset.resolve("core", "lloyd3nz_act_quant", 2);
    CHECK(aq_schema != nullptr);
    AttrMap aq_attrs;
    aq_attrs.set("group_size", static_cast<int64_t>(group_size));
    aq_attrs.set("rot_block", static_cast<int64_t>(rot_block));
    aq_attrs.set("rot_seed", static_cast<int64_t>(opt.rot_seed));
    std::vector<TensorDesc> aq_in = {TensorDesc::make_dense(DType::BF16, {M, K})};
    if (use_smooth) aq_in.push_back(TensorDesc::make_dense(DType::FP16, {K}));
    std::vector<TensorDesc> aq_out = {
        TensorDesc::make_dense(DType::INT8, {M, K}),
        TensorDesc::make_dense(DType::FP32, {G, M_pad}),
    };
    KernelMatchQuery aq_q;
    aq_q.op_id = aq_schema->id; aq_q.arch = "gfx1201"; aq_q.device = DeviceType::Hip;
    aq_q.preferred_backend = Backend::Auto;
    aq_q.inputs = &aq_in; aq_q.outputs = &aq_out; aq_q.attrs = &aq_attrs;
    const KernelEntry* aq_ke = kernels.select(aq_q, aq_schema->qualified_name());
    CHECK(aq_ke != nullptr);
    const std::string expected_aq = std::string("flydsl_lloyd3nz_act_quant_") +
        (rot_block == 128u ? "r128" : "r0") + "_g" + std::to_string(group_size) + "_bf16";
    if (aq_ke) CHECK(aq_ke->variant_id == expected_aq);
    if (aq_ke) {
        std::vector<void*> aq_bufs = {d_x};
        if (use_smooth) aq_bufs.push_back(d_smooth);
        aq_bufs.push_back(d_xq);
        aq_bufs.push_back(d_xs);
        LaunchContext ctx; ctx.stream = stream; ctx.inputs = aq_in.data();
        ctx.num_inputs = static_cast<uint32_t>(aq_in.size());
        ctx.outputs = aq_out.data(); ctx.num_outputs = 2u; ctx.attrs = &aq_attrs;
        CHECK(aq_ke->launch(aq_bufs.data(), ctx).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    const std::vector<int8_t> got_xq = download(d_xq, static_cast<size_t>(M * K));
    const std::vector<float> got_xs = download(d_xs, static_cast<size_t>(G * M_pad));
    std::vector<float> got_xdeq(static_cast<size_t>(M * K));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t gi = 0; gi < G; ++gi) {
            const float sc = got_xs[static_cast<size_t>(gi * M_pad + m)];
            for (uint32_t j = 0; j < group_size; ++j) {
                const size_t k = static_cast<size_t>(gi * group_size + j);
                got_xdeq[static_cast<size_t>(m * K + k)] =
                    static_cast<float>(got_xq[static_cast<size_t>(m * K + k)]) * sc;
            }
        }
    }
    const double xq_err = rel_l2(x_qdeq, got_xdeq);

    // 2. linear_lloyd3nz_i8
    const OpSchema* ln_schema = opset.resolve("core", "linear_lloyd3nz_i8", 2);
    CHECK(ln_schema != nullptr);
    AttrMap ln_attrs;
    ln_attrs.set("group_size", static_cast<int64_t>(group_size));
    std::vector<TensorDesc> ln_in = {
        TensorDesc::make_dense(DType::INT8, {M, K}),
        TensorDesc::make_dense(DType::FP32, {G, M_pad}),
        TensorDesc::make_packed_lloyd3nz({N, K}),
        TensorDesc::make_dense(DType::FP8_E4M3, {N, G}),
        TensorDesc::make_dense(DType::FP32, {4}),
    };
    std::vector<TensorDesc> ln_out = {TensorDesc::make_dense(DType::BF16, {M, N})};
    KernelMatchQuery ln_q;
    ln_q.op_id = ln_schema->id; ln_q.arch = "gfx1201"; ln_q.device = DeviceType::Hip;
    ln_q.preferred_backend = Backend::Auto;
    ln_q.inputs = &ln_in; ln_q.outputs = &ln_out; ln_q.attrs = &ln_attrs;
    const KernelEntry* ln_ke = kernels.select(ln_q, ln_schema->qualified_name());
    CHECK(ln_ke != nullptr);
    const std::string expected_ln = std::string("flydsl_lloyd3nz_wmma_i8_g") +
        std::to_string(group_size) + ((N >= 512) ? "_bn128" : "") + "_bf16";
    if (ln_ke) CHECK(ln_ke->variant_id == expected_ln);
    if (ln_ke) {
        void* ln_bufs[6] = {d_xq, d_xs, d_w, d_ws, d_cb, d_y};
        LaunchContext ctx; ctx.stream = stream; ctx.inputs = ln_in.data();
        ctx.num_inputs = 5u; ctx.outputs = ln_out.data(); ctx.num_outputs = 1u;
        ctx.attrs = &ln_attrs;
        CHECK(ln_ke->launch(ln_bufs, ctx).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    const std::vector<uint16_t> got_y_b = download(d_y, static_cast<size_t>(M * N));
    std::vector<float> got_y_f(got_y_b.size());
    for (size_t i = 0; i < got_y_b.size(); ++i) got_y_f[i] = bf16_to_f32(got_y_b[i]);
    const double out_err = rel_l2(y_ref, got_y_f);
    std::printf("[%s] %s g=%u rot=%u smooth=%d M=%lld N=%lld K=%lld xq_rel=%.5f out_rel=%.5f\n",
                (xq_err < 5e-3 && out_err < 5e-3) ? "PASS" : "FAIL",
                ln_ke ? ln_ke->variant_id.c_str() : "null", group_size, rot_block,
                use_smooth ? 1 : 0, static_cast<long long>(M), static_cast<long long>(N),
                static_cast<long long>(K), xq_err, out_err);
    CHECK(xq_err < 5e-3);
    CHECK(out_err < 5e-3);

    (void)hipFree(d_x);
    if (d_smooth) (void)hipFree(d_smooth);
    (void)hipFree(d_xq); (void)hipFree(d_xs);
    (void)hipFree(d_w); (void)hipFree(d_ws); (void)hipFree(d_cb);
    (void)hipFree(d_y);
}

void run_rmsnorm_prep_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
                           int64_t M, int64_t K, uint32_t rot_block, bool use_smooth) {
    std::mt19937 rng(static_cast<uint32_t>(2000 + M * 11 + K + rot_block + (use_smooth ? 1 : 0)));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_f32(static_cast<size_t>(M * K));
    std::vector<uint16_t> x_bf16(static_cast<size_t>(M * K));
    std::vector<float> wn_f32(static_cast<size_t>(K));
    std::vector<uint16_t> wn_bf16(static_cast<size_t>(K));
    for (size_t i = 0; i < x_f32.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(dist(rng));
        x_bf16[i] = b; x_f32[i] = bf16_to_f32(b);
    }
    for (size_t i = 0; i < wn_f32.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(0.5f + 0.5f * dist(rng));
        wn_bf16[i] = b; wn_f32[i] = bf16_to_f32(b);
    }
    std::vector<uint16_t> smooth_f16;
    const uint16_t* sm_ptr = nullptr;
    if (use_smooth) {
        CHECK(lloyd3nz_fit_smooth_diag(x_f32.data(), M, K, 0.2f, smooth_f16).is_ok());
        sm_ptr = smooth_f16.data();
    }
    const double eps = 1e-6;
    std::vector<float> normed(static_cast<size_t>(M * K));
    for (int64_t m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int64_t j = 0; j < K; ++j) {
            const double v = x_f32[static_cast<size_t>(m * K + j)];
            sq += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(K) + eps));
        for (int64_t j = 0; j < K; ++j) {
            normed[static_cast<size_t>(m * K + j)] = x_f32[static_cast<size_t>(m * K + j)] * inv * wn_f32[static_cast<size_t>(j)];
        }
    }
    std::vector<float> ref;
    CHECK(lloyd3nz_apply_act_prep(normed.data(), M, K, sm_ptr, rot_block, 1337u, ref).is_ok());

    uint16_t* d_x = upload(x_bf16);
    uint16_t* d_wn = upload(wn_bf16);
    uint16_t* d_sm = use_smooth ? upload(smooth_f16) : nullptr;
    uint16_t* d_out = nullptr;
    CHECK(hipMalloc(&d_out, static_cast<size_t>(M * K) * 2u) == hipSuccess);

    const OpSchema* sc = opset.resolve("core", "lloyd3nz_rmsnorm_act_prep", 2);
    CHECK(sc != nullptr);
    AttrMap attrs;
    attrs.set("eps", eps);
    attrs.set("rot_block", static_cast<int64_t>(rot_block));
    attrs.set("rot_seed", int64_t{1337});
    std::vector<TensorDesc> ins = {TensorDesc::make_dense(DType::BF16, {M, K}), TensorDesc::make_dense(DType::BF16, {K})};
    if (use_smooth) ins.push_back(TensorDesc::make_dense(DType::FP16, {K}));
    std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, K})};
    KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip;
    q.inputs = &ins; q.outputs = &outs; q.attrs = &attrs;
    const KernelEntry* ke = kernels.select(q, sc->qualified_name());
    CHECK(ke != nullptr);
    if (ke) {
        std::vector<void*> bufs = {d_x, d_wn};
        if (use_smooth) bufs.push_back(d_sm);
        bufs.push_back(d_out);
        LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = static_cast<uint32_t>(ins.size());
        ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &attrs;
        CHECK(ke->launch(bufs.data(), ctx).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    const std::vector<uint16_t> got_b = download(d_out, static_cast<size_t>(M * K));
    std::vector<float> got_f(got_b.size());
    for (size_t i = 0; i < got_b.size(); ++i) got_f[i] = bf16_to_f32(got_b[i]);
    const double err = rel_l2(ref, got_f);
    std::printf("[%s] rmsnorm_act_prep rot=%u smooth=%d M=%lld K=%lld rel=%.5f\n",
                err < 5e-3 ? "PASS" : "FAIL", rot_block, use_smooth ? 1 : 0,
                static_cast<long long>(M), static_cast<long long>(K), err);
    CHECK(err < 5e-3);
    (void)hipFree(d_x); (void)hipFree(d_wn); if (d_sm) (void)hipFree(d_sm); (void)hipFree(d_out);
}

void run_qkv_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
                  int64_t M, int64_t NQ, int64_t NK, int64_t NV, int64_t K, uint32_t group_size,
                  bool split_prep = false) {
    std::mt19937 rng(static_cast<uint32_t>(3000 + group_size + M * 5 + K));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_f(static_cast<size_t>(M * K));
    std::vector<uint16_t> x_b(static_cast<size_t>(M * K));
    for (size_t i = 0; i < x_f.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(dist(rng)); x_b[i] = b; x_f[i] = bf16_to_f32(b);
    }
    std::vector<float> x_kf = x_f, x_vf = x_f;
    std::vector<uint16_t> x_kb = x_b, x_vb = x_b;
    if (split_prep) {
        for (size_t i = 0; i < x_f.size(); ++i) {
            x_kb[i] = f32_to_bf16_rn(-x_f[i]);
            x_kf[i] = bf16_to_f32(x_kb[i]);
            x_vb[i] = f32_to_bf16_rn(0.5f * x_f[i]);
            x_vf[i] = bf16_to_f32(x_vb[i]);
        }
    }
    struct WB {
        std::vector<uint32_t> w; std::vector<uint8_t> ws; std::vector<float> cb; std::vector<float> ref;
        uint32_t* dw = nullptr; uint8_t* dws = nullptr; float* dcb = nullptr; uint16_t* dy = nullptr;
    };
    auto make_wb = [&](int64_t N, const std::vector<float>& xref) -> WB {
        WB b;
        std::vector<float> wf(static_cast<size_t>(N * K));
        for (float& v : wf) v = dist(rng);
        Lloyd3nzQuantOptions opt; opt.group_size = group_size; opt.rot_block = 0u;
        std::array<float, 4> cba{};
        CHECK(lloyd3nz_quantize_chunk(wf.data(), DType::FP32, N, K, opt, nullptr, b.w, b.ws, cba).is_ok());
        b.cb.assign(cba.begin(), cba.end());
        std::vector<float> wd;
        CHECK(lloyd3nz_dequantize_chunk(b.w.data(), b.ws.data(), cba.data(), N, K, group_size, wd).is_ok());
        b.ref = matmul_nt(xref, wd, M, N, K);
        b.dw = upload(b.w); b.dws = upload(b.ws); b.dcb = upload(b.cb);
        CHECK(hipMalloc(&b.dy, static_cast<size_t>(M * N) * 2u) == hipSuccess);
        return b;
    };
    WB q = make_wb(NQ, x_f), k = make_wb(NK, split_prep ? x_kf : x_f), v = make_wb(NV, split_prep ? x_vf : x_f);
    uint16_t* d_x = upload(x_b);
    uint16_t* d_xk = split_prep ? upload(x_kb) : nullptr;
    uint16_t* d_xv = split_prep ? upload(x_vb) : nullptr;
    const OpSchema* sc = opset.resolve("core", "lloyd3nz_qkv", 2);
    CHECK(sc != nullptr);
    AttrMap attrs; attrs.set("group_size", static_cast<int64_t>(group_size));
    std::vector<TensorDesc> ins = {
        TensorDesc::make_dense(DType::BF16, {M, K}),
        TensorDesc::make_packed_lloyd3nz({NQ, K}), TensorDesc::make_dense(DType::FP8_E4M3, {NQ, K / group_size}), TensorDesc::make_dense(DType::FP32, {4}),
        TensorDesc::make_packed_lloyd3nz({NK, K}), TensorDesc::make_dense(DType::FP8_E4M3, {NK, K / group_size}), TensorDesc::make_dense(DType::FP32, {4}),
        TensorDesc::make_packed_lloyd3nz({NV, K}), TensorDesc::make_dense(DType::FP8_E4M3, {NV, K / group_size}), TensorDesc::make_dense(DType::FP32, {4}),
    };
    if (split_prep) {
        ins.push_back(TensorDesc::make_dense(DType::BF16, {M, K}));
        ins.push_back(TensorDesc::make_dense(DType::BF16, {M, K}));
    }
    std::vector<TensorDesc> outs = {
        TensorDesc::make_dense(DType::BF16, {M, NQ}), TensorDesc::make_dense(DType::BF16, {M, NK}), TensorDesc::make_dense(DType::BF16, {M, NV}),
    };
    KernelMatchQuery mq; mq.op_id = sc->id; mq.arch = "gfx1201"; mq.device = DeviceType::Hip;
    mq.inputs = &ins; mq.outputs = &outs; mq.attrs = &attrs;
    const KernelEntry* ke = kernels.select(mq, sc->qualified_name());
    CHECK(ke != nullptr);
    if (ke) {
        std::vector<void*> bufs = {d_x, q.dw, q.dws, q.dcb, k.dw, k.dws, k.dcb, v.dw, v.dws, v.dcb};
        if (split_prep) { bufs.push_back(d_xk); bufs.push_back(d_xv); }
        bufs.push_back(q.dy); bufs.push_back(k.dy); bufs.push_back(v.dy);
        LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data();
        ctx.num_inputs = split_prep ? 12u : 10u;
        ctx.outputs = outs.data(); ctx.num_outputs = 3u; ctx.attrs = &attrs;
        CHECK(ke->launch(bufs.data(), ctx).is_ok());
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    auto chk = [&](const char* nm, const WB& wb, int64_t N) {
        const auto gb = download(wb.dy, static_cast<size_t>(M * N));
        std::vector<float> gf(gb.size());
        for (size_t i = 0; i < gb.size(); ++i) gf[i] = bf16_to_f32(gb[i]);
        const double err = rel_l2(wb.ref, gf);
        std::printf("[%s] qkv.%s g=%u M=%lld N=%lld K=%lld split=%d rel=%.5f\n",
                    err < 5e-3 ? "PASS" : "FAIL", nm, group_size,
                    static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                    split_prep ? 1 : 0, err);
        CHECK(err < 5e-3);
    };
    chk("q", q, NQ); chk("k", k, NK); chk("v", v, NV);
    (void)hipFree(d_x);
    if (d_xk) (void)hipFree(d_xk);
    if (d_xv) (void)hipFree(d_xv);
    for (WB* b : {&q, &k, &v}) { (void)hipFree(b->dw); (void)hipFree(b->dws); (void)hipFree(b->dcb); (void)hipFree(b->dy); }
}

void run_moe_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream,
                  int64_t M, int64_t E, int64_t TK, int64_t H, int64_t I,
                  uint32_t g, uint32_t rb2, int smooth2_mode) {
    std::mt19937 rng(static_cast<uint32_t>(4000 + g + rb2 + smooth2_mode * 17 + M));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_f(static_cast<size_t>(M * H));
    std::vector<uint16_t> x_b(static_cast<size_t>(M * H));
    for (size_t i = 0; i < x_f.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(dist(rng)); x_b[i] = b; x_f[i] = bf16_to_f32(b);
    }
    std::vector<int32_t> ids(static_cast<size_t>(M * TK));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t s = 0; s < TK; ++s) ids[static_cast<size_t>(m * TK + s)] = static_cast<int32_t>((m * 3 + s * 2) % E);
    }
    struct Stacked {
        std::vector<uint32_t> w; std::vector<uint8_t> ws; std::vector<float> cb;
        std::vector<std::vector<float>> wd;
    };
    auto pack_e = [&](int64_t N, int64_t K, uint32_t rb, const std::vector<uint16_t>* sm_all) -> Stacked {
        Stacked st;
        st.wd.resize(static_cast<size_t>(E));
        Lloyd3nzQuantOptions opt; opt.group_size = g; opt.rot_block = rb; opt.rot_seed = 1337u;
        for (int64_t e = 0; e < E; ++e) {
            std::vector<float> wf(static_cast<size_t>(N * K));
            for (float& v : wf) v = dist(rng);
            std::vector<uint32_t> ew; std::vector<uint8_t> ews; std::array<float, 4> ecb{};
            const uint16_t* sp = nullptr;
            if (sm_all && !sm_all->empty()) {
                sp = sm_all->data() + ((sm_all->size() == static_cast<size_t>(E * K)) ? static_cast<size_t>(e * K) : 0u);
            }
            CHECK(lloyd3nz_quantize_chunk(wf.data(), DType::FP32, N, K, opt, sp, ew, ews, ecb).is_ok());
            st.w.insert(st.w.end(), ew.begin(), ew.end());
            st.ws.insert(st.ws.end(), ews.begin(), ews.end());
            st.cb.insert(st.cb.end(), ecb.begin(), ecb.end());
            CHECK(lloyd3nz_dequantize_chunk(ew.data(), ews.data(), ecb.data(), N, K, g, st.wd[static_cast<size_t>(e)]).is_ok());
        }
        return st;
    };
    std::vector<uint16_t> sm2;
    if (smooth2_mode == 1) {
        sm2.resize(static_cast<size_t>(I));
        for (auto& v : sm2) v = float_to_f16_bits(0.5f + std::fabs(dist(rng)) * 0.5f);
    } else if (smooth2_mode == 2) {
        sm2.resize(static_cast<size_t>(E * I));
        for (auto& v : sm2) v = float_to_f16_bits(0.5f + std::fabs(dist(rng)) * 0.5f);
    }
    Stacked w1 = pack_e(I, H, 0u, nullptr);
    Stacked w3 = pack_e(I, H, 0u, nullptr);
    Stacked w2 = pack_e(H, I, rb2, smooth2_mode > 0 ? &sm2 : nullptr);

    // CPU ref
    std::vector<float> mid_ref(static_cast<size_t>(M * TK * I));
    std::vector<float> mid_prep_ref(static_cast<size_t>(M * TK * I));
    std::vector<float> part_ref(static_cast<size_t>(M * TK * H));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t s = 0; s < TK; ++s) {
            const int64_t slot = m * TK + s;
            const int64_t e = ids[static_cast<size_t>(slot)];
            std::vector<float> xm(x_f.begin() + m * H, x_f.begin() + (m + 1) * H);
            const auto gv = matmul_nt(xm, w1.wd[static_cast<size_t>(e)], 1, I, H);
            const auto uv = matmul_nt(xm, w3.wd[static_cast<size_t>(e)], 1, I, H);
            std::vector<float> mv(static_cast<size_t>(I));
            for (int64_t i = 0; i < I; ++i) {
                const float gv_b = bf16_to_f32(f32_to_bf16_rn(gv[static_cast<size_t>(i)] / (1.0f + std::exp(-gv[static_cast<size_t>(i)])) * uv[static_cast<size_t>(i)]));
                mv[static_cast<size_t>(i)] = gv_b;
                mid_ref[static_cast<size_t>(slot * I + i)] = gv_b;
            }
            const uint16_t* sp = (smooth2_mode == 1) ? sm2.data() : ((smooth2_mode == 2) ? (sm2.data() + e * I) : nullptr);
            std::vector<float> mp;
            CHECK(lloyd3nz_apply_act_prep(mv.data(), 1, I, sp, rb2, 1337u, mp).is_ok());
            for (int64_t i = 0; i < I; ++i) {
                mp[static_cast<size_t>(i)] = bf16_to_f32(f32_to_bf16_rn(mp[static_cast<size_t>(i)]));
                mid_prep_ref[static_cast<size_t>(slot * I + i)] = mp[static_cast<size_t>(i)];
            }
            const auto pv = matmul_nt(mp, w2.wd[static_cast<size_t>(e)], 1, H, I);
            std::copy(pv.begin(), pv.end(), part_ref.begin() + slot * H);
        }
    }

    uint16_t* d_x = upload(x_b);
    int32_t* d_ids = upload(ids);
    uint32_t *d_w1 = upload(w1.w), *d_w3 = upload(w3.w), *d_w2 = upload(w2.w);
    uint8_t *d_ws1 = upload(w1.ws), *d_ws3 = upload(w3.ws), *d_ws2 = upload(w2.ws);
    float *d_cb1 = upload(w1.cb), *d_cb3 = upload(w3.cb), *d_cb2 = upload(w2.cb);
    uint16_t* d_sm2 = (smooth2_mode > 0) ? upload(sm2) : nullptr;
    uint16_t *d_mid = nullptr, *d_mp = nullptr, *d_part = nullptr;
    CHECK(hipMalloc(&d_mid, static_cast<size_t>(M * TK * I) * 2u) == hipSuccess);
    CHECK(hipMalloc(&d_mp, static_cast<size_t>(M * TK * I) * 2u) == hipSuccess);
    CHECK(hipMalloc(&d_part, static_cast<size_t>(M * TK * H) * 2u) == hipSuccess);

    // 1. w13_silu
    {
        const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w13_silu", 2);
        CHECK(sc != nullptr);
        AttrMap a; a.set("group_size", static_cast<int64_t>(g)); a.set("per_slot", false);
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {M, H}), TensorDesc::make_dense(DType::INT32, {M, TK}),
            TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
            TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
        };
        std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
        KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
        const KernelEntry* ke = kernels.select(q, sc->qualified_name());
        CHECK(ke != nullptr);
        if (ke) {
            void* bufs[9] = {d_x, d_ids, d_w1, d_ws1, d_cb1, d_w3, d_ws3, d_cb3, d_mid};
            LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = 8u; ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
            CHECK(ke->launch(bufs, ctx).is_ok());
        }
    }
    // 2. moe_act_prep
    {
        const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_act_prep", 2);
        CHECK(sc != nullptr);
        AttrMap a; a.set("rot_block", static_cast<int64_t>(rb2)); a.set("rot_seed", int64_t{1337});
        std::vector<TensorDesc> ins = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
        std::vector<void*> bufs = {d_mid};
        if (smooth2_mode == 1) { ins.push_back(TensorDesc::make_dense(DType::FP16, {I})); bufs.push_back(d_sm2); }
        else if (smooth2_mode == 2) { ins.push_back(TensorDesc::make_dense(DType::FP16, {E, I})); ins.push_back(TensorDesc::make_dense(DType::INT32, {M, TK})); bufs.push_back(d_sm2); bufs.push_back(d_ids); }
        bufs.push_back(d_mp);
        std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
        KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
        const KernelEntry* ke = kernels.select(q, sc->qualified_name());
        CHECK(ke != nullptr);
        if (ke) {
            LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = static_cast<uint32_t>(ins.size()); ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
            CHECK(ke->launch(bufs.data(), ctx).is_ok());
        }
    }
    // 3. w2
    {
        const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w2", 2);
        CHECK(sc != nullptr);
        AttrMap a; a.set("group_size", static_cast<int64_t>(g));
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {M, TK, I}), TensorDesc::make_dense(DType::INT32, {M, TK}),
            TensorDesc::make_packed_lloyd3nz({E, H, I}), TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
        };
        std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, H})};
        KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
        const KernelEntry* ke = kernels.select(q, sc->qualified_name());
        CHECK(ke != nullptr);
        if (ke) {
            void* bufs[6] = {d_mp, d_ids, d_w2, d_ws2, d_cb2, d_part};
            LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = 5u; ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
            CHECK(ke->launch(bufs, ctx).is_ok());
        }
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    const auto gm = download(d_mid, static_cast<size_t>(M * TK * I));
    const auto gmp = download(d_mp, static_cast<size_t>(M * TK * I));
    const auto gp = download(d_part, static_cast<size_t>(M * TK * H));
    std::vector<float> fm(gm.size()), fmp(gmp.size()), fp(gp.size());
    for (size_t i = 0; i < fm.size(); ++i) fm[i] = bf16_to_f32(gm[i]);
    for (size_t i = 0; i < fmp.size(); ++i) fmp[i] = bf16_to_f32(gmp[i]);
    for (size_t i = 0; i < fp.size(); ++i) fp[i] = bf16_to_f32(gp[i]);
    const double e_mid = rel_l2(mid_ref, fm);
    const double e_mp = rel_l2(mid_prep_ref, fmp);
    const double e_part = rel_l2(part_ref, fp);
    std::printf("[%s] moe g=%u rot2=%u sm2=%d M=%lld E=%lld TK=%lld mid=%.5f mp=%.5f part=%.5f\n",
                (e_mid < 1e-2 && e_mp < 1e-2 && e_part < 1e-2) ? "PASS" : "FAIL",
                g, rb2, smooth2_mode, static_cast<long long>(M), static_cast<long long>(E), static_cast<long long>(TK),
                e_mid, e_mp, e_part);
    CHECK(e_mid < 1e-2 && e_mp < 1e-2 && e_part < 1e-2);

    // 2b. Fused w13_silu_prep (validates epilogue matches unfused mid_prep_ref & part_ref)
    if (rb2 == 0 || (I % 128) == 0) {
        uint16_t *d_mp_fused = nullptr, *d_part_fused = nullptr;
        CHECK(hipMalloc(&d_mp_fused, static_cast<size_t>(M * TK * I) * 2u) == hipSuccess);
        CHECK(hipMalloc(&d_part_fused, static_cast<size_t>(M * TK * H) * 2u) == hipSuccess);
        {
            const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w13_silu_prep", 2);
            CHECK(sc != nullptr);
            AttrMap a;
            a.set("group_size", static_cast<int64_t>(g));
            a.set("per_slot", false);
            a.set("rot_block", static_cast<int64_t>(rb2));
            a.set("rot_seed", int64_t{1337});
            std::vector<TensorDesc> ins = {
                TensorDesc::make_dense(DType::BF16, {M, H}), TensorDesc::make_dense(DType::INT32, {M, TK}),
                TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
                TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
            };
            std::vector<void*> bufs = {d_x, d_ids, d_w1, d_ws1, d_cb1, d_w3, d_ws3, d_cb3};
            if (smooth2_mode == 1) { ins.push_back(TensorDesc::make_dense(DType::FP16, {I})); bufs.push_back(d_sm2); }
            else if (smooth2_mode == 2) { ins.push_back(TensorDesc::make_dense(DType::FP16, {E, I})); bufs.push_back(d_sm2); }
            bufs.push_back(d_mp_fused);
            std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
            KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
            const KernelEntry* ke = kernels.select(q, sc->qualified_name());
            CHECK(ke != nullptr);
            if (ke) {
                LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = static_cast<uint32_t>(ins.size()); ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
                CHECK(ke->launch(bufs.data(), ctx).is_ok());
            }
        }
        {
            const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w2", 2);
            CHECK(sc != nullptr);
            AttrMap a; a.set("group_size", static_cast<int64_t>(g));
            std::vector<TensorDesc> ins = {
                TensorDesc::make_dense(DType::BF16, {M, TK, I}), TensorDesc::make_dense(DType::INT32, {M, TK}),
                TensorDesc::make_packed_lloyd3nz({E, H, I}), TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
            };
            std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, H})};
            KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
            const KernelEntry* ke = kernels.select(q, sc->qualified_name());
            CHECK(ke != nullptr);
            if (ke) {
                void* bufs[6] = {d_mp_fused, d_ids, d_w2, d_ws2, d_cb2, d_part_fused};
                LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = 5u; ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
                CHECK(ke->launch(bufs, ctx).is_ok());
            }
        }
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        const auto gmpf = download(d_mp_fused, static_cast<size_t>(M * TK * I));
        const auto gpf = download(d_part_fused, static_cast<size_t>(M * TK * H));
        std::vector<float> fmpf(gmpf.size()), fpf(gpf.size());
        for (size_t i = 0; i < fmpf.size(); ++i) fmpf[i] = bf16_to_f32(gmpf[i]);
        for (size_t i = 0; i < fpf.size(); ++i) fpf[i] = bf16_to_f32(gpf[i]);
        const double ef_mp = rel_l2(mid_prep_ref, fmpf);
        const double ef_part = rel_l2(part_ref, fpf);
        std::printf("[%s] moe_fused g=%u rot2=%u sm2=%d M=%lld E=%lld TK=%lld mp=%.5f part=%.5f\n",
                    (ef_mp < 1e-2 && ef_part < 1e-2) ? "PASS" : "FAIL",
                    g, rb2, smooth2_mode, static_cast<long long>(M), static_cast<long long>(E), static_cast<long long>(TK),
                    ef_mp, ef_part);
        CHECK(ef_mp < 1e-2 && ef_part < 1e-2);
        (void)hipFree(d_mp_fused); (void)hipFree(d_part_fused);
    }

    // 2c. Grouped WMMA w13_silu_prep + w2 (sorted_slot / expert_offsets path).
    if ((I % 128) == 0 && (H % 128) == 0) {
        std::vector<int32_t> offs(static_cast<size_t>(E + 1), 0);
        for (int64_t slot = 0; slot < M * TK; ++slot) {
            const int32_t e = ids[static_cast<size_t>(slot)];
            if (e >= 0 && e < E) offs[static_cast<size_t>(e + 1)]++;
        }
        for (int64_t e = 0; e < E; ++e) offs[static_cast<size_t>(e + 1)] += offs[static_cast<size_t>(e)];
        std::vector<int32_t> cur = offs;
        std::vector<int32_t> sorted(static_cast<size_t>(M * TK), 0);
        for (int64_t slot = 0; slot < M * TK; ++slot) {
            const int32_t e = ids[static_cast<size_t>(slot)];
            if (e >= 0 && e < E) sorted[static_cast<size_t>(cur[static_cast<size_t>(e)]++)] = static_cast<int32_t>(slot);
        }
        int32_t* d_sorted = upload(sorted);
        int32_t* d_offs = upload(offs);
        uint16_t *d_mp_g = nullptr, *d_part_g = nullptr;
        CHECK(hipMalloc(&d_mp_g, static_cast<size_t>(M * TK * I) * 2u) == hipSuccess);
        CHECK(hipMalloc(&d_part_g, static_cast<size_t>(M * TK * H) * 2u) == hipSuccess);
        {
            const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w13_silu_prep_grouped", 2);
            CHECK(sc != nullptr);
            AttrMap a;
            a.set("group_size", static_cast<int64_t>(g));
            a.set("per_slot", false);
            a.set("rot_block", static_cast<int64_t>(rb2));
            a.set("rot_seed", int64_t{1337});
            std::vector<TensorDesc> ins = {
                TensorDesc::make_dense(DType::BF16, {M, H}), TensorDesc::make_dense(DType::INT32, {M, TK}),
                TensorDesc::make_dense(DType::INT32, {M * TK}), TensorDesc::make_dense(DType::INT32, {E + 1}),
                TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
                TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
            };
            std::vector<void*> bufs = {d_x, d_ids, d_sorted, d_offs, d_w1, d_ws1, d_cb1, d_w3, d_ws3, d_cb3};
            if (smooth2_mode == 1) { ins.push_back(TensorDesc::make_dense(DType::FP16, {I})); bufs.push_back(d_sm2); }
            else if (smooth2_mode == 2) { ins.push_back(TensorDesc::make_dense(DType::FP16, {E, I})); bufs.push_back(d_sm2); }
            bufs.push_back(d_mp_g);
            std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
            KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
            const KernelEntry* ke = kernels.select(q, sc->qualified_name());
            CHECK(ke != nullptr);
            if (ke) {
                LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = static_cast<uint32_t>(ins.size()); ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
                CHECK(ke->launch(bufs.data(), ctx).is_ok());
            }
        }
        {
            const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w2_grouped", 2);
            CHECK(sc != nullptr);
            AttrMap a; a.set("group_size", static_cast<int64_t>(g));
            std::vector<TensorDesc> ins = {
                TensorDesc::make_dense(DType::BF16, {M, TK, I}), TensorDesc::make_dense(DType::INT32, {M, TK}),
                TensorDesc::make_dense(DType::INT32, {M * TK}), TensorDesc::make_dense(DType::INT32, {E + 1}),
                TensorDesc::make_packed_lloyd3nz({E, H, I}), TensorDesc::make_dense(DType::FP8_E4M3, {E, H, I / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
            };
            std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, H})};
            KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
            const KernelEntry* ke = kernels.select(q, sc->qualified_name());
            CHECK(ke != nullptr);
            if (ke) {
                void* bufs[8] = {d_mp_g, d_ids, d_sorted, d_offs, d_w2, d_ws2, d_cb2, d_part_g};
                LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = 7u; ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
                CHECK(ke->launch(bufs, ctx).is_ok());
            }
        }
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        const auto gmpg = download(d_mp_g, static_cast<size_t>(M * TK * I));
        const auto gpg = download(d_part_g, static_cast<size_t>(M * TK * H));
        std::vector<float> fmpg(gmpg.size()), fpg(gpg.size());
        for (size_t i = 0; i < fmpg.size(); ++i) fmpg[i] = bf16_to_f32(gmpg[i]);
        for (size_t i = 0; i < fpg.size(); ++i) fpg[i] = bf16_to_f32(gpg[i]);
        const double eg_mp = rel_l2(mid_prep_ref, fmpg);
        const double eg_part = rel_l2(part_ref, fpg);
        std::printf("[%s] moe_grouped g=%u rot2=%u sm2=%d M=%lld E=%lld TK=%lld mp=%.5f part=%.5f\n",
                    (eg_mp < 1e-2 && eg_part < 1e-2) ? "PASS" : "FAIL",
                    g, rb2, smooth2_mode, static_cast<long long>(M), static_cast<long long>(E), static_cast<long long>(TK),
                    eg_mp, eg_part);
        CHECK(eg_mp < 1e-2 && eg_part < 1e-2);

        // Grouped w2 with shared input (per_slot=false): X[M,H] -> [M,TK,I].
        std::vector<float> g_ref(static_cast<size_t>(M * TK * I));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t s = 0; s < TK; ++s) {
                const int64_t slot = m * TK + s;
                const int64_t e = ids[static_cast<size_t>(slot)];
                std::vector<float> xm(x_f.begin() + m * H, x_f.begin() + (m + 1) * H);
                const auto gv = matmul_nt(xm, w1.wd[static_cast<size_t>(e)], 1, I, H);
                std::copy(gv.begin(), gv.end(), g_ref.begin() + slot * I);
            }
        }
        uint16_t* d_g_g = nullptr;
        CHECK(hipMalloc(&d_g_g, static_cast<size_t>(M * TK * I) * 2u) == hipSuccess);
        {
            const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w2_grouped", 2);
            CHECK(sc != nullptr);
            AttrMap a;
            a.set("group_size", static_cast<int64_t>(g));
            a.set("per_slot", false);
            std::vector<TensorDesc> ins = {
                TensorDesc::make_dense(DType::BF16, {M, H}), TensorDesc::make_dense(DType::INT32, {M, TK}),
                TensorDesc::make_dense(DType::INT32, {M * TK}), TensorDesc::make_dense(DType::INT32, {E + 1}),
                TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
            };
            std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
            KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
            const KernelEntry* ke = kernels.select(q, sc->qualified_name());
            CHECK(ke != nullptr);
            if (ke) {
                void* bufs[8] = {d_x, d_ids, d_sorted, d_offs, d_w1, d_ws1, d_cb1, d_g_g};
                LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = 7u; ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
                CHECK(ke->launch(bufs, ctx).is_ok());
            }
        }
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        const auto gg = download(d_g_g, static_cast<size_t>(M * TK * I));
        std::vector<float> fg(gg.size());
        for (size_t i = 0; i < fg.size(); ++i) fg[i] = bf16_to_f32(gg[i]);
        const double eg_shared = rel_l2(g_ref, fg);
        std::printf("[%s] moe_grouped_shared g=%u M=%lld E=%lld TK=%lld rel=%.5f\n",
                    eg_shared < 1e-2 ? "PASS" : "FAIL",
                    g, static_cast<long long>(M), static_cast<long long>(E), static_cast<long long>(TK), eg_shared);
        CHECK(eg_shared < 1e-2);
        (void)hipFree(d_g_g);
        (void)hipFree(d_sorted); (void)hipFree(d_offs);
        (void)hipFree(d_mp_g); (void)hipFree(d_part_g);
    }

    // 3b. Shared-input w2 (per_slot=false): X[M, H] @ W1[e, I, H]^T -> [M, TK, I]
    {
        std::vector<float> g_ref(static_cast<size_t>(M * TK * I));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t s = 0; s < TK; ++s) {
                const int64_t slot = m * TK + s;
                const int64_t e = ids[static_cast<size_t>(slot)];
                std::vector<float> xm(x_f.begin() + m * H, x_f.begin() + (m + 1) * H);
                const auto gv = matmul_nt(xm, w1.wd[static_cast<size_t>(e)], 1, I, H);
                std::copy(gv.begin(), gv.end(), g_ref.begin() + slot * I);
            }
        }
        uint16_t* d_g_shared = nullptr;
        CHECK(hipMalloc(&d_g_shared, static_cast<size_t>(M * TK * I) * 2u) == hipSuccess);
        const OpSchema* sc = opset.resolve("core", "lloyd3nz_moe_w2", 2);
        CHECK(sc != nullptr);
        AttrMap a;
        a.set("group_size", static_cast<int64_t>(g));
        a.set("per_slot", false);
        std::vector<TensorDesc> ins = {
            TensorDesc::make_dense(DType::BF16, {M, H}), TensorDesc::make_dense(DType::INT32, {M, TK}),
            TensorDesc::make_packed_lloyd3nz({E, I, H}), TensorDesc::make_dense(DType::FP8_E4M3, {E, I, H / g}), TensorDesc::make_dense(DType::FP32, {E, 4}),
        };
        std::vector<TensorDesc> outs = {TensorDesc::make_dense(DType::BF16, {M, TK, I})};
        KernelMatchQuery q; q.op_id = sc->id; q.arch = "gfx1201"; q.device = DeviceType::Hip; q.inputs = &ins; q.outputs = &outs; q.attrs = &a;
        const KernelEntry* ke = kernels.select(q, sc->qualified_name());
        CHECK(ke != nullptr);
        if (ke) {
            void* bufs[6] = {d_x, d_ids, d_w1, d_ws1, d_cb1, d_g_shared};
            LaunchContext ctx; ctx.stream = stream; ctx.inputs = ins.data(); ctx.num_inputs = 5u; ctx.outputs = outs.data(); ctx.num_outputs = 1u; ctx.attrs = &a;
            CHECK(ke->launch(bufs, ctx).is_ok());
        }
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        const auto gg = download(d_g_shared, static_cast<size_t>(M * TK * I));
        std::vector<float> fg(gg.size());
        for (size_t i = 0; i < fg.size(); ++i) fg[i] = bf16_to_f32(gg[i]);
        const double e_g = rel_l2(g_ref, fg);
        std::printf("[%s] moe_w2_shared g=%u M=%lld E=%lld TK=%lld rel=%.5f\n",
                    e_g < 1e-2 ? "PASS" : "FAIL",
                    g, static_cast<long long>(M), static_cast<long long>(E), static_cast<long long>(TK), e_g);
        CHECK(e_g < 1e-2);
        (void)hipFree(d_g_shared);
    }

    (void)hipFree(d_x); (void)hipFree(d_ids);
    (void)hipFree(d_w1); (void)hipFree(d_ws1); (void)hipFree(d_cb1);
    (void)hipFree(d_w3); (void)hipFree(d_ws3); (void)hipFree(d_cb3);
    (void)hipFree(d_w2); (void)hipFree(d_ws2); (void)hipFree(d_cb2);
    if (d_sm2) (void)hipFree(d_sm2);
    (void)hipFree(d_mid); (void)hipFree(d_mp); (void)hipFree(d_part);
}

} // namespace

void run_row_rescale_case(const OpsetRegistry& opset, const KernelRegistry& kernels, hipStream_t stream) {
    constexpr int M = 8, K = 512, G = 16, XS_STRIDE = 128;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> xq(M * (K / 4));
    for (auto& w : xq) w = static_cast<int32_t>(rng());
    std::vector<float> xs(G * XS_STRIDE, 0.0f);
    for (int g = 0; g < G; ++g)
        for (int m = 0; m < M; ++m) xs[g * XS_STRIDE + m] = 0.01f + 0.09f * u01(rng);

    auto* d_xq = upload(xq);
    auto* d_xs = upload(xs);
    int32_t* d_xsr = nullptr; int32_t* d_xqr = nullptr;
    CHECK(hipMalloc(&d_xsr, XS_STRIDE * sizeof(float)) == hipSuccess);
    CHECK(hipMalloc(&d_xqr, M * (K / 4) * sizeof(int32_t)) == hipSuccess);

    // lloyd3nz_xs_row_max
    {
        const OpSchema* s = opset.resolve("core", "lloyd3nz_xs_row_max", 2);
        CHECK(s != nullptr);
        std::vector<TensorDesc> in = {TensorDesc::make_dense(DType::FP32, {G, XS_STRIDE})};
        std::vector<TensorDesc> out = {TensorDesc::make_dense(DType::FP32, {1, XS_STRIDE})};
        KernelMatchQuery q; q.op_id = s->id; q.arch = "gfx1201"; q.device = DeviceType::Hip;
        q.inputs = &in; q.outputs = &out;
        const KernelEntry* ke = kernels.select(q, s->qualified_name());
        CHECK(ke != nullptr);
        if (ke) {
            void* bufs[2] = {d_xs, d_xsr};
            LaunchContext ctx; ctx.stream = stream; ctx.inputs = in.data();
            ctx.num_inputs = 1; ctx.outputs = out.data(); ctx.num_outputs = 1;
            CHECK(ke->launch(bufs, ctx).is_ok());
        }
    }
    // lloyd3nz_act_rescale_row
    {
        const OpSchema* s = opset.resolve("core", "lloyd3nz_act_rescale_row", 2);
        CHECK(s != nullptr);
        AttrMap attrs; attrs.set("group_size", static_cast<int64_t>(32));
        std::vector<TensorDesc> in = {
            TensorDesc::make_dense(DType::INT8, {M, K}),
            TensorDesc::make_dense(DType::FP32, {G, XS_STRIDE}),
            TensorDesc::make_dense(DType::FP32, {1, XS_STRIDE}),
        };
        std::vector<TensorDesc> out = {TensorDesc::make_dense(DType::INT8, {M, K})};
        KernelMatchQuery q; q.op_id = s->id; q.arch = "gfx1201"; q.device = DeviceType::Hip;
        q.inputs = &in; q.outputs = &out; q.attrs = &attrs;
        const KernelEntry* ke = kernels.select(q, s->qualified_name());
        CHECK(ke != nullptr);
        if (ke) {
            void* bufs[4] = {d_xq, d_xs, d_xsr, d_xqr};
            LaunchContext ctx; ctx.stream = stream; ctx.inputs = in.data();
            ctx.num_inputs = 3; ctx.outputs = out.data(); ctx.num_outputs = 1; ctx.attrs = &attrs;
            CHECK(ke->launch(bufs, ctx).is_ok());
        }
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    auto xsr = download(reinterpret_cast<float*>(d_xsr), XS_STRIDE);
    auto xqr = download(d_xqr, M * (K / 4));
    int xsr_err = 0, xqr_err = 0;
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int g = 0; g < G; ++g) amax = std::max(amax, xs[g * XS_STRIDE + m]);
        xsr_err += std::abs(xsr[m] - amax) > 1e-6f;
        for (int wi = 0; wi < K / 4; ++wi) {
            const int k_byte = wi * 4;
            const int g = k_byte / 32;
            const float ratio = xs[g * XS_STRIDE + m] / amax;
            const uint32_t w = static_cast<uint32_t>(xq[m * (K / 4) + wi]);
            int32_t ref = 0;
            for (int b = 0; b < 4; ++b) {
                const int s8 = static_cast<int8_t>((w >> (b * 8)) & 0xFF);
                const int q = static_cast<int>(std::nearbyint(std::max(-127.0f, std::min(127.0f, s8 * ratio))));
                ref |= (q & 0xFF) << (b * 8);
            }
            xqr_err += (xqr[m * (K / 4) + wi] != ref);
        }
    }
    std::printf("[PASS] %s row_max_err=%d rescale_err=%d\n",
                (xsr_err == 0 && xqr_err == 0) ? "PASS" : "FAIL", xsr_err, xqr_err);
    CHECK(xsr_err == 0 && xqr_err == 0);
    CHECK(hipFree(d_xq) == hipSuccess);
    CHECK(hipFree(d_xs) == hipSuccess);
    CHECK(hipFree(d_xsr) == hipSuccess);
    CHECK(hipFree(d_xqr) == hipSuccess);
}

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

    run_row_rescale_case(opset, kernels, stream);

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
    run_case(opset, kernels, stream, 128, 256, 2048, 32, 128, false, "flydsl_lloyd3nz_wmma_db_g32_bm128_bf16");
    run_case(opset, kernels, stream, 130, 70, 512, 32, 128, true, "flydsl_lloyd3nz_wmma_db_g32_bm128_bf16");
    run_case(opset, kernels, stream, 130, 640, 1024, 32, 128, false, "flydsl_lloyd3nz_wmma_db_g32_bm128_bn128_r4x2_bf16");
    run_case(opset, kernels, stream, 256, 100, 1024, 64, 128, true, "flydsl_lloyd3nz_wmma_db_g64_bm128_bf16");
    run_case(opset, kernels, stream, 33, 70, 192, 64, 0, true, "flydsl_lloyd3nz_wmma_g64_bf16");
    run_case(opset, kernels, stream, 64, 128, 512, 64, 128, true, "flydsl_lloyd3nz_wmma_g64_bf16");
    run_case(opset, kernels, stream, 16, 100, 256, 64, 128, false, "flydsl_lloyd3nz_wmma_g64_bf16");

    // INT8 WMMA path (act_quant + linear_lloyd3nz_i8): exact tiles & tails, g32/g64, rot 0/128.
    run_i8_case(opset, kernels, stream, 128, 64, 256, 32, 128, true);
    run_i8_case(opset, kernels, stream, 130, 70, 512, 32, 128, false);
    run_i8_case(opset, kernels, stream, 128, 128, 256, 64, 128, true);
    run_i8_case(opset, kernels, stream, 129, 70, 256, 32, 0, false);
    run_i8_case(opset, kernels, stream, 256, 128, 1024, 32, 128, false);
    run_i8_case(opset, kernels, stream, 130, 640, 512, 32, 128, true);

    // Fused RMSNorm + act_prep (rot=0/128, smooth=0/1, non-128 K for rot=0).
    run_rmsnorm_prep_case(opset, kernels, stream, 1, 256, 0, false);
    run_rmsnorm_prep_case(opset, kernels, stream, 5, 192, 0, true);
    run_rmsnorm_prep_case(opset, kernels, stream, 1, 512, 128, false);
    run_rmsnorm_prep_case(opset, kernels, stream, 7, 512, 128, true);

    // Fused QKV (g32/g64, M=1 and M=3 gemv; M>=16 wmma with tails).
    run_qkv_case(opset, kernels, stream, 1, 128, 64, 64, 256, 32);
    run_qkv_case(opset, kernels, stream, 3, 100, 50, 50, 192, 64);
    run_qkv_case(opset, kernels, stream, 17, 128, 64, 64, 256, 32);
    run_qkv_case(opset, kernels, stream, 33, 100, 50, 50, 192, 64);
    run_qkv_case(opset, kernels, stream, 1, 128, 64, 64, 256, 32, true);
    run_qkv_case(opset, kernels, stream, 17, 128, 64, 64, 256, 32, true);

    // Stacked 3D MoE (w13_silu -> moe_act_prep -> w2 across g32/g64, rot2=0/128, smooth2_mode=0/1/2).
    run_moe_case(opset, kernels, stream, 1, 4, 2, 128, 256, 32, 0, 0);
    run_moe_case(opset, kernels, stream, 1, 4, 2, 128, 256, 32, 128, 1);
    run_moe_case(opset, kernels, stream, 3, 6, 2, 128, 256, 32, 128, 2);
    run_moe_case(opset, kernels, stream, 2, 4, 2, 128, 192, 64, 0, 2);
    run_moe_case(opset, kernels, stream, 2, 4, 2, 128, 256, 64, 128, 2);

    (void)hipStreamDestroy(stream);
    TEST_MAIN_END();
}
