#include "loom/loom_container.hpp"
#include "loom/loom_quant.hpp"
#include "loom/opset.hpp"
#include "loom/types.hpp"
#include "test_framework.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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

void test_types_and_opset() {
    DType dt = DType::Invalid;
    CHECK(dtype_from_name("lloyd3nz", dt) && dt == DType::LLOYD3NZ);
    CHECK(dtype_from_name("int3", dt) && dt == DType::LLOYD3NZ);
    CHECK(dtype_from_name("int3_g32", dt) && dt == DType::LLOYD3NZ);
    CHECK(dtype_from_name("int3_g64", dt) && dt == DType::LLOYD3NZ);
    CHECK(dtype_name(DType::LLOYD3NZ) == "int3");
    CHECK(dtype_size_bytes(DType::LLOYD3NZ) == 0u);
    CHECK(dtype_bit(DType::LLOYD3NZ) != 0u);
    CHECK(dtype_bit(DType::LLOYD3NZ) != dtype_bit(DType::NVFP4));

    const TensorDesc wd = TensorDesc::make_packed_lloyd3nz({128, 256});
    CHECK(wd.is_valid());
    size_t bytes = 0;
    CHECK(wd.byte_size(bytes).is_ok());
    CHECK(bytes == (128u * 256u * 3u) / 8u);

    const TensorDesc bad_k = TensorDesc::make_packed_lloyd3nz({64, 48});
    CHECK(!bad_k.is_valid());

    OpsetRegistry opset;
    CHECK(register_core_opset_v1(opset).is_ok());
    CHECK(register_core_opset_v2(opset).is_ok());
    CHECK(opset.resolve("core", "lloyd3nz_act_prep", 2) != nullptr);
    CHECK(opset.resolve("core", "linear_lloyd3nz", 2) != nullptr);
}

void test_e4m3fn() {
    CHECK(e4m3fn_byte_to_float(0x00u) == 0.0f);
    CHECK(float_to_e4m3fn_pos_byte(0.0f) == 0x00u);
    CHECK(float_to_e4m3fn_pos_byte(-5.0f) == 0x00u);
    CHECK(float_to_e4m3fn_pos_byte(1000.0f) == 0x7Eu);
    CHECK_NEAR(e4m3fn_byte_to_float(0x7Eu), 448.0f, 1e-6);
    CHECK_NEAR(e4m3fn_byte_to_float(0x01u), std::ldexp(1.0f, -9), 1e-9);
    for (uint32_t b = 0; b <= 0x7Eu; ++b) {
        const float v = e4m3fn_byte_to_float(static_cast<uint8_t>(b));
        CHECK(float_to_e4m3fn_pos_byte(v) == static_cast<uint8_t>(b));
    }
    CHECK(std::isnan(e4m3fn_byte_to_float(0x7Fu)));
}

void test_bitplane_roundtrip_and_modes() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> ch_dist(0.2f, 5.0f);

    const int64_t M = 16;
    const int64_t N = 96;
    const int64_t K = 256;

    // Synthesize outlier channels so smooth_wht has a real signal to flatten.
    std::vector<float> ch_scale(static_cast<size_t>(K), 1.0f);
    for (int64_t j = 0; j < K; ++j) ch_scale[static_cast<size_t>(j)] = (j % 32 == 0) ? 8.0f : ch_dist(rng);

    std::vector<float> w_f32(static_cast<size_t>(N * K));
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N * K));
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t j = 0; j < K; ++j) {
            const float v = dist(rng) * (0.05f / ch_scale[static_cast<size_t>(j)]);
            const uint16_t b = f32_to_bf16_rn(v);
            w_bf16[static_cast<size_t>(r * K + j)] = b;
            w_f32[static_cast<size_t>(r * K + j)] = bf16_to_f32(b);
        }
    }
    std::vector<float> x_f32(static_cast<size_t>(M * K));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t j = 0; j < K; ++j) {
            x_f32[static_cast<size_t>(m * K + j)] = dist(rng) * ch_scale[static_cast<size_t>(j)];
        }
    }
    const std::vector<float> y_ref = matmul_nt(x_f32, w_f32, M, N, K);

    std::vector<uint16_t> smooth_f16;
    CHECK(lloyd3nz_fit_smooth_diag(x_f32.data(), M, K, 0.2f, smooth_f16).is_ok());
    CHECK(smooth_f16.size() == static_cast<size_t>(K));

    // Also verify all-zero row produces zero scale and exact zero dequant.
    std::vector<float> w_zero(static_cast<size_t>(2 * 128), 0.0f);
    std::vector<uint32_t> z_words;
    std::vector<uint8_t> z_scales;
    std::array<float, 4> z_cb{};
    Lloyd3nzQuantOptions zopt;
    CHECK(lloyd3nz_quantize_chunk(w_zero.data(), DType::FP32, 2, 128, zopt, nullptr, z_words, z_scales, z_cb).is_ok());
    for (uint8_t sb : z_scales) CHECK(sb == 0u);
    std::vector<float> z_dec;
    CHECK(lloyd3nz_dequantize_chunk(z_words.data(), z_scales.data(), z_cb.data(), 2, 128, 32u, z_dec).is_ok());
    for (float v : z_dec) CHECK(v == 0.0f);

    // Check isotropic Gaussian weight-space error matches 3-bit Lloyd-Max expectations.
    {
        std::vector<float> w_iso(static_cast<size_t>(N * K));
        for (float& v : w_iso) v = dist(rng);
        for (uint32_t g : {32u, 64u}) {
            for (uint32_t rb : {0u, 128u}) {
                Lloyd3nzQuantOptions opt;
                opt.group_size = g;
                opt.rot_block = rb;
                opt.rot_seed = 1337u;
                std::vector<uint32_t> words;
                std::vector<uint8_t> scales;
                std::array<float, 4> cb{};
                CHECK(lloyd3nz_quantize_chunk(w_iso.data(), DType::FP32, N, K, opt, nullptr, words, scales, cb).is_ok());
                std::vector<float> w_dec, x_prep;
                CHECK(lloyd3nz_dequantize_chunk(words.data(), scales.data(), cb.data(), N, K, g, w_dec).is_ok());
                CHECK(lloyd3nz_apply_act_prep(x_f32.data(), M, K, nullptr, rb, opt.rot_seed, x_prep).is_ok());
                const std::vector<float> y_iso = matmul_nt(x_f32, w_iso, M, N, K);
                const std::vector<float> y_got = matmul_nt(x_prep, w_dec, M, N, K);
                const double err = rel_l2(y_iso, y_got);
                std::printf("[INFO] iso g=%u rot=%u o_rel=%.5f cb=[%.4f,%.4f,%.4f,%.4f]\n",
                            g, rb, err, cb[0], cb[1], cb[2], cb[3]);
                CHECK(err < (g == 32u ? 0.21 : 0.24));
            }
        }
    }

    // Check all 4 core modes (g32/g64 x rot0/rot128) with and without smooth on synthetic outliers.
    for (uint32_t g : {32u, 64u}) {
        for (uint32_t rb : {0u, 128u}) {
            double err_no_smooth = 0.0;
            double err_smooth = 0.0;
            for (bool use_smooth : {false, true}) {
                Lloyd3nzQuantOptions opt;
                opt.group_size = g;
                opt.rot_block = rb;
                opt.rot_seed = 1337u;
                std::vector<uint32_t> words;
                std::vector<uint8_t> scales;
                std::array<float, 4> cb{};
                const uint16_t* sm = use_smooth ? smooth_f16.data() : nullptr;
                CHECK(lloyd3nz_quantize_chunk(w_bf16.data(), DType::BF16, N, K, opt, sm, words, scales, cb).is_ok());
                CHECK(words.size() == static_cast<size_t>(N * (K / 32) * 3));
                CHECK(scales.size() == static_cast<size_t>(N * (K / g)));
                for (size_t c = 0; c < 4u; ++c) {
                    CHECK(cb[c] > 0.0f && std::isfinite(cb[c]));
                    if (c > 0u) CHECK(cb[c] >= cb[c - 1u]);
                }

                std::vector<float> w_dec;
                CHECK(lloyd3nz_dequantize_chunk(words.data(), scales.data(), cb.data(), N, K, g, w_dec).is_ok());
                std::vector<float> x_prep;
                CHECK(lloyd3nz_apply_act_prep(x_f32.data(), M, K, sm, rb, opt.rot_seed, x_prep).is_ok());
                const std::vector<float> y_got = matmul_nt(x_prep, w_dec, M, N, K);
                const double err = rel_l2(y_ref, y_got);
                std::printf("[INFO] g=%u rot=%u smooth=%d o_rel=%.5f cb=[%.4f,%.4f,%.4f,%.4f]\n",
                            g, rb, use_smooth ? 1 : 0, err, cb[0], cb[1], cb[2], cb[3]);
                if (use_smooth) err_smooth = err;
                else err_no_smooth = err;
            }
            CHECK(err_smooth < err_no_smooth);
        }
    }

    // Verify g64 unrotated works for K=192 (divisible by 64, not 128).
    {
        const int64_t K192 = 192;
        std::vector<float> w192(static_cast<size_t>(32 * K192));
        for (float& v : w192) v = dist(rng);
        Lloyd3nzQuantOptions opt;
        opt.group_size = 64u;
        opt.rot_block = 0u;
        std::vector<uint32_t> words;
        std::vector<uint8_t> scales;
        std::array<float, 4> cb{};
        CHECK(lloyd3nz_quantize_chunk(w192.data(), DType::FP32, 32, K192, opt, nullptr, words, scales, cb).is_ok());
        std::vector<float> w_dec;
        CHECK(lloyd3nz_dequantize_chunk(words.data(), scales.data(), cb.data(), 32, K192, 64u, w_dec).is_ok());
        CHECK(rel_l2(w192, w_dec) < 0.25);
    }

    // Reject invalid rot_block / group_size / smooth values.
    {
        Lloyd3nzQuantOptions bad;
        bad.group_size = 16u;
        std::vector<uint32_t> w;
        std::vector<uint8_t> s;
        std::array<float, 4> cb{};
        CHECK(!lloyd3nz_quantize_chunk(w_f32.data(), DType::FP32, N, K, bad, nullptr, w, s, cb).is_ok());
        bad.group_size = 32u;
        bad.rot_block = 128u;
        CHECK(!lloyd3nz_quantize_chunk(w_f32.data(), DType::FP32, 4, 192, bad, nullptr, w, s, cb).is_ok());
    }
}

void test_smooth_flattening_benefit() {
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int64_t M = 64, N = 64, K = 256;
    std::vector<float> x(static_cast<size_t>(M * K));
    std::vector<float> w(static_cast<size_t>(N * K));
    for (int64_t j = 0; j < K; ++j) {
        const float ch = (j < 4) ? 50.0f : 1.0f;
        for (int64_t m = 0; m < M; ++m) x[static_cast<size_t>(m * K + j)] = dist(rng) * ch;
        for (int64_t n = 0; n < N; ++n) w[static_cast<size_t>(n * K + j)] = dist(rng) / ch;
    }
    const std::vector<float> y_ref = matmul_nt(x, w, M, N, K);
    std::vector<uint16_t> smooth_f16;
    CHECK(lloyd3nz_fit_smooth_diag(x.data(), M, K, 0.25f, smooth_f16).is_ok());

    auto eval = [&](uint32_t rb, const uint16_t* sm) -> double {
        Lloyd3nzQuantOptions opt;
        opt.group_size = 32u;
        opt.rot_block = rb;
        std::vector<uint32_t> words;
        std::vector<uint8_t> scales;
        std::array<float, 4> cb{};
        CHECK(lloyd3nz_quantize_chunk(w.data(), DType::FP32, N, K, opt, sm, words, scales, cb).is_ok());
        std::vector<float> wd, xp;
        CHECK(lloyd3nz_dequantize_chunk(words.data(), scales.data(), cb.data(), N, K, 32u, wd).is_ok());
        CHECK(lloyd3nz_apply_act_prep(x.data(), M, K, sm, rb, opt.rot_seed, xp).is_ok());
        return rel_l2(y_ref, matmul_nt(xp, wd, M, N, K));
    };
    const double err_plain = eval(0u, nullptr);
    const double err_smooth_rwht = eval(128u, smooth_f16.data());
    std::printf("[INFO] outlier test: plain=%.5f smooth_rwht=%.5f\n", err_plain, err_smooth_rwht);
    CHECK(err_smooth_rwht < err_plain);
}

} // namespace

int main() {
    test_types_and_opset();
    test_e4m3fn();
    test_bitplane_roundtrip_and_modes();
    test_smooth_flattening_benefit();
    TEST_MAIN_END();
}
