#include "loom/cpu_w4a8.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

using namespace loom;

namespace {

bool cpu_has_avx512_vnni() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {};
    __cpuidex(info, 0, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 1, 0);
    if ((info[2] & (1 << 27)) == 0) return false; // OSXSAVE
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false; // XMM/YMM/opmask/ZMM
    __cpuidex(info, 7, 0);
    const int need_ebx = (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31); // F, DQ, BW, VL
    return (info[1] & need_ebx) == need_ebx && (info[2] & (1 << 11)) != 0; // VNNI
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_max(0, nullptr) || __get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, a, b, c, d);
    if ((c & (1u << 27)) == 0u) return false;
    unsigned int xl = 0, xh = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xl), "=d"(xh) : "c"(0));
    if ((xl & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, a, b, c, d);
    const unsigned int need_ebx = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (b & need_ebx) == need_ebx && (c & (1u << 11)) != 0u;
#else
    return false;
#endif
}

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
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    mant += 0x1000u;
    if (mant & 0x800000u) { mant = 0; return static_cast<uint16_t>(sign | ((exp + 1) << 10)); }
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

float fp16_to_f32(uint16_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x8000u) << 16;
    uint32_t exp = (b >> 10) & 0x1Fu;
    uint32_t mant = b & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) { out = sign; }
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

float fmix32_sign(uint32_t k, uint32_t seed) {
    uint32_t x = seed ^ (k * 0x9E3779B1u);
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x = x ^ (x >> 16);
    return (x & 1u) ? -1.0f : 1.0f;
}

void fwht128_cpu(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) x[i] *= s;
}

uint32_t pack_interleave8(const int q[8]) {
    uint32_t u[8];
    for (int i = 0; i < 8; ++i) u[i] = static_cast<uint32_t>(q[i] + 8);
    return u[0] | (u[4] << 4) | (u[1] << 8) | (u[5] << 12) |
           (u[2] << 16) | (u[6] << 20) | (u[3] << 24) | (u[7] << 28);
}

int32_t roundeven_clamp_i8(float v) {
    const float r = std::nearbyint(std::max(-127.0f, std::min(127.0f, v)));
    return static_cast<int32_t>(r);
}

void run_case(CpuThreadPool& pool, int M, int N, int K,
              int w_g, int a_g, int rot_block, uint32_t rot_seed) {
    const int eff_ag = (a_g == 0) ? K : a_g;
    const int sg = std::min(w_g, eff_ag);
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
        const float v = std::sin(static_cast<float>(i * 13 + 7) * 0.037f) * 1.5f +
                        ((i % 97 == 0) ? 12.0f : 0.0f);
        h_x[i] = f32_to_bf16_rn(v);
    }
    const int wg_per_row = K / w_g;
    std::vector<int> h_q(static_cast<size_t>(N) * K);
    std::vector<uint32_t> h_w_words(static_cast<size_t>(N) * (K / 8));
    std::vector<uint16_t> h_ws(static_cast<size_t>(N) * wg_per_row);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < wg_per_row; ++g) {
            const float sc = 0.01f + 0.003f * static_cast<float>((n * 7 + g * 3) % 19);
            h_ws[static_cast<size_t>(n) * wg_per_row + g] = f32_to_fp16_rn(sc);
        }
        for (int k = 0; k < K; ++k) {
            h_q[static_cast<size_t>(n) * K + k] =
                static_cast<int>((n * 31 + k * 17 + 5) % 16) - 8;
        }
        for (int w8 = 0; w8 < K / 8; ++w8) {
            h_w_words[static_cast<size_t>(n) * (K / 8) + w8] =
                pack_interleave8(&h_q[static_cast<size_t>(n) * K + w8 * 8]);
        }
    }

    CpuW4A8Weights W;
    CHECK(cpu_w4a8_pack_weights(h_w_words.data(), h_ws.data(),
                                static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                                static_cast<uint32_t>(w_g), W).is_ok());
    CHECK(W.n_blocks == static_cast<uint32_t>((N + 15) / 16));
    CHECK(W.packed.size() == static_cast<size_t>(W.n_blocks) * (K / 8) * 16);
    CHECK(W.scales.size() == static_cast<size_t>(W.n_blocks) * wg_per_row * 16);

    CpuW4A8Act A;
    CHECK(cpu_w4a8_quantize_act(h_x.data(), static_cast<uint32_t>(M),
                                static_cast<uint32_t>(K),
                                static_cast<uint32_t>(a_g), static_cast<uint32_t>(sg),
                                rot_block, rot_seed, A, nullptr).is_ok());
    std::vector<uint16_t> got(static_cast<size_t>(M) * N);
    CHECK(cpu_w4a8_linear_bf16(W, A, got.data(), nullptr).is_ok());

    // Reference matching the GPU quantization math (double accumulation).
    std::vector<float> row_tmp(K);
    std::vector<int> xq(static_cast<size_t>(M) * K);
    std::vector<float> xs(static_cast<size_t>(M) * (K / eff_ag));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float v = bf16_to_f32(h_x[static_cast<size_t>(m) * K + k]);
            if (rot_block == 128) v *= fmix32_sign(static_cast<uint32_t>(k), rot_seed);
            row_tmp[k] = v;
        }
        if (rot_block == 128) {
            for (int b = 0; b < K; b += 128) fwht128_cpu(&row_tmp[b]);
        }
        for (int g0 = 0; g0 < K; g0 += eff_ag) {
            float amax = 0.0f;
            for (int i = 0; i < eff_ag; ++i) {
                amax = std::max(amax, std::fabs(row_tmp[g0 + i]));
            }
            const float sc = amax / 127.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            xs[static_cast<size_t>(m) * (K / eff_ag) + g0 / eff_ag] = sc;
            for (int i = 0; i < eff_ag; ++i) {
                xq[static_cast<size_t>(m) * K + g0 + i] =
                    roundeven_clamp_i8(row_tmp[g0 + i] * inv);
            }
        }
    }
    // Check quantized activations/scales/sums against the reference.
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            CHECK(A.xq[static_cast<size_t>(m) * K + k] ==
                  static_cast<int8_t>(xq[static_cast<size_t>(m) * K + k]));
        }
        for (int g = 0; g < K / eff_ag; ++g) {
            CHECK_NEAR(A.xs[static_cast<size_t>(m) * (K / eff_ag) + g],
                       xs[static_cast<size_t>(m) * (K / eff_ag) + g], 1e-5);
        }
        for (int g = 0; g < K / sg; ++g) {
            int32_t sum = 0;
            for (int i = 0; i < sg; ++i) {
                sum += xq[static_cast<size_t>(m) * K + g * sg + i];
            }
            CHECK(A.xsum[static_cast<size_t>(m) * (K / sg) + g] == sum);
        }
    }

    std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const float wscale = fp16_to_f32(
                    h_ws[static_cast<size_t>(n) * wg_per_row + k / w_g]);
                const float ascale = xs[static_cast<size_t>(m) * (K / eff_ag) + k / eff_ag];
                acc += static_cast<double>(xq[static_cast<size_t>(m) * K + k]) * ascale *
                       static_cast<double>(h_q[static_cast<size_t>(n) * K + k]) * wscale;
            }
            ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }

    // Threaded result must be bit-identical to the single-thread result.
    CpuW4A8Act A2;
    CHECK(cpu_w4a8_quantize_act(h_x.data(), static_cast<uint32_t>(M),
                                static_cast<uint32_t>(K),
                                static_cast<uint32_t>(a_g), static_cast<uint32_t>(sg),
                                rot_block, rot_seed, A2, &pool).is_ok());
    CHECK(A2.xq == A.xq);
    CHECK(A2.xsum == A.xsum);
    std::vector<uint16_t> got2(static_cast<size_t>(M) * N);
    CHECK(cpu_w4a8_linear_bf16(W, A2, got2.data(), &pool).is_ok());
    CHECK(got2 == got);

    double err2 = 0.0, na = 0.0, nb = 0.0, dot = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = bf16_to_f32(got[i]);
        const float r = ref[i];
        const double d = static_cast<double>(g) - r;
        err2 += d * d;
        dot += static_cast<double>(g) * r;
        na += static_cast<double>(g) * g;
        nb += static_cast<double>(r) * r;
    }
    const double rel_l2 = std::sqrt(err2) / (std::sqrt(nb) + 1e-12);
    const double cos = dot / (std::sqrt(na * nb) + 1e-12);
    std::fprintf(stderr,
                 "  [M=%2d N=%3d K=%4d wg=%4d ag=%4d rot=%3d] relL2=%.6f cos=%.7f\n",
                 M, N, K, w_g, eff_ag, rot_block, rel_l2, cos);
    CHECK(rel_l2 < 0.006);
    CHECK(cos > 0.9999);
}

} // namespace

int main() {
    if (!cpu_has_avx512_vnni()) {
        std::printf("[SKIP] test_cpu_w4a8 requires AVX-512 VNNI\n");
        return 0;
    }
    CpuThreadPool pool(4, false);
    for (int rot : {0, 128}) {
        run_case(pool, 8, 128, 256, 32, 128, rot, 1337u);
        run_case(pool, 8, 128, 256, 128, 128, rot, 1337u);
        run_case(pool, 8, 128, 256, 256, 128, rot, 1337u);
        run_case(pool, 8, 128, 256, 128, 32, rot, 1337u);
        run_case(pool, 8, 128, 256, 32, 32, rot, 1337u);
        run_case(pool, 5, 70, 256, 128, 128, rot, 1337u);
        run_case(pool, 9, 64, 256, 128, 128, rot, 1337u);
        run_case(pool, 1, 64, 256, 256, 0, rot, 1337u);
    }
    // Actual Inkling MTP K sizes / RWHT-128 path.
    run_case(pool, 8, 128, 2304, 128, 128, 128, 1337u);
    run_case(pool, 8, 128, 2304, 32, 128, 128, 1337u);
    TEST_MAIN_END();
}
