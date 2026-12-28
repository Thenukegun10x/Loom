#include "loom/cpu_w8a8.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__) || \
    !defined(__AVX512VL__) || (!defined(__AVX512VNNI__) && !defined(_MSC_VER))
#error "cpu_w8a8_avx512.cpp must be compiled with AVX-512 VNNI enabled"
#endif

namespace loom {
namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

inline __m256i f32_to_bf16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    const __m512i one = _mm512_set1_epi32(1);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    u = _mm512_srli_epi32(u, 16);
    return _mm512_cvtepi32_epi16(u);
}

inline __m512 bf16x16_to_ps(const uint16_t* p) {
    __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i u = _mm512_cvtepu16_epi32(b);
    u = _mm512_slli_epi32(u, 16);
    return _mm512_castsi512_ps(u);
}

void build_rot_signs(uint32_t K, uint32_t seed, std::vector<float>& signs) {
    signs.resize(K);
    alignas(64) static const int32_t kLane[16] = {0, 1, 2, 3, 4, 5, 6, 7,
                                                  8, 9, 10, 11, 12, 13, 14, 15};
    const __m512i lanes = _mm512_load_si512(reinterpret_cast<const void*>(kLane));
    const __m512i c1 = _mm512_set1_epi32(0x9E3779B1u);
    const __m512i c2 = _mm512_set1_epi32(0x85EBCA6Bu);
    const __m512i c3 = _mm512_set1_epi32(0xC2B2AE35u);
    const __m512i seedv = _mm512_set1_epi32(static_cast<int32_t>(seed));
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i exp = _mm512_set1_epi32(0x3F800000);
    for (uint32_t k = 0; k < K; k += 16) {
        const __m512i kv = _mm512_add_epi32(lanes, _mm512_set1_epi32(static_cast<int32_t>(k)));
        __m512i x = _mm512_xor_si512(seedv, _mm512_mullo_epi32(kv, c1));
        x = _mm512_mullo_epi32(_mm512_xor_si512(x, _mm512_srli_epi32(x, 16)), c2);
        x = _mm512_mullo_epi32(_mm512_xor_si512(x, _mm512_srli_epi32(x, 13)), c3);
        x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));
        const __m512i bit = _mm512_and_si512(x, one);
        const __m512i bits = _mm512_or_si512(exp, _mm512_slli_epi32(bit, 31));
        _mm512_storeu_si512(reinterpret_cast<void*>(signs.data() + k), bits);
    }
}

// Static butterfly permutation / sign-mask tables for a 16-lane FWHT stage.
template <int S>
struct FwhtStage;

template <>
struct FwhtStage<1> {
    alignas(64) static constexpr int32_t idx[16] = {1, 0, 3, 2, 5, 4, 7, 6,
                                                    9, 8, 11, 10, 13, 12, 15, 14};
    alignas(64) static constexpr uint32_t sgn[16] = {
        0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u,
        0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u};
};
template <>
struct FwhtStage<2> {
    alignas(64) static constexpr int32_t idx[16] = {2, 3, 0, 1, 6, 7, 4, 5,
                                                    10, 11, 8, 9, 14, 15, 12, 13};
    alignas(64) static constexpr uint32_t sgn[16] = {
        0, 0, 0x80000000u, 0x80000000u, 0, 0, 0x80000000u, 0x80000000u,
        0, 0, 0x80000000u, 0x80000000u, 0, 0, 0x80000000u, 0x80000000u};
};
template <>
struct FwhtStage<4> {
    alignas(64) static constexpr int32_t idx[16] = {4, 5, 6, 7, 0, 1, 2, 3,
                                                    12, 13, 14, 15, 8, 9, 10, 11};
    alignas(64) static constexpr uint32_t sgn[16] = {
        0, 0, 0, 0, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
        0, 0, 0, 0, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
};
template <>
struct FwhtStage<8> {
    alignas(64) static constexpr int32_t idx[16] = {8, 9, 10, 11, 12, 13, 14, 15,
                                                    0, 1, 2, 3, 4, 5, 6, 7};
    alignas(64) static constexpr uint32_t sgn[16] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
        0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
};

template <int S>
inline void fwht_intra(__m512& v) {
    const __m512i idx = _mm512_load_si512(reinterpret_cast<const void*>(FwhtStage<S>::idx));
    const __m512i sgn = _mm512_load_si512(reinterpret_cast<const void*>(FwhtStage<S>::sgn));
    __m512 p = _mm512_permutexvar_ps(idx, v);
    __m512 vs = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sgn));
    v = _mm512_add_ps(p, vs);
}

// Transform 128 BF16 values -> rotated float values at `dst`.
inline void fwht128_bf16_to_f32(const uint16_t* src, const float* signs, float* dst) {
    __m512 v[8];
    for (int j = 0; j < 8; ++j) {
        __m512 f = bf16x16_to_ps(src + j * 16);
        f = _mm512_mul_ps(f, _mm512_loadu_ps(signs + j * 16));
        fwht_intra<1>(f);
        fwht_intra<2>(f);
        fwht_intra<4>(f);
        fwht_intra<8>(f);
        v[j] = f;
    }
    // len = 16
    for (int p = 0; p < 8; p += 2) {
        __m512 a = v[p], b = v[p + 1];
        v[p] = _mm512_add_ps(a, b);
        v[p + 1] = _mm512_sub_ps(a, b);
    }
    // len = 32
    for (int p = 0; p < 8; p += 4) {
        for (int q = 0; q < 2; ++q) {
            __m512 a = v[p + q], b = v[p + q + 2];
            v[p + q] = _mm512_add_ps(a, b);
            v[p + q + 2] = _mm512_sub_ps(a, b);
        }
    }
    // len = 64
    for (int q = 0; q < 4; ++q) {
        __m512 a = v[q], b = v[q + 4];
        v[q] = _mm512_add_ps(a, b);
        v[q + 4] = _mm512_sub_ps(a, b);
    }
    const __m512 sc = _mm512_set1_ps(kInvSqrt128);
    for (int j = 0; j < 8; ++j) {
        _mm512_storeu_ps(dst + j * 16, _mm512_mul_ps(v[j], sc));
    }
}

void quantize_one_row(const uint16_t* x_row, uint32_t K,
                      int32_t rot_block, const std::vector<float>& signs,
                      float* tmp, int8_t* xq_row, float* xs_row,
                      int32_t* xsum_row) {
    if (rot_block == 128) {
        for (uint32_t b = 0; b < K; b += 128) {
            fwht128_bf16_to_f32(x_row + b, signs.data() + b, tmp + b);
        }
    } else {
        for (uint32_t k = 0; k < K; k += 16) {
            _mm512_storeu_ps(tmp + k, bf16x16_to_ps(x_row + k));
        }
    }
    __m512 vmax = _mm512_setzero_ps();
    for (uint32_t i = 0; i < K; i += 16) {
        __m512 v = _mm512_loadu_ps(tmp + i);
        v = _mm512_castsi512_ps(
            _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFFFFFF)));
        vmax = _mm512_max_ps(vmax, v);
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    const float sc = amax / 127.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    *xs_row = sc;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i lo = _mm512_set1_epi32(-127);
    const __m512i hi = _mm512_set1_epi32(127);
    int32_t sum = 0;
    for (uint32_t i = 0; i < K; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(tmp + i), vinv);
        __m512i q = _mm512_cvt_roundps_epi32(
            v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        q = _mm512_max_epi32(q, lo);
        q = _mm512_min_epi32(q, hi);
        sum += _mm512_reduce_add_epi32(q);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xq_row + i),
                         _mm512_cvtepi32_epi8(q));
    }
    *xsum_row = sum;
}

template <int MR>
void gemm_tile(const CpuW8A8Weights& W, const CpuW8A8Act& A,
               uint32_t m0, uint32_t nb_begin, uint32_t nb_end,
               uint16_t* y) {
    const uint32_t K = W.K;
    const uint32_t N = W.N;
    const uint32_t k4_count = K / 4u;
    const int8_t* xq = A.xq.data();
    const float* xs = A.xs.data();
    const int32_t* xsum = A.xsum.data();

    for (uint32_t nb = nb_begin; nb < nb_end; ++nb) {
        __m512i acc0[MR];
        __m512i acc1[MR];
        for (int r = 0; r < MR; ++r) {
            const uint32_t row = m0 + static_cast<uint32_t>(r);
            // dpbusd sees biased weights u = wq + 128, so subtract
            // 128 * sum(xq) to recover the exact signed dot product.
            acc0[r] = _mm512_set1_epi32(
                static_cast<int32_t>(-128LL * static_cast<int64_t>(xsum[row])));
            acc1[r] = _mm512_setzero_si512();
        }
        const uint32_t* wb = W.packed.data() +
                             static_cast<size_t>(nb) * k4_count * 16u;
        uint32_t kb = 0;
        for (; kb + 1u < k4_count; kb += 2u) {
            const __m512i w0 = _mm512_loadu_si512(
                reinterpret_cast<const void*>(wb + static_cast<size_t>(kb) * 16u));
            const __m512i w1 = _mm512_loadu_si512(
                reinterpret_cast<const void*>(wb + static_cast<size_t>(kb + 1u) * 16u));
            for (int r = 0; r < MR; ++r) {
                const uint32_t row = m0 + static_cast<uint32_t>(r);
                const int8_t* ap = xq + static_cast<size_t>(row) * K +
                                   static_cast<size_t>(kb) * 4u;
                int32_t a0, a1;
                std::memcpy(&a0, ap, 4);
                std::memcpy(&a1, ap + 4, 4);
                acc0[r] = _mm512_dpbusd_epi32(acc0[r], w0, _mm512_set1_epi32(a0));
                acc1[r] = _mm512_dpbusd_epi32(acc1[r], w1, _mm512_set1_epi32(a1));
            }
        }
        if (kb < k4_count) {
            const __m512i w0 = _mm512_loadu_si512(
                reinterpret_cast<const void*>(wb + static_cast<size_t>(kb) * 16u));
            for (int r = 0; r < MR; ++r) {
                const uint32_t row = m0 + static_cast<uint32_t>(r);
                const int8_t* ap = xq + static_cast<size_t>(row) * K +
                                   static_cast<size_t>(kb) * 4u;
                int32_t a0;
                std::memcpy(&a0, ap, 4);
                acc0[r] = _mm512_dpbusd_epi32(acc0[r], w0, _mm512_set1_epi32(a0));
            }
        }
        const __m512 wsf = _mm512_cvtph_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(
                W.scales.data() + static_cast<size_t>(nb) * 16u)));
        const uint32_t n0 = nb * 16u;
        for (int r = 0; r < MR; ++r) {
            const uint32_t row = m0 + static_cast<uint32_t>(r);
            const __m512i iacc = _mm512_add_epi32(acc0[r], acc1[r]);
            const __m512 asc = _mm512_set1_ps(xs[row]);
            const __m512 facc = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_cvtepi32_ps(iacc), asc), wsf);
            const __m256i out = f32_to_bf16(facc);
            if (n0 + 16u <= N) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(y + static_cast<size_t>(row) * N + n0),
                    out);
            } else {
                alignas(32) uint16_t tmp[16];
                std::memcpy(tmp, &out, 32);
                const uint32_t cnt = N - n0;
                for (uint32_t i = 0; i < cnt; ++i) {
                    y[static_cast<size_t>(row) * N + n0 + i] = tmp[i];
                }
            }
        }
    }
}

void dispatch_tile(uint32_t mr, const CpuW8A8Weights& W, const CpuW8A8Act& A,
                   uint32_t m0, uint32_t nb0, uint32_t nb1, uint16_t* y) {
    switch (mr) {
        case 1: gemm_tile<1>(W, A, m0, nb0, nb1, y); break;
        case 2: gemm_tile<2>(W, A, m0, nb0, nb1, y); break;
        case 3: gemm_tile<3>(W, A, m0, nb0, nb1, y); break;
        case 4: gemm_tile<4>(W, A, m0, nb0, nb1, y); break;
        case 5: gemm_tile<5>(W, A, m0, nb0, nb1, y); break;
        case 6: gemm_tile<6>(W, A, m0, nb0, nb1, y); break;
        case 7: gemm_tile<7>(W, A, m0, nb0, nb1, y); break;
        case 8: gemm_tile<8>(W, A, m0, nb0, nb1, y); break;
        default: break;
    }
}

} // namespace

Status cpu_w8a8_pack_weights(const void* weights_i8_rowmajor,
                             const uint16_t* scales_fp16,
                             uint32_t N, uint32_t K,
                             CpuW8A8Weights& out) {
    if (!weights_i8_rowmajor || !scales_fp16) {
        return Status::error(StatusCode::InvalidArg, "W8A8 pack: null pointer");
    }
    if (N == 0 || K == 0 || (K % 4u) != 0u) {
        return Status::error(StatusCode::InvalidArg,
                             "W8A8 pack: invalid shape (K must be multiple of 4)");
    }
    const uint32_t n_blocks = (N + 15u) / 16u;
    const uint32_t k4_count = K / 4u;
    out.N = N;
    out.K = K;
    out.n_blocks = n_blocks;
    out.packed.assign(static_cast<size_t>(n_blocks) * k4_count * 16u, 0x80808080u);
    out.scales.assign(static_cast<size_t>(n_blocks) * 16u, 0u);

    const uint8_t* src = static_cast<const uint8_t*>(weights_i8_rowmajor);
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        uint32_t* dst = out.packed.data() +
                        static_cast<size_t>(nb) * k4_count * 16u;
        for (uint32_t k4 = 0; k4 < k4_count; ++k4) {
            uint32_t* d = dst + static_cast<size_t>(k4) * 16u;
            for (uint32_t o = 0; o < 16u; ++o) {
                const uint32_t n = nb * 16u + o;
                if (n < N) {
                    const uint8_t* s = src + static_cast<size_t>(n) * K +
                                       static_cast<size_t>(k4) * 4u;
                    d[o] = static_cast<uint32_t>(s[0] ^ 0x80u) |
                           (static_cast<uint32_t>(s[1] ^ 0x80u) << 8) |
                           (static_cast<uint32_t>(s[2] ^ 0x80u) << 16) |
                           (static_cast<uint32_t>(s[3] ^ 0x80u) << 24);
                } else {
                    d[o] = 0x80808080u;
                }
            }
        }
        uint16_t* sd = out.scales.data() + static_cast<size_t>(nb) * 16u;
        for (uint32_t o = 0; o < 16u; ++o) {
            const uint32_t n = nb * 16u + o;
            sd[o] = n < N ? scales_fp16[n] : 0u;
        }
    }
    return Status::ok();
}

Status cpu_w8a8_quantize_act(const uint16_t* x_bf16,
                             uint32_t M, uint32_t K,
                             int32_t rot_block, uint32_t rot_seed,
                             CpuW8A8Act& out,
                             CpuThreadPool* pool) {
    if (!x_bf16 || M == 0 || K == 0 || (K % 16u) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W8A8 quant: invalid input");
    }
    if (rot_block != 0 && rot_block != 128) {
        return Status::error(StatusCode::InvalidArg, "W8A8 quant: rot_block must be 0 or 128");
    }
    if (rot_block == 128 && (K % 128u) != 0u) {
        return Status::error(StatusCode::InvalidArg,
                             "W8A8 quant: K must be multiple of 128 for RWHT-128");
    }
    out.M = M;
    out.K = K;
    out.xq.resize(static_cast<size_t>(M) * K);
    out.xs.resize(static_cast<size_t>(M));
    out.xsum.resize(static_cast<size_t>(M));
    out.work.resize(static_cast<size_t>(M) * K);

    std::vector<float> signs;
    if (rot_block == 128) build_rot_signs(K, rot_seed, signs);

    const auto quant_rows = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t m = r0; m < r1; ++m) {
            quantize_one_row(
                x_bf16 + static_cast<size_t>(m) * K, K,
                rot_block, signs, out.work.data() + static_cast<size_t>(m) * K,
                out.xq.data() + static_cast<size_t>(m) * K,
                out.xs.data() + m,
                out.xsum.data() + m);
        }
    };
    if (pool && pool->thread_count() > 1 && M > 1) {
        pool->parallel_for(static_cast<int>(M),
                           [&](int a, int b) {
                               quant_rows(static_cast<uint32_t>(a),
                                          static_cast<uint32_t>(b));
                           });
    } else {
        quant_rows(0, M);
    }
    return Status::ok();
}

Status cpu_w8a8_linear_bf16(const CpuW8A8Weights& w,
                            const CpuW8A8Act& a,
                            uint16_t* y_bf16,
                            CpuThreadPool* pool) {
    if (!y_bf16) return Status::error(StatusCode::InvalidArg, "W8A8 linear: null output");
    if (w.N == 0 || w.K == 0 || a.M == 0 || a.K != w.K) {
        return Status::error(StatusCode::InvalidArg, "W8A8 linear: shape mismatch");
    }
    if ((w.K % 4u) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W8A8 linear: K must be multiple of 4");
    }
    const uint32_t expected_blocks = (w.N + 15u) / 16u;
    if (w.n_blocks != expected_blocks ||
        w.packed.size() != static_cast<size_t>(expected_blocks) * (w.K / 4u) * 16u ||
        w.scales.size() != static_cast<size_t>(expected_blocks) * 16u ||
        a.xq.size() != static_cast<size_t>(a.M) * a.K ||
        a.xs.size() != static_cast<size_t>(a.M) ||
        a.xsum.size() != static_cast<size_t>(a.M)) {
        return Status::error(StatusCode::InvalidArg, "W8A8 linear: missing prepacked data");
    }
    const auto run_blocks = [&](uint32_t m0, uint32_t mr, uint32_t nb0, uint32_t nb1) {
        dispatch_tile(mr, w, a, m0, nb0, nb1, y_bf16);
    };
    for (uint32_t m0 = 0; m0 < a.M; m0 += 8u) {
        const uint32_t mr = std::min<uint32_t>(8u, a.M - m0);
        if (pool && pool->thread_count() > 1 && w.n_blocks > 1) {
            pool->parallel_for(static_cast<int>(w.n_blocks),
                               [&](int nb0, int nb1) {
                                   run_blocks(m0, mr, static_cast<uint32_t>(nb0),
                                              static_cast<uint32_t>(nb1));
                               });
        } else {
            run_blocks(m0, mr, 0, w.n_blocks);
        }
    }
    return Status::ok();
}

namespace {

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_scalar_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_scalar_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float softcap_swiglu(float g, float u, float gcap, float ucap) {
    const float gc = (gcap > 0.0f) ? (gcap * std::tanh(g / gcap)) : g;
    const float uc = (ucap > 0.0f) ? (ucap * std::tanh(u / ucap)) : u;
    const float g_clamped = std::max(std::min(g, 40.0f), -40.0f);
    const float sig_g = 1.0f / (1.0f + std::exp(-g_clamped));
    return gc * sig_g * uc;
}

// Per-token symmetric A8 quant of BF16[K] -> biased u8[K] (q ^ 0x80) and FP32 scale.
float quantize_bf16_to_u8(const uint16_t* x_bf16, uint32_t K, uint8_t* x_u8) {
    __m512 amax_v = _mm512_setzero_ps();
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    uint32_t k = 0;
    for (; k + 15u < K; k += 16u) {
        const __m512 f = bf16x16_to_ps(x_bf16 + k);
        amax_v = _mm512_max_ps(amax_v, _mm512_and_ps(f, sign_mask));
    }
    float amax = _mm512_reduce_max_ps(amax_v);
    for (; k < K; ++k) {
        amax = std::max(amax, std::fabs(bf16_scalar_to_f32(x_bf16[k])));
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const __m512 inv_v = _mm512_set1_ps(inv);
    const __m512 lo = _mm512_set1_ps(-127.0f);
    const __m512 hi = _mm512_set1_ps(127.0f);
    const __m512i bias = _mm512_set1_epi32(128);
    k = 0;
    for (; k + 15u < K; k += 16u) {
        const __m512 f = bf16x16_to_ps(x_bf16 + k);
        const __m512 qf = _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(f, inv_v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), lo), hi);
        const __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), bias);
        const __m128i qb = _mm512_cvtepi32_epi8(qi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x_u8 + k), qb);
    }
    for (; k < K; ++k) {
        int32_t q = 0;
        if (inv > 0.0f) {
            q = static_cast<int32_t>(std::rint(bf16_scalar_to_f32(x_bf16[k]) * inv));
            q = std::max(-127, std::min(127, q));
        }
        x_u8[k] = static_cast<uint8_t>(q + 128);
    }
    return scale;
}

inline int32_t dot_u8_s8_row(const uint8_t* x_u8, const int8_t* w_s8, uint32_t K, int32_t row_sum) {
    __m512i a0 = _mm512_setzero_si512();
    uint32_t k = 0;
    for (; k + 63u < K; k += 64u) {
        a0 = _mm512_dpbusd_epi32(
            a0,
            _mm512_loadu_si512(reinterpret_cast<const void*>(x_u8 + k)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(w_s8 + k)));
    }
    int32_t s = _mm512_reduce_add_epi32(a0) - 128 * row_sum;
    for (; k < K; ++k) {
        s += (static_cast<int32_t>(x_u8[k]) - 128) * static_cast<int32_t>(w_s8[k]);
    }
    return s;
}

} // namespace

void cpu_i8_row_sums(const int8_t* w, uint32_t N, uint32_t K, int32_t* out_sums) {
    if (!w || !out_sums) return;
    for (uint32_t n = 0; n < N; ++n) {
        const int8_t* row = w + static_cast<size_t>(n) * K;
        __m512i acc = _mm512_setzero_si512();
        uint32_t k = 0;
        const __m512i ones = _mm512_set1_epi8(1);
        for (; k + 63u < K; k += 64u) {
            // Convert s8 -> i16 via cvtepi8 on two 32B halves to avoid u8/s8 bias quirks.
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k + 32u));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_cvtepi8_epi16(lo), _mm512_set1_epi16(1)));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_cvtepi8_epi16(hi), _mm512_set1_epi16(1)));
        }
        (void)ones;
        int32_t sum = _mm512_reduce_add_epi32(acc);
        for (; k < K; ++k) sum += static_cast<int32_t>(row[k]);
        out_sums[n] = sum;
    }
}

Status cpu_inkling_moe_i8_m1_cpu(const uint16_t* x_bf16,
                                 uint32_t H,
                                 uint32_t I,
                                 float gate_softcap,
                                 float up_softcap,
                                 const CpuRowMajorI8ExpertRef* experts,
                                 const float* weights,
                                 uint32_t n_miss,
                                 uint16_t* y_bf16_out,
                                 CpuThreadPool* pool) {
    if (!y_bf16_out) {
        return Status::error(StatusCode::InvalidArg, "cpu_inkling_moe_i8_m1_cpu: null output");
    }
    if (H == 0 || I == 0) {
        return Status::error(StatusCode::InvalidArg, "cpu_inkling_moe_i8_m1_cpu: invalid shape");
    }
    if (n_miss == 0) {
        std::memset(y_bf16_out, 0, static_cast<size_t>(H) * sizeof(uint16_t));
        return Status::ok();
    }
    if (!x_bf16 || !experts || !weights) {
        return Status::error(StatusCode::InvalidArg, "cpu_inkling_moe_i8_m1_cpu: null pointer");
    }

    // Thread-local scratch to avoid heap churn on every decode layer.
    thread_local std::vector<uint8_t, CpuAlignedAllocator<uint8_t, 64>> x_u8;
    thread_local std::vector<uint16_t, CpuAlignedAllocator<uint16_t, 64>> mid_bf16;
    thread_local std::vector<uint8_t, CpuAlignedAllocator<uint8_t, 64>> mid_u8;
    thread_local std::vector<float, CpuAlignedAllocator<float, 64>> mid_scales;
    x_u8.resize(H);
    mid_bf16.resize(static_cast<size_t>(n_miss) * I);
    mid_u8.resize(static_cast<size_t>(n_miss) * I);
    mid_scales.resize(n_miss);
    // Capture raw pointers before launching lambdas on CpuThreadPool so worker
    // threads never dereference their own (empty) thread_local vectors.
    uint8_t* const x_u8_p = x_u8.data();
    uint16_t* const mid_bf16_p = mid_bf16.data();
    uint8_t* const mid_u8_p = mid_u8.data();
    float* const mid_scales_p = mid_scales.data();

    for (uint32_t ei = 0; ei < n_miss; ++ei) {
        const CpuRowMajorI8ExpertRef& ex = experts[ei];
        if (!ex.w13 || !ex.ws13 || !ex.w13_row_sum || !ex.w2 || !ex.ws2 || !ex.w2_row_sum) {
            return Status::error(StatusCode::InvalidArg, "cpu_inkling_moe_i8_m1_cpu: null expert plane");
        }
    }

    const float xs = quantize_bf16_to_u8(x_bf16, H, x_u8_p);

    // 1. Fused w13 across ALL missed experts (single parallel_for barrier!).
    const uint32_t i_pairs = (I + 1u) / 2u;
    const uint32_t total_w13_tasks = n_miss * i_pairs;
    auto run_w13_tasks = [&](uint32_t t0, uint32_t t1) {
        for (uint32_t t = t0; t < t1; ++t) {
            const uint32_t ei = t / i_pairs;
            const uint32_t i = (t - ei * i_pairs) * 2u;
            const CpuRowMajorI8ExpertRef& ex = experts[ei];
            uint16_t* mid_e = mid_bf16_p + static_cast<size_t>(ei) * I;
            if (i + 1u < I) {
                const uint32_t r0 = 2u * i;
                const int8_t* wg0 = ex.w13 + static_cast<size_t>(r0 + 0u) * H;
                const int8_t* wu0 = ex.w13 + static_cast<size_t>(r0 + 1u) * H;
                const int8_t* wg1 = ex.w13 + static_cast<size_t>(r0 + 2u) * H;
                const int8_t* wu1 = ex.w13 + static_cast<size_t>(r0 + 3u) * H;
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                uint32_t k = 0;
                for (; k + 63u < H; k += 64u) {
                    const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_u8_p + k));
                    a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(wg0 + k)));
                    a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(wu0 + k)));
                    a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(wg1 + k)));
                    a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(wu1 + k)));
                }
                int32_t sg0 = _mm512_reduce_add_epi32(a0) - 128 * ex.w13_row_sum[r0 + 0u];
                int32_t su0 = _mm512_reduce_add_epi32(a1) - 128 * ex.w13_row_sum[r0 + 1u];
                int32_t sg1 = _mm512_reduce_add_epi32(a2) - 128 * ex.w13_row_sum[r0 + 2u];
                int32_t su1 = _mm512_reduce_add_epi32(a3) - 128 * ex.w13_row_sum[r0 + 3u];
                for (; k < H; ++k) {
                    const int32_t xv = static_cast<int32_t>(x_u8_p[k]) - 128;
                    sg0 += xv * static_cast<int32_t>(wg0[k]);
                    su0 += xv * static_cast<int32_t>(wu0[k]);
                    sg1 += xv * static_cast<int32_t>(wg1[k]);
                    su1 += xv * static_cast<int32_t>(wu1[k]);
                }
                const float g0 = static_cast<float>(sg0) * xs * fp16_bits_to_f32(ex.ws13[r0 + 0u]);
                const float u0 = static_cast<float>(su0) * xs * fp16_bits_to_f32(ex.ws13[r0 + 1u]);
                const float g1 = static_cast<float>(sg1) * xs * fp16_bits_to_f32(ex.ws13[r0 + 2u]);
                const float u1 = static_cast<float>(su1) * xs * fp16_bits_to_f32(ex.ws13[r0 + 3u]);
                mid_e[i + 0u] = f32_scalar_to_bf16(softcap_swiglu(g0, u0, gate_softcap, up_softcap));
                mid_e[i + 1u] = f32_scalar_to_bf16(softcap_swiglu(g1, u1, gate_softcap, up_softcap));
            } else {
                const uint32_t r0 = 2u * i;
                const int32_t sg = dot_u8_s8_row(x_u8_p, ex.w13 + static_cast<size_t>(r0) * H, H, ex.w13_row_sum[r0]);
                const int32_t su = dot_u8_s8_row(x_u8_p, ex.w13 + static_cast<size_t>(r0 + 1u) * H, H, ex.w13_row_sum[r0 + 1u]);
                const float g = static_cast<float>(sg) * xs * fp16_bits_to_f32(ex.ws13[r0]);
                const float u = static_cast<float>(su) * xs * fp16_bits_to_f32(ex.ws13[r0 + 1u]);
                mid_e[i] = f32_scalar_to_bf16(softcap_swiglu(g, u, gate_softcap, up_softcap));
            }
        }
    };
    if (pool && pool->thread_count() > 1 && total_w13_tasks > 8u) {
        pool->parallel_for(static_cast<int>(total_w13_tasks), [&](int a, int b) {
            run_w13_tasks(static_cast<uint32_t>(a), static_cast<uint32_t>(b));
        });
    } else {
        run_w13_tasks(0u, total_w13_tasks);
    }

    // 2. Per-token A8 quant of all mid_bf16[ei] -> mid_u8[ei] (tiny: n_miss * I BF16)
    for (uint32_t ei = 0; ei < n_miss; ++ei) {
        mid_scales_p[ei] = weights[ei] * quantize_bf16_to_u8(
            mid_bf16_p + static_cast<size_t>(ei) * I,
            I,
            mid_u8_p + static_cast<size_t>(ei) * I);
    }

    // 3. Fused w2 across ALL missed experts (single parallel_for barrier, register-reduced!).
    const uint32_t h_quads = (H + 3u) / 4u;
    auto run_w2_quads = [&](uint32_t q0, uint32_t q1) {
        for (uint32_t q = q0; q < q1; ++q) {
            const uint32_t h = q * 4u;
            if (h + 3u < H) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint32_t ei = 0; ei < n_miss; ++ei) {
                    const CpuRowMajorI8ExpertRef& ex = experts[ei];
                    const uint8_t* mp = mid_u8_p + static_cast<size_t>(ei) * I;
                    const float rw_ms = mid_scales_p[ei];
                    const int8_t* w0 = ex.w2 + static_cast<size_t>(h + 0u) * I;
                    const int8_t* w1 = ex.w2 + static_cast<size_t>(h + 1u) * I;
                    const int8_t* w2 = ex.w2 + static_cast<size_t>(h + 2u) * I;
                    const int8_t* w3 = ex.w2 + static_cast<size_t>(h + 3u) * I;
                    __m512i a0 = _mm512_setzero_si512();
                    __m512i a1 = _mm512_setzero_si512();
                    __m512i a2 = _mm512_setzero_si512();
                    __m512i a3 = _mm512_setzero_si512();
                    uint32_t k = 0;
                    for (; k + 63u < I; k += 64u) {
                        const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(mp + k));
                        a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(w0 + k)));
                        a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(w1 + k)));
                        a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(w2 + k)));
                        a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_loadu_si512(reinterpret_cast<const void*>(w3 + k)));
                    }
                    int32_t s0 = _mm512_reduce_add_epi32(a0) - 128 * ex.w2_row_sum[h + 0u];
                    int32_t s1 = _mm512_reduce_add_epi32(a1) - 128 * ex.w2_row_sum[h + 1u];
                    int32_t s2 = _mm512_reduce_add_epi32(a2) - 128 * ex.w2_row_sum[h + 2u];
                    int32_t s3 = _mm512_reduce_add_epi32(a3) - 128 * ex.w2_row_sum[h + 3u];
                    for (; k < I; ++k) {
                        const int32_t xv = static_cast<int32_t>(mp[k]) - 128;
                        s0 += xv * static_cast<int32_t>(w0[k]);
                        s1 += xv * static_cast<int32_t>(w1[k]);
                        s2 += xv * static_cast<int32_t>(w2[k]);
                        s3 += xv * static_cast<int32_t>(w3[k]);
                    }
                    acc0 += static_cast<float>(s0) * rw_ms * fp16_bits_to_f32(ex.ws2[h + 0u]);
                    acc1 += static_cast<float>(s1) * rw_ms * fp16_bits_to_f32(ex.ws2[h + 1u]);
                    acc2 += static_cast<float>(s2) * rw_ms * fp16_bits_to_f32(ex.ws2[h + 2u]);
                    acc3 += static_cast<float>(s3) * rw_ms * fp16_bits_to_f32(ex.ws2[h + 3u]);
                }
                y_bf16_out[h + 0u] = f32_scalar_to_bf16(acc0);
                y_bf16_out[h + 1u] = f32_scalar_to_bf16(acc1);
                y_bf16_out[h + 2u] = f32_scalar_to_bf16(acc2);
                y_bf16_out[h + 3u] = f32_scalar_to_bf16(acc3);
            } else {
                for (uint32_t hh = h; hh < H; ++hh) {
                    float acc = 0.0f;
                    for (uint32_t ei = 0; ei < n_miss; ++ei) {
                        const CpuRowMajorI8ExpertRef& ex = experts[ei];
                        const uint8_t* mp = mid_u8_p + static_cast<size_t>(ei) * I;
                        const int32_t s = dot_u8_s8_row(mp, ex.w2 + static_cast<size_t>(hh) * I, I, ex.w2_row_sum[hh]);
                        acc += static_cast<float>(s) * mid_scales_p[ei] * fp16_bits_to_f32(ex.ws2[hh]);
                    }
                    y_bf16_out[hh] = f32_scalar_to_bf16(acc);
                }
            }
        }
    };
    if (pool && pool->thread_count() > 1 && h_quads > 4u) {
        pool->parallel_for(static_cast<int>(h_quads), [&](int a, int b) {
            run_w2_quads(static_cast<uint32_t>(a), static_cast<uint32_t>(b));
        });
    } else {
        run_w2_quads(0u, h_quads);
    }
    return Status::ok();
}

} // namespace loom
