#include "loom/cpu_w8a8.hpp"

#include <immintrin.h>

#include <algorithm>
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

} // namespace loom
