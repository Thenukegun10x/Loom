#include "loom/cpu_w4a8.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__) || \
    !defined(__AVX512VL__) || (!defined(__AVX512VNNI__) && !defined(_MSC_VER))
#error "cpu_w4a8_avx512.cpp must be compiled with AVX-512 VNNI enabled"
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
                      uint32_t eff_ag, uint32_t sg,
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
    const uint32_t ag_count = K / eff_ag;
    const uint32_t sg_count = K / sg;
    for (uint32_t g = 0; g < ag_count; ++g) {
        const uint32_t g0 = g * eff_ag;
        __m512 vmax = _mm512_setzero_ps();
        for (uint32_t i = 0; i < eff_ag; i += 16) {
            __m512 v = _mm512_loadu_ps(tmp + g0 + i);
            v = _mm512_castsi512_ps(
                _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFFFFFF)));
            vmax = _mm512_max_ps(vmax, v);
        }
        const float amax = _mm512_reduce_max_ps(vmax);
        const float sc = amax / 127.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        xs_row[g] = sc;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i lo = _mm512_set1_epi32(-127);
        const __m512i hi = _mm512_set1_epi32(127);
        for (uint32_t sub = 0; sub < eff_ag; sub += sg) {
            const uint32_t k0 = g0 + sub;
            int32_t sum = 0;
            for (uint32_t i = 0; i < sg; i += 16) {
                const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(tmp + k0 + i), vinv);
                __m512i q = _mm512_cvt_roundps_epi32(
                    v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                q = _mm512_max_epi32(q, lo);
                q = _mm512_min_epi32(q, hi);
                sum += _mm512_reduce_add_epi32(q);
                _mm_storeu_si128(
                    reinterpret_cast<__m128i*>(xq_row + k0 + i),
                    _mm512_cvtepi32_epi8(q));
            }
            xsum_row[k0 / sg] = sum;
        }
    }
    (void)sg_count;
}

template <int MR>
void gemm_tile(const CpuW4A8Weights& W, const CpuW4A8Act& A,
               uint32_t m0, uint32_t nb_begin, uint32_t nb_end,
               uint16_t* y) {
    const uint32_t K = W.K;
    const uint32_t N = W.N;
    const uint32_t eff_ag = A.act_group;
    const uint32_t sg = A.sum_group;
    const uint32_t ag_count = K / eff_ag;
    const uint32_t sg_count = K / sg;
    const uint32_t k8_per_row = K / 8;
    const uint32_t wgroups = W.groups;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const int8_t* xq = A.xq.data();
    const float* xs = A.xs.data();
    const int32_t* xsum = A.xsum.data();

    for (uint32_t nb = nb_begin; nb < nb_end; ++nb) {
        __m512 facc[MR];
        for (int r = 0; r < MR; ++r) facc[r] = _mm512_setzero_ps();
        const uint32_t* wb = W.packed.data() +
                             static_cast<size_t>(nb) * k8_per_row * 16u;
        __m512 wsf = _mm512_cvtph_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(
                W.scales.data() + static_cast<size_t>(nb) * wgroups * 16u)));
        for (uint32_t k0 = 0; k0 < K; k0 += sg) {
            if (k0 != 0 && (k0 % W.group_size) == 0) {
                const uint16_t* wsp =
                    W.scales.data() +
                    (static_cast<size_t>(nb) * wgroups + k0 / W.group_size) * 16u;
                wsf = _mm512_cvtph_ps(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsp)));
            }
            __m512i iacc[MR];
            for (int r = 0; r < MR; ++r) {
                const uint32_t row = m0 + static_cast<uint32_t>(r);
                iacc[r] = _mm512_set1_epi32(-8 * xsum[row * sg_count + k0 / sg]);
            }
            const uint32_t* wp = wb + static_cast<size_t>(k0 / 8) * 16u;
            const uint32_t nkb = sg / 8;
#pragma clang loop unroll_count(2)
            for (uint32_t kb = 0; kb < nkb; ++kb) {
                const __m512i packed =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(wp + kb * 16u));
                const __m512i wlo = _mm512_and_si512(packed, mask0f);
                const __m512i whi =
                    _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0f);
                const uint32_t kk = k0 + kb * 8u;
                for (int r = 0; r < MR; ++r) {
                    const uint32_t row = m0 + static_cast<uint32_t>(r);
                    const int8_t* ap = xq + static_cast<size_t>(row) * K + kk;
                    int32_t alo, ahi;
                    std::memcpy(&alo, ap, 4);
                    std::memcpy(&ahi, ap + 4, 4);
                    iacc[r] = _mm512_dpbusd_epi32(iacc[r], wlo, _mm512_set1_epi32(alo));
                    iacc[r] = _mm512_dpbusd_epi32(iacc[r], whi, _mm512_set1_epi32(ahi));
                }
            }
            for (int r = 0; r < MR; ++r) {
                const uint32_t row = m0 + static_cast<uint32_t>(r);
                const float xsv = xs[row * ag_count + k0 / eff_ag];
                const __m512 sc = _mm512_mul_ps(wsf, _mm512_set1_ps(xsv));
                facc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[r]), sc, facc[r]);
            }
        }
        const uint32_t n0 = nb * 16u;
        for (int r = 0; r < MR; ++r) {
            const uint32_t row = m0 + static_cast<uint32_t>(r);
            const __m256i out = f32_to_bf16(facc[r]);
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

void dispatch_tile(uint32_t mr, const CpuW4A8Weights& W, const CpuW4A8Act& A,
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

Status cpu_w4a8_pack_weights(const void* packed_i4_nibble_k,
                             const uint16_t* scales_fp16,
                             uint32_t N, uint32_t K, uint32_t group_size,
                             CpuW4A8Weights& out) {
    if (!packed_i4_nibble_k || !scales_fp16) {
        return Status::error(StatusCode::InvalidArg, "W4A8 pack: null pointer");
    }
    if (N == 0 || K == 0 || group_size == 0 || (K % 8u) != 0u || (K % group_size) != 0u) {
        return Status::error(StatusCode::InvalidArg,
                             "W4A8 pack: invalid shape/group size");
    }
    const uint32_t n_blocks = (N + 15u) / 16u;
    const uint32_t groups = K / group_size;
    const uint32_t k8 = K / 8u;
    out.N = N;
    out.K = K;
    out.group_size = group_size;
    out.n_blocks = n_blocks;
    out.groups = groups;
    out.packed.assign(static_cast<size_t>(n_blocks) * k8 * 16u, 0x88888888u);
    out.scales.assign(static_cast<size_t>(n_blocks) * groups * 16u, 0u);

    const uint8_t* src = static_cast<const uint8_t*>(packed_i4_nibble_k);
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        for (uint32_t kk = 0; kk < k8; ++kk) {
            uint32_t* dst = out.packed.data() +
                            (static_cast<size_t>(nb) * k8 + kk) * 16u;
            for (uint32_t o = 0; o < 16u; ++o) {
                const uint32_t n = nb * 16u + o;
                if (n < N) {
                    const size_t off =
                        (static_cast<size_t>(n) * k8 + kk) * sizeof(uint32_t);
                    std::memcpy(&dst[o], src + off, sizeof(uint32_t));
                } else {
                    dst[o] = 0x88888888u;
                }
            }
        }
    }
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        for (uint32_t g = 0; g < groups; ++g) {
            uint16_t* dst = out.scales.data() +
                            (static_cast<size_t>(nb) * groups + g) * 16u;
            for (uint32_t o = 0; o < 16u; ++o) {
                const uint32_t n = nb * 16u + o;
                dst[o] = n < N ? scales_fp16[static_cast<size_t>(n) * groups + g] : 0u;
            }
        }
    }
    return Status::ok();
}

Status cpu_w4a8_quantize_act(const uint16_t* x_bf16,
                             uint32_t M, uint32_t K,
                             uint32_t act_group, uint32_t sum_group,
                             int32_t rot_block, uint32_t rot_seed,
                             CpuW4A8Act& out,
                             CpuThreadPool* pool) {
    if (!x_bf16 || M == 0 || K == 0 || (K % 16u) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W4A8 quant: invalid input");
    }
    if (rot_block != 0 && rot_block != 128) {
        return Status::error(StatusCode::InvalidArg, "W4A8 quant: rot_block must be 0 or 128");
    }
    if (rot_block == 128 && (K % 128u) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W4A8 quant: K must be multiple of 128 for RWHT-128");
    }
    const uint32_t eff_ag = act_group == 0u ? K : act_group;
    if (eff_ag == 0u || (K % eff_ag) != 0u || (eff_ag % 16u) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W4A8 quant: bad act group size");
    }
    if (sum_group == 0u || (K % sum_group) != 0u || (sum_group % 16u) != 0u ||
        (eff_ag % sum_group) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W4A8 quant: bad sum group size");
    }
    out.M = M;
    out.K = K;
    out.act_group = eff_ag;
    out.sum_group = sum_group;
    out.xq.resize(static_cast<size_t>(M) * K);
    out.xs.resize(static_cast<size_t>(M) * (K / eff_ag));
    out.xsum.resize(static_cast<size_t>(M) * (K / sum_group));
    out.work.resize(static_cast<size_t>(M) * K);

    std::vector<float> signs;
    if (rot_block == 128) build_rot_signs(K, rot_seed, signs);

    const auto quant_rows = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t m = r0; m < r1; ++m) {
            quantize_one_row(
                x_bf16 + static_cast<size_t>(m) * K, K, eff_ag, sum_group,
                rot_block, signs, out.work.data() + static_cast<size_t>(m) * K,
                out.xq.data() + static_cast<size_t>(m) * K,
                out.xs.data() + static_cast<size_t>(m) * (K / eff_ag),
                out.xsum.data() + static_cast<size_t>(m) * (K / sum_group));
        }
    };
    if (pool && pool->thread_count() > 1 && M > 1) {
        pool->parallel_for(static_cast<int>(M),
                           [&](int a, int b) { quant_rows(static_cast<uint32_t>(a),
                                                          static_cast<uint32_t>(b)); });
    } else {
        quant_rows(0, M);
    }
    return Status::ok();
}

Status cpu_w4a8_linear_bf16(const CpuW4A8Weights& w,
                            const CpuW4A8Act& a,
                            uint16_t* y_bf16,
                            CpuThreadPool* pool) {
    if (!y_bf16) return Status::error(StatusCode::InvalidArg, "W4A8 linear: null output");
    if (w.N == 0 || w.K == 0 || a.M == 0 || a.K != w.K) {
        return Status::error(StatusCode::InvalidArg, "W4A8 linear: shape mismatch");
    }
    if (w.group_size == 0 || (w.K % w.group_size) != 0u ||
        a.act_group == 0 || (w.K % a.act_group) != 0u ||
        a.sum_group == 0 || (w.K % a.sum_group) != 0u ||
        (a.sum_group % 8u) != 0u ||
        (w.group_size % a.sum_group) != 0u ||
        (a.act_group % a.sum_group) != 0u) {
        return Status::error(StatusCode::InvalidArg, "W4A8 linear: invalid group sizes");
    }
    if (w.packed.size() != static_cast<size_t>(w.n_blocks) * (w.K / 8u) * 16u ||
        w.scales.size() != static_cast<size_t>(w.n_blocks) * w.groups * 16u ||
        a.xq.size() != static_cast<size_t>(a.M) * a.K ||
        a.xs.size() != static_cast<size_t>(a.M) * (a.K / a.act_group) ||
        a.xsum.size() != static_cast<size_t>(a.M) * (a.K / a.sum_group)) {
        return Status::error(StatusCode::InvalidArg, "W4A8 linear: missing prepacked data");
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
