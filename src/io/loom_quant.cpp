#include "loom/loom_quant.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define LOOM_HAVE_SSE2 1
#endif

namespace loom {

namespace {

constexpr int64_t kRotBlock = 128;
constexpr size_t kMinParallelElems = 1u << 18; // 256K elements
constexpr unsigned kMaxQuantThreads = 16u;

// Persistent worker pool: quantization splits every 4M-element chunk across rows, so
// spawning/joining fresh threads per chunk adds noticeable overhead on large models.
class RowTaskPool {
public:
    static RowTaskPool& instance() {
        static RowTaskPool pool;
        return pool;
    }

    void run(int64_t nt, const std::function<void(int64_t)>& fn) {
        if (nt <= 1) {
            fn(0);
            return;
        }
        std::lock_guard<std::mutex> run_lock(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            nt_ = nt;
            next_.store(0, std::memory_order_relaxed);
            busy_ = static_cast<int>(workers_.size());
            ++generation_;
        }
        cv_work_.notify_all();

        for (;;) {
            const int64_t t = next_.fetch_add(1, std::memory_order_relaxed);
            if (t >= nt) break;
            fn(t);
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return busy_ == 0; });
        fn_ = nullptr;
    }

private:
    RowTaskPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 1u;
        const unsigned total = std::min<unsigned>(hw, kMaxQuantThreads);
        const unsigned nworkers = total > 1u ? total - 1u : 0u;
        workers_.reserve(nworkers);
        for (unsigned i = 0; i < nworkers; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~RowTaskPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (std::thread& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu_);
        uint64_t seen = 0;
        for (;;) {
            cv_work_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            const std::function<void(int64_t)>* fn = fn_;
            const int64_t nt = nt_;
            lk.unlock();
            for (;;) {
                const int64_t t = next_.fetch_add(1, std::memory_order_relaxed);
                if (t >= nt) break;
                (*fn)(t);
            }
            lk.lock();
            if (--busy_ == 0) cv_done_.notify_one();
        }
    }

    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int64_t)>* fn_ = nullptr;
    int64_t nt_ = 0;
    std::atomic<int64_t> next_{0};
    int busy_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

unsigned quant_thread_count() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 1u;
    return std::min<unsigned>(hw, kMaxQuantThreads);
}

// Per-thread reusable scratch buffers for row workers.
thread_local std::vector<float> tls_frow;
thread_local std::vector<double> tls_blk;
thread_local std::vector<uint8_t> tls_urow;

inline uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline float bits_f32(uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

inline uint16_t load_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void decode_row_scalar(const uint8_t* src, DType src_dtype, int64_t k, float* frow) {
    if (src_dtype == DType::BF16) {
        for (int64_t j = 0; j < k; ++j) {
            const uint32_t bits = static_cast<uint32_t>(load_u16_le(src + static_cast<size_t>(j) * 2u)) << 16;
            frow[static_cast<size_t>(j)] = bits_f32(bits);
        }
    } else if (src_dtype == DType::FP16) {
        for (int64_t j = 0; j < k; ++j) {
            frow[static_cast<size_t>(j)] = f16_bits_to_float(load_u16_le(src + static_cast<size_t>(j) * 2u));
        }
    } else {
        for (int64_t j = 0; j < k; ++j) {
            frow[static_cast<size_t>(j)] = bits_f32(load_u32_le(src + static_cast<size_t>(j) * 4u));
        }
    }
}

#if defined(LOOM_HAVE_SSE2)
// Converts a BF16 row to FP32 and returns true if any element is Inf/NaN (in which
// case callers use the scalar path to preserve exact edge-case semantics).
inline bool bf16_row_to_f32(const uint8_t* src, int64_t k, float* dst) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i expmask = _mm_set1_epi16(static_cast<short>(0x7F80));
    __m128i any_special = zero;
    int64_t j = 0;
    for (; j + 8 <= k; j += 8) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<size_t>(j) * 2u));
        any_special = _mm_or_si128(any_special, _mm_cmpeq_epi16(_mm_and_si128(v, expmask), expmask));
        const __m128i lo = _mm_slli_epi32(_mm_unpacklo_epi16(v, zero), 16);
        const __m128i hi = _mm_slli_epi32(_mm_unpackhi_epi16(v, zero), 16);
        _mm_storeu_ps(dst + j, _mm_castsi128_ps(lo));
        _mm_storeu_ps(dst + j + 4, _mm_castsi128_ps(hi));
    }
    for (; j < k; ++j) {
        const uint16_t u = load_u16_le(src + static_cast<size_t>(j) * 2u);
        if ((u & 0x7F80u) == 0x7F80u) any_special = _mm_cmpeq_epi32(zero, zero);
        dst[j] = bits_f32(static_cast<uint32_t>(u) << 16);
    }
    return _mm_movemask_epi8(any_special) != 0;
}

inline float f32_row_absmax_sse2(const float* src, int64_t k) {
    const __m128 absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 m0 = _mm_setzero_ps();
    __m128 m1 = m0, m2 = m0, m3 = m0;
    int64_t j = 0;
    for (; j + 16 <= k; j += 16) {
        m0 = _mm_max_ps(m0, _mm_and_ps(_mm_loadu_ps(src + j), absmask));
        m1 = _mm_max_ps(m1, _mm_and_ps(_mm_loadu_ps(src + j + 4), absmask));
        m2 = _mm_max_ps(m2, _mm_and_ps(_mm_loadu_ps(src + j + 8), absmask));
        m3 = _mm_max_ps(m3, _mm_and_ps(_mm_loadu_ps(src + j + 12), absmask));
    }
    for (; j + 4 <= k; j += 4) {
        m0 = _mm_max_ps(m0, _mm_and_ps(_mm_loadu_ps(src + j), absmask));
    }
    m0 = _mm_max_ps(_mm_max_ps(m0, m1), _mm_max_ps(m2, m3));
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, m0);
    float amax = 0.0f;
    for (float v : tmp) {
        if (v > amax) amax = v;
    }
    for (; j < k; ++j) {
        const float a = std::fabs(src[j]);
        if (a > amax) amax = a;
    }
    return amax;
}

// Vectorized clamp + round-nearest-even (via cvtps2dq/MXCSR) for finite rows.
inline void f32_row_quant_i8_sse2(const float* src, int64_t k, float sc, int8_t* dst) {
    const __m128 vsc = _mm_set1_ps(sc);
    const __m128 vmin = _mm_set1_ps(-127.0f);
    const __m128 vmax = _mm_set1_ps(127.0f);
    int64_t j = 0;
    for (; j + 16 <= k; j += 16) {
        __m128 q0 = _mm_div_ps(_mm_loadu_ps(src + j), vsc);
        __m128 q1 = _mm_div_ps(_mm_loadu_ps(src + j + 4), vsc);
        __m128 q2 = _mm_div_ps(_mm_loadu_ps(src + j + 8), vsc);
        __m128 q3 = _mm_div_ps(_mm_loadu_ps(src + j + 12), vsc);
        q0 = _mm_max_ps(vmin, _mm_min_ps(vmax, q0));
        q1 = _mm_max_ps(vmin, _mm_min_ps(vmax, q1));
        q2 = _mm_max_ps(vmin, _mm_min_ps(vmax, q2));
        q3 = _mm_max_ps(vmin, _mm_min_ps(vmax, q3));
        const __m128i i0 = _mm_cvtps_epi32(q0);
        const __m128i i1 = _mm_cvtps_epi32(q1);
        const __m128i i2 = _mm_cvtps_epi32(q2);
        const __m128i i3 = _mm_cvtps_epi32(q3);
        const __m128i p01 = _mm_packs_epi32(i0, i1);
        const __m128i p23 = _mm_packs_epi32(i2, i3);
        const __m128i bytes = _mm_packs_epi16(p01, p23);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), bytes);
    }
    for (; j < k; ++j) {
        const float qf = std::nearbyint(src[j] / sc);
        const float clamped = std::max(-127.0f, std::min(127.0f, qf));
        dst[j] = static_cast<int8_t>(static_cast<int>(clamped));
    }
}
#endif

inline void quantize_i8_row_scalar_from_amax(const float* frow, int64_t k, float amax,
                                             int8_t* qrow, uint16_t& out_sc_bits) {
    float raw_scale = amax / 127.0f;
    if (raw_scale < 1e-12f) raw_scale = 1e-12f;
    const uint16_t sc_bits = float_to_f16_bits(raw_scale);
    const float sc = f16_bits_to_float(sc_bits);
    out_sc_bits = sc_bits;
    for (int64_t j = 0; j < k; ++j) {
        const float v = frow[static_cast<size_t>(j)];
        if (sc == 0.0f) {
            if (amax == 0.0f || v == 0.0f || std::isnan(v)) {
                qrow[static_cast<size_t>(j)] = 0;
            } else if (v > 0.0f) {
                qrow[static_cast<size_t>(j)] = 127;
            } else if (v < 0.0f) {
                qrow[static_cast<size_t>(j)] = -127;
            } else {
                qrow[static_cast<size_t>(j)] = 0;
            }
        } else {
            const float qf = std::nearbyint(v / sc);
            const float clamped = std::max(-127.0f, std::min(127.0f, qf));
            qrow[static_cast<size_t>(j)] = static_cast<int8_t>(static_cast<int>(clamped));
        }
    }
}

inline void quantize_row(const float* wrow, int64_t k,
                         const Int4QuantOptions& opt,
                         int64_t eff_g,
                         uint32_t* packed,
                         uint16_t* scales,
                         std::vector<uint8_t>& u_row) {
    const int64_t ng = k / eff_g;
    const float denom = static_cast<float>(opt.qmax);
    const float qmin_f = static_cast<float>(opt.qmin);
    const float qmax_f = static_cast<float>(opt.qmax);
    // Matches torch clamp(min=1e-12) in float32; 1e-12 underflows fp16 below anyway.
    constexpr float kMinScale = 1e-12f;
    static constexpr float kAlphas[10] = {
        1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f, 0.68f, 0.64f,
    };

    auto make_scale = [&](float value) -> uint16_t {
        float v = value / denom;
        if (v < kMinScale) v = kMinScale;
        return float_to_f16_bits(v);
    };

    for (int64_t gi = 0; gi < ng; ++gi) {
        const float* g = wrow + gi * eff_g;
        float amax = 0.0f;
        for (int64_t j = 0; j < eff_g; ++j) {
            const float a = std::fabs(g[j]);
            if (a > amax) amax = a;
        }

        uint16_t sc_bits = 0;
        float sc = 0.0f;
        if (!opt.mse_clip) {
            sc_bits = make_scale(amax);
            sc = f16_bits_to_float(sc_bits);
        } else {
            float best_err = std::numeric_limits<float>::infinity();
            uint16_t best_bits = make_scale(amax);
            float best_sc = f16_bits_to_float(best_bits);
            for (size_t ai = 0; ai < 10u; ++ai) {
                const float alpha = kAlphas[ai];
                float v = (amax * alpha) / denom;
                if (v < kMinScale) v = kMinScale;
                const uint16_t cand_bits = float_to_f16_bits(v);
                const float cand = f16_bits_to_float(cand_bits);
                float err = 0.0f;
                for (int64_t j = 0; j < eff_g; ++j) {
                    float qf = std::nearbyint(g[j] / cand);
                    if (qf < qmin_f) qf = qmin_f;
                    else if (qf > qmax_f) qf = qmax_f;
                    const float diff = qf * cand - g[j];
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_bits = cand_bits;
                    best_sc = cand;
                }
            }
            sc_bits = best_bits;
            sc = best_sc;
        }
        scales[gi] = sc_bits;

        uint8_t* u = u_row.data() + gi * eff_g;
        if (sc == 0.0f) {
            // Keep all-zero groups well-defined (avoid 0/0 NaN from fp16 underflow).
            for (int64_t j = 0; j < eff_g; ++j) u[j] = 8u;
        } else {
            for (int64_t j = 0; j < eff_g; ++j) {
                float qf = std::nearbyint(g[j] / sc);
                if (qf < qmin_f) qf = qmin_f;
                else if (qf > qmax_f) qf = qmax_f;
                const int q = static_cast<int>(qf);
                u[j] = static_cast<uint8_t>(q + 8);
            }
        }
    }

    const int64_t words = k / 8;
    for (int64_t wi = 0; wi < words; ++wi) {
        const uint8_t* u = u_row.data() + wi * 8;
        packed[wi] = static_cast<uint32_t>(u[0]) |
                     (static_cast<uint32_t>(u[4]) << 4) |
                     (static_cast<uint32_t>(u[1]) << 8) |
                     (static_cast<uint32_t>(u[5]) << 12) |
                     (static_cast<uint32_t>(u[2]) << 16) |
                     (static_cast<uint32_t>(u[6]) << 20) |
                     (static_cast<uint32_t>(u[3]) << 24) |
                     (static_cast<uint32_t>(u[7]) << 28);
    }
}

void apply_rwht_row(float* row, int64_t k, const float* signs, std::vector<double>& blk) {
    const double inv_sqrt_128 = 1.0 / std::sqrt(128.0);
    const int64_t nblocks = k / kRotBlock;
    for (int64_t b = 0; b < nblocks; ++b) {
        float* base = row + b * kRotBlock;
        const float* sgn = signs + b * kRotBlock;
#if defined(LOOM_HAVE_SSE2)
        int64_t i = 0;
        for (; i + 4 <= kRotBlock; i += 4) {
            // Sign multiply in fp32 first (mirrors w * signs), then exact-sum FWHT in fp64.
            const __m128 signed_f = _mm_mul_ps(_mm_loadu_ps(base + i), _mm_loadu_ps(sgn + i));
            _mm_storeu_pd(&blk[static_cast<size_t>(i)], _mm_cvtps_pd(signed_f));
            _mm_storeu_pd(&blk[static_cast<size_t>(i + 2)], _mm_cvtps_pd(_mm_movehl_ps(signed_f, signed_f)));
        }
        for (; i < kRotBlock; ++i) {
            const float signed_val = base[i] * sgn[i];
            blk[static_cast<size_t>(i)] = static_cast<double>(signed_val);
        }
        for (int64_t len = 1; len < kRotBlock; len <<= 1) {
            for (int64_t bi = 0; bi < kRotBlock; bi += (len << 1)) {
                int64_t j = 0;
                for (; j + 2 <= len; j += 2) {
                    const __m128d a = _mm_loadu_pd(&blk[static_cast<size_t>(bi + j)]);
                    const __m128d c = _mm_loadu_pd(&blk[static_cast<size_t>(bi + j + len)]);
                    _mm_storeu_pd(&blk[static_cast<size_t>(bi + j)], _mm_add_pd(a, c));
                    _mm_storeu_pd(&blk[static_cast<size_t>(bi + j + len)], _mm_sub_pd(a, c));
                }
                for (; j < len; ++j) {
                    const double a = blk[static_cast<size_t>(bi + j)];
                    const double c = blk[static_cast<size_t>(bi + j + len)];
                    blk[static_cast<size_t>(bi + j)] = a + c;
                    blk[static_cast<size_t>(bi + j + len)] = a - c;
                }
            }
        }
        const __m128d vinv = _mm_set1_pd(inv_sqrt_128);
        i = 0;
        for (; i + 4 <= kRotBlock; i += 4) {
            const __m128d lo = _mm_mul_pd(_mm_loadu_pd(&blk[static_cast<size_t>(i)]), vinv);
            const __m128d hi = _mm_mul_pd(_mm_loadu_pd(&blk[static_cast<size_t>(i + 2)]), vinv);
            _mm_storeu_ps(base + i, _mm_movelh_ps(_mm_cvtpd_ps(lo), _mm_cvtpd_ps(hi)));
        }
        for (; i < kRotBlock; ++i) {
            base[i] = static_cast<float>(blk[static_cast<size_t>(i)] * inv_sqrt_128);
        }
#else
        for (int64_t i = 0; i < kRotBlock; ++i) {
            // Sign multiply in fp32 first (mirrors w * signs), then exact-sum FWHT in fp64.
            const float signed_val = base[i] * sgn[i];
            blk[size_t(i)] = static_cast<double>(signed_val);
        }
        for (int64_t len = 1; len < kRotBlock; len <<= 1) {
            for (int64_t i = 0; i < kRotBlock; i += (len << 1)) {
                for (int64_t j = 0; j < len; ++j) {
                    const double a = blk[size_t(i + j)];
                    const double c = blk[size_t(i + j + len)];
                    blk[size_t(i + j)] = a + c;
                    blk[size_t(i + j + len)] = a - c;
                }
            }
        }
        for (int64_t i = 0; i < kRotBlock; ++i) {
            base[i] = static_cast<float>(blk[size_t(i)] * inv_sqrt_128);
        }
#endif
    }
}

} // namespace

uint16_t float_to_f16_bits(float value) {
    const uint32_t x = f32_bits(value);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;

    if (exp == 0xFFu) { // Inf / NaN
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        uint32_t payload = mant >> 13;
        if (payload == 0u) payload = 1u;
        return static_cast<uint16_t>(sign | 0x7C00u | payload);
    }

    const int32_t e = static_cast<int32_t>(exp) - 127;
    if (e >= -14) {
        if (e > 15) return static_cast<uint16_t>(sign | 0x7C00u); // overflow
        uint32_t he = static_cast<uint32_t>(e + 15);
        uint32_t m = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
            ++m;
            if (m == 0x400u) {
                m = 0u;
                ++he;
                if (he >= 0x1Fu) return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign | (he << 10) | m);
    }

    if (e >= -25) {
        // Subnormal half (or rounding up into smallest normal).
        const uint32_t sig = 0x800000u | mant;
        const uint32_t shift = static_cast<uint32_t>(-e - 1); // 14..24
        uint32_t m = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u) != 0u)) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    return static_cast<uint16_t>(sign); // underflow to signed zero
}

float f16_bits_to_float(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x3FFu;
    uint32_t out_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    return bits_f32(out_bits);
}

std::vector<float> int4_rwht_signs(int64_t k, uint64_t seed) {
    std::vector<float> signs(static_cast<size_t>(std::max<int64_t>(k, 0)));
    const uint32_t seed32 = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
    for (int64_t i = 0; i < k; ++i) {
        uint32_t x = seed32 ^ (static_cast<uint32_t>(i) * 0x9E3779B1u);
        x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
        x = (x ^ (x >> 13)) * 0xC2B2AE35u;
        x = x ^ (x >> 16);
        signs[static_cast<size_t>(i)] = (x & 1u) != 0u ? -1.0f : 1.0f;
    }
    return signs;
}

Status int4_quantize_chunk(const void* raw, DType src_dtype, int64_t rows, int64_t k,
                           const Int4QuantOptions& opt,
                           std::vector<uint32_t>& packed_words,
                           std::vector<uint16_t>& scales_f16) {
    if (raw == nullptr) return Status::error(StatusCode::InvalidArg, "null source pointer");
    if (rows <= 0 || k <= 0) return Status::error(StatusCode::InvalidArg, "INT4 quantize requires positive rows/K");
    if (k > std::numeric_limits<int64_t>::max() / rows) {
        return Status::error(StatusCode::InvalidArg, "INT4 quantize element count overflow");
    }
    if (k % 8 != 0) return Status::error(StatusCode::InvalidArg, "INT4 quantize requires K divisible by 8");
    if (opt.rot_block != 0u && opt.rot_block != 128u) {
        return Status::error(StatusCode::InvalidArg, "rot_block must be 0 or 128");
    }
    if (opt.rot_block == 128u && (k % kRotBlock) != 0) {
        return Status::error(StatusCode::InvalidArg, "rot_block=128 requires K divisible by 128");
    }
    if (opt.qmin < -8 || opt.qmax > 7 || opt.qmin > opt.qmax) {
        return Status::error(StatusCode::InvalidArg, "INT4 q range must lie within [-8, 7]");
    }
    uint32_t group_size = opt.group_size;
    const int64_t eff_g = group_size == 0u ? k : static_cast<int64_t>(group_size);
    if (eff_g <= 0 || (k % eff_g) != 0) {
        return Status::error(StatusCode::InvalidArg, "K not divisible by group size");
    }

    size_t elem_size = 0;
    if (src_dtype == DType::BF16 || src_dtype == DType::FP16) elem_size = 2u;
    else if (src_dtype == DType::FP32) elem_size = 4u;
    else return Status::error(StatusCode::Unsupported, "INT4 quantize requires BF16/FP16/FP32 source");

    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k);
    if (total_elems > std::numeric_limits<size_t>::max() / elem_size) {
        return Status::error(StatusCode::InvalidArg, "INT4 quantize byte size overflow");
    }
    if (total_elems > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Status::error(StatusCode::InvalidArg, "INT4 quantize element count overflow");
    }

    const int64_t words_per_row = k / 8;
    const int64_t groups_per_row = k / eff_g;
    const size_t nwords = static_cast<size_t>(rows) * static_cast<size_t>(words_per_row);
    const size_t nscales = static_cast<size_t>(rows) * static_cast<size_t>(groups_per_row);
    packed_words.assign(nwords, 0u);
    scales_f16.assign(nscales, 0u);

    const uint8_t* raw_bytes = static_cast<const uint8_t*>(raw);
    const size_t row_bytes = static_cast<size_t>(k) * elem_size;
    const bool use_rot = opt.rot_block == 128u;
    const std::vector<float> signs = use_rot ? int4_rwht_signs(k, opt.rot_seed) : std::vector<float>{};

    auto worker = [&](int64_t r0, int64_t r1) {
        tls_frow.resize(static_cast<size_t>(k));
        tls_urow.resize(static_cast<size_t>(k));
        if (use_rot) tls_blk.resize(static_cast<size_t>(kRotBlock));
        float* frow = tls_frow.data();
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* src = raw_bytes + static_cast<size_t>(r) * row_bytes;
            decode_row_scalar(src, src_dtype, k, frow);
            if (use_rot) apply_rwht_row(frow, k, signs.data(), tls_blk);
            quantize_row(frow, k, opt, eff_g,
                         packed_words.data() + static_cast<size_t>(r) * static_cast<size_t>(words_per_row),
                         scales_f16.data() + static_cast<size_t>(r) * static_cast<size_t>(groups_per_row),
                         tls_urow);
        }
    };

    const int64_t nt = std::min<int64_t>(rows, static_cast<int64_t>(quant_thread_count()));
    if (nt <= 1 || total_elems < kMinParallelElems) {
        worker(0, rows);
    } else {
        RowTaskPool::instance().run(nt, [&](int64_t t) {
            const int64_t r0 = (rows * t) / nt;
            const int64_t r1 = (rows * (t + 1)) / nt;
            worker(r0, r1);
        });
    }
    return Status::ok();
}

Status int8_quantize_chunk(const void* raw, DType src_dtype, int64_t rows, int64_t k,
                           std::vector<int8_t>& q_out,
                           std::vector<uint16_t>& scales_f16,
                           uint32_t rot_block, uint64_t rot_seed) {
    if (raw == nullptr) return Status::error(StatusCode::InvalidArg, "null source pointer");
    if (rows <= 0 || k <= 0) return Status::error(StatusCode::InvalidArg, "INT8 quantize requires positive rows/K");
    if (k > std::numeric_limits<int64_t>::max() / rows) {
        return Status::error(StatusCode::InvalidArg, "INT8 quantize element count overflow");
    }
    if (rot_block != 0u && rot_block != 128u) {
        return Status::error(StatusCode::InvalidArg, "INT8 rot_block must be 0 or 128");
    }
    if (rot_block == 128u && (k % kRotBlock) != 0) {
        return Status::error(StatusCode::InvalidArg, "INT8 rot_block=128 requires K divisible by 128");
    }
    size_t elem_size = 0;
    if (src_dtype == DType::BF16 || src_dtype == DType::FP16) elem_size = 2u;
    else if (src_dtype == DType::FP32) elem_size = 4u;
    else return Status::error(StatusCode::Unsupported, "INT8 quantize requires BF16/FP16/FP32 source");

    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k);
    if (total_elems > std::numeric_limits<size_t>::max() / elem_size) {
        return Status::error(StatusCode::InvalidArg, "INT8 quantize byte size overflow");
    }
    if (total_elems > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Status::error(StatusCode::InvalidArg, "INT8 quantize element count overflow");
    }
    q_out.assign(static_cast<size_t>(total_elems), 0);
    scales_f16.assign(static_cast<size_t>(rows), 0u);

    const uint8_t* raw_bytes = static_cast<const uint8_t*>(raw);
    const size_t row_bytes = static_cast<size_t>(k) * elem_size;
    const bool use_rot = rot_block == 128u;
    const std::vector<float> signs = use_rot ? int4_rwht_signs(k, rot_seed) : std::vector<float>{};

    auto worker = [&](int64_t r0, int64_t r1) {
        tls_frow.resize(static_cast<size_t>(k));
        if (use_rot) tls_blk.resize(static_cast<size_t>(kRotBlock));
        float* frow = tls_frow.data();
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* src = raw_bytes + static_cast<size_t>(r) * row_bytes;
            int8_t* qrow = q_out.data() + static_cast<size_t>(r) * static_cast<size_t>(k);
            bool done = false;
#if defined(LOOM_HAVE_SSE2)
            if (src_dtype == DType::BF16) {
                const bool special = bf16_row_to_f32(src, k, frow);
                if (!special) {
                    if (use_rot) apply_rwht_row(frow, k, signs.data(), tls_blk);
                    const float amax = f32_row_absmax_sse2(frow, k);
                    float raw_scale = amax / 127.0f;
                    if (raw_scale < 1e-12f) raw_scale = 1e-12f;
                    const uint16_t sc_bits = float_to_f16_bits(raw_scale);
                    const float sc = f16_bits_to_float(sc_bits);
                    if (std::isfinite(amax) && sc > 0.0f && std::isfinite(sc)) {
                        scales_f16[static_cast<size_t>(r)] = sc_bits;
                        f32_row_quant_i8_sse2(frow, k, sc, qrow);
                    } else {
                        quantize_i8_row_scalar_from_amax(frow, k, amax, qrow,
                                                         scales_f16[static_cast<size_t>(r)]);
                    }
                    done = true;
                }
            }
#endif
            if (!done) {
                decode_row_scalar(src, src_dtype, k, frow);
                if (use_rot) apply_rwht_row(frow, k, signs.data(), tls_blk);
                float amax = 0.0f;
                for (int64_t j = 0; j < k; ++j) {
                    const float a = std::fabs(frow[static_cast<size_t>(j)]);
                    if (a > amax) amax = a;
                }
                quantize_i8_row_scalar_from_amax(frow, k, amax, qrow,
                                                 scales_f16[static_cast<size_t>(r)]);
            }
        }
    };

    const int64_t nt = std::min<int64_t>(rows, static_cast<int64_t>(quant_thread_count()));
    if (nt <= 1 || total_elems < kMinParallelElems) {
        worker(0, rows);
    } else {
        RowTaskPool::instance().run(nt, [&](int64_t t) {
            const int64_t r0 = (rows * t) / nt;
            const int64_t r1 = (rows * (t + 1)) / nt;
            worker(r0, r1);
        });
    }
    return Status::ok();
}

} // namespace loom
