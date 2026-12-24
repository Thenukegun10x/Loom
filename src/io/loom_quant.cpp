#include "loom/loom_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace loom {

namespace {

constexpr int64_t kRotBlock = 128;
constexpr size_t kMinParallelElems = 1u << 18; // 256K elements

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
        std::vector<float> frow(static_cast<size_t>(k));
        std::vector<uint8_t> urow(static_cast<size_t>(k));
        std::vector<double> blk(static_cast<size_t>(kRotBlock));
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* src = raw_bytes + static_cast<size_t>(r) * row_bytes;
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
                    const uint8_t* p = src + static_cast<size_t>(j) * 4u;
                    const uint32_t bits = static_cast<uint32_t>(p[0]) |
                                          (static_cast<uint32_t>(p[1]) << 8) |
                                          (static_cast<uint32_t>(p[2]) << 16) |
                                          (static_cast<uint32_t>(p[3]) << 24);
                    frow[static_cast<size_t>(j)] = bits_f32(bits);
                }
            }
            if (use_rot) apply_rwht_row(frow.data(), k, signs.data(), blk);
            quantize_row(frow.data(), k, opt, eff_g,
                         packed_words.data() + static_cast<size_t>(r) * static_cast<size_t>(words_per_row),
                         scales_f16.data() + static_cast<size_t>(r) * static_cast<size_t>(groups_per_row),
                         urow);
        }
    };

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 1u;
    const int64_t nt = std::min<int64_t>(rows, static_cast<int64_t>(std::min<unsigned>(hw, 16u)));
    if (nt <= 1 || total_elems < kMinParallelElems) {
        worker(0, rows);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        for (int64_t t = 0; t < nt; ++t) {
            const int64_t r0 = (rows * t) / nt;
            const int64_t r1 = (rows * (t + 1)) / nt;
            threads.emplace_back(worker, r0, r1);
        }
        for (auto& th : threads) th.join();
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
        std::vector<float> frow(static_cast<size_t>(k));
        std::vector<double> blk(static_cast<size_t>(kRotBlock));
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* src = raw_bytes + static_cast<size_t>(r) * row_bytes;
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
                    const uint8_t* p = src + static_cast<size_t>(j) * 4u;
                    const uint32_t bits = static_cast<uint32_t>(p[0]) |
                                          (static_cast<uint32_t>(p[1]) << 8) |
                                          (static_cast<uint32_t>(p[2]) << 16) |
                                          (static_cast<uint32_t>(p[3]) << 24);
                    frow[static_cast<size_t>(j)] = bits_f32(bits);
                }
            }
            if (use_rot) apply_rwht_row(frow.data(), k, signs.data(), blk);
            float amax = 0.0f;
            for (int64_t j = 0; j < k; ++j) {
                const float a = std::fabs(frow[static_cast<size_t>(j)]);
                if (a > amax) amax = a;
            }
            int8_t* qrow = q_out.data() + static_cast<size_t>(r) * static_cast<size_t>(k);
            float raw_scale = amax / 127.0f;
            if (raw_scale < 1e-12f) raw_scale = 1e-12f;
            const uint16_t sc_bits = float_to_f16_bits(raw_scale);
            const float sc = f16_bits_to_float(sc_bits);
            scales_f16[static_cast<size_t>(r)] = sc_bits;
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
    };

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 1u;
    const int64_t nt = std::min<int64_t>(rows, static_cast<int64_t>(std::min<unsigned>(hw, 16u)));
    if (nt <= 1 || total_elems < kMinParallelElems) {
        worker(0, rows);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        for (int64_t t = 0; t < nt; ++t) {
            const int64_t r0 = (rows * t) / nt;
            const int64_t r1 = (rows * (t + 1)) / nt;
            threads.emplace_back(worker, r0, r1);
        }
        for (auto& th : threads) th.join();
    }
    return Status::ok();
}

} // namespace loom
