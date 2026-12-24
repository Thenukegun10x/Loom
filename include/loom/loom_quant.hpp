#pragma once

#include "loom/types.hpp"

#include <cstdint>
#include <vector>

namespace loom {

// Options for offline symmetric INT4 packing (LayoutKind::PackedI4NibbleK = 100).
// Nibbles are stored offset-binary u = q + 8 in [0, 15]; 8 contiguous K values
// are interleaved into one little-endian uint32 word:
//   word = u0 | (u4 << 4) | (u1 << 8) | (u5 << 12) | (u2 << 16) | (u6 << 20) | (u3 << 24) | (u7 << 28)
struct Int4QuantOptions {
    uint32_t group_size = 32;   // 0 = per-channel (effective group = K)
    uint32_t rot_block = 128;   // 0 = unrotated, 128 = blockwise RWHT-128
    uint64_t rot_seed = 1337;
    int32_t qmin = -8;
    int32_t qmax = 7;
    bool mse_clip = false;
};

// Converts IEEE binary32 to IEEE binary16 (round-to-nearest-even), returning the
// raw 16-bit pattern. Used for FP16 scales and matches PyTorch `.to(torch.float16)`.
uint16_t float_to_f16_bits(float value);
float f16_bits_to_float(uint16_t bits);

// Quantizes one row-major chunk ([rows, k]) of already loaded source bytes.
// src_dtype must be FP32, FP16, or BF16; source bytes are little-endian.
// When opt.rot_block == 128, the deterministic offline RWHT-128 (sign-folded
// fmix32 + normalized Hadamard) is applied before quantization.
// Outputs (resized exactly):
//   packed_words: [rows, k/8] little-endian uint32 words
//   scales_f16:   [rows, k/eff_g] raw fp16 bit patterns
Status int4_quantize_chunk(const void* raw, DType src_dtype, int64_t rows, int64_t k,
                           const Int4QuantOptions& opt,
                           std::vector<uint32_t>& packed_words,
                           std::vector<uint16_t>& scales_f16);

// Offline symmetric per-channel (per output row) INT8 quantization:
//   scale[row] = fp16(amax(row) / 127), q[row,k] = clamp(round_even(x/scale), -127, 127)
// Stored as row-major int8 [rows, k] plus one FP16 scale per row.
Status int8_quantize_chunk(const void* raw, DType src_dtype, int64_t rows, int64_t k,
                           std::vector<int8_t>& q_out,
                           std::vector<uint16_t>& scales_f16,
                           uint32_t rot_block = 0u, uint64_t rot_seed = 1337u);

// Deterministic fmix32 sign vector (length k) for the offline RWHT rotation:
// sign[i] = -1 if (fmix32(seed ^ (i * 0x9E3779B1)) & 1) else +1.
std::vector<float> int4_rwht_signs(int64_t k, uint64_t seed);

} // namespace loom
