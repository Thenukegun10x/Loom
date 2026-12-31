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

// Options for offline 3-bit sign-magnitude Lloyd-Max packing (LayoutKind::PackedLloyd3NZK = 103).
// Each 32-element K chunk packs into 3 little-endian uint32 words (12 bytes):
//   w0: 2-bit mag index m[0..15]  at bit (i & 3) * 8 + (i >> 2) * 2
//   w1: 2-bit mag index m[16..31] at bit (i & 3) * 8 + ((i - 16) >> 2) * 2
//   w2: 1-bit sign      s[0..31]  at bit (i & 3) * 8 + (i >> 2)  (1 = negative)
// Group scales are non-negative FP8 E4M3FN bytes (0x00 for zero groups, 0x01..0x7E otherwise).
// Codebook holds 4 sorted positive FP32 magnitudes (no forced zero).
struct Lloyd3nzQuantOptions {
    uint32_t group_size = 32;        // Must be 32 or 64.
    uint32_t rot_block = 128;        // 0 = unrotated, 128 = blockwise RWHT-128.
    uint64_t rot_seed = 1337;
    uint32_t ls_iters = 3;           // Per-group least-squares scale refinement iterations.
    uint32_t lloyd_iters = 30;       // 1-D Lloyd-Max iterations for codebook fitting.
    uint32_t max_sample_groups = 2048;
    uint64_t sample_seed = 1234;
};

// Non-negative FP8 E4M3FN helpers (matches RDNA4 cvt_f32_fp8; 0x7F/0xFF NaN excluded).
uint8_t float_to_e4m3fn_pos_byte(float value);
float e4m3fn_byte_to_float(uint8_t byte);

// Fits per-input-channel smoothing diagonal d[j] = clip((mean(x[:,j]^2)/mean)^alpha, 0.05, 20.0)
// rounded to FP16 bits (matching the int3_study smooth_wht convention).
// x_rows is row-major FP32 [n_rows, k].
Status lloyd3nz_fit_smooth_diag(const float* x_rows, int64_t n_rows, int64_t k,
                                float alpha, std::vector<uint16_t>& smooth_f16);

// Quantizes one row-major chunk ([rows, k]) into LLOYD3NZ (PackedLloyd3NZK).
// If smooth_f16 is non-null, multiplies each column j by fp16(smooth_f16[j]) before
// optional RWHT-128 and quantization. Online activations must apply x / d before RWHT-128.
// Outputs (resized exactly):
//   packed_words: [rows, (k / 32) * 3] little-endian uint32 words
//   scales_e4m3:  [rows, k / group_size] non-negative E4M3FN bytes
//   codebook_f32: [4] sorted positive FP32 magnitudes
Status lloyd3nz_quantize_chunk(const void* raw, DType src_dtype, int64_t rows, int64_t k,
                               const Lloyd3nzQuantOptions& opt,
                               const uint16_t* smooth_f16,
                               std::vector<uint32_t>& packed_words,
                               std::vector<uint8_t>& scales_e4m3,
                               std::array<float, 4>& codebook_f32);

// Dequantizes PackedLloyd3NZK back into the transformed basis (i.e. post-smooth, post-RWHT).
Status lloyd3nz_dequantize_chunk(const uint32_t* packed_words,
                                 const uint8_t* scales_e4m3,
                                 const float codebook_f32[4],
                                 int64_t rows, int64_t k, uint32_t group_size,
                                 std::vector<float>& out_f32);

// Applies the matching activation prep: optional x / fp16(smooth_f16[j]), then optional RWHT-128.
Status lloyd3nz_apply_act_prep(const float* x_in, int64_t rows, int64_t k,
                               const uint16_t* smooth_f16,
                               uint32_t rot_block, uint64_t rot_seed,
                               std::vector<float>& x_out);

} // namespace loom
