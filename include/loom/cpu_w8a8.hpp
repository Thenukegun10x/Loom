#pragma once

// CPU AVX-512 VNNI W8A8 linear kernel (signed INT8 weights, INT8 activations).
//
// Semantics match the gfx1201 W8A8 execution path (core.linear_i8_w8a8@v2):
//   - weights are row-major signed int8 [N, K] with one FP16 scale per output
//     row (per-channel symmetric quant, optional offline RWHT-128 rotation),
//   - optional offline RWHT-128 weight rotation is matched by online activation
//     sign-flip + FWHT-128 + per-token symmetric A8 quantization,
//   - output correction uses the exact integer sum of signed activations,
//   - weight row scale and activation token scale are applied in FP32, output
//     is BF16 [M, N].
//
// The original weight tensor is preserved; pack_cpu_w8a8_weights only repacks
// rows into a 16-output-channel VNNI-friendly blocking layout and biases each
// signed byte by +128 so AVX-512 VNNI dpbusd can run u8 x s8.

#include "loom/cpu_aligned.hpp"
#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>

namespace loom {

struct CpuW8A8Weights {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t n_blocks = 0; // ceil(N / 16)

    // [n_blocks][K/4][16] uint32 words (64 bytes per 16-output x 4-K tile).
    // Each output channel's 4 consecutive signed int8 weights are biased by
    // +128 (byte ^ 0x80) so VNNI dpbusd can multiply unsigned weights by
    // signed activations.
    CpuAlignedWords packed;
    // [n_blocks][16] FP16 weight scales, one per output row (output-minor).
    CpuAlignedHalfs scales;
};

struct CpuW8A8Act {
    using ByteVec = std::vector<int8_t, CpuAlignedAllocator<int8_t, 64>>;
    using FloatVec = std::vector<float, CpuAlignedAllocator<float, 64>>;
    using IntVec = std::vector<int32_t, CpuAlignedAllocator<int32_t, 64>>;
    uint32_t M = 0;
    uint32_t K = 0;
    ByteVec xq;    // [M][K] signed int8
    FloatVec xs;   // [M] per-token FP32 scale
    IntVec xsum;   // [M] exact int32 sum of xq row
    // Scratch for the rotated/quantized row values (reused across calls).
    FloatVec work; // [M][K]
};

// Repack a Loom INT8 row-major weight tensor [N, K] (N*K bytes) + FP16 row
// scales [N] into the CPU VNNI-blocked layout. No requantization is performed.
Status cpu_w8a8_pack_weights(const void* weights_i8_rowmajor,
                             const uint16_t* scales_fp16,
                             uint32_t N, uint32_t K,
                             CpuW8A8Weights& out);

// Online activation prep: BF16 [M, K] -> optional RWHT-128 (rot_block=128),
// per-token symmetric A8 quantization (scale = amax / 127, round-to-even
// clamp to [-127, 127]), and per-row exact integer sum.
Status cpu_w8a8_quantize_act(const uint16_t* x_bf16,
                             uint32_t M, uint32_t K,
                             int32_t rot_block, uint32_t rot_seed,
                             CpuW8A8Act& out,
                             CpuThreadPool* pool = nullptr);

// W8A8 matmul: y[m,n] = bf16(float(sum_k xq[m,k] * wq[n,k]) * xs[m] * ws[n]).
// Output is BF16 [M, N].
Status cpu_w8a8_linear_bf16(const CpuW8A8Weights& w,
                            const CpuW8A8Act& a,
                            uint16_t* y_bf16,
                            CpuThreadPool* pool = nullptr);

} // namespace loom
