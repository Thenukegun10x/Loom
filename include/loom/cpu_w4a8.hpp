#pragma once

// CPU AVX-512 VNNI W4A8 linear kernel (INT4 offset-binary weights, INT8 activations).
//
// Semantics match the gfx1201 W4A8 execution path:
//   - weights are LayoutKind::PackedI4NibbleK (q in [-8,7], nibble u = q + 8),
//   - optional offline RWHT-128 weight rotation is matched by online activation
//     sign-flip + FWHT-128 + symmetric per-group A8 quantization,
//   - output correction uses the exact integer sum of signed activations,
//   - weight/activation FP16-FP32 scales are applied per weight/activation group.
//
// The GPU nibble storage is preserved bit-for-bit; pack_cpu_w4a8_weights only
// repacks the words into a 16-output-channel VNNI-friendly blocking layout.

#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <vector>

namespace loom {

template <class T, size_t Alignment>
struct CpuAlignedAllocator {
    using value_type = T;
    template <class U>
    struct rebind {
        using other = CpuAlignedAllocator<U, Alignment>;
    };
    CpuAlignedAllocator() noexcept = default;
    template <class U>
    CpuAlignedAllocator(const CpuAlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(Alignment)));
    }
    void deallocate(T* p, std::size_t) noexcept {
        ::operator delete(p, std::align_val_t(Alignment));
    }
    template <class U>
    bool operator==(const CpuAlignedAllocator<U, Alignment>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const CpuAlignedAllocator<U, Alignment>&) const noexcept { return false; }
};

using CpuAlignedWords = std::vector<uint32_t, CpuAlignedAllocator<uint32_t, 64>>;
using CpuAlignedHalfs = std::vector<uint16_t, CpuAlignedAllocator<uint16_t, 64>>;

// Persistent worker pool. The calling thread participates as worker 0; the
// remaining nthreads-1 workers stay alive between calls to avoid per-linear
// thread creation latency.
class CpuThreadPool {
public:
    explicit CpuThreadPool(int nthreads, bool pin_physical_cores = false);
    ~CpuThreadPool();

    CpuThreadPool(const CpuThreadPool&) = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;

    int thread_count() const;
    void parallel_for(int ntasks, const std::function<void(int, int)>& fn);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct CpuW4A8Weights {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t group_size = 0; // weight scale group size along K
    uint32_t n_blocks = 0;   // ceil(N / 16)
    uint32_t groups = 0;     // K / group_size

    // [n_blocks][K/8][16] uint32 words, 64 bytes per 16-output x 8-K tile.
    CpuAlignedWords packed;
    // [n_blocks][groups][16] FP16 weight scales (output-minor).
    CpuAlignedHalfs scales;
};

struct CpuW4A8Act {
    using ByteVec = std::vector<int8_t, CpuAlignedAllocator<int8_t, 64>>;
    using FloatVec = std::vector<float, CpuAlignedAllocator<float, 64>>;
    using IntVec = std::vector<int32_t, CpuAlignedAllocator<int32_t, 64>>;
    uint32_t M = 0;
    uint32_t K = 0;
    uint32_t act_group = 0; // effective activation group size
    uint32_t sum_group = 0; // activation sum / weight-offset correction group
    ByteVec xq;            // [M][K]
    FloatVec xs;           // [M][K/act_group]
    IntVec xsum;           // [M][K/sum_group]
    // Scratch for the rotated/quanted row values (reused across calls).
    FloatVec work;         // [M][K]
};

// Repack a Loom PackedI4NibbleK weight tensor [N,K] (N*K/2 bytes, rows of
// K/8 little-endian uint32 words) + FP16 scales [N,K/group_size] into the CPU
// VNNI-blocked layout. No requantization is performed.
Status cpu_w4a8_pack_weights(const void* packed_i4_nibble_k,
                             const uint16_t* scales_fp16,
                             uint32_t N, uint32_t K, uint32_t group_size,
                             CpuW4A8Weights& out);

// Online activation prep: BF16 [M,K] -> optional RWHT-128 (rot_block=128),
// per-group symmetric A8 quant, and per-sum-group integer sums.
// act_group=0 means K. sum_group is normally min(weight_group_size, act_group).
Status cpu_w4a8_quantize_act(const uint16_t* x_bf16,
                             uint32_t M, uint32_t K,
                             uint32_t act_group, uint32_t sum_group,
                             int32_t rot_block, uint32_t rot_seed,
                             CpuW4A8Act& out,
                             CpuThreadPool* pool = nullptr);

// W4A8 matmul: y[m,n] = sum_k dequant(xq[m,k], xs[m,g]) *
//                                   dequant(wq[n,k], ws[n,g])
// Output is BF16 [M,N].
Status cpu_w4a8_linear_bf16(const CpuW4A8Weights& w,
                            const CpuW4A8Act& a,
                            uint16_t* y_bf16,
                            CpuThreadPool* pool = nullptr);

} // namespace loom
