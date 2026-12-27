#pragma once

// Shared CPU kernel helpers: 64-byte aligned containers and a persistent
// worker pool (calling thread participates as worker 0).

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

} // namespace loom
