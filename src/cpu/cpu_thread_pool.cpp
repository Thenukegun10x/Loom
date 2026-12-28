#include "loom/cpu_aligned.hpp"

#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#endif

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace loom {

struct CpuThreadPool::Impl {
    explicit Impl(int n, bool pin) : nthreads(n), pin_physical(pin) {
        if (nthreads < 1) nthreads = 1;
        if (nthreads > 64) nthreads = 64;
        if (pin_physical) resolve_affinity();
        if (pin_physical && !affinity_masks.empty()) {
#ifdef _WIN32
            SetThreadAffinityMask(GetCurrentThread(),
                                  static_cast<DWORD_PTR>(affinity_masks[0]));
#endif
        }
        for (int i = 1; i < nthreads; ++i) {
            workers.emplace_back([this, i] { worker_main(i); });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& t : workers) t.join();
    }

    void resolve_affinity() {
#ifdef _WIN32
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len == 0) return;
        std::vector<unsigned char> buf(len);
        if (!GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            return;
        }
        size_t off = 0;
        while (off < len) {
            auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                buf.data() + off);
            if (p->Relationship == RelationProcessorCore) {
                const ULONG_PTR mask = p->Processor.GroupMask[0].Mask;
                for (int b = 0; b < 64; ++b) {
                    if (mask & (static_cast<ULONG_PTR>(1) << b)) {
                        affinity_masks.push_back(static_cast<uint64_t>(b));
                        break;
                    }
                }
            }
            off += p->Size;
        }
#endif
    }

    void apply_affinity(int tid) {
#ifdef _WIN32
        if (pin_physical && !affinity_masks.empty() &&
            tid < static_cast<int>(affinity_masks.size())) {
            SetThreadAffinityMask(
                GetCurrentThread(),
                static_cast<DWORD_PTR>(1ull << affinity_masks[static_cast<size_t>(tid)]));
        }
#else
        (void)tid;
#endif
    }

    void worker_main(int tid) {
        apply_affinity(tid);
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = seen;
            for (int spin = 0; spin < 4000; ++spin) {
                g = gen.load(std::memory_order_acquire);
                if (g != seen) break;
                _mm_pause_();
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] {
                    return stop || gen.load(std::memory_order_acquire) != seen;
                });
                if (stop) return;
                g = gen.load(std::memory_order_acquire);
            }
            seen = g;
            if (stop) return;
            if (tid < nt_active) fn(tid, nt_active);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == nt_active - 1) {
                std::lock_guard<std::mutex> lk(mu);
                done_cv.notify_all();
            }
        }
    }

    static inline void _mm_pause_() {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
        _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        __builtin_ia32_pause();
#endif
    }

    void parallel_for(int ntasks, const std::function<void(int, int)>& f) {
        if (ntasks <= 0) return;
        if (nthreads <= 1 || ntasks == 1) {
            f(0, ntasks);
            return;
        }
        const int nt = nthreads < ntasks ? nthreads : ntasks;
        fn = [&](int tid, int active) {
            const int a = static_cast<int>((static_cast<long long>(ntasks) * tid) / active);
            const int b = static_cast<int>((static_cast<long long>(ntasks) * (tid + 1)) / active);
            if (a < b) f(a, b);
        };
        {
            std::lock_guard<std::mutex> lk(mu);
            done.store(0, std::memory_order_relaxed);
            nt_active = nt;
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        fn(0, nt);
        const int want = nt - 1;
        for (int spin = 0; spin < 2000000; ++spin) {
            if (done.load(std::memory_order_acquire) == want) break;
            _mm_pause_();
        }
        if (done.load(std::memory_order_acquire) != want) {
            std::unique_lock<std::mutex> lk(mu);
            done_cv.wait(lk, [&] {
                return done.load(std::memory_order_acquire) == want;
            });
        }
        fn = nullptr;
    }

    int nthreads = 1;
    bool pin_physical = false;
    std::vector<uint64_t> affinity_masks;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    int nt_active = 0;
    bool stop = false;
    std::function<void(int, int)> fn;
};

CpuThreadPool::CpuThreadPool(int nthreads, bool pin_physical_cores)
    : impl_(std::make_unique<Impl>(nthreads, pin_physical_cores)) {}

CpuThreadPool::~CpuThreadPool() = default;

int CpuThreadPool::thread_count() const { return impl_->nthreads; }

void CpuThreadPool::parallel_for(int ntasks, const std::function<void(int, int)>& fn) {
    impl_->parallel_for(ntasks, fn);
}

} // namespace loom
