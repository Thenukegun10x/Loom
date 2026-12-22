#pragma once

#include "loom/types.hpp"

#include <cstddef>
#include <cstdlib>

#if defined(_WIN32)
#include <malloc.h>
#endif

#if LOOM_HAS_HIP
#include <hip/hip_runtime.h>
#include <chrono>
#endif

namespace loom::detail {

inline void* alloc_cpu_aligned(size_t bytes, size_t alignment) {
    if (bytes == 0) return nullptr;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    const size_t rounded = align_up(bytes, alignment);
    return std::aligned_alloc(alignment, rounded);
#endif
}

inline void free_cpu_aligned(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline Status alloc_hip(size_t bytes, void** out_ptr) {
    *out_ptr = nullptr;
    if (bytes == 0) return Status::ok();
#if LOOM_HAS_HIP
    const hipError_t err = hipMalloc(out_ptr, bytes);
    if (err != hipSuccess) {
        *out_ptr = nullptr;
        return Status::error(StatusCode::OutOfMemory,
                             std::string("hipMalloc failed: ") + hipGetErrorString(err));
    }
    return Status::ok();
#else
    return Status::error(StatusCode::Unsupported, "HIP runtime is disabled in this build");
#endif
}

inline void free_hip(void* ptr) {
    if (!ptr) return;
#if LOOM_HAS_HIP
    (void)hipFree(ptr);
#endif
}

inline void destroy_hip_graph(void*& graph, void*& exec, void*& done_event) {
#if LOOM_HAS_HIP
    if (exec) {
        (void)hipGraphExecDestroy(static_cast<hipGraphExec_t>(exec));
        exec = nullptr;
    }
    if (graph) {
        (void)hipGraphDestroy(static_cast<hipGraph_t>(graph));
        graph = nullptr;
    }
    if (done_event) {
        (void)hipEventDestroy(static_cast<hipEvent_t>(done_event));
        done_event = nullptr;
    }
#else
    graph = nullptr;
    exec = nullptr;
    done_event = nullptr;
#endif
}

#if LOOM_HAS_HIP
inline Status wait_event_bounded(hipEvent_t ev, int timeout_ms) {
    if (!ev) return Status::ok();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const hipError_t q = hipEventQuery(ev);
        if (q == hipSuccess) return Status::ok();
        if (q != hipErrorNotReady) {
            return Status::error(StatusCode::BackendError,
                                 std::string("hipEventQuery failed: ") + hipGetErrorString(q));
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::error(StatusCode::BackendError, "timed out waiting for HIP graph event");
        }
    }
}
#endif

} // namespace loom::detail
