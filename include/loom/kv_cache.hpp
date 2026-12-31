#pragma once

#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace loom {

// Contiguous VRAM KV-cache manager (lives outside loom_core).
// Allocates one 256B-aligned device slab for all layers plus a small device
// control buffer holding seq_len[1] and pos_ids[max_batch_tokens] so runtime
// steps and HIP Graph replays never allocate memory.
struct KvCacheConfig {
    uint32_t num_layers = 0;
    uint32_t max_seq_len = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    DType dtype = DType::BF16;
    uint32_t max_batch_tokens = 512;
    // Optional per-layer capacity (e.g. sliding-window layers allocate a fixed ring).
    // Empty => every layer uses max_seq_len. Capacity must be in [1, max_seq_len].
    std::vector<uint32_t> layer_max_seq;
    // Optional per-layer ring flag (logical positions wrap modulo capacity).
    // Empty => every layer is non-ring (absolute positions).
    std::vector<uint8_t> layer_ring;
};

class KvCache {
public:
    KvCache() = default;
    ~KvCache();

    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;
    KvCache(KvCache&& other) noexcept;
    KvCache& operator=(KvCache&& other) noexcept;

    static Status create(const KvCacheConfig& cfg, KvCache& out);

    // Prepares contiguous step [start_pos, start_pos + valid_tokens) and pads
    // pos_ids[valid_tokens .. bucket_tokens) with -1 (no-op in core.kv_append@v2).
    // Updates device seq_len[0] = start_pos + valid_tokens asynchronously.
    Status prepare_step(int32_t start_pos, int32_t valid_tokens, int32_t bucket_tokens, void* stream);

    // Writes explicit device pos_ids[0..count) and seq_len[0] = new_seq_len asynchronously
    // (supports non-contiguous speculative / MTP verification slots).
    Status prepare_explicit(const int32_t* host_pos_ids, int32_t count, int32_t new_seq_len, void* stream);

    // Rewinds logical sequence length for speculative rollback or reset.
    Status truncate(int32_t new_seq_len, void* stream);
    Status reset(void* stream) { return truncate(0, stream); }

    void* layer_k(uint32_t layer) const;
    void* layer_v(uint32_t layer) const;
    void* layer_k_scale(uint32_t layer) const;
    void* layer_v_scale(uint32_t layer) const;
    void* seq_len_ptr() const { return seq_len_ptr_; }
    void* pos_ids_ptr() const { return pos_ids_ptr_; }

    uint32_t layer_capacity(uint32_t layer) const;
    bool layer_is_ring(uint32_t layer) const;
    TensorDesc layer_kv_desc(uint32_t layer) const;
    TensorDesc layer_kv_scale_desc(uint32_t layer) const;

    TensorDesc kv_desc() const;
    TensorDesc kv_scale_desc() const;
    bool is_int8() const { return cfg_.dtype == DType::INT8; }
    const KvCacheConfig& config() const { return cfg_; }
    int32_t cursor() const { return cursor_; }
    size_t memory_bytes() const { return total_bytes_; }
    bool is_valid() const { return slab_ptr_ != nullptr; }

private:
    void release();

    KvCacheConfig cfg_{};
    void* slab_ptr_ = nullptr;
    void* seq_len_ptr_ = nullptr;
    void* pos_ids_ptr_ = nullptr;
    void* pinned_ctrl_ = nullptr; // Host pinned staging: [0]=seq_len, [1..]=pos_ids
    size_t layer_stride_bytes_ = 0;
    size_t kv_half_bytes_ = 0;
    size_t kv_scale_half_bytes_ = 0;
    size_t total_bytes_ = 0;
    int32_t cursor_ = 0;
    std::vector<uint32_t> layer_caps_;
    std::vector<uint8_t> layer_ring_;
    std::vector<size_t> layer_offsets_;
    std::vector<size_t> layer_half_bytes_;
    std::vector<size_t> layer_scale_half_bytes_;
};

// Host-side physical VRAM page allocator (NO host RAM offloading).
// Tracks a fixed pool of VRAM page IDs with refcounts for future continuous
// batching and zero-copy prefix sharing.
class KvPagePool {
public:
    KvPagePool() = default;
    KvPagePool(uint32_t total_pages, uint32_t page_size);

    Status allocate(uint32_t count, std::vector<uint32_t>& out_pages);
    Status retain(uint32_t page_id);
    Status release(uint32_t page_id);
    Status release_many(const std::vector<uint32_t>& pages);

    uint32_t refcount(uint32_t page_id) const;
    uint32_t total_pages() const { return total_pages_; }
    uint32_t page_size() const { return page_size_; }
    uint32_t free_pages() const { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t used_pages() const { return total_pages_ - free_pages(); }
    uint32_t pages_needed(uint32_t tokens) const;

private:
    uint32_t total_pages_ = 0;
    uint32_t page_size_ = 0;
    std::vector<uint32_t> free_list_;
    std::vector<uint32_t> refs_;
};

// Logical-to-physical VRAM page table for one sequence.
class KvSequenceTable {
public:
    Status ensure_capacity(KvPagePool& pool, uint32_t target_tokens);
    Status fork_from(const KvSequenceTable& parent, KvPagePool& pool);
    Status truncate(KvPagePool& pool, uint32_t new_seq_len);
    Status release_all(KvPagePool& pool);

    void set_seq_len(uint32_t len) { seq_len_ = len; }
    uint32_t seq_len() const { return seq_len_; }
    const std::vector<uint32_t>& block_table() const { return block_table_; }

private:
    std::vector<uint32_t> block_table_;
    uint32_t seq_len_ = 0;
};

} // namespace loom
