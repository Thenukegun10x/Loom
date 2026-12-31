#include "loom/kv_cache.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>

namespace loom {

namespace {

constexpr size_t kKvAlign = 256u;

Status hip_status(hipError_t e, const char* what) {
    if (e == hipSuccess) return Status::ok();
    return Status::error(StatusCode::BackendError, std::string(what) + ": " + hipGetErrorString(e));
}

} // namespace

KvCache::~KvCache() {
    release();
}

KvCache::KvCache(KvCache&& other) noexcept {
    *this = std::move(other);
}

KvCache& KvCache::operator=(KvCache&& other) noexcept {
    if (this != &other) {
        release();
        cfg_ = other.cfg_;
        slab_ptr_ = other.slab_ptr_;
        seq_len_ptr_ = other.seq_len_ptr_;
        pos_ids_ptr_ = other.pos_ids_ptr_;
        pinned_ctrl_ = other.pinned_ctrl_;
        layer_stride_bytes_ = other.layer_stride_bytes_;
        kv_half_bytes_ = other.kv_half_bytes_;
        kv_scale_half_bytes_ = other.kv_scale_half_bytes_;
        total_bytes_ = other.total_bytes_;
        cursor_ = other.cursor_;
        layer_caps_ = std::move(other.layer_caps_);
        layer_ring_ = std::move(other.layer_ring_);
        layer_offsets_ = std::move(other.layer_offsets_);
        layer_half_bytes_ = std::move(other.layer_half_bytes_);
        layer_scale_half_bytes_ = std::move(other.layer_scale_half_bytes_);

        other.slab_ptr_ = nullptr;
        other.seq_len_ptr_ = nullptr;
        other.pos_ids_ptr_ = nullptr;
        other.pinned_ctrl_ = nullptr;
        other.layer_stride_bytes_ = 0;
        other.kv_half_bytes_ = 0;
        other.kv_scale_half_bytes_ = 0;
        other.total_bytes_ = 0;
        other.cursor_ = 0;
        other.layer_caps_.clear();
        other.layer_ring_.clear();
        other.layer_offsets_.clear();
        other.layer_half_bytes_.clear();
        other.layer_scale_half_bytes_.clear();
    }
    return *this;
}

void KvCache::release() {
    if (slab_ptr_) {
        (void)hipFree(slab_ptr_);
        slab_ptr_ = nullptr;
    }
    if (pinned_ctrl_) {
        (void)hipHostFree(pinned_ctrl_);
        pinned_ctrl_ = nullptr;
    }
    seq_len_ptr_ = nullptr;
    pos_ids_ptr_ = nullptr;
    layer_stride_bytes_ = 0;
    kv_half_bytes_ = 0;
    kv_scale_half_bytes_ = 0;
    total_bytes_ = 0;
    cursor_ = 0;
}

Status KvCache::create(const KvCacheConfig& cfg, KvCache& out) {
    if (cfg.num_layers == 0 || cfg.max_seq_len == 0 || cfg.num_kv_heads == 0 ||
        cfg.head_dim == 0 || cfg.max_batch_tokens == 0) {
        return Status::error(StatusCode::InvalidArg, "KvCacheConfig dimensions must be > 0");
    }
    const size_t elem_bytes = dtype_size_bytes(cfg.dtype);
    if (elem_bytes == 0 || (cfg.dtype != DType::FP32 && cfg.dtype != DType::FP16 &&
                            cfg.dtype != DType::BF16 && cfg.dtype != DType::INT8)) {
        return Status::error(StatusCode::Unsupported, "KvCache supports dense FP32/FP16/BF16 or INT8 (g32 FP16 scales)");
    }
    if (cfg.dtype == DType::INT8 && cfg.head_dim != 128u) {
        return Status::error(StatusCode::Unsupported, "INT8 KvCache currently requires head_dim == 128");
    }

    if (!cfg.layer_max_seq.empty() && cfg.layer_max_seq.size() != cfg.num_layers) {
        return Status::error(StatusCode::InvalidArg, "KvCacheConfig.layer_max_seq size must match num_layers");
    }
    if (!cfg.layer_ring.empty() && cfg.layer_ring.size() != cfg.num_layers) {
        return Status::error(StatusCode::InvalidArg, "KvCacheConfig.layer_ring size must match num_layers");
    }

    std::vector<uint32_t> layer_caps(static_cast<size_t>(cfg.num_layers), cfg.max_seq_len);
    std::vector<uint8_t> layer_ring(static_cast<size_t>(cfg.num_layers), 0u);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        if (!cfg.layer_max_seq.empty()) {
            const uint32_t cap = cfg.layer_max_seq[l];
            if (cap == 0 || cap > cfg.max_seq_len) {
                return Status::error(StatusCode::InvalidArg, "KvCacheConfig.layer_max_seq out of range");
            }
            layer_caps[l] = cap;
        }
        if (!cfg.layer_ring.empty()) layer_ring[l] = cfg.layer_ring[l] ? 1u : 0u;
    }

    // Persistent INT8 g32_fp16 layout: 4 FP16 scales (8 B) per [pos, hkv, 128] row.
    std::vector<size_t> layer_offsets(static_cast<size_t>(cfg.num_layers), 0u);
    std::vector<size_t> layer_half_bytes(static_cast<size_t>(cfg.num_layers), 0u);
    std::vector<size_t> layer_scale_half_bytes(static_cast<size_t>(cfg.num_layers), 0u);
    size_t kv_total = 0;
    size_t layer_stride = 0;
    size_t half_bytes = 0;
    size_t scale_half_bytes = 0;
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const size_t elems_per_half = static_cast<size_t>(layer_caps[l]) *
                                      static_cast<size_t>(cfg.num_kv_heads) *
                                      static_cast<size_t>(cfg.head_dim);
        const size_t hb = align_up(elems_per_half * elem_bytes, kKvAlign);
        const size_t shb = (cfg.dtype == DType::INT8)
            ? align_up(static_cast<size_t>(layer_caps[l]) * static_cast<size_t>(cfg.num_kv_heads) *
                           4u * sizeof(uint16_t), kKvAlign)
            : 0u;
        const size_t ls = (hb + shb) * 2u;
        layer_offsets[l] = kv_total;
        layer_half_bytes[l] = hb;
        layer_scale_half_bytes[l] = shb;
        kv_total += ls;
        if (l == 0) {
            layer_stride = ls;
            half_bytes = hb;
            scale_half_bytes = shb;
        }
    }
    const size_t pos_bytes = align_up(static_cast<size_t>(cfg.max_batch_tokens) * sizeof(int32_t), kKvAlign);
    const size_t ctrl_bytes = kKvAlign + pos_bytes;
    const size_t total = kv_total + ctrl_bytes;

    void* slab = nullptr;
    if (Status st = hip_status(hipMalloc(&slab, total), "KvCache hipMalloc"); !st) {
        return st;
    }
    void* pinned = nullptr;
    if (Status st = hip_status(hipHostMalloc(&pinned, ctrl_bytes, 0), "KvCache hipHostMalloc"); !st) {
        (void)hipFree(slab);
        return st;
    }
    std::memset(pinned, 0, ctrl_bytes);

    KvCache cache;
    cache.cfg_ = cfg;
    cache.slab_ptr_ = slab;
    cache.pinned_ctrl_ = pinned;
    auto* bytes = static_cast<uint8_t*>(slab);
    cache.seq_len_ptr_ = bytes + kv_total;
    cache.pos_ids_ptr_ = bytes + kv_total + kKvAlign;
    cache.kv_half_bytes_ = half_bytes;
    cache.kv_scale_half_bytes_ = scale_half_bytes;
    cache.layer_stride_bytes_ = layer_stride;
    cache.total_bytes_ = total;
    cache.cursor_ = 0;
    cache.layer_caps_ = std::move(layer_caps);
    cache.layer_ring_ = std::move(layer_ring);
    cache.layer_offsets_ = std::move(layer_offsets);
    cache.layer_half_bytes_ = std::move(layer_half_bytes);
    cache.layer_scale_half_bytes_ = std::move(layer_scale_half_bytes);

    if (Status st = hip_status(hipMemset(cache.seq_len_ptr_, 0, sizeof(int32_t)), "KvCache init seq_len"); !st) {
        return st;
    }
    out = std::move(cache);
    return Status::ok();
}

void* KvCache::layer_k(uint32_t layer) const {
    if (!slab_ptr_ || layer >= cfg_.num_layers) return nullptr;
    return static_cast<uint8_t*>(slab_ptr_) + layer_offsets_[layer];
}

void* KvCache::layer_v(uint32_t layer) const {
    if (!slab_ptr_ || layer >= cfg_.num_layers) return nullptr;
    return static_cast<uint8_t*>(slab_ptr_) + layer_offsets_[layer] + layer_half_bytes_[layer];
}

void* KvCache::layer_k_scale(uint32_t layer) const {
    if (!slab_ptr_ || !is_int8() || layer >= cfg_.num_layers) return nullptr;
    return static_cast<uint8_t*>(slab_ptr_) + layer_offsets_[layer] + layer_half_bytes_[layer] * 2u;
}

void* KvCache::layer_v_scale(uint32_t layer) const {
    if (!slab_ptr_ || !is_int8() || layer >= cfg_.num_layers) return nullptr;
    return static_cast<uint8_t*>(slab_ptr_) + layer_offsets_[layer] + layer_half_bytes_[layer] * 2u +
           layer_scale_half_bytes_[layer];
}

uint32_t KvCache::layer_capacity(uint32_t layer) const {
    if (layer >= layer_caps_.size()) return 0u;
    return layer_caps_[layer];
}

bool KvCache::layer_is_ring(uint32_t layer) const {
    if (layer >= layer_ring_.size()) return false;
    return layer_ring_[layer] != 0u;
}

TensorDesc KvCache::layer_kv_desc(uint32_t layer) const {
    const uint32_t cap = (layer < layer_caps_.size()) ? layer_caps_[layer] : cfg_.max_seq_len;
    return TensorDesc::make_dense(
        cfg_.dtype,
        {static_cast<int64_t>(cap),
         static_cast<int64_t>(cfg_.num_kv_heads),
         static_cast<int64_t>(cfg_.head_dim)});
}

TensorDesc KvCache::layer_kv_scale_desc(uint32_t layer) const {
    const uint32_t cap = (layer < layer_caps_.size()) ? layer_caps_[layer] : cfg_.max_seq_len;
    return TensorDesc::make_dense(
        DType::FP16,
        {static_cast<int64_t>(cap),
         static_cast<int64_t>(cfg_.num_kv_heads),
         4});
}

TensorDesc KvCache::kv_desc() const {
    return TensorDesc::make_dense(
        cfg_.dtype,
        {static_cast<int64_t>(cfg_.max_seq_len),
         static_cast<int64_t>(cfg_.num_kv_heads),
         static_cast<int64_t>(cfg_.head_dim)});
}

TensorDesc KvCache::kv_scale_desc() const {
    return TensorDesc::make_dense(
        DType::FP16,
        {static_cast<int64_t>(cfg_.max_seq_len),
         static_cast<int64_t>(cfg_.num_kv_heads),
         4});
}

Status KvCache::prepare_step(int32_t start_pos, int32_t valid_tokens, int32_t bucket_tokens, void* stream) {
    if (!is_valid()) return Status::error(StatusCode::InvalidArg, "KvCache not initialized");
    if (start_pos < 0 || valid_tokens < 0 || bucket_tokens < valid_tokens) {
        return Status::error(StatusCode::InvalidArg, "KvCache::prepare_step invalid range");
    }
    if (static_cast<uint32_t>(bucket_tokens) > cfg_.max_batch_tokens) {
        return Status::error(StatusCode::InvalidArg, "KvCache::prepare_step bucket_tokens exceeds max_batch_tokens");
    }
    if (static_cast<uint32_t>(start_pos + valid_tokens) > cfg_.max_seq_len) {
        return Status::error(StatusCode::OutOfMemory, "KvCache::prepare_step exceeds max_seq_len");
    }

    auto* ctrl = static_cast<int32_t*>(pinned_ctrl_);
    const int32_t new_seq = start_pos + valid_tokens;
    ctrl[0] = new_seq;
    for (int32_t i = 0; i < valid_tokens; ++i) {
        ctrl[1 + i] = start_pos + i;
    }
    for (int32_t i = valid_tokens; i < bucket_tokens; ++i) {
        ctrl[1 + i] = -1; // Masked no-op inside core.kv_append@v2.
    }

    auto s = static_cast<hipStream_t>(stream);
    if (Status st = hip_status(hipMemcpyAsync(seq_len_ptr_, ctrl, sizeof(int32_t), hipMemcpyHostToDevice, s),
                               "KvCache copy seq_len"); !st) {
        return st;
    }
    if (bucket_tokens > 0) {
        if (Status st = hip_status(hipMemcpyAsync(pos_ids_ptr_, ctrl + 1,
                                                  static_cast<size_t>(bucket_tokens) * sizeof(int32_t),
                                                  hipMemcpyHostToDevice, s),
                                   "KvCache copy pos_ids"); !st) {
            return st;
        }
    }
    cursor_ = new_seq;
    return Status::ok();
}

Status KvCache::prepare_explicit(const int32_t* host_pos_ids, int32_t count, int32_t new_seq_len, void* stream) {
    if (!is_valid()) return Status::error(StatusCode::InvalidArg, "KvCache not initialized");
    if (count < 0 || static_cast<uint32_t>(count) > cfg_.max_batch_tokens) {
        return Status::error(StatusCode::InvalidArg, "KvCache::prepare_explicit invalid count");
    }
    if (new_seq_len < 0 || static_cast<uint32_t>(new_seq_len) > cfg_.max_seq_len) {
        return Status::error(StatusCode::OutOfMemory, "KvCache::prepare_explicit new_seq_len out of range");
    }
    if (count > 0 && !host_pos_ids) {
        return Status::error(StatusCode::InvalidArg, "KvCache::prepare_explicit null pos_ids");
    }

    auto* ctrl = static_cast<int32_t*>(pinned_ctrl_);
    ctrl[0] = new_seq_len;
    if (count > 0) {
        std::memcpy(ctrl + 1, host_pos_ids, static_cast<size_t>(count) * sizeof(int32_t));
    }

    auto s = static_cast<hipStream_t>(stream);
    if (Status st = hip_status(hipMemcpyAsync(seq_len_ptr_, ctrl, sizeof(int32_t), hipMemcpyHostToDevice, s),
                               "KvCache copy seq_len"); !st) {
        return st;
    }
    if (count > 0) {
        if (Status st = hip_status(hipMemcpyAsync(pos_ids_ptr_, ctrl + 1,
                                                  static_cast<size_t>(count) * sizeof(int32_t),
                                                  hipMemcpyHostToDevice, s),
                                   "KvCache copy pos_ids"); !st) {
            return st;
        }
    }
    cursor_ = new_seq_len;
    return Status::ok();
}

Status KvCache::truncate(int32_t new_seq_len, void* stream) {
    if (!is_valid()) return Status::error(StatusCode::InvalidArg, "KvCache not initialized");
    if (new_seq_len < 0 || static_cast<uint32_t>(new_seq_len) > cfg_.max_seq_len) {
        return Status::error(StatusCode::InvalidArg, "KvCache::truncate invalid length");
    }
    auto* ctrl = static_cast<int32_t*>(pinned_ctrl_);
    ctrl[0] = new_seq_len;
    if (Status st = hip_status(hipMemcpyAsync(seq_len_ptr_, ctrl, sizeof(int32_t),
                                              hipMemcpyHostToDevice, static_cast<hipStream_t>(stream)),
                               "KvCache truncate seq_len"); !st) {
        return st;
    }
    cursor_ = new_seq_len;
    return Status::ok();
}

// ---------------- KvPagePool ----------------

KvPagePool::KvPagePool(uint32_t total_pages, uint32_t page_size)
    : total_pages_(total_pages), page_size_(page_size), refs_(total_pages, 0u) {
    free_list_.reserve(total_pages);
    // Push reverse order so lowest page IDs are allocated first (deterministic).
    for (uint32_t i = total_pages; i > 0; --i) {
        free_list_.push_back(i - 1u);
    }
}

uint32_t KvPagePool::pages_needed(uint32_t tokens) const {
    if (page_size_ == 0 || tokens == 0) return 0u;
    return (tokens + page_size_ - 1u) / page_size_;
}

Status KvPagePool::allocate(uint32_t count, std::vector<uint32_t>& out_pages) {
    if (count > free_list_.size()) {
        return Status::error(StatusCode::OutOfMemory, "KvPagePool exhausted");
    }
    out_pages.reserve(out_pages.size() + count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pid = free_list_.back();
        free_list_.pop_back();
        refs_[pid] = 1u;
        out_pages.push_back(pid);
    }
    return Status::ok();
}

Status KvPagePool::retain(uint32_t page_id) {
    if (page_id >= total_pages_ || refs_[page_id] == 0u) {
        return Status::error(StatusCode::InvalidArg, "KvPagePool::retain invalid or free page");
    }
    ++refs_[page_id];
    return Status::ok();
}

Status KvPagePool::release(uint32_t page_id) {
    if (page_id >= total_pages_ || refs_[page_id] == 0u) {
        return Status::error(StatusCode::InvalidArg, "KvPagePool::release double-free or invalid page");
    }
    if (--refs_[page_id] == 0u) {
        free_list_.push_back(page_id);
    }
    return Status::ok();
}

Status KvPagePool::release_many(const std::vector<uint32_t>& pages) {
    for (uint32_t pid : pages) {
        if (Status st = release(pid); !st) return st;
    }
    return Status::ok();
}

uint32_t KvPagePool::refcount(uint32_t page_id) const {
    if (page_id >= total_pages_) return 0u;
    return refs_[page_id];
}

// ---------------- KvSequenceTable ----------------

Status KvSequenceTable::ensure_capacity(KvPagePool& pool, uint32_t target_tokens) {
    if (pool.page_size() == 0) {
        return Status::error(StatusCode::InvalidArg, "KvPagePool page_size must be > 0");
    }
    const uint32_t need = pool.pages_needed(target_tokens);
    if (need <= block_table_.size()) return Status::ok();
    const uint32_t extra = need - static_cast<uint32_t>(block_table_.size());
    return pool.allocate(extra, block_table_);
}

Status KvSequenceTable::fork_from(const KvSequenceTable& parent, KvPagePool& pool) {
    if (Status st = release_all(pool); !st) return st;
    block_table_ = parent.block_table_;
    seq_len_ = parent.seq_len_;
    for (size_t i = 0; i < block_table_.size(); ++i) {
        if (Status st = pool.retain(block_table_[i]); !st) {
            for (size_t j = 0; j < i; ++j) (void)pool.release(block_table_[j]);
            block_table_.clear();
            seq_len_ = 0;
            return st;
        }
    }
    return Status::ok();
}

Status KvSequenceTable::truncate(KvPagePool& pool, uint32_t new_seq_len) {
    if (new_seq_len > seq_len_) {
        return Status::error(StatusCode::InvalidArg, "KvSequenceTable::truncate cannot grow");
    }
    const uint32_t keep = pool.pages_needed(new_seq_len);
    while (block_table_.size() > keep) {
        const uint32_t pid = block_table_.back();
        block_table_.pop_back();
        if (Status st = pool.release(pid); !st) return st;
    }
    seq_len_ = new_seq_len;
    return Status::ok();
}

Status KvSequenceTable::release_all(KvPagePool& pool) {
    Status st = pool.release_many(block_table_);
    block_table_.clear();
    seq_len_ = 0;
    return st;
}

} // namespace loom
