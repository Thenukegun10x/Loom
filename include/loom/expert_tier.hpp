#pragma once

#include "loom/loom_container.hpp"
#include "loom/tier_policy.hpp"
#include "loom/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace loom {
class CpuThreadPool;

// Identifies one of the tensors belonging to a stacked MoE layer
// (4 planes for Inkling INT8, 6 for INT4_SYM_G, 9 or 12 for LLOYD3NZ).
enum class MoETensorKind : uint8_t {
    GateW = 0,
    GateS = 1,
    UpW = 2,
    UpS = 3,
    DownW = 4,
    DownS = 5,
    GateCB = 6,
    UpCB = 7,
    DownCB = 8,
    GateSmooth = 9,
    UpSmooth = 10,
    DownSmooth = 11,
    Count = 12,
};

struct ExpertTierConfig {
    double cache_budget_gb = 0.0;        // Total VRAM budget for per-layer LRU (+ optional scratch) pool (decimal GB)
    uint32_t scratch_slots = 0u;         // 0 = pure LRU (all slots cached, zero double-DMA); >0 reserves stateless scratch
    uint32_t promote_window = 64u;       // Repeat-miss promotion window (tokens per layer) when scratch_slots > 0
    int32_t les_k = -1;                  // -1 = auto (default 16 when offloaded), 0 = off, >0 = explicit top-K (max 32)
    uint32_t les_max_copy = 0u;          // 0 = auto (startup BW/shadow probe + online precision guard), >0 = fixed cap
    int32_t gpu_paging = -1;             // -1 = auto (single HIP graph via mapped pinned RAM), 0 = off, 1 = force on
    bool cpu_miss = false;               // Compute missed Inkling L20+ INT8 experts on CPU (zero-copy row-major vpdpbusd)
    int32_t cpu_miss_threads = 0;        // 0 = auto
    bool allocate_full_stage = false;    // Allocate one full-layer staging buffer for prefill / sparse verify
    double max_pinned_ram_frac = 0.45;   // Windows WDDM safety roof on single pinned host arena
};

struct ExpertTierStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t cold_misses = 0;
    uint64_t promotions = 0;
    uint64_t scratch_stages = 0;
    uint64_t evictions = 0;
    uint64_t bytes_h2d = 0;              // Decode + sparse-verify PCIe H2D bytes (demand + LES prefetch)
    uint64_t stage_bytes_h2d = 0;        // Full-layer staging PCIe H2D bytes (prefill)
    double dma_enqueue_ms = 0.0;         // CPU enqueue time only (not async DMA wall time)
    uint64_t full_stage_calls = 0;
    double full_stage_enqueue_ms = 0.0;  // CPU enqueue time only
    uint64_t verify_calls = 0;
    uint64_t verify_hits = 0;
    uint64_t verify_misses = 0;
    uint32_t max_verify_unique = 0;
    uint64_t verify_h2d_bytes = 0;
    uint64_t verify_d2d_bytes = 0;
    uint64_t pref_issued = 0;            // LES speculative experts queued for H2D
    uint64_t pref_hits = 0;              // LES prefetched experts actually selected by layer L+1
    uint64_t pref_h2d_bytes = 0;
    double bw_h2d_gbps = 0.0;
    double est_shadow_ms = 0.0;
    uint32_t les_active_cap = 0;
    uint32_t les_cap_ceiling = 0;
    bool les_auto_tune = false;
    bool gpu_paging = false;
    uint64_t gpu_dup_reuses = 0;
    bool cpu_miss = false;
    uint64_t cpu_miss_calls = 0;
    uint64_t cpu_miss_experts = 0;
    uint64_t cpu_miss_hits = 0;
    double cpu_miss_ms = 0.0;
    size_t host_pinned_bytes = 0;
    size_t cache_vram_bytes = 0;
    size_t stage_vram_bytes = 0;
    uint32_t n_moe_layers = 0;
    uint32_t n_experts = 0;
    uint32_t n_perm = 0;
    uint32_t n_scratch = 0;
    uint32_t n_total = 0;
};

// Manages pinned host backing storage (contiguously packed per expert),
// per-layer VRAM LRU + non-evicting scratch slots, and a reusable full-layer
// VRAM staging buffer for chunked prefill / multi-token verify.
//
// No HIP headers are exposed here so non-HIP callers remain backend-free.
class ExpertTier {
public:
    ExpertTier();
    ~ExpertTier();
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    // Returns true if `name` is one of the offloaded routed-expert tensors for
    // an INT4 stacked MoE layer (model.layers.L.mlp.experts.{gate,up,down}_proj.weight{.scales})
    // or Inkling-2-Mini L20+ INT8 experts (model.llm.layers.L.mlp.experts.{w13,w2}_weight{_scale}).
    static bool is_routed_expert_tensor(std::string_view name);
    static bool is_inkling_offload_tensor(std::string_view name, uint32_t nvfp4_layer_end);
    uint32_t n_planes() const { return n_planes_; }

    // Initializes the pinned host slab directly from `container`'s .loom file
    // (repacking each expert's 6 planes contiguously), allocates the per-layer
    // VRAM slot pools + optional full-layer prefill/verify staging buffer, and
    // pre-warms slot 0..min(n_perm, n_experts)-1 on each layer.
    Status init(const LoomContainer& container, const ModelConfig& cfg,
                const ExpertTierConfig& tier_cfg, void* compute_stream);

    void release();

    bool active() const { return active_; }
    bool has_full_stage() const { return stage_base_ != nullptr; }
    size_t vram_pool_bytes() const { return vram_pool_bytes_; }
    // Largest expert-group width that fits all planes inside vram_pool_ / n_bufs (256B-aligned per plane).
    uint32_t max_group_experts(uint32_t n_bufs = 1u) const;
    bool gpu_paging() const { return gpu_paging_; }
    bool cpu_miss() const { return cpu_miss_; }
    void* cpu_miss_out_dev_ptr(uint32_t moe_idx) const;
    // M=1 CPU missed-expert overlap hooks (Inkling L20+ INT8 zero-copy row-major):
    //   1. stage_cpu_miss_ptrs(mi, ids_dev, w_dev, m, top_k) called after moe_topk_route
    //   2. launch_cpu_miss(mi, act_bf16_dev, compute_stream) called before act_rwht_quant_a8
    //   3. finish_cpu_miss(mi, compute_stream) called before core.add(gpu_out, cpu_out)
    void stage_cpu_miss_ptrs(uint32_t moe_idx, void* topk_ids_dev, void* topk_w_dev,
                             int64_t m, int64_t top_k);
    Status launch_cpu_miss(uint32_t moe_idx, void* act_bf16_dev, void* compute_stream);
    Status finish_cpu_miss(uint32_t moe_idx, void* compute_stream);
    uint32_t gpu_page_splits() const { return gpu_page_splits_; }
    void* host_layer_dev_ptr(uint32_t moe_idx) const;
    void* vram_layer_ptr(uint32_t moe_idx) const;
    void* h2p_meta_ptr(uint32_t moe_idx) const;
    void* page_state_ptr(uint32_t moe_idx) const;
    size_t page_state_ints() const { return state_stride_ints_; }
    size_t host_layer_u4(uint32_t moe_idx) const;
    size_t vram_layer_u4(uint32_t moe_idx) const;

    // Experimental single-graph idle-bus online_sgd LES prototype (LOOM_LES_PROTO=<pf_k>).
    bool les_proto_active() const { return les_proto_pf_k_ > 0u; }
    uint32_t les_proto_pf_k() const { return les_proto_pf_k_; }
    void* les_proto_pf_meta_dev_ptr(uint32_t moe_idx) const;
    size_t les_proto_pf_meta_ints() const { return les_proto_pf_meta_stride_; }
    void* les_proto_seq_dev_ptr() const { return d_les_seq_; }
    void* les_proto_doorbell_dev_ptr() const { return d_les_doorbell_; }
    void* les_proto_tap_rl_dev_ptr() const { return d_les_tap_rl_; }
    void* les_proto_snap_ids_dev_ptr() const { return d_les_snap_ids_; }
    void* les_proto_snap_loc_dev_ptr() const { return d_les_snap_loc_; }
    void* les_proto_sink_dev_ptr(uint32_t slot) const;
    void begin_les_proto_step();

    // Ensures device LRU tables reflect the latest CPU policy state before
    // launching a GPU-paged graph (`moe_page_remap`). Zero-cost when clean.
    Status prepare_gpu_paging(void* compute_stream);
    // Pulls device LRU tables and counters back to CPU (only runs when dirty).
    Status sync_gpu_to_policy(void* compute_stream);

    // Layer index helper: maps model layer `l` -> compact MoE index [0, n_moe_layers).
    int32_t moe_index(uint32_t model_layer) const;
    bool has_contiguous_next_moe(uint32_t moe_idx) const;
    uint32_t les_k() const { return les_k_; }
    void* les_pred_dev_ptr(uint32_t target_moe_idx) const;

    // Async LES hook (called right after the speculative pred moe_topk_route node
    // on layer L before real moe_topk_route on layer L). Enqueues D2H into
    // `h_pred_pin_` without syncing so the immediately following prepare_and_remap(L)
    // observes both real and predicted IDs with a single sync and no arena aliasing.
    Status enqueue_les_pred_copy(uint32_t target_moe_idx, void* pred_ids_dev,
                                 int64_t m, int64_t pred_k, void* compute_stream);

    // Tensor descriptor & device pointer for binding into decoder graphs.
    // When `full_stage == true`, dims[0] == n_experts (reusable staging buffer).
    // When `full_stage == false`, dims[0] == n_total (per-layer LRU + scratch pool).
    TensorDesc tensor_desc(uint32_t moe_idx, MoETensorKind kind, bool full_stage) const;
    void* device_ptr(uint32_t moe_idx, MoETensorKind kind, bool full_stage) const;

    // Decode path hook (called immediately after moe_topk_route for `moe_idx`):
    //   1. Copies `topk_ids` ([m, top_k] int32) to pinned host.
    //   2. Resolves unique experts via LRU + non-evicting scratch policy.
    //   3. Issues async H2D DMAs on `copy_stream` for missed experts and makes
    //      `compute_stream` wait on `copy_done_ev`.
    //   4. Writes remapped `slot_ids` back into `topk_ids_dev` in-place.
    Status prepare_and_remap(uint32_t moe_idx, void* topk_ids_dev,
                             int64_t m, int64_t top_k, void* compute_stream);

    // Prefill path hook: streams all `n_experts` of `moe_idx` into the reusable
    // full-layer VRAM staging buffer on `compute_stream`.
    Status stage_full_layer(uint32_t moe_idx, void* compute_stream);
    // Streams experts [e_beg, e_beg + e_cnt) of `moe_idx` directly into `vram_pool_`
    // (zero extra stage VRAM), writing each plane's device pointer into `out_ptrs`.
    // Caller must call `invalidate_vram_cache()` once prefill finishes before decode.
    Status stage_expert_group(uint32_t moe_idx, uint32_t e_beg, uint32_t e_cnt,
                              void* compute_stream, void** out_ptrs, size_t max_planes);
    // Double-buffered async group staging on copy_stream_ inside vram_pool_ split into n_bufs (<= 2) slots.
    Status enqueue_expert_group(uint32_t moe_idx, uint32_t e_beg, uint32_t e_cnt,
                                uint32_t buf_idx, uint32_t n_bufs,
                                void* compute_stream, void** out_ptrs, size_t max_planes);
    Status wait_expert_group(uint32_t buf_idx, void* compute_stream);
    Status mark_expert_group_consumed(uint32_t buf_idx, void* compute_stream);
    Status sync_group_dma();
    void invalidate_vram_cache();
    // Begins async H2D staging of `moe_idx` into `stage_base_` on `copy_stream_`
    // so PCIe overlaps earlier layers; subsequent `stage_full_layer(moe_idx, hs)`
    // waits on `copy_done_ev_` instead of re-copying.
    Status prefetch_full_layer(uint32_t moe_idx, void* compute_stream);

    // Multi-token verify path hook (stage_base_ bound at width n_experts):
    //   1. Copies `topk_ids` ([m, top_k] int32) to pinned host and dedupes unique experts.
    //   2. Copies resident LRU hits D2D (vram_pool_ -> stage_base_) on `compute_stream`
    //      concurrently with H2D misses (host_slab_ -> stage_base_) on `copy_stream_`.
    //   3. After `copy_done_ev_`, caches misses back into unpinned LRU slots via D2D
    //      so the cache stays warm across speculative verify rounds.
    Status stage_sparse_verify(uint32_t moe_idx, void* topk_ids_dev,
                               int64_t m, int64_t top_k, void* compute_stream);

    // Marks layer slots unpinned at the end of a decode step (after stream sync
    // or event completion — call reset_step() once per committed decode token).
    void release_all_layers();
    void reset_stats();

    ExpertTierStats stats() const;
    const ExpertCachePolicy& policy() const { return policy_; }

    uint32_t n_moe_layers() const { return n_moe_layers_; }
    uint32_t n_experts() const { return n_experts_; }
    uint32_t n_perm() const { return policy_.n_perm(); }
    uint32_t n_scratch() const { return policy_.n_scratch(); }
    uint32_t n_total() const { return policy_.n_total(); }

private:
    struct PlaneInfo {
        uint64_t file_offset = 0;   // Absolute offset in .loom file
        size_t expert_bytes = 0;    // Bytes of 1 expert in this plane (256-aligned stride in slab? No, exact!)
        size_t slab_offset = 0;     // Offset within one packed expert blob
        size_t vram_offset = 0;     // Offset of plane base inside layer VRAM pool
        size_t stage_offset = 0;    // Offset of plane base inside full-layer staging buffer
        TensorDesc base_desc{};     // Original [E, ...] descriptor from TNDX
    };

    struct LayerMeta {
        uint32_t model_layer = 0;
        PlaneInfo planes[static_cast<size_t>(MoETensorKind::Count)]{};
        size_t expert_blob_bytes = 0;
        size_t expert_exact_bytes = 0;
        size_t host_layer_offset = 0;
        size_t vram_layer_offset = 0;
        size_t vram_layer_bytes = 0;
    };

    bool active_ = false;
    uint32_t first_moe_layer_ = 0;
    uint32_t n_moe_layers_ = 0;
    uint32_t n_planes_ = static_cast<uint32_t>(MoETensorKind::Count);
    uint32_t n_experts_ = 0;
    uint32_t top_k_ = 0;
    std::vector<int32_t> model_to_moe_;
    std::vector<LayerMeta> layers_;
    ExpertCachePolicy policy_{};

    void* host_slab_ = nullptr;
    void* host_slab_dev_ = nullptr;
    size_t host_slab_bytes_ = 0;
    void* vram_pool_ = nullptr;
    size_t vram_pool_bytes_ = 0;
    void* stage_base_ = nullptr;
    size_t stage_bytes_ = 0;
    bool use_fused_d2d_ = false;
    bool gpu_paging_ = false;
    bool policy_dirty_on_cpu_ = false;
    bool gpu_state_dirty_ = false;
    uint32_t gpu_page_splits_ = 4u;
    int32_t* d_h2p_meta_ = nullptr;
    int32_t* d_page_state_ = nullptr;
    int32_t* h_page_state_pin_ = nullptr;
    size_t state_stride_ints_ = 0;
    std::vector<uint32_t> prev_gpu_hits_;
    std::vector<uint32_t> prev_gpu_misses_;
    std::vector<uint32_t> prev_gpu_dups_;
    uint64_t gpu_hits_ = 0;
    uint64_t gpu_misses_ = 0;
    uint64_t gpu_dups_ = 0;
    uint64_t gpu_bytes_h2d_ = 0;

    // Experimental single-graph online_sgd LES prototype state.
    uint32_t les_proto_pf_k_ = 0u;
    uint32_t les_proto_budget_ = 16u;
    size_t les_proto_pf_meta_stride_ = 0u;
    int32_t* h_les_seq_ = nullptr;
    int32_t* d_les_seq_ = nullptr;
    int32_t* h_les_doorbell_ = nullptr;
    int32_t* d_les_doorbell_ = nullptr;
    int32_t* h_les_pf_meta_ = nullptr;
    int32_t* d_les_pf_meta_ = nullptr;
    int32_t* h_les_tap_rl_ = nullptr;
    int32_t* d_les_tap_rl_ = nullptr;
    int32_t* h_les_snap_ids_ = nullptr;
    int32_t* d_les_snap_ids_ = nullptr;
    int32_t* h_les_snap_loc_ = nullptr;
    int32_t* d_les_snap_loc_ = nullptr;
    int32_t* d_les_sink_ = nullptr;
    int32_t les_proto_seq_ = 0;
    std::atomic<bool> les_proto_stop_{false};
    std::thread les_proto_thread_;
    uint64_t les_proto_issued_ = 0u;
    uint64_t les_proto_cancel_layers_ = 0u;
    uint64_t les_proto_cancel_exps_ = 0u;
    uint64_t les_proto_tokens_ = 0u;
    double les_proto_sgd_ms_ = 0.0;
    double les_proto_enq_ms_ = 0.0;
    void les_proto_worker_loop();
    void stop_les_proto_worker();
    int32_t* d_plane_meta_ = nullptr;
    int32_t* d_op_idx_ = nullptr;
    int32_t* h_op_idx_pin_ = nullptr;
    size_t op_idx_stride_ = 0;      // ints per slice (3 * n_experts_)

    void* copy_stream_ = nullptr;
    void* copy_done_ev_ = nullptr;
    void* stage_wait_ev_ = nullptr;
    void* grp_copy_done_evs_[2] = {nullptr, nullptr};
    void* grp_comp_done_evs_[2] = {nullptr, nullptr};
    bool grp_copy_pending_[2] = {false, false};
    bool grp_comp_pending_[2] = {false, false};
    int32_t prefetched_full_moe_ = -1;
    std::vector<void*> pref_done_evs_;
    std::vector<uint8_t> pref_live_;
    std::vector<std::vector<int32_t>> pref_issued_ids_;
    int32_t* h_ids_pin_ = nullptr;
    int32_t* h_slots_pin_ = nullptr;
    int32_t* h_pred_pin_ = nullptr;
    int32_t* d_les_pred_ = nullptr;
    size_t h_ids_cap_ = 0;
    uint32_t les_k_ = 0;
    uint32_t les_max_copy_ = 0;
    uint32_t les_cap_ceiling_ = 0;
    bool les_auto_tune_ = false;
    bool shadow_calibrated_ = false;
    double bw_h2d_gbps_ = 0.0;
    double est_shadow_ms_ = 0.0;
    double avg_expert_bytes_ = 0.0;
    uint64_t shadow_t0_ns_ = 0;
    int32_t shadow_prev_moe_ = -1;
    uint32_t shadow_prev_misses_ = 0;
    uint64_t win_pref_issued_ = 0;
    uint64_t win_pref_hits_ = 0;
    std::vector<double> shadow_samples_ms_;
    int32_t pending_pred_moe_ = -1;
    size_t pending_pred_k_ = 0;

    uint64_t bytes_h2d_ = 0;
    uint64_t stage_bytes_h2d_ = 0;
    double dma_enqueue_ms_ = 0.0;
    uint64_t full_stage_calls_ = 0;
    double full_stage_enqueue_ms_ = 0.0;
    uint64_t verify_calls_ = 0;
    uint64_t verify_hits_ = 0;
    uint64_t verify_misses_ = 0;
    uint32_t max_verify_unique_ = 0;
    uint64_t verify_h2d_bytes_ = 0;
    uint64_t verify_d2d_bytes_ = 0;
    uint64_t pref_issued_ = 0;
    uint64_t pref_hits_ = 0;
    uint64_t pref_h2d_bytes_ = 0;
    int32_t last_staged_moe_ = -1;

    struct VerifyHit {
        int32_t expert = -1;
        int32_t slot = -1;
    };
    std::vector<ExpertCachePolicy::CopyOp> copies_;
    std::vector<ExpertCachePolicy::CopyOp> pref_copies_;
    std::vector<uint8_t> verify_seen_;
    std::vector<int32_t> verify_unique_;
    std::vector<VerifyHit> verify_hit_list_;
    std::vector<int32_t> verify_miss_experts_;

    // Zero-copy row-major CPU missed-expert execution (Inkling L20+ INT8, M=1 only).
    bool cpu_miss_ = false;
    uint32_t cpu_miss_H_ = 0;
    uint32_t cpu_miss_I_ = 0;
    float cpu_miss_gate_cap_ = 0.0f;
    float cpu_miss_up_cap_ = 0.0f;
    std::vector<std::vector<int32_t>> cpu_w13_row_sums_; // [n_moe_layers][E * 2*I]
    std::vector<std::vector<int32_t>> cpu_w2_row_sums_;  // [n_moe_layers][E * H]
    uint16_t* h_cpu_miss_out_pin_ = nullptr;             // mapped pinned [n_moe_layers, H] BF16
    uint16_t* d_cpu_miss_out_ = nullptr;                 // device alias of h_cpu_miss_out_pin_
    uint16_t* h_cpu_act_pin_ = nullptr;                  // pinned [H] BF16
    float* h_cpu_w_pin_ = nullptr;                       // pinned [top_k] FP32
    std::unique_ptr<CpuThreadPool> cpu_miss_pool_;
    // Pending route pointers stashed by moe_topk_route hook for the immediately following act_rwht_quant_a8.
    uint32_t cpu_pending_mi_ = 0;
    void* cpu_pending_ids_dev_ = nullptr;
    void* cpu_pending_w_dev_ = nullptr;
    int64_t cpu_pending_m_ = 0;
    int64_t cpu_pending_k_ = 0;
    // Persistent 1-slot worker thread so CPU miss compute overlaps GPU hit execution with 0 spawn overhead.
    std::thread cpu_miss_worker_;
    std::atomic<int> cpu_miss_cmd_{0}; // 0=idle, 1=run, 2=stop
    std::atomic<bool> cpu_miss_done_{true};
    uint32_t cpu_job_mi_ = 0;
    uint32_t cpu_job_n_miss_ = 0;
    std::vector<int32_t> cpu_job_experts_;
    std::vector<float> cpu_job_weights_;
    uint64_t cpu_miss_calls_ = 0;
    uint64_t cpu_miss_experts_ = 0;
    uint64_t cpu_miss_hits_ = 0;
    double cpu_miss_ms_ = 0.0;
    uint64_t cpu_promo_count_ = 0;
    int cpu_promo_mode_ = 0; // 0=all, 1=repeat, 2=off
    std::vector<void*> cpu_promo_evs_;
    std::vector<uint8_t> cpu_promo_pending_;
    std::vector<uint64_t> cpu_last_miss_; // [n_moe_layers * n_experts]
    std::vector<uint64_t> cpu_layer_tick_;
    std::vector<uint8_t> cpu_refs_buf_;   // pre-allocated CpuRowMajorI8ExpertRef scratch
    void cpu_miss_worker_loop();
    void stop_cpu_miss_worker();
};

} // namespace loom
