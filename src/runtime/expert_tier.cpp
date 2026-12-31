#include "loom/expert_tier.hpp"
#include "loom/cpu_w8a8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#if LOOM_HAS_HIP
#include <hip/hip_runtime.h>
#include "flydsl_expert_copy_batch_i32.h"
#include "flydsl_expert_page_plan_i32.h"
#include "flydsl_expert_page_plan_les_i32.h"
#include "flydsl_les_tap_f32.h"
#endif

#if defined(_MSC_VER) || defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace loom {

namespace {

constexpr size_t kAlign256 = 256u;

size_t align_up_256(size_t n) {
    return (n + kAlign256 - 1u) & ~(kAlign256 - 1u);
}

uint64_t query_total_host_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullTotalPhys);
#endif
    return 0;
}

const char* plane_suffix(MoETensorKind k) {
    switch (k) {
        case MoETensorKind::GateW:      return "mlp.experts.gate_proj.weight";
        case MoETensorKind::GateS:      return "mlp.experts.gate_proj.weight.scales";
        case MoETensorKind::UpW:        return "mlp.experts.up_proj.weight";
        case MoETensorKind::UpS:        return "mlp.experts.up_proj.weight.scales";
        case MoETensorKind::DownW:      return "mlp.experts.down_proj.weight";
        case MoETensorKind::DownS:      return "mlp.experts.down_proj.weight.scales";
        case MoETensorKind::GateCB:     return "mlp.experts.gate_proj.weight.codebook";
        case MoETensorKind::UpCB:       return "mlp.experts.up_proj.weight.codebook";
        case MoETensorKind::DownCB:     return "mlp.experts.down_proj.weight.codebook";
        case MoETensorKind::GateSmooth: return "mlp.experts.gate_proj.weight.smooth";
        case MoETensorKind::UpSmooth:   return "mlp.experts.up_proj.weight.smooth";
        case MoETensorKind::DownSmooth: return "mlp.experts.down_proj.weight.smooth";
        default: return "";
    }
}

const char* lfm2_plane_suffix(MoETensorKind k) {
    switch (k) {
        case MoETensorKind::GateW:      return "feed_forward.experts.w1.weight";
        case MoETensorKind::GateS:      return "feed_forward.experts.w1.weight.scales";
        case MoETensorKind::UpW:        return "feed_forward.experts.w3.weight";
        case MoETensorKind::UpS:        return "feed_forward.experts.w3.weight.scales";
        case MoETensorKind::DownW:      return "feed_forward.experts.w2.weight";
        case MoETensorKind::DownS:      return "feed_forward.experts.w2.weight.scales";
        case MoETensorKind::GateCB:     return "feed_forward.experts.w1.weight.codebook";
        case MoETensorKind::UpCB:       return "feed_forward.experts.w3.weight.codebook";
        case MoETensorKind::DownCB:     return "feed_forward.experts.w2.weight.codebook";
        case MoETensorKind::GateSmooth: return "feed_forward.experts.w1.weight.smooth";
        case MoETensorKind::UpSmooth:   return "feed_forward.experts.w3.weight.smooth";
        case MoETensorKind::DownSmooth: return "feed_forward.experts.w2.weight.smooth";
        default: return "";
    }
}

const char* inkling_plane_suffix(MoETensorKind k) {
    switch (k) {
        case MoETensorKind::GateW: return "mlp.experts.w13_weight";
        case MoETensorKind::GateS: return "mlp.experts.w13_weight_scale";
        case MoETensorKind::UpW:   return "mlp.experts.w2_weight";
        case MoETensorKind::UpS:   return "mlp.experts.w2_weight_scale";
        default: return "";
    }
}

const LoomTensorEntry* find_tndx(const LoomContainer& c, std::string_view name) {
    for (const LoomTensorEntry& te : c.tensor_entries()) {
        if (te.name == name) return &te;
    }
    return nullptr;
}

bool read_exact_at(std::ifstream& in, uint64_t offset, void* dst, size_t bytes) {
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) return false;
    return in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes)).good();
}

} // namespace

bool ExpertTier::is_routed_expert_tensor(std::string_view name) {
    constexpr std::string_view kPrefix = "model.layers.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    constexpr std::string_view kMlpNeedle = ".mlp.experts.";
    if (name.find(kMlpNeedle, kPrefix.size()) != std::string_view::npos) {
        return name.ends_with(".gate_proj.weight") ||
               name.ends_with(".gate_proj.weight.scales") ||
               name.ends_with(".gate_proj.weight.codebook") ||
               name.ends_with(".gate_proj.weight.smooth") ||
               name.ends_with(".up_proj.weight") ||
               name.ends_with(".up_proj.weight.scales") ||
               name.ends_with(".up_proj.weight.codebook") ||
               name.ends_with(".up_proj.weight.smooth") ||
               name.ends_with(".down_proj.weight") ||
               name.ends_with(".down_proj.weight.scales") ||
               name.ends_with(".down_proj.weight.codebook") ||
               name.ends_with(".down_proj.weight.smooth");
    }
    constexpr std::string_view kLfmNeedle = ".feed_forward.experts.";
    if (name.find(kLfmNeedle, kPrefix.size()) != std::string_view::npos) {
        return name.ends_with(".w1.weight") ||
               name.ends_with(".w1.weight.scales") ||
               name.ends_with(".w1.weight.codebook") ||
               name.ends_with(".w1.weight.smooth") ||
               name.ends_with(".w2.weight") ||
               name.ends_with(".w2.weight.scales") ||
               name.ends_with(".w2.weight.codebook") ||
               name.ends_with(".w2.weight.smooth") ||
               name.ends_with(".w3.weight") ||
               name.ends_with(".w3.weight.scales") ||
               name.ends_with(".w3.weight.codebook") ||
               name.ends_with(".w3.weight.smooth");
    }
    return false;
}

bool ExpertTier::is_inkling_offload_tensor(std::string_view name, uint32_t nvfp4_layer_end) {
    constexpr std::string_view kPrefix = "model.llm.layers.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    size_t pos = kPrefix.size();
    uint32_t li = 0;
    bool any = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        li = li * 10u + static_cast<uint32_t>(name[pos] - '0');
        ++pos;
        any = true;
    }
    if (!any || li < nvfp4_layer_end) return false;
    return name.ends_with(".mlp.experts.w13_weight") ||
           name.ends_with(".mlp.experts.w13_weight_scale") ||
           name.ends_with(".mlp.experts.w2_weight") ||
           name.ends_with(".mlp.experts.w2_weight_scale");
}

ExpertTier::ExpertTier() = default;

ExpertTier::~ExpertTier() {
    release();
}

void ExpertTier::release() {
    stop_cpu_miss_worker();
    cpu_miss_pool_.reset();
    cpu_w13_row_sums_.clear();
    cpu_w2_row_sums_.clear();
    cpu_last_miss_.clear();
    cpu_layer_tick_.clear();
    cpu_refs_buf_.clear();
    cpu_miss_ = false;
    cpu_pending_ids_dev_ = nullptr;
    cpu_pending_w_dev_ = nullptr;
#if LOOM_HAS_HIP
    for (void*& ep : cpu_promo_evs_) {
        if (ep) {
            (void)hipEventDestroy(static_cast<hipEvent_t>(ep));
            ep = nullptr;
        }
    }
    cpu_promo_evs_.clear();
    cpu_promo_pending_.clear();
    if (h_cpu_miss_out_pin_) { (void)hipHostFree(h_cpu_miss_out_pin_); h_cpu_miss_out_pin_ = nullptr; }
    d_cpu_miss_out_ = nullptr;
    if (h_cpu_act_pin_) { (void)hipHostFree(h_cpu_act_pin_); h_cpu_act_pin_ = nullptr; }
    if (h_cpu_w_pin_) { (void)hipHostFree(h_cpu_w_pin_); h_cpu_w_pin_ = nullptr; }
    if (copy_stream_) {
        (void)hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_));
    }
    for (void*& ep : pref_done_evs_) {
        if (ep) {
            (void)hipEventDestroy(static_cast<hipEvent_t>(ep));
            ep = nullptr;
        }
    }
    pref_done_evs_.clear();
    pref_live_.clear();
    pref_issued_ids_.clear();
    for (int i = 0; i < 2; ++i) {
        if (grp_copy_done_evs_[i]) {
            (void)hipEventDestroy(static_cast<hipEvent_t>(grp_copy_done_evs_[i]));
            grp_copy_done_evs_[i] = nullptr;
        }
        if (grp_comp_done_evs_[i]) {
            (void)hipEventDestroy(static_cast<hipEvent_t>(grp_comp_done_evs_[i]));
            grp_comp_done_evs_[i] = nullptr;
        }
        grp_copy_pending_[i] = false;
        grp_comp_pending_[i] = false;
    }
    if (copy_done_ev_) {
        (void)hipEventDestroy(static_cast<hipEvent_t>(copy_done_ev_));
        copy_done_ev_ = nullptr;
    }
    if (copy_stream_) {
        (void)hipStreamDestroy(static_cast<hipStream_t>(copy_stream_));
        copy_stream_ = nullptr;
    }
    if (h_ids_pin_) { (void)hipHostFree(h_ids_pin_); h_ids_pin_ = nullptr; }
    if (h_slots_pin_) { (void)hipHostFree(h_slots_pin_); h_slots_pin_ = nullptr; }
    if (h_pred_pin_) { (void)hipHostFree(h_pred_pin_); h_pred_pin_ = nullptr; }
    if (d_les_pred_) { (void)hipFree(d_les_pred_); d_les_pred_ = nullptr; }
    h_ids_cap_ = 0;
    les_k_ = 0;
    les_max_copy_ = 0;
    les_cap_ceiling_ = 0;
    les_auto_tune_ = false;
    shadow_calibrated_ = false;
    bw_h2d_gbps_ = 0.0;
    est_shadow_ms_ = 0.0;
    avg_expert_bytes_ = 0.0;
    shadow_t0_ns_ = 0;
    shadow_prev_moe_ = -1;
    shadow_prev_misses_ = 0;
    win_pref_issued_ = 0;
    win_pref_hits_ = 0;
    shadow_samples_ms_.clear();
    pending_pred_moe_ = -1;
    pending_pred_k_ = 0;
    if (stage_wait_ev_) { (void)hipEventDestroy(static_cast<hipEvent_t>(stage_wait_ev_)); stage_wait_ev_ = nullptr; }
    prefetched_full_moe_ = -1;
    if (stage_base_) { (void)hipFree(stage_base_); stage_base_ = nullptr; }
    stage_bytes_ = 0;
    if (h_page_state_pin_) { (void)hipHostFree(h_page_state_pin_); h_page_state_pin_ = nullptr; }
    if (d_page_state_) { (void)hipFree(d_page_state_); d_page_state_ = nullptr; }
    if (d_h2p_meta_) { (void)hipFree(d_h2p_meta_); d_h2p_meta_ = nullptr; }
    state_stride_ints_ = 0;
    gpu_paging_ = false;
    policy_dirty_on_cpu_ = false;
    gpu_state_dirty_ = false;
    prev_gpu_hits_.clear();
    prev_gpu_misses_.clear();
    prev_gpu_dups_.clear();
    gpu_hits_ = 0;
    gpu_misses_ = 0;
    gpu_dups_ = 0;
    gpu_bytes_h2d_ = 0;
    stop_les_proto_worker();
    if (d_les_sink_) { (void)hipFree(d_les_sink_); d_les_sink_ = nullptr; }
    if (h_les_snap_loc_) { (void)hipHostFree(h_les_snap_loc_); h_les_snap_loc_ = nullptr; }
    d_les_snap_loc_ = nullptr;
    if (h_les_snap_ids_) { (void)hipHostFree(h_les_snap_ids_); h_les_snap_ids_ = nullptr; }
    d_les_snap_ids_ = nullptr;
    if (h_les_tap_rl_) { (void)hipHostFree(h_les_tap_rl_); h_les_tap_rl_ = nullptr; }
    d_les_tap_rl_ = nullptr;
    if (h_les_pf_meta_) { (void)hipHostFree(h_les_pf_meta_); h_les_pf_meta_ = nullptr; }
    d_les_pf_meta_ = nullptr;
    if (h_les_doorbell_) { (void)hipHostFree(h_les_doorbell_); h_les_doorbell_ = nullptr; }
    d_les_doorbell_ = nullptr;
    if (h_les_seq_) { (void)hipHostFree(h_les_seq_); h_les_seq_ = nullptr; }
    d_les_seq_ = nullptr;
    les_proto_pf_k_ = 0u;
    les_proto_pf_meta_stride_ = 0u;
    les_proto_seq_ = 0;
    les_proto_issued_ = 0u;
    les_proto_cancel_layers_ = 0u;
    les_proto_cancel_exps_ = 0u;
    les_proto_tokens_ = 0u;
    les_proto_sgd_ms_ = 0.0;
    les_proto_enq_ms_ = 0.0;
    host_slab_dev_ = nullptr;
    if (d_plane_meta_) { (void)hipFree(d_plane_meta_); d_plane_meta_ = nullptr; }
    if (d_op_idx_) { (void)hipFree(d_op_idx_); d_op_idx_ = nullptr; }
    if (h_op_idx_pin_) { (void)hipHostFree(h_op_idx_pin_); h_op_idx_pin_ = nullptr; }
    op_idx_stride_ = 0;
    use_fused_d2d_ = false;
    if (vram_pool_) { (void)hipFree(vram_pool_); vram_pool_ = nullptr; }
    vram_pool_bytes_ = 0;
    if (host_slab_) { (void)hipHostFree(host_slab_); host_slab_ = nullptr; }
    host_slab_bytes_ = 0;
#endif
    active_ = false;
    layers_.clear();
    model_to_moe_.clear();
    last_staged_moe_ = -1;
}

int32_t ExpertTier::moe_index(uint32_t model_layer) const {
    if (model_layer >= model_to_moe_.size()) return -1;
    return model_to_moe_[model_layer];
}

bool ExpertTier::has_contiguous_next_moe(uint32_t moe_idx) const {
    return (moe_idx + 1u < layers_.size()) &&
           (layers_[moe_idx + 1u].model_layer == layers_[moe_idx].model_layer + 1u);
}

void* ExpertTier::les_pred_dev_ptr(uint32_t target_moe_idx) const {
    if (!d_les_pred_ || target_moe_idx >= n_moe_layers_) return nullptr;
    return d_les_pred_ + static_cast<size_t>(target_moe_idx) * 32u;
}

void* ExpertTier::host_layer_dev_ptr(uint32_t moe_idx) const {
    if (!host_slab_dev_ || moe_idx >= layers_.size()) return nullptr;
    return static_cast<uint8_t*>(host_slab_dev_) + layers_[moe_idx].host_layer_offset;
}

void* ExpertTier::vram_layer_ptr(uint32_t moe_idx) const {
    if (!vram_pool_ || moe_idx >= layers_.size()) return nullptr;
    return static_cast<uint8_t*>(vram_pool_) + layers_[moe_idx].vram_layer_offset;
}

void* ExpertTier::h2p_meta_ptr(uint32_t moe_idx) const {
    if (!d_h2p_meta_ || moe_idx >= layers_.size()) return nullptr;
    return d_h2p_meta_ + static_cast<size_t>(moe_idx) * static_cast<size_t>(MoETensorKind::Count) * 7u;
}

void* ExpertTier::page_state_ptr(uint32_t moe_idx) const {
    if (!d_page_state_ || moe_idx >= layers_.size()) return nullptr;
    return d_page_state_ + static_cast<size_t>(moe_idx) * state_stride_ints_;
}

size_t ExpertTier::host_layer_u4(uint32_t moe_idx) const {
    if (moe_idx >= layers_.size()) return 0u;
    return (layers_[moe_idx].expert_blob_bytes * n_experts_) / 16u;
}

size_t ExpertTier::vram_layer_u4(uint32_t moe_idx) const {
    if (moe_idx >= layers_.size()) return 0u;
    return layers_[moe_idx].vram_layer_bytes / 16u;
}

void* ExpertTier::les_proto_pf_meta_dev_ptr(uint32_t moe_idx) const {
    if (!d_les_pf_meta_ || moe_idx >= layers_.size()) return nullptr;
    return d_les_pf_meta_ + static_cast<size_t>(moe_idx) * les_proto_pf_meta_stride_;
}

void* ExpertTier::les_proto_sink_dev_ptr(uint32_t slot) const {
    if (!d_les_sink_ || slot >= 16u) return nullptr;
    return d_les_sink_ + slot;
}

void ExpertTier::begin_les_proto_step() {
#if LOOM_HAS_HIP
    if (les_proto_pf_k_ == 0u || !h_les_seq_) return;
    ++les_proto_seq_;
    std::atomic_ref<int32_t>(*h_les_seq_).store(les_proto_seq_, std::memory_order_release);
#endif
}

void ExpertTier::stop_les_proto_worker() {
    les_proto_stop_.store(true, std::memory_order_release);
    if (les_proto_thread_.joinable()) {
        les_proto_thread_.join();
    }
    les_proto_stop_.store(false, std::memory_order_release);
}

void ExpertTier::les_proto_worker_loop() {
#if LOOM_HAS_HIP
    constexpr uint32_t kNumTaps = 5u;
    constexpr uint32_t kNumLayers = 4u;
    const uint32_t E = n_experts_;
    const uint32_t TK = top_k_;
    const uint32_t pf_k = les_proto_pf_k_;
    const uint32_t in_dim = kNumTaps * E; // 640

    // Row-major [E, in_dim] per target layer so dot products & SGD updates are stride-1.
    std::vector<std::vector<float>> W(kNumLayers, std::vector<float>(static_cast<size_t>(E) * in_dim, 0.0f));
    std::vector<std::vector<float>> b(kNumLayers, std::vector<float>(E, 0.0f));
    std::vector<float> x_ema_mu(in_dim, 0.0f);
    std::vector<float> x_ema_var(in_dim, 1.0f);
    std::vector<float> x_raw(in_dim, 0.0f);
    std::vector<float> x_n(in_dim, 0.0f);
    std::vector<float> prev_x_n(in_dim, 0.0f);
    std::vector<float> scores(kNumLayers * E, 0.0f);
    std::vector<float> y_vec(E, 0.0f);
    std::vector<int32_t> loc_snap(E, -1);
    std::vector<int32_t> pf_slots_cur(pf_k, 0);
    std::vector<std::vector<int32_t>> plan(kNumLayers);
    for (auto& pl : plan) pl.reserve(pf_k);
    std::vector<std::tuple<float, uint32_t, int32_t>> cands;
    cands.reserve(kNumLayers * pf_k);
    std::vector<std::pair<float, int32_t>> layer_nonres;
    layer_nonres.reserve(E);

    bool has_prev_x = false;
    bool ema_init = false;
    int32_t next_seq = 1;
    int32_t last_seen_seq = 0;
    auto last_active = std::chrono::steady_clock::now();
    hipStream_t cs = static_cast<hipStream_t>(copy_stream_);

    while (!les_proto_stop_.load(std::memory_order_acquire)) {
        const int32_t db = std::atomic_ref<int32_t>(*h_les_doorbell_).load(std::memory_order_acquire);
        if (db < next_seq) {
            const auto now = std::chrono::steady_clock::now();
            const double idle_ms = std::chrono::duration<double, std::milli>(now - last_active).count();
            if (idle_ms < 25.0) {
#if defined(_MSC_VER) || defined(__x86_64__)
                _mm_pause();
#endif
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            continue;
        }
        last_active = std::chrono::steady_clock::now();
        if (db < last_seen_seq) {
            next_seq = db;
        }
        const int32_t cur_seq = db;
        last_seen_seq = cur_seq;
        next_seq = cur_seq + 1;

        const auto ts0 = std::chrono::steady_clock::now();
        // 1. Causal SGD update from previous step (t-1).
        if (has_prev_x) {
            constexpr float kLr = 0.005f;
            constexpr float kL2 = 1e-3f;
            const float keep_w = 1.0f - kLr * kL2;
            const float* px = prev_x_n.data();
            for (uint32_t j = 0; j < kNumLayers; ++j) {
                std::fill(y_vec.begin(), y_vec.end(), 0.0f);
                const int32_t* ids_j = h_les_snap_ids_ + static_cast<size_t>(j) * TK;
                for (uint32_t k = 0; k < TK; ++k) {
                    const int32_t id = ids_j[k];
                    if (id >= 0 && static_cast<uint32_t>(id) < E) y_vec[static_cast<uint32_t>(id)] = 1.0f;
                }
                float* Wj = W[j].data();
                float* bj = b[j].data();
                for (uint32_t e = 0; e < E; ++e) {
                    float* row = Wj + static_cast<size_t>(e) * in_dim;
                    float dot = bj[e];
                    for (uint32_t i = 0; i < in_dim; ++i) dot += row[i] * px[i];
                    if (dot > 10.0f) dot = 10.0f;
                    else if (dot < -10.0f) dot = -10.0f;
                    const float prob = 1.0f / (1.0f + std::exp(-dot));
                    const float g = prob - y_vec[e];
                    const float step = kLr * g;
                    bj[e] -= step;
                    for (uint32_t i = 0; i < in_dim; ++i) {
                        row[i] = row[i] * keep_w - step * px[i];
                    }
                }
            }
        }

        // 2. Read current step's r_logits[0,4,8,12,15] and EMA-normalize.
        const float* rl_src = reinterpret_cast<const float*>(h_les_tap_rl_);
        std::memcpy(x_raw.data(), rl_src, in_dim * sizeof(float));
        if (!ema_init) {
            x_ema_mu = x_raw;
            std::fill(x_ema_var.begin(), x_ema_var.end(), 1.0f);
            ema_init = true;
        } else {
            for (uint32_t i = 0; i < in_dim; ++i) {
                const float mu = 0.98f * x_ema_mu[i] + 0.02f * x_raw[i];
                const float df = x_raw[i] - mu;
                x_ema_mu[i] = mu;
                x_ema_var[i] = 0.98f * x_ema_var[i] + 0.02f * df * df;
            }
        }
        for (uint32_t i = 0; i < in_dim; ++i) {
            x_n[i] = (x_raw[i] - x_ema_mu[i]) / (std::sqrt(x_ema_var[i]) + 1e-2f);
        }
        // Per-token, per-tap standardization removes run-to-run logit scale drift
        // (router logits shift with context/layer; per-token z-scoring improved
        // prefetch precision from ~45% to ~48-50% in offline trace ablations).
        for (uint32_t tp = 0; tp < kNumTaps; ++tp) {
            float* seg = x_n.data() + static_cast<size_t>(tp) * E;
            float mean = 0.0f;
            for (uint32_t e = 0; e < E; ++e) mean += seg[e];
            mean /= static_cast<float>(E);
            float var = 0.0f;
            for (uint32_t e = 0; e < E; ++e) {
                const float d = seg[e] - mean;
                var += d * d;
            }
            const float inv = 1.0f / (std::sqrt(var / static_cast<float>(E)) + 1e-2f);
            for (uint32_t e = 0; e < E; ++e) seg[e] = (seg[e] - mean) * inv;
        }
        prev_x_n = x_n;
        has_prev_x = true;

        // 3. Score all 4 layers and pick top non-resident candidates up to budget.
        cands.clear();
        const float* xn = x_n.data();
        for (uint32_t j = 0; j < kNumLayers; ++j) {
            plan[j].clear();
            const int32_t* lsrc = h_les_snap_loc_ + static_cast<size_t>(j) * E;
            if (cur_seq == 1) {
                std::fill(loc_snap.begin(), loc_snap.end(), -1);
            } else {
                std::memcpy(loc_snap.data(), lsrc, E * sizeof(int32_t));
            }
            const float* Wj = W[j].data();
            const float* bj = b[j].data();
            layer_nonres.clear();
            for (uint32_t e = 0; e < E; ++e) {
                if (loc_snap[e] >= 0) continue;
                const float* row = Wj + static_cast<size_t>(e) * in_dim;
                float dot = bj[e];
                for (uint32_t i = 0; i < in_dim; ++i) dot += row[i] * xn[i];
                scores[static_cast<size_t>(j) * E + e] = dot;
                layer_nonres.emplace_back(dot, static_cast<int32_t>(e));
            }
            const size_t take = std::min<size_t>(pf_k, layer_nonres.size());
            if (take > 0) {
                std::partial_sort(layer_nonres.begin(), layer_nonres.begin() + take, layer_nonres.end(),
                                  [](const auto& a, const auto& b2) { return a.first > b2.first; });
                for (size_t k = 0; k < take; ++k) {
                    cands.emplace_back(layer_nonres[k].first, j, layer_nonres[k].second);
                }
            }
        }
        const size_t keep = std::min<size_t>(les_proto_budget_, cands.size());
        if (keep < cands.size()) {
            std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                              [](const auto& a, const auto& b2) { return std::get<0>(a) > std::get<0>(b2); });
        }
        for (size_t i = 0; i < keep; ++i) {
            plan[std::get<1>(cands[i])].push_back(std::get<2>(cands[i]));
        }
        const auto ts1 = std::chrono::steady_clock::now();
        les_proto_sgd_ms_ += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        // 4. Issue 4-plane H2D DMAs in layer order (L20 -> L23) on copy_stream_.
        uint64_t step_issued = 0;
        const auto te0 = std::chrono::steady_clock::now();
        for (uint32_t j = 0; j < kNumLayers; ++j) {
            int32_t* pm = h_les_pf_meta_ + static_cast<size_t>(j) * les_proto_pf_meta_stride_;
            int32_t* pf_slots = pm + 2;
            int32_t* pf_ids = pf_slots + pf_k;
            int32_t* pf_seq = pf_ids + pf_k;

            const int32_t enter = std::atomic_ref<int32_t>(pm[0]).load(std::memory_order_acquire);
            if (enter >= cur_seq || plan[j].empty()) {
                if (enter >= cur_seq && !plan[j].empty()) {
                    ++les_proto_cancel_layers_;
                    les_proto_cancel_exps_ += plan[j].size();
                }
                for (uint32_t p = 0; p < pf_k; ++p) {
                    pf_ids[p] = -1;
                    pf_seq[p] = 0;
                }
                std::atomic_ref<int32_t>(pm[1]).store(cur_seq, std::memory_order_release);
                continue;
            }
            for (uint32_t p = 0; p < pf_k; ++p) {
                pf_slots_cur[p] = std::atomic_ref<int32_t>(pf_slots[p]).load(std::memory_order_acquire);
                pf_ids[p] = -1;
                pf_seq[p] = 0;
            }
            const LayerMeta& lm = layers_[j];
            const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
            uint8_t* layer_vram = static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset;
            uint32_t copied = 0u;
            for (uint32_t p = 0; p < static_cast<uint32_t>(plan[j].size()) && p < pf_k; ++p) {
                if (std::atomic_ref<int32_t>(pm[0]).load(std::memory_order_acquire) >= cur_seq) {
                    les_proto_cancel_exps_ += (plan[j].size() - p);
                    break;
                }
                const int32_t e = plan[j][p];
                const int32_t dst_slot = pf_slots_cur[p];
                if (dst_slot < 0 || static_cast<uint32_t>(dst_slot) >= policy_.n_total()) continue;
                const uint8_t* src_e = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes;
                bool ok = true;
                for (size_t k = 0; k < n_planes_; ++k) {
                    const PlaneInfo& pi = lm.planes[k];
                    if (pi.expert_bytes == 0u) continue;
                    uint8_t* dst = layer_vram + pi.vram_offset + static_cast<size_t>(dst_slot) * pi.expert_bytes;
                    if (hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs) != hipSuccess) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                pf_ids[p] = e;
                pf_seq[p] = cur_seq;
                ++copied;
                ++step_issued;
            }
            if (copied > 0u) {
                (void)hipStreamSynchronize(cs);
            }
            std::atomic_ref<int32_t>(pm[1]).store(cur_seq, std::memory_order_release);
        }
        les_proto_issued_ += step_issued;
        ++les_proto_tokens_;
        les_proto_enq_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
    }
#endif
}

TensorDesc ExpertTier::tensor_desc(uint32_t moe_idx, MoETensorKind kind, bool full_stage) const {
    TensorDesc d{};
    if (moe_idx >= layers_.size() || static_cast<size_t>(kind) >= static_cast<size_t>(MoETensorKind::Count)) {
        return d;
    }
    d = layers_[moe_idx].planes[static_cast<size_t>(kind)].base_desc;
    d.dims[0] = full_stage ? static_cast<int64_t>(n_experts_) : static_cast<int64_t>(policy_.n_total());
    return d;
}

void* ExpertTier::device_ptr(uint32_t moe_idx, MoETensorKind kind, bool full_stage) const {
    if (moe_idx >= layers_.size() || static_cast<size_t>(kind) >= static_cast<size_t>(MoETensorKind::Count)) {
        return nullptr;
    }
    const LayerMeta& lm = layers_[moe_idx];
    const PlaneInfo& pi = lm.planes[static_cast<size_t>(kind)];
    if (pi.expert_bytes == 0u) return nullptr;
    if (full_stage) {
        return stage_base_ ? (static_cast<uint8_t*>(stage_base_) + pi.stage_offset) : nullptr;
    }
    return vram_pool_ ? (static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset + pi.vram_offset) : nullptr;
}

Status ExpertTier::init(const LoomContainer& container, const ModelConfig& cfg,
                        const ExpertTierConfig& tier_cfg, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)container; (void)cfg; (void)tier_cfg; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    release();
    if (!std::isfinite(tier_cfg.cache_budget_gb) || tier_cfg.cache_budget_gb <= 0.0) {
        return Status::error(StatusCode::InvalidArg, "expert_cache_gb must be finite and positive");
    }
    if (cfg.is_zaya()) {
        return Status::error(StatusCode::Unsupported, "--expert-cache-gb is not yet supported for Zaya");
    }
    if (cfg.num_experts == 0 || cfg.num_experts_per_tok == 0) {
        return Status::error(StatusCode::Unsupported, "--expert-cache-gb requires an MoE model");
    }

    // Locate DATA section offset.
    uint64_t data_base_off = 0;
    bool found_data = false;
    for (const LoomSectionEntry& sec : container.sections()) {
        if (sec.tag == kLoomTagData) {
            data_base_off = sec.offset;
            found_data = true;
            break;
        }
    }
    if (!found_data) {
        return Status::error(StatusCode::VerifyFailed, "loom container missing DATA section");
    }

    // Discover MoE layers from TNDX.
    model_to_moe_.assign(cfg.num_hidden_layers, -1);
    n_experts_ = cfg.num_experts;
    top_k_ = cfg.num_experts_per_tok;
    first_moe_layer_ = cfg.num_hidden_layers;
    const bool inkling_i8 = cfg.is_inkling2_loop();
    const bool lfm2_moe = cfg.is_lfm2_moe();
    auto suf_fn = [&](MoETensorKind k) -> const char* {
        if (inkling_i8) return inkling_plane_suffix(k);
        return lfm2_moe ? lfm2_plane_suffix(k) : plane_suffix(k);
    };
    n_planes_ = inkling_i8 ? 4u : 6u;
    bool planes_detected = inkling_i8;

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        if (inkling_i8 && l < cfg.nvfp4_layer_end) continue;
        const std::string prefix = (inkling_i8 ? "model.llm.layers." : "model.layers.") + std::to_string(l) + ".";
        const char* p0 = suf_fn(MoETensorKind::GateW);
        const LoomTensorEntry* g = find_tndx(container, prefix + p0);
        if (!g) continue;
        const bool ok_dt = inkling_i8 ? (g->dtype == DType::INT8)
                                      : (g->dtype == DType::INT4_SYM_G || g->dtype == DType::LLOYD3NZ);
        if (g->rank != 3 || g->dims[0] != static_cast<int64_t>(n_experts_) || !ok_dt) {
            return Status::error(StatusCode::Unsupported,
                                 "--expert-cache-gb unexpected expert dtype/shape at layer " + std::to_string(l));
        }
        if (!planes_detected) {
            planes_detected = true;
            if (g->dtype == DType::LLOYD3NZ) {
                bool any_per_exp_sm = false;
                for (uint32_t l2 = l; l2 < cfg.num_hidden_layers; ++l2) {
                    const std::string p2 = "model.layers." + std::to_string(l2) + ".";
                    const LoomTensorEntry* gs = find_tndx(container, p2 + suf_fn(MoETensorKind::GateSmooth));
                    const LoomTensorEntry* us = find_tndx(container, p2 + suf_fn(MoETensorKind::UpSmooth));
                    const LoomTensorEntry* ds = find_tndx(container, p2 + suf_fn(MoETensorKind::DownSmooth));
                    if ((gs && gs->rank == 2 && gs->dims[0] == static_cast<int64_t>(n_experts_)) ||
                        (us && us->rank == 2 && us->dims[0] == static_cast<int64_t>(n_experts_)) ||
                        (ds && ds->rank == 2 && ds->dims[0] == static_cast<int64_t>(n_experts_))) {
                        any_per_exp_sm = true;
                        break;
                    }
                }
                n_planes_ = any_per_exp_sm ? 12u : 9u;
            } else {
                n_planes_ = 6u;
            }
        }
        LayerMeta lm{};
        lm.model_layer = l;
        size_t blob = 0;
        size_t exact = 0;
        for (size_t k = 0; k < n_planes_; ++k) {
            const MoETensorKind tk = static_cast<MoETensorKind>(k);
            const char* suf = suf_fn(tk);
            const LoomTensorEntry* te = find_tndx(container, prefix + suf);
            const bool is_opt_smooth = (!inkling_i8 && n_planes_ == 12u && k >= 9u);
            if (!te) {
                if (is_opt_smooth) continue;
                return Status::error(StatusCode::NotFound,
                                     "missing MoE tensor for offloading: " + prefix + suf);
            }
            if (is_opt_smooth && te->rank != 2) {
                // Rank-1 shared smooth stays resident in VRAM via skip_fn.
                continue;
            }
            if (te->dims[0] != static_cast<int64_t>(n_experts_) || (te->byte_size % n_experts_) != 0) {
                return Status::error(StatusCode::VerifyFailed,
                                     "unexpected expert tensor shape/bytes: " + te->name);
            }
            PlaneInfo& pi = lm.planes[k];
            pi.file_offset = data_base_off + te->data_offset;
            pi.expert_bytes = static_cast<size_t>(te->byte_size / n_experts_);
            pi.slab_offset = blob;
            blob += align_up_256(pi.expert_bytes);
            exact += pi.expert_bytes;
            std::vector<int64_t> dims_v(te->dims.begin(), te->dims.begin() + te->rank);
            if (te->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G) &&
                te->layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK)) {
                pi.base_desc = TensorDesc::make_packed_i4(dims_v, 256u);
            } else if (te->raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ) &&
                       te->layout_kind == static_cast<uint32_t>(LayoutKind::PackedLloyd3NZK)) {
                pi.base_desc = TensorDesc::make_packed_lloyd3nz(dims_v, 256u);
            } else {
                const DType dt = te->dtype != DType::Invalid ? te->dtype : DType::INT8;
                pi.base_desc = TensorDesc::make_dense_vec(dt, dims_v, 256u);
            }
        }
        lm.expert_blob_bytes = blob;
        lm.expert_exact_bytes = exact;
        if (first_moe_layer_ == cfg.num_hidden_layers) first_moe_layer_ = l;
        model_to_moe_[l] = static_cast<int32_t>(layers_.size());
        layers_.push_back(lm);
    }

    if (layers_.empty()) {
        return Status::error(StatusCode::Unsupported, "--expert-cache-gb found no INT4/LLOYD3NZ stacked MoE layers");
    }
    n_moe_layers_ = static_cast<uint32_t>(layers_.size());

    // Compute per-layer VRAM slot counts from cache_budget_gb.
    // All MoE layers share uniform blob bytes in MiniCPM5; sum across layers to stay general.
    size_t one_slot_all_layers = 0;
    size_t max_layer_full_bytes = 0;
    size_t total_host_bytes = 0;
    for (LayerMeta& lm : layers_) {
        size_t per_slot_aligned = 0;
        for (size_t k = 0; k < n_planes_; ++k) {
            per_slot_aligned += align_up_256(lm.planes[k].expert_bytes);
        }
        one_slot_all_layers += per_slot_aligned;
        lm.host_layer_offset = total_host_bytes;
        total_host_bytes += lm.expert_blob_bytes * n_experts_;
    }

    const double budget_d = tier_cfg.cache_budget_gb * 1e9;
    const size_t budget_bytes = (budget_d >= static_cast<double>(std::numeric_limits<size_t>::max()))
                                    ? std::numeric_limits<size_t>::max()
                                    : static_cast<size_t>(budget_d);
    const size_t max_slots_fit = one_slot_all_layers > 0 ? (budget_bytes / one_slot_all_layers) : 0u;
    uint32_t n_total = static_cast<uint32_t>(std::min<size_t>(max_slots_fit, n_experts_));
    if (n_total < top_k_) {
        const double min_gb = static_cast<double>(one_slot_all_layers) * top_k_ / 1e9;
        return Status::error(StatusCode::InvalidArg,
                             "--expert-cache-gb too small; need at least " + std::to_string(min_gb) +
                             " GB for top_k=" + std::to_string(top_k_) + " slots/layer");
    }
    const uint32_t n_scratch = (n_total >= n_experts_) ? 0u : std::min<uint32_t>(tier_cfg.scratch_slots, n_total);
    const uint32_t n_perm = n_total - n_scratch;
    if (!policy_.init(n_moe_layers_, n_experts_, top_k_, n_perm, n_scratch, tier_cfg.promote_window)) {
        return Status::error(StatusCode::Internal, "ExpertCachePolicy::init failed");
    }
    n_total = policy_.n_total();

    // Enforce Windows WDDM pinned-RAM safety cap (Basalt: 45% of total RAM).
    // On dual-AMD-adapter Windows boxes (e.g. iGPU + dGPU), ROCm 7.2 maps
    // hipHostMalloc across all visible adapters and TDRs (rc=719) above ~7.5 GiB.
#if defined(_WIN32)
    {
        int hip_dev_cnt = 0;
        if (hipGetDeviceCount(&hip_dev_cnt) == hipSuccess && hip_dev_cnt > 1) {
            constexpr uint64_t kDualGpuPinnedCap = 7ull * 1024ull * 1024ull * 1024ull;
            if (total_host_bytes > kDualGpuPinnedCap) {
                return Status::error(
                    StatusCode::OutOfMemory,
                    "MoE experts (" + std::to_string(total_host_bytes / (1024 * 1024)) +
                    " MiB) exceed safe ~7 GiB Windows multi-GPU ROCm pinned-RAM cap (" +
                    std::to_string(hip_dev_cnt) + " HIP devices visible); "
                    "set HIP_VISIBLE_DEVICES=<dGPU_index> to avoid WDDM TDR");
            }
        }
    }
#endif
    const uint64_t total_ram = query_total_host_ram_bytes();
    if (total_ram > 0 && tier_cfg.max_pinned_ram_frac > 0.0) {
        const uint64_t cap = static_cast<uint64_t>(static_cast<double>(total_ram) * tier_cfg.max_pinned_ram_frac);
        if (total_host_bytes > cap) {
            return Status::error(StatusCode::OutOfMemory,
                                 "MoE experts (" + std::to_string(total_host_bytes / (1024 * 1024)) +
                                 " MiB) exceed pinned-RAM safety cap (" + std::to_string(cap / (1024 * 1024)) +
                                 " MiB, " + std::to_string(static_cast<int>(tier_cfg.max_pinned_ram_frac * 100)) +
                                 "% of system RAM); file-backed mmap tier not yet wired");
        }
    }

    // Allocate single contiguous pinned host slab (mapped for GPU-managed paging when enabled).
    const unsigned int host_flags = (tier_cfg.gpu_paging != 0) ? hipHostMallocMapped : hipHostMallocDefault;
    hipError_t he = hipHostMalloc(&host_slab_, total_host_bytes, host_flags);
    if (he != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory,
                             std::string("ExpertTier hipHostMalloc failed: ") + hipGetErrorString(he));
    }
    host_slab_bytes_ = total_host_bytes;
    host_slab_dev_ = nullptr;
    const bool want_cpu_miss = tier_cfg.cpu_miss && inkling_i8;
    if (!want_cpu_miss && tier_cfg.gpu_paging != 0) {
        hipError_t me = hipHostGetDevicePointer(&host_slab_dev_, host_slab_, 0);
        if (me != hipSuccess || !host_slab_dev_) {
            if (tier_cfg.gpu_paging == 1) {
                release();
                return Status::error(StatusCode::Unsupported,
                                     std::string("ExpertTier hipHostGetDevicePointer failed: ") + hipGetErrorString(me));
            }
            host_slab_dev_ = nullptr;
            std::fprintf(stderr, "[expert_tier] warning: hipHostGetDevicePointer failed (%s); falling back to CPU paging\n",
                         hipGetErrorString(me));
        }
    }

    // Stream routed experts from .loom directly into the repacked per-expert pinned host slab.
    std::ifstream in(container.path(), std::ios::binary);
    if (!in) {
        release();
        return Status::error(StatusCode::NotFound, "failed opening .loom for expert offload: " + container.path());
    }
    std::vector<uint8_t> tmp;
    for (const LayerMeta& lm : layers_) {
        uint8_t* layer_host = static_cast<uint8_t*>(host_slab_) + lm.host_layer_offset;
        for (size_t k = 0; k < n_planes_; ++k) {
            const PlaneInfo& pi = lm.planes[k];
            if (pi.expert_bytes == 0u) continue;
            const size_t plane_total = pi.expert_bytes * n_experts_;
            tmp.resize(plane_total);
            if (!read_exact_at(in, pi.file_offset, tmp.data(), plane_total)) {
                release();
                return Status::error(StatusCode::VerifyFailed,
                                     "short read offloading expert layer " + std::to_string(lm.model_layer));
            }
            for (uint32_t e = 0; e < n_experts_; ++e) {
                uint8_t* dst = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes + pi.slab_offset;
                std::memcpy(dst, tmp.data() + static_cast<size_t>(e) * pi.expert_bytes, pi.expert_bytes);
            }
        }
    }
    tmp.clear();
    tmp.shrink_to_fit();

    // Allocate per-layer VRAM slot pool (6 stacked [n_total, ...] tensors per layer).
    size_t vram_off = 0;
    for (LayerMeta& lm : layers_) {
        lm.vram_layer_offset = vram_off;
        size_t lo = 0;
        for (size_t k = 0; k < n_planes_; ++k) {
            lm.planes[k].vram_offset = lo;
            lo += align_up_256(lm.planes[k].expert_bytes * n_total);
        }
        lm.vram_layer_bytes = lo;
        vram_off += lo;
    }
    he = hipMalloc(&vram_pool_, vram_off);
    if (he != hipSuccess) {
        release();
        return Status::error(StatusCode::OutOfMemory,
                             std::string("ExpertTier VRAM pool hipMalloc failed: ") + hipGetErrorString(he));
    }
    vram_pool_bytes_ = vram_off;

    // Optional full-layer reusable staging buffer for prefill / sparse verify.
    if (tier_cfg.allocate_full_stage) {
        for (LayerMeta& lm : layers_) {
            size_t so = 0;
            for (size_t k = 0; k < n_planes_; ++k) {
                lm.planes[k].stage_offset = so;
                so += align_up_256(lm.planes[k].expert_bytes * n_experts_);
            }
            max_layer_full_bytes = std::max(max_layer_full_bytes, so);
        }
        he = hipMalloc(&stage_base_, max_layer_full_bytes);
        if (he != hipSuccess) {
            release();
            return Status::error(StatusCode::OutOfMemory,
                                 std::string("ExpertTier prefill staging hipMalloc failed: ") + hipGetErrorString(he));
        }
        stage_bytes_ = max_layer_full_bytes;
    }

    // Batched 128-bit D2D gather/scatter kernel for sparse verify (PoolToStage / StageToPool)
    // WITHOUT an intermediate blob_stage_ H2D roundtrip (saves 270 MiB VRAM and avoids extra
    // GDDR6 traffic on AR/prefill, where direct 6-plane H2D measured 4-10% faster).
    bool aligned_16 = tier_cfg.allocate_full_stage;
    for (const LayerMeta& lm : layers_) {
        for (size_t k = 0; k < n_planes_; ++k) {
            const PlaneInfo& pi = lm.planes[k];
            if ((pi.expert_bytes % 16u) != 0u || (pi.vram_offset % 16u) != 0u ||
                (pi.stage_offset % 16u) != 0u) {
                aligned_16 = false;
            }
        }
    }
    if (aligned_16) {
        const bool mod_ok =
            (loom_aot_flydsl_expert_copy_batch_i32_gfx1201__module_init() == FLYDSL_AOT_SUCCESS) &&
            (loom_aot_flydsl_expert_copy_batch_i32_gfx1201__module_load(-1) == FLYDSL_AOT_SUCCESS);
        if (mod_ok) {
            constexpr size_t kPlanes = static_cast<size_t>(MoETensorKind::Count);
            // 2 plane-meta tables per layer: 0 = PoolToStage, 1 = StageToPool
            const size_t meta_ints = static_cast<size_t>(n_moe_layers_) * 2u * kPlanes * 7u;
            std::vector<int32_t> h_meta(meta_ints, 0);
            for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
                const LayerMeta& lm = layers_[mi];
                for (size_t k = 0; k < kPlanes; ++k) {
                    const PlaneInfo& pi = lm.planes[k];
                    const int32_t len_u4 = static_cast<int32_t>(pi.expert_bytes / 16u);
                    const int32_t pool_po = static_cast<int32_t>(pi.vram_offset / 16u);
                    const int32_t stg_po = static_cast<int32_t>(pi.stage_offset / 16u);
                    int32_t* r0 = h_meta.data() + ((static_cast<size_t>(mi) * 2u + 0u) * kPlanes + k) * 7u;
                    r0[0] = pool_po; r0[1] = stg_po; r0[2] = 0; r0[3] = len_u4; r0[4] = len_u4; r0[5] = len_u4; r0[6] = 0;
                    int32_t* r1 = h_meta.data() + ((static_cast<size_t>(mi) * 2u + 1u) * kPlanes + k) * 7u;
                    r1[0] = stg_po; r1[1] = pool_po; r1[2] = 0; r1[3] = len_u4; r1[4] = len_u4; r1[5] = len_u4; r1[6] = 0;
                }
            }
            op_idx_stride_ = static_cast<size_t>(n_experts_) * 3u;
            const size_t total_op_ints = op_idx_stride_ * 2u; // 0 = hits (hs), 1 = fill (hs)
            if (hipMalloc(&d_plane_meta_, meta_ints * sizeof(int32_t)) == hipSuccess &&
                hipMalloc(&d_op_idx_, total_op_ints * sizeof(int32_t)) == hipSuccess &&
                hipHostMalloc(&h_op_idx_pin_, total_op_ints * sizeof(int32_t), hipHostMallocDefault) == hipSuccess &&
                hipMemcpy(d_plane_meta_, h_meta.data(), meta_ints * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess) {
                use_fused_d2d_ = true;
            } else {
                if (h_page_state_pin_) { (void)hipHostFree(h_page_state_pin_); h_page_state_pin_ = nullptr; }
    if (d_page_state_) { (void)hipFree(d_page_state_); d_page_state_ = nullptr; }
    if (d_h2p_meta_) { (void)hipFree(d_h2p_meta_); d_h2p_meta_ = nullptr; }
    state_stride_ints_ = 0;
    gpu_paging_ = false;
    policy_dirty_on_cpu_ = false;
    gpu_state_dirty_ = false;
    prev_gpu_hits_.clear();
    prev_gpu_misses_.clear();
    prev_gpu_dups_.clear();
    gpu_hits_ = 0;
    gpu_misses_ = 0;
    gpu_dups_ = 0;
    gpu_bytes_h2d_ = 0;
    stop_les_proto_worker();
    if (d_les_sink_) { (void)hipFree(d_les_sink_); d_les_sink_ = nullptr; }
    if (h_les_snap_loc_) { (void)hipHostFree(h_les_snap_loc_); h_les_snap_loc_ = nullptr; }
    d_les_snap_loc_ = nullptr;
    if (h_les_snap_ids_) { (void)hipHostFree(h_les_snap_ids_); h_les_snap_ids_ = nullptr; }
    d_les_snap_ids_ = nullptr;
    if (h_les_tap_rl_) { (void)hipHostFree(h_les_tap_rl_); h_les_tap_rl_ = nullptr; }
    d_les_tap_rl_ = nullptr;
    if (h_les_pf_meta_) { (void)hipHostFree(h_les_pf_meta_); h_les_pf_meta_ = nullptr; }
    d_les_pf_meta_ = nullptr;
    if (h_les_doorbell_) { (void)hipHostFree(h_les_doorbell_); h_les_doorbell_ = nullptr; }
    d_les_doorbell_ = nullptr;
    if (h_les_seq_) { (void)hipHostFree(h_les_seq_); h_les_seq_ = nullptr; }
    d_les_seq_ = nullptr;
    les_proto_pf_k_ = 0u;
    les_proto_pf_meta_stride_ = 0u;
    les_proto_seq_ = 0;
    les_proto_issued_ = 0u;
    les_proto_cancel_layers_ = 0u;
    les_proto_cancel_exps_ = 0u;
    les_proto_tokens_ = 0u;
    les_proto_sgd_ms_ = 0.0;
    les_proto_enq_ms_ = 0.0;
    host_slab_dev_ = nullptr;
    if (d_plane_meta_) { (void)hipFree(d_plane_meta_); d_plane_meta_ = nullptr; }
                if (d_op_idx_) { (void)hipFree(d_op_idx_); d_op_idx_ = nullptr; }
                if (h_op_idx_pin_) { (void)hipHostFree(h_op_idx_pin_); h_op_idx_pin_ = nullptr; }
                op_idx_stride_ = 0;
            }
        }
    }

    // Optional GPU-managed single-graph paging (mapped pinned RAM -> stacked VRAM planes).
    bool aligned_16_pool = (n_experts_ <= 1024u) && (n_scratch == 0u);
    for (const LayerMeta& lm : layers_) {
        if ((lm.expert_blob_bytes % 16u) != 0u || (lm.vram_layer_bytes % 16u) != 0u) {
            aligned_16_pool = false;
        }
        const size_t src_i32 = (lm.expert_blob_bytes * n_experts_) / 4u;
        const size_t dst_i32 = lm.vram_layer_bytes / 4u;
        if (src_i32 > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            dst_i32 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            aligned_16_pool = false;
        }
        for (size_t k = 0; k < n_planes_; ++k) {
            const PlaneInfo& pi = lm.planes[k];
            if ((pi.expert_bytes % 16u) != 0u || (pi.slab_offset % 16u) != 0u ||
                (pi.vram_offset % 16u) != 0u) {
                aligned_16_pool = false;
            }
        }
    }
    if (!want_cpu_miss && tier_cfg.gpu_paging != 0) {
        if (!host_slab_dev_ || !aligned_16_pool) {
            if (tier_cfg.gpu_paging == 1) {
                release();
                return Status::error(StatusCode::Unsupported,
                                     "--gpu-paging on requires mapped pinned host slab, 16B-aligned planes, and scratch_slots=0");
            }
        } else {
            const int32_t copy_init_rc = loom_aot_flydsl_expert_copy_batch_i32_gfx1201__module_init();
            const int32_t copy_load_rc = (copy_init_rc == FLYDSL_AOT_SUCCESS)
                                             ? loom_aot_flydsl_expert_copy_batch_i32_gfx1201__module_load(-1)
                                             : copy_init_rc;
            const int32_t plan_init_rc = loom_aot_flydsl_expert_page_plan_i32_gfx1201__module_init();
            const int32_t plan_load_rc = (plan_init_rc == FLYDSL_AOT_SUCCESS)
                                             ? loom_aot_flydsl_expert_page_plan_i32_gfx1201__module_load(-1)
                                             : plan_init_rc;
            const bool copy_ok = (copy_init_rc == FLYDSL_AOT_SUCCESS) && (copy_load_rc == FLYDSL_AOT_SUCCESS);
            const bool plan_ok = (plan_init_rc == FLYDSL_AOT_SUCCESS) && (plan_load_rc == FLYDSL_AOT_SUCCESS);
            if (copy_ok && plan_ok) {
                constexpr size_t kPlanes = static_cast<size_t>(MoETensorKind::Count);
                const size_t h2p_ints = static_cast<size_t>(n_moe_layers_) * kPlanes * 7u;
                std::vector<int32_t> h_h2p(h2p_ints, 0);
                for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
                    const LayerMeta& lm = layers_[mi];
                    const int32_t src_st = static_cast<int32_t>(lm.expert_blob_bytes / 16u);
                    for (size_t k = 0; k < n_planes_; ++k) {
                        const PlaneInfo& pi = lm.planes[k];
                        const int32_t len_u4 = static_cast<int32_t>(pi.expert_bytes / 16u);
                        int32_t* r = h_h2p.data() + (static_cast<size_t>(mi) * kPlanes + k) * 7u;
                        r[0] = static_cast<int32_t>(pi.slab_offset / 16u);
                        r[1] = static_cast<int32_t>(pi.vram_offset / 16u);
                        r[2] = 0;
                        r[3] = len_u4;
                        r[4] = src_st;
                        r[5] = len_u4;
                        r[6] = 0;
                    }
                }
                uint32_t proto_pf_k = 0u;
                if (const char* lp = std::getenv("LOOM_LES_PROTO"); lp && lp[0] && inkling_i8 && n_moe_layers_ == 4u) {
                    const long v = std::strtol(lp, nullptr, 10);
                    if (v >= 1 && static_cast<long>(n_total) - v >= static_cast<long>(top_k_)) {
                        proto_pf_k = static_cast<uint32_t>(v);
                    } else if (v >= 1) {
                        std::fprintf(stderr,
                                     "[les_proto] disabled: perm=%ld < top_k=%u (increase --expert-cache-gb or lower LOOM_LES_PROTO)\n",
                                     static_cast<long>(n_total) - v, top_k_);
                    }
                }
                state_stride_ints_ = (proto_pf_k > 0u)
                    ? static_cast<size_t>(3u * n_experts_ + 3u * n_total + 5u + proto_pf_k)
                    : static_cast<size_t>(3u * n_experts_ + 2u * n_total + 5u);
                const size_t total_state_ints = static_cast<size_t>(n_moe_layers_) * state_stride_ints_;
                if (hipMalloc(&d_h2p_meta_, h2p_ints * sizeof(int32_t)) == hipSuccess &&
                    hipMalloc(&d_page_state_, total_state_ints * sizeof(int32_t)) == hipSuccess &&
                    hipHostMalloc(&h_page_state_pin_, total_state_ints * sizeof(int32_t), hipHostMallocDefault) == hipSuccess &&
                    hipMemcpy(d_h2p_meta_, h_h2p.data(), h2p_ints * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess) {
                    gpu_paging_ = true;
                    gpu_page_splits_ = 4u;
                    if (const char* sp = std::getenv("LOOM_PAGE_SPLITS"); sp && sp[0]) {
                        const long v = std::strtol(sp, nullptr, 10);
                        if (v >= 1 && v <= 32) gpu_page_splits_ = static_cast<uint32_t>(v);
                    }
                    prev_gpu_hits_.assign(n_moe_layers_, 0u);
                    prev_gpu_misses_.assign(n_moe_layers_, 0u);
                    prev_gpu_dups_.assign(n_moe_layers_, 0u);
                    policy_dirty_on_cpu_ = true;
                    if (proto_pf_k > 0u) {
                        const bool les_ok =
                            (loom_aot_flydsl_les_tap_f32_gfx1201__module_init() == FLYDSL_AOT_SUCCESS) &&
                            (loom_aot_flydsl_les_tap_f32_gfx1201__module_load(-1) == FLYDSL_AOT_SUCCESS) &&
                            (loom_aot_flydsl_expert_page_plan_les_i32_gfx1201__module_init() == FLYDSL_AOT_SUCCESS) &&
                            (loom_aot_flydsl_expert_page_plan_les_i32_gfx1201__module_load(-1) == FLYDSL_AOT_SUCCESS);
                        const size_t pm_stride = 6u + 3u * static_cast<size_t>(proto_pf_k);
                        const size_t tap_rl_n = 5u * static_cast<size_t>(n_experts_);
                        const size_t snap_ids_n = static_cast<size_t>(n_moe_layers_) * static_cast<size_t>(top_k_);
                        const size_t snap_loc_n = static_cast<size_t>(n_moe_layers_) * static_cast<size_t>(n_experts_);
                        const unsigned int mflags = hipHostMallocMapped | hipHostMallocCoherent;
                        if (les_ok &&
                            hipHostMalloc(&h_les_seq_, sizeof(int32_t), mflags) == hipSuccess &&
                            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_les_seq_), h_les_seq_, 0) == hipSuccess &&
                            hipHostMalloc(&h_les_doorbell_, sizeof(int32_t), mflags) == hipSuccess &&
                            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_les_doorbell_), h_les_doorbell_, 0) == hipSuccess &&
                            hipHostMalloc(&h_les_pf_meta_, n_moe_layers_ * pm_stride * sizeof(int32_t), mflags) == hipSuccess &&
                            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_les_pf_meta_), h_les_pf_meta_, 0) == hipSuccess &&
                            hipHostMalloc(&h_les_tap_rl_, tap_rl_n * sizeof(int32_t), mflags) == hipSuccess &&
                            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_les_tap_rl_), h_les_tap_rl_, 0) == hipSuccess &&
                            hipHostMalloc(&h_les_snap_ids_, snap_ids_n * sizeof(int32_t), mflags) == hipSuccess &&
                            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_les_snap_ids_), h_les_snap_ids_, 0) == hipSuccess &&
                            hipHostMalloc(&h_les_snap_loc_, snap_loc_n * sizeof(int32_t), mflags) == hipSuccess &&
                            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_les_snap_loc_), h_les_snap_loc_, 0) == hipSuccess &&
                            hipMalloc(&d_les_sink_, 16u * sizeof(int32_t)) == hipSuccess) {
                            les_proto_pf_k_ = proto_pf_k;
                            les_proto_pf_meta_stride_ = pm_stride;
                            les_proto_budget_ = std::min<uint32_t>(32u, proto_pf_k * 4u);
                            if (const char* lb = std::getenv("LOOM_LES_BUDGET"); lb && lb[0]) {
                                const long bv = std::strtol(lb, nullptr, 10);
                                if (bv >= 0 && bv <= 32) les_proto_budget_ = static_cast<uint32_t>(bv);
                            }
                            *h_les_seq_ = 0;
                            *h_les_doorbell_ = 0;
                            std::memset(h_les_pf_meta_, 0, n_moe_layers_ * pm_stride * sizeof(int32_t));
                            std::memset(h_les_tap_rl_, 0, tap_rl_n * sizeof(int32_t));
                            std::memset(h_les_snap_ids_, 0, snap_ids_n * sizeof(int32_t));
                            std::memset(h_les_snap_loc_, 0xff, snap_loc_n * sizeof(int32_t));
                            std::fprintf(stderr, "[les_proto] enabled: pf_k=%u perm=%u total=%u budget=%u (ridx=0,4,8,12,15 online_sgd)\n",
                                         les_proto_pf_k_, n_total - les_proto_pf_k_, n_total, les_proto_budget_);
                        } else {
                            release();
                            return Status::error(StatusCode::BackendError, "ExpertTier failed initializing LOOM_LES_PROTO buffers/kernels");
                        }
                    }
                } else {
                    if (d_h2p_meta_) { (void)hipFree(d_h2p_meta_); d_h2p_meta_ = nullptr; }
                    if (d_page_state_) { (void)hipFree(d_page_state_); d_page_state_ = nullptr; }
                    if (h_page_state_pin_) { (void)hipHostFree(h_page_state_pin_); h_page_state_pin_ = nullptr; }
                    state_stride_ints_ = 0;
                    if (tier_cfg.gpu_paging == 1) {
                        release();
                        return Status::error(StatusCode::OutOfMemory, "ExpertTier failed allocating GPU paging tables");
                    }
                }
            } else if (tier_cfg.gpu_paging == 1) {
                int cur_dev = -1;
                (void)hipGetDevice(&cur_dev);
                const hipError_t le = hipGetLastError();
                const std::string msg =
                    "ExpertTier failed loading GPU paging kernels (dev=" + std::to_string(cur_dev) +
                    " copy_init=" + std::to_string(copy_init_rc) +
                    " copy_load=" + std::to_string(copy_load_rc) +
                    " plan_init=" + std::to_string(plan_init_rc) +
                    " plan_load=" + std::to_string(plan_load_rc) +
                    " hip=" + hipGetErrorString(le) + ")";
                release();
                return Status::error(StatusCode::BackendError, msg);
            }
        }
    }

    // Side copy stream + completion event + tiny pinned ID buffers.
    hipStream_t cs = nullptr;
    hipEvent_t ev = nullptr;
    if (hipStreamCreateWithFlags(&cs, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
        if (cs) (void)hipStreamDestroy(cs);
        if (ev) (void)hipEventDestroy(ev);
        release();
        return Status::error(StatusCode::BackendError, "ExpertTier failed creating copy stream/event");
    }
    copy_stream_ = cs;
    copy_done_ev_ = ev;
    for (int i = 0; i < 2; ++i) {
        hipEvent_t ce = nullptr, pe = nullptr;
        if (hipEventCreateWithFlags(&ce, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&pe, hipEventDisableTiming) != hipSuccess) {
            if (ce) (void)hipEventDestroy(ce);
            if (pe) (void)hipEventDestroy(pe);
            release();
            return Status::error(StatusCode::BackendError, "ExpertTier failed creating group DMA events");
        }
        grp_copy_done_evs_[i] = ce;
        grp_comp_done_evs_[i] = pe;
        grp_copy_pending_[i] = false;
        grp_comp_pending_[i] = false;
    }

    h_ids_cap_ = std::max<size_t>(static_cast<size_t>(top_k_) * 16u, 256u);
    if (hipHostMalloc(&h_ids_pin_, h_ids_cap_ * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(&h_slots_pin_, h_ids_cap_ * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(&h_pred_pin_, h_ids_cap_ * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) {
        release();
        return Status::error(StatusCode::OutOfMemory, "ExpertTier failed allocating pinned ID buffers");
    }

    uint32_t resolved_les_k = 0u;
    if (gpu_paging_) {
        // Single-graph GPU paging executes without CPU hooks between layers.
        resolved_les_k = 0u;
    } else if (tier_cfg.les_k < 0) {
        // Auto mode: enable LES with top-16 candidates whenever offloading is active.
        resolved_les_k = (n_perm < n_experts_ && n_moe_layers_ > 1u)
                             ? std::min<uint32_t>(std::max<uint32_t>(top_k_, 16u), std::min<uint32_t>(n_experts_, 32u))
                             : 0u;
    } else if (tier_cfg.les_k > 0) {
        resolved_les_k = std::min<uint32_t>(static_cast<uint32_t>(tier_cfg.les_k), std::min<uint32_t>(n_experts_, 32u));
    }
    les_k_ = resolved_les_k;
    les_auto_tune_ = (les_k_ > 0u) && (tier_cfg.les_max_copy == 0u);
    double sum_eb = 0.0;
    for (const LayerMeta& lm : layers_) sum_eb += static_cast<double>(lm.expert_blob_bytes);
    avg_expert_bytes_ = layers_.empty() ? 0.0 : (sum_eb / static_cast<double>(layers_.size()));
    shadow_calibrated_ = false;
    bw_h2d_gbps_ = 0.0;
    est_shadow_ms_ = 0.0;
    shadow_t0_ns_ = 0;
    shadow_prev_moe_ = -1;
    shadow_prev_misses_ = 0;
    win_pref_issued_ = 0;
    win_pref_hits_ = 0;
    shadow_samples_ms_.clear();
    shadow_samples_ms_.reserve(32u);

    if (les_auto_tune_) {
        // Quick H2D bandwidth probe reusing host_slab_ -> vram_pool_ before warm-fill (~2 ms).
        const size_t max_probe = std::min<size_t>(host_slab_bytes_, vram_pool_bytes_);
        const size_t probe_bytes = std::min<size_t>(max_probe, 32u * 1024u * 1024u);
        const size_t warm_bytes = std::min<size_t>(max_probe, 16u * 1024u * 1024u);
        if (probe_bytes >= 1024u * 1024u) {
            if (hipMemcpyAsync(vram_pool_, host_slab_, warm_bytes, hipMemcpyHostToDevice, cs) == hipSuccess &&
                hipStreamSynchronize(cs) == hipSuccess) {
                const auto p0 = std::chrono::steady_clock::now();
                if (hipMemcpyAsync(vram_pool_, host_slab_, probe_bytes, hipMemcpyHostToDevice, cs) == hipSuccess &&
                    hipStreamSynchronize(cs) == hipSuccess) {
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
                    if (sec > 0.0) bw_h2d_gbps_ = (static_cast<double>(probe_bytes) / 1e9) / sec;
                }
            }
        }
        // Conservative bootstrap ceiling before shadow calibration completes on the first AR decode token.
        uint32_t boot_cap = 0u;
        if (bw_h2d_gbps_ >= 20.0) boot_cap = 2u;
        else if (bw_h2d_gbps_ >= 10.0) boot_cap = 1u;
        les_cap_ceiling_ = std::min<uint32_t>(boot_cap, n_perm);
        les_max_copy_ = 0u; // Wait for ~1 token shadow calibration (26 layer intervals).
    } else if (les_k_ > 0u) {
        les_cap_ceiling_ = std::min<uint32_t>(tier_cfg.les_max_copy, n_perm);
        les_max_copy_ = les_cap_ceiling_;
        shadow_calibrated_ = true;
    } else {
        les_cap_ceiling_ = 0u;
        les_max_copy_ = 0u;
        shadow_calibrated_ = true;
    }

    pending_pred_moe_ = -1;
    pending_pred_k_ = 0;
    if (les_k_ > 0u) {
        const size_t les_bytes = static_cast<size_t>(n_moe_layers_) * 32u * sizeof(int32_t);
        if (hipMalloc(&d_les_pred_, les_bytes) != hipSuccess) {
            release();
            return Status::error(StatusCode::OutOfMemory, "ExpertTier failed allocating LES pred buffer");
        }
    }

    pref_done_evs_.assign(n_moe_layers_, nullptr);
    pref_live_.assign(n_moe_layers_, 0u);
    pref_issued_ids_.assign(n_moe_layers_, {});
    for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
        hipEvent_t pev = nullptr;
        if (hipEventCreateWithFlags(&pev, hipEventDisableTiming) != hipSuccess) {
            release();
            return Status::error(StatusCode::BackendError, "ExpertTier failed creating prefetch event");
        }
        pref_done_evs_[mi] = pev;
        pref_issued_ids_[mi].reserve(les_k_ > 0u ? les_k_ : 1u);
    }

    // Pre-allocate reusable per-call scratch vectors to avoid hot-path heap allocations.
    copies_.reserve(n_experts_);
    pref_copies_.reserve(n_experts_);
    verify_seen_.assign(n_experts_, 0u);
    verify_unique_.reserve(n_experts_);
    verify_hit_list_.reserve(n_experts_);
    verify_miss_experts_.reserve(n_experts_);

    // Pre-warm permanent slots [0, n_perm) with experts [0, n_perm) so caches start populated.
    if (policy_.n_perm() > 0) {
        for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
            const LayerMeta& lm = layers_[mi];
            const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
            uint8_t* layer_vram = static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset;
            for (uint32_t s = 0; s < policy_.n_perm(); ++s) {
                const uint8_t* src_e = layer_host + static_cast<size_t>(s) * lm.expert_blob_bytes;
                for (size_t k = 0; k < n_planes_; ++k) {
                    const PlaneInfo& pi = lm.planes[k];
                    if (pi.expert_bytes == 0u) continue;
                    uint8_t* dst = layer_vram + pi.vram_offset + static_cast<size_t>(s) * pi.expert_bytes;
                    he = hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs);
                    if (he != hipSuccess) {
                        release();
                        return Status::error(StatusCode::BackendError,
                                             std::string("ExpertTier warm-fill H2D failed: ") + hipGetErrorString(he));
                    }
                }
                policy_.mark_resident(mi, s, static_cast<int32_t>(s));
            }
        }
        (void)hipStreamSynchronize(cs);
    }

    active_ = true;
    if (want_cpu_miss) {
        const auto t_rs0 = std::chrono::steady_clock::now();
        cpu_miss_H_ = cfg.hidden_size;
        cpu_miss_I_ = cfg.moe_intermediate_size;
        cpu_miss_gate_cap_ = static_cast<float>(cfg.mlp_gate_softcap);
        cpu_miss_up_cap_ = static_cast<float>(cfg.mlp_up_softcap);
        const uint32_t n_threads = (tier_cfg.cpu_miss_threads > 0)
            ? static_cast<uint32_t>(tier_cfg.cpu_miss_threads)
            : std::max<uint32_t>(1u, std::min<uint32_t>(8u, std::thread::hardware_concurrency() / 2u));
        cpu_miss_pool_ = std::make_unique<CpuThreadPool>(static_cast<int>(n_threads), false);

        const uint32_t N13 = 2u * cpu_miss_I_;
        cpu_w13_row_sums_.resize(n_moe_layers_);
        cpu_w2_row_sums_.resize(n_moe_layers_);
        for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
            const LayerMeta& lm = layers_[mi];
            const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
            const PlaneInfo& p_w13 = lm.planes[static_cast<size_t>(MoETensorKind::GateW)];
            const PlaneInfo& p_w2 = lm.planes[static_cast<size_t>(MoETensorKind::UpW)];
            cpu_w13_row_sums_[mi].resize(static_cast<size_t>(n_experts_) * N13);
            cpu_w2_row_sums_[mi].resize(static_cast<size_t>(n_experts_) * cpu_miss_H_);
            cpu_miss_pool_->parallel_for(static_cast<int>(n_experts_), [&](int e0, int e1) {
                for (int e = e0; e < e1; ++e) {
                    const uint8_t* src_e = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes;
                    cpu_i8_row_sums(reinterpret_cast<const int8_t*>(src_e + p_w13.slab_offset),
                                    N13, cpu_miss_H_,
                                    cpu_w13_row_sums_[mi].data() + static_cast<size_t>(e) * N13);
                    cpu_i8_row_sums(reinterpret_cast<const int8_t*>(src_e + p_w2.slab_offset),
                                    cpu_miss_H_, cpu_miss_I_,
                                    cpu_w2_row_sums_[mi].data() + static_cast<size_t>(e) * cpu_miss_H_);
                }
            });
        }
        const unsigned int mflags = hipHostMallocMapped | hipHostMallocCoherent;
        if (hipHostMalloc(&h_cpu_miss_out_pin_, static_cast<size_t>(n_moe_layers_) * cpu_miss_H_ * sizeof(uint16_t), mflags) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_cpu_miss_out_), h_cpu_miss_out_pin_, 0) != hipSuccess ||
            hipHostMalloc(&h_cpu_act_pin_, static_cast<size_t>(cpu_miss_H_) * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(&h_cpu_w_pin_, h_ids_cap_ * sizeof(float), hipHostMallocDefault) != hipSuccess) {
            release();
            return Status::error(StatusCode::OutOfMemory, "ExpertTier failed allocating CPU-miss pinned buffers");
        }
        std::memset(h_cpu_miss_out_pin_, 0, static_cast<size_t>(n_moe_layers_) * cpu_miss_H_ * sizeof(uint16_t));
        cpu_promo_evs_.assign(n_moe_layers_, nullptr);
        cpu_promo_pending_.assign(n_moe_layers_, 0u);
        for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
            hipEvent_t pe = nullptr;
            if (hipEventCreateWithFlags(&pe, hipEventDisableTiming) != hipSuccess) {
                if (pe) (void)hipEventDestroy(pe);
                release();
                return Status::error(StatusCode::BackendError, "ExpertTier failed creating CPU-miss promo event");
            }
            cpu_promo_evs_[mi] = pe;
        }
        cpu_promo_mode_ = 1; // Default: repeat-miss promotion (cuts PCIe+DDR5 contention).
        if (const char* pm = std::getenv("LOOM_CPU_MISS_PROMO"); pm && pm[0]) {
            if (std::strcmp(pm, "all") == 0) cpu_promo_mode_ = 0;
            else if (std::strcmp(pm, "repeat") == 0) cpu_promo_mode_ = 1;
            else if (std::strcmp(pm, "off") == 0 || std::strcmp(pm, "0") == 0) cpu_promo_mode_ = 2;
        }
        cpu_last_miss_.assign(static_cast<size_t>(n_moe_layers_) * n_experts_, 0u);
        cpu_layer_tick_.assign(n_moe_layers_, 0u);
        cpu_refs_buf_.resize(static_cast<size_t>(top_k_) * sizeof(CpuRowMajorI8ExpertRef));
        cpu_job_experts_.reserve(top_k_);
        cpu_job_weights_.reserve(top_k_);
        cpu_miss_cmd_.store(0, std::memory_order_relaxed);
        cpu_miss_done_.store(true, std::memory_order_relaxed);
        cpu_miss_worker_ = std::thread([this]() { cpu_miss_worker_loop(); });
        cpu_miss_ = true;
        const double rs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rs0).count();
        const char* pm_name = (cpu_promo_mode_ == 1) ? "repeat" : (cpu_promo_mode_ == 2) ? "off" : "all";
        std::fprintf(stderr,
                     "[cpu_miss] enabled: Inkling L%u+ zero-copy row-major vpdpbusd (threads=%u, promo=%s, H=%u, I=%u, row_sum=%.2f MiB, init=%.1f ms)\n",
                     first_moe_layer_, n_threads, pm_name, cpu_miss_H_, cpu_miss_I_,
                     static_cast<double>(n_moe_layers_) * n_experts_ * (N13 + cpu_miss_H_) * sizeof(int32_t) / (1024.0 * 1024.0),
                     rs_ms);
    }
    if (gpu_paging_) {
        if (Status st = prepare_gpu_paging(cs); !st) {
            release();
            return st;
        }
        gpu_state_dirty_ = false;
        (void)hipStreamSynchronize(cs);
    }
    (void)compute_stream;
    std::fprintf(stderr,
                 "[expert_tier] active: layers=%u E=%u K=%u perm=%u scratch=%u total=%u "
                 "gpu_paging=%d(sp=%u) les_k=%u les_cap=%s%u bw=%.1fGB/s fused_d2d=%d cache_vram=%.2f MiB pf_stage=%.2f MiB host_pinned=%.2f MiB\n",
                 n_moe_layers_, n_experts_, top_k_, policy_.n_perm(), policy_.n_scratch(), policy_.n_total(),
                 gpu_paging_ ? 1 : 0, gpu_page_splits_,
                 les_k_, les_auto_tune_ ? "auto/" : "", les_auto_tune_ ? les_cap_ceiling_ : les_max_copy_,
                 bw_h2d_gbps_, use_fused_d2d_ ? 1 : 0,
                 static_cast<double>(vram_pool_bytes_) / (1024.0 * 1024.0),
                 static_cast<double>(stage_bytes_) / (1024.0 * 1024.0),
                 static_cast<double>(host_slab_bytes_) / (1024.0 * 1024.0));
    return Status::ok();
#endif
}

Status ExpertTier::enqueue_les_pred_copy(uint32_t target_moe_idx, void* pred_ids_dev,
                                         int64_t m, int64_t pred_k, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)target_moe_idx; (void)pred_ids_dev; (void)m; (void)pred_k; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    if (!active_ || target_moe_idx >= layers_.size() || !pred_ids_dev || m <= 0 || pred_k <= 0) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::enqueue_les_pred_copy invalid args");
    }
    const size_t n_pred = static_cast<size_t>(m) * static_cast<size_t>(pred_k);
    if (n_pred > h_ids_cap_) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::enqueue_les_pred_copy exceeds cap");
    }
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    hipError_t he = hipMemcpyAsync(h_pred_pin_, pred_ids_dev, n_pred * sizeof(int32_t), hipMemcpyDeviceToHost, hs);
    if (he != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier LES D2H pred_ids failed");
    }
    pending_pred_moe_ = static_cast<int32_t>(target_moe_idx);
    pending_pred_k_ = n_pred;
    return Status::ok();
#endif
}

Status ExpertTier::prepare_and_remap(uint32_t moe_idx, void* topk_ids_dev,
                                     int64_t m, int64_t top_k, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)topk_ids_dev; (void)m; (void)top_k; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    if (!active_ || moe_idx >= layers_.size() || !topk_ids_dev || m <= 0 || top_k <= 0) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::prepare_and_remap invalid args");
    }
    const size_t n_req = static_cast<size_t>(m) * static_cast<size_t>(top_k);
    if (n_req > h_ids_cap_) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::prepare_and_remap exceeds ID buffer cap");
    }
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    hipStream_t cs = static_cast<hipStream_t>(copy_stream_);
    hipEvent_t ev = static_cast<hipEvent_t>(copy_done_ev_);

    // 1. Pull router IDs to pinned host (tiny: 64 bytes at M=1, top_k=16).
    //    Also drains the optional async LES pred_ids copy queued immediately before this node.
    hipError_t he = hipMemcpyAsync(h_ids_pin_, topk_ids_dev, n_req * sizeof(int32_t), hipMemcpyDeviceToHost, hs);
    if (he != hipSuccess || hipStreamSynchronize(hs) != hipSuccess) {
        shadow_prev_moe_ = -1;
        return Status::error(StatusCode::BackendError, "ExpertTier D2H topk_ids failed");
    }

    // 1a. One-time analytical shadow calibration (first ~24 adjacent layer intervals on AR decode).
    if (les_auto_tune_ && !shadow_calibrated_ && shadow_prev_moe_ == static_cast<int32_t>(moe_idx) - 1 &&
        bw_h2d_gbps_ > 0.0 && avg_expert_bytes_ > 0.0) {
        const uint64_t now_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
        if (now_ns > shadow_t0_ns_) {
            const double dt_ms = static_cast<double>(now_ns - shadow_t0_ns_) * 1e-6;
            const double dma_est_ms = (static_cast<double>(shadow_prev_misses_) * avg_expert_bytes_ / 1e9) / bw_h2d_gbps_ * 1e3;
            const double sh_ms = std::max(0.0, dt_ms - dma_est_ms);
            if (dt_ms < 20.0) { // Skip OS scheduling outliers.
                shadow_samples_ms_.push_back(sh_ms);
            }
            if (shadow_samples_ms_.size() >= 20u) {
                std::vector<double> sorted = shadow_samples_ms_;
                std::sort(sorted.begin(), sorted.end());
                est_shadow_ms_ = sorted[sorted.size() / 2u];
                const double expert_mb = avg_expert_bytes_ / 1e6;
                // Alpha = 0.35 balances compute+launch overlap against tail precision drop.
                const double raw_cap = (0.35 * est_shadow_ms_ * bw_h2d_gbps_) / expert_mb;
                uint32_t cap = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::floor(raw_cap)), 0, 4));
                cap = std::min<uint32_t>(cap, policy_.n_perm());
                les_cap_ceiling_ = cap;
                les_max_copy_ = cap;
                shadow_calibrated_ = true;
            }
        }
    }
    shadow_prev_moe_ = -1;

    // 1b. If LES prefetched this layer from layer L-1, score recall and unpin its
    //     prefetch busy bits before resolve_layer runs (copy_stream_ FIFO preserves order).
    const bool had_pref = (pref_live_[moe_idx] != 0u);
    if (had_pref) {
        const auto& issued = pref_issued_ids_[moe_idx];
        uint64_t layer_hits = 0;
        for (int32_t pe : issued) {
            for (size_t i = 0; i < n_req; ++i) {
                if (h_ids_pin_[i] == pe) {
                    ++layer_hits;
                    break;
                }
            }
        }
        pref_hits_ += layer_hits;
        if (les_auto_tune_ && shadow_calibrated_) {
            win_pref_hits_ += layer_hits;
            win_pref_issued_ += issued.size();
            if (win_pref_issued_ >= 128u) {
                const double prec = static_cast<double>(win_pref_hits_) / static_cast<double>(win_pref_issued_);
                if (prec < 0.42 && les_max_copy_ <= 1u) {
                    les_max_copy_ = 0u;
                } else if (prec < 0.55 && les_max_copy_ > 1u) {
                    --les_max_copy_;
                } else if (prec >= 0.70 && les_max_copy_ < les_cap_ceiling_) {
                    ++les_max_copy_;
                }
                win_pref_hits_ = 0u;
                win_pref_issued_ = 0u;
            }
        }
        pref_issued_ids_[moe_idx].clear();
        policy_.release_layer(moe_idx);
    }

    // 2. Resolve slots via pure-CPU LRU (+ optional scratch) policy.
    if (!policy_.resolve_layer(moe_idx, h_ids_pin_, n_req, h_slots_pin_, copies_)) {
        pending_pred_moe_ = -1;
        return Status::error(StatusCode::Internal,
                             "ExpertTier slot resolution failed at moe layer " + std::to_string(moe_idx));
    }

    // 3. Issue direct 6-plane async H2D DMAs on copy_stream for misses (zero GDDR6 bounce).
    if (!copies_.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        const LayerMeta& lm = layers_[moe_idx];
        const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
        uint8_t* layer_vram = static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset;
        uint64_t layer_bytes = 0;

        for (const ExpertCachePolicy::CopyOp& op : copies_) {
            const uint8_t* src_e = layer_host + static_cast<size_t>(op.expert) * lm.expert_blob_bytes;
            for (size_t k = 0; k < n_planes_; ++k) {
                const PlaneInfo& pi = lm.planes[k];
                if (pi.expert_bytes == 0u) continue;
                uint8_t* dst = layer_vram + pi.vram_offset + static_cast<size_t>(op.slot) * pi.expert_bytes;
                he = hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs);
                if (he != hipSuccess) {
                    pending_pred_moe_ = -1;
                    policy_.release_layer(moe_idx);
                    return Status::error(StatusCode::BackendError,
                                         std::string("ExpertTier H2D miss copy failed: ") + hipGetErrorString(he));
                }
                layer_bytes += pi.expert_bytes;
            }
        }
        if (hipEventRecord(ev, cs) != hipSuccess || hipStreamWaitEvent(hs, ev, 0) != hipSuccess) {
            pending_pred_moe_ = -1;
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier copy event handoff failed");
        }
        // Demand event is recorded strictly after any prior prefetch on copy_stream_.
        pref_live_[moe_idx] = 0u;
        // CPU enqueue cost only (ROCm 7.2 Windows hipEventElapsedTime is broken for H2D).
        const auto t1 = std::chrono::steady_clock::now();
        dma_enqueue_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
        bytes_h2d_ += layer_bytes;
    } else if (had_pref) {
        // Zero demand misses, but a hit may have come from an in-flight LES prefetch.
        if (hipStreamWaitEvent(hs, static_cast<hipEvent_t>(pref_done_evs_[moe_idx]), 0) != hipSuccess) {
            pending_pred_moe_ = -1;
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier prefetch event wait failed");
        }
        pref_live_[moe_idx] = 0u;
    }

    // 4. Write remapped slot IDs back into topk_ids_dev in-place before moe_align_sort/gu/down.
    // Note: h_slots_pin_ reuse across layers is safe because entry sync drains the prior call.
    he = hipMemcpyAsync(topk_ids_dev, h_slots_pin_, n_req * sizeof(int32_t), hipMemcpyHostToDevice, hs);
    if (he != hipSuccess) {
        pending_pred_moe_ = -1;
        policy_.release_layer(moe_idx);
        return Status::error(StatusCode::BackendError, "ExpertTier H2D slot_ids remap failed");
    }

    // Record layer start timestamp for one-time analytical shadow calibration.
    if (les_auto_tune_ && !shadow_calibrated_ && has_contiguous_next_moe(moe_idx)) {
        shadow_t0_ns_ = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
        shadow_prev_moe_ = static_cast<int32_t>(moe_idx);
        shadow_prev_misses_ = static_cast<uint32_t>(copies_.size());
    }

    // 5. Enqueue speculative LES prefetch for layer L+1 onto copy_stream_ AFTER ev_demand_L
    //    so layer L's compute launches immediately while layer L+1's H2D overlaps behind it.
    if (pending_pred_moe_ == static_cast<int32_t>(moe_idx + 1u) && les_k_ > 0u && les_max_copy_ > 0u) {
        const uint32_t next_mi = moe_idx + 1u;
        pending_pred_moe_ = -1;
        policy_.plan_prefetch(next_mi, h_pred_pin_, pending_pred_k_, les_max_copy_, pref_copies_);
        if (!pref_copies_.empty()) {
            const auto tp0 = std::chrono::steady_clock::now();
            const LayerMeta& nlm = layers_[next_mi];
            const uint8_t* n_host = static_cast<const uint8_t*>(host_slab_) + nlm.host_layer_offset;
            uint8_t* n_vram = static_cast<uint8_t*>(vram_pool_) + nlm.vram_layer_offset;
            uint64_t p_bytes = 0;
            pref_issued_ids_[next_mi].clear();
            for (const ExpertCachePolicy::CopyOp& op : pref_copies_) {
                const uint8_t* src_e = n_host + static_cast<size_t>(op.expert) * nlm.expert_blob_bytes;
                for (size_t k = 0; k < n_planes_; ++k) {
                    const PlaneInfo& pi = nlm.planes[k];
                    if (pi.expert_bytes == 0u) continue;
                    uint8_t* dst = n_vram + pi.vram_offset + static_cast<size_t>(op.slot) * pi.expert_bytes;
                    he = hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs);
                    if (he != hipSuccess) {
                        policy_.release_layer(next_mi);
                        pref_issued_ids_[next_mi].clear();
                        return Status::error(StatusCode::BackendError,
                                             std::string("ExpertTier LES prefetch H2D failed: ") + hipGetErrorString(he));
                    }
                    p_bytes += pi.expert_bytes;
                }
                pref_issued_ids_[next_mi].push_back(op.expert);
            }
            if (hipEventRecord(static_cast<hipEvent_t>(pref_done_evs_[next_mi]), cs) != hipSuccess) {
                policy_.release_layer(next_mi);
                pref_issued_ids_[next_mi].clear();
                return Status::error(StatusCode::BackendError, "ExpertTier LES event record failed");
            }
            pref_live_[next_mi] = 1u;
            pref_issued_ += pref_copies_.size();
            pref_h2d_bytes_ += p_bytes;
            bytes_h2d_ += p_bytes;
            dma_enqueue_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
    } else {
        pending_pred_moe_ = -1;
    }
    return Status::ok();
#endif
}

Status ExpertTier::prefetch_full_layer(uint32_t moe_idx, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)compute_stream;
    return Status::ok();
#else
    if (!active_ || !stage_base_ || !copy_stream_ || !copy_done_ev_ || moe_idx >= layers_.size()) {
        return Status::ok();
    }
    if (prefetched_full_moe_ == static_cast<int32_t>(moe_idx) ||
        last_staged_moe_ == static_cast<int32_t>(moe_idx)) {
        return Status::ok();
    }
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    hipStream_t cs = static_cast<hipStream_t>(copy_stream_);
    if (!stage_wait_ev_) {
        hipEvent_t ev = nullptr;
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            return Status::ok();
        }
        stage_wait_ev_ = ev;
    }
    // Wait until prior chunk's compute finishes reading stage_base_ before overwriting it.
    if (hipEventRecord(static_cast<hipEvent_t>(stage_wait_ev_), hs) != hipSuccess ||
        hipStreamWaitEvent(cs, static_cast<hipEvent_t>(stage_wait_ev_), 0) != hipSuccess) {
        return Status::ok();
    }
    const int32_t prev_last = last_staged_moe_;
    last_staged_moe_ = -1;
    if (Status st = stage_full_layer(moe_idx, copy_stream_); !st) {
        last_staged_moe_ = prev_last;
        return st;
    }
    if (hipEventRecord(static_cast<hipEvent_t>(copy_done_ev_), cs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier prefetch_full_layer event record failed");
    }
    prefetched_full_moe_ = static_cast<int32_t>(moe_idx);
    return Status::ok();
#endif
}

Status ExpertTier::stage_full_layer(uint32_t moe_idx, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    if (!active_ || !stage_base_ || moe_idx >= layers_.size()) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::stage_full_layer invalid state/args");
    }
    if (prefetched_full_moe_ == static_cast<int32_t>(moe_idx) && copy_done_ev_ &&
        compute_stream != copy_stream_) {
        hipStream_t hs = static_cast<hipStream_t>(compute_stream);
        if (hipStreamWaitEvent(hs, static_cast<hipEvent_t>(copy_done_ev_), 0) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "ExpertTier wait prefetch event failed");
        }
        prefetched_full_moe_ = -1;
        last_staged_moe_ = static_cast<int32_t>(moe_idx);
        return Status::ok();
    }
    if (last_staged_moe_ == static_cast<int32_t>(moe_idx)) {
        return Status::ok();
    }
    prefetched_full_moe_ = -1;
    const auto t0 = std::chrono::steady_clock::now();
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    const LayerMeta& lm = layers_[moe_idx];
    const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
    uint8_t* stage = static_cast<uint8_t*>(stage_base_);
    uint64_t layer_bytes = 0;

    for (size_t k = 0; k < n_planes_; ++k) {
        const PlaneInfo& pi = lm.planes[k];
        if (pi.expert_bytes == 0u) continue;
        uint8_t* dst_plane = stage + pi.stage_offset;
        for (uint32_t e = 0; e < n_experts_; ++e) {
            const uint8_t* src = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes + pi.slab_offset;
            hipError_t he = hipMemcpyAsync(dst_plane + static_cast<size_t>(e) * pi.expert_bytes,
                                           src, pi.expert_bytes, hipMemcpyHostToDevice, hs);
            if (he != hipSuccess) {
                return Status::error(StatusCode::BackendError,
                                     std::string("ExpertTier stage_full_layer H2D failed: ") + hipGetErrorString(he));
            }
        }
        layer_bytes += static_cast<uint64_t>(pi.expert_bytes) * n_experts_;
    }
    last_staged_moe_ = static_cast<int32_t>(moe_idx);
    ++full_stage_calls_;
    stage_bytes_h2d_ += layer_bytes;
    full_stage_enqueue_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return Status::ok();
#endif
}

uint32_t ExpertTier::max_group_experts(uint32_t n_bufs) const {
    if (!active_ || !vram_pool_ || vram_pool_bytes_ == 0 || layers_.empty() || n_experts_ == 0 || n_bufs == 0u || n_bufs > 2u) return 0u;
    const size_t buf_bytes = (vram_pool_bytes_ / n_bufs) & ~size_t(255u);
    if (buf_bytes == 0) return 0u;
    size_t per_e_sum = 0;
    for (const LayerMeta& lm : layers_) {
        size_t s = 0;
        for (size_t k = 0; k < n_planes_; ++k) s += lm.planes[k].expert_bytes;
        per_e_sum = std::max(per_e_sum, s);
    }
    if (per_e_sum == 0) return 0u;
    uint32_t g = static_cast<uint32_t>(std::min<size_t>(n_experts_, buf_bytes / per_e_sum));
    while (g > 0u) {
        bool fits = true;
        for (const LayerMeta& lm : layers_) {
            size_t off = 0;
            for (size_t k = 0; k < n_planes_; ++k) off += align_up_256(static_cast<size_t>(g) * lm.planes[k].expert_bytes);
            if (off > buf_bytes) { fits = false; break; }
        }
        if (fits) return g;
        --g;
    }
    return 0u;
}

Status ExpertTier::stage_expert_group(uint32_t moe_idx, uint32_t e_beg, uint32_t e_cnt,
                                      void* compute_stream, void** out_ptrs, size_t max_planes) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)e_beg; (void)e_cnt; (void)compute_stream; (void)out_ptrs; (void)max_planes;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    if (!active_ || !vram_pool_ || moe_idx >= layers_.size() || e_cnt == 0u ||
        e_beg + e_cnt > n_experts_ || !out_ptrs || max_planes < n_planes_) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::stage_expert_group invalid state/args");
    }
    const auto t0 = std::chrono::steady_clock::now();
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    const LayerMeta& lm = layers_[moe_idx];
    const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
    uint8_t* pool = static_cast<uint8_t*>(vram_pool_);
    size_t off = 0;
    uint64_t group_bytes = 0;
    for (size_t k = 0; k < n_planes_; ++k) {
        const PlaneInfo& pi = lm.planes[k];
        if (pi.expert_bytes == 0u) {
            out_ptrs[k] = nullptr;
            continue;
        }
        const size_t plane_bytes = static_cast<size_t>(e_cnt) * pi.expert_bytes;
        const size_t plane_span = align_up_256(plane_bytes);
        if (off + plane_span > vram_pool_bytes_) {
            return Status::error(StatusCode::OutOfMemory, "ExpertTier::stage_expert_group exceeds vram_pool_");
        }
        uint8_t* dst_plane = pool + off;
        out_ptrs[k] = dst_plane;
        for (uint32_t i = 0; i < e_cnt; ++i) {
            const uint32_t e = e_beg + i;
            const uint8_t* src = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes + pi.slab_offset;
            hipError_t he = hipMemcpyAsync(dst_plane + static_cast<size_t>(i) * pi.expert_bytes,
                                           src, pi.expert_bytes, hipMemcpyHostToDevice, hs);
            if (he != hipSuccess) {
                return Status::error(StatusCode::BackendError,
                                     std::string("ExpertTier stage_expert_group H2D failed: ") + hipGetErrorString(he));
            }
        }
        off += plane_span;
        group_bytes += plane_bytes;
    }
    if (e_beg == 0u) ++full_stage_calls_;
    stage_bytes_h2d_ += group_bytes;
    full_stage_enqueue_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return Status::ok();
#endif
}

Status ExpertTier::enqueue_expert_group(uint32_t moe_idx, uint32_t e_beg, uint32_t e_cnt,
                                        uint32_t buf_idx, uint32_t n_bufs,
                                        void* compute_stream, void** out_ptrs, size_t max_planes) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)e_beg; (void)e_cnt; (void)buf_idx; (void)n_bufs; (void)compute_stream; (void)out_ptrs; (void)max_planes;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    (void)compute_stream;
    if (!active_ || !vram_pool_ || !copy_stream_ || moe_idx >= layers_.size() || e_cnt == 0u ||
        e_beg + e_cnt > n_experts_ || n_bufs == 0u || n_bufs > 2u || buf_idx >= n_bufs ||
        !out_ptrs || max_planes < n_planes_) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::enqueue_expert_group invalid state/args");
    }
    const auto t0 = std::chrono::steady_clock::now();
    hipStream_t cs = static_cast<hipStream_t>(copy_stream_);
    if (grp_comp_pending_[buf_idx]) {
        if (hipStreamWaitEvent(cs, static_cast<hipEvent_t>(grp_comp_done_evs_[buf_idx]), 0) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "ExpertTier wait grp_comp_done failed");
        }
        grp_comp_pending_[buf_idx] = false;
    }
    const size_t buf_span = (vram_pool_bytes_ / n_bufs) & ~size_t(255u);
    const LayerMeta& lm = layers_[moe_idx];
    const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
    uint8_t* base = static_cast<uint8_t*>(vram_pool_) + static_cast<size_t>(buf_idx) * buf_span;
    size_t off = 0;
    uint64_t group_bytes = 0;
    for (size_t k = 0; k < n_planes_; ++k) {
        const PlaneInfo& pi = lm.planes[k];
        if (pi.expert_bytes == 0u) {
            out_ptrs[k] = nullptr;
            continue;
        }
        const size_t plane_bytes = static_cast<size_t>(e_cnt) * pi.expert_bytes;
        const size_t plane_span = align_up_256(plane_bytes);
        if (off + plane_span > buf_span) {
            return Status::error(StatusCode::OutOfMemory, "ExpertTier::enqueue_expert_group exceeds vram_pool_ slot");
        }
        uint8_t* dst_plane = base + off;
        out_ptrs[k] = dst_plane;
        for (uint32_t i = 0; i < e_cnt; ++i) {
            const uint32_t e = e_beg + i;
            const uint8_t* src = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes + pi.slab_offset;
            hipError_t he = hipMemcpyAsync(dst_plane + static_cast<size_t>(i) * pi.expert_bytes,
                                           src, pi.expert_bytes, hipMemcpyHostToDevice, cs);
            if (he != hipSuccess) {
                return Status::error(StatusCode::BackendError,
                                     std::string("ExpertTier enqueue_expert_group H2D failed: ") + hipGetErrorString(he));
            }
        }
        off += plane_span;
        group_bytes += plane_bytes;
    }
    if (hipEventRecord(static_cast<hipEvent_t>(grp_copy_done_evs_[buf_idx]), cs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier record grp_copy_done failed");
    }
    grp_copy_pending_[buf_idx] = true;
    if (e_beg == 0u) ++full_stage_calls_;
    stage_bytes_h2d_ += group_bytes;
    full_stage_enqueue_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return Status::ok();
#endif
}

Status ExpertTier::wait_expert_group(uint32_t buf_idx, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)buf_idx; (void)compute_stream;
    return Status::ok();
#else
    if (buf_idx >= 2u) return Status::error(StatusCode::InvalidArg, "wait_expert_group buf_idx out of range");
    if (!grp_copy_pending_[buf_idx]) return Status::ok();
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    if (hipStreamWaitEvent(hs, static_cast<hipEvent_t>(grp_copy_done_evs_[buf_idx]), 0) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier wait grp_copy_done failed");
    }
    grp_copy_pending_[buf_idx] = false;
    return Status::ok();
#endif
}

Status ExpertTier::mark_expert_group_consumed(uint32_t buf_idx, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)buf_idx; (void)compute_stream;
    return Status::ok();
#else
    if (buf_idx >= 2u) return Status::error(StatusCode::InvalidArg, "mark_expert_group_consumed buf_idx out of range");
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    if (hipEventRecord(static_cast<hipEvent_t>(grp_comp_done_evs_[buf_idx]), hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier record grp_comp_done failed");
    }
    grp_comp_pending_[buf_idx] = true;
    return Status::ok();
#endif
}

Status ExpertTier::sync_group_dma() {
#if !LOOM_HAS_HIP
    return Status::ok();
#else
    if (copy_stream_ && (grp_copy_pending_[0] || grp_copy_pending_[1] || grp_comp_pending_[0] || grp_comp_pending_[1])) {
        if (hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "ExpertTier sync_group_dma failed");
        }
    }
    grp_copy_pending_[0] = grp_copy_pending_[1] = false;
    grp_comp_pending_[0] = grp_comp_pending_[1] = false;
    return Status::ok();
#endif
}

void ExpertTier::invalidate_vram_cache() {
    (void)sync_group_dma();
    for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
        policy_.clear_layer_lru(mi);
    }
    policy_dirty_on_cpu_ = true;
    gpu_state_dirty_ = false;
    last_staged_moe_ = -1;
    prefetched_full_moe_ = -1;
}

Status ExpertTier::prepare_gpu_paging(void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)compute_stream;
    return Status::ok();
#else
    if (!gpu_paging_) return Status::ok();
    if (policy_dirty_on_cpu_) {
        const uint32_t nt = policy_.n_total();
        for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
            int32_t* st = h_page_state_pin_ + static_cast<size_t>(mi) * state_stride_ints_;
            int32_t* loc = st;
            int32_t* act = st + n_experts_;
            int32_t* own = st + 2u * n_experts_;
            int32_t* stp = own + nt;
            int32_t* meta = stp + nt;
            int32_t* freq = meta + 5;
            const uint32_t les_perm_cnt = (les_proto_pf_k_ > 0u) ? (nt - les_proto_pf_k_) : nt;
            for (uint32_t e = 0; e < n_experts_; ++e) {
                int32_t sl = policy_.slot_of(mi, static_cast<int32_t>(e));
                // Carved prefetch-role slots must not be reported as perm-resident.
                if (les_proto_pf_k_ > 0u && sl >= 0 && static_cast<uint32_t>(sl) >= les_perm_cnt) sl = -1;
                loc[e] = sl;
                act[e] = 0;
                freq[e] = 0;
            }
            if (les_proto_pf_k_ > 0u) {
                const uint32_t perm_cnt = les_perm_cnt;
                int32_t* role = freq + n_experts_;
                int32_t* pf_used = role + nt;
                for (uint32_t s = 0; s < nt; ++s) {
                    role[s] = (s < perm_cnt) ? 0 : 1;
                }
                for (uint32_t p = 0; p < les_proto_pf_k_; ++p) {
                    pf_used[p] = 0;
                }
                int32_t* pm = h_les_pf_meta_ + static_cast<size_t>(mi) * les_proto_pf_meta_stride_;
                std::memset(pm, 0, les_proto_pf_meta_stride_ * sizeof(int32_t));
                for (uint32_t p = 0; p < les_proto_pf_k_; ++p) {
                    pm[2u + p] = static_cast<int32_t>(perm_cnt + p);
                    pm[2u + les_proto_pf_k_ + p] = -1;
                }
            }
            // Re-index stamps tightly into [1..nt] preserving relative LRU order.
            std::vector<std::pair<uint64_t, uint32_t>> ord;
            ord.reserve(nt);
            for (uint32_t s = 0; s < nt; ++s) {
                own[s] = (les_proto_pf_k_ > 0u && s >= les_perm_cnt)
                             ? -1
                             : policy_.slot_owner(mi, s);
                ord.emplace_back(policy_.slot_stamp(mi, s), s);
            }
            std::sort(ord.begin(), ord.end());
            for (uint32_t i = 0; i < nt; ++i) {
                stp[ord[i].second] = static_cast<int32_t>(i + 1u);
            }
            meta[0] = static_cast<int32_t>(nt); // clock
            meta[1] = 0;                        // gen
            meta[2] = 0;                        // hits
            meta[3] = 0;                        // misses
            meta[4] = 0;                        // dup_reuses
            prev_gpu_hits_[mi] = 0u;
            prev_gpu_misses_[mi] = 0u;
            prev_gpu_dups_[mi] = 0u;
        }
        hipStream_t hs = static_cast<hipStream_t>(compute_stream);
        const size_t bytes = static_cast<size_t>(n_moe_layers_) * state_stride_ints_ * sizeof(int32_t);
        hipError_t he = hipMemcpyAsync(d_page_state_, h_page_state_pin_, bytes, hipMemcpyHostToDevice, hs);
        if (he != hipSuccess) {
            return Status::error(StatusCode::BackendError,
                                 std::string("ExpertTier sync_policy_to_gpu H2D failed: ") + hipGetErrorString(he));
        }
        policy_dirty_on_cpu_ = false;
    }
    if (les_proto_pf_k_ > 0u && !les_proto_thread_.joinable() && copy_stream_) {
        les_proto_thread_ = std::thread([this]() { les_proto_worker_loop(); });
    }
    gpu_state_dirty_ = true;
    return Status::ok();
#endif
}

Status ExpertTier::sync_gpu_to_policy(void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)compute_stream;
    return Status::ok();
#else
    if (!gpu_paging_ || !gpu_state_dirty_) return Status::ok();
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    const size_t bytes = static_cast<size_t>(n_moe_layers_) * state_stride_ints_ * sizeof(int32_t);
    hipError_t he = hipMemcpyAsync(h_page_state_pin_, d_page_state_, bytes, hipMemcpyDeviceToHost, hs);
    if (he != hipSuccess || hipStreamSynchronize(hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier sync_gpu_to_policy D2H failed");
    }
    const uint32_t nt = policy_.n_total();
    for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
        const int32_t* st = h_page_state_pin_ + static_cast<size_t>(mi) * state_stride_ints_;
        const int32_t* own = st + 2u * n_experts_;
        const int32_t* stp = own + nt;
        const int32_t* meta = stp + nt;
        policy_.clear_layer_lru(mi);
        for (uint32_t s = 0; s < nt; ++s) {
            const uint64_t stamp = stp[s] > 0 ? static_cast<uint64_t>(stp[s]) : 0u;
            policy_.restore_slot(mi, s, own[s], stamp);
        }
        const uint32_t ch = static_cast<uint32_t>(meta[2]);
        const uint32_t cm = static_cast<uint32_t>(meta[3]);
        const uint32_t cd = static_cast<uint32_t>(meta[4]);
        const uint32_t dh = ch - prev_gpu_hits_[mi];
        const uint32_t dm = cm - prev_gpu_misses_[mi];
        const uint32_t dd = cd - prev_gpu_dups_[mi];
        prev_gpu_hits_[mi] = ch;
        prev_gpu_misses_[mi] = cm;
        prev_gpu_dups_[mi] = cd;
        gpu_hits_ += dh;
        gpu_misses_ += dm;
        gpu_dups_ += dd;
        gpu_bytes_h2d_ += static_cast<uint64_t>(dm) * layers_[mi].expert_exact_bytes;
    }
    if (les_proto_pf_k_ > 0u && h_les_pf_meta_) {
        uint64_t p_hits = 0, p_swaps = 0, p_early = 0, p_spins = 0;
        for (uint32_t mi = 0; mi < n_moe_layers_; ++mi) {
            const int32_t* pm = h_les_pf_meta_ + static_cast<size_t>(mi) * les_proto_pf_meta_stride_;
            const size_t cb = 2u + 3u * static_cast<size_t>(les_proto_pf_k_);
            p_hits += static_cast<uint64_t>(pm[cb + 0u]);
            p_swaps += static_cast<uint64_t>(pm[cb + 1u]);
            p_early += static_cast<uint64_t>(pm[cb + 2u]);
            p_spins += static_cast<uint64_t>(pm[cb + 3u]);
        }
        const double nt_f = les_proto_tokens_ > 0 ? static_cast<double>(les_proto_tokens_) : 1.0;
        const double prec = les_proto_issued_ > 0 ? (100.0 * static_cast<double>(p_hits) / static_cast<double>(les_proto_issued_)) : 0.0;
        std::fprintf(stderr,
                     "[les_proto] tok=%llu issued=%llu (%.2f/tok) pf_hits=%llu (%.2f/tok, prec=%.1f%%) swaps=%llu "
                     "early=%llu/%llu spins=%llu cancel_L=%llu cancel_E=%llu sgd=%.3fms/tok dma_sync=%.3fms/tok\n",
                     static_cast<unsigned long long>(les_proto_tokens_),
                     static_cast<unsigned long long>(les_proto_issued_),
                     static_cast<double>(les_proto_issued_) / nt_f,
                     static_cast<unsigned long long>(p_hits),
                     static_cast<double>(p_hits) / nt_f,
                     prec,
                     static_cast<unsigned long long>(p_swaps),
                     static_cast<unsigned long long>(p_early),
                     static_cast<unsigned long long>(les_proto_tokens_ * n_moe_layers_),
                     static_cast<unsigned long long>(p_spins),
                     static_cast<unsigned long long>(les_proto_cancel_layers_),
                     static_cast<unsigned long long>(les_proto_cancel_exps_),
                     les_proto_sgd_ms_ / nt_f,
                     les_proto_enq_ms_ / nt_f);
        gpu_bytes_h2d_ += les_proto_issued_ * layers_[0].expert_exact_bytes;
    }
    gpu_state_dirty_ = false;
    return Status::ok();
#endif
}

Status ExpertTier::stage_sparse_verify(uint32_t moe_idx, void* topk_ids_dev,
                                       int64_t m, int64_t top_k, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)topk_ids_dev; (void)m; (void)top_k; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
    if (gpu_paging_ && gpu_state_dirty_) {
        if (Status st = sync_gpu_to_policy(compute_stream); !st) return st;
    }
    policy_dirty_on_cpu_ = true;
    if (!active_ || !stage_base_ || moe_idx >= layers_.size() || !topk_ids_dev || m <= 0 || top_k <= 0) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::stage_sparse_verify invalid state/args");
    }
    const size_t n_req = static_cast<size_t>(m) * static_cast<size_t>(top_k);
    if (n_req > h_ids_cap_) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::stage_sparse_verify exceeds ID buffer cap");
    }
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    hipStream_t cs = static_cast<hipStream_t>(copy_stream_);
    hipEvent_t ev = static_cast<hipEvent_t>(copy_done_ev_);

    // 1. Pull router IDs for the multi-token verify window.
    hipError_t he = hipMemcpyAsync(h_ids_pin_, topk_ids_dev, n_req * sizeof(int32_t), hipMemcpyDeviceToHost, hs);
    if (he != hipSuccess || hipStreamSynchronize(hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier verify D2H topk_ids failed");
    }

    // 2. Dedupe unique expert IDs and validate bounds before mutating policy state.
    verify_unique_.clear();
    for (size_t i = 0; i < n_req; ++i) {
        const int32_t e = h_ids_pin_[i];
        if (e < 0 || static_cast<uint32_t>(e) >= n_experts_) {
            for (int32_t ue : verify_unique_) verify_seen_[static_cast<size_t>(ue)] = 0u;
            return Status::error(StatusCode::Internal,
                                 "ExpertTier verify out-of-range expert id at moe layer " + std::to_string(moe_idx));
        }
        if (verify_seen_[static_cast<size_t>(e)] == 0u) {
            verify_seen_[static_cast<size_t>(e)] = 1u;
            verify_unique_.push_back(e);
        }
    }
    for (int32_t ue : verify_unique_) verify_seen_[static_cast<size_t>(ue)] = 0u;

    // 3. Partition into resident LRU hits (D2D) vs misses (H2D).
    verify_hit_list_.clear();
    verify_miss_experts_.clear();
    policy_.begin_layer_step(moe_idx);
    for (int32_t e : verify_unique_) {
        const int32_t slot = policy_.touch_resident_hit(moe_idx, e, /*count_stats=*/true);
        if (slot >= 0) verify_hit_list_.push_back(VerifyHit{e, slot});
        else verify_miss_experts_.push_back(e);
    }

    // stage_base_ will only contain the active verify subset, never all n_experts.
    last_staged_moe_ = -1;

    const auto t0 = std::chrono::steady_clock::now();
    const LayerMeta& lm = layers_[moe_idx];
    const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
    uint8_t* layer_vram = static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset;
    uint8_t* stage = static_cast<uint8_t*>(stage_base_);
    uint64_t h2d_bytes = 0;
    uint64_t d2d_bytes = 0;

    max_verify_unique_ = std::max<uint32_t>(max_verify_unique_, static_cast<uint32_t>(verify_unique_.size()));

    // 4. Direct 6-plane H2D misses onto copy_stream_ (no blob_stage_ roundtrip).
    for (int32_t e : verify_miss_experts_) {
        const uint8_t* src_e = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes;
        for (size_t k = 0; k < n_planes_; ++k) {
            const PlaneInfo& pi = lm.planes[k];
            if (pi.expert_bytes == 0u) continue;
            uint8_t* dst = stage + pi.stage_offset + static_cast<size_t>(e) * pi.expert_bytes;
            he = hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs);
            if (he != hipSuccess) {
                policy_.release_layer(moe_idx);
                return Status::error(StatusCode::BackendError,
                                     std::string("ExpertTier verify H2D miss copy failed: ") + hipGetErrorString(he));
            }
            h2d_bytes += pi.expert_bytes;
        }
    }
    if (!verify_miss_experts_.empty()) {
        if (hipEventRecord(ev, cs) != hipSuccess) {
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier verify event record failed");
        }
    }

    // 5. Concurrently copy resident hits D2D (vram_pool_ -> stage_base_) via 1 fused kernel launch (vs 6*n_hits memcpys).
    if (use_fused_d2d_ && !verify_hit_list_.empty()) {
        constexpr size_t kPlanes = static_cast<size_t>(MoETensorKind::Count);
        const int32_t pool_u4 = static_cast<int32_t>((vram_pool_bytes_ - lm.vram_layer_offset) / 16u);
        const int32_t stg_u4 = static_cast<int32_t>(stage_bytes_ / 16u);
        const size_t n_hits = verify_hit_list_.size();
        int32_t* h_ops = h_op_idx_pin_;
        int32_t* d_ops = d_op_idx_;
        for (size_t i = 0; i < n_hits; ++i) {
            h_ops[i * 3u + 0u] = verify_hit_list_[i].slot;
            h_ops[i * 3u + 1u] = verify_hit_list_[i].expert;
            h_ops[i * 3u + 2u] = -1;
            d2d_bytes += lm.expert_blob_bytes;
        }
        he = hipMemcpyAsync(d_ops, h_ops, n_hits * 3u * sizeof(int32_t), hipMemcpyHostToDevice, hs);
        if (he != hipSuccess) {
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier verify hit op_idx H2D failed");
        }
        int32_t* meta_ptr = d_plane_meta_ + (static_cast<size_t>(moe_idx) * 2u + 0u) * kPlanes * 7u;
        const int32_t rc = loom_aot_flydsl_expert_copy_batch_i32_gfx1201_call(
            layer_vram, stage, stage, meta_ptr, d_ops,
            pool_u4, stg_u4, stg_u4,
            static_cast<int32_t>(n_hits), static_cast<int32_t>(kPlanes), 4, hs);
        if (rc != FLYDSL_AOT_SUCCESS) {
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier verify hit gather launch failed");
        }
    } else {
        for (const VerifyHit& vh : verify_hit_list_) {
            for (size_t k = 0; k < n_planes_; ++k) {
                const PlaneInfo& pi = lm.planes[k];
                if (pi.expert_bytes == 0u) continue;
                const uint8_t* src = layer_vram + pi.vram_offset + static_cast<size_t>(vh.slot) * pi.expert_bytes;
                uint8_t* dst = stage + pi.stage_offset + static_cast<size_t>(vh.expert) * pi.expert_bytes;
                he = hipMemcpyAsync(dst, src, pi.expert_bytes, hipMemcpyDeviceToDevice, hs);
                if (he != hipSuccess) {
                    policy_.release_layer(moe_idx);
                    return Status::error(StatusCode::BackendError,
                                         std::string("ExpertTier verify D2D hit copy failed: ") + hipGetErrorString(he));
                }
                d2d_bytes += pi.expert_bytes;
            }
        }
    }

    // 6. Wait for miss H2D, then cache misses back into unpinned LRU slots in 1 fused StageToPool launch.
    if (!verify_miss_experts_.empty()) {
        if (hipStreamWaitEvent(hs, ev, 0) != hipSuccess) {
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier verify event wait failed");
        }
        if (use_fused_d2d_) {
            constexpr size_t kPlanes = static_cast<size_t>(MoETensorKind::Count);
            const int32_t stg_u4 = static_cast<int32_t>(stage_bytes_ / 16u);
            const int32_t pool_u4 = static_cast<int32_t>((vram_pool_bytes_ - lm.vram_layer_offset) / 16u);
            int32_t* h_ops = h_op_idx_pin_ + op_idx_stride_;
            int32_t* d_ops = d_op_idx_ + op_idx_stride_;
            size_t n_fill = 0;
            for (int32_t e : verify_miss_experts_) {
                const int32_t cache_slot = policy_.insert_if_unpinned(moe_idx, e);
                if (cache_slot < 0) break;
                h_ops[n_fill * 3u + 0u] = e;
                h_ops[n_fill * 3u + 1u] = cache_slot;
                h_ops[n_fill * 3u + 2u] = -1;
                d2d_bytes += lm.expert_blob_bytes;
                ++n_fill;
            }
            if (n_fill > 0u) {
                he = hipMemcpyAsync(d_ops, h_ops, n_fill * 3u * sizeof(int32_t), hipMemcpyHostToDevice, hs);
                if (he != hipSuccess) {
                    policy_.release_layer(moe_idx);
                    return Status::error(StatusCode::BackendError, "ExpertTier verify fill op_idx H2D failed");
                }
                int32_t* meta_ptr = d_plane_meta_ + (static_cast<size_t>(moe_idx) * 2u + 1u) * kPlanes * 7u;
                const int32_t rc = loom_aot_flydsl_expert_copy_batch_i32_gfx1201_call(
                    stage, layer_vram, layer_vram, meta_ptr, d_ops,
                    stg_u4, pool_u4, pool_u4,
                    static_cast<int32_t>(n_fill), static_cast<int32_t>(kPlanes), 4, hs);
                if (rc != FLYDSL_AOT_SUCCESS) {
                    policy_.release_layer(moe_idx);
                    return Status::error(StatusCode::BackendError, "ExpertTier verify cache-fill launch failed");
                }
            }
        } else {
            for (int32_t e : verify_miss_experts_) {
                const int32_t cache_slot = policy_.insert_if_unpinned(moe_idx, e);
                if (cache_slot < 0) break;
                for (size_t k = 0; k < n_planes_; ++k) {
                    const PlaneInfo& pi = lm.planes[k];
                    if (pi.expert_bytes == 0u) continue;
                    const uint8_t* src = stage + pi.stage_offset + static_cast<size_t>(e) * pi.expert_bytes;
                    uint8_t* dst = layer_vram + pi.vram_offset +
                                   static_cast<size_t>(cache_slot) * pi.expert_bytes;
                    he = hipMemcpyAsync(dst, src, pi.expert_bytes, hipMemcpyDeviceToDevice, hs);
                    if (he != hipSuccess) {
                        policy_.release_layer(moe_idx);
                        return Status::error(StatusCode::BackendError,
                                             std::string("ExpertTier verify D2D cache-fill failed: ") + hipGetErrorString(he));
                    }
                    d2d_bytes += pi.expert_bytes;
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    dma_enqueue_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    bytes_h2d_ += h2d_bytes;
    ++verify_calls_;
    verify_hits_ += verify_hit_list_.size();
    verify_misses_ += verify_miss_experts_.size();
    verify_h2d_bytes_ += h2d_bytes;
    verify_d2d_bytes_ += d2d_bytes;
    return Status::ok();
#endif
}

void ExpertTier::release_all_layers() {
#if LOOM_HAS_HIP
    bool any_live = false;
    for (uint8_t f : pref_live_) {
        if (f != 0u) { any_live = true; break; }
    }
    if (any_live && copy_stream_) {
        (void)hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_));
    }
    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        if (l < pref_live_.size()) pref_live_[l] = 0u;
        if (l < pref_issued_ids_.size()) pref_issued_ids_[l].clear();
    }
    pending_pred_moe_ = -1;
    shadow_prev_moe_ = -1;
#endif
    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        policy_.release_layer(l);
    }
}

void ExpertTier::reset_stats() {
    policy_.reset_stats();
    bytes_h2d_ = 0;
    stage_bytes_h2d_ = 0;
    dma_enqueue_ms_ = 0.0;
    full_stage_calls_ = 0;
    full_stage_enqueue_ms_ = 0.0;
    verify_calls_ = 0;
    verify_hits_ = 0;
    verify_misses_ = 0;
    max_verify_unique_ = 0;
    verify_h2d_bytes_ = 0;
    verify_d2d_bytes_ = 0;
    pref_issued_ = 0;
    pref_hits_ = 0;
    pref_h2d_bytes_ = 0;
    gpu_hits_ = 0;
    gpu_misses_ = 0;
    gpu_dups_ = 0;
    gpu_bytes_h2d_ = 0;
    cpu_miss_calls_ = 0;
    cpu_miss_experts_ = 0;
    cpu_miss_hits_ = 0;
    cpu_miss_ms_ = 0.0;
    cpu_promo_count_ = 0;
}

ExpertTierStats ExpertTier::stats() const {
    ExpertTierStats out{};
    const auto& ps = policy_.stats();
    out.lookups = ps.lookups + gpu_hits_ + gpu_misses_;
    out.hits = ps.hits + gpu_hits_;
    out.cold_misses = ps.cold_misses + gpu_misses_;
    out.promotions = ps.promotions;
    out.scratch_stages = ps.scratch_stages;
    out.evictions = ps.evictions;
    out.bytes_h2d = bytes_h2d_ + gpu_bytes_h2d_;
    out.stage_bytes_h2d = stage_bytes_h2d_;
    out.dma_enqueue_ms = dma_enqueue_ms_;
    out.full_stage_calls = full_stage_calls_;
    out.full_stage_enqueue_ms = full_stage_enqueue_ms_;
    out.verify_calls = verify_calls_;
    out.verify_hits = verify_hits_;
    out.verify_misses = verify_misses_;
    out.max_verify_unique = max_verify_unique_;
    out.verify_h2d_bytes = verify_h2d_bytes_;
    out.verify_d2d_bytes = verify_d2d_bytes_;
    out.pref_issued = pref_issued_;
    out.pref_hits = pref_hits_;
    out.pref_h2d_bytes = pref_h2d_bytes_;
    out.bw_h2d_gbps = bw_h2d_gbps_;
    out.est_shadow_ms = est_shadow_ms_;
    out.les_active_cap = les_max_copy_;
    out.les_cap_ceiling = les_cap_ceiling_;
    out.les_auto_tune = les_auto_tune_;
    out.gpu_paging = gpu_paging_;
    out.gpu_dup_reuses = gpu_dups_;
    out.cpu_miss = cpu_miss_;
    out.cpu_miss_calls = cpu_miss_calls_;
    out.cpu_miss_experts = cpu_miss_experts_;
    out.cpu_miss_hits = cpu_miss_hits_;
    out.cpu_miss_ms = cpu_miss_ms_;
    out.host_pinned_bytes = host_slab_bytes_;
    out.cache_vram_bytes = vram_pool_bytes_;
    out.stage_vram_bytes = stage_bytes_;
    out.n_moe_layers = n_moe_layers_;
    out.n_experts = n_experts_;
    out.n_perm = policy_.n_perm();
    out.n_scratch = policy_.n_scratch();
    out.n_total = policy_.n_total();
    return out;
}

void* ExpertTier::cpu_miss_out_dev_ptr(uint32_t moe_idx) const {
    if (!cpu_miss_ || !d_cpu_miss_out_ || moe_idx >= n_moe_layers_) return nullptr;
    return d_cpu_miss_out_ + static_cast<size_t>(moe_idx) * cpu_miss_H_;
}

void ExpertTier::stop_cpu_miss_worker() {
    if (!cpu_miss_worker_.joinable()) return;
    cpu_miss_cmd_.store(2, std::memory_order_release);
    cpu_miss_worker_.join();
    cpu_miss_cmd_.store(0, std::memory_order_relaxed);
    cpu_miss_done_.store(true, std::memory_order_relaxed);
}

void ExpertTier::cpu_miss_worker_loop() {
    for (;;) {
        int cmd = cpu_miss_cmd_.load(std::memory_order_acquire);
        while (cmd == 0) {
#if defined(_MSC_VER) || defined(__x86_64__)
            _mm_pause();
#endif
            cmd = cpu_miss_cmd_.load(std::memory_order_acquire);
        }
        if (cmd == 2) return;
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t mi = cpu_job_mi_;
        uint32_t n_miss = cpu_job_n_miss_;
        uint16_t* out_ptr = h_cpu_miss_out_pin_ + static_cast<size_t>(mi) * cpu_miss_H_;
        if (n_miss > 0u) {
            const LayerMeta& lm = layers_[mi];
            const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
            const PlaneInfo& p_w13 = lm.planes[static_cast<size_t>(MoETensorKind::GateW)];
            const PlaneInfo& p_ws13 = lm.planes[static_cast<size_t>(MoETensorKind::GateS)];
            const PlaneInfo& p_w2 = lm.planes[static_cast<size_t>(MoETensorKind::UpW)];
            const PlaneInfo& p_ws2 = lm.planes[static_cast<size_t>(MoETensorKind::UpS)];
            const uint32_t N13 = 2u * cpu_miss_I_;
            CpuRowMajorI8ExpertRef* refs = reinterpret_cast<CpuRowMajorI8ExpertRef*>(cpu_refs_buf_.data());
            if (cpu_refs_buf_.size() < static_cast<size_t>(n_miss) * sizeof(CpuRowMajorI8ExpertRef)) {
                cpu_refs_buf_.resize(static_cast<size_t>(n_miss) * sizeof(CpuRowMajorI8ExpertRef));
                refs = reinterpret_cast<CpuRowMajorI8ExpertRef*>(cpu_refs_buf_.data());
            }
            for (uint32_t i = 0; i < n_miss; ++i) {
                const int32_t er = cpu_job_experts_[i];
                if (er < 0 || static_cast<uint32_t>(er) >= n_experts_) {
                    std::fprintf(stderr, "[cpu_miss] BAD expert id=%d at mi=%u i=%u/%u\n", er, mi, i, n_miss);
                    std::memset(out_ptr, 0, static_cast<size_t>(cpu_miss_H_) * sizeof(uint16_t));
                    n_miss = 0;
                    break;
                }
                const uint32_t e = static_cast<uint32_t>(er);
                const uint8_t* src_e = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes;
                refs[i].w13 = reinterpret_cast<const int8_t*>(src_e + p_w13.slab_offset);
                refs[i].ws13 = reinterpret_cast<const uint16_t*>(src_e + p_ws13.slab_offset);
                refs[i].w13_row_sum = cpu_w13_row_sums_[mi].data() + static_cast<size_t>(e) * N13;
                refs[i].w2 = reinterpret_cast<const int8_t*>(src_e + p_w2.slab_offset);
                refs[i].ws2 = reinterpret_cast<const uint16_t*>(src_e + p_ws2.slab_offset);
                refs[i].w2_row_sum = cpu_w2_row_sums_[mi].data() + static_cast<size_t>(e) * cpu_miss_H_;
            }
            if (n_miss > 0u) {
                (void)cpu_inkling_moe_i8_m1_cpu(
                    h_cpu_act_pin_, cpu_miss_H_, cpu_miss_I_,
                    cpu_miss_gate_cap_, cpu_miss_up_cap_,
                    refs, cpu_job_weights_.data(), n_miss,
                    out_ptr, cpu_miss_pool_.get());
            }
        } else {
            std::memset(out_ptr, 0, static_cast<size_t>(cpu_miss_H_) * sizeof(uint16_t));
        }
        cpu_miss_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        cpu_miss_cmd_.store(0, std::memory_order_relaxed);
        cpu_miss_done_.store(true, std::memory_order_release);
    }
}

void ExpertTier::stage_cpu_miss_ptrs(uint32_t moe_idx, void* topk_ids_dev, void* topk_w_dev,
                                     int64_t m, int64_t top_k) {
    cpu_pending_mi_ = moe_idx;
    cpu_pending_ids_dev_ = topk_ids_dev;
    cpu_pending_w_dev_ = topk_w_dev;
    cpu_pending_m_ = m;
    cpu_pending_k_ = top_k;
}

Status ExpertTier::launch_cpu_miss(uint32_t moe_idx, void* act_bf16_dev, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)act_bf16_dev; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier CPU-miss requires HIP");
#else
    if (!cpu_miss_ || moe_idx >= n_moe_layers_ || !cpu_pending_ids_dev_ || !cpu_pending_w_dev_ || !act_bf16_dev) {
        return Status::error(StatusCode::InvalidArg, "ExpertTier::launch_cpu_miss invalid args");
    }
    const size_t n_req = static_cast<size_t>(cpu_pending_m_) * static_cast<size_t>(cpu_pending_k_);
    if (cpu_pending_m_ != 1 || n_req > h_ids_cap_) {
        return Status::error(StatusCode::Unsupported, "ExpertTier::launch_cpu_miss only supports M=1");
    }
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    if (hipMemcpyAsync(h_ids_pin_, cpu_pending_ids_dev_, n_req * sizeof(int32_t), hipMemcpyDeviceToHost, hs) != hipSuccess ||
        hipMemcpyAsync(h_cpu_w_pin_, cpu_pending_w_dev_, n_req * sizeof(float), hipMemcpyDeviceToHost, hs) != hipSuccess ||
        hipMemcpyAsync(h_cpu_act_pin_, act_bf16_dev, static_cast<size_t>(cpu_miss_H_) * sizeof(uint16_t), hipMemcpyDeviceToHost, hs) != hipSuccess ||
        hipStreamSynchronize(hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier CPU-miss D2H failed");
    }

    // Ensure previous layer's worker job has finished before reusing job buffers.
    while (!cpu_miss_done_.load(std::memory_order_acquire)) {
#if defined(_MSC_VER) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    policy_.begin_layer_step(moe_idx);
    cpu_job_experts_.clear();
    cpu_job_weights_.clear();
    uint64_t layer_hits = 0;
    // Pass 1: resolve and pre-pin all VRAM hits before any async promotion picks a victim.
    for (size_t i = 0; i < n_req; ++i) {
        const int32_t e = h_ids_pin_[i];
        const int32_t slot = policy_.touch_resident_hit(moe_idx, e, true);
        if (slot >= 0) {
            h_slots_pin_[i] = slot;
            ++layer_hits;
        } else {
            h_slots_pin_[i] = -1;
            cpu_job_experts_.push_back(e);
            cpu_job_weights_.push_back(h_cpu_w_pin_[i]);
        }
    }
    ++cpu_miss_calls_;
    cpu_miss_hits_ += layer_hits;
    cpu_miss_experts_ += cpu_job_experts_.size();

    // Wait ONLY on this layer's previous async promotion event (if any).
    if (moe_idx < cpu_promo_pending_.size() && cpu_promo_pending_[moe_idx] != 0u && cpu_promo_evs_[moe_idx]) {
        (void)hipStreamWaitEvent(hs, static_cast<hipEvent_t>(cpu_promo_evs_[moe_idx]), 0);
        cpu_promo_pending_[moe_idx] = 0u;
    }

    // Immediately push remapped slot IDs back to GPU so hit experts start running NOW.
    if (hipMemcpyAsync(cpu_pending_ids_dev_, h_slots_pin_, n_req * sizeof(int32_t), hipMemcpyHostToDevice, hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier CPU-miss H2D slot remap failed");
    }

    // Kick off CPU worker thread concurrently with GPU hit-expert kernels.
    cpu_job_mi_ = moe_idx;
    cpu_job_n_miss_ = static_cast<uint32_t>(cpu_job_experts_.size());
    cpu_miss_done_.store(false, std::memory_order_relaxed);
    cpu_miss_cmd_.store(1, std::memory_order_release);

    // Async promote missed experts into unpinned VRAM LRU slots on copy_stream_
    // so future tokens hit in VRAM while CPU handles THIS token immediately.
    if (cpu_promo_mode_ != 2 && !cpu_job_experts_.empty() && copy_stream_ &&
        moe_idx < cpu_promo_evs_.size() && cpu_promo_evs_[moe_idx] && policy_.n_perm() > 0u) {
        hipStream_t cs = static_cast<hipStream_t>(copy_stream_);
        const LayerMeta& lm = layers_[moe_idx];
        const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
        uint8_t* layer_vram = static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset;
        const uint64_t tick = ++cpu_layer_tick_[moe_idx];
        const size_t lm_base = static_cast<size_t>(moe_idx) * n_experts_;
        const uint64_t win = policy_.n_perm() > 0u ? 64u : 0u;
        bool queued_any = false;
        uint64_t promo_bytes = 0;
        for (int32_t e : cpu_job_experts_) {
            if (e < 0 || static_cast<uint32_t>(e) >= n_experts_) continue;
            if (cpu_promo_mode_ == 1) {
                const uint64_t prev = cpu_last_miss_[lm_base + static_cast<size_t>(e)];
                cpu_last_miss_[lm_base + static_cast<size_t>(e)] = tick;
                if (prev == 0u || (tick - prev) > win) continue;
            }
            const int32_t dst_slot = policy_.insert_if_unpinned(moe_idx, e);
            if (dst_slot < 0) continue;
            const uint8_t* src_e = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes;
            for (size_t k = 0; k < n_planes_; ++k) {
                const PlaneInfo& pi = lm.planes[k];
                if (pi.expert_bytes == 0u) continue;
                uint8_t* dst = layer_vram + pi.vram_offset + static_cast<size_t>(dst_slot) * pi.expert_bytes;
                if (hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs) == hipSuccess) {
                    promo_bytes += pi.expert_bytes;
                    queued_any = true;
                }
            }
            ++cpu_promo_count_;
        }
        if (queued_any) {
            bytes_h2d_ += promo_bytes;
            (void)hipEventRecord(static_cast<hipEvent_t>(cpu_promo_evs_[moe_idx]), cs);
            cpu_promo_pending_[moe_idx] = 1u;
        }
    }
    return Status::ok();
#endif
}

Status ExpertTier::finish_cpu_miss(uint32_t moe_idx, void* compute_stream) {
    (void)moe_idx;
    (void)compute_stream;
    if (!cpu_miss_) return Status::ok();
    while (!cpu_miss_done_.load(std::memory_order_acquire)) {
#if defined(_MSC_VER) || defined(__x86_64__)
        _mm_pause();
#endif
    }
    return Status::ok();
}

} // namespace loom
