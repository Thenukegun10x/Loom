#include "loom/expert_tier.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#if LOOM_HAS_HIP
#include <hip/hip_runtime.h>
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
        case MoETensorKind::GateW: return "mlp.experts.gate_proj.weight";
        case MoETensorKind::GateS: return "mlp.experts.gate_proj.weight.scales";
        case MoETensorKind::UpW:   return "mlp.experts.up_proj.weight";
        case MoETensorKind::UpS:   return "mlp.experts.up_proj.weight.scales";
        case MoETensorKind::DownW: return "mlp.experts.down_proj.weight";
        case MoETensorKind::DownS: return "mlp.experts.down_proj.weight.scales";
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
    constexpr std::string_view kNeedle = ".mlp.experts.";
    if (name.find(kNeedle, kPrefix.size()) == std::string_view::npos) return false;
    return name.ends_with(".gate_proj.weight") ||
           name.ends_with(".gate_proj.weight.scales") ||
           name.ends_with(".up_proj.weight") ||
           name.ends_with(".up_proj.weight.scales") ||
           name.ends_with(".down_proj.weight") ||
           name.ends_with(".down_proj.weight.scales");
}

ExpertTier::~ExpertTier() {
    release();
}

void ExpertTier::release() {
#if LOOM_HAS_HIP
    if (copy_stream_) {
        (void)hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_));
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
    h_ids_cap_ = 0;
    if (stage_base_) { (void)hipFree(stage_base_); stage_base_ = nullptr; }
    stage_bytes_ = 0;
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

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string prefix = "model.layers." + std::to_string(l) + ".";
        const LoomTensorEntry* g = find_tndx(container, prefix + plane_suffix(MoETensorKind::GateW));
        if (!g) continue;
        if (g->rank != 3 || g->dims[0] != static_cast<int64_t>(n_experts_) ||
            g->dtype != DType::INT4_SYM_G) {
            return Status::error(StatusCode::Unsupported,
                                 "--expert-cache-gb currently requires stacked 3D INT4 experts at layer " + std::to_string(l));
        }
        LayerMeta lm{};
        lm.model_layer = l;
        size_t blob = 0;
        for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
            const MoETensorKind tk = static_cast<MoETensorKind>(k);
            const LoomTensorEntry* te = find_tndx(container, prefix + plane_suffix(tk));
            if (!te) {
                return Status::error(StatusCode::NotFound,
                                     "missing MoE tensor for offloading: " + prefix + plane_suffix(tk));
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
            std::vector<int64_t> dims_v(te->dims.begin(), te->dims.begin() + te->rank);
            if (te->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G) &&
                te->layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK)) {
                pi.base_desc = TensorDesc::make_packed_i4(dims_v, 256u);
            } else {
                const DType dt = te->dtype != DType::Invalid ? te->dtype : DType::INT8;
                pi.base_desc = TensorDesc::make_dense_vec(dt, dims_v, 256u);
            }
        }
        lm.expert_blob_bytes = blob;
        if (first_moe_layer_ == cfg.num_hidden_layers) first_moe_layer_ = l;
        model_to_moe_[l] = static_cast<int32_t>(layers_.size());
        layers_.push_back(lm);
    }

    if (layers_.empty()) {
        return Status::error(StatusCode::Unsupported, "--expert-cache-gb found no INT4 stacked MoE layers");
    }
    n_moe_layers_ = static_cast<uint32_t>(layers_.size());

    // Compute per-layer VRAM slot counts from cache_budget_gb.
    // All MoE layers share uniform blob bytes in MiniCPM5; sum across layers to stay general.
    size_t one_slot_all_layers = 0;
    size_t max_layer_full_bytes = 0;
    size_t total_host_bytes = 0;
    for (LayerMeta& lm : layers_) {
        size_t per_slot_aligned = 0;
        for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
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

    // Allocate single contiguous pinned host slab.
    hipError_t he = hipHostMalloc(&host_slab_, total_host_bytes, hipHostMallocDefault);
    if (he != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory,
                             std::string("ExpertTier hipHostMalloc failed: ") + hipGetErrorString(he));
    }
    host_slab_bytes_ = total_host_bytes;

    // Stream routed experts from .loom directly into the repacked per-expert pinned host slab.
    std::ifstream in(container.path(), std::ios::binary);
    if (!in) {
        release();
        return Status::error(StatusCode::NotFound, "failed opening .loom for expert offload: " + container.path());
    }
    std::vector<uint8_t> tmp;
    for (const LayerMeta& lm : layers_) {
        uint8_t* layer_host = static_cast<uint8_t*>(host_slab_) + lm.host_layer_offset;
        for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
            const PlaneInfo& pi = lm.planes[k];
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
        for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
            lm.planes[k].vram_offset = lo;
            lo += align_up_256(lm.planes[k].expert_bytes * n_total);
        }
        vram_off += lo;
    }
    he = hipMalloc(&vram_pool_, vram_off);
    if (he != hipSuccess) {
        release();
        return Status::error(StatusCode::OutOfMemory,
                             std::string("ExpertTier VRAM pool hipMalloc failed: ") + hipGetErrorString(he));
    }
    vram_pool_bytes_ = vram_off;

    // Optional full-layer reusable staging buffer for prefill / multi-token verify.
    if (tier_cfg.allocate_full_stage) {
        for (LayerMeta& lm : layers_) {
            size_t so = 0;
            for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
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

    h_ids_cap_ = std::max<size_t>(static_cast<size_t>(top_k_) * 16u, 256u);
    if (hipHostMalloc(&h_ids_pin_, h_ids_cap_ * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(&h_slots_pin_, h_ids_cap_ * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) {
        release();
        return Status::error(StatusCode::OutOfMemory, "ExpertTier failed allocating pinned ID buffers");
    }

    // Pre-allocate reusable per-call scratch vectors to avoid hot-path heap allocations.
    copies_.reserve(n_experts_);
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
                for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
                    const PlaneInfo& pi = lm.planes[k];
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

    (void)compute_stream;
    active_ = true;
    std::fprintf(stderr,
                 "[expert_tier] active: layers=%u E=%u K=%u perm=%u scratch=%u total=%u "
                 "cache_vram=%.2f MiB pf_stage=%.2f MiB host_pinned=%.2f MiB\n",
                 n_moe_layers_, n_experts_, top_k_, policy_.n_perm(), policy_.n_scratch(), policy_.n_total(),
                 static_cast<double>(vram_pool_bytes_) / (1024.0 * 1024.0),
                 static_cast<double>(stage_bytes_) / (1024.0 * 1024.0),
                 static_cast<double>(host_slab_bytes_) / (1024.0 * 1024.0));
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
    hipError_t he = hipMemcpyAsync(h_ids_pin_, topk_ids_dev, n_req * sizeof(int32_t), hipMemcpyDeviceToHost, hs);
    if (he != hipSuccess || hipStreamSynchronize(hs) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "ExpertTier D2H topk_ids failed");
    }

    // 2. Resolve slots via pure-CPU LRU (+ optional scratch) policy.
    if (!policy_.resolve_layer(moe_idx, h_ids_pin_, n_req, h_slots_pin_, copies_)) {
        return Status::error(StatusCode::Internal,
                             "ExpertTier slot resolution failed at moe layer " + std::to_string(moe_idx));
    }

    // 3. Issue async H2D DMAs on copy_stream for any misses (6 planes per expert).
    if (!copies_.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        const LayerMeta& lm = layers_[moe_idx];
        const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
        uint8_t* layer_vram = static_cast<uint8_t*>(vram_pool_) + lm.vram_layer_offset;
        uint64_t layer_bytes = 0;

        for (const ExpertCachePolicy::CopyOp& op : copies_) {
            const uint8_t* src_e = layer_host + static_cast<size_t>(op.expert) * lm.expert_blob_bytes;
            for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
                const PlaneInfo& pi = lm.planes[k];
                uint8_t* dst = layer_vram + pi.vram_offset + static_cast<size_t>(op.slot) * pi.expert_bytes;
                he = hipMemcpyAsync(dst, src_e + pi.slab_offset, pi.expert_bytes, hipMemcpyHostToDevice, cs);
                if (he != hipSuccess) {
                    policy_.release_layer(moe_idx);
                    return Status::error(StatusCode::BackendError,
                                         std::string("ExpertTier H2D miss copy failed: ") + hipGetErrorString(he));
                }
                layer_bytes += pi.expert_bytes;
            }
        }
        if (hipEventRecord(ev, cs) != hipSuccess || hipStreamWaitEvent(hs, ev, 0) != hipSuccess) {
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier copy event handoff failed");
        }
        // CPU enqueue cost only (ROCm 7.2 Windows hipEventElapsedTime is broken for H2D).
        const auto t1 = std::chrono::steady_clock::now();
        dma_enqueue_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
        bytes_h2d_ += layer_bytes;
    }

    // 4. Write remapped slot IDs back into topk_ids_dev in-place before moe_align_sort/gu/down.
    // Note: h_slots_pin_ reuse across layers is safe because entry sync drains the prior call.
    he = hipMemcpyAsync(topk_ids_dev, h_slots_pin_, n_req * sizeof(int32_t), hipMemcpyHostToDevice, hs);
    if (he != hipSuccess) {
        policy_.release_layer(moe_idx);
        return Status::error(StatusCode::BackendError, "ExpertTier H2D slot_ids remap failed");
    }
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
    if (last_staged_moe_ == static_cast<int32_t>(moe_idx)) {
        return Status::ok();
    }
    const auto t0 = std::chrono::steady_clock::now();
    hipStream_t hs = static_cast<hipStream_t>(compute_stream);
    const LayerMeta& lm = layers_[moe_idx];
    const uint8_t* layer_host = static_cast<const uint8_t*>(host_slab_) + lm.host_layer_offset;
    uint8_t* stage = static_cast<uint8_t*>(stage_base_);
    uint64_t layer_bytes = 0;

    for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
        const PlaneInfo& pi = lm.planes[k];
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

Status ExpertTier::stage_sparse_verify(uint32_t moe_idx, void* topk_ids_dev,
                                       int64_t m, int64_t top_k, void* compute_stream) {
#if !LOOM_HAS_HIP
    (void)moe_idx; (void)topk_ids_dev; (void)m; (void)top_k; (void)compute_stream;
    return Status::error(StatusCode::Unsupported, "ExpertTier requires HIP");
#else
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

    // 4. Issue H2D misses on copy_stream_ first so PCIe runs concurrently with D2D hits on hs.
    for (int32_t e : verify_miss_experts_) {
        const uint8_t* src_e = layer_host + static_cast<size_t>(e) * lm.expert_blob_bytes;
        for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
            const PlaneInfo& pi = lm.planes[k];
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

    // 5. Copy resident hits D2D (vram_pool_ -> stage_base_) on compute_stream (disjoint experts).
    for (const VerifyHit& vh : verify_hit_list_) {
        for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
            const PlaneInfo& pi = lm.planes[k];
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

    if (!verify_miss_experts_.empty()) {
        if (hipStreamWaitEvent(hs, ev, 0) != hipSuccess) {
            policy_.release_layer(moe_idx);
            return Status::error(StatusCode::BackendError, "ExpertTier verify event wait failed");
        }
        // 6. Write newly fetched misses back into unpinned LRU slots via D2D so cache stays warm.
        //    Safe: ev wait guarantees H2D finished; insert_if_unpinned never selects busy hit slots.
        for (int32_t e : verify_miss_experts_) {
            const int32_t cache_slot = policy_.insert_if_unpinned(moe_idx, e);
            if (cache_slot < 0) break;
            for (size_t k = 0; k < static_cast<size_t>(MoETensorKind::Count); ++k) {
                const PlaneInfo& pi = lm.planes[k];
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
    verify_h2d_bytes_ = 0;
    verify_d2d_bytes_ = 0;
}

ExpertTierStats ExpertTier::stats() const {
    ExpertTierStats out{};
    const auto& ps = policy_.stats();
    out.lookups = ps.lookups;
    out.hits = ps.hits;
    out.cold_misses = ps.cold_misses;
    out.promotions = ps.promotions;
    out.scratch_stages = ps.scratch_stages;
    out.evictions = ps.evictions;
    out.bytes_h2d = bytes_h2d_;
    out.stage_bytes_h2d = stage_bytes_h2d_;
    out.dma_enqueue_ms = dma_enqueue_ms_;
    out.full_stage_calls = full_stage_calls_;
    out.full_stage_enqueue_ms = full_stage_enqueue_ms_;
    out.verify_calls = verify_calls_;
    out.verify_hits = verify_hits_;
    out.verify_misses = verify_misses_;
    out.verify_h2d_bytes = verify_h2d_bytes_;
    out.verify_d2d_bytes = verify_d2d_bytes_;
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

} // namespace loom
