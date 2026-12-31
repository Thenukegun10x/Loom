#pragma once

#include "loom/loom_container.hpp"
#include "loom/sampler.hpp"
#include "loom/tokenizer.hpp"
#include "loom/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace loom {

enum class DraftMode : uint8_t {
    // Use DSpark when loaded AND sampling is greedy; auto-fallback to M=1 decode otherwise.
    Auto = 0,
    ForceOff = 1,
    // Fail with InvalidArg if draft is not loaded or sampling is non-greedy.
    ForceOn = 2,
};

enum class FinishReason : uint8_t {
    Stop = 0,
    Length = 1,
    Cancelled = 2,
};

struct EngineConfig {
    std::string model_path;
    std::string draft_model_path;
    std::string vision_path;
    std::string audio_path;
    std::string kv_dtype = "bf16";      // "bf16" or "int8"
    uint32_t max_seq = 4096;
    uint32_t chunk_size = 1024;
    int32_t act_group = -1;             // -1 = auto from QMET
    int32_t draft_window = -1;          // -1 auto, 0 unlimited, >0 explicit tokens
    int32_t draft_cap = -1;             // -1 = full block_size, else [1..block_size]
    double conf_threshold = 0.0;        // >0 enables confidence-scheduled truncation
    double expert_cache_gb = 0.0;       // >0 enables MoE expert offloading (VRAM LRU+scratch cache budget in GB)
    int32_t les_k = -1;                 // -1 = auto (default 16 when offloaded), 0 = off, >0 = explicit top-K (max 32)
    uint32_t les_max_copy = 0u;         // 0 = auto (startup BW/shadow probe + online precision guard), >0 = fixed cap
    int32_t gpu_paging = -1;            // -1 = auto (single HIP graph via mapped pinned RAM), 0 = off, 1 = force on
    bool cpu_miss = false;              // Compute missed Inkling L20+ INT8 experts on CPU (zero-copy row-major vpdpbusd)
    int32_t cpu_miss_threads = 0;       // 0 = auto (physical cores, capped at 8)
    bool offload_embeddings = false;    // Pin untied BF16 embedding table in RAM (saves VRAM even when resident)
    int32_t loops = 0;                  // Dory2: recurrent loop count (0 = model default, else 1..8)
    int32_t draft_loops = 0;            // Dory2: self-speculative draft loop count (0 = off unless --draft-cap set, else 1..loops-1)
    bool last_loop = false;             // Dory2: share one KV slot across recurrent loops (keeps last loop's KV)
    std::string target_arch = "gfx1201";
    int device_index = -1;              // -1 = auto-select matching target_arch
    bool enable_hip_graph = true;
    bool verbose = false;
};

struct DraftInfo {
    bool loaded = false;
    bool single_forward = false;
    bool dflash2 = false;
    std::string arch;
    int64_t num_layers = 0;
    int64_t hidden_size = 0;
    int64_t block_size = 0;
    int64_t draft_steps = 0;
    size_t num_taps = 0;
    int64_t markov_rank = 0;
    int64_t selector_rank = 0;
    int64_t selector_top_k = 0;
    bool own_embed = false;
    bool own_lm_head = false;
    int64_t window_tokens = 0;
    bool window_unlimited = false;
    bool fast_markov = false;
    int64_t fast_markov_steps = 0;
    size_t fast_markov_ws_bytes = 0;
    size_t vram_bytes = 0;
};

struct TokenEvent {
    int32_t token_id = 0;
    double logprob = 0.0;               // 0.0 for greedy; sampled logprob otherwise
    bool is_eos = false;
    size_t step_index = 0;              // 0-based index in generated_ids
};

enum class MediaKind : uint8_t {
    Image = 0,
    Audio = 1,
};

struct MediaAttachment {
    MediaKind kind = MediaKind::Image;
    std::string mime_type;              // e.g. "image/png", "audio/wav"
    std::string format;                 // e.g. "png", "jpeg", "wav", "mp3"
    std::string url;                    // optional remote URL when bytes are empty
    std::vector<uint8_t> bytes;         // decoded raw payload bytes
};

struct GenerateRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<MediaAttachment> media;
    int32_t max_new_tokens = 32;
    SamplerConfig sampler{};            // Default greedy when caller sets temperature=0
    bool ignore_eos = false;
    DraftMode draft_mode = DraftMode::Auto;
    bool reuse_prefix = true;           // Reuse in-VRAM KV longest common prefix across turns
    std::vector<size_t> prefix_checkpoints; // Optional extra token boundaries to checkpoint for hybrid prefix reuse
    std::string prefix_cache_path;      // Optional disk prefix cache file (save & load)
    bool capture_prefill_logits = false;
    const std::atomic<bool>* cancel = nullptr;
    // Invoked once per committed token. Returning false cancels generation immediately.
    std::function<bool(const TokenEvent&)> on_token;
};

struct GenerateResult {
    std::vector<int32_t> generated_ids;
    FinishReason finish_reason = FinishReason::Stop;
    size_t prompt_tokens = 0;
    size_t cached_tokens = 0;           // Prefix tokens reused from VRAM or disk cache
    size_t completion_tokens = 0;       // generated_ids.size()
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool used_draft = false;
    int spec_rounds = 0;
    int spec_proposed = 0;
    int spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_markov_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_ctx_ms = 0.0;
    uint64_t prefill_replays = 0;
    uint64_t decode_replays = 0;
    bool prefix_cache_disk_hit = false;
    bool prefix_cache_disk_saved = false;
    std::vector<uint16_t> prefill_logits_bf16;
};

struct ProfileEntry {
    std::string label;
    double total_ms = 0.0;
    uint32_t count = 0;
    bool host_only = false; // zero-GPU-work view node (intentionally not timed)
};

struct ProfileSection {
    std::string name;
    std::vector<ProfileEntry> entries;
    double wall_ms = 0.0;       // event-free graph wall time (per iteration)
    double event_sum_ms = 0.0;  // sum of timed event buckets
    uint32_t host_view_count = 0;
};

struct ProfileReport {
    std::vector<ProfileSection> sections;
};

struct GenerateAudioResult {
    std::vector<uint8_t> wav_bytes;
    int num_frames = 0;
    int sample_rate = 24000;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double codec_ms = 0.0;
    FinishReason finish_reason = FinishReason::Stop;
};

// Persistent, single-GPU inference engine with HIP Graph execution, optional
// DSpark speculative drafting + GPU Markov chain, in-VRAM prefix reuse, and
// serialized thread-safe `generate()` calls ready to back an HTTP/SSE server.
//
// No HIP or FlyDSL headers are exposed here so server code stays backend-free.
class LoomEngine {
public:
    ~LoomEngine();
    LoomEngine(const LoomEngine&) = delete;
    LoomEngine& operator=(const LoomEngine&) = delete;

    static Status create(const EngineConfig& cfg, std::unique_ptr<LoomEngine>& out);

    // Executes one generation request synchronously (invoking req.on_token on
    // the calling thread as tokens commit). Safe to call concurrently from
    // multiple HTTP handler threads; requests serialize internally while
    // `req.cancel` can be set asynchronously from any thread.
    Status generate(const GenerateRequest& req, GenerateResult& out);

    // Generates 24 kHz WAV speech audio using LFM3-Omni depth decoder + LiquidCodec.
    Status generate_audio(const std::vector<int32_t>& prompt_ids, int max_frames, GenerateAudioResult& out);

    // Drops any cached in-VRAM KV prefix (forces full prefill on next request).
    void clear_prefix_cache();

    // Runs per-node HIP event profiling on the compiled graphs plus event-free
    // wall timing; prefill uses the last request prompt's token layout.
    Status profile(size_t prompt_len, ProfileReport& out);

    const ModelConfig& model_config() const;
    bool has_tokenizer() const;
    const Tokenizer& tokenizer() const;
    const std::string& chat_template() const;
    bool has_draft() const;
    const DraftInfo& draft_info() const;
    bool is_loom_container() const;
    size_t tensor_count() const;
    size_t weight_vram_bytes() const;
    size_t kv_vram_bytes() const;
    double load_ms() const;
    uint32_t max_seq() const;
    uint32_t chunk_size() const;
    int device_index() const;
    const std::string& device_name() const;
    const std::string& device_arch() const;
    const std::string& vision_summary() const;
    bool has_vision() const;
    const std::string& audio_summary() const;
    bool has_audio() const;
    size_t decode_node_count() const;
    size_t decode_arena_bytes() const;
    size_t decode_workspace_bytes() const;
    bool decode_hip_graph_eligible() const;
    size_t verify_node_count() const;
    size_t verify_arena_bytes() const;
    size_t verify_workspace_bytes() const;
    size_t block_node_count() const;
    size_t block_arena_bytes() const;
    size_t block_workspace_bytes() const;
    bool has_expert_tier() const;
    std::string expert_tier_summary() const;

private:
    LoomEngine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Windows ROCm dual-adapter workaround: when offloading MoE experts
// (expert_cache_gb > 0) with HIP_VISIBLE_DEVICES unset and multiple HIP
// devices visible, re-execs the current executable once with
// HIP_VISIBLE_DEVICES=<selected_idx> so hipHostMalloc is not double-accounted
// across iGPU + dGPU (which halves WDDM's cap and triggers TDR/rc=719 above
// ~7.5 GiB). Returns true when a child process ran (caller should return
// `out_exit_code`). No-op on single-GPU systems, non-Windows, or when
// HIP_VISIBLE_DEVICES is already set.
bool maybe_reexec_single_hip_device(const EngineConfig& cfg, int& out_exit_code);

} // namespace loom
