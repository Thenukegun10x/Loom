#pragma once

#include "loom/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace loom {

// Parsed Llama/MiniCPM5 architecture config (loaded from config.json today,
// or from .loom META section in the future).
struct ModelConfig {
    std::string model_type;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_position_embeddings = 0;
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    bool tie_word_embeddings = false;
    bool use_gated_attention = false;
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    uint32_t n_shared_experts = 0;
    uint32_t first_k_dense_replace = 0;
    double routed_scaling_factor = 1.0;
    bool norm_topk_prob = true;
    bool use_expert_bias = false;
    std::string router_score_fn; // "" = auto ("sigmoid" if router bias exists, else "softmax")
    // Zaya / CCA attention extensions
    uint32_t cca_time0 = 2;
    uint32_t cca_time1 = 2;
    uint32_t router_hidden_size = 256;
    double partial_rotary_factor = 1.0;
    uint32_t rotary_dim = 0; // 0 = head_dim (derived when partial factor is set)
    // Inkling-2-Mini (inkling2_loop) extensions
    uint32_t unpadded_vocab_size = 0;
    uint32_t d_rel = 0;
    uint32_t rel_extent = 1024;
    uint32_t sliding_window_size = 0;
    std::vector<uint32_t> local_layer_ids;
    uint32_t sconv_kernel_size = 4;
    uint32_t n_layers_per_attn_res_block = 6;
    uint32_t log_scaling_n_floor = 8192;
    double log_scaling_alpha = 0.1;
    double qk_l2_clip_threshold = 22.627416997969522;
    double rel_l2_clip_threshold = 8.0;
    double mlp_gate_softcap = 4.0;
    double mlp_up_softcap = 25.0;
    double final_logit_softcapping = 30.0;
    // Muse Glimmer (muse_glimmer) text extensions.
    double post_norm_eps = 1e-8;
    double qk_scale_factor = 1.0;
    double output_multiplier = 1.0;
    bool centered_rmsnorm = false;
    std::vector<double> layer_rope_theta; // per-layer RoPE theta; 0 => NoPE; empty => cfg.rope_theta
    uint32_t loop_core_start = 0;
    uint32_t loop_core_end = 0;
    uint32_t loop_num_passes = 1;
    uint32_t loop_gate_rank = 64;
    uint32_t nvfp4_layer_end = 0;
    // LFM3 tri-hybrid text backbone (conv / full_attention / sliding_attention).
    std::vector<uint8_t> layer_kinds; // 0=conv, 1=full_attention, 2=sliding_attention
    uint32_t conv_cache_size = 0;
    bool conv_bias = false;
    bool use_sandwich_norm = false;
    double rope_theta_sliding = 10000.0;
    int32_t bos_token_id = 0;
    std::vector<int32_t> eos_token_ids;
    DType dtype = DType::BF16;
    // Dory2 looped hybrid GDP/attention/MLP extensions.
    uint32_t n_input_layers = 0;
    uint32_t n_recurrent_layers = 0;
    uint32_t n_output_layers = 0;
    uint32_t n_recurrent_loops = 1;
    uint32_t loop_conditioning_hidden_size = 0;
    uint32_t loop_conditioning_max_loops = 4;
    uint32_t loop_adapter_rank = 0;
    bool loop_input_mixing = false;
    uint32_t linear_num_value_heads = 0;
    uint32_t linear_value_head_dim = 0;
    uint32_t linear_num_key_heads = 0;
    uint32_t linear_key_head_dim = 0;
    uint32_t linear_conv_kernel_dim = 0;
    uint32_t linear_num_householder = 0;
    bool no_rope = false; // NoPE: bypass RoPE on full attention layers (use kv_append directly).
    std::string recurrent_kv_cache_mode; // "" = per_loop, "per_loop", "last_loop"

    bool is_zaya() const { return model_type == "zaya"; }
    bool is_inkling2_loop() const { return model_type == "inkling2_loop"; }
    bool is_lfm3() const { return model_type == "lfm3"; }
    bool is_lfm2_moe() const { return model_type == "lfm2_moe"; }
    bool is_dory2() const { return model_type == "dory2"; }
    bool is_muse_glimmer() const { return model_type == "muse_glimmer"; }
    bool is_lfm_hybrid() const { return is_lfm3() || is_lfm2_moe(); }
    double rope_theta_for_layer(uint32_t l) const {
        if (l < layer_rope_theta.size()) return layer_rope_theta[l];
        return rope_theta;
    }
    bool layer_is_nope(uint32_t l) const {
        if (l < layer_rope_theta.size()) return layer_rope_theta[l] == 0.0;
        return no_rope;
    }
    // layer_kinds value 3 is Dory2's GDP linear_attention sublayer.
    uint8_t dory2_layer_kind(uint32_t l) const {
        return l < layer_kinds.size() ? layer_kinds[l] : static_cast<uint8_t>(0);
    }
    uint8_t lfm3_layer_kind(uint32_t l) const {
        return l < layer_kinds.size() ? layer_kinds[l] : static_cast<uint8_t>(0);
    }
    bool is_inkling_local_layer(uint32_t l) const {
        for (uint32_t id : local_layer_ids) {
            if (id == l) return true;
        }
        return false;
    }
    uint32_t effective_vocab_size() const { return unpadded_vocab_size > 0 ? unpadded_vocab_size : vocab_size; }
    uint32_t effective_rotary_dim() const { return rotary_dim > 0 ? rotary_dim : head_dim; }

    static Status load_json(const std::string& path, ModelConfig& out);
};

struct WeightTensor {
    TensorDesc desc;
    void* device_ptr = nullptr;
    size_t byte_size = 0;
};

// Abstract weight store interface (outside loom_core).
// SafetensorsLoader implements it today; LoomContainer (.loom) plugs in later
// without touching model builders.
class WeightStore {
public:
    virtual ~WeightStore() = default;
    virtual const WeightTensor* find(std::string_view name) const = 0;
    virtual size_t tensor_count() const = 0;
    virtual size_t vram_bytes() const = 0;
};

struct SafetensorsFileEntry {
    std::string name;
    std::string shard_path;
    TensorDesc desc;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
};

class SafetensorsLoader final : public WeightStore {
public:
    SafetensorsLoader() = default;
    ~SafetensorsLoader() override;

    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;
    SafetensorsLoader(SafetensorsLoader&& other) noexcept;
    SafetensorsLoader& operator=(SafetensorsLoader&& other) noexcept;

    // CPU-only validated header scan (no GPU allocation).
    static Status scan_dir(const std::string& model_dir, std::vector<SafetensorsFileEntry>& out);
    // CPU-only validated header scan of one safetensors file.
    static Status scan_file(const std::string& path, std::vector<SafetensorsFileEntry>& out);

    // Validates header safely (checked 64-bit offsets, bounded JSON depth/size)
    // and streams all tensors into one 256B-aligned VRAM slab.
    static Status load_file(const std::string& path, SafetensorsLoader& out);

    // Loads either <dir>/model-00000-of-00001.safetensors, <dir>/model.safetensors,
    // or all unique shards listed in <dir>/model.safetensors.index.json.
    static Status load_dir(const std::string& model_dir, SafetensorsLoader& out);

    const WeightTensor* find(std::string_view name) const override;
    size_t tensor_count() const override { return tensors_.size(); }
    size_t vram_bytes() const override { return slab_bytes_; }

private:
    void release();

    void* slab_ptr_ = nullptr;
    size_t slab_bytes_ = 0;
    std::unordered_map<std::string, WeightTensor> tensors_;
};

} // namespace loom
