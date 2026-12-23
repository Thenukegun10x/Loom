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
    std::string router_score_fn; // "" = auto ("sigmoid" if router bias exists, else "softmax")
    // Zaya / CCA attention extensions
    uint32_t cca_time0 = 2;
    uint32_t cca_time1 = 2;
    uint32_t router_hidden_size = 256;
    double partial_rotary_factor = 1.0;
    uint32_t rotary_dim = 0; // 0 = head_dim (derived when partial factor is set)
    int32_t bos_token_id = 0;
    std::vector<int32_t> eos_token_ids;
    DType dtype = DType::BF16;

    bool is_zaya() const { return model_type == "zaya"; }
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
