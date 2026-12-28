#pragma once

#include "loom/graph.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/types.hpp"
#include "loom/weight_store.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace loom {

struct Lfm3VisionConfig {
    int64_t hidden_size = 1024;
    int64_t intermediate_size = 2560;
    int64_t num_hidden_layers = 14;
    int64_t num_attention_heads = 16;
    int64_t num_key_value_heads = 8;
    int64_t in_channels = 3;
    int64_t patch_size = 16;
    int64_t temporal_patch_size = 2;
    int64_t spatial_merge_size = 2;
    int64_t downsample_factor = 2;
    int64_t projector_hidden_size = 4096;
    int64_t text_hidden_size = 2048;
    double norm_eps = 1e-5;
    double projector_layer_norm_eps = 1e-6;
    double rope_theta = 1000000.0;
    // Per-layer kind: 0 = conv, 1 = full_attention.
    std::vector<uint8_t> layer_is_attn;

    static Status from_loom(const LoomContainer& vloom, Lfm3VisionConfig& out);
};

// Computes axial 2D RoPE cos/sin tables in BF16 for a single image frame of
// patch grid [H, W] ordered by merge blocks of size `merge x merge`.
// Output shape is [H * W, head_dim / 2] matching core.rope(interleaved=false).
void build_lfm3_vision_axial_rope_bf16(
    int H, int W, int merge, int head_dim, double rope_theta,
    std::vector<uint16_t>& out_cos, std::vector<uint16_t>& out_sin);

struct VisionInputBind {
    uint32_t input_index = 0;
    void* device_ptr = nullptr;
};

// Builds the 14-layer LFM3-VL / LFM3-Omni vision encoder + multimodal projector graph.
// Inputs:
//   pixel_values: BF16 [H*W, in_channels*temporal_patch_size*patch_size*patch_size]
//   pos_ids:      INT32 [H*W]  (0..H*W-1)
//   cos_buf:      BF16 [H*W, head_dim/2]
//   sin_buf:      BF16 [H*W, head_dim/2]
// Output:
//   vis_embeds:   BF16 [(H*W)/(downsample^2), text_hidden_size]
Status build_lfm3_vision_graph(
    const OpsetRegistry& opset,
    const Lfm3VisionConfig& vcfg,
    const WeightStore& weights,
    const LoomContainer* vloom,
    int H, int W,
    void* d_pixels, void* d_pos_ids, void* d_cos, void* d_sin,
    Graph& out_graph, std::vector<VisionInputBind>& out_binds);

// Decodes encoded image bytes (PNG, JPEG, BMP, GIF, TIFF, WebP via WIC on Windows)
// into tightly-packed 8-bit RGB [out_h * out_w * 3].
Status decode_image_rgb(
    const uint8_t* data, size_t size,
    int& out_w, int& out_h, std::vector<uint8_t>& out_rgb);

// Matches image_processing_lfm3_vl.py smart_resize().
Status smart_resize_lfm3(
    int height, int width, int factor, int min_pixels, int max_pixels,
    int& out_h, int& out_w);

// Resizes RGB uint8 [in_h, in_w, 3], normalizes with mean=0.5, std=0.5, and
// patchifies in LFM3 merge-block order [grid_h * grid_w, patch_dim] BF16.
Status preprocess_lfm3_image_bf16(
    const uint8_t* rgb, int in_w, int in_h,
    const Lfm3VisionConfig& vcfg,
    int min_pixels, int max_pixels,
    int& out_grid_h, int& out_grid_w,
    std::vector<uint16_t>& out_pixels_bf16);

// Stateful GPU runner for LFM3-VL / LFM3-Omni vision companion (.vloom).
class Lfm3VisionRunner {
public:
    Lfm3VisionRunner() = default;
    ~Lfm3VisionRunner();
    Lfm3VisionRunner(const Lfm3VisionRunner&) = delete;
    Lfm3VisionRunner& operator=(const Lfm3VisionRunner&) = delete;

    Status load(const std::string& vloom_path, const LoomContainer& text_loom,
                const OpsetRegistry& opset, const KernelRegistry& kernels,
                const std::string& target_arch, int device_index);

    bool is_loaded() const { return loaded_; }
    const Lfm3VisionConfig& config() const { return vcfg_; }
    const std::string& summary() const { return summary_; }
    size_t tensor_count() const { return vloom_ ? vloom_->tensor_count() : 0u; }

    // Encodes raw encoded image bytes (PNG/JPEG/...) into host BF16 embeddings
    // of shape [out_num_tokens, text_hidden_size].
    Status encode_image_bytes(
        const uint8_t* data, size_t size,
        std::vector<uint16_t>& out_embeds_bf16,
        int& out_num_tokens,
        int min_pixels = 65536, int max_pixels = 524288);

private:
    bool loaded_ = false;
    Lfm3VisionConfig vcfg_{};
    std::unique_ptr<LoomContainer> vloom_;
    const OpsetRegistry* opset_ = nullptr;
    const KernelRegistry* kernels_ = nullptr;
    std::string target_arch_ = "gfx1201";
    int dev_idx_ = -1;
    std::string summary_;

    int cached_gh_ = 0;
    int cached_gw_ = 0;
    Executable exec_{};
    std::vector<uint32_t> in_indices_;
    std::vector<void*> in_ptrs_;
    void* d_pixels_ = nullptr;
    void* d_pos_ids_ = nullptr;
    void* d_cos_ = nullptr;
    void* d_sin_ = nullptr;
    void* stream_ = nullptr;
    void free_grid_buffers();
};

} // namespace loom
