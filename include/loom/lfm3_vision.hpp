#pragma once

#include "loom/graph.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/types.hpp"
#include "loom/weight_store.hpp"

#include <cstdint>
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

} // namespace loom
