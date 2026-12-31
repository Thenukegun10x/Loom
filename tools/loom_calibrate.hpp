#pragma once

#include "loom/types.hpp"
#include "loom/weight_store.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace loom {

// Source safetensors metadata passed from loom_pack to the streaming calibrator.
struct CalibTensorRef {
    std::string name;
    std::string shard_path;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    DType dtype = DType::Invalid;
    std::vector<int64_t> shape;

    // Optional block-scaled FP8 companion metadata.
    bool has_fp8_scale = false;
    std::string fp8_scale_shard;
    uint64_t fp8_scale_offset = 0;
    uint64_t fp8_scale_bytes = 0;
    DType fp8_scale_dtype = DType::FP16;
    int64_t fp8_scale_rows = 0;
    int64_t fp8_scale_cols = 0;
    int64_t fp8_block_n = 128;
    int64_t fp8_block_k = 128;
};

struct CalibConfig {
    std::string model_dir;
    std::string calib_text_path;   // --calibrate <utf8.txt> (tokenized via <model-dir>/tokenizer.json)
    std::string calib_ids_arg;     // --calib-ids <csv | path>
    uint32_t calib_tokens = 1024;  // --calib-tokens <n>
    uint32_t calib_seq_len = 256;  // --calib-seq-len <n>
    float alpha = 0.2f;            // --calib-alpha <f>
    double min_hits = 16.0;        // --calib-min-hits <f> (empirical-Bayes prior weight for MoE experts)
    std::string device = "auto";   // --calib-device <auto|gpu|cpu>
    std::string out_dir;           // --calib-out <dir> (optional dump of *.smooth.bin + rules_calibrated.json)
    uint32_t default_group_size = 32;
    uint32_t default_rot_block = 128;
    uint64_t default_rot_seed = 1337;
};

struct CalibSmoothData {
    std::vector<uint16_t> data; // Raw IEEE FP16 bits, length = experts * k
    uint32_t experts = 1;       // 1 = shared rank-1 [K], >1 = per-expert rank-2 [E, K]
    int64_t k = 0;
};

struct CalibResult {
    // Keyed by canonical packed weight tensor name:
    //   Llama/Qwen/Mixtral:
    //     model.layers.{l}.self_attn.{q,k,v,o}_proj.weight
    //     model.layers.{l}.mlp.{gate,up,down}_proj.weight
    //     model.layers.{l}.mlp.experts.{gate,up,down}_proj.weight
    //     model.layers.{l}.mlp.shared_expert.{gate,up,down}_proj.weight
    //   LFM2/LFM2.5 MoE:
    //     model.layers.{l}.conv.{in_proj,out_proj}.weight
    //     model.layers.{l}.self_attn.{q,k,v,out_proj|o_proj}.weight
    //     model.layers.{l}.feed_forward.{w1,w2,w3}.weight
    //     model.layers.{l}.feed_forward.experts.{w1,w2,w3}.weight
    //   Muse Glimmer (nested language_model prefix):
    //     model.language_model.layers.{l}.self_attn.{q,k,v,o,gate}_proj.weight
    //     model.language_model.layers.{l}.mlp.{gate,up,down}_proj.weight
    std::map<std::string, CalibSmoothData> smooth_by_tensor;
    size_t tokens_processed = 0;
    size_t layers_processed = 0;
    bool used_gpu = false;
    double elapsed_ms = 0.0;
};

// Runs a single forward-only, layer-by-layer streaming calibration pass over the
// unquantized checkpoint to fit FP16 diagonal smoothing vectors (d) for LLOYD3NZ.
// Supports BF16/FP16/FP32 and block-scaled FP8_E4M3 checkpoints.
Status calibrate_model_smooth(const CalibConfig& cfg,
                              const ModelConfig& mcfg,
                              const std::vector<CalibTensorRef>& tensors,
                              CalibResult& out);

} // namespace loom
