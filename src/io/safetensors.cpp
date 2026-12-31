#include "loom/weight_store.hpp"
#include "loom_json.hpp"

#ifndef LOOM_HAS_HIP
#define LOOM_HAS_HIP 0
#endif

#if LOOM_HAS_HIP
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom {

namespace {

using io_internal::JsonArray;
using io_internal::JsonObject;
using io_internal::JsonParser;
using io_internal::JsonValue;
using io_internal::kMaxHeaderBytes;
using io_internal::get_u32;
using io_internal::read_file_text;

constexpr size_t kMaxTensors = 65536u;
constexpr size_t kWeightAlign = 256u;
#if LOOM_HAS_HIP
constexpr size_t kChunkBytes = 16u * 1024u * 1024u;
#endif

bool st_dtype_to_loom(std::string_view dt, DType& out) {
    if (dt == "F32") { out = DType::FP32; return true; }
    if (dt == "F16") { out = DType::FP16; return true; }
    if (dt == "BF16") { out = DType::BF16; return true; }
    if (dt == "I8") { out = DType::INT8; return true; }
    if (dt == "I32") { out = DType::INT32; return true; }
    if (dt == "F8_E4M3" || dt == "F8_E4M3FN") {
        out = DType::FP8_E4M3;
        return true;
    }
    return false;
}

#if LOOM_HAS_HIP
bool safe_add(size_t a, size_t b, size_t& out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}
#endif

struct ParsedTensorEntry {
    std::string name;
    TensorDesc desc;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    size_t slab_offset = 0;
};

struct ParsedShard {
    std::string path;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::vector<ParsedTensorEntry> entries;
};

Status parse_shard_header(const std::string& path, ParsedShard& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return Status::error(StatusCode::NotFound, "failed to open safetensors: " + path);
    const auto fsz = in.tellg();
    if (fsz < 8) return Status::error(StatusCode::VerifyFailed, "safetensors file too small: " + path);
    const uint64_t file_size = static_cast<uint64_t>(fsz);
    in.seekg(0, std::ios::beg);

    uint64_t header_len = 0;
    if (!in.read(reinterpret_cast<char*>(&header_len), sizeof(header_len))) {
        return Status::error(StatusCode::VerifyFailed, "failed reading safetensors header length");
    }
    if (header_len == 0 || header_len > kMaxHeaderBytes || header_len > file_size - 8u) {
        return Status::error(StatusCode::VerifyFailed, "safetensors header length out of bounds");
    }

    std::string hdr_str(static_cast<size_t>(header_len), '\0');
    if (!in.read(hdr_str.data(), static_cast<std::streamsize>(header_len))) {
        return Status::error(StatusCode::VerifyFailed, "failed reading safetensors header JSON");
    }

    JsonValue root;
    if (Status st = JsonParser(hdr_str).parse(root); !st) return st;
    if (!root.is_object()) return Status::error(StatusCode::VerifyFailed, "safetensors header must be object");

    const uint64_t data_base = 8u + header_len;
    const uint64_t data_len = file_size - data_base;

    out.path = path;
    out.data_base = data_base;
    out.file_size = file_size;
    out.entries.clear();

    const auto& obj = std::get<JsonObject>(root.v);
    if (obj.size() > kMaxTensors) {
        return Status::error(StatusCode::VerifyFailed, "safetensors tensor count exceeds cap");
    }

    for (const auto& [name, val] : obj) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) return Status::error(StatusCode::VerifyFailed, "invalid tensor entry: " + name);
        const JsonValue* jdt = val.get("dtype");
        const JsonValue* jshape = val.get("shape");
        const JsonValue* joffs = val.get("data_offsets");
        if (!jdt || !jdt->is_string() || !jshape || !jshape->is_array() ||
            !joffs || !joffs->is_array() || std::get<JsonArray>(joffs->v).size() != 2) {
            return Status::error(StatusCode::VerifyFailed, "malformed tensor metadata: " + name);
        }

        DType dt = DType::Invalid;
        if (!st_dtype_to_loom(std::get<std::string>(jdt->v), dt)) {
            return Status::error(StatusCode::Unsupported,
                                 "unsupported safetensors dtype '" + std::get<std::string>(jdt->v) + "' for " + name);
        }

        const auto& sarr = std::get<JsonArray>(jshape->v);
        if (sarr.empty() || sarr.size() > kMaxRank) {
            return Status::error(StatusCode::VerifyFailed, "invalid tensor rank for " + name);
        }
        std::vector<int64_t> dims;
        dims.reserve(sarr.size());
        for (const JsonValue& dv : sarr) {
            if (!dv.is_number()) return Status::error(StatusCode::VerifyFailed, "non-numeric dim for " + name);
            const double d = std::get<double>(dv.v);
            if (d < 0.0) return Status::error(StatusCode::VerifyFailed, "negative dim for " + name);
            dims.push_back(static_cast<int64_t>(d));
        }

        TensorDesc desc = TensorDesc::make_dense_vec(dt, dims, static_cast<uint32_t>(kWeightAlign));
        size_t expected_bytes = 0;
        if (Status st = desc.byte_size(expected_bytes); !st) return st;

        const auto& oarr = std::get<JsonArray>(joffs->v);
        if (!oarr[0].is_number() || !oarr[1].is_number()) {
            return Status::error(StatusCode::VerifyFailed, "non-numeric offsets for " + name);
        }
        const uint64_t o0 = static_cast<uint64_t>(std::get<double>(oarr[0].v));
        const uint64_t o1 = static_cast<uint64_t>(std::get<double>(oarr[1].v));
        if (o1 < o0 || o1 > data_len || (o1 - o0) != expected_bytes) {
            return Status::error(StatusCode::VerifyFailed, "safetensors data_offsets mismatch for " + name);
        }

        ParsedTensorEntry pe;
        pe.name = name;
        pe.desc = desc;
        pe.file_offset = data_base + o0;
        pe.byte_size = o1 - o0;
        out.entries.push_back(std::move(pe));
    }

    // Sort by file offset for sequential disk reads.
    std::sort(out.entries.begin(), out.entries.end(),
              [](const ParsedTensorEntry& a, const ParsedTensorEntry& b) {
                  return a.file_offset < b.file_offset;
              });
    return Status::ok();
}

Status resolve_shard_paths(const std::string& model_dir, std::vector<std::string>& out_paths) {
    namespace fs = std::filesystem;
    out_paths.clear();
    const fs::path dir(model_dir);
    const fs::path single = dir / "model.safetensors";
    const fs::path single0 = dir / "model-00000-of-00001.safetensors";
    const fs::path index = dir / "model.safetensors.index.json";

    if (fs::exists(index)) {
        std::string text;
        if (!read_file_text(index.string(), text, 16u * 1024u * 1024u)) {
            return Status::error(StatusCode::NotFound, "failed to read safetensors index");
        }
        JsonValue root;
        if (Status st = JsonParser(text).parse(root); !st) return st;
        const JsonValue* wmap = root.get("weight_map");
        if (!wmap || !wmap->is_object()) {
            return Status::error(StatusCode::VerifyFailed, "safetensors index missing weight_map");
        }
        std::set<std::string> shard_names;
        for (const auto& [_k, v] : std::get<JsonObject>(wmap->v)) {
            if (!v.is_string()) continue;
            const std::string& fn = std::get<std::string>(v.v);
            if (fn.find('/') != std::string::npos || fn.find('\\') != std::string::npos ||
                fn.find("..") != std::string::npos || fn.find(':') != std::string::npos) {
                return Status::error(StatusCode::VerifyFailed, "unsafe shard filename in index.json: " + fn);
            }
            shard_names.insert((dir / fn).string());
        }
        out_paths.assign(shard_names.begin(), shard_names.end());
        if (out_paths.empty()) return Status::error(StatusCode::NotFound, "index.json lists no shards");
        return Status::ok();
    }
    if (fs::exists(single)) {
        out_paths.push_back(single.string());
        return Status::ok();
    }
    if (fs::exists(single0)) {
        out_paths.push_back(single0.string());
        return Status::ok();
    }
    return Status::error(StatusCode::NotFound, "no safetensors weights found in: " + model_dir);
}

Status load_shards(const std::vector<std::string>& paths,
                   void*& slab_out, size_t& slab_bytes_out,
                   std::unordered_map<std::string, WeightTensor>& map_out) {
#if !LOOM_HAS_HIP
    (void)paths;
    (void)slab_out;
    (void)slab_bytes_out;
    (void)map_out;
    return Status::error(StatusCode::Unsupported, "HIP disabled; cannot load safetensors weights to VRAM");
#else
    std::vector<ParsedShard> shards;
    shards.reserve(paths.size());
    std::set<std::string> seen_names;
    size_t total_bytes = 0;

    for (const std::string& p : paths) {
        ParsedShard sh;
        if (Status st = parse_shard_header(p, sh); !st) return st;
        for (ParsedTensorEntry& e : sh.entries) {
            if (!seen_names.insert(e.name).second) {
                return Status::error(StatusCode::VerifyFailed, "duplicate tensor across shards: " + e.name);
            }
            const size_t aligned = align_up(total_bytes, kWeightAlign);
            e.slab_offset = aligned;
            if (!safe_add(aligned, static_cast<size_t>(e.byte_size), total_bytes)) {
                return Status::error(StatusCode::VerifyFailed, "weight slab size overflow");
            }
        }
        shards.push_back(std::move(sh));
    }

    total_bytes = align_up(total_bytes, kWeightAlign);
    void* slab = nullptr;
    hipError_t he = hipMalloc(&slab, total_bytes);
    if (he != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory,
                             std::string("weight slab hipMalloc failed: ") + hipGetErrorString(he));
    }

    std::vector<uint8_t> bounce(std::min(kChunkBytes, total_bytes));
    std::unordered_map<std::string, WeightTensor> map;
    map.reserve(seen_names.size());

    for (const ParsedShard& sh : shards) {
        std::ifstream in(sh.path, std::ios::binary);
        if (!in) {
            (void)hipFree(slab);
            return Status::error(StatusCode::NotFound, "failed opening shard for streaming: " + sh.path);
        }
        for (const ParsedTensorEntry& e : sh.entries) {
            in.seekg(static_cast<std::streamoff>(e.file_offset), std::ios::beg);
            uint8_t* dst = static_cast<uint8_t*>(slab) + e.slab_offset;
            size_t rem = static_cast<size_t>(e.byte_size);
            size_t off = 0;
            while (rem > 0) {
                const size_t n = std::min(rem, bounce.size());
                if (!in.read(reinterpret_cast<char*>(bounce.data()), static_cast<std::streamsize>(n))) {
                    (void)hipFree(slab);
                    return Status::error(StatusCode::VerifyFailed, "short read on tensor: " + e.name);
                }
                he = hipMemcpy(dst + off, bounce.data(), n, hipMemcpyHostToDevice);
                if (he != hipSuccess) {
                    (void)hipFree(slab);
                    return Status::error(StatusCode::BackendError,
                                         std::string("H2D weight copy failed: ") + hipGetErrorString(he));
                }
                off += n;
                rem -= n;
            }
            WeightTensor wt;
            wt.desc = e.desc;
            wt.device_ptr = dst;
            wt.byte_size = static_cast<size_t>(e.byte_size);
            map.emplace(e.name, wt);
        }
    }

    slab_out = slab;
    slab_bytes_out = total_bytes;
    map_out = std::move(map);
    return Status::ok();
#endif
}

} // namespace

// ---------------- ModelConfig ----------------

Status ModelConfig::load_json(const std::string& path, ModelConfig& out) {
    std::string text;
    if (!read_file_text(path, text, 4u * 1024u * 1024u)) {
        return Status::error(StatusCode::NotFound, "failed to read config.json: " + path);
    }
    JsonValue root;
    if (Status st = JsonParser(text).parse(root); !st) return st;
    if (!root.is_object()) return Status::error(StatusCode::VerifyFailed, "config.json must be object");
    const JsonValue* text_root = &root;
    if (!root.get("hidden_size")) {
        if (const JsonValue* tc = root.get("text_config"); tc && tc->is_object()) {
            text_root = tc;
        }
    }
    const auto& obj = std::get<JsonObject>(text_root->v);

    ModelConfig cfg;
    if (const JsonValue* v = text_root->get("model_type"); v && v->is_string()) {
        cfg.model_type = std::get<std::string>(v->v);
    } else if (const JsonValue* vr = root.get("model_type"); vr && vr->is_string()) {
        cfg.model_type = std::get<std::string>(vr->v);
    }
    if (const JsonValue* vr = root.get("model_type");
        vr && vr->is_string() && std::get<std::string>(vr->v) == "muse_glimmer") {
        cfg.model_type = "muse_glimmer";
    }
    if (!get_u32(obj, "hidden_size", cfg.hidden_size) ||
        !get_u32(obj, "num_hidden_layers", cfg.num_hidden_layers) ||
        !get_u32(obj, "num_attention_heads", cfg.num_attention_heads) ||
        !get_u32(obj, "vocab_size", cfg.vocab_size)) {
        return Status::error(StatusCode::VerifyFailed, "config.json missing required model dimensions");
    }
    (void)get_u32(obj, "intermediate_size", cfg.intermediate_size);
    (void)get_u32(obj, "moe_intermediate_size", cfg.moe_intermediate_size);
    if (cfg.intermediate_size == 0 && cfg.moe_intermediate_size == 0) {
        return Status::error(StatusCode::VerifyFailed, "config.json missing intermediate_size / moe_intermediate_size");
    }
    if (!get_u32(obj, "n_routed_experts", cfg.num_experts)) {
        (void)get_u32(obj, "num_experts", cfg.num_experts);
    }
    (void)get_u32(obj, "num_experts_per_tok", cfg.num_experts_per_tok);
    (void)get_u32(obj, "n_shared_experts", cfg.n_shared_experts);
    if (!get_u32(obj, "first_k_dense_replace", cfg.first_k_dense_replace)) {
        (void)get_u32(obj, "num_dense_layers", cfg.first_k_dense_replace);
    }
    if (const JsonValue* v = root.get("use_gated_attention"); v && v->is_bool()) {
        cfg.use_gated_attention = std::get<bool>(v->v);
    }
    if (const JsonValue* v = root.get("routed_scaling_factor"); v && v->is_number()) {
        cfg.routed_scaling_factor = std::get<double>(v->v);
    }
    if (const JsonValue* v = root.get("norm_topk_prob"); v && v->is_bool()) {
        cfg.norm_topk_prob = std::get<bool>(v->v);
    }
    if (const JsonValue* v = root.get("use_expert_bias"); v && v->is_bool()) {
        cfg.use_expert_bias = std::get<bool>(v->v);
    }
    if (const JsonValue* v = root.get("scoring_func"); v && v->is_string()) {
        cfg.router_score_fn = std::get<std::string>(v->v);
    }
    if (const JsonValue* v = root.get("conv_L_cache"); v && v->is_number()) {
        cfg.conv_cache_size = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const JsonValue* v = root.get("conv_bias"); v && v->is_bool()) {
        cfg.conv_bias = std::get<bool>(v->v);
    }
    if (const JsonValue* v = text_root->get("use_sandwich_norm"); v && v->is_bool()) {
        cfg.use_sandwich_norm = std::get<bool>(v->v);
    }
    (void)get_u32(obj, "sliding_window", cfg.sliding_window_size);
    if (const JsonValue* lt = text_root->get("layer_types"); lt && lt->is_array()) {
        for (const JsonValue& lv : std::get<JsonArray>(lt->v)) {
            if (!lv.is_string()) continue;
            const auto& s = std::get<std::string>(lv.v);
            if (s == "full_attention") cfg.layer_kinds.push_back(1u);
            else if (s == "sliding_attention") cfg.layer_kinds.push_back(2u);
            else if (s == "linear_attention") cfg.layer_kinds.push_back(3u); // Dory2 GDP
            else cfg.layer_kinds.push_back(0u);
        }
    }
    if (const JsonValue* v = root.get("cca_time0"); v && v->is_number()) {
        cfg.cca_time0 = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const JsonValue* v = root.get("cca_time1"); v && v->is_number()) {
        cfg.cca_time1 = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const JsonValue* v = root.get("router_hidden_size"); v && v->is_number()) {
        cfg.router_hidden_size = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const JsonValue* v = text_root->get("partial_rotary_factor"); v && v->is_number()) {
        cfg.partial_rotary_factor = std::get<double>(v->v);
    } else if (const JsonValue* rp = text_root->get("rope_parameters"); rp && rp->is_object()) {
        const auto& ro = std::get<JsonObject>(rp->v);
        if (auto fit = ro.find("full_attention"); fit != ro.end() && fit->second.is_object()) {
            const auto& fo = std::get<JsonObject>(fit->second.v);
            if (auto pit = fo.find("partial_rotary_factor"); pit != fo.end() && pit->second.is_number()) {
                cfg.partial_rotary_factor = std::get<double>(pit->second.v);
            }
        } else {
            for (const auto& kv : ro) {
                if (kv.second.is_object()) {
                    const auto& sub = std::get<JsonObject>(kv.second.v);
                    auto it = sub.find("partial_rotary_factor");
                    if (it != sub.end() && it->second.is_number()) {
                        cfg.partial_rotary_factor = std::get<double>(it->second.v);
                        break;
                    }
                }
            }
        }
    }
    if (!get_u32(obj, "num_key_value_heads", cfg.num_key_value_heads)) {
        cfg.num_key_value_heads = cfg.num_attention_heads;
    }
    if (!get_u32(obj, "head_dim", cfg.head_dim)) {
        if (cfg.num_attention_heads == 0 || (cfg.hidden_size % cfg.num_attention_heads) != 0) {
            return Status::error(StatusCode::VerifyFailed, "config.json cannot infer head_dim");
        }
        cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }
    if (!get_u32(obj, "max_position_embeddings", cfg.max_position_embeddings)) {
        cfg.max_position_embeddings = 4096u;
    }
    if (cfg.partial_rotary_factor > 0.0 && cfg.partial_rotary_factor < 1.0 && cfg.head_dim > 0) {
        const uint32_t rd = static_cast<uint32_t>(cfg.head_dim * cfg.partial_rotary_factor + 0.5);
        cfg.rotary_dim = (rd > 0 && rd <= cfg.head_dim) ? rd : cfg.head_dim;
    } else {
        cfg.rotary_dim = cfg.head_dim;
    }
    if (const JsonValue* v = text_root->get("rms_norm_eps"); v && v->is_number()) {
        cfg.rms_norm_eps = std::get<double>(v->v);
    } else if (const JsonValue* v = text_root->get("norm_eps"); v && v->is_number()) {
        cfg.rms_norm_eps = std::get<double>(v->v);
    }
    if (const JsonValue* v = text_root->get("rope_theta"); v && v->is_number()) {
        cfg.rope_theta = std::get<double>(v->v);
    } else if (const JsonValue* rp = text_root->get("rope_parameters"); rp && rp->is_object()) {
        const auto& ro = std::get<JsonObject>(rp->v);
        if (auto it = ro.find("rope_theta"); it != ro.end() && it->second.is_number()) {
            cfg.rope_theta = std::get<double>(it->second.v);
        }
        if (auto fit = ro.find("full_attention"); fit != ro.end() && fit->second.is_object()) {
            const auto& fo = std::get<JsonObject>(fit->second.v);
            if (auto tit = fo.find("rope_theta"); tit != fo.end() && tit->second.is_number()) {
                cfg.rope_theta = std::get<double>(tit->second.v);
            }
        }
        if (auto sit = ro.find("sliding_attention"); sit != ro.end() && sit->second.is_object()) {
            const auto& so = std::get<JsonObject>(sit->second.v);
            if (auto tit = so.find("rope_theta"); tit != so.end() && tit->second.is_number()) {
                cfg.rope_theta_sliding = std::get<double>(tit->second.v);
            }
        }
    }
    if (const JsonValue* v = root.get("tie_word_embeddings"); v && v->is_bool()) {
        cfg.tie_word_embeddings = std::get<bool>(v->v);
    }
    if (const JsonValue* v = root.get("bos_token_id"); v && v->is_number()) {
        cfg.bos_token_id = static_cast<int32_t>(std::get<double>(v->v));
    }
    if (const JsonValue* v = root.get("eos_token_id")) {
        if (v->is_number()) {
            cfg.eos_token_ids.push_back(static_cast<int32_t>(std::get<double>(v->v)));
        } else if (v->is_array()) {
            for (const JsonValue& ev : std::get<JsonArray>(v->v)) {
                if (ev.is_number()) cfg.eos_token_ids.push_back(static_cast<int32_t>(std::get<double>(ev.v)));
            }
        }
    }
    if (const JsonValue* v = root.get("torch_dtype"); v && v->is_string()) {
        const auto& s = std::get<std::string>(v->v);
        if (s == "float32" || s == "fp32") cfg.dtype = DType::FP32;
        else if (s == "float16" || s == "fp16") cfg.dtype = DType::FP16;
        else cfg.dtype = DType::BF16;
    } else if (const JsonValue* v2 = root.get("dtype"); v2 && v2->is_string()) {
        const auto& s = std::get<std::string>(v2->v);
        if (s == "float32" || s == "fp32") cfg.dtype = DType::FP32;
        else if (s == "float16" || s == "fp16") cfg.dtype = DType::FP16;
        else cfg.dtype = DType::BF16;
    }
    // Dory2 looped hybrid GDP/attention/MLP architecture fields.
    (void)get_u32(obj, "n_input_layers", cfg.n_input_layers);
    (void)get_u32(obj, "n_recurrent_layers", cfg.n_recurrent_layers);
    (void)get_u32(obj, "n_output_layers", cfg.n_output_layers);
    (void)get_u32(obj, "n_recurrent_loops", cfg.n_recurrent_loops);
    (void)get_u32(obj, "loop_conditioning_hidden_size", cfg.loop_conditioning_hidden_size);
    (void)get_u32(obj, "loop_conditioning_max_loops", cfg.loop_conditioning_max_loops);
    (void)get_u32(obj, "loop_adapter_rank", cfg.loop_adapter_rank);
    if (const JsonValue* v = root.get("loop_input_mixing"); v && v->is_bool()) {
        cfg.loop_input_mixing = std::get<bool>(v->v);
    }
    (void)get_u32(obj, "linear_num_value_heads", cfg.linear_num_value_heads);
    (void)get_u32(obj, "linear_value_head_dim", cfg.linear_value_head_dim);
    (void)get_u32(obj, "linear_num_key_heads", cfg.linear_num_key_heads);
    (void)get_u32(obj, "linear_key_head_dim", cfg.linear_key_head_dim);
    (void)get_u32(obj, "linear_conv_kernel_dim", cfg.linear_conv_kernel_dim);
    (void)get_u32(obj, "linear_num_householder", cfg.linear_num_householder);
    if (const JsonValue* v = root.get("no_rope"); v && v->is_bool()) {
        cfg.no_rope = std::get<bool>(v->v);
    } else if (cfg.is_dory2()) {
        cfg.no_rope = true;
    }
    if (const JsonValue* v = root.get("recurrent_kv_cache_mode"); v && v->is_string()) {
        cfg.recurrent_kv_cache_mode = std::get<std::string>(v->v);
    }
    // Muse Glimmer text extensions.
    cfg.centered_rmsnorm = cfg.is_muse_glimmer();
    if (const JsonValue* v = text_root->get("post_norm_eps"); v && v->is_number()) {
        cfg.post_norm_eps = std::get<double>(v->v);
    }
    if (const JsonValue* v = text_root->get("qk_scale_factor"); v && v->is_number()) {
        cfg.qk_scale_factor = std::get<double>(v->v);
    }
    if (const JsonValue* v = text_root->get("output_multiplier"); v && v->is_number()) {
        cfg.output_multiplier = std::get<double>(v->v);
    }
    if (const JsonValue* lrt = text_root->get("layer_rope_theta"); lrt && lrt->is_array()) {
        for (const JsonValue& lv : std::get<JsonArray>(lrt->v)) {
            cfg.layer_rope_theta.push_back(lv.is_number() ? std::get<double>(lv.v) : 0.0);
        }
    }
    if (const JsonValue* v = text_root->get("final_logit_softcapping"); v && v->is_number()) {
        cfg.final_logit_softcapping = std::get<double>(v->v);
    }
    out = std::move(cfg);
    return Status::ok();
}

// ---------------- SafetensorsLoader ----------------

SafetensorsLoader::~SafetensorsLoader() {
    release();
}

SafetensorsLoader::SafetensorsLoader(SafetensorsLoader&& other) noexcept {
    *this = std::move(other);
}

SafetensorsLoader& SafetensorsLoader::operator=(SafetensorsLoader&& other) noexcept {
    if (this != &other) {
        release();
        slab_ptr_ = other.slab_ptr_;
        slab_bytes_ = other.slab_bytes_;
        tensors_ = std::move(other.tensors_);
        other.slab_ptr_ = nullptr;
        other.slab_bytes_ = 0;
    }
    return *this;
}

void SafetensorsLoader::release() {
#if LOOM_HAS_HIP
    if (slab_ptr_) {
        (void)hipFree(slab_ptr_);
        slab_ptr_ = nullptr;
    }
#else
    slab_ptr_ = nullptr;
#endif
    slab_bytes_ = 0;
    tensors_.clear();
}

const WeightTensor* SafetensorsLoader::find(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
}

Status SafetensorsLoader::scan_file(const std::string& path, std::vector<SafetensorsFileEntry>& out) {
    ParsedShard sh;
    if (Status st = parse_shard_header(path, sh); !st) return st;
    std::vector<SafetensorsFileEntry> result;
    result.reserve(sh.entries.size());
    for (const ParsedTensorEntry& e : sh.entries) {
        SafetensorsFileEntry fe;
        fe.name = e.name;
        fe.shard_path = sh.path;
        fe.desc = e.desc;
        fe.file_offset = e.file_offset;
        fe.byte_size = e.byte_size;
        result.push_back(std::move(fe));
    }
    out = std::move(result);
    return Status::ok();
}

Status SafetensorsLoader::scan_dir(const std::string& model_dir, std::vector<SafetensorsFileEntry>& out) {
    std::vector<std::string> paths;
    if (Status st = resolve_shard_paths(model_dir, paths); !st) return st;

    std::vector<SafetensorsFileEntry> result;
    std::set<std::string> seen;
    for (const std::string& p : paths) {
        ParsedShard sh;
        if (Status st = parse_shard_header(p, sh); !st) return st;
        for (const ParsedTensorEntry& e : sh.entries) {
            if (!seen.insert(e.name).second) {
                return Status::error(StatusCode::VerifyFailed, "duplicate tensor across shards: " + e.name);
            }
            SafetensorsFileEntry fe;
            fe.name = e.name;
            fe.shard_path = sh.path;
            fe.desc = e.desc;
            fe.file_offset = e.file_offset;
            fe.byte_size = e.byte_size;
            result.push_back(std::move(fe));
        }
    }
    out = std::move(result);
    return Status::ok();
}

Status SafetensorsLoader::load_file(const std::string& path, SafetensorsLoader& out) {
    SafetensorsLoader tmp;
    if (Status st = load_shards({path}, tmp.slab_ptr_, tmp.slab_bytes_, tmp.tensors_); !st) return st;
    out = std::move(tmp);
    return Status::ok();
}

Status SafetensorsLoader::load_dir(const std::string& model_dir, SafetensorsLoader& out) {
    std::vector<std::string> paths;
    if (Status st = resolve_shard_paths(model_dir, paths); !st) return st;
    SafetensorsLoader tmp;
    if (Status st = load_shards(paths, tmp.slab_ptr_, tmp.slab_bytes_, tmp.tensors_); !st) return st;
    out = std::move(tmp);
    return Status::ok();
}

} // namespace loom
