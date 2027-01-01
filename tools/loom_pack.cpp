#include "loom/loom_container.hpp"
#include "loom/loom_quant.hpp"
#include "loom/weight_store.hpp"
#include "loom_calibrate.hpp"

#include "../src/io/loom_json.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace loom;

namespace {

constexpr size_t kStreamBufBytes = 16u * 1024u * 1024u;
constexpr uint64_t kQuantChunkElements = 4ull * 1024ull * 1024ull;

const float* fp8_e4m3_lut() {
    static const std::array<float, 256> kLut = [] {
        std::array<float, 256> t{};
        for (uint32_t b = 0; b < 256u; ++b) {
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const uint32_t exp = (b >> 3) & 0x0Fu;
            const uint32_t man = b & 0x07u;
            if (exp == 15u && man == 7u) {
                t[b] = std::numeric_limits<float>::quiet_NaN();
            } else if (exp == 0u) {
                t[b] = sign * (1.0f / 64.0f) * (static_cast<float>(man) / 8.0f);
            } else {
                t[b] = sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f,
                                         static_cast<int>(exp) - 7);
            }
        }
        return t;
    }();
    return kLut.data();
}

inline uint16_t f32_to_bf16_bits_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

Status decode_fp8_chunk(const uint8_t* raw, int64_t rows, int64_t k, int64_t row_base,
                        const uint8_t* scales, DType scale_dtype, int64_t scale_rows,
                        int64_t scale_cols, int64_t block_n, int64_t block_k, float* out) {
    if (rows <= 0 || k <= 0 || scale_cols <= 0 || block_n <= 0 || block_k <= 0) {
        return Status::error(StatusCode::InvalidArg, "invalid FP8 decode dimensions");
    }
    const size_t scale_elem = dtype_size_bytes(scale_dtype);
    if (scale_elem != 2u && scale_elem != 4u) {
        return Status::error(StatusCode::Unsupported, "FP8 scale tensor must be BF16, FP16, or FP32");
    }
    const float* lut = fp8_e4m3_lut();
    auto scale_at = [&](int64_t br, int64_t bc) -> float {
        const size_t off = (static_cast<size_t>(br) * static_cast<size_t>(scale_cols) +
                            static_cast<size_t>(bc)) * scale_elem;
        if (scale_dtype == DType::FP16) {
            const uint16_t bits = static_cast<uint16_t>(scales[off] | (scales[off + 1] << 8));
            return f16_bits_to_float(bits);
        }
        if (scale_dtype == DType::BF16) {
            const uint16_t bits = static_cast<uint16_t>(scales[off] | (scales[off + 1] << 8));
            const uint32_t widened = static_cast<uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &widened, 4);
            return f;
        }
        uint32_t bits = static_cast<uint32_t>(scales[off]) |
                        (static_cast<uint32_t>(scales[off + 1]) << 8) |
                        (static_cast<uint32_t>(scales[off + 2]) << 16) |
                        (static_cast<uint32_t>(scales[off + 3]) << 24);
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    for (int64_t rr = 0; rr < rows; ++rr) {
        const int64_t r_glob = row_base + rr;
        const int64_t br = r_glob / block_n;
        if (br < 0 || br >= scale_rows) {
            return Status::error(StatusCode::VerifyFailed, "FP8 scale row out of bounds");
        }
        const uint8_t* src_row = raw + static_cast<size_t>(rr) * static_cast<size_t>(k);
        float* dst_row = out + static_cast<size_t>(rr) * static_cast<size_t>(k);
        for (int64_t col = 0; col < k; col += block_k) {
            const int64_t bc = col / block_k;
            if (bc >= scale_cols) {
                return Status::error(StatusCode::VerifyFailed, "FP8 scale col out of bounds");
            }
            const float sc = scale_at(br, bc);
            const int64_t width = std::min<int64_t>(block_k, k - col);
            for (int64_t j = 0; j < width; ++j) {
                dst_row[col + j] = lut[src_row[col + j]] * sc;
            }
        }
    }
    return Status::ok();
}

enum class QuantRuleDtype { Dense, Int4, Int8, Lloyd3nz };

struct QuantRule {
    std::string pattern;
    std::regex regex;
    QuantRuleDtype dtype = QuantRuleDtype::Dense;
    bool has_group_size = false;
    uint32_t group_size = 0;
    bool has_rot_block = false;
    uint32_t rot_block = 0;
    bool has_rot_seed = false;
    uint64_t rot_seed = 0;
    bool has_qmin = false;
    int32_t qmin = -8;
    bool has_mse_clip = false;
    bool mse_clip = false;
    std::string smooth_file;
    bool allow_smooth = true;
    mutable uint64_t match_count = 0;
};

struct PackQuantArgs {
    uint32_t group_size = 32;
    uint32_t rot_block = 128;
    uint64_t rot_seed = 1337;
    int32_t qmin = -8;
    bool mse_clip = false;
    bool quant_lm_head = false;
    bool stack_experts = true;
    bool int8_mode = false; // legacy DSpark/draft per-channel INT8 mode
    uint32_t align = kLoomDefaultAlign;
    // Python-compatible mixed-precision policy (non-draft packs).
    bool python_mode = false;
    std::string attn_dtype = "int4";      // eff: bf16 / int4 / int8 / int3
    std::string dense_dtype = "int4";     // eff: bf16 / int4 / int8 / int3
    std::string lm_head_dtype = "bf16";   // eff: bf16 / int4 / int8
    // Easy-mode INT3 (LLOYD3NZ) defaults when `--quant int3[_g32|_g64]`.
    bool l3_mode = false;
    uint32_t l3_group_size = 32;
    // Optional per-tensor regex override rules (first match wins).
    std::string quant_rules_path;
    std::vector<QuantRule> quant_rules;
    bool is_zaya = false;
    bool is_dory2 = false;
    bool zaya_single_forward = false;
    uint32_t zaya_sf_block_size = 16;
    uint32_t zaya_sf_draft_steps = 7;
    uint32_t zaya_sf_markov_rank = 256;
    uint32_t zaya_sf_mask_token_id = 4;
    double zaya_sf_temperature_scale = 0.6;
    // Draft packing (DSpark/DFlash-style): generic config-driven, no hardcoded dims.
    bool draft_mode = false;
    std::string fc_tensor; // original fc tensor name to split per target tap (empty = none)
    uint32_t fc_split = 0; // number of target taps
    std::string draft_markov_head_type; // e.g. "vanilla" (DSpark) or "rnn_hidden" (DFlash)
    // FP8 checkpoint source support (e.g. Qwen FP8 block-scaled weights).
    uint32_t fp8_block_n = 128;
    uint32_t fp8_block_k = 128;
    bool convert_dense_to_bf16 = false;
    // Split companion packing (.vloom/.aloom): quantize eligible 2-D dense weights
    // in a single component without touching the text backbone.
    bool component_mode = false;
    std::string component_dtype = "none"; // "none"/"bf16"/"int8"/"int4"
    // Optional in-memory calibrated smooth vectors keyed by canonical weight tensor name.
    std::map<std::string, CalibSmoothData> calib_smooth;
};

struct DraftInfo {
    bool is_dspark = false;
    bool is_dflash2 = false;
    std::string arch;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t draft_vocab_size = 0;
    uint32_t block_size = 0;
    uint32_t mask_token_id = 0;
    uint32_t markov_rank = 0;
    uint32_t context_window = 0; // 0 = full context (runtime applies default drafter window)
    uint32_t num_target_layers = 0;
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    bool rope_interleaved = false;
    std::string markov_head_type = "vanilla";
    bool enable_confidence_head = false;
    bool confidence_head_with_markov = true;
    bool sample_from_anchor = true;
    std::vector<uint64_t> target_layer_ids;
    std::string fc_tensor;
    uint32_t fc_split = 0;
    // DFlash2 drafter fields (block-local dynamic conv + top-K candidate path selector).
    uint32_t conv_kernel_size = 0;
    uint32_t conv_group_size = 0;
    uint32_t selector_rank = 0;
    uint32_t selector_top_k = 0;
    uint32_t prediction_tokens = 0;
    uint32_t verified_anchor_tokens = 0;
};

struct SourceSlice {
    std::string shard_path;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
};

struct PlanJob {
    bool quantized = false;
    bool int8_job = false;
    bool int8_transpose = false;
    bool lloyd3nz_job = false;
    bool stacked = false;
    // Source is FP8 E4M3 with block scales (e.g. Qwen or compressed-tensors FP8 checkpoints).
    bool src_fp8 = false;
    std::vector<SourceSlice> fp8_scales;
    DType fp8_scale_dtype = DType::FP16;
    int64_t fp8_scale_rows = 0;
    int64_t fp8_scale_cols = 0;
    int64_t fp8_block_n = 128;
    int64_t fp8_block_k = 128;
    // Dense passthrough conversion target (Invalid = copy source bytes verbatim).
    DType dense_out_dtype = DType::Invalid;
    std::vector<SourceSlice> sources;
    DType src_dtype = DType::Invalid;
    std::vector<int64_t> shape; // [n, k] for quantized jobs (transpose: source [R, V])
    uint32_t tndx_index = 0;
    uint32_t scale_tndx_index = 0xFFFFFFFFu;
    uint32_t codebook_tndx_index = 0xFFFFFFFFu;
    uint32_t smooth_tndx_index = 0xFFFFFFFFu;
    std::string smooth_file;
    std::vector<uint16_t> smooth_inline;
    uint32_t eff_g = 0;
    uint32_t stack_index = 0;
    uint32_t stack_total = 0;
    uint32_t job_rot_block = 0;
    uint64_t job_rot_seed = 1337;
    bool has_job_qopt = false;
    int32_t job_qmin = -8;
    bool job_mse_clip = false;
    std::string name;
    // Optional row-strided source read (for column-sliced derived tensors such as split fc).
    uint64_t src_row_stride = 0; // 0 = contiguous rows
};

struct QuantPlan {
    std::vector<LoomTensorEntry> tndx;
    std::vector<std::string> qmet_entries;
    std::vector<PlanJob> jobs;
    uint64_t data_bytes = 0;
    uint64_t q_count = 0;
    uint64_t total_w_elems = 0;
    uint64_t total_w_bytes = 0;
};

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool is_pow2(uint32_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

bool parse_u64_arg(const char* s, uint64_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_u32_arg(const char* s, uint32_t& out) {
    uint64_t v = 0;
    if (!parse_u64_arg(s, v) || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_i32_arg(const char* s, int32_t& out) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool safe_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

bool align_up_u64(uint64_t value, uint64_t alignment, uint64_t& out) {
    if (alignment <= 1) {
        out = value;
        return true;
    }
    const uint64_t rem = value % alignment;
    if (rem == 0) {
        out = value;
        return true;
    }
    const uint64_t add = alignment - rem;
    if (value > UINT64_MAX - add) return false;
    out = value + add;
    return true;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string qmet_entry_json(const std::string& codec, uint32_t group_size, int32_t qmin,
                            uint32_t rot_block, uint64_t rot_seed, const std::string& scale_tensor) {
    std::ostringstream os;
    os << "{\"codec\": \"" << json_escape(codec) << "\", \"group_size\": " << group_size
       << ", \"qmin\": " << qmin << ", \"qmax\": 7, \"offset\": 8, "
       << "\"pack\": \"i4_interleave8_u32\", \"scale_tensor\": \"" << json_escape(scale_tensor)
       << "\", \"rotation\": ";
    if (rot_block == 128u) {
        os << "{\"kind\": \"rwht\", \"block\": 128, \"seed\": " << rot_seed << ", \"folded_offline\": true}";
    } else {
        os << "{\"kind\": \"none\"}";
    }
    os << "}";
    return os.str();
}

std::string qmet_entry_json_i8(const std::string& scale_tensor, uint32_t group_size,
                               uint32_t rot_block = 0u, uint64_t rot_seed = 1337u) {
    std::ostringstream os;
    os << "{\"codec\": \"int8_sym_pc_fp16\", \"group_size\": " << group_size
       << ", \"qmin\": -127, \"qmax\": 127, \"offset\": 0, "
       << "\"pack\": \"i8_row\", \"scale_tensor\": \"" << json_escape(scale_tensor)
       << "\", \"rotation\": ";
    if (rot_block == 128u) {
        os << "{\"kind\": \"rwht\", \"block\": 128, \"seed\": " << rot_seed << ", \"folded_offline\": true}";
    } else {
        os << "{\"kind\": \"none\"}";
    }
    os << "}";
    return os.str();
}

std::string qmet_entry_json_lloyd3nz(uint32_t group_size, uint32_t rot_block, uint64_t rot_seed,
                                   const std::string& scale_tensor,
                                   const std::string& codebook_tensor,
                                   const std::string& smooth_tensor) {
    std::ostringstream os;
    const std::string codec = "lloyd3nz_g" + std::to_string(group_size) +
                              (smooth_tensor.empty() ? "" : "_smooth") +
                              (rot_block == 128u ? "_rwht" : "_plain");
    os << "{\"codec\": \"" << json_escape(codec) << "\", \"group_size\": " << group_size
       << ", \"pack\": \"lloyd3nz_bp21_u32x3\", \"scale_tensor\": \"" << json_escape(scale_tensor)
       << "\", \"codebook_tensor\": \"" << json_escape(codebook_tensor) << "\"";
    if (!smooth_tensor.empty()) {
        os << ", \"channel_smooth\": \"" << json_escape(smooth_tensor) << "\"";
    }
    os << ", \"rotation\": ";
    if (rot_block == 128u) {
        os << "{\"kind\": \"rwht\", \"block\": 128, \"seed\": " << rot_seed << ", \"folded_offline\": true}";
    } else {
        os << "{\"kind\": \"none\"}";
    }
    os << "}";
    return os.str();
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

bool read_file_bytes(const std::filesystem::path& p, std::vector<uint8_t>& out, uint64_t cap = 128ull * 1024ull * 1024ull) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0 || static_cast<uint64_t>(sz) > cap) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return sz == 0 || static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool write_zeros(std::ofstream& out, uint64_t count, uint32_t& crc, bool do_crc) {
    static const std::vector<uint8_t> kZeros(65536u, 0u);
    while (count > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(count, kZeros.size()));
        if (!out.write(reinterpret_cast<const char*>(kZeros.data()), static_cast<std::streamsize>(n))) return false;
        if (do_crc) crc = loom_crc32c_update(crc, kZeros.data(), n);
        count -= n;
    }
    return true;
}

bool write_section(std::ofstream& out, uint32_t tag, uint32_t align,
                   const std::vector<uint8_t>& payload, bool do_crc,
                   LoomSectionEntry& entry_out) {
    const uint64_t cur = static_cast<uint64_t>(out.tellp());
    uint64_t aligned = 0;
    if (!align_up_u64(cur, align, aligned)) return false;
    if (aligned > cur) {
        uint32_t dummy = 0;
        if (!write_zeros(out, aligned - cur, dummy, false)) return false;
    }
    if (!payload.empty() &&
        !out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) {
        return false;
    }
    entry_out.tag = tag;
    entry_out.flags = 0;
    entry_out.offset = aligned;
    entry_out.byte_size = payload.size();
    entry_out.crc32c = do_crc ? loom_crc32c(payload.data(), payload.size()) : 0u;
    return true;
}

bool parse_expert_name(std::string_view name, std::string& prefix, int64_t& id, std::string& suffix) {
    constexpr std::string_view marker = ".experts.";
    size_t search_from = name.size();
    while (search_from != 0) {
        const size_t found = name.rfind(marker, search_from);
        if (found == std::string_view::npos) return false;
        const size_t dstart = found + marker.size();
        size_t p = dstart;
        while (p < name.size() && name[p] >= '0' && name[p] <= '9') ++p;
        if (found > 0 && p > dstart && p < name.size() && name[p] == '.' && p + 1 < name.size()) {
            int64_t v = 0;
            bool ok = true;
            for (size_t i = dstart; i < p; ++i) {
                const int digit = name[i] - '0';
                if (v > (INT64_MAX - digit) / 10) { ok = false; break; }
                v = v * 10 + digit;
            }
            if (ok) {
                prefix = std::string(name.substr(0, found + 8u)); // "...experts"
                id = v;
                suffix = std::string(name.substr(p + 1u));
                return true;
            }
        }
        if (found == 0) break;
        search_from = found - 1u;
    }
    return false;
}

bool same_dtype_shape(const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) {
    if (a.desc.dtype != b.desc.dtype || a.desc.rank != b.desc.rank) return false;
    for (uint32_t d = 0; d < a.desc.rank; ++d) {
        if (a.desc.dims[d] != b.desc.dims[d]) return false;
    }
    return true;
}

std::vector<int64_t> tensor_shape(const TensorDesc& d) {
    return std::vector<int64_t>(d.dims.begin(), d.dims.begin() + d.rank);
}

bool is_dflash_markov_w1(const std::string& name, const PackQuantArgs& qa) {
    if (!qa.draft_mode || qa.draft_markov_head_type != "rnn_hidden") return false;
    return name == "markov_head.markov_w1.weight" ||
           ends_with(name, ".markov_head.markov_w1.weight");
}

bool should_quantize(const std::string& name, const std::vector<int64_t>& shape, const PackQuantArgs& qa) {
    if (shape.size() != 2u) return false;
    if (qa.draft_mode) {
        if (name.find("embed_tokens") != std::string::npos) return false;
        if (name.find("lm_head") != std::string::npos) return qa.quant_lm_head;
        if (name.find("markov_w1") != std::string::npos ||
            name.find("confidence_head") != std::string::npos) {
            return false;
        }
        if (name == "fc.weight" || ends_with(name, ".fc.weight")) return false; // split separately per target tap
        if (name == "markov_head.markov_w2.weight" || ends_with(name, ".markov_head.markov_w2.weight")) {
            return true;
        }
        static const char* const kDraftPatterns[] = {
            "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
            "gate_proj", "up_proj", "down_proj",
            // DFlash2 LFM3 checkpoint naming: MLP w1/w2/w3 and dynamic-conv projections.
            "mlp.w1", "mlp.w2", "mlp.w3", "kernel_projection",
        };
        if (name.find("layers.") == std::string::npos || !ends_with(name, ".weight")) return false;
        for (const char* p : kDraftPatterns) {
            if (name.find(p) != std::string::npos) return true;
        }
        return false;
    }
    if (name == "model.embed_tokens.weight") return false;
    if (name == "lm_head.weight") return qa.quant_lm_head;
    if (name.rfind("model.layers.", 0) != 0 || !ends_with(name, ".weight")) return false;
    static const char* const kPatterns[] = {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    };
    for (const char* p : kPatterns) {
        if (name.find(p) != std::string::npos) return true;
    }
    return false;
}

void append_draft_meta(std::vector<std::pair<std::string, LoomMetaValue>>& meta, const DraftInfo& d) {
    using MV = LoomMetaValue;
    meta.emplace_back("draft.arch", MV::make_string(d.arch));
    meta.emplace_back("draft.hidden_size", MV::make_u64(d.hidden_size));
    meta.emplace_back("draft.intermediate_size", MV::make_u64(d.intermediate_size));
    meta.emplace_back("draft.num_layers", MV::make_u64(d.num_layers));
    meta.emplace_back("draft.num_attention_heads", MV::make_u64(d.num_heads));
    meta.emplace_back("draft.num_kv_heads", MV::make_u64(d.num_kv_heads));
    meta.emplace_back("draft.head_dim", MV::make_u64(d.head_dim));
    meta.emplace_back("draft.rms_norm_eps", MV::make_f64(d.rms_norm_eps));
    meta.emplace_back("draft.rope_theta", MV::make_f64(d.rope_theta));
    meta.emplace_back("draft.rope_interleaved", MV::make_bool(d.rope_interleaved));
    meta.emplace_back("draft.vocab_size", MV::make_u64(d.vocab_size));
    meta.emplace_back("draft.draft_vocab_size", MV::make_u64(d.draft_vocab_size));
    meta.emplace_back("draft.block_size", MV::make_u64(d.block_size));
    meta.emplace_back("draft.mask_token_id", MV::make_u64(d.mask_token_id));
    meta.emplace_back("draft.markov_rank", MV::make_u64(d.markov_rank));
    meta.emplace_back("draft.context_window", MV::make_u64(d.context_window));
    meta.emplace_back("draft.markov_head_type", MV::make_string(d.markov_head_type));
    meta.emplace_back("draft.enable_confidence_head", MV::make_bool(d.enable_confidence_head));
    meta.emplace_back("draft.confidence_head_with_markov", MV::make_bool(d.confidence_head_with_markov));
    meta.emplace_back("draft.sample_from_anchor", MV::make_bool(d.sample_from_anchor));
    std::string ids;
    for (size_t i = 0; i < d.target_layer_ids.size(); ++i) {
        if (i != 0) ids += ",";
        ids += std::to_string(d.target_layer_ids[i]);
    }
    meta.emplace_back("draft.target_layer_ids", MV::make_string(ids));
    meta.emplace_back("draft.fc_tensor", MV::make_string(d.fc_tensor));
    meta.emplace_back("draft.fc_split", MV::make_u64(d.fc_split));
    if (d.is_dflash2) {
        meta.emplace_back("draft.dflash2", MV::make_bool(true));
        meta.emplace_back("draft.conv_kernel_size", MV::make_u64(d.conv_kernel_size));
        meta.emplace_back("draft.conv_group_size", MV::make_u64(d.conv_group_size));
        meta.emplace_back("draft.selector_rank", MV::make_u64(d.selector_rank));
        meta.emplace_back("draft.selector_top_k", MV::make_u64(d.selector_top_k));
        meta.emplace_back("draft.prediction_tokens", MV::make_u64(d.prediction_tokens));
        meta.emplace_back("draft.verified_anchor_tokens", MV::make_u64(d.verified_anchor_tokens));
    }
}

bool parse_draft_info(const io_internal::JsonObject& obj, DraftInfo& d) {
    const io_internal::JsonObject* dflash_cfg = nullptr;
    {
        auto dit = obj.find("dflash_config");
        if (dit != obj.end() && dit->second.is_object()) {
            dflash_cfg = &std::get<io_internal::JsonObject>(dit->second.v);
        }
    }
    auto find = [&](const char* key) -> const io_internal::JsonValue* {
        if (dflash_cfg) {
            auto dit = dflash_cfg->find(key);
            if (dit != dflash_cfg->end()) return &dit->second;
        }
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    };
    auto find_top = [&](const char* key) -> const io_internal::JsonValue* {
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    };
    if (const io_internal::JsonValue* a = find_top("architectures"); a && a->is_array()) {
        for (const io_internal::JsonValue& elem : std::get<io_internal::JsonArray>(a->v)) {
            if (elem.is_string()) {
                d.arch = std::get<std::string>(elem.v);
                break;
            }
        }
    }
    if (d.arch.empty()) {
        if (const io_internal::JsonValue* mt = find_top("model_type"); mt && mt->is_string()) {
            d.arch = std::get<std::string>(mt->v);
        }
    }
    const bool has_targets = find("target_layer_ids") != nullptr;
    const bool has_block = find_top("block_size") != nullptr;
    const bool named_dspark = d.arch.find("DSpark") != std::string::npos;
    const bool named_dflash = d.arch.find("DFlash") != std::string::npos ||
                              d.arch.find("Dflash") != std::string::npos ||
                              d.arch.find("dflash") != std::string::npos;
    const bool dflash2_keys = find("conv_kernel_size") != nullptr &&
                              find("selector_rank") != nullptr &&
                              find("selector_top_k") != nullptr;
    d.is_dspark = named_dspark || named_dflash || dflash2_keys || has_targets ||
                  (has_block && find("markov_rank") != nullptr);
    if (!d.is_dspark) return false;
    d.is_dflash2 = dflash2_keys ||
                   d.arch.find("DFlash2") != std::string::npos ||
                   d.arch.find("dflash2") != std::string::npos;

    (void)io_internal::get_u32(obj, "hidden_size", d.hidden_size);
    (void)io_internal::get_u32(obj, "intermediate_size", d.intermediate_size);
    (void)io_internal::get_u32(obj, "num_hidden_layers", d.num_layers);
    (void)io_internal::get_u32(obj, "num_attention_heads", d.num_heads);
    if (!io_internal::get_u32(obj, "num_key_value_heads", d.num_kv_heads)) d.num_kv_heads = d.num_heads;
    if (!io_internal::get_u32(obj, "head_dim", d.head_dim)) {
        if (d.num_heads > 0 && (d.hidden_size % d.num_heads) == 0) d.head_dim = d.hidden_size / d.num_heads;
    }
    (void)io_internal::get_u32(obj, "vocab_size", d.vocab_size);
    d.draft_vocab_size = d.vocab_size;
    (void)io_internal::get_u32(obj, "draft_vocab_size", d.draft_vocab_size);
    if (const io_internal::JsonValue* bv = find("block_size"); bv && bv->is_number()) {
        const double bd = std::get<double>(bv->v);
        if (bd > 0.0) d.block_size = static_cast<uint32_t>(bd);
    }
    if (d.block_size == 0) d.block_size = 7;
    if (const io_internal::JsonValue* mv = find("mask_token_id"); mv && mv->is_number()) {
        d.mask_token_id = static_cast<uint32_t>(std::get<double>(mv->v));
    } else if (d.is_dflash2) {
        // LFM3 DFlash2 checkpoints use the target tokenizer's <|pad|> as the mask token.
        d.mask_token_id = 124893;
    } else {
        d.mask_token_id = 5;
    }
    (void)io_internal::get_u32(obj, "markov_rank", d.markov_rank);
    const bool has_markov_keys = find("markov_rank") != nullptr || find("markov_head_type") != nullptr;
    static const char* const kDraftWindowKeys[] = {
        "context_window", "draft_window", "sliding_window", "sliding_window_size", "dspark_window",
    };
    for (const char* wk : kDraftWindowKeys) {
        // DFlash2 block attention is full-context; ignore target-style sliding_window hints.
        if (d.is_dflash2 && (std::string(wk) == "sliding_window" || std::string(wk) == "sliding_window_size")) {
            continue;
        }
        const io_internal::JsonValue* wv = find(wk);
        if (wv && wv->is_number()) {
            const double wd = std::get<double>(wv->v);
            if (wd > 0.0) { d.context_window = static_cast<uint32_t>(wd); break; }
        }
    }
    d.num_target_layers = d.num_layers;
    (void)io_internal::get_u32(obj, "num_target_layers", d.num_target_layers);
    if (const io_internal::JsonValue* v = find("rms_norm_eps"); v && v->is_number()) {
        d.rms_norm_eps = std::get<double>(v->v);
    } else if (const io_internal::JsonValue* v2 = find("norm_eps"); v2 && v2->is_number()) {
        d.rms_norm_eps = std::get<double>(v2->v);
    }
    if (const io_internal::JsonValue* rp = find("rope_parameters"); rp && rp->is_object()) {
        const auto& ro = std::get<io_internal::JsonObject>(rp->v);
        auto it = ro.find("rope_theta");
        if (it != ro.end() && it->second.is_number()) d.rope_theta = std::get<double>(it->second.v);
    } else if (const io_internal::JsonValue* v = find("rope_theta"); v && v->is_number()) {
        d.rope_theta = std::get<double>(v->v);
    }
    if (const io_internal::JsonValue* v = find("rope_is_neox_style"); v && v->is_bool()) {
        d.rope_interleaved = !std::get<bool>(v->v);
    }
    if (const io_internal::JsonValue* v = find("markov_head_type"); v && v->is_string()) {
        d.markov_head_type = std::get<std::string>(v->v);
    } else if (!has_markov_keys) {
        d.markov_head_type = "none";
    }
    if (const io_internal::JsonValue* v = find("enable_confidence_head"); v && v->is_bool()) {
        d.enable_confidence_head = std::get<bool>(v->v);
    }
    if (const io_internal::JsonValue* v = find("confidence_head_with_markov"); v && v->is_bool()) {
        d.confidence_head_with_markov = std::get<bool>(v->v);
    }
    if (const io_internal::JsonValue* v = find("sample_from_anchor"); v && v->is_bool()) {
        d.sample_from_anchor = std::get<bool>(v->v);
    }
    if (const io_internal::JsonValue* v = find("target_layer_ids"); v && v->is_array()) {
        for (const io_internal::JsonValue& elem : std::get<io_internal::JsonArray>(v->v)) {
            if (elem.is_number()) {
                const double td = std::get<double>(elem.v);
                if (td >= 0.0) d.target_layer_ids.push_back(static_cast<uint64_t>(td));
            }
        }
    }
    if (const io_internal::JsonValue* v = find("conv_kernel_size"); v && v->is_number()) {
        d.conv_kernel_size = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const io_internal::JsonValue* v = find("conv_group_size"); v && v->is_number()) {
        d.conv_group_size = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const io_internal::JsonValue* v = find("selector_rank"); v && v->is_number()) {
        d.selector_rank = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const io_internal::JsonValue* v = find("selector_top_k"); v && v->is_number()) {
        d.selector_top_k = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const io_internal::JsonValue* v = find("prediction_tokens"); v && v->is_number()) {
        d.prediction_tokens = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (const io_internal::JsonValue* v = find("verified_anchor_tokens"); v && v->is_number()) {
        d.verified_anchor_tokens = static_cast<uint32_t>(std::get<double>(v->v));
    }
    if (d.is_dflash2 && d.prediction_tokens == 0 && d.block_size > 1) {
        d.prediction_tokens = d.block_size - 1;
    }
    if (d.is_dflash2 && d.verified_anchor_tokens == 0) d.verified_anchor_tokens = 1;
    return true;
}

bool replace_suffix_token(std::string& name, std::string_view from, std::string_view to) {
    const size_t pos = name.rfind(from);
    if (pos == std::string::npos) return false;
    name.replace(pos, from.size(), to);
    return true;
}

// Normalizes draft checkpoint naming into the canonical Loom draft weight names:
// - fused qkv_proj.weight -> q_proj/k_proj/v_proj (row-contiguous splits)
// - fused gate_up_proj.weight -> gate_proj/up_proj (row-contiguous splits)
// - confidence_head.proj.weight [1, H+R] -> proj_h [1, H] + proj_m [1, R]
void normalize_draft_entries(const std::vector<SafetensorsFileEntry>& entries, const DraftInfo& d,
                             std::vector<SafetensorsFileEntry>& out) {
    out.clear();
    out.reserve(entries.size() + 8u);
    std::set<std::string> names;
    for (const auto& e : entries) names.insert(e.name);
    auto make_slice = [&](const SafetensorsFileEntry& fe, const std::string& new_name,
                          int64_t row_start, int64_t rows, int64_t k, size_t elem_size) {
        SafetensorsFileEntry ne;
        ne.name = new_name;
        ne.shard_path = fe.shard_path;
        ne.desc = TensorDesc::make_dense_vec(fe.desc.dtype, {rows, k}, fe.desc.align_bytes);
        ne.file_offset = fe.file_offset + static_cast<uint64_t>(row_start) * static_cast<uint64_t>(k) * elem_size;
        ne.byte_size = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k) * elem_size;
        out.push_back(std::move(ne));
    };
    for (const auto& fe : entries) {
        const size_t elem_size = dtype_size_bytes(fe.desc.dtype);
        const std::vector<int64_t> shp = tensor_shape(fe.desc);
        // Fused QKV projection.
        if (fe.name.find("self_attn.qkv_proj.weight") != std::string::npos && shp.size() == 2u && elem_size > 0) {
            std::string qn = fe.name, kn = fe.name, vn = fe.name;
            (void)replace_suffix_token(qn, "qkv_proj.weight", "q_proj.weight");
            (void)replace_suffix_token(kn, "qkv_proj.weight", "k_proj.weight");
            (void)replace_suffix_token(vn, "qkv_proj.weight", "v_proj.weight");
            if (names.count(qn) || names.count(kn) || names.count(vn)) {
                out.push_back(fe);
                continue;
            }
            const int64_t q_dim = static_cast<int64_t>(d.num_heads) * static_cast<int64_t>(d.head_dim);
            const int64_t kv_dim = static_cast<int64_t>(d.num_kv_heads) * static_cast<int64_t>(d.head_dim);
            if (q_dim > 0 && kv_dim > 0 && shp[0] == q_dim + 2 * kv_dim) {
                make_slice(fe, qn, 0, q_dim, shp[1], elem_size);
                make_slice(fe, kn, q_dim, kv_dim, shp[1], elem_size);
                make_slice(fe, vn, q_dim + kv_dim, kv_dim, shp[1], elem_size);
                continue;
            }
        }
        // Fused Gate+Up projection.
        if (fe.name.find("mlp.gate_up_proj.weight") != std::string::npos && shp.size() == 2u && elem_size > 0) {
            std::string gn = fe.name, un = fe.name;
            (void)replace_suffix_token(gn, "gate_up_proj.weight", "gate_proj.weight");
            (void)replace_suffix_token(un, "gate_up_proj.weight", "up_proj.weight");
            if (names.count(gn) || names.count(un)) {
                out.push_back(fe);
                continue;
            }
            const int64_t inter = static_cast<int64_t>(d.intermediate_size);
            if (inter > 0 && shp[0] == 2 * inter) {
                make_slice(fe, gn, 0, inter, shp[1], elem_size);
                make_slice(fe, un, inter, inter, shp[1], elem_size);
                continue;
            }
        }
        // Confidence head: split concatenated [hidden ; markov_embed] weight columns.
        if (d.enable_confidence_head && d.confidence_head_with_markov && d.markov_rank > 0 &&
            !fe.name.empty() && ends_with(fe.name, "confidence_head.proj.weight") &&
            shp.size() == 2u && shp[0] == 1 && elem_size > 0 &&
            shp[1] == static_cast<int64_t>(d.hidden_size) + static_cast<int64_t>(d.markov_rank)) {
            std::string hn = fe.name, mn = fe.name;
            (void)replace_suffix_token(hn, "confidence_head.proj.weight", "confidence_head.proj_h.weight");
            (void)replace_suffix_token(mn, "confidence_head.proj.weight", "confidence_head.proj_m.weight");
            SafetensorsFileEntry h = fe, m = fe;
            h.name = hn;
            h.desc = TensorDesc::make_dense_vec(fe.desc.dtype, {1, static_cast<int64_t>(d.hidden_size)}, fe.desc.align_bytes);
            h.byte_size = static_cast<uint64_t>(d.hidden_size) * elem_size;
            m.name = mn;
            m.desc = TensorDesc::make_dense_vec(fe.desc.dtype, {1, static_cast<int64_t>(d.markov_rank)}, fe.desc.align_bytes);
            m.file_offset = fe.file_offset + static_cast<uint64_t>(d.hidden_size) * elem_size;
            m.byte_size = static_cast<uint64_t>(d.markov_rank) * elem_size;
            out.push_back(std::move(h));
            out.push_back(std::move(m));
            continue;
        }
        out.push_back(fe);
    }
}

const char* quant_rule_dtype_name(QuantRuleDtype dt) {
    switch (dt) {
        case QuantRuleDtype::Dense: return "bf16";
        case QuantRuleDtype::Int4: return "int4";
        case QuantRuleDtype::Int8: return "int8";
        case QuantRuleDtype::Lloyd3nz: return "int3";
    }
    return "unknown";
}

bool json_exact_u64(const io_internal::JsonValue& v, uint64_t& out) {
    if (!v.is_number()) return false;
    const double d = std::get<double>(v.v);
    if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d || d > 9007199254740992.0) return false;
    out = static_cast<uint64_t>(d);
    return true;
}

bool json_exact_i32(const io_internal::JsonValue& v, int32_t& out) {
    if (!v.is_number()) return false;
    const double d = std::get<double>(v.v);
    if (!std::isfinite(d) || std::floor(d) != d ||
        d < static_cast<double>(INT32_MIN) || d > static_cast<double>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(d);
    return true;
}

Status load_quant_rules(const std::string& path, std::vector<QuantRule>& out_rules) {
    out_rules.clear();
    std::string text;
    if (!io_internal::read_file_text(path, text, 4u * 1024u * 1024u)) {
        return Status::error(StatusCode::InvalidArg, "failed reading --quant-rules file: " + path);
    }
    io_internal::JsonValue root;
    if (Status st = io_internal::JsonParser(text).parse(root); !st) {
        return Status::error(StatusCode::InvalidArg, "invalid --quant-rules JSON: " + st.message);
    }
    const io_internal::JsonArray* arr = nullptr;
    if (root.is_array()) {
        arr = &std::get<io_internal::JsonArray>(root.v);
    } else if (root.is_object()) {
        const auto& obj = std::get<io_internal::JsonObject>(root.v);
        for (const auto& [k, v] : obj) {
            (void)v;
            if (k != "rules" && k != "version" && k != "comment" && k != "note" && k != "description") {
                return Status::error(StatusCode::InvalidArg,
                                     "unknown top-level key in --quant-rules JSON: " + k);
            }
        }
        auto rit = obj.find("rules");
        if (rit == obj.end() || !rit->second.is_array()) {
            return Status::error(StatusCode::InvalidArg,
                                 "--quant-rules JSON object must contain a 'rules' array");
        }
        arr = &std::get<io_internal::JsonArray>(rit->second.v);
    } else {
        return Status::error(StatusCode::InvalidArg,
                             "--quant-rules JSON must be an array or an object with a 'rules' array");
    }

    out_rules.reserve(arr->size());
    for (size_t i = 0; i < arr->size(); ++i) {
        const std::string ctx = "quant rule[" + std::to_string(i) + "]: ";
        if (!(*arr)[i].is_object()) {
            return Status::error(StatusCode::InvalidArg, ctx + "entry must be a JSON object");
        }
        const auto& obj = std::get<io_internal::JsonObject>((*arr)[i].v);
        for (const auto& [k, v] : obj) {
            (void)v;
            if (k != "pattern" && k != "dtype" && k != "group_size" && k != "rot_block" &&
                k != "rot_seed" && k != "qmin" && k != "mse_clip" && k != "smooth_file" &&
                k != "smooth" && k != "comment" && k != "note") {
                return Status::error(StatusCode::InvalidArg, ctx + "unknown key '" + k + "'");
            }
        }
        QuantRule rule;
        auto pit = obj.find("pattern");
        if (pit == obj.end() || !pit->second.is_string() ||
            std::get<std::string>(pit->second.v).empty()) {
            return Status::error(StatusCode::InvalidArg, ctx + "'pattern' must be a non-empty string");
        }
        rule.pattern = std::get<std::string>(pit->second.v);
        try {
            rule.regex = std::regex(rule.pattern, std::regex::ECMAScript);
        } catch (const std::regex_error& e) {
            return Status::error(StatusCode::InvalidArg,
                                 ctx + "invalid regex '" + rule.pattern + "': " + e.what());
        }

        auto dit = obj.find("dtype");
        if (dit == obj.end() || !dit->second.is_string()) {
            return Status::error(StatusCode::InvalidArg, ctx + "'dtype' must be bf16|dense|int8|int4|int3|int3_g32|int3_g64");
        }
        const std::string& ds = std::get<std::string>(dit->second.v);
        uint32_t alias_group = 0;
        if (ds == "bf16" || ds == "dense") rule.dtype = QuantRuleDtype::Dense;
        else if (ds == "int8") rule.dtype = QuantRuleDtype::Int8;
        else if (ds == "int4") rule.dtype = QuantRuleDtype::Int4;
        else if (ds == "int3" || ds == "lloyd3nz") rule.dtype = QuantRuleDtype::Lloyd3nz;
        else if (ds == "int3_g32" || ds == "lloyd3nz_g32") { rule.dtype = QuantRuleDtype::Lloyd3nz; alias_group = 32u; }
        else if (ds == "int3_g64" || ds == "lloyd3nz_g64") { rule.dtype = QuantRuleDtype::Lloyd3nz; alias_group = 64u; }
        else {
            return Status::error(StatusCode::InvalidArg,
                                 ctx + "unsupported dtype '" + ds +
                                     "' (expected bf16|dense|int8|int4|int3|int3_g32|int3_g64; legacy lloyd3nz accepted)");
        }

        if (auto it = obj.find("group_size"); it != obj.end()) {
            if (rule.dtype != QuantRuleDtype::Int4 && rule.dtype != QuantRuleDtype::Lloyd3nz) {
                return Status::error(StatusCode::InvalidArg,
                                     ctx + "'group_size' is only valid for dtype=int4|int3");
            }
            uint64_t g = 0;
            if (!json_exact_u64(it->second, g) || g > UINT32_MAX) {
                return Status::error(StatusCode::InvalidArg, ctx + "'group_size' must be a non-negative uint32");
            }
            if (rule.dtype == QuantRuleDtype::Lloyd3nz && g != 32u && g != 64u) {
                return Status::error(StatusCode::InvalidArg, ctx + "int3 'group_size' must be 32 or 64");
            }
            rule.has_group_size = true;
            rule.group_size = static_cast<uint32_t>(g);
        }
        if (alias_group != 0u) {
            if (rule.has_group_size && rule.group_size != alias_group) {
                return Status::error(StatusCode::InvalidArg,
                                     ctx + "dtype suffix g" + std::to_string(alias_group) +
                                         " conflicts with group_size=" + std::to_string(rule.group_size));
            }
            rule.has_group_size = true;
            rule.group_size = alias_group;
        }
        if (auto it = obj.find("rot_block"); it != obj.end()) {
            if (rule.dtype == QuantRuleDtype::Dense) {
                return Status::error(StatusCode::InvalidArg, ctx + "'rot_block' is not valid for dtype=bf16/dense");
            }
            uint64_t rb = 0;
            if (!json_exact_u64(it->second, rb) || (rb != 0u && rb != 128u)) {
                return Status::error(StatusCode::InvalidArg, ctx + "'rot_block' must be 0 or 128");
            }
            rule.has_rot_block = true;
            rule.rot_block = static_cast<uint32_t>(rb);
        }
        if (auto it = obj.find("rot_seed"); it != obj.end()) {
            if (rule.dtype == QuantRuleDtype::Dense) {
                return Status::error(StatusCode::InvalidArg, ctx + "'rot_seed' is not valid for dtype=bf16/dense");
            }
            uint64_t rs = 0;
            if (!json_exact_u64(it->second, rs)) {
                return Status::error(StatusCode::InvalidArg, ctx + "'rot_seed' must be a non-negative integer");
            }
            rule.has_rot_seed = true;
            rule.rot_seed = rs;
        }
        if (auto it = obj.find("qmin"); it != obj.end()) {
            if (rule.dtype != QuantRuleDtype::Int4) {
                return Status::error(StatusCode::InvalidArg, ctx + "'qmin' is only valid for dtype=int4");
            }
            int32_t qm = 0;
            if (!json_exact_i32(it->second, qm) || (qm != -8 && qm != -7)) {
                return Status::error(StatusCode::InvalidArg, ctx + "'qmin' must be -8 or -7");
            }
            rule.has_qmin = true;
            rule.qmin = qm;
        }
        if (auto it = obj.find("mse_clip"); it != obj.end()) {
            if (rule.dtype != QuantRuleDtype::Int4) {
                return Status::error(StatusCode::InvalidArg, ctx + "'mse_clip' is only valid for dtype=int4");
            }
            if (!it->second.is_bool()) {
                return Status::error(StatusCode::InvalidArg, ctx + "'mse_clip' must be a boolean");
            }
            rule.has_mse_clip = true;
            rule.mse_clip = std::get<bool>(it->second.v);
        }
        if (auto it = obj.find("smooth_file"); it != obj.end()) {
            if (rule.dtype != QuantRuleDtype::Lloyd3nz) {
                return Status::error(StatusCode::InvalidArg, ctx + "'smooth_file' is only valid for dtype=lloyd3nz");
            }
            if (!it->second.is_string() || std::get<std::string>(it->second.v).empty()) {
                return Status::error(StatusCode::InvalidArg, ctx + "'smooth_file' must be a non-empty string");
            }
            rule.smooth_file = std::get<std::string>(it->second.v);
        }
        if (auto it = obj.find("smooth"); it != obj.end()) {
            if (rule.dtype != QuantRuleDtype::Lloyd3nz) {
                return Status::error(StatusCode::InvalidArg, ctx + "'smooth' is only valid for dtype=lloyd3nz");
            }
            if (!it->second.is_bool()) {
                return Status::error(StatusCode::InvalidArg, ctx + "'smooth' must be a boolean");
            }
            rule.allow_smooth = std::get<bool>(it->second.v);
        }
        out_rules.push_back(std::move(rule));
    }
    return Status::ok();
}

const QuantRule* match_quant_rule(const PackQuantArgs& qa, const std::string& name,
                                  const std::string& alt_name) {
    for (const QuantRule& rule : qa.quant_rules) {
        if (std::regex_search(name, rule.regex) ||
            (!alt_name.empty() && std::regex_search(alt_name, rule.regex))) {
            ++rule.match_count;
            return &rule;
        }
    }
    return nullptr;
}

enum class PyQuantTarget { Dense, Int4, Int8, Lloyd3nz };

bool py_should_quantize(const std::string& name, const std::vector<int64_t>& shape, bool quant_lm_head) {
    if (shape.size() != 2u) return false;
    if (name == "model.embed_tokens.weight" || name == "model.language_model.embed_tokens.weight") return false;
    if (name == "lm_head.weight") return quant_lm_head;
    const bool layer_prefixed = (name.rfind("model.layers.", 0) == 0) ||
                                (name.rfind("model.language_model.layers.", 0) == 0);
    if (!layer_prefixed || !ends_with(name, ".weight")) return false;
    // Zaya fused router MLP and LFM2/2.5 MoE routers are kept BF16.
    // Dory2 loop-conditioning heads/adapters are precomputed per loop, not per token.
    if (name.find(".mlp.gate.") != std::string::npos ||
        name.find(".feed_forward.gate.") != std::string::npos ||
        name.find(".loop_conditioning.") != std::string::npos ||
        name.find(".state_update.") != std::string::npos) return false;
    static const char* const kPatterns[] = {
        "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj",
        "gate_proj", "up_proj", "down_proj",
        // Dory2 GDP projections (z/a/b gates share the mixer's token pathway).
        "z_proj", "a_proj", "b_proj",
    };
    for (const char* p : kPatterns) {
        if (name.find(p) != std::string::npos) return true;
    }
    if (name.find(".feed_forward.") != std::string::npos &&
        (ends_with(name, ".w1.weight") || ends_with(name, ".w2.weight") || ends_with(name, ".w3.weight"))) {
        return true;
    }
    return false;
}

bool l3_shape_eligible(const std::vector<int64_t>& shape, const PackQuantArgs& qa) {
    if (shape.size() != 2u) return false;
    const int64_t k = shape[1];
    if (k <= 0) return false;
    const uint32_t g = qa.l3_group_size;
    if (g != 32u && g != 64u) return false;
    if ((k % static_cast<int64_t>(g)) != 0) return false;
    if (qa.rot_block == 128u && (k % 128) != 0) return false;
    return true;
}

PyQuantTarget py_target_dtype(const std::string& name, const std::vector<int64_t>& shape,
                              bool quant_lm_head, const PackQuantArgs& qa) {
    if (qa.component_mode) {
        if (qa.component_dtype != "int8" && qa.component_dtype != "int4") return PyQuantTarget::Dense;
        if (shape.size() != 2u || !ends_with(name, ".weight")) return PyQuantTarget::Dense;
        // Keep embedding/codebook tables and odd-sized projections dense.
        if ((name == "lm_head.weight" && !qa.quant_lm_head) || name.find("embed") != std::string::npos ||
            name.find("codebook") != std::string::npos) {
            return PyQuantTarget::Dense;
        }
        const int64_t k = shape[1];
        if (k <= 0) return PyQuantTarget::Dense;
        if (qa.component_dtype == "int8") {
            if ((k % 128) != 0) return PyQuantTarget::Dense;
            return PyQuantTarget::Int8;
        }
        const int64_t k_req = qa.rot_block == 128u ? 128 : 32;
        const int64_t eff_g = qa.group_size == 0u ? k : static_cast<int64_t>(qa.group_size);
        if (eff_g <= 0 || (k % k_req) != 0 || (k % eff_g) != 0) return PyQuantTarget::Dense;
        return PyQuantTarget::Int4;
    }
    if (shape.size() == 3u &&
        (ends_with(name, ".mlp.experts.gate_up_proj") || ends_with(name, ".mlp.experts.down_proj"))) {
        return qa.dense_dtype == "bf16" ? PyQuantTarget::Dense : PyQuantTarget::Int8;
    }
    if (name == "lm_head.weight") {
        if (!quant_lm_head || qa.lm_head_dtype == "bf16") return PyQuantTarget::Dense;
        return qa.lm_head_dtype == "int8" ? PyQuantTarget::Int8 : PyQuantTarget::Int4;
    }
    // Dory2 mixers use ".mixer." rather than ".self_attn."/".mlp." segments.
    // GDP + GQA projections follow attn_dtype; ReLU2 MLP follows dense_dtype.
    if (qa.is_dory2 && name.find(".mixer.") != std::string::npos) {
        if (!py_should_quantize(name, shape, quant_lm_head)) return PyQuantTarget::Dense;
        const bool is_mlp = ends_with(name, ".up_proj.weight") || ends_with(name, ".down_proj.weight");
        const std::string& dt = is_mlp ? qa.dense_dtype : qa.attn_dtype;
        if (dt == "bf16") return PyQuantTarget::Dense;
        if (dt == "int3") return l3_shape_eligible(shape, qa) ? PyQuantTarget::Lloyd3nz : PyQuantTarget::Dense;
        return dt == "int8" ? PyQuantTarget::Int8 : PyQuantTarget::Int4;
    }
    if (!py_should_quantize(name, shape, quant_lm_head)) return PyQuantTarget::Dense;
    if (name.find(".self_attn.") != std::string::npos &&
        (name.find("q_proj") != std::string::npos || name.find("k_proj") != std::string::npos ||
         name.find("v_proj") != std::string::npos || name.find("o_proj") != std::string::npos ||
         name.find("out_proj") != std::string::npos || name.find("gate_proj") != std::string::npos)) {
        if (qa.attn_dtype == "bf16") return PyQuantTarget::Dense;
        if (qa.attn_dtype == "int3") return l3_shape_eligible(shape, qa) ? PyQuantTarget::Lloyd3nz : PyQuantTarget::Dense;
        return qa.attn_dtype == "int8" ? PyQuantTarget::Int8 : PyQuantTarget::Int4;
    }
    if (name.find(".experts.") != std::string::npos) {
        if (qa.dense_dtype == "int3") return l3_shape_eligible(shape, qa) ? PyQuantTarget::Lloyd3nz : PyQuantTarget::Dense;
        return PyQuantTarget::Int4;
    }
    if (name.find(".mlp.") != std::string::npos ||
        name.find(".feed_forward.") != std::string::npos ||
        name.find(".conv.") != std::string::npos) {
        if (qa.dense_dtype == "bf16") return PyQuantTarget::Dense;
        if (qa.dense_dtype == "int3") return l3_shape_eligible(shape, qa) ? PyQuantTarget::Lloyd3nz : PyQuantTarget::Dense;
        return qa.dense_dtype == "int8" ? PyQuantTarget::Int8 : PyQuantTarget::Int4;
    }
    if (qa.dense_dtype == "int3" && l3_shape_eligible(shape, qa)) return PyQuantTarget::Lloyd3nz;
    return PyQuantTarget::Int4;
}

Status build_python_plan(const std::vector<SafetensorsFileEntry>& entries,
                         const PackQuantArgs& qa, QuantPlan& plan) {
    plan = QuantPlan{};
    plan.tndx.reserve(entries.size() + 16u);
    plan.jobs.reserve(entries.size());

    // Block-scaled FP8 source tensors carry a companion `<weight>_scale_inv` entry.
    // Map each FP8 weight to its scale tensor and keep scale tensors out of the output.
    std::map<size_t, size_t> fp8_scale_of;
    std::set<size_t> fp8_scale_indices;
    {
        std::unordered_map<std::string, size_t> by_name;
        by_name.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) by_name[entries[i].name] = i;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].desc.dtype != DType::FP8_E4M3) continue;
            const std::vector<int64_t> fp8_shape = tensor_shape(entries[i].desc);
            if (fp8_shape.size() != 2u) {
                return Status::error(StatusCode::Unsupported,
                                     "FP8 quantized tensor must be 2D: " + entries[i].name);
            }
            std::string scale_name = entries[i].name + "_scale_inv";
            auto sit = by_name.find(scale_name);
            if (sit == by_name.end() && entries[i].name.size() > 7 &&
                entries[i].name.compare(entries[i].name.size() - 7, 7, ".weight") == 0) {
                scale_name = entries[i].name.substr(0, entries[i].name.size() - 7) + ".weight_scale";
                sit = by_name.find(scale_name);
            }
            if (sit == by_name.end()) {
                return Status::error(StatusCode::Unsupported,
                                     "FP8 tensor missing _scale_inv or .weight_scale: " + entries[i].name);
            }
            const SafetensorsFileEntry& sc = entries[sit->second];
            if ((sc.desc.dtype != DType::FP16 && sc.desc.dtype != DType::FP32 &&
                 sc.desc.dtype != DType::BF16) ||
                sc.desc.rank != 2u) {
                return Status::error(StatusCode::Unsupported,
                                     "FP8 scale tensor must be BF16/FP16/FP32 [blocks_n, blocks_k]: " + scale_name);
            }
            const int64_t exp_rows = (fp8_shape[0] + qa.fp8_block_n - 1) / qa.fp8_block_n;
            const int64_t exp_cols = (fp8_shape[1] + qa.fp8_block_k - 1) / qa.fp8_block_k;
            if (sc.desc.dims[0] != exp_rows || sc.desc.dims[1] != exp_cols) {
                return Status::error(StatusCode::VerifyFailed,
                                     "FP8 scale shape mismatch for " + entries[i].name);
            }
            fp8_scale_of[i] = sit->second;
            fp8_scale_indices.insert(sit->second);
        }
    }

    std::vector<size_t> regular_indices;
    regular_indices.reserve(entries.size());
    std::map<std::pair<std::string, std::string>, std::vector<std::pair<int64_t, size_t>>> expert_groups;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (fp8_scale_indices.count(i)) continue;
        std::string prefix, suffix;
        int64_t id = 0;
        if (!qa.stack_experts || !parse_expert_name(entries[i].name, prefix, id, suffix)) {
            regular_indices.push_back(i);
        } else {
            expert_groups[{std::move(prefix), std::move(suffix)}].push_back({id, i});
        }
    }

    struct StackedGroup {
        std::string name;
        std::vector<size_t> members;
    };
    std::vector<StackedGroup> stacked_groups;
    for (auto& kv : expert_groups) {
        auto& items = kv.second;
        std::sort(items.begin(), items.end(),
                  [](const std::pair<int64_t, size_t>& a, const std::pair<int64_t, size_t>& b) {
                      return a.first < b.first;
                  });
        bool valid = true;
        for (size_t j = 0; j < items.size(); ++j) {
            if (items[j].first != static_cast<int64_t>(j)) { valid = false; break; }
        }
        if (valid) {
            const SafetensorsFileEntry& first = entries[items[0].second];
            for (size_t j = 1; j < items.size(); ++j) {
                if (!same_dtype_shape(first, entries[items[j].second])) { valid = false; break; }
            }
        }
        if (!valid) {
            for (const auto& it : items) regular_indices.push_back(it.second);
            continue;
        }
        StackedGroup sg;
        sg.name = kv.first.first + "." + kv.first.second;
        for (const auto& it : items) sg.members.push_back(it.second);
        stacked_groups.push_back(std::move(sg));
    }
    const uint32_t stack_total = static_cast<uint32_t>(stacked_groups.size());
    uint64_t cursor = 0;

    auto attach_fp8_scale = [&](PlanJob& job, const std::vector<size_t>& members,
                                bool transpose = false) -> Status {
        if (members.empty()) return Status::ok();
        const size_t idx0 = members[0];
        if (entries[idx0].desc.dtype != DType::FP8_E4M3) return Status::ok();
        if (transpose) {
            return Status::error(StatusCode::Unsupported,
                                 "FP8 source only supported for non-transposed 2D units: " + job.name);
        }
        job.fp8_scales.clear();
        job.fp8_scales.reserve(members.size());
        for (size_t mi = 0; mi < members.size(); ++mi) {
            const size_t idx = members[mi];
            auto it = fp8_scale_of.find(idx);
            if (it == fp8_scale_of.end()) {
                return Status::error(StatusCode::Unsupported,
                                     "FP8 weight missing block scale: " + entries[idx].name);
            }
            const SafetensorsFileEntry& sc = entries[it->second];
            if (mi == 0) {
                job.fp8_scale_dtype = sc.desc.dtype;
                job.fp8_scale_rows = sc.desc.dims[0];
                job.fp8_scale_cols = sc.desc.dims[1];
            } else if (sc.desc.dtype != job.fp8_scale_dtype ||
                       sc.desc.dims[0] != job.fp8_scale_rows ||
                       sc.desc.dims[1] != job.fp8_scale_cols) {
                return Status::error(StatusCode::VerifyFailed,
                                     "mismatched FP8 block scale metadata in stacked unit: " + job.name);
            }
            job.fp8_scales.push_back(SourceSlice{sc.shard_path, sc.file_offset, sc.byte_size});
        }
        job.src_fp8 = true;
        job.fp8_block_n = static_cast<int64_t>(qa.fp8_block_n);
        job.fp8_block_k = static_cast<int64_t>(qa.fp8_block_k);
        return Status::ok();
    };

    auto append_dense_unit = [&](const std::string& unit_name,
                                 const std::vector<size_t>& members, bool is_stacked,
                                 uint32_t stack_index) -> Status {
        if (members.empty()) return Status::error(StatusCode::Internal, "empty tensor unit");
        const SafetensorsFileEntry& first = entries[members[0]];
        const std::vector<int64_t> base_shape = tensor_shape(first.desc);
        const uint64_t e_cnt = static_cast<uint64_t>(members.size());
        const bool src_is_fp8 = first.desc.dtype == DType::FP8_E4M3;
        const bool preserve_f32 = ends_with(unit_name, ".expert_bias");
        const bool convert_dense =
            src_is_fp8 ||
            (!preserve_f32 && qa.convert_dense_to_bf16 &&
             (first.desc.dtype == DType::FP16 || first.desc.dtype == DType::FP32));
        const DType out_dtype = convert_dense ? DType::BF16 : first.desc.dtype;
        uint64_t elems_per_member = 1;
        for (int64_t d : base_shape) {
            if (d < 0 || !safe_mul_u64(elems_per_member, static_cast<uint64_t>(d), elems_per_member)) {
                return Status::error(StatusCode::InvalidArg, "tensor element count overflow: " + unit_name);
            }
        }
        const uint64_t out_elem_size = dtype_size_bytes(out_dtype);
        uint64_t member_out_bytes = 0;
        if (out_elem_size == 0u || !safe_mul_u64(elems_per_member, out_elem_size, member_out_bytes)) {
            return Status::error(StatusCode::InvalidArg, "tensor output size overflow: " + unit_name);
        }
        uint64_t total = 0;
        if (convert_dense) {
            if (!safe_mul_u64(member_out_bytes, e_cnt, total)) {
                return Status::error(StatusCode::InvalidArg, "tensor byte size overflow: " + unit_name);
            }
        } else {
            for (size_t mi : members) {
                if (!safe_add_u64(total, entries[mi].byte_size, total)) {
                    return Status::error(StatusCode::InvalidArg, "tensor byte size overflow: " + unit_name);
                }
            }
        }
        uint64_t off = 0;
        if (!align_up_u64(cursor, qa.align, off) || !safe_add_u64(off, total, cursor)) {
            return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow: " + unit_name);
        }
        LoomTensorEntry te{};
        te.name = unit_name;
        te.raw_dtype = static_cast<uint32_t>(out_dtype);
        te.dtype = out_dtype;
        te.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        const uint32_t base_rank = first.desc.rank;
        const uint32_t out_rank = is_stacked ? (base_rank + 1u) : base_rank;
        if (out_rank == 0u || out_rank > 8u) {
            return Status::error(StatusCode::InvalidArg, "invalid tensor rank: " + unit_name);
        }
        te.rank = out_rank;
        uint32_t di = 0;
        if (is_stacked) te.dims[di++] = static_cast<int64_t>(e_cnt);
        for (uint32_t d = 0; d < base_rank; ++d) te.dims[di++] = first.desc.dims[d];
        te.quant_meta_idx = 0xFFFFFFFFu;
        te.shard_index = 0;
        te.data_offset = off;
        te.byte_size = total;
        const uint32_t t_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(te));

        PlanJob job;
        job.quantized = false;
        job.stacked = is_stacked;
        job.name = unit_name;
        job.dense_out_dtype = convert_dense ? out_dtype : DType::Invalid;
        for (size_t mi : members) {
            const SafetensorsFileEntry& fe = entries[mi];
            job.sources.push_back(SourceSlice{fe.shard_path, fe.file_offset, fe.byte_size});
        }
        job.src_dtype = first.desc.dtype;
        job.shape = base_shape;
        job.tndx_index = t_idx;
        job.stack_index = stack_index;
        job.stack_total = stack_total;
        if (Status st = attach_fp8_scale(job, members); !st) return st;
        plan.jobs.push_back(std::move(job));
        return Status::ok();
    };

    auto append_int4_unit = [&](const std::string& unit_name,
                                const std::vector<size_t>& members, bool is_stacked,
                                uint32_t stack_index,
                                const QuantRule* rule = nullptr) -> Status {
        if (members.empty()) return Status::error(StatusCode::Internal, "empty tensor unit");
        const SafetensorsFileEntry& first = entries[members[0]];
        const std::vector<int64_t> shape = tensor_shape(first.desc);
        if (shape.size() != 2u) {
            return Status::error(StatusCode::InvalidArg, "INT4 quantization requires 2D weights: " + unit_name);
        }
        if (first.desc.dtype != DType::BF16 && first.desc.dtype != DType::FP16 &&
            first.desc.dtype != DType::FP32 && first.desc.dtype != DType::FP8_E4M3) {
            return Status::error(StatusCode::Unsupported, "INT4 quantization requires BF16/FP16/FP32/FP8 source: " + unit_name);
        }
        const uint32_t eff_group_arg = (rule && rule->has_group_size) ? rule->group_size : qa.group_size;
        const uint32_t eff_rot_block = (rule && rule->has_rot_block) ? rule->rot_block : qa.rot_block;
        const uint64_t eff_rot_seed = (rule && rule->has_rot_seed) ? rule->rot_seed : qa.rot_seed;
        const int32_t eff_qmin = (rule && rule->has_qmin) ? rule->qmin : qa.qmin;
        const bool eff_mse_clip = (rule && rule->has_mse_clip) ? rule->mse_clip : qa.mse_clip;
        const int64_t n = shape[0], k = shape[1];
        if (n <= 0 || k <= 0) return Status::error(StatusCode::InvalidArg, "INT4 requires positive shape: " + unit_name);
        const int64_t k_req = eff_rot_block == 128u ? 128 : 32;
        if ((k % k_req) != 0) {
            return Status::error(StatusCode::InvalidArg,
                                 unit_name + ": K=" + std::to_string(k) + " must be divisible by " + std::to_string(k_req));
        }
        const int64_t eff_g = eff_group_arg == 0u ? k : static_cast<int64_t>(eff_group_arg);
        if (eff_g <= 0 || (k % eff_g) != 0) {
            return Status::error(StatusCode::InvalidArg, unit_name + ": K not divisible by group size");
        }
        uint64_t elems = 0, w_per = 0, groups_k = 0, s_per = 0, w_total = 0, s_total = 0;
        if (!safe_mul_u64(static_cast<uint64_t>(n), static_cast<uint64_t>(k), elems)) {
            return Status::error(StatusCode::InvalidArg, "tensor element count overflow: " + unit_name);
        }
        w_per = elems / 2u;
        groups_k = static_cast<uint64_t>(k / eff_g);
        if (!safe_mul_u64(static_cast<uint64_t>(n), groups_k, s_per)) {
            return Status::error(StatusCode::InvalidArg, "quantized tensor size overflow: " + unit_name);
        }
        const uint64_t e_cnt = static_cast<uint64_t>(members.size());
        if (!safe_mul_u64(w_per, e_cnt, w_total)) {
            return Status::error(StatusCode::InvalidArg, "quantized tensor size overflow: " + unit_name);
        }
        if (!safe_mul_u64(s_per, e_cnt, s_per) || !safe_mul_u64(s_per, 2u, s_total)) {
            return Status::error(StatusCode::InvalidArg, "quantized tensor size overflow: " + unit_name);
        }
        uint64_t w_off = 0, s_off = 0, w_end = 0;
        if (!align_up_u64(cursor, qa.align, w_off) ||
            !safe_add_u64(w_off, w_total, w_end) ||
            !align_up_u64(w_end, qa.align, s_off) ||
            !safe_add_u64(s_off, s_total, cursor)) {
            return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow: " + unit_name);
        }
        const uint32_t q_idx = static_cast<uint32_t>(plan.qmet_entries.size());
        LoomTensorEntry wte{};
        wte.name = unit_name;
        wte.raw_dtype = static_cast<uint32_t>(DType::INT4_SYM_G);
        wte.dtype = DType::INT4_SYM_G;
        wte.layout_kind = static_cast<uint32_t>(LayoutKind::PackedI4NibbleK);
        wte.rank = is_stacked ? 3u : 2u;
        if (is_stacked) {
            wte.dims[0] = static_cast<int64_t>(e_cnt);
            wte.dims[1] = n;
            wte.dims[2] = k;
        } else {
            wte.dims[0] = n;
            wte.dims[1] = k;
        }
        wte.quant_meta_idx = q_idx;
        wte.data_offset = w_off;
        wte.byte_size = w_total;
        const uint32_t w_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(wte));

        const std::string s_name = unit_name + ".scales";
        LoomTensorEntry ste{};
        ste.name = s_name;
        ste.raw_dtype = static_cast<uint32_t>(DType::FP16);
        ste.dtype = DType::FP16;
        ste.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        ste.rank = is_stacked ? 3u : 2u;
        if (is_stacked) {
            ste.dims[0] = static_cast<int64_t>(e_cnt);
            ste.dims[1] = n;
            ste.dims[2] = k / eff_g;
        } else {
            ste.dims[0] = n;
            ste.dims[1] = k / eff_g;
        }
        ste.quant_meta_idx = 0xFFFFFFFFu;
        ste.data_offset = s_off;
        ste.byte_size = s_total;
        const uint32_t s_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(ste));

        const std::string codec = (eff_g == k) ? "int4_sym_pc_fp16"
                                               : ("int4_sym_g" + std::to_string(eff_g) + "_fp16");
        plan.qmet_entries.push_back(qmet_entry_json(codec, static_cast<uint32_t>(eff_g), eff_qmin,
                                                    eff_rot_block, eff_rot_seed, s_name));

        PlanJob job;
        job.quantized = true;
        job.int8_job = false;
        job.stacked = is_stacked;
        job.name = unit_name;
        for (size_t mi : members) {
            const SafetensorsFileEntry& fe = entries[mi];
            if (fe.desc.dtype != first.desc.dtype) {
                return Status::error(StatusCode::InvalidArg, "mixed source dtypes in unit: " + unit_name);
            }
            job.sources.push_back(SourceSlice{fe.shard_path, fe.file_offset, fe.byte_size});
        }
        job.src_dtype = first.desc.dtype;
        job.shape = {n, k};
        job.tndx_index = w_idx;
        job.scale_tndx_index = s_idx;
        job.eff_g = static_cast<uint32_t>(eff_g);
        job.stack_index = stack_index;
        job.stack_total = stack_total;
        job.has_job_qopt = true;
        job.job_rot_block = eff_rot_block;
        job.job_rot_seed = eff_rot_seed;
        job.job_qmin = eff_qmin;
        job.job_mse_clip = eff_mse_clip;
        if (Status st = attach_fp8_scale(job, members); !st) return st;
        plan.jobs.push_back(std::move(job));

        uint64_t all_elems = 0, all_bytes = 0;
        if (!safe_mul_u64(elems, e_cnt, all_elems) ||
            !safe_add_u64(w_total, s_total, all_bytes)) {
            return Status::error(StatusCode::InvalidArg, "quantized stats overflow: " + unit_name);
        }
        plan.q_count += e_cnt;
        plan.total_w_elems += all_elems;
        plan.total_w_bytes += all_bytes;
        return Status::ok();
    };

    auto append_int8_unit = [&](const std::string& unit_name,
                                const std::vector<size_t>& members,
                                uint32_t src_rows, uint32_t src_cols,
                                const std::vector<int64_t>& w_dims,
                                const std::vector<int64_t>& s_dims,
                                uint32_t rot_block, uint64_t rot_seed,
                                bool transpose,
                                bool is_stacked = false,
                                uint32_t stack_index = 0u) -> Status {
        if (members.empty()) return Status::error(StatusCode::Internal, "empty tensor unit");
        if (is_stacked && transpose) {
            return Status::error(StatusCode::Unsupported, "stacked INT8 transpose is unsupported: " + unit_name);
        }
        const SafetensorsFileEntry& first = entries[members[0]];
        if (first.desc.dtype != DType::BF16 && first.desc.dtype != DType::FP16 &&
            first.desc.dtype != DType::FP32 && first.desc.dtype != DType::FP8_E4M3) {
            return Status::error(StatusCode::Unsupported, "INT8 quantization requires BF16/FP16/FP32/FP8 source: " + unit_name);
        }
        if (!transpose && (src_cols % 128u) != 0u) {
            return Status::error(StatusCode::InvalidArg,
                                 unit_name + ": INT8 linear K=" + std::to_string(src_cols) +
                                     " must be divisible by 128");
        }
        const uint64_t e_cnt = is_stacked ? static_cast<uint64_t>(members.size()) : 1u;
        uint64_t elems_per = 0, elems = 0, scales_per = 0, with_scale = 0;
        const int64_t scale_count = transpose ? static_cast<int64_t>(src_cols) : static_cast<int64_t>(src_rows);
        const int64_t qmet_group = transpose ? static_cast<int64_t>(src_rows) : static_cast<int64_t>(src_cols);
        if (!safe_mul_u64(static_cast<uint64_t>(src_rows), static_cast<uint64_t>(src_cols), elems_per) ||
            !safe_mul_u64(elems_per, e_cnt, elems) ||
            !safe_mul_u64(static_cast<uint64_t>(scale_count), e_cnt, scales_per) ||
            !safe_mul_u64(scales_per, 2u, with_scale)) {
            return Status::error(StatusCode::InvalidArg, "quantized tensor size overflow: " + unit_name);
        }
        uint64_t w_off = 0, s_off = 0, w_end = 0;
        if (!align_up_u64(cursor, qa.align, w_off) ||
            !safe_add_u64(w_off, elems, w_end) ||
            !align_up_u64(w_end, qa.align, s_off) ||
            !safe_add_u64(s_off, with_scale, cursor)) {
            return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow: " + unit_name);
        }
        const uint32_t q_idx = static_cast<uint32_t>(plan.qmet_entries.size());
        LoomTensorEntry wte{};
        wte.name = unit_name;
        wte.raw_dtype = static_cast<uint32_t>(DType::INT8);
        wte.dtype = DType::INT8;
        wte.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        wte.rank = static_cast<uint32_t>(w_dims.size());
        if (wte.rank == 0u || wte.rank > 8u) {
            return Status::error(StatusCode::InvalidArg, "invalid INT8 tensor rank: " + unit_name);
        }
        for (uint32_t di = 0; di < wte.rank; ++di) wte.dims[di] = w_dims[di];
        wte.quant_meta_idx = q_idx;
        wte.data_offset = w_off;
        wte.byte_size = elems;
        const uint32_t w_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(wte));

        const std::string s_name = unit_name + ".scales";
        LoomTensorEntry ste{};
        ste.name = s_name;
        ste.raw_dtype = static_cast<uint32_t>(DType::FP16);
        ste.dtype = DType::FP16;
        ste.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        ste.rank = static_cast<uint32_t>(s_dims.size());
        for (uint32_t di = 0; di < ste.rank; ++di) ste.dims[di] = s_dims[di];
        ste.quant_meta_idx = 0xFFFFFFFFu;
        ste.data_offset = s_off;
        ste.byte_size = with_scale;
        const uint32_t s_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(ste));

        plan.qmet_entries.push_back(qmet_entry_json_i8(s_name, static_cast<uint32_t>(qmet_group),
                                                       rot_block, rot_seed));

        PlanJob job;
        job.quantized = true;
        job.int8_job = true;
        job.int8_transpose = transpose;
        job.stacked = is_stacked;
        job.name = unit_name;
        for (size_t mi : members) {
            const SafetensorsFileEntry& fe = entries[mi];
            if (fe.desc.dtype != first.desc.dtype) {
                return Status::error(StatusCode::InvalidArg, "mixed source dtypes in unit: " + unit_name);
            }
            job.sources.push_back(SourceSlice{fe.shard_path, fe.file_offset, fe.byte_size});
        }
        job.src_dtype = first.desc.dtype;
        job.shape = {static_cast<int64_t>(src_rows), static_cast<int64_t>(src_cols)};
        job.tndx_index = w_idx;
        job.scale_tndx_index = s_idx;
        job.eff_g = static_cast<uint32_t>(qmet_group);
        job.stack_index = stack_index;
        job.stack_total = stack_total;
        job.job_rot_block = rot_block;
        job.job_rot_seed = rot_seed;
        if (Status st = attach_fp8_scale(job, members, transpose); !st) return st;
        plan.jobs.push_back(std::move(job));
        plan.q_count += e_cnt;
        plan.total_w_elems += elems;
        plan.total_w_bytes += elems + with_scale;
        return Status::ok();
    };

    std::map<std::vector<uint8_t>, std::string> lloyd3nz_shared_smooth_dedup;
    auto append_lloyd3nz_unit = [&](const std::string& unit_name,
                                    const std::vector<size_t>& members,
                                    bool is_stacked,
                                    uint32_t stack_index,
                                    const QuantRule* rule) -> Status {
        if (members.empty()) return Status::error(StatusCode::Internal, "empty tensor unit");
        const SafetensorsFileEntry& first = entries[members[0]];
        if (first.desc.dtype != DType::BF16 && first.desc.dtype != DType::FP16 &&
            first.desc.dtype != DType::FP32 && first.desc.dtype != DType::FP8_E4M3) {
            return Status::error(StatusCode::Unsupported,
                                 "LLOYD3NZ quantization requires BF16/FP16/FP32/FP8 source: " + unit_name);
        }
        const std::vector<int64_t> shp = tensor_shape(first.desc);
        if (shp.size() != 2u) {
            return Status::error(StatusCode::InvalidArg,
                                 "LLOYD3NZ quantization requires 2D weights: " + unit_name);
        }
        const int64_t n = shp[0];
        const int64_t k = shp[1];
        const uint32_t eff_g = (rule && rule->has_group_size) ? rule->group_size
                                                             : (qa.l3_mode ? qa.l3_group_size : 32u);
        const uint32_t eff_rot_block = (rule && rule->has_rot_block) ? rule->rot_block : qa.rot_block;
        const uint64_t eff_rot_seed = (rule && rule->has_rot_seed) ? rule->rot_seed : qa.rot_seed;
        if (eff_g != 32u && eff_g != 64u) {
            return Status::error(StatusCode::InvalidArg, unit_name + ": int3 group_size must be 32 or 64");
        }
        if (eff_rot_block != 0u && eff_rot_block != 128u) {
            return Status::error(StatusCode::InvalidArg, unit_name + ": int3 rot_block must be 0 or 128");
        }
        if ((k % static_cast<int64_t>(eff_g)) != 0 || (eff_rot_block == 128u && (k % 128) != 0)) {
            return Status::error(StatusCode::InvalidArg, unit_name + ": incompatible K=" + std::to_string(k));
        }
        const uint64_t e_cnt = static_cast<uint64_t>(members.size());
        uint64_t elems = 0, w_per = 0, s_per = 0, w_total = 0, s_total = 0, cb_total = 0;
        if (!safe_mul_u64(static_cast<uint64_t>(n), static_cast<uint64_t>(k), elems)) {
            return Status::error(StatusCode::InvalidArg, "tensor element count overflow: " + unit_name);
        }
        w_per = (elems / 8u) * 3u;
        s_per = static_cast<uint64_t>(n) * static_cast<uint64_t>(k / static_cast<int64_t>(eff_g));
        if (!safe_mul_u64(w_per, e_cnt, w_total) ||
            !safe_mul_u64(s_per, e_cnt, s_total) ||
            !safe_mul_u64(e_cnt, 16u, cb_total)) {
            return Status::error(StatusCode::InvalidArg, "lloyd3nz size overflow: " + unit_name);
        }

        const bool has_file_smooth = rule && !rule->smooth_file.empty();
        const CalibSmoothData* inline_smooth_ptr = nullptr;
        if (!has_file_smooth && (!rule || rule->allow_smooth)) {
            auto cit = qa.calib_smooth.find(unit_name);
            if (cit != qa.calib_smooth.end()) {
                const CalibSmoothData& sd = cit->second;
                if (sd.k == k && (sd.experts == 1u || (is_stacked && sd.experts == e_cnt))) {
                    inline_smooth_ptr = &sd;
                }
            }
        }
        const bool has_smooth = has_file_smooth || (inline_smooth_ptr != nullptr);
        uint64_t sm_total = 0;
        bool sm_per_expert = false;
        bool emit_smooth_tensor = has_smooth;
        std::string dedup_smooth_name;
        std::vector<uint8_t> sm_bytes_cache;
        if (has_file_smooth) {
            std::error_code ec;
            const auto fsz = std::filesystem::file_size(rule->smooth_file, ec);
            if (ec) {
                return Status::error(StatusCode::NotFound,
                                     "lloyd3nz smooth_file unreadable: " + rule->smooth_file);
            }
            const uint64_t shared_bytes = static_cast<uint64_t>(k) * 2u;
            const uint64_t per_exp_bytes = shared_bytes * e_cnt;
            if (fsz == shared_bytes) {
                sm_total = shared_bytes;
                sm_per_expert = false;
                if (!read_file_bytes(rule->smooth_file, sm_bytes_cache, 64ull * 1024ull * 1024ull) ||
                    sm_bytes_cache.size() != static_cast<size_t>(shared_bytes)) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "lloyd3nz smooth_file read mismatch: " + rule->smooth_file);
                }
                const auto dit = lloyd3nz_shared_smooth_dedup.find(sm_bytes_cache);
                if (dit != lloyd3nz_shared_smooth_dedup.end()) {
                    emit_smooth_tensor = false;
                    dedup_smooth_name = dit->second;
                    sm_total = 0;
                }
            } else if (is_stacked && fsz == per_exp_bytes) {
                sm_total = per_exp_bytes;
                sm_per_expert = true;
            } else {
                return Status::error(StatusCode::InvalidArg,
                                     "lloyd3nz smooth_file byte size mismatch for " + unit_name);
            }
        } else if (inline_smooth_ptr != nullptr) {
            const uint64_t bytes = static_cast<uint64_t>(inline_smooth_ptr->data.size()) * 2u;
            if (inline_smooth_ptr->experts == 1u) {
                sm_total = bytes;
                sm_per_expert = false;
                sm_bytes_cache.resize(static_cast<size_t>(bytes));
                std::memcpy(sm_bytes_cache.data(), inline_smooth_ptr->data.data(), static_cast<size_t>(bytes));
                const auto dit = lloyd3nz_shared_smooth_dedup.find(sm_bytes_cache);
                if (dit != lloyd3nz_shared_smooth_dedup.end()) {
                    emit_smooth_tensor = false;
                    dedup_smooth_name = dit->second;
                    sm_total = 0;
                }
            } else {
                sm_total = bytes;
                sm_per_expert = true;
            }
        }

        uint64_t w_off = 0, s_off = 0, cb_off = 0, sm_off = 0, tmp_end = 0;
        if (!align_up_u64(cursor, qa.align, w_off) ||
            !safe_add_u64(w_off, w_total, tmp_end) ||
            !align_up_u64(tmp_end, qa.align, s_off) ||
            !safe_add_u64(s_off, s_total, tmp_end) ||
            !align_up_u64(tmp_end, qa.align, cb_off) ||
            !safe_add_u64(cb_off, cb_total, cursor)) {
            return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow: " + unit_name);
        }
        if (emit_smooth_tensor) {
            if (!align_up_u64(cursor, qa.align, sm_off) ||
                !safe_add_u64(sm_off, sm_total, cursor)) {
                return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow (smooth): " + unit_name);
            }
        }

        const uint32_t q_idx = static_cast<uint32_t>(plan.qmet_entries.size());
        LoomTensorEntry wte{};
        wte.name = unit_name;
        wte.raw_dtype = static_cast<uint32_t>(DType::LLOYD3NZ);
        wte.dtype = DType::LLOYD3NZ;
        wte.layout_kind = static_cast<uint32_t>(LayoutKind::PackedLloyd3NZK);
        wte.rank = is_stacked ? 3u : 2u;
        if (is_stacked) { wte.dims[0] = static_cast<int64_t>(e_cnt); wte.dims[1] = n; wte.dims[2] = k; }
        else            { wte.dims[0] = n; wte.dims[1] = k; }
        wte.quant_meta_idx = q_idx;
        wte.data_offset = w_off;
        wte.byte_size = w_total;
        const uint32_t w_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(wte));

        const std::string s_name = unit_name + ".scales";
        LoomTensorEntry ste{};
        ste.name = s_name;
        ste.raw_dtype = static_cast<uint32_t>(DType::FP8_E4M3);
        ste.dtype = DType::FP8_E4M3;
        ste.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        ste.rank = is_stacked ? 3u : 2u;
        if (is_stacked) { ste.dims[0] = static_cast<int64_t>(e_cnt); ste.dims[1] = n; ste.dims[2] = k / static_cast<int64_t>(eff_g); }
        else            { ste.dims[0] = n; ste.dims[1] = k / static_cast<int64_t>(eff_g); }
        ste.quant_meta_idx = 0xFFFFFFFFu;
        ste.data_offset = s_off;
        ste.byte_size = s_total;
        const uint32_t s_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(ste));

        const std::string cb_name = unit_name + ".codebook";
        LoomTensorEntry cbte{};
        cbte.name = cb_name;
        cbte.raw_dtype = static_cast<uint32_t>(DType::FP32);
        cbte.dtype = DType::FP32;
        cbte.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        cbte.rank = is_stacked ? 2u : 1u;
        if (is_stacked) { cbte.dims[0] = static_cast<int64_t>(e_cnt); cbte.dims[1] = 4; }
        else            { cbte.dims[0] = 4; }
        cbte.quant_meta_idx = 0xFFFFFFFFu;
        cbte.data_offset = cb_off;
        cbte.byte_size = cb_total;
        const uint32_t cb_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(cbte));

        uint32_t sm_idx = 0xFFFFFFFFu;
        std::string sm_name;
        if (emit_smooth_tensor) {
            sm_name = unit_name + ".smooth";
            LoomTensorEntry smte{};
            smte.name = sm_name;
            smte.raw_dtype = static_cast<uint32_t>(DType::FP16);
            smte.dtype = DType::FP16;
            smte.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
            smte.rank = sm_per_expert ? 2u : 1u;
            if (sm_per_expert) { smte.dims[0] = static_cast<int64_t>(e_cnt); smte.dims[1] = k; }
            else               { smte.dims[0] = k; }
            smte.quant_meta_idx = 0xFFFFFFFFu;
            smte.data_offset = sm_off;
            smte.byte_size = sm_total;
            sm_idx = static_cast<uint32_t>(plan.tndx.size());
            plan.tndx.push_back(std::move(smte));
            if (!sm_per_expert) {
                lloyd3nz_shared_smooth_dedup.emplace(std::move(sm_bytes_cache), sm_name);
            }
        } else if (has_smooth) {
            sm_name = dedup_smooth_name;
        }

        plan.qmet_entries.push_back(qmet_entry_json_lloyd3nz(
            eff_g, eff_rot_block, eff_rot_seed, s_name, cb_name, sm_name));

        PlanJob job;
        job.quantized = true;
        job.lloyd3nz_job = true;
        job.stacked = is_stacked;
        job.name = unit_name;
        for (size_t mi : members) {
            const SafetensorsFileEntry& fe = entries[mi];
            if (fe.desc.dtype != first.desc.dtype) {
                return Status::error(StatusCode::InvalidArg, "mixed source dtypes in unit: " + unit_name);
            }
            job.sources.push_back(SourceSlice{fe.shard_path, fe.file_offset, fe.byte_size});
        }
        job.src_dtype = first.desc.dtype;
        job.shape = {n, k};
        job.tndx_index = w_idx;
        job.scale_tndx_index = s_idx;
        job.codebook_tndx_index = cb_idx;
        job.smooth_tndx_index = sm_idx;
        if (has_file_smooth) job.smooth_file = rule->smooth_file;
        else if (inline_smooth_ptr != nullptr) job.smooth_inline = inline_smooth_ptr->data;
        job.eff_g = eff_g;
        job.stack_index = stack_index;
        job.stack_total = stack_total;
        job.job_rot_block = eff_rot_block;
        job.job_rot_seed = eff_rot_seed;
        if (Status st = attach_fp8_scale(job, members); !st) return st;
        plan.jobs.push_back(std::move(job));

        uint64_t all_elems = 0, all_bytes = 0;
        if (!safe_mul_u64(elems, e_cnt, all_elems) ||
            !safe_add_u64(w_total, s_total, all_bytes) ||
            !safe_add_u64(all_bytes, cb_total, all_bytes) ||
            !safe_add_u64(all_bytes, sm_total, all_bytes)) {
            return Status::error(StatusCode::InvalidArg, "lloyd3nz stats overflow: " + unit_name);
        }
        plan.q_count += e_cnt;
        plan.total_w_elems += all_elems;
        plan.total_w_bytes += all_bytes;
        return Status::ok();
    };

    for (size_t idx : regular_indices) {
        const SafetensorsFileEntry& fe = entries[idx];
        const std::vector<int64_t> shape = tensor_shape(fe.desc);
        const std::vector<size_t> one{idx};
        if (fe.name == "diffusion_output_layer.weight") {
            if (shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "diffusion_output_layer.weight must be 2D");
            }
            const uint32_t n_out = static_cast<uint32_t>(shape[0]);
            const uint32_t k_in = static_cast<uint32_t>(shape[1]);
            if (Status st = append_int8_unit(fe.name, one, n_out, k_in, shape,
                                             {static_cast<int64_t>(n_out)}, 0u, qa.rot_seed, false);
                !st) return st;
            continue;
        }
        if (fe.name == "diffusion_markov_head.w2") {
            if (shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "diffusion_markov_head.w2 must be 2D");
            }
            const uint32_t r_dim = static_cast<uint32_t>(shape[0]);
            const uint32_t v_dim = static_cast<uint32_t>(shape[1]);
            if (Status st = append_int8_unit(fe.name, one, r_dim, v_dim,
                                             {static_cast<int64_t>(v_dim), static_cast<int64_t>(r_dim)},
                                             {static_cast<int64_t>(v_dim)}, 0u, qa.rot_seed, true);
                !st) return st;
            continue;
        }
        const QuantRule* rule = match_quant_rule(qa, fe.name, std::string());
        PyQuantTarget target = PyQuantTarget::Dense;
        if (rule) {
            if (rule->dtype == QuantRuleDtype::Int4) target = PyQuantTarget::Int4;
            else if (rule->dtype == QuantRuleDtype::Int8) target = PyQuantTarget::Int8;
            else if (rule->dtype == QuantRuleDtype::Lloyd3nz) target = PyQuantTarget::Lloyd3nz;
            else target = PyQuantTarget::Dense;
        } else {
            target = py_target_dtype(fe.name, shape, qa.quant_lm_head, qa);
        }
        if (target == PyQuantTarget::Lloyd3nz) {
            if (shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "LLOYD3NZ quantization requires 2D weights: " + fe.name);
            }
            if (Status st = append_lloyd3nz_unit(fe.name, one, false, 0u, rule); !st) return st;
        } else if (target == PyQuantTarget::Int4) {
            if (shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "INT4 quantization requires 2D weights: " + fe.name);
            }
            if (Status st = append_int4_unit(fe.name, one, false, 0u, rule); !st) return st;
        } else if (target == PyQuantTarget::Int8) {
            if (shape.size() == 3u) {
                const uint32_t e_cnt = static_cast<uint32_t>(shape[0]);
                const uint32_t n_out = static_cast<uint32_t>(shape[1]);
                const uint32_t k_in = static_cast<uint32_t>(shape[2]);
                const uint32_t eff_rot = (rule && rule->has_rot_block) ? rule->rot_block : 0u;
                const uint64_t eff_seed = (rule && rule->has_rot_seed) ? rule->rot_seed : qa.rot_seed;
                if (Status st = append_int8_unit(fe.name, one, e_cnt * n_out, k_in, shape,
                                                 {static_cast<int64_t>(e_cnt), static_cast<int64_t>(n_out)},
                                                 eff_rot, eff_seed, false);
                    !st) return st;
            } else if (shape.size() == 2u) {
                const uint32_t n_out = static_cast<uint32_t>(shape[0]);
                const uint32_t k_in = static_cast<uint32_t>(shape[1]);
                const uint32_t eff_rot = (rule && rule->has_rot_block) ? rule->rot_block : qa.rot_block;
                const uint64_t eff_seed = (rule && rule->has_rot_seed) ? rule->rot_seed : qa.rot_seed;
                if (Status st = append_int8_unit(fe.name, one, n_out, k_in, shape,
                                                 {static_cast<int64_t>(n_out)}, eff_rot, eff_seed, false);
                    !st) return st;
            } else {
                return Status::error(StatusCode::InvalidArg, "INT8 tensor must be 2D or 3D: " + fe.name);
            }
        } else {
            if (Status st = append_dense_unit(fe.name, one, false, 0u); !st) return st;
        }
    }
    for (uint32_t gi = 0; gi < stacked_groups.size(); ++gi) {
        const StackedGroup& sg = stacked_groups[gi];
        const std::vector<int64_t> base_shape = tensor_shape(entries[sg.members[0]].desc);
        const QuantRule* rule = match_quant_rule(qa, sg.name, entries[sg.members[0]].name);
        PyQuantTarget target = PyQuantTarget::Dense;
        if (rule) {
            if (rule->dtype == QuantRuleDtype::Int4) target = PyQuantTarget::Int4;
            else if (rule->dtype == QuantRuleDtype::Int8) target = PyQuantTarget::Int8;
            else if (rule->dtype == QuantRuleDtype::Lloyd3nz) target = PyQuantTarget::Lloyd3nz;
            else target = PyQuantTarget::Dense;
        } else {
            const bool quant = py_should_quantize(entries[sg.members[0]].name, base_shape, qa.quant_lm_head);
            if (quant && qa.dense_dtype == "int3") {
                target = l3_shape_eligible(base_shape, qa) ? PyQuantTarget::Lloyd3nz : PyQuantTarget::Dense;
            } else {
                target = quant ? PyQuantTarget::Int4 : PyQuantTarget::Dense;
            }
        }
        if (target == PyQuantTarget::Lloyd3nz) {
            if (base_shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg,
                                     "LLOYD3NZ stacked experts require 2D member weights: " + sg.name);
            }
            if (Status st = append_lloyd3nz_unit(sg.name, sg.members, true, gi, rule); !st) return st;
        } else if (target == PyQuantTarget::Int4) {
            if (base_shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "INT4 stacked experts require 2D member weights: " + sg.name);
            }
            if (Status st = append_int4_unit(sg.name, sg.members, true, gi, rule); !st) return st;
        } else if (target == PyQuantTarget::Int8) {
            if (base_shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "INT8 stacked experts require 2D member weights: " + sg.name);
            }
            const int64_t e_cnt = static_cast<int64_t>(sg.members.size());
            const int64_t n_out = base_shape[0];
            const int64_t k_in = base_shape[1];
            const uint32_t eff_rot = (rule && rule->has_rot_block) ? rule->rot_block : qa.rot_block;
            const uint64_t eff_seed = (rule && rule->has_rot_seed) ? rule->rot_seed : qa.rot_seed;
            if (Status st = append_int8_unit(sg.name, sg.members,
                                             static_cast<uint32_t>(n_out), static_cast<uint32_t>(k_in),
                                             {e_cnt, n_out, k_in}, {e_cnt, n_out},
                                             eff_rot, eff_seed, false, true, gi);
                !st) return st;
        } else {
            if (Status st = append_dense_unit(sg.name, sg.members, true, gi); !st) return st;
        }
    }
    plan.data_bytes = cursor;
    return Status::ok();
}

Status build_quant_plan(const std::vector<SafetensorsFileEntry>& entries,
                        const PackQuantArgs& qa, QuantPlan& plan) {
    plan = QuantPlan{};
    plan.tndx.reserve(entries.size() + 16u);
    plan.jobs.reserve(entries.size());

    std::vector<size_t> regular_indices;
    regular_indices.reserve(entries.size());
    std::map<std::pair<std::string, std::string>, std::vector<std::pair<int64_t, size_t>>> expert_groups;
    size_t fc_index = SIZE_MAX;
    if (qa.draft_mode && !qa.fc_tensor.empty() && qa.fc_split > 0) {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].name == qa.fc_tensor) { fc_index = i; break; }
        }
        if (fc_index == SIZE_MAX) {
            return Status::error(StatusCode::NotFound, "draft fc tensor not found: " + qa.fc_tensor);
        }
    }

    for (size_t i = 0; i < entries.size(); ++i) {
        std::string prefix, suffix;
        int64_t id = 0;
        if (!qa.stack_experts || !parse_expert_name(entries[i].name, prefix, id, suffix)) {
            regular_indices.push_back(i);
        } else {
            expert_groups[{std::move(prefix), std::move(suffix)}].push_back({id, i});
        }
    }

    struct StackedGroup {
        std::string name;
        std::vector<size_t> members;
    };
    std::vector<StackedGroup> stacked_groups;
    stacked_groups.reserve(expert_groups.size());
    for (auto& kv : expert_groups) {
        auto& items = kv.second;
        std::sort(items.begin(), items.end(),
                  [](const std::pair<int64_t, size_t>& a, const std::pair<int64_t, size_t>& b) {
                      return a.first < b.first;
                  });
        bool valid = true;
        for (size_t j = 0; j < items.size(); ++j) {
            if (items[j].first != static_cast<int64_t>(j)) { valid = false; break; }
        }
        if (valid) {
            const SafetensorsFileEntry& first = entries[items[0].second];
            for (size_t j = 1; j < items.size(); ++j) {
                if (!same_dtype_shape(first, entries[items[j].second])) { valid = false; break; }
            }
        }
        if (!valid) {
            for (const auto& it : items) regular_indices.push_back(it.second);
            continue;
        }
        StackedGroup sg;
        sg.name = kv.first.first + "." + kv.first.second;
        sg.members.reserve(items.size());
        for (const auto& it : items) sg.members.push_back(it.second);
        stacked_groups.push_back(std::move(sg));
    }
    const uint32_t stack_total = static_cast<uint32_t>(stacked_groups.size());

    uint64_t cursor = 0;

    auto append_quant_unit = [&](const std::string& unit_name, int64_t n, int64_t k,
                                 const std::vector<SourceSlice>& sources, DType src_dtype,
                                 bool is_stacked, uint32_t stack_index,
                                 uint64_t src_row_stride, bool force_int8 = false) -> Status {
        if (n <= 0 || k <= 0) {
            return Status::error(StatusCode::InvalidArg, "quantization requires positive shape: " + unit_name);
        }
        if (src_dtype != DType::BF16 && src_dtype != DType::FP16 && src_dtype != DType::FP32) {
            return Status::error(StatusCode::Unsupported,
                                 "quantization requires BF16/FP16/FP32 source: " + unit_name);
        }
        const bool i8 = qa.int8_mode || force_int8;
        const uint32_t i8_rot_block = force_int8 ? qa.rot_block : 0u;
        const int64_t k_req = i8 ? 128 : (qa.rot_block == 128u ? 128 : 32);
        if ((k % k_req) != 0) {
            return Status::error(StatusCode::InvalidArg,
                                 unit_name + ": K=" + std::to_string(k) + " must be divisible by " +
                                     std::to_string(k_req));
        }
        const int64_t eff_g = i8
                                  ? k
                                  : (qa.group_size == 0u ? k : static_cast<int64_t>(qa.group_size));
        if (eff_g <= 0 || (k % eff_g) != 0) {
            return Status::error(StatusCode::InvalidArg,
                                 unit_name + ": K=" + std::to_string(k) + " not divisible by group size " +
                                     std::to_string(eff_g));
        }
        const uint64_t e_cnt = static_cast<uint64_t>(sources.size());
        uint64_t elems = 0, w_per = 0, groups_k = 0, s_per = 0, w_total = 0, s_total = 0;
        if (!safe_mul_u64(static_cast<uint64_t>(n), static_cast<uint64_t>(k), elems)) {
            return Status::error(StatusCode::InvalidArg, "tensor element count overflow: " + unit_name);
        }
        w_per = i8 ? elems : (elems / 2u);
        groups_k = static_cast<uint64_t>(k / eff_g);
        if (!safe_mul_u64(static_cast<uint64_t>(n), groups_k, s_per) ||
            !safe_mul_u64(s_per, 2u, s_per) ||
            !safe_mul_u64(w_per, e_cnt, w_total) ||
            !safe_mul_u64(s_per, e_cnt, s_total)) {
            return Status::error(StatusCode::InvalidArg, "quantized tensor size overflow: " + unit_name);
        }

        uint64_t w_off = 0, s_off = 0, w_end = 0;
        if (!align_up_u64(cursor, qa.align, w_off) ||
            !safe_add_u64(w_off, w_total, w_end) ||
            !align_up_u64(w_end, qa.align, s_off) ||
            !safe_add_u64(s_off, s_total, cursor)) {
            return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow: " + unit_name);
        }

        const uint32_t q_idx = static_cast<uint32_t>(plan.qmet_entries.size());
        LoomTensorEntry wte;
        wte.name = unit_name;
        wte.raw_dtype = static_cast<uint32_t>(i8 ? DType::INT8 : DType::INT4_SYM_G);
        wte.dtype = i8 ? DType::INT8 : DType::INT4_SYM_G;
        wte.layout_kind = static_cast<uint32_t>(
            i8 ? LayoutKind::DenseContiguous : LayoutKind::PackedI4NibbleK);
        wte.rank = is_stacked ? 3u : 2u;
        if (is_stacked) {
            wte.dims[0] = static_cast<int64_t>(e_cnt);
            wte.dims[1] = n;
            wte.dims[2] = k;
        } else {
            wte.dims[0] = n;
            wte.dims[1] = k;
        }
        wte.quant_meta_idx = q_idx;
        wte.shard_index = 0;
        wte.data_offset = w_off;
        wte.byte_size = w_total;
        const uint32_t w_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(wte));

        const std::string s_name = unit_name + ".scales";
        LoomTensorEntry ste;
        ste.name = s_name;
        ste.raw_dtype = static_cast<uint32_t>(DType::FP16);
        ste.dtype = DType::FP16;
        ste.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        if (i8) {
            ste.rank = is_stacked ? 2u : 1u;
            if (is_stacked) {
                ste.dims[0] = static_cast<int64_t>(e_cnt);
                ste.dims[1] = n;
            } else {
                ste.dims[0] = n;
            }
        } else {
            ste.rank = is_stacked ? 3u : 2u;
            if (is_stacked) {
                ste.dims[0] = static_cast<int64_t>(e_cnt);
                ste.dims[1] = n;
                ste.dims[2] = k / eff_g;
            } else {
                ste.dims[0] = n;
                ste.dims[1] = k / eff_g;
            }
        }
        ste.quant_meta_idx = 0xFFFFFFFFu;
        ste.shard_index = 0;
        ste.data_offset = s_off;
        ste.byte_size = s_total;
        const uint32_t s_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(ste));

        if (i8) {
            plan.qmet_entries.push_back(qmet_entry_json_i8(
                s_name, static_cast<uint32_t>(eff_g), i8_rot_block, qa.rot_seed));
        } else {
            const std::string codec = (eff_g == k)
                                          ? "int4_sym_pc_fp16"
                                          : ("int4_sym_g" + std::to_string(eff_g) + "_fp16");
            plan.qmet_entries.push_back(qmet_entry_json(codec, static_cast<uint32_t>(eff_g), qa.qmin,
                                                        qa.rot_block, qa.rot_seed, s_name));
        }

        PlanJob job;
        job.quantized = true;
        job.int8_job = i8;
        job.stacked = is_stacked;
        job.name = unit_name;
        job.sources = sources;
        job.src_dtype = src_dtype;
        job.shape = {n, k};
        job.tndx_index = w_idx;
        job.scale_tndx_index = s_idx;
        job.eff_g = static_cast<uint32_t>(eff_g);
        job.stack_index = stack_index;
        job.stack_total = stack_total;
        job.job_rot_block = i8 ? i8_rot_block : 0u;
        job.job_rot_seed = qa.rot_seed;
        job.src_row_stride = src_row_stride;
        plan.jobs.push_back(std::move(job));

        uint64_t all_elems = 0, all_bytes = 0;
        if (!safe_mul_u64(elems, e_cnt, all_elems) ||
            !safe_add_u64(w_total, s_total, all_bytes) ||
            plan.total_w_elems > UINT64_MAX - all_elems ||
            plan.total_w_bytes > UINT64_MAX - all_bytes) {
            return Status::error(StatusCode::InvalidArg, "quantized stats overflow: " + unit_name);
        }
        plan.q_count += e_cnt;
        plan.total_w_elems += all_elems;
        plan.total_w_bytes += all_bytes;
        return Status::ok();
    };

    auto append_fc_slices = [&](const SafetensorsFileEntry& fe) -> Status {
        const std::vector<int64_t> shape = tensor_shape(fe.desc);
        if (shape.size() != 2u) {
            return Status::error(StatusCode::InvalidArg, "draft fc tensor must be 2D: " + fe.name);
        }
        const uint64_t split = qa.fc_split;
        if (split == 0 || shape[0] <= 0 || shape[1] <= 0 ||
            (static_cast<uint64_t>(shape[1]) % split) != 0) {
            return Status::error(StatusCode::InvalidArg,
                                 "draft fc tensor input dim not divisible by target layer count: " + fe.name);
        }
        const size_t elem_size = dtype_size_bytes(fe.desc.dtype);
        if (elem_size == 0) {
            return Status::error(StatusCode::Unsupported, "unsupported draft fc dtype: " + fe.name);
        }
        const int64_t n = shape[0];
        const int64_t in_per = static_cast<int64_t>(static_cast<uint64_t>(shape[1]) / split);
        const uint64_t full_row_bytes = static_cast<uint64_t>(shape[1]) * elem_size;
        for (uint32_t t = 0; t < qa.fc_split; ++t) {
            const uint64_t col_off = static_cast<uint64_t>(t) * static_cast<uint64_t>(in_per) * elem_size;
            std::vector<SourceSlice> sources;
            sources.push_back(SourceSlice{fe.shard_path, fe.file_offset + col_off, fe.byte_size});
            const std::string name = fe.name + "." + std::to_string(t);
            if (Status st = append_quant_unit(name, n, in_per, sources, fe.desc.dtype, false, 0,
                                              full_row_bytes); !st) {
                return st;
            }
        }
        return Status::ok();
    };

    auto append_unit = [&](const std::vector<size_t>& members, bool is_stacked,
                           const std::string& unit_name, uint32_t stack_index) -> Status {
        if (members.empty()) return Status::error(StatusCode::Internal, "empty tensor unit");
        const SafetensorsFileEntry& first = entries[members[0]];
        const std::vector<int64_t> base_shape = tensor_shape(first.desc);
        const uint64_t e_cnt = static_cast<uint64_t>(members.size());

        const bool markov_w1_i8 = is_dflash_markov_w1(first.name, qa);
        if (markov_w1_i8 || should_quantize(first.name, base_shape, qa)) {
            if (base_shape.size() != 2u) {
                return Status::error(StatusCode::InvalidArg, "quantization requires 2D weights: " + unit_name);
            }
            std::vector<SourceSlice> sources;
            sources.reserve(members.size());
            for (size_t mi : members) {
                const SafetensorsFileEntry& fe = entries[mi];
                sources.push_back(SourceSlice{fe.shard_path, fe.file_offset, fe.byte_size});
            }
            return append_quant_unit(unit_name, base_shape[0], base_shape[1], sources, first.desc.dtype,
                                     is_stacked, stack_index, 0, markov_w1_i8);
        }

        uint64_t total = 0;
        for (size_t mi : members) {
            if (!safe_add_u64(total, entries[mi].byte_size, total)) {
                return Status::error(StatusCode::InvalidArg, "tensor byte size overflow: " + unit_name);
            }
        }
        uint64_t off = 0;
        if (!align_up_u64(cursor, qa.align, off) || !safe_add_u64(off, total, cursor)) {
            return Status::error(StatusCode::InvalidArg, "DATA layout offset overflow: " + unit_name);
        }
        LoomTensorEntry te;
        te.name = unit_name;
        te.raw_dtype = static_cast<uint32_t>(first.desc.dtype);
        te.dtype = first.desc.dtype;
        te.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
        const uint32_t base_rank = first.desc.rank;
        const uint32_t out_rank = is_stacked ? (base_rank + 1u) : base_rank;
        if (out_rank == 0u || out_rank > kMaxRank) {
            return Status::error(StatusCode::InvalidArg, "invalid tensor rank: " + unit_name);
        }
        te.rank = out_rank;
        uint32_t di = 0;
        if (is_stacked) te.dims[di++] = static_cast<int64_t>(e_cnt);
        for (uint32_t d = 0; d < base_rank; ++d) te.dims[di++] = first.desc.dims[d];
        te.quant_meta_idx = 0xFFFFFFFFu;
        te.shard_index = 0;
        te.data_offset = off;
        te.byte_size = total;
        const uint32_t t_idx = static_cast<uint32_t>(plan.tndx.size());
        plan.tndx.push_back(std::move(te));

        PlanJob job;
        job.quantized = false;
        job.stacked = is_stacked;
        job.name = unit_name;
        job.sources.reserve(members.size());
        for (size_t mi : members) {
            const SafetensorsFileEntry& fe = entries[mi];
            job.sources.push_back(SourceSlice{fe.shard_path, fe.file_offset, fe.byte_size});
        }
        job.src_dtype = first.desc.dtype;
        job.shape = base_shape;
        job.tndx_index = t_idx;
        job.stack_index = stack_index;
        job.stack_total = stack_total;
        plan.jobs.push_back(std::move(job));
        return Status::ok();
    };

    for (size_t idx : regular_indices) {
        if (idx == fc_index) {
            if (Status st = append_fc_slices(entries[idx]); !st) return st;
            continue;
        }
        if (Status st = append_unit(std::vector<size_t>{idx}, false, entries[idx].name, 0); !st) return st;
    }
    for (size_t gi = 0; gi < stacked_groups.size(); ++gi) {
        if (Status st = append_unit(stacked_groups[gi].members, true, stacked_groups[gi].name,
                                    static_cast<uint32_t>(gi)); !st) {
            return st;
        }
    }
    plan.data_bytes = cursor;
    return Status::ok();
}

struct PrefetchTask {
    std::string shard_path;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
};

// Page-aligned scratch buffer required by Windows unbuffered I/O.
struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBuffer() = default;
    ~AlignedBuffer() { release(); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    void ensure(size_t n) {
        if (n <= cap) return;
        release();
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(_aligned_malloc(std::max<size_t>(n, 1u), 4096u));
#else
        ptr = static_cast<uint8_t*>(std::malloc(std::max<size_t>(n, 1u)));
#endif
        if (!ptr) std::abort();
        cap = n;
    }

    void release() {
        if (!ptr) return;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }
};

#if defined(_WIN32)
// Unbuffered source reader: bypasses the Windows file cache (which otherwise
// thrashes against 10+ GB output writes) and issues sector-aligned reads.
struct WinDirectFile {
    HANDLE nb = INVALID_HANDLE_VALUE;
    HANDLE buffered = INVALID_HANDLE_VALUE;
    uint64_t size = 0;
    std::wstring wpath;

    WinDirectFile() = default;
    ~WinDirectFile() {
        if (nb != INVALID_HANDLE_VALUE) CloseHandle(nb);
        if (buffered != INVALID_HANDLE_VALUE) CloseHandle(buffered);
    }
    WinDirectFile(const WinDirectFile&) = delete;
    WinDirectFile& operator=(const WinDirectFile&) = delete;

    static std::wstring to_wide(const std::string& path) {
        const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (n <= 0) return std::wstring();
        std::wstring w(static_cast<size_t>(n - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), n);
        return w;
    }

    bool open(const std::string& path) {
        wpath = to_wide(path);
        if (wpath.empty()) return false;
        nb = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                         nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING,
                         nullptr);
        if (nb == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(nb, &sz)) return false;
        size = static_cast<uint64_t>(sz.QuadPart);
        return true;
    }

    static bool read_exact(HANDLE h, uint64_t off, uint64_t len, void* dst) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(off);
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        uint64_t rem = len;
        while (rem > 0) {
            const DWORD chunk = static_cast<DWORD>(
                std::min<uint64_t>(rem, static_cast<uint64_t>(0x40000000u)));
            DWORD got = 0;
            if (!ReadFile(h, p, chunk, &got, nullptr) || got == 0) return false;
            p += got;
            rem -= got;
        }
        return true;
    }

    bool read_range(uint64_t off, uint64_t len, AlignedBuffer& buf, size_t& pad_out,
                    std::string& err) {
        const uint64_t aligned_off = off & ~uint64_t(4095u);
        const uint64_t pad = off - aligned_off;
        const uint64_t aligned_len = (pad + len + 4095u) & ~uint64_t(4095u);
        if (aligned_off + aligned_len <= size) {
            buf.ensure(static_cast<size_t>(aligned_len));
            if (!read_exact(nb, aligned_off, aligned_len, buf.ptr)) {
                err = "unbuffered read failed";
                return false;
            }
            pad_out = static_cast<size_t>(pad);
            return true;
        }
        // Range crosses EOF alignment tail: buffered handle allows arbitrary exact reads.
        buf.ensure(static_cast<size_t>(std::max<uint64_t>(len, 1u)));
        if (buffered == INVALID_HANDLE_VALUE) {
            buffered = CreateFileW(wpath.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
            if (buffered == INVALID_HANDLE_VALUE) {
                err = "failed opening buffered shard fallback";
                return false;
            }
        }
        if (!read_exact(buffered, off, len, buf.ptr)) {
            err = "buffered tail read failed";
            return false;
        }
        pad_out = 0;
        return true;
    }
};
#endif

class SourceReader {
public:
    Status open(const std::string& path) {
#if defined(_WIN32)
        if (!file_.open(path)) return Status::error(StatusCode::NotFound, "failed opening shard: " + path);
#else
        f_.open(path, std::ios::binary);
        if (!f_) return Status::error(StatusCode::NotFound, "failed opening shard: " + path);
#endif
        return Status::ok();
    }

    bool read_at(uint64_t offset, uint64_t len, AlignedBuffer& buf, size_t& pad,
                 std::string& err) {
#if defined(_WIN32)
        return file_.read_range(offset, len, buf, pad, err);
#else
        buf.ensure(static_cast<size_t>(std::max<uint64_t>(len, 1u)));
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!f_ || !f_.read(reinterpret_cast<char*>(buf.ptr), static_cast<std::streamsize>(len))) {
            err = "short read";
            return false;
        }
        pad = 0;
        return true;
#endif
    }

private:
#if defined(_WIN32)
    WinDirectFile file_;
#else
    std::ifstream f_;
#endif
};

Status get_source_reader(std::map<std::string, SourceReader>& readers, const std::string& path,
                         SourceReader*& out) {
    auto res = readers.try_emplace(path);
    if (res.second) {
        if (Status st = res.first->second.open(path); !st) {
            readers.erase(res.first);
            return st;
        }
    }
    out = &res.first->second;
    return Status::ok();
}

bool is_streamable_quant_job(const PlanJob& job) {
    if (!job.quantized) return false;
    if (job.int8_job && job.int8_transpose) return false;
    if (job.lloyd3nz_job) return false;
    if (job.src_row_stride != 0) return false;
    if (job.shape.size() != 2u) return false;
    return dtype_size_bytes(job.src_dtype) != 0;
}

// Ordered bounded producer/consumer queue that streams source chunks into a ring
// of buffers ahead of quantization. Multiple reader threads keep the source NVMe
// queue busy while the main thread quantizes and writes completed chunks.
class ChunkPrefetcher {
public:
    ChunkPrefetcher(const std::vector<PrefetchTask>& tasks, size_t depth = 8u,
                    unsigned nreaders = 4u)
        : tasks_(tasks),
          depth_(std::max<size_t>(1u, depth)),
          slots_(depth_),
          states_(depth_, kFree) {
        if (tasks_.empty()) return;
        const unsigned nr = static_cast<unsigned>(std::min<size_t>(nreaders, tasks_.size()));
        threads_.reserve(nr);
        for (unsigned i = 0; i < nr; ++i) {
            threads_.emplace_back([this] { reader_loop(); });
        }
    }

    ~ChunkPrefetcher() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_read_.notify_all();
        cv_ready_.notify_all();
        for (std::thread& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    ChunkPrefetcher(const ChunkPrefetcher&) = delete;
    ChunkPrefetcher& operator=(const ChunkPrefetcher&) = delete;

    Status acquire(const uint8_t*& ptr, size_t& slot_out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_ready_.wait(lk, [&] {
            return failed_ || stop_ || next_consume_ >= tasks_.size() ||
                   states_[next_consume_ % depth_] == kReady;
        });
        if (failed_) return Status::error(err_code_, err_msg_);
        if (stop_ || next_consume_ >= tasks_.size()) {
            return Status::error(StatusCode::Internal, "prefetch task underflow");
        }
        slot_out = next_consume_ % depth_;
        states_[slot_out] = kConsuming;
        ptr = slots_[slot_out].data.ptr + slots_[slot_out].data_offset;
        ++next_consume_;
        return Status::ok();
    }

    void release(size_t slot) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            states_[slot] = kFree;
        }
        cv_read_.notify_all();
    }

private:
    static constexpr int kFree = 0;
    static constexpr int kReading = 1;
    static constexpr int kReady = 2;
    static constexpr int kConsuming = 3;

    struct Slot {
        AlignedBuffer data;
        size_t data_offset = 0;
    };

    void reader_loop() {
#if defined(_WIN32)
        std::map<std::string, WinDirectFile> readers;
#else
        std::map<std::string, std::ifstream> readers;
#endif
        for (;;) {
            size_t task_idx = 0;
            size_t slot = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_read_.wait(lk, [&] {
                    return stop_ || failed_ || next_read_ >= tasks_.size() ||
                           states_[next_read_ % depth_] == kFree;
                });
                if (stop_ || failed_ || next_read_ >= tasks_.size()) return;
                task_idx = next_read_++;
                slot = task_idx % depth_;
                states_[slot] = kReading;
            }

            const PrefetchTask& task = tasks_[task_idx];
            Slot& slot_ref = slots_[slot];
            bool ok = true;
            std::string err;
#if defined(_WIN32)
            auto it = readers.try_emplace(task.shard_path).first;
            if (it->second.nb == INVALID_HANDLE_VALUE && !it->second.open(task.shard_path)) {
                ok = false;
                err = "failed opening shard: " + task.shard_path;
            }
            if (ok && !it->second.read_range(task.file_offset, task.byte_size, slot_ref.data,
                                             slot_ref.data_offset, err)) {
                ok = false;
            }
#else
            AlignedBuffer& buf = slot_ref.data;
            buf.ensure(static_cast<size_t>(task.byte_size));
            auto it = readers.find(task.shard_path);
            if (it == readers.end()) {
                std::ifstream f(task.shard_path, std::ios::binary);
                if (!f) {
                    ok = false;
                    err = "failed opening shard: " + task.shard_path;
                } else {
                    it = readers.emplace(task.shard_path, std::move(f)).first;
                }
            }
            if (ok) {
                std::ifstream& in = it->second;
                in.clear();
                in.seekg(static_cast<std::streamoff>(task.file_offset), std::ios::beg);
                if (!in) {
                    ok = false;
                    err = "failed seeking shard: " + task.shard_path;
                } else if (!in.read(reinterpret_cast<char*>(buf.ptr),
                                     static_cast<std::streamsize>(task.byte_size))) {
                    ok = false;
                    err = "short read from shard: " + task.shard_path;
                }
            }
            slot_ref.data_offset = 0;
#endif
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ok) {
                    if (!failed_) states_[slot] = kReady;
                } else if (!failed_) {
                    failed_ = true;
                    err_code_ = StatusCode::VerifyFailed;
                    err_msg_ = std::move(err);
                }
            }
            cv_ready_.notify_all();
            cv_read_.notify_all();
        }
    }

    const std::vector<PrefetchTask>& tasks_;
    size_t depth_;
    std::vector<Slot> slots_;
    std::vector<int> states_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_read_;
    std::condition_variable cv_ready_;
    size_t next_read_ = 0;
    size_t next_consume_ = 0;
    bool stop_ = false;
    bool failed_ = false;
    StatusCode err_code_ = StatusCode::Ok;
    std::string err_msg_;
};

Status execute_quant_plan(std::ofstream& out, const QuantPlan& plan, const PackQuantArgs& qa,
                          bool do_crc, uint64_t& written_out, uint32_t& data_crc_out) {
    std::map<std::string, SourceReader> readers;
    const size_t bounce_cap = static_cast<size_t>(std::min<uint64_t>(kStreamBufBytes, 16ull * 1024ull * 1024ull));
    AlignedBuffer bounce;
    AlignedBuffer raw_direct;
    AlignedBuffer stride_row_buf;
    std::vector<uint8_t> raw_chunk;
    std::vector<uint32_t> packed_words;
    std::vector<int8_t> q8;
    std::vector<uint16_t> scales_f16;
    std::vector<float> fp8_decoded;
    std::vector<uint16_t> dense_bf16;
    std::vector<uint8_t> fp8_scales;
    uint64_t written = 0;
    uint32_t crc = 0;

    auto load_fp8_scales = [&](const PlanJob& job, size_t member_idx, std::vector<uint8_t>& out) -> Status {
        out.clear();
        if (!job.src_fp8) return Status::ok();
        if (member_idx >= job.fp8_scales.size()) {
            return Status::error(StatusCode::Internal, "FP8 scale member index out of range: " + job.name);
        }
        const SourceSlice& sc_slice = job.fp8_scales[member_idx];
        const uint64_t sbytes = sc_slice.byte_size;
        if (sbytes == 0 || sbytes > 64ull * 1024ull * 1024ull) {
            return Status::error(StatusCode::VerifyFailed, "invalid FP8 scale byte size: " + job.name);
        }
        SourceReader* sin = nullptr;
        if (Status st = get_source_reader(readers, sc_slice.shard_path, sin); !st) return st;
        AlignedBuffer sbuf;
        size_t spad = 0;
        std::string err;
        if (!sin->read_at(sc_slice.file_offset, sbytes, sbuf, spad, err)) {
            return Status::error(StatusCode::VerifyFailed,
                                 "failed reading FP8 scales: " + job.name +
                                     (err.empty() ? "" : " (" + err + ")"));
        }
        out.resize(static_cast<size_t>(sbytes));
        std::memcpy(out.data(), sbuf.ptr + spad, out.size());
        return Status::ok();
    };

    std::vector<PrefetchTask> prefetch_tasks;
    std::vector<size_t> job_task_begin(plan.jobs.size(), SIZE_MAX);
    std::vector<size_t> job_task_count(plan.jobs.size(), 0u);
    for (size_t ji = 0; ji < plan.jobs.size(); ++ji) {
        const PlanJob& job = plan.jobs[ji];
        if (!is_streamable_quant_job(job)) continue;
        const int64_t n = job.shape[0];
        const int64_t k = job.shape[1];
        if (n <= 0 || k <= 0) continue;
        const size_t elem_size = dtype_size_bytes(job.src_dtype);
        const uint64_t rows_per_chunk =
            std::max<uint64_t>(1u, kQuantChunkElements / static_cast<uint64_t>(k));
        const uint64_t row_bytes = static_cast<uint64_t>(k) * elem_size;
        job_task_begin[ji] = prefetch_tasks.size();
        for (const SourceSlice& src : job.sources) {
            int64_t r = 0;
            while (r < n) {
                const uint64_t rows =
                    std::min<uint64_t>(rows_per_chunk, static_cast<uint64_t>(n - r));
                PrefetchTask task;
                task.shard_path = src.shard_path;
                task.file_offset = src.file_offset + static_cast<uint64_t>(r) * row_bytes;
                task.byte_size = rows * row_bytes;
                prefetch_tasks.push_back(std::move(task));
                r += static_cast<int64_t>(rows);
            }
        }
        job_task_count[ji] = prefetch_tasks.size() - job_task_begin[ji];
    }
    ChunkPrefetcher prefetcher(prefetch_tasks);

    auto pad_to = [&](uint64_t target) -> Status {
        if (target < written) return Status::error(StatusCode::Internal, "DATA offset moved backwards");
        if (target > written) {
            if (!write_zeros(out, target - written, crc, do_crc)) {
                return Status::error(StatusCode::BackendError, "failed writing DATA padding");
            }
            written = target;
        }
        return Status::ok();
    };

    const Int4QuantOptions qopt{qa.group_size, qa.rot_block, qa.rot_seed, qa.qmin, 7, qa.mse_clip};
    for (size_t job_index = 0; job_index < plan.jobs.size(); ++job_index) {
        const PlanJob& job = plan.jobs[job_index];
        if (job.tndx_index >= plan.tndx.size()) {
            return Status::error(StatusCode::Internal, "plan tensor index out of bounds");
        }
        const LoomTensorEntry& te = plan.tndx[job.tndx_index];
        if (Status st = pad_to(te.data_offset); !st) return st;

        if (!job.quantized) {
            if (job.dense_out_dtype != DType::Invalid) {
                const size_t src_elem = dtype_size_bytes(job.src_dtype);
                const size_t out_elem = dtype_size_bytes(job.dense_out_dtype);
                if (src_elem == 0u || out_elem != 2u || job.dense_out_dtype != DType::BF16) {
                    return Status::error(StatusCode::Unsupported, "unsupported dense conversion: " + job.name);
                }
                if (job.stacked && job.shape.size() != 1u && !job.shape.empty()) {
                    // Stacked conversion is handled source-by-source below when shapes match.
                }
                uint64_t elems_per_member = 1;
                for (int64_t d : job.shape) {
                    if (d < 0 || !safe_mul_u64(elems_per_member, static_cast<uint64_t>(d), elems_per_member)) {
                        return Status::error(StatusCode::InvalidArg, "dense element count overflow: " + job.name);
                    }
                }
                const bool fp8_dense = job.src_fp8;
                int64_t fp8_n = 0, fp8_k = 0;
                if (fp8_dense) {
                    if (job.shape.size() != 2u) {
                        return Status::error(StatusCode::Unsupported, "FP8 dense tensor must have 2D members: " + job.name);
                    }
                    fp8_n = job.shape[0];
                    fp8_k = job.shape[1];
                }
                AlignedBuffer in_buf;
                for (size_t si = 0; si < job.sources.size(); ++si) {
                    const SourceSlice& src = job.sources[si];
                    if (fp8_dense) {
                        if (Status st = load_fp8_scales(job, si, fp8_scales); !st) return st;
                    }
                    SourceReader* in = nullptr;
                    if (Status st = get_source_reader(readers, src.shard_path, in); !st) return st;
                    if (fp8_dense) {
                        const int64_t rows_per_chunk = std::max<int64_t>(
                            1, static_cast<int64_t>(kQuantChunkElements / static_cast<uint64_t>(fp8_k)));
                        for (int64_t r0 = 0; r0 < fp8_n; r0 += rows_per_chunk) {
                            const int64_t rows = std::min<int64_t>(rows_per_chunk, fp8_n - r0);
                            const uint64_t bytes = static_cast<uint64_t>(rows) *
                                                   static_cast<uint64_t>(fp8_k);
                            size_t pad = 0;
                            std::string err;
                            if (!in->read_at(src.file_offset + static_cast<uint64_t>(r0) *
                                                                   static_cast<uint64_t>(fp8_k),
                                             bytes, in_buf, pad, err)) {
                                return Status::error(StatusCode::VerifyFailed,
                                                     "short read while dequantizing FP8 dense: " + job.name);
                            }
                            fp8_decoded.resize(static_cast<size_t>(rows) * static_cast<size_t>(fp8_k));
                            if (Status st = decode_fp8_chunk(
                                    in_buf.ptr + pad, rows, fp8_k, r0, fp8_scales.data(),
                                    job.fp8_scale_dtype, job.fp8_scale_rows, job.fp8_scale_cols,
                                    job.fp8_block_n, job.fp8_block_k, fp8_decoded.data());
                                !st) return st;
                            dense_bf16.resize(fp8_decoded.size());
                            for (size_t i = 0; i < fp8_decoded.size(); ++i) {
                                dense_bf16[i] = f32_to_bf16_bits_rn(fp8_decoded[i]);
                            }
                            const size_t wbytes = dense_bf16.size() * sizeof(uint16_t);
                            if (!out.write(reinterpret_cast<const char*>(dense_bf16.data()),
                                           static_cast<std::streamsize>(wbytes))) {
                                return Status::error(StatusCode::BackendError,
                                                     "failed writing dense BF16 tensor: " + job.name);
                            }
                            if (do_crc) crc = loom_crc32c_update(crc, dense_bf16.data(), wbytes);
                            written += wbytes;
                        }
                    } else {
                        const uint64_t src_bytes = static_cast<uint64_t>(elems_per_member) * src_elem;
                        uint64_t rem = src_bytes;
                        uint64_t consumed = 0;
                        const uint64_t chunk_elems = std::max<uint64_t>(1u, kQuantChunkElements);
                        dense_bf16.resize(static_cast<size_t>(std::min<uint64_t>(chunk_elems, elems_per_member)));
                        while (rem > 0) {
                            const uint64_t ce = std::min<uint64_t>(chunk_elems, rem / src_elem);
                            const size_t n = static_cast<size_t>(ce * src_elem);
                            size_t pad = 0;
                            std::string err;
                            if (!in->read_at(src.file_offset + consumed, n, in_buf, pad, err)) {
                                return Status::error(StatusCode::VerifyFailed,
                                                     "short read while converting dense: " + job.name);
                            }
                            const uint8_t* p = in_buf.ptr + pad;
                            for (uint64_t i = 0; i < ce; ++i) {
                                float f = 0.0f;
                                if (job.src_dtype == DType::FP16) {
                                    f = f16_bits_to_float(static_cast<uint16_t>(p[i * 2] | (p[i * 2 + 1] << 8)));
                                } else {
                                    uint32_t bits = static_cast<uint32_t>(p[i * 4]) |
                                                    (static_cast<uint32_t>(p[i * 4 + 1]) << 8) |
                                                    (static_cast<uint32_t>(p[i * 4 + 2]) << 16) |
                                                    (static_cast<uint32_t>(p[i * 4 + 3]) << 24);
                                    std::memcpy(&f, &bits, 4);
                                }
                                dense_bf16[static_cast<size_t>(i)] = f32_to_bf16_bits_rn(f);
                            }
                            const size_t wbytes = static_cast<size_t>(ce) * sizeof(uint16_t);
                            if (!out.write(reinterpret_cast<const char*>(dense_bf16.data()),
                                           static_cast<std::streamsize>(wbytes))) {
                                return Status::error(StatusCode::BackendError,
                                                     "failed writing converted dense tensor: " + job.name);
                            }
                            if (do_crc) crc = loom_crc32c_update(crc, dense_bf16.data(), wbytes);
                            written += wbytes;
                            consumed += n;
                            rem -= n;
                        }
                    }
                }
                if (written != te.data_offset + te.byte_size) {
                    return Status::error(StatusCode::Internal, "dense converted tensor byte size mismatch: " + job.name);
                }
                continue;
            }
            for (const SourceSlice& src : job.sources) {
                SourceReader* in = nullptr;
                if (Status st = get_source_reader(readers, src.shard_path, in); !st) return st;
                uint64_t rem = src.byte_size;
                uint64_t consumed = 0;
                while (rem > 0) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, bounce_cap));
                    size_t pad = 0;
                    std::string err;
                    if (!in->read_at(src.file_offset + consumed, n, bounce, pad, err)) {
                        return Status::error(StatusCode::VerifyFailed,
                                             "short read on tensor: " + job.name +
                                                 (err.empty() ? "" : " (" + err + ")"));
                    }
                    const uint8_t* data = bounce.ptr + pad;
                    if (!out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n))) {
                        return Status::error(StatusCode::BackendError, "failed writing tensor data: " + job.name);
                    }
                    if (do_crc) crc = loom_crc32c_update(crc, data, n);
                    written += n;
                    consumed += n;
                    rem -= n;
                }
            }
            if (written != te.data_offset + te.byte_size) {
                return Status::error(StatusCode::Internal, "dense tensor byte size mismatch: " + job.name);
            }
            continue;
        }

        if (job.scale_tndx_index >= plan.tndx.size()) {
            return Status::error(StatusCode::Internal, "plan scale index out of bounds");
        }
        const LoomTensorEntry& ste = plan.tndx[job.scale_tndx_index];
        const int64_t n = job.shape[0];
        const int64_t k = job.shape[1];
        const size_t elem_size = dtype_size_bytes(job.src_dtype);
        if (elem_size == 0) {
            return Status::error(StatusCode::Unsupported, "unsupported quantize source dtype: " + job.name);
        }
        if (job.lloyd3nz_job) {
            if (job.codebook_tndx_index >= plan.tndx.size()) {
                return Status::error(StatusCode::Internal, "lloyd3nz codebook index out of bounds: " + job.name);
            }
            const LoomTensorEntry& cbte = plan.tndx[job.codebook_tndx_index];
            std::vector<uint8_t> smooth_raw;
            std::vector<uint16_t> smooth_f16;
            const bool has_inline_smooth = !job.smooth_inline.empty();
            const bool has_smooth = has_inline_smooth || !job.smooth_file.empty();
            if (has_inline_smooth) {
                const size_t shared_elems = static_cast<size_t>(k);
                const size_t per_exp_elems = shared_elems * job.sources.size();
                if (job.smooth_inline.size() != shared_elems && job.smooth_inline.size() != per_exp_elems) {
                    return Status::error(StatusCode::VerifyFailed, "lloyd3nz inline smooth size mismatch: " + job.name);
                }
                smooth_f16 = job.smooth_inline;
                smooth_raw.resize(smooth_f16.size() * 2u);
                std::memcpy(smooth_raw.data(), smooth_f16.data(), smooth_raw.size());
            } else if (has_smooth) {
                if (!read_file_bytes(job.smooth_file, smooth_raw, 64ull * 1024ull * 1024ull)) {
                    return Status::error(StatusCode::NotFound, "failed reading lloyd3nz smooth_file: " + job.smooth_file);
                }
                const size_t shared_bytes = static_cast<size_t>(k) * 2u;
                const size_t per_exp_bytes = shared_bytes * job.sources.size();
                if (job.smooth_tndx_index != 0xFFFFFFFFu) {
                    const LoomTensorEntry& smte = plan.tndx[job.smooth_tndx_index];
                    if (smooth_raw.size() != static_cast<size_t>(smte.byte_size)) {
                        return Status::error(StatusCode::VerifyFailed, "lloyd3nz smooth_file size mismatch: " + job.name);
                    }
                } else if (smooth_raw.size() != shared_bytes && smooth_raw.size() != per_exp_bytes) {
                    return Status::error(StatusCode::VerifyFailed, "lloyd3nz smooth_file size mismatch: " + job.name);
                }
                smooth_f16.resize(smooth_raw.size() / 2u);
                std::memcpy(smooth_f16.data(), smooth_raw.data(), smooth_raw.size());
            }
            const bool sm_per_expert = has_smooth && (smooth_f16.size() == job.sources.size() * static_cast<size_t>(k));
            std::vector<uint8_t> all_scales;
            all_scales.reserve(static_cast<size_t>(ste.byte_size));
            std::vector<float> all_codebooks;
            all_codebooks.reserve(job.sources.size() * 4u);
            std::vector<uint8_t> mat_scales;
            std::array<float, 4> cb{};
            const uint64_t mat_bytes = static_cast<uint64_t>(n) * static_cast<uint64_t>(k) * elem_size;
            for (size_t si = 0; si < job.sources.size(); ++si) {
                const SourceSlice& src = job.sources[si];
                SourceReader* in = nullptr;
                if (Status st = get_source_reader(readers, src.shard_path, in); !st) return st;
                size_t pad = 0;
                std::string err;
                if (!in->read_at(src.file_offset, mat_bytes, raw_direct, pad, err)) {
                    return Status::error(StatusCode::VerifyFailed, "short read while quantizing lloyd3nz: " + job.name);
                }
                const uint8_t* quant_ptr = raw_direct.ptr + pad;
                DType quant_dtype = job.src_dtype;
                if (job.src_fp8) {
                    if (Status st = load_fp8_scales(job, si, fp8_scales); !st) return st;
                    fp8_decoded.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
                    if (Status st = decode_fp8_chunk(quant_ptr, n, k, 0, fp8_scales.data(),
                                                     job.fp8_scale_dtype, job.fp8_scale_rows,
                                                     job.fp8_scale_cols, job.fp8_block_n,
                                                     job.fp8_block_k, fp8_decoded.data()); !st) {
                        return Status::error(st.code, job.name + ": " + st.message);
                    }
                    quant_ptr = reinterpret_cast<const uint8_t*>(fp8_decoded.data());
                    quant_dtype = DType::FP32;
                }
                const uint16_t* sm_ptr = has_smooth
                                             ? (smooth_f16.data() + (sm_per_expert ? (si * static_cast<size_t>(k)) : 0u))
                                             : nullptr;
                Lloyd3nzQuantOptions lopt;
                lopt.group_size = job.eff_g;
                lopt.rot_block = job.job_rot_block;
                lopt.rot_seed = job.job_rot_seed;
                if (Status st = lloyd3nz_quantize_chunk(quant_ptr, quant_dtype, n, k, lopt, sm_ptr,
                                                        packed_words, mat_scales, cb); !st) {
                    return Status::error(st.code, job.name + ": " + st.message);
                }
                const size_t wbytes = packed_words.size() * sizeof(uint32_t);
                if (wbytes > 0) {
                    if (!out.write(reinterpret_cast<const char*>(packed_words.data()),
                                   static_cast<std::streamsize>(wbytes))) {
                        return Status::error(StatusCode::BackendError, "failed writing lloyd3nz weights: " + job.name);
                    }
                    if (do_crc) crc = loom_crc32c_update(crc, packed_words.data(), wbytes);
                    written += wbytes;
                }
                all_scales.insert(all_scales.end(), mat_scales.begin(), mat_scales.end());
                all_codebooks.insert(all_codebooks.end(), cb.begin(), cb.end());
            }
            if (written != te.data_offset + te.byte_size) {
                return Status::error(StatusCode::Internal, "lloyd3nz weight byte size mismatch: " + job.name);
            }
            if (Status st = pad_to(ste.data_offset); !st) return st;
            if (all_scales.size() != static_cast<size_t>(ste.byte_size)) {
                return Status::error(StatusCode::Internal, "lloyd3nz scale byte size mismatch: " + job.name);
            }
            if (!out.write(reinterpret_cast<const char*>(all_scales.data()),
                           static_cast<std::streamsize>(all_scales.size()))) {
                return Status::error(StatusCode::BackendError, "failed writing lloyd3nz scales: " + job.name);
            }
            if (do_crc) crc = loom_crc32c_update(crc, all_scales.data(), all_scales.size());
            written += all_scales.size();
            if (Status st = pad_to(cbte.data_offset); !st) return st;
            const size_t cb_bytes = all_codebooks.size() * sizeof(float);
            if (cb_bytes != static_cast<size_t>(cbte.byte_size)) {
                return Status::error(StatusCode::Internal, "lloyd3nz codebook byte size mismatch: " + job.name);
            }
            if (!out.write(reinterpret_cast<const char*>(all_codebooks.data()),
                           static_cast<std::streamsize>(cb_bytes))) {
                return Status::error(StatusCode::BackendError, "failed writing lloyd3nz codebook: " + job.name);
            }
            if (do_crc) crc = loom_crc32c_update(crc, all_codebooks.data(), cb_bytes);
            written += cb_bytes;
            if (has_smooth && job.smooth_tndx_index != 0xFFFFFFFFu) {
                const LoomTensorEntry& smte = plan.tndx[job.smooth_tndx_index];
                if (Status st = pad_to(smte.data_offset); !st) return st;
                if (!out.write(reinterpret_cast<const char*>(smooth_raw.data()),
                               static_cast<std::streamsize>(smooth_raw.size()))) {
                    return Status::error(StatusCode::BackendError, "failed writing lloyd3nz smooth: " + job.name);
                }
                if (do_crc) crc = loom_crc32c_update(crc, smooth_raw.data(), smooth_raw.size());
                written += smooth_raw.size();
            }
            continue;
        }
        if (job.int8_job && job.int8_transpose) {
            // Source is [R, V] BF16/F16/FP32; output is transposed [V, R] INT8 + [V] scales.
            if (job.sources.size() != 1u) {
                return Status::error(StatusCode::Internal, "transpose INT8 job expects one source: " + job.name);
            }
            const int64_t R = n, V = k;
            const uint64_t vchunk = std::max<uint64_t>(1u, kQuantChunkElements / static_cast<uint64_t>(std::max<int64_t>(R, 1)));
            SourceReader* in = nullptr;
            if (Status st = get_source_reader(readers, job.sources[0].shard_path, in); !st) return st;
            std::vector<float> mat;
            std::vector<uint16_t> all_scales;
            all_scales.reserve(static_cast<size_t>(V));
            const size_t src_bytes = static_cast<size_t>(elem_size);
            auto load_elem = [&](const uint8_t* p) -> float {
                if (job.src_dtype == DType::BF16) {
                    const uint32_t bits = static_cast<uint32_t>(p[0] | (static_cast<uint32_t>(p[1]) << 8)) << 16;
                    float f = 0.0f;
                    std::memcpy(&f, &bits, sizeof(f));
                    return f;
                }
                if (job.src_dtype == DType::FP16) {
                    const uint16_t bits = static_cast<uint16_t>(p[0] | (static_cast<uint32_t>(p[1]) << 8));
                    return f16_bits_to_float(bits);
                }
                const uint32_t bits = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                                      (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };
            AlignedBuffer row_buf;
            for (int64_t v0 = 0; v0 < V; v0 += static_cast<int64_t>(vchunk)) {
                const int64_t width = std::min<int64_t>(static_cast<int64_t>(vchunk), V - v0);
                mat.assign(static_cast<size_t>(width * R), 0.0f);
                const uint64_t row_len = static_cast<uint64_t>(width) * src_bytes;
                for (int64_t r = 0; r < R; ++r) {
                    size_t row_pad = 0;
                    std::string err;
                    if (!in->read_at(job.sources[0].file_offset +
                                         static_cast<uint64_t>(r * V + v0) * static_cast<uint64_t>(src_bytes),
                                     row_len, row_buf, row_pad, err)) {
                        return Status::error(StatusCode::VerifyFailed, "short read while transposing: " + job.name);
                    }
                    const uint8_t* row_ptr = row_buf.ptr + row_pad;
                    for (int64_t c = 0; c < width; ++c) {
                        mat[static_cast<size_t>(c * R + r)] = load_elem(row_ptr + static_cast<size_t>(c) * src_bytes);
                    }
                }
                if (Status st = int8_quantize_chunk(mat.data(), DType::FP32, width, R, q8, scales_f16,
                                                    0u, job.job_rot_seed);
                    !st) {
                    return Status::error(st.code, job.name + ": " + st.message);
                }
                const size_t wbytes = q8.size();
                if (wbytes > 0) {
                    if (!out.write(reinterpret_cast<const char*>(q8.data()),
                                   static_cast<std::streamsize>(wbytes))) {
                        return Status::error(StatusCode::BackendError, "failed writing quantized weights: " + job.name);
                    }
                    if (do_crc) crc = loom_crc32c_update(crc, q8.data(), wbytes);
                    written += wbytes;
                }
                all_scales.insert(all_scales.end(), scales_f16.begin(), scales_f16.end());
            }
            if (written != te.data_offset + te.byte_size) {
                return Status::error(StatusCode::Internal, "quantized weight byte size mismatch: " + job.name);
            }
            if (Status st = pad_to(ste.data_offset); !st) return st;
            const size_t sbytes = all_scales.size() * sizeof(uint16_t);
            if (sbytes != static_cast<size_t>(ste.byte_size)) {
                return Status::error(StatusCode::Internal, "quantized scale byte size mismatch: " + job.name);
            }
            if (sbytes > 0) {
                if (!out.write(reinterpret_cast<const char*>(all_scales.data()),
                               static_cast<std::streamsize>(sbytes))) {
                    return Status::error(StatusCode::BackendError, "failed writing quantized scales: " + job.name);
                }
                if (do_crc) crc = loom_crc32c_update(crc, all_scales.data(), sbytes);
                written += sbytes;
            }
            continue;
        }
        const uint64_t rows_per_chunk = std::max<uint64_t>(1, kQuantChunkElements / static_cast<uint64_t>(k));
        const size_t row_out_bytes = static_cast<size_t>(k) * elem_size;
        const uint64_t src_stride = job.src_row_stride != 0 ? job.src_row_stride : row_out_bytes;
        std::vector<uint16_t> pending_scales;
        pending_scales.reserve(static_cast<size_t>(ste.byte_size / 2u));
        const bool streamed = job_task_begin[job_index] != SIZE_MAX;
        size_t next_stream_task = streamed ? job_task_begin[job_index] : 0u;
        if (job.src_fp8) {
            if (job.fp8_scales.size() != job.sources.size() || src_stride != row_out_bytes) {
                return Status::error(StatusCode::Unsupported, "FP8 quantized job requires contiguous per-member sources: " + job.name);
            }
        }

        for (size_t si = 0; si < job.sources.size(); ++si) {
            const SourceSlice& src = job.sources[si];
            if (job.src_fp8) {
                if (Status st = load_fp8_scales(job, si, fp8_scales); !st) return st;
            }
            SourceReader* in = nullptr;
            if (!streamed) {
                if (Status st = get_source_reader(readers, src.shard_path, in); !st) return st;
            }
            int64_t r = 0;
            while (r < n) {
                const int64_t rows = static_cast<int64_t>(std::min<uint64_t>(
                    rows_per_chunk, static_cast<uint64_t>(n - r)));
                const uint8_t* raw_ptr = nullptr;
                size_t slot_idx = 0;
                bool acquired = false;
                if (streamed) {
                    if (Status st = prefetcher.acquire(raw_ptr, slot_idx); !st) return st;
                    acquired = true;
                    ++next_stream_task;
                } else {
                    uint64_t chunk_bytes = 0;
                    if (!safe_mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(k), chunk_bytes) ||
                        !safe_mul_u64(chunk_bytes, elem_size, chunk_bytes)) {
                        return Status::error(StatusCode::InvalidArg, "quantize chunk size overflow: " + job.name);
                    }
                    if (src_stride == row_out_bytes) {
                        size_t pad = 0;
                        std::string err;
                        if (!in->read_at(src.file_offset + static_cast<uint64_t>(r) * row_out_bytes,
                                         chunk_bytes, raw_direct, pad, err)) {
                            return Status::error(StatusCode::VerifyFailed,
                                                 "short read while quantizing: " + job.name);
                        }
                        raw_ptr = raw_direct.ptr + pad;
                    } else {
                        raw_chunk.resize(static_cast<size_t>(chunk_bytes));
                        for (int64_t rr = 0; rr < rows; ++rr) {
                            size_t pad = 0;
                            std::string err;
                            if (!in->read_at(src.file_offset + static_cast<uint64_t>(r + rr) * src_stride,
                                             row_out_bytes, stride_row_buf, pad, err)) {
                                return Status::error(StatusCode::VerifyFailed,
                                                     "short read while quantizing: " + job.name);
                            }
                            std::memcpy(raw_chunk.data() + static_cast<size_t>(rr) * row_out_bytes,
                                        stride_row_buf.ptr + pad, row_out_bytes);
                        }
                        raw_ptr = raw_chunk.data();
                    }
                }
                const uint8_t* quant_ptr = raw_ptr;
                DType quant_dtype = job.src_dtype;
                if (job.src_fp8) {
                    const size_t dec_elems = static_cast<size_t>(rows) * static_cast<size_t>(k);
                    if (fp8_decoded.size() < dec_elems) fp8_decoded.resize(dec_elems);
                    Status dst = decode_fp8_chunk(raw_ptr, rows, k, r, fp8_scales.data(),
                                                  job.fp8_scale_dtype, job.fp8_scale_rows,
                                                  job.fp8_scale_cols, job.fp8_block_n,
                                                  job.fp8_block_k, fp8_decoded.data());
                    if (acquired) {
                        prefetcher.release(slot_idx);
                        acquired = false;
                    }
                    if (!dst) return Status::error(dst.code, job.name + ": " + dst.message);
                    quant_ptr = reinterpret_cast<const uint8_t*>(fp8_decoded.data());
                    quant_dtype = DType::FP32;
                }
                if (job.int8_job) {
                    if (Status st = int8_quantize_chunk(quant_ptr, quant_dtype, rows, k,
                                                        q8, scales_f16,
                                                        job.job_rot_block, job.job_rot_seed);
                        !st) {
                        if (acquired) prefetcher.release(slot_idx);
                        return Status::error(st.code, job.name + ": " + st.message);
                    }
                    if (acquired) prefetcher.release(slot_idx);
                    const size_t wbytes = q8.size() * sizeof(int8_t);
                    if (wbytes > 0) {
                        if (!out.write(reinterpret_cast<const char*>(q8.data()),
                                       static_cast<std::streamsize>(wbytes))) {
                            return Status::error(StatusCode::BackendError,
                                                 "failed writing quantized weights: " + job.name);
                        }
                        if (do_crc) crc = loom_crc32c_update(crc, q8.data(), wbytes);
                        written += wbytes;
                    }
                    pending_scales.insert(pending_scales.end(), scales_f16.begin(), scales_f16.end());
                    r += rows;
                    continue;
                }
                const Int4QuantOptions job_qopt =
                    job.has_job_qopt
                        ? Int4QuantOptions{job.eff_g, job.job_rot_block, job.job_rot_seed,
                                           job.job_qmin, 7, job.job_mse_clip}
                        : qopt;
                if (Status st = int4_quantize_chunk(quant_ptr, quant_dtype, rows, k, job_qopt,
                                                    packed_words, scales_f16);
                    !st) {
                    if (acquired) prefetcher.release(slot_idx);
                    return Status::error(st.code, job.name + ": " + st.message);
                }
                if (acquired) prefetcher.release(slot_idx);
                const size_t wbytes = packed_words.size() * sizeof(uint32_t);
                if (wbytes > 0) {
                    if (!out.write(reinterpret_cast<const char*>(packed_words.data()),
                                   static_cast<std::streamsize>(wbytes))) {
                        return Status::error(StatusCode::BackendError, "failed writing quantized weights: " + job.name);
                    }
                    if (do_crc) crc = loom_crc32c_update(crc, packed_words.data(), wbytes);
                    written += wbytes;
                }
                pending_scales.insert(pending_scales.end(), scales_f16.begin(), scales_f16.end());
                r += rows;
            }
        }
        if (streamed &&
            next_stream_task != job_task_begin[job_index] + job_task_count[job_index]) {
            return Status::error(StatusCode::Internal, "prefetch task count mismatch: " + job.name);
        }
        if (written != te.data_offset + te.byte_size) {
            return Status::error(StatusCode::Internal, "quantized weight byte size mismatch: " + job.name);
        }
        if (Status st = pad_to(ste.data_offset); !st) return st;
        const size_t sbytes = pending_scales.size() * sizeof(uint16_t);
        if (sbytes != static_cast<size_t>(ste.byte_size)) {
            return Status::error(StatusCode::Internal, "quantized scale byte size mismatch: " + job.name);
        }
        if (sbytes > 0) {
            if (!out.write(reinterpret_cast<const char*>(pending_scales.data()),
                           static_cast<std::streamsize>(sbytes))) {
                return Status::error(StatusCode::BackendError, "failed writing quantized scales: " + job.name);
            }
            if (do_crc) crc = loom_crc32c_update(crc, pending_scales.data(), sbytes);
            written += sbytes;
        }
        if (job.stacked && ((job.stack_index + 1u) % 9u == 0u || (job.stack_index + 1u) == job.stack_total)) {
            std::printf("[loom_pack] stacked experts %u/%u (%s [%u,%lld,%lld]) done\n",
                        job.stack_index + 1u, job.stack_total, job.name.c_str(),
                        static_cast<unsigned>(job.sources.size()),
                        static_cast<long long>(n), static_cast<long long>(k));
            std::fflush(stdout);
        }
    }

    if (written != plan.data_bytes) {
        return Status::error(StatusCode::Internal, "DATA section size mismatch after packing");
    }
    written_out = written;
    data_crc_out = crc;
    return Status::ok();
}

std::string build_llama_graph_json(const ModelConfig& cfg) {
    // Declarative opset-versioned core@v2 logical graph templates (spec section 7).
    auto emit_one = [&](const char* name, const char* m_expr, bool emit_lm_head) -> std::string {
        std::ostringstream os;
        const std::string dt(dtype_name(cfg.dtype));
        const uint32_t H = cfg.hidden_size;
        const uint32_t HQ = cfg.num_attention_heads;
        const uint32_t HKV = cfg.num_key_value_heads;
        const uint32_t D = cfg.head_dim;
        const uint32_t half_d = D / 2u;

        os << "    {\n"
           << "      \"name\": \"" << name << "\",\n"
           << "      \"domain\": \"core\",\n"
           << "      \"opset_version\": 2,\n"
           << "      \"symbolic_dims\": { \"M\": " << m_expr << ", \"KV_CAP\": \"runtime\" },\n"
           << "      \"inputs\": [\n"
           << "        { \"id\": 0, \"name\": \"token_ids\", \"dtype\": \"int32\", \"shape\": [\"M\"] },\n"
           << "        { \"id\": 1, \"name\": \"pos_ids\", \"dtype\": \"int32\", \"shape\": [\"M\"] },\n"
           << "        { \"id\": 2, \"name\": \"seq_len\", \"dtype\": \"int32\", \"shape\": [1] },\n"
           << "        { \"id\": 3, \"name\": \"cos\", \"dtype\": \"" << dt << "\", \"shape\": [\"KV_CAP\", " << half_d << "] },\n"
           << "        { \"id\": 4, \"name\": \"sin\", \"dtype\": \"" << dt << "\", \"shape\": [\"KV_CAP\", " << half_d << "] }\n"
           << "      ],\n";

        uint32_t next_id = 1000u;
        std::vector<std::string> weights;
        std::vector<std::string> states;
        std::vector<std::string> nodes;
        auto add_w = [&](const std::string& tname) -> uint32_t {
            const uint32_t id = next_id++;
            weights.push_back("        { \"id\": " + std::to_string(id) + ", \"tensor\": \"" + tname + "\" }");
            return id;
        };
        auto add_state = [&](const std::string& sname) -> uint32_t {
            const uint32_t id = next_id++;
            states.push_back("        { \"id\": " + std::to_string(id) + ", \"name\": \"" + sname +
                             "\", \"dtype\": \"" + dt + "\", \"shape\": [\"KV_CAP\", " + std::to_string(HKV) +
                             ", " + std::to_string(D) + "] }");
            return id;
        };
        auto add_node = [&](const std::string& op, const std::vector<uint32_t>& ins,
                            const std::string& attrs_json) -> uint32_t {
            const uint32_t oid = next_id++;
            std::ostringstream ns;
            ns << "        { \"op\": \"" << op << "\", \"inputs\": [";
            for (size_t i = 0; i < ins.size(); ++i) ns << (i ? ", " : "") << ins[i];
            ns << "], \"outputs\": [" << oid << "], \"attrs\": " << attrs_json << " }";
            nodes.push_back(ns.str());
            return oid;
        };

        std::ostringstream eps_s;
        eps_s.precision(12);
        eps_s << "{\"eps\": " << cfg.rms_norm_eps << "}";
        const std::string norm_a = eps_s.str();
        const std::string lin_a = "{\"trans_b\": true}";
        const std::string rq_a = "{\"shape\": [\"M\", " + std::to_string(HQ) + ", " + std::to_string(D) + "]}";
        const std::string rkv_a = "{\"shape\": [\"M\", " + std::to_string(HKV) + ", " + std::to_string(D) + "]}";
        const std::string rflat_a = "{\"shape\": [\"M\", " + std::to_string(H) + "]}";
        const std::string rope_a = "{\"head_dim\": " + std::to_string(D) + ", \"interleaved\": false}";
        const std::string sdpa_a = "{\"causal\": true, \"scale\": 0.0}";

        const uint32_t w_emb = add_w("model.embed_tokens.weight");
        uint32_t h = add_node("embedding", {w_emb, 0}, "{}");

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            const uint32_t w_n1 = add_w(p + "input_layernorm.weight");
            const uint32_t w_q = add_w(p + "self_attn.q_proj.weight");
            const uint32_t w_k = add_w(p + "self_attn.k_proj.weight");
            const uint32_t w_v = add_w(p + "self_attn.v_proj.weight");
            const uint32_t w_o = add_w(p + "self_attn.o_proj.weight");
            const uint32_t w_n2 = add_w(p + "post_attention_layernorm.weight");
            const uint32_t w_g = add_w(p + "mlp.gate_proj.weight");
            const uint32_t w_u = add_w(p + "mlp.up_proj.weight");
            const uint32_t w_d = add_w(p + "mlp.down_proj.weight");
            const uint32_t kc = add_state("l" + std::to_string(l) + ".k_cache");
            const uint32_t vc = add_state("l" + std::to_string(l) + ".v_cache");

            const uint32_t n1 = add_node("rmsnorm", {h, w_n1}, norm_a);
            const uint32_t q = add_node("reshape", {add_node("linear", {n1, w_q}, lin_a)}, rq_a);
            const uint32_t k = add_node("reshape", {add_node("linear", {n1, w_k}, lin_a)}, rkv_a);
            const uint32_t v = add_node("reshape", {add_node("linear", {n1, w_v}, lin_a)}, rkv_a);
            const uint32_t qr = add_node("rope_kv_append", {q, k, v, 3, 4, 1, kc, vc}, rope_a);
            const uint32_t ao = add_node("reshape", {add_node("sdpa", {qr, kc, vc, 2}, sdpa_a)}, rflat_a);
            h = add_node("add", {h, add_node("linear", {ao, w_o}, lin_a)}, "{}");

            const uint32_t n2 = add_node("rmsnorm", {h, w_n2}, norm_a);
            const uint32_t g = add_node("linear", {n2, w_g}, lin_a);
            const uint32_t u = add_node("linear", {n2, w_u}, lin_a);
            const uint32_t sm = add_node("silu_mul", {g, u}, "{}");
            h = add_node("add", {h, add_node("linear", {sm, w_d}, lin_a)}, "{}");
        }

        const char* out_name = "hidden";
        if (emit_lm_head) {
            const uint32_t w_fn = add_w("model.norm.weight");
            const uint32_t w_lm = cfg.tie_word_embeddings ? w_emb : add_w("lm_head.weight");
            h = add_node("linear", {add_node("rmsnorm", {h, w_fn}, norm_a), w_lm}, lin_a);
            out_name = "logits";
        }

        auto join = [&](const std::vector<std::string>& lines) {
            for (size_t i = 0; i < lines.size(); ++i) {
                os << lines[i] << (i + 1 < lines.size() ? ",\n" : "\n");
            }
        };
        os << "      \"weights\": [\n"; join(weights); os << "      ],\n";
        os << "      \"state\": [\n"; join(states); os << "      ],\n";
        os << "      \"nodes\": [\n"; join(nodes); os << "      ],\n";
        os << "      \"outputs\": [{ \"id\": " << h << ", \"name\": \"" << out_name << "\" }]\n";
        os << "    }";
        return os.str();
    };

    return "{\n  \"schema_version\": 1,\n  \"graphs\": [\n" +
           emit_one("decode", "1", true) + ",\n" +
           emit_one("prefill", "\"chunk\"", false) + "\n  ]\n}\n";
}

void add_json_meta(const io_internal::JsonObject& obj, const std::string& prefix,
                   std::vector<std::pair<std::string, LoomMetaValue>>& meta) {
    for (const auto& [k, v] : obj) {
        const std::string key = prefix + k;
        if (v.is_string()) {
            meta.emplace_back(key, LoomMetaValue::make_string(std::get<std::string>(v.v)));
        } else if (v.is_bool()) {
            meta.emplace_back(key, LoomMetaValue::make_bool(std::get<bool>(v.v)));
        } else if (v.is_number()) {
            const double d = std::get<double>(v.v);
            if (d >= 0.0 && d == static_cast<double>(static_cast<uint64_t>(d))) {
                meta.emplace_back(key, LoomMetaValue::make_u64(static_cast<uint64_t>(d)));
            } else {
                meta.emplace_back(key, LoomMetaValue::make_f64(d));
            }
        }
    }
}

void print_usage() {
    std::fprintf(stderr,
        "Usage: loom_pack --model-dir <dir> (--out <file.loom|file.vloom|file.aloom> | --model <file.loom> [--vision <file.vloom>] [--audio <file.aloom>]) [options]\n"
        "  --input <file.safetensors>    Pack only this safetensors file instead of model*.safetensors\n"
        "  --name <model_name>\n"
        "  --role <all|text|vision|projector|audio|draft|adapter>\n"
        "  --model <out.loom>            Split mode: text backbone output (role=text, dense BF16)\n"
        "  --vision <out.vloom>          Split mode: vision tower + projector companion (role=vision)\n"
        "  --audio <out.aloom>           Split mode: audio encoder/depth/codec companion (role=audio)\n"
        "  --skip-vision                 Exclude vision tower/projector tensors from a full pack (text-only .loom)\n"
        "  --vision-quant <none|int8|int4|auto>  Quantize eligible vision 2-D weights (default none)\n"
        "  --audio-quant <none|int8|int4|auto>   Quantize eligible audio 2-D weights (default none)\n"
        "  --text-quant <none|int8|int4|auto>    Quantize eligible text backbone 2-D weights (default none)\n"
        "  --align <pow2>=256 (default 256)\n"
        "  --companion-of <base.loom>   (marks companion_only and binds companion_uuid)\n"
        "  --companions <a.vloom,...>   (records split.companions basenames)\n"
        "  --vision-config <file.json>  (adds vision.* META keys)\n"
        "  --embed-tokenizer            (embeds tokenizer.json + chat_template.jinja)\n"
        "  --embed-graph                (embeds core@v2 decode/prefill GRPH JSON)\n"
        "  --no-checksums               (disable CRC32C)\n"
        "  --quant <auto|none|int4|int8|int3|int3_g32|int3_g64> (default auto; int3 = INT3/LLOYD3NZ policy)\n"
        "  --quant-rules <file.json>    (per-tensor regex overrides, alias --tensor-types; first match wins; dtypes bf16|int8|int4|int3|int3_g32|int3_g64)\n"
        "  --attn-dtype <auto|bf16|int4|int8>   (attention projections; default auto)\n"
        "  --dense-dtype <auto|bf16|int4|int8>  (dense MLP projections; default auto)\n"
        "  --lm-head-dtype <auto|bf16|int4|int8>(LM head precision; default auto)\n"
        "  --group-size <0|32|128|...>  (INT4 group size, 0=per-channel; default 32)\n"
        "  --rot-block <0|128>          (offline RWHT block for INT4/INT8; default 128)\n"
        "  --rot-seed <u64>             (RWHT seed; default 1337)\n"
        "  --qmin <-8|-7>               (INT4 signed min, qmax=7; default -8)\n"
        "  --mse-clip                   (MSE-optimal INT4 scale clipping)\n"
        "  --quant-lm-head              (auto lm_head: quantize when tied/non-Zaya)\n"
        "  --no-stack-experts           (disable *.experts.<id>.* stacking)\n"
        "  --calibrate <corpus.txt>     (forward-only streaming INT3 (LLOYD3NZ) smooth calibration via tokenizer.json)\n"
        "  --calib-ids <csv|file>       (raw token IDs for calibration instead of --calibrate text)\n"
        "  --calib-tokens <n>           (max calibration tokens; default 1024)\n"
        "  --calib-seq-len <n>          (chunk sequence length for calibration; default 256)\n"
        "  --calib-alpha <f>            (smooth exponent alpha; default 0.2)\n"
        "  --calib-min-hits <f>         (empirical-Bayes prior hits for MoE experts; default 16)\n"
        "  --calib-device <auto|gpu|cpu>(calibration backend; default auto)\n"
        "  --calib-out <dir>            (dump *.smooth.bin + rules_calibrated.json; works with or without --out)\n"
        "  --uuid <uuid>                (fixed model UUID for reproducible output)\n"
        "  --created-by <string>        (override build.created_by metadata)\n");
}

class TempFileGuard {
public:
    explicit TempFileGuard(std::string path) : path_(std::move(path)) {}
    ~TempFileGuard() {
        if (!committed_ && !path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
    void commit() { committed_ = true; }

private:
    std::string path_;
    bool committed_ = false;
};

bool rename_output(const std::string& tmp_path, const std::string& out_path) {
    std::error_code ec;
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        std::filesystem::remove(out_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, out_path, ec);
        if (ec) {
            std::fprintf(stderr, "[loom_pack] rename failed: %s\n", ec.message().c_str());
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Split / companion packing (.loom + .vloom + .aloom)
// ---------------------------------------------------------------------------

bool starts_with_prefix(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

const io_internal::JsonValue* json_find(const io_internal::JsonObject& obj, std::string_view key) {
    auto it = obj.find(std::string(key));
    return it == obj.end() ? nullptr : &it->second;
}

std::string json_str(const io_internal::JsonObject& obj, std::string_view key, const std::string& fallback = "") {
    const auto* v = json_find(obj, key);
    return v && v->is_string() ? std::get<std::string>(v->v) : fallback;
}

int64_t json_i64(const io_internal::JsonObject& obj, std::string_view key, int64_t fallback = 0) {
    const auto* v = json_find(obj, key);
    return v && v->is_number() ? static_cast<int64_t>(std::get<double>(v->v)) : fallback;
}

double json_f64(const io_internal::JsonObject& obj, std::string_view key, double fallback = 0.0) {
    const auto* v = json_find(obj, key);
    return v && v->is_number() ? std::get<double>(v->v) : fallback;
}

bool json_bool(const io_internal::JsonObject& obj, std::string_view key, bool fallback = false) {
    const auto* v = json_find(obj, key);
    return v && v->is_bool() ? std::get<bool>(v->v) : fallback;
}

std::vector<std::string> json_str_array(const io_internal::JsonObject& obj, std::string_view key) {
    std::vector<std::string> out;
    const auto* v = json_find(obj, key);
    if (!v || !v->is_array()) return out;
    for (const auto& e : std::get<io_internal::JsonArray>(v->v)) {
        if (e.is_string()) out.push_back(std::get<std::string>(e.v));
    }
    return out;
}

std::vector<uint32_t> json_eos_ids(const io_internal::JsonObject& obj) {
    std::vector<uint32_t> out;
    const auto* v = json_find(obj, "eos_token_id");
    if (!v) return out;
    if (v->is_number()) {
        out.push_back(static_cast<uint32_t>(std::get<double>(v->v)));
    } else if (v->is_array()) {
        for (const auto& e : std::get<io_internal::JsonArray>(v->v)) {
            if (e.is_number()) out.push_back(static_cast<uint32_t>(std::get<double>(e.v)));
        }
    }
    return out;
}

bool split_is_vision_name(std::string_view n) {
    return starts_with_prefix(n, "model.vision_tower.") ||
           starts_with_prefix(n, "model.vision_adapter.") ||
           starts_with_prefix(n, "model.vision_projection.") ||
           starts_with_prefix(n, "model.multi_modal_projector.") ||
           starts_with_prefix(n, "vision_tower.") ||
           starts_with_prefix(n, "multi_modal_projector.") ||
           starts_with_prefix(n, "vision_model.") ||
           starts_with_prefix(n, "visual.") ||
           starts_with_prefix(n, "mm_projector.");
}

bool split_is_audio_name(std::string_view n) {
    return starts_with_prefix(n, "model.audio_encoder.") ||
           starts_with_prefix(n, "model.audio_projector.") ||
           starts_with_prefix(n, "model.depth_decoder.") ||
           starts_with_prefix(n, "model.codebook_embedding.") ||
           starts_with_prefix(n, "model.audio.") ||
           starts_with_prefix(n, "audio_encoder.") ||
           starts_with_prefix(n, "audio_projector.") ||
           starts_with_prefix(n, "depth_decoder.") ||
           starts_with_prefix(n, "codebook_embedding.");
}

bool write_dense_container(const std::string& out_path,
                           const std::vector<SafetensorsFileEntry>& entries,
                           const std::vector<std::pair<std::string, LoomMetaValue>>& meta,
                           const std::array<uint8_t, 16>& file_uuid,
                           uint32_t extra_header_flags,
                           uint32_t tensor_align,
                           bool do_crc,
                           const std::vector<uint8_t>& ttok_bytes) {
    if (entries.empty()) {
        std::fprintf(stderr, "[loom_pack] refusing to write empty container: %s\n", out_path.c_str());
        return false;
    }
    std::vector<LoomTensorEntry> tndx_entries;
    tndx_entries.reserve(entries.size());
    uint64_t data_cursor = 0;
    for (const SafetensorsFileEntry& fe : entries) {
        data_cursor = align_up(static_cast<size_t>(data_cursor), tensor_align);
        LoomTensorEntry te;
        te.name = fe.name;
        te.raw_dtype = static_cast<uint32_t>(fe.desc.dtype);
        te.dtype = fe.desc.dtype;
        te.layout_kind = 0;
        te.rank = fe.desc.rank;
        te.dims = fe.desc.dims;
        te.quant_meta_idx = 0xFFFFFFFFu;
        te.shard_index = 0;
        te.data_offset = data_cursor;
        te.byte_size = fe.byte_size;
        data_cursor += fe.byte_size;
        tndx_entries.push_back(std::move(te));
    }
    std::vector<uint8_t> meta_bytes, tndx_bytes;
    if (Status st = encode_loom_meta(meta, meta_bytes); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return false;
    }
    if (Status st = encode_loom_tndx(tndx_entries, tndx_bytes); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return false;
    }

    const std::string tmp_path = out_path + ".tmp";
    TempFileGuard tmp_guard(tmp_path);
    const std::filesystem::path out_parent = std::filesystem::path(out_path).parent_path();
    if (!out_parent.empty()) std::filesystem::create_directories(out_parent);

    std::vector<char> out_buf(16u * 1024u * 1024u);
    std::ofstream out;
    out.rdbuf()->pubsetbuf(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));
    out.open(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[loom_pack] failed creating %s\n", tmp_path.c_str());
        return false;
    }

    const uint32_t section_count = 3u + (!ttok_bytes.empty() ? 1u : 0u);
    std::vector<LoomSectionEntry> dir(section_count);
    LoomFileHeader hdr{};
    std::memcpy(hdr.magic, kLoomMagic.data(), kLoomMagic.size());
    hdr.version_major = kLoomVersionMajor;
    hdr.version_minor = kLoomVersionMinor;
    hdr.header_flags = (do_crc ? kLoomFlagHasChecksums : 0u) | extra_header_flags;
    hdr.section_count = section_count;
    hdr.tensor_align = tensor_align;
    std::memcpy(hdr.model_uuid, file_uuid.data(), 16u);
    hdr.dir_offset = sizeof(LoomFileHeader);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()),
              static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));

    size_t si = 0;
    if (!write_section(out, kLoomTagMeta, 16u, meta_bytes, do_crc, dir[si++]) ||
        !write_section(out, kLoomTagTndx, 16u, tndx_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing META/TNDX for %s\n", out_path.c_str());
        return false;
    }
    if (!ttok_bytes.empty() && !write_section(out, kLoomTagTtok, 16u, ttok_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing TTOK for %s\n", out_path.c_str());
        return false;
    }

    const uint64_t cur = static_cast<uint64_t>(out.tellp());
    const uint64_t data_start = align_up(static_cast<size_t>(cur), tensor_align);
    uint32_t data_crc = 0;
    if (data_start > cur) {
        uint32_t dummy = 0;
        if (!write_zeros(out, data_start - cur, dummy, false)) return false;
    }

    std::vector<uint8_t> bounce(kStreamBufBytes);
    uint64_t written = 0;
    std::string cached_shard;
    std::ifstream shard_in;
    for (size_t i = 0; i < entries.size(); ++i) {
        const SafetensorsFileEntry& fe = entries[i];
        const LoomTensorEntry& te = tndx_entries[i];
        if (te.data_offset > written) {
            if (!write_zeros(out, te.data_offset - written, data_crc, do_crc)) {
                std::fprintf(stderr, "[loom_pack] failed writing padding for %s\n", out_path.c_str());
                return false;
            }
            written = te.data_offset;
        }
        if (fe.shard_path != cached_shard) {
            shard_in.close();
            shard_in.open(fe.shard_path, std::ios::binary);
            if (!shard_in) {
                std::fprintf(stderr, "[loom_pack] failed opening shard: %s\n", fe.shard_path.c_str());
                return false;
            }
            cached_shard = fe.shard_path;
        }
        shard_in.seekg(static_cast<std::streamoff>(fe.file_offset), std::ios::beg);
        uint64_t rem = fe.byte_size;
        while (rem > 0) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, bounce.size()));
            if (!shard_in.read(reinterpret_cast<char*>(bounce.data()), static_cast<std::streamsize>(n)) ||
                !out.write(reinterpret_cast<const char*>(bounce.data()), static_cast<std::streamsize>(n))) {
                std::fprintf(stderr, "[loom_pack] streaming error on tensor: %s\n", fe.name.c_str());
                return false;
            }
            if (do_crc) data_crc = loom_crc32c_update(data_crc, bounce.data(), n);
            rem -= n;
            written += n;
        }
    }

    dir[si].tag = kLoomTagData;
    dir[si].flags = 0;
    dir[si].offset = data_start;
    dir[si].byte_size = written;
    dir[si].crc32c = do_crc ? data_crc : 0u;
    ++si;

    const uint64_t total_size = static_cast<uint64_t>(out.tellp());
    hdr.file_size = total_size;
    hdr.header_crc32c = do_crc ? loom_crc32c(&hdr, 56u) : 0u;
    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()),
              static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));
    out.close();
    if (!out) {
        std::fprintf(stderr, "[loom_pack] failed finalizing %s\n", tmp_path.c_str());
        return false;
    }
    if (!rename_output(tmp_path, out_path)) return false;
    tmp_guard.commit();
    std::printf("[loom_pack] wrote %s (%zu tensors, %.2f GB, uuid=%s)\n",
                out_path.c_str(), entries.size(),
                static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0),
                loom_uuid_to_string(file_uuid.data()).c_str());
    return true;
}

bool write_plan_container(const std::string& out_path,
                          const std::vector<std::pair<std::string, LoomMetaValue>>& meta,
                          const std::array<uint8_t, 16>& file_uuid,
                          uint32_t extra_header_flags,
                          uint32_t tensor_align,
                          bool do_crc,
                          const QuantPlan& plan,
                          const PackQuantArgs& qa,
                          const std::vector<uint8_t>& ttok_bytes = {}) {
    if (plan.tndx.empty()) {
        std::fprintf(stderr, "[loom_pack] refusing to write empty container: %s\n", out_path.c_str());
        return false;
    }
    std::vector<uint8_t> meta_bytes, tndx_bytes;
    if (Status st = encode_loom_meta(meta, meta_bytes); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return false;
    }
    if (Status st = encode_loom_tndx(plan.tndx, tndx_bytes); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return false;
    }
    std::string qmet_json = "{\"schema_version\": 1, \"entries\": [";
    for (size_t i = 0; i < plan.qmet_entries.size(); ++i) {
        if (i != 0) qmet_json += ", ";
        qmet_json += plan.qmet_entries[i];
    }
    qmet_json += "]}";
    const std::vector<uint8_t> qmet_bytes(qmet_json.begin(), qmet_json.end());

    const std::string tmp_path = out_path + ".tmp";
    TempFileGuard tmp_guard(tmp_path);
    const std::filesystem::path out_parent = std::filesystem::path(out_path).parent_path();
    if (!out_parent.empty()) std::filesystem::create_directories(out_parent);

    std::vector<char> out_buf(16u * 1024u * 1024u);
    std::ofstream out;
    out.rdbuf()->pubsetbuf(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));
    out.open(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[loom_pack] failed creating %s\n", tmp_path.c_str());
        return false;
    }

    const uint32_t section_count = 4u + (!ttok_bytes.empty() ? 1u : 0u);
    std::vector<LoomSectionEntry> dir(section_count);
    LoomFileHeader hdr{};
    std::memcpy(hdr.magic, kLoomMagic.data(), kLoomMagic.size());
    hdr.version_major = kLoomVersionMajor;
    hdr.version_minor = kLoomVersionMinor;
    hdr.header_flags = (do_crc ? kLoomFlagHasChecksums : 0u) | extra_header_flags;
    hdr.section_count = section_count;
    hdr.tensor_align = tensor_align;
    std::memcpy(hdr.model_uuid, file_uuid.data(), 16u);
    hdr.dir_offset = sizeof(LoomFileHeader);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()),
              static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));

    size_t si = 0;
    if (!write_section(out, kLoomTagMeta, 16u, meta_bytes, do_crc, dir[si++]) ||
        !write_section(out, kLoomTagTndx, 16u, tndx_bytes, do_crc, dir[si++]) ||
        !write_section(out, kLoomTagQmet, 16u, qmet_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing META/TNDX/QMET for %s\n", out_path.c_str());
        return false;
    }
    if (!ttok_bytes.empty() && !write_section(out, kLoomTagTtok, 16u, ttok_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing TTOK for %s\n", out_path.c_str());
        return false;
    }

    const uint64_t cur = static_cast<uint64_t>(out.tellp());
    const uint64_t data_start = align_up(static_cast<size_t>(cur), tensor_align);
    uint64_t written = 0;
    uint32_t data_crc = 0;
    if (data_start > cur) {
        uint32_t dummy = 0;
        if (!write_zeros(out, data_start - cur, dummy, false)) return false;
    }
    if (Status st = execute_quant_plan(out, plan, qa, do_crc, written, data_crc); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return false;
    }
    if (written != plan.data_bytes) {
        std::fprintf(stderr, "[loom_pack] DATA size mismatch for %s\n", out_path.c_str());
        return false;
    }
    dir[si].tag = kLoomTagData;
    dir[si].flags = 0;
    dir[si].offset = data_start;
    dir[si].byte_size = written;
    dir[si].crc32c = do_crc ? data_crc : 0u;
    ++si;

    const uint64_t total_size = static_cast<uint64_t>(out.tellp());
    hdr.file_size = total_size;
    hdr.header_crc32c = do_crc ? loom_crc32c(&hdr, 56u) : 0u;
    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()),
              static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));
    out.close();
    if (!out) {
        std::fprintf(stderr, "[loom_pack] failed finalizing %s\n", tmp_path.c_str());
        return false;
    }
    if (!rename_output(tmp_path, out_path)) return false;
    tmp_guard.commit();
    std::printf("[loom_pack] wrote %s (%zu tensors, %llu quantized, %.2f GB, uuid=%s)\n",
                out_path.c_str(), plan.tndx.size(),
                static_cast<unsigned long long>(plan.q_count),
                static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0),
                loom_uuid_to_string(file_uuid.data()).c_str());
    return true;
}

bool build_split_ttok_bytes(const std::filesystem::path& model_dir, uint32_t bos, uint32_t eos,
                            uint32_t pad, const std::vector<uint32_t>& extra_eos,
                            std::vector<uint8_t>& out) {
    LoomTokenizerBlob tok;
    tok.format = 1;
    tok.bos_id = bos;
    tok.eos_id = eos;
    tok.pad_id = pad;
    tok.extra_eos_ids = extra_eos;
    const std::filesystem::path tok_path = model_dir / "tokenizer.json";
    if (!read_file_bytes(tok_path, tok.tokenizer_payload)) {
        std::fprintf(stderr, "[loom_pack] failed reading tokenizer.json for split text pack\n");
        return false;
    }
    const std::filesystem::path tpl_path = model_dir / "chat_template.jinja";
    if (std::filesystem::exists(tpl_path)) {
        std::vector<uint8_t> tpl_bytes;
        if (read_file_bytes(tpl_path, tpl_bytes, 4u * 1024u * 1024u)) {
            tok.chat_template.assign(reinterpret_cast<const char*>(tpl_bytes.data()), tpl_bytes.size());
        }
    }
    if (Status st = encode_loom_ttok(tok, out); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return false;
    }
    return true;
}

void add_json_str_array_meta(const io_internal::JsonObject& obj, std::string_view key,
                             const std::string& meta_key,
                             std::vector<std::pair<std::string, LoomMetaValue>>& meta) {
    const auto arr = json_str_array(obj, key);
    if (!arr.empty()) meta.emplace_back(meta_key, LoomMetaValue::make_string_array(arr));
}

int run_split_pack(const std::string& model_dir,
                   const std::vector<SafetensorsFileEntry>& source_entries,
                   const std::string& model_out,
                   const std::string& vision_out,
                   const std::string& audio_out,
                   const std::string& model_name,
                   const std::string& companion_of,
                   const std::string& uuid_arg,
                   const std::string& created_by_arg,
                   bool embed_tokenizer,
                   bool do_crc,
                   uint32_t tensor_align,
                   const PackQuantArgs& base_qa,
                   const std::string& vision_quant_arg,
                   const std::string& audio_quant_arg,
                   const std::string& text_quant_arg) {
    namespace fs = std::filesystem;
    if (model_out.empty() && vision_out.empty() && audio_out.empty()) {
        std::fprintf(stderr, "[loom_pack] split mode requires at least one of --model/--vision/--audio\n");
        return 2;
    }
    if (!vision_out.empty() && model_out.empty() && companion_of.empty()) {
        std::fprintf(stderr, "[loom_pack] --vision without --model requires --companion-of <base.loom>\n");
        return 2;
    }
    if (!audio_out.empty() && model_out.empty() && companion_of.empty()) {
        std::fprintf(stderr, "[loom_pack] --audio without --model requires --companion-of <base.loom>\n");
        return 2;
    }
    if (!model_out.empty() && !companion_of.empty()) {
        std::fprintf(stderr, "[loom_pack] use either --model or --companion-of, not both\n");
        return 2;
    }

    const fs::path cfg_path = fs::path(model_dir) / "config.json";
    std::string cfg_text;
    io_internal::JsonValue cfg_root;
    if (!io_internal::read_file_text(cfg_path.string(), cfg_text, 8u * 1024u * 1024u)) {
        std::fprintf(stderr, "[loom_pack] failed reading config.json: %s\n", cfg_path.string().c_str());
        return 1;
    }
    if (Status st = io_internal::JsonParser(cfg_text).parse(cfg_root); !st || !cfg_root.is_object()) {
        std::fprintf(stderr, "[loom_pack] invalid config.json\n");
        return 1;
    }
    const auto& root_obj = std::get<io_internal::JsonObject>(cfg_root.v);
    const io_internal::JsonObject* text_obj = &root_obj;
    if (const auto* tc = json_find(root_obj, "text_config"); tc && tc->is_object()) {
        text_obj = &std::get<io_internal::JsonObject>(tc->v);
    }
    const io_internal::JsonObject* vision_obj = nullptr;
    if (const auto* vc = json_find(root_obj, "vision_config"); vc && vc->is_object()) {
        vision_obj = &std::get<io_internal::JsonObject>(vc->v);
    }
    const io_internal::JsonObject* audio_enc_obj = nullptr;
    if (const auto* ac = json_find(root_obj, "audio_encoder_config"); ac && ac->is_object()) {
        audio_enc_obj = &std::get<io_internal::JsonObject>(ac->v);
    }
    const io_internal::JsonObject* depth_obj = nullptr;
    if (const auto* dc = json_find(root_obj, "depth_config"); dc && dc->is_object()) {
        depth_obj = &std::get<io_internal::JsonObject>(dc->v);
    }

    std::array<uint8_t, 16> base_uuid{};
    std::string base_uuid_str;
    if (!model_out.empty()) {
        if (!uuid_arg.empty()) {
            if (!loom_uuid_from_string(uuid_arg, base_uuid.data())) {
                std::fprintf(stderr, "[loom_pack] invalid --uuid: %s\n", uuid_arg.c_str());
                return 2;
            }
        } else {
            base_uuid = loom_generate_uuid_v4();
        }
        base_uuid_str = loom_uuid_to_string(base_uuid.data());
    } else {
        LoomContainer base;
        if (Status st = LoomContainer::open_file(companion_of, base); !st) {
            std::fprintf(stderr, "[loom_pack] failed opening --companion-of: %s\n", st.message.c_str());
            return 1;
        }
        base_uuid_str = base.model_uuid_string();
        base_uuid = loom_generate_uuid_v4();
    }

    std::vector<std::string> companions;
    auto add_companion_name = [&](const std::string& path) -> bool {
        if (path.empty()) return true;
        const std::string base = fs::path(path).filename().string();
        if (!loom_is_safe_companion_name(base)) {
            std::fprintf(stderr, "[loom_pack] unsafe companion filename: %s\n", base.c_str());
            return false;
        }
        companions.push_back(base);
        return true;
    };
    if (!add_companion_name(vision_out) || !add_companion_name(audio_out)) return 2;

    const std::string created_by = created_by_arg.empty() ? "loom_pack 0.3" : created_by_arg;
    const std::string base_name = model_name.empty() ? fs::path(model_dir).filename().string() : model_name;
    std::string base_arch = json_str(*text_obj, "model_type", json_str(root_obj, "model_type", "llama"));
    const std::string root_arch = json_str(root_obj, "model_type", base_arch);

    auto normalize_component_quant = [](const std::string& s) -> std::string {
        if (s == "auto") return "int8";
        if (s == "bf16") return "none";
        return s;
    };
    auto write_component = [&](const std::string& out_path,
                               const std::vector<SafetensorsFileEntry>& entries,
                               const std::vector<std::pair<std::string, LoomMetaValue>>& base_meta,
                               const std::string& prefix,
                               const std::string& quant_arg,
                               uint32_t extra_flags,
                               const std::array<uint8_t, 16>& file_uuid,
                               const std::vector<uint8_t>& ttok = {}) -> bool {
        const std::string q = normalize_component_quant(quant_arg);
        std::vector<std::pair<std::string, LoomMetaValue>> out_meta = base_meta;
        if (q == "none") {
            out_meta.emplace_back(prefix + ".quant_mode", LoomMetaValue::make_string("none"));
            out_meta.emplace_back(prefix + ".quant_entries", LoomMetaValue::make_u64(0));
            return write_dense_container(out_path, entries, out_meta, file_uuid, extra_flags,
                                         tensor_align, do_crc, ttok);
        }
        PackQuantArgs qc = base_qa;
        qc.align = tensor_align;
        qc.python_mode = true;
        qc.component_mode = true;
        qc.component_dtype = q;
        qc.stack_experts = false;
        qc.quant_lm_head = (prefix == "text");
        qc.convert_dense_to_bf16 = false;
        qc.align = tensor_align;
        qc.int8_mode = false;
        qc.draft_mode = false;
        QuantPlan plan;
        if (Status st = build_python_plan(entries, qc, plan); !st) {
            std::fprintf(stderr, "[loom_pack] %s companion quant plan failed: %s\n", prefix.c_str(), st.message.c_str());
            return false;
        }
        if (plan.q_count == 0) {
            out_meta.emplace_back(prefix + ".quant_mode", LoomMetaValue::make_string("none"));
            out_meta.emplace_back(prefix + ".quant_entries", LoomMetaValue::make_u64(0));
            return write_dense_container(out_path, entries, out_meta, file_uuid, extra_flags,
                                         tensor_align, do_crc, ttok);
        }
        out_meta.emplace_back(prefix + ".quant_mode", LoomMetaValue::make_string(q));
        out_meta.emplace_back(prefix + ".quant_entries", LoomMetaValue::make_u64(plan.q_count));
        return write_plan_container(out_path, out_meta, file_uuid, extra_flags, tensor_align, do_crc,
                                    plan, qc, ttok);
    };

    if (!model_out.empty()) {
        std::vector<SafetensorsFileEntry> text_entries;
        text_entries.reserve(source_entries.size());
        for (const auto& fe : source_entries) {
            if (split_is_vision_name(fe.name) || split_is_audio_name(fe.name)) continue;
            SafetensorsFileEntry out = fe;
            const std::string prefix = "model.language_model.";
            if (starts_with_prefix(fe.name, prefix)) {
                out.name = "model." + fe.name.substr(prefix.size());
            }
            text_entries.push_back(std::move(out));
        }
        std::sort(text_entries.begin(), text_entries.end(),
                  [](const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) { return a.name < b.name; });
        if (normalize_component_quant(text_quant_arg) != "none") {
            bool has_lm_head = false;
            const SafetensorsFileEntry* emb = nullptr;
            for (const auto& e : text_entries) {
                if (e.name == "lm_head.weight") has_lm_head = true;
                if (e.name == "model.embed_tokens.weight") emb = &e;
            }
            if (!has_lm_head && emb) {
                SafetensorsFileEntry lm = *emb;
                lm.name = "lm_head.weight";
                text_entries.push_back(std::move(lm));
                std::sort(text_entries.begin(), text_entries.end(),
                          [](const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) { return a.name < b.name; });
            }
        }
        if (text_entries.empty()) {
            std::fprintf(stderr, "[loom_pack] no text backbone tensors found for --model\n");
            return 1;
        }
        std::vector<std::pair<std::string, LoomMetaValue>> meta;
        meta.emplace_back("model.name", LoomMetaValue::make_string(base_name));
        meta.emplace_back("model.arch", LoomMetaValue::make_string(base_arch));
        meta.emplace_back("model.dtype", LoomMetaValue::make_string("bf16"));
        if (root_arch != base_arch) {
            meta.emplace_back("model.parent_arch", LoomMetaValue::make_string(root_arch));
        }
        const int64_t H = json_i64(*text_obj, "hidden_size", 0);
        const int64_t I = json_i64(*text_obj, "intermediate_size", 0);
        const int64_t NL = json_i64(*text_obj, "num_hidden_layers", 0);
        const int64_t NH = json_i64(*text_obj, "num_attention_heads", 0);
        const int64_t NKV = json_i64(*text_obj, "num_key_value_heads", NH);
        int64_t HD = json_i64(*text_obj, "head_dim", 0);
        if (HD <= 0 && NH > 0) HD = H / NH;
        const int64_t V = json_i64(*text_obj, "vocab_size", json_i64(root_obj, "vocab_size", 0));
        const int64_t CTX = json_i64(*text_obj, "max_position_embeddings",
                                     json_i64(root_obj, "max_position_embeddings", 4096));
        const double EPS = json_f64(*text_obj, "norm_eps", json_f64(*text_obj, "rms_norm_eps", 1e-5));
        double rope_theta = json_f64(*text_obj, "rope_theta", 10000.0);
        double partial_rot = json_f64(*text_obj, "partial_rotary_factor", 1.0);
        double sliding_theta = 0.0;
        if (const auto* rp = json_find(*text_obj, "rope_parameters"); rp && rp->is_object()) {
            const auto& rp_obj = std::get<io_internal::JsonObject>(rp->v);
            if (const auto* full = json_find(rp_obj, "full_attention"); full && full->is_object()) {
                const auto& fo = std::get<io_internal::JsonObject>(full->v);
                rope_theta = json_f64(fo, "rope_theta", rope_theta);
                partial_rot = json_f64(fo, "partial_rotary_factor", partial_rot);
            }
            if (const auto* sl = json_find(rp_obj, "sliding_attention"); sl && sl->is_object()) {
                const auto& so = std::get<io_internal::JsonObject>(sl->v);
                sliding_theta = json_f64(so, "rope_theta", 0.0);
            }
        }
        meta.emplace_back("model.context_length", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, CTX))));
        meta.emplace_back("model.hidden_size", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, H))));
        meta.emplace_back("model.intermediate_size", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, I))));
        meta.emplace_back("model.num_layers", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, NL))));
        meta.emplace_back("model.num_attention_heads", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, NH))));
        meta.emplace_back("model.num_kv_heads", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, NKV))));
        meta.emplace_back("model.head_dim", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, HD))));
        meta.emplace_back("model.rms_norm_eps", LoomMetaValue::make_f64(EPS));
        meta.emplace_back("model.rope_theta", LoomMetaValue::make_f64(rope_theta));
        meta.emplace_back("model.vocab_size", LoomMetaValue::make_u64(static_cast<uint64_t>(std::max<int64_t>(0, V))));
        meta.emplace_back("model.tie_word_embeddings", LoomMetaValue::make_bool(json_bool(*text_obj, "tie_word_embeddings", false)));
        meta.emplace_back("model.bos_token_id", LoomMetaValue::make_u64(static_cast<uint64_t>(json_i64(*text_obj, "bos_token_id", json_i64(root_obj, "bos_token_id", 0)))));
        const auto eos_ids = json_eos_ids(*text_obj);
        std::vector<uint64_t> eos_u64;
        for (uint32_t e : eos_ids) eos_u64.push_back(e);
        meta.emplace_back("model.eos_token_ids", LoomMetaValue::make_u64_array(eos_u64));
        if (partial_rot > 0.0 && partial_rot < 1.0) {
            meta.emplace_back("model.partial_rotary_factor", LoomMetaValue::make_f64(partial_rot));
            meta.emplace_back("model.rotary_dim", LoomMetaValue::make_u64(static_cast<uint64_t>(HD * partial_rot + 0.5)));
        }
        if (text_obj != &root_obj) {
            add_json_str_array_meta(*text_obj, "layer_types", "model.layer_types", meta);
        }
        if (const auto* v = json_find(*text_obj, "conv_L_cache"); v && v->is_number()) {
            meta.emplace_back("model.conv_L_cache", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
        }
        if (const auto* v = json_find(*text_obj, "conv_bias"); v && v->is_bool()) {
            meta.emplace_back("model.conv_bias", LoomMetaValue::make_bool(std::get<bool>(v->v)));
        }
        if (const auto* v = json_find(*text_obj, "sliding_window"); v && v->is_number()) {
            meta.emplace_back("model.sliding_window_size", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
        }
        if (sliding_theta > 0.0) {
            meta.emplace_back("model.rope_theta_sliding", LoomMetaValue::make_f64(sliding_theta));
        }
        if (const auto* v = json_find(*text_obj, "use_sandwich_norm"); v && v->is_bool()) {
            meta.emplace_back("model.use_sandwich_norm", LoomMetaValue::make_bool(std::get<bool>(v->v)));
        }
        meta.emplace_back("split.role", LoomMetaValue::make_string("text"));
        meta.emplace_back("split.index", LoomMetaValue::make_u64(0));
        meta.emplace_back("split.count", LoomMetaValue::make_u64(1));
        if (!companions.empty()) {
            meta.emplace_back("split.companions", LoomMetaValue::make_string_array(companions));
        }
        meta.emplace_back("build.source_format", LoomMetaValue::make_string("safetensors"));
        meta.emplace_back("build.created_by", LoomMetaValue::make_string(created_by));

        std::vector<uint8_t> ttok_bytes;
        if (embed_tokenizer) {
            const uint32_t bos = static_cast<uint32_t>(json_i64(*text_obj, "bos_token_id", json_i64(root_obj, "bos_token_id", 0)));
            const uint32_t eos = eos_ids.empty() ? bos : eos_ids[0];
            std::vector<uint32_t> extra(eos_ids.begin() + (eos_ids.empty() ? 0 : 1), eos_ids.end());
            const uint32_t pad = static_cast<uint32_t>(json_i64(*text_obj, "pad_token_id",
                                                                  json_i64(root_obj, "pad_token_id", eos)));
            if (!build_split_ttok_bytes(fs::path(model_dir), bos, eos, pad, extra, ttok_bytes)) return 1;
        }
        if (!write_component(model_out, text_entries, meta, "text", text_quant_arg, 0u,
                             base_uuid, embed_tokenizer ? ttok_bytes : std::vector<uint8_t>{})) {
            return 1;
        }
    }

    if (!vision_out.empty()) {
        std::vector<SafetensorsFileEntry> entries;
        for (const auto& fe : source_entries) {
            if (split_is_vision_name(fe.name)) entries.push_back(fe);
        }
        if (entries.empty()) {
            std::fprintf(stderr, "[loom_pack] no vision tensors found for --vision\n");
            return 1;
        }
        std::sort(entries.begin(), entries.end(),
                  [](const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) { return a.name < b.name; });
        std::vector<std::pair<std::string, LoomMetaValue>> meta;
        const std::string varch = vision_obj ? json_str(*vision_obj, "model_type", "vision") : std::string("vision");
        meta.emplace_back("model.name", LoomMetaValue::make_string(base_name + "-vision"));
        meta.emplace_back("model.arch", LoomMetaValue::make_string(varch));
        meta.emplace_back("model.dtype", LoomMetaValue::make_string("bf16"));
        meta.emplace_back("vision.arch", LoomMetaValue::make_string(varch));
        if (vision_obj) {
            add_json_meta(*vision_obj, "vision.", meta);
            const int64_t vnl = json_i64(*vision_obj, "num_hidden_layers", 0);
            if (vnl > 0 && !json_find(*vision_obj, "num_layers")) {
                meta.emplace_back("vision.num_layers", LoomMetaValue::make_u64(static_cast<uint64_t>(vnl)));
            }
            if (json_find(*vision_obj, "in_channels") && !json_find(*vision_obj, "num_channels")) {
                meta.emplace_back("vision.num_channels", LoomMetaValue::make_u64(
                    static_cast<uint64_t>(json_i64(*vision_obj, "in_channels", 3))));
            }
            add_json_str_array_meta(*vision_obj, "layer_types", "vision.layer_types", meta);
        }
        if (const auto* v = json_find(root_obj, "projector_hidden_size"); v && v->is_number()) {
            meta.emplace_back("vision.projector_hidden_size", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
        }
        if (const auto* v = json_find(root_obj, "projector_hidden_act"); v && v->is_string()) {
            meta.emplace_back("vision.projector_hidden_act", LoomMetaValue::make_string(std::get<std::string>(v->v)));
        }
        if (const auto* v = json_find(root_obj, "projector_bias"); v && v->is_bool()) {
            meta.emplace_back("vision.projector_bias", LoomMetaValue::make_bool(std::get<bool>(v->v)));
        }
        if (const auto* v = json_find(root_obj, "downsample_factor"); v && v->is_number()) {
            meta.emplace_back("vision.downsample_factor", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
        }
        if (const auto* v = json_find(root_obj, "image_token_id"); v && v->is_number()) {
            meta.emplace_back("vision.image_token_id", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
        }
        if (const auto* v = json_find(root_obj, "video_token_id"); v && v->is_number()) {
            meta.emplace_back("vision.video_token_id", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
        }
        meta.emplace_back("split.role", LoomMetaValue::make_string("vision"));
        meta.emplace_back("split.index", LoomMetaValue::make_u64(0));
        meta.emplace_back("split.count", LoomMetaValue::make_u64(1));
        meta.emplace_back("split.companion_uuid", LoomMetaValue::make_string(base_uuid_str));
        meta.emplace_back("build.source_format", LoomMetaValue::make_string("safetensors"));
        meta.emplace_back("build.created_by", LoomMetaValue::make_string(created_by));
        const auto fuuid = loom_generate_uuid_v4();
        if (!write_component(vision_out, entries, meta, "vision", vision_quant_arg,
                             kLoomFlagCompanionOnly | kLoomFlagVisionTower, fuuid)) {
            return 1;
        }
    }

    if (!audio_out.empty()) {
        std::vector<SafetensorsFileEntry> entries;
        for (const auto& fe : source_entries) {
            if (split_is_audio_name(fe.name)) entries.push_back(fe);
        }
        const fs::path codec_path = fs::path(model_dir) / "audio_tokenizer" / "model.safetensors";
        std::vector<SafetensorsFileEntry> codec_entries;
        bool have_codec = false;
        if (fs::exists(codec_path)) {
            if (Status st = SafetensorsLoader::scan_file(codec_path.string(), codec_entries); !st) {
                std::fprintf(stderr, "[loom_pack] failed scanning audio codec: %s\n", st.message.c_str());
                return 1;
            }
            have_codec = !codec_entries.empty();
            entries.insert(entries.end(), codec_entries.begin(), codec_entries.end());
        }
        if (entries.empty()) {
            std::fprintf(stderr, "[loom_pack] no audio tensors found for --audio\n");
            return 1;
        }
        std::sort(entries.begin(), entries.end(),
                  [](const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) { return a.name < b.name; });
        for (size_t i = 1; i < entries.size(); ++i) {
            if (entries[i].name == entries[i - 1].name) {
                std::fprintf(stderr, "[loom_pack] duplicate audio tensor name: %s\n", entries[i].name.c_str());
                return 1;
            }
        }
        std::vector<std::pair<std::string, LoomMetaValue>> meta;
        meta.emplace_back("model.name", LoomMetaValue::make_string(base_name + "-audio"));
        meta.emplace_back("model.arch", LoomMetaValue::make_string(root_arch + "_audio"));
        meta.emplace_back("model.dtype", LoomMetaValue::make_string("bf16"));
        meta.emplace_back("audio.arch", LoomMetaValue::make_string(root_arch + "_audio"));
        add_json_meta(root_obj, "audio.", meta);
        if (audio_enc_obj) {
            add_json_meta(*audio_enc_obj, "audio.encoder.", meta);
            const std::string aarch = json_str(*audio_enc_obj, "model_type", "");
            if (!aarch.empty()) meta.emplace_back("audio.encoder.arch", LoomMetaValue::make_string(aarch));
            if (const auto* atc = json_find(*audio_enc_obj, "text_config"); atc && atc->is_object()) {
                const auto& at = std::get<io_internal::JsonObject>(atc->v);
                add_json_meta(at, "audio.encoder.lfm.", meta);
                add_json_str_array_meta(at, "layer_types", "audio.encoder.layer_types", meta);
            }
        }
        if (depth_obj) {
            add_json_meta(*depth_obj, "audio.depth.", meta);
            const std::string darch = json_str(*depth_obj, "model_type", "");
            if (!darch.empty()) meta.emplace_back("audio.depth.arch", LoomMetaValue::make_string(darch));
            add_json_str_array_meta(*depth_obj, "layer_types", "audio.depth.layer_types", meta);
        }
        meta.emplace_back("audio.codec.present", LoomMetaValue::make_bool(have_codec));
        if (have_codec) {
            const fs::path codec_cfg_path = fs::path(model_dir) / "audio_tokenizer" / "config.json";
            std::string ctext;
            io_internal::JsonValue croot;
            if (io_internal::read_file_text(codec_cfg_path.string(), ctext, 4u * 1024u * 1024u) &&
                io_internal::JsonParser(ctext).parse(croot).is_ok() && croot.is_object()) {
                const auto& co = std::get<io_internal::JsonObject>(croot.v);
                add_json_meta(co, "audio.codec.", meta);
                const std::string carch = json_str(co, "model_type", "");
                if (!carch.empty()) meta.emplace_back("audio.codec.arch", LoomMetaValue::make_string(carch));
                if (const auto* fl = json_find(co, "fsq_levels"); fl && fl->is_array()) {
                    std::vector<uint64_t> vals;
                    for (const auto& e : std::get<io_internal::JsonArray>(fl->v)) {
                        if (e.is_number()) vals.push_back(static_cast<uint64_t>(std::get<double>(e.v)));
                    }
                    if (!vals.empty()) meta.emplace_back("audio.codec.fsq_levels", LoomMetaValue::make_u64_array(vals));
                }
            }
            meta.emplace_back("audio.codec.source", LoomMetaValue::make_string("audio_tokenizer/model.safetensors"));
            meta.emplace_back("audio.codec.tensors", LoomMetaValue::make_u64(codec_entries.size()));
        }
        meta.emplace_back("split.role", LoomMetaValue::make_string("audio"));
        meta.emplace_back("split.index", LoomMetaValue::make_u64(0));
        meta.emplace_back("split.count", LoomMetaValue::make_u64(1));
        meta.emplace_back("split.companion_uuid", LoomMetaValue::make_string(base_uuid_str));
        meta.emplace_back("build.source_format", LoomMetaValue::make_string("safetensors"));
        meta.emplace_back("build.created_by", LoomMetaValue::make_string(created_by));
        const auto fuuid = loom_generate_uuid_v4();
        if (!write_component(audio_out, entries, meta, "audio", audio_quant_arg,
                             kLoomFlagCompanionOnly | kLoomFlagAudioTower, fuuid)) {
            return 1;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    std::string model_dir;
    std::string input_file;
    std::string out_path;
    std::string model_out;
    std::string vision_out;
    std::string audio_out;
    std::string model_name;
    std::string role;
    std::string companion_of;
    std::string companions_csv;
    std::string vision_config_path;
    uint32_t tensor_align = kLoomDefaultAlign;
    bool embed_tokenizer = false;
    bool embed_graph = false;
    bool do_crc = true;
    bool skip_vision = false;

    std::string quant_mode = "auto";
    bool quant_mode_given = false;
    std::string attn_dtype_arg = "auto";
    std::string dense_dtype_arg = "auto";
    std::string lm_head_dtype_arg = "auto";
    std::string vision_quant_arg = "none";
    std::string audio_quant_arg = "none";
    std::string text_quant_arg = "none";
    std::string uuid_arg;
    std::string created_by_arg;
    CalibConfig calib_cfg{};
    PackQuantArgs qa{};
    {
        uint32_t u32 = 0;
        uint64_t u64 = 0;
        int32_t i32 = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--input" && i + 1 < argc) input_file = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
            else if (a == "--model" && i + 1 < argc) model_out = argv[++i];
            else if (a == "--vision" && i + 1 < argc) vision_out = argv[++i];
            else if (a == "--audio" && i + 1 < argc) audio_out = argv[++i];
            else if (a == "--name" && i + 1 < argc) model_name = argv[++i];
            else if (a == "--role" && i + 1 < argc) role = argv[++i];
            else if (a == "--align" && i + 1 < argc) {
                if (!parse_u32_arg(argv[++i], tensor_align)) { print_usage(); return 2; }
            }
            else if (a == "--companion-of" && i + 1 < argc) companion_of = argv[++i];
            else if (a == "--companions" && i + 1 < argc) companions_csv = argv[++i];
            else if (a == "--vision-config" && i + 1 < argc) vision_config_path = argv[++i];
            else if (a == "--embed-tokenizer") embed_tokenizer = true;
            else if (a == "--embed-graph") embed_graph = true;
            else if (a == "--no-checksums") do_crc = false;
            else if (a == "--skip-vision") skip_vision = true;
            else if (a == "--quant") {
                if (i + 1 >= argc) { print_usage(); return 2; }
                quant_mode = argv[++i];
                quant_mode_given = true;
            }
            else if (a == "--quant-rules" || a == "--tensor-types") {
                if (i + 1 >= argc) { print_usage(); return 2; }
                qa.quant_rules_path = argv[++i];
            }
            else if (a == "--attn-dtype" && i + 1 < argc) attn_dtype_arg = argv[++i];
            else if (a == "--dense-dtype" && i + 1 < argc) dense_dtype_arg = argv[++i];
            else if (a == "--lm-head-dtype" && i + 1 < argc) lm_head_dtype_arg = argv[++i];
            else if (a == "--vision-quant" && i + 1 < argc) vision_quant_arg = argv[++i];
            else if (a == "--audio-quant" && i + 1 < argc) audio_quant_arg = argv[++i];
            else if (a == "--text-quant" && i + 1 < argc) text_quant_arg = argv[++i];
            else if (a == "--uuid" && i + 1 < argc) uuid_arg = argv[++i];
            else if (a == "--created-by" && i + 1 < argc) created_by_arg = argv[++i];
            else if (a == "--group-size" && i + 1 < argc) {
                if (!parse_u32_arg(argv[++i], u32)) { print_usage(); return 2; }
                qa.group_size = u32;
            }
            else if (a == "--rot-block" && i + 1 < argc) {
                if (!parse_u32_arg(argv[++i], u32)) { print_usage(); return 2; }
                qa.rot_block = u32;
            }
            else if (a == "--rot-seed" && i + 1 < argc) {
                if (!parse_u64_arg(argv[++i], u64)) { print_usage(); return 2; }
                qa.rot_seed = u64;
            }
            else if (a == "--qmin" && i + 1 < argc) {
                if (!parse_i32_arg(argv[++i], i32)) { print_usage(); return 2; }
                qa.qmin = i32;
            }
            else if (a == "--mse-clip") qa.mse_clip = true;
            else if (a == "--quant-lm-head") qa.quant_lm_head = true;
            else if (a == "--no-stack-experts") qa.stack_experts = false;
            else if (a == "--calibrate" && i + 1 < argc) calib_cfg.calib_text_path = argv[++i];
            else if (a == "--calib-ids" && i + 1 < argc) calib_cfg.calib_ids_arg = argv[++i];
            else if (a == "--calib-tokens" && i + 1 < argc) {
                if (!parse_u32_arg(argv[++i], u32) || u32 == 0) { print_usage(); return 2; }
                calib_cfg.calib_tokens = u32;
            }
            else if (a == "--calib-seq-len" && i + 1 < argc) {
                if (!parse_u32_arg(argv[++i], u32) || u32 == 0) { print_usage(); return 2; }
                calib_cfg.calib_seq_len = u32;
            }
            else if (a == "--calib-alpha" && i + 1 < argc) {
                char* end = nullptr;
                const float v = std::strtof(argv[++i], &end);
                if (!end || *end != '\0' || !std::isfinite(v) || v < 0.0f) { print_usage(); return 2; }
                calib_cfg.alpha = v;
            }
            else if (a == "--calib-min-hits" && i + 1 < argc) {
                char* end = nullptr;
                const double v = std::strtod(argv[++i], &end);
                if (!end || *end != '\0' || !std::isfinite(v) || v < 0.0) { print_usage(); return 2; }
                calib_cfg.min_hits = v;
            }
            else if (a == "--calib-device" && i + 1 < argc) calib_cfg.device = argv[++i];
            else if (a == "--calib-out" && i + 1 < argc) calib_cfg.out_dir = argv[++i];
            else { print_usage(); return 2; }
        }
    }

    if (quant_mode == "int3-g32") quant_mode = "int3_g32";
    if (quant_mode == "int3-g64") quant_mode = "int3_g64";
    const bool quant_mode_int3 = (quant_mode == "int3" || quant_mode == "int3_g32" || quant_mode == "int3_g64");
    if (quant_mode != "none" && quant_mode != "int4" && quant_mode != "int8" &&
        quant_mode != "auto" && !quant_mode_int3) {
        std::fprintf(stderr, "[loom_pack] --quant must be 'auto', 'none', 'int4', 'int8', 'int3', 'int3_g32', or 'int3_g64'\n");
        return 2;
    }
    if (quant_mode_int3) {
        qa.l3_mode = true;
        if (quant_mode == "int3_g64") qa.l3_group_size = 64u;
        else if (quant_mode == "int3_g32") qa.l3_group_size = 32u;
        else qa.l3_group_size = (qa.group_size == 64u) ? 64u : 32u;
    }
    auto valid_dtype_arg = [](const std::string& s) {
        return s == "auto" || s == "int4" || s == "int8" || s == "bf16";
    };
    if (!valid_dtype_arg(attn_dtype_arg) || !valid_dtype_arg(dense_dtype_arg) ||
        !valid_dtype_arg(lm_head_dtype_arg)) {
        std::fprintf(stderr, "[loom_pack] dtype flags must be auto|int4|int8|bf16\n");
        return 2;
    }
    auto valid_component_quant = [](const std::string& s) {
        return s == "none" || s == "bf16" || s == "int8" || s == "int4" || s == "auto";
    };
    if (!valid_component_quant(vision_quant_arg) || !valid_component_quant(audio_quant_arg) ||
        !valid_component_quant(text_quant_arg)) {
        std::fprintf(stderr, "[loom_pack] --vision-quant/--audio-quant/--text-quant must be none|bf16|int8|int4|auto\n");
        return 2;
    }
    if (qa.rot_block != 0u && qa.rot_block != 128u) {
        std::fprintf(stderr, "[loom_pack] --rot-block must be 0 or 128\n");
        return 2;
    }
    if (qa.qmin != -8 && qa.qmin != -7) {
        std::fprintf(stderr, "[loom_pack] --qmin must be -8 or -7\n");
        return 2;
    }
    qa.align = tensor_align;

    const bool want_calib = !calib_cfg.calib_text_path.empty() || !calib_cfg.calib_ids_arg.empty();
    const bool split_mode = !model_out.empty() || !vision_out.empty() || !audio_out.empty();
    const bool calib_only = want_calib && !calib_cfg.out_dir.empty() && out_path.empty() && !split_mode;
    if (model_dir.empty() || (out_path.empty() && !split_mode && !calib_only)) {
        print_usage();
        return 2;
    }
    if (!calib_cfg.out_dir.empty() && !want_calib) {
        std::fprintf(stderr, "[loom_pack] --calib-out requires --calibrate or --calib-ids\n");
        return 2;
    }
    if (split_mode && want_calib) {
        std::fprintf(stderr, "[loom_pack] --calibrate is not supported with split packing\n");
        return 2;
    }
    if (split_mode && !out_path.empty()) {
        std::fprintf(stderr, "[loom_pack] --out cannot be combined with --model/--vision/--audio\n");
        return 2;
    }
    if (skip_vision && split_mode) {
        std::fprintf(stderr, "[loom_pack] --skip-vision cannot be combined with split packing\n");
        return 2;
    }
    if (split_mode && (quant_mode != "auto" && quant_mode != "none")) {
        std::fprintf(stderr, "[loom_pack] split packing text backbone is dense BF16; use --vision-quant/--audio-quant for companions\n");
        return 2;
    }
    if (split_mode && (attn_dtype_arg != "auto" || dense_dtype_arg != "auto" ||
                       lm_head_dtype_arg != "auto" || qa.quant_lm_head ||
                       !qa.quant_rules_path.empty())) {
        std::fprintf(stderr, "[loom_pack] split packing does not accept global dtype flags or --quant-rules yet; use --vision-quant/--audio-quant\n");
        return 2;
    }
    if (tensor_align < 256u || !is_pow2(tensor_align)) {
        std::fprintf(stderr, "[loom_pack] --align must be power of two >= 256\n");
        return 2;
    }

    const bool out_is_vloom = ends_with(out_path, ".vloom");
    const bool out_is_aloom = ends_with(out_path, ".aloom");
    if (role.empty()) role = out_is_vloom ? "vision" : (out_is_aloom ? "audio" : "all");
    const bool is_vision_role = (role == "vision" || role == "projector" || out_is_vloom);
    const bool is_audio_role = (role == "audio" || out_is_aloom);
    const bool is_companion = (!companion_of.empty() || is_vision_role || is_audio_role ||
                               role == "draft" || role == "adapter");

    std::vector<std::string> companions;
    if (!companions_csv.empty()) {
        companions = split_csv(companions_csv);
        for (const auto& c : companions) {
            if (!loom_is_safe_companion_name(c)) {
                std::fprintf(stderr, "[loom_pack] unsafe companion filename: %s\n", c.c_str());
                return 2;
            }
        }
    }

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Scan safetensors headers (CPU-only, zero GPU).
    std::vector<SafetensorsFileEntry> st_entries;
    {
        Status st = Status::ok();
        if (!input_file.empty()) {
            fs::path in_path = fs::path(input_file);
            if (!in_path.is_absolute()) in_path = fs::path(model_dir) / in_path;
            st = SafetensorsLoader::scan_file(in_path.string(), st_entries);
        } else {
            st = SafetensorsLoader::scan_dir(model_dir, st_entries);
        }
        if (!st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 1;
        }
    }
    std::sort(st_entries.begin(), st_entries.end(),
              [](const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) {
                  return a.name < b.name;
              });
    if (skip_vision) {
        const size_t before = st_entries.size();
        st_entries.erase(std::remove_if(st_entries.begin(), st_entries.end(),
                                        [](const SafetensorsFileEntry& fe) {
                                            return split_is_vision_name(fe.name);
                                        }),
                         st_entries.end());
        std::fprintf(stderr, "[loom_pack] --skip-vision: excluded %zu vision/projector tensors (%zu remaining)\n",
                     before - st_entries.size(), st_entries.size());
    }

    if (split_mode) {
        return run_split_pack(model_dir, st_entries, model_out, vision_out, audio_out,
                              model_name, companion_of, uuid_arg, created_by_arg,
                              embed_tokenizer, do_crc, tensor_align, qa,
                              vision_quant_arg, audio_quant_arg, text_quant_arg);
    }

    // 2. Load ModelConfig if present (required for non-companion text/all packs).
    ModelConfig cfg;
    bool has_cfg = false;
    const fs::path cfg_path = fs::path(model_dir) / "config.json";
    if (fs::exists(cfg_path)) {
        if (Status st = ModelConfig::load_json(cfg_path.string(), cfg); st) {
            has_cfg = true;
        } else if (!is_companion) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 1;
        }
    } else if (!is_companion) {
        std::fprintf(stderr, "[loom_pack] missing config.json in %s\n", model_dir.c_str());
        return 1;
    }

    // Parse the raw config JSON for optional architecture fields + generic DSpark draft metadata.
    io_internal::JsonValue cfg_root;
    bool have_cfg_root = false;
    if (fs::exists(cfg_path)) {
        std::string ctext;
        if (io_internal::read_file_text(cfg_path.string(), ctext, 4u * 1024u * 1024u)) {
            if (Status st = io_internal::JsonParser(ctext).parse(cfg_root); st && cfg_root.is_object()) {
                have_cfg_root = true;
            }
        }
    }
    const io_internal::JsonObject* raw_cfg = nullptr;
    const io_internal::JsonObject* text_cfg_obj = nullptr;
    if (have_cfg_root) {
        raw_cfg = &std::get<io_internal::JsonObject>(cfg_root.v);
        auto tit = raw_cfg->find("text_config");
        if (tit != raw_cfg->end() && tit->second.is_object()) {
            text_cfg_obj = &std::get<io_internal::JsonObject>(tit->second.v);
        }
    }
    auto raw_find = [&](const char* key) -> const io_internal::JsonValue* {
        if (!raw_cfg) return nullptr;
        auto it = raw_cfg->find(key);
        if (it != raw_cfg->end()) return &it->second;
        if (text_cfg_obj) {
            auto tit = text_cfg_obj->find(key);
            if (tit != text_cfg_obj->end()) return &tit->second;
        }
        return nullptr;
    };
    auto raw_to_i64 = [](const io_internal::JsonValue& v, int64_t& out) -> bool {
        if (v.is_number()) {
            out = static_cast<int64_t>(std::get<double>(v.v));
            return true;
        }
        if (v.is_bool()) {
            out = std::get<bool>(v.v) ? 1 : 0;
            return true;
        }
        return false;
    };
    auto raw_i64 = [&](const char* key, int64_t fallback) -> int64_t {
        const auto* v = raw_find(key);
        int64_t out = fallback;
        if (v && raw_to_i64(*v, out)) return out;
        return fallback;
    };
    auto raw_f64 = [&](const char* key, double fallback) -> double {
        const auto* v = raw_find(key);
        if (v && v->is_number()) return std::get<double>(v->v);
        return fallback;
    };
    auto raw_str = [&](const char* key, const std::string& fallback) -> std::string {
        const auto* v = raw_find(key);
        if (v && v->is_string()) return std::get<std::string>(v->v);
        return fallback;
    };
    auto raw_bool = [&](const char* key, bool fallback) -> bool {
        const auto* v = raw_find(key);
        if (!v) return fallback;
        if (v->is_bool()) return std::get<bool>(v->v);
        if (v->is_number()) return std::get<double>(v->v) != 0.0;
        if (v->is_string()) return !std::get<std::string>(v->v).empty();
        if (v->is_null()) return false;
        return true;
    };
    // Detect block-scaled FP8 source checkpoints (e.g. Qwen3-4B-Thinking-2507-FP8).
    if (raw_cfg) {
        auto qcit = raw_cfg->find("quantization_config");
        if (qcit != raw_cfg->end() && qcit->second.is_object()) {
            const auto& qobj = std::get<io_internal::JsonObject>(qcit->second.v);
            bool is_fp8 = false;
            auto qit = qobj.find("quant_method");
            if (qit != qobj.end() && qit->second.is_string()) {
                const auto& qm = std::get<std::string>(qit->second.v);
                is_fp8 = (qm == "fp8" || qm == "block-fp8");
            }
            auto fit = qobj.find("fmt");
            if (fit != qobj.end() && fit->second.is_string()) {
                const auto& fmt = std::get<std::string>(fit->second.v);
                if (fmt.rfind("e4m3", 0) == 0) is_fp8 = true;
            }
            if (is_fp8) {
                qa.convert_dense_to_bf16 = true;
                auto bsz = qobj.find("weight_block_size");
                if (bsz != qobj.end() && bsz->second.is_array()) {
                    const auto& arr = std::get<io_internal::JsonArray>(bsz->second.v);
                    if (arr.size() >= 2u && arr[0].is_number() && arr[1].is_number()) {
                        const int64_t bn = static_cast<int64_t>(std::get<double>(arr[0].v));
                        const int64_t bk = static_cast<int64_t>(std::get<double>(arr[1].v));
                        if (bn > 0 && bk > 0) {
                            qa.fp8_block_n = static_cast<uint32_t>(bn);
                            qa.fp8_block_k = static_cast<uint32_t>(bk);
                        }
                    }
                }
            }
        }
    }
    DraftInfo draft_info;
    if (have_cfg_root) {
        const auto& root_obj = std::get<io_internal::JsonObject>(cfg_root.v);
        const io_internal::JsonObject* draft_obj = &root_obj;
        if (role == "draft") {
            auto mit = root_obj.find("mtp_config");
            if (mit != root_obj.end() && mit->second.is_object()) {
                draft_obj = &std::get<io_internal::JsonObject>(mit->second.v);
            }
        }
        (void)parse_draft_info(*draft_obj, draft_info);
        if (draft_info.is_dspark) {
            if (draft_info.vocab_size == 0) {
                auto tit = root_obj.find("text_config");
                if (tit != root_obj.end() && tit->second.is_object()) {
                    const auto& tc = std::get<io_internal::JsonObject>(tit->second.v);
                    auto vit = tc.find("vocab_size");
                    if (vit != tc.end() && vit->second.is_number()) {
                        draft_info.vocab_size = static_cast<uint32_t>(std::get<double>(vit->second.v));
                    }
                }
            }
            if (draft_info.vocab_size == 0) {
                auto vit = root_obj.find("vocab_size");
                if (vit != root_obj.end() && vit->second.is_number()) {
                    draft_info.vocab_size = static_cast<uint32_t>(std::get<double>(vit->second.v));
                }
            }
            if (draft_info.draft_vocab_size == 0) draft_info.draft_vocab_size = draft_info.vocab_size;
            if (draft_info.arch.empty()) {
                auto mtit = root_obj.find("model_type");
                if (mtit != root_obj.end() && mtit->second.is_string()) {
                    draft_info.arch = std::get<std::string>(mtit->second.v) + "_mtp";
                } else {
                    draft_info.arch = "mtp";
                }
            }
        }
    }
    if (draft_info.is_dspark && !draft_info.target_layer_ids.empty()) {
        static const char* const kFcCandidates[] = {
            "fc.weight", "model.fc.weight", "encoder.fc.weight", "model.encoder.fc.weight",
        };
        for (const char* cand : kFcCandidates) {
            bool found = false;
            for (const SafetensorsFileEntry& fe : st_entries) {
                if (fe.name == cand) { found = true; break; }
            }
            if (found) {
                draft_info.fc_tensor = cand;
                draft_info.fc_split = static_cast<uint32_t>(draft_info.target_layer_ids.size());
                break;
            }
        }
    }
    const bool draft_mode = (role == "draft") || draft_info.is_dspark;
    const bool any_new_dtype_flag = (attn_dtype_arg != "auto" || dense_dtype_arg != "auto" ||
                                     lm_head_dtype_arg != "auto" || !qa.quant_rules_path.empty());
    if (is_companion && !quant_mode_given && !any_new_dtype_flag && !qa.quant_lm_head) {
        // Preserve legacy dense default for vision/audio/adapter/companion packs.
        quant_mode = "none";
    }
    if (!qa.quant_rules_path.empty()) {
        if (draft_mode) {
            std::fprintf(stderr, "[loom_pack] --quant-rules is not supported in draft/DSpark mode\n");
            return 2;
        }
        if (quant_mode == "none") {
            std::fprintf(stderr, "[loom_pack] --quant-rules cannot be combined with --quant none\n");
            return 2;
        }
        if (Status st = load_quant_rules(qa.quant_rules_path, qa.quant_rules); !st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 2;
        }
    }
    qa.draft_mode = draft_mode;
    qa.draft_markov_head_type = draft_mode ? draft_info.markov_head_type : std::string();
    qa.fc_tensor = draft_info.fc_tensor;
    qa.fc_split = draft_info.fc_split;
    bool python_mode = false;
    bool quant_i8 = false;
    bool quantize = false;
    if (draft_mode) {
        if (quant_mode != "int4" && quant_mode != "int8") {
            std::fprintf(stderr, "[loom_pack] draft/DSpark packing requires --quant int4 or int8\n");
            return 2;
        }
        quant_i8 = quant_mode == "int8";
        quantize = true;
        qa.int8_mode = quant_i8;
    } else if (quant_mode == "none") {
        quantize = false;
        python_mode = false;
        qa.int8_mode = false;
    } else {
        if (!has_cfg) {
            std::fprintf(stderr, "[loom_pack] config.json is required for mixed precision packing\n");
            return 1;
        }
        python_mode = true;
        quantize = true;
        qa.int8_mode = false;
        const std::string model_type = raw_str("model_type", "llama");
        qa.is_zaya = (model_type == "zaya");
        qa.is_dory2 = (model_type == "dory2");
        int64_t num_experts_cfg = 0;
        bool is_moe_model = false;
        if (const auto* v = raw_find("n_routed_experts")) {
            is_moe_model = raw_to_i64(*v, num_experts_cfg) && num_experts_cfg > 0;
        } else if (const auto* v2 = raw_find("num_experts")) {
            is_moe_model = raw_to_i64(*v2, num_experts_cfg) && num_experts_cfg > 0;
        }
        auto resolve_eff = [&](const std::string& arg, const std::string& auto_val) -> std::string {
            if (arg != "auto") return arg;
            if (quant_mode_int3) return "int3";
            if (quant_mode == "int4") return "int4";
            if (quant_mode == "int8") return "int8";
            return auto_val;
        };
        const std::string auto_layer_dtype = (is_moe_model || qa.is_dory2) ? "int8" : "int4";
        qa.attn_dtype = resolve_eff(attn_dtype_arg, auto_layer_dtype);
        qa.dense_dtype = resolve_eff(dense_dtype_arg, auto_layer_dtype);
        if (lm_head_dtype_arg != "auto") {
            qa.lm_head_dtype = lm_head_dtype_arg;
        } else if (model_type == "zaya" || model_type == "lfm2_moe" || qa.is_dory2) {
            qa.lm_head_dtype = "int8";
        } else if (quant_mode_int3) {
            qa.lm_head_dtype = qa.quant_lm_head ? "int8" : "bf16";
        } else if (quant_mode == "int4") {
            qa.lm_head_dtype = qa.quant_lm_head ? "int4" : "bf16";
        } else if (quant_mode == "int8") {
            qa.lm_head_dtype = qa.quant_lm_head ? "int8" : "bf16";
        } else {
            qa.lm_head_dtype = qa.quant_lm_head ? "int4" : "bf16";
        }
        qa.quant_lm_head = qa.lm_head_dtype != "bf16";
        if (const auto* sf = raw_find("single_forward"); sf && sf->is_object()) {
            qa.zaya_single_forward = true;
            const auto& sfobj = std::get<io_internal::JsonObject>(sf->v);
            auto sf_i64 = [&](const char* key, int64_t fb) -> int64_t {
                auto it = sfobj.find(key);
                if (it == sfobj.end()) return fb;
                int64_t v = fb;
                return raw_to_i64(it->second, v) ? v : fb;
            };
            auto sf_f64 = [&](const char* key, double fb) -> double {
                auto it = sfobj.find(key);
                if (it != sfobj.end() && it->second.is_number()) return std::get<double>(it->second.v);
                return fb;
            };
            qa.zaya_sf_markov_rank = static_cast<uint32_t>(sf_i64("markov_rank", 256));
            qa.zaya_sf_block_size = static_cast<uint32_t>(sf_i64("block_size", 16));
            qa.zaya_sf_mask_token_id = static_cast<uint32_t>(sf_i64("mask_token_id", 4));
            qa.zaya_sf_draft_steps = static_cast<uint32_t>(sf_i64("num_speculative_tokens", 7));
            qa.zaya_sf_temperature_scale = sf_f64("draft_temperature_scale", 0.6);
            if (qa.zaya_sf_markov_rank == 0 || qa.zaya_sf_block_size == 0 || qa.zaya_sf_draft_steps == 0) {
                std::fprintf(stderr, "[loom_pack] single_forward config has non-positive block/rank/steps\n");
                return 1;
            }
        }
        if (qa.is_zaya && !qa.zaya_single_forward) {
            st_entries.erase(std::remove_if(st_entries.begin(), st_entries.end(),
                                            [](const SafetensorsFileEntry& fe) {
                                                return fe.name.rfind("diffusion_", 0) == 0;
                                            }),
                             st_entries.end());
        }
    }
    qa.python_mode = python_mode;
    // Legacy metadata / planning branches use these flags.
    qa.int8_mode = qa.int8_mode && draft_mode;

    if (want_calib) {
        if (!has_cfg) {
            std::fprintf(stderr, "[loom_pack] config.json is required for --calibrate\n");
            return 1;
        }
        calib_cfg.model_dir = model_dir;
        calib_cfg.default_group_size = (qa.group_size == 64u) ? 64u : 32u;
        calib_cfg.default_rot_block = qa.rot_block;
        calib_cfg.default_rot_seed = qa.rot_seed;
        if (const auto* v = raw_find("num_experts")) {
            int64_t iv = 0;
            if (raw_to_i64(*v, iv) && iv > 0) cfg.num_experts = static_cast<uint32_t>(iv);
        } else if (const auto* v2 = raw_find("n_routed_experts")) {
            int64_t iv = 0;
            if (raw_to_i64(*v2, iv) && iv > 0) cfg.num_experts = static_cast<uint32_t>(iv);
        }
        if (const auto* v = raw_find("num_experts_per_tok")) {
            int64_t iv = 0;
            if (raw_to_i64(*v, iv) && iv > 0) cfg.num_experts_per_tok = static_cast<uint32_t>(iv);
        }
        std::unordered_map<std::string, const SafetensorsFileEntry*> st_by_name;
        st_by_name.reserve(st_entries.size() * 2u);
        for (const auto& fe : st_entries) st_by_name.emplace(fe.name, &fe);
        std::vector<CalibTensorRef> crefs;
        crefs.reserve(st_entries.size());
        for (const auto& fe : st_entries) {
            CalibTensorRef cr;
            cr.name = fe.name;
            cr.shard_path = fe.shard_path;
            cr.file_offset = fe.file_offset;
            cr.byte_size = fe.byte_size;
            cr.dtype = fe.desc.dtype;
            cr.shape = tensor_shape(fe.desc);
            if (fe.desc.dtype == DType::FP8_E4M3 && cr.shape.size() == 2u) {
                auto sit = st_by_name.find(fe.name + "_scale_inv");
                if (sit == st_by_name.end() && fe.name.size() > 7 &&
                    fe.name.compare(fe.name.size() - 7, 7, ".weight") == 0) {
                    sit = st_by_name.find(fe.name.substr(0, fe.name.size() - 7) + ".weight_scale");
                }
                if (sit != st_by_name.end()) {
                    const SafetensorsFileEntry* sc = sit->second;
                    const std::vector<int64_t> sshp = tensor_shape(sc->desc);
                    if (sshp.size() == 2u && sshp[0] > 0 && sshp[1] > 0) {
                        cr.has_fp8_scale = true;
                        cr.fp8_scale_shard = sc->shard_path;
                        cr.fp8_scale_offset = sc->file_offset;
                        cr.fp8_scale_bytes = sc->byte_size;
                        cr.fp8_scale_dtype = sc->desc.dtype;
                        cr.fp8_scale_rows = sshp[0];
                        cr.fp8_scale_cols = sshp[1];
                        cr.fp8_block_n = (cr.shape[0] + sshp[0] - 1) / sshp[0];
                        cr.fp8_block_k = (cr.shape[1] + sshp[1] - 1) / sshp[1];
                    }
                }
            }
            crefs.push_back(std::move(cr));
        }
        CalibResult cres;
        if (Status st = calibrate_model_smooth(calib_cfg, cfg, crefs, cres); !st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 1;
        }
        qa.calib_smooth = std::move(cres.smooth_by_tensor);
        if (calib_only) {
            return 0;
        }
    }

    // 3. Build META section.
    std::vector<std::pair<std::string, LoomMetaValue>> meta;
    std::vector<int64_t> py_eos_list;
    if (python_mode) {
        const std::string name = !model_name.empty() ? model_name : fs::path(model_dir).filename().string();
        meta.emplace_back("model.name", LoomMetaValue::make_string(name));
        meta.emplace_back("model.arch", LoomMetaValue::make_string(raw_str("model_type", "llama")));
        meta.emplace_back("model.dtype", LoomMetaValue::make_string("bf16"));
        bool rules_all_l3 = !qa.quant_rules.empty();
        for (const QuantRule& r : qa.quant_rules) {
            if (r.dtype != QuantRuleDtype::Lloyd3nz) { rules_all_l3 = false; break; }
        }
        uint32_t l3_codec_g = qa.l3_group_size;
        if (rules_all_l3 && !quant_mode_int3) {
            for (const QuantRule& r : qa.quant_rules) {
                if (r.has_group_size) { l3_codec_g = r.group_size; break; }
            }
        }
        const std::string codec_tag =
            (quant_mode_int3 || rules_all_l3)
                ? ("int3_g" + std::to_string(l3_codec_g) + "_fp8")
                : ((qa.is_dory2 && qa.attn_dtype == "int8" && qa.dense_dtype == "int8")
                       ? "int8_sym_pc_fp16"
                       : (qa.group_size == 0u
                              ? "int4_sym_pc_fp16"
                              : ("int4_sym_g" + std::to_string(qa.group_size) + "_fp16")));
        meta.emplace_back("model.quant_codec", LoomMetaValue::make_string(codec_tag));
        meta.emplace_back("model.quant_attn_dtype", LoomMetaValue::make_string(qa.attn_dtype));
        meta.emplace_back("model.quant_dense_dtype", LoomMetaValue::make_string(qa.dense_dtype));
        meta.emplace_back("model.quant_rot_block", LoomMetaValue::make_u64(qa.rot_block));
        meta.emplace_back("model.quant_rot_seed", LoomMetaValue::make_u64(qa.rot_seed));
        if (!qa.quant_rules.empty()) {
            meta.emplace_back("model.quant_rules_count",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(qa.quant_rules.size())));
        }
        std::vector<int64_t> eos_list;
        if (const auto* eosv = raw_find("eos_token_id")) {
            if (eosv->is_number()) {
                int64_t ev = 0;
                raw_to_i64(*eosv, ev);
                eos_list.push_back(ev);
            } else if (eosv->is_array()) {
                for (const auto& elem : std::get<io_internal::JsonArray>(eosv->v)) {
                    if (elem.is_number()) {
                        int64_t ev = 0;
                        raw_to_i64(elem, ev);
                        eos_list.push_back(ev);
                    }
                }
            }
        } else {
            eos_list.push_back(1);
        }
        // Dory2 lists an additional EOS (2 = </s>) in generation_config.json.
        if (qa.is_dory2) {
            const fs::path gen_path = fs::path(model_dir) / "generation_config.json";
            std::string gtext;
            io_internal::JsonValue groot;
            if (io_internal::read_file_text(gen_path.string(), gtext, 4u * 1024u * 1024u) &&
                io_internal::JsonParser(gtext).parse(groot).is_ok() && groot.is_object()) {
                if (const auto* gev = json_find(std::get<io_internal::JsonObject>(groot.v), "eos_token_id")) {
                    auto append_gen_eos = [&](const io_internal::JsonValue& e) {
                        if (!e.is_number()) return;
                        int64_t ev = 0;
                        raw_to_i64(e, ev);
                        if (std::find(eos_list.begin(), eos_list.end(), ev) == eos_list.end()) {
                            eos_list.push_back(ev);
                        }
                    };
                    if (gev->is_array()) {
                        for (const auto& e : std::get<io_internal::JsonArray>(gev->v)) append_gen_eos(e);
                    } else {
                        append_gen_eos(*gev);
                    }
                }
            }
        }
        if (eos_list.empty()) {
            std::fprintf(stderr, "[loom_pack] config.json eos_token_id list is empty\n");
            return 1;
        }
        py_eos_list = eos_list;
        double rope_theta = 10000.0;
        if (const auto* rv = raw_find("rope_theta"); rv && rv->is_number()) {
            rope_theta = std::get<double>(rv->v);
        } else if (const auto* rp = raw_find("rope_parameters"); rp && rp->is_object()) {
            const auto& ro = std::get<io_internal::JsonObject>(rp->v);
            auto it = ro.find("rope_theta");
            if (it != ro.end() && it->second.is_number()) rope_theta = std::get<double>(it->second.v);
        }
        const int64_t hidden_size = raw_i64("hidden_size", cfg.hidden_size);
        const int64_t num_layers = raw_i64("num_hidden_layers", cfg.num_hidden_layers);
        const int64_t num_heads = raw_i64("num_attention_heads", cfg.num_attention_heads);
        const int64_t num_kv_heads = raw_i64("num_key_value_heads", num_heads);
        const int64_t head_dim = raw_find("head_dim")
                                     ? raw_i64("head_dim", cfg.head_dim)
                                     : (num_heads > 0 ? hidden_size / num_heads : cfg.head_dim);
        double rms_eps = 1e-6;
        if (const auto* ev = raw_find("rms_norm_eps"); ev && ev->is_number()) {
            rms_eps = std::get<double>(ev->v);
        } else if (const auto* nv = raw_find("norm_eps"); nv && nv->is_number()) {
            rms_eps = std::get<double>(nv->v);
        }
        meta.emplace_back("model.context_length", LoomMetaValue::make_u64(
                                                     static_cast<uint64_t>(raw_i64("max_position_embeddings", 4096))));
        meta.emplace_back("model.hidden_size", LoomMetaValue::make_u64(static_cast<uint64_t>(hidden_size)));
        meta.emplace_back("model.intermediate_size", LoomMetaValue::make_u64(
                                                         static_cast<uint64_t>(raw_i64("intermediate_size", 0))));
        meta.emplace_back("model.num_layers", LoomMetaValue::make_u64(static_cast<uint64_t>(num_layers)));
        meta.emplace_back("model.num_attention_heads", LoomMetaValue::make_u64(static_cast<uint64_t>(num_heads)));
        meta.emplace_back("model.num_kv_heads", LoomMetaValue::make_u64(static_cast<uint64_t>(num_kv_heads)));
        meta.emplace_back("model.head_dim", LoomMetaValue::make_u64(static_cast<uint64_t>(head_dim)));
        meta.emplace_back("model.rms_norm_eps", LoomMetaValue::make_f64(rms_eps));
        meta.emplace_back("model.rope_theta", LoomMetaValue::make_f64(rope_theta));
        meta.emplace_back("model.vocab_size", LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("vocab_size", cfg.vocab_size))));
        meta.emplace_back("model.tie_word_embeddings", LoomMetaValue::make_bool(raw_bool("tie_word_embeddings", false)));
        meta.emplace_back("model.bos_token_id", LoomMetaValue::make_u64(
                                                    static_cast<uint64_t>(raw_i64("bos_token_id", 0))));
        std::vector<uint64_t> eos_u64;
        for (int64_t e : eos_list) eos_u64.push_back(static_cast<uint64_t>(e));
        meta.emplace_back("model.eos_token_ids", LoomMetaValue::make_u64_array(eos_u64));
        meta.emplace_back("split.role", LoomMetaValue::make_string(role));
        meta.emplace_back("split.index", LoomMetaValue::make_u64(0));
        meta.emplace_back("split.count", LoomMetaValue::make_u64(1));
        meta.emplace_back("build.source_format", LoomMetaValue::make_string("safetensors"));
        meta.emplace_back("build.created_by",
                          LoomMetaValue::make_string(created_by_arg.empty() ? "loom_pack 0.2" : created_by_arg));
        if (raw_find("use_gated_attention")) {
            meta.emplace_back("model.use_gated_attention", LoomMetaValue::make_bool(raw_bool("use_gated_attention", false)));
        }
        const char* ne_key = raw_find("n_routed_experts") ? "n_routed_experts" : (raw_find("num_experts") ? "num_experts" : nullptr);
        if (ne_key) {
            const auto* v = raw_find(ne_key);
            int64_t iv = 0;
            if (v && !v->is_null() && raw_to_i64(*v, iv)) {
                meta.emplace_back("model.num_experts", LoomMetaValue::make_u64(static_cast<uint64_t>(iv)));
            }
        }
        if (const auto* v = raw_find("num_experts_per_tok")) {
            int64_t iv = 0;
            if (raw_to_i64(*v, iv)) meta.emplace_back("model.num_experts_per_tok", LoomMetaValue::make_u64(static_cast<uint64_t>(iv)));
        }
        if (const auto* v = raw_find("moe_intermediate_size")) {
            int64_t iv = 0;
            if (raw_to_i64(*v, iv)) meta.emplace_back("model.moe_intermediate_size", LoomMetaValue::make_u64(static_cast<uint64_t>(iv)));
        }
        if (const auto* v = raw_find("n_shared_experts")) {
            int64_t iv = 0;
            if (raw_to_i64(*v, iv)) meta.emplace_back("model.n_shared_experts", LoomMetaValue::make_u64(static_cast<uint64_t>(iv)));
        }
        const auto* fd_v = raw_find("first_k_dense_replace");
        if (!fd_v) fd_v = raw_find("num_dense_layers");
        if (fd_v) {
            int64_t iv = 0;
            if (!fd_v->is_null() && raw_to_i64(*fd_v, iv)) {
                meta.emplace_back("model.first_k_dense_replace", LoomMetaValue::make_u64(static_cast<uint64_t>(iv)));
            }
        }
        if (const auto* v = raw_find("routed_scaling_factor"); v && v->is_number()) {
            meta.emplace_back("model.routed_scaling_factor", LoomMetaValue::make_f64(std::get<double>(v->v)));
        }
        if (const auto* v = raw_find("norm_topk_prob"); v && v->is_bool()) {
            meta.emplace_back("model.norm_topk_prob", LoomMetaValue::make_bool(std::get<bool>(v->v)));
        }
        if (const auto* v = raw_find("scoring_func")) {
            if (v->is_string()) {
                meta.emplace_back("model.router_score_fn", LoomMetaValue::make_string(std::get<std::string>(v->v)));
            }
        }
        if (const auto* v = raw_find("use_expert_bias"); v && v->is_bool()) {
            meta.emplace_back("model.use_expert_bias", LoomMetaValue::make_bool(std::get<bool>(v->v)));
        }
        if (raw_str("model_type", "llama") == "lfm2_moe") {
            if (raw_cfg) add_json_str_array_meta(*raw_cfg, "layer_types", "model.layer_types", meta);
            if (const auto* v = raw_find("conv_L_cache"); v && v->is_number()) {
                meta.emplace_back("model.conv_L_cache", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
            }
            if (const auto* v = raw_find("conv_bias"); v && v->is_bool()) {
                meta.emplace_back("model.conv_bias", LoomMetaValue::make_bool(std::get<bool>(v->v)));
            }
            if (const auto* v = raw_find("use_sandwich_norm"); v && v->is_bool()) {
                meta.emplace_back("model.use_sandwich_norm", LoomMetaValue::make_bool(std::get<bool>(v->v)));
            }
            if (const auto* v = raw_find("sliding_window"); v && v->is_number()) {
                meta.emplace_back("model.sliding_window_size", LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
            }
        }
        if (raw_str("model_type", "llama") == "zaya") {
            const double partial_v = raw_f64("partial_rotary_factor", 1.0);
            const int64_t rot_v = (partial_v > 0.0 && partial_v < 1.0)
                                      ? static_cast<int64_t>(static_cast<double>(head_dim) * partial_v + 0.5)
                                      : head_dim;
            meta.emplace_back("model.cca_time0", LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("cca_time0", 2))));
            meta.emplace_back("model.cca_time1", LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("cca_time1", 2))));
            meta.emplace_back("model.router_hidden_size", LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("router_hidden_size", 256))));
            meta.emplace_back("model.partial_rotary_factor", LoomMetaValue::make_f64(partial_v));
            meta.emplace_back("model.rotary_dim", LoomMetaValue::make_u64(static_cast<uint64_t>(rot_v)));
            if (qa.zaya_single_forward) {
                meta.emplace_back("draft.single_forward", LoomMetaValue::make_bool(true));
                meta.emplace_back("draft.block_size", LoomMetaValue::make_u64(qa.zaya_sf_block_size));
                meta.emplace_back("draft.draft_steps", LoomMetaValue::make_u64(qa.zaya_sf_draft_steps));
                meta.emplace_back("draft.markov_rank", LoomMetaValue::make_u64(qa.zaya_sf_markov_rank));
                meta.emplace_back("draft.mask_token_id", LoomMetaValue::make_u64(qa.zaya_sf_mask_token_id));
                meta.emplace_back("draft.vocab_size", LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("vocab_size", cfg.vocab_size))));
                meta.emplace_back("draft.temperature_scale", LoomMetaValue::make_f64(qa.zaya_sf_temperature_scale));
            }
        }
        if (raw_str("model_type", "llama") == "muse_glimmer") {
            if (text_cfg_obj) add_json_str_array_meta(*text_cfg_obj, "layer_types", "model.layer_types", meta);
            else if (raw_cfg) add_json_str_array_meta(*raw_cfg, "layer_types", "model.layer_types", meta);
            if (const auto* v = raw_find("sliding_window"); v && v->is_number()) {
                meta.emplace_back("model.sliding_window_size",
                                  LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
            }
            meta.emplace_back("model.post_norm_eps", LoomMetaValue::make_f64(raw_f64("post_norm_eps", 1e-8)));
            meta.emplace_back("model.qk_scale_factor", LoomMetaValue::make_f64(raw_f64("qk_scale_factor", 1.0)));
            meta.emplace_back("model.output_multiplier", LoomMetaValue::make_f64(raw_f64("output_multiplier", 1.0)));
            meta.emplace_back("model.final_logit_softcapping",
                              LoomMetaValue::make_f64(raw_f64("final_logit_softcapping", 0.0)));
            bool has_attn_gate = false;
            for (const auto& fe : st_entries) {
                if (ends_with(fe.name, ".self_attn.gate_proj.weight")) { has_attn_gate = true; break; }
            }
            if (!raw_find("use_gated_attention")) {
                meta.emplace_back("model.use_gated_attention", LoomMetaValue::make_bool(has_attn_gate));
            }
            meta.emplace_back("model.projector_hidden_size",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("projector_hidden_size", 0))));
            meta.emplace_back("model.out_hidden_size",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("out_hidden_size", 0))));
            if (const auto* v = raw_find("projector_hidden_act"); v && v->is_string()) {
                meta.emplace_back("model.projector_hidden_act", LoomMetaValue::make_string(std::get<std::string>(v->v)));
            }
            if (const auto* v = raw_find("image_token_id"); v && v->is_number()) {
                meta.emplace_back("model.image_token_id",
                                  LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
            }
            if (const auto* v = raw_find("video_token_id"); v && v->is_number()) {
                meta.emplace_back("model.video_token_id",
                                  LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
            }
            if (raw_cfg) {
                auto vit = raw_cfg->find("vision_config");
                if (vit != raw_cfg->end() && vit->second.is_object()) {
                    add_json_meta(std::get<io_internal::JsonObject>(vit->second.v), "vision.", meta);
                }
            }
        }
        if (qa.is_dory2) {
            if (raw_cfg) add_json_str_array_meta(*raw_cfg, "layer_types", "model.layer_types", meta);
            meta.emplace_back("model.n_input_layers",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("n_input_layers", 0))));
            meta.emplace_back("model.n_recurrent_layers",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("n_recurrent_layers", 0))));
            meta.emplace_back("model.n_output_layers",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("n_output_layers", 0))));
            meta.emplace_back("model.n_recurrent_loops",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("n_recurrent_loops", 1))));
            meta.emplace_back("model.loop_conditioning_hidden_size",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("loop_conditioning_hidden_size", 0))));
            meta.emplace_back("model.loop_conditioning_max_loops",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("loop_conditioning_max_loops", 4))));
            meta.emplace_back("model.loop_adapter_rank",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("loop_adapter_rank", 0))));
            meta.emplace_back("model.loop_input_mixing",
                              LoomMetaValue::make_bool(raw_bool("loop_input_mixing", false)));
            meta.emplace_back("model.linear_num_value_heads",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("linear_num_value_heads", 0))));
            meta.emplace_back("model.linear_value_head_dim",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("linear_value_head_dim", 0))));
            meta.emplace_back("model.linear_num_key_heads",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("linear_num_key_heads", 0))));
            meta.emplace_back("model.linear_key_head_dim",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("linear_key_head_dim", 0))));
            meta.emplace_back("model.linear_conv_kernel_dim",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("linear_conv_kernel_dim", 0))));
            meta.emplace_back("model.linear_num_householder",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(raw_i64("linear_num_householder", 0))));
            meta.emplace_back("model.no_rope", LoomMetaValue::make_bool(raw_bool("no_rope", true)));
            if (const auto* v = raw_find("recurrent_kv_cache_mode"); v && v->is_string()) {
                meta.emplace_back("model.recurrent_kv_cache_mode",
                                  LoomMetaValue::make_string(std::get<std::string>(v->v)));
            }
        } else if (const auto* v = raw_find("no_rope"); v && v->is_bool()) {
            meta.emplace_back("model.no_rope", LoomMetaValue::make_bool(std::get<bool>(v->v)));
        }
        if (!vision_config_path.empty()) {
            std::string vtxt;
            if (!io_internal::read_file_text(vision_config_path, vtxt, 4u * 1024u * 1024u)) {
                std::fprintf(stderr, "[loom_pack] failed reading --vision-config: %s\n", vision_config_path.c_str());
                return 1;
            }
            io_internal::JsonValue vroot;
            if (Status st = io_internal::JsonParser(vtxt).parse(vroot); !st || !vroot.is_object()) {
                std::fprintf(stderr, "[loom_pack] invalid --vision-config JSON\n");
                return 1;
            }
            add_json_meta(std::get<io_internal::JsonObject>(vroot.v), "vision.", meta);
        }
    } else if (!model_name.empty()) {
        meta.emplace_back("model.name", LoomMetaValue::make_string(model_name));
    } else if (has_cfg) {
        meta.emplace_back("model.name", LoomMetaValue::make_string(fs::path(model_dir).filename().string()));
    }
    if (!python_mode) {
    if (has_cfg && !is_companion) {
        const std::string legacy_arch = raw_str("model_type", cfg.model_type.empty() ? "llama" : cfg.model_type);
        meta.emplace_back("model.arch", LoomMetaValue::make_string(legacy_arch));
        if (legacy_arch == "muse_glimmer") {
            const io_internal::JsonObject* tcfg_obj = text_cfg_obj;
            if (tcfg_obj) add_json_str_array_meta(*tcfg_obj, "layer_types", "model.layer_types", meta);
            else if (raw_cfg) add_json_str_array_meta(*raw_cfg, "layer_types", "model.layer_types", meta);
            if (const auto* v = raw_find("sliding_window"); v && v->is_number()) {
                meta.emplace_back("model.sliding_window_size",
                                  LoomMetaValue::make_u64(static_cast<uint64_t>(std::get<double>(v->v))));
            }
            meta.emplace_back("model.post_norm_eps", LoomMetaValue::make_f64(raw_f64("post_norm_eps", 1e-8)));
            meta.emplace_back("model.qk_scale_factor", LoomMetaValue::make_f64(raw_f64("qk_scale_factor", 1.0)));
            meta.emplace_back("model.output_multiplier", LoomMetaValue::make_f64(raw_f64("output_multiplier", 1.0)));
            meta.emplace_back("model.final_logit_softcapping",
                              LoomMetaValue::make_f64(raw_f64("final_logit_softcapping", 0.0)));
            bool has_attn_gate = false;
            for (const auto& fe : st_entries) {
                if (ends_with(fe.name, ".self_attn.gate_proj.weight")) { has_attn_gate = true; break; }
            }
            if (!raw_find("use_gated_attention")) {
                meta.emplace_back("model.use_gated_attention", LoomMetaValue::make_bool(has_attn_gate));
            }
        }
    }
    if (has_cfg && !is_companion) {
        meta.emplace_back("model.dtype", LoomMetaValue::make_string(std::string(dtype_name(cfg.dtype))));
        if (quantize) {
            const std::string codec_tag =
                quant_i8 ? "int8_sym_pc_fp16"
                         : (qa.group_size == 0u ? "int4_sym_pc_fp16"
                                                : ("int4_sym_g" + std::to_string(qa.group_size) + "_fp16"));
            meta.emplace_back("model.quant_codec", LoomMetaValue::make_string(codec_tag));
            meta.emplace_back("model.quant_rot_block", LoomMetaValue::make_u64(qa.rot_block));
            meta.emplace_back("model.quant_rot_seed", LoomMetaValue::make_u64(qa.rot_seed));
        }
        meta.emplace_back("model.context_length", LoomMetaValue::make_u64(cfg.max_position_embeddings));
        meta.emplace_back("model.hidden_size", LoomMetaValue::make_u64(cfg.hidden_size));
        meta.emplace_back("model.intermediate_size", LoomMetaValue::make_u64(cfg.intermediate_size));
        meta.emplace_back("model.num_layers", LoomMetaValue::make_u64(cfg.num_hidden_layers));
        meta.emplace_back("model.num_attention_heads", LoomMetaValue::make_u64(cfg.num_attention_heads));
        meta.emplace_back("model.num_kv_heads", LoomMetaValue::make_u64(cfg.num_key_value_heads));
        meta.emplace_back("model.head_dim", LoomMetaValue::make_u64(cfg.head_dim));
        meta.emplace_back("model.rms_norm_eps", LoomMetaValue::make_f64(cfg.rms_norm_eps));
        meta.emplace_back("model.rope_theta", LoomMetaValue::make_f64(cfg.rope_theta));
        meta.emplace_back("model.vocab_size", LoomMetaValue::make_u64(cfg.vocab_size));
        meta.emplace_back("model.tie_word_embeddings", LoomMetaValue::make_bool(cfg.tie_word_embeddings));
        meta.emplace_back("model.bos_token_id", LoomMetaValue::make_u64(static_cast<uint64_t>(cfg.bos_token_id)));
        if (raw_str("model_type", "") == "muse_glimmer") {
            const fs::path gen_path = fs::path(model_dir) / "generation_config.json";
            std::string gtext;
            io_internal::JsonValue groot;
            if (io_internal::read_file_text(gen_path.string(), gtext, 4u * 1024u * 1024u) &&
                io_internal::JsonParser(gtext).parse(groot).is_ok() && groot.is_object()) {
                if (const auto* gev = json_find(std::get<io_internal::JsonObject>(groot.v), "eos_token_id")) {
                    auto add_eos = [&](const io_internal::JsonValue& e) {
                        if (!e.is_number()) return;
                        const int32_t ev = static_cast<int32_t>(std::get<double>(e.v));
                        if (std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), ev) ==
                            cfg.eos_token_ids.end()) {
                            cfg.eos_token_ids.push_back(ev);
                        }
                    };
                    if (gev->is_array()) {
                        for (const auto& e : std::get<io_internal::JsonArray>(gev->v)) add_eos(e);
                    } else {
                        add_eos(*gev);
                    }
                }
            }
        }
        std::vector<uint64_t> eos_u64;
        for (int32_t e : cfg.eos_token_ids) eos_u64.push_back(static_cast<uint64_t>(e));
        meta.emplace_back("model.eos_token_ids", LoomMetaValue::make_u64_array(eos_u64));
    } else if (quantize) {
        const std::string codec_tag =
            quant_i8 ? "int8_sym_pc_fp16"
                     : (qa.group_size == 0u ? "int4_sym_pc_fp16"
                                            : ("int4_sym_g" + std::to_string(qa.group_size) + "_fp16"));
        meta.emplace_back("model.quant_codec", LoomMetaValue::make_string(codec_tag));
        meta.emplace_back("model.quant_rot_block", LoomMetaValue::make_u64(qa.rot_block));
        meta.emplace_back("model.quant_rot_seed", LoomMetaValue::make_u64(qa.rot_seed));
        if (!qa.quant_rules.empty()) {
            meta.emplace_back("model.quant_rules_count",
                              LoomMetaValue::make_u64(static_cast<uint64_t>(qa.quant_rules.size())));
        }
    }

    if (!vision_config_path.empty()) {
        std::string vtxt;
        if (!io_internal::read_file_text(vision_config_path, vtxt, 4u * 1024u * 1024u)) {
            std::fprintf(stderr, "[loom_pack] failed reading --vision-config: %s\n", vision_config_path.c_str());
            return 1;
        }
        io_internal::JsonValue vroot;
        if (Status st = io_internal::JsonParser(vtxt).parse(vroot); !st || !vroot.is_object()) {
            std::fprintf(stderr, "[loom_pack] invalid --vision-config JSON\n");
            return 1;
        }
        add_json_meta(std::get<io_internal::JsonObject>(vroot.v), "vision.", meta);
    }

    meta.emplace_back("split.role", LoomMetaValue::make_string(role));
    meta.emplace_back("split.index", LoomMetaValue::make_u64(0));
    meta.emplace_back("split.count", LoomMetaValue::make_u64(1));

    if (!companion_of.empty()) {
        LoomContainer base;
        if (Status st = LoomContainer::open_file(companion_of, base); !st) {
            std::fprintf(stderr, "[loom_pack] failed opening --companion-of: %s\n", st.message.c_str());
            return 1;
        }
        meta.emplace_back("split.companion_uuid", LoomMetaValue::make_string(base.model_uuid_string()));
    }
    if (!companions.empty()) {
        meta.emplace_back("split.companions", LoomMetaValue::make_string_array(companions));
    }
    meta.emplace_back("build.source_format", LoomMetaValue::make_string("safetensors"));
    meta.emplace_back("build.created_by",
                      LoomMetaValue::make_string(!created_by_arg.empty()
                                                     ? created_by_arg
                                                     : (quantize ? "loom_pack 0.2" : "loom_pack 0.1")));
    if (draft_mode) {
        append_draft_meta(meta, draft_info);
    }

    if (quantize && have_cfg_root) {
        // Optional MoE/architecture fields, emitted only when present in config.json.
        {
            const auto& obj = std::get<io_internal::JsonObject>(cfg_root.v);
            auto find = [&](const char* key) -> const io_internal::JsonValue* {
                auto it = obj.find(key);
                return it == obj.end() ? nullptr : &it->second;
            };
            if (const io_internal::JsonValue* v = find("use_gated_attention"); v && v->is_bool()) {
                meta.emplace_back("model.use_gated_attention", LoomMetaValue::make_bool(std::get<bool>(v->v)));
            }
            uint32_t u = 0;
            if (io_internal::get_u32(obj, "n_routed_experts", u) || io_internal::get_u32(obj, "num_experts", u)) {
                meta.emplace_back("model.num_experts", LoomMetaValue::make_u64(u));
            }
            if (io_internal::get_u32(obj, "num_experts_per_tok", u)) {
                meta.emplace_back("model.num_experts_per_tok", LoomMetaValue::make_u64(u));
            }
            if (io_internal::get_u32(obj, "moe_intermediate_size", u)) {
                meta.emplace_back("model.moe_intermediate_size", LoomMetaValue::make_u64(u));
            }
            if (io_internal::get_u32(obj, "n_shared_experts", u)) {
                meta.emplace_back("model.n_shared_experts", LoomMetaValue::make_u64(u));
            }
            if (io_internal::get_u32(obj, "first_k_dense_replace", u) ||
                io_internal::get_u32(obj, "num_dense_layers", u)) {
                meta.emplace_back("model.first_k_dense_replace", LoomMetaValue::make_u64(u));
            }
            if (const io_internal::JsonValue* v = find("routed_scaling_factor"); v && v->is_number()) {
                meta.emplace_back("model.routed_scaling_factor", LoomMetaValue::make_f64(std::get<double>(v->v)));
            }
            if (const io_internal::JsonValue* v = find("norm_topk_prob"); v && v->is_bool()) {
                meta.emplace_back("model.norm_topk_prob", LoomMetaValue::make_bool(std::get<bool>(v->v)));
            }
            if (const io_internal::JsonValue* v = find("scoring_func"); v && v->is_string()) {
                meta.emplace_back("model.router_score_fn", LoomMetaValue::make_string(std::get<std::string>(v->v)));
            }
        }
    }
    }

    // Quantized INT4 path: build plan, emit QMET, stream quantized tensors into DATA.
    if (quantize) {
        QuantPlan plan;
        std::vector<SafetensorsFileEntry> plan_entries;
        if (qa.draft_mode) {
            normalize_draft_entries(st_entries, draft_info, plan_entries);
            if (Status st = build_quant_plan(plan_entries, qa, plan); !st) {
                std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
                return 1;
            }
        } else {
            plan_entries = st_entries;
            bool want_synth_lm_head = qa.quant_lm_head;
            if (!qa.quant_rules.empty()) {
                for (const QuantRule& rule : qa.quant_rules) {
                    if (std::regex_search("lm_head.weight", rule.regex)) {
                        want_synth_lm_head = (rule.dtype != QuantRuleDtype::Dense);
                        break;
                    }
                }
            }
            if (python_mode && want_synth_lm_head && raw_bool("tie_word_embeddings", false)) {
                bool has_lm_head = false;
                for (const auto& fe : plan_entries) {
                    if (fe.name == "lm_head.weight") { has_lm_head = true; break; }
                }
                if (!has_lm_head) {
                    const SafetensorsFileEntry* embed_entry = nullptr;
                    for (const auto& fe : plan_entries) {
                        if (fe.name == "model.embed_tokens.weight") { embed_entry = &fe; break; }
                    }
                    if (!embed_entry) {
                        std::fprintf(stderr,
                                     "[loom_pack] tie_word_embeddings=true but model.embed_tokens.weight not found\n");
                        return 1;
                    }
                    SafetensorsFileEntry synth = *embed_entry;
                    synth.name = "lm_head.weight";
                    plan_entries.push_back(std::move(synth));
                }
            }
            if (Status st = build_python_plan(plan_entries, qa, plan); !st) {
                std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
                return 1;
            }
            if (!qa.quant_rules.empty()) {
                for (size_t ri = 0; ri < qa.quant_rules.size(); ++ri) {
                    const QuantRule& r = qa.quant_rules[ri];
                    std::string rlabel = quant_rule_dtype_name(r.dtype);
                    if (r.dtype == QuantRuleDtype::Lloyd3nz) {
                        const uint32_t g = r.has_group_size ? r.group_size : 32u;
                        rlabel += (g == 64u) ? "-g64" : "-g32";
                    }
                    std::printf("[loom_pack] quant rule %zu (%s /%s/): %llu unit(s) matched\n",
                                ri, rlabel.c_str(), r.pattern.c_str(),
                                static_cast<unsigned long long>(r.match_count));
                }
            }
        }

        std::vector<uint8_t> meta_bytes, tndx_bytes;
        if (Status st = encode_loom_meta(meta, meta_bytes); !st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 1;
        }
        if (Status st = encode_loom_tndx(plan.tndx, tndx_bytes); !st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 1;
        }
        std::string qmet_json = "{\"schema_version\": 1, \"entries\": [";
        for (size_t i = 0; i < plan.qmet_entries.size(); ++i) {
            if (i != 0) qmet_json += ", ";
            qmet_json += plan.qmet_entries[i];
        }
        qmet_json += "]}";
        const std::vector<uint8_t> qmet_bytes(qmet_json.begin(), qmet_json.end());

        std::vector<uint8_t> ttok_bytes;
        if (embed_tokenizer) {
            LoomTokenizerBlob tok;
            tok.format = 1;
            if (python_mode && !py_eos_list.empty()) {
                tok.bos_id = static_cast<uint32_t>(raw_i64("bos_token_id", 0));
                tok.eos_id = static_cast<uint32_t>(py_eos_list[0]);
                for (size_t i = 1; i < py_eos_list.size(); ++i) {
                    tok.extra_eos_ids.push_back(static_cast<uint32_t>(py_eos_list[i]));
                }
                tok.pad_id = static_cast<uint32_t>(raw_i64("pad_token_id", py_eos_list[0]));
            } else if (has_cfg) {
                tok.bos_id = static_cast<uint32_t>(cfg.bos_token_id);
                if (!cfg.eos_token_ids.empty()) {
                    tok.eos_id = static_cast<uint32_t>(cfg.eos_token_ids[0]);
                    for (size_t i = 1; i < cfg.eos_token_ids.size(); ++i) {
                        tok.extra_eos_ids.push_back(static_cast<uint32_t>(cfg.eos_token_ids[i]));
                    }
                }
                tok.pad_id = static_cast<uint32_t>(raw_find("pad_token_id")
                                                       ? raw_i64("pad_token_id", tok.eos_id)
                                                       : static_cast<int64_t>(tok.eos_id));
            }
            const fs::path tok_path = fs::path(model_dir) / "tokenizer.json";
            if (!read_file_bytes(tok_path, tok.tokenizer_payload)) {
                std::fprintf(stderr, "[loom_pack] failed reading tokenizer.json\n");
                return 1;
            }
            const fs::path tpl_path = fs::path(model_dir) / "chat_template.jinja";
            if (fs::exists(tpl_path)) {
                std::vector<uint8_t> tpl_bytes;
                if (read_file_bytes(tpl_path, tpl_bytes, 4u * 1024u * 1024u)) {
                    tok.chat_template.assign(reinterpret_cast<const char*>(tpl_bytes.data()), tpl_bytes.size());
                }
            }
            if (Status st = encode_loom_ttok(tok, ttok_bytes); !st) {
                std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
                return 1;
            }
        }

        std::vector<uint8_t> grph_bytes;
        if (embed_graph && has_cfg && !is_companion) {
            const std::string gjson = build_llama_graph_json(cfg);
            grph_bytes.assign(gjson.begin(), gjson.end());
        }

        std::vector<std::pair<uint32_t, std::vector<uint8_t>>> sections;
        sections.emplace_back(kLoomTagMeta, std::move(meta_bytes));
        sections.emplace_back(kLoomTagTndx, std::move(tndx_bytes));
        sections.emplace_back(kLoomTagQmet, qmet_bytes);
        if (!ttok_bytes.empty()) sections.emplace_back(kLoomTagTtok, std::move(ttok_bytes));
        if (!grph_bytes.empty()) sections.emplace_back(kLoomTagGrph, std::move(grph_bytes));

        const std::string tmp_path = out_path + ".tmp";
        TempFileGuard tmp_guard(tmp_path);
        const fs::path out_parent = fs::path(out_path).parent_path();
        if (!out_parent.empty()) fs::create_directories(out_parent);
        std::vector<char> out_buf(16u * 1024u * 1024u);
        std::ofstream out;
        out.rdbuf()->pubsetbuf(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));
        out.open(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::fprintf(stderr, "[loom_pack] failed creating %s\n", tmp_path.c_str());
            return 1;
        }
        const uint32_t section_count = static_cast<uint32_t>(sections.size()) + 1u;
        std::vector<LoomSectionEntry> dir(section_count);

        LoomFileHeader hdr{};
        std::memcpy(hdr.magic, kLoomMagic.data(), kLoomMagic.size());
        hdr.version_major = kLoomVersionMajor;
        hdr.version_minor = kLoomVersionMinor;
        hdr.header_flags = (do_crc ? kLoomFlagHasChecksums : 0u) |
                           (is_companion ? kLoomFlagCompanionOnly : 0u) |
                           (is_vision_role ? kLoomFlagVisionTower : 0u) |
                           (is_audio_role ? kLoomFlagAudioTower : 0u);
        hdr.section_count = section_count;
        hdr.tensor_align = tensor_align;
        auto uuid = loom_generate_uuid_v4();
        if (!uuid_arg.empty()) {
            if (!loom_uuid_from_string(uuid_arg, uuid.data())) {
                std::fprintf(stderr, "[loom_pack] invalid --uuid: %s\n", uuid_arg.c_str());
                return 2;
            }
        }
        std::memcpy(hdr.model_uuid, uuid.data(), 16u);
        hdr.dir_offset = sizeof(LoomFileHeader);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        dir.assign(section_count, LoomSectionEntry{});
        out.write(reinterpret_cast<const char*>(dir.data()),
                  static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));

        size_t si = 0;
        for (const auto& [tag, payload] : sections) {
            if (!write_section(out, tag, 16u, payload, do_crc, dir[si++])) {
                std::fprintf(stderr, "[loom_pack] failed writing section %s\n", loom_tag_to_string(tag).c_str());
                out.close();
                std::error_code ec;
                fs::remove(tmp_path, ec);
                return 1;
            }
        }

        const uint64_t cur = static_cast<uint64_t>(out.tellp());
        uint64_t data_start = 0;
        if (!align_up_u64(cur, tensor_align, data_start)) {
            std::fprintf(stderr, "[loom_pack] DATA alignment overflow\n");
            out.close();
            return 1;
        }
        if (data_start > cur) {
            uint32_t dummy = 0;
            if (!write_zeros(out, data_start - cur, dummy, false)) {
                std::fprintf(stderr, "[loom_pack] failed writing DATA alignment\n");
                return 1;
            }
        }

        uint64_t written = 0;
        uint32_t data_crc = 0;
        if (Status st = execute_quant_plan(out, plan, qa, do_crc, written, data_crc); !st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            out.close();
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return 1;
        }
        dir[si].tag = kLoomTagData;
        dir[si].flags = 0;
        dir[si].offset = data_start;
        dir[si].byte_size = written;
        dir[si].crc32c = do_crc ? data_crc : 0u;
        ++si;

        const uint64_t total_size = static_cast<uint64_t>(out.tellp());
        hdr.file_size = total_size;
        hdr.header_crc32c = do_crc ? loom_crc32c(&hdr, 56u) : 0u;
        out.seekp(0, std::ios::beg);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(dir.data()),
                  static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));
        out.close();
        if (!out) {
            std::fprintf(stderr, "[loom_pack] failed finalizing %s\n", tmp_path.c_str());
            return 1;
        }
        if (!rename_output(tmp_path, out_path)) return 1;
        tmp_guard.commit();

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[loom_pack] wrote %s (%s, %zu tensors, %.2f GB, align=%u, crc32c=%d, uuid=%s) in %.1f ms\n",
                    out_path.c_str(),
                    is_vision_role ? ".vloom" : (is_audio_role ? ".aloom" : ".loom"),
                    plan.tndx.size(),
                    static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0), tensor_align,
                    do_crc ? 1 : 0, loom_uuid_to_string(hdr.model_uuid).c_str(), ms);
        const double bpw = plan.total_w_elems ? (8.0 * static_cast<double>(plan.total_w_bytes) /
                                                 static_cast<double>(plan.total_w_elems))
                                              : 0.0;
        size_t n_i8_units = 0;
        for (const auto& qe : plan.qmet_entries) {
            if (qe.find("\"codec\": \"int8_sym_pc_fp16\"") != std::string::npos) ++n_i8_units;
        }
        if (python_mode) {
            std::printf("[loom_pack] mixed auto: attn=%s dense=%s lm_head=%s rot=%u g=%u q=[%d,7] clip=%d rules=%zu (%llu quantized)\n",
                        qa.attn_dtype.c_str(), qa.dense_dtype.c_str(), qa.lm_head_dtype.c_str(),
                        qa.rot_block, quant_mode_int3 ? qa.l3_group_size : qa.group_size,
                        qa.qmin, qa.mse_clip ? 1 : 0, qa.quant_rules.size(),
                        static_cast<unsigned long long>(plan.q_count));
        } else if (quant_i8) {
            std::printf("[loom_pack] INT8 %llu matrices @ %.3f bpw, per-channel\n",
                        static_cast<unsigned long long>(plan.q_count), bpw);
        } else if (n_i8_units > 0u && n_i8_units < plan.q_count) {
            std::printf("[loom_pack] mixed INT4/INT8: %zu INT8 (markov head) + %llu INT4 matrices @ %.3f bpw, rot=%u, g=%u\n",
                        n_i8_units, static_cast<unsigned long long>(plan.q_count - n_i8_units), bpw,
                        qa.rot_block, qa.group_size);
        } else {
            std::printf("[loom_pack] INT4 %llu matrices @ %.3f bpw, rot=%u, g=%u, q=[%d,7], clip=%d\n",
                        static_cast<unsigned long long>(plan.q_count), bpw, qa.rot_block, qa.group_size,
                        qa.qmin, qa.mse_clip ? 1 : 0);
        }
        return 0;
    }

    // 4. Build TNDX with deterministic tensor_align offsets (dense passthrough).
    std::vector<LoomTensorEntry> tndx_entries;
    tndx_entries.reserve(st_entries.size());
    uint64_t data_cursor = 0;
    for (const SafetensorsFileEntry& fe : st_entries) {
        data_cursor = align_up(static_cast<size_t>(data_cursor), tensor_align);
        LoomTensorEntry te;
        te.name = fe.name;
        te.raw_dtype = static_cast<uint32_t>(fe.desc.dtype);
        te.dtype = fe.desc.dtype;
        te.layout_kind = 0;
        te.rank = fe.desc.rank;
        te.dims = fe.desc.dims;
        te.quant_meta_idx = 0xFFFFFFFFu;
        te.shard_index = 0;
        te.data_offset = data_cursor;
        te.byte_size = fe.byte_size;
        data_cursor += fe.byte_size;
        tndx_entries.push_back(std::move(te));
    }

    std::vector<uint8_t> meta_bytes, tndx_bytes, ttok_bytes;
    if (Status st = encode_loom_meta(meta, meta_bytes); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return 1;
    }
    if (Status st = encode_loom_tndx(tndx_entries, tndx_bytes); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return 1;
    }

    if (embed_tokenizer) {
        LoomTokenizerBlob tok;
        tok.format = 1;
        if (has_cfg) {
            tok.bos_id = static_cast<uint32_t>(cfg.bos_token_id);
            if (!cfg.eos_token_ids.empty()) {
                tok.eos_id = static_cast<uint32_t>(cfg.eos_token_ids[0]);
                for (size_t i = 1; i < cfg.eos_token_ids.size(); ++i) {
                    tok.extra_eos_ids.push_back(static_cast<uint32_t>(cfg.eos_token_ids[i]));
                }
            }
            tok.pad_id = static_cast<uint32_t>(raw_find("pad_token_id")
                                                   ? raw_i64("pad_token_id", tok.eos_id)
                                                   : static_cast<int64_t>(tok.eos_id));
        }
        const fs::path tok_path = fs::path(model_dir) / "tokenizer.json";
        if (!read_file_bytes(tok_path, tok.tokenizer_payload)) {
            std::fprintf(stderr, "[loom_pack] failed reading tokenizer.json\n");
            return 1;
        }
        const fs::path tpl_path = fs::path(model_dir) / "chat_template.jinja";
        if (fs::exists(tpl_path)) {
            std::vector<uint8_t> tpl_bytes;
            if (read_file_bytes(tpl_path, tpl_bytes, 4u * 1024u * 1024u)) {
                tok.chat_template.assign(reinterpret_cast<const char*>(tpl_bytes.data()), tpl_bytes.size());
            }
        }
        if (Status st = encode_loom_ttok(tok, ttok_bytes); !st) {
            std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
            return 1;
        }
    }

    std::vector<uint8_t> grph_bytes;
    if (embed_graph && has_cfg && !is_companion) {
        const std::string gjson = build_llama_graph_json(cfg);
        grph_bytes.assign(gjson.begin(), gjson.end());
    }

    // 5. Write file atomically via .tmp suffix, then rename.
    const std::string tmp_path = out_path + ".tmp";
    TempFileGuard tmp_guard(tmp_path);
    const fs::path out_parent = fs::path(out_path).parent_path();
    if (!out_parent.empty()) fs::create_directories(out_parent);

    std::vector<char> out_buf(16u * 1024u * 1024u);
    std::ofstream out;
    out.rdbuf()->pubsetbuf(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));
    out.open(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[loom_pack] failed creating %s\n", tmp_path.c_str());
        return 1;
    }

    const uint32_t section_count = 3u + (!ttok_bytes.empty() ? 1u : 0u) + (!grph_bytes.empty() ? 1u : 0u);
    std::vector<LoomSectionEntry> dir(section_count);

    LoomFileHeader hdr{};
    std::memcpy(hdr.magic, kLoomMagic.data(), kLoomMagic.size());
    hdr.version_major = kLoomVersionMajor;
    hdr.version_minor = kLoomVersionMinor;
    hdr.header_flags = (do_crc ? kLoomFlagHasChecksums : 0u) |
                       (is_companion ? kLoomFlagCompanionOnly : 0u) |
                       (is_vision_role ? kLoomFlagVisionTower : 0u) |
                       (is_audio_role ? kLoomFlagAudioTower : 0u);
    hdr.section_count = section_count;
    hdr.tensor_align = tensor_align;
    auto uuid = loom_generate_uuid_v4();
    if (!uuid_arg.empty()) {
        if (!loom_uuid_from_string(uuid_arg, uuid.data())) {
            std::fprintf(stderr, "[loom_pack] invalid --uuid: %s\n", uuid_arg.c_str());
            return 2;
        }
    }
    std::memcpy(hdr.model_uuid, uuid.data(), 16u);
    hdr.dir_offset = sizeof(LoomFileHeader);

    // Reserve header + directory bytes.
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()), static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));

    size_t si = 0;
    if (!write_section(out, kLoomTagMeta, 16u, meta_bytes, do_crc, dir[si++]) ||
        !write_section(out, kLoomTagTndx, 16u, tndx_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing META/TNDX\n");
        return 1;
    }
    if (!ttok_bytes.empty() && !write_section(out, kLoomTagTtok, 16u, ttok_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing TTOK\n");
        return 1;
    }
    if (!grph_bytes.empty() && !write_section(out, kLoomTagGrph, 16u, grph_bytes, do_crc, dir[si++])) {
        std::fprintf(stderr, "[loom_pack] failed writing GRPH\n");
        return 1;
    }

    // Align and stream DATA section.
    const uint64_t cur = static_cast<uint64_t>(out.tellp());
    const uint64_t data_start = align_up(static_cast<size_t>(cur), tensor_align);
    uint32_t data_crc = 0;
    if (data_start > cur) {
        uint32_t dummy = 0;
        if (!write_zeros(out, data_start - cur, dummy, false)) return 1;
    }

    std::vector<uint8_t> bounce(kStreamBufBytes);
    uint64_t written = 0;
    std::string cached_shard;
    std::ifstream shard_in;

    for (size_t i = 0; i < st_entries.size(); ++i) {
        const SafetensorsFileEntry& fe = st_entries[i];
        const LoomTensorEntry& te = tndx_entries[i];
        if (te.data_offset > written) {
            if (!write_zeros(out, te.data_offset - written, data_crc, do_crc)) {
                std::fprintf(stderr, "[loom_pack] failed writing padding\n");
                return 1;
            }
            written = te.data_offset;
        }
        if (fe.shard_path != cached_shard) {
            shard_in.close();
            shard_in.open(fe.shard_path, std::ios::binary);
            if (!shard_in) {
                std::fprintf(stderr, "[loom_pack] failed opening shard: %s\n", fe.shard_path.c_str());
                return 1;
            }
            cached_shard = fe.shard_path;
        }
        shard_in.seekg(static_cast<std::streamoff>(fe.file_offset), std::ios::beg);
        uint64_t rem = fe.byte_size;
        while (rem > 0) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, bounce.size()));
            if (!shard_in.read(reinterpret_cast<char*>(bounce.data()), static_cast<std::streamsize>(n)) ||
                !out.write(reinterpret_cast<const char*>(bounce.data()), static_cast<std::streamsize>(n))) {
                std::fprintf(stderr, "[loom_pack] streaming error on tensor: %s\n", fe.name.c_str());
                return 1;
            }
            if (do_crc) data_crc = loom_crc32c_update(data_crc, bounce.data(), n);
            rem -= n;
            written += n;
        }
    }

    dir[si].tag = kLoomTagData;
    dir[si].flags = 0;
    dir[si].offset = data_start;
    dir[si].byte_size = written;
    dir[si].crc32c = do_crc ? data_crc : 0u;
    ++si;

    const uint64_t total_size = static_cast<uint64_t>(out.tellp());
    hdr.file_size = total_size;
    hdr.header_crc32c = do_crc ? loom_crc32c(&hdr, 56u) : 0u;

    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()), static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));
    out.close();
    if (!out) {
        std::fprintf(stderr, "[loom_pack] failed finalizing %s\n", tmp_path.c_str());
        return 1;
    }

    if (!rename_output(tmp_path, out_path)) return 1;
    tmp_guard.commit();

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[loom_pack] wrote %s (%s, %zu tensors, %.2f GB, align=%u, crc32c=%d, uuid=%s) in %.1f ms\n",
                out_path.c_str(),
                is_vision_role ? ".vloom" : (is_audio_role ? ".aloom" : ".loom"),
                tndx_entries.size(),
                static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0),
                tensor_align,
                do_crc ? 1 : 0,
                loom_uuid_to_string(hdr.model_uuid).c_str(),
                ms);
    return 0;
}
