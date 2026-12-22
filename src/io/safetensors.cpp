#include "loom/weight_store.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace loom {

namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kMaxJsonDepth = 16u;
constexpr size_t kMaxTensors = 65536u;
constexpr size_t kChunkBytes = 16u * 1024u * 1024u;
constexpr size_t kWeightAlign = 256u;

struct JsonValue;
using JsonObject = std::unordered_map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> v;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_number() const { return std::holds_alternative<double>(v); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<JsonArray>(v); }
    bool is_object() const { return std::holds_alternative<JsonObject>(v); }

    const JsonValue* get(std::string_view key) const {
        if (!is_object()) return nullptr;
        const auto& obj = std::get<JsonObject>(v);
        auto it = obj.find(std::string(key));
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : s_(text) {}

    Status parse(JsonValue& out) {
        skip_ws();
        if (Status st = parse_value(out, 0); !st) return st;
        skip_ws();
        if (pos_ != s_.size()) {
            return Status::error(StatusCode::VerifyFailed, "JSON trailing garbage");
        }
        return Status::ok();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool consume(char c) {
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    Status parse_string(std::string& out) {
        if (!consume('"')) return Status::error(StatusCode::VerifyFailed, "JSON expected '\"'");
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return Status::ok();
            if (static_cast<unsigned char>(c) < 0x20) {
                return Status::error(StatusCode::VerifyFailed, "JSON control char in string");
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON truncated escape");
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON short \\u");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else return Status::error(StatusCode::VerifyFailed, "JSON invalid \\u hex");
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        return Status::error(StatusCode::VerifyFailed, "JSON bad escape");
                }
            } else {
                out.push_back(c);
            }
            if (out.size() > (16u * 1024u * 1024u)) {
                return Status::error(StatusCode::VerifyFailed, "JSON string exceeds cap");
            }
        }
        return Status::error(StatusCode::VerifyFailed, "JSON unterminated string");
    }

    Status parse_number(double& out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON bad number");
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ == start) return Status::error(StatusCode::VerifyFailed, "JSON invalid number");
        try {
            out = std::stod(std::string(s_.substr(start, pos_ - start)));
        } catch (...) {
            return Status::error(StatusCode::VerifyFailed, "JSON number parse failed");
        }
        return Status::ok();
    }

    Status parse_array(JsonValue& out, size_t depth) {
        if (!consume('[')) return Status::error(StatusCode::VerifyFailed, "JSON expected '['");
        JsonArray arr;
        skip_ws();
        if (consume(']')) {
            out.v = std::move(arr);
            return Status::ok();
        }
        while (true) {
            skip_ws();
            JsonValue elem;
            if (Status st = parse_value(elem, depth + 1); !st) return st;
            arr.push_back(std::move(elem));
            if (arr.size() > kMaxTensors * 4u) {
                return Status::error(StatusCode::VerifyFailed, "JSON array exceeds cap");
            }
            skip_ws();
            if (consume(']')) break;
            if (!consume(',')) return Status::error(StatusCode::VerifyFailed, "JSON expected ',' or ']'");
        }
        out.v = std::move(arr);
        return Status::ok();
    }

    Status parse_object(JsonValue& out, size_t depth) {
        if (!consume('{')) return Status::error(StatusCode::VerifyFailed, "JSON expected '{'");
        JsonObject obj;
        skip_ws();
        if (consume('}')) {
            out.v = std::move(obj);
            return Status::ok();
        }
        while (true) {
            skip_ws();
            std::string key;
            if (Status st = parse_string(key); !st) return st;
            skip_ws();
            if (!consume(':')) return Status::error(StatusCode::VerifyFailed, "JSON expected ':'");
            skip_ws();
            JsonValue val;
            if (Status st = parse_value(val, depth + 1); !st) return st;
            obj.insert_or_assign(std::move(key), std::move(val));
            if (obj.size() > kMaxTensors + 16u) {
                return Status::error(StatusCode::VerifyFailed, "JSON object exceeds cap");
            }
            skip_ws();
            if (consume('}')) break;
            if (!consume(',')) return Status::error(StatusCode::VerifyFailed, "JSON expected ',' or '}'");
        }
        out.v = std::move(obj);
        return Status::ok();
    }

    Status parse_value(JsonValue& out, size_t depth) {
        if (depth > kMaxJsonDepth) {
            return Status::error(StatusCode::VerifyFailed, "JSON nesting exceeds cap");
        }
        if (pos_ >= s_.size()) return Status::error(StatusCode::VerifyFailed, "JSON unexpected EOF");
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth);
        if (c == '[') return parse_array(out, depth);
        if (c == '"') {
            std::string str;
            if (Status st = parse_string(str); !st) return st;
            out.v = std::move(str);
            return Status::ok();
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") { pos_ += 4; out.v = true; return Status::ok(); }
        if (c == 'f' && s_.substr(pos_, 5) == "false") { pos_ += 5; out.v = false; return Status::ok(); }
        if (c == 'n' && s_.substr(pos_, 4) == "null") { pos_ += 4; out.v = nullptr; return Status::ok(); }
        double num = 0.0;
        if (Status st = parse_number(num); !st) return st;
        out.v = num;
        return Status::ok();
    }

    std::string_view s_;
    size_t pos_ = 0;
};

bool st_dtype_to_loom(std::string_view dt, DType& out) {
    if (dt == "F32") { out = DType::FP32; return true; }
    if (dt == "F16") { out = DType::FP16; return true; }
    if (dt == "BF16") { out = DType::BF16; return true; }
    if (dt == "I8") { out = DType::INT8; return true; }
    if (dt == "I32") { out = DType::INT32; return true; }
    return false;
}

bool read_file_text(const std::string& path, std::string& out, uint64_t max_bytes = kMaxHeaderBytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0 || static_cast<uint64_t>(sz) > max_bytes) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(out.data(), sz));
}

bool safe_add(size_t a, size_t b, size_t& out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool get_u32(const JsonObject& obj, std::string_view k, uint32_t& out) {
    auto it = obj.find(std::string(k));
    if (it == obj.end() || !it->second.is_number()) return false;
    const double d = std::get<double>(it->second.v);
    if (d < 0.0 || d > static_cast<double>(UINT32_MAX)) return false;
    out = static_cast<uint32_t>(d);
    return true;
}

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
    const auto& obj = std::get<JsonObject>(root.v);

    ModelConfig cfg;
    if (const JsonValue* v = root.get("model_type"); v && v->is_string()) {
        cfg.model_type = std::get<std::string>(v->v);
    }
    if (!get_u32(obj, "hidden_size", cfg.hidden_size) ||
        !get_u32(obj, "intermediate_size", cfg.intermediate_size) ||
        !get_u32(obj, "num_hidden_layers", cfg.num_hidden_layers) ||
        !get_u32(obj, "num_attention_heads", cfg.num_attention_heads) ||
        !get_u32(obj, "vocab_size", cfg.vocab_size)) {
        return Status::error(StatusCode::VerifyFailed, "config.json missing required model dimensions");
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
    if (const JsonValue* v = root.get("rms_norm_eps"); v && v->is_number()) {
        cfg.rms_norm_eps = std::get<double>(v->v);
    }
    if (const JsonValue* v = root.get("rope_theta"); v && v->is_number()) {
        cfg.rope_theta = std::get<double>(v->v);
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
    if (slab_ptr_) {
        (void)hipFree(slab_ptr_);
        slab_ptr_ = nullptr;
    }
    slab_bytes_ = 0;
    tensors_.clear();
}

const WeightTensor* SafetensorsLoader::find(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
}

namespace {

Status load_shards(const std::vector<std::string>& paths, SafetensorsLoader& out,
                   void*& slab_out, size_t& slab_bytes_out,
                   std::unordered_map<std::string, WeightTensor>& map_out) {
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

    (void)out;
    slab_out = slab;
    slab_bytes_out = total_bytes;
    map_out = std::move(map);
    return Status::ok();
}

} // namespace

Status SafetensorsLoader::load_file(const std::string& path, SafetensorsLoader& out) {
    SafetensorsLoader tmp;
    if (Status st = load_shards({path}, tmp, tmp.slab_ptr_, tmp.slab_bytes_, tmp.tensors_); !st) return st;
    out = std::move(tmp);
    return Status::ok();
}

Status SafetensorsLoader::load_dir(const std::string& model_dir, SafetensorsLoader& out) {
    namespace fs = std::filesystem;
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
            // Guard against path traversal in index.json.
            if (fn.find('/') != std::string::npos || fn.find('\\') != std::string::npos ||
                fn.find("..") != std::string::npos || fn.find(':') != std::string::npos) {
                return Status::error(StatusCode::VerifyFailed, "unsafe shard filename in index.json: " + fn);
            }
            shard_names.insert((dir / fn).string());
        }
        std::vector<std::string> paths(shard_names.begin(), shard_names.end());
        if (paths.empty()) return Status::error(StatusCode::NotFound, "index.json lists no shards");
        SafetensorsLoader tmp;
        if (Status st = load_shards(paths, tmp, tmp.slab_ptr_, tmp.slab_bytes_, tmp.tensors_); !st) return st;
        out = std::move(tmp);
        return Status::ok();
    }
    if (fs::exists(single)) return load_file(single.string(), out);
    if (fs::exists(single0)) return load_file(single0.string(), out);
    return Status::error(StatusCode::NotFound, "no safetensors weights found in: " + model_dir);
}

} // namespace loom
