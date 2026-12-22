#include "loom/loom_container.hpp"
#include "loom/weight_store.hpp"

#include "../src/io/loom_json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace loom;

namespace {

constexpr size_t kStreamBufBytes = 16u * 1024u * 1024u;

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool is_pow2(uint32_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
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
    const uint64_t aligned = align_up(static_cast<size_t>(cur), align);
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
        "Usage: loom_pack --model-dir <dir> --out <file.loom|file.vloom> [options]\n"
        "  --name <model_name>\n"
        "  --role <all|text|vision|projector|audio|draft|adapter>\n"
        "  --align <pow2>=256 (default 256)\n"
        "  --companion-of <base.loom>   (marks companion_only and binds companion_uuid)\n"
        "  --companions <a.vloom,...>   (records split.companions basenames)\n"
        "  --vision-config <file.json>  (adds vision.* META keys)\n"
        "  --embed-tokenizer            (embeds tokenizer.json + chat_template.jinja)\n"
        "  --embed-graph                (embeds core@v2 decode/prefill GRPH JSON)\n"
        "  --no-checksums               (disable CRC32C)\n");
}

} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    std::string model_dir;
    std::string out_path;
    std::string model_name;
    std::string role;
    std::string companion_of;
    std::string companions_csv;
    std::string vision_config_path;
    uint32_t tensor_align = kLoomDefaultAlign;
    bool embed_tokenizer = false;
    bool embed_graph = false;
    bool do_crc = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--name" && i + 1 < argc) model_name = argv[++i];
        else if (a == "--role" && i + 1 < argc) role = argv[++i];
        else if (a == "--align" && i + 1 < argc) tensor_align = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--companion-of" && i + 1 < argc) companion_of = argv[++i];
        else if (a == "--companions" && i + 1 < argc) companions_csv = argv[++i];
        else if (a == "--vision-config" && i + 1 < argc) vision_config_path = argv[++i];
        else if (a == "--embed-tokenizer") embed_tokenizer = true;
        else if (a == "--embed-graph") embed_graph = true;
        else if (a == "--no-checksums") do_crc = false;
        else { print_usage(); return 2; }
    }

    if (model_dir.empty() || out_path.empty()) {
        print_usage();
        return 2;
    }
    if (tensor_align < 256u || !is_pow2(tensor_align)) {
        std::fprintf(stderr, "[loom_pack] --align must be power of two >= 256\n");
        return 2;
    }

    const bool out_is_vloom = ends_with(out_path, ".vloom");
    if (role.empty()) role = out_is_vloom ? "vision" : "all";
    const bool is_vision_role = (role == "vision" || role == "projector" || out_is_vloom);
    const bool is_companion = (!companion_of.empty() || is_vision_role ||
                               role == "audio" || role == "draft" || role == "adapter");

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
    if (Status st = SafetensorsLoader::scan_dir(model_dir, st_entries); !st) {
        std::fprintf(stderr, "[loom_pack] %s\n", st.message.c_str());
        return 1;
    }
    std::sort(st_entries.begin(), st_entries.end(),
              [](const SafetensorsFileEntry& a, const SafetensorsFileEntry& b) {
                  return a.name < b.name;
              });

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

    // 3. Build META section.
    std::vector<std::pair<std::string, LoomMetaValue>> meta;
    if (!model_name.empty()) {
        meta.emplace_back("model.name", LoomMetaValue::make_string(model_name));
    } else if (has_cfg) {
        meta.emplace_back("model.name", LoomMetaValue::make_string(fs::path(model_dir).filename().string()));
    }
    if (has_cfg && !is_companion) {
        meta.emplace_back("model.arch", LoomMetaValue::make_string(cfg.model_type.empty() ? "llama" : cfg.model_type));
        meta.emplace_back("model.dtype", LoomMetaValue::make_string(std::string(dtype_name(cfg.dtype))));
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
        std::vector<uint64_t> eos_u64;
        for (int32_t e : cfg.eos_token_ids) eos_u64.push_back(static_cast<uint64_t>(e));
        meta.emplace_back("model.eos_token_ids", LoomMetaValue::make_u64_array(eos_u64));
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
    meta.emplace_back("build.created_by", LoomMetaValue::make_string("loom_pack 0.1"));

    // 4. Build TNDX with deterministic tensor_align offsets.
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
            tok.pad_id = tok.eos_id;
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
    const fs::path out_parent = fs::path(out_path).parent_path();
    if (!out_parent.empty()) fs::create_directories(out_parent);

    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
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
                       (is_vision_role ? kLoomFlagVisionTower : 0u);
    hdr.section_count = section_count;
    hdr.tensor_align = tensor_align;
    const auto uuid = loom_generate_uuid_v4();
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

    std::error_code ec;
    fs::rename(tmp_path, out_path, ec);
    if (ec) {
        fs::remove(out_path, ec);
        ec.clear();
        fs::rename(tmp_path, out_path, ec);
        if (ec) {
            std::fprintf(stderr, "[loom_pack] rename failed: %s\n", ec.message().c_str());
            return 1;
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[loom_pack] wrote %s (%s, %zu tensors, %.2f GB, align=%u, crc32c=%d, uuid=%s) in %.1f ms\n",
                out_path.c_str(),
                is_vision_role ? ".vloom" : ".loom",
                tndx_entries.size(),
                static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0),
                tensor_align,
                do_crc ? 1 : 0,
                loom_uuid_to_string(hdr.model_uuid).c_str(),
                ms);
    return 0;
}
