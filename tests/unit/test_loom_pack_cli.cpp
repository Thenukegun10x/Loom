#include "loom/loom_container.hpp"
#include "test_framework.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define LOOM_GETPID() static_cast<long>(_getpid())
#else
#include <unistd.h>
#define LOOM_GETPID() static_cast<long>(getpid())
#endif

using namespace loom;

namespace {

struct TensorDef {
    std::vector<int64_t> shape;
    std::vector<uint16_t> bf16;
};

struct TempDirGuard {
    std::filesystem::path path;
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

uint16_t f32_to_bf16(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return static_cast<uint16_t>(b >> 16);
}

size_t numel(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
}

TensorDef make_tensor(std::vector<int64_t> shape, int seed) {
    TensorDef td;
    td.shape = std::move(shape);
    const size_t n = numel(td.shape);
    td.bf16.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int v = static_cast<int>((i * 29u + static_cast<size_t>(seed) * 17u) % 113u);
        td.bf16[i] = f32_to_bf16(static_cast<float>(v - 56) / 32.0f);
    }
    return td;
}

std::map<std::string, TensorDef> make_model_tensors() {
    std::map<std::string, TensorDef> t;
    t["model.embed_tokens.weight"] = make_tensor({32, 128}, 1);
    t["lm_head.weight"] = make_tensor({32, 128}, 2);
    t["model.norm.weight"] = make_tensor({128}, 3);
    t["model.layers.0.input_layernorm.weight"] = make_tensor({128}, 4);
    t["model.layers.0.post_attention_layernorm.weight"] = make_tensor({128}, 5);
    t["model.layers.0.self_attn.q_proj.weight"] = make_tensor({128, 128}, 6);
    t["model.layers.0.self_attn.k_proj.weight"] = make_tensor({64, 128}, 7);
    t["model.layers.0.self_attn.v_proj.weight"] = make_tensor({64, 128}, 8);
    t["model.layers.0.self_attn.o_proj.weight"] = make_tensor({128, 128}, 9);
    for (int e = 0; e < 2; ++e) {
        const std::string p = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
        t[p + "gate_proj.weight"] = make_tensor({128, 128}, 10 + e * 3);
        t[p + "up_proj.weight"] = make_tensor({128, 128}, 11 + e * 3);
        t[p + "down_proj.weight"] = make_tensor({128, 128}, 12 + e * 3);
    }
    return t;
}

std::map<std::string, TensorDef> make_muse_tensors() {
    std::map<std::string, TensorDef> t;
    int seed = 400;
    t["model.language_model.embed_tokens.weight"] = make_tensor({64, 128}, seed++);
    t["lm_head.weight"] = make_tensor({64, 128}, seed++);
    t["model.language_model.norm.weight"] = make_tensor({128}, seed++);
    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        t[p + "input_layernorm.weight"] = make_tensor({128}, seed++);
        t[p + "post_attention_layernorm.weight"] = make_tensor({128}, seed++);
        t[p + "pre_feedforward_layernorm.weight"] = make_tensor({128}, seed++);
        t[p + "post_feedforward_layernorm.weight"] = make_tensor({128}, seed++);
        t[p + "self_attn.q_proj.weight"] = make_tensor({128, 128}, seed++);
        t[p + "self_attn.k_proj.weight"] = make_tensor({64, 128}, seed++);
        t[p + "self_attn.v_proj.weight"] = make_tensor({64, 128}, seed++);
        t[p + "self_attn.o_proj.weight"] = make_tensor({128, 128}, seed++);
        t[p + "self_attn.gate_proj.weight"] = make_tensor({128, 128}, seed++);
        t[p + "mlp.gate_proj.weight"] = make_tensor({128, 128}, seed++);
        t[p + "mlp.up_proj.weight"] = make_tensor({128, 128}, seed++);
        t[p + "mlp.down_proj.weight"] = make_tensor({128, 128}, seed++);
    }
    return t;
}

void write_u64_le(std::ofstream& f, uint64_t v) {
    for (int i = 0; i < 8; ++i) f.put(static_cast<char>((v >> (i * 8)) & 0xFFu));
}

bool write_safetensors(const std::filesystem::path& path,
                       const std::map<std::string, TensorDef>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto& [name, td] : tensors) {
        const uint64_t bytes = static_cast<uint64_t>(td.bf16.size()) * 2u;
        if (!first) hdr << ",";
        first = false;
        hdr << "\"" << name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < td.shape.size(); ++d) {
            if (d != 0) hdr << ",";
            hdr << td.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    const std::string hs = hdr.str();

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    write_u64_le(out, static_cast<uint64_t>(hs.size()));
    out.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    for (const auto& [name, td] : tensors) {
        (void)name;
        for (uint16_t bits : td.bf16) {
            out.put(static_cast<char>(bits & 0xFFu));
            out.put(static_cast<char>((bits >> 8) & 0xFFu));
        }
    }
    return static_cast<bool>(out);
}

bool write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(out);
}

std::string quote_arg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

int run_packer(const std::string& exe, const std::vector<std::string>& args) {
    std::string cmd = quote_arg(exe);
    for (const std::string& a : args) cmd += " " + quote_arg(a);
#ifdef _WIN32
    // cmd.exe /c strips the first and last quote when the command starts quoted;
    // wrap the whole command in one extra pair so paths with spaces survive.
    cmd = "\"" + cmd + "\"";
#endif
    return std::system(cmd.c_str());
}

const LoomTensorEntry* find_entry(const LoomContainer& c, std::string_view name) {
    for (const LoomTensorEntry& e : c.tensor_entries()) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

bool has_section(const LoomContainer& c, uint32_t tag) {
    for (const LoomSectionEntry& s : c.sections()) {
        if (s.tag == tag) return true;
    }
    return false;
}

const std::string kConfigJson =
    "{"
    "\"model_type\":\"llama\","
    "\"hidden_size\":128,"
    "\"intermediate_size\":128,"
    "\"num_hidden_layers\":1,"
    "\"num_attention_heads\":4,"
    "\"num_key_value_heads\":2,"
    "\"head_dim\":32,"
    "\"vocab_size\":32,"
    "\"max_position_embeddings\":128,"
    "\"rms_norm_eps\":1e-06,"
    "\"rope_theta\":10000.0,"
    "\"tie_word_embeddings\":false,"
    "\"bos_token_id\":0,"
    "\"eos_token_id\":[1,2],"
    "\"torch_dtype\":\"bfloat16\","
    "\"n_routed_experts\":2,"
    "\"num_experts_per_tok\":1,"
    "\"moe_intermediate_size\":128,"
    "\"n_shared_experts\":1,"
    "\"first_k_dense_replace\":0,"
    "\"routed_scaling_factor\":1.5,"
    "\"norm_topk_prob\":true,"
    "\"scoring_func\":\"softmax\","
    "\"use_gated_attention\":false"
    "}";

const std::string kMuseConfigJson =
    "{"
    "\"architectures\":[\"MuseGlimmerForConditionalGeneration\"],"
    "\"model_type\":\"muse_glimmer\","
    "\"dtype\":\"bfloat16\","
    "\"text_config\":{"
    "\"model_type\":\"muse_glimmer_text\","
    "\"hidden_size\":128,"
    "\"intermediate_size\":128,"
    "\"num_hidden_layers\":2,"
    "\"num_attention_heads\":4,"
    "\"num_key_value_heads\":2,"
    "\"head_dim\":32,"
    "\"vocab_size\":64,"
    "\"max_position_embeddings\":128,"
    "\"rms_norm_eps\":1e-05,"
    "\"post_norm_eps\":1e-08,"
    "\"qk_scale_factor\":3.87,"
    "\"output_multiplier\":0.19611613513818404,"
    "\"final_logit_softcapping\":20.0,"
    "\"sliding_window\":8,"
    "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
    "\"layer_rope_theta\":[500000.0,0.0],"
    "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":500000.0},"
    "\"hidden_activation\":\"silu\","
    "\"attention_bias\":false,"
    "\"tie_word_embeddings\":false,"
    "\"bos_token_id\":1,"
    "\"eos_token_id\":2"
    "}"
    "}";

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_loom_pack_cli <path-to-loom_pack>\n");
        return 2;
    }
    const std::string packer_exe = argv[1];

    const std::filesystem::path root =
        std::filesystem::temp_directory_path() /
        ("loom_pack_cli_test_" + std::to_string(LOOM_GETPID()));
    TempDirGuard cleanup{root};
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    const std::filesystem::path model_dir = root / "model";
    if (!std::filesystem::create_directories(model_dir)) {
        std::fprintf(stderr, "failed creating temp dir\n");
        return 1;
    }

    const auto tensors = make_model_tensors();
    CHECK(write_safetensors(model_dir / "model.safetensors", tensors));
    CHECK(write_text(model_dir / "config.json", kConfigJson));
    CHECK(write_text(model_dir / "tokenizer.json", "{\"version\":\"1.0\",\"dummy\":true}"));
    CHECK(write_text(model_dir / "chat_template.jinja", "{{ bos_token }}{{ content }}"));

    // --- 1. Quantized INT4 pack with expert stacking, tokenizer, graph, checksums.
    {
        const std::filesystem::path out_path = root / "packed_q4.loom";
        const std::vector<std::string> args = {
            "--model-dir", model_dir.string(), "--out", out_path.string(),
            "--quant", "int4", "--group-size", "32", "--rot-block", "128",
            "--rot-seed", "1337", "--qmin", "-8", "--embed-tokenizer", "--embed-graph",
        };
        const int rc = run_packer(packer_exe, args);
        CHECK(rc == 0);

        LoomContainer c;
        Status st = LoomContainer::open_file(out_path.string(), c);
        CHECK(st.is_ok());
        if (!st.is_ok()) {
            std::fprintf(stderr, "open_file failed: %s\n", st.message.c_str());
        } else {
            CHECK(c.has_checksums());
            Status vst = c.verify_checksums();
            CHECK(vst.is_ok());
            if (!vst.is_ok()) std::fprintf(stderr, "verify failed: %s\n", vst.message.c_str());

            CHECK(has_section(c, kLoomTagMeta));
            CHECK(has_section(c, kLoomTagTndx));
            CHECK(has_section(c, kLoomTagQmet));
            CHECK(has_section(c, kLoomTagTtok));
            CHECK(has_section(c, kLoomTagGrph));
            CHECK(has_section(c, kLoomTagData));

            CHECK(c.meta_string("build.created_by") == "loom_pack 0.2");
            CHECK(c.meta_string("model.quant_codec") == "int4_sym_g32_fp16");
            CHECK(c.meta_u64("model.quant_rot_block") == 128u);
            CHECK(c.meta_u64("model.quant_rot_seed") == 1337u);
            CHECK(c.meta_u64("model.num_experts") == 2u);
            CHECK(c.meta_u64("model.num_experts_per_tok") == 1u);
            CHECK(c.meta_u64("model.moe_intermediate_size") == 128u);
            CHECK(c.meta_u64("model.n_shared_experts") == 1u);
            CHECK(c.meta_u64("model.first_k_dense_replace") == 0u);
            CHECK_NEAR(c.meta_f64("model.routed_scaling_factor"), 1.5, 1e-12);
            CHECK(c.meta_bool("model.norm_topk_prob", false));
            CHECK(c.meta_string("model.router_score_fn") == "softmax");
            CHECK(c.meta_bool("model.use_gated_attention", true) == false);

            CHECK(c.tokenizer().present);
            CHECK(!c.tokenizer().tokenizer_payload.empty());
            CHECK(!c.tokenizer().chat_template.empty());
            CHECK(c.graph_json().find("\"decode\"") != std::string::npos);

            CHECK(c.tensor_count() == 19u);
            CHECK(c.quant_entries().size() == 7u);

            // Stacked expert weight + scales.
            const LoomTensorEntry* ew = find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight");
            CHECK(ew != nullptr);
            if (ew) {
                CHECK(ew->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
                CHECK(ew->dtype == DType::INT4_SYM_G);
                CHECK(ew->layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK));
                CHECK(ew->rank == 3u);
                CHECK(ew->dims[0] == 2 && ew->dims[1] == 128 && ew->dims[2] == 128);
                CHECK(ew->byte_size == 2u * 128u * 128u / 2u);
            }
            const LoomTensorEntry* es = find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight.scales");
            CHECK(es != nullptr);
            if (es) {
                CHECK(es->raw_dtype == static_cast<uint32_t>(DType::FP16));
                CHECK(es->layout_kind == static_cast<uint32_t>(LayoutKind::DenseContiguous));
                CHECK(es->rank == 3u);
                CHECK(es->dims[0] == 2 && es->dims[1] == 128 && es->dims[2] == 4);
                CHECK(es->byte_size == 2u * 128u * 4u * 2u);
                CHECK(es->quant_meta_idx == 0xFFFFFFFFu);
            }
            CHECK(find_entry(c, "model.layers.0.mlp.experts.0.gate_proj.weight") == nullptr);

            // Regular quantized tensor.
            const LoomTensorEntry* qw = find_entry(c, "model.layers.0.self_attn.q_proj.weight");
            CHECK(qw != nullptr);
            if (qw) {
                CHECK(qw->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
                CHECK(qw->layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK));
                CHECK(qw->rank == 2u);
                CHECK(qw->dims[0] == 128 && qw->dims[1] == 128);
                CHECK(qw->byte_size == 128u * 128u / 2u);
            }

            // Dense passthrough tensor.
            const LoomTensorEntry* emb = find_entry(c, "model.embed_tokens.weight");
            CHECK(emb != nullptr);
            if (emb) {
                CHECK(emb->raw_dtype == static_cast<uint32_t>(DType::BF16));
                CHECK(emb->layout_kind == 0u);
                CHECK(emb->rank == 2u);
                CHECK(emb->dims[0] == 32 && emb->dims[1] == 128);
                CHECK(emb->byte_size == 32u * 128u * 2u);
                CHECK(emb->quant_meta_idx == 0xFFFFFFFFu);
            }

            // QMET lookup for stacked and regular tensors.
            const LoomQuantEntry* eq = c.find_quant_for_tensor("model.layers.0.mlp.experts.gate_proj.weight");
            CHECK(eq != nullptr);
            if (eq) {
                CHECK(eq->codec == "int4_sym_g32_fp16");
                CHECK(eq->group_size == 32u);
                CHECK(eq->qmin == -8 && eq->qmax == 7 && eq->offset == 8);
                CHECK(eq->pack == "i4_interleave8_u32");
                CHECK(eq->rot_kind == "rwht");
                CHECK(eq->rot_block == 128u);
                CHECK(eq->rot_seed == 1337u);
                CHECK(eq->rot_folded_offline);
                CHECK(eq->scale_tensor == "model.layers.0.mlp.experts.gate_proj.weight.scales");
            }
            const LoomQuantEntry* rq = c.find_quant_for_tensor("model.layers.0.self_attn.q_proj.weight");
            CHECK(rq != nullptr);
            if (rq) {
                CHECK(rq->codec == "int4_sym_g32_fp16");
                CHECK(rq->scale_tensor == "model.layers.0.self_attn.q_proj.weight.scales");
            }
            CHECK(c.find_quant_for_tensor("model.embed_tokens.weight") == nullptr);
        }
    }

    // --- 2. Per-channel unrotated pack, no stacking, checksums disabled.
    {
        const std::filesystem::path out_path = root / "packed_pc.loom";
        const std::vector<std::string> args = {
            "--model-dir", model_dir.string(), "--out", out_path.string(),
            "--quant", "int4", "--group-size", "0", "--rot-block", "0",
            "--no-stack-experts", "--no-checksums",
        };
        const int rc = run_packer(packer_exe, args);
        CHECK(rc == 0);

        LoomContainer c;
        Status st = LoomContainer::open_file(out_path.string(), c);
        CHECK(st.is_ok());
        if (!st.is_ok()) {
            std::fprintf(stderr, "open_file(pc) failed: %s\n", st.message.c_str());
        } else {
            CHECK(!c.has_checksums());
            CHECK(c.verify_checksums().is_ok());
            CHECK(c.meta_string("model.quant_codec") == "int4_sym_pc_fp16");
            CHECK(c.meta_u64("model.quant_rot_block") == 0u);

            const LoomTensorEntry* e0 = find_entry(c, "model.layers.0.mlp.experts.0.gate_proj.weight");
            CHECK(e0 != nullptr);
            if (e0) {
                CHECK(e0->rank == 2u);
                CHECK(e0->dims[0] == 128 && e0->dims[1] == 128);
            }
            CHECK(find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight") == nullptr);
            const LoomTensorEntry* e0s = find_entry(c, "model.layers.0.mlp.experts.0.gate_proj.weight.scales");
            CHECK(e0s != nullptr);
            if (e0s) {
                CHECK(e0s->rank == 2u);
                CHECK(e0s->dims[0] == 128 && e0s->dims[1] == 1);
                CHECK(e0s->byte_size == 128u * 2u);
            }

            const LoomQuantEntry* qe = c.find_quant_for_tensor("model.layers.0.mlp.experts.0.gate_proj.weight");
            CHECK(qe != nullptr);
            if (qe) {
                CHECK(qe->codec == "int4_sym_pc_fp16");
                CHECK(qe->group_size == 128u);
                CHECK(qe->rot_kind == "none");
                CHECK(qe->rot_block == 0u);
                CHECK(!qe->rot_folded_offline);
            }
        }
    }

    // --- 2a. Python-compatible mixed-precision auto path (default --quant auto).
    {
        const std::filesystem::path out_path = root / "packed_auto.loom";
        const std::vector<std::string> args = {
            "--model-dir", model_dir.string(), "--out", out_path.string(),
            "--embed-tokenizer", "--no-checksums",
            "--uuid", "12345678-1234-5678-9abc-def012345678",
            "--created-by", "loom_pack_i4 0.2",
        };
        const int rc = run_packer(packer_exe, args);
        CHECK(rc == 0);

        LoomContainer c;
        Status st = LoomContainer::open_file(out_path.string(), c);
        CHECK(st.is_ok());
        if (!st.is_ok()) {
            std::fprintf(stderr, "open_file(auto) failed: %s\n", st.message.c_str());
        } else {
            CHECK(!c.has_checksums());
            CHECK(c.model_uuid_string() == "12345678-1234-5678-9abc-def012345678");
            CHECK(c.meta_string("build.created_by") == "loom_pack_i4 0.2");
            CHECK(c.meta_string("model.quant_codec") == "int4_sym_g32_fp16");
            CHECK(c.meta_string("model.quant_attn_dtype") == "int8");
            CHECK(c.meta_string("model.quant_dense_dtype") == "int8");
            CHECK(c.meta_u64("model.quant_rot_block") == 128u);
            CHECK(c.meta_u64("model.quant_rot_seed") == 1337u);
            CHECK(c.tensor_count() == 19u);
            CHECK(c.quant_entries().size() == 7u);

            const LoomTensorEntry* qw = find_entry(c, "model.layers.0.self_attn.q_proj.weight");
            CHECK(qw != nullptr);
            if (qw) {
                CHECK(qw->raw_dtype == static_cast<uint32_t>(DType::INT8));
                CHECK(qw->rank == 2u);
                CHECK(qw->dims[0] == 128 && qw->dims[1] == 128);
                CHECK(qw->byte_size == 128u * 128u);
            }
            const LoomQuantEntry* qq = c.find_quant_for_tensor("model.layers.0.self_attn.q_proj.weight");
            CHECK(qq != nullptr);
            if (qq) {
                CHECK(qq->codec == "int8_sym_pc_fp16");
                CHECK(qq->group_size == 128u);
                CHECK(qq->qmin == -127 && qq->qmax == 127);
                CHECK(qq->rot_kind == "rwht");
                CHECK(qq->rot_block == 128u);
                CHECK(qq->rot_seed == 1337u);
                CHECK(qq->rot_folded_offline);
            }

            const LoomTensorEntry* ew = find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight");
            CHECK(ew != nullptr);
            if (ew) {
                CHECK(ew->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
                CHECK(ew->rank == 3u);
                CHECK(ew->dims[0] == 2 && ew->dims[1] == 128 && ew->dims[2] == 128);
            }
            const LoomQuantEntry* eq = c.find_quant_for_tensor("model.layers.0.mlp.experts.gate_proj.weight");
            CHECK(eq != nullptr);
            if (eq) {
                CHECK(eq->codec == "int4_sym_g32_fp16");
                CHECK(eq->rot_kind == "rwht");
                CHECK(eq->rot_block == 128u);
            }
            CHECK(c.find_quant_for_tensor("model.embed_tokens.weight") == nullptr);
            CHECK(c.find_quant_for_tensor("lm_head.weight") == nullptr);

            CHECK(c.tokenizer().present);
            CHECK(c.tokenizer().bos_id == 0u);
            CHECK(c.tokenizer().eos_id == 1u);
            CHECK(c.tokenizer().pad_id == 1u);
            CHECK(c.tokenizer().extra_eos_ids.size() == 1u &&
                  c.tokenizer().extra_eos_ids[0] == 2u);
        }
    }

    // --- 2b. Generic DSpark draft pack: split fc per target tap, quantize projections + markov_w2,
    //        keep embeddings/markov_w1/confidence/norms dense, bind as draft companion.
    {
        const std::filesystem::path draft_dir = root / "draft";
        CHECK(std::filesystem::create_directories(draft_dir));
        const std::string draft_cfg =
            "{"
            "\"architectures\":[\"Qwen3DSparkModel\"],"
            "\"model_type\":\"qwen3\","
            "\"hidden_size\":128,"
            "\"intermediate_size\":128,"
            "\"num_hidden_layers\":1,"
            "\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,"
            "\"head_dim\":32,"
            "\"vocab_size\":32,"
            "\"draft_vocab_size\":32,"
            "\"block_size\":7,"
            "\"mask_token_id\":5,"
            "\"markov_rank\":128,"
            "\"markov_head_type\":\"vanilla\","
            "\"enable_confidence_head\":true,"
            "\"confidence_head_with_markov\":true,"
            "\"sample_from_anchor\":true,"
            "\"rms_norm_eps\":1e-06,"
            "\"rope_parameters\":{\"rope_theta\":5000000.0,\"rope_type\":\"default\"},"
            "\"target_layer_ids\":[0,1],"
            "\"num_target_layers\":2"
            "}";
        CHECK(write_text(draft_dir / "config.json", draft_cfg));
        std::map<std::string, TensorDef> dt;
        dt["fc.weight"] = make_tensor({128, 256}, 100);
        dt["hidden_norm.weight"] = make_tensor({128}, 101);
        dt["norm.weight"] = make_tensor({128}, 102);
        dt["layers.0.input_layernorm.weight"] = make_tensor({128}, 103);
        dt["layers.0.post_attention_layernorm.weight"] = make_tensor({128}, 104);
        dt["layers.0.self_attn.q_proj.weight"] = make_tensor({128, 128}, 105);
        dt["layers.0.self_attn.k_proj.weight"] = make_tensor({64, 128}, 106);
        dt["layers.0.self_attn.v_proj.weight"] = make_tensor({64, 128}, 107);
        dt["layers.0.self_attn.o_proj.weight"] = make_tensor({128, 128}, 108);
        dt["layers.0.self_attn.q_norm.weight"] = make_tensor({32}, 109);
        dt["layers.0.self_attn.k_norm.weight"] = make_tensor({32}, 110);
        dt["layers.0.mlp.gate_proj.weight"] = make_tensor({128, 128}, 111);
        dt["layers.0.mlp.up_proj.weight"] = make_tensor({128, 128}, 112);
        dt["layers.0.mlp.down_proj.weight"] = make_tensor({128, 128}, 113);
        dt["markov_head.markov_w1.weight"] = make_tensor({32, 128}, 114);
        dt["markov_head.markov_w2.weight"] = make_tensor({32, 128}, 115);
        dt["confidence_head.proj.weight"] = make_tensor({1, 256}, 116);
        dt["confidence_head.proj.bias"] = make_tensor({1}, 117);
        CHECK(write_safetensors(draft_dir / "model.safetensors", dt));

        const std::filesystem::path base_path = root / "packed_q4.loom";
        const std::filesystem::path draft_out = root / "draft.loom";
        const std::vector<std::string> args = {
            "--model-dir", draft_dir.string(), "--out", draft_out.string(),
            "--role", "draft", "--companion-of", base_path.string(),
            "--quant", "int4", "--group-size", "32", "--rot-block", "128",
        };
        CHECK(run_packer(packer_exe, args) == 0);

        LoomContainer base;
        CHECK(LoomContainer::open_file(base_path.string(), base).is_ok());
        LoomContainer d;
        Status st = LoomContainer::open_file(draft_out.string(), d);
        CHECK(st.is_ok());
        if (!st.is_ok()) {
            std::fprintf(stderr, "open draft draft.loom failed: %s\n", st.message.c_str());
        } else {
            CHECK(d.is_companion_only());
            CHECK(d.role() == "draft");
            CHECK(d.verify_checksums().is_ok());
            CHECK(d.validate_companion(base).is_ok());
            CHECK(d.meta_string("draft.arch") == "Qwen3DSparkModel");
            CHECK(d.meta_u64("draft.hidden_size") == 128u);
            CHECK(d.meta_u64("draft.block_size") == 7u);
            CHECK(d.meta_u64("draft.markov_rank") == 128u);
            CHECK(d.meta_string("draft.markov_head_type") == "vanilla");
            CHECK(d.meta_bool("draft.enable_confidence_head", false));
            CHECK(d.meta_bool("draft.sample_from_anchor", false));
            CHECK(d.meta_string("draft.target_layer_ids") == "0,1");
            CHECK(d.meta_string("draft.fc_tensor") == "fc.weight");
            CHECK(d.meta_u64("draft.fc_split") == 2u);
            CHECK_NEAR(d.meta_f64("draft.rope_theta"), 5000000.0, 1e-9);

            CHECK(find_entry(d, "fc.weight") == nullptr);
            const LoomTensorEntry* fc0 = find_entry(d, "fc.weight.0");
            const LoomTensorEntry* fc1 = find_entry(d, "fc.weight.1");
            const LoomTensorEntry* fc1s = find_entry(d, "fc.weight.1.scales");
            CHECK(fc0 != nullptr && fc1 != nullptr && fc1s != nullptr);
            if (fc0) {
                CHECK(fc0->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
                CHECK(fc0->layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK));
                CHECK(fc0->rank == 2u && fc0->dims[0] == 128 && fc0->dims[1] == 128);
                CHECK(fc0->byte_size == 128u * 128u / 2u);
            }
            if (fc1s) {
                CHECK(fc1s->raw_dtype == static_cast<uint32_t>(DType::FP16));
                CHECK(fc1s->rank == 2u && fc1s->dims[0] == 128 && fc1s->dims[1] == 4);
            }
            const LoomTensorEntry* mw1 = find_entry(d, "markov_head.markov_w1.weight");
            const LoomTensorEntry* mw2 = find_entry(d, "markov_head.markov_w2.weight");
            const LoomTensorEntry* confh = find_entry(d, "confidence_head.proj_h.weight");
            const LoomTensorEntry* confm = find_entry(d, "confidence_head.proj_m.weight");
            CHECK(mw1 && mw1->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(mw2 && mw2->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
            if (mw2) {
                CHECK(mw2->dims[0] == 32 && mw2->dims[1] == 128);
                CHECK(mw2->byte_size == 32u * 128u / 2u);
            }
            CHECK(confh && confh->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(confm && confm->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(d.quant_entries().size() == 10u);
            const LoomQuantEntry* qfc = d.find_quant_for_tensor("fc.weight.1");
            CHECK(qfc != nullptr);
            if (qfc) {
                CHECK(qfc->codec == "int4_sym_g32_fp16");
                CHECK(qfc->scale_tensor == "fc.weight.1.scales");
                CHECK(qfc->rot_kind == "rwht");
            }
            const LoomQuantEntry* qmw2 = d.find_quant_for_tensor("markov_head.markov_w2.weight");
            CHECK(qmw2 != nullptr);
            if (qmw2) CHECK(qmw2->scale_tensor == "markov_head.markov_w2.weight.scales");
            CHECK(d.find_quant_for_tensor("markov_head.markov_w1.weight") == nullptr);
            CHECK(d.find_quant_for_tensor("confidence_head.proj.weight") == nullptr);
        }
    }

    // --- 2c. Fused QKV/Gate+Up normalization, confidence split, own embed/head, context_window META.
    {
        const std::filesystem::path fdir = root / "draft_fused";
        CHECK(std::filesystem::create_directories(fdir));
        const std::string fcfg =
            "{"
            "\"architectures\":[\"Qwen3DSparkModel\"],"
            "\"model_type\":\"qwen3\","
            "\"hidden_size\":128,"
            "\"intermediate_size\":128,"
            "\"num_hidden_layers\":1,"
            "\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,"
            "\"head_dim\":32,"
            "\"vocab_size\":32,"
            "\"draft_vocab_size\":32,"
            "\"block_size\":7,"
            "\"mask_token_id\":5,"
            "\"markov_rank\":128,"
            "\"markov_head_type\":\"vanilla\","
            "\"enable_confidence_head\":true,"
            "\"confidence_head_with_markov\":true,"
            "\"sample_from_anchor\":true,"
            "\"context_window\":64,"
            "\"rms_norm_eps\":1e-06,"
            "\"rope_parameters\":{\"rope_theta\":5000000.0,\"rope_type\":\"default\"},"
            "\"target_layer_ids\":[0,1],"
            "\"num_target_layers\":2"
            "}";
        CHECK(write_text(fdir / "config.json", fcfg));
        std::map<std::string, TensorDef> ft;
        ft["fc.weight"] = make_tensor({128, 256}, 200);
        ft["hidden_norm.weight"] = make_tensor({128}, 201);
        ft["norm.weight"] = make_tensor({128}, 202);
        ft["embed_tokens.weight"] = make_tensor({32, 128}, 203);
        ft["lm_head.weight"] = make_tensor({32, 128}, 204);
        ft["layers.0.input_layernorm.weight"] = make_tensor({128}, 205);
        ft["layers.0.post_attention_layernorm.weight"] = make_tensor({128}, 206);
        ft["layers.0.self_attn.qkv_proj.weight"] = make_tensor({256, 128}, 207);
        ft["layers.0.self_attn.o_proj.weight"] = make_tensor({128, 128}, 208);
        ft["layers.0.self_attn.q_norm.weight"] = make_tensor({32}, 209);
        ft["layers.0.self_attn.k_norm.weight"] = make_tensor({32}, 210);
        ft["layers.0.mlp.gate_up_proj.weight"] = make_tensor({256, 128}, 211);
        ft["layers.0.mlp.down_proj.weight"] = make_tensor({128, 128}, 212);
        ft["markov_head.markov_w1.weight"] = make_tensor({32, 128}, 213);
        ft["markov_head.markov_w2.weight"] = make_tensor({32, 128}, 214);
        ft["confidence_head.proj.weight"] = make_tensor({1, 256}, 215);
        ft["confidence_head.proj.bias"] = make_tensor({1}, 216);
        CHECK(write_safetensors(fdir / "model.safetensors", ft));

        const std::filesystem::path fout = root / "draft_fused.loom";
        const std::vector<std::string> args = {
            "--model-dir", fdir.string(), "--out", fout.string(),
            "--role", "draft", "--companion-of", (root / "packed_q4.loom").string(),
            "--quant", "int4", "--group-size", "32", "--rot-block", "128",
        };
        CHECK(run_packer(packer_exe, args) == 0);
        LoomContainer d;
        Status st = LoomContainer::open_file(fout.string(), d);
        CHECK(st.is_ok());
        if (st.is_ok()) {
            CHECK(d.meta_u64("draft.context_window") == 64u);
            CHECK(find_entry(d, "layers.0.self_attn.qkv_proj.weight") == nullptr);
            CHECK(find_entry(d, "layers.0.mlp.gate_up_proj.weight") == nullptr);
            for (const char* n : {"layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight",
                                  "layers.0.self_attn.v_proj.weight", "layers.0.mlp.gate_proj.weight",
                                  "layers.0.mlp.up_proj.weight"}) {
                const LoomTensorEntry* te = find_entry(d, n);
                CHECK(te != nullptr);
                if (te) {
                    CHECK(te->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
                    CHECK(te->rank == 2u);
                }
            }
            const LoomTensorEntry* kp = find_entry(d, "layers.0.mlp.gate_proj.weight");
            const LoomTensorEntry* up = find_entry(d, "layers.0.mlp.up_proj.weight");
            CHECK(kp && up && kp->dims[0] == 128 && up->dims[0] == 128);
            CHECK(find_entry(d, "confidence_head.proj.weight") == nullptr);
            const LoomTensorEntry* ch = find_entry(d, "confidence_head.proj_h.weight");
            const LoomTensorEntry* cm = find_entry(d, "confidence_head.proj_m.weight");
            CHECK(ch && cm && ch->dims[0] == 1 && ch->dims[1] == 128 && cm->dims[0] == 1 && cm->dims[1] == 128);
            CHECK(ch && ch->raw_dtype == static_cast<uint32_t>(DType::BF16));
            const LoomTensorEntry* emb = find_entry(d, "embed_tokens.weight");
            const LoomTensorEntry* lmh = find_entry(d, "lm_head.weight");
            CHECK(emb && emb->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(lmh && lmh->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(d.quant_entries().size() == 10u);
        }
    }

    // --- 2d. Split LFM3-style pack: --model (text) + --vision (.vloom) + --audio (.aloom). ---
    {
        const std::filesystem::path sdir = root / "split_omni";
        const std::filesystem::path adir = sdir / "audio_tokenizer";
        CHECK(std::filesystem::create_directories(adir));
        const std::string scfg =
            "{"
            "\"model_type\":\"lfm3_omni\","
            "\"text_config\":{"
            "\"model_type\":\"lfm3\",\"hidden_size\":32,\"intermediate_size\":64,"
            "\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,"
            "\"head_dim\":8,\"vocab_size\":32,\"max_position_embeddings\":128,"
            "\"norm_eps\":1e-05,\"tie_word_embeddings\":true,"
            "\"layer_types\":[\"conv\",\"full_attention\"],\"conv_L_cache\":7,\"conv_bias\":false,"
            "\"sliding_window\":256,\"use_sandwich_norm\":true,"
            "\"rope_parameters\":{\"full_attention\":{\"rope_theta\":1000000.0,\"partial_rotary_factor\":0.5},"
            "\"sliding_attention\":{\"rope_theta\":10000.0}},"
            "\"bos_token_id\":1,\"eos_token_id\":2,\"pad_token_id\":0"
            "},"
            "\"vision_config\":{\"model_type\":\"lfm3_vl_vision\",\"hidden_size\":16,"
            "\"intermediate_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
            "\"num_key_value_heads\":1,\"patch_size\":4,\"in_channels\":3,\"layer_types\":[\"conv\"]},"
            "\"audio_encoder_config\":{\"model_type\":\"lfm3_omni_encoder\",\"hidden_size\":16,"
            "\"conv_channels\":8,\"num_mel_bins\":4,\"sliding_window\":8},"
            "\"depth_config\":{\"model_type\":\"lfm3\",\"hidden_size\":16,\"intermediate_size\":32,"
            "\"num_hidden_layers\":1,\"layer_types\":[\"full_attention\"]},"
            "\"num_codebooks\":2,\"codebook_size\":8,\"audio_token_id\":7,\"audio_out_token_id\":8,"
            "\"projector_hidden_size\":64,\"downsample_factor\":2,\"image_token_id\":9"
            "}";
        CHECK(write_text(sdir / "config.json", scfg));
        CHECK(write_text(sdir / "tokenizer.json", "{}"));
        CHECK(write_text(sdir / "chat_template.jinja", "{{ messages }}"));
        CHECK(write_text(adir / "config.json",
            "{\"model_type\":\"liquid_codec\",\"n_q\":2,\"sample_rate\":24000,\"fsq_levels\":[8,7]}"));
        std::map<std::string, TensorDef> st;
        st["model.language_model.embed_tokens.weight"] = make_tensor({32, 32}, 300);
        st["model.language_model.layers.0.conv.in_proj.weight"] = make_tensor({96, 32}, 301);
        st["model.language_model.layers.1.self_attn.q_proj.weight"] = make_tensor({32, 32}, 302);
        st["model.vision_tower.patchifier.weight"] = make_tensor({16, 3, 4, 4}, 303);
        st["model.vision_tower.layers.0.conv.conv.weight"] = make_tensor({16, 1, 3}, 304);
        st["model.multi_modal_projector.linear_1.weight"] = make_tensor({64, 128}, 305);
        st["model.audio_encoder.downsample.conv_in.weight"] = make_tensor({8, 1, 3, 3}, 306);
        st["model.audio_encoder.lfm.layers.0.conv.in_proj.weight"] = make_tensor({48, 128}, 307);
        st["model.audio_projector.linear_1.weight"] = make_tensor({64, 128}, 308);
        st["model.depth_decoder.depth_linear.weight"] = make_tensor({32, 128}, 309);
        st["model.depth_decoder.model.embedding_norm.weight"] = make_tensor({16}, 310);
        st["model.codebook_embedding.weight"] = make_tensor({8, 16}, 311);
        CHECK(write_safetensors(sdir / "model.safetensors", st));
        std::map<std::string, TensorDef> ct;
        ct["decoder.lin.weight"] = make_tensor({8, 128}, 320);
        ct["quantizer.project_in.weight"] = make_tensor({8, 128}, 321);
        CHECK(write_safetensors(adir / "model.safetensors", ct));

        const std::filesystem::path base_out = root / "split_text.loom";
        const std::filesystem::path vis_out = root / "split_vision.vloom";
        const std::filesystem::path aud_out = root / "split_audio.aloom";
        const std::vector<std::string> args = {
            "--model-dir", sdir.string(),
            "--model", base_out.string(), "--vision", vis_out.string(), "--audio", aud_out.string(),
            "--name", "SplitOmni", "--embed-tokenizer", "--no-checksums",
        };
        CHECK(run_packer(packer_exe, args) == 0);

        LoomContainer base;
        Status bst = LoomContainer::open_file(base_out.string(), base);
        CHECK(bst.is_ok());
        if (bst.is_ok()) {
            CHECK(!base.is_companion_only());
            CHECK(!base.is_vision_tower());
            CHECK(!base.is_audio_tower());
            CHECK(base.role() == "text");
            CHECK(base.meta_string("model.arch") == "lfm3");
            CHECK(base.meta_string("model.parent_arch") == "lfm3_omni");
            CHECK(base.meta_u64("model.hidden_size") == 32u);
            CHECK(base.meta_u64("model.conv_L_cache") == 7u);
            CHECK(base.meta_u64("model.sliding_window_size") == 256u);
            CHECK_NEAR(base.meta_f64("model.partial_rotary_factor"), 0.5, 1e-9);
            CHECK_NEAR(base.meta_f64("model.rope_theta_sliding"), 10000.0, 1e-9);
            CHECK(base.meta_bool("model.use_sandwich_norm", false));
            const auto comps = base.companions();
            CHECK(comps.size() == 2u &&
                  comps[0] == "split_vision.vloom" && comps[1] == "split_audio.aloom");
            CHECK(base.tokenizer().present);
            CHECK(base.tokenizer().bos_id == 1u && base.tokenizer().eos_id == 2u);
            CHECK(find_entry(base, "model.embed_tokens.weight") != nullptr);
            CHECK(find_entry(base, "model.language_model.embed_tokens.weight") == nullptr);
            CHECK(find_entry(base, "model.layers.0.conv.in_proj.weight") != nullptr);
            CHECK(find_entry(base, "model.vision_tower.patchifier.weight") == nullptr);
            CHECK(find_entry(base, "model.audio_encoder.downsample.conv_in.weight") == nullptr);
            CHECK(find_entry(base, "decoder.lin.weight") == nullptr);
        }

        LoomContainer vis;
        Status vst = LoomContainer::open_file(vis_out.string(), vis);
        CHECK(vst.is_ok());
        if (vst.is_ok() && bst.is_ok()) {
            CHECK(vis.is_companion_only());
            CHECK(vis.is_vision_tower());
            CHECK(!vis.is_audio_tower());
            CHECK(vis.role() == "vision");
            CHECK(vis.validate_companion(base).is_ok());
            CHECK(vis.meta_string("vision.arch") == "lfm3_vl_vision");
            CHECK(vis.meta_u64("vision.num_layers") == 1u);
            CHECK(vis.meta_u64("vision.hidden_size") == 16u);
            CHECK(find_entry(vis, "model.vision_tower.patchifier.weight") != nullptr);
            CHECK(find_entry(vis, "model.multi_modal_projector.linear_1.weight") != nullptr);
            CHECK(find_entry(vis, "model.embed_tokens.weight") == nullptr);
            CHECK(find_entry(vis, "model.audio_encoder.downsample.conv_in.weight") == nullptr);
        }

        LoomContainer aud;
        Status ast = LoomContainer::open_file(aud_out.string(), aud);
        CHECK(ast.is_ok());
        if (ast.is_ok() && bst.is_ok()) {
            CHECK(aud.is_companion_only());
            CHECK(aud.is_audio_tower());
            CHECK(!aud.is_vision_tower());
            CHECK(aud.role() == "audio");
            CHECK(aud.validate_companion(base).is_ok());
            CHECK(aud.meta_bool("audio.codec.present", false));
            CHECK(aud.meta_u64("audio.codec.tensors") == 2u);
            CHECK(aud.meta_string("audio.codec.arch") == "liquid_codec");
            CHECK(aud.meta_u64("audio.audio_token_id") == 7u);
            CHECK(find_entry(aud, "model.audio_encoder.downsample.conv_in.weight") != nullptr);
            CHECK(find_entry(aud, "model.codebook_embedding.weight") != nullptr);
            CHECK(find_entry(aud, "decoder.lin.weight") != nullptr);
            CHECK(find_entry(aud, "model.embed_tokens.weight") == nullptr);
            CHECK(find_entry(aud, "model.vision_tower.patchifier.weight") == nullptr);
            CHECK(aud.meta_string("audio.quant_mode") == "none");
        }

        // Quantized companions: vision INT8, audio INT4, with companion-only invocation.
        const std::filesystem::path qvis_out = root / "split_vision_i8.vloom";
        const std::filesystem::path qaud_out = root / "split_audio_i4.aloom";
        const std::vector<std::string> qargs = {
            "--model-dir", sdir.string(),
            "--vision", qvis_out.string(), "--audio", qaud_out.string(),
            "--companion-of", base_out.string(),
            "--vision-quant", "int8", "--audio-quant", "int4", "--no-checksums",
        };
        CHECK(run_packer(packer_exe, qargs) == 0);
        LoomContainer qv, qa;
        const Status qvs = LoomContainer::open_file(qvis_out.string(), qv);
        const Status qas = LoomContainer::open_file(qaud_out.string(), qa);
        CHECK(qvs.is_ok());
        CHECK(qas.is_ok());
        if (qvs.is_ok()) {
            CHECK(qv.is_companion_only());
            CHECK(qv.is_vision_tower());
            CHECK(qv.validate_companion(base).is_ok());
            CHECK(has_section(qv, kLoomTagQmet));
            CHECK(qv.meta_string("vision.quant_mode") == "int8");
            CHECK(qv.meta_u64("vision.quant_entries") > 0u);
            const LoomTensorEntry* w = find_entry(qv, "model.multi_modal_projector.linear_1.weight");
            CHECK(w && w->raw_dtype == static_cast<uint32_t>(DType::INT8));
            CHECK(qv.find_quant_for_tensor("model.multi_modal_projector.linear_1.weight") != nullptr);
            CHECK(find_entry(qv, "model.multi_modal_projector.linear_1.weight.scales") != nullptr);
        }
        if (qas.is_ok()) {
            CHECK(qa.is_companion_only());
            CHECK(qa.is_audio_tower());
            CHECK(qa.validate_companion(base).is_ok());
            CHECK(has_section(qa, kLoomTagQmet));
            CHECK(qa.meta_string("audio.quant_mode") == "int4");
            CHECK(qa.meta_u64("audio.quant_entries") > 0u);
            const LoomTensorEntry* aw = find_entry(qa, "model.depth_decoder.depth_linear.weight");
            CHECK(aw && aw->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
            CHECK(qa.find_quant_for_tensor("model.depth_decoder.depth_linear.weight") != nullptr);
            const LoomTensorEntry* cw = find_entry(qa, "decoder.lin.weight");
            CHECK(cw && cw->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
            const LoomTensorEntry* emb = find_entry(qa, "model.codebook_embedding.weight");
            CHECK(emb && emb->raw_dtype == static_cast<uint32_t>(DType::BF16));
        }
    }

    // --- 3. CLI validation and temp-file cleanup.
    {
        const std::filesystem::path out_bad_opt = root / "bad_opt.loom";
        std::vector<std::string> args = {
            "--model-dir", model_dir.string(), "--out", out_bad_opt.string(),
            "--quant", "int4", "--rot-block", "99",
        };
        CHECK(run_packer(packer_exe, args) != 0);
        CHECK(!std::filesystem::exists(out_bad_opt));
        CHECK(!std::filesystem::exists(std::filesystem::path(out_bad_opt.string() + ".tmp")));

        const std::filesystem::path out_bad_group = root / "bad_group.loom";
        args = {
            "--model-dir", model_dir.string(), "--out", out_bad_group.string(),
            "--quant", "int4", "--group-size", "48", "--rot-block", "0",
        };
        CHECK(run_packer(packer_exe, args) != 0);
        CHECK(!std::filesystem::exists(out_bad_group));
        CHECK(!std::filesystem::exists(std::filesystem::path(out_bad_group.string() + ".tmp")));

        // Malformed safetensors header must fail cleanly with no leftover temp/output file.
        const std::filesystem::path bad_model = root / "bad_model";
        CHECK(std::filesystem::create_directories(bad_model));
        CHECK(write_text(bad_model / "config.json", kConfigJson));
        {
            std::ofstream bf(bad_model / "model.safetensors", std::ios::binary | std::ios::trunc);
            write_u64_le(bf, 1000000000ull); // absurd header length
        }
        const std::filesystem::path out_bad_model = root / "bad_model.loom";
        args = {
            "--model-dir", bad_model.string(), "--out", out_bad_model.string(), "--quant", "int4",
        };
        CHECK(run_packer(packer_exe, args) != 0);
        CHECK(!std::filesystem::exists(out_bad_model));
        CHECK(!std::filesystem::exists(std::filesystem::path(out_bad_model.string() + ".tmp")));
    }

    // --- 4. Per-tensor JSON --quant-rules / --tensor-types overrides.
    {
        const std::filesystem::path rules_path = root / "quant_rules.json";
        const std::string kRulesJson =
            "{"
            "  \"version\": 1,"
            "  \"rules\": ["
            "    {\"pattern\": \"self_attn\\\\.q_proj\\\\.weight$\", \"dtype\": \"bf16\", \"comment\": \"keep q dense\"},"
            "    {\"pattern\": \"self_attn\\\\.k_proj\\\\.weight$\", \"dtype\": \"int4\", \"group_size\": 0, \"rot_block\": 0, \"qmin\": -7, \"mse_clip\": true},"
            "    {\"pattern\": \"self_attn\\\\.v_proj\\\\.weight$\", \"dtype\": \"int4\", \"group_size\": 32, \"rot_block\": 128, \"rot_seed\": 42},"
            "    {\"pattern\": \"experts\\\\.gate_proj\\\\.weight$\", \"dtype\": \"int8\", \"rot_block\": 0},"
            "    {\"pattern\": \"experts\\\\.up_proj\\\\.weight$\", \"dtype\": \"bf16\"},"
            "    {\"pattern\": \"experts\\\\.down_proj\\\\.weight$\", \"dtype\": \"int4\", \"group_size\": 0, \"rot_block\": 128, \"rot_seed\": 99, \"mse_clip\": true},"
            "    {\"pattern\": \"^lm_head\\\\.weight$\", \"dtype\": \"int8\", \"rot_block\": 128, \"rot_seed\": 7}"
            "  ]"
            "}";
        CHECK(write_text(rules_path, kRulesJson));

        const std::filesystem::path out_rules = root / "packed_rules.loom";
        std::vector<std::string> args = {
            "--model-dir", model_dir.string(), "--out", out_rules.string(),
            "--quant", "int4", "--quant-rules", rules_path.string(),
        };
        CHECK(run_packer(packer_exe, args) == 0);

        LoomContainer c;
        const Status st = LoomContainer::open_file(out_rules.string(), c);
        CHECK(st.is_ok());
        if (st.is_ok()) {
            CHECK(c.verify_checksums().is_ok());
            CHECK(c.meta_u64("model.quant_rules_count") == 7u);

            // q_proj forced BF16 dense
            const LoomTensorEntry* q = find_entry(c, "model.layers.0.self_attn.q_proj.weight");
            CHECK(q && q->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(c.find_quant_for_tensor("model.layers.0.self_attn.q_proj.weight") == nullptr);

            // k_proj forced per-channel INT4, rot_block=0, qmin=-7, mse_clip=true
            const LoomTensorEntry* k = find_entry(c, "model.layers.0.self_attn.k_proj.weight");
            CHECK(k && k->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
            const LoomQuantEntry* kq = c.find_quant_for_tensor("model.layers.0.self_attn.k_proj.weight");
            CHECK(kq && kq->codec == "int4_sym_pc_fp16");
            CHECK(kq && kq->group_size == 128u);
            CHECK(kq && kq->qmin == -7);
            CHECK(kq && kq->rot_kind == "none");

            // v_proj forced g32 INT4, rot_block=128, rot_seed=42
            const LoomQuantEntry* vq = c.find_quant_for_tensor("model.layers.0.self_attn.v_proj.weight");
            CHECK(vq && vq->codec == "int4_sym_g32_fp16");
            CHECK(vq && vq->group_size == 32u);
            CHECK(vq && vq->rot_kind == "rwht");
            CHECK(vq && vq->rot_block == 128u);
            CHECK(vq && vq->rot_seed == 42u);

            // o_proj falls through to default CLI int4 g32 rot_block=128 seed=1337
            const LoomQuantEntry* oq = c.find_quant_for_tensor("model.layers.0.self_attn.o_proj.weight");
            CHECK(oq && oq->codec == "int4_sym_g32_fp16");
            CHECK(oq && oq->rot_kind == "rwht");
            CHECK(oq && oq->rot_seed == 1337u);

            // Stacked experts: gate_proj -> 3D INT8 [2,128,128], scales [2,128], rot=none
            const LoomTensorEntry* eg = find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight");
            CHECK(eg && eg->raw_dtype == static_cast<uint32_t>(DType::INT8));
            CHECK(eg && eg->rank == 3u && eg->dims[0] == 2 && eg->dims[1] == 128 && eg->dims[2] == 128);
            const LoomTensorEntry* egs = find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight.scales");
            CHECK(egs && egs->rank == 2u && egs->dims[0] == 2 && egs->dims[1] == 128);
            const LoomQuantEntry* egq = c.find_quant_for_tensor("model.layers.0.mlp.experts.gate_proj.weight");
            CHECK(egq && egq->codec == "int8_sym_pc_fp16");
            CHECK(egq && egq->rot_kind == "none");

            // Stacked experts: up_proj -> 3D BF16 dense
            const LoomTensorEntry* eu = find_entry(c, "model.layers.0.mlp.experts.up_proj.weight");
            CHECK(eu && eu->raw_dtype == static_cast<uint32_t>(DType::BF16));
            CHECK(eu && eu->rank == 3u && eu->dims[0] == 2 && eu->dims[1] == 128 && eu->dims[2] == 128);
            CHECK(c.find_quant_for_tensor("model.layers.0.mlp.experts.up_proj.weight") == nullptr);

            // Stacked experts: down_proj -> 3D per-channel INT4 with RWHT seed 99
            const LoomTensorEntry* ed = find_entry(c, "model.layers.0.mlp.experts.down_proj.weight");
            CHECK(ed && ed->raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G));
            CHECK(ed && ed->rank == 3u && ed->dims[0] == 2 && ed->dims[1] == 128 && ed->dims[2] == 128);
            const LoomQuantEntry* edq = c.find_quant_for_tensor("model.layers.0.mlp.experts.down_proj.weight");
            CHECK(edq && edq->codec == "int4_sym_pc_fp16");
            CHECK(edq && edq->rot_kind == "rwht" && edq->rot_seed == 99u);

            // lm_head forced INT8 with RWHT seed 7
            const LoomTensorEntry* lh = find_entry(c, "lm_head.weight");
            CHECK(lh && lh->raw_dtype == static_cast<uint32_t>(DType::INT8));
            const LoomQuantEntry* lhq = c.find_quant_for_tensor("lm_head.weight");
            CHECK(lhq && lhq->codec == "int8_sym_pc_fp16");
            CHECK(lhq && lhq->rot_kind == "rwht" && lhq->rot_seed == 7u);
        }

        // Bare JSON array format + --tensor-types alias.
        const std::filesystem::path arr_rules_path = root / "quant_rules_arr.json";
        CHECK(write_text(arr_rules_path,
                         "[{\"pattern\": \"q_proj\", \"dtype\": \"int8\", \"rot_block\": 0},"
                         " {\"pattern\": \"q_proj\", \"dtype\": \"bf16\"}]"));
        const std::filesystem::path out_alias = root / "packed_rules_alias.loom";
        args = {
            "--model-dir", model_dir.string(), "--out", out_alias.string(),
            "--tensor-types", arr_rules_path.string(), "--no-checksums",
        };
        CHECK(run_packer(packer_exe, args) == 0);
        LoomContainer ca;
        const Status cas = LoomContainer::open_file(out_alias.string(), ca);
        CHECK(cas.is_ok());
        if (cas.is_ok()) {
            // First match wins: int8 beats subsequent bf16 rule.
            const LoomTensorEntry* q = find_entry(ca, "model.layers.0.self_attn.q_proj.weight");
            CHECK(q && q->raw_dtype == static_cast<uint32_t>(DType::INT8));
            const LoomQuantEntry* qq = ca.find_quant_for_tensor("model.layers.0.self_attn.q_proj.weight");
            CHECK(qq && qq->rot_kind == "none");
        }

        // Negative checks: invalid regex, unknown key, invalid dtype, option mismatch, --quant none.
        auto check_bad_rules = [&](const std::string& label, const std::string& json,
                                   const std::string& extra_flag = "") {
            const std::filesystem::path rp = root / ("bad_" + label + ".json");
            const std::filesystem::path op = root / ("bad_" + label + ".loom");
            CHECK(write_text(rp, json));
            std::vector<std::string> bargs = {
                "--model-dir", model_dir.string(), "--out", op.string(),
                "--quant-rules", rp.string(),
            };
            if (!extra_flag.empty()) {
                bargs.push_back("--quant");
                bargs.push_back(extra_flag);
            }
            CHECK(run_packer(packer_exe, bargs) != 0);
            CHECK(!std::filesystem::exists(op));
            CHECK(!std::filesystem::exists(std::filesystem::path(op.string() + ".tmp")));
        };
        check_bad_rules("regex", "[{\"pattern\": \"[unclosed\", \"dtype\": \"int8\"}]");
        check_bad_rules("key", "[{\"pattern\": \"q_proj\", \"dtype\": \"int8\", \"bogus\": 1}]");
        check_bad_rules("dtype", "[{\"pattern\": \"q_proj\", \"dtype\": \"fp4\"}]");
        check_bad_rules("opt", "[{\"pattern\": \"q_proj\", \"dtype\": \"bf16\", \"mse_clip\": true}]");
        check_bad_rules("none", "[{\"pattern\": \"q_proj\", \"dtype\": \"int8\"}]", "none");
    }

    // --- 5. Easy INT3 modes: --quant int3_g32 / int3_g64.
    for (const auto& [qmode, gexp] : std::vector<std::pair<std::string, uint32_t>>{
             {"int3_g32", 32u}, {"int3_g64", 64u}}) {
        const std::filesystem::path out_path = root / ("packed_" + qmode + ".loom");
        const std::vector<std::string> args = {
            "--model-dir", model_dir.string(), "--out", out_path.string(),
            "--quant", qmode, "--no-checksums",
        };
        const int rc = run_packer(packer_exe, args);
        CHECK(rc == 0);
        LoomContainer c;
        Status st = LoomContainer::open_file(out_path.string(), c);
        CHECK(st.is_ok());
        if (!st.is_ok()) continue;
        const LoomTensorEntry* qw = find_entry(c, "model.layers.0.self_attn.q_proj.weight");
        CHECK(qw && qw->raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ));
        CHECK(c.meta_string("model.quant_codec") == "int3_g" + std::to_string(gexp) + "_fp8");
        const LoomQuantEntry* qe = c.find_quant_for_tensor("model.layers.0.self_attn.q_proj.weight");
        CHECK(qe && qe->group_size == gexp);
        const LoomTensorEntry* ew = find_entry(c, "model.layers.0.mlp.experts.gate_proj.weight");
        CHECK(ew && ew->raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ));
        const LoomQuantEntry* ee = c.find_quant_for_tensor("model.layers.0.mlp.experts.gate_proj.weight");
        CHECK(ee && ee->group_size == gexp);
        CHECK(c.find_quant_for_tensor("model.embed_tokens.weight") == nullptr);
        CHECK(c.find_quant_for_tensor("lm_head.weight") == nullptr);
    }

    // --- 6. Muse Glimmer INT3 pack with streaming smooth calibration.
    {
        const std::filesystem::path muse_dir = root / "muse";
        CHECK(std::filesystem::create_directories(muse_dir));
        CHECK(write_safetensors(muse_dir / "model.safetensors", make_muse_tensors()));
        CHECK(write_text(muse_dir / "config.json", kMuseConfigJson));
        const std::filesystem::path out_path = root / "muse_cal.loom";
        const std::vector<std::string> args = {
            "--model-dir", muse_dir.string(), "--out", out_path.string(),
            "--quant", "int3_g32", "--calib-ids", "1,2,3,4,5,6,7,8",
            "--calib-tokens", "8", "--calib-seq-len", "4", "--calib-device", "cpu",
            "--no-checksums",
        };
        const int rc = run_packer(packer_exe, args);
        CHECK(rc == 0);
        LoomContainer c;
        Status st = LoomContainer::open_file(out_path.string(), c);
        CHECK(st.is_ok());
        if (st.is_ok()) {
            CHECK(c.meta_string("model.arch") == "muse_glimmer");
            const LoomTensorEntry* qw =
                find_entry(c, "model.language_model.layers.0.self_attn.q_proj.weight");
            CHECK(qw && qw->raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ));
            const LoomQuantEntry* qe =
                c.find_quant_for_tensor("model.language_model.layers.0.self_attn.q_proj.weight");
            const LoomQuantEntry* ge =
                c.find_quant_for_tensor("model.language_model.layers.0.self_attn.gate_proj.weight");
            CHECK(qe && !qe->smooth_tensor.empty());
            CHECK(ge && ge->smooth_tensor == qe->smooth_tensor);
            if (qe && !qe->smooth_tensor.empty()) {
                CHECK(find_entry(c, qe->smooth_tensor) != nullptr);
            }
            for (int l = 0; l < 2; ++l) {
                const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
                const LoomQuantEntry* og = c.find_quant_for_tensor(lp + "mlp.gate_proj.weight");
                const LoomQuantEntry* ou = c.find_quant_for_tensor(lp + "mlp.up_proj.weight");
                const LoomQuantEntry* od = c.find_quant_for_tensor(lp + "mlp.down_proj.weight");
                CHECK(og && ou && od && og->smooth_tensor == ou->smooth_tensor &&
                      !od->smooth_tensor.empty());
            }
        }
    }

    TEST_MAIN_END();
}
