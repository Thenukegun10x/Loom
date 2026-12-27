#include "loom/loom_container.hpp"
#include "loom/loom_quant.hpp"
#include "loom/weight_store.hpp"

#include "../src/io/loom_json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace loom;

namespace {

using io_internal::JsonParser;
using io_internal::JsonValue;

constexpr size_t kZeroChunk = 1u << 20;

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float e4m3fn_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0Fu;
    const int mant = b & 0x07u;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -9);
    if (exp == 15 && mant == 7) return 0.0f;
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

bool read_file_bytes(const std::filesystem::path& p, std::vector<uint8_t>& out) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return sz == 0 || in.read(reinterpret_cast<char*>(out.data()), sz).good();
}

bool read_file_text(const std::filesystem::path& p, std::string& out) {
    std::vector<uint8_t> b;
    if (!read_file_bytes(p, b)) return false;
    out.assign(reinterpret_cast<const char*>(b.data()), b.size());
    return true;
}

bool read_slice(std::ifstream& in, uint64_t off, void* dst, size_t n) {
    in.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    return in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)).good();
}

bool write_zeros(std::ofstream& out, uint64_t n, uint32_t& crc, bool do_crc) {
    static const std::vector<uint8_t> z(kZeroChunk, 0u);
    while (n > 0) {
        const size_t c = static_cast<size_t>(std::min<uint64_t>(n, z.size()));
        if (!out.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(c))) return false;
        if (do_crc) crc = loom_crc32c_update(crc, z.data(), c);
        n -= c;
    }
    return true;
}

bool write_section(std::ofstream& out, uint32_t tag, uint32_t align,
                   const std::vector<uint8_t>& bytes, bool do_crc, LoomSectionEntry& ent) {
    const uint64_t cur = static_cast<uint64_t>(out.tellp());
    const uint64_t off = align_up(static_cast<size_t>(cur), align);
    if (off > cur) {
        uint32_t dummy = 0;
        if (!write_zeros(out, off - cur, dummy, false)) return false;
    }
    if (!bytes.empty() &&
        !out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        return false;
    }
    ent.tag = tag;
    ent.flags = 0;
    ent.offset = off;
    ent.byte_size = bytes.size();
    ent.crc32c = do_crc ? loom_crc32c(bytes.data(), bytes.size()) : 0u;
    return true;
}

struct RawTensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t byte_size = 0;
};

bool scan_safetensors_raw(const std::filesystem::path& path,
                          std::map<std::string, RawTensorInfo>& out_map) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "failed opening safetensors: %s\n", path.string().c_str());
        return false;
    }
    uint64_t hlen = 0;
    if (!in.read(reinterpret_cast<char*>(&hlen), 8) || hlen == 0 || hlen > (64ull << 20)) {
        std::fprintf(stderr, "invalid safetensors header len\n");
        return false;
    }
    std::string hjson(static_cast<size_t>(hlen), '\0');
    if (!in.read(hjson.data(), static_cast<std::streamsize>(hlen))) {
        std::fprintf(stderr, "failed reading safetensors header\n");
        return false;
    }
    JsonValue root;
    JsonParser parser(hjson);
    if (!parser.parse(root).is_ok() || !root.is_object()) {
        std::fprintf(stderr, "failed parsing safetensors header JSON\n");
        return false;
    }
    const uint64_t data_base = 8u + hlen;
    for (const auto& [k, v] : std::get<io_internal::JsonObject>(root.v)) {
        if (k == "__metadata__" || !v.is_object()) continue;
        RawTensorInfo info;
        info.name = k;
        const JsonValue* dt = v.get("dtype");
        const JsonValue* sh = v.get("shape");
        const JsonValue* os = v.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !os || !os->is_array()) return false;
        const auto& os_arr = std::get<io_internal::JsonArray>(os->v);
        if (os_arr.size() != 2) return false;
        info.dtype = std::get<std::string>(dt->v);
        for (const JsonValue& d : std::get<io_internal::JsonArray>(sh->v)) {
            info.shape.push_back(static_cast<int64_t>(std::get<double>(d.v)));
        }
        const uint64_t s = static_cast<uint64_t>(std::get<double>(os_arr[0].v));
        const uint64_t e = static_cast<uint64_t>(std::get<double>(os_arr[1].v));
        info.offset = data_base + s;
        info.byte_size = e - s;
        out_map.emplace(k, std::move(info));
    }
    return true;
}

bool is_dense_int8_target(const std::string& name) {
    if (name == "model.llm.unembed.weight") return true;
    if (name.rfind("model.llm.layers.", 0) != 0) return false;
    return name.ends_with(".attn.wq_du.weight") ||
           name.ends_with(".attn.wk_dv.weight") ||
           name.ends_with(".attn.wv_dv.weight") ||
           name.ends_with(".attn.wr_du.weight") ||
           name.ends_with(".attn.gate_attn.weight") ||
           name.ends_with(".attn.wo_ud.weight");
}

bool is_fp32_cast_target(const std::string& name) {
    return name.ends_with(".mlp.gate.weight") ||
           name.ends_with(".forget_weight") ||
           name.ends_with(".gain_weight") ||
           name.ends_with(".k_sconv.weight") ||
           name.ends_with(".v_sconv.weight") ||
           name.ends_with(".attn_sconv.weight") ||
           name.ends_with(".mlp_sconv.weight") ||
           name.ends_with(".k_sconv.static_w") ||
           name.ends_with(".v_sconv.static_w");
}

int parse_layer_idx(const std::string& name) {
    constexpr std::string_view kP = "model.llm.layers.";
    if (name.rfind(kP, 0) != 0) return -1;
    size_t pos = kP.size();
    int val = 0;
    bool any = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        val = val * 10 + (name[pos] - '0');
        ++pos;
        any = true;
    }
    return any ? val : -1;
}

void quant_mxfp8_to_i8_mt(const uint8_t* w_fp8, const uint8_t* s_e8m0,
                          int64_t E, int64_t N, int64_t K,
                          std::vector<int8_t>& q_out, std::vector<uint16_t>& sc_f16) {
    const int64_t ng = K / 32;
    q_out.resize(static_cast<size_t>(E) * N * K);
    sc_f16.resize(static_cast<size_t>(E) * N * 1);
    const unsigned n_threads = std::max(1u, std::min<unsigned>(8u, std::thread::hardware_concurrency()));
    auto worker = [&](int64_t e0, int64_t e1) {
        std::vector<float> row(static_cast<size_t>(K));
        for (int64_t e = e0; e < e1; ++e) {
            for (int64_t n = 0; n < N; ++n) {
                const size_t w_base = (static_cast<size_t>(e) * N + n) * K;
                const size_t s_base = (static_cast<size_t>(e) * N + n) * ng;
                float amax = 0.0f;
                for (int64_t g = 0; g < ng; ++g) {
                    const float bscale = std::ldexp(1.0f, static_cast<int>(s_e8m0[s_base + g]) - 127);
                    for (int64_t i = 0; i < 32; ++i) {
                        const float v = e4m3fn_to_f32(w_fp8[w_base + g * 32 + i]) * bscale;
                        row[static_cast<size_t>(g * 32 + i)] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                }
                const uint16_t sf16 = float_to_f16_bits(amax > 0.0f ? (amax / 127.0f) : 0.0f);
                const float sc = f16_bits_to_float(sf16);
                const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                sc_f16[static_cast<size_t>(e) * N + n] = sf16;
                for (int64_t k = 0; k < K; ++k) {
                    int32_t q = static_cast<int32_t>(std::nearbyint(row[static_cast<size_t>(k)] * inv_sc));
                    q = std::clamp(q, -127, 127);
                    q_out[w_base + k] = static_cast<int8_t>(q);
                }
            }
        }
    };
    std::vector<std::thread> ts;
    const int64_t chunk = (E + n_threads - 1) / n_threads;
    for (unsigned t = 0; t < n_threads; ++t) {
        const int64_t e0 = t * chunk;
        const int64_t e1 = std::min(E, e0 + chunk);
        if (e0 < e1) ts.emplace_back(worker, e0, e1);
    }
    for (auto& th : ts) th.join();
}

void write_bf16_as_f32(const std::vector<uint8_t>& raw_bf16, std::vector<uint8_t>& out_f32) {
    const size_t n = raw_bf16.size() / 2u;
    out_f32.resize(n * 4u);
    const auto* src = reinterpret_cast<const uint16_t*>(raw_bf16.data());
    auto* dst = reinterpret_cast<float*>(out_f32.data());
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
}

DType raw_st_dtype_to_loom(const std::string& dt) {
    if (dt == "F32") return DType::FP32;
    if (dt == "F16") return DType::FP16;
    if (dt == "BF16") return DType::BF16;
    if (dt == "I8") return DType::INT8;
    if (dt == "I32") return DType::INT32;
    if (dt == "F8_E4M3") return DType::FP8_E4M3;
    return DType::Invalid;
}

LoomTensorEntry make_entry(const std::string& name, DType dt, LayoutKind layout,
                           const std::vector<int64_t>& shape, uint64_t byte_size) {
    LoomTensorEntry e;
    e.name = name;
    e.raw_dtype = static_cast<uint32_t>(dt);
    e.dtype = dt;
    e.layout_kind = static_cast<uint32_t>(layout);
    e.rank = static_cast<uint32_t>(shape.size());
    for (size_t i = 0; i < shape.size() && i < kMaxRank; ++i) e.dims[i] = shape[i];
    e.byte_size = byte_size;
    return e;
}

constexpr uint32_t kPackedScaleMagic = 0x31534346u;  // "FCS1" little-endian

uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); }

bool pack_fp8_row_delta(const std::vector<uint8_t>& raw, const std::vector<int64_t>& shape,
                        std::vector<uint8_t>& out, uint64_t* out_raw_bytes,
                        uint64_t* out_rows4, uint64_t* out_rows6, uint64_t* out_rows8) {
    if (shape.size() != 3 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) return false;
    if ((shape[2] % 4) != 0) return false;
    const size_t rows = static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[1]);
    const size_t rowlen = static_cast<size_t>(shape[2]);
    if (raw.size() != rows * rowlen) return false;
    if (rows > 0xFFFFFFFFu || rowlen > 0xFFFFFFFFu) return false;

    const uint64_t base_off = 64u;
    const uint64_t offs_off = base_off + align_up_u64(rows, 4u);
    const uint64_t data_off = align_up_u64(offs_off + 4u * rows, 256u);

    std::vector<uint8_t> bases(rows, 0);
    std::vector<uint32_t> offs(rows, 0);
    std::vector<uint8_t> data;
    data.reserve(rows * ((rowlen * 5u) / 8u + 4u));
    uint64_t n4 = 0, n6 = 0, n8 = 0;

    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row = raw.data() + r * rowlen;
        uint8_t mn = 255, mx = 0;
        for (size_t i = 0; i < rowlen; ++i) {
            if (row[i] < mn) mn = row[i];
            if (row[i] > mx) mx = row[i];
        }
        const uint32_t range = static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn);
        const uint32_t code = (range <= 15u) ? 0u : ((range <= 63u) ? 1u : 2u);
        const size_t nbytes = (code == 0u) ? (rowlen / 2u)
                                           : (code == 1u ? ((rowlen * 6u + 7u) / 8u) : rowlen);
        const size_t stride = align_up_u64(nbytes, 4u);
        const uint64_t off = data.size();
        if (off > 0x3FFFFFFFu || (off & 3u) != 0) return false;
        offs[r] = static_cast<uint32_t>(off) | code;
        bases[r] = mn;
        data.resize(static_cast<size_t>(off + stride), 0u);
        uint8_t* dst = data.data() + off;
        if (code == 0u) {
            ++n4;
            for (size_t i = 0; i < rowlen; ++i) {
                const uint8_t d = static_cast<uint8_t>(row[i] - mn);
                if (d > 15u) return false;
                dst[i >> 1] = static_cast<uint8_t>(dst[i >> 1] | (d << ((i & 1u) * 4u)));
            }
        } else if (code == 1u) {
            ++n6;
            uint32_t acc = 0;
            int nbits = 0;
            size_t o = 0;
            for (size_t i = 0; i < rowlen; ++i) {
                const uint8_t d = static_cast<uint8_t>(row[i] - mn);
                if (d > 63u) return false;
                acc |= static_cast<uint32_t>(d) << nbits;
                nbits += 6;
                while (nbits >= 8) {
                    dst[o++] = static_cast<uint8_t>(acc & 0xFFu);
                    acc >>= 8;
                    nbits -= 8;
                }
            }
            if (nbits > 0) dst[o++] = static_cast<uint8_t>(acc & 0xFFu);
            if (o != nbytes) return false;
        } else {
            ++n8;
            std::memcpy(dst, row, rowlen);
        }
        // Decode back the packed row and verify exact equality before emitting.
        for (size_t i = 0; i < rowlen; ++i) {
            uint32_t d = 0;
            if (code == 0u) {
                d = (dst[i >> 1] >> ((i & 1u) * 4u)) & 15u;
            } else if (code == 1u) {
                const size_t bitpos = i * 6u;
                const size_t bi = bitpos >> 3;
                const uint32_t sh = static_cast<uint32_t>(bitpos & 7u);
                uint32_t v = dst[bi];
                if (bi + 1u < stride && sh > 2u) v |= static_cast<uint32_t>(dst[bi + 1u]) << 8;
                d = (v >> sh) & 63u;
            } else {
                d = row[i] - mn;
            }
            if (code != 2u && static_cast<uint8_t>(mn + d) != row[i]) return false;
        }
    }

    const uint64_t total = align_up_u64(data_off + data.size() + 8u, 4u);
    out.assign(static_cast<size_t>(total), 0u);
    uint32_t hdr[16] = {};
    hdr[0] = kPackedScaleMagic;
    hdr[1] = 1u;
    hdr[2] = static_cast<uint32_t>(rows);
    hdr[3] = static_cast<uint32_t>(rowlen);
    hdr[4] = static_cast<uint32_t>(base_off / 4u);
    hdr[5] = static_cast<uint32_t>(offs_off / 4u);
    hdr[6] = static_cast<uint32_t>(data_off / 4u);
    hdr[7] = static_cast<uint32_t>(total);
    std::memcpy(out.data(), hdr, sizeof(hdr));
    std::memcpy(out.data() + base_off, bases.data(), rows);
    std::memcpy(out.data() + offs_off, offs.data(), offs.size() * sizeof(uint32_t));
    std::memcpy(out.data() + data_off, data.data(), data.size());
    if (out_raw_bytes) *out_raw_bytes = rows * rowlen;
    if (out_rows4) *out_rows4 = n4;
    if (out_rows6) *out_rows6 = n6;
    if (out_rows8) *out_rows8 = n8;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir, out_path;
    bool do_crc = true;
    uint32_t rot_block = 0u;
    uint64_t rot_seed = 1337u;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--no-checksums") do_crc = false;
        else if (a == "--rot-block" && i + 1 < argc) rot_block = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--rot-seed" && i + 1 < argc) rot_seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else {
            std::fprintf(stderr, "Usage: loom_pack_inkling --model-dir <dir> --out <file.loom> [--no-checksums] [--rot-block 0|128] [--rot-seed <u64>]\n");
            return 2;
        }
    }
    if (model_dir.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: loom_pack_inkling --model-dir <dir> --out <file.loom> [--no-checksums] [--rot-block 0|128] [--rot-seed <u64>]\n");
        return 2;
    }
    if (rot_block != 0u && rot_block != 128u) {
        std::fprintf(stderr, "--rot-block must be 0 or 128 (got %u)\n", rot_block);
        return 2;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::filesystem::path mdir(model_dir);

    std::string cfg_text;
    if (!read_file_text(mdir / "config.json", cfg_text)) {
        std::fprintf(stderr, "failed reading config.json\n");
        return 1;
    }
    JsonValue cfg_root;
    {
        JsonParser p(cfg_text);
        if (!p.parse(cfg_root).is_ok() || !cfg_root.is_object()) {
            std::fprintf(stderr, "invalid config.json\n");
            return 1;
        }
    }
    const JsonValue* tc = cfg_root.get("text_config");
    if (!tc || !tc->is_object()) {
        std::fprintf(stderr, "missing text_config in config.json\n");
        return 1;
    }
    auto gi = [&](const JsonValue& obj, const char* k, uint64_t def) -> uint64_t {
        const JsonValue* v = obj.get(k);
        return (v && v->is_number()) ? static_cast<uint64_t>(std::get<double>(v->v)) : def;
    };
    auto gf = [&](const JsonValue& obj, const char* k, double def) -> double {
        const JsonValue* v = obj.get(k);
        return (v && v->is_number()) ? std::get<double>(v->v) : def;
    };

    const uint64_t hidden_size = gi(*tc, "hidden_size", 2304);
    const uint64_t num_layers = gi(*tc, "num_hidden_layers", 24);
    const uint64_t vocab_size = gi(*tc, "vocab_size", 201024);
    const uint64_t unpadded_vocab = gi(*tc, "unpadded_vocab_size", vocab_size);
    const uint64_t num_heads = gi(*tc, "num_attention_heads", 24);
    const uint64_t num_kv_heads = gi(*tc, "num_key_value_heads", 8);
    const uint64_t head_dim = gi(*tc, "head_dim", 128);
    const uint64_t d_rel = gi(*tc, "d_rel", 16);
    const uint64_t rel_extent = gi(*tc, "rel_extent", 1024);
    const uint64_t sliding_window = gi(*tc, "sliding_window_size", 1024);
    const uint64_t n_routed = gi(*tc, "n_routed_experts", 128);
    const uint64_t top_k = gi(*tc, "num_experts_per_tok", 8);
    const uint64_t moe_inter = gi(*tc, "intermediate_size", 1152);
    const uint64_t sconv_k = gi(*tc, "sconv_kernel_size", 4);
    const uint64_t attn_res_blk = gi(*tc, "n_layers_per_attn_res_block", 6);
    const uint64_t log_floor = gi(*tc, "log_scaling_n_floor", 8192);
    const double log_alpha = gf(*tc, "log_scaling_alpha", 0.1);
    const double rms_eps = gf(*tc, "rms_norm_eps", 1e-6);
    const double qk_clip = gf(*tc, "qk_l2_clip_threshold", 22.627416997969522);
    const double rel_clip = gf(*tc, "rel_l2_clip_threshold", 8.0);
    const double g_cap = gf(*tc, "mlp_gate_softcap", 4.0);
    const double u_cap = gf(*tc, "mlp_up_softcap", 25.0);
    const double final_cap = gf(*tc, "final_logit_softcapping", 30.0);
    const double route_scale = gf(*tc, "route_scale", 8.0);

    uint64_t loop_start = 6, loop_end = 18, loop_passes = 3, loop_gate_rank = 64;
    if (const JsonValue* lc = tc->get("loop_config"); lc && lc->is_object()) {
        loop_start = gi(*lc, "core_start", 6);
        loop_end = gi(*lc, "core_end", 18);
        loop_passes = gi(*lc, "num_passes", 3);
        loop_gate_rank = gi(*lc, "gate_rank", 64);
    }
    std::vector<uint64_t> local_ids;
    if (const JsonValue* lv = tc->get("local_layer_ids"); lv && lv->is_array()) {
        for (const JsonValue& x : std::get<io_internal::JsonArray>(lv->v)) {
            local_ids.push_back(static_cast<uint64_t>(std::get<double>(x.v)));
        }
    }

    const std::filesystem::path st_path = mdir / "model-00001-of-00001.safetensors";
    std::map<std::string, RawTensorInfo> st_map;
    if (!scan_safetensors_raw(st_path, st_map)) return 1;
    std::ifstream st_in(st_path, std::ios::binary);
    if (!st_in) return 1;

    // Build META.
    const uint64_t nvfp4_layer_end = 20;
    std::vector<std::pair<std::string, LoomMetaValue>> meta = {
        {"model.name", LoomMetaValue::make_string("Inkling-2-Mini")},
        {"model.arch", LoomMetaValue::make_string("inkling2_loop")},
        {"model.dtype", LoomMetaValue::make_string("bf16")},
        {"model.hidden_size", LoomMetaValue::make_u64(hidden_size)},
        {"model.intermediate_size", LoomMetaValue::make_u64(moe_inter)},
        {"model.moe_intermediate_size", LoomMetaValue::make_u64(moe_inter)},
        {"model.num_layers", LoomMetaValue::make_u64(num_layers)},
        {"model.num_attention_heads", LoomMetaValue::make_u64(num_heads)},
        {"model.num_kv_heads", LoomMetaValue::make_u64(num_kv_heads)},
        {"model.head_dim", LoomMetaValue::make_u64(head_dim)},
        {"model.vocab_size", LoomMetaValue::make_u64(vocab_size)},
        {"model.unpadded_vocab_size", LoomMetaValue::make_u64(unpadded_vocab)},
        {"model.context_length", LoomMetaValue::make_u64(gi(*tc, "model_max_length", 1048576))},
        {"model.rms_norm_eps", LoomMetaValue::make_f64(rms_eps)},
        {"model.tie_word_embeddings", LoomMetaValue::make_bool(false)},
        {"model.use_gated_attention", LoomMetaValue::make_bool(true)},
        {"model.num_experts", LoomMetaValue::make_u64(n_routed)},
        {"model.num_experts_per_tok", LoomMetaValue::make_u64(top_k)},
        {"model.n_shared_experts", LoomMetaValue::make_u64(0)},
        {"model.routed_scaling_factor", LoomMetaValue::make_f64(route_scale)},
        {"model.norm_topk_prob", LoomMetaValue::make_bool(true)},
        {"model.router_score_fn", LoomMetaValue::make_string("sigmoid")},
        {"model.d_rel", LoomMetaValue::make_u64(d_rel)},
        {"model.rel_extent", LoomMetaValue::make_u64(rel_extent)},
        {"model.sliding_window_size", LoomMetaValue::make_u64(sliding_window)},
        {"model.local_layer_ids", LoomMetaValue::make_u64_array(local_ids)},
        {"model.sconv_kernel_size", LoomMetaValue::make_u64(sconv_k)},
        {"model.n_layers_per_attn_res_block", LoomMetaValue::make_u64(attn_res_blk)},
        {"model.log_scaling_n_floor", LoomMetaValue::make_u64(log_floor)},
        {"model.log_scaling_alpha", LoomMetaValue::make_f64(log_alpha)},
        {"model.qk_l2_clip_threshold", LoomMetaValue::make_f64(qk_clip)},
        {"model.rel_l2_clip_threshold", LoomMetaValue::make_f64(rel_clip)},
        {"model.mlp_gate_softcap", LoomMetaValue::make_f64(g_cap)},
        {"model.mlp_up_softcap", LoomMetaValue::make_f64(u_cap)},
        {"model.final_logit_softcapping", LoomMetaValue::make_f64(final_cap)},
        {"model.loop_core_start", LoomMetaValue::make_u64(loop_start)},
        {"model.loop_core_end", LoomMetaValue::make_u64(loop_end)},
        {"model.loop_num_passes", LoomMetaValue::make_u64(loop_passes)},
        {"model.loop_gate_rank", LoomMetaValue::make_u64(loop_gate_rank)},
        {"model.nvfp4_layer_end", LoomMetaValue::make_u64(nvfp4_layer_end)},
        {"model.quant_rot_block", LoomMetaValue::make_u64(rot_block)},
        {"model.quant_rot_seed", LoomMetaValue::make_u64(rot_seed)},
        {"split.role", LoomMetaValue::make_string("text")},
    };

    // Embed tokenizer + chat template.
    LoomTokenizerBlob tok;
    if (read_file_bytes(mdir / "tokenizer.json", tok.tokenizer_payload)) {
        tok.present = true;
        tok.format = 1;
        tok.bos_id = 200028u; // <|begin_of_text|>
        tok.eos_id = static_cast<uint32_t>(gi(cfg_root, "eos_token_id", 200006)); // <|content_model_end_sampling|>
        tok.pad_id = 199999u; // <|endoftext|>
        tok.extra_eos_ids = {199999u};
        (void)read_file_text(mdir / "chat_template.jinja", tok.chat_template);
    }

    std::vector<uint8_t> meta_bytes, ttok_bytes;
    if (Status st = encode_loom_meta(meta, meta_bytes); !st) {
        std::fprintf(stderr, "encode_loom_meta failed: %s\n", st.message.c_str());
        return 1;
    }
    if (tok.present) {
        if (Status st = encode_loom_ttok(tok, ttok_bytes); !st) {
            std::fprintf(stderr, "encode_loom_ttok failed: %s\n", st.message.c_str());
            return 1;
        }
    }

    // Plan output tensor entries in deterministic order and write DATA directly
    // to a temp file, then patch TNDX offsets cleanly before assembling final .loom.
    const std::string data_tmp = out_path + ".data.tmp";
    std::ofstream data_out(data_tmp, std::ios::binary | std::ios::trunc);
    if (!data_out) {
        std::fprintf(stderr, "failed opening temp data file: %s\n", data_tmp.c_str());
        return 1;
    }

    std::vector<LoomTensorEntry> tndx;
    uint64_t data_off = 0;
    uint32_t data_crc = 0;
    auto emit_bytes = [&](LoomTensorEntry e, const void* ptr, size_t nbytes) -> bool {
        const uint64_t aligned = align_up(static_cast<size_t>(data_off), kLoomDefaultAlign);
        if (aligned > data_off) {
            if (!write_zeros(data_out, aligned - data_off, data_crc, do_crc)) return false;
            data_off = aligned;
        }
        e.data_offset = data_off;
        e.byte_size = nbytes;
        if (nbytes > 0) {
            if (!data_out.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(nbytes))) return false;
            if (do_crc) data_crc = loom_crc32c_update(data_crc, ptr, nbytes);
            data_off += nbytes;
        }
        tndx.push_back(std::move(e));
        return true;
    };

    auto emit_stream = [&](LoomTensorEntry e, uint64_t src_off, uint64_t nbytes) -> bool {
        const uint64_t aligned = align_up(static_cast<size_t>(data_off), kLoomDefaultAlign);
        if (aligned > data_off) {
            if (!write_zeros(data_out, aligned - data_off, data_crc, do_crc)) return false;
            data_off = aligned;
        }
        e.data_offset = data_off;
        e.byte_size = nbytes;
        st_in.seekg(static_cast<std::streamoff>(src_off), std::ios::beg);
        std::vector<uint8_t> buf(16u << 20);
        uint64_t rem = nbytes;
        while (rem > 0) {
            const size_t c = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
            if (!st_in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(c)) ||
                !data_out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(c))) {
                return false;
            }
            if (do_crc) data_crc = loom_crc32c_update(data_crc, buf.data(), c);
            rem -= c;
            data_off += c;
        }
        tndx.push_back(std::move(e));
        return true;
    };

    // 1. Merge middle_cycle_cross_pass_{queries,kv_queries} -> model.llm.message_input.query [12, 4, H] FP32.
    {
        const auto it_q = st_map.find("model.llm.middle_cycle_cross_pass_queries");
        const auto it_kv = st_map.find("model.llm.middle_cycle_cross_pass_kv_queries");
        if (it_q == st_map.end() || it_kv == st_map.end()) {
            std::fprintf(stderr, "missing middle_cycle_cross_pass queries\n");
            return 1;
        }
        const int64_t nl = static_cast<int64_t>(loop_end - loop_start);
        const int64_t H = static_cast<int64_t>(hidden_size);
        std::vector<float> mq(static_cast<size_t>(2 * nl * H)), mkv(static_cast<size_t>(2 * nl * H));
        if (!read_slice(st_in, it_q->second.offset, mq.data(), mq.size() * 4) ||
            !read_slice(st_in, it_kv->second.offset, mkv.data(), mkv.size() * 4)) {
            return 1;
        }
        // Checkpoints store [query, mlp] and [key, value] per loop layer; merge to [query, key, value, mlp].
        std::vector<float> merged(static_cast<size_t>(nl * 4 * H));
        for (int64_t j = 0; j < nl; ++j) {
            std::memcpy(&merged[(j * 4 + 0) * H], &mq[(j * 2 + 0) * H], static_cast<size_t>(H) * 4);
            std::memcpy(&merged[(j * 4 + 1) * H], &mkv[(j * 2 + 0) * H], static_cast<size_t>(H) * 4);
            std::memcpy(&merged[(j * 4 + 2) * H], &mkv[(j * 2 + 1) * H], static_cast<size_t>(H) * 4);
            std::memcpy(&merged[(j * 4 + 3) * H], &mq[(j * 2 + 1) * H], static_cast<size_t>(H) * 4);
        }
        if (!emit_bytes(make_entry("model.llm.message_input.query", DType::FP32, LayoutKind::DenseContiguous,
                                   {nl, 4, H}, merged.size() * 4),
                        merged.data(), merged.size() * 4)) {
            return 1;
        }
    }

    // 2. Process all model.llm.* tensors.
    for (const auto& [name, info] : st_map) {
        if (name.rfind("model.llm.", 0) != 0) continue;
        if (name == "model.llm.middle_cycle_cross_pass_queries" ||
            name == "model.llm.middle_cycle_cross_pass_kv_queries") {
            continue;
        }

        const int li = parse_layer_idx(name);

        // Expert weights handling.
        if (name.find(".mlp.experts.") != std::string::npos) {
            if (li >= 0 && static_cast<uint64_t>(li) < nvfp4_layer_end) {
                // NVFP4 lossless: copy weight + scale verbatim, fold amax / (2 * denom) -> *_outer.
                if (name.ends_with("_weight_amax")) {
                    const std::string base = name.substr(0, name.size() - 5); // "..._weight"
                    const std::string denom_k = base + "_outer_scale_denominator";
                    const std::string out_k = base + "_outer";
                    const auto dit = st_map.find(denom_k);
                    if (dit == st_map.end()) {
                        std::fprintf(stderr, "missing %s\n", denom_k.c_str());
                        return 1;
                    }
                    const int64_t E = info.shape[0];
                    std::vector<float> amax(static_cast<size_t>(E));
                    float denom = 1.0f;
                    if (!read_slice(st_in, info.offset, amax.data(), static_cast<size_t>(E) * 4) ||
                        !read_slice(st_in, dit->second.offset, &denom, 4)) {
                        return 1;
                    }
                    const float inv = 1.0f / (2.0f * denom); // pre-fold 0.5 factor for 2*E2M1 exact int8 decode
                    for (float& a : amax) a *= inv;
                    if (!emit_bytes(make_entry(out_k, DType::FP32, LayoutKind::DenseContiguous, {E},
                                               static_cast<uint64_t>(E) * 4),
                                    amax.data(), static_cast<size_t>(E) * 4)) {
                        return 1;
                    }
                    continue;
                }
                if (name.ends_with("_outer_scale_denominator")) continue;
                if (name.ends_with("_weight")) {
                    // Logical shape [E, N, K] where K = packed_bytes * 2.
                    std::vector<int64_t> lshape = info.shape;
                    lshape.back() *= 2;
                    if (!emit_stream(make_entry(name, DType::NVFP4, LayoutKind::PackedNVFP4K, lshape, info.byte_size),
                                     info.offset, info.byte_size)) {
                        return 1;
                    }
                    std::printf("[NVFP4] L%02d %s (%llu MiB)\n", li, name.c_str(),
                                static_cast<unsigned long long>(info.byte_size >> 20));
                    continue;
                }
                if (name.ends_with("_weight_scale")) {
                    if ((info.byte_size % 4u) != 0u || info.shape.size() != 3) {
                        if (!emit_stream(make_entry(name, DType::FP8_E4M3, LayoutKind::DenseContiguous,
                                                    info.shape, info.byte_size),
                                         info.offset, info.byte_size)) {
                            return 1;
                        }
                        continue;
                    }
                    std::vector<uint8_t> raw(static_cast<size_t>(info.byte_size));
                    std::vector<uint8_t> packed;
                    uint64_t raw_bytes = 0, n4 = 0, n6 = 0, n8 = 0;
                    if (!read_slice(st_in, info.offset, raw.data(), raw.size()) ||
                        !pack_fp8_row_delta(raw, info.shape, packed, &raw_bytes, &n4, &n6, &n8)) {
                        std::fprintf(stderr, "failed packing scale tensor %s\n", name.c_str());
                        return 1;
                    }
                    if (packed.size() < raw.size()) {
                        std::printf("[SCALE-PACK] L%02d %s %llu -> %llu B (%.1f%% saved; rows 4b=%llu 6b=%llu 8b=%llu)\n",
                                    li, name.c_str(),
                                    static_cast<unsigned long long>(raw.size()),
                                    static_cast<unsigned long long>(packed.size()),
                                    100.0 * (1.0 - static_cast<double>(packed.size()) / static_cast<double>(raw.size())),
                                    static_cast<unsigned long long>(n4),
                                    static_cast<unsigned long long>(n6),
                                    static_cast<unsigned long long>(n8));
                        if (!emit_bytes(make_entry(name, DType::FP8_E4M3, LayoutKind::PackedFP8RowDelta,
                                                   info.shape, packed.size()),
                                        packed.data(), packed.size())) {
                            return 1;
                        }
                    } else if (!emit_bytes(make_entry(name, DType::FP8_E4M3, LayoutKind::DenseContiguous,
                                                      info.shape, info.byte_size),
                                           raw.data(), raw.size())) {
                        return 1;
                    }
                    continue;
                }
            } else if (li >= static_cast<int>(nvfp4_layer_end)) {
                // MXFP8 -> per-row INT8 (interleaved layout preserved).
                if (name.ends_with("_weight_scale")) continue;
                if (name.ends_with("_weight")) {
                    const std::string sk = name + "_scale";
                    const auto sit = st_map.find(sk);
                    if (sit == st_map.end()) {
                        std::fprintf(stderr, "missing MXFP8 scale: %s\n", sk.c_str());
                        return 1;
                    }
                    const int64_t E = info.shape[0], N = info.shape[1], K = info.shape[2];
                    std::vector<uint8_t> w_fp8(static_cast<size_t>(info.byte_size));
                    std::vector<uint8_t> s_e8m0(static_cast<size_t>(sit->second.byte_size));
                    if (!read_slice(st_in, info.offset, w_fp8.data(), w_fp8.size()) ||
                        !read_slice(st_in, sit->second.offset, s_e8m0.data(), s_e8m0.size())) {
                        return 1;
                    }
                    std::vector<int8_t> qi8;
                    std::vector<uint16_t> sf16;
                    quant_mxfp8_to_i8_mt(w_fp8.data(), s_e8m0.data(), E, N, K, qi8, sf16);
                    if (!emit_bytes(make_entry(name, DType::INT8, LayoutKind::DenseContiguous, {E, N, K}, qi8.size()),
                                    qi8.data(), qi8.size()) ||
                        !emit_bytes(make_entry(sk, DType::FP16, LayoutKind::DenseContiguous, {E, N}, sf16.size() * 2),
                                    sf16.data(), sf16.size() * 2)) {
                        return 1;
                    }
                    std::printf("[MXFP8->INT8] L%02d %s (%llu MiB)\n", li, name.c_str(),
                                static_cast<unsigned long long>(qi8.size() >> 20));
                    continue;
                }
            }
        }

        // Dense INT8 per-row quantization (attention linears + cropped unembed).
        if (is_dense_int8_target(name)) {
            int64_t rows = info.shape[0];
            const int64_t cols = info.shape[1];
            uint64_t read_bytes = info.byte_size;
            if (name == "model.llm.unembed.weight" && static_cast<uint64_t>(rows) > unpadded_vocab) {
                rows = static_cast<int64_t>(unpadded_vocab);
                read_bytes = static_cast<uint64_t>(rows * cols * 2);
            }
            std::vector<uint8_t> raw(static_cast<size_t>(read_bytes));
            if (!read_slice(st_in, info.offset, raw.data(), raw.size())) return 1;
            std::vector<int8_t> qi8;
            std::vector<uint16_t> sf16;
            if (rot_block > 0u && (cols % static_cast<int64_t>(rot_block)) != 0) {
                std::fprintf(stderr, "cols=%lld not divisible by rot_block=%u on %s\n",
                             static_cast<long long>(cols), rot_block, name.c_str());
                return 1;
            }
            if (Status st = int8_quantize_chunk(raw.data(), DType::BF16, rows, cols, qi8, sf16, rot_block, rot_seed); !st) {
                std::fprintf(stderr, "int8_quantize_chunk failed on %s: %s\n", name.c_str(), st.message.c_str());
                return 1;
            }
            if (rot_block > 0u) {
                std::printf("[RWHT-%u INT8] %s [%lld, %lld]\n", rot_block, name.c_str(),
                            static_cast<long long>(rows), static_cast<long long>(cols));
            }
            if (!emit_bytes(make_entry(name, DType::INT8, LayoutKind::DenseContiguous, {rows, cols}, qi8.size()),
                            qi8.data(), qi8.size()) ||
                !emit_bytes(make_entry(name + ".scales", DType::FP16, LayoutKind::DenseContiguous, {rows}, sf16.size() * 2),
                            sf16.data(), sf16.size() * 2)) {
                return 1;
            }
            continue;
        }

        // Small precision-critical BF16 -> FP32 casts.
        if (is_fp32_cast_target(name) && info.dtype == "BF16") {
            std::vector<uint8_t> raw(static_cast<size_t>(info.byte_size)), f32;
            if (!read_slice(st_in, info.offset, raw.data(), raw.size())) return 1;
            write_bf16_as_f32(raw, f32);
            std::vector<int64_t> sh = info.shape;
            if (sh.size() == 3 && sh[1] == 1) sh = {sh[0], sh[2]}; // squeeze sconv [C,1,4] -> [C,4]
            if (!emit_bytes(make_entry(name, DType::FP32, LayoutKind::DenseContiguous, sh, f32.size()),
                            f32.data(), f32.size())) {
                return 1;
            }
            continue;
        }

        // Pass through verbatim (BF16/FP32).
        const DType dt = raw_st_dtype_to_loom(info.dtype);
        if (dt == DType::Invalid) {
            std::fprintf(stderr, "unsupported tensor dtype %s on %s\n", info.dtype.c_str(), name.c_str());
            return 1;
        }
        if (!emit_stream(make_entry(name, dt, LayoutKind::DenseContiguous, info.shape, info.byte_size),
                         info.offset, info.byte_size)) {
            return 1;
        }
    }
    data_out.close();
    if (!data_out) {
        std::fprintf(stderr, "failed closing temp data file\n");
        return 1;
    }

    // Encode TNDX and assemble final .loom atomically.
    std::vector<uint8_t> tndx_bytes;
    if (Status st = encode_loom_tndx(tndx, tndx_bytes); !st) {
        std::fprintf(stderr, "encode_loom_tndx failed: %s\n", st.message.c_str());
        return 1;
    }

    const uint32_t sec_count = 3u + (!ttok_bytes.empty() ? 1u : 0u);
    std::vector<LoomSectionEntry> dir(sec_count);
    const std::string out_tmp = out_path + ".tmp";
    std::ofstream out(out_tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "failed opening output: %s\n", out_tmp.c_str());
        return 1;
    }
    LoomFileHeader hdr{};
    std::memcpy(hdr.magic, kLoomMagic.data(), kLoomMagic.size());
    hdr.version_major = kLoomVersionMajor;
    hdr.version_minor = kLoomVersionMinor;
    hdr.header_flags = do_crc ? kLoomFlagHasChecksums : 0u;
    hdr.section_count = sec_count;
    hdr.tensor_align = kLoomDefaultAlign;
    const auto uuid = loom_generate_uuid_v4();
    std::memcpy(hdr.model_uuid, uuid.data(), 16u);
    hdr.dir_offset = sizeof(LoomFileHeader);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()), static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));

    size_t si = 0;
    if (!write_section(out, kLoomTagMeta, 16u, meta_bytes, do_crc, dir[si++]) ||
        !write_section(out, kLoomTagTndx, 16u, tndx_bytes, do_crc, dir[si++])) {
        return 1;
    }
    if (!ttok_bytes.empty() && !write_section(out, kLoomTagTtok, 16u, ttok_bytes, do_crc, dir[si++])) {
        return 1;
    }

    const uint64_t cur = static_cast<uint64_t>(out.tellp());
    const uint64_t data_start = align_up(static_cast<size_t>(cur), kLoomDefaultAlign);
    if (data_start > cur) {
        uint32_t dummy = 0;
        if (!write_zeros(out, data_start - cur, dummy, false)) return 1;
    }
    {
        std::ifstream din(data_tmp, std::ios::binary);
        std::vector<uint8_t> buf(16u << 20);
        uint64_t rem = data_off;
        while (rem > 0) {
            const size_t c = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
            if (!din.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(c)) ||
                !out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(c))) {
                return 1;
            }
            rem -= c;
        }
    }
    dir[si].tag = kLoomTagData;
    dir[si].flags = 0;
    dir[si].offset = data_start;
    dir[si].byte_size = data_off;
    dir[si].crc32c = do_crc ? data_crc : 0u;

    hdr.file_size = static_cast<uint64_t>(out.tellp());
    hdr.header_crc32c = do_crc ? loom_crc32c(&hdr, 56u) : 0u;
    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dir.data()), static_cast<std::streamsize>(dir.size() * sizeof(LoomSectionEntry)));
    out.close();
    std::filesystem::remove(data_tmp);
    std::filesystem::rename(out_tmp, out_path);

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[loom_pack_inkling] wrote %s (%zu tensors, %.2f GiB, crc=%d) in %.1f s\n",
                out_path.c_str(), tndx.size(), static_cast<double>(hdr.file_size) / (1024.0 * 1024.0 * 1024.0),
                do_crc ? 1 : 0, sec);
    return 0;
}
