#include "loom/loom_container.hpp"
#include "test_framework.hpp"

#if LOOM_HAS_HIP
#include <hip/hip_runtime.h>
#endif

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace loom;

namespace {

std::filesystem::path temp_dir() {
    auto p = std::filesystem::temp_directory_path() / "loom_container_unit_tests";
    std::filesystem::create_directories(p);
    return p;
}

std::vector<uint8_t> build_synthetic_loom(
    uint32_t header_flags,
    uint32_t tensor_align,
    const std::array<uint8_t, 16>& uuid,
    const std::vector<std::pair<std::string, LoomMetaValue>>& meta,
    const std::vector<LoomTensorEntry>& tndx,
    const std::vector<uint8_t>& data,
    const std::string& grph = "",
    const LoomTokenizerBlob* tok = nullptr,
    uint32_t extra_tag = 0,
    uint32_t extra_flags = 0,
    bool compute_crc = true) {
    std::vector<uint8_t> meta_b, tndx_b, ttok_b;
    (void)encode_loom_meta(meta, meta_b);
    (void)encode_loom_tndx(tndx, tndx_b);
    if (tok && tok->present) (void)encode_loom_ttok(*tok, ttok_b);

    uint32_t sec_count = 3u + (!grph.empty() ? 1u : 0u) + (!ttok_b.empty() ? 1u : 0u) + (extra_tag ? 1u : 0u);
    std::vector<uint8_t> file;
    file.resize(sizeof(LoomFileHeader) + sec_count * sizeof(LoomSectionEntry), 0u);
    std::vector<LoomSectionEntry> dir;
    dir.reserve(sec_count);

    auto push_sec = [&](uint32_t tag, uint32_t flags, const void* ptr, size_t n, uint32_t align) {
        const size_t off = align_up(file.size(), align);
        file.resize(off, 0u);
        const auto* bp = static_cast<const uint8_t*>(ptr);
        if (n > 0) file.insert(file.end(), bp, bp + n);
        LoomSectionEntry e;
        e.tag = tag;
        e.flags = flags;
        e.offset = off;
        e.byte_size = n;
        e.crc32c = compute_crc ? loom_crc32c(bp, n) : 0u;
        dir.push_back(e);
    };

    push_sec(kLoomTagMeta, 0, meta_b.data(), meta_b.size(), 16u);
    push_sec(kLoomTagTndx, 0, tndx_b.data(), tndx_b.size(), 16u);
    if (!grph.empty()) push_sec(kLoomTagGrph, 0, grph.data(), grph.size(), 16u);
    if (!ttok_b.empty()) push_sec(kLoomTagTtok, 0, ttok_b.data(), ttok_b.size(), 16u);
    if (extra_tag) {
        const char payload[] = "future-sec";
        push_sec(extra_tag, extra_flags, payload, sizeof(payload) - 1, 16u);
    }
    push_sec(kLoomTagData, 0, data.data(), data.size(), tensor_align);

    LoomFileHeader hdr{};
    std::memcpy(hdr.magic, kLoomMagic.data(), kLoomMagic.size());
    hdr.version_major = kLoomVersionMajor;
    hdr.version_minor = kLoomVersionMinor;
    hdr.header_flags = header_flags | (compute_crc ? kLoomFlagHasChecksums : 0u);
    hdr.file_size = file.size();
    hdr.section_count = static_cast<uint32_t>(dir.size());
    hdr.tensor_align = tensor_align;
    std::memcpy(hdr.model_uuid, uuid.data(), 16u);
    hdr.dir_offset = sizeof(LoomFileHeader);
    hdr.header_crc32c = compute_crc ? loom_crc32c(&hdr, 56u) : 0u;

    std::memcpy(file.data(), &hdr, sizeof(hdr));
    std::memcpy(file.data() + sizeof(hdr), dir.data(), dir.size() * sizeof(LoomSectionEntry));
    return file;
}

void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& b) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

void test_crc32c_and_uuid_and_basename() {
    const char* vec = "123456789";
    CHECK(loom_crc32c(vec, 9) == 0xE3069283u);

    const auto u = loom_generate_uuid_v4();
    const std::string s = loom_uuid_to_string(u.data());
    uint8_t u2[16] = {};
    CHECK(loom_uuid_from_string(s, u2));
    CHECK(std::memcmp(u.data(), u2, 16) == 0);
    CHECK(!loom_uuid_from_string("not-a-uuid", u2));

    CHECK(loom_is_safe_companion_name("mmproj.vloom"));
    CHECK(loom_is_safe_companion_name("model-00001-of-00002.loom"));
    CHECK(!loom_is_safe_companion_name("../evil.vloom"));
    CHECK(!loom_is_safe_companion_name("sub/mmproj.vloom"));
    CHECK(!loom_is_safe_companion_name("sub\\mmproj.vloom"));
    CHECK(!loom_is_safe_companion_name("C:mmproj.vloom"));
    CHECK(!loom_is_safe_companion_name(""));
}

void test_roundtrip_loom_and_vloom_companion() {
    const auto dir = temp_dir();
    const auto base_path = dir / "base.loom";
    const auto vis_path = dir / "tower.vloom";
    const auto bad_vis_path = dir / "bad_tower.vloom";

    const auto base_uuid = loom_generate_uuid_v4();
    const auto vis_uuid = loom_generate_uuid_v4();
    const auto other_uuid = loom_generate_uuid_v4();

    // 2 BF16 tensors: w0 [4, 4] (32B @ offset 0), w1 [2, 8] (32B @ offset 256).
    std::vector<uint8_t> data(256u + 32u, 0u);
    for (size_t i = 0; i < 32u; ++i) {
        data[i] = static_cast<uint8_t>(i + 1u);
        data[256u + i] = static_cast<uint8_t>(100u + i);
    }
    LoomTensorEntry t0, t1;
    t0.name = "w0"; t0.raw_dtype = 3; t0.rank = 2; t0.dims = {4, 4}; t0.data_offset = 0; t0.byte_size = 32;
    t1.name = "w1"; t1.raw_dtype = 3; t1.rank = 2; t1.dims = {2, 8}; t1.data_offset = 256; t1.byte_size = 32;

    std::vector<std::pair<std::string, LoomMetaValue>> base_meta = {
        {"model.name", LoomMetaValue::make_string("test-llama")},
        {"model.arch", LoomMetaValue::make_string("llama")},
        {"model.dtype", LoomMetaValue::make_string("bf16")},
        {"model.hidden_size", LoomMetaValue::make_u64(64)},
        {"model.intermediate_size", LoomMetaValue::make_u64(128)},
        {"model.num_layers", LoomMetaValue::make_u64(2)},
        {"model.num_attention_heads", LoomMetaValue::make_u64(4)},
        {"model.num_kv_heads", LoomMetaValue::make_u64(2)},
        {"model.head_dim", LoomMetaValue::make_u64(16)},
        {"model.vocab_size", LoomMetaValue::make_u64(256)},
        {"split.role", LoomMetaValue::make_string("text")},
        {"split.companions", LoomMetaValue::make_string_array({"tower.vloom"})},
    };

    LoomTokenizerBlob tok;
    tok.present = true;
    tok.bos_id = 0; tok.eos_id = 1; tok.pad_id = 1;
    tok.extra_eos_ids = {130073u};
    tok.tokenizer_payload = {'{', '}'};
    tok.chat_template = "{{ msg }}";

    // Include unknown OPTIONAL section (flags=0) to verify forward-compat skip.
    const auto base_bytes = build_synthetic_loom(
        0u, 256u, base_uuid, base_meta, {t0, t1}, data,
        "{\"schema_version\":1,\"graphs\":[]}", &tok, loom_tag('X', 'O', 'P', 'T'), 0u, true);
    write_bytes(base_path, base_bytes);

    LoomContainer base;
    CHECK(LoomContainer::open_file(base_path.string(), base).is_ok());
    CHECK(!base.is_companion_only());
    CHECK(!base.is_vision_tower());
    CHECK(base.role() == "text");
    CHECK(base.tensor_count() == 2u);
    CHECK(base.tokenizer().present && base.tokenizer().extra_eos_ids.size() == 1u);
    CHECK(base.companions().size() == 1u && base.companions()[0] == "tower.vloom");
    CHECK(base.verify_checksums().is_ok());

    ModelConfig cfg;
    CHECK(base.to_model_config(cfg).is_ok());
    CHECK(cfg.hidden_size == 64 && cfg.num_hidden_layers == 2 && cfg.head_dim == 16);
    CHECK(cfg.eos_token_ids.size() == 2 && cfg.eos_token_ids[1] == 130073);

    // .vloom vision tower companion linked to base_uuid.
    std::vector<std::pair<std::string, LoomMetaValue>> vis_meta = {
        {"split.role", LoomMetaValue::make_string("vision")},
        {"split.companion_uuid", LoomMetaValue::make_string(loom_uuid_to_string(base_uuid.data()))},
        {"vision.arch", LoomMetaValue::make_string("siglip")},
        {"vision.image_size", LoomMetaValue::make_u64(384)},
        {"vision.patch_size", LoomMetaValue::make_u64(14)},
    };
    write_bytes(vis_path, build_synthetic_loom(
        kLoomFlagCompanionOnly | kLoomFlagVisionTower, 256u, vis_uuid, vis_meta, {t0}, std::vector<uint8_t>(data.begin(), data.begin() + 32)));

    LoomContainer vis;
    CHECK(LoomContainer::open_file(vis_path.string(), vis).is_ok());
    CHECK(vis.is_companion_only() && vis.is_vision_tower());
    CHECK(vis.role() == "vision");
    CHECK(vis.meta_u64("vision.image_size") == 384u);
    CHECK(vis.validate_companion(base).is_ok());
    ModelConfig dummy_cfg;
    CHECK(!vis.to_model_config(dummy_cfg).is_ok());

    // Wrong companion UUID rejected.
    vis_meta[1].second = LoomMetaValue::make_string(loom_uuid_to_string(other_uuid.data()));
    write_bytes(bad_vis_path, build_synthetic_loom(
        kLoomFlagCompanionOnly | kLoomFlagVisionTower, 256u, vis_uuid, vis_meta, {t0}, std::vector<uint8_t>(data.begin(), data.begin() + 32)));
    LoomContainer bad_vis;
    CHECK(LoomContainer::open_file(bad_vis_path.string(), bad_vis).is_ok());
    CHECK(!bad_vis.validate_companion(base).is_ok());

#if LOOM_HAS_HIP
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0) {
        int pick = 0;
        for (int i = 0; i < dev_count; ++i) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
                std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
                pick = i;
                break;
            }
        }
        (void)hipSetDevice(pick);
        CHECK(base.load_weights().is_ok());
        const WeightTensor* w1 = base.find("w1");
        CHECK(w1 != nullptr && w1->byte_size == 32u);
        CHECK((reinterpret_cast<uintptr_t>(w1->device_ptr) % 256u) == 0u);
        std::vector<uint8_t> got(32u, 0u);
        CHECK(hipMemcpy(got.data(), w1->device_ptr, 32u, hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < 32u; ++i) CHECK(got[i] == static_cast<uint8_t>(100u + i));
    }
#endif
}

void test_malformed_and_security_rejections() {
    const auto dir = temp_dir();
    const auto p = dir / "malformed.loom";
    const auto uuid = loom_generate_uuid_v4();
    std::vector<std::pair<std::string, LoomMetaValue>> meta = {
        {"split.role", LoomMetaValue::make_string("all")},
    };
    LoomTensorEntry t0;
    t0.name = "a"; t0.raw_dtype = 3; t0.rank = 1; t0.dims = {16}; t0.data_offset = 0; t0.byte_size = 32;
    std::vector<uint8_t> data(32u, 0xABu);

    auto open_bytes = [&](const std::vector<uint8_t>& bytes) -> bool {
        write_bytes(p, bytes);
        LoomContainer c;
        return LoomContainer::open_file(p.string(), c).is_ok();
    };

    const auto good = build_synthetic_loom(0u, 256u, uuid, meta, {t0}, data);
    CHECK(open_bytes(good));

    // 1. Bad magic.
    auto b = good; b[0] = 'X';
    CHECK(!open_bytes(b));

    // 2. Bad major version.
    b = good; b[8] = 9;
    CHECK(!open_bytes(b));

    // 3. Truncated file (file_size mismatch).
    b = good; b.pop_back();
    CHECK(!open_bytes(b));

    // 4. Corrupted DATA CRC32C detected by verify_checksums().
    b = good; b.back() ^= 0xFFu;
    write_bytes(p, b);
    {
        LoomContainer c;
        CHECK(LoomContainer::open_file(p.string(), c).is_ok());
        CHECK(!c.verify_checksums().is_ok());
    }

    // 5. Unknown REQUIRED section rejected.
    CHECK(!open_bytes(build_synthetic_loom(
        0u, 256u, uuid, meta, {t0}, data, "", nullptr, loom_tag('X', 'R', 'E', 'Q'), kLoomSecFlagRequired)));

    // 6. Path traversal in split.companions rejected.
    auto bad_meta = meta;
    bad_meta.emplace_back("split.companions", LoomMetaValue::make_string_array({"../evil.vloom"}));
    CHECK(!open_bytes(build_synthetic_loom(0u, 256u, uuid, bad_meta, {t0}, data)));

    // 7. Duplicate tensor name rejected.
    CHECK(!open_bytes(build_synthetic_loom(0u, 256u, uuid, meta, {t0, t0}, data)));

    // 8. Unaligned data_offset rejected.
    auto t_unaligned = t0; t_unaligned.data_offset = 64;
    CHECK(!open_bytes(build_synthetic_loom(0u, 256u, uuid, meta, {t_unaligned}, std::vector<uint8_t>(128u, 0u))));

    // 9. Overlapping tensors in DATA rejected.
    LoomTensorEntry t_ov = t0; t_ov.name = "b"; t_ov.data_offset = 0;
    CHECK(!open_bytes(build_synthetic_loom(0u, 256u, uuid, meta, {t0, t_ov}, data)));

    // 10. Non-power-of-two tensor_align rejected.
    CHECK(!open_bytes(build_synthetic_loom(0u, 300u, uuid, meta, {t0}, data)));
}

void test_nvfp4_and_fp8_roundtrip() {
    const auto dir = temp_dir();
    const auto p = dir / "nvfp4_test.loom";
    const auto uuid = loom_generate_uuid_v4();
    std::vector<std::pair<std::string, LoomMetaValue>> meta = {
        {"split.role", LoomMetaValue::make_string("text")},
    };

    // NVFP4 logical [2, 4, 32] -> 2 * 4 * 16 = 128 bytes.
    // FP8_E4M3 scale [2, 4, 2] -> 16 bytes @ offset 256.
    LoomTensorEntry tw;
    tw.name = "moe.w13";
    tw.raw_dtype = static_cast<uint32_t>(DType::NVFP4);
    tw.layout_kind = static_cast<uint32_t>(LayoutKind::PackedNVFP4K);
    tw.rank = 3;
    tw.dims = {2, 4, 32};
    tw.data_offset = 0;
    tw.byte_size = 128;

    LoomTensorEntry ts;
    ts.name = "moe.ws13";
    ts.raw_dtype = static_cast<uint32_t>(DType::FP8_E4M3);
    ts.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
    ts.rank = 3;
    ts.dims = {2, 4, 2};
    ts.data_offset = 256;
    ts.byte_size = 16;

    std::vector<uint8_t> data(256u + 16u, 0u);
    for (size_t i = 0; i < 128u; ++i) data[i] = static_cast<uint8_t>(i & 0xFFu);
    for (size_t i = 0; i < 16u; ++i) data[256u + i] = static_cast<uint8_t>(0x30u + i);

    write_bytes(p, build_synthetic_loom(0u, 256u, uuid, meta, {tw, ts}, data));
    LoomContainer c;
    CHECK(LoomContainer::open_file(p.string(), c).is_ok());
    CHECK(c.tensor_count() == 2u);
    CHECK(c.tensor_entries()[0].name == "moe.w13" && c.tensor_entries()[0].dtype == DType::NVFP4);
    CHECK(c.tensor_entries()[1].name == "moe.ws13" && c.tensor_entries()[1].dtype == DType::FP8_E4M3);
    CHECK(c.verify_checksums().is_ok());

#if LOOM_HAS_HIP
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count > 0) {
        CHECK(c.load_weights().is_ok());
        const WeightTensor* ww = c.find("moe.w13");
        const WeightTensor* ws = c.find("moe.ws13");
        CHECK(ww != nullptr && ww->desc.dtype == DType::NVFP4 &&
              ww->desc.layout == LayoutKind::PackedNVFP4K && ww->byte_size == 128u);
        CHECK(ws != nullptr && ws->desc.dtype == DType::FP8_E4M3 && ws->byte_size == 16u);
        std::vector<uint8_t> got_w(128u, 0u), got_s(16u, 0u);
        CHECK(hipMemcpy(got_w.data(), ww->device_ptr, 128u, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(got_s.data(), ws->device_ptr, 16u, hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < 128u; ++i) CHECK(got_w[i] == static_cast<uint8_t>(i & 0xFFu));
        for (size_t i = 0; i < 16u; ++i) CHECK(got_s[i] == static_cast<uint8_t>(0x30u + i));
    }
#endif

    // Reject wrong layout_kind for NVFP4 and non-multiple-of-16 K.
    auto bad_layout = tw;
    bad_layout.layout_kind = static_cast<uint32_t>(LayoutKind::DenseContiguous);
    write_bytes(p, build_synthetic_loom(0u, 256u, uuid, meta, {bad_layout}, std::vector<uint8_t>(128u, 0u)));
    {
        LoomContainer bc;
        CHECK(!LoomContainer::open_file(p.string(), bc).is_ok());
    }
    auto bad_k = tw;
    bad_k.dims = {2, 4, 24};
    bad_k.byte_size = 96;
    write_bytes(p, build_synthetic_loom(0u, 256u, uuid, meta, {bad_k}, std::vector<uint8_t>(96u, 0u)));
    {
        LoomContainer bc;
        CHECK(!LoomContainer::open_file(p.string(), bc).is_ok());
    }
}

void test_dory2_meta_roundtrip() {
    const auto uuid = std::array<uint8_t, 16>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::vector<std::pair<std::string, LoomMetaValue>> meta = {
        {"model.arch", LoomMetaValue::make_string("dory2")},
        {"model.hidden_size", LoomMetaValue::make_u64(3072)},
        {"model.intermediate_size", LoomMetaValue::make_u64(12288)},
        {"model.num_layers", LoomMetaValue::make_u64(3)},
        {"model.num_attention_heads", LoomMetaValue::make_u64(24)},
        {"model.num_kv_heads", LoomMetaValue::make_u64(8)},
        {"model.head_dim", LoomMetaValue::make_u64(128)},
        {"model.vocab_size", LoomMetaValue::make_u64(131072)},
        {"model.context_length", LoomMetaValue::make_u64(262144)},
        {"model.layer_types", LoomMetaValue::make_string_array({"linear_attention", "full_attention", "mlp"})},
        {"model.n_input_layers", LoomMetaValue::make_u64(14)},
        {"model.n_recurrent_layers", LoomMetaValue::make_u64(24)},
        {"model.n_output_layers", LoomMetaValue::make_u64(14)},
        {"model.n_recurrent_loops", LoomMetaValue::make_u64(4)},
        {"model.loop_conditioning_hidden_size", LoomMetaValue::make_u64(256)},
        {"model.loop_conditioning_max_loops", LoomMetaValue::make_u64(4)},
        {"model.loop_adapter_rank", LoomMetaValue::make_u64(256)},
        {"model.loop_input_mixing", LoomMetaValue::make_bool(true)},
        {"model.linear_num_value_heads", LoomMetaValue::make_u64(96)},
        {"model.linear_value_head_dim", LoomMetaValue::make_u64(32)},
        {"model.linear_num_key_heads", LoomMetaValue::make_u64(8)},
        {"model.linear_key_head_dim", LoomMetaValue::make_u64(64)},
        {"model.linear_conv_kernel_dim", LoomMetaValue::make_u64(4)},
        {"model.linear_num_householder", LoomMetaValue::make_u64(3)},
        {"model.recurrent_kv_cache_mode", LoomMetaValue::make_string("last_loop")},
    };
    LoomTensorEntry t{};
    t.name = "model.embed_tokens.weight";
    t.raw_dtype = 3; // BF16
    t.rank = 2;
    t.dims = {16, 8};
    t.data_offset = 0;
    t.byte_size = 16 * 8 * 2;
    const std::vector<uint8_t> data(t.byte_size, 0u);
    const auto p = temp_dir() / "dory2_meta.loom";
    write_bytes(p, build_synthetic_loom(0u, 256u, uuid, meta, {t}, data));

    LoomContainer c;
    CHECK(LoomContainer::open_file(p.string(), c).is_ok());
    ModelConfig cfg;
    CHECK(c.to_model_config(cfg).is_ok());
    CHECK(cfg.is_dory2());
    CHECK(cfg.layer_kinds.size() == 3u);
    CHECK(cfg.layer_kinds[0] == 3u && cfg.layer_kinds[1] == 1u && cfg.layer_kinds[2] == 0u);
    CHECK(cfg.n_input_layers == 14u && cfg.n_recurrent_layers == 24u && cfg.n_output_layers == 14u);
    CHECK(cfg.n_recurrent_loops == 4u && cfg.loop_conditioning_max_loops == 4u);
    CHECK(cfg.loop_conditioning_hidden_size == 256u && cfg.loop_adapter_rank == 256u);
    CHECK(cfg.loop_input_mixing);
    CHECK(cfg.linear_num_value_heads == 96u && cfg.linear_value_head_dim == 32u);
    CHECK(cfg.linear_num_key_heads == 8u && cfg.linear_key_head_dim == 64u);
    CHECK(cfg.linear_conv_kernel_dim == 4u && cfg.linear_num_householder == 3u);
    CHECK(cfg.no_rope);
    CHECK(cfg.recurrent_kv_cache_mode == "last_loop");
    CHECK(cfg.dory2_layer_kind(0) == 3u);

    // Explicit model.no_rope = false overrides the dory2 default.
    meta.emplace_back("model.no_rope", LoomMetaValue::make_bool(false));
    write_bytes(p, build_synthetic_loom(0u, 256u, uuid, meta, {t}, data));
    LoomContainer c2;
    CHECK(LoomContainer::open_file(p.string(), c2).is_ok());
    ModelConfig cfg2;
    CHECK(c2.to_model_config(cfg2).is_ok());
    CHECK(!cfg2.no_rope);
}

void test_filtered_load_pipeline() {
#if LOOM_HAS_HIP
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) return;
    int pick = 0;
    for (int i = 0; i < dev_count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
            std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            pick = i;
            break;
        }
    }
    if (hipSetDevice(pick) != hipSuccess) return;

    const auto dir = temp_dir();
    const auto p = dir / "filtered_pipeline.loom";
    const auto uuid = loom_generate_uuid_v4();
    std::vector<std::pair<std::string, LoomMetaValue>> meta = {
        {"split.role", LoomMetaValue::make_string("all")},
    };

    const size_t b0 = 5u * 1024u * 1024u; // spans multiple 4 MiB load chunks
    const size_t b1 = 6u * 1024u * 1024u; // large skipped segment
    const size_t b2 = 3u * 1024u * 1024u;
    const size_t b3 = 32u;                // tiny tensor sharing the last chunk
    const size_t o0 = 0;
    const size_t o1 = align_up(o0 + b0, 256u);
    const size_t o2 = align_up(o1 + b1, 256u);
    const size_t o3 = align_up(o2 + b2, 256u);
    std::vector<uint8_t> data(o3 + b3, 0u);
    auto fill = [&](size_t off, size_t n, uint32_t seed) {
        for (size_t i = 0; i < n; ++i) {
            data[off + i] = static_cast<uint8_t>((i * 31u + seed * 17u) & 0xFFu);
        }
    };
    fill(o0, b0, 1u);
    fill(o1, b1, 2u);
    fill(o2, b2, 3u);
    fill(o3, b3, 4u);

    auto make_entry = [](std::string name, size_t off, size_t bytes) {
        LoomTensorEntry te{};
        te.name = std::move(name);
        te.raw_dtype = 3; // BF16
        te.rank = 2;
        te.dims = {static_cast<int64_t>(bytes / 2u), 1};
        te.data_offset = off;
        te.byte_size = static_cast<uint64_t>(bytes);
        return te;
    };
    const std::vector<LoomTensorEntry> entries = {
        make_entry("keep0", o0, b0),
        make_entry("skip1", o1, b1),
        make_entry("keep2", o2, b2),
        make_entry("keep3", o3, b3),
    };
    write_bytes(p, build_synthetic_loom(0u, 256u, uuid, meta, entries, data));

    LoomContainer filtered;
    CHECK(LoomContainer::open_and_load_file_if(
              p.string(), filtered,
              [](std::string_view n) { return n == "skip1"; }).is_ok());
    CHECK(filtered.find("skip1") == nullptr);
    const std::pair<const char*, size_t> kept[] = {
        {"keep0", b0}, {"keep2", b2}, {"keep3", b3},
    };
    for (const auto& [name, bytes] : kept) {
        const WeightTensor* wt = filtered.find(name);
        CHECK(wt != nullptr);
        if (!wt) continue;
        CHECK(wt->byte_size == bytes);
        CHECK((reinterpret_cast<uintptr_t>(wt->device_ptr) % 256u) == 0u);
        std::vector<uint8_t> got(bytes, 0u);
        CHECK(hipMemcpy(got.data(), wt->device_ptr, bytes, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(std::memcmp(got.data(), data.data() + (name[4] == '0' ? o0 : (name[4] == '2' ? o2 : o3)),
                          bytes) == 0);
    }
#endif
}

} // namespace

int main() {
    test_crc32c_and_uuid_and_basename();
    test_roundtrip_loom_and_vloom_companion();
    test_malformed_and_security_rejections();
    test_nvfp4_and_fp8_roundtrip();
    test_dory2_meta_roundtrip();
    test_filtered_load_pipeline();
    std::filesystem::remove_all(temp_dir());
    TEST_MAIN_END();
}
