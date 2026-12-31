#pragma once

#include "loom/types.hpp"
#include "loom/weight_store.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace loom {

// Magic: "LOOM\x00\x01\r\n" (8 bytes, shared by .loom, .vloom and .aloom companions).
constexpr std::array<uint8_t, 8> kLoomMagic = {'L', 'O', 'O', 'M', 0x00, 0x01, '\r', '\n'};
constexpr uint16_t kLoomVersionMajor = 0;
constexpr uint16_t kLoomVersionMinor = 1;
constexpr uint32_t kLoomDefaultAlign = 256u;

// Header flags (LoomFileHeader::header_flags).
constexpr uint32_t kLoomFlagHasChecksums = 1u << 0;
constexpr uint32_t kLoomFlagMultiShard = 1u << 1;
constexpr uint32_t kLoomFlagCompanionOnly = 1u << 2;
constexpr uint32_t kLoomFlagVisionTower = 1u << 3;
constexpr uint32_t kLoomFlagAudioTower = 1u << 4;

// Section flags (LoomSectionEntry::flags).
constexpr uint32_t kLoomSecFlagCompressed = 1u << 0;
constexpr uint32_t kLoomSecFlagRequired = 1u << 1;

// FourCC tags (little-endian ASCII uint32_t).
constexpr uint32_t loom_tag(char a, char b, char c, char d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

constexpr uint32_t kLoomTagMeta = loom_tag('M', 'E', 'T', 'A');
constexpr uint32_t kLoomTagTndx = loom_tag('T', 'N', 'D', 'X');
constexpr uint32_t kLoomTagData = loom_tag('D', 'A', 'T', 'A');
constexpr uint32_t kLoomTagGrph = loom_tag('G', 'R', 'P', 'H');
constexpr uint32_t kLoomTagQmet = loom_tag('Q', 'M', 'E', 'T');
constexpr uint32_t kLoomTagTtok = loom_tag('T', 'T', 'O', 'K');
constexpr uint32_t kLoomTagLsig = loom_tag('L', 'S', 'I', 'G');

// Fixed 64-byte file header (little-endian).
struct LoomFileHeader {
    uint8_t magic[8] = {};
    uint16_t version_major = kLoomVersionMajor;
    uint16_t version_minor = kLoomVersionMinor;
    uint32_t header_flags = 0;
    uint64_t file_size = 0;
    uint32_t section_count = 0;
    uint32_t tensor_align = kLoomDefaultAlign;
    uint8_t model_uuid[16] = {};
    uint64_t dir_offset = 64u;
    uint64_t header_crc32c = 0;
};
static_assert(sizeof(LoomFileHeader) == 64, "LoomFileHeader must be 64 bytes");

// Fixed 32-byte section directory entry (little-endian).
struct LoomSectionEntry {
    uint32_t tag = 0;
    uint32_t flags = 0;
    uint64_t offset = 0;
    uint64_t byte_size = 0;
    uint64_t crc32c = 0;
};
static_assert(sizeof(LoomSectionEntry) == 32, "LoomSectionEntry must be 32 bytes");

// Castagnoli CRC32C (polynomial 0x82F63B78, "123456789" -> 0xE3069283).
uint32_t loom_crc32c_update(uint32_t crc, const void* data, size_t len);
uint32_t loom_crc32c(const void* data, size_t len);

// UUID helpers.
std::string loom_uuid_to_string(const uint8_t uuid[16]);
bool loom_uuid_from_string(std::string_view s, uint8_t out[16]);
std::array<uint8_t, 16> loom_generate_uuid_v4();

// Safe basename guard for split.companions (rejects '/', '\\', '..', ':', empty, control chars).
bool loom_is_safe_companion_name(std::string_view name);

// Tag formatting helper ("META", "TNDX", ... or hex fallback).
std::string loom_tag_to_string(uint32_t tag);

enum class LoomMetaType : uint8_t {
    U64 = 1,
    I64 = 2,
    F64 = 3,
    Bool = 4,
    String = 5,
    Array = 6,
    Bytes = 7,
};

struct LoomMetaValue {
    using Scalar = std::variant<
        uint64_t,
        int64_t,
        double,
        bool,
        std::string,
        std::vector<uint8_t>>;
    LoomMetaType type = LoomMetaType::U64;
    LoomMetaType array_elem_type = LoomMetaType::U64;
    Scalar scalar;
    std::vector<LoomMetaValue> array;

    static LoomMetaValue make_u64(uint64_t v) {
        LoomMetaValue m; m.type = LoomMetaType::U64; m.scalar = v; return m;
    }
    static LoomMetaValue make_i64(int64_t v) {
        LoomMetaValue m; m.type = LoomMetaType::I64; m.scalar = v; return m;
    }
    static LoomMetaValue make_f64(double v) {
        LoomMetaValue m; m.type = LoomMetaType::F64; m.scalar = v; return m;
    }
    static LoomMetaValue make_bool(bool v) {
        LoomMetaValue m; m.type = LoomMetaType::Bool; m.scalar = v; return m;
    }
    static LoomMetaValue make_string(std::string v) {
        LoomMetaValue m; m.type = LoomMetaType::String; m.scalar = std::move(v); return m;
    }
    static LoomMetaValue make_bytes(std::vector<uint8_t> v) {
        LoomMetaValue m; m.type = LoomMetaType::Bytes; m.scalar = std::move(v); return m;
    }
    static LoomMetaValue make_string_array(const std::vector<std::string>& items) {
        LoomMetaValue m;
        m.type = LoomMetaType::Array;
        m.array_elem_type = LoomMetaType::String;
        m.array.reserve(items.size());
        for (const auto& s : items) m.array.push_back(make_string(s));
        return m;
    }
    static LoomMetaValue make_u64_array(const std::vector<uint64_t>& items) {
        LoomMetaValue m;
        m.type = LoomMetaType::Array;
        m.array_elem_type = LoomMetaType::U64;
        m.array.reserve(items.size());
        for (uint64_t x : items) m.array.push_back(make_u64(x));
        return m;
    }
};

struct LoomTensorEntry {
    std::string name;
    uint32_t raw_dtype = 0;      // Matches DType for dense 1..5; 100+ for packed codecs.
    DType dtype = DType::Invalid;
    uint32_t layout_kind = 0;    // 0 = DenseContiguous
    uint32_t rank = 0;
    std::array<int64_t, kMaxRank> dims{};
    uint32_t quant_meta_idx = 0xFFFFFFFFu;
    uint32_t shard_index = 0;
    uint64_t data_offset = 0;    // Relative to DATA section start; multiple of tensor_align.
    uint64_t byte_size = 0;
};

struct LoomQuantEntry {
    std::string codec;        // e.g. "int4_sym_g32_fp16", "int4_sym_pc_fp16"
    uint32_t group_size = 32; // Group size along K (or K for per-channel)
    int32_t qmin = -8;
    int32_t qmax = 7;
    int32_t offset = 8;
    std::string pack;         // e.g. "i4_interleave8_u32" or "lloyd3nz_bp21_u32x3"
    std::string scale_tensor; // Tensor name in TNDX
    std::string codebook_tensor; // Optional codebook tensor name in TNDX (e.g. FP32 [4] or [E, 4])
    std::string smooth_tensor;   // Optional channel_smooth diagonal tensor name in TNDX (FP16 [K] or [E, K])
    std::string rot_kind;     // "none" or "rwht"
    uint32_t rot_block = 0;   // 0 = unrotated, 128 = blockwise RWHT-128
    uint64_t rot_seed = 1337;
    bool rot_folded_offline = false;
};

struct LoomTokenizerBlob {
    uint32_t format = 1;         // 1 = HuggingFace tokenizer.json
    uint32_t bos_id = 0;
    uint32_t eos_id = 0;
    uint32_t pad_id = 0;
    std::vector<uint32_t> extra_eos_ids;
    std::vector<uint8_t> tokenizer_payload;
    std::string chat_template;
    bool present = false;
};

struct LoomContainerLimits {
    uint32_t max_section_count = 64u;
    uint32_t max_meta_entries = 4096u;
    uint32_t max_tensor_count = 65536u;
    uint32_t max_key_len = 1024u;
    uint32_t max_name_len = 1024u;
    uint32_t max_array_count = 4096u;
    uint64_t max_meta_section_bytes = 64ull * 1024ull * 1024ull;
    uint64_t max_string_bytes = 64ull * 1024ull * 1024ull;
    uint64_t max_graph_bytes = 16ull * 1024ull * 1024ull;
    uint64_t max_tokenizer_bytes = 128ull * 1024ull * 1024ull;
};

// Hardened reader for .loom and .vloom containers implementing WeightStore.
// Calling open_file() validates headers/metadata without touching the GPU;
// load_weights() streams DATA into a single tensor_align-aligned VRAM slab.
class LoomContainer final : public WeightStore {
public:
    LoomContainer() = default;
    ~LoomContainer() override;

    LoomContainer(const LoomContainer&) = delete;
    LoomContainer& operator=(const LoomContainer&) = delete;
    LoomContainer(LoomContainer&& other) noexcept;
    LoomContainer& operator=(LoomContainer&& other) noexcept;

    static Status open_file(const std::string& path, LoomContainer& out,
                            const LoomContainerLimits& limits = {});
    static Status open_and_load_file(const std::string& path, LoomContainer& out,
                                     const LoomContainerLimits& limits = {});
    static Status open_and_load_file_if(const std::string& path, LoomContainer& out,
                                        const std::function<bool(std::string_view)>& skip_pred,
                                        const LoomContainerLimits& limits = {});

    Status load_weights();
    // Loads only tensors for which `skip_pred(name)` returns false into a tightly
    // packed VRAM slab (used by ExpertTier offloading to keep routed experts out of VRAM).
    Status load_weights_if(const std::function<bool(std::string_view)>& skip_pred);
    // Reads one tensor's raw bytes from DATA into caller-provided host buffer.
    Status read_tensor_bytes(std::string_view name, void* dst, size_t dst_bytes) const;
    Status verify_checksums() const;

    // Populates ModelConfig from standard META keys (no external config.json needed).
    Status to_model_config(ModelConfig& out) const;

    // Validates that this container is a companion_only file linked to base's model_uuid.
    Status validate_companion(const LoomContainer& base) const;

    // WeightStore interface.
    const WeightTensor* find(std::string_view name) const override;
    size_t tensor_count() const override { return tensor_entries_.size(); }
    size_t vram_bytes() const override { return slab_bytes_; }

    // Container accessors.
    const std::string& path() const { return path_; }
    const LoomFileHeader& header() const { return header_; }
    const std::vector<LoomSectionEntry>& sections() const { return sections_; }
    const std::unordered_map<std::string, LoomMetaValue>& meta() const { return meta_; }
    const std::vector<LoomTensorEntry>& tensor_entries() const { return tensor_entries_; }
    const std::string& graph_json() const { return graph_json_; }
    const std::string& quant_meta_json() const { return quant_meta_json_; }
    const std::vector<LoomQuantEntry>& quant_entries() const { return quant_entries_; }
    const LoomQuantEntry* find_quant_entry(uint32_t idx) const {
        return idx < quant_entries_.size() ? &quant_entries_[idx] : nullptr;
    }
    const LoomQuantEntry* find_quant_for_tensor(std::string_view name) const;
    const LoomTokenizerBlob& tokenizer() const { return tokenizer_; }

    bool has_checksums() const { return (header_.header_flags & kLoomFlagHasChecksums) != 0; }
    bool is_multi_shard() const { return (header_.header_flags & kLoomFlagMultiShard) != 0; }
    bool is_companion_only() const { return (header_.header_flags & kLoomFlagCompanionOnly) != 0; }
    bool is_vision_tower() const { return (header_.header_flags & kLoomFlagVisionTower) != 0; }
    bool is_audio_tower() const { return (header_.header_flags & kLoomFlagAudioTower) != 0; }
    std::string model_uuid_string() const { return loom_uuid_to_string(header_.model_uuid); }

    const LoomMetaValue* find_meta(std::string_view key) const;
    std::string meta_string(std::string_view key, std::string_view fallback = "") const;
    uint64_t meta_u64(std::string_view key, uint64_t fallback = 0) const;
    double meta_f64(std::string_view key, double fallback = 0.0) const;
    bool meta_bool(std::string_view key, bool fallback = false) const;
    std::vector<std::string> meta_string_array(std::string_view key) const;

    std::string role() const { return meta_string("split.role", "all"); }
    std::string companion_uuid() const { return meta_string("split.companion_uuid", ""); }
    std::vector<std::string> companions() const { return meta_string_array("split.companions"); }

private:
    void release();
    const LoomSectionEntry* find_section(uint32_t tag) const;

    std::string path_;
    LoomFileHeader header_{};
    std::vector<LoomSectionEntry> sections_;
    std::unordered_map<std::string, LoomMetaValue> meta_;
    std::vector<LoomTensorEntry> tensor_entries_;
    std::unordered_map<std::string, WeightTensor> tensors_;
    std::string graph_json_;
    std::string quant_meta_json_;
    std::vector<LoomQuantEntry> quant_entries_;
    std::unordered_map<std::string, uint32_t> tensor_quant_idx_;
    LoomTokenizerBlob tokenizer_{};

    void* slab_alloc_ptr_ = nullptr;
    void* slab_aligned_ptr_ = nullptr;
    size_t slab_bytes_ = 0;
};

// Serialization helpers used by tools/loom_pack and unit tests.
Status encode_loom_meta(const std::vector<std::pair<std::string, LoomMetaValue>>& entries,
                        std::vector<uint8_t>& out);
Status encode_loom_tndx(const std::vector<LoomTensorEntry>& entries,
                        std::vector<uint8_t>& out);
Status encode_loom_ttok(const LoomTokenizerBlob& tok, std::vector<uint8_t>& out);

} // namespace loom
