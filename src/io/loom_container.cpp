#include "loom/loom_container.hpp"
#include "loom_json.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace loom {

namespace {

using io_internal::JsonParser;
using io_internal::JsonValue;
using io_internal::safe_add_u64;
using io_internal::safe_mul_u64;

constexpr size_t kStreamChunkBytes = 16u * 1024u * 1024u;

const std::array<uint32_t, 256>& crc32c_table() {
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

bool is_pow2_u32(uint32_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

class BufReader {
public:
    BufReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    size_t remaining() const { return size_ - pos_; }
    bool eof() const { return pos_ == size_; }

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining()) return false;
        if (n > 0) std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }

    template <typename T>
    bool read_pod(T& out) {
        return read_bytes(&out, sizeof(T));
    }

    bool read_string(std::string& out, uint64_t len, uint64_t cap) {
        if (len > cap || len > remaining()) return false;
        out.assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
};

template <typename T>
void append_pod(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

void append_bytes(std::vector<uint8_t>& out, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    if (n > 0) out.insert(out.end(), p, p + n);
}

bool valid_meta_type(uint8_t raw) {
    return raw >= 1 && raw <= 7;
}

Status decode_meta_scalar(BufReader& r, LoomMetaType t, const LoomContainerLimits& lim, LoomMetaValue& out) {
    switch (t) {
        case LoomMetaType::U64: {
            uint64_t v = 0;
            if (!r.read_pod(v)) return Status::error(StatusCode::VerifyFailed, "META truncated u64");
            out = LoomMetaValue::make_u64(v);
            return Status::ok();
        }
        case LoomMetaType::I64: {
            int64_t v = 0;
            if (!r.read_pod(v)) return Status::error(StatusCode::VerifyFailed, "META truncated i64");
            out = LoomMetaValue::make_i64(v);
            return Status::ok();
        }
        case LoomMetaType::F64: {
            double v = 0.0;
            if (!r.read_pod(v)) return Status::error(StatusCode::VerifyFailed, "META truncated f64");
            out = LoomMetaValue::make_f64(v);
            return Status::ok();
        }
        case LoomMetaType::Bool: {
            uint8_t v = 0;
            if (!r.read_pod(v)) return Status::error(StatusCode::VerifyFailed, "META truncated bool");
            if (v > 1) return Status::error(StatusCode::VerifyFailed, "META invalid bool value");
            out = LoomMetaValue::make_bool(v != 0);
            return Status::ok();
        }
        case LoomMetaType::String: {
            uint32_t len = 0;
            if (!r.read_pod(len)) return Status::error(StatusCode::VerifyFailed, "META truncated string len");
            std::string s;
            if (!r.read_string(s, len, lim.max_string_bytes)) {
                return Status::error(StatusCode::VerifyFailed, "META string out of bounds or exceeds cap");
            }
            out = LoomMetaValue::make_string(std::move(s));
            return Status::ok();
        }
        case LoomMetaType::Bytes: {
            uint32_t len = 0;
            if (!r.read_pod(len)) return Status::error(StatusCode::VerifyFailed, "META truncated bytes len");
            if (len > lim.max_string_bytes || len > r.remaining()) {
                return Status::error(StatusCode::VerifyFailed, "META bytes out of bounds or exceeds cap");
            }
            std::vector<uint8_t> b(len);
            if (!r.read_bytes(b.data(), len)) {
                return Status::error(StatusCode::VerifyFailed, "META truncated bytes payload");
            }
            out = LoomMetaValue::make_bytes(std::move(b));
            return Status::ok();
        }
        case LoomMetaType::Array:
            return Status::error(StatusCode::VerifyFailed, "META nested arrays are disallowed");
    }
    return Status::error(StatusCode::VerifyFailed, "META unknown scalar type");
}

Status encode_meta_scalar(const LoomMetaValue& v, std::vector<uint8_t>& out) {
    switch (v.type) {
        case LoomMetaType::U64:
            append_pod(out, std::get<uint64_t>(v.scalar));
            return Status::ok();
        case LoomMetaType::I64:
            append_pod(out, std::get<int64_t>(v.scalar));
            return Status::ok();
        case LoomMetaType::F64:
            append_pod(out, std::get<double>(v.scalar));
            return Status::ok();
        case LoomMetaType::Bool: {
            const uint8_t b = std::get<bool>(v.scalar) ? 1u : 0u;
            append_pod(out, b);
            return Status::ok();
        }
        case LoomMetaType::String: {
            const auto& s = std::get<std::string>(v.scalar);
            if (s.size() > std::numeric_limits<uint32_t>::max()) {
                return Status::error(StatusCode::InvalidArg, "META string exceeds u32 max");
            }
            const uint32_t len = static_cast<uint32_t>(s.size());
            append_pod(out, len);
            append_bytes(out, s.data(), s.size());
            return Status::ok();
        }
        case LoomMetaType::Bytes: {
            const auto& b = std::get<std::vector<uint8_t>>(v.scalar);
            if (b.size() > std::numeric_limits<uint32_t>::max()) {
                return Status::error(StatusCode::InvalidArg, "META bytes exceeds u32 max");
            }
            const uint32_t len = static_cast<uint32_t>(b.size());
            append_pod(out, len);
            append_bytes(out, b.data(), b.size());
            return Status::ok();
        }
        case LoomMetaType::Array:
            return Status::error(StatusCode::InvalidArg, "META nested arrays are disallowed");
    }
    return Status::error(StatusCode::InvalidArg, "META unknown type");
}

bool raw_dtype_to_dense(uint32_t raw, DType& out) {
    switch (raw) {
        case 1: out = DType::FP32; return true;
        case 2: out = DType::FP16; return true;
        case 3: out = DType::BF16; return true;
        case 4: out = DType::INT8; return true;
        case 5: out = DType::INT32; return true;
        default: out = DType::Invalid; return false;
    }
}

Status read_section_bytes(std::ifstream& in, const LoomSectionEntry& sec, uint64_t cap, std::vector<uint8_t>& out) {
    if (sec.byte_size > cap) {
        return Status::error(StatusCode::VerifyFailed,
                             "section " + loom_tag_to_string(sec.tag) + " exceeds size cap");
    }
    out.resize(static_cast<size_t>(sec.byte_size));
    in.seekg(static_cast<std::streamoff>(sec.offset), std::ios::beg);
    if (!in || (sec.byte_size > 0 &&
                !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sec.byte_size)))) {
        return Status::error(StatusCode::VerifyFailed,
                             "failed reading section " + loom_tag_to_string(sec.tag));
    }
    return Status::ok();
}

Status verify_file_range_crc32c(std::ifstream& in, uint64_t offset, uint64_t byte_size,
                                uint64_t expected_crc, const char* label) {
    if (expected_crc > UINT32_MAX) {
        return Status::error(StatusCode::VerifyFailed, std::string(label) + " CRC32C out of range");
    }
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) return Status::error(StatusCode::VerifyFailed, std::string(label) + " seek failed");
    std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(byte_size, kStreamChunkBytes)));
    uint32_t crc = 0;
    uint64_t rem = byte_size;
    while (rem > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n))) {
            return Status::error(StatusCode::VerifyFailed, std::string(label) + " short read during CRC32C");
        }
        crc = loom_crc32c_update(crc, buf.data(), n);
        rem -= n;
    }
    if (crc != static_cast<uint32_t>(expected_crc)) {
        return Status::error(StatusCode::VerifyFailed, std::string(label) + " CRC32C mismatch");
    }
    return Status::ok();
}

} // namespace

// ---------------- Public Utilities ----------------

uint32_t loom_crc32c_update(uint32_t crc, const void* data, size_t len) {
    const auto& tbl = crc32c_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

uint32_t loom_crc32c(const void* data, size_t len) {
    return loom_crc32c_update(0u, data, len);
}

std::string loom_uuid_to_string(const uint8_t uuid[16]) {
    char buf[37];
    std::snprintf(buf, sizeof(buf),
                  "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  uuid[0], uuid[1], uuid[2], uuid[3],
                  uuid[4], uuid[5], uuid[6], uuid[7],
                  uuid[8], uuid[9], uuid[10], uuid[11],
                  uuid[12], uuid[13], uuid[14], uuid[15]);
    return std::string(buf);
}

bool loom_uuid_from_string(std::string_view s, uint8_t out[16]) {
    if (s.size() != 36) return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    size_t bi = 0;
    for (size_t i = 0; i < s.size();) {
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (s[i] != '-') return false;
            ++i;
            continue;
        }
        if (i + 1 >= s.size() || bi >= 16) return false;
        const int hi = hex(s[i]);
        const int lo = hex(s[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[bi++] = static_cast<uint8_t>((hi << 4) | lo);
        i += 2;
    }
    return bi == 16;
}

std::array<uint8_t, 16> loom_generate_uuid_v4() {
    std::array<uint8_t, 16> u{};
    std::random_device rd;
    for (size_t i = 0; i < 16; ++i) {
        u[i] = static_cast<uint8_t>(rd() & 0xFFu);
    }
    u[6] = static_cast<uint8_t>((u[6] & 0x0Fu) | 0x40u); // version 4
    u[8] = static_cast<uint8_t>((u[8] & 0x3Fu) | 0x80u); // RFC 4122 variant
    return u;
}

bool loom_is_safe_companion_name(std::string_view name) {
    if (name.empty() || name.size() > 255u) return false;
    if (name == "." || name == "..") return false;
    if (name.back() == '.' || name.back() == ' ') return false;
    if (name.find("..") != std::string_view::npos) return false;
    for (char ch : name) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20 || ch == '/' || ch == '\\' || ch == ':') return false;
    }
    return true;
}

std::string loom_tag_to_string(uint32_t tag) {
    std::string s(4, '?');
    bool printable = true;
    for (int i = 0; i < 4; ++i) {
        const unsigned char c = static_cast<unsigned char>((tag >> (i * 8)) & 0xFFu);
        if (c < 0x20 || c > 0x7E) printable = false;
        s[static_cast<size_t>(i)] = static_cast<char>(c);
    }
    if (printable) return s;
    char hex[11];
    std::snprintf(hex, sizeof(hex), "0x%08x", tag);
    return std::string(hex);
}

// ---------------- Serializers ----------------

Status encode_loom_meta(const std::vector<std::pair<std::string, LoomMetaValue>>& entries,
                        std::vector<uint8_t>& out) {
    out.clear();
    if (entries.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::error(StatusCode::InvalidArg, "META entry count overflow");
    }
    const uint32_t count = static_cast<uint32_t>(entries.size());
    append_pod(out, count);
    for (const auto& [key, val] : entries) {
        if (key.empty() || key.size() > std::numeric_limits<uint16_t>::max()) {
            return Status::error(StatusCode::InvalidArg, "META invalid key length: " + key);
        }
        const uint16_t klen = static_cast<uint16_t>(key.size());
        append_pod(out, klen);
        append_bytes(out, key.data(), key.size());
        const uint8_t vtype = static_cast<uint8_t>(val.type);
        append_pod(out, vtype);
        if (val.type == LoomMetaType::Array) {
            if (val.array.size() > std::numeric_limits<uint32_t>::max()) {
                return Status::error(StatusCode::InvalidArg, "META array count overflow");
            }
            const uint8_t etype = static_cast<uint8_t>(val.array_elem_type);
            const uint32_t acnt = static_cast<uint32_t>(val.array.size());
            append_pod(out, etype);
            append_pod(out, acnt);
            for (const LoomMetaValue& elem : val.array) {
                if (elem.type != val.array_elem_type) {
                    return Status::error(StatusCode::InvalidArg, "META array element type mismatch for " + key);
                }
                if (Status st = encode_meta_scalar(elem, out); !st) return st;
            }
        } else {
            if (Status st = encode_meta_scalar(val, out); !st) return st;
        }
    }
    return Status::ok();
}

Status encode_loom_tndx(const std::vector<LoomTensorEntry>& entries,
                        std::vector<uint8_t>& out) {
    out.clear();
    if (entries.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::error(StatusCode::InvalidArg, "TNDX tensor count overflow");
    }
    const uint32_t count = static_cast<uint32_t>(entries.size());
    const uint32_t reserved = 0;
    append_pod(out, count);
    append_pod(out, reserved);
    for (const LoomTensorEntry& e : entries) {
        if (e.name.empty() || e.name.size() > std::numeric_limits<uint16_t>::max()) {
            return Status::error(StatusCode::InvalidArg, "TNDX invalid tensor name: " + e.name);
        }
        if (e.rank == 0 || e.rank > kMaxRank) {
            return Status::error(StatusCode::InvalidArg, "TNDX invalid rank for: " + e.name);
        }
        const uint16_t nlen = static_cast<uint16_t>(e.name.size());
        append_pod(out, nlen);
        append_bytes(out, e.name.data(), e.name.size());
        append_pod(out, e.raw_dtype);
        append_pod(out, e.layout_kind);
        append_pod(out, e.rank);
        for (size_t i = 0; i < kMaxRank; ++i) {
            const int64_t d = i < e.rank ? e.dims[i] : 0;
            append_pod(out, d);
        }
        append_pod(out, e.quant_meta_idx);
        append_pod(out, e.shard_index);
        append_pod(out, e.data_offset);
        append_pod(out, e.byte_size);
    }
    return Status::ok();
}

Status encode_loom_ttok(const LoomTokenizerBlob& tok, std::vector<uint8_t>& out) {
    out.clear();
    if (tok.extra_eos_ids.size() > std::numeric_limits<uint32_t>::max() ||
        tok.tokenizer_payload.size() > std::numeric_limits<uint32_t>::max() ||
        tok.chat_template.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::error(StatusCode::InvalidArg, "TTOK field exceeds u32 max");
    }
    append_pod(out, tok.format);
    append_pod(out, tok.bos_id);
    append_pod(out, tok.eos_id);
    append_pod(out, tok.pad_id);
    const uint32_t extra_n = static_cast<uint32_t>(tok.extra_eos_ids.size());
    append_pod(out, extra_n);
    for (uint32_t id : tok.extra_eos_ids) append_pod(out, id);
    const uint32_t tlen = static_cast<uint32_t>(tok.tokenizer_payload.size());
    append_pod(out, tlen);
    append_bytes(out, tok.tokenizer_payload.data(), tok.tokenizer_payload.size());
    const uint32_t clen = static_cast<uint32_t>(tok.chat_template.size());
    append_pod(out, clen);
    append_bytes(out, tok.chat_template.data(), tok.chat_template.size());
    return Status::ok();
}

// ---------------- LoomContainer ----------------

LoomContainer::~LoomContainer() {
    release();
}

LoomContainer::LoomContainer(LoomContainer&& other) noexcept {
    *this = std::move(other);
}

LoomContainer& LoomContainer::operator=(LoomContainer&& other) noexcept {
    if (this != &other) {
        release();
        path_ = std::move(other.path_);
        header_ = other.header_;
        sections_ = std::move(other.sections_);
        meta_ = std::move(other.meta_);
        tensor_entries_ = std::move(other.tensor_entries_);
        tensors_ = std::move(other.tensors_);
        graph_json_ = std::move(other.graph_json_);
        quant_meta_json_ = std::move(other.quant_meta_json_);
        tokenizer_ = std::move(other.tokenizer_);
        slab_alloc_ptr_ = other.slab_alloc_ptr_;
        slab_aligned_ptr_ = other.slab_aligned_ptr_;
        slab_bytes_ = other.slab_bytes_;
        other.slab_alloc_ptr_ = nullptr;
        other.slab_aligned_ptr_ = nullptr;
        other.slab_bytes_ = 0;
    }
    return *this;
}

void LoomContainer::release() {
#if LOOM_HAS_HIP
    if (slab_alloc_ptr_) {
        (void)hipFree(slab_alloc_ptr_);
        slab_alloc_ptr_ = nullptr;
    }
#endif
    slab_aligned_ptr_ = nullptr;
    slab_bytes_ = 0;
    tensors_.clear();
}

const LoomSectionEntry* LoomContainer::find_section(uint32_t tag) const {
    for (const auto& s : sections_) {
        if (s.tag == tag) return &s;
    }
    return nullptr;
}

const WeightTensor* LoomContainer::find(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
}

const LoomMetaValue* LoomContainer::find_meta(std::string_view key) const {
    auto it = meta_.find(std::string(key));
    return it == meta_.end() ? nullptr : &it->second;
}

std::string LoomContainer::meta_string(std::string_view key, std::string_view fallback) const {
    const LoomMetaValue* v = find_meta(key);
    if (!v || v->type != LoomMetaType::String) return std::string(fallback);
    return std::get<std::string>(v->scalar);
}

uint64_t LoomContainer::meta_u64(std::string_view key, uint64_t fallback) const {
    const LoomMetaValue* v = find_meta(key);
    if (!v) return fallback;
    if (v->type == LoomMetaType::U64) return std::get<uint64_t>(v->scalar);
    if (v->type == LoomMetaType::I64) {
        const int64_t x = std::get<int64_t>(v->scalar);
        return x >= 0 ? static_cast<uint64_t>(x) : fallback;
    }
    return fallback;
}

double LoomContainer::meta_f64(std::string_view key, double fallback) const {
    const LoomMetaValue* v = find_meta(key);
    if (!v || v->type != LoomMetaType::F64) return fallback;
    return std::get<double>(v->scalar);
}

bool LoomContainer::meta_bool(std::string_view key, bool fallback) const {
    const LoomMetaValue* v = find_meta(key);
    if (!v || v->type != LoomMetaType::Bool) return fallback;
    return std::get<bool>(v->scalar);
}

std::vector<std::string> LoomContainer::meta_string_array(std::string_view key) const {
    std::vector<std::string> out;
    const LoomMetaValue* v = find_meta(key);
    if (!v || v->type != LoomMetaType::Array || v->array_elem_type != LoomMetaType::String) return out;
    out.reserve(v->array.size());
    for (const LoomMetaValue& elem : v->array) {
        if (elem.type == LoomMetaType::String) out.push_back(std::get<std::string>(elem.scalar));
    }
    return out;
}

Status LoomContainer::open_file(const std::string& path, LoomContainer& out,
                                const LoomContainerLimits& limits) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return Status::error(StatusCode::NotFound, "failed to open loom container: " + path);
    const auto fsz = in.tellg();
    if (fsz < static_cast<std::streamoff>(sizeof(LoomFileHeader))) {
        return Status::error(StatusCode::VerifyFailed, "loom file smaller than 64-byte header");
    }
    const uint64_t actual_size = static_cast<uint64_t>(fsz);
    in.seekg(0, std::ios::beg);

    LoomFileHeader hdr{};
    if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return Status::error(StatusCode::VerifyFailed, "failed reading loom header");
    }
    if (std::memcmp(hdr.magic, kLoomMagic.data(), kLoomMagic.size()) != 0) {
        return Status::error(StatusCode::VerifyFailed, "invalid loom magic bytes");
    }
    if (hdr.version_major != kLoomVersionMajor) {
        return Status::error(StatusCode::Unsupported,
                             "unsupported loom major version: " + std::to_string(hdr.version_major));
    }
    if (hdr.tensor_align < 256u || !is_pow2_u32(hdr.tensor_align)) {
        return Status::error(StatusCode::VerifyFailed, "loom tensor_align must be power-of-two >= 256");
    }
    if (hdr.file_size != actual_size) {
        return Status::error(StatusCode::VerifyFailed, "loom header file_size does not match OS file size");
    }
    if (hdr.dir_offset != sizeof(LoomFileHeader)) {
        return Status::error(StatusCode::VerifyFailed, "loom dir_offset must be 64 in v0.1");
    }
    if (hdr.section_count == 0 || hdr.section_count > limits.max_section_count) {
        return Status::error(StatusCode::VerifyFailed, "loom section_count invalid or exceeds cap");
    }
    if ((hdr.header_flags & kLoomFlagHasChecksums) != 0) {
        const uint32_t expected = loom_crc32c(&hdr, 56u);
        if (hdr.header_crc32c != expected) {
            return Status::error(StatusCode::VerifyFailed, "loom header CRC32C mismatch");
        }
    }

    uint64_t dir_bytes = 0;
    uint64_t dir_end = 0;
    if (!safe_mul_u64(hdr.section_count, sizeof(LoomSectionEntry), dir_bytes) ||
        !safe_add_u64(hdr.dir_offset, dir_bytes, dir_end) ||
        dir_end > actual_size) {
        return Status::error(StatusCode::VerifyFailed, "loom section directory out of bounds");
    }

    std::vector<LoomSectionEntry> secs(hdr.section_count);
    in.seekg(static_cast<std::streamoff>(hdr.dir_offset), std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(secs.data()), static_cast<std::streamsize>(dir_bytes))) {
        return Status::error(StatusCode::VerifyFailed, "failed reading loom section directory");
    }

    // Validate section bounds, uniqueness, flags, and non-overlap.
    std::set<uint32_t> seen_tags;
    struct Range { uint64_t start; uint64_t end; uint32_t tag; };
    std::vector<Range> ranges;
    ranges.reserve(secs.size());

    for (const LoomSectionEntry& s : secs) {
        uint64_t sec_end = 0;
        if (s.offset < dir_end || !safe_add_u64(s.offset, s.byte_size, sec_end) || sec_end > actual_size) {
            return Status::error(StatusCode::VerifyFailed,
                                 "loom section out of bounds: " + loom_tag_to_string(s.tag));
        }
        if (!seen_tags.insert(s.tag).second) {
            return Status::error(StatusCode::VerifyFailed,
                                 "duplicate loom section tag: " + loom_tag_to_string(s.tag));
        }
        if (s.tag == kLoomTagData && (s.flags & kLoomSecFlagCompressed) != 0) {
            return Status::error(StatusCode::VerifyFailed, "loom DATA section must never be compressed");
        }
        if (s.tag == kLoomTagData && (s.offset % hdr.tensor_align) != 0) {
            return Status::error(StatusCode::VerifyFailed, "loom DATA section offset is not tensor_align-aligned");
        }
        const bool known = (s.tag == kLoomTagMeta || s.tag == kLoomTagTndx || s.tag == kLoomTagData ||
                            s.tag == kLoomTagGrph || s.tag == kLoomTagQmet || s.tag == kLoomTagTtok ||
                            s.tag == kLoomTagLsig);
        if (!known && (s.flags & kLoomSecFlagRequired) != 0) {
            return Status::error(StatusCode::Unsupported,
                                 "unknown required loom section: " + loom_tag_to_string(s.tag));
        }
        if (known && (s.flags & kLoomSecFlagCompressed) != 0) {
            return Status::error(StatusCode::Unsupported,
                                 "compressed loom section not yet supported in v0.1: " + loom_tag_to_string(s.tag));
        }
        ranges.push_back(Range{s.offset, sec_end, s.tag});
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const Range& a, const Range& b) { return a.start < b.start; });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].start < ranges[i - 1].end) {
            return Status::error(StatusCode::VerifyFailed,
                                 "overlapping loom sections: " + loom_tag_to_string(ranges[i - 1].tag) +
                                     " and " + loom_tag_to_string(ranges[i].tag));
        }
    }

    LoomContainer tmp;
    tmp.path_ = path;
    tmp.header_ = hdr;
    tmp.sections_ = std::move(secs);

    // 1. META (required).
    const LoomSectionEntry* sec_meta = tmp.find_section(kLoomTagMeta);
    if (!sec_meta) {
        return Status::error(StatusCode::VerifyFailed, "loom container missing required META section");
    }
    {
        std::vector<uint8_t> buf;
        if (Status st = read_section_bytes(in, *sec_meta, limits.max_meta_section_bytes, buf); !st) return st;
        if (tmp.has_checksums() || sec_meta->crc32c != 0) {
            if (loom_crc32c(buf.data(), buf.size()) != static_cast<uint32_t>(sec_meta->crc32c)) {
                return Status::error(StatusCode::VerifyFailed, "loom META CRC32C mismatch");
            }
        }
        BufReader r(buf.data(), buf.size());
        uint32_t entry_count = 0;
        if (!r.read_pod(entry_count) || entry_count > limits.max_meta_entries) {
            return Status::error(StatusCode::VerifyFailed, "loom META entry_count invalid or exceeds cap");
        }
        for (uint32_t i = 0; i < entry_count; ++i) {
            uint16_t klen = 0;
            if (!r.read_pod(klen) || klen == 0) {
                return Status::error(StatusCode::VerifyFailed, "loom META invalid key length");
            }
            std::string key;
            if (!r.read_string(key, klen, limits.max_key_len)) {
                return Status::error(StatusCode::VerifyFailed, "loom META key out of bounds or exceeds cap");
            }
            uint8_t vtype_raw = 0;
            if (!r.read_pod(vtype_raw) || !valid_meta_type(vtype_raw)) {
                return Status::error(StatusCode::VerifyFailed, "loom META invalid value type for " + key);
            }
            LoomMetaValue val;
            val.type = static_cast<LoomMetaType>(vtype_raw);
            if (val.type == LoomMetaType::Array) {
                uint8_t etype_raw = 0;
                uint32_t acnt = 0;
                if (!r.read_pod(etype_raw) || !valid_meta_type(etype_raw) ||
                    etype_raw == static_cast<uint8_t>(LoomMetaType::Array) ||
                    !r.read_pod(acnt) || acnt > limits.max_array_count) {
                    return Status::error(StatusCode::VerifyFailed, "loom META invalid array header for " + key);
                }
                val.array_elem_type = static_cast<LoomMetaType>(etype_raw);
                val.array.reserve(acnt);
                for (uint32_t j = 0; j < acnt; ++j) {
                    LoomMetaValue elem;
                    if (Status st = decode_meta_scalar(r, val.array_elem_type, limits, elem); !st) return st;
                    val.array.push_back(std::move(elem));
                }
            } else {
                if (Status st = decode_meta_scalar(r, val.type, limits, val); !st) return st;
            }
            tmp.meta_.insert_or_assign(std::move(key), std::move(val));
        }
        if (!r.eof()) {
            return Status::error(StatusCode::VerifyFailed, "loom META trailing bytes");
        }
    }

    // Validate companion names for path traversal safety.
    for (const std::string& comp : tmp.meta_string_array("split.companions")) {
        if (!loom_is_safe_companion_name(comp)) {
            return Status::error(StatusCode::VerifyFailed, "unsafe split.companions entry: " + comp);
        }
    }

    // 2. TNDX / DATA (required together if tensors present).
    const LoomSectionEntry* sec_tndx = tmp.find_section(kLoomTagTndx);
    const LoomSectionEntry* sec_data = tmp.find_section(kLoomTagData);
    if ((sec_tndx != nullptr) != (sec_data != nullptr)) {
        return Status::error(StatusCode::VerifyFailed, "loom TNDX and DATA must both be present or both absent");
    }
    if (sec_tndx && sec_data) {
        std::vector<uint8_t> buf;
        if (Status st = read_section_bytes(in, *sec_tndx, limits.max_meta_section_bytes, buf); !st) return st;
        if (tmp.has_checksums() || sec_tndx->crc32c != 0) {
            if (loom_crc32c(buf.data(), buf.size()) != static_cast<uint32_t>(sec_tndx->crc32c)) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX CRC32C mismatch");
            }
        }
        BufReader r(buf.data(), buf.size());
        uint32_t tcount = 0, reserved = 0;
        if (!r.read_pod(tcount) || !r.read_pod(reserved) || tcount > limits.max_tensor_count) {
            return Status::error(StatusCode::VerifyFailed, "loom TNDX header invalid or exceeds cap");
        }
        std::set<std::string> seen_names;
        struct DataRange { uint64_t start; uint64_t end; std::string name; };
        std::vector<DataRange> data_ranges;
        data_ranges.reserve(tcount);
        tmp.tensor_entries_.reserve(tcount);

        for (uint32_t i = 0; i < tcount; ++i) {
            uint16_t nlen = 0;
            if (!r.read_pod(nlen) || nlen == 0) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX invalid name length");
            }
            LoomTensorEntry te;
            if (!r.read_string(te.name, nlen, limits.max_name_len)) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX name out of bounds or exceeds cap");
            }
            if (!r.read_pod(te.raw_dtype) || !r.read_pod(te.layout_kind) || !r.read_pod(te.rank)) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX truncated entry: " + te.name);
            }
            if (te.rank == 0 || te.rank > kMaxRank) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX invalid rank: " + te.name);
            }
            for (size_t d = 0; d < kMaxRank; ++d) {
                if (!r.read_pod(te.dims[d])) {
                    return Status::error(StatusCode::VerifyFailed, "loom TNDX truncated dims: " + te.name);
                }
                if (d < te.rank && te.dims[d] < 0) {
                    return Status::error(StatusCode::VerifyFailed, "loom TNDX negative dim: " + te.name);
                }
            }
            if (!r.read_pod(te.quant_meta_idx) || !r.read_pod(te.shard_index) ||
                !r.read_pod(te.data_offset) || !r.read_pod(te.byte_size)) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX truncated tail: " + te.name);
            }
            if (!seen_names.insert(te.name).second) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX duplicate tensor name: " + te.name);
            }
            if ((te.data_offset % hdr.tensor_align) != 0) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX unaligned data_offset: " + te.name);
            }
            uint64_t tend = 0;
            if (!safe_add_u64(te.data_offset, te.byte_size, tend) || tend > sec_data->byte_size) {
                return Status::error(StatusCode::VerifyFailed, "loom TNDX tensor range exceeds DATA: " + te.name);
            }
            if (raw_dtype_to_dense(te.raw_dtype, te.dtype) && te.layout_kind == 0) {
                std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
                TensorDesc desc = TensorDesc::make_dense_vec(te.dtype, dims_v, hdr.tensor_align);
                size_t expected_bytes = 0;
                if (Status st = desc.byte_size(expected_bytes); !st) return st;
                if (expected_bytes != te.byte_size) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "loom TNDX byte_size mismatch for dense tensor: " + te.name);
                }
            }
            data_ranges.push_back(DataRange{te.data_offset, tend, te.name});
            tmp.tensor_entries_.push_back(std::move(te));
        }
        if (!r.eof()) {
            return Status::error(StatusCode::VerifyFailed, "loom TNDX trailing bytes");
        }
        std::sort(data_ranges.begin(), data_ranges.end(),
                  [](const DataRange& a, const DataRange& b) { return a.start < b.start; });
        for (size_t i = 1; i < data_ranges.size(); ++i) {
            if (data_ranges[i].start < data_ranges[i - 1].end) {
                return Status::error(StatusCode::VerifyFailed,
                                     "loom TNDX overlapping tensor data: " + data_ranges[i - 1].name +
                                         " and " + data_ranges[i].name);
            }
        }
    }

    // 3. Optional GRPH (UTF-8 JSON, validated with bounded JsonParser).
    if (const LoomSectionEntry* sec_grph = tmp.find_section(kLoomTagGrph)) {
        std::vector<uint8_t> buf;
        if (Status st = read_section_bytes(in, *sec_grph, limits.max_graph_bytes, buf); !st) return st;
        if (tmp.has_checksums() || sec_grph->crc32c != 0) {
            if (loom_crc32c(buf.data(), buf.size()) != static_cast<uint32_t>(sec_grph->crc32c)) {
                return Status::error(StatusCode::VerifyFailed, "loom GRPH CRC32C mismatch");
            }
        }
        tmp.graph_json_.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
        JsonValue parsed;
        if (Status st = JsonParser(tmp.graph_json_, 16u, 65536u).parse(parsed); !st) {
            return Status::error(StatusCode::VerifyFailed, "loom GRPH invalid JSON: " + st.message);
        }
        if (!parsed.is_object()) {
            return Status::error(StatusCode::VerifyFailed, "loom GRPH root must be JSON object");
        }
    }

    // 4. Optional QMET (UTF-8 JSON, validated with bounded JsonParser).
    if (const LoomSectionEntry* sec_qmet = tmp.find_section(kLoomTagQmet)) {
        std::vector<uint8_t> buf;
        if (Status st = read_section_bytes(in, *sec_qmet, limits.max_meta_section_bytes, buf); !st) return st;
        if (tmp.has_checksums() || sec_qmet->crc32c != 0) {
            if (loom_crc32c(buf.data(), buf.size()) != static_cast<uint32_t>(sec_qmet->crc32c)) {
                return Status::error(StatusCode::VerifyFailed, "loom QMET CRC32C mismatch");
            }
        }
        tmp.quant_meta_json_.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
        JsonValue parsed;
        if (Status st = JsonParser(tmp.quant_meta_json_, 16u, 65536u).parse(parsed); !st) {
            return Status::error(StatusCode::VerifyFailed, "loom QMET invalid JSON: " + st.message);
        }
    }

    // 5. Optional TTOK (embedded tokenizer + chat template).
    if (const LoomSectionEntry* sec_ttok = tmp.find_section(kLoomTagTtok)) {
        std::vector<uint8_t> buf;
        if (Status st = read_section_bytes(in, *sec_ttok, limits.max_tokenizer_bytes, buf); !st) return st;
        if (tmp.has_checksums() || sec_ttok->crc32c != 0) {
            if (loom_crc32c(buf.data(), buf.size()) != static_cast<uint32_t>(sec_ttok->crc32c)) {
                return Status::error(StatusCode::VerifyFailed, "loom TTOK CRC32C mismatch");
            }
        }
        BufReader r(buf.data(), buf.size());
        uint32_t extra_n = 0;
        if (!r.read_pod(tmp.tokenizer_.format) || !r.read_pod(tmp.tokenizer_.bos_id) ||
            !r.read_pod(tmp.tokenizer_.eos_id) || !r.read_pod(tmp.tokenizer_.pad_id) ||
            !r.read_pod(extra_n) || extra_n > limits.max_array_count) {
            return Status::error(StatusCode::VerifyFailed, "loom TTOK header invalid");
        }
        tmp.tokenizer_.extra_eos_ids.resize(extra_n);
        for (uint32_t i = 0; i < extra_n; ++i) {
            if (!r.read_pod(tmp.tokenizer_.extra_eos_ids[i])) {
                return Status::error(StatusCode::VerifyFailed, "loom TTOK truncated extra_eos_ids");
            }
        }
        uint32_t tlen = 0;
        if (!r.read_pod(tlen) || tlen > limits.max_tokenizer_bytes || tlen > r.remaining()) {
            return Status::error(StatusCode::VerifyFailed, "loom TTOK tokenizer payload out of bounds");
        }
        tmp.tokenizer_.tokenizer_payload.resize(tlen);
        if (!r.read_bytes(tmp.tokenizer_.tokenizer_payload.data(), tlen)) {
            return Status::error(StatusCode::VerifyFailed, "loom TTOK truncated tokenizer payload");
        }
        uint32_t clen = 0;
        if (!r.read_pod(clen) || clen > limits.max_string_bytes || clen > r.remaining()) {
            return Status::error(StatusCode::VerifyFailed, "loom TTOK chat template out of bounds");
        }
        if (!r.read_string(tmp.tokenizer_.chat_template, clen, limits.max_string_bytes) || !r.eof()) {
            return Status::error(StatusCode::VerifyFailed, "loom TTOK chat template invalid or trailing bytes");
        }
        tmp.tokenizer_.present = true;
    }

    out = std::move(tmp);
    return Status::ok();
}

Status LoomContainer::open_and_load_file(const std::string& path, LoomContainer& out,
                                         const LoomContainerLimits& limits) {
    LoomContainer tmp;
    if (Status st = open_file(path, tmp, limits); !st) return st;
    if (Status st = tmp.load_weights(); !st) return st;
    out = std::move(tmp);
    return Status::ok();
}

Status LoomContainer::verify_checksums() const {
    if (!has_checksums()) return Status::ok();
    std::ifstream in(path_, std::ios::binary);
    if (!in) return Status::error(StatusCode::NotFound, "failed opening loom file for verify: " + path_);

    LoomFileHeader hdr{};
    if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return Status::error(StatusCode::VerifyFailed, "failed reading header for verify");
    }
    if (loom_crc32c(&hdr, 56u) != static_cast<uint32_t>(hdr.header_crc32c)) {
        return Status::error(StatusCode::VerifyFailed, "header CRC32C mismatch");
    }
    for (const LoomSectionEntry& s : sections_) {
        if (s.crc32c == 0 && !has_checksums()) continue;
        const std::string lbl = "section " + loom_tag_to_string(s.tag);
        if (Status st = verify_file_range_crc32c(in, s.offset, s.byte_size, s.crc32c, lbl.c_str()); !st) {
            return st;
        }
    }
    return Status::ok();
}

Status LoomContainer::load_weights() {
#if !LOOM_HAS_HIP
    return Status::error(StatusCode::Unsupported, "HIP disabled; cannot load .loom weights to VRAM");
#else
    const LoomSectionEntry* sec_data = find_section(kLoomTagData);
    if (!sec_data || tensor_entries_.empty()) {
        return Status::error(StatusCode::VerifyFailed, "loom container has no DATA/TNDX tensors to load");
    }
    if (slab_alloc_ptr_) return Status::ok();

    std::ifstream in(path_, std::ios::binary);
    if (!in) return Status::error(StatusCode::NotFound, "failed opening loom file for VRAM load: " + path_);

    const size_t align = static_cast<size_t>(header_.tensor_align);
    const size_t data_bytes = static_cast<size_t>(sec_data->byte_size);
    const size_t alloc_bytes = align_up(data_bytes + (align > 256u ? align : 0u), 256u);

    void* slab = nullptr;
    hipError_t he = hipMalloc(&slab, alloc_bytes);
    if (he != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory,
                             std::string("loom weight slab hipMalloc failed: ") + hipGetErrorString(he));
    }

    uintptr_t base_addr = reinterpret_cast<uintptr_t>(slab);
    const uintptr_t aligned_addr = (base_addr + align - 1u) & ~static_cast<uintptr_t>(align - 1u);
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(aligned_addr);

    in.seekg(static_cast<std::streamoff>(sec_data->offset), std::ios::beg);
    std::vector<uint8_t> bounce(std::min(kStreamChunkBytes, data_bytes > 0 ? data_bytes : size_t{1}));
    size_t off = 0;
    size_t rem = data_bytes;
    uint32_t crc = 0;
    while (rem > 0) {
        const size_t n = std::min(rem, bounce.size());
        if (!in.read(reinterpret_cast<char*>(bounce.data()), static_cast<std::streamsize>(n))) {
            (void)hipFree(slab);
            return Status::error(StatusCode::VerifyFailed, "short read while streaming loom DATA");
        }
        if (has_checksums()) {
            crc = loom_crc32c_update(crc, bounce.data(), n);
        }
        he = hipMemcpy(dst_base + off, bounce.data(), n, hipMemcpyHostToDevice);
        if (he != hipSuccess) {
            (void)hipFree(slab);
            return Status::error(StatusCode::BackendError,
                                 std::string("H2D copy failed while loading loom DATA: ") + hipGetErrorString(he));
        }
        off += n;
        rem -= n;
    }
    if (has_checksums() && crc != static_cast<uint32_t>(sec_data->crc32c)) {
        (void)hipFree(slab);
        return Status::error(StatusCode::VerifyFailed, "loom DATA CRC32C mismatch on load");
    }

    std::unordered_map<std::string, WeightTensor> map;
    map.reserve(tensor_entries_.size());
    for (const LoomTensorEntry& te : tensor_entries_) {
        WeightTensor wt;
        std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
        const DType dt = te.dtype != DType::Invalid ? te.dtype : DType::INT8;
        wt.desc = TensorDesc::make_dense_vec(dt, dims_v, header_.tensor_align);
        wt.device_ptr = dst_base + static_cast<size_t>(te.data_offset);
        wt.byte_size = static_cast<size_t>(te.byte_size);
        map.emplace(te.name, wt);
    }

    slab_alloc_ptr_ = slab;
    slab_aligned_ptr_ = dst_base;
    slab_bytes_ = data_bytes;
    tensors_ = std::move(map);
    return Status::ok();
#endif
}

Status LoomContainer::to_model_config(ModelConfig& out) const {
    if (is_companion_only()) {
        return Status::error(StatusCode::InvalidArg, "companion-only .loom/.vloom has no text ModelConfig");
    }
    ModelConfig cfg;
    cfg.model_type = meta_string("model.arch", "llama");
    cfg.hidden_size = static_cast<uint32_t>(meta_u64("model.hidden_size", 0));
    cfg.intermediate_size = static_cast<uint32_t>(meta_u64("model.intermediate_size", 0));
    cfg.num_hidden_layers = static_cast<uint32_t>(meta_u64("model.num_layers", 0));
    cfg.num_attention_heads = static_cast<uint32_t>(meta_u64("model.num_attention_heads", 0));
    cfg.num_key_value_heads = static_cast<uint32_t>(meta_u64("model.num_kv_heads", cfg.num_attention_heads));
    cfg.head_dim = static_cast<uint32_t>(meta_u64("model.head_dim", 0));
    cfg.vocab_size = static_cast<uint32_t>(meta_u64("model.vocab_size", 0));
    cfg.max_position_embeddings = static_cast<uint32_t>(meta_u64("model.context_length", 4096));
    cfg.rms_norm_eps = meta_f64("model.rms_norm_eps", 1e-6);
    cfg.rope_theta = meta_f64("model.rope_theta", 10000.0);
    cfg.tie_word_embeddings = meta_bool("model.tie_word_embeddings", false);

    if (cfg.hidden_size == 0 || cfg.intermediate_size == 0 || cfg.num_hidden_layers == 0 ||
        cfg.num_attention_heads == 0 || cfg.vocab_size == 0) {
        return Status::error(StatusCode::VerifyFailed, "loom META missing required model dimensions");
    }
    if (cfg.head_dim == 0) {
        if ((cfg.hidden_size % cfg.num_attention_heads) != 0) {
            return Status::error(StatusCode::VerifyFailed, "loom META cannot infer head_dim");
        }
        cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }

    const std::string dt_s = meta_string("model.dtype", "bf16");
    if (!dtype_from_name(dt_s, cfg.dtype)) {
        cfg.dtype = DType::BF16;
    }
    if (tokenizer_.present) {
        cfg.bos_token_id = static_cast<int32_t>(tokenizer_.bos_id);
        cfg.eos_token_ids.push_back(static_cast<int32_t>(tokenizer_.eos_id));
        for (uint32_t id : tokenizer_.extra_eos_ids) {
            cfg.eos_token_ids.push_back(static_cast<int32_t>(id));
        }
    } else {
        cfg.bos_token_id = static_cast<int32_t>(meta_u64("model.bos_token_id", 0));
        if (const LoomMetaValue* eos = find_meta("model.eos_token_ids");
            eos && eos->type == LoomMetaType::Array && eos->array_elem_type == LoomMetaType::U64) {
            for (const LoomMetaValue& ev : eos->array) {
                cfg.eos_token_ids.push_back(static_cast<int32_t>(std::get<uint64_t>(ev.scalar)));
            }
        }
    }
    out = std::move(cfg);
    return Status::ok();
}

Status LoomContainer::validate_companion(const LoomContainer& base) const {
    if (!is_companion_only()) {
        return Status::error(StatusCode::VerifyFailed, "file is not marked companion_only");
    }
    const std::string cuuid = companion_uuid();
    if (cuuid.empty()) {
        return Status::error(StatusCode::VerifyFailed, "companion missing split.companion_uuid");
    }
    const std::string buuid = base.model_uuid_string();
    if (cuuid != buuid) {
        return Status::error(StatusCode::VerifyFailed,
                             "companion UUID mismatch: expected " + buuid + ", got " + cuuid);
    }
    return Status::ok();
}

} // namespace loom
