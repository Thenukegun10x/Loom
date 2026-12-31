#include "loom/loom_container.hpp"
#include "loom_json.hpp"

#ifndef LOOM_HAS_HIP
#define LOOM_HAS_HIP 0
#endif

#if LOOM_HAS_HIP
#include <hip/hip_runtime.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <intrin.h>
#include <nmmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace loom {

namespace {

using io_internal::JsonParser;
using io_internal::JsonValue;
using io_internal::safe_add_u64;
using io_internal::safe_mul_u64;

constexpr size_t kLoadChunkBytes = 4u * 1024u * 1024u;

const std::array<std::array<uint32_t, 256>, 8>& crc32c_slice8_tables() {
    static const std::array<std::array<uint32_t, 256>, 8> kTables = [] {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (size_t k = 1; k < 8u; ++k) {
            for (uint32_t i = 0; i < 256u; ++i) {
                const uint32_t prev = t[k - 1][i];
                t[k][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
            }
        }
        return t;
    }();
    return kTables;
}

uint32_t crc32c_slice8(uint32_t crc, const void* data, size_t len) {
    const auto& t = crc32c_slice8_tables();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    while (len >= 8u) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= c;
        c = t[7][lo & 0xFFu] ^
            t[6][(lo >> 8) & 0xFFu] ^
            t[5][(lo >> 16) & 0xFFu] ^
            t[4][(lo >> 24) & 0xFFu] ^
            t[3][hi & 0xFFu] ^
            t[2][(hi >> 8) & 0xFFu] ^
            t[1][(hi >> 16) & 0xFFu] ^
            t[0][(hi >> 24) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    for (size_t i = 0; i < len; ++i) {
        c = t[0][(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

#if defined(_M_X64) || defined(__x86_64__)
bool cpu_has_sse42() {
    static const bool has = [] {
        int info[4] = {};
        __cpuid(info, 1);
        return (info[2] & (1 << 20)) != 0;
    }();
    return has;
}

#if defined(__clang__)
__attribute__((target("sse4.2")))
#endif
uint32_t crc32c_hw_sse42(uint32_t crc, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t c = static_cast<uint64_t>(~crc);
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
        c = _mm_crc32_u8(static_cast<unsigned int>(c), *p++);
        --len;
    }
    while (len >= 32u) {
        uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        std::memcpy(&w0, p, 8);
        std::memcpy(&w1, p + 8, 8);
        std::memcpy(&w2, p + 16, 8);
        std::memcpy(&w3, p + 24, 8);
        c = _mm_crc32_u64(c, w0);
        c = _mm_crc32_u64(c, w1);
        c = _mm_crc32_u64(c, w2);
        c = _mm_crc32_u64(c, w3);
        p += 32u;
        len -= 32u;
    }
    while (len >= 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        c = _mm_crc32_u64(c, w);
        p += 8u;
        len -= 8u;
    }
    while (len > 0) {
        c = _mm_crc32_u8(static_cast<unsigned int>(c), *p++);
        --len;
    }
    return ~static_cast<uint32_t>(c);
}
#endif

// Sequential OS file reader bypassing CRT buffering on Windows (FILE_FLAG_SEQUENTIAL_SCAN).
class SeqFileReader {
public:
    SeqFileReader() = default;
    ~SeqFileReader() { close(); }

    SeqFileReader(const SeqFileReader&) = delete;
    SeqFileReader& operator=(const SeqFileReader&) = delete;

    bool open(const std::string& path, uint64_t start_offset) {
        close();
#if defined(_WIN32)
        const std::wstring wpath = std::filesystem::path(path).wstring();
        handle_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(start_offset);
        if (!SetFilePointerEx(handle_, li, nullptr, FILE_BEGIN)) {
            close();
            return false;
        }
        return true;
#else
        in_.open(path, std::ios::binary);
        if (!in_) return false;
        in_.seekg(static_cast<std::streamoff>(start_offset), std::ios::beg);
        return static_cast<bool>(in_);
#endif
    }

    bool seek(uint64_t offset) {
#if defined(_WIN32)
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(offset);
        return SetFilePointerEx(handle_, li, nullptr, FILE_BEGIN) != 0;
#else
        in_.clear();
        in_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        return static_cast<bool>(in_);
#endif
    }

    bool read_exact(void* dst, size_t n) {
        auto* p = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
#if defined(_WIN32)
            const DWORD want = static_cast<DWORD>(std::min<size_t>(rem, 1u << 28));
            DWORD got = 0;
            if (!ReadFile(handle_, p, want, &got, nullptr) || got == 0) return false;
            p += got;
            rem -= got;
#else
            if (!in_.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(rem))) return false;
            rem = 0;
#endif
        }
        return true;
    }

    void close() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (in_.is_open()) in_.close();
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    std::ifstream in_;
#endif
};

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
        case 100: out = DType::FP8_E4M3; return true;
        default: out = DType::Invalid; return false;
    }
}

Status parse_qmet_entries(const JsonValue& root, std::vector<LoomQuantEntry>& out) {
    out.clear();
    if (!root.is_object()) {
        return Status::error(StatusCode::VerifyFailed, "loom QMET root must be JSON object");
    }
    const JsonValue* arr = root.get("entries");
    if (!arr || !arr->is_array()) {
        return Status::ok();
    }
    const auto& items = std::get<io_internal::JsonArray>(arr->v);
    out.reserve(items.size());
    for (const JsonValue& iv : items) {
        if (!iv.is_object()) {
            return Status::error(StatusCode::VerifyFailed, "loom QMET entry must be object");
        }
        LoomQuantEntry qe;
        if (const auto* v = iv.get("codec"); v && v->is_string()) qe.codec = std::get<std::string>(v->v);
        if (const auto* v = iv.get("group_size"); v && v->is_number()) {
            const double d = std::get<double>(v->v);
            if (d <= 0.0 || d > 1e9) {
                return Status::error(StatusCode::VerifyFailed, "loom QMET invalid group_size");
            }
            qe.group_size = static_cast<uint32_t>(d);
        }
        if (const auto* v = iv.get("qmin"); v && v->is_number()) qe.qmin = static_cast<int32_t>(std::get<double>(v->v));
        if (const auto* v = iv.get("qmax"); v && v->is_number()) qe.qmax = static_cast<int32_t>(std::get<double>(v->v));
        if (const auto* v = iv.get("offset"); v && v->is_number()) qe.offset = static_cast<int32_t>(std::get<double>(v->v));
        if (const auto* v = iv.get("pack"); v && v->is_string()) qe.pack = std::get<std::string>(v->v);
        if (const auto* v = iv.get("scale_tensor"); v && v->is_string()) qe.scale_tensor = std::get<std::string>(v->v);
        if (const auto* v = iv.get("codebook_tensor"); v && v->is_string()) qe.codebook_tensor = std::get<std::string>(v->v);
        if (const auto* v = iv.get("channel_smooth"); v && v->is_string()) qe.smooth_tensor = std::get<std::string>(v->v);
        if (const auto* rot = iv.get("rotation"); rot && rot->is_object()) {
            if (const auto* v = rot->get("kind"); v && v->is_string()) qe.rot_kind = std::get<std::string>(v->v);
            if (const auto* v = rot->get("block"); v && v->is_number()) qe.rot_block = static_cast<uint32_t>(std::get<double>(v->v));
            if (const auto* v = rot->get("seed"); v && v->is_number()) qe.rot_seed = static_cast<uint64_t>(std::get<double>(v->v));
            if (const auto* v = rot->get("folded_offline"); v && v->is_bool()) qe.rot_folded_offline = std::get<bool>(v->v);
        }
        out.push_back(std::move(qe));
    }
    return Status::ok();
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

Status verify_file_range_crc32c(const std::string& path, uint64_t offset, uint64_t byte_size,
                                uint64_t expected_crc, const char* label) {
    if (expected_crc > UINT32_MAX) {
        return Status::error(StatusCode::VerifyFailed, std::string(label) + " CRC32C out of range");
    }
    SeqFileReader reader;
    if (!reader.open(path, offset)) {
        return Status::error(StatusCode::VerifyFailed, std::string(label) + " open/seek failed");
    }
    std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(byte_size, kLoadChunkBytes)));
    uint32_t crc = 0;
    uint64_t rem = byte_size;
    while (rem > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        if (!reader.read_exact(buf.data(), n)) {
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
#if defined(_M_X64) || defined(__x86_64__)
    if (cpu_has_sse42()) {
        return crc32c_hw_sse42(crc, data, len);
    }
#endif
    return crc32c_slice8(crc, data, len);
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
        quant_entries_ = std::move(other.quant_entries_);
        tensor_quant_idx_ = std::move(other.tensor_quant_idx_);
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
            } else if (te.raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G) &&
                       te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK)) {
                te.dtype = DType::INT4_SYM_G;
                std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
                TensorDesc desc = TensorDesc::make_packed_i4(dims_v, hdr.tensor_align);
                size_t expected_bytes = 0;
                if (Status st = desc.byte_size(expected_bytes); !st) return st;
                if (expected_bytes != te.byte_size) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "loom TNDX byte_size mismatch for INT4_SYM_G tensor: " + te.name);
                }
            } else if (te.raw_dtype == static_cast<uint32_t>(DType::NVFP4) &&
                       te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedNVFP4K)) {
                te.dtype = DType::NVFP4;
                std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
                TensorDesc desc = TensorDesc::make_packed_nvfp4(dims_v, hdr.tensor_align);
                size_t expected_bytes = 0;
                if (Status st = desc.byte_size(expected_bytes); !st) return st;
                if (expected_bytes != te.byte_size) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "loom TNDX byte_size mismatch for NVFP4 tensor: " + te.name);
                }
            } else if (te.raw_dtype == static_cast<uint32_t>(DType::NVFP4)) {
                return Status::error(StatusCode::VerifyFailed,
                                     "loom TNDX NVFP4 tensor requires PackedNVFP4K layout: " + te.name);
            } else if (te.raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ) &&
                       te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedLloyd3NZK)) {
                te.dtype = DType::LLOYD3NZ;
                std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
                TensorDesc desc = TensorDesc::make_packed_lloyd3nz(dims_v, hdr.tensor_align);
                size_t expected_bytes = 0;
                if (Status st = desc.byte_size(expected_bytes); !st) return st;
                if (expected_bytes != te.byte_size) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "loom TNDX byte_size mismatch for LLOYD3NZ tensor: " + te.name);
                }
            } else if (te.raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ)) {
                return Status::error(StatusCode::VerifyFailed,
                                     "loom TNDX LLOYD3NZ tensor requires PackedLloyd3NZK layout: " + te.name);
            } else if (te.raw_dtype == static_cast<uint32_t>(DType::FP8_E4M3) &&
                       te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedFP8RowDelta)) {
                te.dtype = DType::FP8_E4M3;
                std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
                TensorDesc desc = TensorDesc::make_packed_fp8_scale(dims_v, hdr.tensor_align);
                if (!desc.is_valid()) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "loom TNDX invalid PackedFP8RowDelta shape: " + te.name);
                }
                if (te.byte_size < 64u) {
                    return Status::error(StatusCode::VerifyFailed,
                                         "loom TNDX PackedFP8RowDelta tensor too small: " + te.name);
                }
            }
            if (te.quant_meta_idx != 0xFFFFFFFFu) {
                tmp.tensor_quant_idx_[te.name] = te.quant_meta_idx;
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
        if (Status st = parse_qmet_entries(parsed, tmp.quant_entries_); !st) {
            return st;
        }
        for (const auto& te : tmp.tensor_entries_) {
            if (te.quant_meta_idx != 0xFFFFFFFFu && te.quant_meta_idx >= tmp.quant_entries_.size()) {
                return Status::error(StatusCode::VerifyFailed,
                                     "loom TNDX quant_meta_idx out of bounds for: " + te.name);
            }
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

Status LoomContainer::open_and_load_file_if(const std::string& path, LoomContainer& out,
                                            const std::function<bool(std::string_view)>& skip_pred,
                                            const LoomContainerLimits& limits) {
    LoomContainer tmp;
    if (Status st = open_file(path, tmp, limits); !st) return st;
    if (Status st = tmp.load_weights_if(skip_pred); !st) return st;
    out = std::move(tmp);
    return Status::ok();
}

Status LoomContainer::load_weights_if(const std::function<bool(std::string_view)>& skip_pred) {
    if (!skip_pred) return load_weights();
#if !LOOM_HAS_HIP
    return Status::error(StatusCode::Unsupported, "HIP disabled; cannot load .loom weights to VRAM");
#else
    const LoomSectionEntry* sec_data = find_section(kLoomTagData);
    if (!sec_data || tensor_entries_.empty()) {
        return Status::error(StatusCode::VerifyFailed, "loom container has no DATA/TNDX tensors to load");
    }
    if (slab_alloc_ptr_) return Status::ok();
    if (has_checksums()) {
        std::fprintf(stderr, "[loom] note: filtered load_weights_if skips DATA CRC32C verification\n");
    }

    const size_t align = static_cast<size_t>(header_.tensor_align > 0 ? header_.tensor_align : kLoomDefaultAlign);
    std::vector<const LoomTensorEntry*> keep;
    keep.reserve(tensor_entries_.size());
    std::vector<size_t> dst_offsets;
    dst_offsets.reserve(tensor_entries_.size());
    size_t packed_bytes = 0;
    for (const LoomTensorEntry& te : tensor_entries_) {
        if (skip_pred(te.name)) continue;
        packed_bytes = align_up(packed_bytes, align);
        keep.push_back(&te);
        dst_offsets.push_back(packed_bytes);
        packed_bytes += static_cast<size_t>(te.byte_size);
    }
    if (keep.empty()) {
        return Status::error(StatusCode::VerifyFailed, "filtered .loom load skipped every tensor");
    }

    const size_t alloc_bytes = align_up(packed_bytes + (align > 256u ? align : 0u), 256u);
    void* slab = nullptr;
    hipError_t he = hipMalloc(&slab, alloc_bytes);
    if (he != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory,
                             std::string("loom filtered weight slab hipMalloc failed: ") + hipGetErrorString(he));
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(slab);
    const uintptr_t aligned_addr = (base_addr + align - 1u) & ~static_cast<uintptr_t>(align - 1u);
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(aligned_addr);

    // Sorted source->destination slices for kept tensors. Use the same
    // triple-buffered pinned staging pipeline as load_weights(), but read only
    // coalesced kept ranges and skip large excluded gaps (embeddings/experts).
    struct FilterSlice {
        uint64_t src_start = 0;
        uint64_t src_end = 0;
        size_t dst_start = 0;
    };
    std::vector<FilterSlice> slices;
    slices.reserve(keep.size());
    for (size_t i = 0; i < keep.size(); ++i) {
        const LoomTensorEntry& te = *keep[i];
        slices.push_back(FilterSlice{te.data_offset,
                                     te.data_offset + static_cast<uint64_t>(te.byte_size),
                                     dst_offsets[i]});
    }
    std::sort(slices.begin(), slices.end(),
              [](const FilterSlice& a, const FilterSlice& b) { return a.src_start < b.src_start; });

    const size_t chunk_cap = kLoadChunkBytes;
    const int n_bufs = (packed_bytes > 2u * chunk_cap) ? 3 : ((packed_bytes > chunk_cap) ? 2 : 1);
    void* pinned[3] = {nullptr, nullptr, nullptr};
    hipEvent_t ev[3] = {nullptr, nullptr, nullptr};
    hipStream_t copy_stream = nullptr;
    bool use_pinned = (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) == hipSuccess);
    if (use_pinned) {
        for (int i = 0; i < n_bufs; ++i) {
            if (hipHostMalloc(&pinned[i], chunk_cap, hipHostMallocDefault) != hipSuccess ||
                hipEventCreateWithFlags(&ev[i], hipEventDisableTiming) != hipSuccess) {
                use_pinned = false;
                break;
            }
        }
    }
    auto cleanup_staging = [&]() {
        for (int i = 0; i < 3; ++i) {
            if (ev[i]) { (void)hipEventDestroy(ev[i]); ev[i] = nullptr; }
            if (pinned[i]) { (void)hipHostFree(pinned[i]); pinned[i] = nullptr; }
        }
        if (copy_stream) { (void)hipStreamDestroy(copy_stream); copy_stream = nullptr; }
    };

    Status err = Status::ok();
    if (use_pinned && n_bufs >= 2) {
        struct SrcSegment {
            uint64_t start = 0;
            uint64_t end = 0;
        };
        std::vector<SrcSegment> segs;
        const uint64_t max_gap = static_cast<uint64_t>(align) + 4096u;
        for (const FilterSlice& sl : slices) {
            if (segs.empty() || sl.src_start > segs.back().end + max_gap) {
                segs.push_back(SrcSegment{sl.src_start, sl.src_end});
            } else if (sl.src_end > segs.back().end) {
                segs.back().end = sl.src_end;
            }
        }
        SeqFileReader reader;
        const bool reader_ok = !segs.empty() && reader.open(path_, sec_data->offset + segs[0].start);

        enum SlotState { kFree = 0, kReady = 1 };
        SlotState slot_state[3] = {kFree, kFree, kFree};
        size_t slot_bytes[3] = {0, 0, 0};
        uint64_t slot_off[3] = {0, 0, 0};
        bool ev_live[3] = {false, false, false};
        bool prod_eof = false;
        bool prod_err = !reader_ok;
        bool abort_flag = false;
        std::mutex mu;
        std::condition_variable cv_prod;
        std::condition_variable cv_cons;

        std::thread prod_thread([&]() {
            if (!reader_ok) {
                std::lock_guard<std::mutex> lk(mu);
                prod_err = true;
                cv_cons.notify_one();
                return;
            }
            int ps = 0;
            for (size_t si = 0; si < segs.size(); ++si) {
                const uint64_t seg_start = segs[si].start;
                const uint64_t seg_end = segs[si].end;
                if (si > 0 && !reader.seek(sec_data->offset + seg_start)) {
                    std::lock_guard<std::mutex> lk(mu);
                    prod_err = true;
                    cv_cons.notify_one();
                    return;
                }
                uint64_t pos = seg_start;
                while (pos < seg_end) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_prod.wait(lk, [&]() { return slot_state[ps] == kFree || abort_flag; });
                        if (abort_flag) return;
                    }
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(seg_end - pos, chunk_cap));
                    if (!reader.read_exact(pinned[ps], n)) {
                        std::lock_guard<std::mutex> lk(mu);
                        prod_err = true;
                        cv_cons.notify_one();
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_off[ps] = pos;
                        slot_bytes[ps] = n;
                        slot_state[ps] = kReady;
                        cv_cons.notify_one();
                    }
                    pos += n;
                    ps = (ps + 1) % n_bufs;
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            prod_eof = true;
            cv_cons.notify_one();
        });

        int cs = 0;
        size_t slice_cursor = 0;
        while (true) {
            size_t n = 0;
            uint64_t chunk_off = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_cons.wait(lk, [&]() { return slot_state[cs] == kReady || prod_err || prod_eof; });
                if (prod_err) {
                    err = Status::error(StatusCode::VerifyFailed,
                                        "short read while streaming filtered loom DATA");
                    abort_flag = true;
                    cv_prod.notify_all();
                    break;
                }
                if (slot_state[cs] != kReady) break;
                n = slot_bytes[cs];
                chunk_off = slot_off[cs];
            }
            const uint64_t chunk_end = chunk_off + static_cast<uint64_t>(n);
            while (slice_cursor < slices.size() && slices[slice_cursor].src_end <= chunk_off) {
                ++slice_cursor;
            }
            bool copy_ok = true;
            for (size_t li = slice_cursor;
                 li < slices.size() && slices[li].src_start < chunk_end; ++li) {
                const FilterSlice& sl = slices[li];
                const uint64_t cp0 = std::max(chunk_off, sl.src_start);
                const uint64_t cp1 = std::min(chunk_end, sl.src_end);
                if (cp1 <= cp0) continue;
                const size_t len = static_cast<size_t>(cp1 - cp0);
                const uint8_t* src = static_cast<const uint8_t*>(pinned[cs]) +
                                     static_cast<size_t>(cp0 - chunk_off);
                uint8_t* dst = dst_base + sl.dst_start + static_cast<size_t>(cp0 - sl.src_start);
                he = hipMemcpyAsync(dst, src, len, hipMemcpyHostToDevice, copy_stream);
                if (he != hipSuccess) {
                    err = Status::error(StatusCode::BackendError,
                                        std::string("async H2D copy failed while loading filtered loom DATA: ") +
                                            hipGetErrorString(he));
                    copy_ok = false;
                    break;
                }
            }
            if (!copy_ok) {
                std::lock_guard<std::mutex> lk(mu);
                abort_flag = true;
                cv_prod.notify_all();
                break;
            }
            he = hipEventRecord(ev[cs], copy_stream);
            if (he != hipSuccess) {
                err = Status::error(StatusCode::BackendError,
                                    std::string("hipEventRecord failed while loading filtered loom DATA: ") +
                                        hipGetErrorString(he));
                std::lock_guard<std::mutex> lk(mu);
                abort_flag = true;
                cv_prod.notify_all();
                break;
            }
            ev_live[cs] = true;

            const int rel = (n_bufs >= 3) ? ((cs + n_bufs - 1) % n_bufs) : cs;
            if (ev_live[rel]) {
                he = hipEventSynchronize(ev[rel]);
                if (he != hipSuccess) {
                    err = Status::error(StatusCode::BackendError,
                                        std::string("pinned DMA wait failed while loading filtered loom DATA: ") +
                                            hipGetErrorString(he));
                    std::lock_guard<std::mutex> lk(mu);
                    abort_flag = true;
                    cv_prod.notify_all();
                    break;
                }
                ev_live[rel] = false;
                std::lock_guard<std::mutex> lk(mu);
                slot_state[rel] = kFree;
                cv_prod.notify_one();
            }
            cs = (cs + 1) % n_bufs;
        }
        prod_thread.join();
        const hipError_t sync_e = hipStreamSynchronize(copy_stream);
        if (err && sync_e != hipSuccess) {
            err = Status::error(StatusCode::BackendError,
                                std::string("DMA stream sync failed while loading filtered loom DATA: ") +
                                    hipGetErrorString(sync_e));
        }
        cleanup_staging();
    } else {
        cleanup_staging();
        std::ifstream in(path_, std::ios::binary);
        if (!in) {
            (void)hipFree(slab);
            return Status::error(StatusCode::NotFound, "failed opening loom file for filtered load: " + path_);
        }
        std::vector<uint8_t> bounce(chunk_cap);
        for (size_t i = 0; i < keep.size() && err; ++i) {
            const LoomTensorEntry& te = *keep[i];
            in.seekg(static_cast<std::streamoff>(sec_data->offset + te.data_offset), std::ios::beg);
            if (!in) {
                err = Status::error(StatusCode::VerifyFailed, "seek failed for tensor: " + te.name);
                break;
            }
            size_t rem = static_cast<size_t>(te.byte_size);
            size_t off = 0;
            while (rem > 0) {
                const size_t n = std::min(rem, chunk_cap);
                if (!in.read(reinterpret_cast<char*>(bounce.data()), static_cast<std::streamsize>(n))) {
                    err = Status::error(StatusCode::VerifyFailed, "short read for tensor: " + te.name);
                    break;
                }
                he = hipMemcpy(dst_base + dst_offsets[i] + off, bounce.data(), n, hipMemcpyHostToDevice);
                if (he != hipSuccess) {
                    err = Status::error(StatusCode::BackendError,
                                        std::string("filtered H2D copy failed: ") + hipGetErrorString(he));
                    break;
                }
                off += n;
                rem -= n;
            }
        }
    }
    if (!err) {
        (void)hipFree(slab);
        return err;
    }

    std::unordered_map<std::string, WeightTensor> map;
    map.reserve(keep.size());
    for (size_t i = 0; i < keep.size(); ++i) {
        const LoomTensorEntry& te = *keep[i];
        WeightTensor wt;
        std::vector<int64_t> dims_v(te.dims.begin(), te.dims.begin() + te.rank);
        if (te.raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G) &&
            te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK)) {
            wt.desc = TensorDesc::make_packed_i4(dims_v, header_.tensor_align);
        } else if (te.raw_dtype == static_cast<uint32_t>(DType::NVFP4) &&
                   te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedNVFP4K)) {
            wt.desc = TensorDesc::make_packed_nvfp4(dims_v, header_.tensor_align);
        } else if (te.raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ) &&
                   te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedLloyd3NZK)) {
            wt.desc = TensorDesc::make_packed_lloyd3nz(dims_v, header_.tensor_align);
        } else if (te.raw_dtype == static_cast<uint32_t>(DType::FP8_E4M3) &&
                   te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedFP8RowDelta)) {
            wt.desc = TensorDesc::make_packed_fp8_scale(dims_v, header_.tensor_align);
        } else {
            const DType dt = te.dtype != DType::Invalid ? te.dtype : DType::INT8;
            wt.desc = TensorDesc::make_dense_vec(dt, dims_v, header_.tensor_align);
        }
        wt.device_ptr = dst_base + dst_offsets[i];
        wt.byte_size = static_cast<size_t>(te.byte_size);
        map.emplace(te.name, wt);
    }

    slab_alloc_ptr_ = slab;
    slab_aligned_ptr_ = dst_base;
    slab_bytes_ = packed_bytes;
    tensors_ = std::move(map);
    return Status::ok();
#endif
}

Status LoomContainer::read_tensor_bytes(std::string_view name, void* dst, size_t dst_bytes) const {
    const LoomSectionEntry* sec_data = find_section(kLoomTagData);
    if (!sec_data) return Status::error(StatusCode::VerifyFailed, "loom container missing DATA section");
    const LoomTensorEntry* found = nullptr;
    for (const auto& te : tensor_entries_) {
        if (te.name == name) { found = &te; break; }
    }
    if (!found) return Status::error(StatusCode::NotFound, "tensor not found in loom container: " + std::string(name));
    if (!dst || dst_bytes < static_cast<size_t>(found->byte_size)) {
        return Status::error(StatusCode::InvalidArg, "host buffer too small for tensor: " + std::string(name));
    }
    SeqFileReader reader;
    if (!reader.open(path_, sec_data->offset + found->data_offset)) {
        return Status::error(StatusCode::NotFound, "failed opening loom file: " + path_);
    }
    if (!reader.read_exact(dst, static_cast<size_t>(found->byte_size))) {
        return Status::error(StatusCode::VerifyFailed, "short read for tensor: " + std::string(name));
    }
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
        if (Status st = verify_file_range_crc32c(path_, s.offset, s.byte_size, s.crc32c, lbl.c_str()); !st) {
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

    SeqFileReader reader;
    if (!reader.open(path_, sec_data->offset)) {
        return Status::error(StatusCode::NotFound, "failed opening loom file for VRAM load: " + path_);
    }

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

    // Triple-buffered 4 MB L3-friendly pinned staging: overlaps OS ReadFile, SSE4.2 CRC32C,
    // and async PCIe H2D DMA while keeping all HIP calls strictly on the caller thread.
    const size_t chunk_cap = std::min(kLoadChunkBytes, data_bytes > 0 ? data_bytes : size_t{1});
    const int n_bufs = (data_bytes > 2u * chunk_cap) ? 3 : ((data_bytes > chunk_cap) ? 2 : 1);
    void* pinned[3] = {nullptr, nullptr, nullptr};
    hipEvent_t ev[3] = {nullptr, nullptr, nullptr};
    hipStream_t copy_stream = nullptr;
    bool use_pinned = (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) == hipSuccess);
    if (use_pinned) {
        for (int i = 0; i < n_bufs; ++i) {
            if (hipHostMalloc(&pinned[i], chunk_cap, hipHostMallocDefault) != hipSuccess ||
                hipEventCreateWithFlags(&ev[i], hipEventDisableTiming) != hipSuccess) {
                use_pinned = false;
                break;
            }
        }
    }

    auto cleanup_staging = [&]() {
        for (int i = 0; i < 3; ++i) {
            if (ev[i]) { (void)hipEventDestroy(ev[i]); ev[i] = nullptr; }
            if (pinned[i]) { (void)hipHostFree(pinned[i]); pinned[i] = nullptr; }
        }
        if (copy_stream) { (void)hipStreamDestroy(copy_stream); copy_stream = nullptr; }
    };

    size_t off = 0;
    size_t rem = data_bytes;
    uint32_t crc = 0;
    Status err = Status::ok();

    if (use_pinned && n_bufs >= 2) {
        enum SlotState { kFree = 0, kReady = 1 };
        SlotState slot_state[3] = {kFree, kFree, kFree};
        size_t slot_bytes[3] = {0, 0, 0};
        bool ev_live[3] = {false, false, false};
        bool prod_eof = false;
        bool prod_err = false;
        bool abort_flag = false;
        std::mutex mu;
        std::condition_variable cv_prod;
        std::condition_variable cv_cons;

        std::thread prod_thread([&]() {
            size_t left = data_bytes;
            int ps = 0;
            while (left > 0) {
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_prod.wait(lk, [&]() { return slot_state[ps] == kFree || abort_flag; });
                    if (abort_flag) return;
                }
                const size_t n = std::min(left, chunk_cap);
                if (!reader.read_exact(pinned[ps], n)) {
                    std::lock_guard<std::mutex> lk(mu);
                    prod_err = true;
                    cv_cons.notify_one();
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    slot_bytes[ps] = n;
                    slot_state[ps] = kReady;
                    cv_cons.notify_one();
                }
                left -= n;
                ps = (ps + 1) % n_bufs;
            }
            std::lock_guard<std::mutex> lk(mu);
            prod_eof = true;
            cv_cons.notify_one();
        });

        int cs = 0;
        while (true) {
            size_t n = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_cons.wait(lk, [&]() { return slot_state[cs] == kReady || prod_err || prod_eof; });
                if (prod_err) {
                    err = Status::error(StatusCode::VerifyFailed, "short read while streaming loom DATA");
                    abort_flag = true;
                    cv_prod.notify_all();
                    break;
                }
                if (slot_state[cs] != kReady) break;
                n = slot_bytes[cs];
            }

            he = hipMemcpyAsync(dst_base + off, pinned[cs], n, hipMemcpyHostToDevice, copy_stream);
            if (he != hipSuccess) {
                err = Status::error(StatusCode::BackendError,
                                    std::string("async H2D copy failed while loading loom DATA: ") + hipGetErrorString(he));
                std::lock_guard<std::mutex> lk(mu);
                abort_flag = true;
                cv_prod.notify_all();
                break;
            }
            he = hipEventRecord(ev[cs], copy_stream);
            if (he != hipSuccess) {
                err = Status::error(StatusCode::BackendError,
                                    std::string("hipEventRecord failed while loading loom DATA: ") + hipGetErrorString(he));
                std::lock_guard<std::mutex> lk(mu);
                abort_flag = true;
                cv_prod.notify_all();
                break;
            }
            ev_live[cs] = true;

            // Compute CRC32C on the read-only pinned buffer while PCIe DMA runs concurrently.
            if (has_checksums()) {
                crc = loom_crc32c_update(crc, pinned[cs], n);
            }
            off += n;
            rem -= n;

            // For 3 slots, release (cs - 1) after DMA+CRC on cs; for 2 slots, release cs itself.
            const int rel = (n_bufs >= 3) ? ((cs + n_bufs - 1) % n_bufs) : cs;
            if (ev_live[rel]) {
                he = hipEventSynchronize(ev[rel]);
                if (he != hipSuccess) {
                    err = Status::error(StatusCode::BackendError,
                                        std::string("pinned DMA wait failed: ") + hipGetErrorString(he));
                    std::lock_guard<std::mutex> lk(mu);
                    abort_flag = true;
                    cv_prod.notify_all();
                    break;
                }
                ev_live[rel] = false;
                std::lock_guard<std::mutex> lk(mu);
                slot_state[rel] = kFree;
                cv_prod.notify_one();
            }
            cs = (cs + 1) % n_bufs;
        }
        prod_thread.join();
        const hipError_t sync_e = hipStreamSynchronize(copy_stream);
        if (err && sync_e != hipSuccess) {
            err = Status::error(StatusCode::BackendError,
                                std::string("DMA stream sync failed while loading loom DATA: ") + hipGetErrorString(sync_e));
        }
        cleanup_staging();
    } else if (use_pinned) {
        if (!reader.read_exact(pinned[0], rem)) {
            err = Status::error(StatusCode::VerifyFailed, "short read while streaming loom DATA");
        } else {
            he = hipMemcpyAsync(dst_base, pinned[0], rem, hipMemcpyHostToDevice, copy_stream);
            if (he != hipSuccess) {
                err = Status::error(StatusCode::BackendError,
                                    std::string("async H2D copy failed while loading loom DATA: ") + hipGetErrorString(he));
            } else {
                if (has_checksums()) crc = loom_crc32c_update(crc, pinned[0], rem);
                he = hipStreamSynchronize(copy_stream);
                if (he != hipSuccess) {
                    err = Status::error(StatusCode::BackendError,
                                        std::string("DMA stream sync failed while loading loom DATA: ") + hipGetErrorString(he));
                }
            }
        }
        cleanup_staging();
    } else {
        cleanup_staging();
        std::vector<uint8_t> bounce(chunk_cap);
        while (rem > 0) {
            const size_t n = std::min(rem, bounce.size());
            if (!reader.read_exact(bounce.data(), n)) {
                err = Status::error(StatusCode::VerifyFailed, "short read while streaming loom DATA");
                break;
            }
            if (has_checksums()) crc = loom_crc32c_update(crc, bounce.data(), n);
            he = hipMemcpy(dst_base + off, bounce.data(), n, hipMemcpyHostToDevice);
            if (he != hipSuccess) {
                err = Status::error(StatusCode::BackendError,
                                    std::string("H2D copy failed while loading loom DATA: ") + hipGetErrorString(he));
                break;
            }
            off += n;
            rem -= n;
        }
    }

    if (!err) {
        (void)hipFree(slab);
        return err;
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
        if (te.raw_dtype == static_cast<uint32_t>(DType::INT4_SYM_G) &&
            te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedI4NibbleK)) {
            wt.desc = TensorDesc::make_packed_i4(dims_v, header_.tensor_align);
        } else if (te.raw_dtype == static_cast<uint32_t>(DType::NVFP4) &&
                   te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedNVFP4K)) {
            wt.desc = TensorDesc::make_packed_nvfp4(dims_v, header_.tensor_align);
        } else if (te.raw_dtype == static_cast<uint32_t>(DType::LLOYD3NZ) &&
                   te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedLloyd3NZK)) {
            wt.desc = TensorDesc::make_packed_lloyd3nz(dims_v, header_.tensor_align);
        } else if (te.raw_dtype == static_cast<uint32_t>(DType::FP8_E4M3) &&
                   te.layout_kind == static_cast<uint32_t>(LayoutKind::PackedFP8RowDelta)) {
            wt.desc = TensorDesc::make_packed_fp8_scale(dims_v, header_.tensor_align);
        } else {
            const DType dt = te.dtype != DType::Invalid ? te.dtype : DType::INT8;
            wt.desc = TensorDesc::make_dense_vec(dt, dims_v, header_.tensor_align);
        }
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
    cfg.use_gated_attention = meta_bool("model.use_gated_attention", false);
    cfg.num_experts = static_cast<uint32_t>(meta_u64("model.num_experts", 0));
    cfg.num_experts_per_tok = static_cast<uint32_t>(meta_u64("model.num_experts_per_tok", 0));
    cfg.moe_intermediate_size = static_cast<uint32_t>(meta_u64("model.moe_intermediate_size", 0));
    cfg.n_shared_experts = static_cast<uint32_t>(meta_u64("model.n_shared_experts", 0));
    cfg.first_k_dense_replace = static_cast<uint32_t>(meta_u64("model.first_k_dense_replace", 0));
    cfg.routed_scaling_factor = meta_f64("model.routed_scaling_factor", 1.0);
    cfg.norm_topk_prob = meta_bool("model.norm_topk_prob", true);
    cfg.use_expert_bias = meta_bool("model.use_expert_bias", false);
    cfg.router_score_fn = meta_string("model.router_score_fn", "");
    cfg.cca_time0 = static_cast<uint32_t>(meta_u64("model.cca_time0", 2));
    cfg.cca_time1 = static_cast<uint32_t>(meta_u64("model.cca_time1", 2));
    cfg.router_hidden_size = static_cast<uint32_t>(meta_u64("model.router_hidden_size", 256));
    cfg.partial_rotary_factor = meta_f64("model.partial_rotary_factor", 1.0);
    cfg.unpadded_vocab_size = static_cast<uint32_t>(meta_u64("model.unpadded_vocab_size", 0));
    cfg.d_rel = static_cast<uint32_t>(meta_u64("model.d_rel", 0));
    cfg.rel_extent = static_cast<uint32_t>(meta_u64("model.rel_extent", 1024));
    cfg.sliding_window_size = static_cast<uint32_t>(meta_u64("model.sliding_window_size", 0));
    if (const LoomMetaValue* lli = find_meta("model.local_layer_ids");
        lli && lli->type == LoomMetaType::Array && lli->array_elem_type == LoomMetaType::U64) {
        for (const LoomMetaValue& lv : lli->array) {
            cfg.local_layer_ids.push_back(static_cast<uint32_t>(std::get<uint64_t>(lv.scalar)));
        }
    }
    cfg.sconv_kernel_size = static_cast<uint32_t>(meta_u64("model.sconv_kernel_size", 4));
    cfg.n_layers_per_attn_res_block = static_cast<uint32_t>(meta_u64("model.n_layers_per_attn_res_block", 6));
    cfg.log_scaling_n_floor = static_cast<uint32_t>(meta_u64("model.log_scaling_n_floor", 8192));
    cfg.log_scaling_alpha = meta_f64("model.log_scaling_alpha", 0.1);
    cfg.qk_l2_clip_threshold = meta_f64("model.qk_l2_clip_threshold", 22.627416997969522);
    cfg.rel_l2_clip_threshold = meta_f64("model.rel_l2_clip_threshold", 8.0);
    cfg.mlp_gate_softcap = meta_f64("model.mlp_gate_softcap", 4.0);
    cfg.mlp_up_softcap = meta_f64("model.mlp_up_softcap", 25.0);
    cfg.final_logit_softcapping = meta_f64("model.final_logit_softcapping", 30.0);
    cfg.post_norm_eps = meta_f64("model.post_norm_eps", cfg.rms_norm_eps);
    cfg.qk_scale_factor = meta_f64("model.qk_scale_factor", 1.0);
    cfg.output_multiplier = meta_f64("model.output_multiplier", 1.0);
    cfg.centered_rmsnorm = meta_bool("model.centered_rmsnorm", cfg.is_muse_glimmer());
    cfg.loop_core_start = static_cast<uint32_t>(meta_u64("model.loop_core_start", 0));
    cfg.loop_core_end = static_cast<uint32_t>(meta_u64("model.loop_core_end", 0));
    cfg.loop_num_passes = static_cast<uint32_t>(meta_u64("model.loop_num_passes", 1));
    cfg.loop_gate_rank = static_cast<uint32_t>(meta_u64("model.loop_gate_rank", 64));
    cfg.nvfp4_layer_end = static_cast<uint32_t>(meta_u64("model.nvfp4_layer_end", 0));
    cfg.conv_cache_size = static_cast<uint32_t>(meta_u64("model.conv_L_cache", 0));
    cfg.conv_bias = meta_bool("model.conv_bias", false);
    cfg.use_sandwich_norm = meta_bool("model.use_sandwich_norm", false);
    cfg.rope_theta_sliding = meta_f64("model.rope_theta_sliding", 10000.0);
    // Dory2 looped hybrid GDP/attention/MLP extensions.
    cfg.n_input_layers = static_cast<uint32_t>(meta_u64("model.n_input_layers", 0));
    cfg.n_recurrent_layers = static_cast<uint32_t>(meta_u64("model.n_recurrent_layers", 0));
    cfg.n_output_layers = static_cast<uint32_t>(meta_u64("model.n_output_layers", 0));
    cfg.n_recurrent_loops = static_cast<uint32_t>(meta_u64("model.n_recurrent_loops", 1));
    cfg.loop_conditioning_hidden_size =
        static_cast<uint32_t>(meta_u64("model.loop_conditioning_hidden_size", 0));
    cfg.loop_conditioning_max_loops =
        static_cast<uint32_t>(meta_u64("model.loop_conditioning_max_loops", 4));
    cfg.loop_adapter_rank = static_cast<uint32_t>(meta_u64("model.loop_adapter_rank", 0));
    cfg.loop_input_mixing = meta_bool("model.loop_input_mixing", false);
    cfg.linear_num_value_heads = static_cast<uint32_t>(meta_u64("model.linear_num_value_heads", 0));
    cfg.linear_value_head_dim = static_cast<uint32_t>(meta_u64("model.linear_value_head_dim", 0));
    cfg.linear_num_key_heads = static_cast<uint32_t>(meta_u64("model.linear_num_key_heads", 0));
    cfg.linear_key_head_dim = static_cast<uint32_t>(meta_u64("model.linear_key_head_dim", 0));
    cfg.linear_conv_kernel_dim = static_cast<uint32_t>(meta_u64("model.linear_conv_kernel_dim", 0));
    cfg.linear_num_householder = static_cast<uint32_t>(meta_u64("model.linear_num_householder", 0));
    cfg.no_rope = meta_bool("model.no_rope", cfg.is_dory2());
    cfg.recurrent_kv_cache_mode = meta_string("model.recurrent_kv_cache_mode", "");
    cfg.layer_kinds.clear();
    if (const LoomMetaValue* lt = find_meta("model.layer_types");
        lt && lt->type == LoomMetaType::Array && lt->array_elem_type == LoomMetaType::String) {
        for (const LoomMetaValue& lv : lt->array) {
            const std::string& s = std::get<std::string>(lv.scalar);
            if (s == "full_attention") cfg.layer_kinds.push_back(1u);
            else if (s == "sliding_attention") cfg.layer_kinds.push_back(2u);
            else if (s == "linear_attention") cfg.layer_kinds.push_back(3u); // Dory2 GDP
            else cfg.layer_kinds.push_back(0u);
        }
    }
    if (cfg.is_muse_glimmer() && cfg.layer_kinds.size() == cfg.num_hidden_layers) {
        // Muse Glimmer stores per-layer RoPE theta; full-attention layers are NoPE.
        cfg.layer_rope_theta.assign(cfg.num_hidden_layers, 0.0);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            cfg.layer_rope_theta[l] = (cfg.layer_kinds[l] == 2u) ? cfg.rope_theta : 0.0;
        }
    }
    if (meta_u64("model.rotary_dim", 0) > 0) {
        cfg.rotary_dim = static_cast<uint32_t>(meta_u64("model.rotary_dim", 0));
    } else if (cfg.partial_rotary_factor > 0.0 && cfg.partial_rotary_factor < 1.0 && cfg.head_dim > 0) {
        cfg.rotary_dim = static_cast<uint32_t>(cfg.head_dim * cfg.partial_rotary_factor + 0.5);
    } else {
        cfg.rotary_dim = cfg.head_dim;
    }

    if (cfg.hidden_size == 0 || (cfg.intermediate_size == 0 && cfg.moe_intermediate_size == 0) ||
        cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0 || cfg.vocab_size == 0) {
        return Status::error(StatusCode::VerifyFailed, "loom META missing required model dimensions");
    }
    if (cfg.is_lfm_hybrid() && cfg.layer_kinds.size() != cfg.num_hidden_layers) {
        return Status::error(StatusCode::VerifyFailed,
                             "loom META lfm hybrid requires model.layer_types matching model.num_layers");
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

const LoomQuantEntry* LoomContainer::find_quant_for_tensor(std::string_view name) const {
    const auto it = tensor_quant_idx_.find(std::string(name));
    if (it == tensor_quant_idx_.end()) return nullptr;
    return find_quant_entry(it->second);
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
