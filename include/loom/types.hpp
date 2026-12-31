#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace loom {

constexpr uint32_t kAbiVersion = 1u;
constexpr uint32_t kMaxRank = 8u;
constexpr size_t kDefaultAlignment = 256u;
constexpr uint32_t kInvalidId = UINT32_MAX;

enum class StatusCode : uint32_t {
    Ok = 0,
    InvalidArg = 1,
    NotFound = 2,
    Unsupported = 3,
    VerifyFailed = 4,
    GraphError = 5,
    OutOfMemory = 6,
    BackendError = 7,
    Internal = 8,
};

struct Status {
    StatusCode code = StatusCode::Ok;
    std::string message;

    static Status ok() { return {}; }
    static Status error(StatusCode c, std::string msg) { return {c, std::move(msg)}; }

    bool is_ok() const { return code == StatusCode::Ok; }
    explicit operator bool() const { return is_ok(); }
};

enum class DType : uint32_t {
    Invalid = 0,
    FP32 = 1,
    FP16 = 2,
    BF16 = 3,
    INT8 = 4,
    INT32 = 5,
    // Packed/quantized codecs (>= 100, matching .loom TNDX spec; never renumbered).
    FP8_E4M3 = 100,
    INT4_SYM_G = 102,
    NVFP4 = 105,
    LLOYD3NZ = 106,
};

inline constexpr uint32_t dtype_bit(DType dt) {
    switch (dt) {
    case DType::FP32:       return 1u << 1;
    case DType::FP16:       return 1u << 2;
    case DType::BF16:       return 1u << 3;
    case DType::INT8:       return 1u << 4;
    case DType::INT32:      return 1u << 5;
    case DType::FP8_E4M3:   return 1u << 15;
    case DType::INT4_SYM_G: return 1u << 16;
    case DType::NVFP4:      return 1u << 17;
    case DType::LLOYD3NZ:   return 1u << 18;
    case DType::Invalid:
    default:                return 0u;
    }
}

constexpr uint32_t kAllDenseDTypes =
    dtype_bit(DType::FP32) | dtype_bit(DType::FP16) | dtype_bit(DType::BF16) |
    dtype_bit(DType::INT8) | dtype_bit(DType::INT32);

constexpr uint32_t kFloatDTypes =
    dtype_bit(DType::FP32) | dtype_bit(DType::FP16) | dtype_bit(DType::BF16);

size_t dtype_size_bytes(DType dt);
std::string_view dtype_name(DType dt);
bool dtype_from_name(std::string_view s, DType& out);

enum class LayoutKind : uint32_t {
    DenseContiguous = 0,
    Strided = 1,
    // Quantized/packed layouts (>= 100, matching .loom TNDX spec).
    // Two offset-8 nibbles/byte, interleaved 8-elem u32 words:
    //   lo = w & 0x0F0F0F0F -> [u0,u1,u2,u3], hi = (w>>4) & 0x0F0F0F0F -> [u4,u5,u6,u7].
    PackedI4NibbleK = 100,
    // Two E2M1 nibbles/byte, plain row-major (low nibble = even k, high nibble = odd k).
    PackedNVFP4K = 101,
    // Lossless per-row delta-bitpacked FP8 E4M3 scale tensor [E, N, K/16].
    // Header + row bases + byte offsets|width + 4/6/8-bit packed rows (see nvfp4_scale.py).
    PackedFP8RowDelta = 102,
    // 3-bit sign-magnitude Lloyd-Max (4 positive FP32 magnitudes + 1 sign bit), 32-elem chunks.
    // Each 32-elem K chunk packs into 3 little-endian uint32 words (12 bytes):
    //   w0: m[0..15] byte-interleaved at bit (i&3)*8 + ((i>>2)*2)
    //   w1: m[16..31] byte-interleaved at bit (i&3)*8 + (((i-16)>>2)*2)
    //   w2: sign[0..31] byte-interleaved at bit (i&3)*8 + (i>>2) (1 = negative)
    PackedLloyd3NZK = 103,
};

enum class DeviceType : uint32_t {
    Cpu = 0,
    Hip = 1,
};

enum class Backend : uint32_t {
    Auto = 0,
    FlyDsl = 1,
    Hip = 2,
    CpuRef = 3,
};

std::string_view backend_name(Backend b);

struct TensorDesc {
    DType dtype = DType::Invalid;
    LayoutKind layout = LayoutKind::DenseContiguous;
    uint32_t rank = 0;
    uint32_t align_bytes = static_cast<uint32_t>(kDefaultAlignment);
    std::array<int64_t, kMaxRank> dims{};
    std::array<int64_t, kMaxRank> strides{};
    const void* ext = nullptr; // Reserved for future QuantDesc*.

    static TensorDesc make_dense(DType dt, std::initializer_list<int64_t> shape,
                                 uint32_t align = static_cast<uint32_t>(kDefaultAlignment));
    static TensorDesc make_dense_vec(DType dt, const std::vector<int64_t>& shape,
                                     uint32_t align = static_cast<uint32_t>(kDefaultAlignment));
    static TensorDesc make_packed_i4(const std::vector<int64_t>& logical_shape,
                                     uint32_t align = static_cast<uint32_t>(kDefaultAlignment));
    static TensorDesc make_packed_nvfp4(const std::vector<int64_t>& logical_shape,
                                        uint32_t align = static_cast<uint32_t>(kDefaultAlignment));
    static TensorDesc make_packed_lloyd3nz(const std::vector<int64_t>& logical_shape,
                                           uint32_t align = static_cast<uint32_t>(kDefaultAlignment));
    static TensorDesc make_packed_fp8_scale(const std::vector<int64_t>& logical_shape,
                                            uint32_t align = static_cast<uint32_t>(kDefaultAlignment));

    void fill_contiguous_strides();
    bool is_valid() const;
    bool same_shape(const TensorDesc& other) const;
    bool same_shape_and_dtype(const TensorDesc& other) const;
    Status numel(size_t& out) const;
    Status byte_size(size_t& out) const;
};

using AttrValue = std::variant<int64_t, double, bool, std::vector<int64_t>, std::string>;

enum class AttrKind : uint32_t {
    I64 = 1,
    F64 = 2,
    Bool = 3,
    I64Array = 4,
    String = 5,
};

AttrKind attr_value_kind(const AttrValue& v);

class AttrMap {
public:
    void set(std::string name, AttrValue value);
    bool contains(std::string_view name) const;
    const AttrValue* find(std::string_view name) const;
    const std::unordered_map<std::string, AttrValue>& items() const { return items_; }
    bool empty() const { return items_.empty(); }

    int64_t get_i64(std::string_view name, int64_t fallback = 0) const;
    double get_f64(std::string_view name, double fallback = 0.0) const;
    bool get_bool(std::string_view name, bool fallback = false) const;
    const std::vector<int64_t>* get_i64_array(std::string_view name) const;
    std::string_view get_string(std::string_view name, std::string_view fallback = {}) const;

    std::string canonical_key() const;

private:
    std::unordered_map<std::string, AttrValue> items_;
};

inline size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) return value;
    const size_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

} // namespace loom
