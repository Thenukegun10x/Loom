#include "loom/types.hpp"

#include <algorithm>
#include <limits>
#include <sstream>

namespace loom {

size_t dtype_size_bytes(DType dt) {
    switch (dt) {
    case DType::FP32:  return 4;
    case DType::FP16:  return 2;
    case DType::BF16:  return 2;
    case DType::INT8:     return 1;
    case DType::FP8_E4M3: return 1;
    case DType::INT32:    return 4;
    case DType::INT4_SYM_G: // Packed sub-byte type; use TensorDesc::byte_size().
    case DType::NVFP4:
    case DType::LLOYD3NZ:
    case DType::Invalid:
    default:              return 0;
    }
}

std::string_view dtype_name(DType dt) {
    switch (dt) {
    case DType::FP32:       return "fp32";
    case DType::FP16:       return "fp16";
    case DType::BF16:       return "bf16";
    case DType::INT8:       return "int8";
    case DType::INT32:      return "int32";
    case DType::FP8_E4M3:   return "fp8_e4m3";
    case DType::INT4_SYM_G: return "int4_sym_g";
    case DType::NVFP4:      return "nvfp4";
    case DType::LLOYD3NZ:   return "int3";
    case DType::Invalid:
    default:                return "invalid";
    }
}

bool dtype_from_name(std::string_view s, DType& out) {
    if (s == "fp32" || s == "f32")                  { out = DType::FP32; return true; }
    if (s == "fp16" || s == "f16")                  { out = DType::FP16; return true; }
    if (s == "bf16")                                { out = DType::BF16; return true; }
    if (s == "int8" || s == "i8")                   { out = DType::INT8; return true; }
    if (s == "int32" || s == "i32")                 { out = DType::INT32; return true; }
    if (s == "fp8_e4m3" || s == "f8_e4m3")          { out = DType::FP8_E4M3; return true; }
    if (s == "int4_sym_g" || s == "i4_sym_g" || s == "int4") { out = DType::INT4_SYM_G; return true; }
    if (s == "nvfp4")                               { out = DType::NVFP4; return true; }
    if (s == "int3" || s == "int3_g32" || s == "int3_g64" ||
        s == "lloyd3nz" || s == "lloyd3nz_g32" || s == "lloyd3nz_g64") {
        out = DType::LLOYD3NZ;
        return true;
    }
    return false;
}

std::string_view backend_name(Backend b) {
    switch (b) {
    case Backend::Auto:   return "auto";
    case Backend::FlyDsl: return "flydsl";
    case Backend::Hip:    return "hip";
    case Backend::CpuRef: return "cpu_ref";
    default:              return "unknown";
    }
}

TensorDesc TensorDesc::make_dense(DType dt, std::initializer_list<int64_t> shape, uint32_t align) {
    TensorDesc d;
    d.dtype = dt;
    d.layout = LayoutKind::DenseContiguous;
    d.align_bytes = align == 0 ? static_cast<uint32_t>(kDefaultAlignment) : align;
    d.rank = static_cast<uint32_t>(std::min<size_t>(shape.size(), kMaxRank));
    size_t i = 0;
    for (int64_t dim : shape) {
        if (i >= kMaxRank) break;
        d.dims[i++] = dim;
    }
    d.fill_contiguous_strides();
    return d;
}

TensorDesc TensorDesc::make_dense_vec(DType dt, const std::vector<int64_t>& shape, uint32_t align) {
    TensorDesc d;
    d.dtype = dt;
    d.layout = LayoutKind::DenseContiguous;
    d.align_bytes = align == 0 ? static_cast<uint32_t>(kDefaultAlignment) : align;
    d.rank = static_cast<uint32_t>(std::min<size_t>(shape.size(), kMaxRank));
    for (uint32_t i = 0; i < d.rank; ++i) {
        d.dims[i] = shape[i];
    }
    d.fill_contiguous_strides();
    return d;
}

TensorDesc TensorDesc::make_packed_i4(const std::vector<int64_t>& logical_shape, uint32_t align) {
    TensorDesc d;
    d.dtype = DType::INT4_SYM_G;
    d.layout = LayoutKind::PackedI4NibbleK;
    d.align_bytes = align == 0 ? static_cast<uint32_t>(kDefaultAlignment) : align;
    d.rank = static_cast<uint32_t>(std::min<size_t>(logical_shape.size(), kMaxRank));
    for (uint32_t i = 0; i < d.rank; ++i) {
        d.dims[i] = logical_shape[i];
    }
    d.fill_contiguous_strides();
    return d;
}

TensorDesc TensorDesc::make_packed_nvfp4(const std::vector<int64_t>& logical_shape, uint32_t align) {
    TensorDesc d;
    d.dtype = DType::NVFP4;
    d.layout = LayoutKind::PackedNVFP4K;
    d.align_bytes = align == 0 ? static_cast<uint32_t>(kDefaultAlignment) : align;
    d.rank = static_cast<uint32_t>(std::min<size_t>(logical_shape.size(), kMaxRank));
    for (uint32_t i = 0; i < d.rank; ++i) {
        d.dims[i] = logical_shape[i];
    }
    d.fill_contiguous_strides();
    return d;
}

TensorDesc TensorDesc::make_packed_lloyd3nz(const std::vector<int64_t>& logical_shape, uint32_t align) {
    TensorDesc d;
    d.dtype = DType::LLOYD3NZ;
    d.layout = LayoutKind::PackedLloyd3NZK;
    d.align_bytes = align == 0 ? static_cast<uint32_t>(kDefaultAlignment) : align;
    d.rank = static_cast<uint32_t>(std::min<size_t>(logical_shape.size(), kMaxRank));
    for (uint32_t i = 0; i < d.rank; ++i) {
        d.dims[i] = logical_shape[i];
    }
    d.fill_contiguous_strides();
    return d;
}

void TensorDesc::fill_contiguous_strides() {
    strides.fill(0);
    if (rank == 0) return;
    int64_t stride = 1;
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = stride;
        const int64_t dim = dims[static_cast<size_t>(i)];
        stride *= (dim > 0 ? dim : 1);
    }
}

TensorDesc TensorDesc::make_packed_fp8_scale(const std::vector<int64_t>& logical_shape, uint32_t align) {
    TensorDesc d;
    d.dtype = DType::FP8_E4M3;
    d.layout = LayoutKind::PackedFP8RowDelta;
    d.align_bytes = align == 0 ? static_cast<uint32_t>(kDefaultAlignment) : align;
    d.rank = static_cast<uint32_t>(std::min<size_t>(logical_shape.size(), kMaxRank));
    for (uint32_t i = 0; i < d.rank; ++i) {
        d.dims[i] = logical_shape[i];
        d.strides[i] = 1;
    }
    return d;
}

bool TensorDesc::is_valid() const {
    if (rank > kMaxRank) return false;
    if (ext != nullptr) return false; // Reserved for future opsets.
    if (align_bytes != 0 && (align_bytes & (align_bytes - 1)) != 0) return false;
    if (dtype == DType::INT4_SYM_G) {
        if (layout != LayoutKind::PackedI4NibbleK) return false;
        if (rank == 0) return false;
        for (uint32_t i = 0; i < rank; ++i) {
            if (dims[i] <= 0) return false;
        }
        return (dims[rank - 1] % 8) == 0;
    }
    if (dtype == DType::NVFP4) {
        if (layout != LayoutKind::PackedNVFP4K) return false;
        if (rank == 0) return false;
        for (uint32_t i = 0; i < rank; ++i) {
            if (dims[i] <= 0) return false;
        }
        return (dims[rank - 1] % 16) == 0;
    }
    if (dtype == DType::LLOYD3NZ) {
        if (layout != LayoutKind::PackedLloyd3NZK) return false;
        if (rank == 0) return false;
        for (uint32_t i = 0; i < rank; ++i) {
            if (dims[i] <= 0) return false;
        }
        return (dims[rank - 1] % 32) == 0;
    }
    if (dtype == DType::FP8_E4M3 && layout == LayoutKind::PackedFP8RowDelta) {
        if (rank != 3) return false;
        for (uint32_t i = 0; i < rank; ++i) {
            if (dims[i] <= 0) return false;
        }
        return (dims[2] % 4) == 0;
    }
    if (dtype_size_bytes(dtype) == 0) return false;
    if (layout != LayoutKind::DenseContiguous && layout != LayoutKind::Strided) return false;
    for (uint32_t i = 0; i < rank; ++i) {
        if (dims[i] <= 0) return false;
        if (layout == LayoutKind::Strided && strides[i] < 0) return false;
    }
    return true;
}

bool TensorDesc::same_shape(const TensorDesc& other) const {
    if (rank != other.rank) return false;
    for (uint32_t i = 0; i < rank; ++i) {
        if (dims[i] != other.dims[i]) return false;
    }
    return true;
}

bool TensorDesc::same_shape_and_dtype(const TensorDesc& other) const {
    return dtype == other.dtype && same_shape(other);
}

Status TensorDesc::numel(size_t& out) const {
    if (!is_valid()) return Status::error(StatusCode::InvalidArg, "invalid TensorDesc");
    size_t n = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        const size_t dim = static_cast<size_t>(dims[i]);
        if (n > std::numeric_limits<size_t>::max() / dim) {
            return Status::error(StatusCode::InvalidArg, "tensor element count overflow");
        }
        n *= dim;
    }
    out = n;
    return Status::ok();
}

Status TensorDesc::byte_size(size_t& out) const {
    size_t n = 0;
    Status st = numel(n);
    if (!st) return st;
    if (dtype == DType::INT4_SYM_G || dtype == DType::NVFP4) {
        out = (n + 1u) / 2u;
        return Status::ok();
    }
    if (dtype == DType::LLOYD3NZ) {
        const size_t groups8 = n / 8u;
        if (groups8 > std::numeric_limits<size_t>::max() / 3u) {
            return Status::error(StatusCode::InvalidArg, "tensor byte size overflow");
        }
        out = groups8 * 3u;
        return Status::ok();
    }
    const size_t elem = dtype_size_bytes(dtype);
    if (n > std::numeric_limits<size_t>::max() / elem) {
        return Status::error(StatusCode::InvalidArg, "tensor byte size overflow");
    }
    out = n * elem;
    return Status::ok();
}

AttrKind attr_value_kind(const AttrValue& v) {
    if (std::holds_alternative<int64_t>(v)) return AttrKind::I64;
    if (std::holds_alternative<double>(v)) return AttrKind::F64;
    if (std::holds_alternative<bool>(v)) return AttrKind::Bool;
    if (std::holds_alternative<std::vector<int64_t>>(v)) return AttrKind::I64Array;
    return AttrKind::String;
}

void AttrMap::set(std::string name, AttrValue value) {
    items_.insert_or_assign(std::move(name), std::move(value));
}

bool AttrMap::contains(std::string_view name) const {
    return items_.find(std::string(name)) != items_.end();
}

const AttrValue* AttrMap::find(std::string_view name) const {
    const auto it = items_.find(std::string(name));
    return it == items_.end() ? nullptr : &it->second;
}

int64_t AttrMap::get_i64(std::string_view name, int64_t fallback) const {
    const AttrValue* v = find(name);
    if (v && std::holds_alternative<int64_t>(*v)) return std::get<int64_t>(*v);
    return fallback;
}

double AttrMap::get_f64(std::string_view name, double fallback) const {
    const AttrValue* v = find(name);
    if (v && std::holds_alternative<double>(*v)) return std::get<double>(*v);
    return fallback;
}

bool AttrMap::get_bool(std::string_view name, bool fallback) const {
    const AttrValue* v = find(name);
    if (v && std::holds_alternative<bool>(*v)) return std::get<bool>(*v);
    return fallback;
}

const std::vector<int64_t>* AttrMap::get_i64_array(std::string_view name) const {
    const AttrValue* v = find(name);
    if (v && std::holds_alternative<std::vector<int64_t>>(*v)) {
        return &std::get<std::vector<int64_t>>(*v);
    }
    return nullptr;
}

std::string_view AttrMap::get_string(std::string_view name, std::string_view fallback) const {
    const AttrValue* v = find(name);
    if (v && std::holds_alternative<std::string>(*v)) return std::get<std::string>(*v);
    return fallback;
}

std::string AttrMap::canonical_key() const {
    if (items_.empty()) return {};
    std::vector<std::string> keys;
    keys.reserve(items_.size());
    for (const auto& [k, _] : items_) keys.push_back(k);
    std::sort(keys.begin(), keys.end());

    std::ostringstream oss;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) oss << ',';
        oss << keys[i] << '=';
        const AttrValue& v = items_.at(keys[i]);
        if (std::holds_alternative<int64_t>(v)) {
            oss << std::get<int64_t>(v);
        } else if (std::holds_alternative<double>(v)) {
            oss << std::get<double>(v);
        } else if (std::holds_alternative<bool>(v)) {
            oss << (std::get<bool>(v) ? "1" : "0");
        } else if (std::holds_alternative<std::vector<int64_t>>(v)) {
            oss << '[';
            const auto& arr = std::get<std::vector<int64_t>>(v);
            for (size_t j = 0; j < arr.size(); ++j) {
                if (j > 0) oss << ':';
                oss << arr[j];
            }
            oss << ']';
        } else {
            oss << std::get<std::string>(v);
        }
    }
    return oss.str();
}

} // namespace loom
