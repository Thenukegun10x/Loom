#include "loom_calibrate.hpp"

#include "loom/loom_quant.hpp"
#include "loom/tokenizer.hpp"

#ifndef LOOM_HAS_HIP
#define LOOM_HAS_HIP 0
#endif
#ifndef LOOM_HAS_FLYDSL_AOT
#define LOOM_HAS_FLYDSL_AOT 0
#endif

#if LOOM_HAS_HIP && LOOM_HAS_FLYDSL_AOT
#include <hip/hip_runtime.h>
#include "flydsl_linear_bf16.h"
#include "flydsl_linear_bf16_wmma.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace loom {
namespace {

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

const float* fp8_e4m3_lut() {
    static const std::array<float, 256> kLut = [] {
        std::array<float, 256> t{};
        for (uint32_t b = 0; b < 256u; ++b) {
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const uint32_t exp = (b >> 3) & 0x0Fu;
            const uint32_t man = b & 0x07u;
            if (exp == 15u && man == 7u) {
                t[b] = 0.0f;
            } else if (exp == 0u) {
                t[b] = sign * (1.0f / 64.0f) * (static_cast<float>(man) / 8.0f);
            } else {
                t[b] = sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f,
                                         static_cast<int>(exp) - 7);
            }
        }
        return t;
    }();
    return kLut.data();
}

void f32_vec_to_bf16(const float* src, size_t n, uint16_t* dst) {
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rn(src[i]);
}

void bf16_vec_to_f32(const uint16_t* src, size_t n, float* dst) {
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::string regex_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '.': case '^': case '$': case '|': case '(': case ')':
            case '[': case ']': case '{': case '}': case '*': case '+': case '?': case '\\':
                out.push_back('\\');
                break;
            default:
                break;
        }
        out.push_back(c);
    }
    return out;
}

std::string sanitize_filename(const std::string& name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') out.push_back(c);
        else out.push_back('_');
    }
    return out;
}

// ---------------------------------------------------------------------------
// File reader (cached ifstream per shard) + dtype decoding to BF16 / FP32
// ---------------------------------------------------------------------------
class ShardCache {
public:
    Status read_bytes(const std::string& path, uint64_t off, uint64_t len, void* dst) {
        auto it = files_.find(path);
        if (it == files_.end()) {
            std::ifstream f(path, std::ios::binary);
            if (!f) return Status::error(StatusCode::NotFound, "calibrate: failed opening shard: " + path);
            it = files_.emplace(path, std::move(f)).first;
        }
        std::ifstream& in = it->second;
        in.clear();
        in.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        if (!in || (len > 0 && !in.read(static_cast<char*>(dst), static_cast<std::streamsize>(len)))) {
            return Status::error(StatusCode::VerifyFailed, "calibrate: short read in shard: " + path);
        }
        return Status::ok();
    }

    // Reads a slice of a tensor (or whole tensor if row_slice_count < 0).
    // For FP8, decodes directly to BF16 in parallel without a float intermediate buffer.
    Status load_bf16(const CalibTensorRef& ref, std::vector<uint16_t>& out,
                     int64_t row_slice_start = 0, int64_t row_slice_count = -1,
                     int64_t slice_rows_dim = 0) {
        (void)slice_rows_dim;
        if (ref.dtype == DType::FP8_E4M3) {
            if (!ref.has_fp8_scale || ref.shape.size() != 2u) {
                return Status::error(StatusCode::Unsupported,
                                     "calibrate: FP8 tensor requires 2D shape + block scale: " + ref.name);
            }
            const int64_t n = ref.shape[0];
            const int64_t k = ref.shape[1];
            const int64_t r0 = (row_slice_count >= 0) ? row_slice_start : 0;
            const int64_t rc = (row_slice_count >= 0) ? row_slice_count : n;
            raw_.resize(static_cast<size_t>(rc) * static_cast<size_t>(k));
            if (Status st = read_bytes(ref.shard_path,
                                       ref.file_offset + static_cast<uint64_t>(r0) * static_cast<uint64_t>(k),
                                       static_cast<uint64_t>(raw_.size()), raw_.data()); !st) return st;
            scale_raw_.resize(static_cast<size_t>(ref.fp8_scale_bytes));
            if (Status st = read_bytes(ref.fp8_scale_shard, ref.fp8_scale_offset,
                                       ref.fp8_scale_bytes, scale_raw_.data()); !st) return st;
            const size_t sc_elem = dtype_size_bytes(ref.fp8_scale_dtype);
            const int64_t sc_rows = ref.fp8_scale_rows;
            const int64_t sc_cols = ref.fp8_scale_cols;
            const int64_t blk_n = ref.fp8_block_n;
            const int64_t blk_k = ref.fp8_block_k;
            const DType sc_dt = ref.fp8_scale_dtype;
            const uint8_t* sc_ptr = scale_raw_.data();
            auto scale_at = [sc_ptr, sc_elem, sc_cols, sc_dt](int64_t br, int64_t bc) -> float {
                const size_t off = (static_cast<size_t>(br) * static_cast<size_t>(sc_cols) +
                                    static_cast<size_t>(bc)) * sc_elem;
                if (sc_dt == DType::FP16) {
                    const uint16_t bits = static_cast<uint16_t>(sc_ptr[off] | (sc_ptr[off + 1] << 8));
                    return f16_bits_to_float(bits);
                }
                if (sc_dt == DType::BF16) {
                    const uint16_t bits = static_cast<uint16_t>(sc_ptr[off] | (sc_ptr[off + 1] << 8));
                    return bf16_to_f32(bits);
                }
                uint32_t bits = 0;
                std::memcpy(&bits, sc_ptr + off, 4);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            const int64_t br_min = r0 / blk_n;
            const int64_t br_max = (r0 + rc - 1) / blk_n;
            const int64_t bc_cnt = (k + blk_k - 1) / blk_k;
            if (rc > 0 && (br_min < 0 || br_max >= sc_rows || bc_cnt > sc_cols)) {
                return Status::error(StatusCode::VerifyFailed, "calibrate: FP8 scale bounds OOB: " + ref.name);
            }
            const float* lut = fp8_e4m3_lut();
            out.resize(static_cast<size_t>(rc) * static_cast<size_t>(k));
            const uint8_t* raw_ptr = raw_.data();
            uint16_t* out_ptr = out.data();
            auto decode_rows = [&](int64_t rr0, int64_t rr1) {
                for (int64_t rr = rr0; rr < rr1; ++rr) {
                    const int64_t br = (r0 + rr) / blk_n;
                    const uint8_t* src_row = raw_ptr + static_cast<size_t>(rr) * static_cast<size_t>(k);
                    uint16_t* dst_row = out_ptr + static_cast<size_t>(rr) * static_cast<size_t>(k);
                    for (int64_t col = 0; col < k; col += blk_k) {
                        const float sc = scale_at(br, col / blk_k);
                        const int64_t width = std::min<int64_t>(blk_k, k - col);
                        for (int64_t j = 0; j < width; ++j) {
                            dst_row[col + j] = f32_to_bf16_rn(lut[src_row[col + j]] * sc);
                        }
                    }
                }
            };
            const int64_t total_elems = rc * k;
            const unsigned hw = std::max<unsigned>(1u, std::min<unsigned>(8u, std::thread::hardware_concurrency()));
            if (total_elems >= 262144 && rc >= 8 && hw > 1u) {
                const unsigned nt = std::min<unsigned>(hw, static_cast<unsigned>(rc));
                std::vector<std::thread> pool;
                pool.reserve(nt);
                for (unsigned t = 0; t < nt; ++t) {
                    const int64_t rr0 = (rc * static_cast<int64_t>(t)) / static_cast<int64_t>(nt);
                    const int64_t rr1 = (rc * static_cast<int64_t>(t + 1u)) / static_cast<int64_t>(nt);
                    if (rr1 > rr0) pool.emplace_back(decode_rows, rr0, rr1);
                }
                for (auto& th : pool) th.join();
            } else {
                decode_rows(0, rc);
            }
            return Status::ok();
        }
        const size_t elem_sz = dtype_size_bytes(ref.dtype);
        if (elem_sz == 0) return Status::error(StatusCode::Unsupported, "calibrate: unsupported dtype for " + ref.name);
        size_t total_elems = 1;
        for (int64_t d : ref.shape) total_elems *= static_cast<size_t>(d);
        size_t elem_off = 0;
        size_t elem_cnt = total_elems;
        if (row_slice_count >= 0 && !ref.shape.empty() && ref.shape[0] > 0) {
            const size_t stride = total_elems / static_cast<size_t>(ref.shape[0]);
            elem_off = static_cast<size_t>(row_slice_start) * stride;
            elem_cnt = static_cast<size_t>(row_slice_count) * stride;
            (void)slice_rows_dim;
        }
        const uint64_t off_bytes = ref.file_offset + static_cast<uint64_t>(elem_off) * elem_sz;
        const uint64_t len_bytes = static_cast<uint64_t>(elem_cnt) * elem_sz;
        out.resize(elem_cnt);
        if (ref.dtype == DType::BF16) {
            return read_bytes(ref.shard_path, off_bytes, len_bytes, out.data());
        }
        raw_.resize(static_cast<size_t>(len_bytes));
        if (Status st = read_bytes(ref.shard_path, off_bytes, len_bytes, raw_.data()); !st) return st;
        if (ref.dtype == DType::FP16) {
            const auto* src = reinterpret_cast<const uint16_t*>(raw_.data());
            for (size_t i = 0; i < elem_cnt; ++i) out[i] = f32_to_bf16_rn(f16_bits_to_float(src[i]));
            return Status::ok();
        }
        if (ref.dtype == DType::FP32) {
            const auto* src = reinterpret_cast<const float*>(raw_.data());
            f32_vec_to_bf16(src, elem_cnt, out.data());
            return Status::ok();
        }
        return Status::error(StatusCode::Unsupported, "calibrate: unsupported dtype for " + ref.name);
    }

    Status load_f32(const CalibTensorRef& ref, std::vector<float>& out,
                    int64_t row_slice_start = 0, int64_t row_slice_count = -1,
                    int64_t slice_rows_dim = 0) {
        (void)slice_rows_dim;
        if (ref.dtype == DType::FP8_E4M3) {
            if (!ref.has_fp8_scale || ref.shape.size() != 2u) {
                return Status::error(StatusCode::Unsupported,
                                     "calibrate: FP8 tensor requires 2D shape + block scale: " + ref.name);
            }
            const int64_t n = ref.shape[0];
            const int64_t k = ref.shape[1];
            const int64_t r0 = (row_slice_count >= 0) ? row_slice_start : 0;
            const int64_t rc = (row_slice_count >= 0) ? row_slice_count : n;
            raw_.resize(static_cast<size_t>(rc) * static_cast<size_t>(k));
            if (Status st = read_bytes(ref.shard_path,
                                       ref.file_offset + static_cast<uint64_t>(r0) * static_cast<uint64_t>(k),
                                       static_cast<uint64_t>(raw_.size()), raw_.data()); !st) return st;
            scale_raw_.resize(static_cast<size_t>(ref.fp8_scale_bytes));
            if (Status st = read_bytes(ref.fp8_scale_shard, ref.fp8_scale_offset,
                                       ref.fp8_scale_bytes, scale_raw_.data()); !st) return st;
            const size_t sc_elem = dtype_size_bytes(ref.fp8_scale_dtype);
            auto scale_at = [&](int64_t br, int64_t bc) -> float {
                const size_t off = (static_cast<size_t>(br) * static_cast<size_t>(ref.fp8_scale_cols) +
                                    static_cast<size_t>(bc)) * sc_elem;
                if (ref.fp8_scale_dtype == DType::FP16) {
                    const uint16_t bits = static_cast<uint16_t>(scale_raw_[off] | (scale_raw_[off + 1] << 8));
                    return f16_bits_to_float(bits);
                }
                if (ref.fp8_scale_dtype == DType::BF16) {
                    const uint16_t bits = static_cast<uint16_t>(scale_raw_[off] | (scale_raw_[off + 1] << 8));
                    return bf16_to_f32(bits);
                }
                uint32_t bits = 0;
                std::memcpy(&bits, scale_raw_.data() + off, 4);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            const float* lut = fp8_e4m3_lut();
            out.resize(static_cast<size_t>(rc) * static_cast<size_t>(k));
            for (int64_t rr = 0; rr < rc; ++rr) {
                const int64_t br = (r0 + rr) / ref.fp8_block_n;
                if (br < 0 || br >= ref.fp8_scale_rows) {
                    return Status::error(StatusCode::VerifyFailed, "calibrate: FP8 scale row OOB: " + ref.name);
                }
                const uint8_t* src_row = raw_.data() + static_cast<size_t>(rr) * static_cast<size_t>(k);
                float* dst_row = out.data() + static_cast<size_t>(rr) * static_cast<size_t>(k);
                for (int64_t col = 0; col < k; col += ref.fp8_block_k) {
                    const int64_t bc = col / ref.fp8_block_k;
                    if (bc >= ref.fp8_scale_cols) {
                        return Status::error(StatusCode::VerifyFailed, "calibrate: FP8 scale col OOB: " + ref.name);
                    }
                    const float sc = scale_at(br, bc);
                    const int64_t width = std::min<int64_t>(ref.fp8_block_k, k - col);
                    for (int64_t j = 0; j < width; ++j) {
                        dst_row[col + j] = lut[src_row[col + j]] * sc;
                    }
                }
            }
            return Status::ok();
        }
        const size_t elem_sz = dtype_size_bytes(ref.dtype);
        if (elem_sz == 0) return Status::error(StatusCode::Unsupported, "calibrate: unsupported dtype for " + ref.name);
        size_t total_elems = 1;
        for (int64_t d : ref.shape) total_elems *= static_cast<size_t>(d);
        size_t elem_off = 0;
        size_t elem_cnt = total_elems;
        if (row_slice_count >= 0 && !ref.shape.empty() && ref.shape[0] > 0) {
            const size_t stride = total_elems / static_cast<size_t>(ref.shape[0]);
            elem_off = static_cast<size_t>(row_slice_start) * stride;
            elem_cnt = static_cast<size_t>(row_slice_count) * stride;
        }
        const uint64_t off_bytes = ref.file_offset + static_cast<uint64_t>(elem_off) * elem_sz;
        const uint64_t len_bytes = static_cast<uint64_t>(elem_cnt) * elem_sz;
        out.resize(elem_cnt);
        if (ref.dtype == DType::FP32) {
            return read_bytes(ref.shard_path, off_bytes, len_bytes, out.data());
        }
        raw_.resize(static_cast<size_t>(len_bytes));
        if (Status st = read_bytes(ref.shard_path, off_bytes, len_bytes, raw_.data()); !st) return st;
        if (ref.dtype == DType::BF16) {
            bf16_vec_to_f32(reinterpret_cast<const uint16_t*>(raw_.data()), elem_cnt, out.data());
            return Status::ok();
        }
        if (ref.dtype == DType::FP16) {
            const auto* src = reinterpret_cast<const uint16_t*>(raw_.data());
            for (size_t i = 0; i < elem_cnt; ++i) out[i] = f16_bits_to_float(src[i]);
            return Status::ok();
        }
        return Status::error(StatusCode::Unsupported, "calibrate: unsupported dtype for " + ref.name);
    }

private:
    std::map<std::string, std::ifstream> files_;
    std::vector<uint8_t> raw_;
    std::vector<uint8_t> scale_raw_;
};

// ---------------------------------------------------------------------------
// Linear backend: FlyDSL AOT BF16 WMMA on gfx1201, with portable CPU fallback
// ---------------------------------------------------------------------------
class CalibLinear {
public:
    ~CalibLinear() { release(); }

    Status init(const std::string& mode) {
        if (mode != "auto" && mode != "gpu" && mode != "cpu") {
            return Status::error(StatusCode::InvalidArg,
                                 "--calib-device must be auto|gpu|cpu (got '" + mode + "')");
        }
        if (mode == "cpu") return Status::ok();
#if LOOM_HAS_HIP && LOOM_HAS_FLYDSL_AOT
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
            if (mode == "gpu") return Status::error(StatusCode::BackendError, "calibrate: no HIP device found");
            return Status::ok();
        }
        // Always select discrete gfx1201 (device 0 may be gfx1036 iGPU).
        int chosen = -1;
        for (int i = 0; i < count; ++i) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
                std::string arch(prop.gcnArchName);
                if (arch.rfind("gfx1201", 0) == 0) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen < 0) {
            if (mode == "gpu") return Status::error(StatusCode::Unsupported, "calibrate: gfx1201 device not found");
            return Status::ok();
        }
        if (hipSetDevice(chosen) != hipSuccess) {
            if (mode == "gpu") return Status::error(StatusCode::BackendError, "calibrate: hipSetDevice failed");
            return Status::ok();
        }
        hipStream_t s = nullptr;
        if (hipStreamCreate(&s) != hipSuccess) {
            if (mode == "gpu") return Status::error(StatusCode::BackendError, "calibrate: hipStreamCreate failed");
            return Status::ok();
        }
        const int32_t rc1 = loom_aot_flydsl_linear_bf16_gfx1201__module_init();
        const int32_t rc2 = loom_aot_flydsl_linear_bf16_gfx1201__module_load(chosen);
        const int32_t rc3 = loom_aot_flydsl_linear_bf16_wmma_gfx1201__module_init();
        const int32_t rc4 = loom_aot_flydsl_linear_bf16_wmma_gfx1201__module_load(chosen);
        if (rc1 != FLYDSL_AOT_SUCCESS || rc2 != FLYDSL_AOT_SUCCESS ||
            rc3 != FLYDSL_AOT_SUCCESS || rc4 != FLYDSL_AOT_SUCCESS) {
            (void)hipStreamDestroy(s);
            if (mode == "gpu") {
                return Status::error(StatusCode::BackendError, "calibrate: failed loading FlyDSL BF16 linear kernels");
            }
            return Status::ok();
        }
        stream_ = s;
        dev_idx_ = chosen;
        use_gpu_ = true;
        return Status::ok();
#else
        if (mode == "gpu") {
            return Status::error(StatusCode::Unsupported, "calibrate: built without HIP/FlyDSL AOT support");
        }
        return Status::ok();
#endif
    }

    bool using_gpu() const { return use_gpu_; }

    static int64_t wmma_m_pad(int64_t M) {
        return ((M + 63) / 64) * 64;
    }

    // Computes Y[M, N] = X[M, K] @ W[N, K]^T in BF16.
    // Call upload_x once if reusing X across multiple W matrices (e.g. Q/K/V or W1/W3).
    Status linear_bf16(const uint16_t* x, const uint16_t* w,
                       int64_t M, int64_t N, int64_t K,
                       uint16_t* y, bool x_already_on_gpu = false) {
        if (M <= 0 || N <= 0 || K <= 0) return Status::ok();
#if LOOM_HAS_HIP && LOOM_HAS_FLYDSL_AOT
        if (use_gpu_) {
            hipStream_t s = static_cast<hipStream_t>(stream_);
            const bool can_wmma = (M >= 16) && ((N % 64) == 0) && ((K % 64) == 0);
            const int64_t M_pad = can_wmma ? wmma_m_pad(M) : M;
            const size_t x_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(K) * 2u;
            const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * 2u;
            const size_t y_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(N) * 2u;
            if (Status st = ensure_gpu(d_x_, d_x_cap_, x_bytes); !st) return st;
            if (Status st = ensure_gpu(d_w_, d_w_cap_, w_bytes); !st) return st;
            if (Status st = ensure_gpu(d_y_, d_y_cap_, y_bytes); !st) return st;
            if (!x_already_on_gpu) {
                const size_t x_real = static_cast<size_t>(M) * static_cast<size_t>(K) * 2u;
                if (hipMemcpyAsync(d_x_, x, x_real, hipMemcpyHostToDevice, s) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "calibrate: H2D X failed");
                }
                if (x_bytes > x_real) {
                    if (hipMemsetAsync(static_cast<uint8_t*>(d_x_) + x_real, 0, x_bytes - x_real, s) != hipSuccess) {
                        return Status::error(StatusCode::BackendError, "calibrate: memset pad X failed");
                    }
                }
            }
            if (hipMemcpyAsync(d_w_, w, w_bytes, hipMemcpyHostToDevice, s) != hipSuccess) {
                return Status::error(StatusCode::BackendError, "calibrate: H2D W failed");
            }
            int32_t rc = FLYDSL_AOT_SUCCESS;
            if (can_wmma) {
                rc = loom_aot_flydsl_linear_bf16_wmma_gfx1201_call(
                    d_x_, d_w_, d_y_,
                    static_cast<int32_t>(M_pad), static_cast<int32_t>(N), static_cast<int32_t>(K),
                    stream_);
            } else {
                rc = loom_aot_flydsl_linear_bf16_gfx1201_call(
                    d_x_, d_w_, d_y_,
                    static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K),
                    stream_);
            }
            if (rc != FLYDSL_AOT_SUCCESS) {
                return Status::error(StatusCode::BackendError,
                                     "calibrate: linear kernel launch failed (rc=" + std::to_string(rc) + ")");
            }
            const size_t y_real = static_cast<size_t>(M) * static_cast<size_t>(N) * 2u;
            if (hipMemcpyAsync(y, d_y_, y_real, hipMemcpyDeviceToHost, s) != hipSuccess) {
                const hipError_t le = hipGetLastError();
                return Status::error(StatusCode::BackendError,
                                     "calibrate: D2H Y failed M=" + std::to_string(M) +
                                         " M_pad=" + std::to_string(M_pad) +
                                         " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                         " wmma=" + std::to_string(can_wmma ? 1 : 0) +
                                         " err=" + std::string(hipGetErrorString(le)));
            }
            if (hipStreamSynchronize(s) != hipSuccess) {
                return Status::error(StatusCode::BackendError, "calibrate: hipStreamSynchronize failed");
            }
            return Status::ok();
        }
#else
        (void)x_already_on_gpu;
#endif
        // Portable multithreaded CPU BF16 -> FP32 -> BF16 matmul (CI-safe, no AVX-512 required).
        x_f32_.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
        bf16_vec_to_f32(x, x_f32_.size(), x_f32_.data());
        const unsigned hw = std::max<unsigned>(1u, std::min<unsigned>(16u, std::thread::hardware_concurrency()));
        const unsigned n_thr = (static_cast<int64_t>(M) * N < 65536) ? 1u : std::min<unsigned>(hw, static_cast<unsigned>(N));
        auto worker = [&](int64_t n0, int64_t n1) {
            std::vector<float> wrow(static_cast<size_t>(K));
            for (int64_t n = n0; n < n1; ++n) {
                bf16_vec_to_f32(w + static_cast<size_t>(n) * static_cast<size_t>(K),
                                static_cast<size_t>(K), wrow.data());
                for (int64_t m = 0; m < M; ++m) {
                    const float* xr = x_f32_.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
                    float acc = 0.0f;
                    for (int64_t k = 0; k < K; ++k) acc += xr[k] * wrow[static_cast<size_t>(k)];
                    y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = f32_to_bf16_rn(acc);
                }
            }
        };
        if (n_thr <= 1u) {
            worker(0, N);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_thr);
            for (unsigned t = 0; t < n_thr; ++t) {
                const int64_t n0 = (N * static_cast<int64_t>(t)) / static_cast<int64_t>(n_thr);
                const int64_t n1 = (N * static_cast<int64_t>(t + 1u)) / static_cast<int64_t>(n_thr);
                if (n1 > n0) pool.emplace_back(worker, n0, n1);
            }
            for (auto& th : pool) th.join();
        }
        return Status::ok();
    }

    Status upload_x(const uint16_t* x, int64_t M, int64_t K) {
#if LOOM_HAS_HIP && LOOM_HAS_FLYDSL_AOT
        if (!use_gpu_ || M <= 0 || K <= 0) return Status::ok();
        hipStream_t s = static_cast<hipStream_t>(stream_);
        const int64_t M_pad = (M >= 16) ? wmma_m_pad(M) : M;
        const size_t x_bytes = static_cast<size_t>(M_pad) * static_cast<size_t>(K) * 2u;
        const size_t x_real = static_cast<size_t>(M) * static_cast<size_t>(K) * 2u;
        if (Status st = ensure_gpu(d_x_, d_x_cap_, x_bytes); !st) return st;
        if (hipMemcpyAsync(d_x_, x, x_real, hipMemcpyHostToDevice, s) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "calibrate: H2D X failed");
        }
        if (x_bytes > x_real) {
            if (hipMemsetAsync(static_cast<uint8_t*>(d_x_) + x_real, 0, x_bytes - x_real, s) != hipSuccess) {
                return Status::error(StatusCode::BackendError, "calibrate: memset pad X failed");
            }
        }
        return Status::ok();
#else
        (void)x; (void)M; (void)K;
        return Status::ok();
#endif
    }

    void release() {
#if LOOM_HAS_HIP && LOOM_HAS_FLYDSL_AOT
        if (use_gpu_) {
            (void)hipSetDevice(dev_idx_);
            if (d_x_) { (void)hipFree(d_x_); d_x_ = nullptr; }
            if (d_w_) { (void)hipFree(d_w_); d_w_ = nullptr; }
            if (d_y_) { (void)hipFree(d_y_); d_y_ = nullptr; }
            d_x_cap_ = d_w_cap_ = d_y_cap_ = 0;
            if (stream_) { (void)hipStreamDestroy(static_cast<hipStream_t>(stream_)); stream_ = nullptr; }
            (void)loom_aot_flydsl_linear_bf16_gfx1201__module_unload();
            (void)loom_aot_flydsl_linear_bf16_wmma_gfx1201__module_unload();
            use_gpu_ = false;
        }
#endif
    }

private:
#if LOOM_HAS_HIP && LOOM_HAS_FLYDSL_AOT
    static Status ensure_gpu(void*& ptr, size_t& cap, size_t need) {
        if (need <= cap && ptr) return Status::ok();
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; cap = 0; }
        const size_t alloc = (need + 65535u) & ~size_t(65535u);
        if (hipMalloc(&ptr, alloc) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "calibrate: hipMalloc failed");
        }
        cap = alloc;
        return Status::ok();
    }
    void* stream_ = nullptr;
    void* d_x_ = nullptr;
    void* d_w_ = nullptr;
    void* d_y_ = nullptr;
    size_t d_x_cap_ = 0;
    size_t d_w_cap_ = 0;
    size_t d_y_cap_ = 0;
    int dev_idx_ = -1;
#endif
    bool use_gpu_ = false;
    std::vector<float> x_f32_;
};

// ---------------------------------------------------------------------------
// Accumulators & math helpers
// ---------------------------------------------------------------------------
struct MeanSqAccum {
    std::vector<double> sum_sq;
    uint64_t count = 0;

    void init(size_t k) {
        sum_sq.assign(k, 0.0);
        count = 0;
    }
    void add_bf16(const uint16_t* rows, size_t n_rows, size_t k) {
        for (size_t r = 0; r < n_rows; ++r) {
            const uint16_t* row = rows + r * k;
            for (size_t j = 0; j < k; ++j) {
                const double v = static_cast<double>(bf16_to_f32(row[j]));
                sum_sq[j] += v * v;
            }
        }
        count += static_cast<uint64_t>(n_rows);
    }
    void add_f32(const float* rows, size_t n_rows, size_t k) {
        for (size_t r = 0; r < n_rows; ++r) {
            const float* row = rows + r * k;
            for (size_t j = 0; j < k; ++j) {
                const double v = static_cast<double>(row[j]);
                sum_sq[j] += v * v;
            }
        }
        count += static_cast<uint64_t>(n_rows);
    }
};

std::vector<uint16_t> finalize_smooth_from_ms(const double* col_ms, size_t k, float alpha) {
    std::vector<uint16_t> out(k, float_to_f16_bits(1.0f));
    double sum_ms = 0.0;
    for (size_t j = 0; j < k; ++j) sum_ms += col_ms[j];
    const double mean_ms = sum_ms / static_cast<double>(k);
    if (!(mean_ms > 0.0) || !std::isfinite(mean_ms)) return out;
    for (size_t j = 0; j < k; ++j) {
        const double ratio = std::max(col_ms[j] / mean_ms, 0.0);
        double d = std::pow(ratio, static_cast<double>(alpha));
        if (!std::isfinite(d) || d < 0.05) d = 0.05;
        if (d > 20.0) d = 20.0;
        out[j] = float_to_f16_bits(static_cast<float>(d));
    }
    return out;
}

CalibSmoothData finalize_shared(const MeanSqAccum& acc, float alpha) {
    CalibSmoothData sd;
    sd.experts = 1;
    sd.k = static_cast<int64_t>(acc.sum_sq.size());
    if (acc.count == 0 || acc.sum_sq.empty()) {
        sd.data.assign(acc.sum_sq.size(), float_to_f16_bits(1.0f));
        return sd;
    }
    std::vector<double> ms(acc.sum_sq.size());
    const double inv = 1.0 / static_cast<double>(acc.count);
    for (size_t j = 0; j < ms.size(); ++j) ms[j] = acc.sum_sq[j] * inv;
    sd.data = finalize_smooth_from_ms(ms.data(), ms.size(), alpha);
    return sd;
}

CalibSmoothData finalize_per_expert(const std::vector<MeanSqAccum>& accs, size_t k,
                                    float alpha, double min_hits) {
    const uint32_t E = static_cast<uint32_t>(accs.size());
    CalibSmoothData sd;
    sd.experts = E;
    sd.k = static_cast<int64_t>(k);
    sd.data.resize(static_cast<size_t>(E) * k);

    std::vector<double> pooled_ms(k, 0.0);
    uint64_t total_hits = 0;
    for (const auto& a : accs) {
        total_hits += a.count;
        for (size_t j = 0; j < k; ++j) pooled_ms[j] += a.sum_sq[j];
    }
    if (total_hits == 0) {
        std::fill(sd.data.begin(), sd.data.end(), float_to_f16_bits(1.0f));
        return sd;
    }
    for (size_t j = 0; j < k; ++j) pooled_ms[j] /= static_cast<double>(total_hits);

    const double prior = std::max(0.0, min_hits);
    std::vector<double> ms(k);
    for (uint32_t e = 0; e < E; ++e) {
        const double cnt = static_cast<double>(accs[e].count);
        const double denom = cnt + prior;
        for (size_t j = 0; j < k; ++j) {
            ms[j] = (denom > 0.0) ? ((accs[e].sum_sq[j] + prior * pooled_ms[j]) / denom) : pooled_ms[j];
        }
        auto d = finalize_smooth_from_ms(ms.data(), k, alpha);
        std::memcpy(sd.data.data() + static_cast<size_t>(e) * k, d.data(), k * sizeof(uint16_t));
    }
    return sd;
}

void rmsnorm_bf16(const uint16_t* x, const float* w, int64_t M, int64_t K, double eps, uint16_t* out,
                  bool centered = false) {
    for (int64_t m = 0; m < M; ++m) {
        const uint16_t* xr = x + static_cast<size_t>(m) * static_cast<size_t>(K);
        uint16_t* yr = out + static_cast<size_t>(m) * static_cast<size_t>(K);
        double ss = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const double v = static_cast<double>(bf16_to_f32(xr[k]));
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(K) + eps));
        for (int64_t k = 0; k < K; ++k) {
            const float scale = centered ? (1.0f + w[k]) : w[k];
            yr[k] = f32_to_bf16_rn(bf16_to_f32(xr[k]) * inv * scale);
        }
    }
}

void rmsnorm_heads_inplace_f32(float* x, const float* w, int64_t M, int64_t n_heads, int64_t D, double eps) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t h = 0; h < n_heads; ++h) {
            float* v = x + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                               static_cast<size_t>(D);
            double ss = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                const double dv = static_cast<double>(v[d]);
                ss += dv * dv;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + eps));
            for (int64_t d = 0; d < D; ++d) v[d] = v[d] * inv * w[d];
        }
    }
}

void apply_rope_neox_f32(float* x, int64_t M, int64_t n_heads, int64_t D, int64_t rot_d,
                         int64_t seq_len, double theta) {
    if (rot_d <= 0) return;
    const int64_t half = rot_d / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int64_t i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            static_cast<float>(std::pow(theta, -static_cast<double>(2 * i) / static_cast<double>(rot_d)));
    }
    for (int64_t m = 0; m < M; ++m) {
        const float pos = static_cast<float>(m % seq_len);
        for (int64_t h = 0; h < n_heads; ++h) {
            float* v = x + (static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                               static_cast<size_t>(D);
            for (int64_t i = 0; i < half; ++i) {
                const float ang = pos * inv_freq[static_cast<size_t>(i)];
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                const float x0 = v[i];
                const float x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

void causal_gqa_sdpa_bf16_out(const float* q, const float* k, const float* v,
                              int64_t M, int64_t HQ, int64_t HKV, int64_t D,
                              int64_t seq_len, int64_t sliding_window,
                              uint16_t* out_bf16) {
    const int64_t gqa = HQ / HKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> scores(static_cast<size_t>(seq_len));
    std::vector<float> acc(static_cast<size_t>(D));
    for (int64_t m = 0; m < M; ++m) {
        const int64_t seq_base = (m / seq_len) * seq_len;
        const int64_t pos = m - seq_base;
        const int64_t start_pos = (sliding_window > 0 && pos + 1 > sliding_window)
                                      ? (pos + 1 - sliding_window)
                                      : 0;
        for (int64_t h = 0; h < HQ; ++h) {
            const int64_t kv_h = h / gqa;
            const float* qv = q + (static_cast<size_t>(m) * static_cast<size_t>(HQ) + static_cast<size_t>(h)) *
                                      static_cast<size_t>(D);
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t p = start_pos; p <= pos; ++p) {
                const float* kv = k + (static_cast<size_t>(seq_base + p) * static_cast<size_t>(HKV) +
                                       static_cast<size_t>(kv_h)) * static_cast<size_t>(D);
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += qv[d] * kv[d];
                const float s = dot * scale;
                scores[static_cast<size_t>(p)] = s;
                if (s > mx) mx = s;
            }
            float denom = 0.0f;
            for (int64_t p = start_pos; p <= pos; ++p) {
                const float e = std::exp(scores[static_cast<size_t>(p)] - mx);
                scores[static_cast<size_t>(p)] = e;
                denom += e;
            }
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int64_t p = start_pos; p <= pos; ++p) {
                const float w = scores[static_cast<size_t>(p)] * inv;
                const float* vv = v + (static_cast<size_t>(seq_base + p) * static_cast<size_t>(HKV) +
                                       static_cast<size_t>(kv_h)) * static_cast<size_t>(D);
                for (int64_t d = 0; d < D; ++d) acc[static_cast<size_t>(d)] += w * vv[d];
            }
            uint16_t* ov = out_bf16 + (static_cast<size_t>(m) * static_cast<size_t>(HQ) + static_cast<size_t>(h)) *
                                          static_cast<size_t>(D);
            for (int64_t d = 0; d < D; ++d) ov[d] = f32_to_bf16_rn(acc[static_cast<size_t>(d)]);
        }
    }
}

void route_topk(const uint16_t* logits_bf16, const float* bias,
                int64_t M, int64_t E, int64_t top_k,
                const std::string& score_fn, bool norm_topk_prob, double route_scale,
                std::vector<int32_t>& ids_out, std::vector<float>& w_out) {
    ids_out.resize(static_cast<size_t>(M) * static_cast<size_t>(top_k));
    w_out.resize(static_cast<size_t>(M) * static_cast<size_t>(top_k));
    const bool use_sigmoid = (score_fn == "sigmoid");
    std::vector<float> probs(static_cast<size_t>(E));
    std::vector<float> sel_scores(static_cast<size_t>(E));
    std::vector<int32_t> ord(static_cast<size_t>(E));
    for (int64_t m = 0; m < M; ++m) {
        const uint16_t* row = logits_bf16 + static_cast<size_t>(m) * static_cast<size_t>(E);
        if (use_sigmoid) {
            for (int64_t e = 0; e < E; ++e) {
                const float x = bf16_to_f32(row[e]);
                const float p = 1.0f / (1.0f + std::exp(-x));
                probs[static_cast<size_t>(e)] = p;
                sel_scores[static_cast<size_t>(e)] = p + (bias ? bias[e] : 0.0f);
                ord[static_cast<size_t>(e)] = static_cast<int32_t>(e);
            }
        } else {
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t e = 0; e < E; ++e) {
                const float x = bf16_to_f32(row[e]);
                if (x > mx) mx = x;
            }
            float denom = 0.0f;
            for (int64_t e = 0; e < E; ++e) {
                const float p = std::exp(bf16_to_f32(row[e]) - mx);
                probs[static_cast<size_t>(e)] = p;
                denom += p;
            }
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            for (int64_t e = 0; e < E; ++e) {
                probs[static_cast<size_t>(e)] *= inv;
                sel_scores[static_cast<size_t>(e)] = probs[static_cast<size_t>(e)] + (bias ? bias[e] : 0.0f);
                ord[static_cast<size_t>(e)] = static_cast<int32_t>(e);
            }
        }
        std::partial_sort(ord.begin(), ord.begin() + top_k, ord.end(),
                          [&](int32_t a, int32_t b) {
                              return sel_scores[static_cast<size_t>(a)] > sel_scores[static_cast<size_t>(b)];
                          });
        float wsum = 0.0f;
        for (int64_t t = 0; t < top_k; ++t) {
            const int32_t eid = ord[static_cast<size_t>(t)];
            ids_out[static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(t)] = eid;
            const float w = probs[static_cast<size_t>(eid)];
            w_out[static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(t)] = w;
            wsum += w;
        }
        const float inv = (norm_topk_prob && wsum > 1e-6f) ? (1.0f / wsum) : 1.0f;
        const float rs = static_cast<float>(route_scale);
        for (int64_t t = 0; t < top_k; ++t) {
            w_out[static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(t)] *= inv * rs;
        }
    }
}

Status parse_token_ids_arg(const std::string& arg, uint32_t max_tokens, uint32_t vocab_size,
                           std::vector<int32_t>& out) {
    std::string text = arg;
    std::error_code ec;
    if (std::filesystem::exists(arg, ec) && std::filesystem::is_regular_file(arg, ec)) {
        std::ifstream in(arg);
        if (!in) return Status::error(StatusCode::NotFound, "calibrate: failed reading --calib-ids file: " + arg);
        std::ostringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    out.clear();
    const char* p = text.c_str();
    while (*p && out.size() < max_tokens) {
        while (*p && (*p == ',' || std::isspace(static_cast<unsigned char>(*p)))) ++p;
        if (!*p) break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p || v < 0 || (vocab_size > 0 && static_cast<uint32_t>(v) >= vocab_size)) {
            return Status::error(StatusCode::InvalidArg,
                                 "calibrate: invalid token id in --calib-ids");
        }
        out.push_back(static_cast<int32_t>(v));
        p = end;
    }
    if (out.empty()) {
        return Status::error(StatusCode::InvalidArg, "calibrate: --calib-ids produced zero tokens");
    }
    return Status::ok();
}

Status load_calib_tokens(const CalibConfig& cfg, const ModelConfig& mcfg, std::vector<int32_t>& tokens) {
    if (!cfg.calib_ids_arg.empty()) {
        return parse_token_ids_arg(cfg.calib_ids_arg, cfg.calib_tokens, mcfg.vocab_size, tokens);
    }
    if (cfg.calib_text_path.empty()) {
        return Status::error(StatusCode::InvalidArg, "calibrate: specify --calibrate <text> or --calib-ids <csv|file>");
    }
    const std::filesystem::path tok_path = std::filesystem::path(cfg.model_dir) / "tokenizer.json";
    Tokenizer tok;
    if (Status st = Tokenizer::load_file(tok_path.string(), tok); !st) {
        return Status::error(st.code, "calibrate: failed loading tokenizer.json: " + st.message);
    }
    std::ifstream in(cfg.calib_text_path, std::ios::binary | std::ios::ate);
    if (!in) {
        return Status::error(StatusCode::NotFound, "calibrate: failed opening --calibrate file: " + cfg.calib_text_path);
    }
    const auto sz = in.tellg();
    if (sz <= 0) return Status::error(StatusCode::InvalidArg, "calibrate: calibration text file is empty");
    const size_t read_sz = std::min<size_t>(static_cast<size_t>(sz), 16u * 1024u * 1024u);
    std::string text(read_sz, '\0');
    in.seekg(0, std::ios::beg);
    if (!in.read(text.data(), static_cast<std::streamsize>(read_sz))) {
        return Status::error(StatusCode::VerifyFailed, "calibrate: short read on --calibrate file");
    }
    if (Status st = tok.encode(text, tokens, true); !st) {
        return Status::error(st.code, "calibrate: tokenizer encode failed: " + st.message);
    }
    if (tokens.empty()) {
        return Status::error(StatusCode::InvalidArg, "calibrate: tokenized corpus is empty");
    }
    if (tokens.size() > cfg.calib_tokens) {
        tokens.resize(cfg.calib_tokens);
    }
    return Status::ok();
}

Status write_calib_outputs(const CalibConfig& cfg, const CalibResult& res) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cfg.out_dir, ec);
    if (ec) {
        return Status::error(StatusCode::BackendError,
                             "calibrate: failed creating --calib-out dir: " + cfg.out_dir);
    }
    // Deduplicate identical rank-1 smooth binaries on disk so rules reference one file.
    std::map<std::vector<uint16_t>, std::string> dedup_files;
    std::ostringstream rules;
    rules << "[\n";
    bool first = true;
    for (const auto& [tname, sd] : res.smooth_by_tensor) {
        std::string fpath;
        if (sd.experts == 1u) {
            auto it = dedup_files.find(sd.data);
            if (it != dedup_files.end()) {
                fpath = it->second;
            }
        }
        if (fpath.empty()) {
            const fs::path p = fs::path(cfg.out_dir) / (sanitize_filename(tname) + ".smooth.bin");
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            if (!out) {
                return Status::error(StatusCode::BackendError, "calibrate: failed writing " + p.string());
            }
            out.write(reinterpret_cast<const char*>(sd.data.data()),
                      static_cast<std::streamsize>(sd.data.size() * sizeof(uint16_t)));
            if (!out) {
                return Status::error(StatusCode::BackendError, "calibrate: short write " + p.string());
            }
            fpath = p.string();
            if (sd.experts == 1u) dedup_files.emplace(sd.data, fpath);
        }
        // Build regex that matches either stacked or per-expert names (e.g. .experts.<id>.).
        std::string pat = regex_escape(tname);
        const std::string exp_lit = "\\.experts\\.";
        const size_t epos = pat.find(exp_lit);
        if (epos != std::string::npos) {
            pat.replace(epos, exp_lit.size(), "\\.experts\\.(?:\\d+\\.)?");
        }
        if (!first) rules << ",\n";
        first = false;
        rules << "  {\"pattern\": \"^" << json_escape_str(pat) << "$\", "
              << "\"dtype\": \"int3\", "
              << "\"group_size\": " << cfg.default_group_size << ", "
              << "\"rot_block\": " << cfg.default_rot_block << ", "
              << "\"rot_seed\": " << cfg.default_rot_seed << ", "
              << "\"smooth_file\": \"" << json_escape_str(fpath) << "\"}";
    }
    rules << "\n]\n";
    const fs::path rpath = fs::path(cfg.out_dir) / "rules_calibrated.json";
    std::ofstream rf(rpath, std::ios::binary | std::ios::trunc);
    if (!rf) return Status::error(StatusCode::BackendError, "calibrate: failed writing " + rpath.string());
    const std::string rtxt = rules.str();
    rf.write(rtxt.data(), static_cast<std::streamsize>(rtxt.size()));
    if (!rf) return Status::error(StatusCode::BackendError, "calibrate: short write " + rpath.string());
    return Status::ok();
}

} // namespace

Status calibrate_model_smooth(const CalibConfig& cfg,
                              const ModelConfig& mcfg,
                              const std::vector<CalibTensorRef>& tensors,
                              CalibResult& out) {
    out = CalibResult{};
    const auto t0 = std::chrono::steady_clock::now();

    if (mcfg.hidden_size == 0 || mcfg.num_hidden_layers == 0 ||
        mcfg.num_attention_heads == 0 || mcfg.num_key_value_heads == 0) {
        return Status::error(StatusCode::InvalidArg, "calibrate: incomplete ModelConfig dimensions");
    }
    if (cfg.calib_seq_len == 0 || cfg.calib_tokens == 0) {
        return Status::error(StatusCode::InvalidArg, "calibrate: calib_tokens and calib_seq_len must be > 0");
    }
    if (!std::isfinite(cfg.alpha) || cfg.alpha < 0.0f) {
        return Status::error(StatusCode::InvalidArg, "calibrate: alpha must be finite and >= 0");
    }

    std::unordered_map<std::string, const CalibTensorRef*> by_name;
    by_name.reserve(tensors.size() * 2u);
    static const std::string kLmPrefix = "model.language_model.";
    for (const auto& t : tensors) {
        by_name.emplace(t.name, &t);
        if (t.name.compare(0, kLmPrefix.size(), kLmPrefix) == 0) {
            by_name.emplace("model." + t.name.substr(kLmPrefix.size()), &t);
        }
    }
    auto find_t = [&](const std::string& n) -> const CalibTensorRef* {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second;
    };

    const bool is_lfm2 = mcfg.is_lfm2_moe() || mcfg.is_lfm3() ||
                         (find_t("model.layers.0.operator_norm.weight") != nullptr);
    if (mcfg.is_zaya() || mcfg.is_inkling2_loop() || mcfg.is_dory2()) {
        return Status::error(StatusCode::Unsupported,
                             "calibrate: streaming calibrator currently supports Llama/Qwen/Mixtral, "
                             "LFM2/LFM2.5/LFM3, and Muse Glimmer");
    }
    const bool is_muse = mcfg.is_muse_glimmer();
    const std::string mp = is_muse ? "model.language_model." : "model.";

    std::vector<int32_t> tokens;
    if (Status st = load_calib_tokens(cfg, mcfg, tokens); !st) return st;

    const int64_t M = static_cast<int64_t>(tokens.size());
    const int64_t seq_len = std::min<int64_t>(static_cast<int64_t>(cfg.calib_seq_len), M);
    const int64_t H = static_cast<int64_t>(mcfg.hidden_size);
    const int64_t HQ = static_cast<int64_t>(mcfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(mcfg.num_key_value_heads);
    const int64_t D = (mcfg.head_dim > 0) ? static_cast<int64_t>(mcfg.head_dim) : (H / HQ);
    const int64_t QDIM = HQ * D;
    const int64_t KVDIM = HKV * D;
    const int64_t rot_d = (mcfg.rotary_dim > 0)
                              ? static_cast<int64_t>(mcfg.rotary_dim)
                              : ((mcfg.partial_rotary_factor > 0.0 && mcfg.partial_rotary_factor < 1.0)
                                     ? (static_cast<int64_t>(std::llround(static_cast<double>(D) * mcfg.partial_rotary_factor)) & ~int64_t(1))
                                     : D);

    ShardCache reader;
    CalibLinear lin;
    if (Status st = lin.init(cfg.device); !st) return st;

    std::fprintf(stderr, "[calibrate] start: arch=%s tokens=%lld seq_len=%lld layers=%u device=%s alpha=%.3f min_hits=%.1f\n",
                 mcfg.model_type.empty() ? "llama" : mcfg.model_type.c_str(),
                 static_cast<long long>(M), static_cast<long long>(seq_len),
                 mcfg.num_hidden_layers, lin.using_gpu() ? "gpu(gfx1201)" : "cpu",
                 cfg.alpha, cfg.min_hits);

    // 1. Embedding lookup (read only the rows we actually reference, or whole table if small).
    const std::string emb_name = mp + "embed_tokens.weight";
    const CalibTensorRef* emb_ref = find_t(emb_name);
    if (!emb_ref || emb_ref->shape.size() != 2u || emb_ref->shape[1] != H) {
        return Status::error(StatusCode::NotFound, "calibrate: missing or invalid " + emb_name);
    }
    std::vector<uint16_t> h_cur(static_cast<size_t>(M) * static_cast<size_t>(H));
    {
        std::vector<uint16_t> emb_row;
        for (int64_t m = 0; m < M; ++m) {
            const int64_t tid = tokens[static_cast<size_t>(m)];
            if (tid < 0 || tid >= emb_ref->shape[0]) {
                return Status::error(StatusCode::InvalidArg, "calibrate: token id out of embedding vocab range");
            }
            if (Status st = reader.load_bf16(*emb_ref, emb_row, tid, 1); !st) return st;
            std::memcpy(h_cur.data() + static_cast<size_t>(m) * static_cast<size_t>(H),
                        emb_row.data(), static_cast<size_t>(H) * sizeof(uint16_t));
        }
    }
    // Muse Glimmer applies a weightless RMSNorm to looked-up embeddings.
    if (is_muse) {
        std::vector<float> ones_h(static_cast<size_t>(H), 1.0f);
        rmsnorm_bf16(h_cur.data(), ones_h.data(), M, H, mcfg.rms_norm_eps, h_cur.data());
    }

    // Reusable host scratch buffers (peak = 1 layer / 1 expert).
    std::vector<uint16_t> h_norm(static_cast<size_t>(M) * static_cast<size_t>(H));
    std::vector<uint16_t> w_buf, w_buf2;
    std::vector<float> norm_w, bias_w, q_f32, k_f32, v_f32, q_norm_w, k_norm_w;
    const std::vector<float> ones_d(static_cast<size_t>(D), 1.0f);
    std::vector<uint16_t> q_bf16, k_bf16, v_bf16, attn_out, op_out, ffn_out;
    std::vector<uint16_t> g_bf16, u_bf16, z_bf16, y_bf16, r_logits;
    std::vector<uint16_t> xe_bf16;
    std::vector<int32_t> topk_ids;
    std::vector<float> topk_w, ffn_acc;

    // 2. Stream layer by layer.
    for (uint32_t l = 0; l < mcfg.num_hidden_layers; ++l) {
        const std::string p = mp + "layers." + std::to_string(l) + ".";
        const std::string op_norm_name = is_lfm2 ? (p + "operator_norm.weight") : (p + "input_layernorm.weight");
        const CalibTensorRef* op_norm_ref = find_t(op_norm_name);
        if (!op_norm_ref) {
            return Status::error(StatusCode::NotFound, "calibrate: missing " + op_norm_name);
        }
        if (Status st = reader.load_f32(*op_norm_ref, norm_w); !st) return st;
        rmsnorm_bf16(h_cur.data(), norm_w.data(), M, H, mcfg.rms_norm_eps, h_norm.data(), is_muse);

        // --- Attention or LFM2 shortconv ---
        op_out.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0u);
        const uint8_t lkind = (is_lfm2 || is_muse) ? mcfg.lfm3_layer_kind(l) : static_cast<uint8_t>(1u);
        if (is_lfm2 && lkind == 0u) {
            const std::string in_n = p + "conv.in_proj.weight";
            const std::string cv_n = p + "conv.conv.weight";
            const std::string out_n = p + "conv.out_proj.weight";
            const CalibTensorRef* in_ref = find_t(in_n);
            const CalibTensorRef* cv_ref = find_t(cv_n);
            const CalibTensorRef* out_ref = find_t(out_n);
            if (!in_ref || !cv_ref || !out_ref) {
                return Status::error(StatusCode::NotFound, "calibrate: missing LFM2 shortconv weights at layer " + std::to_string(l));
            }
            MeanSqAccum acc_in;
            acc_in.init(static_cast<size_t>(H));
            acc_in.add_bf16(h_norm.data(), static_cast<size_t>(M), static_cast<size_t>(H));
            out.smooth_by_tensor[in_n] = finalize_shared(acc_in, cfg.alpha);

            if (Status st = reader.load_bf16(*in_ref, w_buf); !st) return st;
            g_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(3 * H));
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, 3 * H, H, g_bf16.data()); !st) return st;

            std::vector<float> conv_w;
            if (Status st = reader.load_f32(*cv_ref, conv_w); !st) return st;
            // conv_w is [H, 1, K] or [H, K]
            const int64_t conv_k = static_cast<int64_t>(conv_w.size() / static_cast<size_t>(H));
            z_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
            // Causal depthwise conv1d reset at every sequence boundary of length seq_len.
            for (int64_t m = 0; m < M; ++m) {
                const int64_t seq_base = (m / seq_len) * seq_len;
                const int64_t pos = m - seq_base;
                const uint16_t* c_row = g_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(3 * H) + static_cast<size_t>(H);
                uint16_t* dst = z_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
                for (int64_t c = 0; c < H; ++c) {
                    float acc = 0.0f;
                    const float* cw = conv_w.data() + static_cast<size_t>(c) * static_cast<size_t>(conv_k);
                    for (int64_t j = 0; j < conv_k; ++j) {
                        const int64_t src_pos = pos - (conv_k - 1 - j);
                        if (src_pos < 0) continue;
                        const uint16_t* sr = g_bf16.data() + static_cast<size_t>(seq_base + src_pos) * static_cast<size_t>(3 * H);
                        const float bx = bf16_to_f32(sr[c]) * bf16_to_f32(sr[2 * H + c]);
                        acc += bx * cw[j];
                    }
                    dst[c] = f32_to_bf16_rn(bf16_to_f32(c_row[c]) * acc);
                }
            }
            MeanSqAccum acc_out;
            acc_out.init(static_cast<size_t>(H));
            acc_out.add_bf16(z_bf16.data(), static_cast<size_t>(M), static_cast<size_t>(H));
            out.smooth_by_tensor[out_n] = finalize_shared(acc_out, cfg.alpha);

            if (Status st = reader.load_bf16(*out_ref, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(z_bf16.data(), w_buf.data(), M, H, H, op_out.data()); !st) return st;
        } else {
            const std::string q_n = p + "self_attn.q_proj.weight";
            const std::string k_n = p + "self_attn.k_proj.weight";
            const std::string v_n = p + "self_attn.v_proj.weight";
            const std::string o_n = find_t(p + "self_attn.out_proj.weight")
                                        ? (p + "self_attn.out_proj.weight")
                                        : (p + "self_attn.o_proj.weight");
            const CalibTensorRef* q_ref = find_t(q_n);
            const CalibTensorRef* k_ref = find_t(k_n);
            const CalibTensorRef* v_ref = find_t(v_n);
            const CalibTensorRef* o_ref = find_t(o_n);
            if (!q_ref || !k_ref || !v_ref || !o_ref) {
                return Status::error(StatusCode::NotFound, "calibrate: missing attention weights at layer " + std::to_string(l));
            }
            const std::string gate_n = p + "self_attn.gate_proj.weight";
            const CalibTensorRef* gate_ref = find_t(gate_n);
            MeanSqAccum acc_qkv;
            acc_qkv.init(static_cast<size_t>(H));
            acc_qkv.add_bf16(h_norm.data(), static_cast<size_t>(M), static_cast<size_t>(H));
            const CalibSmoothData sd_qkv = finalize_shared(acc_qkv, cfg.alpha);
            out.smooth_by_tensor[q_n] = sd_qkv;
            out.smooth_by_tensor[k_n] = sd_qkv;
            out.smooth_by_tensor[v_n] = sd_qkv;
            if (gate_ref) out.smooth_by_tensor[gate_n] = sd_qkv;

            if (Status st = lin.upload_x(h_norm.data(), M, H); !st) return st;
            q_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(QDIM));
            k_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(KVDIM));
            v_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(KVDIM));
            if (Status st = reader.load_bf16(*q_ref, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, QDIM, H, q_bf16.data(), true); !st) return st;
            if (Status st = reader.load_bf16(*k_ref, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, KVDIM, H, k_bf16.data(), true); !st) return st;
            if (Status st = reader.load_bf16(*v_ref, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, KVDIM, H, v_bf16.data(), true); !st) return st;

            q_f32.resize(q_bf16.size());
            k_f32.resize(k_bf16.size());
            v_f32.resize(v_bf16.size());
            bf16_vec_to_f32(q_bf16.data(), q_bf16.size(), q_f32.data());
            bf16_vec_to_f32(k_bf16.data(), k_bf16.size(), k_f32.data());
            bf16_vec_to_f32(v_bf16.data(), v_bf16.size(), v_f32.data());

            const CalibTensorRef* qn_ref = find_t(p + "self_attn.q_layernorm.weight");
            if (!qn_ref) qn_ref = find_t(p + "self_attn.q_norm.weight");
            if (qn_ref) {
                if (Status st = reader.load_f32(*qn_ref, q_norm_w); !st) return st;
                rmsnorm_heads_inplace_f32(q_f32.data(), q_norm_w.data(), M, HQ, D, mcfg.rms_norm_eps);
            }
            const CalibTensorRef* kn_ref = find_t(p + "self_attn.k_layernorm.weight");
            if (!kn_ref) kn_ref = find_t(p + "self_attn.k_norm.weight");
            if (kn_ref) {
                if (Status st = reader.load_f32(*kn_ref, k_norm_w); !st) return st;
                rmsnorm_heads_inplace_f32(k_f32.data(), k_norm_w.data(), M, HKV, D, mcfg.rms_norm_eps);
            }
            const bool muse_use_rope =
                (mcfg.layer_rope_theta.size() == mcfg.num_hidden_layers) ? !mcfg.layer_is_nope(l) : (lkind == 2u);
            const bool is_slide = is_muse ? (lkind == 2u) : (is_lfm2 && lkind == 2u);
            const double theta = is_muse
                                     ? mcfg.rope_theta_for_layer(l)
                                     : ((is_slide && mcfg.rope_theta_sliding > 0.0) ? mcfg.rope_theta_sliding : mcfg.rope_theta);
            const int64_t layer_rot_d = (is_slide && mcfg.is_lfm3()) ? D : rot_d;
            if (is_muse) {
                // Weightless Q/K RMSNorm; query heads are scaled by qk_scale_factor.
                rmsnorm_heads_inplace_f32(q_f32.data(), ones_d.data(), M, HQ, D, mcfg.rms_norm_eps);
                rmsnorm_heads_inplace_f32(k_f32.data(), ones_d.data(), M, HKV, D, mcfg.rms_norm_eps);
                if (mcfg.qk_scale_factor != 1.0) {
                    const float qs = static_cast<float>(mcfg.qk_scale_factor);
                    for (float& qv : q_f32) qv *= qs;
                }
            }
            if (is_muse ? muse_use_rope : !mcfg.no_rope) {
                apply_rope_neox_f32(q_f32.data(), M, HQ, D, layer_rot_d, seq_len, theta);
                apply_rope_neox_f32(k_f32.data(), M, HKV, D, layer_rot_d, seq_len, theta);
            }
            attn_out.resize(static_cast<size_t>(M) * static_cast<size_t>(QDIM));
            causal_gqa_sdpa_bf16_out(q_f32.data(), k_f32.data(), v_f32.data(),
                                     M, HQ, HKV, D, seq_len,
                                     is_slide ? static_cast<int64_t>(mcfg.sliding_window_size) : 0,
                                     attn_out.data());

            if (gate_ref) {
                if (is_muse) {
                    // Muse Glimmer: full-width elementwise sigmoid gate over attention output.
                    if (gate_ref->shape.size() != 2u || gate_ref->shape[0] != QDIM || gate_ref->shape[1] != H) {
                        return Status::error(StatusCode::VerifyFailed,
                                             "calibrate: self_attn.gate_proj.weight must be [HQ*D, H] at layer " +
                                                 std::to_string(l));
                    }
                    if (Status st = reader.load_bf16(*gate_ref, w_buf); !st) return st;
                    g_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(QDIM));
                    if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, QDIM, H, g_bf16.data(), true); !st) return st;
                    for (size_t i = 0; i < attn_out.size(); ++i) {
                        const float gv = bf16_to_f32(g_bf16[i]);
                        const float sig = 1.0f / (1.0f + std::exp(-gv));
                        attn_out[i] = f32_to_bf16_rn(bf16_to_f32(attn_out[i]) * sig);
                    }
                } else {
                    if (gate_ref->shape.size() != 2u || gate_ref->shape[0] != HQ || gate_ref->shape[1] != H) {
                        return Status::error(StatusCode::VerifyFailed,
                                             "calibrate: self_attn.gate_proj.weight must be [HQ, H] at layer " + std::to_string(l));
                    }
                    if (Status st = reader.load_bf16(*gate_ref, w_buf); !st) return st;
                    g_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(HQ));
                    if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, HQ, H, g_bf16.data(), true); !st) return st;
                    for (int64_t m = 0; m < M; ++m) {
                        const uint16_t* gm = g_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(HQ);
                        uint16_t* om = attn_out.data() + static_cast<size_t>(m) * static_cast<size_t>(QDIM);
                        for (int64_t h = 0; h < HQ; ++h) {
                            const float gv = bf16_to_f32(gm[h]);
                            const float sig = 1.0f / (1.0f + std::exp(-gv));
                            uint16_t* oh = om + static_cast<size_t>(h) * static_cast<size_t>(D);
                            for (int64_t d = 0; d < D; ++d) {
                                oh[d] = f32_to_bf16_rn(bf16_to_f32(oh[d]) * sig);
                            }
                        }
                    }
                }
            }

            MeanSqAccum acc_o;
            acc_o.init(static_cast<size_t>(QDIM));
            acc_o.add_bf16(attn_out.data(), static_cast<size_t>(M), static_cast<size_t>(QDIM));
            out.smooth_by_tensor[o_n] = finalize_shared(acc_o, cfg.alpha);

            if (Status st = reader.load_bf16(*o_ref, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(attn_out.data(), w_buf.data(), M, H, QDIM, op_out.data()); !st) return st;
        }
        if (is_muse) {
            const std::string pan = p + "post_attention_layernorm.weight";
            const CalibTensorRef* pn = find_t(pan);
            if (!pn) return Status::error(StatusCode::NotFound, "calibrate: missing " + pan);
            if (Status st = reader.load_f32(*pn, norm_w); !st) return st;
            rmsnorm_bf16(op_out.data(), norm_w.data(), M, H, mcfg.post_norm_eps, op_out.data(), true);
        } else if (mcfg.use_sandwich_norm) {
            if (const CalibTensorRef* pn = find_t(p + "post_operator_norm.weight")) {
                if (Status st = reader.load_f32(*pn, norm_w); !st) return st;
                rmsnorm_bf16(op_out.data(), norm_w.data(), M, H, mcfg.rms_norm_eps, op_out.data());
            }
        }
        for (size_t i = 0; i < h_cur.size(); ++i) {
            h_cur[i] = f32_to_bf16_rn(bf16_to_f32(h_cur[i]) + bf16_to_f32(op_out[i]));
        }

        // --- FFN (dense or MoE) ---
        const std::string ffn_norm_name = is_muse ? (p + "pre_feedforward_layernorm.weight")
                                                  : (is_lfm2 ? (p + "ffn_norm.weight")
                                                             : (p + "post_attention_layernorm.weight"));
        const CalibTensorRef* ffn_norm_ref = find_t(ffn_norm_name);
        if (!ffn_norm_ref) {
            return Status::error(StatusCode::NotFound, "calibrate: missing " + ffn_norm_name);
        }
        if (Status st = reader.load_f32(*ffn_norm_ref, norm_w); !st) return st;
        rmsnorm_bf16(h_cur.data(), norm_w.data(), M, H, mcfg.rms_norm_eps, h_norm.data(), is_muse);

        const std::string ffn_pref = is_lfm2 ? (p + "feed_forward.") : (p + "mlp.");
        const std::string router_name = ffn_pref + "gate.weight";
        const CalibTensorRef* router_ref = find_t(router_name);
        ffn_out.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0u);

        if (router_ref != nullptr) {
            const int64_t E = router_ref->shape[0];
            const int64_t top_k = mcfg.num_experts_per_tok > 0 ? static_cast<int64_t>(mcfg.num_experts_per_tok) : 1;
            const std::string bias_name = is_lfm2 ? (ffn_pref + "expert_bias") : (ffn_pref + "gate.e_score_correction_bias");
            const CalibTensorRef* bias_ref = find_t(bias_name);
            bias_w.clear();
            if (bias_ref) {
                if (Status st = reader.load_f32(*bias_ref, bias_w); !st) return st;
            }
            if (Status st = reader.load_bf16(*router_ref, w_buf); !st) return st;
            r_logits.resize(static_cast<size_t>(M) * static_cast<size_t>(E));
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, E, H, r_logits.data()); !st) return st;
            const std::string score_fn = mcfg.router_score_fn.empty()
                                             ? ((bias_ref || mcfg.use_expert_bias) ? "sigmoid" : "softmax")
                                             : mcfg.router_score_fn;
            route_topk(r_logits.data(), bias_w.empty() ? nullptr : bias_w.data(),
                       M, E, top_k, score_fn, mcfg.norm_topk_prob, mcfg.routed_scaling_factor,
                       topk_ids, topk_w);

            // Group (token, weight) pairs by routed expert id so each expert is loaded once.
            std::vector<std::vector<std::pair<int64_t, float>>> buckets(static_cast<size_t>(E));
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t t = 0; t < top_k; ++t) {
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(t);
                    const int32_t eid = topk_ids[idx];
                    if (eid >= 0 && eid < E) buckets[static_cast<size_t>(eid)].emplace_back(m, topk_w[idx]);
                }
            }

            const std::string w1_suf = is_lfm2 ? "w1.weight" : "gate_proj.weight";
            const std::string w3_suf = is_lfm2 ? "w3.weight" : "up_proj.weight";
            const std::string w2_suf = is_lfm2 ? "w2.weight" : "down_proj.weight";
            const std::string w1_canon = ffn_pref + "experts." + w1_suf;
            const std::string w3_canon = ffn_pref + "experts." + w3_suf;
            const std::string w2_canon = ffn_pref + "experts." + w2_suf;

            const CalibTensorRef* w1_stacked = find_t(w1_canon);
            const CalibTensorRef* w3_stacked = find_t(w3_canon);
            const CalibTensorRef* w2_stacked = find_t(w2_canon);
            const bool stacked_src = (w1_stacked && w1_stacked->shape.size() == 3u &&
                                      w3_stacked && w3_stacked->shape.size() == 3u &&
                                      w2_stacked && w2_stacked->shape.size() == 3u);

            int64_t I = 0;
            if (stacked_src) {
                I = w1_stacked->shape[1];
            } else {
                const CalibTensorRef* e0 = find_t(ffn_pref + "experts.0." + w1_suf);
                if (!e0 || e0->shape.size() != 2u) {
                    return Status::error(StatusCode::NotFound, "calibrate: missing MoE expert weights at layer " + std::to_string(l));
                }
                I = e0->shape[0];
            }

            // Shared rank-1 smooth for W1/W3 (from layer FFN norm output).
            MeanSqAccum acc_w13;
            acc_w13.init(static_cast<size_t>(H));
            acc_w13.add_bf16(h_norm.data(), static_cast<size_t>(M), static_cast<size_t>(H));
            const CalibSmoothData sd_w13 = finalize_shared(acc_w13, cfg.alpha);
            out.smooth_by_tensor[w1_canon] = sd_w13;
            out.smooth_by_tensor[w3_canon] = sd_w13;

            std::vector<MeanSqAccum> acc_w2(static_cast<size_t>(E));
            for (int64_t e = 0; e < E; ++e) acc_w2[static_cast<size_t>(e)].init(static_cast<size_t>(I));

            ffn_acc.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
            for (int64_t e = 0; e < E; ++e) {
                const auto& bkt = buckets[static_cast<size_t>(e)];
                if (bkt.empty()) continue; // Skip 0-hit experts completely.
                const int64_t Me = static_cast<int64_t>(bkt.size());
                xe_bf16.resize(static_cast<size_t>(Me) * static_cast<size_t>(H));
                for (int64_t r = 0; r < Me; ++r) {
                    std::memcpy(xe_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(H),
                                h_norm.data() + static_cast<size_t>(bkt[static_cast<size_t>(r)].first) * static_cast<size_t>(H),
                                static_cast<size_t>(H) * sizeof(uint16_t));
                }

                if (stacked_src) {
                    if (Status st = reader.load_bf16(*w1_stacked, w_buf, e, 1); !st) return st;
                    if (Status st = reader.load_bf16(*w3_stacked, w_buf2, e, 1); !st) return st;
                } else {
                    const std::string ep = ffn_pref + "experts." + std::to_string(e) + ".";
                    const CalibTensorRef* rw1 = find_t(ep + w1_suf);
                    const CalibTensorRef* rw3 = find_t(ep + w3_suf);
                    if (!rw1 || !rw3) {
                        return Status::error(StatusCode::NotFound, "calibrate: missing expert w1/w3 at " + ep);
                    }
                    if (Status st = reader.load_bf16(*rw1, w_buf); !st) return st;
                    if (Status st = reader.load_bf16(*rw3, w_buf2); !st) return st;
                }

                g_bf16.resize(static_cast<size_t>(Me) * static_cast<size_t>(I));
                u_bf16.resize(static_cast<size_t>(Me) * static_cast<size_t>(I));
                z_bf16.resize(static_cast<size_t>(Me) * static_cast<size_t>(I));
                if (Status st = lin.upload_x(xe_bf16.data(), Me, H); !st) return st;
                if (Status st = lin.linear_bf16(xe_bf16.data(), w_buf.data(), Me, I, H, g_bf16.data(), true); !st) return st;
                if (Status st = lin.linear_bf16(xe_bf16.data(), w_buf2.data(), Me, I, H, u_bf16.data(), true); !st) return st;

                const size_t nzi = static_cast<size_t>(Me) * static_cast<size_t>(I);
                for (size_t i = 0; i < nzi; ++i) {
                    const float gv = bf16_to_f32(g_bf16[i]);
                    const float uv = bf16_to_f32(u_bf16[i]);
                    const float silu = gv / (1.0f + std::exp(-gv));
                    z_bf16[i] = f32_to_bf16_rn(silu * uv);
                }
                acc_w2[static_cast<size_t>(e)].add_bf16(z_bf16.data(), static_cast<size_t>(Me), static_cast<size_t>(I));

                if (stacked_src) {
                    if (Status st = reader.load_bf16(*w2_stacked, w_buf, e, 1); !st) return st;
                } else {
                    const std::string ep = ffn_pref + "experts." + std::to_string(e) + ".";
                    const CalibTensorRef* rw2 = find_t(ep + w2_suf);
                    if (!rw2) return Status::error(StatusCode::NotFound, "calibrate: missing expert w2 at " + ep);
                    if (Status st = reader.load_bf16(*rw2, w_buf); !st) return st;
                }
                y_bf16.resize(static_cast<size_t>(Me) * static_cast<size_t>(H));
                if (Status st = lin.linear_bf16(z_bf16.data(), w_buf.data(), Me, H, I, y_bf16.data()); !st) return st;
                for (int64_t r = 0; r < Me; ++r) {
                    const int64_t tok_idx = bkt[static_cast<size_t>(r)].first;
                    const float rw = bkt[static_cast<size_t>(r)].second;
                    float* dst = ffn_acc.data() + static_cast<size_t>(tok_idx) * static_cast<size_t>(H);
                    const uint16_t* src = y_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
                    for (int64_t c = 0; c < H; ++c) dst[c] += rw * bf16_to_f32(src[c]);
                }
            }
            out.smooth_by_tensor[w2_canon] = finalize_per_expert(acc_w2, static_cast<size_t>(I), cfg.alpha, cfg.min_hits);

            // Optional shared expert (Llama/Qwen style).
            if (!is_lfm2) {
                const std::string sg_n = p + "mlp.shared_expert.gate_proj.weight";
                const std::string su_n = p + "mlp.shared_expert.up_proj.weight";
                const std::string sd_n = p + "mlp.shared_expert.down_proj.weight";
                const CalibTensorRef* sgr = find_t(sg_n);
                const CalibTensorRef* sur = find_t(su_n);
                const CalibTensorRef* sdr = find_t(sd_n);
                if (sgr && sur && sdr) {
                    const int64_t SI = sgr->shape[0];
                    out.smooth_by_tensor[sg_n] = sd_w13;
                    out.smooth_by_tensor[su_n] = sd_w13;
                    if (Status st = reader.load_bf16(*sgr, w_buf); !st) return st;
                    if (Status st = reader.load_bf16(*sur, w_buf2); !st) return st;
                    g_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(SI));
                    u_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(SI));
                    z_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(SI));
                    if (Status st = lin.upload_x(h_norm.data(), M, H); !st) return st;
                    if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, SI, H, g_bf16.data(), true); !st) return st;
                    if (Status st = lin.linear_bf16(h_norm.data(), w_buf2.data(), M, SI, H, u_bf16.data(), true); !st) return st;
                    for (size_t i = 0; i < z_bf16.size(); ++i) {
                        const float gv = bf16_to_f32(g_bf16[i]);
                        z_bf16[i] = f32_to_bf16_rn((gv / (1.0f + std::exp(-gv))) * bf16_to_f32(u_bf16[i]));
                    }
                    MeanSqAccum acc_sd;
                    acc_sd.init(static_cast<size_t>(SI));
                    acc_sd.add_bf16(z_bf16.data(), static_cast<size_t>(M), static_cast<size_t>(SI));
                    out.smooth_by_tensor[sd_n] = finalize_shared(acc_sd, cfg.alpha);
                    if (Status st = reader.load_bf16(*sdr, w_buf); !st) return st;
                    y_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
                    if (Status st = lin.linear_bf16(z_bf16.data(), w_buf.data(), M, H, SI, y_bf16.data()); !st) return st;
                    for (size_t i = 0; i < ffn_acc.size(); ++i) ffn_acc[i] += bf16_to_f32(y_bf16[i]);
                }
            }
            f32_vec_to_bf16(ffn_acc.data(), ffn_acc.size(), ffn_out.data());
        } else {
            // Dense MLP
            const std::string g_n = ffn_pref + (is_lfm2 ? "w1.weight" : "gate_proj.weight");
            const std::string u_n = ffn_pref + (is_lfm2 ? "w3.weight" : "up_proj.weight");
            const std::string d_n = ffn_pref + (is_lfm2 ? "w2.weight" : "down_proj.weight");
            const CalibTensorRef* gr = find_t(g_n);
            const CalibTensorRef* ur = find_t(u_n);
            const CalibTensorRef* dr = find_t(d_n);
            if (!gr || !ur || !dr) {
                return Status::error(StatusCode::NotFound, "calibrate: missing dense MLP weights at layer " + std::to_string(l));
            }
            const int64_t I = gr->shape[0];
            MeanSqAccum acc_gu;
            acc_gu.init(static_cast<size_t>(H));
            acc_gu.add_bf16(h_norm.data(), static_cast<size_t>(M), static_cast<size_t>(H));
            const CalibSmoothData sd_gu = finalize_shared(acc_gu, cfg.alpha);
            out.smooth_by_tensor[g_n] = sd_gu;
            out.smooth_by_tensor[u_n] = sd_gu;

            g_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(I));
            u_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(I));
            z_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(I));
            if (Status st = lin.upload_x(h_norm.data(), M, H); !st) return st;
            if (Status st = reader.load_bf16(*gr, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, I, H, g_bf16.data(), true); !st) return st;
            if (Status st = reader.load_bf16(*ur, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(h_norm.data(), w_buf.data(), M, I, H, u_bf16.data(), true); !st) return st;

            for (size_t i = 0; i < z_bf16.size(); ++i) {
                const float gv = bf16_to_f32(g_bf16[i]);
                z_bf16[i] = f32_to_bf16_rn((gv / (1.0f + std::exp(-gv))) * bf16_to_f32(u_bf16[i]));
            }
            MeanSqAccum acc_d;
            acc_d.init(static_cast<size_t>(I));
            acc_d.add_bf16(z_bf16.data(), static_cast<size_t>(M), static_cast<size_t>(I));
            out.smooth_by_tensor[d_n] = finalize_shared(acc_d, cfg.alpha);

            if (Status st = reader.load_bf16(*dr, w_buf); !st) return st;
            if (Status st = lin.linear_bf16(z_bf16.data(), w_buf.data(), M, H, I, ffn_out.data()); !st) return st;
        }

        if (is_muse) {
            const std::string pfn = p + "post_feedforward_layernorm.weight";
            const CalibTensorRef* pn = find_t(pfn);
            if (!pn) return Status::error(StatusCode::NotFound, "calibrate: missing " + pfn);
            if (Status st = reader.load_f32(*pn, norm_w); !st) return st;
            rmsnorm_bf16(ffn_out.data(), norm_w.data(), M, H, mcfg.post_norm_eps, ffn_out.data(), true);
        } else if (mcfg.use_sandwich_norm) {
            if (const CalibTensorRef* pn = find_t(p + "post_ffn_norm.weight")) {
                if (Status st = reader.load_f32(*pn, norm_w); !st) return st;
                rmsnorm_bf16(ffn_out.data(), norm_w.data(), M, H, mcfg.rms_norm_eps, ffn_out.data());
            }
        }
        for (size_t i = 0; i < h_cur.size(); ++i) {
            h_cur[i] = f32_to_bf16_rn(bf16_to_f32(h_cur[i]) + bf16_to_f32(ffn_out[i]));
        }
        out.layers_processed = static_cast<size_t>(l + 1u);
    }

    out.tokens_processed = static_cast<size_t>(M);
    out.used_gpu = lin.using_gpu();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (!cfg.out_dir.empty()) {
        if (Status st = write_calib_outputs(cfg, out); !st) return st;
    }
    std::fprintf(stderr, "[calibrate] done: %zu tensors calibrated (%zu tokens, %zu layers, %s) in %.1f ms\n",
                 out.smooth_by_tensor.size(), out.tokens_processed, out.layers_processed,
                 out.used_gpu ? "gpu" : "cpu", out.elapsed_ms);
    return Status::ok();
}

} // namespace loom
