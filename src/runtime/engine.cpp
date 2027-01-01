#include "loom/engine.hpp"
#include "loom/lfm3_vision.hpp"
#include "loom/lfm3_audio.hpp"
#include "loom/lfm3_audio_out.hpp"
#include "loom/expert_tier.hpp"
#include "loom/graph.hpp"
#include "loom/kv_cache.hpp"
#include "loom/loom_container.hpp"
#include "loom/opset.hpp"
#include "loom/registry.hpp"
#include "loom/sampler.hpp"
#include "loom/tokenizer.hpp"
#include "loom/weight_store.hpp"
#include "register_kernels_gfx1201.hpp"
#include "flydsl_act_rwht_quant_a8_pt_bf16.h"
#include "flydsl_moe_align_sort_int32.h"
#include "flydsl_inkling_moe_i8_w13_silu_wmma_bf16.h"
#include "flydsl_inkling_moe_i8_w2_acc_bf16.h"
#include "flydsl_inkling_moe_i8_w2_wmma_bf16.h"
#include "flydsl_moe_weighted_reduce_bf16.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <tuple>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace loom;

namespace {

constexpr uint32_t kZayaStateW = 16u;

bool lloyd3nz_i8_path_enabled() {
    const char* e = std::getenv("LOOM_LLOYD3NZ_I8");
    if (!e || e[0] == '\0') return true;
    return !(e[0] == '0' && e[1] == '\0');
}

struct SingleForwardConfig {
    int64_t block_size = 16;
    int64_t draft_steps = 7;
    int64_t markov_rank = 256;
    int64_t mask_token_id = 4;
    double temperature_scale = 0.6;
};

int select_hip_device(const std::string& target_arch, int explicit_idx, std::string& out_name, std::string& out_arch) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return -1;
    if (explicit_idx >= 0 && explicit_idx < count) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, explicit_idx) == hipSuccess) {
            out_name = prop.name;
            out_arch = prop.gcnArchName;
            return explicit_idx;
        }
    }
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            std::string arch(prop.gcnArchName);
            if (arch.rfind(target_arch, 0) == 0) {
                out_name = prop.name;
                out_arch = prop.gcnArchName;
                return i;
            }
        }
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
        out_name = prop.name;
        out_arch = prop.gcnArchName;
    }
    return 0;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "[loom_engine] HIP error in %s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

bool is_eos(int32_t id, const std::vector<int32_t>& eos_ids) {
    return std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
}

void build_rope_tables_bf16(uint32_t max_seq, uint32_t head_dim, double theta,
                            std::vector<uint16_t>& cos_out, std::vector<uint16_t>& sin_out) {
    const uint32_t half_d = head_dim / 2u;
    cos_out.resize(static_cast<size_t>(max_seq) * half_d);
    sin_out.resize(static_cast<size_t>(max_seq) * half_d);
    std::vector<double> inv_freq(half_d);
    for (uint32_t i = 0; i < half_d; ++i) {
        const double exp_v = static_cast<double>(2u * i) / static_cast<double>(head_dim);
        inv_freq[i] = 1.0 / std::pow(theta, exp_v);
    }
    for (uint32_t p = 0; p < max_seq; ++p) {
        const size_t base = static_cast<size_t>(p) * half_d;
        for (uint32_t i = 0; i < half_d; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            cos_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            sin_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

void build_rope_tables_lfm3(uint32_t max_seq, uint32_t head_dim, double theta, double partial_factor,
                            std::vector<uint16_t>& cos_out, std::vector<uint16_t>& sin_out) {
    const uint32_t half_d = head_dim / 2u;
    uint32_t active_pairs = static_cast<uint32_t>(std::floor(std::max(0.0, std::min(1.0, partial_factor)) *
                                                    static_cast<double>(head_dim))) / 2u;
    if (active_pairs > half_d) active_pairs = half_d;
    cos_out.resize(static_cast<size_t>(max_seq) * half_d);
    sin_out.resize(static_cast<size_t>(max_seq) * half_d);
    std::vector<double> inv_freq(half_d, 0.0);
    for (uint32_t i = 0; i < active_pairs; ++i) {
        const double exp_v = static_cast<double>(2u * i) / static_cast<double>(head_dim);
        inv_freq[i] = 1.0 / std::pow(theta, exp_v);
    }
    for (uint32_t p = 0; p < max_seq; ++p) {
        const size_t base = static_cast<size_t>(p) * half_d;
        for (uint32_t i = 0; i < half_d; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            cos_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            sin_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

void build_rope_tables_bf16_partial(uint32_t max_seq, uint32_t rotary_dim, double theta,
                                     std::vector<uint16_t>& cos_out, std::vector<uint16_t>& sin_out) {
    const uint32_t half_r = rotary_dim / 2u;
    cos_out.resize(static_cast<size_t>(max_seq) * rotary_dim);
    sin_out.resize(static_cast<size_t>(max_seq) * rotary_dim);
    std::vector<double> inv_freq(half_r);
    for (uint32_t i = 0; i < half_r; ++i) {
        const double exp_v = static_cast<double>(2u * i) / static_cast<double>(rotary_dim);
        inv_freq[i] = 1.0 / std::pow(theta, exp_v);
    }
    for (uint32_t p = 0; p < max_seq; ++p) {
        const size_t base = static_cast<size_t>(p) * rotary_dim;
        for (uint32_t i = 0; i < rotary_dim; ++i) {
            const uint32_t fi = i % half_r;
            const double ang = static_cast<double>(p) * inv_freq[fi];
            cos_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            sin_out[base + i] = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
        }
    }
}

struct InputBind {
    uint32_t idx = 0;
    void* ptr = nullptr;
};

std::string choose_lm_head_weight_name(const ModelConfig& cfg, const WeightStore& weights) {
    if (cfg.is_inkling2_loop() && weights.find("model.llm.unembed.weight")) return "model.llm.unembed.weight";
    if (weights.find("lm_head.weight")) return "lm_head.weight";
    return cfg.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
}

// Shared activation-quantization cache for mixed-precision routed experts
// (gate/up projections of one layer often share the same activation and
// rotating seed/config, so quantize once per (x, kind, rot, seed, group)).
struct MixedMoeCtx {
    GraphBuilder& gb;
    const WeightStore& weights;
    const LoomContainer* loom_c;
    int32_t act_group_override;
    std::map<std::tuple<uint32_t, int, int64_t, int64_t, int64_t, int64_t, std::string>, std::vector<uint32_t>> shared_quant;

    MixedMoeCtx(GraphBuilder& g, const WeightStore& w, const LoomContainer* c, int32_t ag)
        : gb(g), weights(w), loom_c(c), act_group_override(ag) {}
};

// Pre-quantized activation produced by a fused neighbor kernel (rmsnorm_quant_out /
// silu_mul_quant_out) for a specific expert weight quantization config.
struct MixedMoePreQuant {
    int kind = 0;  // 8 = INT8 (rot only), 4 = INT4 (wg/ag/rot)
    int64_t wg = 0, ag = 0, rb = 0, seed = 1337;
    uint32_t xq = kInvalidId, xs = kInvalidId, xsum = kInvalidId;
};

// Emits one top-k routed expert projection ([M, top_k, N] BF16 output) whose
// stacked 3D weight tensor may be dense BF16, per-channel INT8, groupwise
// INT4, or LLOYD3NZ, independent of the sibling projections. `x_is_slots`
// selects between a shared [M, K] activation (gate/up) and a per-slot
// [M, top_k, K] activation (down).
Status emit_mixed_moe_projection(
    MixedMoeCtx& ctx,
    bool x_is_slots,
    int64_t M,
    int64_t top_k,
    uint32_t x_tid,
    uint32_t topk_ids,
    const std::string& wname,
    const std::function<Status(const std::string&, uint32_t&)>& bind_w,
    uint32_t& out_tid,
    uint32_t sorted_slot = kInvalidId,
    uint32_t expert_offsets = kInvalidId,
    const MixedMoePreQuant* pre = nullptr) {
    GraphBuilder& gb = ctx.gb;
    const bool grouped = (sorted_slot != kInvalidId && expert_offsets != kInvalidId);
    const WeightTensor* wt = ctx.weights.find(wname);
    if (!wt) return Status::error(StatusCode::NotFound, "missing MoE expert weight: " + wname);
    if (wt->desc.rank != 3 || wt->desc.dims[0] <= 0 || wt->desc.dims[1] <= 0 || wt->desc.dims[2] <= 0) {
        return Status::error(StatusCode::VerifyFailed, "mixed-precision MoE requires stacked 3D expert weights: " + wname);
    }
    const int64_t E = wt->desc.dims[0];
    const int64_t N = wt->desc.dims[1];
    const int64_t K = wt->desc.dims[2];
    const DType dt = wt->desc.dtype;

    if (dt == DType::BF16) {
        if (wt->desc.layout != LayoutKind::DenseContiguous) {
            return Status::error(StatusCode::Unsupported, "mixed-precision MoE BF16 expert weight must be dense: " + wname);
        }
        uint32_t w_tid = 0;
        if (Status st = bind_w(wname, w_tid); !st) return st;
        AttrMap a;
        a.set("per_slot", x_is_slots);
        std::vector<uint32_t> ins = {x_tid, w_tid, topk_ids};
        if (grouped) { ins.push_back(sorted_slot); ins.push_back(expert_offsets); }
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "moe_lin_bf16", ins, 1, a, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    }

    if (dt != DType::INT8 && dt != DType::INT4_SYM_G && dt != DType::LLOYD3NZ) {
        return Status::error(StatusCode::Unsupported,
                             "mixed-precision MoE expert weight dtype must be BF16, INT8, INT4, or LLOYD3NZ: " + wname);
    }
    if (!ctx.loom_c) {
        return Status::error(StatusCode::VerifyFailed, "quantized MoE expert weight requires .loom QMET metadata: " + wname);
    }
    const LoomQuantEntry* qe = ctx.loom_c->find_quant_for_tensor(wname);
    if (!qe || qe->scale_tensor.empty()) {
        return Status::error(StatusCode::VerifyFailed, "missing QMET entry for MoE expert weight: " + wname);
    }
    const WeightTensor* ws_wt = ctx.weights.find(qe->scale_tensor);
    if (!ws_wt) return Status::error(StatusCode::NotFound, "missing MoE expert scale tensor: " + qe->scale_tensor);
    const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
    const int64_t seed = static_cast<int64_t>(qe->rot_seed);

    if (dt == DType::INT8) {
        if (wt->desc.layout != LayoutKind::DenseContiguous) {
            return Status::error(StatusCode::Unsupported, "INT8 MoE expert weight must be dense: " + wname);
        }
        if (rb != 0 && rb != 128) {
            return Status::error(StatusCode::Unsupported, "INT8 MoE expert weight rot_block must be 0 or 128: " + wname);
        }
        if ((K % 128) != 0) {
            return Status::error(StatusCode::Unsupported, "INT8 MoE expert linear requires K % 128 == 0: " + wname);
        }
        if (ws_wt->desc.dtype != DType::FP16 || ws_wt->desc.rank != 2 ||
            ws_wt->desc.dims[0] != E || ws_wt->desc.dims[1] != N) {
            return Status::error(StatusCode::VerifyFailed,
                                 "INT8 MoE expert scales must be FP16 [E, N]: " + qe->scale_tensor);
        }
        uint32_t xq = 0, xs = 0;
        const auto key = std::make_tuple(x_tid, 8, rb, seed, int64_t{0}, int64_t{0}, std::string{});
        if (pre && pre->kind == 8 && pre->rb == rb && pre->seed == seed &&
            pre->xq != kInvalidId && pre->xs != kInvalidId) {
            xq = pre->xq;
            xs = pre->xs;
            if (!x_is_slots) ctx.shared_quant.emplace(key, std::vector<uint32_t>{xq, xs});
        }
        if (!x_is_slots) {
            auto it = ctx.shared_quant.find(key);
            if (it != ctx.shared_quant.end()) {
                xq = it->second[0];
                xs = it->second[1];
            }
        }
        if (xq == 0) {
            uint32_t x2d = x_tid;
            if (x_is_slots) {
                AttrMap ra;
                ra.set("shape", std::vector<int64_t>{M * top_k, K});
                std::vector<uint32_t> ro;
                if (Status st = gb.add_node("core", "reshape", {x_tid}, 1, ra, {}, ro); !st) return st;
                x2d = ro[0];
            }
            AttrMap qa;
            qa.set("rot_block", rb);
            qa.set("rot_seed", seed);
            std::vector<uint32_t> qo;
            if (Status st = gb.add_node("core", "act_rwht_quant_a8_pt", {x2d}, 2, qa, {}, qo); !st) return st;
            xq = qo[0];
            xs = qo[1];
            if (!x_is_slots) ctx.shared_quant.emplace(key, qo);
        }
        uint32_t w_tid = 0, ws_tid = 0;
        if (Status st = bind_w(wname, w_tid); !st) return st;
        if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
        AttrMap a;
        a.set("per_slot", x_is_slots);
        std::vector<uint32_t> ins = {xq, xs, w_tid, ws_tid, topk_ids};
        if (grouped) { ins.push_back(sorted_slot); ins.push_back(expert_offsets); }
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "moe_lin_i8_preq", ins, 1, a, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    }

    if (dt == DType::LLOYD3NZ) {
        if (wt->desc.layout != LayoutKind::PackedLloyd3NZK) {
            return Status::error(StatusCode::Unsupported, "LLOYD3NZ MoE expert weight must use PackedLloyd3NZK layout: " + wname);
        }
        if (qe->codebook_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing LLOYD3NZ codebook_tensor in QMET for: " + wname);
        }
        const WeightTensor* cb_wt = ctx.weights.find(qe->codebook_tensor);
        if (!cb_wt) {
            return Status::error(StatusCode::NotFound, "missing LLOYD3NZ MoE expert codebook tensor: " + qe->codebook_tensor);
        }
        const int64_t g = static_cast<int64_t>(qe->group_size);
        if (g != 32 && g != 64) {
            return Status::error(StatusCode::Unsupported, "LLOYD3NZ MoE expert group_size must be 32 or 64: " + wname);
        }
        if ((K % g) != 0) {
            return Status::error(StatusCode::Unsupported, "LLOYD3NZ MoE expert requires K % group_size == 0: " + wname);
        }
        if (rb != 0 && rb != 128) {
            return Status::error(StatusCode::Unsupported, "LLOYD3NZ MoE expert rot_block must be 0 or 128: " + wname);
        }
        if (rb == 128 && (K % 128) != 0) {
            return Status::error(StatusCode::Unsupported, "LLOYD3NZ MoE expert rot_block=128 requires K % 128 == 0: " + wname);
        }
        if (ws_wt->desc.dtype != DType::FP8_E4M3 || ws_wt->desc.rank != 3 ||
            ws_wt->desc.dims[0] != E || ws_wt->desc.dims[1] != N || ws_wt->desc.dims[2] != K / g) {
            return Status::error(StatusCode::VerifyFailed,
                                 "LLOYD3NZ MoE expert scales must be FP8_E4M3 [E, N, K/group_size]: " + qe->scale_tensor);
        }
        if (cb_wt->desc.dtype != DType::FP32 || cb_wt->desc.rank != 2 ||
            cb_wt->desc.dims[0] != E || cb_wt->desc.dims[1] != 4) {
            return Status::error(StatusCode::VerifyFailed,
                                 "LLOYD3NZ MoE expert codebook must be FP32 [E, 4]: " + qe->codebook_tensor);
        }
        int sm_rank = 0;
        if (!qe->smooth_tensor.empty()) {
            const WeightTensor* sm_wt = ctx.weights.find(qe->smooth_tensor);
            if (!sm_wt) {
                return Status::error(StatusCode::NotFound, "missing LLOYD3NZ MoE expert smooth tensor: " + qe->smooth_tensor);
            }
            if (sm_wt->desc.dtype != DType::FP16 ||
                !((sm_wt->desc.rank == 1 && sm_wt->desc.dims[0] == K) ||
                  (sm_wt->desc.rank == 2 && sm_wt->desc.dims[0] == E && sm_wt->desc.dims[1] == K))) {
                return Status::error(StatusCode::VerifyFailed,
                                     "LLOYD3NZ MoE expert smooth must be FP16 [K] or [E, K]: " + qe->smooth_tensor);
            }
            sm_rank = static_cast<int>(sm_wt->desc.rank);
            if (!x_is_slots && sm_rank == 2) {
                return Status::error(StatusCode::Unsupported,
                                     "LLOYD3NZ MoE gate/up smooth must be shared rank-1 FP16 [K]: " + qe->smooth_tensor);
            }
        }
        uint32_t xp = x_tid;
        if (rb != 0 || sm_rank != 0) {
            if (!x_is_slots) {
                const auto key = std::make_tuple(x_tid, 3, rb, seed, int64_t{0}, int64_t{0}, qe->smooth_tensor);
                auto it = ctx.shared_quant.find(key);
                if (it != ctx.shared_quant.end()) {
                    xp = it->second[0];
                } else {
                    std::vector<uint32_t> p_ins = {x_tid};
                    if (sm_rank == 1) {
                        uint32_t sm_tid = 0;
                        if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                        p_ins.push_back(sm_tid);
                    }
                    AttrMap pa;
                    pa.set("rot_block", rb);
                    pa.set("rot_seed", seed);
                    std::vector<uint32_t> po;
                    if (Status st = gb.add_node("core", "lloyd3nz_act_prep", p_ins, 1, pa, {}, po); !st) return st;
                    xp = po[0];
                    ctx.shared_quant.emplace(key, po);
                }
            } else {
                std::vector<uint32_t> p_ins = {x_tid};
                if (sm_rank > 0) {
                    uint32_t sm_tid = 0;
                    if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                    p_ins.push_back(sm_tid);
                    if (sm_rank == 2) p_ins.push_back(topk_ids);
                }
                AttrMap pa;
                pa.set("rot_block", rb);
                pa.set("rot_seed", seed);
                std::vector<uint32_t> po;
                if (Status st = gb.add_node("core", "lloyd3nz_moe_act_prep", p_ins, 1, pa, {}, po); !st) return st;
                xp = po[0];
            }
        }
        uint32_t w_tid = 0, ws_tid = 0, cb_tid = 0;
        if (Status st = bind_w(wname, w_tid); !st) return st;
        if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
        if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
        AttrMap a;
        a.set("group_size", g);
        a.set("per_slot", x_is_slots);
        std::vector<uint32_t> o;
        if (grouped && (N % 128) == 0 && (K % 128) == 0) {
            if (Status st = gb.add_node("core", "lloyd3nz_moe_w2_grouped",
                    {xp, topk_ids, sorted_slot, expert_offsets, w_tid, ws_tid, cb_tid}, 1, a, {}, o); !st) return st;
        } else if (Status st = gb.add_node("core", "lloyd3nz_moe_w2", {xp, topk_ids, w_tid, ws_tid, cb_tid}, 1, a, {}, o); !st) {
            return st;
        }
        out_tid = o[0];
        return Status::ok();
    }

    // INT4_SYM_G
    if (wt->desc.layout != LayoutKind::PackedI4NibbleK) {
        return Status::error(StatusCode::Unsupported, "INT4 MoE expert weight must be packed nibble-K: " + wname);
    }
    const int64_t wg = static_cast<int64_t>(qe->group_size);
    if (wg <= 0 || (K % wg) != 0 || (wg != 32 && wg != 128 && wg != K)) {
        return Status::error(StatusCode::Unsupported, "INT4 MoE expert group_size must be 32, 128, or K: " + wname);
    }
    if ((K % 128) != 0) {
        return Status::error(StatusCode::Unsupported, "INT4 MoE expert linear requires K % 128 == 0: " + wname);
    }
    if (rb != 0 && rb != 128) {
        return Status::error(StatusCode::Unsupported, "INT4 MoE expert rot_block must be 0 or 128: " + wname);
    }
    int64_t ag = ctx.act_group_override;
    if (ag < 0) {
        if (rb == 128 && wg == K) ag = 0;
        else if (rb == 128) ag = 128;
        else ag = 32;
    }
    const int64_t eff_ag = (ag <= 0) ? K : ag;
    if ((K % eff_ag) != 0 || (eff_ag != 32 && eff_ag != 128 && eff_ag != K)) {
        return Status::error(StatusCode::Unsupported, "INT4 MoE expert invalid act_group_size: " + wname);
    }
    if (ws_wt->desc.dtype != DType::FP16 || ws_wt->desc.rank != 3 ||
        ws_wt->desc.dims[0] != E || ws_wt->desc.dims[1] != N || ws_wt->desc.dims[2] != K / wg) {
        return Status::error(StatusCode::VerifyFailed,
                             "INT4 MoE expert scales must be FP16 [E, N, K/group_size]: " + qe->scale_tensor);
    }
    uint32_t xq = 0, xs = 0, xsum = 0;
    const auto key = std::make_tuple(x_tid, 4, rb, seed, wg, eff_ag, std::string{});
    if (pre && pre->kind == 4 && pre->wg == wg && pre->ag == eff_ag &&
        pre->rb == rb && pre->seed == seed &&
        pre->xq != kInvalidId && pre->xs != kInvalidId && pre->xsum != kInvalidId) {
        xq = pre->xq;
        xs = pre->xs;
        xsum = pre->xsum;
        if (!x_is_slots) ctx.shared_quant.emplace(key, std::vector<uint32_t>{xq, xs, xsum});
    }
    if (!x_is_slots) {
        auto it = ctx.shared_quant.find(key);
        if (it != ctx.shared_quant.end()) {
            xq = it->second[0];
            xs = it->second[1];
            xsum = it->second[2];
        }
    }
    if (xq == 0) {
        AttrMap qa;
        qa.set("group_size", wg);
        qa.set("act_group_size", ag);
        qa.set("rot_block", rb);
        qa.set("rot_seed", seed);
        std::vector<uint32_t> qo;
        if (Status st = gb.add_node("core", "act_rwht_quant_a8", {x_tid}, 3, qa, {}, qo); !st) return st;
        xq = qo[0];
        xs = qo[1];
        xsum = qo[2];
        if (!x_is_slots) ctx.shared_quant.emplace(key, qo);
    }
    uint32_t w_tid = 0, ws_tid = 0;
    if (Status st = bind_w(wname, w_tid); !st) return st;
    if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
    AttrMap a;
    a.set("group_size", wg);
    a.set("act_group_size", ag);
    a.set("per_slot", x_is_slots);
    std::vector<uint32_t> ins = {xq, xs, xsum, w_tid, ws_tid, topk_ids};
    if (grouped) { ins.push_back(sorted_slot); ins.push_back(expert_offsets); }
    std::vector<uint32_t> o;
    if (Status st = gb.add_node("core", "moe_lin_i4_preq", ins, 1, a, {}, o); !st) return st;
    out_tid = o[0];
    return Status::ok();
}

Status build_decoder_graph(const OpsetRegistry& opset,
                            const ModelConfig& cfg,
                            const WeightStore& weights,
                            const LoomContainer* loom_c,
                            int32_t act_group_override,
                            KvCache& kv,
                            uint32_t max_seq,
                            uint32_t M,
                            bool emit_lm_head,
                            void* d_tok_ids,
                            void* d_cos,
                            void* d_sin,
                            Graph& out_graph,
                            std::vector<InputBind>& out_binds,
                            const std::vector<int32_t>* tap_layers = nullptr,
                            void* d_greedy_tok = nullptr,
                            ExpertTier* expert_tier = nullptr,
                            bool full_stage_experts = false,
                            bool emit_les_preds = false,
                            void* d_emb_in = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    MixedMoeCtx mixed_ctx(gb, weights, loom_c, act_group_override);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    std::vector<int32_t> tap_list;
    std::vector<uint32_t> tap_tids;
    std::vector<int32_t> tap_slot_by_layer;
    struct LesPredOut {
        uint32_t next_mi = 0;
        uint32_t tid = kInvalidId;
    };
    std::vector<LesPredOut> les_pred_outs;
    if (tap_layers && !tap_layers->empty()) {
        tap_list = *tap_layers;
        tap_tids.assign(tap_list.size(), kInvalidId);
        tap_slot_by_layer.assign(cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < tap_list.size(); ++i) {
            const int32_t l = tap_list[i];
            if (l < 0 || static_cast<uint32_t>(l) >= cfg.num_hidden_layers) {
                return Status::error(StatusCode::InvalidArg, "target tap layer id out of range");
            }
            tap_slot_by_layer[static_cast<size_t>(l)] = static_cast<int32_t>(i);
        }
    }
    auto bind_w = [&](const std::string& wname, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        return bind_in(wname, wt->desc, wt->device_ptr, tid);
    };
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    auto emit_linear = [&](uint32_t x_tid, const std::string& wname, uint32_t w_tid, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "INT4 weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT4 weight: " + wname);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            int64_t ag = act_group_override;
            if (ag < 0) {
                if (rb == 128 && wg == k_dim) ag = 0;
                else if (rb == 128) ag = 128;
                else ag = 32;
            }
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "INT8 weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT8 weight: " + wname);
            }
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::Unsupported, "INT8 linear requires rot_block 0 or 128: " + wname);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (wt->desc.dtype == DType::LLOYD3NZ) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LLOYD3NZ weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for LLOYD3NZ weight: " + wname);
            }
            const int64_t g = static_cast<int64_t>(qe->group_size);
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            uint32_t ws_tid = 0, cb_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
            uint32_t sm_tid = 0;
            const bool has_smooth = !qe->smooth_tensor.empty();
            if (has_smooth) {
                if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
            }
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            if (lloyd3nz_i8_path_enabled() && static_cast<int64_t>(M) >= 128 &&
                wt->desc.rank == 2 && k_dim > 0 && (k_dim % 128) == 0 &&
                (g == 32 || g == 64) && (rb == 0 || rb == 128)) {
                AttrMap qp;
                qp.set("group_size", g);
                qp.set("rot_block", rb);
                qp.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
                std::vector<uint32_t> qp_ins = {x_tid};
                if (has_smooth) qp_ins.push_back(sm_tid);
                std::vector<uint32_t> qp_out;
                if (Status st = gb.add_node("core", "lloyd3nz_act_quant", qp_ins, 2, qp, {}, qp_out); !st) return st;
                AttrMap qa;
                qa.set("group_size", g);
                const char* row_scale_env = std::getenv("LOOM_MUSE_ROW_SCALE");
                if (row_scale_env && row_scale_env[0] == '1' && g == 32) {
                    std::vector<uint32_t> xsr_out;
                    if (Status st = gb.add_node("core", "lloyd3nz_xs_row_max",
                                                {qp_out[1]}, 1, AttrMap{}, {}, xsr_out); !st) return st;
                    std::vector<uint32_t> xqr_out;
                    AttrMap ra;
                    ra.set("group_size", g);
                    if (Status st = gb.add_node("core", "lloyd3nz_act_rescale_row",
                                                {qp_out[0], qp_out[1], xsr_out[0]}, 1, ra, {}, xqr_out); !st) return st;
                    if (Status st = gb.add_node("core", "linear_lloyd3nz_i8_row",
                                                {xqr_out[0], qp_out[1], xsr_out[0], w_tid, ws_tid, cb_tid},
                                                1, qa, {}, o); !st) return st;
                } else {
                    if (Status st = gb.add_node("core", "linear_lloyd3nz_i8",
                                                {qp_out[0], qp_out[1], w_tid, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
                }
                out_tid = o[0];
                return Status::ok();
            }
            AttrMap pa;
            pa.set("rot_block", rb);
            pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            std::vector<uint32_t> ap_ins = {x_tid};
            if (has_smooth) ap_ins.push_back(sm_tid);
            std::vector<uint32_t> xp;
            if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
            AttrMap qa;
            qa.set("group_size", g);
            if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w_tid, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, lin_attrs, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };

    const DType dt = cfg.dtype;
    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t Q_DIM = HQ * D;
    const int64_t half_d = D / 2;

    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    uint32_t tok_id = 0, pos_ids = 0, seq_len = 0, cos_t = 0, sin_t = 0;
    if (!d_emb_in) {
        if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_id); !st) return st;
    }
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_ids); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_len); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_sin, sin_t); !st) return st;

    uint32_t w_emb = 0;
    uint32_t h = 0;
    std::vector<uint32_t> tmp;
    if (d_emb_in) {
        if (Status st = bind_in("emb_in", TensorDesc::make_dense(dt, {Mi, H}), d_emb_in, h); !st) return st;
    } else {
        if (Status st = bind_w("model.embed_tokens.weight", w_emb); !st) return st;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_id}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];
    }

    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", static_cast<int64_t>(D));
    rope_attrs.set("interleaved", false);
    AttrMap sdpa_attrs;
    sdpa_attrs.set("causal", true);
    sdpa_attrs.set("scale", 0.0);
    AttrMap r_q_attrs;
    r_q_attrs.set("shape", std::vector<int64_t>{Mi, HQ, D});
    AttrMap r_qg_attrs;
    r_qg_attrs.set("shape", std::vector<int64_t>{Mi, HQ, D * 2});
    AttrMap split_qg_attrs;
    split_qg_attrs.set("axis", static_cast<int64_t>(2));
    split_qg_attrs.set("sizes", std::vector<int64_t>{D, D});
    AttrMap r_kv_attrs;
    r_kv_attrs.set("shape", std::vector<int64_t>{Mi, HKV, D});
    AttrMap r_flat_attrs;
    r_flat_attrs.set("shape", std::vector<int64_t>{Mi, Q_DIM});

    const TensorDesc kv_desc = kv.kv_desc();

    struct I4Meta {
        const WeightTensor* wt = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t wg = 0;
        int64_t ag = 0;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_i4_meta = [&](const std::string& wname, I4Meta& m, bool force_grouped_act = false) -> bool {
        m.wt = weights.find(wname);
        if (!m.wt || m.wt->desc.dtype != DType::INT4_SYM_G || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wname);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        m.wg = static_cast<int64_t>(m.qe->group_size);
        const int64_t k_dim = m.wt->desc.dims[m.wt->desc.rank - 1];
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        m.ag = act_group_override;
        if (m.ag < 0) {
            if (m.rb == 128 && m.wg == k_dim) m.ag = force_grouped_act ? 128 : 0;
            else if (m.rb == 128) m.ag = 128;
            else m.ag = 32;
        } else if (force_grouped_act && m.ag == 0) {
            m.ag = 128;
        }
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_i4_cfg = [](const I4Meta& a, const I4Meta& b) -> bool {
        return a.wg == b.wg && a.ag == b.ag && a.rb == b.rb && a.seed == b.seed &&
               a.wt->desc.dims[a.wt->desc.rank - 1] == b.wt->desc.dims[b.wt->desc.rank - 1];
    };
    struct I8Meta {
        const WeightTensor* wt = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_i8_meta = [&](const std::string& wname, I8Meta& m) -> bool {
        m.wt = weights.find(wname);
        if (!m.wt || m.wt->desc.dtype != DType::INT8 || m.wt->desc.rank != 2 ||
            m.wt->desc.layout != LayoutKind::DenseContiguous || !loom_c) return false;
        const int64_t k_dim = m.wt->desc.dims[1];
        if (k_dim <= 0 || (k_dim % 128) != 0) return false;
        m.qe = loom_c->find_quant_for_tensor(wname);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        const WeightTensor* ws = weights.find(m.qe->scale_tensor);
        if (!ws || ws->desc.dtype != DType::FP16 || ws->desc.rank != 1 ||
            ws->desc.layout != LayoutKind::DenseContiguous || ws->desc.dims[0] != m.wt->desc.dims[0]) return false;
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        if (m.rb != 0 && m.rb != 128) return false;
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_i8_cfg = [](const I8Meta& a, const I8Meta& b) -> bool {
        return a.rb == b.rb && a.seed == b.seed && a.wt->desc.dims[1] == b.wt->desc.dims[1];
    };
    struct L3nzMeta {
        const WeightTensor* wt = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t g = 32;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_l3nz_meta = [&](const std::string& wname, L3nzMeta& m) -> bool {
        m.wt = weights.find(wname);
        if (!m.wt || m.wt->desc.dtype != DType::LLOYD3NZ ||
            m.wt->desc.layout != LayoutKind::PackedLloyd3NZK || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wname);
        if (!m.qe || m.qe->scale_tensor.empty() || m.qe->codebook_tensor.empty()) return false;
        m.g = static_cast<int64_t>(m.qe->group_size);
        if (m.g != 32 && m.g != 64) return false;
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        if (m.rb != 0 && m.rb != 128) return false;
        const int64_t k_dim = m.wt->desc.dims[m.wt->desc.rank - 1];
        if ((k_dim % m.g) != 0 || (m.rb == 128 && (k_dim % 128) != 0)) return false;
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_l3nz_cfg = [](const L3nzMeta& a, const L3nzMeta& b) -> bool {
        return a.g == b.g && a.rb == b.rb && a.seed == b.seed &&
               a.qe->smooth_tensor == b.qe->smooth_tensor &&
               a.wt->desc.dims[a.wt->desc.rank - 1] == b.wt->desc.dims[b.wt->desc.rank - 1];
    };

    auto emit_dense_mlp = [&](const std::string& gn, const std::string& un, const std::string& dn,
                              bool use_preq_x, uint32_t xq_in, uint32_t xs_in, uint32_t xsum_in,
                              const I4Meta& mx, uint32_t x_bf16, uint32_t& out_tid) -> Status {
        uint32_t w_g = 0, w_u = 0, w_d = 0;
        if (Status st = bind_w(gn, w_g); !st) return st;
        if (Status st = bind_w(un, w_u); !st) return st;
        if (Status st = bind_w(dn, w_d); !st) return st;
        I4Meta mg, mu, md;
        const bool want_grp_act = use_preq_x && (mx.ag == 128);
        const bool has_gu = get_i4_meta(gn, mg, want_grp_act) && get_i4_meta(un, mu, want_grp_act) && same_i4_cfg(mg, mu) &&
                            (mg.wt->desc.dims[1] % 128) == 0;
        if (use_preq_x && has_gu && same_i4_cfg(mx, mg)) {
            uint32_t wsg = 0, wsu = 0;
            if (Status st = bind_w(mg.qe->scale_tensor, wsg); !st) return st;
            if (Status st = bind_w(mu.qe->scale_tensor, wsu); !st) return st;
            const bool has_d = get_i4_meta(dn, md, want_grp_act);
            const int64_t gn_dim = mg.wt->desc.dims[0];
            const int64_t gk_dim = mg.wt->desc.dims[1];
            const bool can_gu_q8 =
                (M == 1u) && has_d &&
                ((mg.wg == 32 && mg.ag == 128 && md.wg == 32 && md.ag == 128 && md.rb == 128 && (gn_dim % 128) == 0) ||
                 (mg.wg == 32 && mg.ag == 32 && md.wg == 32 && md.ag == 32 && md.rb == 0 && (gn_dim % 32) == 0) ||
                 (mg.wg == gk_dim && mg.ag == 128 && md.wg == gn_dim && md.ag == 128 && md.rb == 128 && (gn_dim % 128) == 0));
            if (can_gu_q8) {
                uint32_t wsd = 0;
                if (Status st = bind_w(md.qe->scale_tensor, wsd); !st) return st;
                AttrMap guqa;
                guqa.set("group_size", mg.wg);
                guqa.set("act_group_size", mg.ag);
                guqa.set("out_group_size", md.wg);
                guqa.set("out_act_group_size", md.ag);
                guqa.set("out_rot_block", md.rb);
                guqa.set("out_rot_seed", md.seed);
                std::vector<uint32_t> ox3;
                if (Status st = gb.add_node("core", "linear_i4_w4a8_gu_silu_q8", {xq_in, xs_in, xsum_in, w_g, wsg, w_u, wsu}, 3, guqa, {}, ox3); !st) return st;
                AttrMap da;
                da.set("group_size", md.wg);
                da.set("act_group_size", md.ag);
                da.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {ox3[0], ox3[1], ox3[2], w_d, wsd}, 1, da, {}, tmp); !st) return st;
                out_tid = tmp[0];
                return Status::ok();
            }
            AttrMap pa;
            pa.set("group_size", mg.wg);
            pa.set("act_group_size", mg.ag);
            uint32_t mlp_mid = 0;
            if (M == 1u) {
                if (Status st = gb.add_node("core", "linear_i4_w4a8_gu_silu", {xq_in, xs_in, xsum_in, w_g, wsg, w_u, wsu}, 1, pa, {}, tmp); !st) return st;
                mlp_mid = tmp[0];
            } else {
                pa.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq_in, xs_in, xsum_in, w_g, wsg}, 1, pa, {}, tmp); !st) return st;
                const uint32_t gate = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq_in, xs_in, xsum_in, w_u, wsu}, 1, pa, {}, tmp); !st) return st;
                const uint32_t up = tmp[0];
                if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, tmp); !st) return st;
                mlp_mid = tmp[0];
            }
            return emit_linear(mlp_mid, dn, w_d, out_tid);
        }
        I8Meta g8, u8;
        if (M <= 8u && get_i8_meta(gn, g8) && get_i8_meta(un, u8) && same_i8_cfg(g8, u8) &&
            g8.wt->desc.dims[0] == u8.wt->desc.dims[0]) {
            uint32_t wsg = 0, wsu = 0;
            if (Status st = bind_w(g8.qe->scale_tensor, wsg); !st) return st;
            if (Status st = bind_w(u8.qe->scale_tensor, wsu); !st) return st;
            AttrMap gu8a;
            gu8a.set("rot_block", g8.rb);
            gu8a.set("rot_seed", g8.seed);
            if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu", {x_bf16, w_g, wsg, w_u, wsu}, 1, gu8a, {}, tmp); !st) return st;
            return emit_linear(tmp[0], dn, w_d, out_tid);
        }
        uint32_t gate = 0, up = 0;
        if (Status st = emit_linear(x_bf16, gn, w_g, gate); !st) return st;
        if (Status st = emit_linear(x_bf16, un, w_u, up); !st) return st;
        if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, tmp); !st) return st;
        return emit_linear(tmp[0], dn, w_d, out_tid);
    };

    bool has_pending_res = false;
    uint32_t pending_res = 0;

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t w_n1 = 0, w_q = 0, w_k = 0, w_v = 0, w_o = 0, w_n2 = 0;
        uint32_t kc = 0, vc = 0;
        const std::string qn = p + "self_attn.q_proj.weight";
        const std::string kn = p + "self_attn.k_proj.weight";
        const std::string vn = p + "self_attn.v_proj.weight";
        const std::string on = p + "self_attn.o_proj.weight";
        if (Status st = bind_w(p + "input_layernorm.weight", w_n1); !st) return st;
        if (Status st = bind_w(qn, w_q); !st) return st;
        if (Status st = bind_w(kn, w_k); !st) return st;
        if (Status st = bind_w(vn, w_v); !st) return st;
        if (Status st = bind_w(on, w_o); !st) return st;
        if (Status st = bind_w(p + "post_attention_layernorm.weight", w_n2); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, kv.layer_k(l), kc); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, kv.layer_v(l), vc); !st) return st;
        uint32_t ks = 0, vs = 0;
        if (kv.is_int8()) {
            const TensorDesc kvs_desc = kv.kv_scale_desc();
            if (Status st = bind_in("l" + std::to_string(l) + ".k_scale", kvs_desc, kv.layer_k_scale(l), ks); !st) return st;
            if (Status st = bind_in("l" + std::to_string(l) + ".v_scale", kvs_desc, kv.layer_v_scale(l), vs); !st) return st;
        }

        const WeightTensor* wt_q = weights.find(qn);
        const bool is_gated_attn = wt_q && (wt_q->desc.dims[0] == Q_DIM * 2);

        uint32_t q_lin = 0, k_lin = 0, v_lin = 0;
        I4Meta mq, mk, mv;
        I8Meta mq8, mk8, mv8;
        L3nzMeta mq3, mk3, mv3;
        if (get_l3nz_meta(qn, mq3) && get_l3nz_meta(kn, mk3) && get_l3nz_meta(vn, mv3) &&
            mq3.g == mk3.g && mq3.g == mv3.g &&
            mq3.wt->desc.dims[1] == mk3.wt->desc.dims[1] &&
            mq3.wt->desc.dims[1] == mv3.wt->desc.dims[1]) {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            uint32_t wsq = 0, wsk = 0, wsv = 0, cbq = 0, cbk = 0, cbv = 0;
            if (Status st = bind_w(mq3.qe->scale_tensor, wsq); !st) return st;
            if (Status st = bind_w(mk3.qe->scale_tensor, wsk); !st) return st;
            if (Status st = bind_w(mv3.qe->scale_tensor, wsv); !st) return st;
            if (Status st = bind_w(mq3.qe->codebook_tensor, cbq); !st) return st;
            if (Status st = bind_w(mk3.qe->codebook_tensor, cbk); !st) return st;
            if (Status st = bind_w(mv3.qe->codebook_tensor, cbv); !st) return st;
            const bool shared_prep =
                mq3.qe->smooth_tensor == mk3.qe->smooth_tensor &&
                mq3.qe->smooth_tensor == mv3.qe->smooth_tensor &&
                mq3.rb == mk3.rb && mq3.rb == mv3.rb &&
                mq3.seed == mk3.seed && mq3.seed == mv3.seed;
            auto emit_prep = [&](const L3nzMeta& m, uint32_t& out_tid) -> Status {
                AttrMap npa;
                npa.set("eps", cfg.rms_norm_eps);
                npa.set("rot_block", m.rb);
                npa.set("rot_seed", m.seed);
                std::vector<uint32_t> np_ins = {h, w_n1};
                if (!m.qe->smooth_tensor.empty()) {
                    uint32_t sm_tid = 0;
                    if (Status st = bind_w(m.qe->smooth_tensor, sm_tid); !st) return st;
                    np_ins.push_back(sm_tid);
                }
                std::vector<uint32_t> xp;
                if (Status st = gb.add_node("core", "lloyd3nz_rmsnorm_act_prep", np_ins, 1, npa, {}, xp); !st) return st;
                out_tid = xp[0];
                return Status::ok();
            };
            uint32_t xpq = 0, xpk = 0, xpv = 0;
            if (shared_prep) {
                if (Status st = emit_prep(mq3, xpq); !st) return st;
                xpk = xpq;
                xpv = xpq;
            } else {
                if (Status st = emit_prep(mq3, xpq); !st) return st;
                if (Status st = emit_prep(mk3, xpk); !st) return st;
                if (Status st = emit_prep(mv3, xpv); !st) return st;
            }
            AttrMap qa;
            qa.set("group_size", mq3.g);
            std::vector<uint32_t> qkv_ins = {xpq, w_q, wsq, cbq, w_k, wsk, cbk, w_v, wsv, cbv};
            if (!shared_prep) {
                qkv_ins.push_back(xpk);
                qkv_ins.push_back(xpv);
            }
            std::vector<uint32_t> qkvo;
            if (Status st = gb.add_node("core", "lloyd3nz_qkv", qkv_ins, 3, qa, {}, qkvo); !st) return st;
            q_lin = qkvo[0]; k_lin = qkvo[1]; v_lin = qkvo[2];
        } else if (get_i4_meta(qn, mq) && get_i4_meta(kn, mk) && get_i4_meta(vn, mv) &&
            same_i4_cfg(mq, mk) && same_i4_cfg(mq, mv) && (mq.wt->desc.dims[1] % 128) == 0) {
            uint32_t wsq = 0, wsk = 0, wsv = 0;
            if (Status st = bind_w(mq.qe->scale_tensor, wsq); !st) return st;
            if (Status st = bind_w(mk.qe->scale_tensor, wsk); !st) return st;
            if (Status st = bind_w(mv.qe->scale_tensor, wsv); !st) return st;
            AttrMap rq_attrs;
            rq_attrs.set("eps", cfg.rms_norm_eps);
            rq_attrs.set("group_size", mq.wg);
            rq_attrs.set("act_group_size", mq.ag);
            rq_attrs.set("rot_block", mq.rb);
            rq_attrs.set("rot_seed", mq.seed);
            uint32_t xq = 0, xs = 0, xsum = 0;
            if (has_pending_res) {
                std::vector<uint32_t> q4o;
                if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {h, pending_res, w_n1}, 4, rq_attrs, {}, q4o); !st) return st;
                h = q4o[0]; xq = q4o[1]; xs = q4o[2]; xsum = q4o[3];
                has_pending_res = false;
            } else {
                std::vector<uint32_t> q3o;
                if (Status st = gb.add_node("core", "rmsnorm_rwht_quant_a8", {h, w_n1}, 3, rq_attrs, {}, q3o); !st) return st;
                xq = q3o[0]; xs = q3o[1]; xsum = q3o[2];
            }
            AttrMap pa;
            pa.set("group_size", mq.wg);
            pa.set("act_group_size", mq.ag);
            if (M == 1u) {
                std::vector<uint32_t> qkvo;
                if (Status st = gb.add_node("core", "linear_i4_w4a8_qkv", {xq, xs, xsum, w_q, wsq, w_k, wsk, w_v, wsv}, 3, pa, {}, qkvo); !st) return st;
                q_lin = qkvo[0];
                k_lin = qkvo[1];
                v_lin = qkvo[2];
            } else {
                pa.set("trans_b", true);
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_q, wsq}, 1, pa, {}, tmp); !st) return st;
                q_lin = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_k, wsk}, 1, pa, {}, tmp); !st) return st;
                k_lin = tmp[0];
                if (Status st = gb.add_node("core", "linear_i4_w4a8_preq", {xq, xs, xsum, w_v, wsv}, 1, pa, {}, tmp); !st) return st;
                v_lin = tmp[0];
            }
        } else if (get_i8_meta(qn, mq8) && get_i8_meta(kn, mk8) && get_i8_meta(vn, mv8) &&
                   same_i8_cfg(mq8, mk8) && same_i8_cfg(mq8, mv8)) {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n1}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n1 = tmp[0];
            uint32_t wsq = 0, wsk = 0, wsv = 0;
            if (Status st = bind_w(mq8.qe->scale_tensor, wsq); !st) return st;
            if (Status st = bind_w(mk8.qe->scale_tensor, wsk); !st) return st;
            if (Status st = bind_w(mv8.qe->scale_tensor, wsv); !st) return st;
            AttrMap q8a;
            q8a.set("rot_block", mq8.rb);
            q8a.set("rot_seed", mq8.seed);
            std::vector<uint32_t> qkvo;
            if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv", {n1, w_q, wsq, w_k, wsk, w_v, wsv}, 3, q8a, {}, qkvo); !st) return st;
            q_lin = qkvo[0];
            k_lin = qkvo[1];
            v_lin = qkvo[2];
        } else {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n1}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n1 = tmp[0];
            if (Status st = emit_linear(n1, qn, w_q, q_lin); !st) return st;
            if (Status st = emit_linear(n1, kn, w_k, k_lin); !st) return st;
            if (Status st = emit_linear(n1, vn, w_v, v_lin); !st) return st;
        }

        uint32_t q3 = 0, attn_gate = 0;
        if (is_gated_attn) {
            if (Status st = gb.add_node("core", "reshape", {q_lin}, 1, r_qg_attrs, {}, tmp); !st) return st;
            std::vector<uint32_t> qg_out;
            if (Status st = gb.add_node("core", "split_axis", {tmp[0]}, 2, split_qg_attrs, {}, qg_out); !st) return st;
            q3 = qg_out[0];
            attn_gate = qg_out[1];
        } else {
            if (Status st = gb.add_node("core", "reshape", {q_lin}, 1, r_q_attrs, {}, tmp); !st) return st;
            q3 = tmp[0];
        }
        if (Status st = gb.add_node("core", "reshape", {k_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        uint32_t q_in = q3;
        uint32_t k3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {v_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        const uint32_t v3 = tmp[0];
        // Qwen3-style per-head Q/K RMSNorm before RoPE (optional: present only on some models).
        const std::string qn_w = p + "self_attn.q_norm.weight";
        const std::string kn_w = p + "self_attn.k_norm.weight";
        if (weights.find(qn_w) != nullptr && weights.find(kn_w) != nullptr) {
            uint32_t w_qn = 0, w_kn = 0;
            if (Status st = bind_w(qn_w, w_qn); !st) return st;
            if (Status st = bind_w(kn_w, w_kn); !st) return st;
            std::vector<uint32_t> qno, kno;
            if (Status st = gb.add_node("core", "rmsnorm", {q_in, w_qn}, 1, norm_attrs, {}, qno); !st) return st;
            if (Status st = gb.add_node("core", "rmsnorm", {k3, w_kn}, 1, norm_attrs, {}, kno); !st) return st;
            q_in = qno[0];
            k3 = kno[0];
        }

        std::vector<uint32_t> q_rot;
        if (cfg.no_rope) {
            std::vector<uint32_t> no_out;
            if (kv.is_int8()) {
                if (Status st = gb.add_node("core", "kv_append_i8", {k3, v3, kc, vc, ks, vs, pos_ids}, 0, AttrMap{}, {}, no_out); !st) return st;
                if (Status st = gb.add_node("core", "sdpa_kv_i8", {q_in, kc, vc, ks, vs, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
            } else {
                if (Status st = gb.add_node("core", "kv_append", {k3, v3, kc, vc, pos_ids}, 0, AttrMap{}, {}, no_out); !st) return st;
                if (Status st = gb.add_node("core", "sdpa", {q_in, kc, vc, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
            }
        } else if (kv.is_int8()) {
            if (Status st = gb.add_node("core", "rope_kv_append_i8", {q_in, k3, v3, cos_t, sin_t, pos_ids, kc, vc, ks, vs}, 1, rope_attrs, {}, q_rot); !st) return st;
            if (Status st = gb.add_node("core", "sdpa_kv_i8", {q_rot[0], kc, vc, ks, vs, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "rope_kv_append", {q_in, k3, v3, cos_t, sin_t, pos_ids, kc, vc}, 1, rope_attrs, {}, q_rot); !st) return st;
            if (Status st = gb.add_node("core", "sdpa", {q_rot[0], kc, vc, seq_len}, 1, sdpa_attrs, {}, tmp); !st) return st;
        }
        uint32_t attn_out = tmp[0];
        if (is_gated_attn) {
            if (Status st = gb.add_node("core", "sigmoid_mul", {attn_out, attn_gate}, 1, AttrMap{}, {}, tmp); !st) return st;
            attn_out = tmp[0];
        }
        if (Status st = gb.add_node("core", "reshape", {attn_out}, 1, r_flat_attrs, {}, tmp); !st) return st;
        uint32_t o_lin = 0;
        if (Status st = emit_linear(tmp[0], on, w_o, o_lin); !st) return st;
        pending_res = o_lin;
        has_pending_res = true;

        // Dynamic FFN selection: MoE if `mlp.gate.weight` exists, else dense SwiGLU.
        const std::string router_n = p + "mlp.gate.weight";
        const std::string rbias_n = p + "mlp.gate.e_score_correction_bias";
        const std::string eg_n = p + "mlp.experts.gate_proj.weight";
        const std::string eu_n = p + "mlp.experts.up_proj.weight";
        const std::string ed_n = p + "mlp.experts.down_proj.weight";
        const std::string sg_n = p + "mlp.shared_experts.gate_proj.weight";
        const std::string su_n = p + "mlp.shared_experts.up_proj.weight";
        const std::string sd_n = p + "mlp.shared_experts.down_proj.weight";

        uint32_t mlp_out = 0;
        if (weights.find(router_n) != nullptr) {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm", {h, w_n2}, 1, norm_attrs, {}, tmp); !st) return st;
            const uint32_t n2 = tmp[0];

            const WeightTensor* wt_eg = weights.find(eg_n);
            const int32_t tier_mi = (expert_tier && expert_tier->active()) ? expert_tier->moe_index(l) : -1;
            const bool use_tier = (tier_mi >= 0);
            const int64_t top_k = cfg.num_experts_per_tok > 0 ? static_cast<int64_t>(cfg.num_experts_per_tok) : 1;
            const bool has_rbias = (weights.find(rbias_n) != nullptr);
            const std::string score_fn = cfg.router_score_fn.empty() ? (has_rbias ? "sigmoid" : "softmax") : cfg.router_score_fn;

            // Optional MiniCPM-style LES predictor: feed already-computed n2_L directly
            // into router_{L+1} (zero extra RMSNorm) before router_L so its D2H overlaps
            // router_L and drains in the single sync inside prepare_and_remap(L).
            if (use_tier && emit_les_preds && expert_tier->les_k() > 0u &&
                expert_tier->has_contiguous_next_moe(static_cast<uint32_t>(tier_mi))) {
                const std::string p_next = "model.layers." + std::to_string(l + 1u) + ".";
                const std::string nr_n = p_next + "mlp.gate.weight";
                const std::string nrb_n = p_next + "mlp.gate.e_score_correction_bias";
                const WeightTensor* wt_nr = weights.find(nr_n);
                if (!wt_nr) {
                    return Status::error(StatusCode::NotFound, "LES missing next-layer router: " + nr_n);
                }
                uint32_t w_nr = 0;
                if (Status st = bind_in(nr_n + "#les", wt_nr->desc, wt_nr->device_ptr, w_nr); !st) return st;
                uint32_t pred_logits = 0;
                if (Status st = emit_linear(n2, nr_n, w_nr, pred_logits); !st) return st;
                std::vector<uint32_t> pred_ins = {pred_logits};
                if (const WeightTensor* wt_nrb = weights.find(nrb_n)) {
                    uint32_t w_nrb = 0;
                    if (Status st = bind_in(nrb_n + "#les", wt_nrb->desc, wt_nrb->device_ptr, w_nrb); !st) return st;
                    pred_ins.push_back(w_nrb);
                }
                const int64_t pk = static_cast<int64_t>(expert_tier->les_k());
                AttrMap pra;
                pra.set("top_k", pk);
                pra.set("score_fn", (weights.find(nrb_n) != nullptr && cfg.router_score_fn.empty()) ? "sigmoid" : score_fn);
                pra.set("norm_topk_prob", cfg.norm_topk_prob);
                pra.set("route_scale", cfg.routed_scaling_factor);
                std::vector<uint32_t> pred_out;
                if (Status st = gb.add_node("core", "moe_topk_route", pred_ins, 2, pra, {}, pred_out); !st) return st;
                les_pred_outs.push_back(LesPredOut{static_cast<uint32_t>(tier_mi + 1), pred_out[0]});
            }

            uint32_t w_r = 0;
            if (Status st = bind_w(router_n, w_r); !st) return st;
            uint32_t r_logits = 0;
            if (Status st = emit_linear(n2, router_n, w_r, r_logits); !st) return st;

            std::vector<uint32_t> route_ins = {r_logits};
            if (has_rbias) {
                uint32_t w_rb = 0;
                if (Status st = bind_w(rbias_n, w_rb); !st) return st;
                route_ins.push_back(w_rb);
            }
            int64_t num_e = 0;
            if (use_tier) {
                num_e = full_stage_experts ? static_cast<int64_t>(expert_tier->n_experts())
                                           : static_cast<int64_t>(expert_tier->n_total());
            } else {
                if (!wt_eg || wt_eg->desc.rank != 3) {
                    return Status::error(StatusCode::NotFound, "MoE layer requires stacked 3D expert tensor: " + eg_n);
                }
                num_e = wt_eg->desc.dims[0];
            }
            AttrMap ra;
            ra.set("top_k", top_k);
            ra.set("score_fn", score_fn);
            ra.set("norm_topk_prob", cfg.norm_topk_prob);
            ra.set("route_scale", cfg.routed_scaling_factor);
            std::vector<uint32_t> route_out;
            if (Status st = gb.add_node("core", "moe_topk_route", route_ins, 2, ra, {}, route_out); !st) return st;
            uint32_t topk_ids = route_out[0];
            const uint32_t topk_w = route_out[1];
            const bool use_gpu_page = use_tier && !full_stage_experts && expert_tier->gpu_paging();
            if (use_gpu_page) {
                const uint32_t mi = static_cast<uint32_t>(tier_mi);
                const int64_t src_u4 = static_cast<int64_t>(expert_tier->host_layer_u4(mi));
                const int64_t dst_u4 = static_cast<int64_t>(expert_tier->vram_layer_u4(mi));
                const int64_t st_ints = static_cast<int64_t>(expert_tier->page_state_ints());
                const int64_t max_moves = std::min<int64_t>(static_cast<int64_t>(expert_tier->n_experts()), Mi * top_k);
                uint32_t w_hp = 0, w_vp = 0, w_pm = 0, w_ps = 0;
                const std::string ltag = "#gp" + std::to_string(mi);
                if (Status st = bind_in("tier_host" + ltag, TensorDesc::make_dense(DType::INT32, {src_u4 * 4}),
                                        expert_tier->host_layer_dev_ptr(mi), w_hp); !st) return st;
                if (Status st = bind_in("tier_vram" + ltag, TensorDesc::make_dense(DType::INT32, {dst_u4 * 4}),
                                        expert_tier->vram_layer_ptr(mi), w_vp); !st) return st;
                if (Status st = bind_in("tier_meta" + ltag, TensorDesc::make_dense(DType::INT32, {static_cast<int64_t>(expert_tier->n_planes()) * 7}),
                                        expert_tier->h2p_meta_ptr(mi), w_pm); !st) return st;
                if (Status st = bind_in("tier_state" + ltag, TensorDesc::make_dense(DType::INT32, {st_ints}),
                                        expert_tier->page_state_ptr(mi), w_ps); !st) return st;
                AttrMap pa;
                pa.set("num_experts", static_cast<int64_t>(expert_tier->n_experts()));
                pa.set("n_total", static_cast<int64_t>(expert_tier->n_total()));
                pa.set("max_moves", max_moves);
                pa.set("num_planes", static_cast<int64_t>(expert_tier->n_planes()));
                pa.set("splits", static_cast<int64_t>(expert_tier->gpu_page_splits()));
                pa.set("src_total_u4", src_u4);
                pa.set("dst_total_u4", dst_u4);
                std::vector<uint32_t> page_out;
                if (Status st = gb.add_node("core", "moe_page_remap", {topk_ids, w_hp, w_vp, w_pm, w_ps}, 1, pa, {}, page_out); !st) return st;
                topk_ids = page_out[0];
            }

            I4Meta meg, meu, med;
            L3nzMeta l3g, l3u, l3d;
            uint32_t w_eg = 0, w_eu = 0, w_ed = 0, ws_eg = 0, ws_eu = 0, ws_ed = 0;
            uint32_t cb_eg = 0, cb_eu = 0, cb_ed = 0;
            uint32_t sm_eg = kInvalidId, sm_ed = kInvalidId;
            bool sm_ed_per_expert = false;
            bool fast_l3nz = false;
            bool fast_i4 = false;
            if (use_tier) {
                const TensorDesc g_td = expert_tier->tensor_desc(static_cast<uint32_t>(tier_mi), MoETensorKind::GateW, full_stage_experts);
                if (g_td.dtype == DType::LLOYD3NZ) {
                    fast_l3nz = true;
                    auto fill_tier_l3 = [&](const std::string& wname, MoETensorKind wk, L3nzMeta& m) -> bool {
                        if (!loom_c) return false;
                        m.qe = loom_c->find_quant_for_tensor(wname);
                        if (!m.qe || m.qe->scale_tensor.empty() || m.qe->codebook_tensor.empty()) return false;
                        const TensorDesc td = expert_tier->tensor_desc(static_cast<uint32_t>(tier_mi), wk, full_stage_experts);
                        if (td.dtype != DType::LLOYD3NZ) return false;
                        m.g = static_cast<int64_t>(m.qe->group_size);
                        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
                        m.seed = static_cast<int64_t>(m.qe->rot_seed);
                        return (m.g == 32 || m.g == 64) && (m.rb == 0 || m.rb == 128);
                    };
                    if (!fill_tier_l3(eg_n, MoETensorKind::GateW, l3g) ||
                        !fill_tier_l3(eu_n, MoETensorKind::UpW, l3u) ||
                        !fill_tier_l3(ed_n, MoETensorKind::DownW, l3d) ||
                        l3g.g != l3u.g || l3g.rb != l3u.rb || l3g.seed != l3u.seed ||
                        l3g.qe->smooth_tensor != l3u.qe->smooth_tensor) {
                        return Status::error(StatusCode::Unsupported, "Offloaded LLOYD3NZ MoE layer requires matching W1/W3 QMET: " + p);
                    }
                    auto bind_tier = [&](const std::string& name, MoETensorKind kind, uint32_t& tid) -> Status {
                        const TensorDesc td = expert_tier->tensor_desc(static_cast<uint32_t>(tier_mi), kind, full_stage_experts);
                        void* ptr = expert_tier->device_ptr(static_cast<uint32_t>(tier_mi), kind, full_stage_experts);
                        if (!ptr) return Status::error(StatusCode::Internal, "ExpertTier null device ptr: " + name);
                        return bind_in(name, td, ptr, tid);
                    };
                    if (Status st = bind_tier(eg_n, MoETensorKind::GateW, w_eg); !st) return st;
                    if (Status st = bind_tier(eu_n, MoETensorKind::UpW, w_eu); !st) return st;
                    if (Status st = bind_tier(ed_n, MoETensorKind::DownW, w_ed); !st) return st;
                    if (Status st = bind_tier(l3g.qe->scale_tensor, MoETensorKind::GateS, ws_eg); !st) return st;
                    if (Status st = bind_tier(l3u.qe->scale_tensor, MoETensorKind::UpS, ws_eu); !st) return st;
                    if (Status st = bind_tier(l3d.qe->scale_tensor, MoETensorKind::DownS, ws_ed); !st) return st;
                    if (Status st = bind_tier(l3g.qe->codebook_tensor, MoETensorKind::GateCB, cb_eg); !st) return st;
                    if (Status st = bind_tier(l3u.qe->codebook_tensor, MoETensorKind::UpCB, cb_eu); !st) return st;
                    if (Status st = bind_tier(l3d.qe->codebook_tensor, MoETensorKind::DownCB, cb_ed); !st) return st;
                    if (!l3g.qe->smooth_tensor.empty()) {
                        const WeightTensor* smw = weights.find(l3g.qe->smooth_tensor);
                        if (!smw || smw->desc.rank != 1) {
                            return Status::error(StatusCode::Unsupported, "LLOYD3NZ W1/W3 smooth must be shared rank-1 FP16[H]: " + l3g.qe->smooth_tensor);
                        }
                        if (Status st = bind_w(l3g.qe->smooth_tensor, sm_eg); !st) return st;
                    }
                    if (!l3d.qe->smooth_tensor.empty()) {
                        const TensorDesc sm_td = expert_tier->tensor_desc(
                            static_cast<uint32_t>(tier_mi), MoETensorKind::DownSmooth, full_stage_experts);
                        if (expert_tier->n_planes() == 12u && sm_td.rank == 2) {
                            if (Status st = bind_tier(l3d.qe->smooth_tensor, MoETensorKind::DownSmooth, sm_ed); !st) return st;
                            sm_ed_per_expert = true;
                        } else {
                            const WeightTensor* smw = weights.find(l3d.qe->smooth_tensor);
                            if (!smw || smw->desc.rank != 1) {
                                return Status::error(StatusCode::Unsupported, "offloaded per-expert LLOYD3NZ smooth missing plane: " + l3d.qe->smooth_tensor);
                            }
                            if (Status st = bind_w(l3d.qe->smooth_tensor, sm_ed); !st) return st;
                        }
                    }
                } else {
                    fast_i4 = true;
                }
            }
            if (use_tier && fast_i4) {
                auto fill_tier_i4 = [&](const std::string& wname, MoETensorKind wk, I4Meta& m) -> bool {
                    if (!loom_c) return false;
                    m.qe = loom_c->find_quant_for_tensor(wname);
                    if (!m.qe || m.qe->scale_tensor.empty()) return false;
                    const TensorDesc td = expert_tier->tensor_desc(static_cast<uint32_t>(tier_mi), wk, full_stage_experts);
                    if (td.dtype != DType::INT4_SYM_G) return false;
                    m.wg = static_cast<int64_t>(m.qe->group_size);
                    const int64_t k_dim = td.dims[td.rank - 1];
                    m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
                    m.ag = act_group_override;
                    if (m.ag < 0) {
                        if (m.rb == 128 && m.wg == k_dim) m.ag = 128;
                        else if (m.rb == 128) m.ag = 128;
                        else m.ag = 32;
                    } else if (m.ag == 0) {
                        m.ag = 128;
                    }
                    m.seed = static_cast<int64_t>(m.qe->rot_seed);
                    return true;
                };
                if (!fill_tier_i4(eg_n, MoETensorKind::GateW, meg) ||
                    !fill_tier_i4(eu_n, MoETensorKind::UpW, meu) ||
                    !fill_tier_i4(ed_n, MoETensorKind::DownW, med) ||
                    meg.wg != meu.wg || meg.ag != meu.ag || meg.rb != meu.rb || meg.seed != meu.seed) {
                    return Status::error(StatusCode::Unsupported, "Offloaded MoE layer requires matching INT4 QMET: " + p);
                }
                auto bind_tier = [&](const std::string& name, MoETensorKind kind, uint32_t& tid) -> Status {
                    const TensorDesc td = expert_tier->tensor_desc(static_cast<uint32_t>(tier_mi), kind, full_stage_experts);
                    void* ptr = expert_tier->device_ptr(static_cast<uint32_t>(tier_mi), kind, full_stage_experts);
                    if (!ptr) return Status::error(StatusCode::Internal, "ExpertTier null device ptr: " + name);
                    return bind_in(name, td, ptr, tid);
                };
                if (Status st = bind_tier(eg_n, MoETensorKind::GateW, w_eg); !st) return st;
                if (Status st = bind_tier(eu_n, MoETensorKind::UpW, w_eu); !st) return st;
                if (Status st = bind_tier(ed_n, MoETensorKind::DownW, w_ed); !st) return st;
                if (Status st = bind_tier(meg.qe->scale_tensor, MoETensorKind::GateS, ws_eg); !st) return st;
                if (Status st = bind_tier(meu.qe->scale_tensor, MoETensorKind::UpS, ws_eu); !st) return st;
                if (Status st = bind_tier(med.qe->scale_tensor, MoETensorKind::DownS, ws_ed); !st) return st;
            } else if (!use_tier && get_l3nz_meta(eg_n, l3g) && get_l3nz_meta(eu_n, l3u) &&
                       get_l3nz_meta(ed_n, l3d) && same_l3nz_cfg(l3g, l3u) &&
                       l3g.wt->desc.rank == 3) {
                fast_l3nz = true;
                if (Status st = bind_w(eg_n, w_eg); !st) return st;
                if (Status st = bind_w(eu_n, w_eu); !st) return st;
                if (Status st = bind_w(ed_n, w_ed); !st) return st;
                if (Status st = bind_w(l3g.qe->scale_tensor, ws_eg); !st) return st;
                if (Status st = bind_w(l3u.qe->scale_tensor, ws_eu); !st) return st;
                if (Status st = bind_w(l3d.qe->scale_tensor, ws_ed); !st) return st;
                if (Status st = bind_w(l3g.qe->codebook_tensor, cb_eg); !st) return st;
                if (Status st = bind_w(l3u.qe->codebook_tensor, cb_eu); !st) return st;
                if (Status st = bind_w(l3d.qe->codebook_tensor, cb_ed); !st) return st;
                if (!l3g.qe->smooth_tensor.empty()) {
                    const WeightTensor* smw = weights.find(l3g.qe->smooth_tensor);
                    if (!smw || smw->desc.rank != 1) {
                        return Status::error(StatusCode::Unsupported, "LLOYD3NZ W1/W3 smooth must be shared rank-1 FP16[H]: " + l3g.qe->smooth_tensor);
                    }
                    if (Status st = bind_w(l3g.qe->smooth_tensor, sm_eg); !st) return st;
                }
                if (!l3d.qe->smooth_tensor.empty()) {
                    const WeightTensor* smw = weights.find(l3d.qe->smooth_tensor);
                    if (!smw) return Status::error(StatusCode::NotFound, "missing LLOYD3NZ W2 smooth tensor: " + l3d.qe->smooth_tensor);
                    if (Status st = bind_w(l3d.qe->smooth_tensor, sm_ed); !st) return st;
                    sm_ed_per_expert = (smw->desc.rank == 2);
                }
            } else if (!use_tier && get_i4_meta(eg_n, meg, true) && get_i4_meta(eu_n, meu, true) &&
                       get_i4_meta(ed_n, med, true) && same_i4_cfg(meg, meu)) {
                fast_i4 = true;
                if (Status st = bind_w(eg_n, w_eg); !st) return st;
                if (Status st = bind_w(eu_n, w_eu); !st) return st;
                if (Status st = bind_w(ed_n, w_ed); !st) return st;
                if (Status st = bind_w(meg.qe->scale_tensor, ws_eg); !st) return st;
                if (Status st = bind_w(meu.qe->scale_tensor, ws_eu); !st) return st;
                if (Status st = bind_w(med.qe->scale_tensor, ws_ed); !st) return st;
            }

            if (fast_l3nz) {
                AttrMap p13a;
                p13a.set("rot_block", l3g.rb);
                p13a.set("rot_seed", l3g.seed);
                std::vector<uint32_t> p13_ins = {n2};
                if (sm_eg != kInvalidId) p13_ins.push_back(sm_eg);
                std::vector<uint32_t> xp13;
                if (Status st = gb.add_node("core", "lloyd3nz_act_prep", p13_ins, 1, p13a, {}, xp13); !st) return st;

                const WeightTensor* l3_wg_wt = weights.find(eg_n);
                const int64_t l3_I = (l3_wg_wt && l3_wg_wt->desc.rank == 3) ? l3_wg_wt->desc.dims[1] : 0;
                const int64_t l3_H = (l3_wg_wt && l3_wg_wt->desc.rank == 3) ? l3_wg_wt->desc.dims[2] : 0;
                const bool l3_grouped = (!use_tier || full_stage_experts) && M >= 16u &&
                    (l3_I % 128) == 0 && (l3_H % 128) == 0 &&
                    (l3g.g == 32 || l3g.g == 64) && (l3d.g == 32 || l3d.g == 64);
                uint32_t l3_sorted = kInvalidId, l3_offsets = kInvalidId;
                if (l3_grouped) {
                    AttrMap aa;
                    aa.set("num_experts", num_e);
                    std::vector<uint32_t> eo_pair;
                    if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                    l3_sorted = eo_pair[0];
                    l3_offsets = eo_pair[1];
                }

                AttrMap w13a;
                w13a.set("group_size", l3g.g);
                w13a.set("per_slot", false);
                w13a.set("rot_block", l3d.rb);
                w13a.set("rot_seed", l3d.seed);
                std::vector<uint32_t> w13_ins;
                std::vector<uint32_t> xp2;
                if (l3_grouped) {
                    w13_ins = {xp13[0], topk_ids, l3_sorted, l3_offsets, w_eg, ws_eg, cb_eg, w_eu, ws_eu, cb_eu};
                    if (sm_ed != kInvalidId) w13_ins.push_back(sm_ed);
                    if (Status st = gb.add_node("core", "lloyd3nz_moe_w13_silu_prep_grouped", w13_ins, 1, w13a, {}, xp2); !st) return st;
                } else {
                    w13_ins = {xp13[0], topk_ids, w_eg, ws_eg, cb_eg, w_eu, ws_eu, cb_eu};
                    if (sm_ed != kInvalidId) w13_ins.push_back(sm_ed);
                    if (Status st = gb.add_node("core", "lloyd3nz_moe_w13_silu_prep", w13_ins, 1, w13a, {}, xp2); !st) return st;
                }

                AttrMap w2a;
                w2a.set("group_size", l3d.g);
                std::vector<uint32_t> part_o;
                if (l3_grouped) {
                    if (Status st = gb.add_node("core", "lloyd3nz_moe_w2_grouped",
                            {xp2[0], topk_ids, l3_sorted, l3_offsets, w_ed, ws_ed, cb_ed}, 1, w2a, {}, part_o); !st) return st;
                } else if (Status st = gb.add_node("core", "lloyd3nz_moe_w2",
                        {xp2[0], topk_ids, w_ed, ws_ed, cb_ed}, 1, w2a, {}, part_o); !st) return st;
                if (Status st = gb.add_node("core", "moe_weighted_reduce", {part_o[0], topk_w}, 1, AttrMap{}, {}, tmp); !st) return st;
                mlp_out = tmp[0];

                if (weights.find(sg_n) != nullptr) {
                    uint32_t shared_out = 0;
                    if (Status st = emit_dense_mlp(sg_n, su_n, sd_n, false, 0, 0, 0, I4Meta{}, n2, shared_out); !st) return st;
                    if (Status st = gb.add_node("core", "add", {mlp_out, shared_out}, 1, AttrMap{}, {}, tmp); !st) return st;
                    mlp_out = tmp[0];
                }
            } else if (fast_i4) {
                AttrMap aq_attrs;
                aq_attrs.set("group_size", meg.wg);
                aq_attrs.set("act_group_size", meg.ag);
                aq_attrs.set("rot_block", meg.rb);
                aq_attrs.set("rot_seed", meg.seed);
                std::vector<uint32_t> xq3;
                if (Status st = gb.add_node("core", "act_rwht_quant_a8", {n2}, 3, aq_attrs, {}, xq3); !st) return st;

                std::vector<uint32_t> gu_ins = {xq3[0], xq3[1], xq3[2], topk_ids, w_eg, ws_eg, w_eu, ws_eu};
                std::vector<uint32_t> eo_pair;
                if (M > 1u) {
                    AttrMap aa;
                    aa.set("num_experts", num_e);
                    if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                    gu_ins.push_back(eo_pair[0]);
                    gu_ins.push_back(eo_pair[1]);
                }
                AttrMap guqa;
                guqa.set("group_size", meg.wg);
                guqa.set("act_group_size", meg.ag);
                guqa.set("out_group_size", med.wg);
                guqa.set("out_act_group_size", med.ag);
                guqa.set("out_rot_block", med.rb);
                guqa.set("out_rot_seed", med.seed);
                std::vector<uint32_t> ox3;
                if (Status st = gb.add_node("core", "moe_i4_w4a8_gu_silu_q8", gu_ins, 3, guqa, {}, ox3); !st) return st;

                if (M == 1u && med.wg == 32 && med.ag == 128) {
                    std::vector<uint32_t> dr_ins = {ox3[0], ox3[1], ox3[2], topk_ids, topk_w, w_ed, ws_ed};
                    AttrMap dra;
                    dra.set("group_size", med.wg);
                    dra.set("act_group_size", med.ag);
                    dra.set("trans_b", true);
                    if (Status st = gb.add_node("core", "moe_i4_w4a8_down_reduce", dr_ins, 1, dra, {}, tmp); !st) return st;
                    mlp_out = tmp[0];
                } else {
                    std::vector<uint32_t> dn_ins = {ox3[0], ox3[1], ox3[2], topk_ids, w_ed, ws_ed};
                    if (M > 1u) {
                        dn_ins.push_back(eo_pair[0]);
                        dn_ins.push_back(eo_pair[1]);
                    }
                    AttrMap dna;
                    dna.set("group_size", med.wg);
                    dna.set("act_group_size", med.ag);
                    dna.set("trans_b", true);
                    if (Status st = gb.add_node("core", "moe_i4_w4a8_down", dn_ins, 1, dna, {}, tmp); !st) return st;
                    if (Status st = gb.add_node("core", "moe_weighted_reduce", {tmp[0], topk_w}, 1, AttrMap{}, {}, tmp); !st) return st;
                    mlp_out = tmp[0];
                }

                if (weights.find(sg_n) != nullptr) {
                    uint32_t shared_out = 0;
                    if (Status st = emit_dense_mlp(sg_n, su_n, sd_n, true, xq3[0], xq3[1], xq3[2], meg, n2, shared_out); !st) return st;
                    if (Status st = gb.add_node("core", "add", {mlp_out, shared_out}, 1, AttrMap{}, {}, tmp); !st) return st;
                    mlp_out = tmp[0];
                }
            } else {
                // Mixed per-projection expert dtypes (BF16 / INT8 / INT4 / LLOYD3NZ,
                // independent quant configs): run each routed projection through its own kernel.
                uint32_t mg_t = 0, mu_t = 0, md_t = 0;
                uint32_t moe_sorted = kInvalidId, moe_offsets = kInvalidId;
                bool l3_mixed_grouped = false;
                if (M >= 16u) {
                    for (const std::string* wn : {&eg_n, &eu_n, &ed_n}) {
                        const WeightTensor* wt = weights.find(*wn);
                        if (!wt || wt->desc.rank != 3 || wt->desc.dtype != DType::LLOYD3NZ || !loom_c) continue;
                        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(*wn);
                        if (qe && (qe->group_size == 32 || qe->group_size == 64) &&
                            (wt->desc.dims[1] % 128) == 0 && (wt->desc.dims[2] % 128) == 0) {
                            l3_mixed_grouped = true;
                            break;
                        }
                    }
                }
                if (M >= 64u || l3_mixed_grouped) {  // grouped (sorted) tiles amortize weight loads; too coarse for tiny M
                    AttrMap aa;
                    aa.set("num_experts", num_e);
                    std::vector<uint32_t> eo_pair;
                    if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                    moe_sorted = eo_pair[0];
                    moe_offsets = eo_pair[1];
                }
                if (Status st = emit_mixed_moe_projection(mixed_ctx, false, Mi, top_k, n2, topk_ids, eg_n, bind_w, mg_t, moe_sorted, moe_offsets); !st) return st;
                if (Status st = emit_mixed_moe_projection(mixed_ctx, false, Mi, top_k, n2, topk_ids, eu_n, bind_w, mu_t, moe_sorted, moe_offsets); !st) return st;
                std::vector<uint32_t> mid_v;
                if (Status st = gb.add_node("core", "silu_mul", {mg_t, mu_t}, 1, AttrMap{}, {}, mid_v); !st) return st;
                if (Status st = emit_mixed_moe_projection(mixed_ctx, true, Mi, top_k, mid_v[0], topk_ids, ed_n, bind_w, md_t, moe_sorted, moe_offsets); !st) return st;
                if (Status st = gb.add_node("core", "moe_weighted_reduce", {md_t, topk_w}, 1, AttrMap{}, {}, tmp); !st) return st;
                mlp_out = tmp[0];
                if (weights.find(sg_n) != nullptr) {
                    uint32_t shared_out = 0;
                    if (Status st = emit_dense_mlp(sg_n, su_n, sd_n, false, 0, 0, 0, I4Meta{}, n2, shared_out); !st) return st;
                    if (Status st = gb.add_node("core", "add", {mlp_out, shared_out}, 1, AttrMap{}, {}, tmp); !st) return st;
                    mlp_out = tmp[0];
                }
            }
        } else {
            const std::string gn = p + "mlp.gate_proj.weight";
            const std::string un = p + "mlp.up_proj.weight";
            const std::string dn = p + "mlp.down_proj.weight";
            I4Meta mg, mu;
            const bool can_gu = get_i4_meta(gn, mg) && get_i4_meta(un, mu) && same_i4_cfg(mg, mu) &&
                                (mg.wt->desc.dims[1] % 128) == 0;
            if (can_gu) {
                AttrMap rq_attrs;
                rq_attrs.set("eps", cfg.rms_norm_eps);
                rq_attrs.set("group_size", mg.wg);
                rq_attrs.set("act_group_size", mg.ag);
                rq_attrs.set("rot_block", mg.rb);
                rq_attrs.set("rot_seed", mg.seed);
                std::vector<uint32_t> q4o;
                if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {h, pending_res, w_n2}, 4, rq_attrs, {}, q4o); !st) return st;
                h = q4o[0];
                has_pending_res = false;
                if (Status st = emit_dense_mlp(gn, un, dn, true, q4o[1], q4o[2], q4o[3], mg, h, mlp_out); !st) return st;
            } else {
                if (has_pending_res) {
                    if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                    h = tmp[0];
                    has_pending_res = false;
                }
                if (Status st = gb.add_node("core", "rmsnorm", {h, w_n2}, 1, norm_attrs, {}, tmp); !st) return st;
                if (Status st = emit_dense_mlp(gn, un, dn, false, 0, 0, 0, I4Meta{}, tmp[0], mlp_out); !st) return st;
            }
        }
        pending_res = mlp_out;
        has_pending_res = true;
        if (!tap_list.empty() && tap_slot_by_layer[l] >= 0) {
            if (has_pending_res) {
                if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
                h = tmp[0];
                has_pending_res = false;
            }
            tap_tids[static_cast<size_t>(tap_slot_by_layer[l])] = h;
        }
    }

    if (has_pending_res) {
        if (Status st = gb.add_node("core", "add", {h, pending_res}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];
    }

    auto mark_taps = [&]() -> Status {
        for (size_t i = 0; i < tap_list.size(); ++i) {
            if (tap_tids[i] == kInvalidId) {
                return Status::error(StatusCode::Internal, "target tap layer was not captured");
            }
            if (Status st = gb.mark_output(tap_tids[i], "tap_l" + std::to_string(tap_list[i])); !st) return st;
        }
        return Status::ok();
    };
    auto mark_les_preds = [&]() -> Status {
        for (const LesPredOut& lp : les_pred_outs) {
            if (Status st = gb.mark_output(lp.tid, "les_pred_m" + std::to_string(lp.next_mi)); !st) return st;
        }
        return Status::ok();
    };

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        if (Status st = mark_taps(); !st) return st;
        if (Status st = mark_les_preds(); !st) return st;
        return gb.finalize(out_graph);
    }

    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    uint32_t w_fn = 0, w_lm = 0;
    if (Status st = bind_w("model.norm.weight", w_fn); !st) return st;
    if (lm_name == "model.embed_tokens.weight") {
        if (d_emb_in) {
            return Status::error(StatusCode::Unsupported, "cannot offload tied model.embed_tokens.weight without separate lm_head.weight");
        }
        w_lm = w_emb;
    } else {
        if (Status st = bind_w(lm_name, w_lm); !st) return st;
    }

    if (Status st = gb.add_node("core", "rmsnorm", {h, w_fn}, 1, norm_attrs, {}, tmp); !st) return st;
    uint32_t logits_tid = 0;
    if (Status st = emit_linear(tmp[0], lm_name, w_lm, logits_tid); !st) return st;
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (d_greedy_tok != nullptr) {
        std::vector<uint32_t> amax_out;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, amax_out); !st) return st;
        if (Status st = gb.mark_output(amax_out[0], "greedy_tok"); !st) return st;
    }
    if (Status st = mark_taps(); !st) return st;
    if (Status st = mark_les_preds(); !st) return st;
    return gb.finalize(out_graph);
}


Status build_lfm3_lm_head_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                 const WeightStore& weights, const LoomContainer* loom_c,
                                 void* hidden_ptr,
                                 Graph& out_graph, std::vector<InputBind>& out_binds,
                                 int32_t act_group_override = -1,
                                 const char* norm_weight_name = "model.embedding_norm.weight") {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM lm-head weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    uint32_t h = 0, w_norm = 0, w_lm = 0;
    // d_h_last is a single hidden row; this graph always runs M=1.
    if (Status st = bind_in("hidden", TensorDesc::make_dense(DType::BF16, {1, H}),
                            hidden_ptr, h); !st) return st;
    if (Status st = bind_w(norm_weight_name ? norm_weight_name : "model.embedding_norm.weight", w_norm); !st) return st;
    AttrMap na;
    na.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "rmsnorm", {h, w_norm}, 1, na, {}, tmp); !st) return st;
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    if (Status st = bind_w(lm_name, w_lm); !st) return st;
    std::vector<uint32_t> lo;
    AttrMap la;
    la.set("trans_b", true);
    const WeightTensor* lm_wt = weights.find(lm_name);
    if (lm_wt && lm_wt->desc.dtype == DType::INT4_SYM_G) {
        if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM INT4 lm_head requires .loom QMET");
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe || qe->scale_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM INT4 lm_head: " + lm_name);
        }
        uint32_t ws_tid = 0;
        if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
        const int64_t wg = static_cast<int64_t>(qe->group_size);
        const int64_t k_dim = lm_wt->desc.dims[lm_wt->desc.rank - 1];
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        int64_t ag = act_group_override;
        if (ag < 0) {
            if (rb == 128 && wg == k_dim) ag = 0;
            else if (rb == 128) ag = 128;
            else ag = 32;
        }
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("group_size", wg);
        qa.set("act_group_size", ag);
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i4_w4a8", {tmp[0], w_lm, ws_tid}, 1, qa, {}, lo); !st) return st;
    } else if (lm_wt && lm_wt->desc.dtype == DType::INT8) {
        if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM3 INT8 lm_head requires .loom QMET");
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe || qe->scale_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM3 INT8 lm_head: " + lm_name);
        }
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws) return Status::error(StatusCode::NotFound, "missing LFM3 lm_head scales: " + lm_name);
        uint32_t ws_tid = 0;
        if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
        AttrMap qa;
        qa.set("trans_b", true);
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i8_w8a8", {tmp[0], w_lm, ws_tid}, 1, qa, {}, lo); !st) return st;
    } else if (lm_wt && lm_wt->desc.dtype == DType::LLOYD3NZ) {
        if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LLOYD3NZ lm_head requires .loom QMET");
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing QMET for LLOYD3NZ lm_head: " + lm_name);
        }
        uint32_t ws_tid = 0, cb_tid = 0;
        if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
        if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
        AttrMap pa;
        pa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0);
        pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        std::vector<uint32_t> ap_ins = {tmp[0]};
        if (!qe->smooth_tensor.empty()) {
            uint32_t sm_tid = 0;
            if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
            ap_ins.push_back(sm_tid);
        }
        std::vector<uint32_t> xp;
        if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
        AttrMap qa;
        qa.set("group_size", static_cast<int64_t>(qe->group_size));
        if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w_lm, ws_tid, cb_tid}, 1, qa, {}, lo); !st) return st;
    } else if (Status st = gb.add_node("core", "linear", {tmp[0], w_lm}, 1, la, {}, lo); !st) {
        return st;
    }
    if (Status st = gb.mark_output(lo[0], "logits"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_lfm3_decoder_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                const WeightStore& weights, const LoomContainer* loom_c, KvCache& kv, uint32_t M,
                                bool emit_lm_head, void* d_tok_ids,
                                void* d_cos_full, void* d_sin_full,
                                void* d_cos_slide, void* d_sin_slide,
                                const std::vector<void*>& conv_states,
                                Graph& out_graph, std::vector<InputBind>& out_binds,
                                void* d_greedy_tok = nullptr, void* d_emb_in = nullptr,
                                const std::vector<int32_t>* tap_layers = nullptr,
                                bool emit_conv_gated = false, bool m1_exact_attention = false,
                                bool tree_verify = false,
                                void* d_tree_parent = nullptr,
                                void* d_tree_depth = nullptr,
                                void* d_tree_anc = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM3 weight: " + name);
        if (wt->desc.dtype != DType::BF16 && wt->desc.dtype != DType::INT8) {
            return Status::error(StatusCode::Unsupported, "LFM3 weight dtype must be BF16 or INT8: " + name);
        }
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    if (M == 0 || cfg.num_hidden_layers == 0 || cfg.head_dim != 128 ||
        cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
        (cfg.conv_cache_size != 0 && cfg.conv_cache_size != 7)) {
        return Status::error(StatusCode::Unsupported, "unsupported LFM3 dimensions (expects head_dim=128, K=7 conv)");
    }
    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t QDIM = HQ * D;
    const uint32_t max_seq = kv.config().max_seq_len;

    uint32_t pos_tid = 0, seq_tid = 0;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_tid); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_tid); !st) return st;
    uint32_t tree_parent_tid = 0, tree_depth_tid = 0, tree_anc_tid = 0;
    if (tree_verify) {
        if (!d_tree_parent || !d_tree_depth || !d_tree_anc) {
            return Status::error(StatusCode::InvalidArg, "LFM3 tree verify requires parent/depth/anc buffers");
        }
        if (Status st = bind_in("tree_parent", TensorDesc::make_dense(DType::INT32, {Mi}), d_tree_parent, tree_parent_tid); !st) return st;
        if (Status st = bind_in("tree_depth", TensorDesc::make_dense(DType::INT32, {Mi}), d_tree_depth, tree_depth_tid); !st) return st;
        if (Status st = bind_in("tree_anc", TensorDesc::make_dense(DType::INT32, {Mi}), d_tree_anc, tree_anc_tid); !st) return st;
    }
    uint32_t cos_full = 0, sin_full = 0, cos_slide = 0, sin_slide = 0;
    if (Status st = bind_in("cos_full", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_cos_full, cos_full); !st) return st;
    if (Status st = bind_in("sin_full", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_sin_full, sin_full); !st) return st;
    if (Status st = bind_in("cos_slide", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_cos_slide, cos_slide); !st) return st;
    if (Status st = bind_in("sin_slide", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_sin_slide, sin_slide); !st) return st;

    uint32_t h = 0;
    if (d_emb_in) {
        if (Status st = bind_in("emb_in", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_emb_in, h); !st) return st;
    } else {
        uint32_t tok_tid = 0, w_emb = 0;
        if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_tid); !st) return st;
        if (Status st = bind_w("model.embed_tokens.weight", w_emb); !st) return st;
        std::vector<uint32_t> eo;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_tid}, 1, AttrMap{}, {}, eo); !st) return st;
        h = eo[0];
    }

    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", D);
    rope_attrs.set("interleaved", false);

    auto rmsnorm = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "rmsnorm", {x, w}, 1, norm_attrs, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto linear = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        const WeightTensor* wt = weights.find(wn);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM3 weight: " + wn);
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM3 INT8 weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM3 INT8 weight: " + wn);
            }
            const WeightTensor* ws = weights.find(qe->scale_tensor);
            if (!ws) return Status::error(StatusCode::NotFound, "missing LFM3 INT8 scales: " + wn);
            uint32_t ws_tid = 0;
            if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x, w, ws_tid}, 1, qa, {}, o); !st) return st;
        } else if (wt->desc.dtype == DType::LLOYD3NZ) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM3 LLOYD3NZ weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM3 LLOYD3NZ weight: " + wn);
            }
            uint32_t ws_tid = 0, cb_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
            AttrMap pa;
            pa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0);
            pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            std::vector<uint32_t> ap_ins = {x};
            if (!qe->smooth_tensor.empty()) {
                uint32_t sm_tid = 0;
                if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                ap_ins.push_back(sm_tid);
            }
            std::vector<uint32_t> xp;
            if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
            AttrMap qa;
            qa.set("group_size", static_cast<int64_t>(qe->group_size));
            if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "linear", {x, w}, 1, lin_attrs, {}, o); !st) return st;
        }
        out = o[0];
        return Status::ok();
    };
    auto reshape = [&](uint32_t x, const std::vector<int64_t>& sh, uint32_t& out) -> Status {
        AttrMap a;
        a.set("shape", sh);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "reshape", {x}, 1, a, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto add = [&](uint32_t a_tid, uint32_t b_tid, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "add", {a_tid, b_tid}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto mul = [&](uint32_t a_tid, uint32_t b_tid, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "mul", {a_tid, b_tid}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };

    struct Lfm3I8Meta {
        const LoomQuantEntry* qe = nullptr;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_i8_meta = [&](const std::string& wn, Lfm3I8Meta& m) -> bool {
        const WeightTensor* wt = weights.find(wn);
        if (!wt || wt->desc.dtype != DType::INT8 || wt->desc.rank != 2 || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wn);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        const WeightTensor* ws = weights.find(m.qe->scale_tensor);
        if (!ws || ws->desc.dtype != DType::FP16 || ws->desc.rank != 1 ||
            ws->desc.dims[0] != wt->desc.dims[0]) return false;
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        if (m.rb != 0 && m.rb != 128) return false;
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_i8 = [](const Lfm3I8Meta& a, const Lfm3I8Meta& b) -> bool {
        return a.rb == b.rb && a.seed == b.seed;
    };

    const TensorDesc kv_desc = kv.kv_desc();
    uint32_t w_conv_in = 0;
    (void)w_conv_in;
    std::vector<int32_t> tap_list;
    std::vector<int32_t> tap_slot_by_layer;
    std::vector<uint32_t> tap_tids;
    if (tap_layers && !tap_layers->empty()) {
        tap_list = *tap_layers;
        tap_tids.assign(tap_list.size(), kInvalidId);
        tap_slot_by_layer.assign(cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < tap_list.size(); ++i) {
            const int32_t tl = tap_list[i];
            if (tl < 0 || static_cast<uint32_t>(tl) >= cfg.num_hidden_layers) {
                return Status::error(StatusCode::InvalidArg, "LFM3 target tap layer id out of range");
            }
            tap_slot_by_layer[static_cast<size_t>(tl)] = static_cast<int32_t>(i);
        }
    }
    std::vector<std::pair<int32_t, uint32_t>> conv_gated_tids;

    auto bind_scale = [&](const std::string& sn, uint32_t& tid) -> Status {
        const WeightTensor* ws = weights.find(sn);
        if (!ws) return Status::error(StatusCode::NotFound, "missing LFM3 INT8 scales: " + sn);
        return bind_in(sn, ws->desc, ws->device_ptr, tid);
    };
    auto rmsnorm_quant = [&](uint32_t x, bool has_delta, uint32_t delta,
                             const std::string& wn, const Lfm3I8Meta& m,
                             uint32_t& h_out, uint32_t& xq, uint32_t& xs) -> Status {
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        AttrMap qa;
        qa.set("eps", cfg.rms_norm_eps);
        qa.set("group_size", H);
        qa.set("act_group_size", static_cast<int64_t>(0));
        qa.set("rot_block", m.rb);
        qa.set("rot_seed", m.seed);
        qa.set("bf16_round", true);
        std::vector<uint32_t> o;
        if (has_delta) {
            if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {x, delta, w}, 4, qa, {}, o); !st) return st;
            h_out = o[0]; xq = o[1]; xs = o[2];
        } else {
            if (Status st = gb.add_node("core", "rmsnorm_rwht_quant_a8", {x, w}, 3, qa, {}, o); !st) return st;
            h_out = x; xq = o[0]; xs = o[1];
        }
        return Status::ok();
    };
    const bool allow_fused_norm_q = (M <= 16u) && ((H % 128) == 0);
    uint32_t pending_add_delta = kInvalidId;
    bool has_pending_add = false;
    auto flush_pending_add = [&](uint32_t completed_layer) -> Status {
        if (!has_pending_add) return Status::ok();
        if (Status st = add(h, pending_add_delta, h); !st) return st;
        if (!tap_list.empty() && tap_slot_by_layer[completed_layer] >= 0) {
            tap_tids[static_cast<size_t>(tap_slot_by_layer[completed_layer])] = h;
        }
        has_pending_add = false;
        return Status::ok();
    };

    uint32_t next_kv_slot = 0u;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const uint8_t kind = cfg.lfm3_layer_kind(l);
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t op_norm = 0, op_xq = 0, op_xs = 0;
        bool fused_op_q = false;
        Lfm3I8Meta m_in, mq, mk, mv, mgate;
        if (allow_fused_norm_q) {
            if (kind == 0) {
                fused_op_q = get_i8_meta(p + "conv.in_proj.weight", m_in);
            } else {
                fused_op_q = get_i8_meta(p + "self_attn.q_proj.weight", mq) &&
                             get_i8_meta(p + "self_attn.k_proj.weight", mk) &&
                             get_i8_meta(p + "self_attn.v_proj.weight", mv) &&
                             get_i8_meta(p + "self_attn.gate_proj.weight", mgate) &&
                             same_i8(mq, mk) && same_i8(mq, mv) && same_i8(mq, mgate);
            }
        }
        if (fused_op_q) {
            const bool had_pending = has_pending_add;
            uint32_t h_next = h;
            if (Status st = rmsnorm_quant(h, had_pending, pending_add_delta,
                                          p + "operator_norm.weight",
                                          kind == 0 ? m_in : mq,
                                          h_next, op_xq, op_xs); !st) return st;
            h = h_next;
            if (had_pending) {
                if (!tap_list.empty() && tap_slot_by_layer[l - 1] >= 0) {
                    tap_tids[static_cast<size_t>(tap_slot_by_layer[l - 1])] = h;
                }
                has_pending_add = false;
            }
        } else {
            if (Status st = flush_pending_add(l - 1); !st) return st;
            if (Status st = rmsnorm(h, p + "operator_norm.weight", op_norm); !st) return st;
        }
        uint32_t op_out = 0;
        if (kind == 0) {
            uint32_t in_proj = 0;
            if (fused_op_q) {
                uint32_t w_in = 0, ws_in = 0;
                if (Status st = bind_w(p + "conv.in_proj.weight", w_in); !st) return st;
                if (Status st = bind_scale(m_in.qe->scale_tensor, ws_in); !st) return st;
                std::vector<uint32_t> o;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_preq", {op_xq, op_xs, w_in, ws_in}, 1, AttrMap{}, {}, o); !st) return st;
                in_proj = o[0];
            } else {
                if (Status st = linear(op_norm, p + "conv.in_proj.weight", in_proj); !st) return st;
            }
            AttrMap sa;
            sa.set("axis", static_cast<int64_t>(1));
            sa.set("sizes", std::vector<int64_t>{H, H, H});
            std::vector<uint32_t> sp;
            if (Status st = gb.add_node("core", "split_axis", {in_proj}, 3, sa, {}, sp); !st) return st;
            uint32_t bx = 0;
            if (Status st = mul(sp[0], sp[2], bx); !st) return st;
            if (emit_conv_gated) conv_gated_tids.emplace_back(static_cast<int32_t>(l), bx);
            if (l >= conv_states.size() || !conv_states[l]) {
                return Status::error(StatusCode::Internal, "LFM3 missing conv state buffer for layer " + std::to_string(l));
            }
            uint32_t w_conv = 0, st_tid = 0;
            if (Status st = bind_w(p + "conv.conv.weight", w_conv); !st) return st;
            const std::string sname = "conv_state_l" + std::to_string(l);
            if (Status st = bind_in(sname, TensorDesc::make_dense(DType::BF16, {6, H}), conv_states[l], st_tid); !st) return st;
            std::vector<uint32_t> co;
            if (tree_verify) {
                if (Status st = gb.add_node("core", "lfm3_shortconv_tree",
                                            {bx, w_conv, st_tid, tree_parent_tid, tree_depth_tid}, 1, AttrMap{}, {}, co); !st) return st;
            } else {
                if (Status st = gb.add_node("core", "lfm3_shortconv", {bx, w_conv, st_tid, pos_tid}, 1, AttrMap{}, {}, co); !st) return st;
            }
            uint32_t y = 0;
            if (Status st = mul(sp[1], co[0], y); !st) return st;
            if (Status st = linear(y, p + "conv.out_proj.weight", op_out); !st) return st;
        } else {
            uint32_t q_lin = 0, k_lin = 0, v_lin = 0, g_lin = 0;
            bool fused_qkv = false;
            if (fused_op_q) {
                uint32_t wq = 0, wsq = 0, wk = 0, wsk = 0, wv = 0, wsv = 0, wg = 0, wsg = 0;
                if (Status st = bind_w(p + "self_attn.q_proj.weight", wq); !st) return st;
                if (Status st = bind_scale(mq.qe->scale_tensor, wsq); !st) return st;
                if (Status st = bind_w(p + "self_attn.k_proj.weight", wk); !st) return st;
                if (Status st = bind_scale(mk.qe->scale_tensor, wsk); !st) return st;
                if (Status st = bind_w(p + "self_attn.v_proj.weight", wv); !st) return st;
                if (Status st = bind_scale(mv.qe->scale_tensor, wsv); !st) return st;
                if (Status st = bind_w(p + "self_attn.gate_proj.weight", wg); !st) return st;
                if (Status st = bind_scale(mgate.qe->scale_tensor, wsg); !st) return st;
                std::vector<uint32_t> qo, go;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv_preq",
                                            {op_xq, op_xs, wq, wsq, wk, wsk, wv, wsv}, 3, AttrMap{}, {}, qo); !st) return st;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_preq",
                                            {op_xq, op_xs, wg, wsg}, 1, AttrMap{}, {}, go); !st) return st;
                q_lin = qo[0]; k_lin = qo[1]; v_lin = qo[2]; g_lin = go[0];
                fused_qkv = true;
            } else if (M <= 16u) {
                const std::string qn = p + "self_attn.q_proj.weight";
                const std::string kn = p + "self_attn.k_proj.weight";
                const std::string vn = p + "self_attn.v_proj.weight";
                Lfm3I8Meta mq2, mk2, mv2;
                if (get_i8_meta(qn, mq2) && get_i8_meta(kn, mk2) && get_i8_meta(vn, mv2) &&
                    same_i8(mq2, mk2) && same_i8(mq2, mv2)) {
                    uint32_t wq = 0, wsq = 0, wk = 0, wsk = 0, wv = 0, wsv = 0;
                    if (Status st = bind_w(qn, wq); !st) return st;
                    if (Status st = bind_scale(mq2.qe->scale_tensor, wsq); !st) return st;
                    if (Status st = bind_w(kn, wk); !st) return st;
                    if (Status st = bind_scale(mk2.qe->scale_tensor, wsk); !st) return st;
                    if (Status st = bind_w(vn, wv); !st) return st;
                    if (Status st = bind_scale(mv2.qe->scale_tensor, wsv); !st) return st;
                    AttrMap qa;
                    qa.set("rot_block", mq2.rb);
                    qa.set("rot_seed", mq2.seed);
                    std::vector<uint32_t> qo;
                    if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv",
                                                {op_norm, wq, wsq, wk, wsk, wv, wsv}, 3, qa, {}, qo); !st) return st;
                    q_lin = qo[0]; k_lin = qo[1]; v_lin = qo[2];
                    fused_qkv = true;
                }
            }
            if (!fused_qkv) {
                if (Status st = linear(op_norm, p + "self_attn.q_proj.weight", q_lin); !st) return st;
                if (Status st = linear(op_norm, p + "self_attn.k_proj.weight", k_lin); !st) return st;
                if (Status st = linear(op_norm, p + "self_attn.v_proj.weight", v_lin); !st) return st;
            }
            if (!fused_op_q) {
                if (Status st = linear(op_norm, p + "self_attn.gate_proj.weight", g_lin); !st) return st;
            }
            uint32_t q3 = 0, k3 = 0, v3 = 0;
            if (Status st = reshape(q_lin, {Mi, HQ, D}, q3); !st) return st;
            if (Status st = reshape(k_lin, {Mi, HKV, D}, k3); !st) return st;
            if (Status st = reshape(v_lin, {Mi, HKV, D}, v3); !st) return st;
            uint32_t q_n = 0, k_n = 0;
            if (Status st = rmsnorm(q3, p + "self_attn.q_norm.weight", q_n); !st) return st;
            if (Status st = rmsnorm(k3, p + "self_attn.k_norm.weight", k_n); !st) return st;
            uint32_t kc = 0, vc = 0;
            const uint32_t kv_slot = next_kv_slot++;
            if (kv_slot >= kv.config().num_layers) {
                return Status::error(StatusCode::Internal, "LFM3 KV slot out of bounds");
            }
            const std::string kn = "l" + std::to_string(l) + ".k_cache";
            const std::string vn = "l" + std::to_string(l) + ".v_cache";
            if (Status st = bind_in(kn, kv_desc, kv.layer_k(kv_slot), kc); !st) return st;
            if (Status st = bind_in(vn, kv_desc, kv.layer_v(kv_slot), vc); !st) return st;
            const bool is_slide = (kind == 2);
            const bool is_kv_i8 = (kv_desc.dtype == DType::INT8);
            std::vector<uint32_t> q_rot;
            std::vector<uint32_t> so;
            if (is_kv_i8 && !tree_verify) {
                uint32_t ks = 0, vs = 0;
                const TensorDesc kvs_desc = kv.kv_scale_desc();
                if (Status st = bind_in("l" + std::to_string(l) + ".k_scale", kvs_desc, kv.layer_k_scale(kv_slot), ks); !st) return st;
                if (Status st = bind_in("l" + std::to_string(l) + ".v_scale", kvs_desc, kv.layer_v_scale(kv_slot), vs); !st) return st;
                if (Status st = gb.add_node("core", "rope_kv_append_i8",
                                            {q_n, k_n, v3, is_slide ? cos_slide : cos_full,
                                             is_slide ? sin_slide : sin_full, pos_tid, kc, vc, ks, vs},
                                            1, rope_attrs, {}, q_rot); !st) return st;
                AttrMap sdpa_attrs;
                sdpa_attrs.set("scale", 0.0);
                sdpa_attrs.set("causal", true);
                sdpa_attrs.set("sliding_window", is_slide ? static_cast<int64_t>(cfg.sliding_window_size) : static_cast<int64_t>(0));
                if (Status st = gb.add_node("core", "sdpa_kv_i8", {q_rot[0], kc, vc, ks, vs, seq_tid}, 1, sdpa_attrs, {}, so); !st) return st;
            } else {
                std::vector<uint32_t> rope_inputs = {q_n, k_n, v3, is_slide ? cos_slide : cos_full,
                                                     is_slide ? sin_slide : sin_full, pos_tid, kc, vc};
                if (tree_verify) rope_inputs.push_back(tree_depth_tid);
                if (Status st = gb.add_node("core", "rope_kv_append", rope_inputs,
                                            1, rope_attrs, {}, q_rot); !st) return st;
                if (tree_verify) {
                    AttrMap sdpa_attrs;
                    sdpa_attrs.set("scale", 0.0);
                    sdpa_attrs.set("sliding_window", is_slide ? static_cast<int64_t>(cfg.sliding_window_size) : static_cast<int64_t>(0));
                    if (Status st = gb.add_node("core", "sdpa_kv_tree",
                                                {q_rot[0], kc, vc, seq_tid, tree_depth_tid, tree_anc_tid},
                                                1, sdpa_attrs, {}, so); !st) return st;
                } else {
                    AttrMap sdpa_attrs;
                    sdpa_attrs.set("scale", 0.0);
                    sdpa_attrs.set("causal", true);
                    sdpa_attrs.set("sliding_window", is_slide ? static_cast<int64_t>(cfg.sliding_window_size) : static_cast<int64_t>(0));
                    if (m1_exact_attention) sdpa_attrs.set("tiled", false);
                    if (Status st = gb.add_node("core", "sdpa_kv", {q_rot[0], kc, vc, seq_tid}, 1, sdpa_attrs, {}, so); !st) return st;
                }
            }
            uint32_t gate3 = 0, gated = 0, flat = 0;
            if (Status st = reshape(g_lin, {Mi, HQ, 1}, gate3); !st) return st;
            std::vector<uint32_t> gm;
            if (Status st = gb.add_node("core", "sigmoid_mul", {so[0], gate3}, 1, AttrMap{}, {}, gm); !st) return st;
            gated = gm[0];
            if (Status st = reshape(gated, {Mi, QDIM}, flat); !st) return st;
            if (Status st = linear(flat, p + "self_attn.o_proj.weight", op_out); !st) return st;
        }
        if (cfg.use_sandwich_norm) {
            uint32_t normed = 0;
            if (Status st = rmsnorm(op_out, p + "post_operator_norm.weight", normed); !st) return st;
            op_out = normed;
        }

        const std::string gwn = p + "feed_forward.w1.weight";
        const std::string uwn = p + "feed_forward.w3.weight";
        Lfm3I8Meta mg, mu;
        const bool can_fuse_gu = (M <= 16u) && get_i8_meta(gwn, mg) && get_i8_meta(uwn, mu) && same_i8(mg, mu);
        uint32_t ffn_in = 0, ffn_xq = 0, ffn_xs = 0, ffn_mid = 0, ffn_out = 0;
        if (allow_fused_norm_q && can_fuse_gu) {
            uint32_t h_next = h;
            if (Status st = rmsnorm_quant(h, true, op_out, p + "ffn_norm.weight", mg,
                                          h_next, ffn_xq, ffn_xs); !st) return st;
            h = h_next;
            uint32_t wg = 0, wsg = 0, wu = 0, wsu = 0;
            if (Status st = bind_w(gwn, wg); !st) return st;
            if (Status st = bind_scale(mg.qe->scale_tensor, wsg); !st) return st;
            if (Status st = bind_w(uwn, wu); !st) return st;
            if (Status st = bind_scale(mu.qe->scale_tensor, wsu); !st) return st;
            std::vector<uint32_t> gmo;
            if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu_preq",
                                        {ffn_xq, ffn_xs, wg, wsg, wu, wsu}, 1, AttrMap{}, {}, gmo); !st) return st;
            ffn_mid = gmo[0];
        } else {
            if (Status st = add(h, op_out, h); !st) return st;
            if (Status st = rmsnorm(h, p + "ffn_norm.weight", ffn_in); !st) return st;
            if (can_fuse_gu) {
                uint32_t wg = 0, wsg = 0, wu = 0, wsu = 0;
                if (Status st = bind_w(gwn, wg); !st) return st;
                if (Status st = bind_scale(mg.qe->scale_tensor, wsg); !st) return st;
                if (Status st = bind_w(uwn, wu); !st) return st;
                if (Status st = bind_scale(mu.qe->scale_tensor, wsu); !st) return st;
                AttrMap ga;
                ga.set("rot_block", mg.rb);
                ga.set("rot_seed", mg.seed);
                std::vector<uint32_t> gmo;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu",
                                            {ffn_in, wg, wsg, wu, wsu}, 1, ga, {}, gmo); !st) return st;
                ffn_mid = gmo[0];
            } else {
                uint32_t gate = 0, up = 0;
                if (Status st = linear(ffn_in, gwn, gate); !st) return st;
                if (Status st = linear(ffn_in, uwn, up); !st) return st;
                std::vector<uint32_t> sm;
                if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, sm); !st) return st;
                ffn_mid = sm[0];
            }
        }
        if (Status st = linear(ffn_mid, p + "feed_forward.w2.weight", ffn_out); !st) return st;
        if (cfg.use_sandwich_norm) {
            uint32_t normed = 0;
            if (Status st = rmsnorm(ffn_out, p + "post_ffn_norm.weight", normed); !st) return st;
            ffn_out = normed;
        }
        if (l + 1 < cfg.num_hidden_layers && allow_fused_norm_q) {
            pending_add_delta = ffn_out;
            has_pending_add = true;
        } else {
            if (Status st = add(h, ffn_out, h); !st) return st;
            if (!tap_list.empty() && tap_slot_by_layer[l] >= 0) {
                tap_tids[static_cast<size_t>(tap_slot_by_layer[l])] = h;
            }
        }
    }

    auto mark_lfm3_taps = [&]() -> Status {
        for (size_t i = 0; i < tap_list.size(); ++i) {
            if (tap_tids[i] == kInvalidId) {
                return Status::error(StatusCode::Internal, "LFM3 target tap layer was not captured");
            }
            if (Status st = gb.mark_output(tap_tids[i], "tap_l" + std::to_string(tap_list[i])); !st) return st;
        }
        for (const auto& cg : conv_gated_tids) {
            if (Status st = gb.mark_output(cg.second, "conv_gated_l" + std::to_string(cg.first)); !st) return st;
        }
        return Status::ok();
    };

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        if (Status st = mark_lfm3_taps(); !st) return st;
        return gb.finalize(out_graph);
    }
    uint32_t final_h = 0;
    if (Status st = rmsnorm(h, "model.embedding_norm.weight", final_h); !st) return st;
    uint32_t logits_tid = 0;
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    if (Status st = linear(final_h, lm_name, logits_tid); !st) return st;
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (d_greedy_tok != nullptr) {
        std::vector<uint32_t> amax;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, amax); !st) return st;
        if (Status st = gb.mark_output(amax[0], "greedy_tok"); !st) return st;
    }
    if (Status st = mark_lfm3_taps(); !st) return st;
    return gb.finalize(out_graph);
}

// Dory2 looped hybrid runtime state (precomputed loop conditioning + per-loop GDP/conv states).
struct Dory2LayerCondPtrs {
    void* scale_in = nullptr;  // [H] BF16: 1 + gamma_head(c)
    void* beta_in = nullptr;   // [H] BF16: beta_head(c)
    void* ad_gate = nullptr;   // [R] BF16: adapter_gate(c)
    void* gate_out = nullptr;  // [H] BF16: 1 + gate_head(c)
};

struct Dory2SeamCondPtrs {
    void* entry_gamma = nullptr;  // [H] BF16: 1 + entry_gamma(c)
    void* entry_beta = nullptr;   // [H] BF16: entry_beta(c)
    void* input_mix = nullptr;    // [H] BF16: input_mix(c)
    void* exit_gate = nullptr;    // [H] BF16: (loop==0 ? 1 : 0) + exit_gate(c)
};

struct Dory2RuntimeState {
    uint32_t num_loops = 4u;
    bool last_loop_kv = false;
    void* cond_slab = nullptr;
    size_t cond_bytes = 0;
    void* gdp_slab = nullptr;
    size_t gdp_bytes = 0;
    void* conv_slab = nullptr;
    size_t conv_bytes = 0;
    void* su_base_alpha = nullptr;  // [H] BF16: softplus(base_alpha_raw)

    // Indexed by (loop * n_rec + (l - n_in)) for recurrent layers, and output pass at end.
    std::vector<Dory2LayerCondPtrs> rec_cond;
    std::vector<Dory2LayerCondPtrs> out_cond;
    std::vector<Dory2SeamCondPtrs> seam_cond;

    // Slot maps (indexed sequentially by GDP layer execution order across input/loops/output).
    uint32_t n_gdp_in = 0, n_gdp_rec = 0, n_gdp_out = 0;
    uint32_t n_attn_in = 0, n_attn_rec = 0, n_attn_out = 0;
    std::vector<void*> gdp_state_ptrs;
    std::vector<void*> conv_v_ptrs;
    std::vector<void*> conv_k_ptrs;
    std::vector<void*> conv_q_ptrs;

    void release() {
        if (cond_slab) { (void)hipFree(cond_slab); cond_slab = nullptr; }
        if (gdp_slab) { (void)hipFree(gdp_slab); gdp_slab = nullptr; }
        if (conv_slab) { (void)hipFree(conv_slab); conv_slab = nullptr; }
        su_base_alpha = nullptr;
        rec_cond.clear();
        out_cond.clear();
        seam_cond.clear();
        gdp_state_ptrs.clear();
        conv_v_ptrs.clear();
        conv_k_ptrs.clear();
        conv_q_ptrs.clear();
    }
};

static inline float dory2_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t dory2_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline void dory2_sinusoidal(float v, uint32_t dim, std::vector<float>& out, size_t off) {
    const uint32_t half = dim / 2u;
    const float log100 = std::log(100.0f);
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = std::exp(-log100 * static_cast<float>(i) / static_cast<float>(half));
        const float a = v * freq * 100.0f;
        out[off + i] = std::cos(a);
        out[off + half + i] = std::sin(a);
    }
}

static Status dory2_dl_bf16(const WeightStore& weights, const std::string& name, std::vector<float>& out) {
    const WeightTensor* wt = weights.find(name);
    if (!wt || wt->desc.dtype != DType::BF16) {
        return Status::error(StatusCode::NotFound, "missing BF16 Dory2 weight: " + name);
    }
    size_t n = 0;
    if (!wt->desc.numel(n)) return Status::error(StatusCode::VerifyFailed, "bad numel: " + name);
    std::vector<uint16_t> raw(n);
    if (hipMemcpy(raw.data(), wt->device_ptr, n * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "hipMemcpy D2H failed: " + name);
    }
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = dory2_bf16_to_f32(raw[i]);
    return Status::ok();
}

static void dory2_lin_f32(const std::vector<float>& W, const std::vector<float>* b,
                          uint32_t out_d, uint32_t in_d,
                          const std::vector<float>& x, std::vector<float>& y) {
    y.resize(out_d);
    for (uint32_t o = 0; o < out_d; ++o) {
        const float* wr = W.data() + static_cast<size_t>(o) * in_d;
        double acc = b ? static_cast<double>((*b)[o]) : 0.0;
        for (uint32_t i = 0; i < in_d; ++i) acc += static_cast<double>(wr[i]) * static_cast<double>(x[i]);
        y[o] = static_cast<float>(acc);
    }
}

static Status init_dory2_runtime(const ModelConfig& cfg, const WeightStore& weights,
                                 uint32_t num_loops, bool last_loop_kv, Dory2RuntimeState& st) {
    st.release();
    st.num_loops = std::max<uint32_t>(1u, num_loops);
    st.last_loop_kv = last_loop_kv;
    const uint32_t H = cfg.hidden_size;
    const uint32_t C = cfg.loop_conditioning_hidden_size ? cfg.loop_conditioning_hidden_size : 256u;
    const uint32_t R = cfg.loop_adapter_rank ? cfg.loop_adapter_rank : 256u;
    const uint32_t max_loops = cfg.loop_conditioning_max_loops ? cfg.loop_conditioning_max_loops : 4u;
    const uint32_t n_in = cfg.n_input_layers;
    const uint32_t n_rec = cfg.n_recurrent_layers;
    const uint32_t n_out = cfg.n_output_layers;
    if (n_in + n_rec + n_out != cfg.num_hidden_layers) {
        return Status::error(StatusCode::VerifyFailed, "Dory2 n_input+n_recurrent+n_output != num_hidden_layers");
    }

    // Count GDP & attention layers in each segment.
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const uint8_t kind = cfg.dory2_layer_kind(l);
        const bool is_gdp = (kind == 3u);
        const bool is_attn = (kind == 1u);
        if (l < n_in) { st.n_gdp_in += is_gdp; st.n_attn_in += is_attn; }
        else if (l < n_in + n_rec) { st.n_gdp_rec += is_gdp; st.n_attn_rec += is_attn; }
        else { st.n_gdp_out += is_gdp; st.n_attn_out += is_attn; }
    }

    // Precompute loop conditioning vectors c[0..num_loops] in FP32 (matching BF16 checkpoint weights).
    std::vector<float> lc_w0, lc_b0, lc_w2, lc_b2;
    if (Status s = dory2_dl_bf16(weights, "model.loop_conditioner.mlp.0.weight", lc_w0); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_conditioner.mlp.0.bias", lc_b0); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_conditioner.mlp.2.weight", lc_w2); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_conditioner.mlp.2.bias", lc_b2); !s) return s;

    const float budget = std::min<float>(static_cast<float>(st.num_loops), static_cast<float>(max_loops)) /
                         static_cast<float>(max_loops);
    std::vector<std::vector<float>> conds(st.num_loops + 1u);
    for (uint32_t t = 0; t <= st.num_loops; ++t) {
        const float prog = (t < st.num_loops) ? (static_cast<float>(t + 1u) / static_cast<float>(st.num_loops)) : 1.0f;
        std::vector<float> emb(2u * C, 0.0f), mid, out;
        dory2_sinusoidal(prog, C, emb, 0u);
        dory2_sinusoidal(budget, C, emb, C);
        for (float& v : emb) v = dory2_bf16_to_f32(dory2_f32_to_bf16(v));
        dory2_lin_f32(lc_w0, &lc_b0, C, 2u * C, emb, mid);
        for (float& v : mid) v = dory2_bf16_to_f32(dory2_f32_to_bf16(v / (1.0f + std::exp(-v))));
        dory2_lin_f32(lc_w2, &lc_b2, C, C, mid, out);
        for (float& v : out) v = dory2_bf16_to_f32(dory2_f32_to_bf16(v));
        conds[t] = std::move(out);
    }

    auto align256 = [](size_t n) { return (n + 255u) & ~size_t{255u}; };
    std::vector<uint8_t> blob;
    auto push_bf16 = [&](const std::vector<float>& vals) -> size_t {
        const size_t off = align256(blob.size());
        blob.resize(off + vals.size() * sizeof(uint16_t), 0u);
        auto* dst = reinterpret_cast<uint16_t*>(blob.data() + off);
        for (size_t i = 0; i < vals.size(); ++i) dst[i] = dory2_f32_to_bf16(vals[i]);
        return off;
    };

    // Base alpha = softplus(state_update.base_alpha_raw).
    std::vector<float> base_alpha_raw;
    if (Status s = dory2_dl_bf16(weights, "model.state_update.base_alpha_raw", base_alpha_raw); !s) return s;
    for (float& v : base_alpha_raw) v = (v > 20.0f) ? v : std::log1pf(std::exp(v));
    const size_t su_alpha_off = push_bf16(base_alpha_raw);

    // Loop seam vectors for each loop t = 0..num_loops-1.
    std::vector<float> eg_w, eg_b, eb_w, eb_b, im_w, im_b, xg_w, xg_b;
    if (Status s = dory2_dl_bf16(weights, "model.loop_seam.entry_gamma.weight", eg_w); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_seam.entry_gamma.bias", eg_b); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_seam.entry_beta.weight", eb_w); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_seam.entry_beta.bias", eb_b); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_seam.exit_gate.weight", xg_w); !s) return s;
    if (Status s = dory2_dl_bf16(weights, "model.loop_seam.exit_gate.bias", xg_b); !s) return s;
    if (cfg.loop_input_mixing) {
        if (Status s = dory2_dl_bf16(weights, "model.loop_seam.input_mix.weight", im_w); !s) return s;
        if (Status s = dory2_dl_bf16(weights, "model.loop_seam.input_mix.bias", im_b); !s) return s;
    }
    struct SeamOff { size_t eg, eb, im, xg; };
    std::vector<SeamOff> seam_offs(st.num_loops);
    for (uint32_t t = 0; t < st.num_loops; ++t) {
        std::vector<float> v_eg, v_eb, v_im(H, 0.0f), v_xg;
        dory2_lin_f32(eg_w, &eg_b, H, C, conds[t], v_eg);
        for (float& x : v_eg) x += 1.0f;
        dory2_lin_f32(eb_w, &eb_b, H, C, conds[t], v_eb);
        if (cfg.loop_input_mixing) dory2_lin_f32(im_w, &im_b, H, C, conds[t], v_im);
        dory2_lin_f32(xg_w, &xg_b, H, C, conds[t], v_xg);
        const float base_g = (t == 0u) ? 1.0f : 0.0f;
        for (float& x : v_xg) x += base_g;
        seam_offs[t] = {push_bf16(v_eg), push_bf16(v_eb), push_bf16(v_im), push_bf16(v_xg)};
    }

    struct LayerCondOff { size_t sc, be, ad, go; };
    std::vector<LayerCondOff> rec_offs(static_cast<size_t>(st.num_loops) * n_rec);
    std::vector<LayerCondOff> out_offs(n_out);
    for (uint32_t l = n_in; l < cfg.num_hidden_layers; ++l) {
        const std::string pfx = "model.layers." + std::to_string(l) + ".loop_conditioning.";
        std::vector<float> gw, gb, bw, bb, aw, ab, gtw, gtb;
        if (Status s = dory2_dl_bf16(weights, pfx + "gamma_head.weight", gw); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "gamma_head.bias", gb); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "beta_head.weight", bw); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "beta_head.bias", bb); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "adapter_gate.weight", aw); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "adapter_gate.bias", ab); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "gate_head.weight", gtw); !s) return s;
        if (Status s = dory2_dl_bf16(weights, pfx + "gate_head.bias", gtb); !s) return s;
        auto emit_one = [&](uint32_t c_idx) -> LayerCondOff {
            std::vector<float> vg, vb, va, vgt;
            dory2_lin_f32(gw, &gb, H, C, conds[c_idx], vg);
            for (float& x : vg) x += 1.0f;
            dory2_lin_f32(bw, &bb, H, C, conds[c_idx], vb);
            dory2_lin_f32(aw, &ab, R, C, conds[c_idx], va);
            dory2_lin_f32(gtw, &gtb, H, C, conds[c_idx], vgt);
            for (float& x : vgt) x += 1.0f;
            return {push_bf16(vg), push_bf16(vb), push_bf16(va), push_bf16(vgt)};
        };
        if (l < n_in + n_rec) {
            for (uint32_t t = 0; t < st.num_loops; ++t) {
                rec_offs[static_cast<size_t>(t) * n_rec + (l - n_in)] = emit_one(t);
            }
        } else {
            out_offs[l - (n_in + n_rec)] = emit_one(st.num_loops);
        }
    }

    st.cond_bytes = blob.size();
    if (hipMalloc(&st.cond_slab, st.cond_bytes) != hipSuccess ||
        hipMemcpy(st.cond_slab, blob.data(), st.cond_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        st.release();
        return Status::error(StatusCode::OutOfMemory, "failed allocating Dory2 loop conditioning slab");
    }
    auto* cbase = static_cast<uint8_t*>(st.cond_slab);
    st.su_base_alpha = cbase + su_alpha_off;
    st.seam_cond.resize(st.num_loops);
    for (uint32_t t = 0; t < st.num_loops; ++t) {
        st.seam_cond[t] = {cbase + seam_offs[t].eg, cbase + seam_offs[t].eb,
                           cbase + seam_offs[t].im, cbase + seam_offs[t].xg};
    }
    st.rec_cond.resize(rec_offs.size());
    for (size_t i = 0; i < rec_offs.size(); ++i) {
        st.rec_cond[i] = {cbase + rec_offs[i].sc, cbase + rec_offs[i].be,
                          cbase + rec_offs[i].ad, cbase + rec_offs[i].go};
    }
    st.out_cond.resize(out_offs.size());
    for (size_t i = 0; i < out_offs.size(); ++i) {
        st.out_cond[i] = {cbase + out_offs[i].sc, cbase + out_offs[i].be,
                          cbase + out_offs[i].ad, cbase + out_offs[i].go};
    }

    // Allocate per-loop GDP FP32 state and split BF16 conv1d[3, C] states.
    const uint32_t n_gdp_slots = st.n_gdp_in + st.num_loops * st.n_gdp_rec + st.n_gdp_out;
    const uint32_t m_hh = cfg.linear_num_householder ? cfg.linear_num_householder : 3u;
    const uint32_t kh = cfg.linear_num_key_heads ? cfg.linear_num_key_heads : 8u;
    const uint32_t vh = cfg.linear_num_value_heads ? cfg.linear_num_value_heads : 96u;
    const uint32_t dk = cfg.linear_key_head_dim ? cfg.linear_key_head_dim : 64u;
    const uint32_t dv = cfg.linear_value_head_dim ? cfg.linear_value_head_dim : 32u;
    const uint32_t vdim = vh * dv;
    const uint32_t kdim = kh * dk;
    const size_t gdp_stride = align256(static_cast<size_t>(vh) * dk * dv * sizeof(float));
    const size_t cv_stride = align256(3u * static_cast<size_t>(m_hh * vdim) * sizeof(uint16_t));
    const size_t ck_stride = align256(3u * static_cast<size_t>(m_hh * kdim) * sizeof(uint16_t));
    const size_t cq_stride = align256(3u * static_cast<size_t>(kdim) * sizeof(uint16_t));
    const size_t conv_slot_stride = cv_stride + ck_stride + cq_stride;

    st.gdp_bytes = static_cast<size_t>(n_gdp_slots) * gdp_stride;
    st.conv_bytes = static_cast<size_t>(n_gdp_slots) * conv_slot_stride;
    if (hipMalloc(&st.gdp_slab, std::max<size_t>(256u, st.gdp_bytes)) != hipSuccess ||
        hipMalloc(&st.conv_slab, std::max<size_t>(256u, st.conv_bytes)) != hipSuccess ||
        hipMemset(st.gdp_slab, 0, st.gdp_bytes) != hipSuccess ||
        hipMemset(st.conv_slab, 0, st.conv_bytes) != hipSuccess) {
        st.release();
        return Status::error(StatusCode::OutOfMemory, "failed allocating Dory2 GDP/conv state slabs");
    }
    st.gdp_state_ptrs.resize(n_gdp_slots);
    st.conv_v_ptrs.resize(n_gdp_slots);
    st.conv_k_ptrs.resize(n_gdp_slots);
    st.conv_q_ptrs.resize(n_gdp_slots);
    for (uint32_t i = 0; i < n_gdp_slots; ++i) {
        st.gdp_state_ptrs[i] = static_cast<uint8_t*>(st.gdp_slab) + i * gdp_stride;
        uint8_t* cb = static_cast<uint8_t*>(st.conv_slab) + i * conv_slot_stride;
        st.conv_v_ptrs[i] = cb;
        st.conv_k_ptrs[i] = cb + cv_stride;
        st.conv_q_ptrs[i] = cb + cv_stride + ck_stride;
    }
    return Status::ok();
}

enum class Dory2GraphStage : uint8_t { Full = 0, InOnly = 1, RecAndOut = 2 };

Status build_dory2_decoder_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                 const WeightStore& weights, const LoomContainer* loom_c,
                                 KvCache& kv, const Dory2RuntimeState& d2,
                                 uint32_t M, bool emit_lm_head,
                                 void* d_tok_ids, Graph& out_graph,
                                 std::vector<InputBind>& out_binds,
                                 void* d_greedy_tok = nullptr, void* d_emb_in = nullptr,
                                 void* d_gdp_snap = nullptr, void* d_conv_snap = nullptr,
                                 uint32_t snap_toks = 0u,
                                 Dory2GraphStage stage = Dory2GraphStage::Full,
                                 void* d_input_h_in = nullptr,
                                 bool emit_input_h = false,
                                 void* d_margin_tok = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::NotFound, "missing Dory2 weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };

    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t R = static_cast<int64_t>(cfg.loop_adapter_rank ? cfg.loop_adapter_rank : 256u);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t m_hh = static_cast<int64_t>(cfg.linear_num_householder ? cfg.linear_num_householder : 3u);
    const int64_t KH = static_cast<int64_t>(cfg.linear_num_key_heads ? cfg.linear_num_key_heads : 8u);
    const int64_t VH = static_cast<int64_t>(cfg.linear_num_value_heads ? cfg.linear_num_value_heads : 96u);
    const int64_t DK = static_cast<int64_t>(cfg.linear_key_head_dim ? cfg.linear_key_head_dim : 64u);
    const int64_t DV = static_cast<int64_t>(cfg.linear_value_head_dim ? cfg.linear_value_head_dim : 32u);
    const int64_t VDIM = VH * DV;
    const int64_t KDIM = KH * DK;
    const int64_t G_NORM = VDIM / KH; // 384 for Dory2.0-4B
    const bool kv_i8 = (kv.config().dtype == DType::INT8);
    const uint32_t max_seq = kv.config().max_seq_len;
    const bool run_in = (stage != Dory2GraphStage::RecAndOut);
    const bool run_rec_out = (stage != Dory2GraphStage::InOnly);
    const uint32_t gdp_base = run_in ? 0u : d2.n_gdp_in;
    const uint32_t n_snap_slots = run_in
        ? static_cast<uint32_t>(d2.gdp_state_ptrs.size())
        : (d2.num_loops * d2.n_gdp_rec + d2.n_gdp_out);
    const bool use_snap = run_rec_out && (d_gdp_snap != nullptr && d_conv_snap != nullptr && snap_toks > 0u);
    uint32_t gdp_snap_tid = 0, conv_snap_tid = 0;
    if (use_snap) {
        auto a256_sz = [](size_t n) -> size_t { return (n + 255u) & ~size_t{255u}; };
        const int64_t gdp_stride_elems = static_cast<int64_t>(
            a256_sz(static_cast<size_t>(VH * DK * DV) * sizeof(float)) / sizeof(float));
        const int64_t cv_e = static_cast<int64_t>(
            a256_sz(3u * static_cast<size_t>(m_hh * VDIM) * sizeof(uint16_t)) / sizeof(uint16_t));
        const int64_t ck_e = static_cast<int64_t>(
            a256_sz(3u * static_cast<size_t>(m_hh * KDIM) * sizeof(uint16_t)) / sizeof(uint16_t));
        const int64_t cq_e = static_cast<int64_t>(
            a256_sz(3u * static_cast<size_t>(KDIM) * sizeof(uint16_t)) / sizeof(uint16_t));
        const int64_t conv_slot_elems = cv_e + ck_e + cq_e;
        if (Status st = bind_in("d2_gdp_snap",
                                TensorDesc::make_dense(DType::FP32,
                                                       {static_cast<int64_t>(snap_toks),
                                                        static_cast<int64_t>(n_snap_slots) * gdp_stride_elems}),
                                d_gdp_snap, gdp_snap_tid); !st) return st;
        if (Status st = bind_in("d2_conv_snap",
                                TensorDesc::make_dense(DType::BF16,
                                                       {static_cast<int64_t>(snap_toks),
                                                        static_cast<int64_t>(n_snap_slots) * conv_slot_elems}),
                                d_conv_snap, conv_snap_tid); !st) return st;
    }

    uint32_t pos_tid = 0, seq_tid = 0;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_tid); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_tid); !st) return st;

    uint32_t h = 0;
    if (!run_in) {
        if (!d_input_h_in) {
            return Status::error(StatusCode::InvalidArg, "Dory2 RecAndOut stage requires d_input_h_in");
        }
        if (Status st = bind_in("input_h_in", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_input_h_in, h); !st) return st;
    } else if (d_emb_in) {
        if (Status st = bind_in("emb_in", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_emb_in, h); !st) return st;
    } else {
        uint32_t tok_tid = 0, w_emb = 0;
        if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_tid); !st) return st;
        if (Status st = bind_w("model.embed_tokens.weight", w_emb); !st) return st;
        std::vector<uint32_t> eo;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_tid}, 1, AttrMap{}, {}, eo); !st) return st;
        h = eo[0];
    }

    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    AttrMap gn_attrs;
    gn_attrs.set("eps", cfg.rms_norm_eps);
    gn_attrs.set("group_size", G_NORM);
    gn_attrs.set("gate_before_norm", true);

    auto linear = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        const WeightTensor* wt = weights.find(wn);
        if (!wt) return Status::error(StatusCode::NotFound, "missing Dory2 weight: " + wn);
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "Dory2 INT8 weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty()) return Status::error(StatusCode::VerifyFailed, "missing QMET: " + wn);
            const WeightTensor* ws = weights.find(qe->scale_tensor);
            if (!ws) return Status::error(StatusCode::NotFound, "missing INT8 scales: " + wn);
            uint32_t ws_tid = 0;
            if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x, w, ws_tid}, 1, qa, {}, o); !st) return st;
        } else if (wt->desc.dtype == DType::LLOYD3NZ) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "Dory2 LLOYD3NZ weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for Dory2 LLOYD3NZ weight: " + wn);
            }
            uint32_t ws_tid = 0, cb_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
            AttrMap pa;
            pa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0);
            pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            std::vector<uint32_t> ap_ins = {x};
            if (!qe->smooth_tensor.empty()) {
                uint32_t sm_tid = 0;
                if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                ap_ins.push_back(sm_tid);
            }
            std::vector<uint32_t> xp;
            if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
            AttrMap qa;
            qa.set("group_size", static_cast<int64_t>(qe->group_size));
            if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "linear", {x, w}, 1, lin_attrs, {}, o); !st) return st;
        }
        out = o[0];
        return Status::ok();
    };
    auto reshape = [&](uint32_t x, const std::vector<int64_t>& sh, uint32_t& out) -> Status {
        AttrMap a;
        a.set("shape", sh);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "reshape", {x}, 1, a, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto add = [&](uint32_t a, uint32_t b, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "add", {a, b}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    struct Dory2I8Meta {
        const WeightTensor* wt = nullptr;
        const WeightTensor* ws = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t rot_block = 0;
        int64_t rot_seed = 1337;
    };
    auto get_i8_meta = [&](const std::string& wn, Dory2I8Meta& m) -> bool {
        if (!loom_c) return false;
        const WeightTensor* wt = weights.find(wn);
        if (!wt || wt->desc.dtype != DType::INT8) return false;
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
        if (!qe || qe->scale_tensor.empty()) return false;
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws || ws->desc.dtype != DType::FP16) return false;
        m.wt = wt;
        m.ws = ws;
        m.qe = qe;
        m.rot_block = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        m.rot_seed = static_cast<int64_t>(qe->rot_seed);
        return true;
    };
    auto same_i8 = [](const Dory2I8Meta& a, const Dory2I8Meta& b) {
        return a.rot_block == b.rot_block && a.rot_seed == b.rot_seed;
    };
    auto emit_quant_a8 = [&](uint32_t x, const Dory2I8Meta& m, uint32_t& xq, uint32_t& xs) -> Status {
        AttrMap qa;
        qa.set("rot_block", m.rot_block);
        qa.set("rot_seed", m.rot_seed);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "act_rwht_quant_a8_pt", {x}, 2, qa, {}, o); !st) return st;
        xq = o[0];
        xs = o[1];
        return Status::ok();
    };
    auto emit_qkv_preq = [&](uint32_t xq, uint32_t xs,
                             const std::string& n0, const Dory2I8Meta& m0,
                             const std::string& n1, const Dory2I8Meta& m1,
                             const std::string& n2, const Dory2I8Meta& m2,
                             uint32_t& y0, uint32_t& y1, uint32_t& y2) -> Status {
        uint32_t w0 = 0, s0 = 0, w1 = 0, s1 = 0, w2 = 0, s2 = 0;
        if (Status st = bind_in(n0, m0.wt->desc, m0.wt->device_ptr, w0); !st) return st;
        if (Status st = bind_in(m0.qe->scale_tensor, m0.ws->desc, m0.ws->device_ptr, s0); !st) return st;
        if (Status st = bind_in(n1, m1.wt->desc, m1.wt->device_ptr, w1); !st) return st;
        if (Status st = bind_in(m1.qe->scale_tensor, m1.ws->desc, m1.ws->device_ptr, s1); !st) return st;
        if (Status st = bind_in(n2, m2.wt->desc, m2.wt->device_ptr, w2); !st) return st;
        if (Status st = bind_in(m2.qe->scale_tensor, m2.ws->desc, m2.ws->device_ptr, s2); !st) return st;
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv_preq",
                                    {xq, xs, w0, s0, w1, s1, w2, s2}, 3, AttrMap{}, {}, o); !st) return st;
        y0 = o[0]; y1 = o[1]; y2 = o[2];
        return Status::ok();
    };

    AttrMap sdpa_attrs;
    sdpa_attrs.set("scale", 1.0 / std::sqrt(static_cast<double>(D)));
    sdpa_attrs.set("causal", true);
    if (kv_i8) sdpa_attrs.set("sliding_window", int64_t{0});

    auto bind_kv_slot = [&](uint32_t kv_slot, const std::string& tag,
                            uint32_t& kc, uint32_t& vc, uint32_t& ks, uint32_t& vs) -> Status {
        if (Status st = bind_in(tag + "_kc", kv.kv_desc(), kv.layer_k(kv_slot), kc); !st) return st;
        if (Status st = bind_in(tag + "_vc", kv.kv_desc(), kv.layer_v(kv_slot), vc); !st) return st;
        if (kv_i8) {
            if (Status st = bind_in(tag + "_ks", kv.kv_scale_desc(), kv.layer_k_scale(kv_slot), ks); !st) return st;
            if (Status st = bind_in(tag + "_vs", kv.kv_scale_desc(), kv.layer_v_scale(kv_slot), vs); !st) return st;
        }
        return Status::ok();
    };

    auto run_layer = [&](uint32_t l, uint32_t& x, const Dory2LayerCondPtrs* cond,
                         uint32_t gdp_slot, uint32_t kv_slot, const std::string& tag) -> Status {
        const std::string pfx = "model.layers." + std::to_string(l) + ".";
        uint32_t hn = 0;
        if (!cond) {
            uint32_t wn = 0;
            if (Status st = bind_w(pfx + "norm.weight", wn); !st) return st;
            std::vector<uint32_t> no;
            if (Status st = gb.add_node("core", "rmsnorm", {x, wn}, 1, norm_attrs, {}, no); !st) return st;
            hn = no[0];
        } else {
            uint32_t wn = 0, sc = 0, be = 0, ad = 0;
            if (Status st = bind_w(pfx + "norm.weight", wn); !st) return st;
            if (Status st = bind_in(tag + "_sc", TensorDesc::make_dense(DType::BF16, {H}), cond->scale_in, sc); !st) return st;
            if (Status st = bind_in(tag + "_be", TensorDesc::make_dense(DType::BF16, {H}), cond->beta_in, be); !st) return st;
            if (Status st = bind_in(tag + "_ad", TensorDesc::make_dense(DType::BF16, {R}), cond->ad_gate, ad); !st) return st;
            const WeightTensor* down_wt = weights.find(pfx + "loop_conditioning.down_proj.weight");
            const WeightTensor* up_wt = weights.find(pfx + "loop_conditioning.up_proj.weight");
            if (M == 1u && H == 3072 && R == 256 && down_wt && up_wt &&
                down_wt->desc.dtype == DType::BF16 && up_wt->desc.dtype == DType::BF16) {
                uint32_t wd = 0, wu = 0;
                if (Status st = bind_w(pfx + "loop_conditioning.down_proj.weight", wd); !st) return st;
                if (Status st = bind_w(pfx + "loop_conditioning.up_proj.weight", wu); !st) return st;
                std::vector<uint32_t> fo;
                if (Status st = gb.add_node("core", "dory2_adaln_adapter",
                                            {x, wn, sc, be, wd, ad, wu}, 1, norm_attrs, {}, fo); !st) return st;
                hn = fo[0];
            } else {
                std::vector<uint32_t> ao;
                if (Status st = gb.add_node("core", "dory2_adaln", {x, wn, sc, be}, 1, norm_attrs, {}, ao); !st) return st;
                if (M >= 128 && (M % 128) == 0 && H == 3072 && R == 256 &&
                    down_wt->desc.dtype == DType::BF16 && up_wt->desc.dtype == DType::BF16) {
                    uint32_t wd = 0, wu = 0;
                    if (Status st = bind_w(pfx + "loop_conditioning.down_proj.weight", wd); !st) return st;
                    if (Status st = bind_w(pfx + "loop_conditioning.up_proj.weight", wu); !st) return st;
                    std::vector<uint32_t> dn, fo;
                    if (Status st = gb.add_node("core", "dory2_adapter_down",
                                                {ao[0], wd, ad}, 1, lin_attrs, {}, dn); !st) return st;
                    if (Status st = gb.add_node("core", "dory2_adapter_up",
                                                {dn[0], wu, ao[0]}, 1, lin_attrs, {}, fo); !st) return st;
                    hn = fo[0];
                } else {
                    std::vector<uint32_t> mg;
                    uint32_t dn = 0, up = 0;
                    if (Status st = linear(ao[0], pfx + "loop_conditioning.down_proj.weight", dn); !st) return st;
                    if (Status st = gb.add_node("core", "dory2_mul_vec", {dn, ad}, 1, AttrMap{}, {}, mg); !st) return st;
                    if (Status st = linear(mg[0], pfx + "loop_conditioning.up_proj.weight", up); !st) return st;
                    if (Status st = add(ao[0], up, hn); !st) return st;
                }
            }
        }

        const uint8_t kind = cfg.dory2_layer_kind(l);
        uint32_t mo = 0;
        if (kind == 3u) {
            const std::string mp = pfx + "mixer.";
            const WeightTensor* cw = weights.find(mp + "conv1d.weight");
            if (!cw || cw->desc.dtype != DType::BF16) {
                return Status::error(StatusCode::NotFound, "missing BF16 Dory2 conv1d.weight: " + mp);
            }
            const int64_t cv_c = m_hh * VDIM;
            const int64_t ck_c = m_hh * KDIM;
            const int64_t cq_c = KDIM;
            auto* cbase = static_cast<uint8_t*>(cw->device_ptr);
            uint32_t wcv = 0, wck = 0, wcq = 0, scv = 0, sck = 0, scq = 0, sgdp = 0;
            if (Status st = bind_in(tag + "_wcv", TensorDesc::make_dense(DType::BF16, {cv_c, 1, 4}), cbase, wcv); !st) return st;
            if (Status st = bind_in(tag + "_wck", TensorDesc::make_dense(DType::BF16, {ck_c, 1, 4}), cbase + cv_c * 8, wck); !st) return st;
            if (Status st = bind_in(tag + "_wcq", TensorDesc::make_dense(DType::BF16, {cq_c, 1, 4}), cbase + (cv_c + ck_c) * 8, wcq); !st) return st;
            if (Status st = bind_in(tag + "_scv", TensorDesc::make_dense(DType::BF16, {3, cv_c}), d2.conv_v_ptrs[gdp_base + gdp_slot], scv); !st) return st;
            if (Status st = bind_in(tag + "_sck", TensorDesc::make_dense(DType::BF16, {3, ck_c}), d2.conv_k_ptrs[gdp_base + gdp_slot], sck); !st) return st;
            if (Status st = bind_in(tag + "_scq", TensorDesc::make_dense(DType::BF16, {3, cq_c}), d2.conv_q_ptrs[gdp_base + gdp_slot], scq); !st) return st;
            if (Status st = bind_in(tag + "_sgdp", TensorDesc::make_dense(DType::FP32, {VH, DK, DV}), d2.gdp_state_ptrs[gdp_base + gdp_slot], sgdp); !st) return st;

            uint32_t vp = 0, kp = 0, qp = 0, zp = 0, ap = 0, bp = 0, alog = 0, dtb = 0, nw = 0;
            const std::string vn = mp + "v_proj.weight", kn = mp + "k_proj.weight", qn = mp + "q_proj.weight";
            const std::string zn = mp + "z_proj.weight", an = mp + "a_proj.weight", bn = mp + "b_proj.weight";
            Dory2I8Meta mv, mk, mq, mz, ma, mb;
            if (get_i8_meta(vn, mv) && get_i8_meta(kn, mk) && get_i8_meta(qn, mq) &&
                get_i8_meta(zn, mz) && get_i8_meta(an, ma) && get_i8_meta(bn, mb) &&
                same_i8(mv, mk) && same_i8(mv, mq) && same_i8(mv, mz) && same_i8(mv, ma) && same_i8(mv, mb)) {
                uint32_t xq = 0, xs = 0;
                if (Status st = emit_quant_a8(hn, mv, xq, xs); !st) return st;
                // Place v (9216) in slot 0 so M>=768 picks large-tile wmma 128x256x64.
                if (Status st = emit_qkv_preq(xq, xs, vn, mv, kn, mk, qn, mq, vp, kp, qp); !st) return st;
                if (Status st = emit_qkv_preq(xq, xs, zn, mz, bn, mb, an, ma, zp, bp, ap); !st) return st;
            } else {
                if (Status st = linear(hn, vn, vp); !st) return st;
                if (Status st = linear(hn, kn, kp); !st) return st;
                if (Status st = linear(hn, qn, qp); !st) return st;
                if (Status st = linear(hn, zn, zp); !st) return st;
                if (Status st = linear(hn, an, ap); !st) return st;
                if (Status st = linear(hn, bn, bp); !st) return st;
            }
            if (Status st = bind_w(mp + "A_log", alog); !st) return st;
            if (Status st = bind_w(mp + "dt_bias", dtb); !st) return st;
            if (Status st = bind_w(mp + "norm.weight", nw); !st) return st;

            uint32_t vc_t = 0, kc_t = 0, qc_t = 0;
            std::vector<uint32_t> gdp_o, gn_o;
            if (use_snap) {
                if ((cv_c % 8 != 0) || (ck_c % 8 != 0) || (cq_c % 8 != 0)) {
                    return Status::error(StatusCode::Unsupported, "Dory2 loop_draft snapshot requires conv dims divisible by 8");
                }
                uint32_t wvkq = 0;
                if (Status st = bind_in(tag + "_wvkq", TensorDesc::make_dense(DType::BF16, {cv_c + ck_c + cq_c, 1, 4}), cbase, wvkq); !st) return st;
                AttrMap snap_attrs;
                snap_attrs.set("slot", static_cast<int64_t>(gdp_slot));
                snap_attrs.set("n_slots", static_cast<int64_t>(n_snap_slots));
                std::vector<uint32_t> vkqc;
                if (Status st = gb.add_node("core", "dory2_conv1d_silu_vkq_snap",
                                            {vp, kp, qp, wvkq, scv, sck, scq, pos_tid, conv_snap_tid},
                                            3, snap_attrs, {}, vkqc); !st) return st;
                vc_t = vkqc[0]; kc_t = vkqc[1]; qc_t = vkqc[2];
                uint32_t v4 = 0, k4 = 0, q3 = 0, b3 = 0, o2 = 0;
                if (Status st = reshape(vc_t, {Mi, m_hh, VH, DV}, v4); !st) return st;
                if (Status st = reshape(kc_t, {Mi, m_hh, KH, DK}, k4); !st) return st;
                if (Status st = reshape(qc_t, {Mi, KH, DK}, q3); !st) return st;
                if (Status st = reshape(bp, {Mi, m_hh, VH}, b3); !st) return st;
                if (Status st = gb.add_node("core", "dory2_gdp_snap",
                                            {q3, k4, v4, ap, b3, alog, dtb, sgdp, gdp_snap_tid},
                                            1, snap_attrs, {}, gdp_o); !st) return st;
                if (Status st = reshape(gdp_o[0], {Mi, VDIM}, o2); !st) return st;
                if (Status st = gb.add_node("core", "dory2_gated_rmsnorm", {o2, zp, nw}, 1, gn_attrs, {}, gn_o); !st) return st;
                if (Status st = linear(gn_o[0], mp + "out_proj.weight", mo); !st) return st;
            } else {
                if ((cv_c % 8 == 0) && (ck_c % 8 == 0) && (cq_c % 8 == 0)) {
                    uint32_t wvkq = 0;
                    if (Status st = bind_in(tag + "_wvkq", TensorDesc::make_dense(DType::BF16, {cv_c + ck_c + cq_c, 1, 4}), cbase, wvkq); !st) return st;
                    std::vector<uint32_t> vkqc;
                    if (Status st = gb.add_node("core", "dory2_conv1d_silu_vkq", {vp, kp, qp, wvkq, scv, sck, scq, pos_tid}, 3, AttrMap{}, {}, vkqc); !st) return st;
                    vc_t = vkqc[0]; kc_t = vkqc[1]; qc_t = vkqc[2];
                } else {
                    std::vector<uint32_t> vc, kc, qc;
                    if (Status st = gb.add_node("core", "dory2_conv1d_silu", {vp, wcv, scv, pos_tid}, 1, AttrMap{}, {}, vc); !st) return st;
                    if (Status st = gb.add_node("core", "dory2_conv1d_silu", {kp, wck, sck, pos_tid}, 1, AttrMap{}, {}, kc); !st) return st;
                    if (Status st = gb.add_node("core", "dory2_conv1d_silu", {qp, wcq, scq, pos_tid}, 1, AttrMap{}, {}, qc); !st) return st;
                    vc_t = vc[0]; kc_t = kc[0]; qc_t = qc[0];
                }

                uint32_t v4 = 0, k4 = 0, q3 = 0, b3 = 0, o2 = 0;
                if (Status st = reshape(vc_t, {Mi, m_hh, VH, DV}, v4); !st) return st;
                if (Status st = reshape(kc_t, {Mi, m_hh, KH, DK}, k4); !st) return st;
                if (Status st = reshape(qc_t, {Mi, KH, DK}, q3); !st) return st;
                if (Status st = reshape(bp, {Mi, m_hh, VH}, b3); !st) return st;
                if (Status st = gb.add_node("core", "dory2_gdp", {q3, k4, v4, ap, b3, alog, dtb, sgdp}, 1, AttrMap{}, {}, gdp_o); !st) return st;
                if (Status st = reshape(gdp_o[0], {Mi, VDIM}, o2); !st) return st;
                if (Status st = gb.add_node("core", "dory2_gated_rmsnorm", {o2, zp, nw}, 1, gn_attrs, {}, gn_o); !st) return st;
                if (Status st = linear(gn_o[0], mp + "out_proj.weight", mo); !st) return st;
            }
        } else if (kind == 1u) {
            const std::string mp = pfx + "mixer.";
            uint32_t qp = 0, kp = 0, vp = 0, q3 = 0, k3 = 0, v3 = 0, o2 = 0;
            const std::string qn = mp + "q_proj.weight", kn = mp + "k_proj.weight", vn = mp + "v_proj.weight";
            Dory2I8Meta mq, mk, mv;
            if (get_i8_meta(qn, mq) && get_i8_meta(kn, mk) && get_i8_meta(vn, mv) &&
                same_i8(mq, mk) && same_i8(mq, mv)) {
                uint32_t xq = 0, xs = 0;
                if (Status st = emit_quant_a8(hn, mq, xq, xs); !st) return st;
                if (Status st = emit_qkv_preq(xq, xs, qn, mq, kn, mk, vn, mv, qp, kp, vp); !st) return st;
            } else {
                if (Status st = linear(hn, qn, qp); !st) return st;
                if (Status st = linear(hn, kn, kp); !st) return st;
                if (Status st = linear(hn, vn, vp); !st) return st;
            }
            if (Status st = reshape(qp, {Mi, HQ, D}, q3); !st) return st;
            if (Status st = reshape(kp, {Mi, HKV, D}, k3); !st) return st;
            if (Status st = reshape(vp, {Mi, HKV, D}, v3); !st) return st;
            uint32_t kc = 0, vc = 0, ks = 0, vs = 0;
            if (Status st = bind_kv_slot(kv_slot, tag, kc, vc, ks, vs); !st) return st;
            std::vector<uint32_t> no_out, ao;
            if (kv_i8) {
                if (Status st = gb.add_node("core", "kv_append_i8", {k3, v3, kc, vc, ks, vs, pos_tid}, 0, AttrMap{}, {}, no_out); !st) return st;
                if (Status st = gb.add_node("core", "sdpa_kv_i8", {q3, kc, vc, ks, vs, seq_tid}, 1, sdpa_attrs, {}, ao); !st) return st;
            } else {
                if (Status st = gb.add_node("core", "kv_append", {k3, v3, kc, vc, pos_tid}, 0, AttrMap{}, {}, no_out); !st) return st;
                if (Status st = gb.add_node("core", "sdpa", {q3, kc, vc, seq_tid}, 1, sdpa_attrs, {}, ao); !st) return st;
            }
            if (Status st = reshape(ao[0], {Mi, HQ * D}, o2); !st) return st;
            if (Status st = linear(o2, mp + "o_proj.weight", mo); !st) return st;
        } else {
            const std::string mp = pfx + "mixer.";
            const std::string dn = mp + "down_proj.weight";
            uint32_t up = 0;
            if (Status st = linear(hn, mp + "up_proj.weight", up); !st) return st;
            Dory2I8Meta md;
            if (get_i8_meta(dn, md) && md.wt->desc.dims[1] == 12288 &&
                (md.rot_block == 0 || md.rot_block == 128)) {
                AttrMap qa;
                qa.set("rot_block", md.rot_block);
                qa.set("rot_seed", md.rot_seed);
                std::vector<uint32_t> rq;
                if (Status st = gb.add_node("core", "relu2_rwht_quant_a8", {up}, 2, qa, {}, rq); !st) return st;
                uint32_t wd = 0, sd = 0;
                if (Status st = bind_in(dn, md.wt->desc, md.wt->device_ptr, wd); !st) return st;
                if (Status st = bind_in(md.qe->scale_tensor, md.ws->desc, md.ws->device_ptr, sd); !st) return st;
                std::vector<uint32_t> o;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_preq", {rq[0], rq[1], wd, sd}, 1, AttrMap{}, {}, o); !st) return st;
                mo = o[0];
            } else {
                std::vector<uint32_t> r2;
                if (Status st = gb.add_node("core", "relu2", {up}, 1, AttrMap{}, {}, r2); !st) return st;
                if (Status st = linear(r2[0], dn, mo); !st) return st;
            }
        }

        if (!cond) return add(x, mo, x);
        uint32_t go = 0;
        if (Status st = bind_in(tag + "_go", TensorDesc::make_dense(DType::BF16, {H}), cond->gate_out, go); !st) return st;
        std::vector<uint32_t> ro;
        if (Status st = gb.add_node("core", "dory2_res_gate", {x, mo, go}, 1, AttrMap{}, {}, ro); !st) return st;
        x = ro[0];
        return Status::ok();
    };

    const uint32_t n_in = cfg.n_input_layers;
    const uint32_t n_rec = cfg.n_recurrent_layers;
    uint32_t gdp_cursor = 0u, kv_cursor = run_in ? 0u : d2.n_attn_in;
    (void)max_seq;

    if (run_in) {
        for (uint32_t l = 0; l < n_in; ++l) {
            const uint8_t kind = cfg.dory2_layer_kind(l);
            const uint32_t gs = (kind == 3u) ? gdp_cursor++ : 0u;
            const uint32_t ks = (kind == 1u) ? kv_cursor++ : 0u;
            if (Status st = run_layer(l, h, nullptr, gs, ks, "in_l" + std::to_string(l)); !st) return st;
        }
    }
    const uint32_t input_h = h;
    if (stage == Dory2GraphStage::InOnly) {
        if (Status st = gb.mark_output(input_h, "input_h"); !st) return st;
        return gb.finalize(out_graph);
    }
    uint32_t state = input_h;

    uint32_t su_alpha_tid = 0, su_bias_tid = 0, seam_nw_tid = 0;
    if (Status st = bind_in("d2_su_alpha", TensorDesc::make_dense(DType::BF16, {H}), d2.su_base_alpha, su_alpha_tid); !st) return st;
    if (Status st = bind_w("model.state_update.proj.bias", su_bias_tid); !st) return st;
    if (d2.num_loops > 1u) {
        if (Status st = bind_w("model.loop_seam.entry_norm.weight", seam_nw_tid); !st) return st;
    }
    const uint32_t kv_rec_base = kv_cursor;
    for (uint32_t loop = 0; loop < d2.num_loops; ++loop) {
        const std::string lt = "lp" + std::to_string(loop);
        uint32_t entry = 0;
        if (Status st = add(state, input_h, entry); !st) return st;
        uint32_t x = entry;
        if (loop > 0u) {
            uint32_t sg = 0, sb = 0, sm = 0;
            if (Status st = bind_in(lt + "_sg", TensorDesc::make_dense(DType::BF16, {H}), d2.seam_cond[loop].entry_gamma, sg); !st) return st;
            if (Status st = bind_in(lt + "_sb", TensorDesc::make_dense(DType::BF16, {H}), d2.seam_cond[loop].entry_beta, sb); !st) return st;
            if (Status st = bind_in(lt + "_sm", TensorDesc::make_dense(DType::BF16, {H}), d2.seam_cond[loop].input_mix, sm); !st) return st;
            std::vector<uint32_t> al, mx;
            if (Status st = gb.add_node("core", "dory2_adaln", {entry, seam_nw_tid, sg, sb}, 1, norm_attrs, {}, al); !st) return st;
            if (Status st = gb.add_node("core", "dory2_res_gate", {al[0], input_h, sm}, 1, AttrMap{}, {}, mx); !st) return st;
            x = mx[0];
        }
        uint32_t rec_attn_i = 0u;
        for (uint32_t l = n_in; l < n_in + n_rec; ++l) {
            const uint8_t kind = cfg.dory2_layer_kind(l);
            const uint32_t gs = (kind == 3u) ? gdp_cursor++ : 0u;
            const uint32_t ks = (kind == 1u)
                ? (kv_rec_base + (d2.last_loop_kv ? 0u : loop * d2.n_attn_rec) + rec_attn_i++)
                : 0u;
            const Dory2LayerCondPtrs& lc = d2.rec_cond[static_cast<size_t>(loop) * n_rec + (l - n_in)];
            if (Status st = run_layer(l, x, &lc, gs, ks, lt + "_l" + std::to_string(l)); !st) return st;
        }
        uint32_t su_proj = 0, exit_g = 0;
        if (Status st = linear(entry, "model.state_update.proj.weight", su_proj); !st) return st;
        if (Status st = bind_in(lt + "_xg", TensorDesc::make_dense(DType::BF16, {H}), d2.seam_cond[loop].exit_gate, exit_g); !st) return st;
        std::vector<uint32_t> so;
        if (Status st = gb.add_node("core", "dory2_state_exit",
                                    {state, x, su_proj, su_bias_tid, su_alpha_tid, exit_g}, 1, AttrMap{}, {}, so); !st) return st;
        state = so[0];
    }
    kv_cursor = kv_rec_base + (d2.last_loop_kv ? 1u : d2.num_loops) * d2.n_attn_rec;

    h = state;
    for (uint32_t l = n_in + n_rec; l < cfg.num_hidden_layers; ++l) {
        const uint8_t kind = cfg.dory2_layer_kind(l);
        const uint32_t gs = (kind == 3u) ? gdp_cursor++ : 0u;
        const uint32_t ks = (kind == 1u) ? kv_cursor++ : 0u;
        const Dory2LayerCondPtrs& lc = d2.out_cond[l - (n_in + n_rec)];
        if (Status st = run_layer(l, h, &lc, gs, ks, "out_l" + std::to_string(l)); !st) return st;
    }

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        return gb.finalize(out_graph);
    }
    uint32_t wn_f = 0, logits = 0;
    if (Status st = bind_w("model.norm_f.weight", wn_f); !st) return st;
    std::vector<uint32_t> no;
    if (Status st = gb.add_node("core", "rmsnorm", {h, wn_f}, 1, norm_attrs, {}, no); !st) return st;
    if (Status st = linear(no[0], choose_lm_head_weight_name(cfg, weights), logits); !st) return st;
    if (Status st = gb.mark_output(logits, "logits"); !st) return st;
    if (d_margin_tok && !d_greedy_tok) {
        return Status::error(StatusCode::InvalidArg, "Dory2 margin output requires greedy token output");
    }
    if (d_greedy_tok) {
        std::vector<uint32_t> am;
        if (d_margin_tok) {
            if (Status st = gb.add_node("core", "dflash2_top2", {logits}, 2, AttrMap{}, {}, am); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "argmax", {logits}, 1, AttrMap{}, {}, am); !st) return st;
        }
        if (Status st = gb.mark_output(am[0], "greedy_tok"); !st) return st;
        if (d_margin_tok) {
            if (Status st = gb.mark_output(am[1], "margin"); !st) return st;
        }
    }
    if (emit_input_h) {
        if (Status st = gb.mark_output(input_h, "input_h"); !st) return st;
    }
    return gb.finalize(out_graph);
}

Status build_lfm2_moe_decoder_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                    const WeightStore& weights, const LoomContainer* loom_c,
                                    int32_t act_group_override, KvCache& kv, uint32_t M,
                                    bool emit_lm_head, void* d_tok_ids,
                                    void* d_cos_full, void* d_sin_full,
                                    void* d_cos_slide, void* d_sin_slide,
                                    const std::vector<void*>& conv_states,
                                    Graph& out_graph, std::vector<InputBind>& out_binds,
                                    void* d_greedy_tok = nullptr, void* d_emb_in = nullptr,
                                    const std::vector<int32_t>* tap_layers = nullptr,
                                    bool emit_conv_gated = false,
                                    ExpertTier* expert_tier = nullptr,
                                    bool full_stage_experts = false) {
    GraphBuilder gb(opset, "core", 2);
    MixedMoeCtx mixed_ctx(gb, weights, loom_c, act_group_override);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM2 MoE weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    const uint32_t conv_k = cfg.conv_cache_size ? cfg.conv_cache_size : 3u;
    if (M == 0 || cfg.num_hidden_layers == 0 ||
        (cfg.head_dim != 64 && cfg.head_dim != 128) ||
        cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0 ||
        (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 ||
        (conv_k != 3u && conv_k != 7u)) {
        return Status::error(StatusCode::Unsupported,
                             "unsupported LFM2 MoE dimensions (expects head_dim in {64,128}, conv_L_cache in {3,7})");
    }
    if (kv.kv_desc().dtype != DType::BF16) {
        return Status::error(StatusCode::Unsupported, "LFM2 MoE currently requires BF16 KV cache");
    }

    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t QDIM = HQ * D;
    const uint32_t max_seq = kv.config().max_seq_len;

    uint32_t pos_tid = 0, seq_tid = 0;
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_tid); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_tid); !st) return st;
    uint32_t cos_full = 0, sin_full = 0, cos_slide = 0, sin_slide = 0;
    if (Status st = bind_in("cos_full", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_cos_full, cos_full); !st) return st;
    if (Status st = bind_in("sin_full", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_sin_full, sin_full); !st) return st;
    if (Status st = bind_in("cos_slide", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_cos_slide, cos_slide); !st) return st;
    if (Status st = bind_in("sin_slide", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(max_seq), D / 2}), d_sin_slide, sin_slide); !st) return st;

    uint32_t w_emb = 0;
    uint32_t h = 0;
    if (d_emb_in) {
        if (Status st = bind_in("emb_in", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_emb_in, h); !st) return st;
    } else {
        uint32_t tok_tid = 0;
        if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_tid); !st) return st;
        if (Status st = bind_w("model.embed_tokens.weight", w_emb); !st) return st;
        std::vector<uint32_t> eo;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_tid}, 1, AttrMap{}, {}, eo); !st) return st;
        h = eo[0];
    }

    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    AttrMap lin_attrs;
    lin_attrs.set("trans_b", true);
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", D);
    rope_attrs.set("interleaved", false);

    auto rmsnorm = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "rmsnorm", {x, w}, 1, norm_attrs, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto linear = [&](uint32_t x, const std::string& wn, uint32_t& out) -> Status {
        const WeightTensor* wt = weights.find(wn);
        if (!wt) return Status::error(StatusCode::NotFound, "missing LFM2 MoE weight: " + wn);
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        std::vector<uint32_t> o;
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM2 MoE INT4 weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM2 MoE INT4 weight: " + wn);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            int64_t ag = act_group_override;
            if (ag < 0) {
                if (rb == 128 && wg == k_dim) ag = 0;
                else if (rb == 128) ag = 128;
                else ag = 32;
            }
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x, w, ws_tid}, 1, qa, {}, o); !st) return st;
        } else if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM2 MoE INT8 weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM2 MoE INT8 weight: " + wn);
            }
            const WeightTensor* ws = weights.find(qe->scale_tensor);
            if (!ws) return Status::error(StatusCode::NotFound, "missing LFM2 MoE INT8 scales: " + wn);
            uint32_t ws_tid = 0;
            if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x, w, ws_tid}, 1, qa, {}, o); !st) return st;
        } else if (wt->desc.dtype == DType::LLOYD3NZ) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM2 MoE LLOYD3NZ weight requires .loom QMET: " + wn);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
            if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM2 MoE LLOYD3NZ weight: " + wn);
            }
            uint32_t ws_tid = 0, cb_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
            AttrMap pa;
            pa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0);
            pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            std::vector<uint32_t> ap_ins = {x};
            if (!qe->smooth_tensor.empty()) {
                uint32_t sm_tid = 0;
                if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                ap_ins.push_back(sm_tid);
            }
            std::vector<uint32_t> xp;
            if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
            AttrMap qa;
            qa.set("group_size", static_cast<int64_t>(qe->group_size));
            if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "linear", {x, w}, 1, lin_attrs, {}, o); !st) return st;
        }
        out = o[0];
        return Status::ok();
    };
    auto reshape = [&](uint32_t x, const std::vector<int64_t>& sh, uint32_t& out) -> Status {
        AttrMap a;
        a.set("shape", sh);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "reshape", {x}, 1, a, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto add = [&](uint32_t a_tid, uint32_t b_tid, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "add", {a_tid, b_tid}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };
    auto mul = [&](uint32_t a_tid, uint32_t b_tid, uint32_t& out) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "mul", {a_tid, b_tid}, 1, AttrMap{}, {}, o); !st) return st;
        out = o[0];
        return Status::ok();
    };

    struct LfmI8Meta {
        const LoomQuantEntry* qe = nullptr;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    struct LfmI4Meta {
        const WeightTensor* wt = nullptr;
        const LoomQuantEntry* qe = nullptr;
        int64_t wg = 0;
        int64_t ag = 0;
        int64_t rb = 0;
        int64_t seed = 1337;
    };
    auto get_i8_meta = [&](const std::string& wn, LfmI8Meta& m) -> bool {
        const WeightTensor* wt = weights.find(wn);
        if (!wt || wt->desc.dtype != DType::INT8 || wt->desc.rank != 2 || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wn);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        const WeightTensor* ws = weights.find(m.qe->scale_tensor);
        if (!ws || ws->desc.dtype != DType::FP16 || ws->desc.rank != 1 ||
            ws->desc.dims[0] != wt->desc.dims[0]) return false;
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        if (m.rb != 0 && m.rb != 128) return false;
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto get_i4_meta = [&](const std::string& wname, LfmI4Meta& m, bool force_grouped_act) -> bool {
        m.wt = weights.find(wname);
        if (!m.wt || m.wt->desc.dtype != DType::INT4_SYM_G || !loom_c) return false;
        m.qe = loom_c->find_quant_for_tensor(wname);
        if (!m.qe || m.qe->scale_tensor.empty()) return false;
        m.wg = static_cast<int64_t>(m.qe->group_size);
        const int64_t k_dim = m.wt->desc.dims[m.wt->desc.rank - 1];
        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
        m.ag = act_group_override;
        if (m.ag < 0) {
            if (m.rb == 128 && m.wg == k_dim) m.ag = force_grouped_act ? 128 : 0;
            else if (m.rb == 128) m.ag = 128;
            else m.ag = 32;
        } else if (force_grouped_act && m.ag == 0) {
            m.ag = 128;
        }
        m.seed = static_cast<int64_t>(m.qe->rot_seed);
        return true;
    };
    auto same_i8 = [](const LfmI8Meta& a, const LfmI8Meta& b) -> bool {
        return a.rb == b.rb && a.seed == b.seed;
    };
    auto same_i4 = [](const LfmI4Meta& a, const LfmI4Meta& b) -> bool {
        return a.wg == b.wg && a.ag == b.ag && a.rb == b.rb && a.seed == b.seed &&
               a.wt->desc.dims[a.wt->desc.rank - 1] == b.wt->desc.dims[b.wt->desc.rank - 1];
    };
    auto bind_scale = [&](const std::string& sn, uint32_t& tid) -> Status {
        const WeightTensor* ws = weights.find(sn);
        if (!ws) return Status::error(StatusCode::NotFound, "missing LFM2 MoE scales: " + sn);
        return bind_in(sn, ws->desc, ws->device_ptr, tid);
    };
    auto rmsnorm_quant = [&](uint32_t x, bool has_delta, uint32_t delta,
                             const std::string& wn, const LfmI8Meta& m,
                             uint32_t& h_out, uint32_t& xq, uint32_t& xs) -> Status {
        uint32_t w = 0;
        if (Status st = bind_w(wn, w); !st) return st;
        AttrMap qa;
        qa.set("eps", cfg.rms_norm_eps);
        qa.set("group_size", H);
        qa.set("act_group_size", static_cast<int64_t>(0));
        qa.set("rot_block", m.rb);
        qa.set("rot_seed", m.seed);
        qa.set("bf16_round", true);
        std::vector<uint32_t> o;
        if (has_delta) {
            if (Status st = gb.add_node("core", "add_rmsnorm_rwht_quant_a8", {x, delta, w}, 4, qa, {}, o); !st) return st;
            h_out = o[0]; xq = o[1]; xs = o[2];
        } else {
            if (Status st = gb.add_node("core", "rmsnorm_rwht_quant_a8", {x, w}, 3, qa, {}, o); !st) return st;
            h_out = x; xq = o[0]; xs = o[1];
        }
        return Status::ok();
    };

    auto get_l3_dense = [&](const std::string& wn, const LoomQuantEntry*& qe_out,
                            int64_t& g_out, int64_t& rb_out, int64_t& seed_out) -> bool {
        const WeightTensor* w = weights.find(wn);
        if (!w || w->desc.dtype != DType::LLOYD3NZ || w->desc.rank != 2 || !loom_c) return false;
        qe_out = loom_c->find_quant_for_tensor(wn);
        if (!qe_out || qe_out->scale_tensor.empty() || qe_out->codebook_tensor.empty()) return false;
        g_out = static_cast<int64_t>(qe_out->group_size);
        rb_out = (qe_out->rot_kind == "rwht") ? static_cast<int64_t>(qe_out->rot_block) : 0;
        seed_out = static_cast<int64_t>(qe_out->rot_seed);
        return (g_out == 32 || g_out == 64) && (rb_out == 0 || rb_out == 128);
    };

    const TensorDesc kv_desc = kv.kv_desc();
    std::vector<int32_t> tap_list;
    std::vector<int32_t> tap_slot_by_layer;
    std::vector<uint32_t> tap_tids;
    if (tap_layers && !tap_layers->empty()) {
        tap_list = *tap_layers;
        tap_tids.assign(tap_list.size(), kInvalidId);
        tap_slot_by_layer.assign(cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < tap_list.size(); ++i) {
            const int32_t tl = tap_list[i];
            if (tl < 0 || static_cast<uint32_t>(tl) >= cfg.num_hidden_layers) {
                return Status::error(StatusCode::InvalidArg, "LFM2 MoE target tap layer id out of range");
            }
            tap_slot_by_layer[static_cast<size_t>(tl)] = static_cast<int32_t>(i);
        }
    }
    std::vector<std::pair<int32_t, uint32_t>> conv_gated_tids;
    const bool allow_fused_norm_q = (M <= 16u) && ((H % 128) == 0);
    uint32_t pending_add_delta = kInvalidId;
    bool has_pending_add = false;
    auto flush_pending_add = [&](uint32_t completed_layer) -> Status {
        if (!has_pending_add) return Status::ok();
        if (Status st = add(h, pending_add_delta, h); !st) return st;
        if (!tap_list.empty() && tap_slot_by_layer[completed_layer] >= 0) {
            tap_tids[static_cast<size_t>(tap_slot_by_layer[completed_layer])] = h;
        }
        has_pending_add = false;
        return Status::ok();
    };

    uint32_t next_kv_slot = 0u;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const uint8_t kind = cfg.lfm3_layer_kind(l);
        const std::string p = "model.layers." + std::to_string(l) + ".";
        uint32_t op_norm = 0, op_xq = 0, op_xs = 0;
        bool fused_op_q = false;
        LfmI8Meta m_in, mq, mk, mv;
        if (allow_fused_norm_q) {
            if (kind == 0) {
                fused_op_q = get_i8_meta(p + "conv.in_proj.weight", m_in);
            } else {
                fused_op_q = get_i8_meta(p + "self_attn.q_proj.weight", mq) &&
                             get_i8_meta(p + "self_attn.k_proj.weight", mk) &&
                             get_i8_meta(p + "self_attn.v_proj.weight", mv) &&
                             same_i8(mq, mk) && same_i8(mq, mv);
            }
        }
        if (fused_op_q) {
            const bool had_pending = has_pending_add;
            uint32_t h_next = h;
            if (Status st = rmsnorm_quant(h, had_pending, pending_add_delta,
                                          p + "operator_norm.weight",
                                          kind == 0 ? m_in : mq,
                                          h_next, op_xq, op_xs); !st) return st;
            h = h_next;
            if (had_pending) {
                if (!tap_list.empty() && tap_slot_by_layer[l - 1] >= 0) {
                    tap_tids[static_cast<size_t>(tap_slot_by_layer[l - 1])] = h;
                }
                has_pending_add = false;
            }
        } else {
            if (Status st = flush_pending_add(l - 1); !st) return st;
            if (Status st = rmsnorm(h, p + "operator_norm.weight", op_norm); !st) return st;
        }

        uint32_t op_out = 0;
        if (kind == 0) {
            uint32_t in_proj = 0;
            if (fused_op_q) {
                uint32_t w_in = 0, ws_in = 0;
                if (Status st = bind_w(p + "conv.in_proj.weight", w_in); !st) return st;
                if (Status st = bind_scale(m_in.qe->scale_tensor, ws_in); !st) return st;
                std::vector<uint32_t> o;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_preq", {op_xq, op_xs, w_in, ws_in}, 1, AttrMap{}, {}, o); !st) return st;
                in_proj = o[0];
            } else {
                if (Status st = linear(op_norm, p + "conv.in_proj.weight", in_proj); !st) return st;
            }
            AttrMap sa;
            sa.set("axis", static_cast<int64_t>(1));
            sa.set("sizes", std::vector<int64_t>{H, H, H});
            std::vector<uint32_t> sp;
            if (Status st = gb.add_node("core", "split_axis", {in_proj}, 3, sa, {}, sp); !st) return st;
            uint32_t bx = 0;
            if (Status st = mul(sp[0], sp[2], bx); !st) return st;
            if (emit_conv_gated) conv_gated_tids.emplace_back(static_cast<int32_t>(l), bx);
            if (l >= conv_states.size() || !conv_states[l]) {
                return Status::error(StatusCode::Internal, "LFM2 MoE missing conv state buffer for layer " + std::to_string(l));
            }
            uint32_t w_conv = 0, st_tid = 0;
            if (Status st = bind_w(p + "conv.conv.weight", w_conv); !st) return st;
            const std::string sname = "conv_state_l" + std::to_string(l);
            if (Status st = bind_in(sname, TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(conv_k - 1u), H}),
                                    conv_states[l], st_tid); !st) return st;
            std::vector<uint32_t> co;
            if (Status st = gb.add_node("core", "lfm3_shortconv", {bx, w_conv, st_tid, pos_tid}, 1, AttrMap{}, {}, co); !st) return st;
            uint32_t y = 0;
            if (Status st = mul(sp[1], co[0], y); !st) return st;
            if (Status st = linear(y, p + "conv.out_proj.weight", op_out); !st) return st;
        } else {
            uint32_t q_lin = 0, k_lin = 0, v_lin = 0;
            bool fused_qkv = false;
            if (fused_op_q) {
                uint32_t wq = 0, wsq = 0, wk = 0, wsk = 0, wv = 0, wsv = 0;
                if (Status st = bind_w(p + "self_attn.q_proj.weight", wq); !st) return st;
                if (Status st = bind_scale(mq.qe->scale_tensor, wsq); !st) return st;
                if (Status st = bind_w(p + "self_attn.k_proj.weight", wk); !st) return st;
                if (Status st = bind_scale(mk.qe->scale_tensor, wsk); !st) return st;
                if (Status st = bind_w(p + "self_attn.v_proj.weight", wv); !st) return st;
                if (Status st = bind_scale(mv.qe->scale_tensor, wsv); !st) return st;
                std::vector<uint32_t> qo;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv_preq",
                                            {op_xq, op_xs, wq, wsq, wk, wsk, wv, wsv}, 3, AttrMap{}, {}, qo); !st) return st;
                q_lin = qo[0]; k_lin = qo[1]; v_lin = qo[2];
                fused_qkv = true;
            } else {
                const std::string qn = p + "self_attn.q_proj.weight";
                const std::string kn = p + "self_attn.k_proj.weight";
                const std::string vn = p + "self_attn.v_proj.weight";
                const LoomQuantEntry *qeq = nullptr, *qek = nullptr, *qev = nullptr;
                int64_t qg = 0, qrb = 0, qsd = 0, kg = 0, krb = 0, ksd = 0, vg = 0, vrb = 0, vsd = 0;
                if (get_l3_dense(qn, qeq, qg, qrb, qsd) &&
                    get_l3_dense(kn, qek, kg, krb, ksd) &&
                    get_l3_dense(vn, qev, vg, vrb, vsd) &&
                    qg == kg && qg == vg) {
                    uint32_t wq_t = 0, wsq_t = 0, cbq_t = 0;
                    uint32_t wk_t = 0, wsk_t = 0, cbk_t = 0;
                    uint32_t wv_t = 0, wsv_t = 0, cbv_t = 0;
                    if (Status st = bind_w(qn, wq_t); !st) return st;
                    if (Status st = bind_w(qeq->scale_tensor, wsq_t); !st) return st;
                    if (Status st = bind_w(qeq->codebook_tensor, cbq_t); !st) return st;
                    if (Status st = bind_w(kn, wk_t); !st) return st;
                    if (Status st = bind_w(qek->scale_tensor, wsk_t); !st) return st;
                    if (Status st = bind_w(qek->codebook_tensor, cbk_t); !st) return st;
                    if (Status st = bind_w(vn, wv_t); !st) return st;
                    if (Status st = bind_w(qev->scale_tensor, wsv_t); !st) return st;
                    if (Status st = bind_w(qev->codebook_tensor, cbv_t); !st) return st;
                    auto emit_prep = [&](const LoomQuantEntry* qe, int64_t rb, int64_t sd, uint32_t& out_tid) -> Status {
                        AttrMap pa;
                        pa.set("rot_block", rb);
                        pa.set("rot_seed", sd);
                        std::vector<uint32_t> ap_ins = {op_norm};
                        if (!qe->smooth_tensor.empty()) {
                            uint32_t sm_tid = 0;
                            if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                            ap_ins.push_back(sm_tid);
                        }
                        std::vector<uint32_t> xp;
                        if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
                        out_tid = xp[0];
                        return Status::ok();
                    };
                    const bool shared_prep = qeq->smooth_tensor == qek->smooth_tensor &&
                        qeq->smooth_tensor == qev->smooth_tensor &&
                        qrb == krb && qrb == vrb && qsd == ksd && qsd == vsd;
                    uint32_t xpq = 0, xpk = 0, xpv = 0;
                    if (shared_prep) {
                        if (Status st = emit_prep(qeq, qrb, qsd, xpq); !st) return st;
                        xpk = xpq;
                        xpv = xpq;
                    } else {
                        if (Status st = emit_prep(qeq, qrb, qsd, xpq); !st) return st;
                        if (Status st = emit_prep(qek, krb, ksd, xpk); !st) return st;
                        if (Status st = emit_prep(qev, vrb, vsd, xpv); !st) return st;
                    }
                    AttrMap qa;
                    qa.set("group_size", qg);
                    std::vector<uint32_t> qkv_ins = {xpq, wq_t, wsq_t, cbq_t,
                                                     wk_t, wsk_t, cbk_t,
                                                     wv_t, wsv_t, cbv_t};
                    if (!shared_prep) {
                        qkv_ins.push_back(xpk);
                        qkv_ins.push_back(xpv);
                    }
                    std::vector<uint32_t> qo;
                    if (Status st = gb.add_node("core", "lloyd3nz_qkv", qkv_ins, 3, qa, {}, qo); !st) return st;
                    q_lin = qo[0]; k_lin = qo[1]; v_lin = qo[2];
                    fused_qkv = true;
                } else if (M <= 16u) {
                    LfmI8Meta mq2, mk2, mv2;
                    if (get_i8_meta(qn, mq2) && get_i8_meta(kn, mk2) && get_i8_meta(vn, mv2) &&
                        same_i8(mq2, mk2) && same_i8(mq2, mv2)) {
                    uint32_t wq = 0, wsq = 0, wk = 0, wsk = 0, wv = 0, wsv = 0;
                    if (Status st = bind_w(qn, wq); !st) return st;
                    if (Status st = bind_scale(mq2.qe->scale_tensor, wsq); !st) return st;
                    if (Status st = bind_w(kn, wk); !st) return st;
                    if (Status st = bind_scale(mk2.qe->scale_tensor, wsk); !st) return st;
                    if (Status st = bind_w(vn, wv); !st) return st;
                    if (Status st = bind_scale(mv2.qe->scale_tensor, wsv); !st) return st;
                    AttrMap qa;
                    qa.set("rot_block", mq2.rb);
                    qa.set("rot_seed", mq2.seed);
                    std::vector<uint32_t> qo;
                    if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv",
                                                {op_norm, wq, wsq, wk, wsk, wv, wsv}, 3, qa, {}, qo); !st) return st;
                    q_lin = qo[0]; k_lin = qo[1]; v_lin = qo[2];
                    fused_qkv = true;
                    }
                }
            }
            if (!fused_qkv) {
                if (Status st = linear(op_norm, p + "self_attn.q_proj.weight", q_lin); !st) return st;
                if (Status st = linear(op_norm, p + "self_attn.k_proj.weight", k_lin); !st) return st;
                if (Status st = linear(op_norm, p + "self_attn.v_proj.weight", v_lin); !st) return st;
            }
            uint32_t q3 = 0, k3 = 0, v3 = 0;
            if (Status st = reshape(q_lin, {Mi, HQ, D}, q3); !st) return st;
            if (Status st = reshape(k_lin, {Mi, HKV, D}, k3); !st) return st;
            if (Status st = reshape(v_lin, {Mi, HKV, D}, v3); !st) return st;
            const std::string qn_name = weights.find(p + "self_attn.q_layernorm.weight")
                                            ? (p + "self_attn.q_layernorm.weight")
                                            : (p + "self_attn.q_norm.weight");
            const std::string kn_name = weights.find(p + "self_attn.k_layernorm.weight")
                                            ? (p + "self_attn.k_layernorm.weight")
                                            : (p + "self_attn.k_norm.weight");
            uint32_t q_n = 0, k_n = 0;
            if (Status st = rmsnorm(q3, qn_name, q_n); !st) return st;
            if (Status st = rmsnorm(k3, kn_name, k_n); !st) return st;
            uint32_t kc = 0, vc = 0;
            const uint32_t kv_slot = next_kv_slot++;
            if (kv_slot >= kv.config().num_layers) {
                return Status::error(StatusCode::Internal, "LFM2 MoE KV slot out of bounds");
            }
            if (Status st = bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, kv.layer_k(kv_slot), kc); !st) return st;
            if (Status st = bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, kv.layer_v(kv_slot), vc); !st) return st;
            const bool is_slide = (kind == 2);
            std::vector<uint32_t> q_rot;
            if (Status st = gb.add_node("core", "rope_kv_append",
                                        {q_n, k_n, v3, is_slide ? cos_slide : cos_full,
                                         is_slide ? sin_slide : sin_full, pos_tid, kc, vc},
                                        1, rope_attrs, {}, q_rot); !st) return st;
            AttrMap sdpa_attrs;
            sdpa_attrs.set("scale", 0.0);
            sdpa_attrs.set("causal", true);
            sdpa_attrs.set("sliding_window", is_slide ? static_cast<int64_t>(cfg.sliding_window_size) : static_cast<int64_t>(0));
            std::vector<uint32_t> so;
            if (Status st = gb.add_node("core", "sdpa_kv", {q_rot[0], kc, vc, seq_tid}, 1, sdpa_attrs, {}, so); !st) return st;
            uint32_t flat = 0;
            if (Status st = reshape(so[0], {Mi, QDIM}, flat); !st) return st;
            const std::string out_proj_n = weights.find(p + "self_attn.out_proj.weight")
                                               ? (p + "self_attn.out_proj.weight")
                                               : (p + "self_attn.o_proj.weight");
            if (Status st = linear(flat, out_proj_n, op_out); !st) return st;
        }
        if (cfg.use_sandwich_norm) {
            uint32_t normed = 0;
            if (Status st = rmsnorm(op_out, p + "post_operator_norm.weight", normed); !st) return st;
            op_out = normed;
        }

        const std::string gate_n = p + "feed_forward.gate.weight";
        const std::string bias_n = p + "feed_forward.expert_bias";
        uint32_t ffn_out = 0;
        if (weights.find(gate_n) != nullptr) {
            if (Status st = add(h, op_out, h); !st) return st;
            const std::string eg_n = p + "feed_forward.experts.w1.weight";
            const std::string eu_n = p + "feed_forward.experts.w3.weight";
            const std::string ed_n = p + "feed_forward.experts.w2.weight";
            const WeightTensor* wt_eg = weights.find(eg_n);
            const int32_t tier_mi = (expert_tier && expert_tier->active()) ? expert_tier->moe_index(l) : -1;
            const bool use_tier = (tier_mi >= 0);
            int64_t num_e = 0;
            if (use_tier) {
                num_e = full_stage_experts ? static_cast<int64_t>(expert_tier->n_experts())
                                           : static_cast<int64_t>(expert_tier->n_total());
            } else {
                if (!wt_eg || wt_eg->desc.rank != 3) {
                    return Status::error(StatusCode::NotFound, "LFM2 MoE layer requires stacked 3D expert tensor: " + eg_n);
                }
                num_e = wt_eg->desc.dims[0];
            }
            const int64_t top_k = cfg.num_experts_per_tok > 0 ? static_cast<int64_t>(cfg.num_experts_per_tok) : 1;
            LfmI4Meta meg, meu, med;
            const LoomQuantEntry *l3g_qe = nullptr, *l3u_qe = nullptr, *l3d_qe = nullptr;
            int64_t l3g_g = 32, l3g_rb = 0, l3g_seed = 1337;
            int64_t l3u_g = 32, l3u_rb = 0, l3u_seed = 1337;
            int64_t l3d_g = 32, l3d_rb = 0, l3d_seed = 1337;
            bool fast_i4 = false;
            bool fast_l3nz = false;
            if (!use_tier) {
                fast_i4 = get_i4_meta(eg_n, meg, true) && get_i4_meta(eu_n, meu, true) &&
                          get_i4_meta(ed_n, med, true) && same_i4(meg, meu) &&
                          meg.wt && meg.wt->desc.rank == 3;
                auto get_lfm_l3 = [&](const std::string& wn, const LoomQuantEntry*& qe_out,
                                      int64_t& g_out, int64_t& rb_out, int64_t& seed_out) -> bool {
                    const WeightTensor* w = weights.find(wn);
                    if (!w || w->desc.dtype != DType::LLOYD3NZ || w->desc.rank != 3 || !loom_c) return false;
                    qe_out = loom_c->find_quant_for_tensor(wn);
                    if (!qe_out || qe_out->scale_tensor.empty() || qe_out->codebook_tensor.empty()) return false;
                    g_out = static_cast<int64_t>(qe_out->group_size);
                    rb_out = (qe_out->rot_kind == "rwht") ? static_cast<int64_t>(qe_out->rot_block) : 0;
                    seed_out = static_cast<int64_t>(qe_out->rot_seed);
                    return (g_out == 32 || g_out == 64) && (rb_out == 0 || rb_out == 128);
                };
                fast_l3nz = !fast_i4 &&
                            get_lfm_l3(eg_n, l3g_qe, l3g_g, l3g_rb, l3g_seed) &&
                            get_lfm_l3(eu_n, l3u_qe, l3u_g, l3u_rb, l3u_seed) &&
                            get_lfm_l3(ed_n, l3d_qe, l3d_g, l3d_rb, l3d_seed) &&
                            l3g_g == l3u_g && l3g_rb == l3u_rb && l3g_seed == l3u_seed &&
                            l3g_qe->smooth_tensor == l3u_qe->smooth_tensor;
            }

            // Fused RMSNorm + gate activation quant when the gate expert weight is quantized.
            uint32_t ffn_in = 0;
            MixedMoePreQuant gate_pre;
            bool have_gate_pre = false;
            if (!use_tier && wt_eg) {
                const int64_t gK = wt_eg->desc.dims[2];
                bool fuse_ok = false;
                int64_t g_rb = 0, g_seed = 1337, g_wg = 0, g_ag_raw = 0, g_eff_ag = gK;
                int g_kind = 0;
                if ((wt_eg->desc.dtype == DType::INT8 || wt_eg->desc.dtype == DType::INT4_SYM_G) &&
                    loom_c && (gK % 128) == 0) {
                    const LoomQuantEntry* gqe = loom_c->find_quant_for_tensor(eg_n);
                    if (gqe && !gqe->scale_tensor.empty()) {
                        g_rb = (gqe->rot_kind == "rwht") ? static_cast<int64_t>(gqe->rot_block) : 0;
                        g_seed = static_cast<int64_t>(gqe->rot_seed);
                        if (wt_eg->desc.dtype == DType::INT8) {
                            if (g_rb == 0 || g_rb == 128) {
                                g_kind = 8;
                                g_wg = gK;
                                g_ag_raw = 0;
                                g_eff_ag = gK;
                                fuse_ok = !fast_i4;
                            }
                        } else if (g_rb == 0 || g_rb == 128) {
                            g_kind = 4;
                            g_wg = static_cast<int64_t>(gqe->group_size);
                            if (g_wg > 0 && (gK % g_wg) == 0 && (g_wg == 32 || g_wg == 128 || g_wg == gK)) {
                                g_ag_raw = act_group_override;
                                if (g_ag_raw < 0) {
                                    if (g_rb == 128 && g_wg == gK) g_ag_raw = 0;
                                    else if (g_rb == 128) g_ag_raw = 128;
                                    else g_ag_raw = 32;
                                }
                                g_eff_ag = (g_ag_raw <= 0) ? gK : g_ag_raw;
                                if ((gK % g_eff_ag) == 0 && (g_eff_ag == 32 || g_eff_ag == 128 || g_eff_ag == gK)) {
                                    fuse_ok = !fast_i4 ||
                                              (meg.wg == g_wg && meg.ag == g_eff_ag &&
                                               meg.rb == g_rb && meg.seed == g_seed);
                                }
                            }
                        }
                    }
                }
                if (fuse_ok) {
                    uint32_t w_fn = 0;
                    if (Status st = bind_w(p + "ffn_norm.weight", w_fn); !st) return st;
                    AttrMap fq;
                    fq.set("eps", cfg.rms_norm_eps);
                    fq.set("group_size", g_wg);
                    fq.set("act_group_size", g_ag_raw);
                    fq.set("rot_block", g_rb);
                    fq.set("rot_seed", g_seed);
                    std::vector<uint32_t> fo;
                    if (Status st = gb.add_node("core", "rmsnorm_quant_out", {h, w_fn}, 4, fq, {}, fo); !st) return st;
                    ffn_in = fo[0];
                    gate_pre.kind = g_kind;
                    gate_pre.wg = g_wg;
                    gate_pre.ag = g_eff_ag;
                    gate_pre.rb = g_rb;
                    gate_pre.seed = g_seed;
                    gate_pre.xq = fo[1];
                    gate_pre.xs = fo[2];
                    gate_pre.xsum = fo[3];
                    have_gate_pre = true;
                } else if (Status st = rmsnorm(h, p + "ffn_norm.weight", ffn_in); !st) {
                    return st;
                }
            } else if (Status st = rmsnorm(h, p + "ffn_norm.weight", ffn_in); !st) {
                return st;
            }

            uint32_t r_logits = 0;
            if (Status st = linear(ffn_in, gate_n, r_logits); !st) return st;
            std::vector<uint32_t> route_ins = {r_logits};
            const bool has_bias = (weights.find(bias_n) != nullptr);
            if (has_bias) {
                uint32_t w_rb = 0;
                if (Status st = bind_w(bias_n, w_rb); !st) return st;
                route_ins.push_back(w_rb);
            }
            const std::string score_fn = cfg.router_score_fn.empty()
                                             ? ((has_bias || cfg.use_expert_bias) ? "sigmoid" : "softmax")
                                             : cfg.router_score_fn;
            AttrMap ra;
            ra.set("top_k", top_k);
            ra.set("score_fn", score_fn);
            ra.set("norm_topk_prob", cfg.norm_topk_prob);
            ra.set("route_scale", cfg.routed_scaling_factor);
            ra.set("norm_eps", 1e-6);
            std::vector<uint32_t> route_out;
            if (Status st = gb.add_node("core", "moe_topk_route", route_ins, 2, ra, {}, route_out); !st) return st;
            uint32_t topk_ids = route_out[0];
            const uint32_t topk_w = route_out[1];
            const bool use_gpu_page = use_tier && !full_stage_experts && expert_tier->gpu_paging();
            if (use_gpu_page) {
                const uint32_t mi = static_cast<uint32_t>(tier_mi);
                const int64_t src_u4 = static_cast<int64_t>(expert_tier->host_layer_u4(mi));
                const int64_t dst_u4 = static_cast<int64_t>(expert_tier->vram_layer_u4(mi));
                const int64_t st_ints = static_cast<int64_t>(expert_tier->page_state_ints());
                const int64_t max_moves = std::min<int64_t>(static_cast<int64_t>(expert_tier->n_experts()), Mi * top_k);
                uint32_t w_hp = 0, w_vp = 0, w_pm = 0, w_ps = 0;
                const std::string ltag = "#gp" + std::to_string(mi);
                if (Status st = bind_in("tier_host" + ltag, TensorDesc::make_dense(DType::INT32, {src_u4 * 4}),
                                        expert_tier->host_layer_dev_ptr(mi), w_hp); !st) return st;
                if (Status st = bind_in("tier_vram" + ltag, TensorDesc::make_dense(DType::INT32, {dst_u4 * 4}),
                                        expert_tier->vram_layer_ptr(mi), w_vp); !st) return st;
                if (Status st = bind_in("tier_meta" + ltag, TensorDesc::make_dense(DType::INT32, {static_cast<int64_t>(expert_tier->n_planes()) * 7}),
                                        expert_tier->h2p_meta_ptr(mi), w_pm); !st) return st;
                if (Status st = bind_in("tier_state" + ltag, TensorDesc::make_dense(DType::INT32, {st_ints}),
                                        expert_tier->page_state_ptr(mi), w_ps); !st) return st;
                AttrMap pa;
                pa.set("num_experts", static_cast<int64_t>(expert_tier->n_experts()));
                pa.set("n_total", static_cast<int64_t>(expert_tier->n_total()));
                pa.set("max_moves", max_moves);
                pa.set("num_planes", static_cast<int64_t>(expert_tier->n_planes()));
                pa.set("splits", static_cast<int64_t>(expert_tier->gpu_page_splits()));
                pa.set("src_total_u4", src_u4);
                pa.set("dst_total_u4", dst_u4);
                std::vector<uint32_t> page_out;
                if (Status st = gb.add_node("core", "moe_page_remap", {topk_ids, w_hp, w_vp, w_pm, w_ps}, 1, pa, {}, page_out); !st) return st;
                topk_ids = page_out[0];
            }
            uint32_t w_eg = 0, w_eu = 0, w_ed = 0, ws_eg = 0, ws_eu = 0, ws_ed = 0;
            uint32_t cb_eg = 0, cb_eu = 0, cb_ed = 0;
            uint32_t sm_eg = kInvalidId, sm_ed = kInvalidId;
            if (use_tier) {
                const uint32_t mi = static_cast<uint32_t>(tier_mi);
                auto bind_tier = [&](const std::string& name, MoETensorKind kind, uint32_t& tid) -> Status {
                    const TensorDesc td = expert_tier->tensor_desc(mi, kind, full_stage_experts);
                    void* ptr = expert_tier->device_ptr(mi, kind, full_stage_experts);
                    if (!ptr) return Status::error(StatusCode::Internal, "ExpertTier null device ptr: " + name);
                    return bind_in(name, td, ptr, tid);
                };
                const TensorDesc g_td = expert_tier->tensor_desc(mi, MoETensorKind::GateW, full_stage_experts);
                if (g_td.dtype == DType::LLOYD3NZ) {
                    auto fill_tier_l3 = [&](const std::string& wname, MoETensorKind wk,
                                            const LoomQuantEntry*& qe_out, int64_t& g_out,
                                            int64_t& rb_out, int64_t& seed_out) -> bool {
                        if (!loom_c) return false;
                        qe_out = loom_c->find_quant_for_tensor(wname);
                        if (!qe_out || qe_out->scale_tensor.empty() || qe_out->codebook_tensor.empty()) return false;
                        const TensorDesc td = expert_tier->tensor_desc(mi, wk, full_stage_experts);
                        if (td.dtype != DType::LLOYD3NZ) return false;
                        g_out = static_cast<int64_t>(qe_out->group_size);
                        rb_out = (qe_out->rot_kind == "rwht") ? static_cast<int64_t>(qe_out->rot_block) : 0;
                        seed_out = static_cast<int64_t>(qe_out->rot_seed);
                        return (g_out == 32 || g_out == 64) && (rb_out == 0 || rb_out == 128);
                    };
                    if (!fill_tier_l3(eg_n, MoETensorKind::GateW, l3g_qe, l3g_g, l3g_rb, l3g_seed) ||
                        !fill_tier_l3(eu_n, MoETensorKind::UpW, l3u_qe, l3u_g, l3u_rb, l3u_seed) ||
                        !fill_tier_l3(ed_n, MoETensorKind::DownW, l3d_qe, l3d_g, l3d_rb, l3d_seed) ||
                        l3g_g != l3u_g || l3g_rb != l3u_rb || l3g_seed != l3u_seed ||
                        l3g_qe->smooth_tensor != l3u_qe->smooth_tensor) {
                        return Status::error(StatusCode::Unsupported, "Offloaded LFM2 LLOYD3NZ MoE layer requires matching W1/W3 QMET: " + p);
                    }
                    if (Status st = bind_tier(eg_n, MoETensorKind::GateW, w_eg); !st) return st;
                    if (Status st = bind_tier(eu_n, MoETensorKind::UpW, w_eu); !st) return st;
                    if (Status st = bind_tier(ed_n, MoETensorKind::DownW, w_ed); !st) return st;
                    if (Status st = bind_tier(l3g_qe->scale_tensor, MoETensorKind::GateS, ws_eg); !st) return st;
                    if (Status st = bind_tier(l3u_qe->scale_tensor, MoETensorKind::UpS, ws_eu); !st) return st;
                    if (Status st = bind_tier(l3d_qe->scale_tensor, MoETensorKind::DownS, ws_ed); !st) return st;
                    if (Status st = bind_tier(l3g_qe->codebook_tensor, MoETensorKind::GateCB, cb_eg); !st) return st;
                    if (Status st = bind_tier(l3u_qe->codebook_tensor, MoETensorKind::UpCB, cb_eu); !st) return st;
                    if (Status st = bind_tier(l3d_qe->codebook_tensor, MoETensorKind::DownCB, cb_ed); !st) return st;
                    if (!l3g_qe->smooth_tensor.empty()) {
                        const WeightTensor* smw = weights.find(l3g_qe->smooth_tensor);
                        if (!smw || smw->desc.rank != 1) {
                            return Status::error(StatusCode::Unsupported, "LLOYD3NZ W1/W3 smooth must be shared rank-1 FP16[H]: " + l3g_qe->smooth_tensor);
                        }
                        if (Status st = bind_w(l3g_qe->smooth_tensor, sm_eg); !st) return st;
                    }
                    if (!l3d_qe->smooth_tensor.empty()) {
                        const TensorDesc sm_td = expert_tier->tensor_desc(mi, MoETensorKind::DownSmooth, full_stage_experts);
                        if (expert_tier->n_planes() == 12u && sm_td.rank == 2) {
                            if (Status st = bind_tier(l3d_qe->smooth_tensor, MoETensorKind::DownSmooth, sm_ed); !st) return st;
                        } else {
                            const WeightTensor* smw = weights.find(l3d_qe->smooth_tensor);
                            if (!smw || smw->desc.rank != 1) {
                                return Status::error(StatusCode::Unsupported, "offloaded per-expert LLOYD3NZ smooth missing plane: " + l3d_qe->smooth_tensor);
                            }
                            if (Status st = bind_w(l3d_qe->smooth_tensor, sm_ed); !st) return st;
                        }
                    }
                    fast_l3nz = true;
                } else if (g_td.dtype == DType::INT4_SYM_G) {
                    auto fill_tier_i4 = [&](const std::string& wname, MoETensorKind wk, LfmI4Meta& m) -> bool {
                        if (!loom_c) return false;
                        m.qe = loom_c->find_quant_for_tensor(wname);
                        if (!m.qe || m.qe->scale_tensor.empty()) return false;
                        const TensorDesc td = expert_tier->tensor_desc(mi, wk, full_stage_experts);
                        if (td.dtype != DType::INT4_SYM_G) return false;
                        m.wg = static_cast<int64_t>(m.qe->group_size);
                        const int64_t k_dim = td.dims[td.rank - 1];
                        m.rb = (m.qe->rot_kind == "rwht") ? static_cast<int64_t>(m.qe->rot_block) : 0;
                        m.ag = act_group_override;
                        if (m.ag < 0) {
                            if (m.rb == 128 && m.wg == k_dim) m.ag = 128;
                            else if (m.rb == 128) m.ag = 128;
                            else m.ag = 32;
                        } else if (m.ag == 0) {
                            m.ag = 128;
                        }
                        m.seed = static_cast<int64_t>(m.qe->rot_seed);
                        return true;
                    };
                    if (!fill_tier_i4(eg_n, MoETensorKind::GateW, meg) ||
                        !fill_tier_i4(eu_n, MoETensorKind::UpW, meu) ||
                        !fill_tier_i4(ed_n, MoETensorKind::DownW, med) ||
                        meg.wg != meu.wg || meg.ag != meu.ag || meg.rb != meu.rb || meg.seed != meu.seed) {
                        return Status::error(StatusCode::Unsupported, "Offloaded LFM2 MoE layer requires matching INT4 QMET: " + p);
                    }
                    if (Status st = bind_tier(eg_n, MoETensorKind::GateW, w_eg); !st) return st;
                    if (Status st = bind_tier(eu_n, MoETensorKind::UpW, w_eu); !st) return st;
                    if (Status st = bind_tier(ed_n, MoETensorKind::DownW, w_ed); !st) return st;
                    if (Status st = bind_tier(meg.qe->scale_tensor, MoETensorKind::GateS, ws_eg); !st) return st;
                    if (Status st = bind_tier(meu.qe->scale_tensor, MoETensorKind::UpS, ws_eu); !st) return st;
                    if (Status st = bind_tier(med.qe->scale_tensor, MoETensorKind::DownS, ws_ed); !st) return st;
                    fast_i4 = true;
                } else {
                    return Status::error(StatusCode::Unsupported, "Offloaded LFM2 MoE layer has unsupported expert dtype: " + p);
                }
            }
            if (fast_l3nz) {
                if (!use_tier) {
                    if (Status st = bind_w(eg_n, w_eg); !st) return st;
                    if (Status st = bind_w(eu_n, w_eu); !st) return st;
                    if (Status st = bind_w(ed_n, w_ed); !st) return st;
                    if (Status st = bind_w(l3g_qe->scale_tensor, ws_eg); !st) return st;
                    if (Status st = bind_w(l3u_qe->scale_tensor, ws_eu); !st) return st;
                    if (Status st = bind_w(l3d_qe->scale_tensor, ws_ed); !st) return st;
                    if (Status st = bind_w(l3g_qe->codebook_tensor, cb_eg); !st) return st;
                    if (Status st = bind_w(l3u_qe->codebook_tensor, cb_eu); !st) return st;
                    if (Status st = bind_w(l3d_qe->codebook_tensor, cb_ed); !st) return st;
                    if (!l3g_qe->smooth_tensor.empty()) {
                        const WeightTensor* smw = weights.find(l3g_qe->smooth_tensor);
                        if (!smw || smw->desc.rank != 1) {
                            return Status::error(StatusCode::Unsupported, "LLOYD3NZ W1/W3 smooth must be shared rank-1 FP16[H]: " + l3g_qe->smooth_tensor);
                        }
                        if (Status st = bind_w(l3g_qe->smooth_tensor, sm_eg); !st) return st;
                    }
                    if (!l3d_qe->smooth_tensor.empty()) {
                        const WeightTensor* smw = weights.find(l3d_qe->smooth_tensor);
                        if (!smw) return Status::error(StatusCode::NotFound, "missing LLOYD3NZ W2 smooth tensor: " + l3d_qe->smooth_tensor);
                        if (Status st = bind_w(l3d_qe->smooth_tensor, sm_ed); !st) return st;
                    }
                }
                AttrMap p13a;
                p13a.set("rot_block", l3g_rb);
                p13a.set("rot_seed", l3g_seed);
                std::vector<uint32_t> p13_ins = {ffn_in};
                if (sm_eg != kInvalidId) p13_ins.push_back(sm_eg);
                std::vector<uint32_t> xp13;
                if (Status st = gb.add_node("core", "lloyd3nz_act_prep", p13_ins, 1, p13a, {}, xp13); !st) return st;

                const WeightTensor* l3_wg_wt = weights.find(eg_n);
                const int64_t l3_I = (l3_wg_wt && l3_wg_wt->desc.rank == 3) ? l3_wg_wt->desc.dims[1] : 0;
                const int64_t l3_H = (l3_wg_wt && l3_wg_wt->desc.rank == 3) ? l3_wg_wt->desc.dims[2] : 0;
                const bool l3_grouped = (!use_tier || full_stage_experts) && M >= 16u &&
                    (l3_I % 128) == 0 && (l3_H % 128) == 0 &&
                    (l3g_g == 32 || l3g_g == 64) && (l3d_g == 32 || l3d_g == 64);
                uint32_t l3_sorted = kInvalidId, l3_offsets = kInvalidId;
                if (l3_grouped) {
                    AttrMap aa;
                    aa.set("num_experts", num_e);
                    std::vector<uint32_t> eo_pair;
                    if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                    l3_sorted = eo_pair[0];
                    l3_offsets = eo_pair[1];
                }

                AttrMap w13a;
                w13a.set("group_size", l3g_g);
                w13a.set("per_slot", false);
                w13a.set("rot_block", l3d_rb);
                w13a.set("rot_seed", l3d_seed);
                std::vector<uint32_t> w13_ins;
                std::vector<uint32_t> xp2;
                if (l3_grouped) {
                    w13_ins = {xp13[0], topk_ids, l3_sorted, l3_offsets, w_eg, ws_eg, cb_eg, w_eu, ws_eu, cb_eu};
                    if (sm_ed != kInvalidId) w13_ins.push_back(sm_ed);
                    if (Status st = gb.add_node("core", "lloyd3nz_moe_w13_silu_prep_grouped", w13_ins, 1, w13a, {}, xp2); !st) return st;
                } else {
                    w13_ins = {xp13[0], topk_ids, w_eg, ws_eg, cb_eg, w_eu, ws_eu, cb_eu};
                    if (sm_ed != kInvalidId) w13_ins.push_back(sm_ed);
                    if (Status st = gb.add_node("core", "lloyd3nz_moe_w13_silu_prep", w13_ins, 1, w13a, {}, xp2); !st) return st;
                }

                AttrMap w2a;
                w2a.set("group_size", l3d_g);
                std::vector<uint32_t> part_o, red_o;
                if (l3_grouped) {
                    if (Status st = gb.add_node("core", "lloyd3nz_moe_w2_grouped",
                            {xp2[0], topk_ids, l3_sorted, l3_offsets, w_ed, ws_ed, cb_ed}, 1, w2a, {}, part_o); !st) return st;
                } else if (Status st = gb.add_node("core", "lloyd3nz_moe_w2",
                        {xp2[0], topk_ids, w_ed, ws_ed, cb_ed}, 1, w2a, {}, part_o); !st) return st;
                if (Status st = gb.add_node("core", "moe_weighted_reduce", {part_o[0], topk_w}, 1, AttrMap{}, {}, red_o); !st) return st;
                ffn_out = red_o[0];
            } else if (fast_i4) {
                if (!use_tier) {
                    if (Status st = bind_w(eg_n, w_eg); !st) return st;
                    if (Status st = bind_w(eu_n, w_eu); !st) return st;
                    if (Status st = bind_w(ed_n, w_ed); !st) return st;
                    if (Status st = bind_w(meg.qe->scale_tensor, ws_eg); !st) return st;
                    if (Status st = bind_w(meu.qe->scale_tensor, ws_eu); !st) return st;
                    if (Status st = bind_w(med.qe->scale_tensor, ws_ed); !st) return st;
                }

                AttrMap aq_attrs;
                aq_attrs.set("group_size", meg.wg);
                aq_attrs.set("act_group_size", meg.ag);
                aq_attrs.set("rot_block", meg.rb);
                aq_attrs.set("rot_seed", meg.seed);
                std::vector<uint32_t> xq3;
                if (have_gate_pre && gate_pre.kind == 4 && meg.wg == gate_pre.wg &&
                    meg.ag == gate_pre.ag && meg.rb == gate_pre.rb && meg.seed == gate_pre.seed) {
                    xq3 = {gate_pre.xq, gate_pre.xs, gate_pre.xsum};
                } else if (Status st = gb.add_node("core", "act_rwht_quant_a8", {ffn_in}, 3, aq_attrs, {}, xq3); !st) {
                    return st;
                }

                std::vector<uint32_t> gu_ins = {xq3[0], xq3[1], xq3[2], topk_ids, w_eg, ws_eg, w_eu, ws_eu};
                std::vector<uint32_t> eo_pair;
                if (M > 1u) {
                    AttrMap aa;
                    aa.set("num_experts", num_e);
                    if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                    gu_ins.push_back(eo_pair[0]);
                    gu_ins.push_back(eo_pair[1]);
                }
                AttrMap guqa;
                guqa.set("group_size", meg.wg);
                guqa.set("act_group_size", meg.ag);
                guqa.set("out_group_size", med.wg);
                guqa.set("out_act_group_size", med.ag);
                guqa.set("out_rot_block", med.rb);
                guqa.set("out_rot_seed", med.seed);
                std::vector<uint32_t> ox3;
                if (Status st = gb.add_node("core", "moe_i4_w4a8_gu_silu_q8", gu_ins, 3, guqa, {}, ox3); !st) return st;

                std::vector<uint32_t> tmp;
                if (M == 1u && med.wg == 32 && med.ag == 128) {
                    std::vector<uint32_t> dr_ins = {ox3[0], ox3[1], ox3[2], topk_ids, topk_w, w_ed, ws_ed};
                    AttrMap dra;
                    dra.set("group_size", med.wg);
                    dra.set("act_group_size", med.ag);
                    dra.set("trans_b", true);
                    if (Status st = gb.add_node("core", "moe_i4_w4a8_down_reduce", dr_ins, 1, dra, {}, tmp); !st) return st;
                    ffn_out = tmp[0];
                } else {
                    std::vector<uint32_t> dn_ins = {ox3[0], ox3[1], ox3[2], topk_ids, w_ed, ws_ed};
                    if (M > 1u) {
                        dn_ins.push_back(eo_pair[0]);
                        dn_ins.push_back(eo_pair[1]);
                    }
                    AttrMap dna;
                    dna.set("group_size", med.wg);
                    dna.set("act_group_size", med.ag);
                    dna.set("trans_b", true);
                    if (Status st = gb.add_node("core", "moe_i4_w4a8_down", dn_ins, 1, dna, {}, tmp); !st) return st;
                    if (Status st = gb.add_node("core", "moe_weighted_reduce", {tmp[0], topk_w}, 1, AttrMap{}, {}, tmp); !st) return st;
                    ffn_out = tmp[0];
                }
            } else {
                // Mixed per-projection expert dtypes (BF16 / INT8 / INT4 / LLOYD3NZ,
                // independent quant configs): run each routed projection through its own kernel.
                uint32_t mg_t = 0, mu_t = 0, md_t = 0;
                std::vector<uint32_t> mid_v, red_v;
                uint32_t moe_sorted = kInvalidId, moe_offsets = kInvalidId;
                bool l3_mixed_grouped = false;
                if (M >= 16u) {
                    for (const std::string* wn : {&eg_n, &eu_n, &ed_n}) {
                        const WeightTensor* wt = weights.find(*wn);
                        if (!wt || wt->desc.rank != 3 || wt->desc.dtype != DType::LLOYD3NZ || !loom_c) continue;
                        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(*wn);
                        if (qe && (qe->group_size == 32 || qe->group_size == 64) &&
                            (wt->desc.dims[1] % 128) == 0 && (wt->desc.dims[2] % 128) == 0) {
                            l3_mixed_grouped = true;
                            break;
                        }
                    }
                }
                if (M >= 64u || l3_mixed_grouped) {  // grouped (sorted) tiles amortize weight loads; too coarse for tiny M
                    AttrMap aa;
                    aa.set("num_experts", num_e);
                    std::vector<uint32_t> eo_pair;
                    if (Status st = gb.add_node("core", "moe_align_sort", {topk_ids}, 2, aa, {}, eo_pair); !st) return st;
                    moe_sorted = eo_pair[0];
                    moe_offsets = eo_pair[1];
                }
                const MixedMoePreQuant* gpre = have_gate_pre ? &gate_pre : nullptr;
                if (Status st = emit_mixed_moe_projection(mixed_ctx, false, Mi, top_k, ffn_in, topk_ids, eg_n, bind_w, mg_t, moe_sorted, moe_offsets, gpre); !st) return st;
                if (Status st = emit_mixed_moe_projection(mixed_ctx, false, Mi, top_k, ffn_in, topk_ids, eu_n, bind_w, mu_t, moe_sorted, moe_offsets); !st) return st;
                // Fuse silu_mul with the down activation quant when the down weight is quantized.
                MixedMoePreQuant down_pre;
                bool have_down_pre = false;
                const WeightTensor* wt_ed = weights.find(ed_n);
                if (wt_ed && wt_ed->desc.rank == 3 &&
                    (wt_ed->desc.dtype == DType::INT8 || wt_ed->desc.dtype == DType::INT4_SYM_G) &&
                    loom_c) {
                    const int64_t dK = wt_ed->desc.dims[2];
                    if ((dK % 128) == 0) {
                        const LoomQuantEntry* dqe = loom_c->find_quant_for_tensor(ed_n);
                        if (dqe && !dqe->scale_tensor.empty()) {
                            const int64_t drb = (dqe->rot_kind == "rwht") ? static_cast<int64_t>(dqe->rot_block) : 0;
                            const int64_t dseed = static_cast<int64_t>(dqe->rot_seed);
                            if (wt_ed->desc.dtype == DType::INT8 && (drb == 0 || drb == 128)) {
                                AttrMap sq;
                                sq.set("group_size", dK);
                                sq.set("act_group_size", static_cast<int64_t>(0));
                                sq.set("rot_block", drb);
                                sq.set("rot_seed", dseed);
                                std::vector<uint32_t> so;
                                if (Status st = gb.add_node("core", "silu_mul_quant_out", {mg_t, mu_t}, 4, sq, {}, so); !st) return st;
                                down_pre.kind = 8;
                                down_pre.wg = dK;
                                down_pre.ag = dK;
                                down_pre.rb = drb;
                                down_pre.seed = dseed;
                                down_pre.xq = so[1];
                                down_pre.xs = so[2];
                                down_pre.xsum = so[3];
                                have_down_pre = true;
                                mid_v = {so[0]};
                            } else if (wt_ed->desc.dtype == DType::INT4_SYM_G && (drb == 0 || drb == 128)) {
                                const int64_t dwg = static_cast<int64_t>(dqe->group_size);
                                if (dwg > 0 && (dK % dwg) == 0 && (dwg == 32 || dwg == 128 || dwg == dK)) {
                                    int64_t drag = act_group_override;
                                    if (drag < 0) {
                                        if (drb == 128 && dwg == dK) drag = 0;
                                        else if (drb == 128) drag = 128;
                                        else drag = 32;
                                    }
                                    const int64_t deff = (drag <= 0) ? dK : drag;
                                    if ((dK % deff) == 0 && (deff == 32 || deff == 128 || deff == dK)) {
                                        AttrMap sq;
                                        sq.set("group_size", dwg);
                                        sq.set("act_group_size", drag);
                                        sq.set("rot_block", drb);
                                        sq.set("rot_seed", dseed);
                                        std::vector<uint32_t> so;
                                        if (Status st = gb.add_node("core", "silu_mul_quant_out", {mg_t, mu_t}, 4, sq, {}, so); !st) return st;
                                        down_pre.kind = 4;
                                        down_pre.wg = dwg;
                                        down_pre.ag = deff;
                                        down_pre.rb = drb;
                                        down_pre.seed = dseed;
                                        down_pre.xq = so[1];
                                        down_pre.xs = so[2];
                                        down_pre.xsum = so[3];
                                        have_down_pre = true;
                                        mid_v = {so[0]};
                                    }
                                }
                            }
                        }
                    }
                }
                if (!have_down_pre) {
                    if (Status st = gb.add_node("core", "silu_mul", {mg_t, mu_t}, 1, AttrMap{}, {}, mid_v); !st) return st;
                }
                if (Status st = emit_mixed_moe_projection(mixed_ctx, true, Mi, top_k, mid_v[0], topk_ids, ed_n, bind_w, md_t, moe_sorted, moe_offsets, have_down_pre ? &down_pre : nullptr); !st) return st;
                if (Status st = gb.add_node("core", "moe_weighted_reduce", {md_t, topk_w}, 1, AttrMap{}, {}, red_v); !st) return st;
                ffn_out = red_v[0];
            }
        } else {
            const std::string gwn = p + "feed_forward.w1.weight";
            const std::string uwn = p + "feed_forward.w3.weight";
            LfmI8Meta mg, mu;
            const bool can_fuse_gu = (M <= 16u) && get_i8_meta(gwn, mg) && get_i8_meta(uwn, mu) && same_i8(mg, mu);
            uint32_t ffn_in = 0, ffn_xq = 0, ffn_xs = 0, ffn_mid = 0;
            if (allow_fused_norm_q && can_fuse_gu) {
                uint32_t h_next = h;
                if (Status st = rmsnorm_quant(h, true, op_out, p + "ffn_norm.weight", mg,
                                              h_next, ffn_xq, ffn_xs); !st) return st;
                h = h_next;
                uint32_t wg = 0, wsg = 0, wu = 0, wsu = 0;
                if (Status st = bind_w(gwn, wg); !st) return st;
                if (Status st = bind_scale(mg.qe->scale_tensor, wsg); !st) return st;
                if (Status st = bind_w(uwn, wu); !st) return st;
                if (Status st = bind_scale(mu.qe->scale_tensor, wsu); !st) return st;
                std::vector<uint32_t> gmo;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu_preq",
                                            {ffn_xq, ffn_xs, wg, wsg, wu, wsu}, 1, AttrMap{}, {}, gmo); !st) return st;
                ffn_mid = gmo[0];
            } else {
                if (Status st = add(h, op_out, h); !st) return st;
                if (Status st = rmsnorm(h, p + "ffn_norm.weight", ffn_in); !st) return st;
                if (can_fuse_gu) {
                    uint32_t wg = 0, wsg = 0, wu = 0, wsu = 0;
                    if (Status st = bind_w(gwn, wg); !st) return st;
                    if (Status st = bind_scale(mg.qe->scale_tensor, wsg); !st) return st;
                    if (Status st = bind_w(uwn, wu); !st) return st;
                    if (Status st = bind_scale(mu.qe->scale_tensor, wsu); !st) return st;
                    AttrMap ga;
                    ga.set("rot_block", mg.rb);
                    ga.set("rot_seed", mg.seed);
                    std::vector<uint32_t> gmo;
                    if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu",
                                                {ffn_in, wg, wsg, wu, wsu}, 1, ga, {}, gmo); !st) return st;
                    ffn_mid = gmo[0];
                } else {
                    uint32_t gate = 0, up = 0;
                    if (Status st = linear(ffn_in, gwn, gate); !st) return st;
                    if (Status st = linear(ffn_in, uwn, up); !st) return st;
                    std::vector<uint32_t> sm;
                    if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, sm); !st) return st;
                    ffn_mid = sm[0];
                }
            }
            if (Status st = linear(ffn_mid, p + "feed_forward.w2.weight", ffn_out); !st) return st;
        }
        if (cfg.use_sandwich_norm) {
            uint32_t normed = 0;
            if (Status st = rmsnorm(ffn_out, p + "post_ffn_norm.weight", normed); !st) return st;
            ffn_out = normed;
        }
        if (l + 1 < cfg.num_hidden_layers && allow_fused_norm_q) {
            pending_add_delta = ffn_out;
            has_pending_add = true;
        } else {
            if (Status st = add(h, ffn_out, h); !st) return st;
            if (!tap_list.empty() && tap_slot_by_layer[l] >= 0) {
                tap_tids[static_cast<size_t>(tap_slot_by_layer[l])] = h;
            }
        }
    }

    auto mark_lfm2_taps = [&]() -> Status {
        for (size_t i = 0; i < tap_list.size(); ++i) {
            if (tap_tids[i] == kInvalidId) {
                return Status::error(StatusCode::Internal, "LFM2 MoE target tap layer was not captured");
            }
            if (Status st = gb.mark_output(tap_tids[i], "tap_l" + std::to_string(tap_list[i])); !st) return st;
        }
        for (const auto& cg : conv_gated_tids) {
            if (Status st = gb.mark_output(cg.second, "conv_gated_l" + std::to_string(cg.first)); !st) return st;
        }
        return Status::ok();
    };

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        if (Status st = mark_lfm2_taps(); !st) return st;
        return gb.finalize(out_graph);
    }
    uint32_t final_h = 0;
    if (Status st = rmsnorm(h, "model.embedding_norm.weight", final_h); !st) return st;
    uint32_t logits_tid = 0;
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    if (lm_name == "model.embed_tokens.weight") {
        if (d_emb_in) {
            return Status::error(StatusCode::Unsupported,
                                 "cannot offload tied model.embed_tokens.weight without separate lm_head.weight");
        }
        std::vector<uint32_t> lo;
        if (Status st = gb.add_node("core", "linear", {final_h, w_emb}, 1, lin_attrs, {}, lo); !st) return st;
        logits_tid = lo[0];
    } else {
        if (Status st = linear(final_h, lm_name, logits_tid); !st) return st;
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (d_greedy_tok != nullptr) {
        std::vector<uint32_t> amax;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, amax); !st) return st;
        if (Status st = gb.mark_output(amax[0], "greedy_tok"); !st) return st;
    }
    if (Status st = mark_lfm2_taps(); !st) return st;
    return gb.finalize(out_graph);
}

Status build_zaya_decoder_graph(const OpsetRegistry& opset,
                                const ModelConfig& cfg,
                                const WeightStore& weights,
                                const LoomContainer* loom_c,
                                KvCache& kv,
                                uint32_t max_seq,
                                uint32_t M,
                                bool emit_lm_head,
                                void* d_tok_ids,
                                void* d_cos,
                                void* d_sin,
                                void* state_conv_base,
                                void* state_v_base,
                                Graph& out_graph,
                                std::vector<InputBind>& out_binds,
                                uint32_t verify_rows = 0u,
                                uint32_t canvas_rows = 0u,
                                void* d_pos_ids = nullptr,
                                void* d_kv_pos_ids = nullptr,
                                void* d_greedy_tok = nullptr,
                                void* d_emb_in = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_weight = [&](const std::string& wname, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        return bind_in(wname, wt->desc, wt->device_ptr, tid);
    };
    const bool sf_mode = canvas_rows > 0u;
    if (sf_mode && (!d_pos_ids || !d_kv_pos_ids || verify_rows == 0u)) {
        return Status::error(StatusCode::InvalidArg, "single-forward graph requires pos/kv_pos buffers");
    }
    auto emit_linear_generic = [&](uint32_t x_tid, const std::string& wname, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        uint32_t w_tid = 0;
        if (Status st = bind_weight(wname, w_tid); !st) return st;
        std::vector<uint32_t> o;
        AttrMap la;
        la.set("trans_b", true);
        if (wt->desc.dtype == DType::INT8 && loom_c) {
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) return Status::error(StatusCode::VerifyFailed, "missing QMET for INT8 linear: " + wname);
            const WeightTensor* ws = weights.find(qe->scale_tensor);
            if (!ws) return Status::error(StatusCode::NotFound, "missing INT8 linear scale: " + wname);
            uint32_t ws_tid = 0;
            if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
            AttrMap qa;
            qa.set("trans_b", true);
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
        } else {
            if (wt->desc.dtype != DType::BF16) return Status::error(StatusCode::Unsupported, "unsupported Zaya linear dtype: " + wname);
            if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, la, {}, o); !st) return st;
        }
        out_tid = o[0];
        return Status::ok();
    };

    const uint32_t HQ = cfg.num_attention_heads;
    const uint32_t HKV = cfg.num_key_value_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t QDIM = HQ * D;
    const uint32_t KVDIM = HKV * D;
    const uint32_t KVHALF = KVDIM / 2u;
    const uint32_t C = (HQ + HKV) * D;
    const uint32_t ROT = cfg.effective_rotary_dim();
    const uint32_t num_layers = cfg.num_hidden_layers;
    const uint32_t num_experts = cfg.num_experts;
    const int64_t Mi = static_cast<int64_t>(M);
    const DType dt = DType::BF16;

    const int64_t H_z = static_cast<int64_t>(cfg.hidden_size);
    uint32_t tok_id = 0, pos_ids = 0, kv_pos_ids = 0, seq_len = 0, cos_t = 0, sin_t = 0;
    if (!d_emb_in) {
        if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_id); !st) return st;
    }
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}),
                            sf_mode ? d_pos_ids : kv.pos_ids_ptr(), pos_ids); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_len); !st) return st;
    if (sf_mode) {
        if (Status st = bind_in("kv_pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_kv_pos_ids, kv_pos_ids); !st) return st;
    } else {
        kv_pos_ids = pos_ids;
    }
    if (Status st = bind_in("cos", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), static_cast<int64_t>(ROT)}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), static_cast<int64_t>(ROT)}), d_sin, sin_t); !st) return st;

    uint32_t w_emb = 0;
    uint32_t emb_tid = 0;
    std::vector<uint32_t> tmp;
    if (d_emb_in) {
        if (Status st = bind_in("emb_in", TensorDesc::make_dense(dt, {Mi, H_z}), d_emb_in, emb_tid); !st) return st;
    } else {
        if (Status st = bind_weight("model.embed_tokens.weight", w_emb); !st) return st;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_id}, 1, AttrMap{}, {}, tmp); !st) return st;
        emb_tid = tmp[0];
    }

    uint32_t w_in_scale = 0, w_in_bias = 0;
    if (Status st = bind_weight("model.input_hidden_states_scale", w_in_scale); !st) return st;
    if (Status st = bind_weight("model.input_hidden_states_bias", w_in_bias); !st) return st;
    uint32_t residual = 0;
    if (Status st = gb.add_node("core", "affine_scale", {emb_tid, w_in_scale, w_in_bias}, 1, AttrMap{}, {}, tmp); !st) return st;
    residual = tmp[0];

    uint32_t prev_router = 0;
    bool has_prev_router = false;
    uint32_t pending_moe_out = 0;
    uint32_t pending_mhs = 0, pending_mhb = 0, pending_mrs = 0, pending_mrb = 0;
    uint32_t pending_residual2 = 0;
    bool has_pending_residual = false;

    for (uint32_t l = 0; l < num_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const std::string ap = p + "self_attn.";
        const std::string mp = p + "mlp.";
        uint32_t w_n1 = 0, w_n2 = 0;
        if (Status st = bind_weight(p + "input_layernorm.weight", w_n1); !st) return st;
        if (Status st = bind_weight(p + "post_attention_layernorm.weight", w_n2); !st) return st;

        AttrMap nattr;
        nattr.set("eps", cfg.rms_norm_eps);

        uint32_t q_flat = 0, k_flat = 0, vc_tid = 0, vd_tid = 0;
        bool qkv4_done = false;
        if ((M == 1u || sf_mode) && loom_c) {
            const std::string qkv_names[4] = {
                ap + "qkv_proj.q_proj.weight",
                ap + "qkv_proj.k_proj.weight",
                ap + "qkv_proj.v_proj_current.weight",
                ap + "qkv_proj.v_proj_delayed.weight",
            };
            const WeightTensor* wts[4] = {nullptr, nullptr, nullptr, nullptr};
            const WeightTensor* wss[4] = {nullptr, nullptr, nullptr, nullptr};
            bool ok = true;
            int64_t rb0 = 0, seed0 = 0;
            for (int i = 0; i < 4 && ok; ++i) {
                wts[i] = weights.find(qkv_names[i]);
                if (!wts[i] || wts[i]->desc.dtype != DType::INT8 || wts[i]->desc.rank != 2) { ok = false; break; }
                const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(qkv_names[i]);
                if (!qe || qe->scale_tensor.empty()) { ok = false; break; }
                wss[i] = weights.find(qe->scale_tensor);
                if (!wss[i] || wss[i]->desc.dtype != DType::FP16) { ok = false; break; }
                if (wts[i]->desc.dims[1] != wts[0]->desc.dims[1] || (wts[i]->desc.dims[1] % 128) != 0 ||
                    wts[i]->desc.dims[1] > 6144) { ok = false; break; }
                const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
                const int64_t seed = static_cast<int64_t>(qe->rot_seed);
                if (i == 0) {
                    rb0 = rb;
                    seed0 = seed;
                } else if (rb != rb0 || seed != seed0) {
                    ok = false;
                }
            }
            if (ok && (rb0 == 0 || rb0 == 128)) {
                AttrMap fq;
                fq.set("eps", cfg.rms_norm_eps);
                fq.set("rot_block", rb0);
                fq.set("rot_seed", seed0);
                std::vector<uint32_t> nq_out;
                if (has_pending_residual) {
                    // Fuse previous layer's post-MLP residual_merge into the current
                    // input RMSNorm+quant (uses the same rot_block/seed as qkv4).
                    std::vector<uint32_t> rout;
                    if (Status st = gb.add_node("core", "residual_rmsnorm_quant_a8",
                        {pending_moe_out, pending_mhs, pending_mhb, pending_residual2,
                         pending_mrs, pending_mrb, w_n1}, 3, fq, {}, rout); !st) return st;
                    residual = rout[0];
                    nq_out.push_back(rout[1]);
                    nq_out.push_back(rout[2]);
                    has_pending_residual = false;
                } else {
                    if (Status st = gb.add_node("core", "rmsnorm_mixed_quant_a8", {residual, w_n1}, 2, fq, {}, nq_out); !st) return st;
                }
                std::vector<uint32_t> qkv4_in;
                qkv4_in.push_back(nq_out[0]);
                qkv4_in.push_back(nq_out[1]);
                for (int i = 0; i < 4; ++i) {
                    uint32_t w_id = 0, ws_id = 0;
                    if (Status st = bind_weight(qkv_names[i], w_id); !st) return st;
                    if (Status st = bind_in(qkv_names[i] + ".scales", wss[i]->desc, wss[i]->device_ptr, ws_id); !st) return st;
                    qkv4_in.push_back(w_id);
                    qkv4_in.push_back(ws_id);
                }
                std::vector<uint32_t> qkv4_out;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv4_preq", qkv4_in, 4, AttrMap{}, {}, qkv4_out); !st) return st;
                q_flat = qkv4_out[0];
                k_flat = qkv4_out[1];
                vc_tid = qkv4_out[2];
                vd_tid = qkv4_out[3];
                qkv4_done = true;
            }
        }
        if (!qkv4_done) {
            if (has_pending_residual) {
                if (Status st = gb.add_node("core", "residual_merge",
                    {pending_moe_out, pending_mhs, pending_mhb, pending_residual2,
                     pending_mrs, pending_mrb}, 1, AttrMap{}, {}, tmp); !st) return st;
                residual = tmp[0];
                has_pending_residual = false;
            }
            if (Status st = gb.add_node("core", "rmsnorm_mixed", {residual, w_n1}, 1, nattr, {}, tmp); !st) return st;
            uint32_t xn = tmp[0];
            if (Status st = emit_linear_generic(xn, ap + "qkv_proj.q_proj.weight", q_flat); !st) return st;
            if (Status st = emit_linear_generic(xn, ap + "qkv_proj.k_proj.weight", k_flat); !st) return st;
            if (Status st = emit_linear_generic(xn, ap + "qkv_proj.v_proj_current.weight", vc_tid); !st) return st;
            if (Status st = emit_linear_generic(xn, ap + "qkv_proj.v_proj_delayed.weight", vd_tid); !st) return st;
        }

        uint32_t q3 = 0, k3 = 0;
        AttrMap qsh = AttrMap(); qsh.set("shape", std::vector<int64_t>{Mi, static_cast<int64_t>(HQ), static_cast<int64_t>(D)});
        AttrMap ksh = AttrMap(); ksh.set("shape", std::vector<int64_t>{Mi, static_cast<int64_t>(HKV), static_cast<int64_t>(D)});
        if (Status st = gb.add_node("core", "reshape", {q_flat}, 1, qsh, {}, tmp); !st) return st;
        q3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {k_flat}, 1, ksh, {}, tmp); !st) return st;
        k3 = tmp[0];

        uint32_t w_dw = 0, w_db = 0, w_gw = 0, w_gb = 0, w_temp = 0;
        if (Status st = bind_weight(ap + "qkv_proj.conv_qk_depthwise.weight", w_dw); !st) return st;
        if (Status st = bind_weight(ap + "qkv_proj.conv_qk_depthwise.bias", w_db); !st) return st;
        if (Status st = bind_weight(ap + "qkv_proj.conv_qk_grouped.weight", w_gw); !st) return st;
        if (Status st = bind_weight(ap + "qkv_proj.conv_qk_grouped.bias", w_gb); !st) return st;
        if (Status st = bind_weight(ap + "qk_norm.temp", w_temp); !st) return st;

        uint32_t sc_tid = 0, sv_tid = 0;
        char* sc_base = static_cast<char*>(state_conv_base) + static_cast<size_t>(l) * kZayaStateW * C * 2u;
        char* sv_base = static_cast<char*>(state_v_base) + static_cast<size_t>(l) * kZayaStateW * KVHALF * 2u;
        if (Status st = bind_in("cca_state_conv_" + std::to_string(l),
                                TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(kZayaStateW), static_cast<int64_t>(C)}), sc_base, sc_tid); !st) return st;
        if (Status st = bind_in("cca_state_v_" + std::to_string(l),
                                TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(kZayaStateW), static_cast<int64_t>(KVHALF)}), sv_base, sv_tid); !st) return st;

        uint32_t q_rot = 0, k_rot = 0, v_tid = 0;
        {
            std::vector<uint32_t> o;
            AttrMap ca;
            if (sf_mode) {
                ca.set("verify_rows", static_cast<int64_t>(verify_rows));
                ca.set("canvas_rows", static_cast<int64_t>(canvas_rows));
            }
            if (Status st = gb.add_node("core", "cca_mix",
                {q3, k3, vc_tid, vd_tid, w_dw, w_db, w_gw, w_gb, w_temp, cos_t, sin_t, pos_ids, sc_tid, sv_tid},
                3, ca, {}, o); !st) return st;
            q_rot = o[0]; k_rot = o[1]; v_tid = o[2];
        }
        if (M != 1u) {
            std::vector<uint32_t> no;
            AttrMap sa;
            if (sf_mode) sa.set("write_rows", static_cast<int64_t>(verify_rows));
            if (Status st = gb.add_node("core", "cca_state", {q3, k3, vd_tid, pos_ids, sc_tid, sv_tid}, 0, sa, {}, no); !st) return st;
        }

        uint32_t kc_tid = 0, vc_tid2 = 0, ks_tid = 0, vs_tid = 0;
        if (Status st = bind_in("l" + std::to_string(l) + ".k_cache", kv.kv_desc(), kv.layer_k(l), kc_tid); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".v_cache", kv.kv_desc(), kv.layer_v(l), vc_tid2); !st) return st;
        if (kv.is_int8()) {
            const TensorDesc kvs_desc = kv.kv_scale_desc();
            if (Status st = bind_in("l" + std::to_string(l) + ".k_scale", kvs_desc, kv.layer_k_scale(l), ks_tid); !st) return st;
            if (Status st = bind_in("l" + std::to_string(l) + ".v_scale", kvs_desc, kv.layer_v_scale(l), vs_tid); !st) return st;
        }
        {
            std::vector<uint32_t> no;
            if (kv.is_int8()) {
                if (Status st = gb.add_node("core", "kv_append_i8", {k_rot, v_tid, kc_tid, vc_tid2, ks_tid, vs_tid, kv_pos_ids}, 0, AttrMap{}, {}, no); !st) return st;
            } else {
                if (Status st = gb.add_node("core", "kv_append", {k_rot, v_tid, kc_tid, vc_tid2, kv_pos_ids}, 0, AttrMap{}, {}, no); !st) return st;
            }
        }
        uint32_t attn3 = 0;
        {
            AttrMap sa;
            sa.set("scale", 0.0);
            if (sf_mode) {
                sa.set("verify_rows", static_cast<int64_t>(verify_rows));
                sa.set("canvas_rows", static_cast<int64_t>(canvas_rows));
                if (kv.is_int8()) {
                    if (Status st = gb.add_node("core", "sdpa_kv_sf_i8", {q_rot, k_rot, v_tid, kc_tid, vc_tid2, ks_tid, vs_tid, seq_len}, 1, sa, {}, tmp); !st) return st;
                } else {
                    if (Status st = gb.add_node("core", "sdpa_kv_sf", {q_rot, k_rot, v_tid, kc_tid, vc_tid2, seq_len}, 1, sa, {}, tmp); !st) return st;
                }
            } else {
                sa.set("causal", true);
                if (kv.is_int8()) {
                    if (Status st = gb.add_node("core", "sdpa_kv_i8", {q_rot, kc_tid, vc_tid2, ks_tid, vs_tid, seq_len}, 1, sa, {}, tmp); !st) return st;
                } else {
                    if (Status st = gb.add_node("core", "sdpa_kv", {q_rot, kc_tid, vc_tid2, seq_len}, 1, sa, {}, tmp); !st) return st;
                }
            }
            attn3 = tmp[0];
        }
        uint32_t attn_flat = 0;
        {
            AttrMap ash; ash.set("shape", std::vector<int64_t>{Mi, static_cast<int64_t>(QDIM)});
            if (Status st = gb.add_node("core", "reshape", {attn3}, 1, ash, {}, tmp); !st) return st;
            attn_flat = tmp[0];
        }
        uint32_t attn_out = 0;
        if (Status st = emit_linear_generic(attn_flat, ap + "o_proj.weight", attn_out); !st) return st;

        uint32_t w_rhs = 0, w_rhb = 0, w_rrs = 0, w_rrb = 0;
        if (Status st = bind_weight(p + "post_attention_residual_scale.hidden_states_scale", w_rhs); !st) return st;
        if (Status st = bind_weight(p + "post_attention_residual_scale.hidden_states_bias", w_rhb); !st) return st;
        if (Status st = bind_weight(p + "post_attention_residual_scale.residual_scale", w_rrs); !st) return st;
        if (Status st = bind_weight(p + "post_attention_residual_scale.residual_bias", w_rrb); !st) return st;

        // Experts (BF16 or INT8 quantized stacked weights)
        const std::string gu_name = mp + "experts.gate_up_proj";
        const std::string dn_name = mp + "experts.down_proj";
        const WeightTensor* w_gu = weights.find(gu_name);
        const WeightTensor* w_dn = weights.find(dn_name);
        if (!w_gu || !w_dn) return Status::error(StatusCode::NotFound, "missing Zaya expert weights");

        bool fused_post_norm = false;
        const bool experts_i8 = (w_gu->desc.dtype == DType::INT8 && w_dn->desc.dtype == DType::INT8 && loom_c != nullptr);
        const LoomQuantEntry* qg = nullptr;
        const LoomQuantEntry* qd = nullptr;
        const WeightTensor* wgs = nullptr;
        const WeightTensor* wds = nullptr;
        if (experts_i8) {
            qg = loom_c->find_quant_for_tensor(gu_name);
            qd = loom_c->find_quant_for_tensor(dn_name);
            if (!qg || !qd || qg->scale_tensor.empty() || qd->scale_tensor.empty())
                return Status::error(StatusCode::VerifyFailed, "missing QMET for Zaya INT8 experts");
            wgs = weights.find(qg->scale_tensor);
            wds = weights.find(qd->scale_tensor);
            if (!wgs || !wds) return Status::error(StatusCode::NotFound, "missing Zaya INT8 expert scales");
            const int64_t Hdim = (w_gu->desc.rank == 3) ? w_gu->desc.dims[2] : 0;
            fused_post_norm = (Hdim == static_cast<int64_t>(cfg.hidden_size) &&
                               Hdim > 0 && (Hdim % 128) == 0 && Hdim <= 6144);
        }

        uint32_t residual2 = 0;
        uint32_t xn2 = 0;
        uint32_t gu_xq = 0, gu_xs = 0;
        if (fused_post_norm) {
            AttrMap fq;
            fq.set("eps", cfg.rms_norm_eps);
            fq.set("rot_block", static_cast<int64_t>(0));
            fq.set("rot_seed", static_cast<int64_t>(0));
            std::vector<uint32_t> rq_out;
            if (Status st = gb.add_node("core", "residual_rmsnorm_quant_a8_out",
                {attn_out, w_rhs, w_rhb, residual, w_rrs, w_rrb, w_n2}, 4, fq, {}, rq_out); !st) return st;
            residual2 = rq_out[0];
            xn2 = rq_out[1];
            gu_xq = rq_out[2];
            gu_xs = rq_out[3];
        } else {
            if (Status st = gb.add_node("core", "residual_merge",
                {attn_out, w_rhs, w_rhb, residual, w_rrs, w_rrb}, 1, AttrMap{}, {}, tmp); !st) return st;
            residual2 = tmp[0];
            if (Status st = gb.add_node("core", "rmsnorm_mixed", {residual2, w_n2}, 1, nattr, {}, tmp); !st) return st;
            xn2 = tmp[0];
        }

        // Router
        uint32_t w_dw2 = 0, w_db2 = 0, w_nrw = 0, w_f1w = 0, w_f1b = 0, w_f2w = 0, w_f2b = 0, w_ow = 0, w_bal = 0;
        if (Status st = bind_weight(mp + "gate.down_proj.weight", w_dw2); !st) return st;
        if (Status st = bind_weight(mp + "gate.down_proj.bias", w_db2); !st) return st;
        if (Status st = bind_weight(mp + "gate.router_mlp.norm.weight", w_nrw); !st) return st;
        if (Status st = bind_weight(mp + "gate.router_mlp.fc1.weight", w_f1w); !st) return st;
        if (Status st = bind_weight(mp + "gate.router_mlp.fc1.bias", w_f1b); !st) return st;
        if (Status st = bind_weight(mp + "gate.router_mlp.fc2.weight", w_f2w); !st) return st;
        if (Status st = bind_weight(mp + "gate.router_mlp.fc2.bias", w_f2b); !st) return st;
        if (Status st = bind_weight(mp + "gate.router_mlp.out_proj.weight", w_ow); !st) return st;
        if (Status st = bind_weight(mp + "gate.balancing_biases", w_bal); !st) return st;
        uint32_t w_rscale = 0;
        if (l > 0) {
            if (Status st = bind_weight(mp + "gate.router_states_scale", w_rscale); !st) return st;
        }
        std::vector<uint32_t> router_inputs = {xn2, w_dw2, w_db2, w_nrw, w_f1w, w_f1b, w_f2w, w_f2b, w_ow, w_bal};
        AttrMap ra;
        ra.set("use_eda", l > 0);
        ra.set("skip_id", static_cast<int64_t>(num_experts));
        ra.set("eps", cfg.rms_norm_eps);
        if (l > 0) {
            if (!has_prev_router) return Status::error(StatusCode::Internal, "zaya router carry missing");
            router_inputs.push_back(prev_router);
            router_inputs.push_back(w_rscale);
        }
        uint32_t ridx = 0, rw = 0, rh = 0;
        {
            std::vector<uint32_t> ro;
            if (Status st = gb.add_node("core", "zaya_router", router_inputs, 3, ra, {}, ro); !st) return st;
            ridx = ro[0]; rw = ro[1]; rh = ro[2];
        }
        prev_router = rh; has_prev_router = true;

        // Experts (BF16 or INT8 quantized stacked weights)
        uint32_t w_gu_tid = 0, w_dn_tid = 0;
        if (Status st = bind_weight(gu_name, w_gu_tid); !st) return st;
        if (Status st = bind_weight(dn_name, w_dn_tid); !st) return st;
        uint32_t act_tid = 0;
        if (w_gu->desc.dtype == DType::BF16 && w_dn->desc.dtype == DType::BF16) {
            if (Status st = gb.add_node("core", "moe_gu", {xn2, w_gu_tid, ridx}, 1, AttrMap{}, {}, tmp); !st) return st;
            act_tid = tmp[0];
            if (Status st = gb.add_node("core", "moe_down", {act_tid, w_dn_tid, ridx, rw}, 1, AttrMap{}, {}, tmp); !st) return st;
        } else if (experts_i8) {
            uint32_t wgs_tid = 0, wds_tid = 0;
            if (Status st = bind_in(qg->scale_tensor, wgs->desc, wgs->device_ptr, wgs_tid); !st) return st;
            if (Status st = bind_in(qd->scale_tensor, wds->desc, wds->device_ptr, wds_tid); !st) return st;
            if (fused_post_norm) {
                if (Status st = gb.add_node("core", "moe_gu_i8_preq",
                    {gu_xq, gu_xs, w_gu_tid, wgs_tid, ridx}, 1, AttrMap{}, {}, tmp); !st) return st;
                act_tid = tmp[0];
            } else {
                if (Status st = gb.add_node("core", "moe_gu_i8", {xn2, w_gu_tid, wgs_tid, ridx}, 1, AttrMap{}, {}, tmp); !st) return st;
                act_tid = tmp[0];
            }
            if (Status st = gb.add_node("core", "moe_down_i8", {act_tid, w_dn_tid, wds_tid, ridx, rw}, 1, AttrMap{}, {}, tmp); !st) return st;
        } else {
            return Status::error(StatusCode::Unsupported, "unsupported Zaya expert weight dtypes");
        }
        uint32_t moe_out = tmp[0];

        uint32_t w_mhs = 0, w_mhb = 0, w_mrs = 0, w_mrb = 0;
        if (Status st = bind_weight(p + "post_mlp_residual_scale.hidden_states_scale", w_mhs); !st) return st;
        if (Status st = bind_weight(p + "post_mlp_residual_scale.hidden_states_bias", w_mhb); !st) return st;
        if (Status st = bind_weight(p + "post_mlp_residual_scale.residual_scale", w_mrs); !st) return st;
        if (Status st = bind_weight(p + "post_mlp_residual_scale.residual_bias", w_mrb); !st) return st;
        const bool last_layer = (l + 1 == num_layers);
        if (last_layer) {
            AttrMap rs_attrs;
            rs_attrs.set("out_dtype", std::string("bf16"));
            if (Status st = gb.add_node("core", "residual_merge",
                {moe_out, w_mhs, w_mhb, residual2, w_mrs, w_mrb}, 1, rs_attrs, {}, tmp); !st) return st;
            residual = tmp[0];
        } else {
            // Defer post-MLP residual merge into the next layer's input norm/quant.
            pending_moe_out = moe_out;
            pending_mhs = w_mhs;
            pending_mhb = w_mhb;
            pending_mrs = w_mrs;
            pending_mrb = w_mrb;
            pending_residual2 = residual2;
            has_pending_residual = true;
        }
    }

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(residual, "hidden"); !st) return st;
        return gb.finalize(out_graph);
    }
    uint32_t w_fn = 0;
    if (Status st = bind_weight("model.norm.weight", w_fn); !st) return st;
    uint32_t norm_tid = 0;
    {
        AttrMap nattr; nattr.set("eps", cfg.rms_norm_eps);
        // residual is BF16 after last layer out_bf16=True
        if (Status st = gb.add_node("core", "rmsnorm", {residual, w_fn}, 1, nattr, {}, tmp); !st) return st;
        norm_tid = tmp[0];
    }
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    uint32_t logits_tid = 0;
    if (Status st = emit_linear_generic(norm_tid, lm_name, logits_tid); !st) return st;
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (d_greedy_tok != nullptr) {
        std::vector<uint32_t> amax_out;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, amax_out); !st) return st;
        if (Status st = gb.mark_output(amax_out[0], "greedy_tok"); !st) return st;
    }
    return gb.finalize(out_graph);
}

Status build_zaya_sf_head_graph(const OpsetRegistry& opset,
                                const ModelConfig& cfg,
                                const WeightStore& weights,
                                const LoomContainer* loom_c,
                                const std::string& weight_name,
                                int64_t pad_rows,
                                void* hidden_ptr,
                                bool emit_argmax,
                                Graph& out_graph,
                                std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_weight = [&](const std::string& wname, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        return bind_in(wname, wt->desc, wt->device_ptr, tid);
    };
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    uint32_t h_tid = 0, w_norm = 0;
    if (Status st = bind_in("hidden_pad", TensorDesc::make_dense(DType::BF16, {pad_rows, H}), hidden_ptr, h_tid); !st) return st;
    if (Status st = bind_weight("model.norm.weight", w_norm); !st) return st;
    AttrMap nattr;
    nattr.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "rmsnorm", {h_tid, w_norm}, 1, nattr, {}, tmp); !st) return st;
    uint32_t xn = tmp[0];
    const WeightTensor* wt = weights.find(weight_name);
    if (!wt) return Status::error(StatusCode::NotFound, "missing head weight tensor: " + weight_name);
    uint32_t w_tid = 0;
    if (Status st = bind_weight(weight_name, w_tid); !st) return st;
    uint32_t logits_tid = 0;
    if (wt->desc.dtype == DType::INT8 && loom_c) {
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(weight_name);
        if (!qe || qe->scale_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing QMET for INT8 head: " + weight_name);
        }
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws) return Status::error(StatusCode::NotFound, "missing INT8 head scale: " + weight_name);
        uint32_t ws_tid = 0;
        if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i8_w8a8", {xn, w_tid, ws_tid}, 1, qa, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    } else if (wt->desc.dtype == DType::BF16) {
        AttrMap la;
        la.set("trans_b", true);
        if (Status st = gb.add_node("core", "linear", {xn, w_tid}, 1, la, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    } else {
        return Status::error(StatusCode::Unsupported, "unsupported head dtype: " + weight_name);
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (emit_argmax) {
        std::vector<uint32_t> ao;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, ao); !st) return st;
        if (Status st = gb.mark_output(ao[0], "argmax"); !st) return st;
    }
    return gb.finalize(out_graph);
}

enum class InklingStage : uint8_t {
    Full = 0,
    Body = 1,
    EpiLayer = 2,
    FinalNorm = 3,
    EpiPre = 4,
    EpiPost = 5,
};

Status build_inkling_decoder_graph(const OpsetRegistry& opset,
                                   const ModelConfig& cfg,
                                   const WeightStore& weights,
                                   const LoomContainer* loom_c,
                                   const KvCache& pos_kv,
                                   const std::vector<void*>& kv_k,
                                   const std::vector<void*>& kv_v,
                                   const std::vector<int64_t>& kv_caps,
                                   const std::vector<void*>& conv_states,
                                   uint32_t M,
                                   void* d_tok,
                                   Graph& out_graph,
                                   std::vector<InputBind>& out_binds,
                                   void* d_greedy_out = nullptr,
                                   ExpertTier* expert_tier = nullptr,
                                   bool full_stage_experts = false,
                                   bool emit_logits = true,
                                   InklingStage stage = InklingStage::Full,
                                   uint32_t split_layer = 0u,
                                   uint32_t epi_layer = 0u,
                                   void* d_stage_h_in = nullptr,
                                   const std::vector<void*>* d_stage_bs = nullptr,
                                   void* d_emb_in = nullptr,
                                   void* d_stage_res_f = nullptr,
                                   bool kv_int8 = false,
                                   const std::vector<void*>* kv_ks = nullptr,
                                   const std::vector<void*>* kv_vs = nullptr,
                                   const std::vector<int32_t>* tap_layers = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& name, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(name);
        if (!wt) return Status::error(StatusCode::NotFound, "missing inkling weight: " + name);
        return bind_in(name, wt->desc, wt->device_ptr, tid);
    };
    auto reshape = [&](uint32_t in_tid, std::initializer_list<int64_t> sh, uint32_t& out_tid) -> Status {
        AttrMap ra;
        std::vector<int64_t> dv(sh);
        ra.set("shape", dv);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "reshape", {in_tid}, 1, ra, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto cast_dt = [&](uint32_t in_tid, const char* dst, uint32_t& out_tid) -> Status {
        AttrMap ca;
        ca.set("dst_dtype", std::string(dst));
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "cast", {in_tid}, 1, ca, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto add_f32 = [&](uint32_t a, uint32_t b, uint32_t& out_tid) -> Status {
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "add", {a, b}, 1, AttrMap{}, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto rmsnorm_f32_to_bf16 = [&](uint32_t x_f32, const std::string& wn, uint32_t& out_tid) -> Status {
        uint32_t wt = 0;
        if (Status st = bind_w(wn, wt); !st) return st;
        AttrMap na;
        na.set("eps", cfg.rms_norm_eps);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "inkling_rmsnorm_f32", {x_f32, wt}, 1, na, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto linear_i8 = [&](uint32_t x_bf16, const std::string& wn, uint32_t& out_tid) -> Status {
        if (!loom_c) return Status::error(StatusCode::VerifyFailed, "inkling INT8 linear requires LoomContainer");
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
        const std::string sn = (qe && !qe->scale_tensor.empty()) ? qe->scale_tensor : (wn + ".scales");
        uint32_t wt = 0, ws = 0;
        if (Status st = bind_w(wn, wt); !st) return st;
        if (Status st = bind_w(sn, ws); !st) return st;
        const int64_t rb = (qe && qe->rot_kind == "rwht")
                               ? static_cast<int64_t>(qe->rot_block)
                               : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_block", 0));
        const int64_t rs = (qe && qe->rot_kind == "rwht")
                               ? static_cast<int64_t>(qe->rot_seed)
                               : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_seed", 1337));
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("rot_block", rb);
        qa.set("rot_seed", rs);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "linear_i8_w8a8", {x_bf16, wt, ws}, 1, qa, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto linear_dense = [&](uint32_t x, const std::string& wn, uint32_t& out_tid) -> Status {
        uint32_t wt = 0;
        if (Status st = bind_w(wn, wt); !st) return st;
        AttrMap la;
        la.set("trans_b", true);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "linear", {x, wt}, 1, la, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto attn_res = [&](const std::vector<uint32_t>& sources, uint32_t q_tid, int64_t nq,
                        std::vector<uint32_t>& outs) -> Status {
        if (sources.empty() || sources.size() > 5) {
            return Status::error(StatusCode::VerifyFailed, "inkling attn_res source count out of range 1..5");
        }
        std::vector<uint32_t> ins;
        ins.reserve(6);
        for (size_t i = 0; i < 5; ++i) {
            ins.push_back(i < sources.size() ? sources[i] : sources[0]);
        }
        ins.push_back(q_tid);
        AttrMap aa;
        aa.set("num_sources", static_cast<int64_t>(sources.size()));
        aa.set("nq", nq);
        aa.set("eps", cfg.rms_norm_eps);
        return gb.add_node("core", "inkling_attn_res", ins, static_cast<uint32_t>(nq), aa, {}, outs);
    };
    auto msg_gate = [&](uint32_t hs_f32, uint32_t msg_f32, const std::string& pfx, uint32_t& out_tid) -> Status {
        uint32_t wd = 0, wf = 0, wg = 0;
        if (Status st = bind_w(pfx + ".down_weight", wd); !st) return st;
        if (Status st = bind_w(pfx + ".forget_weight", wf); !st) return st;
        if (Status st = bind_w(pfx + ".gain_weight", wg); !st) return st;
        AttrMap ma;
        ma.set("eps", cfg.rms_norm_eps);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "inkling_msg_gate", {hs_f32, msg_f32, wd, wf, wg}, 1, ma, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    auto shortconv = [&](uint32_t x_bf16, const std::string& wn, void* state_ptr, int64_t c_dim,
                         uint32_t pos_tid, bool dyn, uint32_t dyn_w_tid, const std::string& tag,
                         uint32_t& out_tid) -> Status {
        uint32_t ww = 0, wst = 0;
        if (Status st = bind_w(wn, ww); !st) return st;
        if (Status st = bind_in(tag, TensorDesc::make_dense(DType::FP32, {16, c_dim}), state_ptr, wst); !st) return st;
        AttrMap sa;
        sa.set("dynamic", dyn);
        sa.set("head_dim", static_cast<int64_t>(cfg.head_dim));
        sa.set("n_heads", static_cast<int64_t>(cfg.num_key_value_heads));
        std::vector<uint32_t> ins = {x_bf16, ww, wst, pos_tid};
        if (dyn) ins.push_back(dyn_w_tid);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "inkling_shortconv", ins, 1, sa, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };

    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t NH = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t KVH = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t DR = static_cast<int64_t>(cfg.d_rel);
    const int64_t E = static_cast<int64_t>(cfg.num_experts);
    const int64_t TK = static_cast<int64_t>(cfg.num_experts_per_tok);
    const int64_t I = static_cast<int64_t>(cfg.moe_intermediate_size);
    const uint32_t n_blk = cfg.n_layers_per_attn_res_block > 0 ? cfg.n_layers_per_attn_res_block : 6u;
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(D));

    const WeightTensor* w_msg_all = weights.find("model.llm.message_input.query");
    if (!w_msg_all || w_msg_all->desc.dtype != DType::FP32) {
        return Status::error(StatusCode::NotFound, "missing FP32 model.llm.message_input.query");
    }

    uint32_t tok_id = 0, pos_ids = 0, w_emb = 0, w_en = 0, h_f32 = 0;
    std::vector<uint32_t> tmp;
    std::vector<uint32_t> bs;
    if (stage == InklingStage::Full || stage == InklingStage::Body) {
        if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), pos_kv.pos_ids_ptr(), pos_ids); !st) return st;
        if (Status st = bind_w("model.llm.embed_norm.weight", w_en); !st) return st;
        AttrMap en_attrs;
        en_attrs.set("eps", cfg.rms_norm_eps);
        if (d_emb_in) {
            uint32_t emb_in = 0;
            if (Status st = bind_in("emb_in", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_emb_in, emb_in); !st) return st;
            if (Status st = gb.add_node("core", "rmsnorm", {emb_in, w_en}, 1, en_attrs, {}, tmp); !st) return st;
        } else {
            if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok, tok_id); !st) return st;
            if (Status st = bind_w("model.llm.embed.weight", w_emb); !st) return st;
            if (Status st = gb.add_node("core", "embedding", {w_emb, tok_id}, 1, AttrMap{}, {}, tmp); !st) return st;
            if (Status st = gb.add_node("core", "rmsnorm", {tmp[0], w_en}, 1, en_attrs, {}, tmp); !st) return st;
        }
        if (Status st = cast_dt(tmp[0], "fp32", h_f32); !st) return st;
    } else if (stage == InklingStage::EpiPost) {
        if (!d_stage_h_in || !d_stage_res_f) {
            return Status::error(StatusCode::InvalidArg, "inkling EpiPost missing mlp_out/res_f buffers");
        }
        uint32_t mlp_out_in = 0, res_f_in = 0, mc_b = 0, mc_f = 0, sum_f = 0, out_b = 0;
        if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), pos_kv.pos_ids_ptr(), pos_ids); !st) return st;
        if (Status st = bind_in("stage_mlp_out", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_stage_h_in, mlp_out_in); !st) return st;
        if (Status st = bind_in("stage_res_f", TensorDesc::make_dense(DType::FP32, {Mi, H}), d_stage_res_f, res_f_in); !st) return st;
        const std::string lp = "model.llm.layers." + std::to_string(epi_layer) + ".";
        const std::string stag = "#s" + std::to_string(epi_layer);
        if (Status st = shortconv(mlp_out_in, lp + "mlp_sconv.weight", conv_states[epi_layer * 4u + 3u],
                                  H, pos_ids, false, 0u, "cm" + stag, mc_b); !st) return st;
        if (Status st = cast_dt(mc_b, "fp32", mc_f); !st) return st;
        if (Status st = add_f32(res_f_in, mc_f, sum_f); !st) return st;
        if (Status st = cast_dt(sum_f, "bf16", out_b); !st) return st;
        if (Status st = gb.mark_output(out_b, "epi_h"); !st) return st;
        return gb.finalize(out_graph);
    } else {
        if (!d_stage_h_in || !d_stage_bs) {
            return Status::error(StatusCode::InvalidArg, "inkling stage graph missing activation buffers");
        }
        if (stage == InklingStage::EpiLayer || stage == InklingStage::EpiPre) {
            if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), pos_kv.pos_ids_ptr(), pos_ids); !st) return st;
        }
        uint32_t h_in_b = 0;
        if (Status st = bind_in("stage_h_in", TensorDesc::make_dense(DType::BF16, {Mi, H}), d_stage_h_in, h_in_b); !st) return st;
        if (Status st = cast_dt(h_in_b, "fp32", h_f32); !st) return st;
        bs.reserve(d_stage_bs->size());
        for (size_t k = 0; k < d_stage_bs->size(); ++k) {
            uint32_t bt = 0;
            if (Status st = bind_in("stage_bs_" + std::to_string(k), TensorDesc::make_dense(DType::FP32, {Mi, H}),
                                    (*d_stage_bs)[k], bt); !st) return st;
            bs.push_back(bt);
        }
    }

    const bool use_les_proto = (M == 1u && stage == InklingStage::Full && expert_tier && expert_tier->les_proto_active());
    uint32_t exec_layer_idx = 0u;
    uint32_t les_seq_tid = 0u, les_db_tid = 0u, les_rl_tid = 0u, les_sid_tid = 0u, les_slc_tid = 0u;
    std::vector<std::pair<std::string, uint32_t>> les_mark_outs;
    if (use_les_proto) {
        if (Status st = bind_in("les_seq", TensorDesc::make_dense(DType::INT32, {1}),
                                expert_tier->les_proto_seq_dev_ptr(), les_seq_tid); !st) return st;
        if (Status st = bind_in("les_db", TensorDesc::make_dense(DType::INT32, {1}),
                                expert_tier->les_proto_doorbell_dev_ptr(), les_db_tid); !st) return st;
        if (Status st = bind_in("les_rl", TensorDesc::make_dense(DType::INT32, {5 * E}),
                                expert_tier->les_proto_tap_rl_dev_ptr(), les_rl_tid); !st) return st;
        if (Status st = bind_in("les_sid", TensorDesc::make_dense(DType::INT32, {static_cast<int64_t>(expert_tier->n_moe_layers()) * TK}),
                                expert_tier->les_proto_snap_ids_dev_ptr(), les_sid_tid); !st) return st;
        if (Status st = bind_in("les_slc", TensorDesc::make_dense(DType::INT32, {static_cast<int64_t>(expert_tier->n_moe_layers()) * E}),
                                expert_tier->les_proto_snap_loc_dev_ptr(), les_slc_tid); !st) return st;
    }

    auto run_layer = [&](uint32_t li, uint32_t slot, int32_t loop_layer_idx,
                         uint32_t h_in, const std::vector<uint32_t>& bs_in,
                         uint32_t prev_bs12, uint32_t prev_h,
                         uint32_t& h_out) -> Status {
        const uint32_t cur_exec = exec_layer_idx++;
        const bool is_bnd = (li % n_blk) == 0u;
        const bool is_sliding = cfg.is_inkling_local_layer(li);
        const bool has_msg = (loop_layer_idx >= 0);
        const std::string lp = "model.llm.layers." + std::to_string(li) + ".";
        const std::string stag = "#s" + std::to_string(slot);
        const uint32_t block_res = h_in;

        uint32_t qh_f = h_in, kh_f = h_in, vh_f = h_in;
        if (li > 0u) {
            uint32_t aq = 0;
            if (Status st = bind_w("model.llm.attn_res.attn_queries." + std::to_string(li - 1u), aq); !st) return st;
            const int64_t nq = is_sliding ? 1 : 3;
            uint32_t aq2 = aq;
            if (is_sliding) {
                if (Status st = reshape(aq, {1, H}, aq2); !st) return st;
            }
            std::vector<uint32_t> src = bs_in;
            src.push_back(h_in);
            std::vector<uint32_t> ao;
            if (Status st = attn_res(src, aq2, nq, ao); !st) return st;
            if (is_sliding) {
                qh_f = kh_f = vh_f = ao[0];
            } else {
                qh_f = ao[0];
                kh_f = ao[1];
                vh_f = ao[2];
            }
        }

        uint32_t m_mlp = 0;
        if (has_msg) {
            uint8_t* mq_ptr = static_cast<uint8_t*>(w_msg_all->device_ptr) +
                              static_cast<size_t>(loop_layer_idx) * 4u * static_cast<size_t>(H) * sizeof(float);
            uint32_t mq = 0;
            if (Status st = bind_in("msg_q" + stag, TensorDesc::make_dense(DType::FP32, {4, H}), mq_ptr, mq); !st) return st;
            std::vector<uint32_t> mo;
            if (Status st = attn_res({prev_bs12, prev_h}, mq, 4, mo); !st) return st;
            if (Status st = msg_gate(qh_f, mo[0], lp + "controllers.attn", qh_f); !st) return st;
            if (Status st = msg_gate(kh_f, mo[1], lp + "controllers.k", kh_f); !st) return st;
            if (Status st = msg_gate(vh_f, mo[2], lp + "controllers.v", vh_f); !st) return st;
            m_mlp = mo[3];
        }

        uint32_t qh = 0, kh = 0, vh = 0;
        if (is_sliding) {
            if (Status st = rmsnorm_f32_to_bf16(qh_f, lp + "attn_norm.weight", qh); !st) return st;
            if (has_msg) {
                if (Status st = rmsnorm_f32_to_bf16(kh_f, lp + "attn_norm.weight", kh); !st) return st;
                if (Status st = rmsnorm_f32_to_bf16(vh_f, lp + "attn_norm.weight", vh); !st) return st;
            } else {
                kh = qh;
                vh = qh;
            }
        } else {
            if (Status st = rmsnorm_f32_to_bf16(qh_f, lp + "q_input_norm.weight", qh); !st) return st;
            if (Status st = rmsnorm_f32_to_bf16(kh_f, lp + "k_input_norm.weight", kh); !st) return st;
            if (Status st = rmsnorm_f32_to_bf16(vh_f, lp + "v_input_norm.weight", vh); !st) return st;
        }

        uint32_t w_qsc = 0, w_rsc = 0, w_rp = 0;
        if (Status st = bind_w(lp + "attn.q_l2_clip.scale", w_qsc); !st) return st;
        if (Status st = bind_w(lp + "attn.rel_l2_clip.scale", w_rsc); !st) return st;
        if (Status st = bind_w(lp + "attn.rel_logits_proj.proj", w_rp); !st) return st;

        uint32_t q_lin = 0, q_3d = 0, q_n = 0;
        uint32_t r_lin = 0, r_3d = 0, r_n = 0, sinks = 0, gate = 0, sdpa_o = 0, o_lin = 0, ac_b = 0, ac_f = 0;
        bool fused_qrg = false;
        if (M < 16u && loom_c) {
            const std::string wqn = lp + "attn.wq_du.weight";
            const std::string wrn = lp + "attn.wr_du.weight";
            const std::string wgn = lp + "attn.gate_attn.weight";
            auto rot_of = [&](const std::string& wn) -> std::pair<int64_t, int64_t> {
                const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
                const int64_t rb = (qe && qe->rot_kind == "rwht")
                                       ? static_cast<int64_t>(qe->rot_block)
                                       : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_block", 0));
                const int64_t rs = (qe && qe->rot_kind == "rwht")
                                       ? static_cast<int64_t>(qe->rot_seed)
                                       : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_seed", 1337));
                return {rb, rs};
            };
            const auto rq = rot_of(wqn), rr = rot_of(wrn), rg = rot_of(wgn);
            if (rq == rr && rq == rg && (rq.first == 0 || rq.first == 128)) {
                auto sc_name = [&](const std::string& wn) -> std::string {
                    const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
                    return (qe && !qe->scale_tensor.empty()) ? qe->scale_tensor : (wn + ".scales");
                };
                uint32_t wq = 0, wsq = 0, wr = 0, wsr = 0, wg = 0, wsg = 0;
                if (Status st = bind_w(wqn, wq); !st) return st;
                if (Status st = bind_w(sc_name(wqn), wsq); !st) return st;
                if (Status st = bind_w(wrn, wr); !st) return st;
                if (Status st = bind_w(sc_name(wrn), wsr); !st) return st;
                if (Status st = bind_w(wgn, wg); !st) return st;
                if (Status st = bind_w(sc_name(wgn), wsg); !st) return st;
                AttrMap qa;
                qa.set("rot_block", rq.first);
                qa.set("rot_seed", rq.second);
                std::vector<uint32_t> qrg;
                if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv",
                                            {qh, wq, wsq, wr, wsr, wg, wsg}, 3, qa, {}, qrg); !st) return st;
                q_lin = qrg[0];
                r_lin = qrg[1];
                gate = qrg[2];
                fused_qrg = true;
            }
        }
        if (!fused_qrg) {
            if (Status st = linear_i8(qh, lp + "attn.wq_du.weight", q_lin); !st) return st;
        }
        if (Status st = reshape(q_lin, {Mi, NH, D}, q_3d); !st) return st;
        {
            AttrMap ca;
            ca.set("mode", static_cast<int64_t>(0));
            ca.set("use_scale", true);
            ca.set("use_log", !is_sliding);
            ca.set("thresh", cfg.qk_l2_clip_threshold);
            ca.set("alpha", cfg.log_scaling_alpha);
            ca.set("n_floor", static_cast<double>(cfg.log_scaling_n_floor));
            ca.set("eps", cfg.rms_norm_eps);
            if (Status st = gb.add_node("core", "inkling_norm_clip", {q_3d, w_qsc, pos_ids}, 1, ca, {}, tmp); !st) return st;
            q_n = tmp[0];
        }

        uint32_t k_lin = 0, k_dyn = 0, k_sc = 0, k_3d = 0, k_n = 0;
        if (Status st = linear_i8(kh, lp + "attn.wk_dv.weight", k_lin); !st) return st;
        if (!is_sliding) {
            if (Status st = linear_dense(kh, lp + "attn.k_sconv.weight_proj", k_dyn); !st) return st;
        }
        if (M <= 16u && D == 128) {
            uint32_t kw = 0, kst = 0;
            if (Status st = bind_w(lp + (is_sliding ? "attn.k_sconv.weight" : "attn.k_sconv.static_w"), kw); !st) return st;
            if (Status st = bind_in("ck" + stag, TensorDesc::make_dense(DType::FP32, {16, KVH * D}), conv_states[slot * 4u + 0u], kst); !st) return st;
            std::vector<uint32_t> sins = {k_lin, kw, kst, pos_ids};
            if (!is_sliding) sins.push_back(k_dyn);
            AttrMap ca;
            ca.set("dynamic", !is_sliding);
            ca.set("head_dim", static_cast<int64_t>(D));
            ca.set("n_heads", KVH);
            ca.set("mode", static_cast<int64_t>(1));
            ca.set("thresh", cfg.qk_l2_clip_threshold);
            ca.set("eps", cfg.rms_norm_eps);
            if (Status st = gb.add_node("core", "inkling_shortconv_norm_clip", sins, 1, ca, {}, tmp); !st) return st;
            k_n = tmp[0];
        } else {
            if (Status st = shortconv(k_lin, lp + (is_sliding ? "attn.k_sconv.weight" : "attn.k_sconv.static_w"),
                                      conv_states[slot * 4u + 0u], KVH * D, pos_ids, !is_sliding, k_dyn,
                                      "ck" + stag, k_sc); !st) return st;
            if (Status st = reshape(k_sc, {Mi, KVH, D}, k_3d); !st) return st;
            {
                AttrMap ca;
                ca.set("mode", static_cast<int64_t>(1));
                ca.set("use_scale", false);
                ca.set("use_log", false);
                ca.set("thresh", cfg.qk_l2_clip_threshold);
                ca.set("eps", cfg.rms_norm_eps);
                if (Status st = gb.add_node("core", "inkling_norm_clip", {k_3d, w_qsc, pos_ids}, 1, ca, {}, tmp); !st) return st;
                k_n = tmp[0];
            }
        }

        uint32_t v_lin = 0, v_dyn = 0, v_sc = 0, v_3d = 0, v_n = 0;
        if (Status st = linear_i8(vh, lp + "attn.wv_dv.weight", v_lin); !st) return st;
        if (!is_sliding) {
            if (Status st = linear_dense(vh, lp + "attn.v_sconv.weight_proj", v_dyn); !st) return st;
        }
        if (M <= 16u && D == 128) {
            uint32_t vw = 0, vst = 0;
            if (Status st = bind_w(lp + (is_sliding ? "attn.v_sconv.weight" : "attn.v_sconv.static_w"), vw); !st) return st;
            if (Status st = bind_in("cv" + stag, TensorDesc::make_dense(DType::FP32, {16, KVH * D}), conv_states[slot * 4u + 1u], vst); !st) return st;
            std::vector<uint32_t> sins = {v_lin, vw, vst, pos_ids};
            if (!is_sliding) sins.push_back(v_dyn);
            AttrMap ca;
            ca.set("dynamic", !is_sliding);
            ca.set("head_dim", static_cast<int64_t>(D));
            ca.set("n_heads", KVH);
            ca.set("mode", static_cast<int64_t>(2));
            ca.set("eps", cfg.rms_norm_eps);
            if (Status st = gb.add_node("core", "inkling_shortconv_norm_clip", sins, 1, ca, {}, tmp); !st) return st;
            v_n = tmp[0];
        } else {
            if (Status st = shortconv(v_lin, lp + (is_sliding ? "attn.v_sconv.weight" : "attn.v_sconv.static_w"),
                                      conv_states[slot * 4u + 1u], KVH * D, pos_ids, !is_sliding, v_dyn,
                                      "cv" + stag, v_sc); !st) return st;
            if (Status st = reshape(v_sc, {Mi, KVH, D}, v_3d); !st) return st;
            {
                AttrMap ca;
                ca.set("mode", static_cast<int64_t>(2));
                ca.set("use_scale", false);
                ca.set("use_log", false);
                ca.set("eps", cfg.rms_norm_eps);
                if (Status st = gb.add_node("core", "inkling_norm_clip", {v_3d, w_qsc, pos_ids}, 1, ca, {}, tmp); !st) return st;
                v_n = tmp[0];
            }
        }

        uint32_t kc_tid = 0, vc_tid = 0, ks_tid = 0, vs_tid = 0;
        const bool slot_i8 = kv_int8 && kv_ks && kv_vs;
        if (kv_int8 && (!slot_i8 || slot >= kv_ks->size() || slot >= kv_vs->size())) {
            return Status::error(StatusCode::InvalidArg, "inkling INT8 KV scale buffers missing for slot");
        }
        const TensorDesc kvd = TensorDesc::make_dense(slot_i8 ? DType::INT8 : DType::BF16, {kv_caps[slot], KVH, D});
        const TensorDesc kvsd = TensorDesc::make_dense(DType::FP16, {kv_caps[slot], KVH, 4});
        if (Status st = bind_in("kk" + stag, kvd, kv_k[slot], kc_tid); !st) return st;
        if (Status st = bind_in("kv" + stag, kvd, kv_v[slot], vc_tid); !st) return st;
        if (slot_i8) {
            if (Status st = bind_in("kks" + stag, kvsd, (*kv_ks)[slot], ks_tid); !st) return st;
            if (Status st = bind_in("kvs" + stag, kvsd, (*kv_vs)[slot], vs_tid); !st) return st;
        }
        // For M >= 16 prefill, read in-chunk K/V directly inside inkling_sdpa and commit
        // to the sliding ring cache *after* SDPA so kv_cap == sliding_window_size never
        // overwrites previous-chunk keys before attention reads them.
        const bool defer_kv_append = (M >= 16u);
        auto emit_kv_append = [&]() -> Status {
            if (slot_i8) {
                return gb.add_node("core", "inkling_kv_append_i8", {k_n, v_n, kc_tid, vc_tid, ks_tid, vs_tid, pos_ids}, 0, AttrMap{}, {}, tmp);
            }
            return gb.add_node("core", "inkling_kv_append", {k_n, v_n, kc_tid, vc_tid, pos_ids}, 0, AttrMap{}, {}, tmp);
        };
        if (!defer_kv_append) {
            if (Status st = emit_kv_append(); !st) return st;
        }

        if (!fused_qrg) {
            if (Status st = linear_i8(qh, lp + "attn.wr_du.weight", r_lin); !st) return st;
        }
        if (Status st = reshape(r_lin, {Mi, NH, DR}, r_3d); !st) return st;
        {
            AttrMap ca;
            ca.set("mode", static_cast<int64_t>(0));
            ca.set("use_scale", true);
            ca.set("use_log", !is_sliding);
            ca.set("thresh", cfg.rel_l2_clip_threshold);
            ca.set("alpha", cfg.log_scaling_alpha);
            ca.set("n_floor", static_cast<double>(cfg.log_scaling_n_floor));
            ca.set("eps", cfg.rms_norm_eps);
            if (Status st = gb.add_node("core", "inkling_norm_clip", {r_3d, w_rsc, pos_ids}, 1, ca, {}, tmp); !st) return st;
            r_n = tmp[0];
        }
        if (Status st = linear_dense(qh, lp + "attn.attn_sink_proj.weight", sinks); !st) return st;
        if (!fused_qrg) {
            if (Status st = linear_i8(qh, lp + "attn.gate_attn.weight", gate); !st) return st;
        }
        {
            AttrMap sa;
            sa.set("sliding_window", is_sliding ? static_cast<int64_t>(cfg.sliding_window_size) : static_cast<int64_t>(0));
            sa.set("rel_extent", static_cast<int64_t>(is_sliding ? cfg.sliding_window_size : cfg.rel_extent));
            sa.set("scaling", attn_scale);
            std::vector<uint32_t> sdpa_ins;
            if (slot_i8) {
                sdpa_ins = {q_n, kc_tid, vc_tid, ks_tid, vs_tid, r_n, w_rp, sinks, gate, pos_ids};
            } else {
                sdpa_ins = {q_n, kc_tid, vc_tid, r_n, w_rp, sinks, gate, pos_ids};
            }
            if (defer_kv_append) {
                sdpa_ins.push_back(k_n);
                sdpa_ins.push_back(v_n);
            }
            if (Status st = gb.add_node("core", slot_i8 ? "inkling_sdpa_i8" : "inkling_sdpa", sdpa_ins, 1, sa, {}, tmp); !st) return st;
            sdpa_o = tmp[0];
        }
        if (defer_kv_append) {
            if (Status st = emit_kv_append(); !st) return st;
        }
        if (Status st = linear_i8(sdpa_o, lp + "attn.wo_ud.weight", o_lin); !st) return st;
        std::vector<uint32_t> mlp_bs = bs_in;
        uint32_t res_f = 0;
        if (M <= 16u) {
            uint32_t aw = 0, ast = 0;
            if (Status st = bind_w(lp + "attn_sconv.weight", aw); !st) return st;
            if (Status st = bind_in("ca" + stag, TensorDesc::make_dense(DType::FP32, {16, H}), conv_states[slot * 4u + 2u], ast); !st) return st;
            std::vector<uint32_t> sins = {o_lin, aw, ast, pos_ids};
            if (!is_bnd) sins.push_back(block_res);
            AttrMap sa;
            sa.set("round_bf16", false);
            if (Status st = gb.add_node("core", "inkling_shortconv_res", sins, 1, sa, {}, tmp); !st) return st;
            res_f = tmp[0];
            if (is_bnd) mlp_bs.push_back(block_res);
        } else {
            if (Status st = shortconv(o_lin, lp + "attn_sconv.weight", conv_states[slot * 4u + 2u],
                                      H, pos_ids, false, 0u, "ca" + stag, ac_b); !st) return st;
            if (Status st = cast_dt(ac_b, "fp32", ac_f); !st) return st;
            res_f = ac_f;
            if (is_bnd) {
                mlp_bs.push_back(block_res);
            } else {
                if (Status st = add_f32(block_res, ac_f, res_f); !st) return st;
            }
        }
        mlp_bs.push_back(res_f);

        uint32_t mq_mlp = 0, mq_mlp2 = 0, mlp_h_f = 0, mlp_in_bf16 = 0, mlp_in_f32 = 0;
        if (Status st = bind_w("model.llm.attn_res.mlp_queries." + std::to_string(li), mq_mlp); !st) return st;
        if (Status st = reshape(mq_mlp, {1, H}, mq_mlp2); !st) return st;
        {
            std::vector<uint32_t> mo;
            if (Status st = attn_res(mlp_bs, mq_mlp2, 1, mo); !st) return st;
            mlp_h_f = mo[0];
        }
        if (has_msg) {
            if (Status st = msg_gate(mlp_h_f, m_mlp, lp + "controllers.mlp", mlp_h_f); !st) return st;
        }
        if (Status st = rmsnorm_f32_to_bf16(mlp_h_f, lp + "mlp_norm.weight", mlp_in_bf16); !st) return st;

        uint32_t r_logits = 0, w_rb = 0;
        if (M == 1u && (H % 4) == 0 && (E % 2) == 0) {
            uint32_t w_rg = 0;
            if (Status st = bind_w(lp + "mlp.gate.weight", w_rg); !st) return st;
            if (Status st = gb.add_node("core", "inkling_router_bf16", {mlp_in_bf16, w_rg}, 1, AttrMap{}, {}, tmp); !st) return st;
            r_logits = tmp[0];
        } else {
            if (Status st = cast_dt(mlp_in_bf16, "fp32", mlp_in_f32); !st) return st;
            if (Status st = linear_dense(mlp_in_f32, lp + "mlp.gate.weight", r_logits); !st) return st;
        }
        if (use_les_proto) {
            int32_t tap_i = -1;
            if (cur_exec == 0u) tap_i = 0;
            else if (cur_exec == 4u) tap_i = 1;
            else if (cur_exec == 8u) tap_i = 2;
            else if (cur_exec == 12u) tap_i = 3;
            else if (cur_exec == 15u) tap_i = 4;
            if (tap_i >= 0) {
                AttrMap ta;
                ta.set("src_off", static_cast<int64_t>(0));
                ta.set("dst_off", static_cast<int64_t>(tap_i) * E);
                ta.set("n_words", E);
                ta.set("ring_doorbell", static_cast<int64_t>(tap_i == 4 ? 1 : 0));
                std::vector<uint32_t> tout;
                if (Status st = gb.add_node("core", "les_tap",
                                            {r_logits, les_rl_tid, les_seq_tid, les_db_tid, r_logits},
                                            1, ta, {}, tout); !st) return st;
                les_mark_outs.emplace_back("les_rl" + std::to_string(tap_i), tout[0]);
            }
        }
        if (Status st = bind_w(lp + "mlp.gate.bias", w_rb); !st) return st;
        AttrMap ra;
        ra.set("top_k", TK);
        ra.set("score_fn", std::string("sigmoid"));
        ra.set("norm_topk_prob", cfg.norm_topk_prob);
        ra.set("route_scale", cfg.routed_scaling_factor);
        std::vector<uint32_t> rout;
        if (Status st = gb.add_node("core", "moe_topk_route", {r_logits, w_rb}, 2, ra, {}, rout); !st) return st;
        uint32_t topk_ids = rout[0], topk_w = rout[1];
        if (stage == InklingStage::EpiPre) {
            if (Status st = gb.mark_output(mlp_in_bf16, "epi_mlp_in"); !st) return st;
            if (Status st = gb.mark_output(res_f, "epi_res_f"); !st) return st;
            if (Status st = gb.mark_output(topk_ids, "epi_topk_ids"); !st) return st;
            if (Status st = gb.mark_output(topk_w, "epi_topk_w"); !st) return st;
            h_out = res_f;
            return Status::ok();
        }

        uint32_t mlp_out = 0;
        if (li < cfg.nvfp4_layer_end) {
            // Resident lossless NVFP4 experts (L0-19).
            uint32_t w13 = 0, ws13 = 0, wo13 = 0, w2 = 0, ws2 = 0, wo2 = 0;
            if (Status st = bind_w(lp + "mlp.experts.w13_weight", w13); !st) return st;
            if (Status st = bind_w(lp + "mlp.experts.w13_weight_scale", ws13); !st) return st;
            if (Status st = bind_w(lp + "mlp.experts.w13_weight_outer", wo13); !st) return st;
            if (Status st = bind_w(lp + "mlp.experts.w2_weight", w2); !st) return st;
            if (Status st = bind_w(lp + "mlp.experts.w2_weight_scale", ws2); !st) return st;
            if (Status st = bind_w(lp + "mlp.experts.w2_weight_outer", wo2); !st) return st;

            if (M >= 16u) {
                AttrMap ga;
                ga.set("gate_softcap", cfg.mlp_gate_softcap);
                ga.set("up_softcap", cfg.mlp_up_softcap);
                if (Status st = gb.add_node("core", "moe_nvfp4_bf16_wmma",
                                            {mlp_in_bf16, topk_ids, topk_w, w13, ws13, wo13, w2, ws2, wo2},
                                            1, ga, {}, tmp); !st) return st;
                mlp_out = tmp[0];
            } else {
                AttrMap aq;
                aq.set("group_size", static_cast<int64_t>(32));
                aq.set("act_group_size", static_cast<int64_t>(32));
                aq.set("rot_block", static_cast<int64_t>(0));
                aq.set("rot_seed", static_cast<int64_t>(0));
                std::vector<uint32_t> xq3;
                if (Status st = gb.add_node("core", "act_rwht_quant_a8", {mlp_in_bf16}, 3, aq, {}, xq3); !st) return st;
                AttrMap g13;
                g13.set("act_group_size", static_cast<int64_t>(32));
                g13.set("gate_softcap", cfg.mlp_gate_softcap);
                g13.set("up_softcap", cfg.mlp_up_softcap);
                std::vector<uint32_t> mid_o;
                if (Status st = gb.add_node("core", "moe_nvfp4_w13_silu", {xq3[0], xq3[1], topk_ids, w13, ws13, wo13}, 1, g13, {}, mid_o); !st) return st;
                std::vector<uint32_t> mq3;
                if (Status st = gb.add_node("core", "act_rwht_quant_a8", {mid_o[0]}, 3, aq, {}, mq3); !st) return st;
                uint32_t mq_3d = 0, ms_3d = 0;
                if (Status st = reshape(mq3[0], {Mi, TK, I / 4}, mq_3d); !st) return st;
                if (Status st = reshape(mq3[1], {Mi, TK, I / 32}, ms_3d); !st) return st;
                AttrMap g2;
                g2.set("act_group_size", static_cast<int64_t>(32));
                if (Status st = gb.add_node("core", "moe_nvfp4_w2_reduce", {mq_3d, ms_3d, topk_ids, topk_w, w2, ws2, wo2}, 1, g2, {}, tmp); !st) return st;
                mlp_out = tmp[0];
            }
        } else {
            // Interleaved per-row INT8 experts (L20-23, optionally offloaded via 4-plane GPU paging or prefill full_stage).
            const int32_t tier_mi = (expert_tier && expert_tier->active()) ? expert_tier->moe_index(li) : -1;
            const bool use_tier = (tier_mi >= 0);
            uint32_t w13 = 0, ws13 = 0, w2 = 0, ws2 = 0;
            if (use_tier) {
                const uint32_t mi = static_cast<uint32_t>(tier_mi);
                if (!full_stage_experts && expert_tier->gpu_paging()) {
                    const int64_t src_u4 = static_cast<int64_t>(expert_tier->host_layer_u4(mi));
                    const int64_t dst_u4 = static_cast<int64_t>(expert_tier->vram_layer_u4(mi));
                    const int64_t st_ints = static_cast<int64_t>(expert_tier->page_state_ints());
                    const int64_t max_moves = std::min<int64_t>(E, Mi * TK);
                    uint32_t w_hp = 0, w_vp = 0, w_pm = 0, w_ps = 0;
                    const std::string ltag = "#igp" + std::to_string(mi);
                    if (Status st = bind_in("tier_host" + ltag, TensorDesc::make_dense(DType::INT32, {src_u4 * 4}),
                                            expert_tier->host_layer_dev_ptr(mi), w_hp); !st) return st;
                    if (Status st = bind_in("tier_vram" + ltag, TensorDesc::make_dense(DType::INT32, {dst_u4 * 4}),
                                            expert_tier->vram_layer_ptr(mi), w_vp); !st) return st;
                    if (Status st = bind_in("tier_meta" + ltag, TensorDesc::make_dense(DType::INT32, {42}),
                                            expert_tier->h2p_meta_ptr(mi), w_pm); !st) return st;
                    if (Status st = bind_in("tier_state" + ltag, TensorDesc::make_dense(DType::INT32, {st_ints}),
                                            expert_tier->page_state_ptr(mi), w_ps); !st) return st;
                    AttrMap pa;
                    pa.set("num_experts", static_cast<int64_t>(expert_tier->n_experts()));
                    pa.set("n_total", static_cast<int64_t>(expert_tier->n_total()));
                    pa.set("max_moves", max_moves);
                    pa.set("num_planes", static_cast<int64_t>(expert_tier->n_planes()));
                    pa.set("splits", static_cast<int64_t>(expert_tier->gpu_page_splits()));
                    pa.set("src_total_u4", src_u4);
                    pa.set("dst_total_u4", dst_u4);
                    std::vector<uint32_t> page_out;
                    const uint32_t raw_topk_ids = topk_ids;
                    if (use_les_proto) {
                        uint32_t w_pmf = 0;
                        if (Status st = bind_in("tier_pfmeta" + ltag,
                                                TensorDesc::make_dense(DType::INT32, {static_cast<int64_t>(expert_tier->les_proto_pf_meta_ints())}),
                                                expert_tier->les_proto_pf_meta_dev_ptr(mi), w_pmf); !st) return st;
                        pa.set("pf_k", static_cast<int64_t>(expert_tier->les_proto_pf_k()));
                        if (Status st = gb.add_node("core", "moe_page_remap_les",
                                                    {topk_ids, w_hp, w_vp, w_pm, w_ps, w_pmf, les_seq_tid},
                                                    1, pa, {}, page_out); !st) return st;
                        topk_ids = page_out[0];
                        AttrMap ta1;
                        ta1.set("src_off", static_cast<int64_t>(0));
                        ta1.set("dst_off", static_cast<int64_t>(mi) * TK);
                        ta1.set("n_words", TK);
                        ta1.set("ring_doorbell", static_cast<int64_t>(0));
                        std::vector<uint32_t> sid_o;
                        if (Status st = gb.add_node("core", "les_tap",
                                                    {raw_topk_ids, les_sid_tid, les_seq_tid, les_db_tid, topk_ids},
                                                    1, ta1, {}, sid_o); !st) return st;
                        les_mark_outs.emplace_back("les_sid" + std::to_string(mi), sid_o[0]);
                        AttrMap ta2;
                        ta2.set("src_off", static_cast<int64_t>(0));
                        ta2.set("dst_off", static_cast<int64_t>(mi) * E);
                        ta2.set("n_words", E);
                        ta2.set("ring_doorbell", static_cast<int64_t>(0));
                        std::vector<uint32_t> slc_o;
                        if (Status st = gb.add_node("core", "les_tap",
                                                    {w_ps, les_slc_tid, les_seq_tid, les_db_tid, topk_ids},
                                                    1, ta2, {}, slc_o); !st) return st;
                        les_mark_outs.emplace_back("les_slc" + std::to_string(mi), slc_o[0]);
                    } else {
                        if (Status st = gb.add_node("core", "moe_page_remap", {topk_ids, w_hp, w_vp, w_pm, w_ps}, 1, pa, {}, page_out); !st) return st;
                        topk_ids = page_out[0];
                    }
                }
                if (Status st = bind_in("t_w13" + stag, expert_tier->tensor_desc(mi, MoETensorKind::GateW, full_stage_experts),
                                        expert_tier->device_ptr(mi, MoETensorKind::GateW, full_stage_experts), w13); !st) return st;
                if (Status st = bind_in("t_ws13" + stag, expert_tier->tensor_desc(mi, MoETensorKind::GateS, full_stage_experts),
                                        expert_tier->device_ptr(mi, MoETensorKind::GateS, full_stage_experts), ws13); !st) return st;
                if (Status st = bind_in("t_w2" + stag, expert_tier->tensor_desc(mi, MoETensorKind::UpW, full_stage_experts),
                                        expert_tier->device_ptr(mi, MoETensorKind::UpW, full_stage_experts), w2); !st) return st;
                if (Status st = bind_in("t_ws2" + stag, expert_tier->tensor_desc(mi, MoETensorKind::UpS, full_stage_experts),
                                        expert_tier->device_ptr(mi, MoETensorKind::UpS, full_stage_experts), ws2); !st) return st;
            } else {
                if (Status st = bind_w(lp + "mlp.experts.w13_weight", w13); !st) return st;
                if (Status st = bind_w(lp + "mlp.experts.w13_weight_scale", ws13); !st) return st;
                if (Status st = bind_w(lp + "mlp.experts.w2_weight", w2); !st) return st;
                if (Status st = bind_w(lp + "mlp.experts.w2_weight_scale", ws2); !st) return st;
            }
            if (M >= 16u && (H % 128) == 0 && (I % 128) == 0 && ((I * 2) % 128) == 0) {
                AttrMap ga;
                ga.set("gate_softcap", cfg.mlp_gate_softcap);
                ga.set("up_softcap", cfg.mlp_up_softcap);
                if (Status st = gb.add_node("core", "inkling_moe_i8_wmma",
                                            {mlp_in_bf16, topk_ids, topk_w, w13, ws13, w2, ws2},
                                            1, ga, {}, tmp); !st) return st;
                mlp_out = tmp[0];
            } else {
                AttrMap aq1;
                aq1.set("group_size", H);
                aq1.set("act_group_size", static_cast<int64_t>(0));
                aq1.set("rot_block", static_cast<int64_t>(0));
                aq1.set("rot_seed", static_cast<int64_t>(0));
                std::vector<uint32_t> xq3;
                if (Status st = gb.add_node("core", "act_rwht_quant_a8", {mlp_in_bf16}, 3, aq1, {}, xq3); !st) return st;
                AttrMap g13;
                g13.set("gate_softcap", cfg.mlp_gate_softcap);
                g13.set("up_softcap", cfg.mlp_up_softcap);
                std::vector<uint32_t> mid_o;
                if (Status st = gb.add_node("core", "inkling_moe_i8_w13_silu", {xq3[0], xq3[1], topk_ids, w13, ws13}, 1, g13, {}, mid_o); !st) return st;
                AttrMap aq2;
                aq2.set("group_size", I);
                aq2.set("act_group_size", static_cast<int64_t>(0));
                aq2.set("rot_block", static_cast<int64_t>(0));
                aq2.set("rot_seed", static_cast<int64_t>(0));
                std::vector<uint32_t> mq3;
                if (Status st = gb.add_node("core", "act_rwht_quant_a8", {mid_o[0]}, 3, aq2, {}, mq3); !st) return st;
                uint32_t mq_3d = 0, ms_3d = 0;
                if (Status st = reshape(mq3[0], {Mi, TK, I / 4}, mq_3d); !st) return st;
                if (Status st = reshape(mq3[1], {Mi, TK, 1}, ms_3d); !st) return st;
                if (Status st = gb.add_node("core", "inkling_moe_i8_w2_reduce", {mq_3d, ms_3d, topk_ids, topk_w, w2, ws2}, 1, AttrMap{}, {}, tmp); !st) return st;
                mlp_out = tmp[0];
                if (M == 1u && use_tier && !full_stage_experts && expert_tier->cpu_miss()) {
                    const uint32_t mi = static_cast<uint32_t>(tier_mi);
                    uint32_t cpu_out = 0;
                    if (Status st = bind_in("t_cpumiss" + stag, TensorDesc::make_dense(DType::BF16, {Mi, H}),
                                            expert_tier->cpu_miss_out_dev_ptr(mi), cpu_out); !st) return st;
                    std::vector<uint32_t> merged;
                    if (Status st = gb.add_node("core", "add", {mlp_out, cpu_out}, 1, AttrMap{}, {}, merged); !st) return st;
                    mlp_out = merged[0];
                }
            }
        }

        if (M <= 16u) {
            uint32_t mw = 0, mst = 0;
            if (Status st = bind_w(lp + "mlp_sconv.weight", mw); !st) return st;
            if (Status st = bind_in("cm" + stag, TensorDesc::make_dense(DType::FP32, {16, H}), conv_states[slot * 4u + 3u], mst); !st) return st;
            AttrMap sa;
            sa.set("round_bf16", true);
            if (Status st = gb.add_node("core", "inkling_shortconv_res", {mlp_out, mw, mst, pos_ids, res_f}, 1, sa, {}, tmp); !st) return st;
            h_out = tmp[0];
            return Status::ok();
        }
        uint32_t mc_b = 0, mc_f = 0, sum_f = 0, out_b = 0;
        if (Status st = shortconv(mlp_out, lp + "mlp_sconv.weight", conv_states[slot * 4u + 3u],
                                  H, pos_ids, false, 0u, "cm" + stag, mc_b); !st) return st;
        if (Status st = cast_dt(mc_b, "fp32", mc_f); !st) return st;
        if (Status st = add_f32(res_f, mc_f, sum_f); !st) return st;
        // Match HF layer return dtype (BF16) before next layer input.
        if (Status st = cast_dt(sum_f, "bf16", out_b); !st) return st;
        return cast_dt(out_b, "fp32", h_out);
    };

    const uint32_t loop_start = cfg.loop_core_start;
    const uint32_t loop_end = cfg.loop_core_end;
    const uint32_t n_loop = loop_end > loop_start ? (loop_end - loop_start) : 0u;
    const uint32_t n_passes = (n_loop > 0u && cfg.loop_num_passes > 1u) ? cfg.loop_num_passes : 1u;

    std::vector<uint32_t> tap_tids;
    if (tap_layers && !tap_layers->empty()) tap_tids.assign(tap_layers->size(), UINT32_MAX);
    auto maybe_tap = [&](int32_t eff_layer, uint32_t h_fp32_tid) -> Status {
        if (!tap_layers || tap_layers->empty()) return Status::ok();
        for (size_t k = 0; k < tap_layers->size(); ++k) {
            if ((*tap_layers)[k] == eff_layer) {
                uint32_t tb = 0;
                if (Status st = cast_dt(h_fp32_tid, "bf16", tb); !st) return st;
                tap_tids[k] = tb;
            }
        }
        return Status::ok();
    };
    int32_t eff_idx = 0;

    if (stage == InklingStage::Full || stage == InklingStage::Body) {
        // 1. Prologue (L0..loop_start-1).
        for (uint32_t li = 0; li < loop_start; ++li) {
            const uint32_t h_in = h_f32;
            if (Status st = run_layer(li, li, -1, h_in, bs, 0u, 0u, h_f32); !st) return st;
            if ((li % n_blk) == 0u) bs.push_back(h_in);
            if (Status st = maybe_tap(eff_idx++, h_f32); !st) return st;
        }
        const uint32_t pre_loop_h = h_f32;
        const std::vector<uint32_t> pre_loop_bs = bs;

        // 2. First pass over loop layers (no messages).
        uint32_t prev_bs12 = 0u;
        for (uint32_t li = loop_start; li < loop_end; ++li) {
            const uint32_t h_in = h_f32;
            if (Status st = run_layer(li, li, -1, h_in, bs, 0u, 0u, h_f32); !st) return st;
            if ((li % n_blk) == 0u) {
                bs.push_back(h_in);
                if (li > loop_start) prev_bs12 = h_in;
            }
            if (Status st = maybe_tap(eff_idx++, h_f32); !st) return st;
        }
        uint32_t prev_h = h_f32;

        // 3. Remaining passes over loop layers (cross-pass messages from previous pass).
        for (uint32_t pass = 1; pass < n_passes; ++pass) {
            const uint32_t p_bs12 = prev_bs12;
            const uint32_t p_h = prev_h;
            h_f32 = pre_loop_h;
            bs = pre_loop_bs;
            uint32_t next_bs12 = 0u;
            for (uint32_t li = loop_start; li < loop_end; ++li) {
                const uint32_t slot = cfg.num_hidden_layers + (pass - 1u) * n_loop + (li - loop_start);
                const uint32_t h_in = h_f32;
                if (Status st = run_layer(li, slot, static_cast<int32_t>(li - loop_start),
                                          h_in, bs, p_bs12, p_h, h_f32); !st) return st;
                if ((li % n_blk) == 0u) {
                    bs.push_back(h_in);
                    if (li > loop_start) next_bs12 = h_in;
                }
                if (Status st = maybe_tap(eff_idx++, h_f32); !st) return st;
            }
            prev_bs12 = next_bs12;
            prev_h = h_f32;
        }

        const uint32_t epi_stop = (stage == InklingStage::Body) ? split_layer : cfg.num_hidden_layers;
        // 4. Epilogue (loop_end..epi_stop-1).
        for (uint32_t li = loop_end; li < epi_stop; ++li) {
            const uint32_t h_in = h_f32;
            if (Status st = run_layer(li, li, -1, h_in, bs, 0u, 0u, h_f32); !st) return st;
            if ((li % n_blk) == 0u) bs.push_back(h_in);
            if (Status st = maybe_tap(eff_idx++, h_f32); !st) return st;
        }

        if (stage == InklingStage::Body) {
            uint32_t h_out_b = 0;
            if (Status st = cast_dt(h_f32, "bf16", h_out_b); !st) return st;
            if (Status st = gb.mark_output(h_out_b, "body_h"); !st) return st;
            for (size_t k = 0; k < bs.size(); ++k) {
                if (Status st = gb.mark_output(bs[k], "body_bs_" + std::to_string(k)); !st) return st;
            }
            if (tap_layers && !tap_layers->empty()) {
                for (size_t k = 0; k < tap_layers->size(); ++k) {
                    if (tap_tids[k] != UINT32_MAX) {
                        if (Status st = gb.mark_output(tap_tids[k], "tap_" + std::to_string(k)); !st) return st;
                    }
                }
            }
            return gb.finalize(out_graph);
        }
    } else if (stage == InklingStage::EpiLayer) {
        if (Status st = run_layer(epi_layer, epi_layer, -1, h_f32, bs, 0u, 0u, h_f32); !st) return st;
        uint32_t h_out_b = 0;
        if (Status st = cast_dt(h_f32, "bf16", h_out_b); !st) return st;
        if (Status st = gb.mark_output(h_out_b, "epi_h"); !st) return st;
        return gb.finalize(out_graph);
    } else if (stage == InklingStage::EpiPre) {
        if (Status st = run_layer(epi_layer, epi_layer, -1, h_f32, bs, 0u, 0u, h_f32); !st) return st;
        return gb.finalize(out_graph);
    }

    // 5. Final BlockAttentionResidual -> RMSNorm -> cropped unembed -> softcap.
    uint32_t fq = 0, fq2 = 0, final_f32 = 0, final_bf16 = 0, raw_logits = 0, logits_tid = 0;
    if (Status st = bind_w("model.llm.attn_res.output_query", fq); !st) return st;
    if (Status st = reshape(fq, {1, H}, fq2); !st) return st;
    {
        std::vector<uint32_t> src = bs;
        src.push_back(h_f32);
        std::vector<uint32_t> fo;
        if (Status st = attn_res(src, fq2, 1, fo); !st) return st;
        final_f32 = fo[0];
    }
    if (Status st = rmsnorm_f32_to_bf16(final_f32, "model.llm.norm.weight", final_bf16); !st) return st;
    auto mark_taps = [&]() -> Status {
        if (!tap_layers || tap_layers->empty()) return Status::ok();
        for (size_t k = 0; k < tap_layers->size(); ++k) {
            if ((*tap_layers)[k] == eff_idx) {
                // Distinct copy so mark_output never deduplicates tap_3 with h_chunk.
                std::vector<uint32_t> cp;
                if (Status st = gb.add_node("core", "copy", {final_bf16}, 1, AttrMap{}, {}, cp); !st) return st;
                tap_tids[k] = cp[0];
            }
        }
        for (size_t k = 0; k < tap_layers->size(); ++k) {
            if (tap_tids[k] != UINT32_MAX) {
                if (Status st = gb.mark_output(tap_tids[k], "tap_" + std::to_string(k)); !st) return st;
            }
        }
        return Status::ok();
    };
    if (stage == InklingStage::FinalNorm || !emit_logits) {
        if (Status st = gb.mark_output(final_bf16, "h_chunk"); !st) return st;
        if (Status st = mark_taps(); !st) return st;
        return gb.finalize(out_graph);
    }
    if (Status st = linear_i8(final_bf16, "model.llm.unembed.weight", raw_logits); !st) return st;
    {
        AttrMap sca;
        sca.set("cap", cfg.final_logit_softcapping);
        if (Status st = gb.add_node("core", "softcap", {raw_logits}, 1, sca, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (d_greedy_out) {
        std::vector<uint32_t> ao;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, ao); !st) return st;
        if (Status st = gb.mark_output(ao[0], "argmax"); !st) return st;
    }
    if (Status st = mark_taps(); !st) return st;
    for (const auto& lm : les_mark_outs) {
        if (Status st = gb.mark_output(lm.second, lm.first); !st) return st;
    }
    return gb.finalize(out_graph);
}

Status build_inkling_lm_head_graph(const OpsetRegistry& opset,
                                   const ModelConfig& cfg,
                                   const WeightStore& weights,
                                   const LoomContainer* loom_c,
                                   void* d_h_last,
                                   Graph& out_graph,
                                   std::vector<InputBind>& out_binds) {
    if (!loom_c) return Status::error(StatusCode::VerifyFailed, "inkling lm_head requires LoomContainer");
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    uint32_t h_in = 0, wt = 0, ws = 0;
    if (Status st = bind_in("h_last", TensorDesc::make_dense(DType::BF16, {1, H}), d_h_last, h_in); !st) return st;
    const std::string wn = "model.llm.unembed.weight";
    const WeightTensor* w = weights.find(wn);
    if (!w) return Status::error(StatusCode::NotFound, "missing inkling unembed weight");
    const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wn);
    const std::string sn = (qe && !qe->scale_tensor.empty()) ? qe->scale_tensor : (wn + ".scales");
    const WeightTensor* s = weights.find(sn);
    if (!s) return Status::error(StatusCode::NotFound, "missing inkling unembed scales");
    if (Status st = bind_in(wn, w->desc, w->device_ptr, wt); !st) return st;
    if (Status st = bind_in(sn, s->desc, s->device_ptr, ws); !st) return st;
    const int64_t rb = (qe && qe->rot_kind == "rwht")
                           ? static_cast<int64_t>(qe->rot_block)
                           : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_block", 0));
    const int64_t rs = (qe && qe->rot_kind == "rwht")
                           ? static_cast<int64_t>(qe->rot_seed)
                           : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_seed", 1337));
    AttrMap qa;
    qa.set("trans_b", true);
    qa.set("rot_block", rb);
    qa.set("rot_seed", rs);
    std::vector<uint32_t> raw, out;
    if (Status st = gb.add_node("core", "linear_i8_w8a8", {h_in, wt, ws}, 1, qa, {}, raw); !st) return st;
    AttrMap sca;
    sca.set("cap", cfg.final_logit_softcapping);
    if (Status st = gb.add_node("core", "softcap", {raw[0]}, 1, sca, {}, out); !st) return st;
    if (Status st = gb.mark_output(out[0], "logits"); !st) return st;
    return gb.finalize(out_graph);
}

// Muse Glimmer (muse_glimmer) text decoder: nested weight prefix, centered
// RMSNorm layers (4 norms/layer), weightless Q/K RMSNorm (Q scaled by
// qk_scale_factor), separate per-element sigmoid attention gate, per-layer
// sliding-window RoPE / full-attention NoPE, and hybrid SWA ring KV cache.
Status build_muse_decoder_graph(const OpsetRegistry& opset,
                                const ModelConfig& cfg,
                                const WeightStore& weights,
                                const LoomContainer* loom_c,
                                KvCache& kv,
                                uint32_t max_seq,
                                uint32_t M,
                                bool emit_lm_head,
                                void* d_tok_ids,
                                void* d_cos,
                                void* d_sin,
                                void* d_ones_h,
                                void* d_ones_d,
                                void* d_qscale_d,
                                Graph& out_graph,
                                std::vector<InputBind>& out_binds,
                                void* d_greedy_tok = nullptr,
                                void* d_emb_in = nullptr,
                                const std::vector<int32_t>* tap_layers = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    auto bind_w = [&](const std::string& wname, uint32_t& tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        return bind_in(wname, wt->desc, wt->device_ptr, tid);
    };
    const DType dt = cfg.dtype;
    const int64_t Mi = static_cast<int64_t>(M);
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t HQ = static_cast<int64_t>(cfg.num_attention_heads);
    const int64_t HKV = static_cast<int64_t>(cfg.num_key_value_heads);
    const int64_t D = static_cast<int64_t>(cfg.head_dim);
    const int64_t QDIM = HQ * D;
    const int64_t half_d = D / 2;
    const std::string wp = "model.language_model.";
    std::vector<int32_t> tap_list;
    std::vector<int32_t> tap_slot_by_layer;
    std::vector<uint32_t> tap_tids;
    if (tap_layers && !tap_layers->empty()) {
        tap_list = *tap_layers;
        tap_tids.assign(tap_list.size(), kInvalidId);
        tap_slot_by_layer.assign(cfg.num_hidden_layers, -1);
        for (size_t i = 0; i < tap_list.size(); ++i) {
            const int32_t tl = tap_list[i];
            if (tl < 0 || static_cast<uint32_t>(tl) >= cfg.num_hidden_layers) {
                return Status::error(StatusCode::VerifyFailed, "Muse Glimmer tap layer out of range");
            }
            tap_slot_by_layer[static_cast<size_t>(tl)] = static_cast<int32_t>(i);
        }
    }

    uint32_t tok_id = 0, pos_ids = 0, seq_len = 0, cos_t = 0, sin_t = 0;
    if (!d_emb_in) {
        if (Status st = bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {Mi}), d_tok_ids, tok_id); !st) return st;
    }
    if (Status st = bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {Mi}), kv.pos_ids_ptr(), pos_ids); !st) return st;
    if (Status st = bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), kv.seq_len_ptr(), seq_len); !st) return st;
    if (Status st = bind_in("cos", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_cos, cos_t); !st) return st;
    if (Status st = bind_in("sin", TensorDesc::make_dense(dt, {static_cast<int64_t>(max_seq), half_d}), d_sin, sin_t); !st) return st;
    if (!d_ones_h || !d_ones_d || !d_qscale_d) {
        return Status::error(StatusCode::Internal, "Muse Glimmer decoder requires norm/scale constant buffers");
    }
    uint32_t ones_h_t = 0, ones_d_t = 0, qscale_d_t = 0;
    if (Status st = bind_in("muse.ones_h", TensorDesc::make_dense(dt, {H}), d_ones_h, ones_h_t); !st) return st;
    if (Status st = bind_in("muse.ones_d", TensorDesc::make_dense(dt, {D}), d_ones_d, ones_d_t); !st) return st;
    if (Status st = bind_in("muse.qscale_d", TensorDesc::make_dense(dt, {D}), d_qscale_d, qscale_d_t); !st) return st;

    uint32_t h = 0;
    std::vector<uint32_t> tmp;
    if (d_emb_in) {
        if (Status st = bind_in("emb_in", TensorDesc::make_dense(dt, {Mi, H}), d_emb_in, h); !st) return st;
    } else {
        uint32_t w_emb = 0;
        if (Status st = bind_w(wp + "embed_tokens.weight", w_emb); !st) return st;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_id}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];
    }

    AttrMap rms_attrs;
    rms_attrs.set("eps", cfg.rms_norm_eps);
    rms_attrs.set("centered", false);
    AttrMap centered_rms_attrs = rms_attrs;
    centered_rms_attrs.set("centered", true);
    AttrMap centered_post_attrs = centered_rms_attrs;
    centered_post_attrs.set("eps", cfg.post_norm_eps);

    // Normed input embeddings (weightless RMSNorm).
    if (Status st = gb.add_node("core", "rmsnorm", {h, ones_h_t}, 1, rms_attrs, {}, tmp); !st) return st;
    h = tmp[0];

    auto emit_linear = [&](uint32_t x_tid, const std::string& wname, uint32_t& out_tid) -> Status {
        const WeightTensor* wt = weights.find(wname);
        if (!wt) return Status::error(StatusCode::NotFound, "missing weight tensor: " + wname);
        uint32_t w_tid = 0;
        if (Status st = bind_w(wname, w_tid); !st) return st;
        std::vector<uint32_t> o;
        AttrMap lin_attrs;
        lin_attrs.set("trans_b", true);
        if (wt->desc.dtype == DType::LLOYD3NZ) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LLOYD3NZ weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for LLOYD3NZ weight: " + wname);
            }
            const int64_t g = static_cast<int64_t>(qe->group_size);
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            uint32_t ws_tid = 0, cb_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            if (Status st = bind_w(qe->codebook_tensor, cb_tid); !st) return st;
            uint32_t sm_tid = 0;
            const bool has_smooth = !qe->smooth_tensor.empty();
            if (has_smooth) {
                if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
            }
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            if (lloyd3nz_i8_path_enabled() && static_cast<int64_t>(M) >= 128 &&
                wt->desc.rank == 2 && k_dim > 0 && (k_dim % 128) == 0 &&
                (g == 32 || g == 64) && (rb == 0 || rb == 128)) {
                AttrMap qp;
                qp.set("group_size", g);
                qp.set("rot_block", rb);
                qp.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
                std::vector<uint32_t> qp_ins = {x_tid};
                if (has_smooth) qp_ins.push_back(sm_tid);
                std::vector<uint32_t> qp_out;
                if (Status st = gb.add_node("core", "lloyd3nz_act_quant", qp_ins, 2, qp, {}, qp_out); !st) return st;
                AttrMap qa;
                qa.set("group_size", g);
                const char* row_scale_env = std::getenv("LOOM_MUSE_ROW_SCALE");
                if (row_scale_env && row_scale_env[0] == '1' && g == 32) {
                    std::vector<uint32_t> xsr_out;
                    if (Status st = gb.add_node("core", "lloyd3nz_xs_row_max",
                                                {qp_out[1]}, 1, AttrMap{}, {}, xsr_out); !st) return st;
                    std::vector<uint32_t> xqr_out;
                    AttrMap ra;
                    ra.set("group_size", g);
                    if (Status st = gb.add_node("core", "lloyd3nz_act_rescale_row",
                                                {qp_out[0], qp_out[1], xsr_out[0]}, 1, ra, {}, xqr_out); !st) return st;
                    if (Status st = gb.add_node("core", "linear_lloyd3nz_i8_row",
                                                {xqr_out[0], qp_out[1], xsr_out[0], w_tid, ws_tid, cb_tid},
                                                1, qa, {}, o); !st) return st;
                } else {
                    if (Status st = gb.add_node("core", "linear_lloyd3nz_i8",
                                                {qp_out[0], qp_out[1], w_tid, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
                }
                out_tid = o[0];
                return Status::ok();
            }
            AttrMap pa;
            pa.set("rot_block", rb);
            pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            std::vector<uint32_t> ap_ins = {x_tid};
            if (has_smooth) ap_ins.push_back(sm_tid);
            std::vector<uint32_t> xp;
            if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
            AttrMap qa;
            qa.set("group_size", g);
            if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w_tid, ws_tid, cb_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "INT4 weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT4 weight: " + wname);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            int64_t ag = (rb == 128 && wg == k_dim) ? 0 : (rb == 128 ? 128 : 32);
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "INT8 weight requires .loom QMET metadata: " + wname);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(wname);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT8 weight: " + wname);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_w(qe->scale_tensor, ws_tid); !st) return st;
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            if (rb != 0 && rb != 128) {
                return Status::error(StatusCode::Unsupported, "INT8 linear requires rot_block 0 or 128: " + wname);
            }
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, o); !st) return st;
            out_tid = o[0];
            return Status::ok();
        }
        if (wt->desc.dtype != DType::BF16) {
            return Status::error(StatusCode::Unsupported, "unsupported Muse Glimmer linear dtype: " + wname);
        }
        if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, lin_attrs, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };

    AttrMap r_q_attrs;
    r_q_attrs.set("shape", std::vector<int64_t>{Mi, HQ, D});
    AttrMap r_kv_attrs;
    r_kv_attrs.set("shape", std::vector<int64_t>{Mi, HKV, D});
    AttrMap r_flat_attrs;
    r_flat_attrs.set("shape", std::vector<int64_t>{Mi, QDIM});

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = wp + "layers." + std::to_string(l) + ".";
        const bool is_sliding = (cfg.lfm3_layer_kind(l) == 2u);
        const bool use_rope = (cfg.layer_rope_theta.size() == cfg.num_hidden_layers)
                                  ? !cfg.layer_is_nope(l)
                                  : is_sliding;
        const bool ring = kv.layer_is_ring(l);

        uint32_t w_in = 0, w_pa = 0, w_pf = 0, w_pff = 0;
        if (Status st = bind_w(p + "input_layernorm.weight", w_in); !st) return st;
        if (Status st = bind_w(p + "post_attention_layernorm.weight", w_pa); !st) return st;
        if (Status st = bind_w(p + "pre_feedforward_layernorm.weight", w_pf); !st) return st;
        if (Status st = bind_w(p + "post_feedforward_layernorm.weight", w_pff); !st) return st;

        uint32_t n1 = 0;
        if (Status st = gb.add_node("core", "rmsnorm", {h, w_in}, 1, centered_rms_attrs, {}, tmp); !st) return st;
        n1 = tmp[0];

        uint32_t q_lin = 0, k_lin = 0, v_lin = 0, gate_lin = 0;
        bool fused_qkv = false;
        if ((M == 1u || M >= 64u) && M < 128u && loom_c) {
            const std::string qn = p + "self_attn.q_proj.weight";
            const std::string kn = p + "self_attn.k_proj.weight";
            const std::string vn = p + "self_attn.v_proj.weight";
            const WeightTensor* qw = weights.find(qn);
            const WeightTensor* kw = weights.find(kn);
            const WeightTensor* vw = weights.find(vn);
            if (qw && kw && vw && qw->desc.dtype == DType::LLOYD3NZ &&
                kw->desc.dtype == DType::LLOYD3NZ && vw->desc.dtype == DType::LLOYD3NZ &&
                qw->desc.rank == 2 && kw->desc.rank == 2 && vw->desc.rank == 2 &&
                qw->desc.dims[1] == kw->desc.dims[1] && qw->desc.dims[1] == vw->desc.dims[1]) {
                const LoomQuantEntry* qe_q = loom_c->find_quant_for_tensor(qn);
                const LoomQuantEntry* qe_k = loom_c->find_quant_for_tensor(kn);
                const LoomQuantEntry* qe_v = loom_c->find_quant_for_tensor(vn);
                auto rb_of = [](const LoomQuantEntry* qe) -> int64_t {
                    return (qe && qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
                };
                if (qe_q && qe_k && qe_v &&
                    !qe_q->scale_tensor.empty() && !qe_k->scale_tensor.empty() && !qe_v->scale_tensor.empty() &&
                    !qe_q->codebook_tensor.empty() && !qe_k->codebook_tensor.empty() && !qe_v->codebook_tensor.empty() &&
                    qe_q->group_size == qe_k->group_size && qe_q->group_size == qe_v->group_size &&
                    (qe_q->group_size == 32 || qe_q->group_size == 64) &&
                    (rb_of(qe_q) == 0 || rb_of(qe_q) == 128) &&
                    (rb_of(qe_k) == 0 || rb_of(qe_k) == 128) &&
                    (rb_of(qe_v) == 0 || rb_of(qe_v) == 128)) {
                    uint32_t wq_t = 0, wsq_t = 0, cbq_t = 0;
                    uint32_t wk_t = 0, wsk_t = 0, cbk_t = 0;
                    uint32_t wv_t = 0, wsv_t = 0, cbv_t = 0;
                    if (Status st = bind_w(qn, wq_t); !st) return st;
                    if (Status st = bind_w(qe_q->scale_tensor, wsq_t); !st) return st;
                    if (Status st = bind_w(qe_q->codebook_tensor, cbq_t); !st) return st;
                    if (Status st = bind_w(kn, wk_t); !st) return st;
                    if (Status st = bind_w(qe_k->scale_tensor, wsk_t); !st) return st;
                    if (Status st = bind_w(qe_k->codebook_tensor, cbk_t); !st) return st;
                    if (Status st = bind_w(vn, wv_t); !st) return st;
                    if (Status st = bind_w(qe_v->scale_tensor, wsv_t); !st) return st;
                    if (Status st = bind_w(qe_v->codebook_tensor, cbv_t); !st) return st;
                    auto emit_prep = [&](const LoomQuantEntry* qe, uint32_t& out_tid) -> Status {
                        AttrMap pa;
                        pa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : int64_t{0});
                        pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
                        std::vector<uint32_t> ap_ins = {n1};
                        if (!qe->smooth_tensor.empty()) {
                            uint32_t sm_tid = 0;
                            if (Status st = bind_w(qe->smooth_tensor, sm_tid); !st) return st;
                            ap_ins.push_back(sm_tid);
                        }
                        std::vector<uint32_t> xp;
                        if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
                        out_tid = xp[0];
                        return Status::ok();
                    };
                    const bool shared_prep =
                        qe_q->smooth_tensor == qe_k->smooth_tensor &&
                        qe_q->smooth_tensor == qe_v->smooth_tensor &&
                        rb_of(qe_q) == rb_of(qe_k) && rb_of(qe_q) == rb_of(qe_v) &&
                        qe_q->rot_seed == qe_k->rot_seed && qe_q->rot_seed == qe_v->rot_seed;
                    uint32_t xpq = 0, xpk = 0, xpv = 0;
                    if (shared_prep) {
                        if (Status st = emit_prep(qe_q, xpq); !st) return st;
                        xpk = xpq;
                        xpv = xpq;
                    } else {
                        if (Status st = emit_prep(qe_q, xpq); !st) return st;
                        if (Status st = emit_prep(qe_k, xpk); !st) return st;
                        if (Status st = emit_prep(qe_v, xpv); !st) return st;
                    }
                    AttrMap qa;
                    qa.set("group_size", static_cast<int64_t>(qe_q->group_size));
                    std::vector<uint32_t> qkv_ins = {xpq, wq_t, wsq_t, cbq_t,
                                                     wk_t, wsk_t, cbk_t,
                                                     wv_t, wsv_t, cbv_t};
                    if (!shared_prep) {
                        qkv_ins.push_back(xpk);
                        qkv_ins.push_back(xpv);
                    }
                    std::vector<uint32_t> qkvo;
                    if (Status st = gb.add_node("core", "lloyd3nz_qkv", qkv_ins, 3, qa, {}, qkvo); !st) return st;
                    q_lin = qkvo[0];
                    k_lin = qkvo[1];
                    v_lin = qkvo[2];
                    fused_qkv = true;
                }
            }
        }
        if (!fused_qkv) {
            if (Status st = emit_linear(n1, p + "self_attn.q_proj.weight", q_lin); !st) return st;
            if (Status st = emit_linear(n1, p + "self_attn.k_proj.weight", k_lin); !st) return st;
            if (Status st = emit_linear(n1, p + "self_attn.v_proj.weight", v_lin); !st) return st;
        }
        if (Status st = emit_linear(n1, p + "self_attn.gate_proj.weight", gate_lin); !st) return st;

        uint32_t q3 = 0, k3 = 0, v3 = 0;
        if (Status st = gb.add_node("core", "reshape", {q_lin}, 1, r_q_attrs, {}, tmp); !st) return st;
        q3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {k_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        k3 = tmp[0];
        if (Status st = gb.add_node("core", "reshape", {v_lin}, 1, r_kv_attrs, {}, tmp); !st) return st;
        v3 = tmp[0];

        // Weightless per-head Q/K RMSNorm; Q is scaled by qk_scale_factor via the
        // constant weight (rmsnorm multiplies by w, with w = 1 * qk_scale_factor).
        uint32_t q_n = 0, k_n = 0;
        if (Status st = gb.add_node("core", "rmsnorm", {q3, qscale_d_t}, 1, rms_attrs, {}, tmp); !st) return st;
        q_n = tmp[0];
        if (Status st = gb.add_node("core", "rmsnorm", {k3, ones_d_t}, 1, rms_attrs, {}, tmp); !st) return st;
        k_n = tmp[0];

        const TensorDesc kv_desc = kv.layer_kv_desc(l);
        const bool kv_i8 = kv.is_int8();
        uint32_t kc = 0, vc = 0, ks = 0, vs = 0;
        if (Status st = bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, kv.layer_k(l), kc); !st) return st;
        if (Status st = bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, kv.layer_v(l), vc); !st) return st;
        if (kv_i8) {
            const TensorDesc kvs_desc = kv.layer_kv_scale_desc(l);
            if (Status st = bind_in("l" + std::to_string(l) + ".k_scale", kvs_desc,
                                    kv.layer_k_scale(l), ks); !st) return st;
            if (Status st = bind_in("l" + std::to_string(l) + ".v_scale", kvs_desc,
                                    kv.layer_v_scale(l), vs); !st) return st;
        }

        uint32_t q_attn = q_n;
        if (use_rope) {
            AttrMap ra;
            ra.set("head_dim", D);
            ra.set("interleaved", false);
            ra.set("ring", ring);
            std::vector<uint32_t> qro;
            if (kv_i8) {
                if (Status st = gb.add_node("core", "rope_kv_append_i8",
                                            {q_n, k_n, v3, cos_t, sin_t, pos_ids, kc, vc, ks, vs},
                                            1, ra, {}, qro); !st) return st;
            } else {
                if (Status st = gb.add_node("core", "rope_kv_append",
                                            {q_n, k_n, v3, cos_t, sin_t, pos_ids, kc, vc},
                                            1, ra, {}, qro); !st) return st;
            }
            q_attn = qro[0];
        } else {
            std::vector<uint32_t> no_out;
            if (kv_i8) {
                AttrMap ka;
                ka.set("ring", ring);
                if (Status st = gb.add_node("core", "kv_append_i8",
                                            {k_n, v3, kc, vc, ks, vs, pos_ids}, 0, ka, {}, no_out); !st) return st;
            } else {
                if (Status st = gb.add_node("core", "kv_append", {k_n, v3, kc, vc, pos_ids}, 0, AttrMap{}, {}, no_out); !st) return st;
            }
        }

        AttrMap sa;
        sa.set("scale", 0.0);
        sa.set("causal", true);
        sa.set("sliding_window", is_sliding ? static_cast<int64_t>(cfg.sliding_window_size) : static_cast<int64_t>(0));
        sa.set("ring", ring);
        uint32_t attn3 = 0;
        if (kv_i8) {
            if (Status st = gb.add_node("core", "sdpa_kv_i8",
                                        {q_attn, kc, vc, ks, vs, seq_len}, 1, sa, {}, tmp); !st) return st;
        } else {
            if (Status st = gb.add_node("core", "sdpa_kv", {q_attn, kc, vc, seq_len}, 1, sa, {}, tmp); !st) return st;
        }
        attn3 = tmp[0];

        uint32_t attn_flat = 0;
        if (Status st = gb.add_node("core", "reshape", {attn3}, 1, r_flat_attrs, {}, tmp); !st) return st;
        attn_flat = tmp[0];
        uint32_t gated = 0;
        if (Status st = gb.add_node("core", "sigmoid_mul", {attn_flat, gate_lin}, 1, AttrMap{}, {}, tmp); !st) return st;
        gated = tmp[0];

        uint32_t o_lin = 0;
        if (Status st = emit_linear(gated, p + "self_attn.o_proj.weight", o_lin); !st) return st;

        uint32_t o_post = 0;
        if (Status st = gb.add_node("core", "rmsnorm", {o_lin, w_pa}, 1, centered_post_attrs, {}, tmp); !st) return st;
        o_post = tmp[0];
        if (Status st = gb.add_node("core", "add", {h, o_post}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];

        uint32_t pf = 0;
        if (Status st = gb.add_node("core", "rmsnorm", {h, w_pf}, 1, centered_rms_attrs, {}, tmp); !st) return st;
        pf = tmp[0];
        uint32_t g_lin = 0, u_lin = 0;
        if (Status st = emit_linear(pf, p + "mlp.gate_proj.weight", g_lin); !st) return st;
        if (Status st = emit_linear(pf, p + "mlp.up_proj.weight", u_lin); !st) return st;
        uint32_t mid = 0;
        if (Status st = gb.add_node("core", "silu_mul", {g_lin, u_lin}, 1, AttrMap{}, {}, tmp); !st) return st;
        mid = tmp[0];
        uint32_t d_lin = 0;
        if (Status st = emit_linear(mid, p + "mlp.down_proj.weight", d_lin); !st) return st;
        uint32_t ffn_post = 0;
        if (Status st = gb.add_node("core", "rmsnorm", {d_lin, w_pff}, 1, centered_post_attrs, {}, tmp); !st) return st;
        ffn_post = tmp[0];
        if (Status st = gb.add_node("core", "add", {h, ffn_post}, 1, AttrMap{}, {}, tmp); !st) return st;
        h = tmp[0];
        if (!tap_list.empty() && tap_slot_by_layer[l] >= 0) {
            tap_tids[static_cast<size_t>(tap_slot_by_layer[l])] = h;
        }
    }

    if (!emit_lm_head) {
        if (Status st = gb.mark_output(h, "hidden"); !st) return st;
        for (size_t i = 0; i < tap_list.size(); ++i) {
            if (tap_tids[i] == kInvalidId) {
                return Status::error(StatusCode::Internal, "Muse Glimmer tap was not captured");
            }
            if (Status st = gb.mark_output(tap_tids[i], "tap_l" + std::to_string(tap_list[i])); !st) return st;
        }
        return gb.finalize(out_graph);
    }

    uint32_t w_fn = 0;
    if (Status st = bind_w(wp + "norm.weight", w_fn); !st) return st;
    if (Status st = gb.add_node("core", "rmsnorm", {h, w_fn}, 1, rms_attrs, {}, tmp); !st) return st;
    uint32_t normed = tmp[0];
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    uint32_t logits_tid = 0;
    if (Status st = emit_linear(normed, lm_name, logits_tid); !st) return st;
    if (cfg.final_logit_softcapping > 0.0) {
        AttrMap sc;
        sc.set("cap", cfg.final_logit_softcapping);
        sc.set("scale", cfg.output_multiplier > 0.0 ? cfg.output_multiplier : 1.0);
        if (Status st = gb.add_node("core", "softcap", {logits_tid}, 1, sc, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    if (d_greedy_tok != nullptr) {
        std::vector<uint32_t> amax_out;
        if (Status st = gb.add_node("core", "argmax", {logits_tid}, 1, AttrMap{}, {}, amax_out); !st) return st;
        if (Status st = gb.mark_output(amax_out[0], "greedy_tok"); !st) return st;
    }
    return gb.finalize(out_graph);
}

Status build_lm_head_graph(const OpsetRegistry& opset,
                           const ModelConfig& cfg,
                           const WeightStore& weights,
                           const LoomContainer* loom_c,
                           int32_t act_group_override,
                           void* d_h_last,
                           Graph& out_graph,
                           std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    uint32_t next_in = 0;
    auto bind_in = [&](const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) -> Status {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        out_binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    };
    const bool muse = cfg.is_muse_glimmer();
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    const std::string norm_name = muse ? "model.language_model.norm.weight" : "model.norm.weight";
    const WeightTensor* w_fn = weights.find(norm_name);
    const WeightTensor* w_lm = weights.find(lm_name);
    if (!w_fn || !w_lm) return Status::error(StatusCode::NotFound, "missing norm/lm_head weight");
    uint32_t h = 0, n = 0, lm = 0;
    if (Status st = bind_in("h_last", TensorDesc::make_dense(cfg.dtype, {1, static_cast<int64_t>(cfg.hidden_size)}), d_h_last, h); !st) return st;
    if (Status st = bind_in(norm_name, w_fn->desc, w_fn->device_ptr, n); !st) return st;
    if (Status st = bind_in("lm_head.weight", w_lm->desc, w_lm->device_ptr, lm); !st) return st;
    AttrMap norm_attrs;
    norm_attrs.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> tmp;
    if (Status st = gb.add_node("core", "rmsnorm", {h, n}, 1, norm_attrs, {}, tmp); !st) return st;
    uint32_t logits_tid = 0;
    if (w_lm->desc.dtype == DType::INT4_SYM_G && loom_c) {
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe) return Status::error(StatusCode::VerifyFailed, "missing QMET for lm_head");
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws) return Status::error(StatusCode::NotFound, "missing lm_head scale tensor");
        uint32_t ws_tid = 0;
        if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
        const int64_t wg = static_cast<int64_t>(qe->group_size);
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        int64_t ag = act_group_override;
        if (ag < 0) ag = (rb == 128 && wg == w_lm->desc.dims[1]) ? 0 : (rb == 128 ? 128 : 32);
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("group_size", wg);
        qa.set("act_group_size", ag);
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i4_w4a8", {tmp[0], lm, ws_tid}, 1, qa, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    } else if (w_lm->desc.dtype == DType::INT8 && loom_c) {
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe || qe->scale_tensor.empty()) return Status::error(StatusCode::VerifyFailed, "missing QMET for INT8 lm_head");
        const WeightTensor* ws = weights.find(qe->scale_tensor);
        if (!ws) return Status::error(StatusCode::NotFound, "missing lm_head scale tensor");
        uint32_t ws_tid = 0;
        if (Status st = bind_in(qe->scale_tensor, ws->desc, ws->device_ptr, ws_tid); !st) return st;
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        if (rb != 0 && rb != 128) return Status::error(StatusCode::Unsupported, "INT8 lm_head requires rot_block 0 or 128");
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("rot_block", rb);
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i8_w8a8", {tmp[0], lm, ws_tid}, 1, qa, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    } else {
        AttrMap lin_attrs;
        lin_attrs.set("trans_b", true);
        if (Status st = gb.add_node("core", "linear", {tmp[0], lm}, 1, lin_attrs, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    }
    if (muse && cfg.final_logit_softcapping > 0.0) {
        AttrMap sc;
        sc.set("cap", cfg.final_logit_softcapping);
        sc.set("scale", cfg.output_multiplier > 0.0 ? cfg.output_multiplier : 1.0);
        if (Status st = gb.add_node("core", "softcap", {logits_tid}, 1, sc, {}, tmp); !st) return st;
        logits_tid = tmp[0];
    }
    if (Status st = gb.mark_output(logits_tid, "logits"); !st) return st;
    return gb.finalize(out_graph);
}

struct DSparkConfig {
    std::string arch;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_layers = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t vocab_size = 0;
    int64_t draft_vocab_size = 0;
    int64_t block_size = 0;
    int64_t mask_token_id = 0;
    int64_t markov_rank = 0;
    int64_t context_window = 0; // 0 = unlimited (runtime auto/default applies separately)
    int64_t lm_head_pad_m = 16;
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    bool rope_interleaved = false;
    std::string markov_head_type = "vanilla";
    bool enable_confidence_head = false;
    bool confidence_head_with_markov = true;
    bool sample_from_anchor = true;
    std::vector<int32_t> target_layer_ids;
    std::string fc_tensor;
    int64_t fc_split = 0;
    bool dflash2 = false;
    bool dflare = false;
    int64_t conv_kernel_size = 0;
    int64_t conv_group_size = 0;
    int64_t selector_rank = 0;
    int64_t selector_top_k = 0;
    int64_t prediction_tokens = 0;
    int64_t verified_anchor_tokens = 0;
};

Status load_dspark_config(const LoomContainer& c, DSparkConfig& d) {
    d.arch = c.meta_string("draft.arch", "");
    d.hidden_size = static_cast<int64_t>(c.meta_u64("draft.hidden_size", 0));
    d.intermediate_size = static_cast<int64_t>(c.meta_u64("draft.intermediate_size", 0));
    d.num_layers = static_cast<int64_t>(c.meta_u64("draft.num_layers", 0));
    d.num_heads = static_cast<int64_t>(c.meta_u64("draft.num_attention_heads", 0));
    d.num_kv_heads = static_cast<int64_t>(c.meta_u64("draft.num_kv_heads", 0));
    d.head_dim = static_cast<int64_t>(c.meta_u64("draft.head_dim", 0));
    d.vocab_size = static_cast<int64_t>(c.meta_u64("draft.vocab_size", 0));
    d.draft_vocab_size = static_cast<int64_t>(c.meta_u64("draft.draft_vocab_size", 0));
    d.block_size = static_cast<int64_t>(c.meta_u64("draft.block_size", 0));
    d.mask_token_id = static_cast<int64_t>(c.meta_u64("draft.mask_token_id", 0));
    d.markov_rank = static_cast<int64_t>(c.meta_u64("draft.markov_rank", 0));
    d.context_window = static_cast<int64_t>(c.meta_u64("draft.context_window", 0));
    d.rms_norm_eps = c.meta_f64("draft.rms_norm_eps", 1e-6);
    d.rope_theta = c.meta_f64("draft.rope_theta", 10000.0);
    d.rope_interleaved = c.meta_bool("draft.rope_interleaved", false);
    d.markov_head_type = c.meta_string("draft.markov_head_type", "vanilla");
    d.enable_confidence_head = c.meta_bool("draft.enable_confidence_head", false);
    d.confidence_head_with_markov = c.meta_bool("draft.confidence_head_with_markov", true);
    d.sample_from_anchor = c.meta_bool("draft.sample_from_anchor", true);
    d.fc_tensor = c.meta_string("draft.fc_tensor", "");
    d.fc_split = static_cast<int64_t>(c.meta_u64("draft.fc_split", 0));
    d.dflash2 = c.meta_bool("draft.dflash2", false);
    if (!d.dflash2) {
        const std::string& a = d.arch;
        d.dflash2 = a.find("DFlash2") != std::string::npos || a.find("dflash2") != std::string::npos;
    }
    if (c.find_meta("draft.rope_interleaved")) {
        d.rope_interleaved = c.meta_bool("draft.rope_interleaved", false);
    } else if (d.dflash2) {
        // Legacy DFlash2 artifacts (LFM3) predate the draft.rope_interleaved key and use NeoX-style RoPE.
        d.rope_interleaved = true;
    }
    d.dflare = (d.arch == "inkling2_loop_mtp") ||
               (d.fc_tensor.empty() && c.find("fuse_weight") != nullptr);
    d.conv_kernel_size = static_cast<int64_t>(c.meta_u64("draft.conv_kernel_size", 0));
    d.conv_group_size = static_cast<int64_t>(c.meta_u64("draft.conv_group_size", 0));
    d.selector_rank = static_cast<int64_t>(c.meta_u64("draft.selector_rank", 0));
    d.selector_top_k = static_cast<int64_t>(c.meta_u64("draft.selector_top_k", 0));
    d.prediction_tokens = static_cast<int64_t>(c.meta_u64("draft.prediction_tokens", 0));
    d.verified_anchor_tokens = static_cast<int64_t>(c.meta_u64("draft.verified_anchor_tokens", 0));
    d.target_layer_ids.clear();
    const std::string ids = c.meta_string("draft.target_layer_ids", "");
    size_t pos = 0;
    while (pos < ids.size()) {
        size_t comma = ids.find(',', pos);
        const std::string tok = ids.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) d.target_layer_ids.push_back(static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (d.hidden_size <= 0 || d.intermediate_size <= 0 || d.num_layers <= 0 || d.num_heads <= 0 ||
        d.num_kv_heads <= 0 || d.head_dim <= 0 || d.vocab_size <= 0 || d.draft_vocab_size <= 0 ||
        d.block_size <= 0 || d.target_layer_ids.empty() ||
        (!d.dflare && (d.fc_tensor.empty() || d.fc_split <= 0))) {
        return Status::error(StatusCode::VerifyFailed, "draft .loom missing required draft.* META fields");
    }
    if (!d.dflare && d.fc_split != static_cast<int64_t>(d.target_layer_ids.size())) {
        return Status::error(StatusCode::VerifyFailed, "draft.fc_split must equal len(draft.target_layer_ids)");
    }
    if (d.dflash2) {
        if (d.conv_kernel_size != 2) {
            return Status::error(StatusCode::Unsupported, "DFlash2 draft requires conv_kernel_size=2");
        }
        if (d.conv_group_size != 16) {
            return Status::error(StatusCode::Unsupported, "DFlash2 draft requires conv_group_size=16");
        }
        if (d.selector_rank != 256 || d.selector_top_k != 16) {
            return Status::error(StatusCode::Unsupported, "DFlash2 draft requires selector_rank=256 and selector_top_k=16");
        }
        if (d.prediction_tokens <= 0 || d.prediction_tokens >= d.block_size) {
            return Status::error(StatusCode::VerifyFailed, "DFlash2 draft invalid prediction_tokens");
        }
        if (d.verified_anchor_tokens != 0 && d.verified_anchor_tokens != 1) {
            return Status::error(StatusCode::Unsupported, "DFlash2 draft requires verified_anchor_tokens=1");
        }
    } else if (d.markov_rank > 0) {
        if (d.markov_head_type != "vanilla" && !(d.dflare && d.markov_head_type == "rnn_hidden")) {
            return Status::error(StatusCode::Unsupported,
                                 "DSpark markov_head_type '" + d.markov_head_type + "' not supported yet (vanilla only)");
        }
    } else if (!d.markov_head_type.empty() && d.markov_head_type != "none" &&
               d.markov_head_type != "vanilla") {
        return Status::error(StatusCode::Unsupported,
                             "DSpark markov_head_type '" + d.markov_head_type + "' not supported");
    }
    if (!d.sample_from_anchor) {
        return Status::error(StatusCode::Unsupported, "DSpark sample_from_anchor=false not supported yet");
    }
    const int64_t needed_pad = d.block_size + (d.markov_rank > 0 ? 1 : 0);
    d.lm_head_pad_m = std::max<int64_t>(8, ((needed_pad + 7) / 8) * 8);
    return Status::ok();
}

const WeightTensor* find_weight_any(const WeightStore& weights, const std::string& base, std::string* actual = nullptr) {
    auto try_one = [&](const std::string& n) -> const WeightTensor* {
        const WeightTensor* wt = weights.find(n);
        if (wt && actual) *actual = n;
        return wt;
    };
    if (const WeightTensor* wt = try_one(base)) return wt;
    if (base.rfind("model.", 0) != 0) return try_one("model." + base);
    return try_one(base.substr(6));
}

struct DraftGraphIo {
    GraphBuilder& gb;
    std::vector<InputBind>& binds;
    uint32_t next_in = 0;

    Status bind_in(const std::string& name, const TensorDesc& desc, void* ptr, uint32_t& tid) {
        if (Status st = gb.add_input(name, desc, tid); !st) return st;
        binds.push_back(InputBind{next_in++, ptr});
        return Status::ok();
    }

    Status bind_weight(const WeightStore& weights, const std::string& base, uint32_t& tid) {
        std::string actual;
        const WeightTensor* wt = find_weight_any(weights, base, &actual);
        if (!wt) return Status::error(StatusCode::NotFound, "missing draft/target weight tensor: " + base);
        return bind_in(base, wt->desc, wt->device_ptr, tid);
    }

    Status linear(const WeightStore& weights, const LoomContainer* loom_c,
                  uint32_t x_tid, const std::string& base_name, uint32_t& out_tid) {
        std::string actual;
        const WeightTensor* wt = find_weight_any(weights, base_name, &actual);
        if (!wt) return Status::error(StatusCode::NotFound, "missing draft/target weight tensor: " + base_name);
        uint32_t w_tid = 0;
        if (Status st = bind_weight(weights, base_name, w_tid); !st) return st;
        std::vector<uint32_t> out;
        if (wt->desc.dtype == DType::INT4_SYM_G) {
            if (!loom_c) {
                return Status::error(StatusCode::VerifyFailed, "INT4 weight requires .loom QMET: " + base_name);
            }
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
            if (!qe || qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT4 weight: " + actual);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_weight(weights, qe->scale_tensor, ws_tid); !st) return st;
            const int64_t wg = static_cast<int64_t>(qe->group_size);
            const int64_t k_dim = wt->desc.dims[wt->desc.rank - 1];
            const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
            const int64_t ag = (rb == 128 && wg == k_dim) ? 0 : (rb == 128 ? 128 : 32);
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("group_size", wg);
            qa.set("act_group_size", ag);
            qa.set("rot_block", rb);
            qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            if (Status st = gb.add_node("core", "linear_i4_w4a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, out); !st) return st;
        } else if (wt->desc.dtype == DType::INT8) {
            if (!loom_c) {
                return Status::error(StatusCode::VerifyFailed, "INT8 weight requires .loom QMET: " + base_name);
            }
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
            const std::string sn = (qe && !qe->scale_tensor.empty()) ? qe->scale_tensor : (actual + ".scales");
            if (!find_weight_any(weights, sn)) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for INT8 weight: " + actual);
            }
            uint32_t ws_tid = 0;
            if (Status st = bind_weight(weights, sn, ws_tid); !st) return st;
            const int64_t rb = qe ? ((qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0)
                                  : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_block", 0));
            const int64_t rs = qe ? ((qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_seed) : 0)
                                  : static_cast<int64_t>(loom_c->meta_u64("model.quant_rot_seed", 0));
            AttrMap qa;
            qa.set("trans_b", true);
            qa.set("rot_block", rb);
            qa.set("rot_seed", rs);
            if (Status st = gb.add_node("core", "linear_i8_w8a8", {x_tid, w_tid, ws_tid}, 1, qa, {}, out); !st) return st;
        } else if (wt->desc.dtype == DType::LLOYD3NZ) {
            if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LLOYD3NZ weight requires .loom QMET: " + base_name);
            const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
            if (!qe || qe->scale_tensor.empty() || qe->codebook_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "missing QMET entry for LLOYD3NZ weight: " + actual);
            }
            uint32_t ws_tid = 0, cb_tid = 0;
            if (Status st = bind_weight(weights, qe->scale_tensor, ws_tid); !st) return st;
            if (Status st = bind_weight(weights, qe->codebook_tensor, cb_tid); !st) return st;
            AttrMap pa;
            pa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0);
            pa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
            std::vector<uint32_t> ap_ins = {x_tid};
            if (!qe->smooth_tensor.empty()) {
                uint32_t sm_tid = 0;
                if (Status st = bind_weight(weights, qe->smooth_tensor, sm_tid); !st) return st;
                ap_ins.push_back(sm_tid);
            }
            std::vector<uint32_t> xp;
            if (Status st = gb.add_node("core", "lloyd3nz_act_prep", ap_ins, 1, pa, {}, xp); !st) return st;
            AttrMap qa;
            qa.set("group_size", static_cast<int64_t>(qe->group_size));
            if (Status st = gb.add_node("core", "linear_lloyd3nz", {xp[0], w_tid, ws_tid, cb_tid}, 1, qa, {}, out); !st) return st;
        } else {
            AttrMap la;
            la.set("trans_b", true);
            if (Status st = gb.add_node("core", "linear", {x_tid, w_tid}, 1, la, {}, out); !st) return st;
        }
        out_tid = out[0];
        return Status::ok();
    }

    bool can_fuse_i8(const WeightStore& weights, const LoomContainer* loom_c,
                     const std::string& base_name, std::string* out_actual = nullptr,
                     std::string* out_scale = nullptr,
                     int64_t* out_rb = nullptr, int64_t* out_seed = nullptr) const {
        if (!loom_c) return false;
        std::string actual;
        const WeightTensor* wt = find_weight_any(weights, base_name, &actual);
        if (!wt || wt->desc.dtype != DType::INT8) return false;
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(actual);
        if (!qe || qe->scale_tensor.empty()) return false;
        const int64_t rb = (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : 0;
        if (rb != 0 && rb != 128) return false;
        if (out_actual) *out_actual = actual;
        if (out_scale) *out_scale = qe->scale_tensor;
        if (out_rb) *out_rb = rb;
        if (out_seed) *out_seed = static_cast<int64_t>(qe->rot_seed);
        return true;
    }

    Status qkv(const WeightStore& weights, const LoomContainer* loom_c, uint32_t x_tid,
               const std::string& q_name, const std::string& k_name, const std::string& v_name,
               uint32_t& q_out, uint32_t& k_out, uint32_t& v_out) {
        std::string qs, ks, vs;
        int64_t qrb = 0, krb = 0, vrb = 0, qs_seed = 1337, ks_seed = 1337, vs_seed = 1337;
        if (can_fuse_i8(weights, loom_c, q_name, nullptr, &qs, &qrb, &qs_seed) &&
            can_fuse_i8(weights, loom_c, k_name, nullptr, &ks, &krb, &ks_seed) &&
            can_fuse_i8(weights, loom_c, v_name, nullptr, &vs, &vrb, &vs_seed) &&
            qrb == krb && qrb == vrb && qs_seed == ks_seed && qs_seed == vs_seed) {
            uint32_t wq=0, wsq=0, wk=0, wsk=0, wv=0, wsv=0;
            if (Status st = bind_weight(weights, q_name, wq); !st) return st;
            if (Status st = bind_weight(weights, qs, wsq); !st) return st;
            if (Status st = bind_weight(weights, k_name, wk); !st) return st;
            if (Status st = bind_weight(weights, ks, wsk); !st) return st;
            if (Status st = bind_weight(weights, v_name, wv); !st) return st;
            if (Status st = bind_weight(weights, vs, wsv); !st) return st;
            AttrMap q8a;
            q8a.set("rot_block", qrb);
            q8a.set("rot_seed", qs_seed);
            std::vector<uint32_t> outs;
            if (Status st = gb.add_node("core", "linear_i8_w8a8_qkv",
                                        {x_tid, wq, wsq, wk, wsk, wv, wsv}, 3, q8a, {}, outs); !st) return st;
            q_out = outs[0];
            k_out = outs[1];
            v_out = outs[2];
            return Status::ok();
        }
        if (Status st = linear(weights, loom_c, x_tid, q_name, q_out); !st) return st;
        if (Status st = linear(weights, loom_c, x_tid, k_name, k_out); !st) return st;
        return linear(weights, loom_c, x_tid, v_name, v_out);
    }

    Status gu_silu(const WeightStore& weights, const LoomContainer* loom_c, uint32_t x_tid,
                   const std::string& g_name, const std::string& u_name, uint32_t& out_tid) {
        std::string gs, us;
        int64_t grb = 0, urb = 0, gs_seed = 1337, us_seed = 1337;
        if (can_fuse_i8(weights, loom_c, g_name, nullptr, &gs, &grb, &gs_seed) &&
            can_fuse_i8(weights, loom_c, u_name, nullptr, &us, &urb, &us_seed) &&
            grb == urb && gs_seed == us_seed) {
            uint32_t wg=0, wsg=0, wu=0, wsu=0;
            if (Status st = bind_weight(weights, g_name, wg); !st) return st;
            if (Status st = bind_weight(weights, gs, wsg); !st) return st;
            if (Status st = bind_weight(weights, u_name, wu); !st) return st;
            if (Status st = bind_weight(weights, us, wsu); !st) return st;
            AttrMap gu8a;
            gu8a.set("rot_block", grb);
            gu8a.set("rot_seed", gs_seed);
            std::vector<uint32_t> outs;
            if (Status st = gb.add_node("core", "linear_i8_w8a8_gu_silu",
                                        {x_tid, wg, wsg, wu, wsu}, 1, gu8a, {}, outs); !st) return st;
            out_tid = outs[0];
            return Status::ok();
        }
        uint32_t gate = 0, up = 0;
        if (Status st = linear(weights, loom_c, x_tid, g_name, gate); !st) return st;
        if (Status st = linear(weights, loom_c, x_tid, u_name, up); !st) return st;
        std::vector<uint32_t> sm_out;
        if (Status st = gb.add_node("core", "silu_mul", {gate, up}, 1, AttrMap{}, {}, sm_out); !st) return st;
        out_tid = sm_out[0];
        return Status::ok();
    }

    Status rmsnorm(const WeightStore& weights, uint32_t x_tid, const std::string& base_name,
                   double eps, uint32_t& out_tid) {
        uint32_t w_tid = 0;
        if (Status st = bind_weight(weights, base_name, w_tid); !st) return st;
        AttrMap a;
        a.set("eps", eps);
        std::vector<uint32_t> out;
        if (Status st = gb.add_node("core", "rmsnorm", {x_tid, w_tid}, 1, a, {}, out); !st) return st;
        out_tid = out[0];
        return Status::ok();
    }

    Status reshape(uint32_t x_tid, const std::vector<int64_t>& shape, uint32_t& out_tid) {
        AttrMap a;
        a.set("shape", shape);
        std::vector<uint32_t> out;
        if (Status st = gb.add_node("core", "reshape", {x_tid}, 1, a, {}, out); !st) return st;
        out_tid = out[0];
        return Status::ok();
    }
};

Status build_draft_context_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                                 const WeightStore& draft_w, const LoomContainer* draft_loom,
                                 KvCache& draft_kv, int64_t M, uint32_t rope_rows,
                                 const std::vector<void*>& tap_ptrs,
                                 void* safe_pos_ptr, void* append_pos_ptr,
                                 void* cos_ptr, void* sin_ptr,
                                 Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t n_taps = static_cast<int64_t>(tap_ptrs.size());
    if (n_taps != dcfg.fc_split) return Status::error(StatusCode::Internal, "draft tap count mismatch");
    const int64_t H = target_cfg.hidden_size;
    std::vector<uint32_t> tap_tids(static_cast<size_t>(n_taps));
    for (int64_t t = 0; t < n_taps; ++t) {
        if (Status st = io.bind_in("tap" + std::to_string(t), TensorDesc::make_dense(DType::BF16, {M, H}),
                                   tap_ptrs[static_cast<size_t>(t)], tap_tids[static_cast<size_t>(t)]); !st) {
            return st;
        }
    }
    uint32_t pos_tid = 0, append_pos_tid = 0, cos_tid = 0, sin_tid = 0;
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {M}), safe_pos_ptr, pos_tid); !st) return st;
    if (Status st = io.bind_in("append_pos_ids", TensorDesc::make_dense(DType::INT32, {M}), append_pos_ptr, append_pos_tid); !st) return st;
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               sin_ptr, sin_tid); !st) return st;

    std::vector<uint32_t> kc_tids(static_cast<size_t>(dcfg.num_layers));
    std::vector<uint32_t> vc_tids(static_cast<size_t>(dcfg.num_layers));
    const TensorDesc kv_desc = draft_kv.kv_desc();
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, draft_kv.layer_k(static_cast<uint32_t>(l)),
                                   kc_tids[static_cast<size_t>(l)]); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, draft_kv.layer_v(static_cast<uint32_t>(l)),
                                   vc_tids[static_cast<size_t>(l)]); !st) return st;
    }

    uint32_t acc = 0;
    for (int64_t t = 0; t < n_taps; ++t) {
        uint32_t part = 0;
        const std::string fc_name = dcfg.fc_tensor + "." + std::to_string(t);
        if (Status st = io.linear(draft_w, draft_loom, tap_tids[static_cast<size_t>(t)], fc_name, part); !st) return st;
        if (t == 0) {
            acc = part;
        } else {
            AttrMap aa;
            std::vector<uint32_t> sum;
            if (Status st = gb.add_node("core", "add", {acc, part}, 1, aa, {}, sum); !st) return st;
            acc = sum[0];
        }
    }
    uint32_t g = 0;
    if (Status st = io.rmsnorm(draft_w, acc, "hidden_norm.weight", dcfg.rms_norm_eps, g); !st) return st;

    AttrMap rope_attrs;
    rope_attrs.set("head_dim", dcfg.head_dim);
    rope_attrs.set("interleaved", dcfg.rope_interleaved);
    const std::vector<int64_t> kv_shape = {M, dcfg.num_kv_heads, dcfg.head_dim};
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        uint32_t k_raw = 0, v_raw = 0;
        if (Status st = io.linear(draft_w, draft_loom, g, p + "k_proj.weight", k_raw); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, g, p + "v_proj.weight", v_raw); !st) return st;
        uint32_t k3 = 0, v3 = 0;
        if (Status st = io.reshape(k_raw, kv_shape, k3); !st) return st;
        if (Status st = io.reshape(v_raw, kv_shape, v3); !st) return st;
        uint32_t k_norm = 0;
        if (Status st = io.rmsnorm(draft_w, k3, p + "k_norm.weight", dcfg.rms_norm_eps, k_norm); !st) return st;
        std::vector<uint32_t> rope_out;
        if (Status st = gb.add_node("core", "rope", {k_norm, k_norm, cos_tid, sin_tid, pos_tid}, 2, rope_attrs, {}, rope_out); !st) return st;
        const uint32_t k_rope = rope_out[1];
        std::vector<uint32_t> kv_out;
        if (Status st = gb.add_node("core", "kv_append",
                                    {k_rope, v3, kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)], append_pos_tid},
                                    0, AttrMap{}, {}, kv_out); !st) return st;
    }
    if (Status st = gb.mark_output(g, "ctx_out"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_dflare_context_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                                  const WeightStore& draft_w, const LoomContainer* draft_loom,
                                  KvCache& draft_kv, int64_t M, uint32_t rope_rows,
                                  const std::vector<void*>& tap_ptrs,
                                  void* safe_pos_ptr, void* append_pos_ptr,
                                  void* cos_ptr, void* sin_ptr,
                                  Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    if (tap_ptrs.size() != 4u) {
        return Status::error(StatusCode::Internal, "DFlare requires exactly 4 target tap tensors");
    }
    const int64_t H = target_cfg.hidden_size;
    uint32_t tap_tids[4]{};
    for (size_t t = 0; t < 4u; ++t) {
        if (Status st = io.bind_in("tap" + std::to_string(t), TensorDesc::make_dense(DType::BF16, {M, H}),
                                   tap_ptrs[t], tap_tids[t]); !st) return st;
    }
    uint32_t pos_tid = 0, append_pos_tid = 0, cos_tid = 0, sin_tid = 0, fw_tid = 0;
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {M}), safe_pos_ptr, pos_tid); !st) return st;
    if (Status st = io.bind_in("append_pos_ids", TensorDesc::make_dense(DType::INT32, {M}), append_pos_ptr, append_pos_tid); !st) return st;
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               sin_ptr, sin_tid); !st) return st;
    if (Status st = io.bind_weight(draft_w, "fuse_weight", fw_tid); !st) return st;

    const TensorDesc kv_desc = draft_kv.kv_desc();
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", dcfg.head_dim);
    rope_attrs.set("interleaved", false);
    const std::vector<int64_t> kv_shape = {M, dcfg.num_kv_heads, dcfg.head_dim};

    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        uint32_t nw_tid = 0, kc_tid = 0, vc_tid = 0;
        if (Status st = io.bind_weight(draft_w, p + "dflare_norm.weight", nw_tid); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc,
                                   draft_kv.layer_k(static_cast<uint32_t>(l)), kc_tid); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc,
                                   draft_kv.layer_v(static_cast<uint32_t>(l)), vc_tid); !st) return st;
        AttrMap fa;
        fa.set("row", l);
        fa.set("eps", dcfg.rms_norm_eps);
        std::vector<uint32_t> fo;
        if (Status st = gb.add_node("core", "dflare_fuse_norm",
                                    {tap_tids[0], tap_tids[1], tap_tids[2], tap_tids[3], fw_tid, nw_tid},
                                    1, fa, {}, fo); !st) return st;
        const uint32_t gl = fo[0];
        const std::string ap = p + "self_attn.";
        uint32_t k_raw = 0, v_raw = 0;
        if (Status st = io.linear(draft_w, draft_loom, gl, ap + "k_proj_ctx.weight", k_raw); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, gl, ap + "v_proj_ctx.weight", v_raw); !st) return st;
        uint32_t k3 = 0, v3 = 0;
        if (Status st = io.reshape(k_raw, kv_shape, k3); !st) return st;
        if (Status st = io.reshape(v_raw, kv_shape, v3); !st) return st;
        uint32_t k_norm = 0;
        if (Status st = io.rmsnorm(draft_w, k3, ap + "k_norm_ctx.weight", dcfg.rms_norm_eps, k_norm); !st) return st;
        std::vector<uint32_t> rope_out;
        if (Status st = gb.add_node("core", "rope", {k_norm, k_norm, cos_tid, sin_tid, pos_tid}, 2, rope_attrs, {}, rope_out); !st) return st;
        std::vector<uint32_t> kv_out;
        if (Status st = gb.add_node("core", "kv_append",
                                    {rope_out[1], v3, kc_tid, vc_tid, append_pos_tid},
                                    0, AttrMap{}, {}, kv_out); !st) return st;
    }
    uint32_t mnw_tid = 0;
    if (Status st = io.bind_weight(draft_w, "markov_head.dflare_norm.weight", mnw_tid); !st) return st;
    AttrMap mfa;
    mfa.set("row", static_cast<int64_t>(3));
    mfa.set("eps", dcfg.rms_norm_eps);
    std::vector<uint32_t> mfo;
    if (Status st = gb.add_node("core", "dflare_fuse_norm",
                                {tap_tids[0], tap_tids[1], tap_tids[2], tap_tids[3], fw_tid, mnw_tid},
                                1, mfa, {}, mfo); !st) return st;
    if (Status st = gb.mark_output(mfo[0], "ctx_out"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_dflare_markov_step_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg,
                                      const DSparkConfig& dcfg,
                                      const WeightStore& draft_w, const LoomContainer* draft_loom,
                                      const WeightStore& target_w, const LoomContainer* target_loom,
                                      void* state_in_ptr, void* prev_id_ptr,
                                      void* hidden_row_ptr, void* ctx_row_ptr,
                                      Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t R = dcfg.markov_rank;
    const int64_t H = dcfg.hidden_size;
    uint32_t st_tid = 0, pid_tid = 0, h_tid = 0, ctx_tid = 0;
    if (Status st = io.bind_in("state", TensorDesc::make_dense(DType::BF16, {1, R}), state_in_ptr, st_tid); !st) return st;
    if (Status st = io.bind_in("prev_id", TensorDesc::make_dense(DType::INT32, {1}), prev_id_ptr, pid_tid); !st) return st;
    if (Status st = io.bind_in("hidden_row", TensorDesc::make_dense(DType::BF16, {1, H}), hidden_row_ptr, h_tid); !st) return st;
    if (Status st = io.bind_in("ctx_row", TensorDesc::make_dense(DType::BF16, {1, H}), ctx_row_ptr, ctx_tid); !st) return st;

    uint32_t w1_tid = 0, w1s_tid = 0, rw_tid = 0, rb_tid = 0, ob_tid = 0;
    if (Status st = io.bind_weight(draft_w, "markov_head.markov_w1.weight", w1_tid); !st) return st;
    if (Status st = io.bind_weight(draft_w, "markov_head.markov_w1.weight.scales", w1s_tid); !st) return st;
    if (Status st = io.bind_weight(draft_w, "markov_head.rnn_proj.weight", rw_tid); !st) return st;
    if (Status st = io.bind_weight(draft_w, "markov_head.rnn_proj.bias", rb_tid); !st) return st;
    if (Status st = io.bind_weight(draft_w, "markov_head.hidden_out.bias", ob_tid); !st) return st;

    std::vector<uint32_t> emb_out;
    if (Status st = gb.add_node("core", "dflare_emb_i8", {w1_tid, w1s_tid, pid_tid}, 1, AttrMap{}, {}, emb_out); !st) return st;
    std::vector<uint32_t> gate_out;
    if (Status st = gb.add_node("core", "dflare_rnn_gates",
                                {st_tid, emb_out[0], h_tid, ctx_tid, rw_tid, rb_tid},
                                1, AttrMap{}, {}, gate_out); !st) return st;
    uint32_t proj = 0;
    if (Status st = io.linear(draft_w, draft_loom, gate_out[0], "markov_head.hidden_out.weight", proj); !st) return st;
    std::vector<uint32_t> proj_b;
    if (Status st = gb.add_node("core", "bias_add", {proj, ob_tid}, 1, AttrMap{}, {}, proj_b); !st) return st;
    std::vector<uint32_t> h_out;
    if (Status st = gb.add_node("core", "add", {h_tid, proj_b[0]}, 1, AttrMap{}, {}, h_out); !st) return st;

    const std::string lm_name = choose_lm_head_weight_name(target_cfg, target_w);
    uint32_t lg_tid = 0;
    if (Status st = io.linear(target_w, target_loom, h_out[0], lm_name, lg_tid); !st) return st;
    if (target_cfg.is_inkling2_loop() && target_cfg.final_logit_softcapping > 0.0) {
        AttrMap sca;
        sca.set("cap", target_cfg.final_logit_softcapping);
        std::vector<uint32_t> sc_o;
        if (Status st = gb.add_node("core", "softcap", {lg_tid}, 1, sca, {}, sc_o); !st) return st;
        lg_tid = sc_o[0];
    }
    std::vector<uint32_t> ao;
    if (Status st = gb.add_node("core", "argmax", {lg_tid}, 1, AttrMap{}, {}, ao); !st) return st;
    if (Status st = gb.mark_output(gate_out[0], "next_state"); !st) return st;
    if (Status st = gb.mark_output(ao[0], "argmax"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_draft_block_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                               const WeightStore& draft_w, const LoomContainer* draft_loom,
                               const WeightStore& target_w,
                               KvCache& draft_kv, uint32_t rope_rows,
                               void* block_tok_ptr, void* block_abs_pos_ptr, void* block_store_pos_ptr,
                               void* block_seq_ptr, void* cos_ptr, void* sin_ptr,
                               Graph& out_graph, std::vector<InputBind>& out_binds,
                               void* d_emb_in = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t B = dcfg.block_size;
    const bool own_embed = find_weight_any(draft_w, "embed_tokens.weight") != nullptr;
    if (!own_embed && dcfg.hidden_size != static_cast<int64_t>(target_cfg.hidden_size)) {
        return Status::error(StatusCode::Unsupported, "shared target embedding requires draft hidden_size == target hidden_size");
    }
    uint32_t cos_tid = 0, sin_tid = 0, tok_tid = 0, pos_tid = 0, store_tid = 0, seq_tid = 0;
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {static_cast<int64_t>(rope_rows), dcfg.head_dim / 2}),
                               sin_ptr, sin_tid); !st) return st;
    const bool use_ext_emb = (!own_embed && d_emb_in != nullptr);
    if (!use_ext_emb) {
        if (Status st = io.bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {B}), block_tok_ptr, tok_tid); !st) return st;
    }
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {B}), block_abs_pos_ptr, pos_tid); !st) return st;
    if (Status st = io.bind_in("store_pos_ids", TensorDesc::make_dense(DType::INT32, {B}), block_store_pos_ptr, store_tid); !st) return st;
    if (Status st = io.bind_in("block_seq_len", TensorDesc::make_dense(DType::INT32, {1}), block_seq_ptr, seq_tid); !st) return st;
    std::vector<uint32_t> kc_tids(static_cast<size_t>(dcfg.num_layers));
    std::vector<uint32_t> vc_tids(static_cast<size_t>(dcfg.num_layers));
    const TensorDesc kv_desc = draft_kv.kv_desc();
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc, draft_kv.layer_k(static_cast<uint32_t>(l)),
                                   kc_tids[static_cast<size_t>(l)]); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc, draft_kv.layer_v(static_cast<uint32_t>(l)),
                                   vc_tids[static_cast<size_t>(l)]); !st) return st;
    }
    uint32_t w_emb = 0;
    uint32_t x = 0;
    if (use_ext_emb) {
        if (Status st = io.bind_in("emb_in", TensorDesc::make_dense(DType::BF16, {B, dcfg.hidden_size}), d_emb_in, x); !st) return st;
    } else {
        if (own_embed) {
            if (Status st = io.bind_weight(draft_w, "embed_tokens.weight", w_emb); !st) return st;
        } else {
            if (Status st = io.bind_weight(target_w, "model.embed_tokens.weight", w_emb); !st) return st;
        }
        std::vector<uint32_t> emb_out;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_tid}, 1, AttrMap{}, {}, emb_out); !st) return st;
        x = emb_out[0];
    }

    AttrMap rope_attrs, sdpa_attrs;
    rope_attrs.set("head_dim", dcfg.head_dim);
    rope_attrs.set("interleaved", dcfg.rope_interleaved);
    sdpa_attrs.set("scale", 0.0);
    sdpa_attrs.set("causal", false);

    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        uint32_t xn = 0;
        if (Status st = io.rmsnorm(draft_w, x, p + "input_layernorm.weight", dcfg.rms_norm_eps, xn); !st) return st;
        uint32_t q_raw = 0, k_raw = 0, v_raw = 0;
        if (Status st = io.qkv(draft_w, draft_loom, xn,
                               p + "self_attn.q_proj.weight",
                               p + "self_attn.k_proj.weight",
                               p + "self_attn.v_proj.weight",
                               q_raw, k_raw, v_raw); !st) return st;
        uint32_t q3 = 0, k3 = 0, v3 = 0;
        if (Status st = io.reshape(q_raw, std::vector<int64_t>{B, dcfg.num_heads, dcfg.head_dim}, q3); !st) return st;
        if (Status st = io.reshape(k_raw, std::vector<int64_t>{B, dcfg.num_kv_heads, dcfg.head_dim}, k3); !st) return st;
        if (Status st = io.reshape(v_raw, std::vector<int64_t>{B, dcfg.num_kv_heads, dcfg.head_dim}, v3); !st) return st;
        uint32_t q_n = 0, k_n = 0;
        if (Status st = io.rmsnorm(draft_w, q3, p + "self_attn.q_norm.weight", dcfg.rms_norm_eps, q_n); !st) return st;
        if (Status st = io.rmsnorm(draft_w, k3, p + "self_attn.k_norm.weight", dcfg.rms_norm_eps, k_n); !st) return st;
        uint32_t q_rot = 0, k_rot = 0;
        {
            std::vector<uint32_t> rope_out;
            if (Status st = gb.add_node("core", "rope", {q_n, k_n, cos_tid, sin_tid, pos_tid}, 2, rope_attrs, {}, rope_out); !st) return st;
            q_rot = rope_out[0];
            k_rot = rope_out[1];
        }
        {
            std::vector<uint32_t> kv_out;
            if (Status st = gb.add_node("core", "kv_append",
                                        {k_rot, v3, kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)], store_tid},
                                        0, AttrMap{}, {}, kv_out); !st) return st;
        }
        std::vector<uint32_t> attn_out;
        const char* sdpa_op = (dcfg.head_dim == 64) ? "sdpa_kv" : "sdpa";
        if (Status st = gb.add_node("core", sdpa_op, {q_rot, kc_tids[static_cast<size_t>(l)],
                                                      vc_tids[static_cast<size_t>(l)], seq_tid},
                                    1, sdpa_attrs, {}, attn_out); !st) return st;
        uint32_t attn_flat = 0, o_proj = 0, x_o = 0;
        if (Status st = io.reshape(attn_out[0], std::vector<int64_t>{B, dcfg.num_heads * dcfg.head_dim}, attn_flat); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, attn_flat, p + "self_attn.o_proj.weight", o_proj); !st) return st;
        std::vector<uint32_t> add_out;
        if (Status st = gb.add_node("core", "add", {x, o_proj}, 1, AttrMap{}, {}, add_out); !st) return st;
        x_o = add_out[0];
        uint32_t xn2 = 0;
        if (Status st = io.rmsnorm(draft_w, x_o, p + "post_attention_layernorm.weight", dcfg.rms_norm_eps, xn2); !st) return st;
        uint32_t mlp_act = 0;
        if (Status st = io.gu_silu(draft_w, draft_loom, xn2,
                                   p + "mlp.gate_proj.weight",
                                   p + "mlp.up_proj.weight", mlp_act); !st) return st;
        uint32_t down = 0;
        if (Status st = io.linear(draft_w, draft_loom, mlp_act, p + "mlp.down_proj.weight", down); !st) return st;
        std::vector<uint32_t> add2;
        if (Status st = gb.add_node("core", "add", {x_o, down}, 1, AttrMap{}, {}, add2); !st) return st;
        x = add2[0];
    }
    uint32_t hn = 0;
    if (Status st = io.rmsnorm(draft_w, x, "norm.weight", dcfg.rms_norm_eps, hn); !st) return st;
    if (Status st = gb.mark_output(hn, "hidden"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_lmhead_pad_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg, const DSparkConfig& dcfg,
                              const WeightStore& norm_w, const WeightStore& head_w, const LoomContainer* head_loom,
                              bool apply_norm, void* hidden_ptr,
                              Graph& out_graph, std::vector<InputBind>& out_binds,
                              bool emit_argmax = false) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    uint32_t h_tid = 0;
    if (Status st = io.bind_in("hidden_pad", TensorDesc::make_dense(DType::BF16, {dcfg.lm_head_pad_m, dcfg.hidden_size}),
                               hidden_ptr, h_tid); !st) return st;
    uint32_t x_tid = h_tid;
    if (apply_norm) {
        const std::string norm_name = target_cfg.is_lfm_hybrid() ? "model.embedding_norm.weight" : "model.norm.weight";
        if (Status st = io.rmsnorm(norm_w, h_tid, norm_name, target_cfg.rms_norm_eps, x_tid); !st) return st;
    }
    const std::string lm_name = choose_lm_head_weight_name(target_cfg, head_w);
    uint32_t logits = 0;
    if (Status st = io.linear(head_w, head_loom, x_tid, lm_name, logits); !st) return st;
    if (target_cfg.is_inkling2_loop() && target_cfg.final_logit_softcapping > 0.0) {
        AttrMap sca;
        sca.set("cap", target_cfg.final_logit_softcapping);
        std::vector<uint32_t> sc_out;
        if (Status st = gb.add_node("core", "softcap", {logits}, 1, sca, {}, sc_out); !st) return st;
        logits = sc_out[0];
    }
    if (Status st = gb.mark_output(logits, "logits"); !st) return st;
    if (emit_argmax) {
        std::vector<uint32_t> amax_out;
        if (Status st = gb.add_node("core", "argmax", {logits}, 1, AttrMap{}, {}, amax_out); !st) return st;
        if (Status st = gb.mark_output(amax_out[0], "argmax"); !st) return st;
    }
    return gb.finalize(out_graph);
}

Status build_draft_markov_step_graph(const OpsetRegistry& opset, const DSparkConfig& dcfg,
                                     const WeightStore& draft_w, const LoomContainer* draft_loom,
                                     void* base_row_ptr, void* prev_id_ptr, void* hidden_row_ptr,
                                     bool emit_confidence,
                                     Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    if (dcfg.markov_rank <= 0) return Status::error(StatusCode::InvalidArg, "markov_rank must be > 0");
    uint32_t prev_tid = 0, base_tid = 0, hidden_tid = 0;
    if (Status st = io.bind_in("prev_token_id", TensorDesc::make_dense(DType::INT32, {1}), prev_id_ptr, prev_tid); !st) return st;
    if (Status st = io.bind_in("base_logits", TensorDesc::make_dense(DType::BF16, {1, dcfg.draft_vocab_size}),
                               base_row_ptr, base_tid); !st) return st;
    if (emit_confidence && dcfg.enable_confidence_head) {
        if (Status st = io.bind_in("hidden_row", TensorDesc::make_dense(DType::BF16, {1, dcfg.hidden_size}),
                                   hidden_row_ptr, hidden_tid); !st) return st;
    }
    uint32_t w1_tid = 0;
    if (Status st = io.bind_weight(draft_w, "markov_head.markov_w1.weight", w1_tid); !st) return st;
    std::vector<uint32_t> emb_out;
    if (Status st = gb.add_node("core", "embedding", {w1_tid, prev_tid}, 1, AttrMap{}, {}, emb_out); !st) return st;
    uint32_t bias_tid = 0;
    if (Status st = io.linear(draft_w, draft_loom, emb_out[0], "markov_head.markov_w2.weight", bias_tid); !st) return st;
    std::vector<uint32_t> sum_out;
    if (Status st = gb.add_node("core", "add", {base_tid, bias_tid}, 1, AttrMap{}, {}, sum_out); !st) return st;
    if (Status st = gb.mark_output(sum_out[0], "logits"); !st) return st;

    if (emit_confidence && dcfg.enable_confidence_head) {
        uint32_t conf = 0;
        if (dcfg.confidence_head_with_markov && dcfg.markov_rank > 0 &&
            find_weight_any(draft_w, "confidence_head.proj_h.weight") != nullptr) {
            uint32_t ch = 0, cm = 0;
            if (Status st = io.linear(draft_w, draft_loom, hidden_tid, "confidence_head.proj_h.weight", ch); !st) return st;
            if (Status st = io.linear(draft_w, draft_loom, emb_out[0], "confidence_head.proj_m.weight", cm); !st) return st;
            std::vector<uint32_t> sum_c;
            if (Status st = gb.add_node("core", "add", {ch, cm}, 1, AttrMap{}, {}, sum_c); !st) return st;
            conf = sum_c[0];
        } else {
            if (Status st = io.linear(draft_w, draft_loom, hidden_tid, "confidence_head.proj.weight", conf); !st) return st;
        }
        // Confidence bias is a scalar [1]; bind its storage as a [1,1] tensor and add elementwise.
        if (const WeightTensor* bias_w = find_weight_any(draft_w, "confidence_head.proj.bias")) {
            uint32_t b_tid = 0;
            if (Status st = io.bind_in("confidence_bias", TensorDesc::make_dense(bias_w->desc.dtype, {1, 1}),
                                       bias_w->device_ptr, b_tid); !st) return st;
            std::vector<uint32_t> with_bias;
            if (Status st = gb.add_node("core", "add", {conf, b_tid}, 1, AttrMap{}, {}, with_bias); !st) return st;
            conf = with_bias[0];
        }
        if (Status st = gb.mark_output(conf, "confidence_raw"); !st) return st;
    }
    return gb.finalize(out_graph);
}

Status build_lfm3_lm_head_m_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                  const WeightStore& weights, const LoomContainer* loom_c, int64_t M,
                                  void* hidden_ptr, void* logits_ptr, void* argmax_ptr, void* margin_ptr,
                                  Graph& out_graph, std::vector<InputBind>& out_binds) {
    if (M <= 0) return Status::error(StatusCode::InvalidArg, "LFM3 LM head M must be > 0");
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    uint32_t h_tid = 0;
    if (Status st = io.bind_in("hidden", TensorDesc::make_dense(DType::BF16, {M, H}), hidden_ptr, h_tid); !st) return st;
    uint32_t w_norm = 0;
    if (Status st = io.bind_weight(weights, "model.embedding_norm.weight", w_norm); !st) return st;
    AttrMap na;
    na.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> norm_o;
    if (Status st = gb.add_node("core", "rmsnorm", {h_tid, w_norm}, 1, na, {}, norm_o); !st) return st;
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    const WeightTensor* lm_wt = weights.find(lm_name);
    if (!lm_wt) return Status::error(StatusCode::NotFound, "missing LFM3 lm_head weight: " + lm_name);
    uint32_t w_lm = 0;
    if (Status st = io.bind_weight(weights, lm_name, w_lm); !st) return st;
    std::vector<uint32_t> logits_o;
    if (lm_wt->desc.dtype == DType::INT8) {
        if (!loom_c) return Status::error(StatusCode::VerifyFailed, "LFM3 INT8 lm_head requires .loom QMET");
        const LoomQuantEntry* qe = loom_c->find_quant_for_tensor(lm_name);
        if (!qe || qe->scale_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing QMET for LFM3 INT8 lm_head: " + lm_name);
        }
        uint32_t ws_tid = 0;
        if (Status st = io.bind_weight(weights, qe->scale_tensor, ws_tid); !st) return st;
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : static_cast<int64_t>(0));
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i8_w8a8", {norm_o[0], w_lm, ws_tid}, 1, qa, {}, logits_o); !st) return st;
    } else {
        AttrMap la;
        la.set("trans_b", true);
        if (Status st = gb.add_node("core", "linear", {norm_o[0], w_lm}, 1, la, {}, logits_o); !st) return st;
    }
    if (Status st = gb.mark_output(logits_o[0], "logits"); !st) return st;
    if (margin_ptr) {
        std::vector<uint32_t> amax;
        if (Status st = gb.add_node("core", "dflash2_top2", {logits_o[0]}, 2, AttrMap{}, {}, amax); !st) return st;
        if (Status st = gb.mark_output(amax[0], "argmax"); !st) return st;
        if (Status st = gb.mark_output(amax[1], "margin"); !st) return st;
    } else if (argmax_ptr) {
        std::vector<uint32_t> amax;
        if (Status st = gb.add_node("core", "argmax", {logits_o[0]}, 1, AttrMap{}, {}, amax); !st) return st;
        if (Status st = gb.mark_output(amax[0], "argmax"); !st) return st;
    }
    (void)logits_ptr;
    return gb.finalize(out_graph);
}

Status build_dflash2_ctx_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg,
                               const DSparkConfig& dcfg, const WeightStore& draft_w,
                               const LoomContainer* draft_loom, KvCache& draft_kv, int64_t M,
                               const std::vector<void*>& tap_ptrs, void* pos_ptr,
                               void* cos_ptr, void* sin_ptr,
                               Graph& out_graph, std::vector<InputBind>& out_binds,
                               void* path_ptr = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t H = static_cast<int64_t>(target_cfg.hidden_size);
    const int64_t n_taps = static_cast<int64_t>(tap_ptrs.size());
    if (n_taps != dcfg.fc_split || n_taps <= 0) return Status::error(StatusCode::Internal, "DFlash2 tap count mismatch");
    uint32_t path_tid = 0;
    if (path_ptr) {
        if (Status st = io.bind_in("ctx_rows", TensorDesc::make_dense(DType::INT32, {M}), path_ptr, path_tid); !st) return st;
    }
    std::vector<uint32_t> tap_tids(static_cast<size_t>(n_taps));
    for (int64_t t = 0; t < n_taps; ++t) {
        uint32_t raw_tid = 0;
        if (Status st = io.bind_in("tap" + std::to_string(t), TensorDesc::make_dense(DType::BF16, {M, H}),
                                   tap_ptrs[static_cast<size_t>(t)], raw_tid); !st) return st;
        if (path_ptr) {
            std::vector<uint32_t> gathered;
            if (Status st = gb.add_node("core", "dflash2_gather_rows", {raw_tid, path_tid}, 1, AttrMap{}, {}, gathered); !st) return st;
            tap_tids[static_cast<size_t>(t)] = gathered[0];
        } else {
            tap_tids[static_cast<size_t>(t)] = raw_tid;
        }
    }
    uint32_t pos_tid = 0, cos_tid = 0, sin_tid = 0;
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {M}), pos_ptr, pos_tid); !st) return st;
    const int64_t rope_cap = static_cast<int64_t>(draft_kv.config().max_seq_len);
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {rope_cap, dcfg.head_dim / 2}), cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {rope_cap, dcfg.head_dim / 2}), sin_ptr, sin_tid); !st) return st;
    std::vector<uint32_t> kc_tids(static_cast<size_t>(dcfg.num_layers)), vc_tids(static_cast<size_t>(dcfg.num_layers));
    const TensorDesc kv_desc = draft_kv.kv_desc();
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc,
                                   draft_kv.layer_k(static_cast<uint32_t>(l)), kc_tids[static_cast<size_t>(l)]); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc,
                                   draft_kv.layer_v(static_cast<uint32_t>(l)), vc_tids[static_cast<size_t>(l)]); !st) return st;
    }
    uint32_t acc = 0;
    for (int64_t t = 0; t < n_taps; ++t) {
        uint32_t part = 0;
        const std::string fc_name = dcfg.fc_tensor + "." + std::to_string(t);
        if (Status st = io.linear(draft_w, draft_loom, tap_tids[static_cast<size_t>(t)], fc_name, part); !st) return st;
        if (t == 0) {
            acc = part;
        } else {
            std::vector<uint32_t> sum;
            if (Status st = gb.add_node("core", "add", {acc, part}, 1, AttrMap{}, {}, sum); !st) return st;
            acc = sum[0];
        }
    }
    uint32_t g = 0;
    if (Status st = io.rmsnorm(draft_w, acc, "hidden_norm.weight", dcfg.rms_norm_eps, g); !st) return st;
    AttrMap rope_attrs;
    rope_attrs.set("head_dim", static_cast<int64_t>(dcfg.head_dim));
    rope_attrs.set("interleaved", dcfg.rope_interleaved);
    const std::vector<int64_t> kv_shape = {M, dcfg.num_kv_heads, dcfg.head_dim};
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        uint32_t k_raw = 0, v_raw = 0;
        if (Status st = io.linear(draft_w, draft_loom, g, p + "k_proj.weight", k_raw); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, g, p + "v_proj.weight", v_raw); !st) return st;
        uint32_t k3 = 0, v3 = 0;
        if (Status st = io.reshape(k_raw, kv_shape, k3); !st) return st;
        if (Status st = io.reshape(v_raw, kv_shape, v3); !st) return st;
        const std::string k_norm_name =
            find_weight_any(draft_w, p + "k_norm.weight") != nullptr ? (p + "k_norm.weight")
                                                                     : (p + "k_layernorm.weight");
        uint32_t k_n = 0;
        if (Status st = io.rmsnorm(draft_w, k3, k_norm_name, dcfg.rms_norm_eps, k_n); !st) return st;
        std::vector<uint32_t> ro;
        if (Status st = gb.add_node("core", "rope_kv_append",
                                    {k_n, k_n, v3, cos_tid, sin_tid, pos_tid,
                                     kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)]},
                                    1, rope_attrs, {}, ro); !st) return st;
    }
    if (Status st = gb.mark_output(g, "ctx_hidden"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_dflash2_block_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg,
                                 const DSparkConfig& dcfg, const WeightStore& draft_w,
                                 const LoomContainer* draft_loom, const WeightStore& target_w,
                                 KvCache& draft_kv, void* tok_ptr, void* pos_ptr, void* seq_ptr,
                                 void* cos_ptr, void* sin_ptr,
                                 Graph& out_graph, std::vector<InputBind>& out_binds,
                                 void* ext_emb_ptr = nullptr) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t B = dcfg.block_size;
    const int64_t H = dcfg.hidden_size;
    const int64_t HQ = dcfg.num_heads;
    const int64_t HKV = dcfg.num_kv_heads;
    const int64_t D = dcfg.head_dim;
    const int64_t Inter = dcfg.intermediate_size;
    if (B <= 0 || H <= 0 || HQ <= 0 || HKV <= 0 || D != 128 || Inter <= 0 || dcfg.conv_kernel_size != 2 ||
        dcfg.conv_group_size <= 0 || (H % dcfg.conv_group_size) != 0) {
        return Status::error(StatusCode::Unsupported, "DFlash2 block graph dimensions unsupported");
    }
    uint32_t tok_tid = 0, pos_tid = 0, seq_tid = 0, cos_tid = 0, sin_tid = 0;
    if (Status st = io.bind_in("token_ids", TensorDesc::make_dense(DType::INT32, {B}), tok_ptr, tok_tid); !st) return st;
    if (Status st = io.bind_in("pos_ids", TensorDesc::make_dense(DType::INT32, {B}), pos_ptr, pos_tid); !st) return st;
    if (Status st = io.bind_in("seq_len", TensorDesc::make_dense(DType::INT32, {1}), seq_ptr, seq_tid); !st) return st;
    const int64_t rope_cap = static_cast<int64_t>(draft_kv.config().max_seq_len);
    if (Status st = io.bind_in("cos", TensorDesc::make_dense(DType::BF16, {rope_cap, D / 2}), cos_ptr, cos_tid); !st) return st;
    if (Status st = io.bind_in("sin", TensorDesc::make_dense(DType::BF16, {rope_cap, D / 2}), sin_ptr, sin_tid); !st) return st;
    std::vector<uint32_t> kc_tids(static_cast<size_t>(dcfg.num_layers)), vc_tids(static_cast<size_t>(dcfg.num_layers));
    const TensorDesc kv_desc = draft_kv.kv_desc();
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        if (Status st = io.bind_in("l" + std::to_string(l) + ".k_cache", kv_desc,
                                   draft_kv.layer_k(static_cast<uint32_t>(l)), kc_tids[static_cast<size_t>(l)]); !st) return st;
        if (Status st = io.bind_in("l" + std::to_string(l) + ".v_cache", kv_desc,
                                   draft_kv.layer_v(static_cast<uint32_t>(l)), vc_tids[static_cast<size_t>(l)]); !st) return st;
    }
    uint32_t x = 0;
    if (ext_emb_ptr) {
        if (Status st = io.bind_in("emb_in", TensorDesc::make_dense(DType::BF16, {B, H}), ext_emb_ptr, x); !st) return st;
    } else {
        uint32_t w_emb = 0;
        const std::string emb_name =
            find_weight_any(target_w, "model.language_model.embed_tokens.weight") != nullptr
                ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight";
        if (Status st = io.bind_weight(target_w, emb_name, w_emb); !st) return st;
        std::vector<uint32_t> emb_o;
        if (Status st = gb.add_node("core", "embedding", {w_emb, tok_tid}, 1, AttrMap{}, {}, emb_o); !st) return st;
        x = emb_o[0];
    }
    AttrMap rope_attrs, sdpa_attrs;
    rope_attrs.set("head_dim", D);
    rope_attrs.set("interleaved", dcfg.rope_interleaved);
    sdpa_attrs.set("scale", 0.0);
    sdpa_attrs.set("causal", false);
    sdpa_attrs.set("sliding_window", static_cast<int64_t>(0));
    const int64_t NG = H / dcfg.conv_group_size;
    auto dconv = [&](uint32_t x_tid, uint32_t dyn_tid, uint32_t base_tid, int64_t side, uint32_t& out_tid) -> Status {
        AttrMap da;
        da.set("group_size", static_cast<int64_t>(dcfg.conv_group_size));
        da.set("side", side);
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "dflash2_dconv", {x_tid, dyn_tid, base_tid}, 1, da, {}, o); !st) return st;
        out_tid = o[0];
        return Status::ok();
    };
    for (int64_t l = 0; l < dcfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto has_w = [&](const std::string& n) { return find_weight_any(draft_w, n) != nullptr; };
        const std::string q_norm_name = has_w(p + "self_attn.q_norm.weight")
                                            ? p + "self_attn.q_norm.weight" : p + "self_attn.q_layernorm.weight";
        const std::string k_norm_name = has_w(p + "self_attn.k_norm.weight")
                                            ? p + "self_attn.k_norm.weight" : p + "self_attn.k_layernorm.weight";
        const std::string o_proj_name = has_w(p + "self_attn.o_proj.weight")
                                            ? p + "self_attn.o_proj.weight" : p + "self_attn.out_proj.weight";
        const std::string g_proj_name = has_w(p + "mlp.w1.weight")
                                            ? p + "mlp.w1.weight" : p + "mlp.gate_proj.weight";
        const std::string u_proj_name = has_w(p + "mlp.w3.weight")
                                            ? p + "mlp.w3.weight" : p + "mlp.up_proj.weight";
        const std::string d_proj_name = has_w(p + "mlp.w2.weight")
                                            ? p + "mlp.w2.weight" : p + "mlp.down_proj.weight";
        uint32_t h = x;
        uint32_t xn = 0;
        if (Status st = io.rmsnorm(draft_w, h, p + "input_layernorm.weight", dcfg.rms_norm_eps, xn); !st) return st;
        uint32_t dyn_a = 0, base_a = 0;
        if (Status st = io.linear(draft_w, draft_loom, xn, p + "attention_conv.kernel_projection.weight", dyn_a); !st) return st;
        if (Status st = io.bind_weight(draft_w, p + "attention_conv.base_kernel", base_a); !st) return st;
        uint32_t dxc = 0;
        if (Status st = dconv(xn, dyn_a, base_a, 0, dxc); !st) return st;
        uint32_t q_raw = 0, k_raw = 0, v_raw = 0;
        if (Status st = io.qkv(draft_w, draft_loom, dxc,
                               p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                               p + "self_attn.v_proj.weight", q_raw, k_raw, v_raw); !st) return st;
        uint32_t q3 = 0, k3 = 0, v3 = 0;
        if (Status st = io.reshape(q_raw, {B, HQ, D}, q3); !st) return st;
        if (Status st = io.reshape(k_raw, {B, HKV, D}, k3); !st) return st;
        if (Status st = io.reshape(v_raw, {B, HKV, D}, v3); !st) return st;
        uint32_t q_n = 0, k_n = 0;
        if (Status st = io.rmsnorm(draft_w, q3, q_norm_name, dcfg.rms_norm_eps, q_n); !st) return st;
        if (Status st = io.rmsnorm(draft_w, k3, k_norm_name, dcfg.rms_norm_eps, k_n); !st) return st;
        std::vector<uint32_t> q_rot;
        if (Status st = gb.add_node("core", "rope_kv_append",
                                    {q_n, k_n, v3, cos_tid, sin_tid, pos_tid,
                                     kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)]},
                                    1, rope_attrs, {}, q_rot); !st) return st;
        std::vector<uint32_t> att;
        if (Status st = gb.add_node("core", "sdpa_kv",
                                    {q_rot[0], kc_tids[static_cast<size_t>(l)], vc_tids[static_cast<size_t>(l)], seq_tid},
                                    1, sdpa_attrs, {}, att); !st) return st;
        uint32_t flat = 0, o = 0;
        if (Status st = io.reshape(att[0], {B, HQ * D}, flat); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, flat, o_proj_name, o); !st) return st;
        uint32_t o_conv = 0;
        if (Status st = dconv(o, dyn_a, base_a, 1, o_conv); !st) return st;
        std::vector<uint32_t> h1;
        if (Status st = gb.add_node("core", "add", {h, o_conv}, 1, AttrMap{}, {}, h1); !st) return st;
        h = h1[0];
        uint32_t xn2 = 0;
        if (Status st = io.rmsnorm(draft_w, h, p + "post_attention_layernorm.weight", dcfg.rms_norm_eps, xn2); !st) return st;
        uint32_t dyn_m = 0, base_m = 0, mlp_in = 0;
        if (Status st = io.linear(draft_w, draft_loom, xn2, p + "mlp_conv.kernel_projection.weight", dyn_m); !st) return st;
        if (Status st = io.bind_weight(draft_w, p + "mlp_conv.base_kernel", base_m); !st) return st;
        if (Status st = dconv(xn2, dyn_m, base_m, 0, mlp_in); !st) return st;
        uint32_t act = 0, down = 0;
        if (Status st = io.gu_silu(draft_w, draft_loom, mlp_in,
                                   g_proj_name, u_proj_name, act); !st) return st;
        if (Status st = io.linear(draft_w, draft_loom, act, d_proj_name, down); !st) return st;
        uint32_t down_conv = 0;
        if (Status st = dconv(down, dyn_m, base_m, 1, down_conv); !st) return st;
        std::vector<uint32_t> h2;
        if (Status st = gb.add_node("core", "add", {h, down_conv}, 1, AttrMap{}, {}, h2); !st) return st;
        x = h2[0];
    }
    (void)NG;
    uint32_t hn = 0;
    if (Status st = io.rmsnorm(draft_w, x, "norm.weight", dcfg.rms_norm_eps, hn); !st) return st;
    if (Status st = gb.mark_output(hn, "hidden"); !st) return st;
    return gb.finalize(out_graph);
}

Status build_dflash2_head_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg,
                                const DSparkConfig& dcfg, const WeightStore& draft_w,
                                const LoomContainer* draft_loom, const WeightStore& target_w,
                                const LoomContainer* target_loom,
                                void* hidden_ptr, void* anchor_ptr,
                                Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t B = dcfg.block_size;
    const int64_t H = dcfg.hidden_size;
    uint32_t h_tid = 0, anchor_tid = 0;
    if (Status st = io.bind_in("hidden", TensorDesc::make_dense(DType::BF16, {B, H}), hidden_ptr, h_tid); !st) return st;
    if (Status st = io.bind_in("anchor_token", TensorDesc::make_dense(DType::INT32, {1}), anchor_ptr, anchor_tid); !st) return st;
    // Shared target LM head.
    const std::string lm_name = choose_lm_head_weight_name(target_cfg, target_w);
    const WeightTensor* lm_wt = target_w.find(lm_name);
    if (!lm_wt) return Status::error(StatusCode::NotFound, "missing DFlash2 target lm_head weight: " + lm_name);
    uint32_t w_lm = 0;
    if (Status st = io.bind_weight(target_w, lm_name, w_lm); !st) return st;
    std::vector<uint32_t> logits_o;
    if (lm_wt->desc.dtype == DType::INT8) {
        if (!target_loom) return Status::error(StatusCode::VerifyFailed, "DFlash2 INT8 lm_head requires target .loom");
        const LoomQuantEntry* qe = target_loom->find_quant_for_tensor(lm_name);
        if (!qe || qe->scale_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "missing QMET for DFlash2 target lm_head");
        }
        uint32_t ws_tid = 0;
        if (Status st = io.bind_weight(target_w, qe->scale_tensor, ws_tid); !st) return st;
        AttrMap qa;
        qa.set("trans_b", true);
        qa.set("rot_block", (qe->rot_kind == "rwht") ? static_cast<int64_t>(qe->rot_block) : static_cast<int64_t>(0));
        qa.set("rot_seed", static_cast<int64_t>(qe->rot_seed));
        if (Status st = gb.add_node("core", "linear_i8_w8a8", {h_tid, w_lm, ws_tid}, 1, qa, {}, logits_o); !st) return st;
    } else {
        AttrMap la;
        la.set("trans_b", true);
        if (Status st = gb.add_node("core", "linear", {h_tid, w_lm}, 1, la, {}, logits_o); !st) return st;
    }
    uint32_t hp = 0;
    if (Status st = io.linear(draft_w, draft_loom, h_tid,
                              "candidate_selector.hidden_projection.weight", hp); !st) return st;
    uint32_t p_cb = 0, s_cb = 0;
    if (Status st = io.bind_weight(draft_w, "candidate_selector.predecessor_codebook", p_cb); !st) return st;
    if (Status st = io.bind_weight(draft_w, "candidate_selector.successor_codebook", s_cb); !st) return st;
    AttrMap tka;
    tka.set("start_row", static_cast<int64_t>(1));
    tka.set("top_k", static_cast<int64_t>(16));
    std::vector<uint32_t> cand_o;
    if (Status st = gb.add_node("core", "dflash2_topk", {logits_o[0]}, 3, tka, {}, cand_o); !st) return st;
    AttrMap la2;
    la2.set("start_row", static_cast<int64_t>(1));
    std::vector<uint32_t> scores_o;
    if (Status st = gb.add_node("core", "dflash2_lattice",
                                {p_cb, s_cb, hp, cand_o[0], cand_o[1], cand_o[2], anchor_tid}, 1, la2, {}, scores_o); !st) return st;
    AttrMap ta;
    ta.set("nodes", static_cast<int64_t>(B - 1));
    ta.set("max_depth", static_cast<int64_t>(B - 1));
    std::vector<uint32_t> tree_o;
    if (Status st = gb.add_node("core", "dflash2_tree",
                                {scores_o[0], cand_o[0], anchor_tid}, 4, ta, {}, tree_o); !st) return st;
    if (Status st = gb.mark_output(tree_o[0], "tree_tokens"); !st) return st;
    if (Status st = gb.mark_output(tree_o[1], "tree_parent"); !st) return st;
    if (Status st = gb.mark_output(tree_o[2], "tree_depth"); !st) return st;
    if (Status st = gb.mark_output(tree_o[3], "tree_anc"); !st) return st;
    return gb.finalize(out_graph);
}

// Simple linear-chain DFlash2 head: per-row argmax of the shared target LM head.
// Row 0 is overwritten with the anchor token on the host; rows 1..B-1 become the
// verified draft chain.
Status build_dflash2_chain_head_graph(const OpsetRegistry& opset, const ModelConfig& target_cfg,
                                      const DSparkConfig& dcfg, const WeightStore& target_w,
                                      const LoomContainer* target_loom,
                                      void* hidden_ptr,
                                      Graph& out_graph, std::vector<InputBind>& out_binds) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t B = dcfg.block_size;
    const int64_t H = dcfg.hidden_size;
    uint32_t h_tid = 0;
    if (Status st = io.bind_in("hidden", TensorDesc::make_dense(DType::BF16, {B, H}), hidden_ptr, h_tid); !st) return st;
    const std::string lm_name = choose_lm_head_weight_name(target_cfg, target_w);
    uint32_t logits = 0;
    if (Status st = io.linear(target_w, target_loom, h_tid, lm_name, logits); !st) return st;
    std::vector<uint32_t> am;
    if (Status st = gb.add_node("core", "argmax", {logits}, 1, AttrMap{}, {}, am); !st) return st;
    if (Status st = gb.mark_output(am[0], "tree_tokens"); !st) return st;
    return gb.finalize(out_graph);
}

// Multi-row Muse Glimmer final norm + softcapped INT4/LLOYD3NZ lm_head + per-row argmax.
Status build_muse_lm_head_m_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                  const WeightStore& weights, const LoomContainer* loom_c, int64_t M,
                                  void* hidden_ptr, void* logits_ptr, void* argmax_ptr,
                                  Graph& out_graph, std::vector<InputBind>& out_binds) {
    if (M <= 0) return Status::error(StatusCode::InvalidArg, "Muse LM head M must be > 0");
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    uint32_t h_tid = 0;
    if (Status st = io.bind_in("hidden", TensorDesc::make_dense(DType::BF16, {M, H}), hidden_ptr, h_tid); !st) return st;
    uint32_t w_fn = 0;
    if (Status st = io.bind_weight(weights, "model.language_model.norm.weight", w_fn); !st) return st;
    AttrMap na;
    na.set("eps", cfg.rms_norm_eps);
    std::vector<uint32_t> norm_o;
    if (Status st = gb.add_node("core", "rmsnorm", {h_tid, w_fn}, 1, na, {}, norm_o); !st) return st;
    const std::string lm_name = choose_lm_head_weight_name(cfg, weights);
    uint32_t logits = 0;
    if (Status st = io.linear(weights, loom_c, norm_o[0], lm_name, logits); !st) return st;
    if (cfg.final_logit_softcapping > 0.0) {
        AttrMap sc;
        sc.set("cap", cfg.final_logit_softcapping);
        sc.set("scale", cfg.output_multiplier > 0.0 ? cfg.output_multiplier : 1.0);
        std::vector<uint32_t> sc_o;
        if (Status st = gb.add_node("core", "softcap", {logits}, 1, sc, {}, sc_o); !st) return st;
        logits = sc_o[0];
    }
    if (Status st = gb.mark_output(logits, "logits"); !st) return st;
    if (argmax_ptr) {
        std::vector<uint32_t> am;
        if (Status st = gb.add_node("core", "argmax", {logits}, 1, AttrMap{}, {}, am); !st) return st;
        if (Status st = gb.mark_output(am[0], "argmax"); !st) return st;
    }
    (void)logits_ptr;
    return gb.finalize(out_graph);
}

Status build_dflash2_commit_graph(const OpsetRegistry& opset, const ModelConfig& cfg,
                                  const std::vector<void*>& conv_backup,
                                  const std::vector<void*>& conv_gated,
                                  void* count_ptr, void* path_ptr,
                                  Graph& out_graph, std::vector<InputBind>& out_binds,
                                  std::vector<uint32_t>* out_state_tids = nullptr,
                                  int64_t conv_k = 7, int64_t max_rows = 16) {
    GraphBuilder gb(opset, "core", 2);
    out_binds.clear();
    DraftGraphIo io{gb, out_binds};
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t k_state = conv_k - 1;
    uint32_t count_tid = 0, path_tid = 0;
    if (Status st = io.bind_in("count", TensorDesc::make_dense(DType::INT32, {1}), count_ptr, count_tid); !st) return st;
    if (Status st = io.bind_in("path", TensorDesc::make_dense(DType::INT32, {max_rows}), path_ptr, path_tid); !st) return st;
    if (out_state_tids) out_state_tids->clear();
    uint32_t idx = 0;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.lfm3_layer_kind(l) != 0u) continue;
        if (l >= conv_backup.size() || !conv_backup[l] || l >= conv_gated.size() || !conv_gated[l]) {
            return Status::error(StatusCode::Internal, "DFlash2 missing conv commit buffer");
        }
        uint32_t b_tid = 0, g_tid = 0;
        if (Status st = io.bind_in("bak" + std::to_string(l), TensorDesc::make_dense(DType::BF16, {k_state, H}),
                                   conv_backup[l], b_tid); !st) return st;
        if (Status st = io.bind_in("gated" + std::to_string(l), TensorDesc::make_dense(DType::BF16, {max_rows, H}),
                                   conv_gated[l], g_tid); !st) return st;
        std::vector<uint32_t> o;
        if (Status st = gb.add_node("core", "lfm3_shortconv_commit", {b_tid, g_tid, count_tid, path_tid}, 1, AttrMap{}, {}, o); !st) return st;
        if (Status st = gb.mark_output(o[0], "state_l" + std::to_string(l)); !st) return st;
        if (out_state_tids) out_state_tids->push_back(o[0]);
        ++idx;
    }
    (void)idx;
    return gb.finalize(out_graph);
}

enum class HybridArch : uint8_t {
    Generic = 0,
    Zaya = 1,
    Inkling = 2,
    Lfm3 = 3,
    Lfm2Moe = 4,
    Dory2 = 5,
};

struct StateBlobDesc {
    void* dev_ptr = nullptr;
    size_t bytes = 0;
    uint32_t tag = 0;
};

struct HybridPrefixCheckpoint {
    size_t token_len = 0;
    bool pinned_earliest = false;
    HybridArch arch = HybridArch::Generic;
    uint32_t kv_layers = 0;
    DType kv_dtype = DType::BF16;
    uint32_t num_loops = 0;
    bool last_loop_kv = false;
    bool has_d2_draft = false;
    uint32_t d2_draft_loops = 0;
    bool has_dflare_ctx = false;
    std::vector<std::vector<uint8_t>> target_blobs;
    std::vector<std::vector<uint8_t>> draft_blobs;
    std::vector<uint8_t> dflare_ctx_blob;

    size_t total_bytes() const {
        size_t n = dflare_ctx_blob.size();
        for (const auto& b : target_blobs) n += b.size();
        for (const auto& b : draft_blobs) n += b.size();
        return n;
    }
};

// Muse Glimmer hybrid SWA prefix checkpoint: pure attention (no recurrent/conv
// state), so only the SWA ring layers are overwritten by decode. Global layers
// keep rows [0..token_len) in place and need no snapshot for live reuse.
struct MusePrefixCheckpoint {
    size_t token_len = 0;
    bool pinned_earliest = false;
    uint32_t kv_layers = 0;
    DType kv_dtype = DType::BF16;
    uint32_t ring_cap = 0;
    std::vector<std::vector<uint8_t>> ring_blobs; // mirrors collect_muse_ring_spans()

    size_t total_bytes() const {
        size_t n = 0;
        for (const auto& b : ring_blobs) n += b.size();
        return n;
    }
};

struct ParkedKvPlane {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<uint8_t> ks;
    std::vector<uint8_t> vs;
    size_t row_bytes = 0;
    size_t scale_row_bytes = 0;
    size_t total_bytes() const { return k.size() + v.size() + ks.size() + vs.size(); }
};

struct ParkedPrefixSlot {
    std::vector<int32_t> tokens;
    uint64_t last_used_seq = 0;
    HybridArch arch = HybridArch::Generic;
    uint32_t kv_layers = 0;
    DType kv_dtype = DType::BF16;
    uint32_t num_loops = 0;
    bool last_loop_kv = false;
    bool has_d2_draft = false;
    uint32_t d2_draft_loops = 0;
    bool has_dflash2 = false;
    bool has_companion = false;
    bool has_dflare_ctx = false;
    int64_t draft_ctx_len = 0;
    int64_t draft_kv_start_pos = 0;
    bool draft_kv_valid = false;
    std::vector<ParkedKvPlane> target_kv;   // Flat [0..tokens.size()); for Inkling, global slots only.
    std::vector<ParkedKvPlane> draft_kv;    // d2_draft / dflash2: [0..tokens.size()); companion: [0..draft_ctx_len).
    std::vector<HybridPrefixCheckpoint> ckpts; // Saved checkpoints <= tokens.size() (sorted asc).

    size_t total_bytes() const {
        size_t n = tokens.size() * sizeof(int32_t);
        for (const auto& p : target_kv) n += p.total_bytes();
        for (const auto& p : draft_kv) n += p.total_bytes();
        for (const auto& c : ckpts) n += c.total_bytes();
        return n;
    }
};

struct DiskPrefixMeta {
    HybridArch arch = HybridArch::Generic;
    uint32_t kv_layers = 0;
    DType kv_dtype = DType::BF16;
    uint32_t num_loops = 0;
    bool last_loop_kv = false;
    uint32_t sliding_window_size = 0;
    uint32_t conv_cache_size = 0;
    bool has_d2_draft = false;
    uint32_t d2_draft_loops = 0;
    bool d2_draft_last_loop_kv = false;
    bool has_dflash2 = false;
    bool has_dflare = false;
    bool has_companion = false;
    bool inkling_kv_i8 = false;
    const KvCache* d2_draft_kv = nullptr;
    KvCache* d2_draft_kv_mut = nullptr;
    const std::vector<void*>* ink_k = nullptr;
    const std::vector<void*>* ink_v = nullptr;
    const std::vector<void*>* ink_ks = nullptr;
    const std::vector<void*>* ink_vs = nullptr;
    const std::vector<int64_t>* ink_caps = nullptr;
    int64_t ink_kv_seq_cap = 0;
    std::vector<StateBlobDesc> target_state;
    std::vector<StateBlobDesc> draft_state;
    StateBlobDesc dflare_ctx_state{};
};

static constexpr uint32_t kPrefixFlagDory2LastLoop = 1u << 0;
static constexpr uint32_t kPrefixFlagDory2Draft    = 1u << 1;
static constexpr uint32_t kPrefixFlagDFlash2       = 1u << 2;
static constexpr uint32_t kPrefixFlagDFlare        = 1u << 3;
static constexpr uint32_t kPrefixFlagCompanion     = 1u << 4;
static constexpr uint32_t kPrefixFlagInklingKvI8   = 1u << 5;
static constexpr uint32_t kPrefixFlagDory2DftLast  = 1u << 6;

struct LoomKvHeaderV2 {
    char magic[8];
    uint32_t version;
    uint32_t arch;
    uint32_t arch_flags;
    uint32_t kv_dtype;
    uint32_t kv_layers;
    uint32_t target_layers, target_kv_heads, target_head_dim, target_hidden, vocab, target_align;
    uint32_t num_loops, draft_loops, sliding_window_size, conv_cache_size;
    uint32_t draft_kv_layers, draft_kv_heads, draft_head_dim, draft_hidden, draft_vocab;
    uint32_t prefix_len, draft_kv_len, draft_ctx_len;
    uint32_t num_target_blobs, num_draft_blobs, dflare_ctx_bytes, num_ink_slots;
    uint32_t reserved0, reserved1;
};

static uint32_t disk_prefix_flags(const DiskPrefixMeta& m) {
    uint32_t f = 0;
    if (m.last_loop_kv) f |= kPrefixFlagDory2LastLoop;
    if (m.has_d2_draft) f |= kPrefixFlagDory2Draft;
    if (m.has_dflash2) f |= kPrefixFlagDFlash2;
    if (m.has_dflare) f |= kPrefixFlagDFlare;
    if (m.has_companion) f |= kPrefixFlagCompanion;
    if (m.inkling_kv_i8) f |= kPrefixFlagInklingKvI8;
    if (m.d2_draft_last_loop_kv) f |= kPrefixFlagDory2DftLast;
    return f;
}

static bool write_kv_cache_prefix(std::ofstream& out, const KvCache& kv, uint32_t rows,
                                  std::vector<uint8_t>& buf) {
    if (rows == 0) return true;
    const size_t elem = kv.is_int8() ? 1u : dtype_size_bytes(kv.config().dtype);
    const size_t row_bytes = static_cast<size_t>(kv.config().num_kv_heads) *
                             static_cast<size_t>(kv.config().head_dim) * elem;
    const size_t data_bytes = static_cast<size_t>(rows) * row_bytes;
    const size_t scale_bytes = kv.is_int8()
        ? static_cast<size_t>(rows) * static_cast<size_t>(kv.config().num_kv_heads) * 4u * sizeof(uint16_t)
        : 0u;
    for (uint32_t l = 0; l < kv.config().num_layers; ++l) {
        buf.resize(data_bytes);
        if (hipMemcpy(buf.data(), kv.layer_k(l), data_bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(data_bytes));
        if (hipMemcpy(buf.data(), kv.layer_v(l), data_bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(data_bytes));
        if (scale_bytes > 0u) {
            buf.resize(scale_bytes);
            if (hipMemcpy(buf.data(), kv.layer_k_scale(l), scale_bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(scale_bytes));
            if (hipMemcpy(buf.data(), kv.layer_v_scale(l), scale_bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(scale_bytes));
        }
    }
    return static_cast<bool>(out);
}

static bool read_kv_cache_prefix(std::ifstream& in, KvCache& kv, uint32_t rows,
                                 std::vector<uint8_t>& buf) {
    if (rows == 0) return true;
    const size_t elem = kv.is_int8() ? 1u : dtype_size_bytes(kv.config().dtype);
    const size_t row_bytes = static_cast<size_t>(kv.config().num_kv_heads) *
                             static_cast<size_t>(kv.config().head_dim) * elem;
    const size_t data_bytes = static_cast<size_t>(rows) * row_bytes;
    const size_t scale_bytes = kv.is_int8()
        ? static_cast<size_t>(rows) * static_cast<size_t>(kv.config().num_kv_heads) * 4u * sizeof(uint16_t)
        : 0u;
    for (uint32_t l = 0; l < kv.config().num_layers; ++l) {
        buf.resize(data_bytes);
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(data_bytes))) return false;
        if (hipMemcpy(kv.layer_k(l), buf.data(), data_bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(data_bytes))) return false;
        if (hipMemcpy(kv.layer_v(l), buf.data(), data_bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        if (scale_bytes > 0u) {
            buf.resize(scale_bytes);
            if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(scale_bytes))) return false;
            if (hipMemcpy(kv.layer_k_scale(l), buf.data(), scale_bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
            if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(scale_bytes))) return false;
            if (hipMemcpy(kv.layer_v_scale(l), buf.data(), scale_bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
    }
    return true;
}

static bool write_state_blobs(std::ofstream& out, const std::vector<StateBlobDesc>& blobs,
                              std::vector<uint8_t>& buf) {
    for (const auto& bl : blobs) {
        uint64_t sz = static_cast<uint64_t>(bl.bytes);
        uint32_t tag = bl.tag;
        out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
        out.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        if (bl.bytes > 0u) {
            buf.resize(bl.bytes);
            if (hipMemcpy(buf.data(), bl.dev_ptr, bl.bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(bl.bytes));
        }
    }
    return static_cast<bool>(out);
}

static bool read_state_blobs(std::ifstream& in, const std::vector<StateBlobDesc>& blobs,
                             std::vector<std::vector<uint8_t>>& host_out) {
    host_out.clear();
    host_out.reserve(blobs.size());
    for (const auto& bl : blobs) {
        uint32_t tag = 0;
        uint64_t sz = 0;
        if (!in.read(reinterpret_cast<char*>(&tag), sizeof(tag)) ||
            !in.read(reinterpret_cast<char*>(&sz), sizeof(sz))) return false;
        if (tag != bl.tag || sz != static_cast<uint64_t>(bl.bytes)) return false;
        std::vector<uint8_t> data(bl.bytes);
        if (bl.bytes > 0u) {
            if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bl.bytes))) return false;
            if (hipMemcpy(bl.dev_ptr, data.data(), bl.bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        host_out.push_back(std::move(data));
    }
    return true;
}

bool prefix_cache_save(const std::string& path, const KvCache& kv, const ModelConfig& cfg,
                       const KvCache* draft_kv, const DSparkConfig* dcfg, uint32_t draft_ctx_len,
                       const std::vector<int32_t>& prompt_ids, const std::vector<uint16_t>& h_logits,
                       const DiskPrefixMeta& meta) {
    if (path.empty() || prompt_ids.empty()) return true;
    LoomKvHeaderV2 hdr{};
    std::memcpy(hdr.magic, "LOOMKV02", 8);
    hdr.version = 2;
    hdr.arch = static_cast<uint32_t>(meta.arch);
    hdr.arch_flags = disk_prefix_flags(meta);
    hdr.kv_dtype = static_cast<uint32_t>(kv.config().dtype);
    hdr.kv_layers = kv.config().num_layers;
    hdr.target_layers = cfg.num_hidden_layers;
    hdr.target_kv_heads = cfg.num_key_value_heads;
    hdr.target_head_dim = cfg.head_dim;
    hdr.target_hidden = cfg.hidden_size;
    hdr.vocab = cfg.vocab_size;
    hdr.target_align = kv.config().max_seq_len;
    hdr.num_loops = meta.num_loops;
    hdr.draft_loops = meta.d2_draft_loops;
    hdr.sliding_window_size = meta.sliding_window_size;
    hdr.conv_cache_size = meta.conv_cache_size;
    hdr.prefix_len = static_cast<uint32_t>(prompt_ids.size());
    if (meta.has_d2_draft && meta.d2_draft_kv) {
        hdr.draft_kv_layers = meta.d2_draft_kv->config().num_layers;
        hdr.draft_kv_heads = meta.d2_draft_kv->config().num_kv_heads;
        hdr.draft_head_dim = meta.d2_draft_kv->config().head_dim;
        hdr.draft_hidden = cfg.hidden_size;
        hdr.draft_vocab = cfg.vocab_size;
        hdr.draft_kv_len = static_cast<uint32_t>(prompt_ids.size());
        hdr.draft_ctx_len = static_cast<uint32_t>(prompt_ids.size());
    } else if (draft_kv && dcfg) {
        hdr.draft_kv_layers = draft_kv->config().num_layers;
        hdr.draft_kv_heads = static_cast<uint32_t>(dcfg->num_kv_heads);
        hdr.draft_head_dim = static_cast<uint32_t>(dcfg->head_dim);
        hdr.draft_hidden = static_cast<uint32_t>(dcfg->hidden_size);
        hdr.draft_vocab = static_cast<uint32_t>(dcfg->draft_vocab_size);
        hdr.draft_kv_len = meta.has_dflash2 ? static_cast<uint32_t>(prompt_ids.size()) : draft_ctx_len;
        hdr.draft_ctx_len = draft_ctx_len;
    }
    hdr.num_target_blobs = static_cast<uint32_t>(meta.target_state.size());
    hdr.num_draft_blobs = static_cast<uint32_t>(meta.draft_state.size());
    hdr.dflare_ctx_bytes = (meta.has_dflare && meta.dflare_ctx_state.dev_ptr)
                               ? static_cast<uint32_t>(meta.dflare_ctx_state.bytes) : 0u;
    hdr.num_ink_slots = (meta.arch == HybridArch::Inkling && meta.ink_caps)
                            ? static_cast<uint32_t>(meta.ink_caps->size()) : 0u;

    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    auto fail = [&]() -> bool {
        out.close();
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    };
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(prompt_ids.data()),
              static_cast<std::streamsize>(prompt_ids.size() * sizeof(int32_t)));
    out.write(reinterpret_cast<const char*>(h_logits.data()),
              static_cast<std::streamsize>(h_logits.size() * sizeof(uint16_t)));

    std::vector<uint8_t> buf;
    if (meta.arch == HybridArch::Inkling) {
        if (!meta.ink_k || !meta.ink_v || !meta.ink_caps) return fail();
        const size_t kv_elem = meta.inkling_kv_i8 ? 1u : sizeof(uint16_t);
        const size_t kv_row = static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * kv_elem;
        const size_t sc_row = meta.inkling_kv_i8
            ? static_cast<size_t>(cfg.num_key_value_heads) * 4u * sizeof(uint16_t) : 0u;
        for (uint32_t slot = 0; slot < hdr.num_ink_slots; ++slot) {
            const int64_t cap = (*meta.ink_caps)[slot];
            const bool is_local = (cap < meta.ink_kv_seq_cap);
            const uint32_t rows = is_local ? static_cast<uint32_t>(cap) : hdr.prefix_len;
            const size_t dbytes = static_cast<size_t>(rows) * kv_row;
            const size_t sbytes = static_cast<size_t>(rows) * sc_row;
            uint32_t tag = is_local ? 1u : 0u;
            out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            buf.resize(dbytes);
            if (hipMemcpy(buf.data(), (*meta.ink_k)[slot], dbytes, hipMemcpyDeviceToHost) != hipSuccess) return fail();
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(dbytes));
            if (hipMemcpy(buf.data(), (*meta.ink_v)[slot], dbytes, hipMemcpyDeviceToHost) != hipSuccess) return fail();
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(dbytes));
            if (sbytes > 0u) {
                buf.resize(sbytes);
                if (hipMemcpy(buf.data(), (*meta.ink_ks)[slot], sbytes, hipMemcpyDeviceToHost) != hipSuccess) return fail();
                out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(sbytes));
                if (hipMemcpy(buf.data(), (*meta.ink_vs)[slot], sbytes, hipMemcpyDeviceToHost) != hipSuccess) return fail();
                out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(sbytes));
            }
        }
    } else {
        if (!write_kv_cache_prefix(out, kv, hdr.prefix_len, buf)) return fail();
    }

    if (meta.has_d2_draft && meta.d2_draft_kv) {
        if (!write_kv_cache_prefix(out, *meta.d2_draft_kv, hdr.draft_kv_len, buf)) return fail();
    } else if (draft_kv && hdr.draft_kv_len > 0u) {
        if (!write_kv_cache_prefix(out, *draft_kv, hdr.draft_kv_len, buf)) return fail();
    }

    if (!write_state_blobs(out, meta.target_state, buf)) return fail();
    if (!write_state_blobs(out, meta.draft_state, buf)) return fail();
    if (hdr.dflare_ctx_bytes > 0u) {
        buf.resize(hdr.dflare_ctx_bytes);
        if (hipMemcpy(buf.data(), meta.dflare_ctx_state.dev_ptr, hdr.dflare_ctx_bytes, hipMemcpyDeviceToHost) != hipSuccess) return fail();
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(hdr.dflare_ctx_bytes));
    }
    out.close();
    if (!out) return fail();
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp, path, ec);
    }
    return !ec;
}

bool prefix_cache_load(const std::string& path, KvCache& kv, const ModelConfig& cfg,
                       KvCache* draft_kv, const DSparkConfig* dcfg, int64_t draft_window_eff,
                       const std::vector<int32_t>& prompt_ids, std::vector<uint16_t>& h_logits,
                       const DiskPrefixMeta& meta,
                       int64_t& hit_len_out, int64_t& draft_ctx_len_out,
                       std::vector<std::vector<uint8_t>>& loaded_target_blobs,
                       std::vector<std::vector<uint8_t>>& loaded_draft_blobs,
                       std::vector<uint8_t>& loaded_dflare_ctx,
                       bool& draft_loaded_out) {
    hit_len_out = 0;
    draft_ctx_len_out = 0;
    draft_loaded_out = false;
    loaded_target_blobs.clear();
    loaded_draft_blobs.clear();
    loaded_dflare_ctx.clear();
    if (path.empty() || prompt_ids.empty()) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8] = {};
    if (!in.read(magic, 8)) return false;

    if (std::memcmp(magic, "LOOMKV01", 8) == 0) {
        if (meta.arch != HybridArch::Generic || kv.is_int8() ||
            kv.config().num_layers != cfg.num_hidden_layers) {
            return false;
        }
        in.seekg(0);
        struct Header {
            char magic[8];
            uint32_t version;
            uint32_t dtype;
            uint32_t target_layers, target_kv_heads, target_head_dim, target_hidden, vocab, target_align;
            uint32_t draft_layers, draft_kv_heads, draft_head_dim, draft_hidden, draft_vocab;
            uint32_t prefix_len, draft_ctx_len;
            uint32_t reserved0, reserved1;
        } hdr{};
        if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        if (hdr.version != 1) return false;
        if (hdr.dtype != static_cast<uint32_t>(cfg.dtype) ||
            hdr.target_layers != cfg.num_hidden_layers ||
            hdr.target_kv_heads != cfg.num_key_value_heads ||
            hdr.target_head_dim != cfg.head_dim ||
            hdr.target_hidden != cfg.hidden_size ||
            hdr.vocab != cfg.vocab_size) {
            return false;
        }
        if (dcfg && draft_kv) {
            if (hdr.draft_layers != static_cast<uint32_t>(dcfg->num_layers) ||
                hdr.draft_kv_heads != static_cast<uint32_t>(dcfg->num_kv_heads) ||
                hdr.draft_head_dim != static_cast<uint32_t>(dcfg->head_dim) ||
                hdr.draft_hidden != static_cast<uint32_t>(dcfg->hidden_size) ||
                hdr.draft_vocab != static_cast<uint32_t>(dcfg->draft_vocab_size)) {
                return false;
            }
        }
        if (hdr.prefix_len == 0 || hdr.prefix_len > static_cast<uint32_t>(prompt_ids.size())) return false;
        std::vector<int32_t> ids(hdr.prefix_len);
        if (!in.read(reinterpret_cast<char*>(ids.data()),
                     static_cast<std::streamsize>(ids.size() * sizeof(int32_t)))) return false;
        if (!std::equal(ids.begin(), ids.end(), prompt_ids.begin())) return false;
        const int64_t expected_dcover = dcfg ? std::min<int64_t>(hdr.prefix_len, draft_window_eff) : 0;
        if (dcfg && static_cast<int64_t>(hdr.draft_ctx_len) != expected_dcover) return false;
        if (!in.read(reinterpret_cast<char*>(h_logits.data()),
                     static_cast<std::streamsize>(h_logits.size() * sizeof(uint16_t)))) return false;
        std::vector<uint8_t> buf;
        if (!read_kv_cache_prefix(in, kv, hdr.prefix_len, buf)) return false;
        if (draft_kv && dcfg && hdr.draft_ctx_len > 0) {
            if (!read_kv_cache_prefix(in, *draft_kv, hdr.draft_ctx_len, buf)) return false;
            draft_loaded_out = true;
        }
        hit_len_out = static_cast<int64_t>(hdr.prefix_len);
        draft_ctx_len_out = static_cast<int64_t>(hdr.draft_ctx_len);
        return true;
    }

    if (std::memcmp(magic, "LOOMKV02", 8) != 0) return false;
    in.seekg(0);
    LoomKvHeaderV2 hdr{};
    if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (hdr.version != 2) return false;
    const uint32_t want_flags = disk_prefix_flags(meta);
    if (hdr.arch != static_cast<uint32_t>(meta.arch) ||
        hdr.arch_flags != want_flags ||
        hdr.kv_dtype != static_cast<uint32_t>(kv.config().dtype) ||
        hdr.kv_layers != kv.config().num_layers ||
        hdr.target_layers != cfg.num_hidden_layers ||
        hdr.target_kv_heads != cfg.num_key_value_heads ||
        hdr.target_head_dim != cfg.head_dim ||
        hdr.target_hidden != cfg.hidden_size ||
        hdr.vocab != cfg.vocab_size ||
        hdr.num_loops != meta.num_loops ||
        hdr.draft_loops != meta.d2_draft_loops ||
        hdr.sliding_window_size != meta.sliding_window_size ||
        hdr.conv_cache_size != meta.conv_cache_size ||
        hdr.num_target_blobs != static_cast<uint32_t>(meta.target_state.size()) ||
        hdr.num_draft_blobs != static_cast<uint32_t>(meta.draft_state.size())) {
        return false;
    }
    if (meta.has_d2_draft && meta.d2_draft_kv_mut) {
        if (hdr.draft_kv_layers != meta.d2_draft_kv_mut->config().num_layers ||
            hdr.draft_kv_heads != meta.d2_draft_kv_mut->config().num_kv_heads ||
            hdr.draft_head_dim != meta.d2_draft_kv_mut->config().head_dim) {
            return false;
        }
    } else if (draft_kv && dcfg) {
        if (hdr.draft_kv_layers != draft_kv->config().num_layers ||
            hdr.draft_kv_heads != static_cast<uint32_t>(dcfg->num_kv_heads) ||
            hdr.draft_head_dim != static_cast<uint32_t>(dcfg->head_dim) ||
            hdr.draft_hidden != static_cast<uint32_t>(dcfg->hidden_size) ||
            hdr.draft_vocab != static_cast<uint32_t>(dcfg->draft_vocab_size)) {
            return false;
        }
    }
    if (hdr.prefix_len == 0 || hdr.prefix_len > static_cast<uint32_t>(prompt_ids.size())) return false;
    if (meta.has_companion && dcfg) {
        const int64_t expected_dcover = std::min<int64_t>(hdr.prefix_len, draft_window_eff);
        if (static_cast<int64_t>(hdr.draft_ctx_len) != expected_dcover ||
            hdr.draft_kv_len != hdr.draft_ctx_len) {
            return false;
        }
    }
    if (meta.has_dflash2 && hdr.draft_kv_len != hdr.prefix_len) return false;
    if (meta.has_d2_draft && hdr.draft_kv_len != hdr.prefix_len) return false;

    std::vector<int32_t> ids(hdr.prefix_len);
    if (!in.read(reinterpret_cast<char*>(ids.data()),
                 static_cast<std::streamsize>(ids.size() * sizeof(int32_t)))) return false;
    if (!std::equal(ids.begin(), ids.end(), prompt_ids.begin())) return false;
    if (!in.read(reinterpret_cast<char*>(h_logits.data()),
                 static_cast<std::streamsize>(h_logits.size() * sizeof(uint16_t)))) return false;

    std::vector<uint8_t> buf;
    if (meta.arch == HybridArch::Inkling) {
        if (!meta.ink_k || !meta.ink_v || !meta.ink_caps ||
            hdr.num_ink_slots != static_cast<uint32_t>(meta.ink_caps->size())) {
            return false;
        }
        const size_t kv_elem = meta.inkling_kv_i8 ? 1u : sizeof(uint16_t);
        const size_t kv_row = static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * kv_elem;
        const size_t sc_row = meta.inkling_kv_i8
            ? static_cast<size_t>(cfg.num_key_value_heads) * 4u * sizeof(uint16_t) : 0u;
        for (uint32_t slot = 0; slot < hdr.num_ink_slots; ++slot) {
            const int64_t cap = (*meta.ink_caps)[slot];
            const bool is_local = (cap < meta.ink_kv_seq_cap);
            const uint32_t expect_rows = is_local ? static_cast<uint32_t>(cap) : hdr.prefix_len;
            uint32_t tag = 0, rows = 0;
            if (!in.read(reinterpret_cast<char*>(&tag), sizeof(tag)) ||
                !in.read(reinterpret_cast<char*>(&rows), sizeof(rows))) return false;
            if (tag != (is_local ? 1u : 0u) || rows != expect_rows) return false;
            const size_t dbytes = static_cast<size_t>(rows) * kv_row;
            const size_t sbytes = static_cast<size_t>(rows) * sc_row;
            buf.resize(dbytes);
            if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(dbytes))) return false;
            if (hipMemcpy((*meta.ink_k)[slot], buf.data(), dbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
            if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(dbytes))) return false;
            if (hipMemcpy((*meta.ink_v)[slot], buf.data(), dbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
            if (sbytes > 0u) {
                buf.resize(sbytes);
                if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sbytes))) return false;
                if (hipMemcpy((*meta.ink_ks)[slot], buf.data(), sbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
                if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sbytes))) return false;
                if (hipMemcpy((*meta.ink_vs)[slot], buf.data(), sbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
            }
        }
    } else {
        if (!read_kv_cache_prefix(in, kv, hdr.prefix_len, buf)) return false;
    }

    if (meta.has_d2_draft && meta.d2_draft_kv_mut) {
        if (!read_kv_cache_prefix(in, *meta.d2_draft_kv_mut, hdr.draft_kv_len, buf)) return false;
        draft_loaded_out = true;
    } else if (draft_kv && hdr.draft_kv_len > 0u) {
        if (!read_kv_cache_prefix(in, *draft_kv, hdr.draft_kv_len, buf)) return false;
        draft_loaded_out = true;
    }

    if (!read_state_blobs(in, meta.target_state, loaded_target_blobs)) return false;
    if (!read_state_blobs(in, meta.draft_state, loaded_draft_blobs)) return false;
    if (hdr.dflare_ctx_bytes > 0u) {
        if (!meta.dflare_ctx_state.dev_ptr || hdr.dflare_ctx_bytes != meta.dflare_ctx_state.bytes) return false;
        loaded_dflare_ctx.resize(hdr.dflare_ctx_bytes);
        if (!in.read(reinterpret_cast<char*>(loaded_dflare_ctx.data()),
                     static_cast<std::streamsize>(hdr.dflare_ctx_bytes))) return false;
        if (hipMemcpy(meta.dflare_ctx_state.dev_ptr, loaded_dflare_ctx.data(),
                      hdr.dflare_ctx_bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
    }
    hit_len_out = static_cast<int64_t>(hdr.prefix_len);
    draft_ctx_len_out = static_cast<int64_t>(hdr.draft_ctx_len);
    return true;
}



bool sampling_is_requested(const SamplerConfig& sc) {
    return sc.temperature > 0.0 || sc.top_k > 0 || sc.top_p < 1.0 || sc.min_p > 0.0 ||
           sc.repetition_penalty != 1.0;
}

int32_t argmax_bf16_row(const uint16_t* row, int64_t n) {
    int32_t best = 0;
    float best_v = -1e38f;
    for (int64_t i = 0; i < n; ++i) {
        const float v = bf16_to_f32(row[i]);
        if (v > best_v) {
            best_v = v;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

size_t longest_common_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t lim = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < lim && a[i] == b[i]) ++i;
    return i;
}

std::vector<int32_t> make_profile_tokens(size_t n, int64_t vocab, uint32_t seed,
                                         const std::vector<int32_t>* prompt_ids = nullptr) {
    std::vector<int32_t> out(n, 0);
    if (n == 0) return out;
    size_t filled = 0;
    if (prompt_ids && !prompt_ids->empty()) {
        const auto& p = *prompt_ids;
        if (p.size() >= n) {
            std::memcpy(out.data(), p.data() + (p.size() - n), n * sizeof(int32_t));
            return out;
        }
        std::memcpy(out.data(), p.data(), p.size() * sizeof(int32_t));
        filled = p.size();
        if (vocab <= 0) {
            std::fill(out.begin() + static_cast<ptrdiff_t>(filled), out.end(), p[0]);
            return out;
        }
    }
    if (vocab <= 0) return out;
    const int64_t lo = std::min<int64_t>(64, vocab / 8);
    const uint32_t span = static_cast<uint32_t>(std::max<int64_t>(1, vocab - lo));
    uint32_t x = seed ? seed : 0x9e3779b9u;
    for (size_t i = filled; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        out[i] = static_cast<int32_t>(lo + static_cast<int64_t>(x % span));
    }
    return out;
}

void dump_profile_section(const char* name, const std::vector<Executable::NodeProfile>& prof,
                          double wall_ms, ProfileReport& out) {
    ProfileSection sec;
    sec.name = name;
    sec.wall_ms = wall_ms;
    sec.entries.reserve(prof.size());
    for (const auto& p : prof) {
        ProfileEntry e;
        e.label = p.label;
        e.total_ms = p.host_only ? 0.0 : p.total_ms;
        e.count = p.count;
        e.host_only = p.host_only;
        if (p.host_only) sec.host_view_count += p.count;
        else sec.event_sum_ms += e.total_ms;
        sec.entries.push_back(std::move(e));
    }
    out.sections.push_back(std::move(sec));
}

} // namespace

namespace loom {

struct LoomEngine::Impl {
    std::mutex mu;
    EngineConfig eng_cfg;
    ModelConfig cfg;
    DSparkConfig dcfg;
    DraftInfo draft_info;

    int dev_idx = -1;
    std::string dev_name;
    std::string dev_arch;
    std::string vision_summary;
    std::string audio_summary;
    bool has_vision = false;
    bool has_audio = false;
    std::unique_ptr<Lfm3VisionRunner> vision_runner;
    std::unique_ptr<Lfm3AudioRunner> audio_runner;
    std::unique_ptr<Lfm3AudioOutputRunner> audio_out_runner;
    double load_ms = 0.0;

    std::unique_ptr<SafetensorsLoader> st_weights;
    std::unique_ptr<LoomContainer> loom_weights;
    const WeightStore* weights = nullptr;
    std::unique_ptr<ExpertTier> expert_tier;
    std::unique_ptr<LoomContainer> draft_loom;
    const WeightStore* draft_weights = nullptr;

    Tokenizer tokenizer;
    bool have_tokenizer = false;
    std::string chat_template;

    bool use_draft = false;
    bool use_chunked = false;
    uint32_t chunk_size = 1024;
    uint32_t kv_seq_cap = 0;
    int64_t draft_window_eff = 0;
    uint32_t draft_kv_cap = 0;
    uint32_t pad_lm_m = 0;
    int64_t draft_cap_limit = 0;
    int64_t draft_B = 0;
    int64_t verify_M = 0;
    size_t h_row_bytes = 0;
    size_t logits_bytes = 0;

    KvCache kv;
    KvCache draft_kv;
    OpsetRegistry opset;
    KernelRegistry kernels;
    bool modules_initialized = false;
    hipStream_t stream = nullptr;

    void* d_tok = nullptr;
    void* d_cos = nullptr;
    void* d_sin = nullptr;
    void* d_logits = nullptr;
    void* d_chunk_tok = nullptr;
    void* d_h_chunk = nullptr;
    void* d_h_last = nullptr;
    void* d_greedy_tok = nullptr;
    int32_t* h_tok_pinned = nullptr;
    int32_t* h_greedy_tok = nullptr;
    int32_t* h_verify_argmax = nullptr;
    float* h_verify_margin = nullptr;
    int32_t* h_spec_pinned = nullptr;
    uint16_t* h_logits_pinned = nullptr;
    bool greedy_graph_ok = false;

    std::vector<void*> draft_allocs;
    std::vector<void*> tap_decode;
    std::vector<void*> tap_chunk;
    std::vector<void*> tap_verify;
    void* d_verify_tok = nullptr;
    void* d_verify_logits = nullptr;
    void* d_verify_argmax = nullptr;
    void* d_verify_margin = nullptr;
    void* d_verify_hidden = nullptr;
    void* d_verify_hidden_pad = nullptr;
    void* d_draft_hn = nullptr;
    void* d_draft_hn_pad = nullptr;
    void* d_draft_cos = nullptr;
    void* d_draft_sin = nullptr;
    void* d_block_tok = nullptr;
    void* d_block_pos = nullptr;
    void* d_block_store_pos = nullptr;
    void* d_block_seq = nullptr;
    void* d_shift_tmp = nullptr;
    void* d_prev_id = nullptr;
    void* d_ctx_pos_1 = nullptr;
    void* d_ctx_append_1 = nullptr;
    void* d_ctx_pos_verify = nullptr;
    void* d_ctx_append_verify = nullptr;
    void* d_ctx_pos_chunk = nullptr;
    void* d_ctx_append_chunk = nullptr;
    void* d_ctx_out_1 = nullptr;
    void* d_ctx_out_verify = nullptr;
    void* d_ctx_out_chunk = nullptr;
    void* d_draft_base_logits = nullptr;
    void* d_draft_base_argmax = nullptr;
    void* d_markov_logits = nullptr;
    void* d_dflare_state = nullptr;
    void* d_dflare_next_state = nullptr;
    void* d_dflare_prev_emb = nullptr;
    void* d_dflare_ctx_row = nullptr;
    void* d_dflare_hidden_out = nullptr;
    std::vector<int8_t> h_dflare_w1;
    std::vector<uint16_t> h_dflare_w1s;
    std::vector<uint16_t> h_dflare_prev_emb;
    std::vector<uint16_t> h_dflare_mask_embed;
    std::vector<uint16_t> h_dflare_embed_norm;
    struct SharedWorkspace {
        void* ptr = nullptr;
        size_t bytes = 0;
        ~SharedWorkspace() {
            if (ptr) {
                (void)hipFree(ptr);
                ptr = nullptr;
            }
            bytes = 0;
        }
    } shared_ws;

    Executable dflare_lm_exec;
    std::unique_ptr<Bindings> dflare_lm_b;
    void* d_draft_tokens = nullptr;
    void* d_conf_raw = nullptr;
    void* d_zaya_state_conv = nullptr;
    void* d_zaya_state_v = nullptr;
    size_t zaya_state_conv_bytes = 0;
    size_t zaya_state_v_bytes = 0;
    bool use_zaya = false;
    bool use_inkling = false;
    bool use_inkling_kv_i8 = false;
    bool use_lfm3 = false;
    bool use_lfm2_moe = false;
    bool use_dory2 = false;
    bool use_muse = false;
    Dory2RuntimeState dory2_rt;
    bool use_dory2_loop_draft = false;
    uint32_t d2_draft_loops = 0u;
    uint32_t d2_spec_d = 0u;
    uint32_t d2_verify_n = 0u;
    Dory2RuntimeState dory2_draft_rt;
    KvCache dory2_draft_kv;
    void* d2_tgt_gdp_snap = nullptr;
    void* d2_tgt_conv_snap = nullptr;
    void* d2_dft_gdp_snap = nullptr;
    void* d2_dft_conv_snap = nullptr;
    void* d2_dft_tok = nullptr;
    void* d2_dft_logits = nullptr;
    void* d2_dft_greedy = nullptr;
    void* d2_dft_margin = nullptr;
    void* d2_dft_ih_1 = nullptr;
    void* d2_dft_ih_m2 = nullptr;
    void* d2_dft_ih_buf = nullptr;
    void* d2_dft_m2_tok = nullptr;
    void* d2_dft_m2_logits = nullptr;
    void* d2_dft_m2_greedy = nullptr;
    void* d2_dft_m2_margin = nullptr;
    void* d2_vf_tok = nullptr;
    void* d2_vf_logits = nullptr;
    void* d2_vf_argmax = nullptr;
    void* d2_tgt_m1_logits = nullptr;
    void* d2_tgt_m1_greedy = nullptr;
    void* d2_dft_emb_1 = nullptr;
    void* d2_dft_m2_emb = nullptr;
    void* d2_vf_emb = nullptr;
    size_t d2_tgt_in_gdp_bytes = 0;
    size_t d2_tgt_in_conv_bytes = 0;
    int32_t* h_d2_dft_tok = nullptr;
    int32_t* h_d2_dft_greedy = nullptr;
    float* h_d2_dft_margin = nullptr;
    int32_t* h_d2_dft_m2_tok = nullptr;
    int32_t* h_d2_dft_m2_greedy = nullptr;
    float* h_d2_dft_m2_margin = nullptr;
    int32_t* h_d2_vf_tok = nullptr;
    int32_t* h_d2_vf_argmax = nullptr;
    uint16_t* h_d2_vf_logits = nullptr;
    void* h_d2_dft_m2_emb_pin = nullptr;
    void* h_d2_vf_emb_pin = nullptr;
    Executable d2_dft_dec_exec;
    std::unique_ptr<Bindings> d2_dft_dec_b;
    Executable d2_in_m1_exec;
    std::unique_ptr<Bindings> d2_in_m1_b;
    Executable d2_dft_ro_m2_exec;
    std::unique_ptr<Bindings> d2_dft_ro_m2_b;
    Executable d2_tgt_ro_m1_exec;
    std::unique_ptr<Bindings> d2_tgt_ro_m1_b;
    std::vector<Executable> d2_vf_execs;  // indexed by verify row count M (2..verify_n)
    std::vector<std::unique_ptr<Bindings>> d2_vf_bs;
    std::vector<void*> lfm3_conv;
    void* lfm3_conv_slab = nullptr;
    size_t lfm3_conv_bytes = 0;
    void* d_lfm3_cos_full = nullptr;
    void* d_lfm3_sin_full = nullptr;
    void* d_lfm3_cos_slide = nullptr;
    void* d_lfm3_sin_slide = nullptr;
    std::vector<void*> inkling_kv_k;
    std::vector<void*> inkling_kv_v;
    std::vector<void*> inkling_kv_ks;
    std::vector<void*> inkling_kv_vs;
    std::vector<int64_t> inkling_kv_caps;
    size_t inkling_kv_bytes = 0;
    std::vector<void*> inkling_conv;
    size_t inkling_conv_bytes = 0;

    SingleForwardConfig sfcfg;
    bool use_sf = false;
    int64_t sf_verify_rows = 0;
    int64_t sf_canvas_rows = 0;
    int64_t sf_M = 0;
    int64_t sf_steps = 0;
    int64_t sf_pad_m = 8;
    void* d_sf_tok = nullptr;
    void* d_sf_pos = nullptr;
    void* d_sf_kvpos = nullptr;
    void* d_sf_hidden = nullptr;
    void* d_sf_verify_hidden_pad = nullptr;
    void* d_sf_verify_logits = nullptr;
    void* d_sf_verify_argmax = nullptr;
    void* d_sf_draft_hidden_pad = nullptr;
    void* d_sf_draft_logits = nullptr;
    void* d_sf_draft_tokens = nullptr;
    void* d_sf_prev_id = nullptr;
    int32_t* h_sf_pinned = nullptr;
    Executable sf_exec;
    std::unique_ptr<Bindings> sf_b;
    Executable sf_verify_lm_exec;
    std::unique_ptr<Bindings> sf_verify_lm_b;
    Executable sf_draft_head_exec;
    std::unique_ptr<Bindings> sf_draft_head_b;
    Executable sf_markov_exec;
    std::unique_ptr<Bindings> sf_markov_b;

    Executable exec;
    std::unique_ptr<Bindings> b;
    Executable pf_exec;
    Executable lm_exec;
    std::unique_ptr<Bindings> pf_b;
    std::unique_ptr<Bindings> lm_b;

    struct TailPrefill {
        uint32_t m = 0;
        Executable exec;
        std::unique_ptr<Bindings> bind;
    };
    std::vector<TailPrefill> pf_tails;
    std::vector<TailPrefill> d2_dft_pf_tiers;
    std::vector<int32_t> last_prompt_ids;

    // Layer-major prefill for offloaded Inkling (streams each offloaded epilogue layer once per prompt).
    bool use_inkling_lm_pf = false;
    bool use_inkling_grp_stage = false;
    bool use_inkling_grp_db = false;
    uint32_t inkling_lm_split_layer = 0;
    uint32_t inkling_lm_n_bs = 0;
    uint32_t inkling_lm_n_epi = 0;
    uint32_t inkling_grp_experts = 0;
    void* d_lm_h_tmp = nullptr;
    std::vector<void*> d_lm_bs;
    void* d_lm_h_1 = nullptr;
    std::vector<void*> d_lm_bs_1;
    void* h_lm_slab = nullptr;
    size_t h_lm_slab_bytes = 0;
    void* d_lm_arena = nullptr;
    size_t d_lm_arena_bytes = 0;
    void* d_lm_ws = nullptr;
    size_t d_lm_ws_bytes = 0;
    // Group-staged Inkling epilogue scratch (reuses ExpertTier::vram_pool_ — zero 973 MiB pf_stage!).
    void* d_ep_mlp_in = nullptr;
    void* d_ep_mlp_out = nullptr;
    void* d_ep_res_f = nullptr;
    void* d_ep_ids = nullptr;
    void* d_ep_w = nullptr;
    void* d_ep_xq = nullptr;
    size_t d_ep_xq_bytes = 0;
    void* d_ep_xs = nullptr;
    size_t d_ep_xs_bytes = 0;
    void* d_ep_slot = nullptr;
    size_t d_ep_slot_bytes = 0;
    void* d_ep_off = nullptr;
    size_t d_ep_off_bytes = 0;
    void* d_ep_tw = nullptr;
    size_t d_ep_tw_bytes = 0;
    void* d_ep_part = nullptr;
    size_t d_ep_part_bytes = 0;
    // Pinned host copy of an untied BF16 input embedding table (Inkling offload auto-on, or --offload-embeddings).
    void* h_embed_pin = nullptr;
    uint64_t embed_vocab = 0;
    size_t embed_bytes = 0;
    void* h_emb_chunk_pin = nullptr;
    void* h_emb_sf_pin = nullptr;
    void* h_emb_verify_pin = nullptr;
    void* h_emb_block_pin = nullptr;
    void* d_emb_1 = nullptr;
    void* d_emb_chunk = nullptr;
    void* d_muse_ones_h = nullptr;
    void* d_muse_ones_d = nullptr;
    void* d_muse_qscale_d = nullptr;
    void* d_emb_sf = nullptr;
    void* d_emb_verify = nullptr;
    void* d_emb_block = nullptr;
    Executable lm_norm_exec;
    std::unique_ptr<Bindings> lm_norm_bind;
    struct InklingLmBucket {
        uint32_t m = 0;
        Executable body_exec;
        std::unique_ptr<Bindings> body_bind;
        std::vector<Executable> epi_exec;
        std::vector<std::unique_ptr<Bindings>> epi_bind;
        std::vector<Executable> epi_pre_exec;
        std::vector<std::unique_ptr<Bindings>> epi_pre_bind;
        std::vector<Executable> epi_post_exec;
        std::vector<std::unique_ptr<Bindings>> epi_post_bind;
        Executable final_norm_exec;
        std::unique_ptr<Bindings> final_norm_bind;
    };
    std::vector<InklingLmBucket> lm_pf_buckets;

    Executable vf_lm_exec, ctx1_exec, ctx_verify_exec, ctx_chunk_exec, block_exec, draft_lm_exec;
    std::unique_ptr<Bindings> vf_lm_b, ctx1_b, ctx_verify_b, ctx_chunk_b, block_b, draft_lm_b;
    // DFlash2 draft companion state (LFM3 target, chain verification path).
    bool use_dflash2 = false;
    bool dflash2_chain = false;
    std::vector<void*> lfm3_conv_backup;
    void* lfm3_conv_backup_slab = nullptr;
    size_t lfm3_conv_backup_bytes = 0;
    std::vector<void*> dflash2_conv_gated;
    void* d_dflash_cand = nullptr;
    void* d_dflash_scores = nullptr;
    void* d_spec_count = nullptr;
    void* d_tree_tokens = nullptr;
    void* d_tree_parent = nullptr;
    void* d_tree_depth = nullptr;
    void* d_tree_anc = nullptr;
    void* d_tree_path = nullptr;
    void* d_compact_status = nullptr;
    int32_t* h_dflash_cand = nullptr;
    float* h_dflash_scores = nullptr;
    int32_t* h_spec_count_pin = nullptr;
    Executable dflash2_ctx_verify_exec, dflash2_block_exec, dflash2_head_exec;
    Executable dflash2_verify_exec, dflash2_verify_lm_exec, dflash2_commit_exec, dflash2_compact_exec;
    std::unique_ptr<Bindings> dflash2_ctx_verify_b, dflash2_block_b, dflash2_head_b;
    std::unique_ptr<Bindings> dflash2_verify_b, dflash2_verify_lm_b, dflash2_commit_b, dflash2_compact_b;
    struct DFlash2PrefillCtx {
        uint32_t m = 0;
        Executable exec;
        std::unique_ptr<Bindings> bind;
    };
    std::vector<DFlash2PrefillCtx> dflash2_pf_ctx;
    std::vector<Executable> vf_execs;
    std::vector<std::unique_ptr<Bindings>> vf_bs;
    std::vector<uint8_t> vf_gpu_paged;
    std::vector<Executable> markov_execs;
    std::vector<std::unique_ptr<Bindings>> markov_bs;
    std::vector<Executable> markov_chain_execs;
    std::vector<std::unique_ptr<Bindings>> markov_chain_bs;
    std::vector<int64_t> markov_chain_caps;
    bool adaptive_draft_cap = false;
    bool use_fast_markov = false;
    int64_t fast_markov_steps = 0;

    // Reusable host logits staging + in-VRAM prefix reuse tracking.
    std::vector<uint16_t> h_logits;
    std::vector<int32_t> cached_kv_tokens;
    std::vector<HybridPrefixCheckpoint> hybrid_ckpts;
    std::vector<MusePrefixCheckpoint> muse_ckpts;
    std::vector<ParkedPrefixSlot> parked_slots;
    size_t parked_budget_bytes = 2048ull * 1024ull * 1024ull; // LOOM_PREFIX_CACHE_RAM_MB (0 disables)
    uint64_t parked_lru_seq = 0;
    int64_t draft_ctx_len = 0;
    int64_t draft_kv_start_pos = 0;
    bool draft_kv_valid = false;

    ~Impl() {
        if (d_chunk_tok) (void)hipFree(d_chunk_tok);
        if (d_h_chunk) (void)hipFree(d_h_chunk);
        if (d_h_last) (void)hipFree(d_h_last);
        if (d_lm_h_tmp) (void)hipFree(d_lm_h_tmp);
        for (void* p : d_lm_bs) { if (p) (void)hipFree(p); }
        if (d_lm_h_1) (void)hipFree(d_lm_h_1);
        for (void* p : d_lm_bs_1) { if (p) (void)hipFree(p); }
        lm_pf_buckets.clear();
        if (d_lm_arena) (void)hipFree(d_lm_arena);
        if (d_lm_ws) (void)hipFree(d_lm_ws);
        if (d_ep_mlp_in) (void)hipFree(d_ep_mlp_in);
        if (d_ep_mlp_out) (void)hipFree(d_ep_mlp_out);
        if (d_ep_res_f) (void)hipFree(d_ep_res_f);
        if (d_ep_ids) (void)hipFree(d_ep_ids);
        if (d_ep_w) (void)hipFree(d_ep_w);
        if (d_ep_xq) (void)hipFree(d_ep_xq);
        if (d_ep_xs) (void)hipFree(d_ep_xs);
        if (d_ep_slot) (void)hipFree(d_ep_slot);
        if (d_ep_off) (void)hipFree(d_ep_off);
        if (d_ep_tw) (void)hipFree(d_ep_tw);
        if (d_ep_part) (void)hipFree(d_ep_part);
        if (h_lm_slab) (void)hipHostFree(h_lm_slab);
        if (h_embed_pin) (void)hipHostFree(h_embed_pin);
        if (h_emb_chunk_pin) (void)hipHostFree(h_emb_chunk_pin);
        if (h_emb_sf_pin) (void)hipHostFree(h_emb_sf_pin);
        if (h_emb_verify_pin) (void)hipHostFree(h_emb_verify_pin);
        if (h_emb_block_pin) (void)hipHostFree(h_emb_block_pin);
        if (d_emb_1) (void)hipFree(d_emb_1);
        if (d_emb_chunk) (void)hipFree(d_emb_chunk);
        if (d_muse_ones_h) (void)hipFree(d_muse_ones_h);
        if (d_muse_ones_d) (void)hipFree(d_muse_ones_d);
        if (d_muse_qscale_d) (void)hipFree(d_muse_qscale_d);
        if (d_emb_sf) (void)hipFree(d_emb_sf);
        if (d_emb_verify) (void)hipFree(d_emb_verify);
        if (d_emb_block) (void)hipFree(d_emb_block);
        if (d_tok) (void)hipFree(d_tok);
        if (d_cos) (void)hipFree(d_cos);
        if (d_sin) (void)hipFree(d_sin);
        if (d_logits) (void)hipFree(d_logits);
        if (d_greedy_tok) (void)hipFree(d_greedy_tok);
        if (h_tok_pinned) (void)hipHostFree(h_tok_pinned);
        if (h_greedy_tok) (void)hipHostFree(h_greedy_tok);
        if (h_verify_argmax) (void)hipHostFree(h_verify_argmax);
        if (h_verify_margin) (void)hipHostFree(h_verify_margin);
        if (h_spec_pinned) (void)hipHostFree(h_spec_pinned);
        if (h_dflash_cand) (void)hipHostFree(h_dflash_cand);
        if (h_dflash_scores) (void)hipHostFree(h_dflash_scores);
        if (h_sf_pinned) (void)hipHostFree(h_sf_pinned);
        if (h_logits_pinned) (void)hipHostFree(h_logits_pinned);
        if (d_zaya_state_conv) (void)hipFree(d_zaya_state_conv);
        if (d_zaya_state_v) (void)hipFree(d_zaya_state_v);
        if (lfm3_conv_slab) {
            (void)hipFree(lfm3_conv_slab);
            lfm3_conv_slab = nullptr;
        } else {
            for (void* p : lfm3_conv) { if (p) (void)hipFree(p); }
        }
        if (d_lfm3_cos_full) (void)hipFree(d_lfm3_cos_full);
        if (d_lfm3_sin_full) (void)hipFree(d_lfm3_sin_full);
        if (d_lfm3_cos_slide) (void)hipFree(d_lfm3_cos_slide);
        if (d_lfm3_sin_slide) (void)hipFree(d_lfm3_sin_slide);
        for (void* p : inkling_kv_k) { if (p) (void)hipFree(p); }
        for (void* p : inkling_kv_v) { if (p) (void)hipFree(p); }
        for (void* p : inkling_kv_ks) { if (p) (void)hipFree(p); }
        for (void* p : inkling_kv_vs) { if (p) (void)hipFree(p); }
        for (void* p : inkling_conv) { if (p) (void)hipFree(p); }
        for (void* p : draft_allocs) {
            if (p) (void)hipFree(p);
        }
        d2_dft_pf_tiers.clear();
        if (d2_tgt_gdp_snap) (void)hipFree(d2_tgt_gdp_snap);
        if (d2_tgt_conv_snap) (void)hipFree(d2_tgt_conv_snap);
        if (d2_dft_gdp_snap) (void)hipFree(d2_dft_gdp_snap);
        if (d2_dft_conv_snap) (void)hipFree(d2_dft_conv_snap);
        if (d2_dft_tok) (void)hipFree(d2_dft_tok);
        if (d2_dft_logits) (void)hipFree(d2_dft_logits);
        if (d2_dft_greedy) (void)hipFree(d2_dft_greedy);
        if (d2_dft_margin) (void)hipFree(d2_dft_margin);
        if (d2_dft_m2_margin) (void)hipFree(d2_dft_m2_margin);
        if (d2_dft_ih_1) (void)hipFree(d2_dft_ih_1);
        if (d2_dft_ih_m2) (void)hipFree(d2_dft_ih_m2);
        if (d2_dft_ih_buf) (void)hipFree(d2_dft_ih_buf);
        if (d2_dft_m2_tok) (void)hipFree(d2_dft_m2_tok);
        if (d2_dft_m2_logits) (void)hipFree(d2_dft_m2_logits);
        if (d2_dft_m2_greedy) (void)hipFree(d2_dft_m2_greedy);
        if (d2_vf_tok) (void)hipFree(d2_vf_tok);
        if (d2_vf_logits) (void)hipFree(d2_vf_logits);
        if (d2_vf_argmax) (void)hipFree(d2_vf_argmax);
        if (d2_tgt_m1_logits) (void)hipFree(d2_tgt_m1_logits);
        if (d2_tgt_m1_greedy) (void)hipFree(d2_tgt_m1_greedy);
        if (d2_dft_emb_1) (void)hipFree(d2_dft_emb_1);
        if (d2_dft_m2_emb) (void)hipFree(d2_dft_m2_emb);
        if (d2_vf_emb) (void)hipFree(d2_vf_emb);
        if (h_d2_dft_tok) (void)hipHostFree(h_d2_dft_tok);
        if (h_d2_dft_greedy) (void)hipHostFree(h_d2_dft_greedy);
        if (h_d2_dft_margin) (void)hipHostFree(h_d2_dft_margin);
        if (h_d2_dft_m2_tok) (void)hipHostFree(h_d2_dft_m2_tok);
        if (h_d2_dft_m2_greedy) (void)hipHostFree(h_d2_dft_m2_greedy);
        if (h_d2_dft_m2_margin) (void)hipHostFree(h_d2_dft_m2_margin);
        if (h_d2_vf_tok) (void)hipHostFree(h_d2_vf_tok);
        if (h_d2_vf_argmax) (void)hipHostFree(h_d2_vf_argmax);
        if (h_d2_vf_logits) (void)hipHostFree(h_d2_vf_logits);
        if (h_d2_dft_m2_emb_pin) (void)hipHostFree(h_d2_dft_m2_emb_pin);
        if (h_d2_vf_emb_pin) (void)hipHostFree(h_d2_vf_emb_pin);
        dory2_draft_rt.release();
        dory2_rt.release();
        if (stream) (void)hipStreamDestroy(stream);
    }

    bool gather_embed_rows(const int32_t* ids, size_t n, void* dst, std::string& err) const {
        if (!h_embed_pin || !ids || !dst) {
            err = "pinned embed buffer missing";
            return false;
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(h_embed_pin);
        uint8_t* out = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || static_cast<uint64_t>(id) >= embed_vocab) {
                err = "token id out of bounds for pinned embed: " + std::to_string(id);
                return false;
            }
            std::memcpy(out + i * h_row_bytes, src_base + static_cast<size_t>(id) * h_row_bytes, h_row_bytes);
        }
        return true;
    }

    bool step_token(int32_t tok, int32_t pos, bool fetch_logits, std::string& err) {
        struct TierGuard {
            ExpertTier* t = nullptr;
            hipStream_t s = nullptr;
            bool need_sync = false;
            ~TierGuard() {
                if (t) {
                    if (need_sync) (void)hipStreamSynchronize(s);
                    t->release_all_layers();
                }
            }
        } tg{(expert_tier && expert_tier->active() && !expert_tier->gpu_paging()) ? expert_tier.get() : nullptr, stream, true};
        if (expert_tier && expert_tier->gpu_paging()) {
            if (Status st = expert_tier->prepare_gpu_paging(stream); !st) { err = st.message; return false; }
        }
        hipError_t he = hipSuccess;
        if (h_embed_pin) {
            if (tok < 0 || static_cast<uint64_t>(tok) >= embed_vocab) {
                err = "token id out of bounds for pinned embed: " + std::to_string(tok);
                return false;
            }
            const uint8_t* row = static_cast<const uint8_t*>(h_embed_pin) +
                                 static_cast<size_t>(tok) * h_row_bytes;
            he = hipMemcpyAsync(d_emb_1, row, h_row_bytes, hipMemcpyHostToDevice, stream);
            if (he != hipSuccess) { err = std::string("H2D emb1: ") + hipGetErrorString(he); return false; }
        } else {
            // Pinned H2D source only when this step syncs before the buffer can be reused.
            int32_t* tok_src = &tok;
            if (fetch_logits && h_tok_pinned) {
                *h_tok_pinned = tok;
                tok_src = h_tok_pinned;
            }
            he = hipMemcpyAsync(d_tok, tok_src, sizeof(int32_t), hipMemcpyHostToDevice, stream);
            if (he != hipSuccess) { err = std::string("H2D tok: ") + hipGetErrorString(he); return false; }
        }
        if (Status st = kv.prepare_step(pos, 1, 1, stream); !st) { err = st.message; return false; }
        if (expert_tier && expert_tier->les_proto_active()) expert_tier->begin_les_proto_step();
        if (Status st = exec.run(*b, stream); !st) { err = st.message; return false; }
        if (fetch_logits) {
            void* host_dst = h_logits_pinned ? static_cast<void*>(h_logits_pinned)
                                             : static_cast<void*>(h_logits.data());
            he = hipMemcpyAsync(host_dst, d_logits, logits_bytes, hipMemcpyDeviceToHost, stream);
            if (he != hipSuccess) { err = std::string("D2H logits: ") + hipGetErrorString(he); return false; }
            he = hipStreamSynchronize(stream);
            if (he != hipSuccess) { err = std::string("sync logits: ") + hipGetErrorString(he); return false; }
            tg.need_sync = false;
            if (h_logits_pinned) std::memcpy(h_logits.data(), h_logits_pinned, logits_bytes);
        } else if (tg.t) {
            he = hipStreamSynchronize(stream);
            if (he != hipSuccess) { err = std::string("sync step_token: ") + hipGetErrorString(he); return false; }
            tg.need_sync = false;
        }
        return true;
    }

    // Greedy decode step: the in-graph argmax writes the next token on device, so only
    // 4 bytes cross PCIe instead of the full vocab-sized logits row.
    bool step_token_greedy(int32_t tok, int32_t pos, int32_t& next_tok, std::string& err) {
        struct TierGuard {
            ExpertTier* t = nullptr;
            hipStream_t s = nullptr;
            bool need_sync = false;
            ~TierGuard() {
                if (t) {
                    if (need_sync) (void)hipStreamSynchronize(s);
                    t->release_all_layers();
                }
            }
        } tg{(expert_tier && expert_tier->active() && !expert_tier->gpu_paging()) ? expert_tier.get() : nullptr, stream, true};
        if (expert_tier && expert_tier->gpu_paging()) {
            if (Status st = expert_tier->prepare_gpu_paging(stream); !st) { err = st.message; return false; }
        }
        hipError_t he = hipSuccess;
        if (h_embed_pin) {
            if (tok < 0 || static_cast<uint64_t>(tok) >= embed_vocab) {
                err = "token id out of bounds for pinned embed: " + std::to_string(tok);
                return false;
            }
            const uint8_t* row = static_cast<const uint8_t*>(h_embed_pin) +
                                 static_cast<size_t>(tok) * h_row_bytes;
            he = hipMemcpyAsync(d_emb_1, row, h_row_bytes, hipMemcpyHostToDevice, stream);
            if (he != hipSuccess) { err = std::string("H2D emb1: ") + hipGetErrorString(he); return false; }
        } else {
            *h_tok_pinned = tok;
            he = hipMemcpyAsync(d_tok, h_tok_pinned, sizeof(int32_t), hipMemcpyHostToDevice, stream);
            if (he != hipSuccess) { err = std::string("H2D tok: ") + hipGetErrorString(he); return false; }
        }
        if (Status st = kv.prepare_step(pos, 1, 1, stream); !st) { err = st.message; return false; }
        if (expert_tier && expert_tier->les_proto_active()) expert_tier->begin_les_proto_step();
        if (Status st = exec.run(*b, stream); !st) { err = st.message; return false; }
        he = hipMemcpyAsync(h_greedy_tok, d_greedy_tok, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
        if (he != hipSuccess) { err = std::string("D2H greedy tok: ") + hipGetErrorString(he); return false; }
        he = hipStreamSynchronize(stream);
        if (he != hipSuccess) { err = std::string("sync greedy tok: ") + hipGetErrorString(he); return false; }
        tg.need_sync = false;
        next_tok = *h_greedy_tok;
        return true;
    }

    bool shift_draft_cache(int64_t drop, std::string& err) {
        if (drop <= 0 || drop >= draft_ctx_len) return true;
        if (!d_shift_tmp) { err = "draft window shift requested without scratch buffer"; return false; }
        const int64_t draft_kv_row_bytes = static_cast<int64_t>(dcfg.num_kv_heads) * dcfg.head_dim * 2;
        const size_t bytes = static_cast<size_t>(draft_ctx_len - drop) * static_cast<size_t>(draft_kv_row_bytes);
        for (int64_t l = 0; l < dcfg.num_layers; ++l) {
            void* bases[2] = {draft_kv.layer_k(static_cast<uint32_t>(l)), draft_kv.layer_v(static_cast<uint32_t>(l))};
            for (void* base : bases) {
                uint8_t* p = static_cast<uint8_t*>(base);
                if (!hip_ok(hipMemcpyAsync(d_shift_tmp, p + static_cast<size_t>(drop) * draft_kv_row_bytes,
                                           bytes, hipMemcpyDeviceToDevice, stream), "D2D draft window shift out") ||
                    !hip_ok(hipMemcpyAsync(p, d_shift_tmp, bytes, hipMemcpyDeviceToDevice, stream), "D2D draft window shift in")) {
                    err = "draft window shift memcpy failed";
                    return false;
                }
            }
        }
        return true;
    }

    void compute_ctx_update(int64_t abs_start, int64_t n, int64_t& drop_out, int64_t& new_len_out,
                            std::vector<int32_t>& rope_pos, std::vector<int32_t>& slots) const {
        const int64_t cur = draft_ctx_len;
        int64_t drop = std::max<int64_t>(0, cur + n - draft_window_eff);
        if (drop > cur) drop = cur;
        const int64_t kept = cur - drop;
        const int64_t capacity = draft_window_eff - kept;
        const int64_t skip = (n > capacity) ? (n - capacity) : 0;
        drop_out = drop;
        new_len_out = kept + (n - skip);
        rope_pos.assign(static_cast<size_t>(n), 0);
        slots.assign(static_cast<size_t>(n), -1);
        for (int64_t r = 0; r < n; ++r) {
            rope_pos[static_cast<size_t>(r)] = static_cast<int32_t>(abs_start + r);
            slots[static_cast<size_t>(r)] = (r < skip) ? -1 : static_cast<int32_t>(kept + (r - skip));
        }
    }

    void advance_draft_start(int64_t abs_start, int64_t n, int64_t old_cur, int64_t drop) {
        if (old_cur == 0 || drop == old_cur) {
            const int64_t skip = (n > draft_window_eff) ? (n - draft_window_eff) : 0;
            draft_kv_start_pos = abs_start + skip;
        } else if (drop > 0) {
            draft_kv_start_pos += drop;
        }
    }

    HybridArch hybrid_arch() const {
        if (use_dory2) return HybridArch::Dory2;
        if (use_lfm2_moe) return HybridArch::Lfm2Moe;
        if (use_lfm3) return HybridArch::Lfm3;
        if (use_inkling) return HybridArch::Inkling;
        if (use_zaya) return HybridArch::Zaya;
        return HybridArch::Generic;
    }

    bool is_hybrid_model() const {
        return use_dory2 || use_lfm2_moe || use_lfm3 || use_inkling || use_zaya;
    }

    std::vector<StateBlobDesc> collect_target_state_spans() const {
        std::vector<StateBlobDesc> out;
        if (use_dory2) {
            if (dory2_rt.gdp_slab && dory2_rt.gdp_bytes > 0) out.push_back({dory2_rt.gdp_slab, dory2_rt.gdp_bytes, 1u});
            if (dory2_rt.conv_slab && dory2_rt.conv_bytes > 0) out.push_back({dory2_rt.conv_slab, dory2_rt.conv_bytes, 2u});
        } else if (use_lfm3 || use_lfm2_moe) {
            if (lfm3_conv_slab && lfm3_conv_bytes > 0) out.push_back({lfm3_conv_slab, lfm3_conv_bytes, 10u});
        } else if (use_zaya) {
            if (d_zaya_state_conv && zaya_state_conv_bytes > 0) out.push_back({d_zaya_state_conv, zaya_state_conv_bytes, 20u});
            if (d_zaya_state_v && zaya_state_v_bytes > 0) out.push_back({d_zaya_state_v, zaya_state_v_bytes, 21u});
        } else if (use_inkling) {
            const int64_t kv_row = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;
            const int64_t cdims[4] = {kv_row, kv_row, static_cast<int64_t>(cfg.hidden_size), static_cast<int64_t>(cfg.hidden_size)};
            for (size_t i = 0; i < inkling_conv.size(); ++i) {
                const size_t cb = 16u * static_cast<size_t>(cdims[i % 4u]) * sizeof(float);
                if (inkling_conv[i] && cb > 0) out.push_back({inkling_conv[i], cb, 100u + static_cast<uint32_t>(i)});
            }
            const size_t elem_sz = use_inkling_kv_i8 ? sizeof(int8_t) : sizeof(uint16_t);
            const int64_t full_cap = static_cast<int64_t>(kv_seq_cap);
            for (size_t slot = 0; slot < inkling_kv_caps.size(); ++slot) {
                const int64_t cap = inkling_kv_caps[slot];
                if (cap >= full_cap) continue; // Global KV slots are flat [0..max_seq) and never ring-overwrite.
                const size_t kv_bytes = static_cast<size_t>(cap) * static_cast<size_t>(kv_row) * elem_sz;
                const uint32_t base_tag = 10000u + static_cast<uint32_t>(slot) * 4u;
                out.push_back({inkling_kv_k[slot], kv_bytes, base_tag + 0u});
                out.push_back({inkling_kv_v[slot], kv_bytes, base_tag + 1u});
                if (use_inkling_kv_i8) {
                    const size_t ks_bytes = static_cast<size_t>(cap) * static_cast<size_t>(cfg.num_key_value_heads) * 4u * sizeof(uint16_t);
                    out.push_back({inkling_kv_ks[slot], ks_bytes, base_tag + 2u});
                    out.push_back({inkling_kv_vs[slot], ks_bytes, base_tag + 3u});
                }
            }
        }
        return out;
    }

    std::vector<StateBlobDesc> collect_draft_state_spans(bool run_d2_draft) const {
        std::vector<StateBlobDesc> out;
        if (run_d2_draft && use_dory2_loop_draft) {
            if (dory2_draft_rt.gdp_slab && dory2_draft_rt.gdp_bytes > 0) out.push_back({dory2_draft_rt.gdp_slab, dory2_draft_rt.gdp_bytes, 1u});
            if (dory2_draft_rt.conv_slab && dory2_draft_rt.conv_bytes > 0) out.push_back({dory2_draft_rt.conv_slab, dory2_draft_rt.conv_bytes, 2u});
        }
        return out;
    }

    DiskPrefixMeta build_disk_prefix_meta(bool run_d2_draft, bool run_dflash2, bool run_companion) const {
        DiskPrefixMeta m;
        m.arch = hybrid_arch();
        m.kv_layers = kv.config().num_layers;
        m.kv_dtype = kv.config().dtype;
        m.num_loops = use_dory2 ? dory2_rt.num_loops : 0u;
        m.last_loop_kv = use_dory2 ? dory2_rt.last_loop_kv : false;
        m.sliding_window_size = cfg.sliding_window_size;
        m.conv_cache_size = cfg.conv_cache_size;
        m.has_d2_draft = run_d2_draft && use_dory2_loop_draft;
        m.d2_draft_loops = m.has_d2_draft ? d2_draft_loops : 0u;
        m.d2_draft_last_loop_kv = m.has_d2_draft ? dory2_draft_rt.last_loop_kv : false;
        m.has_dflash2 = run_dflash2;
        m.has_dflare = run_companion && dcfg.dflare && (d_dflare_ctx_row != nullptr);
        m.has_companion = run_companion;
        m.inkling_kv_i8 = use_inkling && use_inkling_kv_i8;
        m.d2_draft_kv = m.has_d2_draft ? &dory2_draft_kv : nullptr;
        m.d2_draft_kv_mut = m.has_d2_draft ? const_cast<KvCache*>(&dory2_draft_kv) : nullptr;
        if (use_inkling) {
            m.ink_k = &inkling_kv_k;
            m.ink_v = &inkling_kv_v;
            m.ink_ks = use_inkling_kv_i8 ? &inkling_kv_ks : nullptr;
            m.ink_vs = use_inkling_kv_i8 ? &inkling_kv_vs : nullptr;
            m.ink_caps = &inkling_kv_caps;
            m.ink_kv_seq_cap = static_cast<int64_t>(kv_seq_cap);
        }
        m.target_state = collect_target_state_spans();
        m.draft_state = collect_draft_state_spans(run_d2_draft);
        if (m.has_dflare) {
            m.dflare_ctx_state = {d_dflare_ctx_row, static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t), 1u};
        }
        return m;
    }

    static bool copy_spans_d2h(const std::vector<StateBlobDesc>& spans,
                               std::vector<std::vector<uint8_t>>& out, hipStream_t st) {
        out.clear();
        out.reserve(spans.size());
        if (spans.empty()) return true;
        if (hipStreamSynchronize(st) != hipSuccess) return false;
        for (const auto& sp : spans) {
            std::vector<uint8_t> buf(sp.bytes);
            if (sp.bytes > 0u && hipMemcpy(buf.data(), sp.dev_ptr, sp.bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
            out.push_back(std::move(buf));
        }
        return true;
    }

    static bool copy_spans_h2d(const std::vector<StateBlobDesc>& spans,
                               const std::vector<std::vector<uint8_t>>& in, hipStream_t st) {
        if (spans.size() != in.size()) return false;
        for (size_t i = 0; i < spans.size(); ++i) {
            if (spans[i].bytes != in[i].size()) return false;
            if (spans[i].bytes > 0u &&
                hipMemcpyAsync(spans[i].dev_ptr, in[i].data(), spans[i].bytes,
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                return false;
            }
        }
        return true;
    }

    void trim_hybrid_ckpts_after(size_t max_len) {
        hybrid_ckpts.erase(
            std::remove_if(hybrid_ckpts.begin(), hybrid_ckpts.end(),
                           [max_len](const HybridPrefixCheckpoint& c) { return c.token_len > max_len; }),
            hybrid_ckpts.end());
    }

    void store_hybrid_ckpt(HybridPrefixCheckpoint ckpt) {
        if (ckpt.token_len == 0) return;
        for (auto& existing : hybrid_ckpts) {
            if (existing.token_len == ckpt.token_len) {
                if (!ckpt.pinned_earliest) ckpt.pinned_earliest = existing.pinned_earliest;
                existing = std::move(ckpt);
                return;
            }
        }
        hybrid_ckpts.push_back(std::move(ckpt));
        std::sort(hybrid_ckpts.begin(), hybrid_ckpts.end(),
                  [](const HybridPrefixCheckpoint& a, const HybridPrefixCheckpoint& b) {
                      return a.token_len < b.token_len;
                  });
        constexpr size_t kMaxCkpts = 4u;
        constexpr size_t kMaxHostBytes = 512ull * 1024ull * 1024ull;
        auto total_mem = [&]() -> size_t {
            size_t tot = 0;
            for (const auto& c : hybrid_ckpts) tot += c.total_bytes();
            return tot;
        };
        while (hybrid_ckpts.size() > 1u &&
               (hybrid_ckpts.size() > kMaxCkpts || total_mem() > kMaxHostBytes)) {
            size_t victim = 0u;
            if (hybrid_ckpts.front().pinned_earliest && hybrid_ckpts.size() > 2u) {
                victim = 1u;
            }
            hybrid_ckpts.erase(hybrid_ckpts.begin() + static_cast<ptrdiff_t>(victim));
        }
    }

    bool save_hybrid_checkpoint_at(size_t token_len, bool pin_earliest,
                                   bool run_d2_draft, bool has_dflare_ctx) {
        if (!is_hybrid_model() || token_len == 0) return false;
        HybridPrefixCheckpoint ck;
        ck.token_len = token_len;
        ck.pinned_earliest = pin_earliest;
        ck.arch = hybrid_arch();
        ck.kv_layers = kv.config().num_layers;
        ck.kv_dtype = kv.config().dtype;
        ck.num_loops = use_dory2 ? dory2_rt.num_loops : 0u;
        ck.last_loop_kv = use_dory2 ? dory2_rt.last_loop_kv : false;
        ck.has_d2_draft = run_d2_draft && use_dory2_loop_draft;
        ck.d2_draft_loops = ck.has_d2_draft ? d2_draft_loops : 0u;
        ck.has_dflare_ctx = has_dflare_ctx && (d_dflare_ctx_row != nullptr);
        if (!copy_spans_d2h(collect_target_state_spans(), ck.target_blobs, stream)) return false;
        if (ck.has_d2_draft) {
            if (!copy_spans_d2h(collect_draft_state_spans(true), ck.draft_blobs, stream)) return false;
        }
        if (ck.has_dflare_ctx) {
            const size_t hb = static_cast<size_t>(dcfg.hidden_size) * sizeof(uint16_t);
            ck.dflare_ctx_blob.resize(hb);
            if (hipMemcpy(ck.dflare_ctx_blob.data(), d_dflare_ctx_row, hb, hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
        }
        store_hybrid_ckpt(std::move(ck));
        return true;
    }

    // ---- Muse Glimmer hybrid SWA prefix reuse -------------------------------
    // Single-conversation live reuse: the live KV always has valid global rows
    // [0..cached_kv_tokens), while ring rows are only valid for the last
    // (ring_cap - sliding_window) tokens written after a prefix boundary, since
    // decode keeps advancing the ring. At caller-hinted boundaries we snapshot
    // the ring layers to host RAM so a later turn can resume exactly there.

    bool muse_cache_enabled() const { return use_muse && !use_draft; }

    std::vector<StateBlobDesc> collect_muse_ring_spans() const {
        std::vector<StateBlobDesc> out;
        if (!use_muse) return out;
        const KvCacheConfig& kcfg = kv.config();
        const size_t elem = kv.is_int8() ? 1u : dtype_size_bytes(kcfg.dtype);
        for (uint32_t l = 0; l < kcfg.num_layers; ++l) {
            if (!kv.layer_is_ring(l)) continue;
            const uint32_t cap = kv.layer_capacity(l);
            const size_t dbytes = static_cast<size_t>(cap) * kcfg.num_kv_heads *
                                  kcfg.head_dim * elem;
            const size_t sbytes = kv.is_int8()
                ? static_cast<size_t>(cap) * kcfg.num_kv_heads * 4u * sizeof(uint16_t) : 0u;
            out.push_back({kv.layer_k(l), dbytes, 1000u + l * 4u + 0u});
            out.push_back({kv.layer_v(l), dbytes, 1000u + l * 4u + 1u});
            if (kv.is_int8()) {
                out.push_back({kv.layer_k_scale(l), sbytes, 1000u + l * 4u + 2u});
                out.push_back({kv.layer_v_scale(l), sbytes, 1000u + l * 4u + 3u});
            }
        }
        return out;
    }

    static bool blobs_match_spans(const std::vector<StateBlobDesc>& spans,
                                  const std::vector<std::vector<uint8_t>>& blobs) {
        if (spans.size() != blobs.size()) return false;
        for (size_t i = 0; i < spans.size(); ++i) {
            if (spans[i].bytes != blobs[i].size()) return false;
        }
        return true;
    }

    void store_muse_ckpt(MusePrefixCheckpoint ckpt) {
        if (ckpt.token_len == 0) return;
        for (auto& existing : muse_ckpts) {
            if (existing.token_len == ckpt.token_len) {
                if (!ckpt.pinned_earliest) ckpt.pinned_earliest = existing.pinned_earliest;
                existing = std::move(ckpt);
                return;
            }
        }
        muse_ckpts.push_back(std::move(ckpt));
        std::sort(muse_ckpts.begin(), muse_ckpts.end(),
                  [](const MusePrefixCheckpoint& a, const MusePrefixCheckpoint& b) {
                      return a.token_len < b.token_len;
                  });
        constexpr size_t kMaxCkpts = 4u;
        constexpr size_t kMaxHostBytes = 512ull * 1024ull * 1024ull;
        auto total_mem = [&]() -> size_t {
            size_t tot = 0;
            for (const auto& c : muse_ckpts) tot += c.total_bytes();
            return tot;
        };
        while (muse_ckpts.size() > 1u &&
               (muse_ckpts.size() > kMaxCkpts || total_mem() > kMaxHostBytes)) {
            size_t victim = 0u;
            if (muse_ckpts.front().pinned_earliest && muse_ckpts.size() > 2u) {
                victim = 1u;
            }
            muse_ckpts.erase(muse_ckpts.begin() + static_cast<ptrdiff_t>(victim));
        }
    }

    bool save_muse_checkpoint_at(size_t token_len, bool pin_earliest) {
        if (!muse_cache_enabled() || token_len == 0) return false;
        for (auto& existing : muse_ckpts) {
            if (existing.token_len == token_len) {
                if (pin_earliest) existing.pinned_earliest = true;
                return true;
            }
        }
        const auto spans = collect_muse_ring_spans();
        if (spans.empty()) return false; // No ring layers => live reuse is always valid.
        MusePrefixCheckpoint ck;
        ck.token_len = token_len;
        ck.pinned_earliest = pin_earliest;
        ck.kv_layers = kv.config().num_layers;
        ck.kv_dtype = kv.config().dtype;
        for (uint32_t l = 0; l < kv.config().num_layers; ++l) {
            if (kv.layer_is_ring(l)) {
                ck.ring_cap = kv.layer_capacity(l);
                break;
            }
        }
        if (!copy_spans_d2h(spans, ck.ring_blobs, stream)) return false;
        store_muse_ckpt(std::move(ck));
        return true;
    }

    // True when the live VRAM KV can be resumed at token position `lcp` without
    // restoring any ring rows: either the ring has not wrapped yet, or every
    // window row needed by position `lcp` is still resident in the ring.
    bool muse_live_resume_valid(size_t lcp) const {
        const size_t total = cached_kv_tokens.size();
        if (lcp > total) return false;
        const uint32_t sw = cfg.sliding_window_size;
        for (uint32_t l = 0; l < kv.config().num_layers; ++l) {
            if (!kv.layer_is_ring(l)) continue;
            const uint32_t cap = kv.layer_capacity(l);
            if (total <= cap) continue; // Nothing has wrapped/overwritten yet.
            if (cap < sw) return false;
            if (total - lcp > static_cast<size_t>(cap - sw)) return false;
        }
        return true;
    }

    static bool copy_kv_to_host_planes(const KvCache& kvc, uint32_t rows,
                                       std::vector<ParkedKvPlane>& out, hipStream_t st) {
        out.clear();
        if (rows == 0) return true;
        if (hipStreamSynchronize(st) != hipSuccess) return false;
        const size_t elem = kvc.is_int8() ? 1u : dtype_size_bytes(kvc.config().dtype);
        const size_t row_b = static_cast<size_t>(kvc.config().num_kv_heads) *
                             static_cast<size_t>(kvc.config().head_dim) * elem;
        const size_t sc_row_b = kvc.is_int8()
            ? static_cast<size_t>(kvc.config().num_kv_heads) * 4u * sizeof(uint16_t) : 0u;
        const size_t dbytes = static_cast<size_t>(rows) * row_b;
        const size_t sbytes = static_cast<size_t>(rows) * sc_row_b;
        out.resize(kvc.config().num_layers);
        for (uint32_t l = 0; l < kvc.config().num_layers; ++l) {
            auto& pl = out[l];
            pl.row_bytes = row_b;
            pl.scale_row_bytes = sc_row_b;
            pl.k.resize(dbytes);
            pl.v.resize(dbytes);
            if (hipMemcpy(pl.k.data(), kvc.layer_k(l), dbytes, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(pl.v.data(), kvc.layer_v(l), dbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                out.clear();
                return false;
            }
            if (sbytes > 0u) {
                pl.ks.resize(sbytes);
                pl.vs.resize(sbytes);
                if (hipMemcpy(pl.ks.data(), kvc.layer_k_scale(l), sbytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(pl.vs.data(), kvc.layer_v_scale(l), sbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    out.clear();
                    return false;
                }
            }
        }
        return true;
    }

    static bool copy_kv_from_host_planes(KvCache& kvc, uint32_t rows,
                                         const std::vector<ParkedKvPlane>& in, hipStream_t st) {
        if (rows == 0) return true;
        if (in.size() != kvc.config().num_layers) return false;
        for (uint32_t l = 0; l < kvc.config().num_layers; ++l) {
            const auto& pl = in[l];
            const size_t dbytes = static_cast<size_t>(rows) * pl.row_bytes;
            const size_t sbytes = static_cast<size_t>(rows) * pl.scale_row_bytes;
            if (dbytes > pl.k.size() || dbytes > pl.v.size()) return false;
            if (hipMemcpyAsync(kvc.layer_k(l), pl.k.data(), dbytes, hipMemcpyHostToDevice, st) != hipSuccess ||
                hipMemcpyAsync(kvc.layer_v(l), pl.v.data(), dbytes, hipMemcpyHostToDevice, st) != hipSuccess) {
                return false;
            }
            if (sbytes > 0u) {
                if (sbytes > pl.ks.size() || sbytes > pl.vs.size()) return false;
                if (hipMemcpyAsync(kvc.layer_k_scale(l), pl.ks.data(), sbytes, hipMemcpyHostToDevice, st) != hipSuccess ||
                    hipMemcpyAsync(kvc.layer_v_scale(l), pl.vs.data(), sbytes, hipMemcpyHostToDevice, st) != hipSuccess) {
                    return false;
                }
            }
        }
        return true;
    }

    bool copy_ink_global_to_host_planes(uint32_t rows, std::vector<ParkedKvPlane>& out) const {
        out.clear();
        if (rows == 0) return true;
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
        const size_t elem = use_inkling_kv_i8 ? 1u : sizeof(uint16_t);
        const size_t row_b = static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * elem;
        const size_t sc_row_b = use_inkling_kv_i8
            ? static_cast<size_t>(cfg.num_key_value_heads) * 4u * sizeof(uint16_t) : 0u;
        const int64_t full_cap = static_cast<int64_t>(kv_seq_cap);
        for (size_t slot = 0; slot < inkling_kv_caps.size(); ++slot) {
            if (inkling_kv_caps[slot] < full_cap) continue; // Local sliding slots live in checkpoint state blobs.
            ParkedKvPlane pl;
            pl.row_bytes = row_b;
            pl.scale_row_bytes = sc_row_b;
            const size_t dbytes = static_cast<size_t>(rows) * row_b;
            const size_t sbytes = static_cast<size_t>(rows) * sc_row_b;
            pl.k.resize(dbytes);
            pl.v.resize(dbytes);
            if (hipMemcpy(pl.k.data(), inkling_kv_k[slot], dbytes, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(pl.v.data(), inkling_kv_v[slot], dbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                out.clear();
                return false;
            }
            if (sbytes > 0u) {
                pl.ks.resize(sbytes);
                pl.vs.resize(sbytes);
                if (hipMemcpy(pl.ks.data(), inkling_kv_ks[slot], sbytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(pl.vs.data(), inkling_kv_vs[slot], sbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    out.clear();
                    return false;
                }
            }
            out.push_back(std::move(pl));
        }
        return true;
    }

    bool copy_ink_global_from_host_planes(uint32_t rows, const std::vector<ParkedKvPlane>& in) const {
        if (rows == 0) return true;
        const int64_t full_cap = static_cast<int64_t>(kv_seq_cap);
        size_t gi = 0;
        for (size_t slot = 0; slot < inkling_kv_caps.size(); ++slot) {
            if (inkling_kv_caps[slot] < full_cap) continue;
            if (gi >= in.size()) return false;
            const auto& pl = in[gi++];
            const size_t dbytes = static_cast<size_t>(rows) * pl.row_bytes;
            const size_t sbytes = static_cast<size_t>(rows) * pl.scale_row_bytes;
            if (dbytes > pl.k.size() || dbytes > pl.v.size()) return false;
            if (hipMemcpyAsync(inkling_kv_k[slot], pl.k.data(), dbytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(inkling_kv_v[slot], pl.v.data(), dbytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (sbytes > 0u) {
                if (sbytes > pl.ks.size() || sbytes > pl.vs.size()) return false;
                if (hipMemcpyAsync(inkling_kv_ks[slot], pl.ks.data(), sbytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(inkling_kv_vs[slot], pl.vs.data(), sbytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return false;
                }
            }
        }
        return gi == in.size();
    }

    static const HybridPrefixCheckpoint* find_ckpt_in_list(
        const std::vector<HybridPrefixCheckpoint>& list,
        HybridArch arch, uint32_t kv_layers, DType kv_dtype,
        bool is_dory2, uint32_t num_loops, bool last_loop_kv,
        size_t max_len, bool need_d2_draft, uint32_t d2_loops,
        bool need_dflare_ctx) {
        for (auto it = list.rbegin(); it != list.rend(); ++it) {
            if (it->token_len == 0 || it->token_len > max_len) continue;
            if (it->arch != arch || it->kv_layers != kv_layers || it->kv_dtype != kv_dtype) continue;
            if (is_dory2 && (it->num_loops != num_loops || it->last_loop_kv != last_loop_kv)) continue;
            if (need_d2_draft && (!it->has_d2_draft || it->d2_draft_loops != d2_loops)) continue;
            if (need_dflare_ctx && !it->has_dflare_ctx) continue;
            return &(*it);
        }
        return nullptr;
    }

    bool slot_matches_config(const ParkedPrefixSlot& sl, bool need_d2_draft,
                             bool need_dflash2, bool need_companion) const {
        if (sl.arch != hybrid_arch() || sl.kv_layers != kv.config().num_layers ||
            sl.kv_dtype != kv.config().dtype) return false;
        if (use_dory2 && (sl.num_loops != dory2_rt.num_loops ||
                          sl.last_loop_kv != dory2_rt.last_loop_kv)) return false;
        if (need_d2_draft && (!sl.has_d2_draft || sl.d2_draft_loops != d2_draft_loops)) return false;
        if (need_dflash2 && !sl.has_dflash2) return false;
        if (need_companion && !sl.has_companion) return false;
        return true;
    }

    bool park_live_conversation(bool run_d2_draft, bool run_dflash2, bool run_companion) {
        if (use_muse) return false;
        if (parked_budget_bytes == 0 || cached_kv_tokens.size() < 32u) return false;
        const bool is_hyb = is_hybrid_model();
        size_t park_len = cached_kv_tokens.size();
        const HybridPrefixCheckpoint* top_ck = nullptr;
        if (is_hyb) {
            top_ck = find_hybrid_ckpt(cached_kv_tokens.size(), run_d2_draft, false);
            if (!top_ck || top_ck->token_len < 32u) return false;
            park_len = top_ck->token_len;
        }

        ParkedPrefixSlot sl;
        sl.tokens.assign(cached_kv_tokens.begin(), cached_kv_tokens.begin() + static_cast<ptrdiff_t>(park_len));
        sl.last_used_seq = ++parked_lru_seq;
        sl.arch = hybrid_arch();
        sl.kv_layers = kv.config().num_layers;
        sl.kv_dtype = kv.config().dtype;
        sl.num_loops = use_dory2 ? dory2_rt.num_loops : 0u;
        sl.last_loop_kv = use_dory2 ? dory2_rt.last_loop_kv : false;
        sl.has_d2_draft = run_d2_draft && use_dory2_loop_draft;
        sl.d2_draft_loops = sl.has_d2_draft ? d2_draft_loops : 0u;
        sl.has_dflash2 = run_dflash2;
        sl.has_companion = run_companion;
        sl.has_dflare_ctx = run_companion && dcfg.dflare && (d_dflare_ctx_row != nullptr);

        if (is_hyb) {
            // Keep up to 3 checkpoints: top_ck, plus largest < park_len (history), plus earliest pinned (system).
            for (const auto& ck : hybrid_ckpts) {
                if (ck.token_len == top_ck->token_len) {
                    sl.ckpts.push_back(ck);
                    break;
                }
            }
            const HybridPrefixCheckpoint* hist_ck = nullptr;
            const HybridPrefixCheckpoint* pin_ck = nullptr;
            for (const auto& ck : hybrid_ckpts) {
                if (ck.token_len == 0 || ck.token_len >= park_len) continue;
                if (sl.has_d2_draft && (!ck.has_d2_draft || ck.d2_draft_loops != sl.d2_draft_loops)) continue;
                if (ck.pinned_earliest && !pin_ck) pin_ck = &ck;
                hist_ck = &ck;
            }
            if (hist_ck && (!pin_ck || hist_ck->token_len != pin_ck->token_len)) {
                sl.ckpts.push_back(*hist_ck);
            }
            if (pin_ck) sl.ckpts.push_back(*pin_ck);
            std::sort(sl.ckpts.begin(), sl.ckpts.end(),
                      [](const HybridPrefixCheckpoint& a, const HybridPrefixCheckpoint& b) {
                          return a.token_len < b.token_len;
                      });
        }

        // Copy KV rows [0..park_len).
        const uint32_t rows = static_cast<uint32_t>(park_len);
        if (use_inkling) {
            if (!copy_ink_global_to_host_planes(rows, sl.target_kv)) return false;
        } else {
            if (!copy_kv_to_host_planes(kv, rows, sl.target_kv, stream)) return false;
        }
        if (sl.has_d2_draft) {
            if (!copy_kv_to_host_planes(dory2_draft_kv, rows, sl.draft_kv, stream)) return false;
        } else if (sl.has_dflash2) {
            if (!copy_kv_to_host_planes(draft_kv, rows, sl.draft_kv, stream)) return false;
        } else if (sl.has_companion && draft_kv_valid && draft_ctx_len > 0 &&
                   static_cast<int64_t>(park_len) > draft_kv_start_pos &&
                   static_cast<int64_t>(park_len) <= draft_kv_start_pos + draft_ctx_len) {
            const uint32_t d_rows = static_cast<uint32_t>(static_cast<int64_t>(park_len) - draft_kv_start_pos);
            if (!copy_kv_to_host_planes(draft_kv, d_rows, sl.draft_kv, stream)) return false;
            sl.draft_ctx_len = static_cast<int64_t>(d_rows);
            sl.draft_kv_start_pos = draft_kv_start_pos;
            sl.draft_kv_valid = true;
        }

        const size_t sl_bytes = sl.total_bytes();
        if (sl_bytes > parked_budget_bytes) return false;

        // Replace any existing slot that is an exact match or strict prefix of the outgoing conversation.
        parked_slots.erase(
            std::remove_if(parked_slots.begin(), parked_slots.end(),
                           [&](const ParkedPrefixSlot& ex) {
                               if (!slot_matches_config(ex, sl.has_d2_draft, sl.has_dflash2, sl.has_companion)) return false;
                               if (ex.tokens.size() > sl.tokens.size()) return false;
                               return std::equal(ex.tokens.begin(), ex.tokens.end(), sl.tokens.begin());
                           }),
            parked_slots.end());

        parked_slots.push_back(std::move(sl));
        constexpr size_t kMaxParkedSlots = 8u;
        auto total_mem = [&]() -> size_t {
            size_t tot = 0;
            for (const auto& s : parked_slots) tot += s.total_bytes();
            return tot;
        };
        while (parked_slots.size() > 1u &&
               (parked_slots.size() > kMaxParkedSlots || total_mem() > parked_budget_bytes)) {
            auto victim = std::min_element(parked_slots.begin(), parked_slots.end(),
                                           [](const ParkedPrefixSlot& a, const ParkedPrefixSlot& b) {
                                               return a.last_used_seq < b.last_used_seq;
                                           });
            parked_slots.erase(victim);
        }
        return true;
    }

    int find_best_parked_slot(const std::vector<int32_t>& prompt_ids,
                              bool need_d2_draft, bool need_dflash2, bool need_companion,
                              int64_t prompt_tail_start,
                              size_t& out_hit_len, bool& out_draft_hit) const {
        out_hit_len = 0;
        out_draft_hit = false;
        int best_idx = -1;
        uint64_t best_seq = 0;
        const bool is_hyb = is_hybrid_model();
        const bool need_df_ctx = need_companion && dcfg.dflare && (d_dflare_ctx_row != nullptr);
        for (size_t i = 0; i < parked_slots.size(); ++i) {
            const auto& sl = parked_slots[i];
            if (!slot_matches_config(sl, need_d2_draft, need_dflash2, need_companion)) continue;
            size_t lcp = longest_common_prefix(sl.tokens, prompt_ids);
            if (lcp >= prompt_ids.size()) lcp = prompt_ids.size() - 1;
            if (lcp == 0) continue;
            size_t cand_len = 0;
            bool cand_dhit = false;
            if (is_hyb) {
                const HybridPrefixCheckpoint* ck = find_ckpt_in_list(
                    sl.ckpts, sl.arch, sl.kv_layers, sl.kv_dtype,
                    use_dory2, sl.num_loops, sl.last_loop_kv,
                    lcp, need_d2_draft, sl.d2_draft_loops, false);
                if (ck && need_companion) {
                    const size_t L = ck->token_len;
                    const bool in_dwin =
                        sl.draft_kv_valid &&
                        static_cast<int64_t>(L) > sl.draft_kv_start_pos &&
                        static_cast<int64_t>(L) <= sl.draft_kv_start_pos + sl.draft_ctx_len &&
                        (!need_df_ctx || ck->has_dflare_ctx);
                    if (in_dwin) {
                        cand_dhit = true;
                    } else if (static_cast<int64_t>(L) > prompt_tail_start) {
                        ck = find_ckpt_in_list(
                            sl.ckpts, sl.arch, sl.kv_layers, sl.kv_dtype,
                            use_dory2, sl.num_loops, sl.last_loop_kv,
                            static_cast<size_t>(prompt_tail_start), need_d2_draft, sl.d2_draft_loops, false);
                    }
                }
                if (ck) cand_len = ck->token_len;
            } else {
                cand_len = lcp;
                if (need_companion) {
                    const bool in_dwin =
                        sl.draft_kv_valid &&
                        static_cast<int64_t>(cand_len) > sl.draft_kv_start_pos &&
                        static_cast<int64_t>(cand_len) <= sl.draft_kv_start_pos + sl.draft_ctx_len;
                    if (in_dwin) {
                        cand_dhit = true;
                    } else if (static_cast<int64_t>(cand_len) > prompt_tail_start) {
                        cand_len = static_cast<size_t>(prompt_tail_start);
                    }
                }
            }
            if (cand_len > out_hit_len || (cand_len > 0 && cand_len == out_hit_len && sl.last_used_seq > best_seq)) {
                out_hit_len = cand_len;
                out_draft_hit = cand_dhit;
                best_idx = static_cast<int>(i);
                best_seq = sl.last_used_seq;
            }
        }
        return best_idx;
    }

    const HybridPrefixCheckpoint* find_hybrid_ckpt(size_t max_len, bool need_d2_draft,
                                                   bool need_dflare_ctx) const {
        return find_ckpt_in_list(
            hybrid_ckpts, hybrid_arch(), kv.config().num_layers, kv.config().dtype,
            use_dory2, use_dory2 ? dory2_rt.num_loops : 0u,
            use_dory2 ? dory2_rt.last_loop_kv : false,
            max_len, need_d2_draft, d2_draft_loops, need_dflare_ctx);
    }

    void clear_prefix_cache_unlocked() {
        cached_kv_tokens.clear();
        hybrid_ckpts.clear();
        muse_ckpts.clear();
        draft_ctx_len = 0;
        draft_kv_start_pos = 0;
        draft_kv_valid = false;
    }
};

LoomEngine::LoomEngine() : impl_(std::make_unique<Impl>()) {}
LoomEngine::~LoomEngine() = default;

Status LoomEngine::create(const EngineConfig& cfg_in, std::unique_ptr<LoomEngine>& out) {
    if (cfg_in.model_path.empty()) {
        return Status::error(StatusCode::InvalidArg, "EngineConfig.model_path is empty");
    }
    std::unique_ptr<LoomEngine> eng(new LoomEngine());
    Impl& s = *eng->impl_;
    s.eng_cfg = cfg_in;
    s.eng_cfg.max_seq = std::max<uint32_t>(64u, s.eng_cfg.max_seq);
    if (const char* env_ram = std::getenv("LOOM_PREFIX_CACHE_RAM_MB"); env_ram && env_ram[0]) {
        const long mb = std::strtol(env_ram, nullptr, 10);
        s.parked_budget_bytes = (mb > 0) ? (static_cast<size_t>(mb) * 1024ull * 1024ull) : 0ull;
    }
    s.chunk_size = s.eng_cfg.chunk_size;

    s.dev_idx = select_hip_device(s.eng_cfg.target_arch, s.eng_cfg.device_index, s.dev_name, s.dev_arch);
    if (s.dev_idx < 0 || hipSetDevice(s.dev_idx) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "failed selecting HIP device for arch " + s.eng_cfg.target_arch);
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    if (std::filesystem::is_regular_file(s.eng_cfg.model_path)) {
        s.loom_weights = std::make_unique<LoomContainer>();
        if (s.eng_cfg.expert_cache_gb > 0.0 || s.eng_cfg.offload_embeddings) {
            LoomContainer peek;
            if (Status st = LoomContainer::open_file(s.eng_cfg.model_path, peek); !st) return st;
            const bool is_ink = (peek.meta_string("model.arch", "") == "inkling2_loop");
            const bool is_muse = (peek.meta_string("model.arch", "") == "muse_glimmer");
            const bool use_tier_load = (s.eng_cfg.expert_cache_gb > 0.0);
            const uint32_t nvfp4_end = static_cast<uint32_t>(peek.meta_u64("model.nvfp4_layer_end", 0));
            const bool want_pin_embed = s.eng_cfg.offload_embeddings || (is_ink && use_tier_load);
            const std::string emb_name = is_ink ? "model.llm.embed.weight"
                                                : (is_muse ? "model.language_model.embed_tokens.weight"
                                                           : "model.embed_tokens.weight");
            const LoomTensorEntry* emb_te = nullptr;
            bool has_sep_lm_head = is_ink;
            if (want_pin_embed) {
                for (const auto& te : peek.tensor_entries()) {
                    if (te.name == emb_name) emb_te = &te;
                    else if (!is_ink && te.name == "lm_head.weight") has_sep_lm_head = true;
                }
            }
            bool pin_embed = want_pin_embed && emb_te &&
                             emb_te->dtype == DType::BF16 && emb_te->rank == 2 &&
                             emb_te->dims[0] > 0 && emb_te->dims[1] > 0 &&
                             emb_te->byte_size == static_cast<uint64_t>(emb_te->dims[0]) *
                                                      static_cast<uint64_t>(emb_te->dims[1]) * 2u;
            if (pin_embed && !has_sep_lm_head) {
                std::fprintf(stderr, "[embed_pin] skipping %s: tied with lm_head (no separate lm_head.weight)\n",
                             emb_name.c_str());
                pin_embed = false;
            }
            std::set<std::string> shared_smooth_keep;
            if (use_tier_load && !is_ink) {
                for (const auto& te : peek.tensor_entries()) {
                    if (te.name.ends_with(".weight.smooth") && te.rank == 1) {
                        shared_smooth_keep.insert(te.name);
                    }
                }
            }
            auto skip_fn = [is_ink, use_tier_load, nvfp4_end, pin_embed, &emb_name, &shared_smooth_keep](std::string_view n) {
                if (pin_embed && n == emb_name) return true;
                if (!use_tier_load) return false;
                if (!is_ink && shared_smooth_keep.find(std::string(n)) != shared_smooth_keep.end()) return false;
                return is_ink ? ExpertTier::is_inkling_offload_tensor(n, nvfp4_end)
                              : ExpertTier::is_routed_expert_tensor(n);
            };
            if (Status st = LoomContainer::open_and_load_file_if(
                    s.eng_cfg.model_path, *s.loom_weights, skip_fn); !st) {
                return st;
            }
            if (Status st = s.loom_weights->to_model_config(s.cfg); !st) return st;
            if (pin_embed) {
                const size_t emb_bytes = static_cast<size_t>(emb_te->byte_size);
                if (hipHostMalloc(&s.h_embed_pin, emb_bytes, hipHostMallocDefault) != hipSuccess) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating pinned RAM for " + emb_name);
                }
                if (Status st = s.loom_weights->read_tensor_bytes(emb_name, s.h_embed_pin, emb_bytes); !st) {
                    return st;
                }
                s.embed_vocab = static_cast<uint64_t>(emb_te->dims[0]);
                s.embed_bytes = emb_bytes;
                std::fprintf(stderr, "[embed_pin] %s pinned to RAM: %.2f MiB (saved from VRAM)\n",
                             emb_name.c_str(), static_cast<double>(emb_bytes) / (1024.0 * 1024.0));
            }
            if (use_tier_load) {
                const bool is_lfm2_m = (peek.meta_string("model.arch", "") == "lfm2_moe");
                ExpertTierConfig tcfg;
                tcfg.cache_budget_gb = s.eng_cfg.expert_cache_gb;
                tcfg.les_k = (is_ink || is_lfm2_m) ? 0 : s.eng_cfg.les_k;
                tcfg.les_max_copy = s.eng_cfg.les_max_copy;
                tcfg.cpu_miss = s.eng_cfg.cpu_miss;
                tcfg.cpu_miss_threads = s.eng_cfg.cpu_miss_threads;
                tcfg.gpu_paging = is_ink ? ((s.eng_cfg.gpu_paging == 0 || s.eng_cfg.cpu_miss) ? 0 : 1) : s.eng_cfg.gpu_paging;
                bool ink_group_ok = false;
                if (is_ink && s.eng_cfg.chunk_size >= 16u) {
                    const uint32_t nl = static_cast<uint32_t>(peek.meta_u64("model.num_layers", peek.meta_u64("model.num_hidden_layers", 0)));
                    const uint32_t nve = static_cast<uint32_t>(peek.meta_u64("model.nvfp4_layer_end", 0));
                    const uint32_t lce = static_cast<uint32_t>(peek.meta_u64("model.loop_core_end", 0));
                    const uint32_t nb = static_cast<uint32_t>(peek.meta_u64("model.n_layers_per_attn_res_block", 6));
                    const uint32_t hs = static_cast<uint32_t>(peek.meta_u64("model.hidden_size", 0));
                    const uint32_t mi = static_cast<uint32_t>(peek.meta_u64("model.moe_intermediate_size", 0));
                    ink_group_ok = (nl > nve && nve >= lce && hs > 0 && mi > 0 &&
                                    (hs % 128u) == 0u && (mi % 128u) == 0u && ((mi * 2u) % 128u) == 0u);
                    for (uint32_t li = nve; ink_group_ok && li < nl; ++li) {
                        if (nb > 0u && (li % nb) == 0u) ink_group_ok = false;
                    }
                }
                tcfg.allocate_full_stage = ink_group_ok
                                               ? false
                                               : ((s.eng_cfg.chunk_size >= 16u) || (!is_ink && !s.eng_cfg.draft_model_path.empty()));
                s.expert_tier = std::make_unique<ExpertTier>();
                if (is_ink) {
                    size_t free_b = 0, total_b = 0;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                        const uint32_t n_loop = s.cfg.loop_core_end > s.cfg.loop_core_start
                                                    ? (s.cfg.loop_core_end - s.cfg.loop_core_start) : 0u;
                        const uint32_t n_extra = (s.cfg.loop_num_passes > 1u) ? (s.cfg.loop_num_passes - 1u) * n_loop : 0u;
                        const uint32_t n_slots = s.cfg.num_hidden_layers + n_extra;
                        const bool is_i8 = (s.eng_cfg.kv_dtype == "int8" || s.eng_cfg.kv_dtype == "i8");
                        const size_t kv_row = static_cast<size_t>(s.cfg.num_key_value_heads) * static_cast<size_t>(s.cfg.head_dim);
                        const size_t elem_sz = is_i8 ? sizeof(int8_t) : sizeof(uint16_t);
                        size_t est_kv = 0;
                        for (uint32_t slot = 0; slot < n_slots; ++slot) {
                            const uint32_t li = (slot < s.cfg.num_hidden_layers)
                                                    ? slot
                                                    : (s.cfg.loop_core_start + ((slot - s.cfg.num_hidden_layers) % n_loop));
                            const bool is_sl = s.cfg.is_inkling_local_layer(li);
                            const size_t cap = is_sl ? static_cast<size_t>(s.cfg.sliding_window_size)
                                                     : static_cast<size_t>(s.eng_cfg.max_seq);
                            est_kv += 2u * cap * kv_row * elem_sz;
                            if (is_i8) {
                                est_kv += 2u * cap * static_cast<size_t>(s.cfg.num_key_value_heads) * 4u * sizeof(uint16_t);
                            }
                        }
                        size_t headroom_b = 1920ull * 1024ull * 1024ull;
                        if (const char* hr = std::getenv("LOOM_VRAM_HEADROOM_MB")) {
                            const long mb = std::strtol(hr, nullptr, 10);
                            if (mb >= 0) headroom_b = static_cast<size_t>(mb) * 1024ull * 1024ull;
                        }
                        const size_t reserve_b = est_kv + headroom_b;
                        const size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0u;
                        const double max_gb = static_cast<double>(avail_b) / (1024.0 * 1024.0 * 1024.0);
                        if (tcfg.cache_budget_gb > max_gb) {
                            const double clamped = std::max(0.26, max_gb);
                            std::fprintf(stderr,
                                         "[expert_tier] VRAM guard: clamping expert_cache_gb %.2f -> %.2f "
                                         "(free=%.1f MiB, est_kv=%.1f MiB, headroom=%.1f MiB)\n",
                                         tcfg.cache_budget_gb, clamped,
                                         static_cast<double>(free_b) / (1024.0 * 1024.0),
                                         static_cast<double>(est_kv) / (1024.0 * 1024.0),
                                         static_cast<double>(headroom_b) / (1024.0 * 1024.0));
                            tcfg.cache_budget_gb = clamped;
                        }
                    }
                }
                if (Status st = s.expert_tier->init(*s.loom_weights, s.cfg, tcfg, nullptr); !st) return st;
            }
        } else {
            if (Status st = LoomContainer::open_and_load_file(s.eng_cfg.model_path, *s.loom_weights); !st) return st;
            if (Status st = s.loom_weights->to_model_config(s.cfg); !st) return st;
        }
        s.weights = s.loom_weights.get();
        if (!s.eng_cfg.vision_path.empty()) {
            LoomContainer vloom;
            if (Status st = LoomContainer::open_file(s.eng_cfg.vision_path, vloom); !st) return st;
            if (Status st = vloom.validate_companion(*s.loom_weights); !st) return st;
            s.has_vision = true;
            s.vision_summary = s.eng_cfg.vision_path + " (role=" + vloom.role() + ", tensors=" +
                               std::to_string(vloom.tensor_count()) + ")";
        }
        if (!s.eng_cfg.audio_path.empty()) {
            LoomContainer aloom;
            if (Status st = LoomContainer::open_file(s.eng_cfg.audio_path, aloom); !st) return st;
            if (Status st = aloom.validate_companion(*s.loom_weights); !st) return st;
            s.has_audio = true;
            s.audio_summary = s.eng_cfg.audio_path + " (role=" + aloom.role() + ", tensors=" +
                              std::to_string(aloom.tensor_count()) + ")";
        }
    } else {
        if (s.eng_cfg.expert_cache_gb > 0.0) {
            return Status::error(StatusCode::Unsupported, "--expert-cache-gb requires a .loom container file");
        }
        if (s.eng_cfg.offload_embeddings) {
            return Status::error(StatusCode::Unsupported, "--offload-embeddings requires a .loom container file");
        }
        if (Status st = ModelConfig::load_json(s.eng_cfg.model_path + "/config.json", s.cfg); !st) return st;
        s.st_weights = std::make_unique<SafetensorsLoader>();
        if (Status st = SafetensorsLoader::load_dir(s.eng_cfg.model_path, *s.st_weights); !st) return st;
        s.weights = s.st_weights.get();
    }
    if (s.cfg.dtype != DType::BF16) {
        return Status::error(StatusCode::Unsupported, "LoomEngine currently expects BF16 model dtype");
    }
    s.use_zaya = s.cfg.is_zaya();
    s.use_inkling = s.cfg.is_inkling2_loop();
    s.use_lfm3 = s.cfg.is_lfm3();
    s.use_lfm2_moe = s.cfg.is_lfm2_moe();
    s.use_dory2 = s.cfg.is_dory2();
    s.use_muse = s.cfg.is_muse_glimmer();
    const auto t_load1 = std::chrono::steady_clock::now();
    s.load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    // Tokenizer + embedded chat_template.
    if (s.loom_weights && s.loom_weights->tokenizer().present) {
        s.chat_template = s.loom_weights->tokenizer().chat_template;
        if (!s.loom_weights->tokenizer().tokenizer_payload.empty()) {
            const auto& payload = s.loom_weights->tokenizer().tokenizer_payload;
            const std::string_view js(reinterpret_cast<const char*>(payload.data()), payload.size());
            if (Status st = Tokenizer::from_json(js, s.tokenizer); st) {
                s.have_tokenizer = true;
            }
        }
    } else if (!std::filesystem::is_regular_file(s.eng_cfg.model_path)) {
        const std::string tok_path = s.eng_cfg.model_path + "/tokenizer.json";
        if (std::filesystem::is_regular_file(tok_path)) {
            if (Status st = Tokenizer::load_file(tok_path, s.tokenizer); st) {
                s.have_tokenizer = true;
            }
        }
        const std::string tpl_path = s.eng_cfg.model_path + "/chat_template.jinja";
        if (std::filesystem::is_regular_file(tpl_path)) {
            std::ifstream in(tpl_path, std::ios::binary);
            if (in) {
                s.chat_template.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            }
        }
    }
    if (s.use_muse && s.have_tokenizer) {
        // HF generation_config.json lists both <|end_of_text|> and <|eot|> as EOS;
        // older Muse .loom packs only recorded model.eos_token_ids=[200001].
        const int32_t eot_id = s.tokenizer.token_to_id("<|eot|>", -1);
        if (eot_id >= 0 &&
            std::find(s.cfg.eos_token_ids.begin(), s.cfg.eos_token_ids.end(), eot_id) == s.cfg.eos_token_ids.end()) {
            s.cfg.eos_token_ids.push_back(eot_id);
        }
    }

    // Optional Zaya single-forward diffusion self-speculation (draft heads in the
    // main checkpoint .loom; no companion model).
    if (s.use_zaya && s.loom_weights && s.loom_weights->meta_bool("draft.single_forward", false)) {
        s.sfcfg.block_size = static_cast<int64_t>(s.loom_weights->meta_u64("draft.block_size", 16));
        s.sfcfg.draft_steps = static_cast<int64_t>(s.loom_weights->meta_u64("draft.draft_steps", 7));
        s.sfcfg.markov_rank = static_cast<int64_t>(s.loom_weights->meta_u64("draft.markov_rank", 256));
        s.sfcfg.mask_token_id = static_cast<int64_t>(s.loom_weights->meta_u64("draft.mask_token_id", 4));
        s.sfcfg.temperature_scale = s.loom_weights->meta_f64("draft.temperature_scale", 0.6);
        const int64_t V = static_cast<int64_t>(s.cfg.vocab_size);
        const int64_t H = static_cast<int64_t>(s.cfg.hidden_size);
        if (s.sfcfg.block_size <= 0 || s.sfcfg.draft_steps <= 0 ||
            s.sfcfg.draft_steps + 1 > s.sfcfg.block_size ||
            s.sfcfg.markov_rank <= 0) {
            return Status::error(StatusCode::VerifyFailed, "invalid single_forward draft metadata");
        }
        if (s.eng_cfg.draft_cap >= 1) {
            if (static_cast<int64_t>(s.eng_cfg.draft_cap) > (s.sfcfg.block_size - 1) / 2) {
                return Status::error(StatusCode::InvalidArg, "draft_cap too large for single-forward block_size");
            }
            s.sfcfg.draft_steps = static_cast<int64_t>(s.eng_cfg.draft_cap);
        }
        const WeightTensor* wout = s.weights->find("diffusion_output_layer.weight");
        const WeightTensor* w1 = s.weights->find("diffusion_markov_head.w1");
        const WeightTensor* w2 = s.weights->find("diffusion_markov_head.w2");
        if (!wout || !w1 || !w2) {
            return Status::error(StatusCode::NotFound, "single_forward draft heads missing from .loom");
        }
        if (wout->desc.rank != 2 || wout->desc.dims[0] != V || wout->desc.dims[1] != H ||
            (wout->desc.dtype != DType::INT8 && wout->desc.dtype != DType::BF16)) {
            return Status::error(StatusCode::VerifyFailed, "diffusion_output_layer weight shape/dtype mismatch");
        }
        if (w1->desc.dtype != DType::BF16 || w1->desc.rank != 2 ||
            w1->desc.dims[0] != V || w1->desc.dims[1] != s.sfcfg.markov_rank) {
            return Status::error(StatusCode::VerifyFailed, "diffusion_markov_head.w1 shape/dtype mismatch");
        }
        if (w2->desc.dtype != DType::INT8 || w2->desc.rank != 2 ||
            w2->desc.dims[0] != V || w2->desc.dims[1] != s.sfcfg.markov_rank) {
            return Status::error(StatusCode::VerifyFailed, "diffusion_markov_head.w2 shape/dtype mismatch");
        }
        const LoomQuantEntry* w2qe = s.loom_weights->find_quant_for_tensor("diffusion_markov_head.w2");
        if (!w2qe || w2qe->scale_tensor.empty()) {
            return Status::error(StatusCode::VerifyFailed, "diffusion_markov_head.w2 missing QMET scales");
        }
        const WeightTensor* w2s = s.weights->find(w2qe->scale_tensor);
        if (!w2s || w2s->desc.dtype != DType::FP16 || w2s->desc.rank != 1 || w2s->desc.dims[0] != V) {
            return Status::error(StatusCode::VerifyFailed, "diffusion_markov_head.w2 scale tensor mismatch");
        }
        if (wout->desc.dtype == DType::INT8) {
            const LoomQuantEntry* qe = s.loom_weights->find_quant_for_tensor("diffusion_output_layer.weight");
            if (!qe || qe->scale_tensor.empty() || !s.weights->find(qe->scale_tensor)) {
                return Status::error(StatusCode::VerifyFailed, "diffusion_output_layer.weight missing QMET scales");
            }
        }
        s.use_sf = true;
        s.draft_info.loaded = true;
        s.draft_info.single_forward = true;
        s.draft_info.arch = "zaya-single-forward";
        s.draft_info.hidden_size = H;
        s.draft_info.block_size = s.sfcfg.block_size;
        s.draft_info.draft_steps = s.sfcfg.draft_steps;
        s.draft_info.markov_rank = s.sfcfg.markov_rank;
        s.draft_info.num_layers = 0;
        s.draft_info.num_taps = 0;
        s.draft_info.vram_bytes = 0;
    }

    // Optional DSpark / DFlare draft companion.
    if (!s.eng_cfg.draft_model_path.empty()) {
        if (s.use_zaya) {
            return Status::error(StatusCode::Unsupported, "Zaya does not support DSpark companion draft yet");
        }
        s.draft_loom = std::make_unique<LoomContainer>();
        if (Status st = LoomContainer::open_and_load_file(s.eng_cfg.draft_model_path, *s.draft_loom); !st) return st;
        if (s.loom_weights && !(s.use_inkling && s.draft_loom->meta_string("draft.arch", "") == "inkling2_loop_mtp" &&
                                s.draft_loom->meta_string("split.companion_uuid", "").empty())) {
            if (Status st = s.draft_loom->validate_companion(*s.loom_weights); !st) return st;
        }
        if (Status st = load_dspark_config(*s.draft_loom, s.dcfg); !st) return st;
        if (s.use_inkling && !s.dcfg.dflare) {
            return Status::error(StatusCode::Unsupported, "Inkling only supports DFlare (inkling2_loop_mtp) draft companions");
        }
        s.use_dflash2 = s.dcfg.dflash2;
        std::fflush(stderr);
        if (s.use_dflash2) {
            if (!s.use_lfm3 && !s.use_muse) {
                return Status::error(StatusCode::Unsupported,
                                     "DFlash2 draft companions are currently supported for LFM3 and Muse Glimmer targets only");
            }
            if (s.eng_cfg.chunk_size <= 32u || s.eng_cfg.max_seq < s.eng_cfg.chunk_size) {
                return Status::error(StatusCode::Unsupported,
                                     "DFlash2 requires chunked prefill with chunk_size > 32");
            }
            if (s.dcfg.block_size != 16) {
                return Status::error(StatusCode::Unsupported, "DFlash2 currently requires block_size=16");
            }
        }
        s.draft_weights = s.draft_loom.get();
        const bool draft_own_embed = find_weight_any(*s.draft_weights, "embed_tokens.weight") != nullptr;
        const bool draft_own_lm = find_weight_any(*s.draft_weights, "lm_head.weight") != nullptr;
        if (s.use_dflash2 && (draft_own_embed || draft_own_lm)) {
            return Status::error(StatusCode::Unsupported,
                                 "DFlash2 draft companions use the target embedding and lm_head");
        }
        if ((!draft_own_embed || !draft_own_lm) && s.dcfg.hidden_size != static_cast<int64_t>(s.cfg.hidden_size)) {
            return Status::error(StatusCode::VerifyFailed, "draft/target hidden_size mismatch without own embed+lm_head");
        }
        if (s.dcfg.draft_vocab_size != static_cast<int64_t>(s.cfg.vocab_size)) {
            return Status::error(StatusCode::VerifyFailed, "draft/target vocab_size mismatch");
        }
        uint32_t max_tap_layer = s.cfg.num_hidden_layers;
        if (s.use_inkling && s.cfg.loop_core_end > s.cfg.loop_core_start && s.cfg.loop_num_passes > 1u) {
            max_tap_layer = s.cfg.num_hidden_layers + (s.cfg.loop_num_passes - 1u) * (s.cfg.loop_core_end - s.cfg.loop_core_start) + 1u;
        }
        for (int32_t tid : s.dcfg.target_layer_ids) {
            if (tid < 0 || static_cast<uint32_t>(tid) >= max_tap_layer) {
                return Status::error(StatusCode::VerifyFailed, "draft target_layer_id out of range");
            }
        }
        s.use_draft = true;
        s.draft_info.loaded = true;
        s.draft_info.arch = s.dcfg.arch;
        s.draft_info.num_layers = s.dcfg.num_layers;
        s.draft_info.hidden_size = s.dcfg.hidden_size;
        s.draft_info.block_size = s.dcfg.block_size;
        s.draft_info.num_taps = s.dcfg.target_layer_ids.size();
        s.draft_info.markov_rank = s.dcfg.markov_rank;
        s.draft_info.dflash2 = s.dcfg.dflash2;
        s.draft_info.selector_rank = s.dcfg.selector_rank;
        s.draft_info.selector_top_k = s.dcfg.selector_top_k;
        s.use_dflash2 = s.dcfg.dflash2;
        s.draft_info.own_embed = draft_own_embed;
        s.draft_info.own_lm_head = draft_own_lm;
        s.draft_info.vram_bytes = s.draft_loom->vram_bytes();
    }

    const uint32_t spec_slack = s.use_draft ? static_cast<uint32_t>(s.dcfg.block_size + 2)
                                             : (s.use_sf ? static_cast<uint32_t>(s.sfcfg.block_size + 32) : 0u);
    s.kv_seq_cap = s.eng_cfg.max_seq + spec_slack;
    s.draft_window_eff = static_cast<int64_t>(s.kv_seq_cap);
    if (s.use_draft) {
        if (s.eng_cfg.draft_window == 0) {
            s.draft_window_eff = static_cast<int64_t>(s.kv_seq_cap);
        } else if (s.eng_cfg.draft_window > 0) {
            s.draft_window_eff = s.eng_cfg.draft_window;
        } else if (s.dcfg.context_window > 0) {
            s.draft_window_eff = s.dcfg.context_window;
        } else {
            s.draft_window_eff = 4096;
        }
        if (s.draft_window_eff < s.dcfg.block_size + 1) s.draft_window_eff = s.dcfg.block_size + 1;
        if (s.draft_window_eff > static_cast<int64_t>(s.kv_seq_cap)) s.draft_window_eff = static_cast<int64_t>(s.kv_seq_cap);
        s.draft_kv_cap = static_cast<uint32_t>(std::min<int64_t>(s.kv_seq_cap, s.draft_window_eff + s.dcfg.block_size + 2));
        if (s.use_dflash2) {
            s.draft_window_eff = static_cast<int64_t>(s.kv_seq_cap);
            s.draft_kv_cap = s.kv_seq_cap;
        }
        s.pad_lm_m = static_cast<uint32_t>(s.dcfg.lm_head_pad_m);
        const int64_t max_draft_tokens = s.dcfg.markov_rank > 0 ? s.dcfg.block_size : (s.dcfg.block_size - 1);
        s.draft_cap_limit = max_draft_tokens;
        if (s.eng_cfg.draft_cap >= 0) {
            if (s.eng_cfg.draft_cap < 1 || static_cast<int64_t>(s.eng_cfg.draft_cap) > max_draft_tokens) {
                return Status::error(StatusCode::InvalidArg, "draft_cap must be in [1, block_size-1]");
            }
            s.draft_cap_limit = s.eng_cfg.draft_cap;
        }
        if (s.eng_cfg.conf_threshold < 0.0 || s.eng_cfg.conf_threshold > 1.0) {
            return Status::error(StatusCode::InvalidArg, "conf_threshold must be in [0, 1]");
        }
        if (s.eng_cfg.conf_threshold > 0.0 && (!s.dcfg.enable_confidence_head || s.dcfg.markov_rank <= 0)) {
            return Status::error(StatusCode::InvalidArg, "conf_threshold requires confidence head + markov chain");
        }
        s.draft_info.window_tokens = s.draft_window_eff;
        s.draft_info.window_unlimited = (s.draft_window_eff >= static_cast<int64_t>(s.kv_seq_cap));
    }

    KvCacheConfig kv_cfg;
    if ((s.use_lfm3 || s.use_muse) && s.use_dflash2 &&
        (s.eng_cfg.kv_dtype == "int8" || s.eng_cfg.kv_dtype == "i8")) {
        return Status::error(StatusCode::Unsupported, "DFlash2 currently requires --kv-dtype bf16");
    }
    if (s.use_muse && s.use_dflash2) {
        s.dflash2_chain = true;
    }
    if (s.use_lfm3 && s.cfg.head_dim != 128) {
        return Status::error(StatusCode::Unsupported, "LFM3 currently requires head_dim=128");
    }
    if (s.use_lfm2_moe && (s.eng_cfg.kv_dtype == "int8" || s.eng_cfg.kv_dtype == "i8")) {
        return Status::error(StatusCode::Unsupported, "LFM2 MoE currently requires --kv-dtype bf16");
    }
    if (s.use_lfm2_moe && s.cfg.head_dim != 64 && s.cfg.head_dim != 128) {
        return Status::error(StatusCode::Unsupported, "LFM2 MoE currently requires head_dim in {64, 128}");
    }
    if (s.use_muse) {
        if (s.cfg.head_dim != 128) {
            return Status::error(StatusCode::Unsupported, "Muse Glimmer currently requires head_dim=128");
        }
        if (s.cfg.layer_kinds.size() != s.cfg.num_hidden_layers) {
            return Status::error(StatusCode::VerifyFailed, "Muse Glimmer requires model.layer_types metadata");
        }
    }
    if (s.use_inkling) {
        if (s.eng_cfg.kv_dtype == "int8" || s.eng_cfg.kv_dtype == "i8") {
            s.use_inkling_kv_i8 = true;
        } else if (s.eng_cfg.kv_dtype == "bf16") {
            s.use_inkling_kv_i8 = false;
        } else {
            return Status::error(StatusCode::InvalidArg, "unsupported kv_dtype: " + s.eng_cfg.kv_dtype);
        }
        // Minimal 1-layer cache solely to own pos_ids_ptr() updated by kv.prepare_step().
        kv_cfg.num_layers = 1u;
        kv_cfg.max_seq_len = std::max<uint32_t>(64u, s.kv_seq_cap);
        kv_cfg.num_kv_heads = 1u;
        kv_cfg.head_dim = s.cfg.head_dim;
        kv_cfg.dtype = s.cfg.dtype;
        kv_cfg.max_batch_tokens = std::max<uint32_t>(16u, s.chunk_size);
    } else {
        if (s.use_dory2) {
            uint32_t d2_loops = s.cfg.n_recurrent_loops ? s.cfg.n_recurrent_loops : 4u;
            if (s.eng_cfg.loops != 0) {
                if (s.eng_cfg.loops < 1 || s.eng_cfg.loops > 8) {
                    return Status::error(StatusCode::InvalidArg, "Dory2 --loops must be in [1, 8]");
                }
                d2_loops = static_cast<uint32_t>(s.eng_cfg.loops);
            }
            if (const char* el = std::getenv("LOOM_DORY2_LOOPS"); el && el[0]) {
                const int lv = std::atoi(el);
                if (lv >= 1 && lv <= 8) d2_loops = static_cast<uint32_t>(lv);
            }
            bool d2_last_kv = s.eng_cfg.last_loop || (s.cfg.recurrent_kv_cache_mode == "last_loop");
            if (const char* ek = std::getenv("LOOM_DORY2_KV_MODE"); ek && ek[0]) {
                if (std::string(ek) == "last_loop") d2_last_kv = true;
                else if (std::string(ek) == "per_loop") d2_last_kv = false;
            }
            if (Status st = init_dory2_runtime(s.cfg, *s.weights, d2_loops, d2_last_kv, s.dory2_rt); !st) return st;
            const uint32_t rec_kv_mult = d2_last_kv ? 1u : d2_loops;
            const uint32_t kv_layers = s.dory2_rt.n_attn_in + rec_kv_mult * s.dory2_rt.n_attn_rec + s.dory2_rt.n_attn_out;
            kv_cfg.num_layers = kv_layers > 0u ? kv_layers : 1u;
            std::fprintf(stderr, "[dory2] loops=%u kv_mode=%s kv_slots=%u gdp_slots=%u state=%.1fMB\n",
                         d2_loops, d2_last_kv ? "last_loop" : "per_loop", kv_cfg.num_layers,
                         static_cast<unsigned>(s.dory2_rt.gdp_state_ptrs.size()),
                         static_cast<double>(s.dory2_rt.gdp_bytes + s.dory2_rt.conv_bytes) / (1024.0 * 1024.0));
            if (s.eng_cfg.draft_loops > 0 || s.eng_cfg.draft_cap > 0) {
                if (d2_loops < 2u) {
                    return Status::error(StatusCode::InvalidArg, "Dory2 loop_draft requires --loops >= 2");
                }
                const uint32_t dl = (s.eng_cfg.draft_loops > 0) ? static_cast<uint32_t>(s.eng_cfg.draft_loops) : 1u;
                if (dl < 1u || dl >= d2_loops) {
                    return Status::error(StatusCode::InvalidArg,
                                         "Dory2 --draft-loops must be in [1, loops-1] (loops=" + std::to_string(d2_loops) + ")");
                }
                const int32_t spec_d = (s.eng_cfg.draft_cap > 0) ? s.eng_cfg.draft_cap : 3;
                if (spec_d < 1 || spec_d > 8) {
                    return Status::error(StatusCode::InvalidArg, "Dory2 --draft-cap must be in [1, 8]");
                }
                if (Status st = init_dory2_runtime(s.cfg, *s.weights, dl, d2_last_kv, s.dory2_draft_rt); !st) return st;
                s.d2_draft_loops = dl;
                s.d2_spec_d = static_cast<uint32_t>(spec_d);
                s.d2_verify_n = s.d2_spec_d + 1u;
                s.use_dory2_loop_draft = true;
            }
        } else if (s.use_lfm3 || s.use_lfm2_moe) {
            uint32_t kv_layers = 0u;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) != 0u) ++kv_layers;
            }
            kv_cfg.num_layers = kv_layers > 0u ? kv_layers : 1u;
        } else if (s.use_muse) {
            kv_cfg.num_layers = s.cfg.num_hidden_layers;
        } else {
            kv_cfg.num_layers = s.cfg.num_hidden_layers;
        }
        kv_cfg.max_seq_len = s.kv_seq_cap;
        kv_cfg.num_kv_heads = s.cfg.num_key_value_heads;
        kv_cfg.head_dim = s.cfg.head_dim;
        if (s.eng_cfg.kv_dtype == "int8" || s.eng_cfg.kv_dtype == "i8") {
            kv_cfg.dtype = DType::INT8;
        } else if (s.eng_cfg.kv_dtype == "bf16") {
            kv_cfg.dtype = s.cfg.dtype;
        } else {
            return Status::error(StatusCode::InvalidArg, "unsupported kv_dtype: " + s.eng_cfg.kv_dtype);
        }
        kv_cfg.max_batch_tokens = std::max<uint32_t>(16u, s.chunk_size);
        if (s.use_draft) {
            kv_cfg.max_batch_tokens = std::max<uint32_t>(kv_cfg.max_batch_tokens, static_cast<uint32_t>(s.dcfg.block_size + 1));
        }
        if (s.use_sf) {
            kv_cfg.max_batch_tokens = std::max<uint32_t>(
                kv_cfg.max_batch_tokens, static_cast<uint32_t>(s.sfcfg.block_size + s.sfcfg.draft_steps + 2));
        }
        if (s.use_muse) {
            const uint32_t sw = s.cfg.sliding_window_size;
            const uint32_t max_step = std::max<uint32_t>(16u, s.chunk_size);
            kv_cfg.layer_max_seq.assign(kv_cfg.num_layers, s.kv_seq_cap);
            kv_cfg.layer_ring.assign(kv_cfg.num_layers, 0u);
            uint32_t n_ring = 0u;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (sw > 0u && s.cfg.lfm3_layer_kind(l) == 2u) {
                    kv_cfg.layer_max_seq[l] = std::min<uint32_t>(s.kv_seq_cap, sw + max_step);
                    kv_cfg.layer_ring[l] = 1u;
                    ++n_ring;
                }
            }
            std::fprintf(stderr, "[muse] hybrid SWA KV: layers=%u ring_layers=%u ring_cap=%u global_cap=%u\n",
                         kv_cfg.num_layers, n_ring,
                         n_ring > 0u ? kv_cfg.layer_max_seq[0] : 0u, s.kv_seq_cap);
        }
    }
    if (Status st = KvCache::create(kv_cfg, s.kv); !st) return st;
    if (s.use_muse) {
        std::fprintf(stderr, "[muse] KV cache allocated: %.1f MiB (hybrid SWA)\n",
                     static_cast<double>(s.kv.memory_bytes()) / (1024.0 * 1024.0));
        std::fprintf(stderr, "[muse] prefix cache: %s\n",
                     s.muse_cache_enabled() ? "enabled (live ring + host ring checkpoints)"
                                            : "disabled (draft companion loaded)");
    }

    std::vector<uint16_t> h_cos, h_sin;
    if (s.use_zaya) {
        build_rope_tables_bf16_partial(s.kv_seq_cap, s.cfg.effective_rotary_dim(), s.cfg.rope_theta, h_cos, h_sin);
    } else if (s.use_inkling || s.cfg.no_rope) {
        h_cos.assign(64u, 0u);
        h_sin.assign(64u, 0u);
    } else {
        build_rope_tables_bf16(s.kv_seq_cap, s.cfg.head_dim, s.cfg.rope_theta, h_cos, h_sin);
    }
    const size_t cs_bytes = h_cos.size() * sizeof(uint16_t);
    const uint32_t eff_vocab = s.cfg.effective_vocab_size();
    s.logits_bytes = static_cast<size_t>(eff_vocab) * sizeof(uint16_t);
    s.h_row_bytes = static_cast<size_t>(s.cfg.hidden_size) * sizeof(uint16_t);
    s.h_logits.resize(eff_vocab);
    // Pinned host staging for the per-step token H2D / logits D2H transfers.
    if (hipHostMalloc(&s.h_logits_pinned, s.logits_bytes, 0) != hipSuccess) {
        s.h_logits_pinned = nullptr;
    }
    if (hipHostMalloc(&s.h_tok_pinned, sizeof(int32_t), 0) != hipSuccess) {
        s.h_tok_pinned = nullptr;
    }
    if (hipHostMalloc(&s.h_greedy_tok, sizeof(int32_t), 0) != hipSuccess) {
        s.h_greedy_tok = nullptr;
    }
    if (s.use_draft && hipHostMalloc(&s.h_verify_argmax, static_cast<size_t>(s.pad_lm_m) * sizeof(int32_t), 0) != hipSuccess) {
        s.h_verify_argmax = nullptr;
    }
    if (s.use_draft && hipHostMalloc(&s.h_verify_margin, static_cast<size_t>(s.pad_lm_m) * sizeof(float), 0) != hipSuccess) {
        s.h_verify_margin = nullptr;
    }
    if (!s.d_greedy_tok && hipMalloc(&s.d_greedy_tok, sizeof(int32_t)) != hipSuccess) {
        s.d_greedy_tok = nullptr;
    }
    if (!s.h_tok_pinned || !s.h_greedy_tok || !s.d_greedy_tok) {
        // Greedy on-device argmax graph needs all three; unavailable => pageable fallback.
        if (s.h_tok_pinned) { (void)hipHostFree(s.h_tok_pinned); s.h_tok_pinned = nullptr; }
        if (s.h_greedy_tok) { (void)hipHostFree(s.h_greedy_tok); s.h_greedy_tok = nullptr; }
        if (s.d_greedy_tok) { (void)hipFree(s.d_greedy_tok); s.d_greedy_tok = nullptr; }
    }
    s.use_chunked = (s.chunk_size >= 16u && s.eng_cfg.max_seq >= s.chunk_size);

    if (hipMalloc(&s.d_tok, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&s.d_cos, cs_bytes) != hipSuccess ||
        hipMalloc(&s.d_sin, cs_bytes) != hipSuccess ||
        hipMalloc(&s.d_logits, s.logits_bytes) != hipSuccess ||
        hipMemcpy(s.d_cos, h_cos.data(), cs_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(s.d_sin, h_sin.data(), cs_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        return Status::error(StatusCode::OutOfMemory, "failed allocating core target buffers");
    }
    if (s.use_muse) {
        const size_t H = static_cast<size_t>(s.cfg.hidden_size);
        const size_t D = static_cast<size_t>(s.cfg.head_dim);
        std::vector<uint16_t> ones_h(H, f32_to_bf16_rn(1.0f));
        std::vector<uint16_t> ones_d(D, f32_to_bf16_rn(1.0f));
        std::vector<uint16_t> qsc_d(D, f32_to_bf16_rn(static_cast<float>(s.cfg.qk_scale_factor)));
        const size_t hb = H * sizeof(uint16_t), db = D * sizeof(uint16_t);
        if (hipMalloc(&s.d_muse_ones_h, hb) != hipSuccess ||
            hipMalloc(&s.d_muse_ones_d, db) != hipSuccess ||
            hipMalloc(&s.d_muse_qscale_d, db) != hipSuccess ||
            hipMemcpy(s.d_muse_ones_h, ones_h.data(), hb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(s.d_muse_ones_d, ones_d.data(), db, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(s.d_muse_qscale_d, qsc_d.data(), db, hipMemcpyHostToDevice) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating Muse norm/scale constants");
        }
    }
    if (s.use_lfm3 || s.use_lfm2_moe) {
        std::vector<uint16_t> cf, sf, cs, ss;
        const double pf = s.use_lfm3 ? s.cfg.partial_rotary_factor : 1.0;
        const double stheta = (s.use_lfm3 || s.cfg.rope_theta_sliding > 0.0)
                                  ? s.cfg.rope_theta_sliding : s.cfg.rope_theta;
        build_rope_tables_lfm3(s.kv_seq_cap, s.cfg.head_dim, s.cfg.rope_theta, pf, cf, sf);
        build_rope_tables_lfm3(s.kv_seq_cap, s.cfg.head_dim, stheta, 1.0, cs, ss);
        const size_t fb = cf.size() * sizeof(uint16_t);
        if (hipMalloc(&s.d_lfm3_cos_full, fb) != hipSuccess ||
            hipMalloc(&s.d_lfm3_sin_full, fb) != hipSuccess ||
            hipMalloc(&s.d_lfm3_cos_slide, fb) != hipSuccess ||
            hipMalloc(&s.d_lfm3_sin_slide, fb) != hipSuccess ||
            hipMemcpy(s.d_lfm3_cos_full, cf.data(), fb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(s.d_lfm3_sin_full, sf.data(), fb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(s.d_lfm3_cos_slide, cs.data(), fb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(s.d_lfm3_sin_slide, ss.data(), fb, hipMemcpyHostToDevice) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating LFM3 RoPE tables");
        }
    }
    if (s.use_zaya) {
        const uint32_t zc = (s.cfg.num_attention_heads + s.cfg.num_key_value_heads) * s.cfg.head_dim;
        const uint32_t zkvhalf = s.cfg.num_key_value_heads * s.cfg.head_dim / 2u;
        s.zaya_state_conv_bytes = static_cast<size_t>(s.cfg.num_hidden_layers) * kZayaStateW * zc * 2u;
        s.zaya_state_v_bytes = static_cast<size_t>(s.cfg.num_hidden_layers) * kZayaStateW * zkvhalf * 2u;
        if (hipMalloc(&s.d_zaya_state_conv, s.zaya_state_conv_bytes) != hipSuccess ||
            hipMalloc(&s.d_zaya_state_v, s.zaya_state_v_bytes) != hipSuccess ||
            hipMemset(s.d_zaya_state_conv, 0, s.zaya_state_conv_bytes) != hipSuccess ||
            hipMemset(s.d_zaya_state_v, 0, s.zaya_state_v_bytes) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating Zaya CCA state buffers");
        }
    }
    if (s.use_inkling) {
        const uint32_t n_loop = s.cfg.loop_core_end > s.cfg.loop_core_start
                                    ? (s.cfg.loop_core_end - s.cfg.loop_core_start) : 0u;
        const uint32_t n_extra = (s.cfg.loop_num_passes > 1u) ? (s.cfg.loop_num_passes - 1u) * n_loop : 0u;
        const uint32_t n_slots = s.cfg.num_hidden_layers + n_extra;
        const int64_t kv_row = static_cast<int64_t>(s.cfg.num_key_value_heads) * s.cfg.head_dim;
        s.inkling_kv_k.assign(n_slots, nullptr);
        s.inkling_kv_v.assign(n_slots, nullptr);
        if (s.use_inkling_kv_i8) {
            s.inkling_kv_ks.assign(n_slots, nullptr);
            s.inkling_kv_vs.assign(n_slots, nullptr);
        }
        s.inkling_kv_caps.assign(n_slots, 0);
        s.inkling_conv.assign(static_cast<size_t>(n_slots) * 4u, nullptr);
        for (uint32_t slot = 0; slot < n_slots; ++slot) {
            const uint32_t li = (slot < s.cfg.num_hidden_layers)
                                    ? slot
                                    : (s.cfg.loop_core_start + ((slot - s.cfg.num_hidden_layers) % n_loop));
            const bool is_sl = s.cfg.is_inkling_local_layer(li);
            const int64_t cap = is_sl ? static_cast<int64_t>(s.cfg.sliding_window_size)
                                      : static_cast<int64_t>(s.kv_seq_cap);
            const size_t elem_sz = s.use_inkling_kv_i8 ? sizeof(int8_t) : sizeof(uint16_t);
            const size_t kv_bytes = static_cast<size_t>(cap) * static_cast<size_t>(kv_row) * elem_sz;
            s.inkling_kv_caps[slot] = cap;
            if (hipMalloc(&s.inkling_kv_k[slot], kv_bytes) != hipSuccess ||
                hipMalloc(&s.inkling_kv_v[slot], kv_bytes) != hipSuccess ||
                hipMemset(s.inkling_kv_k[slot], 0, kv_bytes) != hipSuccess ||
                hipMemset(s.inkling_kv_v[slot], 0, kv_bytes) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating Inkling KV cache");
            }
            s.inkling_kv_bytes += 2u * kv_bytes;
            if (s.use_inkling_kv_i8) {
                const size_t ks_bytes = static_cast<size_t>(cap) * static_cast<size_t>(s.cfg.num_key_value_heads) * 4u * sizeof(uint16_t);
                if (hipMalloc(&s.inkling_kv_ks[slot], ks_bytes) != hipSuccess ||
                    hipMalloc(&s.inkling_kv_vs[slot], ks_bytes) != hipSuccess ||
                    hipMemset(s.inkling_kv_ks[slot], 0, ks_bytes) != hipSuccess ||
                    hipMemset(s.inkling_kv_vs[slot], 0, ks_bytes) != hipSuccess) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating Inkling INT8 KV scales");
                }
                s.inkling_kv_bytes += 2u * ks_bytes;
            }
            const int64_t cdims[4] = {kv_row, kv_row, static_cast<int64_t>(s.cfg.hidden_size), static_cast<int64_t>(s.cfg.hidden_size)};
            for (size_t ci = 0; ci < 4u; ++ci) {
                const size_t cb = 16u * static_cast<size_t>(cdims[ci]) * sizeof(float);
                void* cp = nullptr;
                if (hipMalloc(&cp, cb) != hipSuccess || hipMemset(cp, 0, cb) != hipSuccess) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating Inkling conv state");
                }
                s.inkling_conv[static_cast<size_t>(slot) * 4u + ci] = cp;
                s.inkling_conv_bytes += cb;
            }
        }
    }
    if (s.use_lfm3 || s.use_lfm2_moe) {
        const uint32_t default_k = s.use_lfm2_moe ? 3u : 7u;
        const uint32_t K = s.cfg.conv_cache_size ? s.cfg.conv_cache_size : default_k;
        if (K != 3u && K != 7u) {
            return Status::error(StatusCode::Unsupported, "LFM hybrid currently requires conv_L_cache in {3, 7}");
        }
        const size_t st_bytes = static_cast<size_t>(K - 1u) * static_cast<size_t>(s.cfg.hidden_size) *
                                sizeof(uint16_t);
        const size_t st_stride = (st_bytes + 255u) & ~size_t{255u};
        size_t n_conv = 0;
        for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
            if (s.cfg.lfm3_layer_kind(l) == 0u) ++n_conv;
        }
        s.lfm3_conv.assign(s.cfg.num_hidden_layers, nullptr);
        s.lfm3_conv_bytes = n_conv * st_stride;
        if (n_conv > 0) {
            if (hipMalloc(&s.lfm3_conv_slab, s.lfm3_conv_bytes) != hipSuccess ||
                hipMemset(s.lfm3_conv_slab, 0, s.lfm3_conv_bytes) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating LFM3 conv state");
            }
            size_t ci = 0;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) != 0u) continue;
                s.lfm3_conv[l] = static_cast<uint8_t*>(s.lfm3_conv_slab) + ci * st_stride;
                ++ci;
            }
        }
    }
    if (s.use_chunked) {
        if (hipMalloc(&s.d_chunk_tok, static_cast<size_t>(s.chunk_size) * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d_h_chunk, static_cast<size_t>(s.chunk_size) * s.h_row_bytes) != hipSuccess ||
            hipMalloc(&s.d_h_last, s.h_row_bytes) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating chunk prefill buffers");
        }
    }
    if (s.h_embed_pin) {
        if (s.embed_bytes != static_cast<size_t>(s.embed_vocab) * s.h_row_bytes) {
            return Status::error(StatusCode::VerifyFailed, "pinned embed row size mismatch with hidden_size");
        }
        if (hipMalloc(&s.d_emb_1, s.h_row_bytes) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating pinned embed decode buffer");
        }
        if (s.use_chunked) {
            const size_t eb = static_cast<size_t>(s.chunk_size) * s.h_row_bytes;
            if (hipMalloc(&s.d_emb_chunk, eb) != hipSuccess ||
                hipHostMalloc(&s.h_emb_chunk_pin, eb, hipHostMallocDefault) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating pinned embed chunk buffers");
            }
        }
    }

    if (s.use_sf) {
        s.sf_verify_rows = s.sfcfg.draft_steps + 1;
        s.sf_canvas_rows = s.sfcfg.block_size;
        s.sf_M = s.sf_verify_rows + s.sf_canvas_rows;
        s.sf_steps = s.sfcfg.draft_steps;
        s.sf_pad_m = std::max<int64_t>(8, ((s.sf_verify_rows + 7) / 8) * 8);
        s.sf_pad_m = std::max<int64_t>(s.sf_pad_m, ((s.sf_steps + 7) / 8) * 8);
        auto sf_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, std::max<size_t>(bytes, 256u)) != hipSuccess) return nullptr;
            s.draft_allocs.push_back(p);
            return p;
        };
        const size_t M = static_cast<size_t>(s.sf_M);
        const size_t pad = static_cast<size_t>(s.sf_pad_m);
        const size_t V = static_cast<size_t>(s.cfg.vocab_size);
        const size_t H = static_cast<size_t>(s.cfg.hidden_size);
        s.d_sf_tok = sf_alloc(M * sizeof(int32_t));
        s.d_sf_pos = sf_alloc(M * sizeof(int32_t));
        s.d_sf_kvpos = sf_alloc(M * sizeof(int32_t));
        s.d_sf_hidden = sf_alloc(M * H * sizeof(uint16_t));
        s.d_sf_verify_hidden_pad = sf_alloc(pad * H * sizeof(uint16_t));
        s.d_sf_verify_logits = sf_alloc(pad * V * sizeof(uint16_t));
        s.d_sf_verify_argmax = sf_alloc(pad * sizeof(int32_t));
        s.d_sf_draft_hidden_pad = sf_alloc(pad * H * sizeof(uint16_t));
        s.d_sf_draft_logits = sf_alloc(pad * V * sizeof(uint16_t));
        s.d_sf_draft_tokens = sf_alloc(static_cast<size_t>(s.sf_steps) * sizeof(int32_t));
        s.d_sf_prev_id = sf_alloc(sizeof(int32_t));
        if (!s.d_sf_tok || !s.d_sf_pos || !s.d_sf_kvpos || !s.d_sf_hidden ||
            !s.d_sf_verify_hidden_pad || !s.d_sf_verify_logits || !s.d_sf_verify_argmax ||
            !s.d_sf_draft_hidden_pad || !s.d_sf_draft_logits || !s.d_sf_draft_tokens || !s.d_sf_prev_id) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating single-forward buffers");
        }
        const size_t sf_pinned_ints = 3u * M + 1u + static_cast<size_t>(s.sf_verify_rows) +
                                      static_cast<size_t>(s.sf_steps);
        if (s.h_embed_pin) {
            const size_t sfb = static_cast<size_t>(s.sf_M) * s.h_row_bytes;
            if (hipMalloc(&s.d_emb_sf, sfb) != hipSuccess ||
                hipHostMalloc(&s.h_emb_sf_pin, sfb, hipHostMallocDefault) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating pinned embed sf buffers");
            }
        }
        if (hipHostMalloc(&s.h_sf_pinned, sf_pinned_ints * sizeof(int32_t), 0) != hipSuccess) {
            s.h_sf_pinned = nullptr;
        }
        if (hipMemset(s.d_sf_verify_hidden_pad, 0, pad * H * sizeof(uint16_t)) != hipSuccess ||
            hipMemset(s.d_sf_draft_hidden_pad, 0, pad * H * sizeof(uint16_t)) != hipSuccess ||
            hipMemset(s.d_sf_draft_tokens, 0, static_cast<size_t>(s.sf_steps) * sizeof(int32_t)) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "failed initializing single-forward buffers");
        }
    }

    if (s.use_draft) {
        if (s.dcfg.dflare) {
            if (const char* bme = std::getenv("LOOM_DFLARE_BLOCK_M"); bme && bme[0]) {
                const int64_t bm = std::strtoll(bme, nullptr, 10);
                if (bm >= 2 && bm <= s.dcfg.block_size) s.dcfg.block_size = bm;
            } else if (s.eng_cfg.draft_cap > 0 && std::max<int64_t>(3, s.eng_cfg.draft_cap + 1) < s.dcfg.block_size) {
                s.dcfg.block_size = std::max<int64_t>(3, s.eng_cfg.draft_cap + 1);
            }
        }
        s.draft_B = s.dcfg.block_size;
        s.verify_M = s.dcfg.markov_rank > 0 ? (s.draft_B + 1) : s.draft_B;
        // Pinned staging for DSpark per-round H2D (block params, prev id, verify tokens,
        // draft-context slots) and D2H (proposed tokens).
        const size_t spec_ints = 7u * static_cast<size_t>(s.draft_B) + 4u + 3u * static_cast<size_t>(s.verify_M) + 1u;
        if (s.h_embed_pin) {
            const size_t vfb = static_cast<size_t>(s.verify_M) * s.h_row_bytes;
            if (hipMalloc(&s.d_emb_verify, vfb) != hipSuccess ||
                hipHostMalloc(&s.h_emb_verify_pin, vfb, hipHostMallocDefault) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating pinned embed verify buffers");
            }
            if (find_weight_any(*s.draft_weights, "embed_tokens.weight") == nullptr) {
                const size_t bb = static_cast<size_t>(s.draft_B) * s.h_row_bytes;
                if (hipMalloc(&s.d_emb_block, bb) != hipSuccess ||
                    hipHostMalloc(&s.h_emb_block_pin, bb, hipHostMallocDefault) != hipSuccess) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating pinned embed draft block buffers");
                }
            }
        }
        if (hipHostMalloc(&s.h_spec_pinned, spec_ints * sizeof(int32_t), 0) != hipSuccess) {
            s.h_spec_pinned = nullptr;
        }
        s.h_spec_count_pin = s.h_spec_pinned ? (s.h_spec_pinned + spec_ints - 1u) : nullptr;
        auto draft_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, std::max<size_t>(bytes, 256u)) != hipSuccess) return nullptr;
            s.draft_allocs.push_back(p);
            return p;
        };
        const size_t n_taps = s.dcfg.target_layer_ids.size();
        s.tap_decode.assign(n_taps, nullptr);
        s.tap_verify.assign(n_taps, nullptr);
        for (size_t t = 0; t < n_taps; ++t) {
            s.tap_decode[t] = draft_alloc(s.h_row_bytes);
            s.tap_verify[t] = draft_alloc(static_cast<size_t>(s.verify_M) * s.h_row_bytes);
            if (!s.tap_decode[t] || !s.tap_verify[t]) return Status::error(StatusCode::OutOfMemory, "failed allocating tap buffers");
        }
        if (s.use_chunked) {
            s.tap_chunk.assign(n_taps, nullptr);
            for (size_t t = 0; t < n_taps; ++t) {
                s.tap_chunk[t] = draft_alloc(static_cast<size_t>(s.chunk_size) * s.h_row_bytes);
                if (!s.tap_chunk[t]) return Status::error(StatusCode::OutOfMemory, "failed allocating chunk tap buffers");
            }
        }
        s.d_verify_tok = draft_alloc(static_cast<size_t>(s.verify_M) * sizeof(int32_t));
        s.d_verify_logits = draft_alloc(static_cast<size_t>(s.pad_lm_m) * s.cfg.vocab_size * sizeof(uint16_t));
        s.d_verify_argmax = draft_alloc(static_cast<size_t>(s.pad_lm_m) * sizeof(int32_t));
        s.d_verify_margin = draft_alloc(static_cast<size_t>(s.verify_M) * sizeof(float));
        s.d_verify_hidden = draft_alloc(static_cast<size_t>(s.verify_M) * s.h_row_bytes);
        s.d_verify_hidden_pad = draft_alloc(static_cast<size_t>(s.pad_lm_m) * s.h_row_bytes);
        s.d_draft_hn = draft_alloc(static_cast<size_t>(s.draft_B) * static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t));
        s.d_draft_hn_pad = draft_alloc(static_cast<size_t>(s.pad_lm_m) * static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t));
        const size_t dcs_bytes = static_cast<size_t>(s.kv_seq_cap) * (s.dcfg.head_dim / 2) * sizeof(uint16_t);
        s.d_draft_cos = draft_alloc(dcs_bytes);
        s.d_draft_sin = draft_alloc(dcs_bytes);
        s.d_block_tok = draft_alloc(static_cast<size_t>(s.draft_B) * sizeof(int32_t));
        s.d_block_pos = draft_alloc(static_cast<size_t>(s.draft_B) * sizeof(int32_t));
        s.d_block_store_pos = draft_alloc(static_cast<size_t>(s.draft_B) * sizeof(int32_t));
        s.d_block_seq = draft_alloc(sizeof(int32_t));
        s.d_prev_id = draft_alloc(sizeof(int32_t));
        s.d_ctx_pos_1 = draft_alloc(sizeof(int32_t));
        s.d_ctx_append_1 = draft_alloc(sizeof(int32_t));
        s.d_ctx_pos_verify = draft_alloc(static_cast<size_t>(s.verify_M) * sizeof(int32_t));
        s.d_ctx_append_verify = draft_alloc(static_cast<size_t>(s.verify_M) * sizeof(int32_t));
        s.d_ctx_out_1 = draft_alloc(static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t));
        s.d_ctx_out_verify = draft_alloc(static_cast<size_t>(s.verify_M) * s.dcfg.hidden_size * sizeof(uint16_t));
        if (s.use_chunked) {
            s.d_ctx_pos_chunk = draft_alloc(static_cast<size_t>(s.chunk_size) * sizeof(int32_t));
            s.d_ctx_append_chunk = draft_alloc(static_cast<size_t>(s.chunk_size) * sizeof(int32_t));
            s.d_ctx_out_chunk = draft_alloc(static_cast<size_t>(s.chunk_size) * s.dcfg.hidden_size * sizeof(uint16_t));
        }
        s.d_draft_base_logits = draft_alloc(static_cast<size_t>(s.pad_lm_m) * static_cast<size_t>(s.dcfg.draft_vocab_size) * sizeof(uint16_t));
        s.d_draft_base_argmax = draft_alloc(static_cast<size_t>(s.pad_lm_m) * sizeof(int32_t));
        s.d_markov_logits = draft_alloc(static_cast<size_t>(s.dcfg.draft_vocab_size) * sizeof(uint16_t));
        if (s.dcfg.dflare && s.dcfg.markov_rank > 0) {
            s.d_dflare_state = draft_alloc(static_cast<size_t>(s.dcfg.markov_rank) * sizeof(uint16_t));
            s.d_dflare_next_state = draft_alloc(static_cast<size_t>(s.dcfg.markov_rank) * sizeof(uint16_t));
            s.d_dflare_prev_emb = draft_alloc(static_cast<size_t>(s.dcfg.markov_rank) * sizeof(uint16_t));
            s.d_dflare_ctx_row = draft_alloc(static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t));
            s.d_dflare_hidden_out = draft_alloc(static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t));
            s.h_dflare_prev_emb.resize(static_cast<size_t>(s.dcfg.markov_rank), 0u);
            const WeightTensor* w1_wt = find_weight_any(*s.draft_weights, "markov_head.markov_w1.weight");
            const WeightTensor* w1s_wt = find_weight_any(*s.draft_weights, "markov_head.markov_w1.weight.scales");
            if (w1_wt && w1_wt->desc.dtype == DType::INT8 && w1s_wt && w1s_wt->desc.dtype == DType::FP16) {
                const size_t n1 = static_cast<size_t>(w1_wt->desc.dims[0]) * static_cast<size_t>(w1_wt->desc.dims[1]);
                const size_t ns = static_cast<size_t>(w1s_wt->desc.dims[0]);
                s.h_dflare_w1.resize(n1);
                s.h_dflare_w1s.resize(ns);
                if (hipMemcpy(s.h_dflare_w1.data(), w1_wt->device_ptr, n1, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(s.h_dflare_w1s.data(), w1s_wt->device_ptr, ns * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "DFlare markov_w1 D2H copy failed");
                }
            }
            const WeightTensor* me_wt = find_weight_any(*s.draft_weights, "mask_embed");
            size_t me_n = 0;
            if (me_wt && me_wt->desc.dtype == DType::BF16 && me_wt->desc.numel(me_n) &&
                me_n == static_cast<size_t>(s.dcfg.hidden_size)) {
                s.h_dflare_mask_embed.resize(static_cast<size_t>(s.dcfg.hidden_size));
                if (hipMemcpy(s.h_dflare_mask_embed.data(), me_wt->device_ptr,
                              static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "DFlare mask_embed D2H copy failed");
                }
            }
            const WeightTensor* en_wt = find_weight_any(*s.weights, "model.llm.embed_norm.weight");
            size_t en_n = 0;
            if (en_wt && en_wt->desc.dtype == DType::BF16 && en_wt->desc.numel(en_n) &&
                en_n == static_cast<size_t>(s.dcfg.hidden_size)) {
                s.h_dflare_embed_norm.resize(static_cast<size_t>(s.dcfg.hidden_size));
                if (hipMemcpy(s.h_dflare_embed_norm.data(), en_wt->device_ptr,
                              static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "DFlare embed_norm D2H copy failed");
                }
            }
        }
        s.d_draft_tokens = draft_alloc(static_cast<size_t>(s.draft_B) * sizeof(int32_t));
        if (s.dcfg.enable_confidence_head && s.dcfg.markov_rank > 0) {
            s.d_conf_raw = draft_alloc(16u);
        }
        if (s.use_dflash2 || s.use_lfm2_moe) {
            const size_t H = static_cast<size_t>(s.cfg.hidden_size);
            const uint32_t conv_k = s.cfg.conv_cache_size ? s.cfg.conv_cache_size : (s.use_lfm2_moe ? 3u : 7u);
            s.lfm3_conv_backup.assign(s.cfg.num_hidden_layers, nullptr);
            s.dflash2_conv_gated.assign(s.cfg.num_hidden_layers, nullptr);
            const size_t st_b = static_cast<size_t>(conv_k - 1u) * H * sizeof(uint16_t);
            const size_t st_stride = (st_b + 255u) & ~size_t{255u};
            const size_t gated_b = static_cast<size_t>(s.verify_M) * H * sizeof(uint16_t);
            size_t n_conv = 0;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) == 0u) ++n_conv;
            }
            s.lfm3_conv_backup_bytes = n_conv * st_stride;
            if (n_conv > 0) {
                s.lfm3_conv_backup_slab = draft_alloc(s.lfm3_conv_backup_bytes);
                if (!s.lfm3_conv_backup_slab) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating LFM conv state backup slab");
                }
            }
            size_t ci = 0;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) != 0u) continue;
                s.lfm3_conv_backup[l] = static_cast<uint8_t*>(s.lfm3_conv_backup_slab) + ci * st_stride;
                ++ci;
                s.dflash2_conv_gated[l] = draft_alloc(gated_b);
                if (!s.dflash2_conv_gated[l]) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating LFM conv gated buffer");
                }
            }
            s.d_spec_count = draft_alloc(sizeof(int32_t));
            const size_t path_rows = static_cast<size_t>(s.use_dflash2 ? s.draft_B : s.verify_M);
            s.d_tree_path = draft_alloc(path_rows * sizeof(int32_t));
            if (!s.d_spec_count || !s.d_tree_path) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating LFM speculative conv commit buffers");
            }
            if (!s.use_dflash2) {
                std::vector<int32_t> id_path(path_rows);
                for (size_t i = 0; i < path_rows; ++i) id_path[i] = static_cast<int32_t>(i);
                if (hipMemcpy(s.d_tree_path, id_path.data(), path_rows * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "failed initializing linear conv commit path");
                }
            }
        }
        if (s.use_dflash2) {
            const size_t rows = static_cast<size_t>(s.dcfg.block_size - 1);
            s.d_dflash_cand = draft_alloc(rows * 16u * sizeof(int32_t));
            s.d_dflash_scores = draft_alloc(rows * 16u * 16u * sizeof(float));
            const size_t tree_rows = static_cast<size_t>(s.draft_B);
            s.d_tree_tokens = draft_alloc(tree_rows * sizeof(int32_t));
            s.d_tree_parent = draft_alloc(tree_rows * sizeof(int32_t));
            s.d_tree_depth = draft_alloc(tree_rows * sizeof(int32_t));
            s.d_tree_anc = draft_alloc(tree_rows * sizeof(int32_t));
            s.d_compact_status = draft_alloc(sizeof(int32_t));
            if (!s.d_dflash_cand || !s.d_dflash_scores ||
                !s.d_tree_tokens || !s.d_tree_parent || !s.d_tree_depth || !s.d_tree_anc ||
                !s.d_compact_status) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating DFlash2 selector/tree buffers");
            }
            if (hipHostMalloc(&s.h_dflash_cand, rows * 16u * sizeof(int32_t), 0) != hipSuccess ||
                hipHostMalloc(&s.h_dflash_scores, rows * 16u * 16u * sizeof(float), 0) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating pinned DFlash2 selector host buffers");
            }
        }
        if (s.draft_window_eff < static_cast<int64_t>(s.kv_seq_cap)) {
            const size_t kv_row_bytes = static_cast<size_t>(s.dcfg.num_kv_heads) * static_cast<size_t>(s.dcfg.head_dim) * sizeof(uint16_t);
            const size_t shift_rows = static_cast<size_t>(std::min<int64_t>(s.draft_window_eff, s.draft_kv_cap));
            s.d_shift_tmp = draft_alloc(shift_rows * kv_row_bytes);
        }
        if (!s.d_verify_tok || !s.d_verify_logits || !s.d_verify_argmax || !s.d_verify_margin || !s.d_verify_hidden || !s.d_verify_hidden_pad ||
            !s.d_draft_hn || !s.d_draft_hn_pad || !s.d_draft_cos || !s.d_draft_sin ||
            !s.d_block_tok || !s.d_block_store_pos || !s.d_block_pos || !s.d_block_seq ||
            !s.d_prev_id || !s.d_ctx_pos_1 || !s.d_ctx_append_1 ||
            !s.d_ctx_pos_verify || !s.d_ctx_append_verify || !s.d_ctx_out_1 || !s.d_ctx_out_verify ||
            !s.d_draft_base_logits || !s.d_draft_base_argmax || !s.d_markov_logits || !s.d_draft_tokens ||
            (s.use_chunked && (!s.d_ctx_pos_chunk || !s.d_ctx_append_chunk || !s.d_ctx_out_chunk)) ||
            (s.dcfg.enable_confidence_head && s.dcfg.markov_rank > 0 && !s.d_conf_raw)) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating DSpark draft buffers");
        }
        std::vector<uint16_t> h_dcos, h_dsin;
        build_rope_tables_bf16(s.kv_seq_cap, static_cast<uint32_t>(s.dcfg.head_dim), s.dcfg.rope_theta, h_dcos, h_dsin);
        if (hipMemcpy(s.d_draft_cos, h_dcos.data(), h_dcos.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(s.d_draft_sin, h_dsin.data(), h_dsin.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemset(s.d_verify_hidden_pad, 0, static_cast<size_t>(s.pad_lm_m) * s.h_row_bytes) != hipSuccess ||
            hipMemset(s.d_draft_hn_pad, 0, static_cast<size_t>(s.pad_lm_m) * static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t)) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "failed initializing DSpark draft buffers");
        }
        KvCacheConfig dkv_cfg;
        dkv_cfg.num_layers = static_cast<uint32_t>(s.dcfg.num_layers);
        dkv_cfg.max_seq_len = s.draft_kv_cap;
        dkv_cfg.num_kv_heads = static_cast<uint32_t>(s.dcfg.num_kv_heads);
        dkv_cfg.head_dim = static_cast<uint32_t>(s.dcfg.head_dim);
        dkv_cfg.dtype = DType::BF16;
        dkv_cfg.max_batch_tokens = std::max<uint32_t>(16u, static_cast<uint32_t>(std::max<int64_t>(s.dcfg.block_size, s.verify_M)));
        if (Status st = KvCache::create(dkv_cfg, s.draft_kv); !st) return st;
    }

    if (!register_core_opset_v1(s.opset) || !register_core_opset_v2(s.opset)) {
        return Status::error(StatusCode::Internal, "failed registering core opsets");
    }
    if (Status st = register_flydsl_kernels_gfx1201(s.opset, s.kernels); !st) return st;
    s.kernels.init_modules();
    s.modules_initialized = true;

    if (s.use_lfm3 && s.loom_weights && !s.eng_cfg.audio_path.empty()) {
        s.audio_runner = std::make_unique<Lfm3AudioRunner>();
        if (Status st = s.audio_runner->load(s.eng_cfg.audio_path, *s.loom_weights,
                                             s.opset, s.kernels, s.eng_cfg.target_arch, s.dev_idx); !st) {
            return st;
        }
        s.has_audio = true;
        s.audio_summary = s.audio_runner->summary();
        if (s.audio_runner->container() && s.audio_runner->container()->find("model.depth_decoder.depth_linear.weight")) {
            auto aor = std::make_unique<Lfm3AudioOutputRunner>();
            if (Status st = aor->init(*s.audio_runner->container(), s.opset, s.kernels, s.eng_cfg.target_arch, s.dev_idx); st) {
                s.audio_out_runner = std::move(aor);
            }
        }
    }
    if (s.use_lfm3 && s.loom_weights && !s.eng_cfg.vision_path.empty()) {
        s.vision_runner = std::make_unique<Lfm3VisionRunner>();
        if (Status st = s.vision_runner->load(s.eng_cfg.vision_path, *s.loom_weights,
                                              s.opset, s.kernels, s.eng_cfg.target_arch, s.dev_idx); !st) {
            return st;
        }
        s.has_vision = true;
        s.vision_summary = s.vision_runner->summary();
    }

    if (hipStreamCreate(&s.stream) != hipSuccess) {
        return Status::error(StatusCode::BackendError, "hipStreamCreate failed");
    }

    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = s.eng_cfg.target_arch;
    opts.enable_hip_graph = s.eng_cfg.enable_hip_graph;

    const bool has_tier = (s.expert_tier && s.expert_tier->active());
    enum class TierHookMode { None = 0, DecodeRemap = 1, FullStage = 2, SparseVerify = 3 };
    auto attach_tier_hooks = [&](Executable& ex, TierHookMode mode, bool expect_les = false) -> Status {
        if (!has_tier || mode == TierHookMode::None) return Status::ok();
        std::vector<Executable::NodeHook> hooks;
        uint32_t moe_idx = 0;
        const auto& nodes = ex.nodes();
        ExpertTier* tier_ptr = s.expert_tier.get();
        bool waiting_for_pred = expect_les && tier_ptr->has_contiguous_next_moe(0u);
        if (s.use_inkling && mode == TierHookMode::FullStage && !nodes.empty()) {
            // Overlap L20 (1.02 GB) H2D staging with L0-19 compute (zero extra VRAM).
            Executable::NodeHook pf0;
            pf0.node_index = 0u;
            pf0.after_launch = [tier_ptr](void* const*, const LaunchContext&, void* st) -> Status {
                return tier_ptr->prefetch_full_layer(0u, st);
            };
            hooks.push_back(std::move(pf0));
        }
        for (uint32_t ni = 0; ni < static_cast<uint32_t>(nodes.size()); ++ni) {
            if (nodes[ni].qualified_name.find("moe_topk_route") == std::string::npos) continue;
            if (s.use_inkling) {
                // Inkling graphs contain resident NVFP4 L0-19 routes and
                // offloaded INT8 L20+ routes; only the latter exist in
                // ExpertTier. Apply this for every tier mode, not just
                // FullStage (DecodeRemap is used by --gpu-paging off).
                bool is_i8_layer = false;
                for (uint32_t nj = ni + 1u; nj < static_cast<uint32_t>(nodes.size()); ++nj) {
                    if (nodes[nj].qualified_name.find("moe_topk_route") != std::string::npos) break;
                    if (nodes[nj].qualified_name.find("inkling_moe_i8_w13_silu") != std::string::npos ||
                        nodes[nj].qualified_name.find("inkling_moe_i8_wmma") != std::string::npos) {
                        is_i8_layer = true;
                        break;
                    }
                }
                if (!is_i8_layer) continue;
            }
            Executable::NodeHook hk;
            hk.node_index = ni;
            if (waiting_for_pred) {
                const uint32_t target_mi = moe_idx + 1u;
                hk.after_launch = [tier_ptr, target_mi](void* const* bufs, const LaunchContext& ctx, void* st) -> Status {
                    if (ctx.num_outputs == 0 || !ctx.outputs) {
                        return Status::error(StatusCode::Internal, "LES pred moe_topk_route hook missing output desc");
                    }
                    const TensorDesc& ids = ctx.outputs[0];
                    return tier_ptr->enqueue_les_pred_copy(target_mi, bufs[ctx.num_inputs], ids.dims[0], ids.dims[1], st);
                };
                waiting_for_pred = false;
            } else {
                const uint32_t mi = moe_idx++;
                if (mode == TierHookMode::FullStage) {
                    hk.after_launch = [tier_ptr, mi](void* const*, const LaunchContext&, void* st) -> Status {
                        return tier_ptr->stage_full_layer(mi, st);
                    };
                } else if (mode == TierHookMode::SparseVerify) {
                    hk.after_launch = [tier_ptr, mi](void* const* bufs, const LaunchContext& ctx, void* st) -> Status {
                        if (ctx.num_outputs == 0 || !ctx.outputs) {
                            return Status::error(StatusCode::Internal, "moe_topk_route hook missing output desc");
                        }
                        const TensorDesc& ids = ctx.outputs[0];
                        return tier_ptr->stage_sparse_verify(mi, bufs[ctx.num_inputs], ids.dims[0], ids.dims[1], st);
                    };
                } else if (s.use_inkling && tier_ptr->cpu_miss()) {
                    int32_t q1_ni = -1;
                    int32_t add_ni = -1;
                    bool saw_w2 = false;
                    for (uint32_t nj = ni + 1u; nj < static_cast<uint32_t>(nodes.size()); ++nj) {
                        const auto& qn = nodes[nj].qualified_name;
                        if (qn.find("moe_topk_route") != std::string::npos) break;
                        if (q1_ni < 0 && qn.find("act_rwht_quant_a8") != std::string::npos) {
                            q1_ni = static_cast<int32_t>(nj);
                        } else if (qn.find("inkling_moe_i8_w2_reduce") != std::string::npos) {
                            saw_w2 = true;
                        } else if (saw_w2 && qn.find("core.add") != std::string::npos) {
                            add_ni = static_cast<int32_t>(nj);
                            break;
                        }
                    }
                    if (q1_ni < 0 || add_ni < 0) {
                        return Status::error(StatusCode::Internal,
                                             "CPU-miss hook missing act_rwht_quant_a8 or core.add node for moe layer " + std::to_string(mi));
                    }
                    hk.after_launch = [tier_ptr, mi](void* const* bufs, const LaunchContext& ctx, void*) -> Status {
                        if (ctx.num_outputs < 2 || !ctx.outputs) {
                            return Status::error(StatusCode::Internal, "CPU-miss moe_topk_route hook missing outputs");
                        }
                        const TensorDesc& ids = ctx.outputs[0];
                        tier_ptr->stage_cpu_miss_ptrs(mi, bufs[ctx.num_inputs], bufs[ctx.num_inputs + 1u],
                                                      ids.dims[0], ids.dims[1]);
                        return Status::ok();
                    };
                    Executable::NodeHook q1_hk;
                    q1_hk.node_index = static_cast<uint32_t>(q1_ni);
                    q1_hk.before_launch = [tier_ptr, mi](void* const* bufs, const LaunchContext& ctx, void* st) -> Status {
                        if (ctx.num_inputs == 0 || !bufs[0]) {
                            return Status::error(StatusCode::Internal, "CPU-miss act hook missing input");
                        }
                        return tier_ptr->launch_cpu_miss(mi, bufs[0], st);
                    };
                    Executable::NodeHook add_hk;
                    add_hk.node_index = static_cast<uint32_t>(add_ni);
                    add_hk.before_launch = [tier_ptr, mi](void* const*, const LaunchContext&, void* st) -> Status {
                        return tier_ptr->finish_cpu_miss(mi, st);
                    };
                    hooks.push_back(std::move(q1_hk));
                    hooks.push_back(std::move(add_hk));
                } else {
                    hk.after_launch = [tier_ptr, mi](void* const* bufs, const LaunchContext& ctx, void* st) -> Status {
                        if (ctx.num_outputs == 0 || !ctx.outputs) {
                            return Status::error(StatusCode::Internal, "moe_topk_route hook missing output desc");
                        }
                        const TensorDesc& ids = ctx.outputs[0];
                        return tier_ptr->prepare_and_remap(mi, bufs[ctx.num_inputs], ids.dims[0], ids.dims[1], st);
                    };
                }
                if (expect_les && moe_idx < tier_ptr->n_moe_layers()) {
                    waiting_for_pred = tier_ptr->has_contiguous_next_moe(moe_idx);
                }
            }
            hooks.push_back(std::move(hk));
        }
        if (moe_idx != s.expert_tier->n_moe_layers() || waiting_for_pred) {
            return Status::error(StatusCode::Internal,
                                 "ExpertTier hook count mismatch: got " + std::to_string(moe_idx) +
                                 " expected " + std::to_string(s.expert_tier->n_moe_layers()));
        }
        ex.set_node_hooks(std::move(hooks));
        ex.set_after_run_cleanup([tier_ptr]() { tier_ptr->release_all_layers(); });
        return Status::ok();
    };

    auto compile_capture = [&](Graph& gr, const std::vector<InputBind>& gbinds,
                               const std::vector<void*>& outs, Executable& ex,
                               std::unique_ptr<Bindings>& bptr,
                               bool allow_graph = true,
                               TierHookMode tier_mode = TierHookMode::None,
                               bool expect_les = false,
                               bool defer_storage = false) -> Status {
        CompileOptions local_opts = opts;
        local_opts.enable_hip_graph = opts.enable_hip_graph && allow_graph;
        local_opts.defer_storage = defer_storage;
        local_opts.defer_workspace = !defer_storage;
        if (Status st = Executable::compile(gr, s.opset, s.kernels, local_opts, ex); !st) return st;
        if (tier_mode != TierHookMode::None) {
            if (Status st = attach_tier_hooks(ex, tier_mode, expect_les); !st) return st;
        }
        bptr = std::make_unique<Bindings>(ex);
        for (const InputBind& ib : gbinds) {
            if (Status st = bptr->set_input(ib.idx, ib.ptr); !st) return st;
        }
        for (size_t oi = 0; oi < outs.size(); ++oi) {
            if (Status st = bptr->set_output(static_cast<uint32_t>(oi), outs[oi]); !st) return st;
        }
        if (local_opts.defer_workspace && ex.workspace_bytes() > 0) {
            s.shared_ws.bytes = std::max(s.shared_ws.bytes, ex.workspace_bytes());
        } else if (local_opts.enable_hip_graph) {
            if (Status st = ex.capture(*bptr, s.stream); !st) return st;
        }
        return Status::ok();
    };

    const std::vector<int32_t>* tap_layers_ptr = s.use_draft ? &s.dcfg.target_layer_ids : nullptr;
    const size_t n_taps = s.use_draft ? s.dcfg.target_layer_ids.size() : 0u;

    {
        Graph g;
        std::vector<InputBind> binds;
        Status bst = Status::ok();
        void* greedy_out = (s.d_greedy_tok && s.h_tok_pinned && s.h_greedy_tok)
                               ? s.d_greedy_tok : nullptr;
        if (s.use_zaya) {
            bst = build_zaya_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                           s.kv, s.kv_seq_cap, 1u, true, s.d_tok, s.d_cos, s.d_sin,
                                           s.d_zaya_state_conv, s.d_zaya_state_v, g, binds,
                                           0u, 0u, nullptr, nullptr, greedy_out, s.d_emb_1);
        } else if (s.use_inkling) {
            bst = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                              s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                              s.inkling_conv, 1u, s.d_tok, g, binds, greedy_out,
                                              has_tier ? s.expert_tier.get() : nullptr,
                                              false, true, InklingStage::Full, 0u, 0u, nullptr, nullptr, s.d_emb_1, nullptr,
                                              s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs, tap_layers_ptr);
        } else if (s.use_dory2) {
            bst = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                            s.kv, s.dory2_rt, 1u, true, s.d_tok, g, binds,
                                            greedy_out, s.d_emb_1);
        } else if (s.use_lfm3) {
            bst = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv, 1u, true,
                                           s.d_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                           s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                           s.lfm3_conv, g, binds, greedy_out, s.d_emb_1,
                                           s.use_dflash2 ? nullptr : tap_layers_ptr, false, s.use_dflash2);
        } else if (s.use_lfm2_moe) {
            bst = build_lfm2_moe_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                               s.eng_cfg.act_group, s.kv, 1u, true,
                                               s.d_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                               s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                               s.lfm3_conv, g, binds, greedy_out, s.d_emb_1,
                                               tap_layers_ptr, false,
                                               has_tier ? s.expert_tier.get() : nullptr, false);
        } else if (s.use_muse) {
            bst = build_muse_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                           s.kv_seq_cap, 1u, true, s.d_tok, s.d_cos, s.d_sin,
                                           s.d_muse_ones_h, s.d_muse_ones_d, s.d_muse_qscale_d,
                                           g, binds, greedy_out, s.d_emb_1,
                                           s.use_dflash2 ? nullptr : tap_layers_ptr);
        } else {
            bst = build_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.eng_cfg.act_group,
                                      s.kv, s.kv_seq_cap, 1u, true, s.d_tok, s.d_cos, s.d_sin,
                                      g, binds, tap_layers_ptr, greedy_out,
                                      has_tier ? s.expert_tier.get() : nullptr, false,
                                      has_tier && s.expert_tier->les_k() > 0u, s.d_emb_1);
        }
        if (!bst) return bst;
        std::vector<void*> outs = {s.d_logits};
        if (greedy_out) outs.push_back(greedy_out);
        if (!s.use_dflash2) {
            for (size_t t = 0; t < n_taps; ++t) outs.push_back(s.tap_decode[t]);
        }
        if (has_tier && s.expert_tier->les_k() > 0u) {
            for (uint32_t mi = 0; mi < s.expert_tier->n_moe_layers(); ++mi) {
                if (s.expert_tier->has_contiguous_next_moe(mi)) {
                    outs.push_back(s.expert_tier->les_pred_dev_ptr(mi + 1u));
                }
            }
        }
        if (s.use_inkling && has_tier && s.expert_tier->les_proto_active()) {
            const uint32_t n_les_outs = 5u + 2u * s.expert_tier->n_moe_layers();
            for (uint32_t k = 0; k < n_les_outs; ++k) {
                outs.push_back(s.expert_tier->les_proto_sink_dev_ptr(k));
            }
        }
        const bool use_gpu_page_exec = has_tier && s.expert_tier->gpu_paging();
        const char* trace_exp_path = std::getenv("LOOM_TRACE_EXPERTS");
        const bool do_trace_exp = s.use_inkling && trace_exp_path && trace_exp_path[0] != '\0';
        if (Status st = compile_capture(g, binds, outs, s.exec, s.b, (!has_tier || use_gpu_page_exec) && !do_trace_exp,
                                        (!has_tier || use_gpu_page_exec) ? TierHookMode::None : TierHookMode::DecodeRemap,
                                        has_tier && !use_gpu_page_exec && s.expert_tier->les_k() > 0u); !st) return st;
        if (do_trace_exp) {
            std::FILE* tf = std::fopen(trace_exp_path, "wb");
            if (!tf) return Status::error(StatusCode::Internal, std::string("failed opening LOOM_TRACE_EXPERTS: ") + trace_exp_path);
            auto tf_sp = std::shared_ptr<std::FILE>(tf, [](std::FILE* f) { if (f) std::fclose(f); });
            const auto& dnodes = s.exec.nodes();
            std::vector<Executable::NodeHook> thooks;
            uint32_t route_idx = 0u, router_idx = 0u;
            auto desc_numel = [](const TensorDesc& td) -> size_t {
                size_t n = 1u;
                for (uint32_t d = 0; d < td.rank; ++d) n *= static_cast<size_t>(td.dims[d]);
                return n;
            };
            for (uint32_t ni = 0; ni < static_cast<uint32_t>(dnodes.size()); ++ni) {
                const auto& qn = dnodes[ni].qualified_name;
                if (qn.find("inkling_router_bf16") != std::string::npos) {
                    const uint32_t ridx = router_idx++;
                    if (ridx == 20u || ridx == 28u || ridx == 36u || (ridx >= 40u && ridx <= 47u)) {
                        Executable::NodeHook hk;
                        hk.node_index = ni;
                        hk.after_launch = [tf_sp, ridx, desc_numel](void* const* bufs, const LaunchContext& ctx, void* st) -> Status {
                            const size_t h = desc_numel(ctx.inputs[0]);
                            std::vector<uint16_t> hb(h);
                            hipStream_t hs = static_cast<hipStream_t>(st);
                            if (hipMemcpyAsync(hb.data(), bufs[0], h * 2u, hipMemcpyDeviceToHost, hs) != hipSuccess ||
                                hipStreamSynchronize(hs) != hipSuccess) {
                                return Status::error(StatusCode::BackendError, "LOOM_TRACE_EXPERTS router D2H failed");
                            }
                            uint32_t hdr[4] = {2u, ridx, static_cast<uint32_t>(h), 0u};
                            std::fwrite(hdr, sizeof(uint32_t), 4, tf_sp.get());
                            std::fwrite(hb.data(), sizeof(uint16_t), h, tf_sp.get());
                            return Status::ok();
                        };
                        thooks.push_back(std::move(hk));
                    }
                } else if (qn.find("moe_topk_route") != std::string::npos) {
                    const uint32_t ridx = route_idx++;
                    Executable::NodeHook hk;
                    hk.node_index = ni;
                    hk.after_launch = [tf_sp, ridx, desc_numel](void* const* bufs, const LaunchContext& ctx, void* st) -> Status {
                        const size_t e = desc_numel(ctx.inputs[0]);
                        const size_t tk = desc_numel(ctx.outputs[0]);
                        std::vector<int32_t> ids(tk);
                        std::vector<float> wt(tk), rl(e);
                        hipStream_t hs = static_cast<hipStream_t>(st);
                        if (hipMemcpyAsync(rl.data(), bufs[0], e * 4u, hipMemcpyDeviceToHost, hs) != hipSuccess ||
                            hipMemcpyAsync(ids.data(), bufs[ctx.num_inputs], tk * 4u, hipMemcpyDeviceToHost, hs) != hipSuccess ||
                            hipMemcpyAsync(wt.data(), bufs[ctx.num_inputs + 1u], tk * 4u, hipMemcpyDeviceToHost, hs) != hipSuccess ||
                            hipStreamSynchronize(hs) != hipSuccess) {
                            return Status::error(StatusCode::BackendError, "LOOM_TRACE_EXPERTS route D2H failed");
                        }
                        uint32_t hdr[4] = {1u, ridx, static_cast<uint32_t>(e), static_cast<uint32_t>(tk)};
                        std::fwrite(hdr, sizeof(uint32_t), 4, tf_sp.get());
                        std::fwrite(ids.data(), sizeof(int32_t), tk, tf_sp.get());
                        std::fwrite(wt.data(), sizeof(float), tk, tf_sp.get());
                        std::fwrite(rl.data(), sizeof(float), e, tf_sp.get());
                        return Status::ok();
                    };
                    thooks.push_back(std::move(hk));
                }
            }
            std::fprintf(stderr, "[trace_experts] hooked %zu nodes (%u route, %u router) -> %s\n",
                         thooks.size(), route_idx, router_idx, trace_exp_path);
            s.exec.set_node_hooks(std::move(thooks));
            s.exec.set_after_run_cleanup([tf_sp]() { std::fflush(tf_sp.get()); });
        }
        s.greedy_graph_ok = (greedy_out != nullptr);
    }

    if (s.use_chunked) {
        const uint32_t n_blk_lm = s.cfg.n_layers_per_attn_res_block > 0 ? s.cfg.n_layers_per_attn_res_block : 6u;
        bool can_lm_pf = false;
        uint32_t lm_split = 0u, lm_n_epi = 0u, lm_n_bs = 0u;
        if (s.use_inkling && has_tier && (!s.use_draft || s.dcfg.dflare)) {
            lm_n_epi = s.expert_tier->n_moe_layers();
            lm_split = (s.cfg.num_hidden_layers > lm_n_epi) ? (s.cfg.num_hidden_layers - lm_n_epi) : 0u;
            can_lm_pf = (lm_n_epi > 0u && lm_split >= s.cfg.loop_core_end && lm_split < s.cfg.num_hidden_layers);
            for (uint32_t li = lm_split; can_lm_pf && li < s.cfg.num_hidden_layers; ++li) {
                if ((li % n_blk_lm) == 0u) can_lm_pf = false;
            }
            if (can_lm_pf) {
                // Count BlockAttentionResidual entries entering lm_split (prologue + last loop pass + pre-split epilogue).
                for (uint32_t li = 0u; li < s.cfg.loop_core_start; ++li) if ((li % n_blk_lm) == 0u) ++lm_n_bs;
                for (uint32_t li = s.cfg.loop_core_start; li < s.cfg.loop_core_end; ++li) if ((li % n_blk_lm) == 0u) ++lm_n_bs;
                for (uint32_t li = s.cfg.loop_core_end; li < lm_split; ++li) if ((li % n_blk_lm) == 0u) ++lm_n_bs;
                if (lm_n_bs == 0u) can_lm_pf = false;
            }
        }
        Graph lg;
        std::vector<InputBind> lbinds;
        if (can_lm_pf) {
            s.use_inkling_lm_pf = true;
            s.inkling_lm_split_layer = lm_split;
            s.inkling_lm_n_bs = lm_n_bs;
            s.inkling_lm_n_epi = lm_n_epi;
            const size_t H = static_cast<size_t>(s.cfg.hidden_size);
            const size_t I = static_cast<size_t>(s.cfg.moe_intermediate_size);
            const size_t TK = static_cast<size_t>(s.cfg.num_experts_per_tok);
            const size_t bs_bytes = static_cast<size_t>(s.chunk_size) * H * sizeof(float);
            const uint32_t e_grp_1 = s.expert_tier->max_group_experts(1u);
            const uint32_t e_grp_2 = s.expert_tier->max_group_experts(2u);
            const bool grp_stage = (!s.expert_tier->has_full_stage() &&
                                    (H % 128u) == 0u && (I % 128u) == 0u && ((I * 2u) % 128u) == 0u &&
                                    e_grp_1 > 0u);
            s.use_inkling_grp_stage = grp_stage;
            s.use_inkling_grp_db = grp_stage && (e_grp_2 > 0u);
            if (grp_stage) {
                s.inkling_grp_experts = s.use_inkling_grp_db ? e_grp_2 : e_grp_1;
                if (loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201__module_init() != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201__module_load(s.dev_idx) != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_moe_align_sort_int32_gfx1201__module_init() != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_moe_align_sort_int32_gfx1201__module_load(s.dev_idx) != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_inkling_moe_i8_w13_silu_wmma_bf16_gfx1201__module_init() != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_inkling_moe_i8_w13_silu_wmma_bf16_gfx1201__module_load(s.dev_idx) != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_inkling_moe_i8_w2_wmma_bf16_gfx1201__module_init() != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_inkling_moe_i8_w2_wmma_bf16_gfx1201__module_load(s.dev_idx) != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_inkling_moe_i8_w2_acc_bf16_gfx1201__module_init() != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_inkling_moe_i8_w2_acc_bf16_gfx1201__module_load(s.dev_idx) != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_moe_weighted_reduce_bf16_gfx1201__module_init() != FLYDSL_AOT_SUCCESS ||
                    loom_aot_flydsl_moe_weighted_reduce_bf16_gfx1201__module_load(s.dev_idx) != FLYDSL_AOT_SUCCESS) {
                    return Status::error(StatusCode::BackendError, "failed loading Inkling group-staged AOT kernels");
                }
                const size_t cs = static_cast<size_t>(s.chunk_size);
                if (hipMalloc(&s.d_ep_mlp_in, cs * s.h_row_bytes) != hipSuccess ||
                    hipMalloc(&s.d_ep_mlp_out, cs * s.h_row_bytes) != hipSuccess ||
                    hipMalloc(&s.d_ep_res_f, bs_bytes) != hipSuccess ||
                    hipMalloc(&s.d_ep_ids, cs * TK * sizeof(int32_t)) != hipSuccess ||
                    hipMalloc(&s.d_ep_w, cs * TK * sizeof(float)) != hipSuccess) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating Inkling group-stage epilogue buffers");
                }
            }
            if (hipMalloc(&s.d_lm_h_tmp, static_cast<size_t>(s.chunk_size) * s.h_row_bytes) != hipSuccess ||
                hipMalloc(&s.d_lm_h_1, s.h_row_bytes) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating Inkling layer-major h buffers");
            }
            s.d_lm_bs.assign(lm_n_bs, nullptr);
            s.d_lm_bs_1.assign(lm_n_bs, nullptr);
            for (uint32_t k = 0; k < lm_n_bs; ++k) {
                if (hipMalloc(&s.d_lm_bs[k], bs_bytes) != hipSuccess ||
                    hipMalloc(&s.d_lm_bs_1[k], H * sizeof(float)) != hipSuccess) {
                    return Status::error(StatusCode::OutOfMemory, "failed allocating Inkling layer-major bs buffers");
                }
            }
            // Build final attn_res + rmsnorm (M=1) once.
            {
                Graph ng;
                std::vector<InputBind> nbinds;
                if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                            s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                            s.inkling_conv, 1u, nullptr, ng, nbinds,
                                                            nullptr, nullptr, false, false,
                                                            InklingStage::FinalNorm, lm_split, 0u,
                                                            s.d_lm_h_1, &s.d_lm_bs_1, nullptr, nullptr,
                                                            s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                           nullptr); !st) return st;
                if (Status st = compile_capture(ng, nbinds, {s.d_h_last}, s.lm_norm_exec, s.lm_norm_bind, true); !st) return st;
            }
            // Build body + 1-layer epilogue graphs for {64, 256, 512, chunk_size}.
            ExpertTier* tier_ptr = s.expert_tier.get();
            std::vector<uint32_t> bucket_ms;
            for (uint32_t tm : {64u, 256u, 512u}) {
                if (tm < s.chunk_size) bucket_ms.push_back(tm);
            }
            bucket_ms.push_back(s.chunk_size);
            for (uint32_t bm : bucket_ms) {
                LoomEngine::Impl::InklingLmBucket bk;
                bk.m = bm;
                {
                    Graph bg;
                    std::vector<InputBind> bbinds;
                    if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                                s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                                s.inkling_conv, bm, s.d_chunk_tok, bg, bbinds,
                                                                nullptr, tier_ptr, true, false,
                                                                InklingStage::Body, lm_split, 0u,
                                                                nullptr, nullptr, s.d_emb_chunk, nullptr,
                                                                s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                           tap_layers_ptr); !st) return st;
                    std::vector<void*> bouts = {s.d_h_chunk};
                    for (uint32_t k = 0; k < lm_n_bs; ++k) bouts.push_back(s.d_lm_bs[k]);
                    if (tap_layers_ptr) {
                        const int32_t body_eff_end = static_cast<int32_t>(
                            s.cfg.num_hidden_layers +
                            (s.cfg.loop_num_passes > 1u ? (s.cfg.loop_num_passes - 1u) * (s.cfg.loop_core_end - s.cfg.loop_core_start) : 0u) -
                            lm_n_epi);
                        for (size_t tk = 0; tk < tap_layers_ptr->size() && tk < s.tap_chunk.size(); ++tk) {
                            if ((*tap_layers_ptr)[tk] < body_eff_end) {
                                bouts.push_back(s.tap_chunk[tk]);
                            }
                        }
                    }
                    if (Status st = compile_capture(bg, bbinds, bouts, bk.body_exec, bk.body_bind, false,
                                                    TierHookMode::None, false, true); !st) return st;
                    if (!grp_stage && !bk.body_exec.nodes().empty()) {
                        Executable::NodeHook pf0;
                        pf0.node_index = 0u;
                        pf0.after_launch = [tier_ptr](void* const*, const LaunchContext&, void* st) -> Status {
                            return tier_ptr->prefetch_full_layer(0u, st);
                        };
                        std::vector<Executable::NodeHook> bhooks;
                        bhooks.push_back(std::move(pf0));
                        bk.body_exec.set_node_hooks(std::move(bhooks));
                        bk.body_exec.set_after_run_cleanup([tier_ptr]() { tier_ptr->release_all_layers(); });
                    }
                }
                if (grp_stage) {
                    bk.epi_pre_exec.resize(lm_n_epi);
                    bk.epi_pre_bind.resize(lm_n_epi);
                    bk.epi_post_exec.resize(lm_n_epi);
                    bk.epi_post_bind.resize(lm_n_epi);
                    for (uint32_t mi = 0; mi < lm_n_epi; ++mi) {
                        const uint32_t li = lm_split + mi;
                        void* h_in_ptr = ((mi & 1u) != 0u) ? s.d_lm_h_tmp : s.d_h_chunk;
                        void* h_out_ptr = ((mi & 1u) != 0u) ? s.d_h_chunk : s.d_lm_h_tmp;
                        {
                            Graph preg;
                            std::vector<InputBind> prebinds;
                            if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                                        s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                                        s.inkling_conv, bm, nullptr, preg, prebinds,
                                                                        nullptr, tier_ptr, true, false,
                                                                        InklingStage::EpiPre, lm_split, li,
                                                                        h_in_ptr, &s.d_lm_bs, nullptr, nullptr,
                                                                        s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                           nullptr); !st) return st;
                            if (Status st = compile_capture(preg, prebinds,
                                                            {s.d_ep_mlp_in, s.d_ep_res_f, s.d_ep_ids, s.d_ep_w},
                                                            bk.epi_pre_exec[mi], bk.epi_pre_bind[mi], false,
                                                            TierHookMode::None, false, true); !st) return st;
                        }
                        {
                            Graph postg;
                            std::vector<InputBind> postbinds;
                            if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                                        s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                                        s.inkling_conv, bm, nullptr, postg, postbinds,
                                                                        nullptr, tier_ptr, true, false,
                                                                        InklingStage::EpiPost, lm_split, li,
                                                                        s.d_ep_mlp_out, nullptr, nullptr, s.d_ep_res_f,
                                                                        s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                           nullptr); !st) return st;
                            if (Status st = compile_capture(postg, postbinds, {h_out_ptr},
                                                            bk.epi_post_exec[mi], bk.epi_post_bind[mi], false,
                                                            TierHookMode::None, false, true); !st) return st;
                        }
                    }
                } else {
                    bk.epi_exec.resize(lm_n_epi);
                    bk.epi_bind.resize(lm_n_epi);
                    for (uint32_t mi = 0; mi < lm_n_epi; ++mi) {
                        const uint32_t li = lm_split + mi;
                        void* h_in_ptr = ((mi & 1u) != 0u) ? s.d_lm_h_tmp : s.d_h_chunk;
                        void* h_out_ptr = ((mi & 1u) != 0u) ? s.d_h_chunk : s.d_lm_h_tmp;
                        Graph eg;
                        std::vector<InputBind> ebinds;
                        if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                                    s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                                    s.inkling_conv, bm, nullptr, eg, ebinds,
                                                                    nullptr, tier_ptr, true, false,
                                                                    InklingStage::EpiLayer, lm_split, li,
                                                                    h_in_ptr, &s.d_lm_bs, nullptr, nullptr,
                                                                    s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                           nullptr); !st) return st;
                        if (Status st = compile_capture(eg, ebinds, {h_out_ptr}, bk.epi_exec[mi], bk.epi_bind[mi], false,
                                                        TierHookMode::None, false, true); !st) return st;
                        const auto& enodes = bk.epi_exec[mi].nodes();
                        std::vector<Executable::NodeHook> ehooks;
                        for (uint32_t ni = 0; ni < static_cast<uint32_t>(enodes.size()); ++ni) {
                            if (enodes[ni].qualified_name.find("moe_topk_route") == std::string::npos) continue;
                            Executable::NodeHook hk;
                            hk.node_index = ni;
                            hk.after_launch = [tier_ptr, mi](void* const*, const LaunchContext&, void* st) -> Status {
                                return tier_ptr->stage_full_layer(mi, st);
                            };
                            ehooks.push_back(std::move(hk));
                        }
                        if (ehooks.size() != 1u) {
                            return Status::error(StatusCode::Internal,
                                                 "Inkling layer-major epi hook mismatch on L" + std::to_string(li) +
                                                 ": got " + std::to_string(ehooks.size()));
                        }
                        bk.epi_exec[mi].set_node_hooks(std::move(ehooks));
                        bk.epi_exec[mi].set_after_run_cleanup([tier_ptr]() { tier_ptr->release_all_layers(); });
                    }
                }
                if (s.use_draft && s.dcfg.dflare && s.tap_chunk.size() >= 4u) {
                    void* final_h_buf = ((lm_n_epi & 1u) != 0u) ? s.d_lm_h_tmp : s.d_h_chunk;
                    Graph fng;
                    std::vector<InputBind> fnbinds;
                    if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                                s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                                s.inkling_conv, bm, nullptr, fng, fnbinds,
                                                                nullptr, nullptr, false, false,
                                                                InklingStage::FinalNorm, lm_split, 0u,
                                                                final_h_buf, &s.d_lm_bs, nullptr, nullptr,
                                                                s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                                nullptr); !st) return st;
                    if (Status st = compile_capture(fng, fnbinds, {s.tap_chunk[3]}, bk.final_norm_exec, bk.final_norm_bind, true); !st) return st;
                }
                s.lm_pf_buckets.push_back(std::move(bk));
            }
            // Share a single arena and workspace across all sequential body/epi bucket graphs.
            size_t max_arena = 0, max_ws = 0;
            for (const auto& bk : s.lm_pf_buckets) {
                max_arena = std::max(max_arena, bk.body_exec.arena_bytes());
                max_ws = std::max(max_ws, bk.body_exec.workspace_bytes());
                for (const auto& ex : bk.epi_exec) {
                    max_arena = std::max(max_arena, ex.arena_bytes());
                    max_ws = std::max(max_ws, ex.workspace_bytes());
                }
                for (const auto& ex : bk.epi_pre_exec) {
                    max_arena = std::max(max_arena, ex.arena_bytes());
                    max_ws = std::max(max_ws, ex.workspace_bytes());
                }
                for (const auto& ex : bk.epi_post_exec) {
                    max_arena = std::max(max_arena, ex.arena_bytes());
                    max_ws = std::max(max_ws, ex.workspace_bytes());
                }
            }
            if (grp_stage) {
                auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
                const size_t mp = static_cast<size_t>(s.chunk_size) * TK;
                const size_t grp_ws = a256(mp * I * 2u) + a256(mp * I) + 2u * a256(mp * 4u) +
                                      a256(static_cast<size_t>(s.chunk_size) * 4u);
                max_ws = std::max(max_ws, grp_ws);
            }
            if (max_arena > 0 && hipMalloc(&s.d_lm_arena, max_arena) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating shared Inkling layer-major arena");
            }
            if (max_ws > 0 && hipMalloc(&s.d_lm_ws, max_ws) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating shared Inkling layer-major workspace");
            }
            s.d_lm_arena_bytes = max_arena;
            s.d_lm_ws_bytes = max_ws;
            for (auto& bk : s.lm_pf_buckets) {
                if (Status st = bk.body_exec.bind_external_storage(s.d_lm_arena, max_arena, s.d_lm_ws, max_ws); !st) return st;
                for (auto& ex : bk.epi_exec) {
                    if (Status st = ex.bind_external_storage(s.d_lm_arena, max_arena, s.d_lm_ws, max_ws); !st) return st;
                }
                for (auto& ex : bk.epi_pre_exec) {
                    if (Status st = ex.bind_external_storage(s.d_lm_arena, max_arena, s.d_lm_ws, max_ws); !st) return st;
                }
                for (auto& ex : bk.epi_post_exec) {
                    if (Status st = ex.bind_external_storage(s.d_lm_arena, max_arena, s.d_lm_ws, max_ws); !st) return st;
                }
            }
            std::fprintf(stderr, "[lm_prefill] enabled: split=L%u epi=%u bs=%u buckets=%zu grp_stage=%u(E_grp=%u,db=%u) shared_arena=%.2f MiB shared_ws=%.2f MiB bs_tmp=%.2f MiB\n",
                         lm_split, lm_n_epi, lm_n_bs, s.lm_pf_buckets.size(),
                         grp_stage ? 1u : 0u, s.inkling_grp_experts, s.use_inkling_grp_db ? 1u : 0u,
                         static_cast<double>(max_arena) / (1024.0 * 1024.0),
                         static_cast<double>(max_ws) / (1024.0 * 1024.0),
                         static_cast<double>(bs_bytes * lm_n_bs + static_cast<size_t>(s.chunk_size) * s.h_row_bytes) / (1024.0 * 1024.0));
            if (Status st = build_inkling_lm_head_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                        s.d_h_last, lg, lbinds); !st) return st;
            if (Status st = compile_capture(lg, lbinds, {s.d_logits}, s.lm_exec, s.lm_b); !st) return st;
        } else {
            Graph pg;
            std::vector<InputBind> pbinds;
            Status pbst = Status::ok();
            if (s.use_zaya) {
                pbst = build_zaya_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                s.kv, s.kv_seq_cap, s.chunk_size, false, s.d_chunk_tok, s.d_cos, s.d_sin,
                                                s.d_zaya_state_conv, s.d_zaya_state_v, pg, pbinds,
                                                0u, 0u, nullptr, nullptr, nullptr, s.d_emb_chunk);
            } else if (s.use_inkling) {
                pbst = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                   s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                   s.inkling_conv, s.chunk_size, s.d_chunk_tok, pg, pbinds,
                                                   nullptr, has_tier ? s.expert_tier.get() : nullptr, true, false,
                                                   InklingStage::Full, 0u, 0u, nullptr, nullptr, s.d_emb_chunk, nullptr,
                                                   s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs, tap_layers_ptr);
            } else if (s.use_dory2) {
                pbst = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                 s.kv, s.dory2_rt, s.chunk_size, false, s.d_chunk_tok,
                                                 pg, pbinds, nullptr, s.d_emb_chunk);
            } else if (s.use_lfm3) {
                pbst = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv, s.chunk_size, false,
                                                s.d_chunk_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                s.lfm3_conv, pg, pbinds, nullptr, s.d_emb_chunk,
                                                tap_layers_ptr, false);
            } else if (s.use_lfm2_moe) {
                pbst = build_lfm2_moe_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                    s.eng_cfg.act_group, s.kv, s.chunk_size, false,
                                                    s.d_chunk_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                    s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                    s.lfm3_conv, pg, pbinds, nullptr, s.d_emb_chunk,
                                                    tap_layers_ptr, false,
                                                    has_tier ? s.expert_tier.get() : nullptr, true);
            } else if (s.use_muse) {
                pbst = build_muse_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                                s.kv_seq_cap, s.chunk_size, false, s.d_chunk_tok,
                                                s.d_cos, s.d_sin, s.d_muse_ones_h, s.d_muse_ones_d,
                                                s.d_muse_qscale_d, pg, pbinds, nullptr, s.d_emb_chunk,
                                                tap_layers_ptr);
            } else {
                pbst = build_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.eng_cfg.act_group,
                                           s.kv, s.kv_seq_cap, s.chunk_size, false, s.d_chunk_tok, s.d_cos, s.d_sin,
                                           pg, pbinds, tap_layers_ptr, nullptr,
                                           has_tier ? s.expert_tier.get() : nullptr, true, false, s.d_emb_chunk);
            }
            if (!pbst) return pbst;
            std::vector<void*> pouts = {s.d_h_chunk};
            for (size_t t = 0; t < n_taps; ++t) pouts.push_back(s.tap_chunk[t]);
            if (Status st = compile_capture(pg, pbinds, pouts, s.pf_exec, s.pf_b, !has_tier,
                                            has_tier ? TierHookMode::FullStage : TierHookMode::None); !st) return st;
            if (s.use_inkling) {
                if (Status st = build_inkling_lm_head_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                            s.d_h_last, lg, lbinds); !st) return st;
            } else if (s.use_dory2) {
                if (Status st = build_lfm3_lm_head_graph(s.opset, s.cfg, *s.weights,
                                                         s.loom_weights.get(), s.d_h_last, lg, lbinds,
                                                         s.eng_cfg.act_group, "model.norm_f.weight"); !st) return st;
            } else if (s.use_lfm3 || s.use_lfm2_moe) {
                if (Status st = build_lfm3_lm_head_graph(s.opset, s.cfg, *s.weights,
                                                         s.loom_weights.get(), s.d_h_last, lg, lbinds,
                                                         s.eng_cfg.act_group); !st) return st;
            } else {
                if (Status st = build_lm_head_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.eng_cfg.act_group,
                                                    s.d_h_last, lg, lbinds); !st) return st;
            }
            if (Status st = compile_capture(lg, lbinds, {s.d_logits}, s.lm_exec, s.lm_b); !st) return st;
            // Zaya/Inkling/LFM hybrid: keep smaller padded-tail prefill graphs so a large default
            // chunk (e.g. 1024) does not pad short/medium prompts to the full chunk.
            const bool lfm_hybrid = s.use_lfm3 || s.use_lfm2_moe || s.use_dory2;
            if ((s.use_zaya || s.use_inkling || lfm_hybrid || s.use_muse) &&
                (!s.use_draft || ((s.use_lfm3 || s.use_muse) && s.dcfg.dflash2))) {
                const uint32_t zaya_ms[] = {64u, 256u, 512u};
                const uint32_t lfm3_ms[] = {16u, 32u, 64u, 256u, 512u};
                const uint32_t dory2_ms[] = {2u, 4u, 8u, 16u, 32u, 64u, 256u, 512u};
                const bool use_lfm_tiers = lfm_hybrid || s.use_muse;
                const uint32_t* tier_ms = s.use_dory2 ? dory2_ms : (use_lfm_tiers ? lfm3_ms : zaya_ms);
                const size_t n_tier_ms = s.use_dory2 ? (sizeof(dory2_ms) / sizeof(dory2_ms[0]))
                                                     : (use_lfm_tiers ? (sizeof(lfm3_ms) / sizeof(lfm3_ms[0]))
                                                                      : (sizeof(zaya_ms) / sizeof(zaya_ms[0])));
                for (size_t ti = 0; ti < n_tier_ms; ++ti) {
                    const uint32_t tm = tier_ms[ti];
                    if (tm >= s.chunk_size) continue;
                    Graph tg;
                    std::vector<InputBind> tbinds;
                    Status tbst = Status::ok();
                    if (s.use_inkling) {
                        tbst = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                           s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                           s.inkling_conv, tm, s.d_chunk_tok, tg, tbinds,
                                                           nullptr, has_tier ? s.expert_tier.get() : nullptr, true, false,
                                                           InklingStage::Full, 0u, 0u, nullptr, nullptr, s.d_emb_chunk, nullptr,
                                                           s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                           tap_layers_ptr);
                    } else if (s.use_dory2) {
                        tbst = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                         s.kv, s.dory2_rt, tm, false, s.d_chunk_tok,
                                                         tg, tbinds, nullptr, s.d_emb_chunk);
                    } else if (s.use_lfm3) {
                        tbst = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv, tm, false,
                                                        s.d_chunk_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                        s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                        s.lfm3_conv, tg, tbinds, nullptr, s.d_emb_chunk,
                                                        tap_layers_ptr, false);
                    } else if (s.use_lfm2_moe) {
                        tbst = build_lfm2_moe_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                            s.eng_cfg.act_group, s.kv, tm, false,
                                                            s.d_chunk_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                            s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                            s.lfm3_conv, tg, tbinds, nullptr, s.d_emb_chunk,
                                                            nullptr, false,
                                                            has_tier ? s.expert_tier.get() : nullptr, true);
                    } else if (s.use_muse) {
                        tbst = build_muse_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                                        s.kv_seq_cap, tm, false, s.d_chunk_tok, s.d_cos, s.d_sin,
                                                        s.d_muse_ones_h, s.d_muse_ones_d, s.d_muse_qscale_d,
                                                        tg, tbinds, nullptr, s.d_emb_chunk, tap_layers_ptr);
                    } else {
                        tbst = build_zaya_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                        s.kv, s.kv_seq_cap, tm, false, s.d_chunk_tok,
                                                        s.d_cos, s.d_sin, s.d_zaya_state_conv, s.d_zaya_state_v,
                                                        tg, tbinds, 0u, 0u, nullptr, nullptr, nullptr, s.d_emb_chunk);
                    }
                    if (!tbst) return tbst;
                    decltype(s.pf_tails)::value_type tp;
                    tp.m = tm;
                    std::vector<void*> touts = {s.d_h_chunk};
                    for (size_t t = 0; t < n_taps; ++t) touts.push_back(s.tap_chunk[t]);
                    if (Status st = compile_capture(tg, tbinds, touts, tp.exec, tp.bind, !has_tier,
                                                    has_tier ? TierHookMode::FullStage : TierHookMode::None); !st) return st;
                    s.pf_tails.push_back(std::move(tp));
                }
            }
        }
    }

    if (s.use_draft && !s.use_dflash2) {
        s.vf_execs.resize(static_cast<size_t>(s.verify_M));
        s.vf_bs.resize(static_cast<size_t>(s.verify_M));
        s.vf_gpu_paged.assign(static_cast<size_t>(s.verify_M), 0u);
        const bool use_gpu_page_exec = has_tier && s.expert_tier->gpu_paging();
        const bool vf_direct_pool =
            has_tier && (s.expert_tier->n_total() >=
                         std::min<uint32_t>(s.expert_tier->n_experts(),
                                            static_cast<uint32_t>(std::max<int64_t>(1, s.cfg.num_experts_per_tok) * s.verify_M)));
        for (int64_t mv = 1; mv <= s.verify_M; ++mv) {
            Graph vg;
            std::vector<InputBind> vbinds;
            const bool use_direct = vf_direct_pool ||
                                    (has_tier && s.expert_tier->n_total() >=
                                                     std::min<uint32_t>(s.expert_tier->n_experts(),
                                                                        static_cast<uint32_t>(std::max<int64_t>(1, s.cfg.num_experts_per_tok) * mv)));
            if (has_tier && !use_direct && !s.expert_tier->has_full_stage()) {
                const int64_t max_mv = static_cast<int64_t>(
                    std::max<uint32_t>(1u, s.expert_tier->n_total() / std::max<uint32_t>(1u, s.cfg.num_experts_per_tok)));
                if (mv > max_mv) {
                    const int64_t new_cap = std::max<int64_t>(0, max_mv - 1);
                    if (new_cap < s.draft_cap_limit) {
                        std::fprintf(stderr, "[loom_run] note: capping draft_cap %lld -> %lld (expert cache slots=%u, pf_stage=0)\n",
                                     static_cast<long long>(s.draft_cap_limit), static_cast<long long>(new_cap),
                                     s.expert_tier->n_total());
                        s.draft_cap_limit = new_cap;
                    }
                    break;
                }
            }
            const bool vf_paged = use_gpu_page_exec && use_direct;
            s.vf_gpu_paged[static_cast<size_t>(mv - 1)] = vf_paged ? 1u : 0u;
            if (s.use_inkling) {
                if (Status st = build_inkling_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                            s.kv, s.inkling_kv_k, s.inkling_kv_v, s.inkling_kv_caps,
                                                            s.inkling_conv, static_cast<uint32_t>(mv), s.d_verify_tok,
                                                            vg, vbinds, nullptr,
                                                            has_tier ? s.expert_tier.get() : nullptr,
                                                            !use_direct, false, InklingStage::Full, 0u, 0u,
                                                            nullptr, nullptr, s.d_emb_verify, nullptr,
                                                            s.use_inkling_kv_i8, &s.inkling_kv_ks, &s.inkling_kv_vs,
                                                            tap_layers_ptr); !st) return st;
            } else if (s.use_lfm2_moe) {
                if (Status st = build_lfm2_moe_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                             s.eng_cfg.act_group, s.kv, static_cast<uint32_t>(mv), false,
                                                             s.d_verify_tok, s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                             s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                             s.lfm3_conv, vg, vbinds, nullptr, s.d_emb_verify,
                                                             tap_layers_ptr, true,
                                                             has_tier ? s.expert_tier.get() : nullptr, !use_direct); !st) return st;
            } else {
                if (Status st = build_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.eng_cfg.act_group,
                                                    s.kv, s.kv_seq_cap, static_cast<uint32_t>(mv), false,
                                                    s.d_verify_tok, s.d_cos, s.d_sin, vg, vbinds, tap_layers_ptr, nullptr,
                                                    has_tier ? s.expert_tier.get() : nullptr, !use_direct, false, s.d_emb_verify); !st) return st;
            }
            std::vector<void*> vouts = {s.d_verify_hidden};
            for (size_t t = 0; t < n_taps; ++t) vouts.push_back(s.tap_verify[t]);
            if (s.use_lfm2_moe) {
                for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                    if (s.cfg.lfm3_layer_kind(l) == 0u) vouts.push_back(s.dflash2_conv_gated[l]);
                }
            }
            const TierHookMode vf_mode = !has_tier ? TierHookMode::None
                                                   : (vf_paged ? TierHookMode::None
                                                               : (use_direct ? TierHookMode::DecodeRemap : TierHookMode::SparseVerify));
            if (Status st = compile_capture(vg, vbinds, vouts, s.vf_execs[static_cast<size_t>(mv - 1)],
                                            s.vf_bs[static_cast<size_t>(mv - 1)], !has_tier || vf_paged, vf_mode, false); !st) return st;
        }
        if (s.use_lfm2_moe) {
            Graph cmg;
            std::vector<InputBind> cmbinds;
            const int64_t conv_k = static_cast<int64_t>(s.cfg.conv_cache_size ? s.cfg.conv_cache_size : 3u);
            if (Status st = build_dflash2_commit_graph(s.opset, s.cfg, s.lfm3_conv_backup,
                                                       s.dflash2_conv_gated, s.d_spec_count, s.d_tree_path,
                                                       cmg, cmbinds, nullptr, conv_k, s.verify_M); !st) return st;
            std::vector<void*> couts;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) == 0u) couts.push_back(s.lfm3_conv[l]);
            }
            if (Status st = compile_capture(cmg, cmbinds, couts,
                                            s.dflash2_commit_exec, s.dflash2_commit_b); !st) return st;
        }
        {
            Graph vlg;
            std::vector<InputBind> vlbinds;
            if (Status st = build_lmhead_pad_graph(s.opset, s.cfg, s.dcfg, *s.weights, *s.weights, s.loom_weights.get(),
                                                   !s.use_inkling, s.d_verify_hidden_pad, vlg, vlbinds, true); !st) return st;
            if (Status st = compile_capture(vlg, vlbinds, {s.d_verify_logits, s.d_verify_argmax},
                                            s.vf_lm_exec, s.vf_lm_b); !st) return st;
        }
        {
            Graph cg;
            std::vector<InputBind> cbinds;
            Status cst = s.dcfg.dflare
                ? build_dflare_context_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                             s.draft_kv, 1, s.kv_seq_cap, s.tap_decode,
                                             s.d_ctx_pos_1, s.d_ctx_append_1, s.d_draft_cos, s.d_draft_sin,
                                             cg, cbinds)
                : build_draft_context_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                            s.draft_kv, 1, s.kv_seq_cap, s.tap_decode,
                                            s.d_ctx_pos_1, s.d_ctx_append_1, s.d_draft_cos, s.d_draft_sin,
                                            cg, cbinds);
            if (!cst) return cst;
            if (Status st = compile_capture(cg, cbinds, {s.d_ctx_out_1}, s.ctx1_exec, s.ctx1_b); !st) return st;
        }
        {
            Graph cg;
            std::vector<InputBind> cbinds;
            Status cst = s.dcfg.dflare
                ? build_dflare_context_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                             s.draft_kv, s.verify_M, s.kv_seq_cap, s.tap_verify,
                                             s.d_ctx_pos_verify, s.d_ctx_append_verify, s.d_draft_cos, s.d_draft_sin,
                                             cg, cbinds)
                : build_draft_context_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                            s.draft_kv, s.verify_M, s.kv_seq_cap, s.tap_verify,
                                            s.d_ctx_pos_verify, s.d_ctx_append_verify, s.d_draft_cos, s.d_draft_sin,
                                            cg, cbinds);
            if (!cst) return cst;
            if (Status st = compile_capture(cg, cbinds, {s.d_ctx_out_verify}, s.ctx_verify_exec, s.ctx_verify_b); !st) return st;
        }
        if (s.use_chunked) {
            Graph cg;
            std::vector<InputBind> cbinds;
            Status cst = s.dcfg.dflare
                ? build_dflare_context_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                             s.draft_kv, s.chunk_size, s.kv_seq_cap, s.tap_chunk,
                                             s.d_ctx_pos_chunk, s.d_ctx_append_chunk, s.d_draft_cos, s.d_draft_sin,
                                             cg, cbinds)
                : build_draft_context_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                            s.draft_kv, s.chunk_size, s.kv_seq_cap, s.tap_chunk,
                                            s.d_ctx_pos_chunk, s.d_ctx_append_chunk, s.d_draft_cos, s.d_draft_sin,
                                            cg, cbinds);
            if (!cst) return cst;
            if (Status st = compile_capture(cg, cbinds, {s.d_ctx_out_chunk}, s.ctx_chunk_exec, s.ctx_chunk_b); !st) return st;
        }
        {
            Graph bg;
            std::vector<InputBind> bbinds;
            if (Status st = build_draft_block_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                                    *s.weights, s.draft_kv, s.kv_seq_cap,
                                                    s.d_block_tok, s.d_block_pos, s.d_block_store_pos, s.d_block_seq,
                                                    s.d_draft_cos, s.d_draft_sin, bg, bbinds, s.d_emb_block); !st) return st;
            if (Status st = compile_capture(bg, bbinds, {s.d_draft_hn}, s.block_exec, s.block_b); !st) return st;

            Graph dlg;
            std::vector<InputBind> dlbinds;
            const WeightStore* draft_head_w = s.weights;
            const LoomContainer* draft_head_loom = s.loom_weights.get();
            if (find_weight_any(*s.draft_weights, "lm_head.weight") != nullptr) {
                draft_head_w = s.draft_weights;
                draft_head_loom = s.draft_loom.get();
            }
            const bool base_argmax = s.dcfg.markov_rank <= 0;
            if (Status st = build_lmhead_pad_graph(s.opset, s.cfg, s.dcfg, *s.weights, *draft_head_w, draft_head_loom,
                                                   false, s.d_draft_hn_pad, dlg, dlbinds, base_argmax); !st) return st;
            if (base_argmax) {
                if (Status st = compile_capture(dlg, dlbinds, {s.d_draft_base_logits, s.d_draft_base_argmax},
                                                s.draft_lm_exec, s.draft_lm_b); !st) return st;
            } else if (Status st = compile_capture(dlg, dlbinds, {s.d_draft_base_logits},
                                                   s.draft_lm_exec, s.draft_lm_b); !st) return st;
        }
        if (s.dcfg.markov_rank > 0) {
            std::string w2_actual;
            const WeightTensor* w1_wt = find_weight_any(*s.draft_weights, "markov_head.markov_w1.weight");
            const WeightTensor* w2_wt = find_weight_any(*s.draft_weights, "markov_head.markov_w2.weight", &w2_actual);
            const LoomQuantEntry* w2_qe = (s.draft_loom && w2_wt) ? s.draft_loom->find_quant_for_tensor(w2_actual) : nullptr;
            const WeightTensor* ws2_wt = (w2_qe && !w2_qe->scale_tensor.empty())
                                             ? find_weight_any(*s.draft_weights, w2_qe->scale_tensor) : nullptr;
            if (!s.dcfg.dflare &&
                s.eng_cfg.conf_threshold <= 0.0 && s.dcfg.markov_rank == 256 &&
                w1_wt && w1_wt->desc.dtype == DType::BF16 && w1_wt->desc.dims[1] == 256 &&
                w2_wt && w2_wt->desc.dtype == DType::INT8 && w2_wt->desc.dims[1] == 256 &&
                ws2_wt && ws2_wt->desc.dtype == DType::FP16) {
                std::vector<int64_t> mk_caps;
                if (s.eng_cfg.draft_cap < 0 && s.draft_B >= 5) {
                    s.adaptive_draft_cap = true;
                    mk_caps.push_back(std::max<int64_t>(1, s.draft_B - 2));
                    mk_caps.push_back(std::max<int64_t>(2, s.draft_B - 1));
                } else {
                    mk_caps.push_back(std::min<int64_t>(s.draft_B, s.draft_cap_limit));
                }
                s.fast_markov_steps = mk_caps.back();
                s.markov_chain_caps = mk_caps;
                s.markov_chain_execs.resize(mk_caps.size());
                s.markov_chain_bs.resize(mk_caps.size());
                for (size_t mi = 0; mi < mk_caps.size(); ++mi) {
                    const int64_t steps = mk_caps[mi];
                    Graph mcg;
                    GraphBuilder mgb(s.opset, "core", 2);
                    std::vector<InputBind> mcbinds;
                    DraftGraphIo mio{mgb, mcbinds};
                    uint32_t prev_tid = 0, base_tid = 0, w1_tid = 0, w2_tid = 0, ws2_tid = 0;
                    if (Status st = mio.bind_in("prev_id", TensorDesc::make_dense(DType::INT32, {1}), s.d_prev_id, prev_tid); !st) return st;
                    if (Status st = mio.bind_in("base_logits", TensorDesc::make_dense(DType::BF16, {steps, s.dcfg.draft_vocab_size}),
                                                s.d_draft_base_logits, base_tid); !st) return st;
                    if (Status st = mio.bind_weight(*s.draft_weights, "markov_head.markov_w1.weight", w1_tid); !st) return st;
                    if (Status st = mio.bind_weight(*s.draft_weights, "markov_head.markov_w2.weight", w2_tid); !st) return st;
                    if (Status st = mio.bind_weight(*s.draft_weights, w2_qe->scale_tensor, ws2_tid); !st) return st;
                    std::vector<uint32_t> mouts_tid;
                    if (Status st = mgb.add_node("core", "markov_i8_w8a8_chain",
                                                 {prev_tid, base_tid, w1_tid, w2_tid, ws2_tid}, 1, AttrMap{}, {}, mouts_tid); !st) return st;
                    if (Status st = mgb.mark_output(mouts_tid[0], "draft_tokens"); !st) return st;
                    if (Status st = mgb.finalize(mcg); !st) return st;
                    if (Status st = compile_capture(mcg, mcbinds, {s.d_draft_tokens},
                                                    s.markov_chain_execs[mi], s.markov_chain_bs[mi]); !st) return st;
                }
                s.use_fast_markov = true;
                s.draft_info.fast_markov = true;
                s.draft_info.fast_markov_steps = s.fast_markov_steps;
                s.draft_info.fast_markov_ws_bytes = s.markov_chain_execs[0].workspace_bytes();
            } else if (s.dcfg.dflare) {
                const size_t B = static_cast<size_t>(s.draft_B);
                const size_t n_steps = B > 1u ? (B - 1u) : 1u;
                s.markov_execs.resize(n_steps);
                s.markov_bs.resize(n_steps);
                for (size_t i = 0; i < n_steps; ++i) {
                    Graph mg;
                    std::vector<InputBind> mbinds;
                    const size_t hr_idx = std::min<size_t>(i + 1u, B > 0 ? B - 1u : 0u);
                    void* hidden_row_ptr = static_cast<uint8_t*>(s.d_draft_hn_pad) +
                                           hr_idx * static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                    void* state_in_ptr = ((i & 1u) == 0u) ? s.d_dflare_state : s.d_dflare_next_state;
                    void* state_out_ptr = ((i & 1u) == 0u) ? s.d_dflare_next_state : s.d_dflare_state;
                    void* prev_id_ptr = (i == 0u) ? s.d_prev_id
                                                  : static_cast<int32_t*>(s.d_draft_tokens) + (i - 1u);
                    void* tok_out_ptr = static_cast<int32_t*>(s.d_draft_tokens) + i;
                    if (Status st = build_dflare_markov_step_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                                                   *s.weights, s.loom_weights.get(),
                                                                   state_in_ptr, prev_id_ptr,
                                                                   hidden_row_ptr, s.d_dflare_ctx_row,
                                                                   mg, mbinds); !st) return st;
                    if (Status st = compile_capture(mg, mbinds, {state_out_ptr, tok_out_ptr},
                                                    s.markov_execs[i], s.markov_bs[i]); !st) return st;
                }
            } else {
                const size_t B = static_cast<size_t>(s.draft_B);
                s.markov_execs.resize(B);
                s.markov_bs.resize(B);
                const size_t row_bytes_logits = static_cast<size_t>(s.dcfg.draft_vocab_size) * sizeof(uint16_t);
                for (size_t i = 0; i < B; ++i) {
                    Graph mg;
                    std::vector<InputBind> mbinds;
                    void* base_row_ptr = static_cast<uint8_t*>(s.d_draft_base_logits) + i * row_bytes_logits;
                    const size_t hr_idx = std::min<size_t>(i + 1u, B > 0 ? B - 1u : 0u);
                    void* hidden_row_ptr = static_cast<uint8_t*>(s.d_draft_hn_pad) +
                                           hr_idx * static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                    if (Status st = build_draft_markov_step_graph(s.opset, s.dcfg, *s.draft_weights, s.draft_loom.get(),
                                                                  base_row_ptr, s.d_prev_id, hidden_row_ptr,
                                                                  s.dcfg.enable_confidence_head, mg, mbinds); !st) return st;
                    std::vector<void*> mouts = {s.d_markov_logits};
                    if (s.dcfg.enable_confidence_head) mouts.push_back(s.d_conf_raw);
                    if (Status st = compile_capture(mg, mbinds, mouts, s.markov_execs[i], s.markov_bs[i]); !st) return st;
                }
            }
        }
    }

    if (s.use_dflash2) {
        const int64_t n_taps = s.dcfg.target_layer_ids.size();
        Graph vg;
        std::vector<InputBind> vbinds;
        if (s.use_muse) {
            if (Status st = build_muse_decoder_graph(
                    s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                    s.kv_seq_cap, static_cast<uint32_t>(s.verify_M), false, s.d_tree_tokens,
                    s.d_cos, s.d_sin, s.d_muse_ones_h, s.d_muse_ones_d, s.d_muse_qscale_d,
                    vg, vbinds, nullptr, s.h_embed_pin ? s.d_emb_verify : nullptr,
                    &s.dcfg.target_layer_ids); !st) return st;
        } else {
            if (Status st = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                                     static_cast<uint32_t>(s.verify_M), false, s.d_tree_tokens,
                                                     s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                     s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                     s.lfm3_conv, vg, vbinds, nullptr, nullptr,
                                                     &s.dcfg.target_layer_ids, true, true,
                                                     true, s.d_tree_parent, s.d_tree_depth, s.d_tree_anc); !st) return st;
        }
        std::vector<void*> vouts = {s.d_verify_hidden};
        for (int64_t t = 0; t < n_taps; ++t) vouts.push_back(s.tap_verify[static_cast<size_t>(t)]);
        if (!s.use_muse) {
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) == 0u) vouts.push_back(s.dflash2_conv_gated[l]);
            }
        }
        if (Status st = compile_capture(vg, vbinds, vouts, s.dflash2_verify_exec, s.dflash2_verify_b); !st) return st;

        Graph vlg;
        std::vector<InputBind> vlbinds;
        if (s.use_muse) {
            if (Status st = build_muse_lm_head_m_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                       s.verify_M, s.d_verify_hidden, s.d_verify_logits,
                                                       s.d_verify_argmax, vlg, vlbinds); !st) return st;
        } else {
            if (Status st = build_lfm3_lm_head_m_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                       s.verify_M, s.d_verify_hidden, s.d_verify_logits,
                                                       s.d_verify_argmax, nullptr, vlg, vlbinds); !st) return st;
        }
        if (Status st = compile_capture(vlg, vlbinds, {s.d_verify_logits, s.d_verify_argmax},
                                        s.dflash2_verify_lm_exec, s.dflash2_verify_lm_b); !st) return st;

        {
            Graph cg;
            std::vector<InputBind> cbinds;
            if (Status st = build_dflash2_ctx_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights,
                                                    s.draft_loom.get(), s.draft_kv, s.verify_M,
                                                    s.tap_verify, s.d_ctx_pos_verify,
                                                    s.d_draft_cos, s.d_draft_sin, cg, cbinds,
                                                    s.d_tree_path); !st) return st;
            if (Status st = compile_capture(cg, cbinds, {s.d_ctx_out_verify},
                                            s.dflash2_ctx_verify_exec, s.dflash2_ctx_verify_b); !st) return st;
        }
        std::vector<uint32_t> ctx_ms;
        ctx_ms.push_back(s.chunk_size);
        for (const auto& tp : s.pf_tails) ctx_ms.push_back(tp.m);
        std::sort(ctx_ms.begin(), ctx_ms.end());
        ctx_ms.erase(std::unique(ctx_ms.begin(), ctx_ms.end()), ctx_ms.end());
        for (uint32_t m : ctx_ms) {
            Graph cg;
            std::vector<InputBind> cbinds;
            if (Status st = build_dflash2_ctx_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights,
                                                    s.draft_loom.get(), s.draft_kv, static_cast<int64_t>(m),
                                                    s.tap_chunk, s.kv.pos_ids_ptr(),
                                                    s.d_draft_cos, s.d_draft_sin, cg, cbinds); !st) return st;
            Impl::DFlash2PrefillCtx ctx;
            ctx.m = m;
            if (Status st = compile_capture(cg, cbinds, {s.d_ctx_out_chunk}, ctx.exec, ctx.bind); !st) return st;
            s.dflash2_pf_ctx.push_back(std::move(ctx));
        }
        {
            Graph bg;
            std::vector<InputBind> bbinds;
            if (Status st = build_dflash2_block_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights,
                                                      s.draft_loom.get(), *s.weights, s.draft_kv,
                                                      s.d_block_tok, s.d_block_pos, s.d_block_seq,
                                                      s.d_draft_cos, s.d_draft_sin, bg, bbinds,
                                                      s.h_embed_pin ? s.d_emb_block : nullptr); !st) return st;
            if (Status st = compile_capture(bg, bbinds, {s.d_draft_hn},
                                            s.dflash2_block_exec, s.dflash2_block_b); !st) return st;
        }
        {
            Graph hg;
            std::vector<InputBind> hbinds;
            if (s.use_muse) {
                if (Status st = build_dflash2_chain_head_graph(s.opset, s.cfg, s.dcfg, *s.weights,
                                                               s.loom_weights.get(), s.d_draft_hn,
                                                               hg, hbinds); !st) return st;
                if (Status st = compile_capture(hg, hbinds, {s.d_tree_tokens},
                                                s.dflash2_head_exec, s.dflash2_head_b); !st) return st;
            } else {
                if (Status st = build_dflash2_head_graph(s.opset, s.cfg, s.dcfg, *s.draft_weights,
                                                         s.draft_loom.get(), *s.weights, s.loom_weights.get(),
                                                         s.d_draft_hn, s.d_prev_id, hg, hbinds); !st) return st;
                if (Status st = compile_capture(hg, hbinds,
                                                {s.d_tree_tokens, s.d_tree_parent, s.d_tree_depth, s.d_tree_anc},
                                                s.dflash2_head_exec, s.dflash2_head_b); !st) return st;
            }
        }
        if (!s.use_muse) {
            Graph cmg;
            std::vector<InputBind> cmbinds;
            if (Status st = build_dflash2_commit_graph(s.opset, s.cfg, s.lfm3_conv_backup,
                                                       s.dflash2_conv_gated, s.d_spec_count, s.d_tree_path,
                                                       cmg, cmbinds); !st) return st;
            std::vector<void*> couts;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) == 0u) couts.push_back(s.lfm3_conv[l]);
            }
            if (Status st = compile_capture(cmg, cmbinds, couts,
                                            s.dflash2_commit_exec, s.dflash2_commit_b); !st) return st;
        }
        if (!s.use_muse) {
            GraphBuilder kgb(s.opset, "core", 2);
            Graph kg;
            std::vector<InputBind> kbinds;
            DraftGraphIo kio{kgb, kbinds};
            uint32_t path_tid = 0, count_tid = 0, base_tid = 0;
            if (Status st = kio.bind_in("path", TensorDesc::make_dense(DType::INT32, {16}), s.d_tree_path, path_tid); !st) return st;
            if (Status st = kio.bind_in("count", TensorDesc::make_dense(DType::INT32, {1}), s.d_spec_count, count_tid); !st) return st;
            if (Status st = kio.bind_in("base_pos", TensorDesc::make_dense(DType::INT32, {s.verify_M}), s.kv.pos_ids_ptr(), base_tid); !st) return st;
            uint32_t last_status = kInvalidId;
            uint32_t next_kv_slot = 0u;
            for (uint32_t l = 0; l < s.cfg.num_hidden_layers; ++l) {
                if (s.cfg.lfm3_layer_kind(l) == 0u) continue;
                const uint32_t kv_slot = next_kv_slot++;
                if (kv_slot >= s.kv.config().num_layers) {
                    return Status::error(StatusCode::Internal, "LFM3 DFlash2 KV compact slot out of bounds");
                }
                uint32_t kc = 0, vc = 0;
                if (Status st = kio.bind_in("l" + std::to_string(l) + ".k_cache", s.kv.kv_desc(),
                                            s.kv.layer_k(kv_slot), kc); !st) return st;
                if (Status st = kio.bind_in("l" + std::to_string(l) + ".v_cache", s.kv.kv_desc(),
                                            s.kv.layer_v(kv_slot), vc); !st) return st;
                std::vector<uint32_t> ko;
                if (Status st = kgb.add_node("core", "kv_tree_compact", {kc, vc, path_tid, count_tid, base_tid}, 1, AttrMap{}, {}, ko); !st) return st;
                last_status = ko[0];
            }
            if (last_status != kInvalidId) {
                if (Status st = kgb.mark_output(last_status, "compact_status"); !st) return st;
                if (Status st = kgb.finalize(kg); !st) return st;
                if (Status st = compile_capture(kg, kbinds, {s.d_compact_status},
                                                s.dflash2_compact_exec, s.dflash2_compact_b); !st) return st;
            }
        }
    }

    if (s.use_sf) {
        {
            Graph sg;
            std::vector<InputBind> sbinds;
            if (Status st = build_zaya_decoder_graph(
                    s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv, s.kv_seq_cap,
                    static_cast<uint32_t>(s.sf_M), false, s.d_sf_tok, s.d_cos, s.d_sin,
                    s.d_zaya_state_conv, s.d_zaya_state_v, sg, sbinds,
                    static_cast<uint32_t>(s.sf_verify_rows), static_cast<uint32_t>(s.sf_canvas_rows),
                    s.d_sf_pos, s.d_sf_kvpos, nullptr, s.d_emb_sf); !st) return st;
            if (Status st = compile_capture(sg, sbinds, {s.d_sf_hidden}, s.sf_exec, s.sf_b); !st) return st;
        }
        {
            Graph vg;
            std::vector<InputBind> vbinds;
            const std::string lm_name = choose_lm_head_weight_name(s.cfg, *s.weights);
            if (Status st = build_zaya_sf_head_graph(
                    s.opset, s.cfg, *s.weights, s.loom_weights.get(), lm_name, s.sf_pad_m,
                    s.d_sf_verify_hidden_pad, true, vg, vbinds); !st) return st;
            if (Status st = compile_capture(vg, vbinds, {s.d_sf_verify_logits, s.d_sf_verify_argmax},
                                            s.sf_verify_lm_exec, s.sf_verify_lm_b); !st) return st;
        }
        {
            Graph dg;
            std::vector<InputBind> dbinds;
            if (Status st = build_zaya_sf_head_graph(
                    s.opset, s.cfg, *s.weights, s.loom_weights.get(), "diffusion_output_layer.weight",
                    s.sf_pad_m, s.d_sf_draft_hidden_pad, false, dg, dbinds); !st) return st;
            if (Status st = compile_capture(dg, dbinds, {s.d_sf_draft_logits},
                                            s.sf_draft_head_exec, s.sf_draft_head_b); !st) return st;
        }
        {
            Graph mg;
            GraphBuilder mgb(s.opset, "core", 2);
            std::vector<InputBind> mbinds;
            DraftGraphIo mio{mgb, mbinds};
            uint32_t prev_tid = 0, base_tid = 0, w1_tid = 0, w2_tid = 0, ws2_tid = 0;
            if (Status st = mio.bind_in("prev_id", TensorDesc::make_dense(DType::INT32, {1}),
                                        s.d_sf_prev_id, prev_tid); !st) return st;
            if (Status st = mio.bind_in("base_logits", TensorDesc::make_dense(
                                            DType::BF16, {s.sf_steps, static_cast<int64_t>(s.cfg.vocab_size)}),
                                        s.d_sf_draft_logits, base_tid); !st) return st;
            if (Status st = mio.bind_weight(*s.weights, "diffusion_markov_head.w1", w1_tid); !st) return st;
            if (Status st = mio.bind_weight(*s.weights, "diffusion_markov_head.w2", w2_tid); !st) return st;
            const LoomQuantEntry* w2qe = s.loom_weights->find_quant_for_tensor("diffusion_markov_head.w2");
            if (!w2qe || w2qe->scale_tensor.empty()) {
                return Status::error(StatusCode::VerifyFailed, "diffusion_markov_head.w2 missing QMET");
            }
            if (Status st = mio.bind_weight(*s.weights, w2qe->scale_tensor, ws2_tid); !st) return st;
            std::vector<uint32_t> mouts;
            if (Status st = mgb.add_node("core", "markov_i8_w8a8_chain",
                                         {prev_tid, base_tid, w1_tid, w2_tid, ws2_tid},
                                         1, AttrMap{}, {}, mouts); !st) return st;
            if (Status st = mgb.mark_output(mouts[0], "draft_tokens"); !st) return st;
            if (Status st = mgb.finalize(mg); !st) return st;
            if (Status st = compile_capture(mg, mbinds, {s.d_sf_draft_tokens},
                                            s.sf_markov_exec, s.sf_markov_b); !st) return st;
        }
    }

    if (s.use_dory2_loop_draft) {
        const uint32_t d = s.d2_spec_d;
        const uint32_t vn = s.d2_verify_n;
        KvCacheConfig dkv_cfg = kv_cfg;
        const uint32_t d_rec_mult = s.dory2_draft_rt.last_loop_kv ? 1u : s.d2_draft_loops;
        const uint32_t d_kv_layers = s.dory2_draft_rt.n_attn_in + d_rec_mult * s.dory2_draft_rt.n_attn_rec + s.dory2_draft_rt.n_attn_out;
        dkv_cfg.num_layers = d_kv_layers > 0u ? d_kv_layers : 1u;
        dkv_cfg.max_batch_tokens = std::max<uint32_t>(16u, s.chunk_size);
        if (Status st = KvCache::create(dkv_cfg, s.dory2_draft_kv); !st) return st;

        // Target verify reuses input_layers (0..n_in-1) from draft, so target snapshots
        // only cover rec+out GDP/conv slots (saves ~20% snapshot VRAM and rollback traffic).
        const size_t n_tgt_tot = s.dory2_rt.gdp_state_ptrs.size();
        const size_t gdp_slot_b = n_tgt_tot > 0u ? (s.dory2_rt.gdp_bytes / n_tgt_tot) : 0u;
        const size_t conv_slot_b = n_tgt_tot > 0u ? (s.dory2_rt.conv_bytes / n_tgt_tot) : 0u;
        s.d2_tgt_in_gdp_bytes = static_cast<size_t>(s.dory2_rt.n_gdp_in) * gdp_slot_b;
        s.d2_tgt_in_conv_bytes = static_cast<size_t>(s.dory2_rt.n_gdp_in) * conv_slot_b;
        const size_t tgt_ro_gdp_b = s.dory2_rt.gdp_bytes - s.d2_tgt_in_gdp_bytes;
        const size_t tgt_ro_conv_b = s.dory2_rt.conv_bytes - s.d2_tgt_in_conv_bytes;

        const size_t tgt_gdp_sn_b = static_cast<size_t>(d) * tgt_ro_gdp_b;
        const size_t tgt_conv_sn_b = static_cast<size_t>(d) * tgt_ro_conv_b;
        const size_t dft_gdp_sn_b = static_cast<size_t>(d) * s.dory2_draft_rt.gdp_bytes;
        const size_t dft_conv_sn_b = static_cast<size_t>(d) * s.dory2_draft_rt.conv_bytes;
        if (hipMalloc(&s.d2_tgt_gdp_snap, std::max<size_t>(256u, tgt_gdp_sn_b)) != hipSuccess ||
            hipMalloc(&s.d2_tgt_conv_snap, std::max<size_t>(256u, tgt_conv_sn_b)) != hipSuccess ||
            hipMalloc(&s.d2_dft_gdp_snap, std::max<size_t>(256u, dft_gdp_sn_b)) != hipSuccess ||
            hipMalloc(&s.d2_dft_conv_snap, std::max<size_t>(256u, dft_conv_sn_b)) != hipSuccess ||
            hipMalloc(&s.d2_dft_tok, sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d2_dft_logits, s.logits_bytes) != hipSuccess ||
            hipMalloc(&s.d2_dft_greedy, sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d2_dft_margin, sizeof(float)) != hipSuccess ||
            hipMalloc(&s.d2_dft_ih_1, s.h_row_bytes) != hipSuccess ||
            hipMalloc(&s.d2_dft_ih_m2, 2u * s.h_row_bytes) != hipSuccess ||
            hipMalloc(&s.d2_dft_ih_buf, static_cast<size_t>(vn) * s.h_row_bytes) != hipSuccess ||
            hipMalloc(&s.d2_dft_m2_tok, 2u * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d2_dft_m2_logits, 2u * s.logits_bytes) != hipSuccess ||
            hipMalloc(&s.d2_dft_m2_greedy, 2u * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d2_dft_m2_margin, 2u * sizeof(float)) != hipSuccess ||
            hipMalloc(&s.d2_vf_tok, static_cast<size_t>(vn) * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d2_vf_logits, static_cast<size_t>(vn) * s.logits_bytes) != hipSuccess ||
            hipMalloc(&s.d2_vf_argmax, static_cast<size_t>(vn) * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&s.d2_tgt_m1_logits, s.logits_bytes) != hipSuccess ||
            hipMalloc(&s.d2_tgt_m1_greedy, sizeof(int32_t)) != hipSuccess ||
            hipHostMalloc(&s.h_d2_dft_tok, 2u * sizeof(int32_t), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_dft_greedy, sizeof(int32_t), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_dft_margin, sizeof(float), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_dft_m2_tok, 2u * sizeof(int32_t), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_dft_m2_greedy, 2u * sizeof(int32_t), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_dft_m2_margin, 2u * sizeof(float), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_vf_tok, static_cast<size_t>(vn) * sizeof(int32_t), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_vf_argmax, static_cast<size_t>(vn) * sizeof(int32_t), 0) != hipSuccess ||
            hipHostMalloc(&s.h_d2_vf_logits, static_cast<size_t>(vn) * s.logits_bytes, 0) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating Dory2 loop_draft buffers");
        }
        if (s.h_embed_pin) {
            if (hipMalloc(&s.d2_dft_emb_1, s.h_row_bytes) != hipSuccess ||
                hipMalloc(&s.d2_dft_m2_emb, 2u * s.h_row_bytes) != hipSuccess ||
                hipMalloc(&s.d2_vf_emb, static_cast<size_t>(vn) * s.h_row_bytes) != hipSuccess ||
                hipHostMalloc(&s.h_d2_dft_m2_emb_pin, 2u * s.h_row_bytes, 0) != hipSuccess ||
                hipHostMalloc(&s.h_d2_vf_emb_pin, static_cast<size_t>(vn) * s.h_row_bytes, 0) != hipSuccess) {
                return Status::error(StatusCode::OutOfMemory, "failed allocating Dory2 loop_draft embed buffers");
            }
        }
        // Draft M=1 Full graph (emits input_h so verify skips input_layers 0..n_in-1).
        {
            Graph dg;
            std::vector<InputBind> dbinds;
            if (Status st = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                      s.dory2_draft_kv, s.dory2_draft_rt, 1u, true,
                                                      s.d2_dft_tok, dg, dbinds,
                                                      s.d2_dft_greedy, s.d2_dft_emb_1,
                                                      nullptr, nullptr, 0u,
                                                      Dory2GraphStage::Full, nullptr, true,
                                                      s.d2_dft_margin); !st) return st;
            if (Status st = compile_capture(dg, dbinds,
                                            {s.d2_dft_logits, s.d2_dft_greedy, s.d2_dft_margin, s.d2_dft_ih_1},
                                            s.d2_dft_dec_exec, s.d2_dft_dec_b); !st) return st;
        }
        // Shared M=1 input_layers (0..n_in-1) graph: writes draft's in slots & d2_dft_ih_1.
        {
            Graph ig;
            std::vector<InputBind> ibinds;
            if (Status st = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                      s.dory2_draft_kv, s.dory2_draft_rt, 1u, false,
                                                      s.d2_dft_tok, ig, ibinds,
                                                      nullptr, s.d2_dft_emb_1,
                                                      nullptr, nullptr, 0u,
                                                      Dory2GraphStage::InOnly); !st) return st;
            if (Status st = compile_capture(ig, ibinds, {s.d2_dft_ih_1},
                                            s.d2_in_m1_exec, s.d2_in_m1_b); !st) return st;
        }
        // Draft M=2 RecAndOut catch-up graph: batches [prev_draft_last, bonus] reusing both input_h rows.
        {
            Graph dg2;
            std::vector<InputBind> dbinds2;
            if (Status st = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                      s.dory2_draft_kv, s.dory2_draft_rt, 2u, true,
                                                      nullptr, dg2, dbinds2,
                                                      s.d2_dft_m2_greedy, nullptr,
                                                      nullptr, nullptr, 0u,
                                                      Dory2GraphStage::RecAndOut, s.d2_dft_ih_m2,
                                                      false, s.d2_dft_m2_margin); !st) return st;
            if (Status st = compile_capture(dg2, dbinds2,
                                            {s.d2_dft_m2_logits, s.d2_dft_m2_greedy, s.d2_dft_m2_margin},
                                            s.d2_dft_ro_m2_exec, s.d2_dft_ro_m2_b); !st) return st;
        }
        // Target M=1 RecAndOut graph for exact final-token AR tail fallback.
        {
            Graph tg1;
            std::vector<InputBind> tbinds1;
            if (Status st = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                      s.kv, s.dory2_rt, 1u, true,
                                                      nullptr, tg1, tbinds1,
                                                      s.d2_tgt_m1_greedy, nullptr,
                                                      nullptr, nullptr, 0u,
                                                      Dory2GraphStage::RecAndOut, s.d2_dft_ih_1); !st) return st;
            if (Status st = compile_capture(tg1, tbinds1, {s.d2_tgt_m1_logits, s.d2_tgt_m1_greedy},
                                            s.d2_tgt_ro_m1_exec, s.d2_tgt_ro_m1_b); !st) return st;
        }
        // Draft unpadded prefill tiers (reuses d_chunk_tok / d_emb_chunk / d_h_chunk after target prefill).
        if (s.use_chunked) {
            const uint32_t d2_ms[] = {2u, 4u, 8u, 16u, 32u, 64u, 256u, 512u};
            std::vector<uint32_t> tiers;
            for (uint32_t tm : d2_ms) {
                if (tm < s.chunk_size) tiers.push_back(tm);
            }
            tiers.push_back(s.chunk_size);
            for (uint32_t tm : tiers) {
                Graph pg;
                std::vector<InputBind> pbinds;
                if (Status st = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                          s.dory2_draft_kv, s.dory2_draft_rt, tm, false,
                                                          s.d_chunk_tok, pg, pbinds,
                                                          nullptr, s.d_emb_chunk); !st) return st;
                LoomEngine::Impl::TailPrefill tp;
                tp.m = tm;
                if (Status st = compile_capture(pg, pbinds, {s.d_h_chunk}, tp.exec, tp.bind); !st) return st;
                s.d2_dft_pf_tiers.push_back(std::move(tp));
            }
        }
        // Target M=2..d+1 RecAndOut verify graphs: skip input_layers (0..n_in-1) and
        // snapshot rec+out only. One graph per row count so short/early-stopped drafts
        // do not pay for unused rows.
        s.d2_vf_execs.resize(static_cast<size_t>(vn) + 1u);
        s.d2_vf_bs.resize(static_cast<size_t>(vn) + 1u);
        for (uint32_t mv = 2u; mv <= vn; ++mv) {
            Graph vg;
            std::vector<InputBind> vbinds;
            if (Status st = build_dory2_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(),
                                                      s.kv, s.dory2_rt, mv, true,
                                                      nullptr, vg, vbinds,
                                                      s.d2_vf_argmax, nullptr,
                                                      s.d2_tgt_gdp_snap, s.d2_tgt_conv_snap, d,
                                                      Dory2GraphStage::RecAndOut, s.d2_dft_ih_buf); !st) return st;
            if (Status st = compile_capture(vg, vbinds, {s.d2_vf_logits, s.d2_vf_argmax},
                                            s.d2_vf_execs[mv], s.d2_vf_bs[mv]); !st) return st;
        }
        const size_t snap_bytes = tgt_gdp_sn_b + tgt_conv_sn_b + dft_gdp_sn_b + dft_conv_sn_b;
        s.draft_info.loaded = true;
        s.draft_info.single_forward = false;
        s.draft_info.arch = "dory2-loop-draft";
        s.draft_info.num_layers = static_cast<int64_t>(s.d2_draft_loops);
        s.draft_info.hidden_size = static_cast<int64_t>(s.cfg.hidden_size);
        s.draft_info.block_size = static_cast<int64_t>(d);
        s.draft_info.draft_steps = static_cast<int64_t>(d);
        s.draft_info.vram_bytes = snap_bytes + s.dory2_draft_rt.gdp_bytes + s.dory2_draft_rt.conv_bytes +
                                  s.dory2_draft_kv.memory_bytes() + s.dory2_draft_rt.cond_bytes;
        std::fprintf(stderr,
                     "[dory2 loop_draft] draft_loops=%u target_loops=%u drafts=%u verify_n=%u in_reuse=1 snap=%.1fMB dft_state=%.1fMB dft_kv=%.1fMB\n",
                     s.d2_draft_loops, s.dory2_rt.num_loops, d, vn,
                     static_cast<double>(snap_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(s.dory2_draft_rt.gdp_bytes + s.dory2_draft_rt.conv_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(s.dory2_draft_kv.memory_bytes()) / (1024.0 * 1024.0));
    }

    // Bind one shared workspace buffer across all serialized executables (eliminates N x max_seq scratch duplication).
    if (s.shared_ws.bytes > 0) {
        if (hipMalloc(&s.shared_ws.ptr, s.shared_ws.bytes) != hipSuccess) {
            return Status::error(StatusCode::OutOfMemory, "failed allocating shared engine workspace");
        }
        auto bind_ws = [&](Executable& ex, Bindings* bptr) -> Status {
            if (ex.workspace_bytes() == 0 || ex.has_bound_workspace()) return Status::ok();
            if (Status st = ex.bind_external_workspace(s.shared_ws.ptr, s.shared_ws.bytes); !st) return st;
            if (opts.enable_hip_graph && bptr && ex.hip_graph_eligible()) {
                if (Status st = ex.capture(*bptr, s.stream); !st) return st;
            }
            return Status::ok();
        };
        if (Status st = bind_ws(s.exec, s.b.get()); !st) return st;
        if (Status st = bind_ws(s.pf_exec, s.pf_b.get()); !st) return st;
        if (Status st = bind_ws(s.lm_exec, s.lm_b.get()); !st) return st;
        if (Status st = bind_ws(s.lm_norm_exec, s.lm_norm_bind.get()); !st) return st;
        for (auto& tp : s.pf_tails) {
            if (Status st = bind_ws(tp.exec, tp.bind.get()); !st) return st;
        }
        for (auto& tp : s.d2_dft_pf_tiers) {
            if (Status st = bind_ws(tp.exec, tp.bind.get()); !st) return st;
        }
        if (Status st = bind_ws(s.d2_dft_dec_exec, s.d2_dft_dec_b.get()); !st) return st;
        if (Status st = bind_ws(s.d2_in_m1_exec, s.d2_in_m1_b.get()); !st) return st;
        if (Status st = bind_ws(s.d2_dft_ro_m2_exec, s.d2_dft_ro_m2_b.get()); !st) return st;
        if (Status st = bind_ws(s.d2_tgt_ro_m1_exec, s.d2_tgt_ro_m1_b.get()); !st) return st;
        for (size_t mv = 2; mv < s.d2_vf_execs.size(); ++mv) {
            if (Status st = bind_ws(s.d2_vf_execs[mv], s.d2_vf_bs[mv].get()); !st) return st;
        }
        if (Status st = bind_ws(s.dflare_lm_exec, s.dflare_lm_b.get()); !st) return st;
        if (Status st = bind_ws(s.sf_exec, s.sf_b.get()); !st) return st;
        if (Status st = bind_ws(s.sf_verify_lm_exec, s.sf_verify_lm_b.get()); !st) return st;
        if (Status st = bind_ws(s.sf_draft_head_exec, s.sf_draft_head_b.get()); !st) return st;
        if (Status st = bind_ws(s.sf_markov_exec, s.sf_markov_b.get()); !st) return st;
        if (Status st = bind_ws(s.vf_lm_exec, s.vf_lm_b.get()); !st) return st;
        if (Status st = bind_ws(s.ctx1_exec, s.ctx1_b.get()); !st) return st;
        if (Status st = bind_ws(s.ctx_verify_exec, s.ctx_verify_b.get()); !st) return st;
        if (Status st = bind_ws(s.ctx_chunk_exec, s.ctx_chunk_b.get()); !st) return st;
        if (Status st = bind_ws(s.block_exec, s.block_b.get()); !st) return st;
        if (Status st = bind_ws(s.draft_lm_exec, s.draft_lm_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_ctx_verify_exec, s.dflash2_ctx_verify_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_block_exec, s.dflash2_block_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_head_exec, s.dflash2_head_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_verify_exec, s.dflash2_verify_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_verify_lm_exec, s.dflash2_verify_lm_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_commit_exec, s.dflash2_commit_b.get()); !st) return st;
        if (Status st = bind_ws(s.dflash2_compact_exec, s.dflash2_compact_b.get()); !st) return st;
        for (auto& ctx : s.dflash2_pf_ctx) {
            if (Status st = bind_ws(ctx.exec, ctx.bind.get()); !st) return st;
        }
        for (size_t i = 0; i < s.vf_execs.size(); ++i) {
            if (Status st = bind_ws(s.vf_execs[i], i < s.vf_bs.size() ? s.vf_bs[i].get() : nullptr); !st) return st;
        }
        for (size_t i = 0; i < s.markov_execs.size(); ++i) {
            if (Status st = bind_ws(s.markov_execs[i], i < s.markov_bs.size() ? s.markov_bs[i].get() : nullptr); !st) return st;
        }
        for (size_t i = 0; i < s.markov_chain_execs.size(); ++i) {
            if (Status st = bind_ws(s.markov_chain_execs[i], i < s.markov_chain_bs.size() ? s.markov_chain_bs[i].get() : nullptr); !st) return st;
        }
    }

    out = std::move(eng);
    return Status::ok();
}

Status LoomEngine::generate_audio(const std::vector<int32_t>& prompt_ids, int max_frames, GenerateAudioResult& out) {
    out = GenerateAudioResult{};
    if (prompt_ids.empty()) return Status::error(StatusCode::InvalidArg, "empty prompt");
    if (max_frames <= 0) max_frames = 125;  // ~10 seconds @ 12.5 Hz
    if (!impl_->use_lfm3 || !impl_->audio_out_runner || !impl_->audio_out_runner->is_ready()) {
        return Status::error(StatusCode::Unsupported, "audio output requires LFM3-Omni with loaded --audio <path.aloom>");
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    Impl& s = *impl_;
    if (s.dev_idx >= 0) {
        if (!hip_ok(hipSetDevice(s.dev_idx), "audio_out hipSetDevice")) {
            return Status::error(StatusCode::BackendError, "failed selecting GPU device for audio output");
        }
    }
    s.clear_prefix_cache_unlocked();
    if (s.lfm3_conv_slab && s.lfm3_conv_bytes > 0) {
        if (!hip_ok(hipMemsetAsync(s.lfm3_conv_slab, 0, s.lfm3_conv_bytes, s.stream), "memset lfm3 conv audio_out")) {
            return Status::error(StatusCode::BackendError, "failed resetting LFM3 conv state");
        }
    }

    const int32_t kAudioStart = 125012;
    std::vector<int32_t> pids = prompt_ids;
    if (pids.back() != kAudioStart) pids.push_back(kAudioStart);
    const size_t M = pids.size();
    if (M + static_cast<size_t>(max_frames) > s.eng_cfg.max_seq) {
        return Status::error(StatusCode::InvalidArg, "audio prompt + max_frames exceeds max_seq");
    }

    const int64_t H = static_cast<int64_t>(s.cfg.hidden_size);
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    const auto t_pf0 = std::chrono::steady_clock::now();

    // 1. Prefill prompt -> get last hidden state [H] BF16 (via d_emb_in to match mm path).
    const WeightTensor* emb_wt = s.weights ? s.weights->find("model.embed_tokens.weight") : nullptr;
    if (!emb_wt || emb_wt->desc.dtype != DType::BF16 || emb_wt->desc.rank != 2) {
        return Status::error(StatusCode::Unsupported, "audio output requires BF16 model.embed_tokens.weight");
    }
    const int64_t vocab = emb_wt->desc.dims[0];
    std::vector<uint16_t> pf_emb(M * static_cast<size_t>(H));
    for (size_t i = 0; i < M; ++i) {
        const int32_t tid = pids[i];
        if (tid < 0 || static_cast<int64_t>(tid) >= vocab) {
            return Status::error(StatusCode::InvalidArg, "prompt token out of vocab range");
        }
        const uint8_t* src = static_cast<const uint8_t*>(emb_wt->device_ptr) + static_cast<size_t>(tid) * row_bytes;
        if (hipMemcpy(pf_emb.data() + i * static_cast<size_t>(H), src, row_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "failed reading prompt token embedding");
        }
    }
    void* d_pf_emb = nullptr;
    void* d_h_pf = nullptr;
    if (hipMalloc(&d_pf_emb, M * row_bytes) != hipSuccess ||
        hipMalloc(&d_h_pf, M * row_bytes) != hipSuccess ||
        hipMemcpyAsync(d_pf_emb, pf_emb.data(), M * row_bytes, hipMemcpyHostToDevice, s.stream) != hipSuccess) {
        if (d_pf_emb) (void)hipFree(d_pf_emb);
        if (d_h_pf) (void)hipFree(d_h_pf);
        return Status::error(StatusCode::OutOfMemory, "failed allocating audio prefill buffers");
    }
    Graph pfg;
    std::vector<InputBind> pfbinds;
    if (Status st = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                             static_cast<uint32_t>(M), false, nullptr,
                                             s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                             s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                             s.lfm3_conv, pfg, pfbinds, nullptr, d_pf_emb,
                                             nullptr, false); !st) {
        (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
        return st;
    }
    CompileOptions opts;
    opts.device = DeviceType::Hip;
    opts.target_arch = s.eng_cfg.target_arch;
    opts.enable_hip_graph = false;
    Executable pf_exec;
    if (Status st = Executable::compile(pfg, s.opset, s.kernels, opts, pf_exec); !st) {
        (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
        return st;
    }
    Bindings pfb(pf_exec);
    for (const auto& b : pfbinds) {
        if (Status st = pfb.set_input(b.idx, b.ptr); !st) {
            (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
            return st;
        }
    }
    if (Status st = pfb.set_output(0u, d_h_pf); !st) {
        (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
        return st;
    }
    if (Status st = s.kv.prepare_step(0, static_cast<int32_t>(M), static_cast<int32_t>(M), s.stream); !st) {
        (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
        return st;
    }
    if (Status st = pf_exec.run(pfb, s.stream); !st) {
        (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
        return st;
    }
    std::vector<uint16_t> h_last(static_cast<size_t>(H));
    uint8_t* last_row = static_cast<uint8_t*>(d_h_pf) + (M - 1u) * row_bytes;
    if (!hip_ok(hipMemcpyAsync(h_last.data(), last_row, row_bytes, hipMemcpyDeviceToHost, s.stream), "D2H audio h_last") ||
        !hip_ok(hipStreamSynchronize(s.stream), "sync audio h_last")) {
        (void)hipFree(d_pf_emb); (void)hipFree(d_h_pf);
        return Status::error(StatusCode::BackendError, "failed copying audio prefill hidden state");
    }
    (void)hipFree(d_pf_emb);
    (void)hipFree(d_h_pf);
    const auto t_pf1 = std::chrono::steady_clock::now();
    out.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    // 2. Compile reusable M=1 embedding-input step graph.
    void *d_emb_1 = nullptr, *d_h_1 = nullptr;
    if (hipMalloc(&d_emb_1, row_bytes) != hipSuccess || hipMalloc(&d_h_1, row_bytes) != hipSuccess) {
        if (d_emb_1) (void)hipFree(d_emb_1);
        if (d_h_1) (void)hipFree(d_h_1);
        return Status::error(StatusCode::OutOfMemory, "failed allocating audio M=1 step buffers");
    }
    Graph d1g;
    std::vector<InputBind> d1binds;
    if (Status st = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                             1u, false, nullptr,
                                             s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                             s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                             s.lfm3_conv, d1g, d1binds, nullptr, d_emb_1,
                                             nullptr, false); !st) {
        (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
        return st;
    }
    Executable d1_exec;
    if (Status st = Executable::compile(d1g, s.opset, s.kernels, opts, d1_exec); !st) {
        (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
        return st;
    }
    Bindings d1b(d1_exec);
    for (const auto& b : d1binds) {
        if (Status st = d1b.set_input(b.idx, b.ptr); !st) {
            (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
            return st;
        }
    }
    if (Status st = d1b.set_output(0u, d_h_1); !st) {
        (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
        return st;
    }

    // 3. Autoregressive audio frame loop.
    // build_lfm3_decoder_graph omits model.embedding_norm when emit_lm_head=false;
    // apply it to h_last before passing into depth_decoder!
    const WeightTensor* en_wt = s.weights ? s.weights->find("model.embedding_norm.weight") : nullptr;
    if (!en_wt || en_wt->desc.dtype != DType::BF16) {
        (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
        return Status::error(StatusCode::Unsupported, "audio output requires BF16 model.embedding_norm.weight");
    }
    std::vector<uint16_t> en_w_bf16(static_cast<size_t>(H));
    if (hipMemcpy(en_w_bf16.data(), en_wt->device_ptr, row_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
        return Status::error(StatusCode::BackendError, "failed reading model.embedding_norm.weight");
    }
    auto apply_emb_norm = [&](const std::vector<uint16_t>& in, std::vector<uint16_t>& out_n) {
        out_n.resize(static_cast<size_t>(H));
        double sq = 0.0;
        for (int64_t i = 0; i < H; ++i) {
            uint32_t u = static_cast<uint32_t>(in[static_cast<size_t>(i)]) << 16;
            float fv = 0.0f; std::memcpy(&fv, &u, 4);
            sq += static_cast<double>(fv) * static_cast<double>(fv);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(H) + s.cfg.rms_norm_eps));
        for (int64_t i = 0; i < H; ++i) {
            uint32_t u = static_cast<uint32_t>(in[static_cast<size_t>(i)]) << 16;
            uint32_t uw = static_cast<uint32_t>(en_w_bf16[static_cast<size_t>(i)]) << 16;
            float fv = 0.0f, wv = 0.0f; std::memcpy(&fv, &u, 4); std::memcpy(&wv, &uw, 4);
            float res = fv * inv * wv;
            uint32_t r = 0; std::memcpy(&r, &res, 4);
            r += 0x7FFFu + ((r >> 16) & 1u);
            out_n[static_cast<size_t>(i)] = static_cast<uint16_t>(r >> 16);
        }
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    const int eos_code = static_cast<int>(s.audio_out_runner->config().audio_eos_code);
    std::vector<int32_t> all_codes;
    std::vector<int32_t> frame_codes;
    std::vector<uint16_t> frame_emb;
    std::vector<uint16_t> h_norm;
    int n_frames = 0;
    out.finish_reason = FinishReason::Length;
    for (int f = 0; f < max_frames; ++f) {
        apply_emb_norm(h_last, h_norm);
        if (Status st = s.audio_out_runner->sample_frame(
                h_norm.data(), frame_codes, /*greedy=*/false,
                /*temperature=*/0.4f, /*top_k=*/64, /*repetition_penalty=*/1.2f,
                all_codes.empty() ? nullptr : all_codes.data(), n_frames); !st) {
            (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
            return st;
        }
        bool hit_eos = false;
        for (int32_t c : frame_codes) if (c == eos_code) { hit_eos = true; break; }
        if (hit_eos) {
            out.finish_reason = FinishReason::Stop;
            break;
        }
        all_codes.insert(all_codes.end(), frame_codes.begin(), frame_codes.end());
        ++n_frames;
        if (f + 1 >= max_frames) break;

        if (Status st = s.audio_out_runner->embed_frame_codes(frame_codes.data(), frame_emb); !st) {
            (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
            return st;
        }
        const int32_t pos = static_cast<int32_t>(M) + f;
        if (!hip_ok(hipMemcpyAsync(d_emb_1, frame_emb.data(), row_bytes, hipMemcpyHostToDevice, s.stream), "H2D audio emb1") ||
            !s.kv.prepare_step(pos, 1, 1, s.stream) ||
            !d1_exec.run(d1b, s.stream) ||
            !hip_ok(hipMemcpyAsync(h_last.data(), d_h_1, row_bytes, hipMemcpyDeviceToHost, s.stream), "D2H audio h1") ||
            !hip_ok(hipStreamSynchronize(s.stream), "sync audio h1")) {
            (void)hipFree(d_emb_1); (void)hipFree(d_h_1);
            return Status::error(StatusCode::BackendError, "audio frame step failed");
        }
    }
    (void)hipFree(d_emb_1);
    (void)hipFree(d_h_1);
    const auto t_dec1 = std::chrono::steady_clock::now();
    out.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    out.num_frames = n_frames;
    out.sample_rate = static_cast<int>(s.audio_out_runner->config().codec_sample_rate);

    // 4. Decode codes -> 24 kHz WAV via LiquidCodec.
    const auto t_c0 = std::chrono::steady_clock::now();
    if (n_frames > 0) {
        if (Status st = s.audio_out_runner->decode_codes_to_wav(all_codes.data(), n_frames, out.wav_bytes); !st) {
            return st;
        }
    }
    const auto t_c1 = std::chrono::steady_clock::now();
    out.codec_ms = std::chrono::duration<double, std::milli>(t_c1 - t_c0).count();
    return Status::ok();
}

void LoomEngine::clear_prefix_cache() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->clear_prefix_cache_unlocked();
    impl_->parked_slots.clear();
}

Status LoomEngine::generate(const GenerateRequest& req, GenerateResult& out) {
    out = GenerateResult{};
    if (req.prompt_ids.empty()) {
        return Status::error(StatusCode::InvalidArg, "empty prompt");
    }
    bool run_mm_vision = false;
    if (!req.media.empty()) {
        bool want_img = false, want_aud = false;
        for (const MediaAttachment& m : req.media) {
            if (m.kind == MediaKind::Image) want_img = true;
            else if (m.kind == MediaKind::Audio) want_aud = true;
        }
        if (want_aud) {
            if (!impl_->use_lfm3 || !impl_->audio_runner || !impl_->audio_runner->is_loaded()) {
                return Status::error(StatusCode::Unsupported,
                                     "audio input requires LFM3 with a loaded audio companion (--audio <path.aloom>)");
            }
            run_mm_vision = true;
        }
        if (want_img) {
            if (!impl_->use_lfm3 || !impl_->vision_runner || !impl_->vision_runner->is_loaded()) {
                return Status::error(StatusCode::Unsupported,
                                     "image input requires LFM3 with a loaded vision companion (--vision <path.vloom>)");
            }
            run_mm_vision = true;
        }
    }
    if (req.max_new_tokens <= 0) {
        return Status::error(StatusCode::InvalidArg, "max_new_tokens must be positive");
    }
    if (req.prompt_ids.size() + static_cast<size_t>(req.max_new_tokens) > impl_->eng_cfg.max_seq) {
        return Status::error(StatusCode::InvalidArg,
                             "prompt_tokens + max_new_tokens exceeds max_seq (" +
                             std::to_string(impl_->eng_cfg.max_seq) + ")");
    }
    if (impl_->use_muse && !req.prefix_cache_path.empty()) {
        return Status::error(StatusCode::Unsupported,
                             "prefix cache is not supported yet for Muse Glimmer hybrid SWA KV");
    }
    Sampler sampler(req.sampler);
    if (Status st = sampler.validate_config(); !st) return st;

    const bool sampling_req = sampling_is_requested(req.sampler);
    bool run_draft = false;
    if (req.draft_mode == DraftMode::ForceOn) {
        if (!impl_->use_draft && !impl_->use_sf && !impl_->use_dory2_loop_draft) {
            return Status::error(StatusCode::InvalidArg, "draft_mode=ForceOn requires a loaded draft model");
        }
        run_draft = true;
    } else if (req.draft_mode == DraftMode::Auto) {
        run_draft = impl_->use_draft || impl_->use_sf || impl_->use_dory2_loop_draft;
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    Impl& s = *impl_;
    if (s.dev_idx >= 0) {
        if (!hip_ok(hipSetDevice(s.dev_idx), "generate hipSetDevice")) {
            return Status::error(StatusCode::BackendError, "failed selecting HIP device for generation");
        }
    }
    if (s.expert_tier && s.expert_tier->active()) {
        s.expert_tier->reset_stats();
    }
    const bool run_dory2_loop_draft = run_draft && s.use_dory2_loop_draft;
    s.last_prompt_ids = req.prompt_ids;
    out.prompt_tokens = req.prompt_ids.size();
    out.used_draft = run_draft;
    const bool run_sf = run_draft && s.use_sf;
    const bool run_dflash2 = run_draft && s.use_dflash2;
    const bool run_companion = run_draft && !s.use_sf && !run_dflash2 && !run_dory2_loop_draft;
    auto run_dflash2_prefill_ctx = [&](uint32_t m) -> Status {
        for (auto& ctx : s.dflash2_pf_ctx) {
            if (ctx.m == m) return ctx.exec.run(*ctx.bind, s.stream);
        }
        return Status::error(StatusCode::Internal,
                             "DFlash2 missing prefill context graph for M=" + std::to_string(m));
    };
    const auto is_cancelled = [&]() -> bool {
        return req.cancel && req.cancel->load(std::memory_order_relaxed);
    };

    auto d2_vf_replays = [&]() -> uint64_t {
        uint64_t n = 0u;
        for (size_t mv = 2; mv < s.d2_vf_execs.size(); ++mv) {
            n += s.d2_vf_execs[mv].hip_graph_replay_count();
        }
        return n;
    };
    const uint64_t pf_rep0 = s.use_chunked ? s.pf_exec.hip_graph_replay_count() : 0u;
    const uint64_t dc_rep0 = run_sf ? s.sf_exec.hip_graph_replay_count()
                                    : (run_dory2_loop_draft ? d2_vf_replays()
                                                            : s.exec.hip_graph_replay_count());
    const auto t_pf0 = std::chrono::steady_clock::now();

    size_t pf_pos = 0;
    bool prefix_hit = false;
    bool draft_prefix_hit = false;
    int64_t prefix_hit_len = 0;
    std::vector<int32_t> planned_pos, planned_slots;
    std::string err;

    // Multimodal vision prefill path for LFM3-VL / LFM3-Omni: encode image(s)
    // via .vloom, splice BF16 embeddings into [M_total, H], run one prefill
    // graph with d_emb_in, then hand off straight into the normal M=1 decode loop.
    if (run_mm_vision) {
        const auto t_mm0 = std::chrono::steady_clock::now();
        s.clear_prefix_cache_unlocked();
        const WeightTensor* emb_wt = s.weights ? s.weights->find("model.embed_tokens.weight") : nullptr;
        if (!emb_wt || emb_wt->desc.dtype != DType::BF16 || emb_wt->desc.rank != 2) {
            return Status::error(StatusCode::Unsupported, "multimodal vision requires BF16 model.embed_tokens.weight");
        }
        const int64_t vocab = emb_wt->desc.dims[0];
        const int64_t H = emb_wt->desc.dims[1];
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);

        std::vector<std::vector<uint16_t>> img_embs;
        std::vector<std::vector<uint16_t>> aud_embs;
        for (const MediaAttachment& m : req.media) {
            if (m.kind == MediaKind::Image) {
                if (m.bytes.empty()) {
                    return Status::error(StatusCode::Unsupported, "remote image URLs are not yet supported; send base64 data URI");
                }
                std::vector<uint16_t> e;
                int ntok = 0;
                if (Status st = s.vision_runner->encode_image_bytes(m.bytes.data(), m.bytes.size(), e, ntok); !st) {
                    return st;
                }
                img_embs.push_back(std::move(e));
            } else if (m.kind == MediaKind::Audio) {
                if (m.bytes.empty()) {
                    return Status::error(StatusCode::Unsupported, "audio attachment has empty payload");
                }
                std::vector<uint16_t> e;
                int ntok = 0;
                if (Status st = s.audio_runner->encode_wav_bytes(m.bytes.data(), m.bytes.size(), e, ntok); !st) {
                    return st;
                }
                aud_embs.push_back(std::move(e));
            }
        }

        const int32_t kImgTok = 125030;
        const int32_t kAudTok = 125031;
        const int32_t kVisStart = 125009;
        const int32_t kVisEnd = 125010;
        size_t img_ph = 0, aud_ph = 0;
        for (int32_t tid : req.prompt_ids) {
            if (tid == kImgTok) ++img_ph;
            else if (tid == kAudTok) ++aud_ph;
        }

        std::vector<uint16_t> mm_emb;
        std::vector<uint16_t> row_tmp(static_cast<size_t>(H));
        auto append_tok = [&](int32_t tid) -> bool {
            if (tid < 0 || static_cast<int64_t>(tid) >= vocab) return false;
            const uint8_t* src = static_cast<const uint8_t*>(emb_wt->device_ptr) + static_cast<size_t>(tid) * row_bytes;
            if (hipMemcpy(row_tmp.data(), src, row_bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
            mm_emb.insert(mm_emb.end(), row_tmp.begin(), row_tmp.end());
            return true;
        };

        size_t next_img = 0, next_aud = 0;
        if (img_ph > 0 || aud_ph > 0) {
            for (int32_t tid : req.prompt_ids) {
                if (tid == kImgTok && next_img < img_embs.size()) {
                    const auto& e = img_embs[next_img++];
                    mm_emb.insert(mm_emb.end(), e.begin(), e.end());
                } else if (tid == kAudTok && next_aud < aud_embs.size()) {
                    const auto& e = aud_embs[next_aud++];
                    mm_emb.insert(mm_emb.end(), e.begin(), e.end());
                } else if (!append_tok(tid)) {
                    return Status::error(StatusCode::BackendError, "failed reading token embedding for multimodal prompt");
                }
            }
        } else {
            // No explicit placeholder token: prepend media blocks right after BOS (if present).
            size_t start_i = 0;
            if (!req.prompt_ids.empty()) {
                if (!append_tok(req.prompt_ids[0])) return Status::error(StatusCode::BackendError, "failed reading BOS embedding");
                start_i = 1;
            }
            for (size_t k = 0; k < img_embs.size(); ++k) {
                if (!append_tok(kVisStart)) return Status::error(StatusCode::BackendError, "failed reading vision_start embedding");
                mm_emb.insert(mm_emb.end(), img_embs[k].begin(), img_embs[k].end());
                if (!append_tok(kVisEnd)) return Status::error(StatusCode::BackendError, "failed reading vision_end embedding");
            }
            for (size_t k = 0; k < aud_embs.size(); ++k) {
                if (!append_tok(kVisStart)) return Status::error(StatusCode::BackendError, "failed reading vision_start embedding");
                mm_emb.insert(mm_emb.end(), aud_embs[k].begin(), aud_embs[k].end());
                if (!append_tok(kVisEnd)) return Status::error(StatusCode::BackendError, "failed reading vision_end embedding");
            }
            for (size_t i = start_i; i < req.prompt_ids.size(); ++i) {
                if (!append_tok(req.prompt_ids[i])) return Status::error(StatusCode::BackendError, "failed reading prompt token embedding");
            }
        }

        const size_t mm_tokens = mm_emb.size() / static_cast<size_t>(H);
        if (mm_tokens + static_cast<size_t>(req.max_new_tokens) > s.eng_cfg.max_seq) {
            return Status::error(StatusCode::InvalidArg,
                                 "multimodal prompt (" + std::to_string(mm_tokens) + " tok) + max_new_tokens exceeds max_seq");
        }
        out.prompt_tokens = mm_tokens;

        void* d_mm_emb = nullptr;
        const size_t emb_bytes = mm_emb.size() * sizeof(uint16_t);
        if (hipMalloc(&d_mm_emb, emb_bytes) != hipSuccess ||
            hipMemcpyAsync(d_mm_emb, mm_emb.data(), emb_bytes, hipMemcpyHostToDevice, s.stream) != hipSuccess) {
            if (d_mm_emb) (void)hipFree(d_mm_emb);
            return Status::error(StatusCode::OutOfMemory, "failed uploading multimodal prompt embeddings");
        }

        Graph mg;
        std::vector<InputBind> mbinds;
        if (Status st = build_lfm3_decoder_graph(s.opset, s.cfg, *s.weights, s.loom_weights.get(), s.kv,
                                                 static_cast<uint32_t>(mm_tokens), false, nullptr,
                                                 s.d_lfm3_cos_full, s.d_lfm3_sin_full,
                                                 s.d_lfm3_cos_slide, s.d_lfm3_sin_slide,
                                                 s.lfm3_conv, mg, mbinds, nullptr, d_mm_emb,
                                                 nullptr, false); !st) {
            (void)hipFree(d_mm_emb);
            return st;
        }
        CompileOptions mopts;
        mopts.device = DeviceType::Hip;
        mopts.target_arch = s.eng_cfg.target_arch;
        mopts.enable_hip_graph = false;
        Executable mexec;
        if (Status st = Executable::compile(mg, s.opset, s.kernels, mopts, mexec); !st) {
            (void)hipFree(d_mm_emb);
            return st;
        }
        Bindings mb(mexec);
        for (const auto& b : mbinds) {
            if (Status st = mb.set_input(b.idx, b.ptr); !st) {
                (void)hipFree(d_mm_emb);
                return st;
            }
        }
        void* d_mm_h = nullptr;
        if (hipMalloc(&d_mm_h, emb_bytes) != hipSuccess) {
            (void)hipFree(d_mm_emb);
            return Status::error(StatusCode::OutOfMemory, "failed allocating multimodal hidden output");
        }
        if (Status st = mb.set_output(0u, d_mm_h); !st) {
            (void)hipFree(d_mm_h); (void)hipFree(d_mm_emb);
            return st;
        }
        if (Status st = s.kv.prepare_step(0, static_cast<int32_t>(mm_tokens), static_cast<int32_t>(mm_tokens), s.stream); !st) {
            (void)hipFree(d_mm_h); (void)hipFree(d_mm_emb);
            return st;
        }
        if (Status st = mexec.run(mb, s.stream); !st) {
            (void)hipFree(d_mm_h); (void)hipFree(d_mm_emb);
            return st;
        }
        uint8_t* last_row = static_cast<uint8_t*>(d_mm_h) + (mm_tokens - 1u) * row_bytes;
        if (!hip_ok(hipMemcpyAsync(s.d_h_last, last_row, row_bytes, hipMemcpyDeviceToDevice, s.stream), "D2D mm h_last")) {
            (void)hipFree(d_mm_h); (void)hipFree(d_mm_emb);
            return Status::error(StatusCode::BackendError, "D2D mm h_last failed");
        }
        if (Status st = s.lm_exec.run(*s.lm_b, s.stream); !st) {
            (void)hipFree(d_mm_h); (void)hipFree(d_mm_emb);
            return st;
        }
        void* host_dst = s.h_logits_pinned ? static_cast<void*>(s.h_logits_pinned)
                                           : static_cast<void*>(s.h_logits.data());
        if (!hip_ok(hipMemcpyAsync(host_dst, s.d_logits, s.logits_bytes, hipMemcpyDeviceToHost, s.stream), "D2H mm logits") ||
            !hip_ok(hipStreamSynchronize(s.stream), "sync mm logits")) {
            (void)hipFree(d_mm_h); (void)hipFree(d_mm_emb);
            return Status::error(StatusCode::BackendError, "D2H mm logits failed");
        }
        if (s.h_logits_pinned) std::memcpy(s.h_logits.data(), s.h_logits_pinned, s.logits_bytes);
        (void)hipFree(d_mm_h);
        (void)hipFree(d_mm_emb);

        const auto t_mm1 = std::chrono::steady_clock::now();
        out.prefill_ms = std::chrono::duration<double, std::milli>(t_mm1 - t_mm0).count();

        const auto t_dec0 = std::chrono::steady_clock::now();
        std::vector<int32_t> penalty_history = req.prompt_ids;
        const size_t veff = s.cfg.effective_vocab_size();
        auto emit_mm_tok = [&](int32_t tok, double lp, bool is_eos_tok, size_t idx) -> bool {
            out.generated_ids.push_back(tok);
            if (!req.on_token) return true;
            return req.on_token(TokenEvent{tok, lp, is_eos_tok, idx});
        };
        SampleResult sr0;
        if (Status st = sampler.sample_bf16(s.h_logits.data(), veff,
                                            penalty_history.data(), penalty_history.size(), sr0); !st) return st;
        penalty_history.push_back(sr0.token);
        const bool eos0 = is_eos(sr0.token, s.cfg.eos_token_ids);
        if (!emit_mm_tok(sr0.token, sr0.logprob, eos0, 0u)) {
            out.finish_reason = FinishReason::Cancelled;
        } else if (!req.ignore_eos && eos0) {
            out.finish_reason = FinishReason::Stop;
        } else {
            int32_t cur_tok = sr0.token;
            out.finish_reason = FinishReason::Length;
            for (int32_t step = 1; step < req.max_new_tokens; ++step) {
                if (is_cancelled()) { out.finish_reason = FinishReason::Cancelled; break; }
                const int32_t cur_pos = static_cast<int32_t>(mm_tokens) + (step - 1);
                if (!s.step_token(cur_tok, cur_pos, true, err)) {
                    return Status::error(StatusCode::BackendError, err);
                }
                SampleResult srn;
                if (Status st = sampler.sample_bf16(s.h_logits.data(), veff,
                                                    penalty_history.data(), penalty_history.size(), srn); !st) return st;
                penalty_history.push_back(srn.token);
                const bool eosn = is_eos(srn.token, s.cfg.eos_token_ids);
                if (!emit_mm_tok(srn.token, srn.logprob, eosn, static_cast<size_t>(step))) {
                    out.finish_reason = FinishReason::Cancelled;
                    break;
                }
                if (!req.ignore_eos && eosn) { out.finish_reason = FinishReason::Stop; break; }
                cur_tok = srn.token;
            }
        }
        const auto t_dec1 = std::chrono::steady_clock::now();
        out.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        out.completion_tokens = out.generated_ids.size();
        return Status::ok();
    }

    // 1. Optional disk prefix cache load (supports LOOMKV01 legacy + LOOMKV02 hybrid/INT8).
    bool d2_draft_prefix_hit = false;
    bool dflash2_prefix_hit = false;
    const DiskPrefixMeta disk_meta = s.build_disk_prefix_meta(run_dory2_loop_draft, run_dflash2, run_companion);
    if (!req.prefix_cache_path.empty()) {
        int64_t loaded_draft_ctx = 0;
        bool disk_draft_loaded = false;
        std::vector<std::vector<uint8_t>> loaded_tgt, loaded_dft;
        std::vector<uint8_t> loaded_dflare;
        if (prefix_cache_load(req.prefix_cache_path, s.kv, s.cfg,
                              (run_companion || run_dflash2) ? &s.draft_kv : nullptr,
                              (run_companion || run_dflash2) ? &s.dcfg : nullptr,
                              s.draft_window_eff, req.prompt_ids, s.h_logits,
                              disk_meta, prefix_hit_len, loaded_draft_ctx,
                              loaded_tgt, loaded_dft, loaded_dflare, disk_draft_loaded)) {
            prefix_hit = true;
            out.prefix_cache_disk_hit = true;
            pf_pos = static_cast<size_t>(prefix_hit_len);
            out.cached_tokens = static_cast<size_t>(prefix_hit_len);
            if (Status st = s.kv.truncate(static_cast<int32_t>(prefix_hit_len), s.stream); !st) return st;
            if (run_dory2_loop_draft && disk_draft_loaded) {
                if (Status st = s.dory2_draft_kv.truncate(static_cast<int32_t>(prefix_hit_len), s.stream); !st) return st;
                d2_draft_prefix_hit = true;
            } else if (run_dflash2 && disk_draft_loaded) {
                if (Status st = s.draft_kv.truncate(static_cast<int32_t>(prefix_hit_len), s.stream); !st) return st;
                dflash2_prefix_hit = true;
            } else if (run_companion && disk_draft_loaded) {
                if (Status st = s.draft_kv.truncate(static_cast<int32_t>(loaded_draft_ctx), s.stream); !st) return st;
                s.draft_ctx_len = loaded_draft_ctx;
                s.draft_kv_start_pos = std::max<int64_t>(0, prefix_hit_len - loaded_draft_ctx);
                s.draft_kv_valid = true;
                draft_prefix_hit = true;
            }
            if (s.is_hybrid_model()) {
                s.hybrid_ckpts.clear();
                HybridPrefixCheckpoint ck;
                ck.token_len = static_cast<size_t>(prefix_hit_len);
                ck.pinned_earliest = true;
                ck.arch = s.hybrid_arch();
                ck.kv_layers = s.kv.config().num_layers;
                ck.kv_dtype = s.kv.config().dtype;
                ck.num_loops = s.use_dory2 ? s.dory2_rt.num_loops : 0u;
                ck.last_loop_kv = s.use_dory2 ? s.dory2_rt.last_loop_kv : false;
                ck.has_d2_draft = d2_draft_prefix_hit;
                ck.d2_draft_loops = d2_draft_prefix_hit ? s.d2_draft_loops : 0u;
                ck.has_dflare_ctx = disk_meta.has_dflare && !loaded_dflare.empty();
                ck.target_blobs = std::move(loaded_tgt);
                ck.draft_blobs = std::move(loaded_dft);
                ck.dflare_ctx_blob = std::move(loaded_dflare);
                s.store_hybrid_ckpt(std::move(ck));
            }
        }
    }

    const int64_t prompt_tail_start = run_companion
        ? std::max<int64_t>(0, static_cast<int64_t>(req.prompt_ids.size()) - s.draft_window_eff)
        : 0;

    // 2. In-VRAM live LCP reuse + host-RAM multi-slot LRU swap-in (when disk cache didn't hit).
    if (!prefix_hit && req.reuse_prefix && !s.use_muse) {
        const bool need_d2 = run_dory2_loop_draft;
        const bool need_df_ctx = run_companion && s.dcfg.dflare && (s.d_dflare_ctx_row != nullptr);
        const bool is_hyb = s.is_hybrid_model();

        // Probe live VRAM slot without mutating state yet.
        size_t live_hit_len = 0;
        bool live_dhit = false;
        const HybridPrefixCheckpoint* live_ck = nullptr;
        if (!s.cached_kv_tokens.empty()) {
            size_t lcp = longest_common_prefix(s.cached_kv_tokens, req.prompt_ids);
            if (lcp >= req.prompt_ids.size()) lcp = req.prompt_ids.size() - 1;
            if (lcp > 0) {
                if (is_hyb) {
                    live_ck = s.find_hybrid_ckpt(lcp, need_d2, false);
                    if (live_ck && run_companion) {
                        const size_t L = live_ck->token_len;
                        const bool in_dwin =
                            s.draft_kv_valid &&
                            static_cast<int64_t>(L) > s.draft_kv_start_pos &&
                            static_cast<int64_t>(L) <= s.draft_kv_start_pos + s.draft_ctx_len &&
                            (!need_df_ctx || live_ck->has_dflare_ctx);
                        if (in_dwin) live_dhit = true;
                        else if (static_cast<int64_t>(L) > prompt_tail_start) {
                            live_ck = s.find_hybrid_ckpt(static_cast<size_t>(prompt_tail_start), need_d2, false);
                        }
                    }
                    if (live_ck) live_hit_len = live_ck->token_len;
                } else {
                    live_hit_len = lcp;
                    if (run_companion) {
                        const bool in_dwin =
                            s.draft_kv_valid &&
                            static_cast<int64_t>(live_hit_len) > s.draft_kv_start_pos &&
                            static_cast<int64_t>(live_hit_len) <= s.draft_kv_start_pos + s.draft_ctx_len;
                        if (in_dwin) live_dhit = true;
                        else if (static_cast<int64_t>(live_hit_len) > prompt_tail_start) {
                            live_hit_len = static_cast<size_t>(prompt_tail_start);
                        }
                    }
                }
            }
        }

        // Probe parked host-RAM LRU slots; swap in if one matches strictly more tokens than live VRAM.
        size_t parked_hit_len = 0;
        bool parked_dhit = false;
        const int parked_idx = (s.parked_budget_bytes > 0 && !s.parked_slots.empty())
            ? s.find_best_parked_slot(req.prompt_ids, need_d2, run_dflash2, run_companion,
                                      prompt_tail_start, parked_hit_len, parked_dhit)
            : -1;

        if (parked_idx >= 0 && parked_hit_len > live_hit_len) {
            ParkedPrefixSlot chosen = std::move(s.parked_slots[static_cast<size_t>(parked_idx)]);
            s.parked_slots.erase(s.parked_slots.begin() + parked_idx);
            // Save outgoing live conversation before overwriting VRAM.
            (void)s.park_live_conversation(run_dory2_loop_draft, run_dflash2, run_companion);

            const size_t L = parked_hit_len;
            const uint32_t rows = static_cast<uint32_t>(L);
            const bool kv_ok = s.use_inkling
                ? s.copy_ink_global_from_host_planes(rows, chosen.target_kv)
                : s.copy_kv_from_host_planes(s.kv, rows, chosen.target_kv, s.stream);
            if (!kv_ok) {
                s.clear_prefix_cache_unlocked();
                return Status::error(StatusCode::BackendError, "failed restoring parked prefix KV");
            }
            if (is_hyb) {
                const HybridPrefixCheckpoint* ck = s.find_ckpt_in_list(
                    chosen.ckpts, chosen.arch, chosen.kv_layers, chosen.kv_dtype,
                    s.use_dory2, chosen.num_loops, chosen.last_loop_kv,
                    L, need_d2, chosen.d2_draft_loops, false);
                if (!ck) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::Internal, "parked hybrid checkpoint vanished");
                }
                if (!s.copy_spans_h2d(s.collect_target_state_spans(), ck->target_blobs, s.stream)) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "failed restoring parked hybrid state");
                }
                if (need_d2) {
                    if (!s.copy_kv_from_host_planes(s.dory2_draft_kv, rows, chosen.draft_kv, s.stream) ||
                        !s.copy_spans_h2d(s.collect_draft_state_spans(true), ck->draft_blobs, s.stream)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "failed restoring parked Dory2 draft prefix");
                    }
                    if (Status st = s.dory2_draft_kv.truncate(static_cast<int32_t>(L), s.stream); !st) return st;
                    d2_draft_prefix_hit = true;
                }
                if (run_dflash2) {
                    if (!s.copy_kv_from_host_planes(s.draft_kv, rows, chosen.draft_kv, s.stream)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "failed restoring parked DFlash2 draft KV");
                    }
                    if (Status st = s.draft_kv.truncate(static_cast<int32_t>(L), s.stream); !st) return st;
                    dflash2_prefix_hit = true;
                }
                if (need_df_ctx && parked_dhit) {
                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, ck->dflare_ctx_blob.data(),
                                               ck->dflare_ctx_blob.size(), hipMemcpyHostToDevice, s.stream),
                                "H2D parked dflare ctx restore")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "failed restoring parked DFlare ctx row");
                    }
                }
                s.hybrid_ckpts = std::move(chosen.ckpts);
                s.trim_hybrid_ckpts_after(L);
            } else {
                s.hybrid_ckpts.clear();
            }
            if (Status st = s.kv.truncate(static_cast<int32_t>(L), s.stream); !st) return st;
            if (parked_dhit) {
                const int64_t new_dlen = static_cast<int64_t>(L) - chosen.draft_kv_start_pos;
                if (!s.copy_kv_from_host_planes(s.draft_kv, static_cast<uint32_t>(new_dlen), chosen.draft_kv, s.stream)) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "failed restoring parked companion draft KV");
                }
                if (Status st = s.draft_kv.truncate(static_cast<int32_t>(new_dlen), s.stream); !st) return st;
                s.draft_ctx_len = new_dlen;
                s.draft_kv_start_pos = chosen.draft_kv_start_pos;
                s.draft_kv_valid = true;
                draft_prefix_hit = true;
            } else if (run_companion) {
                s.draft_ctx_len = 0;
                s.draft_kv_start_pos = prompt_tail_start;
            }
            s.cached_kv_tokens.assign(chosen.tokens.begin(), chosen.tokens.begin() + static_cast<ptrdiff_t>(L));
            pf_pos = L;
            prefix_hit = true;
            prefix_hit_len = static_cast<int64_t>(L);
            out.cached_tokens = L;
        } else if (live_hit_len > 0) {
            const size_t L = live_hit_len;
            draft_prefix_hit = live_dhit;
            if (is_hyb) {
                const auto tspans = s.collect_target_state_spans();
                if (!s.copy_spans_h2d(tspans, live_ck->target_blobs, s.stream)) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "failed restoring hybrid prefix state");
                }
                if (need_d2) {
                    const auto dspans = s.collect_draft_state_spans(true);
                    if (!s.copy_spans_h2d(dspans, live_ck->draft_blobs, s.stream)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "failed restoring Dory2 draft prefix state");
                    }
                    if (Status st = s.dory2_draft_kv.truncate(static_cast<int32_t>(L), s.stream); !st) return st;
                    d2_draft_prefix_hit = true;
                }
                if (run_dflash2) {
                    if (Status st = s.draft_kv.truncate(static_cast<int32_t>(L), s.stream); !st) return st;
                    dflash2_prefix_hit = true;
                }
                if (need_df_ctx && draft_prefix_hit) {
                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, live_ck->dflare_ctx_blob.data(),
                                               live_ck->dflare_ctx_blob.size(), hipMemcpyHostToDevice, s.stream),
                                "H2D dflare ctx restore")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "failed restoring DFlare ctx row");
                    }
                }
                s.trim_hybrid_ckpts_after(L);
            }
            if (Status st = s.kv.truncate(static_cast<int32_t>(L), s.stream); !st) return st;
            if (draft_prefix_hit) {
                const int64_t new_dlen = static_cast<int64_t>(L) - s.draft_kv_start_pos;
                if (Status st = s.draft_kv.truncate(static_cast<int32_t>(new_dlen), s.stream); !st) return st;
                s.draft_ctx_len = new_dlen;
            } else if (run_companion) {
                s.draft_ctx_len = 0;
                s.draft_kv_start_pos = prompt_tail_start;
            }
            pf_pos = L;
            prefix_hit = true;
            prefix_hit_len = static_cast<int64_t>(L);
            out.cached_tokens = L;
        } else {
            // Complete miss: park outgoing live conversation in host RAM before overwriting VRAM.
            (void)s.park_live_conversation(run_dory2_loop_draft, run_dflash2, run_companion);
            s.hybrid_ckpts.clear();
        }
    }

    // 2b. Muse Glimmer hybrid SWA prefix reuse (no draft companion loaded).
    // Global KV rows [0..resume) stay valid across turns; ring layers either
    // still hold the needed window (live resume) or are restored from a
    // host-RAM ring snapshot saved at a caller-hinted token boundary.
    if (!prefix_hit && req.reuse_prefix && s.use_muse) {
        const auto spans = s.collect_muse_ring_spans();
        size_t lcp_raw = s.cached_kv_tokens.empty() || req.prompt_ids.empty()
            ? 0 : longest_common_prefix(s.cached_kv_tokens, req.prompt_ids);
        const size_t resume_cap = req.prompt_ids.empty() ? 0 : req.prompt_ids.size() - 1u;
        const size_t lcp = std::min(lcp_raw, resume_cap);
        size_t live_len = 0;
        if (s.muse_cache_enabled() && lcp > 0 && s.muse_live_resume_valid(lcp)) {
            live_len = lcp;
        }
        const MusePrefixCheckpoint* ck = nullptr;
        if (s.muse_cache_enabled()) {
            for (auto it = s.muse_ckpts.rbegin(); it != s.muse_ckpts.rend(); ++it) {
                if (it->token_len == 0 || it->token_len > lcp) continue;
                if (it->kv_layers != s.kv.config().num_layers || it->kv_dtype != s.kv.config().dtype) continue;
                if (!Impl::blobs_match_spans(spans, it->ring_blobs)) continue;
                ck = &(*it);
                break;
            }
        }
        const size_t ck_len = ck ? ck->token_len : 0;
        if (live_len >= ck_len && live_len > 0) {
            if (Status st = s.kv.truncate(static_cast<int32_t>(live_len), s.stream); !st) {
                s.clear_prefix_cache_unlocked();
                return st;
            }
            pf_pos = live_len;
            prefix_hit = true;
            prefix_hit_len = static_cast<int64_t>(live_len);
            out.cached_tokens = live_len;
        } else if (ck_len > 0) {
            if (!Impl::copy_spans_h2d(spans, ck->ring_blobs, s.stream)) {
                s.clear_prefix_cache_unlocked();
                return Status::error(StatusCode::BackendError, "failed restoring Muse ring prefix state");
            }
            if (Status st = s.kv.truncate(static_cast<int32_t>(ck_len), s.stream); !st) {
                s.clear_prefix_cache_unlocked();
                return st;
            }
            pf_pos = ck_len;
            prefix_hit = true;
            prefix_hit_len = static_cast<int64_t>(ck_len);
            out.cached_tokens = ck_len;
        } else {
            s.muse_ckpts.clear();
        }
        if (prefix_hit) {
            s.muse_ckpts.erase(
                std::remove_if(s.muse_ckpts.begin(), s.muse_ckpts.end(),
                               [lcp_raw](const MusePrefixCheckpoint& c) { return c.token_len > lcp_raw; }),
                s.muse_ckpts.end());
        }
        if (const char* dbg = std::getenv("LOOM_PREFIX_DEBUG"); dbg && dbg[0]) {
            std::fprintf(stderr, "[muse] prefix: in=%zu cached_kv=%zu lcp=%zu live=%zu ckpt=%zu resume=%zu\n",
                         req.prompt_ids.size(), s.cached_kv_tokens.size(), lcp_raw, live_len, ck_len,
                         static_cast<size_t>(prefix_hit_len));
            std::fflush(stderr);
        }
    }
    if (!draft_prefix_hit) {
        s.draft_ctx_len = 0;
        s.draft_kv_start_pos = prompt_tail_start;
        s.draft_kv_valid = false;
    }

    std::vector<int32_t> ctx_prompt_pos(req.prompt_ids.size());
    std::vector<int32_t> ctx_prompt_slot(req.prompt_ids.size(), -1);
    if (run_companion) {
        for (size_t i = 0; i < req.prompt_ids.size(); ++i) {
            ctx_prompt_pos[i] = static_cast<int32_t>(i);
            ctx_prompt_slot[i] = (static_cast<int64_t>(i) >= prompt_tail_start)
                                     ? static_cast<int32_t>(static_cast<int64_t>(i) - prompt_tail_start)
                                     : -1;
        }
    }

    // Reset recurrent state only on full prefill miss (never wipe restored checkpoints).
    if (!prefix_hit) {
        s.hybrid_ckpts.clear();
        s.muse_ckpts.clear();
        if (s.use_dory2 && s.dory2_rt.gdp_slab && s.dory2_rt.gdp_bytes > 0) {
            if (!hip_ok(hipMemsetAsync(s.dory2_rt.gdp_slab, 0, s.dory2_rt.gdp_bytes, s.stream), "dory2 gdp reset") ||
                !hip_ok(hipMemsetAsync(s.dory2_rt.conv_slab, 0, s.dory2_rt.conv_bytes, s.stream), "dory2 conv reset")) {
                s.clear_prefix_cache_unlocked();
                return Status::error(StatusCode::BackendError, "failed resetting Dory2 state");
            }
        }
        if ((s.use_lfm3 || s.use_lfm2_moe) && s.lfm3_conv_slab && s.lfm3_conv_bytes > 0) {
            if (!hip_ok(hipMemsetAsync(s.lfm3_conv_slab, 0, s.lfm3_conv_bytes, s.stream), "lfm conv reset")) {
                s.clear_prefix_cache_unlocked();
                return Status::error(StatusCode::BackendError, "failed resetting LFM conv state");
            }
        }
        if (s.use_zaya) {
            if (!hip_ok(hipMemsetAsync(s.d_zaya_state_conv, 0, s.zaya_state_conv_bytes, s.stream), "zaya state_conv reset") ||
                !hip_ok(hipMemsetAsync(s.d_zaya_state_v, 0, s.zaya_state_v_bytes, s.stream), "zaya state_v reset")) {
                s.clear_prefix_cache_unlocked();
                return Status::error(StatusCode::BackendError, "failed resetting Zaya CCA state");
            }
        }
        if (s.use_inkling) {
            const int64_t kv_row = static_cast<int64_t>(s.cfg.num_key_value_heads) * s.cfg.head_dim;
            const int64_t cdims[4] = {kv_row, kv_row, static_cast<int64_t>(s.cfg.hidden_size), static_cast<int64_t>(s.cfg.hidden_size)};
            for (size_t i = 0; i < s.inkling_conv.size(); ++i) {
                const size_t cb = 16u * static_cast<size_t>(cdims[i % 4u]) * sizeof(float);
                if (!hip_ok(hipMemsetAsync(s.inkling_conv[i], 0, cb, s.stream), "inkling conv reset")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "failed resetting Inkling conv state");
                }
            }
        }
    }
    if (run_dory2_loop_draft && !d2_draft_prefix_hit) {
        if (!hip_ok(hipMemsetAsync(s.dory2_draft_rt.gdp_slab, 0, s.dory2_draft_rt.gdp_bytes, s.stream), "dory2 dft gdp reset") ||
            !hip_ok(hipMemsetAsync(s.dory2_draft_rt.conv_slab, 0, s.dory2_draft_rt.conv_bytes, s.stream), "dory2 dft conv reset")) {
            s.clear_prefix_cache_unlocked();
            return Status::error(StatusCode::BackendError, "failed resetting Dory2 draft state");
        }
        if (Status st = s.dory2_draft_kv.reset(s.stream); !st) return st;
    }
    if (run_dflash2 && !dflash2_prefix_hit) {
        if (Status st = s.draft_kv.reset(s.stream); !st) return st;
    }

    // 3. Chunked prefill.
    if (s.use_chunked && s.use_inkling_lm_pf) {
        struct LmChunk {
            size_t bkt_idx = 0;
            size_t m = 0;
            size_t real_tokens = 0;
            size_t start_pos = 0;
            size_t slab_off = 0;
            size_t tok_off = 0;
            size_t pos_off = 0;
            size_t emb_off = 0;
            size_t res_off = 0;
            size_t tap_off = 0;
            size_t h_bytes = 0;
            size_t bs_plane_bytes = 0;
            std::vector<int32_t> host_tok;
            std::vector<int32_t> host_pos;
        };
        const size_t H = static_cast<size_t>(s.cfg.hidden_size);
        const size_t I = static_cast<size_t>(s.cfg.moe_intermediate_size);
        const size_t TK = static_cast<size_t>(s.cfg.num_experts_per_tok);
        const uint32_t E = s.cfg.num_experts;
        const uint32_t n_bs = s.inkling_lm_n_bs;
        const uint32_t n_epi = s.inkling_lm_n_epi;
        const bool use_pin_emb = (s.h_embed_pin != nullptr);
        const bool grp_stage = s.use_inkling_grp_stage;
        size_t max_slab_bytes = 1024ull * 1024ull * 1024ull;
        if (const char* env_ms = std::getenv("LOOM_LM_MAX_SLAB_MB")) {
            const long mb = std::strtol(env_ms, nullptr, 10);
            if (mb > 0) max_slab_bytes = static_cast<size_t>(mb) * 1024ull * 1024ull;
        }
        for (;;) {
        std::vector<LmChunk> chunks;
        size_t total_slab = 0;
        const size_t full_idx = s.lm_pf_buckets.size() - 1u;
        while (pf_pos + static_cast<size_t>(s.chunk_size) <= req.prompt_ids.size()) {
            LmChunk ch;
            ch.bkt_idx = full_idx;
            ch.m = s.chunk_size;
            ch.real_tokens = s.chunk_size;
            ch.start_pos = pf_pos;
            ch.h_bytes = ch.m * H * sizeof(uint16_t);
            ch.bs_plane_bytes = ch.m * H * sizeof(float);
            ch.slab_off = total_slab;
            ch.tok_off = ch.slab_off + ch.h_bytes + static_cast<size_t>(n_bs) * ch.bs_plane_bytes;
            ch.pos_off = ch.tok_off + ch.m * sizeof(int32_t);
            ch.emb_off = ch.pos_off + ch.m * sizeof(int32_t);
            ch.res_off = ch.emb_off + (use_pin_emb ? ch.h_bytes : 0u);
            ch.tap_off = ch.res_off + (grp_stage ? ch.bs_plane_bytes : 0u);
            total_slab = ch.tap_off + ((run_companion && s.dcfg.dflare) ? 3u * ch.h_bytes : 0u);
            ch.host_tok.assign(req.prompt_ids.begin() + static_cast<ptrdiff_t>(pf_pos),
                               req.prompt_ids.begin() + static_cast<ptrdiff_t>(pf_pos + ch.m));
            ch.host_pos.resize(ch.m);
            for (size_t j = 0; j < ch.m; ++j) ch.host_pos[j] = static_cast<int32_t>(pf_pos + j);
            chunks.push_back(std::move(ch));
            pf_pos += static_cast<size_t>(s.chunk_size);
            if (total_slab >= max_slab_bytes) break;
        }
        const size_t tail_tokens = req.prompt_ids.size() - pf_pos;
        if (tail_tokens >= 16u && (chunks.empty() || total_slab < max_slab_bytes)) {
            size_t bi = full_idx;
            for (size_t ti = 0; ti < s.lm_pf_buckets.size(); ++ti) {
                if (static_cast<size_t>(s.lm_pf_buckets[ti].m) >= tail_tokens) { bi = ti; break; }
            }
            LmChunk ch;
            ch.bkt_idx = bi;
            ch.m = s.lm_pf_buckets[bi].m;
            ch.real_tokens = tail_tokens;
            ch.start_pos = pf_pos;
            ch.h_bytes = ch.m * H * sizeof(uint16_t);
            ch.bs_plane_bytes = ch.m * H * sizeof(float);
            ch.slab_off = total_slab;
            ch.tok_off = ch.slab_off + ch.h_bytes + static_cast<size_t>(n_bs) * ch.bs_plane_bytes;
            ch.pos_off = ch.tok_off + ch.m * sizeof(int32_t);
            ch.emb_off = ch.pos_off + ch.m * sizeof(int32_t);
            ch.res_off = ch.emb_off + (use_pin_emb ? ch.h_bytes : 0u);
            ch.tap_off = ch.res_off + (grp_stage ? ch.bs_plane_bytes : 0u);
            total_slab = ch.tap_off + ((run_companion && s.dcfg.dflare) ? 3u * ch.h_bytes : 0u);
            ch.host_tok.assign(ch.m, req.prompt_ids[pf_pos]);
            std::memcpy(ch.host_tok.data(), req.prompt_ids.data() + pf_pos, tail_tokens * sizeof(int32_t));
            ch.host_pos.assign(ch.m, -1);
            for (size_t j = 0; j < tail_tokens; ++j) ch.host_pos[j] = static_cast<int32_t>(pf_pos + j);
            chunks.push_back(std::move(ch));
            pf_pos = req.prompt_ids.size();
        }
        if (!chunks.empty()) {
            const size_t n_chunks = chunks.size();
            const bool multi = (n_chunks > 1u);
            if (multi && total_slab > s.h_lm_slab_bytes) {
                if (s.h_lm_slab) { (void)hipHostFree(s.h_lm_slab); s.h_lm_slab = nullptr; s.h_lm_slab_bytes = 0; }
                if (hipHostMalloc(&s.h_lm_slab, total_slab, hipHostMallocDefault) != hipSuccess) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::OutOfMemory, "failed allocating pinned Inkling layer-major host slab");
                }
                s.h_lm_slab_bytes = total_slab;
            }
            uint8_t* slab = static_cast<uint8_t*>(s.h_lm_slab);
            if (multi) {
                for (const auto& ch : chunks) {
                    std::memcpy(slab + ch.tok_off, ch.host_tok.data(), ch.m * sizeof(int32_t));
                    std::memcpy(slab + ch.pos_off, ch.host_pos.data(), ch.m * sizeof(int32_t));
                    if (use_pin_emb && !s.gather_embed_rows(ch.host_tok.data(), ch.m, slab + ch.emb_off, err)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::InvalidArg, err);
                    }
                }
            }
            const int32_t req_len = static_cast<int32_t>(req.prompt_ids.size());
            const bool use_db = grp_stage && s.use_inkling_grp_db;
            const uint32_t e_grp_plan = s.inkling_grp_experts;
            auto a256_lm = [](size_t v) { return (v + 255u) & ~size_t(255u); };
            std::vector<std::pair<size_t, size_t>> grp_mbatches;
            struct StageItem {
                uint32_t mi = 0;
                uint32_t eg = 0;
                uint32_t ec = 0;
            };
            std::vector<StageItem> stage_plan;
            void* db_ptrs[2][4] = {{nullptr, nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr, nullptr}};
            if (grp_stage) {
                size_t max_part_bytes = 128ull * 1024ull * 1024ull;
                if (const char* env_mp = std::getenv("LOOM_LM_MAX_PART_MB")) {
                    const long mb = std::strtol(env_mp, nullptr, 10);
                    if (mb > 0) max_part_bytes = static_cast<size_t>(mb) * 1024ull * 1024ull;
                }
                for (size_t cb = 0; cb < n_chunks; ) {
                    size_t ce = cb, pbytes = 0;
                    while (ce < n_chunks) {
                        const size_t cb_part = a256_lm(chunks[ce].m * H * 2u);
                        if (ce > cb && pbytes + cb_part > max_part_bytes) break;
                        pbytes += cb_part;
                        ++ce;
                    }
                    grp_mbatches.emplace_back(cb, ce);
                    cb = ce;
                }
                if (use_db) {
                    for (uint32_t mi = 0; mi < n_epi; ++mi) {
                        for (size_t mb_i = 0; mb_i < grp_mbatches.size(); ++mb_i) {
                            for (uint32_t eg = 0; eg < E; eg += e_grp_plan) {
                                stage_plan.push_back(StageItem{mi, eg, std::min<uint32_t>(e_grp_plan, E - eg)});
                            }
                        }
                    }
                }
            }

            // Phase A: Body (L0..split_layer-1) for all chunks; double-buffered L20 g=0..1 overlaps behind body compute.
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                if (is_cancelled()) {
                    if (use_db) (void)s.expert_tier->sync_group_dma();
                    s.clear_prefix_cache_unlocked();
                    out.finish_reason = FinishReason::Cancelled;
                    return Status::ok();
                }
                auto& ch = chunks[ci];
                auto& bk = s.lm_pf_buckets[ch.bkt_idx];
                if (multi) {
                    // Use per-chunk pinned tok/pos/emb slots to avoid overwriting shared staging across async chunks.
                    if (use_pin_emb) {
                        if (!hip_ok(hipMemcpyAsync(s.d_emb_chunk, slab + ch.emb_off, ch.h_bytes,
                                                   hipMemcpyHostToDevice, s.stream), "H2D lm emb")) {
                            if (use_db) (void)s.expert_tier->sync_group_dma();
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D lm emb failed");
                        }
                    } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, slab + ch.tok_off, ch.m * sizeof(int32_t),
                                                      hipMemcpyHostToDevice, s.stream), "H2D lm chunk_tok")) {
                        if (use_db) (void)s.expert_tier->sync_group_dma();
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D lm chunk_tok failed");
                    }
                    if (!hip_ok(hipMemcpyAsync(s.kv.pos_ids_ptr(), slab + ch.pos_off, ch.m * sizeof(int32_t),
                                               hipMemcpyHostToDevice, s.stream), "H2D lm pos_ids")) {
                        if (use_db) (void)s.expert_tier->sync_group_dma();
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D lm pos_ids failed");
                    }
                } else {
                    if (use_pin_emb) {
                        if (!s.gather_embed_rows(ch.host_tok.data(), ch.m, s.h_emb_chunk_pin, err)) {
                            if (use_db) (void)s.expert_tier->sync_group_dma();
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::InvalidArg, err);
                        }
                        if (!hip_ok(hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin, ch.h_bytes,
                                                   hipMemcpyHostToDevice, s.stream), "H2D lm emb")) {
                            if (use_db) (void)s.expert_tier->sync_group_dma();
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D lm emb failed");
                        }
                    } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, ch.host_tok.data(), ch.m * sizeof(int32_t),
                                                      hipMemcpyHostToDevice, s.stream), "H2D lm chunk_tok")) {
                        if (use_db) (void)s.expert_tier->sync_group_dma();
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D lm chunk_tok failed");
                    }
                    if (Status st = s.kv.prepare_explicit(ch.host_pos.data(), static_cast<int32_t>(ch.m), req_len, s.stream); !st) {
                        if (use_db) (void)s.expert_tier->sync_group_dma();
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                }
                if (Status st = bk.body_exec.run(*bk.body_bind, s.stream); !st) {
                    if (use_db) (void)s.expert_tier->sync_group_dma();
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (ci == 0u && use_db && !stage_plan.empty()) {
                    // Queue L20 g=0 (and g=1) after chunk 0's body launch so H2D overlaps Body compute.
                    const uint32_t n_prime = static_cast<uint32_t>(std::min<size_t>(2u, stage_plan.size()));
                    for (uint32_t pb = 0; pb < n_prime; ++pb) {
                        const auto& it = stage_plan[pb];
                        if (Status st = s.expert_tier->enqueue_expert_group(it.mi, it.eg, it.ec, pb, 2u,
                                                                            s.stream, db_ptrs[pb], 4u); !st) {
                            s.expert_tier->invalidate_vram_cache();
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                    }
                }
                if (multi) {
                    uint8_t* sp = slab + ch.slab_off;
                    if (!hip_ok(hipMemcpyAsync(sp, s.d_h_chunk, ch.h_bytes, hipMemcpyDeviceToHost, s.stream), "D2H lm h")) {
                        if (use_db) (void)s.expert_tier->sync_group_dma();
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H lm h failed");
                    }
                    for (uint32_t k = 0; k < n_bs; ++k) {
                        if (!hip_ok(hipMemcpyAsync(sp + ch.h_bytes + static_cast<size_t>(k) * ch.bs_plane_bytes,
                                                   s.d_lm_bs[k], ch.bs_plane_bytes, hipMemcpyDeviceToHost, s.stream), "D2H lm bs")) {
                            if (use_db) (void)s.expert_tier->sync_group_dma();
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "D2H lm bs failed");
                        }
                    }
                    if (run_companion && s.dcfg.dflare && s.tap_chunk.size() >= 3u) {
                        for (size_t tk = 0; tk < 3u; ++tk) {
                            if (!hip_ok(hipMemcpyAsync(slab + ch.tap_off + tk * ch.h_bytes,
                                                       s.tap_chunk[tk], ch.h_bytes, hipMemcpyDeviceToHost, s.stream), "D2H lm tap")) {
                                if (use_db) (void)s.expert_tier->sync_group_dma();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2H lm tap failed");
                            }
                        }
                    }
                }
            }

            // Phase B: Offloaded epilogue layer-by-layer (each layer/expert-group streams over PCIe once per macro-batch).
            if (grp_stage) {
                const auto& mbatches = grp_mbatches;
                auto a256 = a256_lm;
                size_t need_xq = 0, need_xs = 0, need_slot = 0, need_off = 0, need_tw = 0, need_part = 0;
                const size_t off_stride = a256((static_cast<size_t>(E) + 1u) * sizeof(int32_t));
                for (const auto& [cb, ce] : mbatches) {
                    size_t bxq = 0, bxs = 0, bsl = 0, bof = 0, btw = 0, bpt = 0;
                    for (size_t ci = cb; ci < ce; ++ci) {
                        const size_t m = chunks[ci].m;
                        const size_t mp = m * TK;
                        bxq += a256(m * H);
                        bxs += a256(m * sizeof(float));
                        bsl += a256(mp * sizeof(int32_t));
                        bof += off_stride;
                        btw += a256(mp * sizeof(float));
                        bpt += a256(m * H * 2u);
                    }
                    need_xq = std::max(need_xq, bxq);
                    need_xs = std::max(need_xs, bxs);
                    need_slot = std::max(need_slot, bsl);
                    need_off = std::max(need_off, bof);
                    need_tw = std::max(need_tw, btw);
                    need_part = std::max(need_part, bpt);
                }
                auto grow_dev = [](void*& ptr, size_t& cap, size_t need, const char* what) -> Status {
                    if (need <= cap) return Status::ok();
                    if (ptr) { (void)hipFree(ptr); ptr = nullptr; cap = 0; }
                    if (hipMalloc(&ptr, need) != hipSuccess) {
                        return Status::error(StatusCode::OutOfMemory, what);
                    }
                    cap = need;
                    return Status::ok();
                };
                if (Status st = grow_dev(s.d_ep_xq, s.d_ep_xq_bytes, need_xq, "alloc d_ep_xq"); !st) return st;
                if (Status st = grow_dev(s.d_ep_xs, s.d_ep_xs_bytes, need_xs, "alloc d_ep_xs"); !st) return st;
                if (Status st = grow_dev(s.d_ep_slot, s.d_ep_slot_bytes, need_slot, "alloc d_ep_slot"); !st) return st;
                if (Status st = grow_dev(s.d_ep_off, s.d_ep_off_bytes, need_off, "alloc d_ep_off"); !st) return st;
                if (Status st = grow_dev(s.d_ep_tw, s.d_ep_tw_bytes, need_tw, "alloc d_ep_tw"); !st) return st;
                if (Status st = grow_dev(s.d_ep_part, s.d_ep_part_bytes, need_part, "alloc d_ep_part"); !st) return st;

                const size_t max_mp = static_cast<size_t>(s.chunk_size) * TK;
                uint8_t* ws_p = static_cast<uint8_t*>(s.d_lm_ws);
                void* p_mid = ws_p; ws_p += a256(max_mp * I * 2u);
                void* p_mq = ws_p; ws_p += a256(max_mp * I);
                void* p_ms = ws_p; ws_p += a256(max_mp * sizeof(float));
                void* p_msum = ws_p; ws_p += a256(max_mp * sizeof(float));
                void* p_xsum = ws_p;
                const float gcap = static_cast<float>(s.cfg.mlp_gate_softcap);
                const float ucap = static_cast<float>(s.cfg.mlp_up_softcap);
                const uint32_t e_grp = s.inkling_grp_experts;
                size_t stage_idx = 0;

                for (uint32_t mi = 0; mi < n_epi; ++mi) {
                    void* h_in_ptr = ((mi & 1u) != 0u) ? s.d_lm_h_tmp : s.d_h_chunk;
                    void* h_out_ptr = ((mi & 1u) != 0u) ? s.d_h_chunk : s.d_lm_h_tmp;
                    for (const auto& [cb, ce] : mbatches) {
                        const bool b_multi = ((ce - cb) > 1u);
                        std::vector<void*> xq_c(ce - cb), xs_c(ce - cb), sl_c(ce - cb), of_c(ce - cb), tw_c(ce - cb), pt_c(ce - cb);
                        size_t oxq = 0, oxs = 0, osl = 0, oof = 0, otw = 0, opt = 0;
                        // B1: EpiPre (attn + norm + route) + quant_x + align_sort per chunk.
                        for (size_t ci = cb; ci < ce; ++ci) {
                            if (is_cancelled()) {
                                (void)hipStreamSynchronize(s.stream);
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                out.finish_reason = FinishReason::Cancelled;
                                return Status::ok();
                            }
                            const size_t bi = ci - cb;
                            auto& ch = chunks[ci];
                            auto& bk = s.lm_pf_buckets[ch.bkt_idx];
                            xq_c[bi] = static_cast<uint8_t*>(s.d_ep_xq) + oxq; oxq += a256(ch.m * H);
                            xs_c[bi] = static_cast<uint8_t*>(s.d_ep_xs) + oxs; oxs += a256(ch.m * sizeof(float));
                            sl_c[bi] = static_cast<uint8_t*>(s.d_ep_slot) + osl; osl += a256(ch.m * TK * sizeof(int32_t));
                            of_c[bi] = static_cast<uint8_t*>(s.d_ep_off) + oof; oof += off_stride;
                            tw_c[bi] = static_cast<uint8_t*>(s.d_ep_tw) + otw; otw += a256(ch.m * TK * sizeof(float));
                            pt_c[bi] = static_cast<uint8_t*>(s.d_ep_part) + opt; opt += a256(ch.m * H * 2u);
                            if (multi) {
                                uint8_t* sp = slab + ch.slab_off;
                                if (!hip_ok(hipMemcpyAsync(s.kv.pos_ids_ptr(), slab + ch.pos_off, ch.m * sizeof(int32_t),
                                                           hipMemcpyHostToDevice, s.stream), "H2D lm pos_ids") ||
                                    !hip_ok(hipMemcpyAsync(h_in_ptr, sp, ch.h_bytes, hipMemcpyHostToDevice, s.stream), "H2D lm h")) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "H2D lm pre failed");
                                }
                                for (uint32_t k = 0; k < n_bs; ++k) {
                                    if (!hip_ok(hipMemcpyAsync(s.d_lm_bs[k],
                                                               sp + ch.h_bytes + static_cast<size_t>(k) * ch.bs_plane_bytes,
                                                               ch.bs_plane_bytes, hipMemcpyHostToDevice, s.stream), "H2D lm bs")) {
                                        s.expert_tier->invalidate_vram_cache();
                                        s.clear_prefix_cache_unlocked();
                                        return Status::error(StatusCode::BackendError, "H2D lm bs failed");
                                    }
                                }
                            }
                            if (Status st = bk.epi_pre_exec[mi].run(*bk.epi_pre_bind[mi], s.stream); !st) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return st;
                            }
                            const int32_t mi32 = static_cast<int32_t>(ch.m);
                            const int32_t mp32 = static_cast<int32_t>(ch.m * TK);
                            if (loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(
                                    s.d_ep_mlp_in, xq_c[bi], xs_c[bi], p_xsum,
                                    mi32, static_cast<int32_t>(H), static_cast<int32_t>(H), 0, 0, s.stream) != FLYDSL_AOT_SUCCESS ||
                                loom_aot_flydsl_moe_align_sort_int32_gfx1201_call(
                                    s.d_ep_ids, sl_c[bi], of_c[bi], mp32, static_cast<int32_t>(E), s.stream) != FLYDSL_AOT_SUCCESS) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "Inkling group-stage quant_x/align_sort failed");
                            }
                            if (!hip_ok(hipMemcpyAsync(tw_c[bi], s.d_ep_w, ch.m * TK * sizeof(float),
                                                       hipMemcpyDeviceToDevice, s.stream), "D2D ep topk_w") ||
                                !hip_ok(hipMemsetAsync(pt_c[bi], 0, ch.m * H * 2u, s.stream), "memset ep acc")) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2D ep topk_w / memset acc failed");
                            }
                            if (b_multi && !hip_ok(hipMemcpyAsync(slab + ch.res_off, s.d_ep_res_f, ch.bs_plane_bytes,
                                                                  hipMemcpyDeviceToHost, s.stream), "D2H ep res_f")) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2H ep res_f failed");
                            }
                        }
                        // B2: Stage experts [eg, eg+ec) into vram_pool_ (double-buffered ping-pong on copy_stream_ when e_grp_2 > 0) and run W13 -> quant_mid -> W2.
                        for (uint32_t eg = 0; eg < E; eg += e_grp) {
                            const uint32_t ec = std::min<uint32_t>(e_grp, E - eg);
                            void* sync_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                            void** gptrs = sync_ptrs;
                            uint32_t db_buf = 0u;
                            if (use_db) {
                                db_buf = static_cast<uint32_t>(stage_idx & 1u);
                                if (Status st = s.expert_tier->wait_expert_group(db_buf, s.stream); !st) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                                gptrs = db_ptrs[db_buf];
                            } else {
                                if (Status st = s.expert_tier->stage_expert_group(mi, eg, ec, s.stream, sync_ptrs, 4u); !st) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                            }
                            for (size_t ci = cb; ci < ce; ++ci) {
                                const size_t bi = ci - cb;
                                const auto& ch = chunks[ci];
                                const int32_t mi32 = static_cast<int32_t>(ch.m);
                                const int32_t mp32 = static_cast<int32_t>(ch.m * TK);
                                void* off_g = static_cast<int32_t*>(of_c[bi]) + eg;
                                if (!hip_ok(hipMemsetAsync(p_mid, 0, ch.m * TK * I * 2u, s.stream), "memset p_mid")) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "memset p_mid failed");
                                }
                                if (loom_aot_flydsl_inkling_moe_i8_w13_silu_wmma_bf16_gfx1201_call(
                                        xq_c[bi], xs_c[bi], sl_c[bi], off_g, gptrs[0], gptrs[1], p_mid,
                                        mi32, static_cast<int32_t>(TK), static_cast<int32_t>(ec),
                                        static_cast<int32_t>(I), static_cast<int32_t>(H), gcap, ucap, s.stream) != FLYDSL_AOT_SUCCESS ||
                                    loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(
                                        p_mid, p_mq, p_ms, p_msum,
                                        mp32, static_cast<int32_t>(I), static_cast<int32_t>(I), 0, 0, s.stream) != FLYDSL_AOT_SUCCESS ||
                                    loom_aot_flydsl_inkling_moe_i8_w2_acc_bf16_gfx1201_call(
                                        p_mq, p_ms, sl_c[bi], tw_c[bi], off_g, gptrs[2], gptrs[3], pt_c[bi],
                                        mi32, static_cast<int32_t>(TK), static_cast<int32_t>(ec),
                                        static_cast<int32_t>(H), static_cast<int32_t>(I), s.stream) != FLYDSL_AOT_SUCCESS) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "Inkling group-stage w13/quant_mid/w2 failed");
                                }
                            }
                            if (use_db) {
                                if (Status st = s.expert_tier->mark_expert_group_consumed(db_buf, s.stream); !st) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                                if (stage_idx + 2u < stage_plan.size()) {
                                    const auto& nxt = stage_plan[stage_idx + 2u];
                                    if (Status st = s.expert_tier->enqueue_expert_group(nxt.mi, nxt.eg, nxt.ec, db_buf, 2u,
                                                                                        s.stream, db_ptrs[db_buf], 4u); !st) {
                                        s.expert_tier->invalidate_vram_cache();
                                        s.clear_prefix_cache_unlocked();
                                        return st;
                                    }
                                }
                                ++stage_idx;
                            }
                        }
                        // B3: Weighted reduce + EpiPost (mlp_sconv + residual add + cast bf16) per chunk.
                        for (size_t ci = cb; ci < ce; ++ci) {
                            const size_t bi = ci - cb;
                            auto& ch = chunks[ci];
                            auto& bk = s.lm_pf_buckets[ch.bkt_idx];
                            if (!hip_ok(hipMemcpyAsync(s.d_ep_mlp_out, pt_c[bi], ch.h_bytes,
                                                       hipMemcpyDeviceToDevice, s.stream), "D2D ep acc out")) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2D ep acc out failed");
                            }
                            if (multi && !hip_ok(hipMemcpyAsync(s.kv.pos_ids_ptr(), slab + ch.pos_off,
                                                                ch.m * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D lm post pos")) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D lm post pos failed");
                            }
                            if (b_multi && !hip_ok(hipMemcpyAsync(s.d_ep_res_f, slab + ch.res_off, ch.bs_plane_bytes,
                                                                  hipMemcpyHostToDevice, s.stream), "H2D ep res_f")) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D ep res_f failed");
                            }
                            if (Status st = bk.epi_post_exec[mi].run(*bk.epi_post_bind[mi], s.stream); !st) {
                                s.expert_tier->invalidate_vram_cache();
                                s.clear_prefix_cache_unlocked();
                                return st;
                            }
                            if (multi && (mi + 1u) < n_epi) {
                                if (!hip_ok(hipMemcpyAsync(slab + ch.slab_off, h_out_ptr, ch.h_bytes,
                                                           hipMemcpyDeviceToHost, s.stream), "D2H lm h out")) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "D2H lm h out failed");
                                }
                            }
                            if (run_companion && s.dcfg.dflare && (mi + 1u) == n_epi &&
                                static_cast<int64_t>(ch.start_pos + ch.real_tokens) > prompt_tail_start) {
                                if (multi && s.tap_chunk.size() >= 3u) {
                                    for (size_t tk = 0; tk < 3u; ++tk) {
                                        if (!hip_ok(hipMemcpyAsync(s.tap_chunk[tk], slab + ch.tap_off + tk * ch.h_bytes,
                                                                   ch.h_bytes, hipMemcpyHostToDevice, s.stream), "H2D lm tap")) {
                                            s.expert_tier->invalidate_vram_cache();
                                            s.clear_prefix_cache_unlocked();
                                            return Status::error(StatusCode::BackendError, "H2D lm tap failed");
                                        }
                                    }
                                }
                                if (Status st = bk.final_norm_exec.run(*bk.final_norm_bind, s.stream); !st) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                                const size_t cs = static_cast<size_t>(s.chunk_size);
                                std::vector<int32_t> ctx_pos_h(cs, 0), ctx_app_h(cs, -1);
                                for (size_t j = 0; j < ch.real_tokens; ++j) {
                                    ctx_pos_h[j] = ctx_prompt_pos[ch.start_pos + j];
                                    ctx_app_h[j] = ctx_prompt_slot[ch.start_pos + j];
                                }
                                if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_chunk, ctx_pos_h.data(), cs * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D lm ctx pos") ||
                                    !hip_ok(hipMemcpyAsync(s.d_ctx_append_chunk, ctx_app_h.data(), cs * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D lm ctx app")) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "H2D lm ctx failed");
                                }
                                if (Status st = s.ctx_chunk_exec.run(*s.ctx_chunk_b, s.stream); !st) {
                                    s.expert_tier->invalidate_vram_cache();
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                                if (ci + 1u == n_chunks && pf_pos == req.prompt_ids.size()) {
                                    const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                                    const uint8_t* src = static_cast<const uint8_t*>(s.d_ctx_out_chunk) +
                                                         (ch.real_tokens - 1u) * hb;
                                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, src, hb, hipMemcpyDeviceToDevice, s.stream), "D2D lm dflare ctx")) {
                                        s.expert_tier->invalidate_vram_cache();
                                        s.clear_prefix_cache_unlocked();
                                        return Status::error(StatusCode::BackendError, "D2D lm dflare ctx failed");
                                    }
                                }
                            }
                        }
                    }
                }
                s.expert_tier->invalidate_vram_cache();
            } else {
                for (uint32_t mi = 0; mi < n_epi; ++mi) {
                    void* h_in_ptr = ((mi & 1u) != 0u) ? s.d_lm_h_tmp : s.d_h_chunk;
                    void* h_out_ptr = ((mi & 1u) != 0u) ? s.d_h_chunk : s.d_lm_h_tmp;
                    for (size_t ci = 0; ci < n_chunks; ++ci) {
                        if (is_cancelled()) {
                            s.clear_prefix_cache_unlocked();
                            out.finish_reason = FinishReason::Cancelled;
                            return Status::ok();
                        }
                        auto& ch = chunks[ci];
                        auto& bk = s.lm_pf_buckets[ch.bkt_idx];
                        if (multi) {
                            uint8_t* sp = slab + ch.slab_off;
                            if (!hip_ok(hipMemcpyAsync(s.kv.pos_ids_ptr(), slab + ch.pos_off, ch.m * sizeof(int32_t),
                                                       hipMemcpyHostToDevice, s.stream), "H2D lm pos_ids")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D lm pos_ids failed");
                            }
                            if (!hip_ok(hipMemcpyAsync(h_in_ptr, sp, ch.h_bytes, hipMemcpyHostToDevice, s.stream), "H2D lm h")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D lm h failed");
                            }
                            for (uint32_t k = 0; k < n_bs; ++k) {
                                if (!hip_ok(hipMemcpyAsync(s.d_lm_bs[k],
                                                           sp + ch.h_bytes + static_cast<size_t>(k) * ch.bs_plane_bytes,
                                                           ch.bs_plane_bytes, hipMemcpyHostToDevice, s.stream), "H2D lm bs")) {
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "H2D lm bs failed");
                                }
                            }
                        }
                        if (Status st = bk.epi_exec[mi].run(*bk.epi_bind[mi], s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        // Skip D2H on the last layer: only chunk C-1's final row is needed for FinalNorm.
                        if (multi && (mi + 1u) < n_epi) {
                            if (!hip_ok(hipMemcpyAsync(slab + ch.slab_off, h_out_ptr, ch.h_bytes,
                                                       hipMemcpyDeviceToHost, s.stream), "D2H lm h out")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2H lm h out failed");
                            }
                        }
                    }
                }
            }

            // Phase C: FinalNorm + LM head on the last chunk's final real token.
            if (pf_pos == req.prompt_ids.size()) {
                const auto& last_ch = chunks.back();
                const size_t last_row = last_ch.real_tokens - 1u;
                void* final_h_buf = ((n_epi & 1u) != 0u) ? s.d_lm_h_tmp : s.d_h_chunk;
                if (!hip_ok(hipMemcpyAsync(s.d_lm_h_1,
                                           static_cast<uint8_t*>(final_h_buf) + last_row * s.h_row_bytes,
                                           s.h_row_bytes, hipMemcpyDeviceToDevice, s.stream), "D2D lm h1")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "D2D lm h1 failed");
                }
                const size_t bs_row_bytes = H * sizeof(float);
                for (uint32_t k = 0; k < n_bs; ++k) {
                    if (!hip_ok(hipMemcpyAsync(s.d_lm_bs_1[k],
                                               static_cast<uint8_t*>(s.d_lm_bs[k]) + last_row * bs_row_bytes,
                                               bs_row_bytes, hipMemcpyDeviceToDevice, s.stream), "D2D lm bs1")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2D lm bs1 failed");
                    }
                }
                if (Status st = s.lm_norm_exec.run(*s.lm_norm_bind, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (Status st = s.lm_exec.run(*s.lm_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (!hip_ok(hipMemcpyAsync(s.h_logits_pinned ? static_cast<void*>(s.h_logits_pinned)
                                                             : static_cast<void*>(s.h_logits.data()),
                                           s.d_logits, s.logits_bytes, hipMemcpyDeviceToHost, s.stream), "D2H logits") ||
                    !hip_ok(hipStreamSynchronize(s.stream), "sync logits")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "D2H/sync logits failed");
                }
                if (s.h_logits_pinned) std::memcpy(s.h_logits.data(), s.h_logits_pinned, s.logits_bytes);
            } else {
                // Keep chunks[c].host_pos / host_tok alive until async copies complete.
                if (!hip_ok(hipStreamSynchronize(s.stream), "sync lm prefill")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "sync lm prefill failed");
                }
            }
        }
        if ((req.prompt_ids.size() - pf_pos) < 16u) break;
        }
        // Finish any <16-token tail for Inkling layer-major prefill, then checkpoint once.
        for (size_t i = pf_pos; i < req.prompt_ids.size(); ++i) {
            if (is_cancelled()) {
                s.clear_prefix_cache_unlocked();
                out.finish_reason = FinishReason::Cancelled;
                return Status::ok();
            }
            const bool last = (i + 1 == req.prompt_ids.size());
            if (!s.step_token(req.prompt_ids[i], static_cast<int32_t>(i), last, err)) {
                s.clear_prefix_cache_unlocked();
                return Status::error(StatusCode::BackendError, err);
            }
            if (!run_companion) continue;
            if (!draft_prefix_hit) {
                if (ctx_prompt_slot[i] >= 0) {
                    if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_1, &ctx_prompt_pos[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 pos") ||
                        !hip_ok(hipMemcpyAsync(s.d_ctx_append_1, &ctx_prompt_slot[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 append")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D ctx1 failed");
                    }
                    if (Status st = s.ctx1_exec.run(*s.ctx1_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (s.dcfg.dflare) {
                        const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                        if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, s.d_ctx_out_1, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx1")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "D2D dflare ctx1 failed");
                        }
                    }
                }
            } else {
                const int64_t old_cur = s.draft_ctx_len;
                int64_t drop = 0, new_len = 0;
                s.compute_ctx_update(static_cast<int64_t>(i), 1, drop, new_len, planned_pos, planned_slots);
                if (drop > 0 && !s.shift_draft_cache(drop, err)) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, err);
                }
                ctx_prompt_pos[i] = planned_pos[0];
                ctx_prompt_slot[i] = planned_slots[0];
                if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_1, &ctx_prompt_pos[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 pos") ||
                    !hip_ok(hipMemcpyAsync(s.d_ctx_append_1, &ctx_prompt_slot[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 append")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "H2D ctx1 failed");
                }
                if (Status st = s.ctx1_exec.run(*s.ctx1_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (s.dcfg.dflare) {
                    const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, s.d_ctx_out_1, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx1")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2D dflare ctx1 failed");
                    }
                }
                s.advance_draft_start(static_cast<int64_t>(i), 1, old_cur, drop);
                s.draft_ctx_len = new_len;
            }
        }
        pf_pos = req.prompt_ids.size();
        if (s.is_hybrid_model()) {
            const bool have_df = run_companion && s.dcfg.dflare && (s.d_dflare_ctx_row != nullptr);
            (void)s.save_hybrid_checkpoint_at(req.prompt_ids.size(), false, false, have_df);
        }
    } else {
        // Build sorted unique segment boundaries from optional caller hints (e.g. system/history)
        // plus the full prompt end so hybrid models can reuse exact intermediate checkpoints.
        const bool want_ckpt_hints = s.is_hybrid_model() || s.muse_cache_enabled();
        std::vector<size_t> seg_ends;
        if (want_ckpt_hints && !req.prefix_checkpoints.empty() && pf_pos < req.prompt_ids.size()) {
            for (size_t cp : req.prefix_checkpoints) {
                if (cp > pf_pos && cp < req.prompt_ids.size()) seg_ends.push_back(cp);
            }
            std::sort(seg_ends.begin(), seg_ends.end());
            seg_ends.erase(std::unique(seg_ends.begin(), seg_ends.end()), seg_ends.end());
        }
        if (pf_pos < req.prompt_ids.size()) {
            seg_ends.push_back(req.prompt_ids.size());
        }
        size_t dft_pf_pos = (run_dory2_loop_draft && d2_draft_prefix_hit)
                                ? static_cast<size_t>(prefix_hit_len) : 0u;
        for (size_t si = 0; si < seg_ends.size(); ++si) {
            const size_t seg_end = seg_ends[si];
            const bool is_final_seg = (seg_end == req.prompt_ids.size());
            const bool is_first_hint = want_ckpt_hints && !is_final_seg && si == 0u;
            if (s.use_chunked) {
                size_t last_chunk_row = static_cast<size_t>(s.chunk_size - 1u);
                while (pf_pos + static_cast<size_t>(s.chunk_size) <= seg_end) {
                    if (is_cancelled()) {
                        s.clear_prefix_cache_unlocked();
                        out.finish_reason = FinishReason::Cancelled;
                        return Status::ok();
                    }
                    const size_t cbytes = static_cast<size_t>(s.chunk_size) * sizeof(int32_t);
                    if (s.h_embed_pin) {
                        if (!hip_ok(hipStreamSynchronize(s.stream), "sync before emb gather") ||
                            !s.gather_embed_rows(req.prompt_ids.data() + pf_pos, s.chunk_size, s.h_emb_chunk_pin, err) ||
                            !hip_ok(hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin,
                                                   static_cast<size_t>(s.chunk_size) * s.h_row_bytes,
                                                   hipMemcpyHostToDevice, s.stream), "H2D chunk emb")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, err.empty() ? "H2D chunk emb failed" : err);
                        }
                    } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, req.prompt_ids.data() + pf_pos, cbytes, hipMemcpyHostToDevice, s.stream), "H2D chunk_tok")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D chunk_tok failed");
                    }
                    if (Status st = s.kv.prepare_step(static_cast<int32_t>(pf_pos), static_cast<int32_t>(s.chunk_size),
                                                      static_cast<int32_t>(s.chunk_size), s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (Status st = s.pf_exec.run(*s.pf_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (run_dflash2) {
                        if (Status st = run_dflash2_prefill_ctx(s.chunk_size); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                    }
                    if (run_companion) {
                        if (!draft_prefix_hit) {
                            if (static_cast<int64_t>(pf_pos + s.chunk_size) > prompt_tail_start) {
                                if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_chunk, ctx_prompt_pos.data() + pf_pos, cbytes, hipMemcpyHostToDevice, s.stream), "H2D ctx_chunk pos") ||
                                    !hip_ok(hipMemcpyAsync(s.d_ctx_append_chunk, ctx_prompt_slot.data() + pf_pos, cbytes, hipMemcpyHostToDevice, s.stream), "H2D ctx_chunk append")) {
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "H2D ctx_chunk failed");
                                }
                                if (Status st = s.ctx_chunk_exec.run(*s.ctx_chunk_b, s.stream); !st) {
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                                if (s.dcfg.dflare) {
                                    const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                                    const uint8_t* src = static_cast<const uint8_t*>(s.d_ctx_out_chunk) +
                                                         static_cast<size_t>(s.chunk_size - 1) * hb;
                                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, src, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx chunk")) {
                                        s.clear_prefix_cache_unlocked();
                                        return Status::error(StatusCode::BackendError, "D2D dflare ctx chunk failed");
                                    }
                                }
                            }
                        } else {
                            const int64_t old_cur = s.draft_ctx_len;
                            int64_t drop = 0, new_len = 0;
                            s.compute_ctx_update(static_cast<int64_t>(pf_pos), static_cast<int64_t>(s.chunk_size),
                                                 drop, new_len, planned_pos, planned_slots);
                            if (drop > 0 && !s.shift_draft_cache(drop, err)) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, err);
                            }
                            for (uint32_t ci = 0; ci < s.chunk_size; ++ci) {
                                ctx_prompt_pos[pf_pos + ci] = planned_pos[ci];
                                ctx_prompt_slot[pf_pos + ci] = planned_slots[ci];
                            }
                            if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_chunk, ctx_prompt_pos.data() + pf_pos, cbytes, hipMemcpyHostToDevice, s.stream), "H2D ctx_chunk pos") ||
                                !hip_ok(hipMemcpyAsync(s.d_ctx_append_chunk, ctx_prompt_slot.data() + pf_pos, cbytes, hipMemcpyHostToDevice, s.stream), "H2D ctx_chunk append")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D ctx_chunk failed");
                            }
                            if (Status st = s.ctx_chunk_exec.run(*s.ctx_chunk_b, s.stream); !st) {
                                s.clear_prefix_cache_unlocked();
                                return st;
                            }
                            if (s.dcfg.dflare) {
                                const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                                const uint8_t* src = static_cast<const uint8_t*>(s.d_ctx_out_chunk) +
                                                     static_cast<size_t>(s.chunk_size - 1) * hb;
                                if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, src, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx chunk")) {
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "D2D dflare ctx chunk failed");
                                }
                            }
                            s.advance_draft_start(static_cast<int64_t>(pf_pos), static_cast<int64_t>(s.chunk_size), old_cur, drop);
                            s.draft_ctx_len = new_len;
                        }
                    }
                    pf_pos += static_cast<size_t>(s.chunk_size);
                }
                const size_t kPaddedTailMinTokens = (s.expert_tier && s.expert_tier->active()) ? 16u : 32u;
                const size_t tail_tokens = seg_end - pf_pos;
                size_t tail_tier = s.pf_tails.size();
                if ((s.use_zaya || (s.use_inkling && tail_tokens >= 16u) ||
                     ((s.use_lfm3 || s.use_lfm2_moe || s.use_muse) && tail_tokens > 0u)) && (!s.use_draft || s.use_dflash2) && tail_tokens > 0) {
                    for (size_t ti = 0; ti < s.pf_tails.size(); ++ti) {
                        if (static_cast<size_t>(s.pf_tails[ti].m) >= tail_tokens) {
                            tail_tier = ti;
                            break;
                        }
                    }
                }
                const bool use_tail_tier = tail_tier < s.pf_tails.size();
                if (s.use_dory2) {
                    // Exact unpadded tier peeling (GDP has no pos mask, so never feed pad rows into state).
                    while (seg_end - pf_pos >= 2u) {
                        if (is_cancelled()) {
                            s.clear_prefix_cache_unlocked();
                            out.finish_reason = FinishReason::Cancelled;
                            return Status::ok();
                        }
                        const size_t rem = seg_end - pf_pos;
                        size_t best_idx = s.pf_tails.size();
                        uint32_t best_m = 0u;
                        for (size_t ti = 0; ti < s.pf_tails.size(); ++ti) {
                            if (s.pf_tails[ti].m <= rem && s.pf_tails[ti].m > best_m) {
                                best_m = s.pf_tails[ti].m;
                                best_idx = ti;
                            }
                        }
                        if (best_idx >= s.pf_tails.size()) break;
                        const size_t cs = static_cast<size_t>(best_m);
                        if (s.h_embed_pin) {
                            if (!hip_ok(hipStreamSynchronize(s.stream), "sync before dory2 emb") ||
                                !s.gather_embed_rows(req.prompt_ids.data() + pf_pos, cs, s.h_emb_chunk_pin, err) ||
                                !hip_ok(hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin, cs * s.h_row_bytes,
                                                       hipMemcpyHostToDevice, s.stream), "H2D dory2 emb")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, err.empty() ? "H2D dory2 emb failed" : err);
                            }
                        } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, req.prompt_ids.data() + pf_pos,
                                                          cs * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D dory2 tok")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D dory2 tok failed");
                        }
                        if (Status st = s.kv.prepare_step(static_cast<int32_t>(pf_pos), static_cast<int32_t>(cs),
                                                          static_cast<int32_t>(cs), s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (Status st = s.pf_tails[best_idx].exec.run(*s.pf_tails[best_idx].bind, s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        last_chunk_row = cs - 1u;
                        pf_pos += cs;
                    }
                }
                if (tail_tokens > 0 && tail_tokens < s.chunk_size && !s.use_dory2 &&
                    (use_tail_tier || tail_tokens >= kPaddedTailMinTokens)) {
                    if (is_cancelled()) {
                        s.clear_prefix_cache_unlocked();
                        out.finish_reason = FinishReason::Cancelled;
                        return Status::ok();
                    }
                    const size_t cs = use_tail_tier ? static_cast<size_t>(s.pf_tails[tail_tier].m)
                                                    : static_cast<size_t>(s.chunk_size);
                    Executable& tail_exec = use_tail_tier ? s.pf_tails[tail_tier].exec : s.pf_exec;
                    Bindings& tail_bind = use_tail_tier ? *s.pf_tails[tail_tier].bind : *s.pf_b;
                    const size_t cbytes = cs * sizeof(int32_t);
                    const size_t kv_start = s.use_inkling ? pf_pos
                                            : (seg_end > cs ? (seg_end - cs) : 0u);
                    const size_t row_off = pf_pos - kv_start;
                    std::vector<int32_t> host_tok(cs, req.prompt_ids[pf_pos]);
                    std::memcpy(host_tok.data() + row_off, req.prompt_ids.data() + pf_pos,
                                tail_tokens * sizeof(int32_t));
                    if (s.h_embed_pin) {
                        if (!hip_ok(hipStreamSynchronize(s.stream), "sync before padded emb gather") ||
                            !s.gather_embed_rows(host_tok.data(), cs, s.h_emb_chunk_pin, err) ||
                            !hip_ok(hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin,
                                                   cs * s.h_row_bytes, hipMemcpyHostToDevice, s.stream), "H2D padded chunk emb")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, err.empty() ? "H2D padded chunk emb failed" : err);
                        }
                    } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, host_tok.data(), cbytes, hipMemcpyHostToDevice, s.stream), "H2D padded chunk_tok")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D padded chunk_tok failed");
                    }
                    std::vector<int32_t> host_pos(cs, -1);
                    for (size_t j = 0; j < tail_tokens; ++j) {
                        host_pos[row_off + j] = static_cast<int32_t>(pf_pos + j);
                    }
                    if (Status st = s.kv.prepare_explicit(host_pos.data(), static_cast<int32_t>(cs),
                                                          static_cast<int32_t>(seg_end), s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (Status st = tail_exec.run(tail_bind, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (run_dflash2) {
                        if (Status st = run_dflash2_prefill_ctx(static_cast<uint32_t>(cs)); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                    }
                    last_chunk_row = row_off + tail_tokens - 1u;
                    if (run_companion) {
                        if (!draft_prefix_hit) {
                            if (static_cast<int64_t>(pf_pos + tail_tokens) > prompt_tail_start) {
                                std::vector<int32_t> ctx_pos_h(cs, 0), ctx_app_h(cs, -1);
                                for (size_t j = 0; j < tail_tokens; ++j) {
                                    ctx_pos_h[row_off + j] = ctx_prompt_pos[pf_pos + j];
                                    ctx_app_h[row_off + j] = ctx_prompt_slot[pf_pos + j];
                                }
                                if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_chunk, ctx_pos_h.data(), cbytes, hipMemcpyHostToDevice, s.stream), "H2D padded ctx_chunk pos") ||
                                    !hip_ok(hipMemcpyAsync(s.d_ctx_append_chunk, ctx_app_h.data(), cbytes, hipMemcpyHostToDevice, s.stream), "H2D padded ctx_chunk append")) {
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "H2D padded ctx_chunk failed");
                                }
                                if (Status st = s.ctx_chunk_exec.run(*s.ctx_chunk_b, s.stream); !st) {
                                    s.clear_prefix_cache_unlocked();
                                    return st;
                                }
                                if (s.dcfg.dflare) {
                                    const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                                    const uint8_t* src = static_cast<const uint8_t*>(s.d_ctx_out_chunk) +
                                                         last_chunk_row * hb;
                                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, src, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx tail")) {
                                        s.clear_prefix_cache_unlocked();
                                        return Status::error(StatusCode::BackendError, "D2D dflare ctx tail failed");
                                    }
                                }
                            }
                        } else {
                            const int64_t old_cur = s.draft_ctx_len;
                            int64_t drop = 0, new_len = 0;
                            s.compute_ctx_update(static_cast<int64_t>(pf_pos), static_cast<int64_t>(tail_tokens),
                                                 drop, new_len, planned_pos, planned_slots);
                            if (drop > 0 && !s.shift_draft_cache(drop, err)) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, err);
                            }
                            std::vector<int32_t> ctx_pos_h(cs, 0), ctx_app_h(cs, -1);
                            for (size_t j = 0; j < tail_tokens; ++j) {
                                ctx_prompt_pos[pf_pos + j] = planned_pos[j];
                                ctx_prompt_slot[pf_pos + j] = planned_slots[j];
                                ctx_pos_h[row_off + j] = planned_pos[j];
                                ctx_app_h[row_off + j] = planned_slots[j];
                            }
                            if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_chunk, ctx_pos_h.data(), cbytes, hipMemcpyHostToDevice, s.stream), "H2D padded ctx_chunk pos") ||
                                !hip_ok(hipMemcpyAsync(s.d_ctx_append_chunk, ctx_app_h.data(), cbytes, hipMemcpyHostToDevice, s.stream), "H2D padded ctx_chunk append")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D padded ctx_chunk failed");
                            }
                            if (Status st = s.ctx_chunk_exec.run(*s.ctx_chunk_b, s.stream); !st) {
                                s.clear_prefix_cache_unlocked();
                                return st;
                            }
                            if (s.dcfg.dflare) {
                                const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                                const uint8_t* src = static_cast<const uint8_t*>(s.d_ctx_out_chunk) +
                                                     last_chunk_row * hb;
                                if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, src, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx tail")) {
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "D2D dflare ctx tail failed");
                                }
                            }
                            s.advance_draft_start(static_cast<int64_t>(pf_pos), static_cast<int64_t>(tail_tokens), old_cur, drop);
                            s.draft_ctx_len = new_len;
                        }
                    }
                    pf_pos = seg_end;
                }
                if (is_final_seg && pf_pos == seg_end &&
                    !(prefix_hit && prefix_hit_len == static_cast<int64_t>(req.prompt_ids.size()))) {
                    uint8_t* last_row = static_cast<uint8_t*>(s.d_h_chunk) + last_chunk_row * s.h_row_bytes;
                    if (!hip_ok(hipMemcpyAsync(s.d_h_last, last_row, s.h_row_bytes, hipMemcpyDeviceToDevice, s.stream), "D2D h_last")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2D h_last failed");
                    }
                    if (Status st = s.lm_exec.run(*s.lm_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (!hip_ok(hipMemcpyAsync(s.h_logits_pinned ? static_cast<void*>(s.h_logits_pinned)
                                                                 : static_cast<void*>(s.h_logits.data()),
                                               s.d_logits, s.logits_bytes, hipMemcpyDeviceToHost, s.stream), "D2H logits") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync logits")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H/sync logits failed");
                    }
                    if (s.h_logits_pinned) std::memcpy(s.h_logits.data(), s.h_logits_pinned, s.logits_bytes);
                }
            }

            // 4. Tail prefill tokens (M=1) up to seg_end.
            for (size_t i = pf_pos; i < seg_end; ++i) {
                if (is_cancelled()) {
                    s.clear_prefix_cache_unlocked();
                    out.finish_reason = FinishReason::Cancelled;
                    return Status::ok();
                }
                const bool last = is_final_seg && (i + 1 == seg_end);
                if (!s.step_token(req.prompt_ids[i], static_cast<int32_t>(i), last, err)) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, err);
                }
                if (!run_companion) continue;
                if (!draft_prefix_hit) {
                    if (ctx_prompt_slot[i] >= 0) {
                        if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_1, &ctx_prompt_pos[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 pos") ||
                            !hip_ok(hipMemcpyAsync(s.d_ctx_append_1, &ctx_prompt_slot[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 append")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D ctx1 failed");
                        }
                        if (Status st = s.ctx1_exec.run(*s.ctx1_b, s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (s.dcfg.dflare) {
                            const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                            if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, s.d_ctx_out_1, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx1")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2D dflare ctx1 failed");
                            }
                        }
                    }
                } else {
                    const int64_t old_cur = s.draft_ctx_len;
                    int64_t drop = 0, new_len = 0;
                    s.compute_ctx_update(static_cast<int64_t>(i), 1, drop, new_len, planned_pos, planned_slots);
                    if (drop > 0 && !s.shift_draft_cache(drop, err)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, err);
                    }
                    ctx_prompt_pos[i] = planned_pos[0];
                    ctx_prompt_slot[i] = planned_slots[0];
                    if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_1, &ctx_prompt_pos[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 pos") ||
                        !hip_ok(hipMemcpyAsync(s.d_ctx_append_1, &ctx_prompt_slot[i], sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx1 append")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D ctx1 failed");
                    }
                    if (Status st = s.ctx1_exec.run(*s.ctx1_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (s.dcfg.dflare) {
                        const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                        if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, s.d_ctx_out_1, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx1")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "D2D dflare ctx1 failed");
                        }
                    }
                    s.advance_draft_start(static_cast<int64_t>(i), 1, old_cur, drop);
                    s.draft_ctx_len = new_len;
                }
            }
            pf_pos = seg_end;

            if (run_dory2_loop_draft) {
                // Populate draft KV + GDP + conv state up to seg_end.
                while (seg_end - dft_pf_pos >= 2u && !s.d2_dft_pf_tiers.empty()) {
                    if (is_cancelled()) {
                        s.clear_prefix_cache_unlocked();
                        out.finish_reason = FinishReason::Cancelled;
                        return Status::ok();
                    }
                    const size_t rem = seg_end - dft_pf_pos;
                    size_t best_idx = s.d2_dft_pf_tiers.size();
                    uint32_t best_m = 0u;
                    for (size_t ti = 0; ti < s.d2_dft_pf_tiers.size(); ++ti) {
                        if (s.d2_dft_pf_tiers[ti].m <= rem && s.d2_dft_pf_tiers[ti].m > best_m) {
                            best_m = s.d2_dft_pf_tiers[ti].m;
                            best_idx = ti;
                        }
                    }
                    if (best_idx >= s.d2_dft_pf_tiers.size()) break;
                    const size_t cs = static_cast<size_t>(best_m);
                    if (s.h_embed_pin) {
                        if (!hip_ok(hipStreamSynchronize(s.stream), "sync before d2 dft pf emb") ||
                            !s.gather_embed_rows(req.prompt_ids.data() + dft_pf_pos, cs, s.h_emb_chunk_pin, err) ||
                            !hip_ok(hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin, cs * s.h_row_bytes,
                                                   hipMemcpyHostToDevice, s.stream), "H2D d2 dft pf emb")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, err.empty() ? "H2D d2 dft pf emb failed" : err);
                        }
                    } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, req.prompt_ids.data() + dft_pf_pos,
                                                      cs * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D d2 dft pf tok")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D d2 dft pf tok failed");
                    }
                    if (Status st = s.dory2_draft_kv.prepare_step(static_cast<int32_t>(dft_pf_pos),
                                                                  static_cast<int32_t>(cs),
                                                                  static_cast<int32_t>(cs), s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (Status st = s.d2_dft_pf_tiers[best_idx].exec.run(*s.d2_dft_pf_tiers[best_idx].bind, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    dft_pf_pos += cs;
                }
                for (size_t i = dft_pf_pos; i < seg_end; ++i) {
                    if (is_cancelled()) {
                        s.clear_prefix_cache_unlocked();
                        out.finish_reason = FinishReason::Cancelled;
                        return Status::ok();
                    }
                    const int32_t tid = req.prompt_ids[i];
                    if (s.h_embed_pin) {
                        if (tid < 0 || static_cast<uint64_t>(tid) >= s.embed_vocab ||
                            !hip_ok(hipMemcpyAsync(s.d2_dft_emb_1,
                                                   static_cast<const uint8_t*>(s.h_embed_pin) + static_cast<size_t>(tid) * s.h_row_bytes,
                                                   s.h_row_bytes, hipMemcpyHostToDevice, s.stream), "H2D d2 dft pf emb1")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D d2 dft pf emb1 failed");
                        }
                    } else {
                        *s.h_d2_dft_tok = tid;
                        if (!hip_ok(hipMemcpyAsync(s.d2_dft_tok, s.h_d2_dft_tok, sizeof(int32_t),
                                                   hipMemcpyHostToDevice, s.stream), "H2D d2 dft pf tok1") ||
                            !hip_ok(hipStreamSynchronize(s.stream), "sync d2 dft pf tok1")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D d2 dft pf tok1 failed");
                        }
                    }
                    if (Status st = s.dory2_draft_kv.prepare_step(static_cast<int32_t>(i), 1, 1, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (Status st = s.d2_dft_dec_exec.run(*s.d2_dft_dec_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                }
                dft_pf_pos = seg_end;
            }
            if (s.is_hybrid_model()) {
                const bool have_df = run_companion && s.dcfg.dflare && (s.d_dflare_ctx_row != nullptr);
                (void)s.save_hybrid_checkpoint_at(seg_end, is_first_hint, run_dory2_loop_draft, have_df);
            } else if (s.muse_cache_enabled()) {
                (void)s.save_muse_checkpoint_at(seg_end, is_first_hint);
            }
        }
    }
    if (run_companion && !draft_prefix_hit) {
        s.draft_ctx_len = std::min<int64_t>(static_cast<int64_t>(req.prompt_ids.size()), s.draft_window_eff);
        s.draft_kv_start_pos = prompt_tail_start;
    }
    s.draft_kv_valid = run_companion;
    // Target KV now contains exactly req.prompt_ids[0..size()-1].
    s.cached_kv_tokens = req.prompt_ids;

    const auto t_pf1 = std::chrono::steady_clock::now();
    out.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    if (!req.prefix_cache_path.empty() && !s.use_muse &&
        !(out.prefix_cache_disk_hit && prefix_hit_len == static_cast<int64_t>(req.prompt_ids.size()))) {
        out.prefix_cache_disk_saved = prefix_cache_save(
            req.prefix_cache_path, s.kv, s.cfg,
            (run_companion || run_dflash2) ? &s.draft_kv : nullptr,
            (run_companion || run_dflash2) ? &s.dcfg : nullptr,
            static_cast<uint32_t>(s.draft_ctx_len),
            req.prompt_ids, s.h_logits, disk_meta);
    }
    if (req.capture_prefill_logits) {
        out.prefill_logits_bf16 = s.h_logits;
    }

    // 5. Decode loop.
    std::vector<int32_t> penalty_history = req.prompt_ids;
    auto emit_tok = [&](int32_t tok, double logprob, bool& stop_out, bool& cancel_out) {
        const bool tok_eos = is_eos(tok, s.cfg.eos_token_ids);
        const size_t step_idx = out.generated_ids.size();
        out.generated_ids.push_back(tok);
        if (req.on_token) {
            TokenEvent ev{tok, logprob, tok_eos, step_idx};
            if (!req.on_token(ev)) {
                cancel_out = true;
                return;
            }
        }
        if (!req.ignore_eos && tok_eos) {
            stop_out = true;
        }
    };

    bool stop_hit = false;
    bool cancelled = is_cancelled();
    int32_t next_tok = 0;
    double first_lp = 0.0;
    if (!cancelled) {
        if (!run_draft || sampling_req) {
            SampleResult sr;
            if (Status st = sampler.sample_bf16(s.h_logits.data(), s.cfg.effective_vocab_size(),
                                                penalty_history.data(), penalty_history.size(), sr); !st) return st;
            next_tok = sr.token;
            first_lp = sr.logprob;
        } else {
            next_tok = argmax_bf16_row(s.h_logits.data(), s.cfg.effective_vocab_size());
        }
        penalty_history.push_back(next_tok);
        emit_tok(next_tok, first_lp, stop_hit, cancelled);
    }

    int32_t pos = static_cast<int32_t>(req.prompt_ids.size());
    const auto t_dc0 = std::chrono::steady_clock::now();

    if (!stop_hit && !cancelled) {
        if (!run_draft) {
            const bool gpu_greedy = !sampling_req && s.greedy_graph_ok;
            for (int32_t step = 1; step < req.max_new_tokens; ++step) {
                if (is_cancelled()) { cancelled = true; break; }
                if (gpu_greedy) {
                    int32_t tok_next = 0;
                    if (!s.step_token_greedy(next_tok, pos++, tok_next, err)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, err);
                    }
                    // Record committed KV row right after the step.
                    s.cached_kv_tokens.push_back(next_tok);
                    s.draft_kv_valid = false;
                    next_tok = tok_next;
                    penalty_history.push_back(next_tok);
                    emit_tok(next_tok, 0.0, stop_hit, cancelled);
                } else {
                    if (!s.step_token(next_tok, pos++, true, err)) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, err);
                    }
                    // Record committed KV row right after step_token succeeds.
                    s.cached_kv_tokens.push_back(next_tok);
                    s.draft_kv_valid = false;
                    SampleResult sr;
                    if (Status st = sampler.sample_bf16(s.h_logits.data(), s.cfg.effective_vocab_size(),
                                                        penalty_history.data(), penalty_history.size(), sr); !st) return st;
                    next_tok = sr.token;
                    penalty_history.push_back(next_tok);
                    emit_tok(next_tok, sr.logprob, stop_hit, cancelled);
                }
                if (stop_hit || cancelled) break;
            }
            if (s.is_hybrid_model() && s.cached_kv_tokens.size() > req.prompt_ids.size()) {
                (void)s.save_hybrid_checkpoint_at(s.cached_kv_tokens.size(), false, false, false);
            }
        } else if (run_dory2_loop_draft) {
            const int64_t d = static_cast<int64_t>(s.d2_spec_d);
            const int64_t vn = static_cast<int64_t>(s.d2_verify_n);
            const size_t Veff = static_cast<size_t>(s.cfg.effective_vocab_size());
            std::vector<int32_t> draft_toks(static_cast<size_t>(d), 0);
            std::vector<double> accepted_lps(static_cast<size_t>(d), 0.0);
            std::vector<float> draft_margins(static_cast<size_t>(d), 0.0f);
            int32_t p = pos;
            int32_t anchor_tok = next_tok;
            bool pending_dft_catchup = false;
            uint32_t pending_dft_ih_idx = 0u;

            // Adaptive loop_draft policy (env-tunable; defaults avoid net-negative rounds).
            //   LOOM_DORY2_SPEC_ADAPT=0       disable confidence early-stop + AR fallback
            //   LOOM_DORY2_SPEC_MARGIN=<f>    early-stop next draft token below top1-top2 logit margin
            //   LOOM_DORY2_SPEC_MIN_ACCEPT=<f> rolling acceptance floor before AR fallback
            //   LOOM_DORY2_SPEC_WINDOW=<n>    trailing round window (default 3)
            //   LOOM_DORY2_SPEC_FALLBACK_WINDOW=<n> AR fallback tokens before a spec probe (default 32)
            //   LOOM_DORY2_SPEC_TRACE=1       per-round margin/acceptance diagnostics on stderr
            bool spec_adaptive = true;
            if (const char* e = std::getenv("LOOM_DORY2_SPEC_ADAPT"); e && e[0]) {
                spec_adaptive = !(e[0] == '0' || e[0] == 'n' || e[0] == 'N' ||
                                  e[0] == 'f' || e[0] == 'F');
            }
            double spec_margin = 0.0;
            if (const char* e = std::getenv("LOOM_DORY2_SPEC_MARGIN"); e && e[0]) {
                spec_margin = std::strtod(e, nullptr);
                if (!(spec_margin > 0.0)) spec_margin = 0.0;
            }
            double spec_min_accept = 0.55;
            if (const char* e = std::getenv("LOOM_DORY2_SPEC_MIN_ACCEPT"); e && e[0]) {
                spec_min_accept = std::strtod(e, nullptr);
                if (!(spec_min_accept > 0.0)) spec_min_accept = 0.0;
                if (spec_min_accept > 1.0) spec_min_accept = 1.0;
            }
            int spec_window = 3;
            if (const char* e = std::getenv("LOOM_DORY2_SPEC_WINDOW"); e && e[0]) {
                const int w = std::atoi(e);
                if (w >= 1 && w <= 16) spec_window = w;
            }
            int spec_fallback_window = 32;
            if (const char* e = std::getenv("LOOM_DORY2_SPEC_FALLBACK_WINDOW"); e && e[0]) {
                const int w = std::atoi(e);
                if (w >= 1 && w <= 1024) spec_fallback_window = w;
            }
            const bool spec_trace = std::getenv("LOOM_DORY2_SPEC_TRACE") != nullptr;
            bool in_ar_fallback = false;
            int32_t fallback_start_pos = 0;
            std::vector<int32_t> fallback_toks;
            fallback_toks.reserve(static_cast<size_t>(spec_fallback_window));
            int hist_prop[16] = {};
            int hist_acc[16] = {};
            int hist_n = 0, hist_pos = 0;

            auto launch_d2_draft_step = [&](int32_t tok, int32_t tok_pos, int pin_slot = 0) -> Status {
                if (s.h_embed_pin) {
                    if (tok < 0 || static_cast<uint64_t>(tok) >= s.embed_vocab) {
                        return Status::error(StatusCode::InvalidArg, "Dory2 draft token out of bounds");
                    }
                    if (!hip_ok(hipMemcpyAsync(s.d2_dft_emb_1,
                                               static_cast<const uint8_t*>(s.h_embed_pin) + static_cast<size_t>(tok) * s.h_row_bytes,
                                               s.h_row_bytes, hipMemcpyHostToDevice, s.stream), "H2D d2 dft emb1")) {
                        return Status::error(StatusCode::BackendError, "H2D d2 dft emb1 failed");
                    }
                } else {
                    s.h_d2_dft_tok[pin_slot] = tok;
                    if (!hip_ok(hipMemcpyAsync(s.d2_dft_tok, &s.h_d2_dft_tok[pin_slot], sizeof(int32_t),
                                               hipMemcpyHostToDevice, s.stream), "H2D d2 dft tok")) {
                        return Status::error(StatusCode::BackendError, "H2D d2 dft tok failed");
                    }
                }
                if (Status st = s.dory2_draft_kv.prepare_step(tok_pos, 1, 1, s.stream); !st) return st;
                return s.d2_dft_dec_exec.run(*s.d2_dft_dec_b, s.stream);
            };

            auto launch_d2_in_step = [&](int32_t tok, int32_t tok_pos, int pin_slot = 0) -> Status {
                if (s.h_embed_pin) {
                    if (tok < 0 || static_cast<uint64_t>(tok) >= s.embed_vocab) {
                        return Status::error(StatusCode::InvalidArg, "Dory2 input token out of bounds");
                    }
                    if (!hip_ok(hipMemcpyAsync(s.d2_dft_emb_1,
                                               static_cast<const uint8_t*>(s.h_embed_pin) + static_cast<size_t>(tok) * s.h_row_bytes,
                                               s.h_row_bytes, hipMemcpyHostToDevice, s.stream), "H2D d2 in emb1")) {
                        return Status::error(StatusCode::BackendError, "H2D d2 in emb1 failed");
                    }
                } else {
                    s.h_d2_dft_tok[pin_slot] = tok;
                    if (!hip_ok(hipMemcpyAsync(s.d2_dft_tok, &s.h_d2_dft_tok[pin_slot], sizeof(int32_t),
                                               hipMemcpyHostToDevice, s.stream), "H2D d2 in tok")) {
                        return Status::error(StatusCode::BackendError, "H2D d2 in tok failed");
                    }
                }
                if (Status st = s.dory2_draft_kv.prepare_step(tok_pos, 1, 1, s.stream); !st) return st;
                return s.d2_in_m1_exec.run(*s.d2_in_m1_b, s.stream);
            };
            const size_t tgt_ro_gdp_bytes = s.dory2_rt.gdp_bytes - s.d2_tgt_in_gdp_bytes;
            const size_t tgt_ro_conv_bytes = s.dory2_rt.conv_bytes - s.d2_tgt_in_conv_bytes;

            // Replay tokens processed during AR fallback through the draft model in
            // batched prefill tiers so its recurrent/conv state and KV catch up to p.
            auto replay_d2_draft_tokens = [&](const std::vector<int32_t>& toks, int32_t start_pos) -> Status {
                size_t done = 0u;
                while (done < toks.size()) {
                    const size_t rem = toks.size() - done;
                    size_t best_idx = s.d2_dft_pf_tiers.size();
                    uint32_t best_m = 0u;
                    for (size_t ti = 0u; ti < s.d2_dft_pf_tiers.size(); ++ti) {
                        const uint32_t m = s.d2_dft_pf_tiers[ti].m;
                        if (m >= 2u && m <= rem && m > best_m) {
                            best_m = m;
                            best_idx = ti;
                        }
                    }
                    if (best_idx >= s.d2_dft_pf_tiers.size()) {
                        if (Status st = launch_d2_draft_step(toks[done],
                                                              start_pos + static_cast<int32_t>(done)); !st) {
                            return st;
                        }
                        ++done;
                        continue;
                    }
                    const size_t cs = static_cast<size_t>(best_m);
                    if (s.h_embed_pin) {
                        std::string gerr;
                        if (!hip_ok(hipStreamSynchronize(s.stream), "sync before d2 fallback replay emb") ||
                            !s.gather_embed_rows(toks.data() + done, cs, s.h_emb_chunk_pin, gerr) ||
                            !hip_ok(hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin, cs * s.h_row_bytes,
                                                   hipMemcpyHostToDevice, s.stream), "H2D d2 fallback replay emb")) {
                            return Status::error(StatusCode::BackendError,
                                                 gerr.empty() ? "H2D d2 fallback replay emb failed" : gerr);
                        }
                    } else if (!hip_ok(hipMemcpyAsync(s.d_chunk_tok, toks.data() + done, cs * sizeof(int32_t),
                                                      hipMemcpyHostToDevice, s.stream), "H2D d2 fallback replay tok")) {
                        return Status::error(StatusCode::BackendError, "H2D d2 fallback replay tok failed");
                    }
                    if (Status st = s.dory2_draft_kv.prepare_step(start_pos + static_cast<int32_t>(done),
                                                                  static_cast<int32_t>(cs),
                                                                  static_cast<int32_t>(cs), s.stream); !st) {
                        return st;
                    }
                    if (Status st = s.d2_dft_pf_tiers[best_idx].exec.run(
                            *s.d2_dft_pf_tiers[best_idx].bind, s.stream); !st) {
                        return st;
                    }
                    done += cs;
                }
                return Status::ok();
            };

            auto run_d2_ar_fallback_token = [&](bool record_fallback_tok) -> Status {
                if (record_fallback_tok) fallback_toks.push_back(anchor_tok);
                // Use shared input_layers (d2_in_m1_exec) + target RecAndOut (d2_tgt_ro_m1_exec)
                // so target stays exact even though target's in slots weren't updated during spec rounds.
                if (Status st = launch_d2_in_step(anchor_tok, p); !st) return st;
                if (Status st = s.kv.prepare_step(p, 1, 1, s.stream); !st) return st;
                if (Status st = s.d2_tgt_ro_m1_exec.run(*s.d2_tgt_ro_m1_b, s.stream); !st) return st;
                if (!sampling_req) {
                    if (!hip_ok(hipMemcpyAsync(s.h_d2_dft_greedy, s.d2_tgt_m1_greedy, sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H d2 tail greedy") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync d2 tail greedy")) {
                        return Status::error(StatusCode::BackendError, "D2H d2 tail greedy failed");
                    }
                    anchor_tok = *s.h_d2_dft_greedy;
                    penalty_history.push_back(anchor_tok);
                    emit_tok(anchor_tok, 0.0, stop_hit, cancelled);
                } else {
                    if (!hip_ok(hipMemcpyAsync(s.h_d2_vf_logits, s.d2_tgt_m1_logits, s.logits_bytes,
                                               hipMemcpyDeviceToHost, s.stream), "D2H d2 tail logits") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync d2 tail logits")) {
                        return Status::error(StatusCode::BackendError, "D2H d2 tail logits failed");
                    }
                    SampleResult sr;
                    if (Status st = sampler.sample_bf16(s.h_d2_vf_logits, Veff,
                                                        penalty_history.data(), penalty_history.size(), sr); !st) return st;
                    anchor_tok = sr.token;
                    penalty_history.push_back(anchor_tok);
                    emit_tok(anchor_tok, sr.logprob, stop_hit, cancelled);
                }
                ++p;
                pending_dft_catchup = false;
                return Status::ok();
            };

            while (static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens) {
                if (is_cancelled()) { cancelled = true; break; }
                if (in_ar_fallback) {
                    if (static_cast<int>(fallback_toks.size()) >= spec_fallback_window) {
                        // Probe: restore draft state to fallback start and replay the AR tokens in batch.
                        if (!hip_ok(hipMemcpyAsync(s.dory2_draft_rt.gdp_slab, s.d2_dft_gdp_snap,
                                                   s.dory2_draft_rt.gdp_bytes, hipMemcpyDeviceToDevice,
                                                   s.stream), "D2D d2 fallback draft gdp restore") ||
                            !hip_ok(hipMemcpyAsync(s.dory2_draft_rt.conv_slab, s.d2_dft_conv_snap,
                                                   s.dory2_draft_rt.conv_bytes, hipMemcpyDeviceToDevice,
                                                   s.stream), "D2D d2 fallback draft conv restore")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "Dory2 fallback draft state restore failed");
                        }
                        if (Status st = s.dory2_draft_kv.truncate(fallback_start_pos, s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (Status st = replay_d2_draft_tokens(fallback_toks, fallback_start_pos); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (spec_trace) {
                            std::fprintf(stderr, "[dory2 spec] resume at p=%d after %zu AR fallback tokens\n",
                                         p, fallback_toks.size());
                        }
                        fallback_toks.clear();
                        hist_n = 0;
                        hist_pos = 0;
                        pending_dft_catchup = false;
                        in_ar_fallback = false;
                        continue;
                    }
                    if (Status st = run_d2_ar_fallback_token(true); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (stop_hit || cancelled) break;
                    continue;
                }
                const int32_t rem_new = req.max_new_tokens - static_cast<int32_t>(out.generated_ids.size());
                if (rem_new <= 1 || static_cast<int64_t>(p) + vn > static_cast<int64_t>(s.kv_seq_cap)) {
                    if (Status st = run_d2_ar_fallback_token(false); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    if (stop_hit || cancelled) break;
                    continue;
                }

                // 1. Draft up to d tokens autoregressively at draft_loops, saving per-step
                //    snapshots and input_h for verify reuse. Low draft confidence stops early.
                const auto t_dr0 = std::chrono::steady_clock::now();
                int64_t k_prop = 0;
                for (int64_t j = 0; j < d; ++j) {
                    const int32_t cur_in = (j == 0) ? anchor_tok : draft_toks[static_cast<size_t>(j - 1)];
                    if (j == 0 && pending_dft_catchup) {
                        if (Status st = launch_d2_in_step(cur_in, p); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        uint8_t* ih_base = static_cast<uint8_t*>(s.d2_dft_ih_buf);
                        uint8_t* ih_m2 = static_cast<uint8_t*>(s.d2_dft_ih_m2);
                        if (!hip_ok(hipMemcpyAsync(ih_base, s.d2_dft_ih_1, s.h_row_bytes,
                                                   hipMemcpyDeviceToDevice, s.stream), "D2D d2 ih0") ||
                            !hip_ok(hipMemcpyAsync(ih_m2,
                                                   ih_base + static_cast<size_t>(pending_dft_ih_idx) * s.h_row_bytes,
                                                   s.h_row_bytes, hipMemcpyDeviceToDevice, s.stream), "D2D d2 ih_m2[0]") ||
                            !hip_ok(hipMemcpyAsync(ih_m2 + s.h_row_bytes, s.d2_dft_ih_1, s.h_row_bytes,
                                                   hipMemcpyDeviceToDevice, s.stream), "D2D d2 ih_m2[1]")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "Dory2 input_h M=2 staging failed");
                        }
                        if (Status st = s.dory2_draft_kv.prepare_step(p - 1, 2, 2, s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (Status st = s.d2_dft_ro_m2_exec.run(*s.d2_dft_ro_m2_b, s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (!hip_ok(hipMemcpyAsync(s.d2_dft_gdp_snap, s.dory2_draft_rt.gdp_slab, s.dory2_draft_rt.gdp_bytes,
                                                   hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft gdp snap0") ||
                            !hip_ok(hipMemcpyAsync(s.d2_dft_conv_snap, s.dory2_draft_rt.conv_slab, s.dory2_draft_rt.conv_bytes,
                                                   hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft conv snap0") ||
                            !hip_ok(hipMemcpyAsync(s.h_d2_dft_m2_greedy, s.d2_dft_m2_greedy, 2u * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, s.stream), "D2H d2 dft m2 greedy") ||
                            !hip_ok(hipMemcpyAsync(s.h_d2_dft_m2_margin, s.d2_dft_m2_margin, 2u * sizeof(float),
                                                   hipMemcpyDeviceToHost, s.stream), "D2H d2 dft m2 margin") ||
                            !hip_ok(hipStreamSynchronize(s.stream), "sync d2 dft m2")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "Dory2 loop_draft M=2 catch-up failed");
                        }
                        draft_toks[0] = s.h_d2_dft_m2_greedy[1];
                        draft_margins[0] = s.h_d2_dft_m2_margin[1];
                        k_prop = 1;
                        pending_dft_catchup = false;
                        if (spec_adaptive && spec_margin > 0.0 && draft_margins[0] < spec_margin) break;
                        continue;
                    }
                    if (Status st = launch_d2_draft_step(cur_in, p + static_cast<int32_t>(j)); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                    uint8_t* dst_gdp = static_cast<uint8_t*>(s.d2_dft_gdp_snap) + static_cast<size_t>(j) * s.dory2_draft_rt.gdp_bytes;
                    uint8_t* dst_conv = static_cast<uint8_t*>(s.d2_dft_conv_snap) + static_cast<size_t>(j) * s.dory2_draft_rt.conv_bytes;
                    uint8_t* dst_ih = static_cast<uint8_t*>(s.d2_dft_ih_buf) + static_cast<size_t>(j) * s.h_row_bytes;
                    if (!hip_ok(hipMemcpyAsync(dst_ih, s.d2_dft_ih_1, s.h_row_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft ih") ||
                        !hip_ok(hipMemcpyAsync(dst_gdp, s.dory2_draft_rt.gdp_slab, s.dory2_draft_rt.gdp_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft gdp snap") ||
                        !hip_ok(hipMemcpyAsync(dst_conv, s.dory2_draft_rt.conv_slab, s.dory2_draft_rt.conv_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft conv snap") ||
                        !hip_ok(hipMemcpyAsync(s.h_d2_dft_greedy, s.d2_dft_greedy, sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H d2 dft greedy") ||
                        !hip_ok(hipMemcpyAsync(s.h_d2_dft_margin, s.d2_dft_margin, sizeof(float),
                                               hipMemcpyDeviceToHost, s.stream), "D2H d2 dft margin") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync d2 dft step")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "Dory2 loop_draft step failed");
                    }
                    draft_toks[static_cast<size_t>(j)] = *s.h_d2_dft_greedy;
                    draft_margins[static_cast<size_t>(j)] = *s.h_d2_dft_margin;
                    k_prop = j + 1;
                    if (spec_adaptive && spec_margin > 0.0 && k_prop < d &&
                        draft_margins[static_cast<size_t>(j)] < spec_margin) {
                        break;
                    }
                }
                const auto t_dr1 = std::chrono::steady_clock::now();
                out.spec_draft_ms += std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
                out.spec_rounds += 1;
                out.spec_proposed += static_cast<int>(k_prop);

                // 2. Run input_layers (0..n_in-1) once for final draft token d_{k-1} at p+k,
                //    then verify [anchor, d_0..d_{k-1}] using RecAndOut only (skips 14 in_layers
                //    + rec/out snapshots). Leaves draft's in slots at p+k for M=2 catch-up.
                const int64_t M_vf = k_prop + 1;
                if (M_vf < 2 || M_vf > vn || static_cast<size_t>(M_vf) >= s.d2_vf_execs.size()) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::Internal, "Dory2 loop_draft invalid verify row count");
                }
                const auto t_vf0 = std::chrono::steady_clock::now();
                if (Status st = launch_d2_in_step(draft_toks[static_cast<size_t>(k_prop - 1)],
                                                  p + static_cast<int32_t>(k_prop)); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                uint8_t* dst_ih_last = static_cast<uint8_t*>(s.d2_dft_ih_buf) +
                                       static_cast<size_t>(k_prop) * s.h_row_bytes;
                if (!hip_ok(hipMemcpyAsync(dst_ih_last, s.d2_dft_ih_1, s.h_row_bytes,
                                           hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft ih last")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "D2D d2 dft ih last failed");
                }
                if (Status st = s.kv.prepare_step(p, static_cast<int32_t>(M_vf), static_cast<int32_t>(M_vf), s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (Status st = s.d2_vf_execs[static_cast<size_t>(M_vf)].run(
                        *s.d2_vf_bs[static_cast<size_t>(M_vf)], s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (!sampling_req) {
                    if (!hip_ok(hipMemcpyAsync(s.h_d2_vf_argmax, s.d2_vf_argmax,
                                               static_cast<size_t>(M_vf) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H d2 vf argmax") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync d2 vf argmax")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H d2 vf argmax failed");
                    }
                } else {
                    if (!hip_ok(hipMemcpyAsync(s.h_d2_vf_logits, s.d2_vf_logits,
                                               static_cast<size_t>(M_vf) * s.logits_bytes,
                                               hipMemcpyDeviceToHost, s.stream), "D2H d2 vf logits") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync d2 vf logits")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H d2 vf logits failed");
                    }
                }

                // 3. Exact lossless verification.
                int64_t m = 0;
                int32_t bonus = 0;
                double bonus_lp = 0.0;
                if (!sampling_req) {
                    for (int64_t i = 0; i < k_prop; ++i) {
                        if (s.h_d2_vf_argmax[i] == draft_toks[static_cast<size_t>(i)]) {
                            ++m;
                        } else {
                            bonus = s.h_d2_vf_argmax[i];
                            break;
                        }
                    }
                    if (m == k_prop) bonus = s.h_d2_vf_argmax[k_prop];
                } else {
                    const size_t base_hist_len = penalty_history.size();
                    for (int64_t i = 0; i < k_prop; ++i) {
                        const uint16_t* row = s.h_d2_vf_logits + static_cast<size_t>(i) * Veff;
                        bool acc = false;
                        SampleResult sr;
                        if (Status st = sampler.verify_draft_bf16(row, Veff,
                                                                  penalty_history.data(), penalty_history.size(),
                                                                  draft_toks[static_cast<size_t>(i)], acc, sr); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (!acc) {
                            bonus = sr.token;
                            bonus_lp = sr.logprob;
                            break;
                        }
                        accepted_lps[static_cast<size_t>(i)] = sr.logprob;
                        penalty_history.push_back(draft_toks[static_cast<size_t>(i)]);
                        ++m;
                    }
                    if (m == k_prop) {
                        const uint16_t* row = s.h_d2_vf_logits + static_cast<size_t>(k_prop) * Veff;
                        SampleResult sr;
                        if (Status st = sampler.sample_bf16(row, Veff,
                                                            penalty_history.data(), penalty_history.size(), sr); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        bonus = sr.token;
                        bonus_lp = sr.logprob;
                    }
                    penalty_history.resize(base_hist_len);
                }
                const auto t_vf1 = std::chrono::steady_clock::now();
                out.spec_verify_ms += std::chrono::duration<double, std::milli>(t_vf1 - t_vf0).count();
                out.spec_accepted += static_cast<int>(m);
                if (spec_trace) {
                    std::fprintf(stderr, "[dory2 spec] p=%d prop=%lld acc=%lld margins:",
                                 p, static_cast<long long>(k_prop), static_cast<long long>(m));
                    for (int64_t i = 0; i < k_prop; ++i) {
                        std::fprintf(stderr, " %.4f%c", static_cast<double>(draft_margins[static_cast<size_t>(i)]),
                                     i < m ? 'A' : 'R');
                    }
                    std::fprintf(stderr, "\n");
                }

                // 4. Zero-replay snapshot restore (m < k) or defer 1-token draft catch-up (m == k).
                const int64_t r = m + 1;
                if (m < k_prop) {
                    const uint8_t* src_tgdp = static_cast<const uint8_t*>(s.d2_tgt_gdp_snap) + static_cast<size_t>(m) * tgt_ro_gdp_bytes;
                    const uint8_t* src_tconv = static_cast<const uint8_t*>(s.d2_tgt_conv_snap) + static_cast<size_t>(m) * tgt_ro_conv_bytes;
                    uint8_t* dst_tgdp = static_cast<uint8_t*>(s.dory2_rt.gdp_slab) + s.d2_tgt_in_gdp_bytes;
                    uint8_t* dst_tconv = static_cast<uint8_t*>(s.dory2_rt.conv_slab) + s.d2_tgt_in_conv_bytes;
                    const uint8_t* src_dgdp = static_cast<const uint8_t*>(s.d2_dft_gdp_snap) + static_cast<size_t>(m) * s.dory2_draft_rt.gdp_bytes;
                    const uint8_t* src_dconv = static_cast<const uint8_t*>(s.d2_dft_conv_snap) + static_cast<size_t>(m) * s.dory2_draft_rt.conv_bytes;
                    if (!hip_ok(hipMemcpyAsync(dst_tgdp, src_tgdp, tgt_ro_gdp_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 tgt gdp restore") ||
                        !hip_ok(hipMemcpyAsync(dst_tconv, src_tconv, tgt_ro_conv_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 tgt conv restore") ||
                        !hip_ok(hipMemcpyAsync(s.dory2_draft_rt.gdp_slab, src_dgdp, s.dory2_draft_rt.gdp_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft gdp restore") ||
                        !hip_ok(hipMemcpyAsync(s.dory2_draft_rt.conv_slab, src_dconv, s.dory2_draft_rt.conv_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D d2 dft conv restore")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "Dory2 loop_draft state restore failed");
                    }
                    if (Status st = s.kv.truncate(p + static_cast<int32_t>(r), s.stream); !st) return st;
                    if (Status st = s.dory2_draft_kv.truncate(p + static_cast<int32_t>(r), s.stream); !st) return st;
                    pending_dft_catchup = false;
                } else {
                    pending_dft_catchup = true;
                    pending_dft_ih_idx = static_cast<uint32_t>(k_prop);
                }
                const auto t_ctx1 = std::chrono::steady_clock::now();
                out.spec_ctx_ms += std::chrono::duration<double, std::milli>(t_ctx1 - t_vf1).count();

                // 5. Update rolling acceptance window; drop to AR fallback when speculation
                //    falls below the round break-even. Partial-accept rounds already restored
                //    draft state to the current position, so snapshot it for a later probe.
                if (spec_adaptive) {
                    hist_prop[hist_pos] = static_cast<int>(k_prop);
                    hist_acc[hist_pos] = static_cast<int>(m);
                    hist_pos = (hist_pos + 1) % spec_window;
                    if (hist_n < spec_window) ++hist_n;
                    int tot_p = 0, tot_a = 0;
                    for (int hi = 0; hi < hist_n; ++hi) {
                        tot_p += hist_prop[hi];
                        tot_a += hist_acc[hi];
                    }
                    if (hist_n >= spec_window && m < k_prop && tot_p > 0 &&
                        static_cast<double>(tot_a) / static_cast<double>(tot_p) < spec_min_accept) {
                        if (!hip_ok(hipMemcpyAsync(s.d2_dft_gdp_snap, s.dory2_draft_rt.gdp_slab,
                                                   s.dory2_draft_rt.gdp_bytes, hipMemcpyDeviceToDevice,
                                                   s.stream), "D2D d2 fallback draft gdp snap") ||
                            !hip_ok(hipMemcpyAsync(s.d2_dft_conv_snap, s.dory2_draft_rt.conv_slab,
                                                   s.dory2_draft_rt.conv_bytes, hipMemcpyDeviceToDevice,
                                                   s.stream), "D2D d2 fallback draft conv snap")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "Dory2 fallback draft state snapshot failed");
                        }
                        in_ar_fallback = true;
                        fallback_start_pos = p + static_cast<int32_t>(r);
                        fallback_toks.clear();
                        pending_dft_catchup = false;
                        if (spec_trace) {
                            std::fprintf(stderr,
                                         "[dory2 spec] AR fallback at p=%d for %d tokens (recent accept %d/%d < %.3f)\n",
                                         fallback_start_pos, spec_fallback_window,
                                         tot_a, tot_p, spec_min_accept);
                        }
                    }
                }

                for (int64_t i = 0; i < m && static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens; ++i) {
                    penalty_history.push_back(draft_toks[static_cast<size_t>(i)]);
                    emit_tok(draft_toks[static_cast<size_t>(i)], sampling_req ? accepted_lps[static_cast<size_t>(i)] : 0.0, stop_hit, cancelled);
                    if (stop_hit || cancelled) break;
                }
                if (!stop_hit && !cancelled && static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens) {
                    penalty_history.push_back(bonus);
                    emit_tok(bonus, sampling_req ? bonus_lp : 0.0, stop_hit, cancelled);
                }
                p += static_cast<int32_t>(r);
                anchor_tok = bonus;
                if (stop_hit || cancelled) break;
            }
        } else if (run_dflash2) {
            const int64_t B = s.draft_B;              // 16: anchor + 15 tree rows
            const int64_t rows = B - 1;
            const int32_t mask_id = static_cast<int32_t>(s.dcfg.mask_token_id);
            const int64_t proposed_limit = std::min<int64_t>(rows, s.draft_cap_limit);
            const int64_t Vrow = static_cast<int64_t>(s.cfg.vocab_size);
            const int64_t Veff = static_cast<int64_t>(s.cfg.effective_vocab_size());
            std::vector<int32_t> local_ints(7u * static_cast<size_t>(B) + 4u, 0);
            int32_t* host_ints = s.h_spec_pinned ? s.h_spec_pinned : local_ints.data();
            int32_t* host_block_tok = host_ints;
            int32_t* host_block_pos = host_block_tok + B;
            int32_t* host_ctx_pos = host_block_pos + B;
            int32_t* host_anchor = host_ctx_pos + B;
            int32_t* host_tree_tok = host_anchor + 1;
            int32_t* host_tree_par = host_tree_tok + B;
            int32_t* host_tree_path = host_tree_par + B;
            int32_t* host_seq_len = host_tree_path + B;
            int32_t* host_accept_rows = host_seq_len + 1;
            std::vector<int32_t> local_argmax(static_cast<size_t>(s.verify_M), 0);
            const bool df2_trace = std::getenv("LOOM_DF2_TRACE") != nullptr;
            std::vector<int32_t> dbg_depth, dbg_anc;
            if (df2_trace) { dbg_depth.resize(static_cast<size_t>(B)); dbg_anc.resize(static_cast<size_t>(B)); }
            int32_t* host_verify_argmax = s.h_verify_argmax ? s.h_verify_argmax : local_argmax.data();
            std::vector<uint16_t> h_dflash_logits;
            if (sampling_req) h_dflash_logits.resize(static_cast<size_t>(B) * static_cast<size_t>(Vrow));
            int32_t p = pos;
            int32_t anchor_tok = next_tok;
            while (static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens) {
                if (is_cancelled()) { cancelled = true; break; }
                if (static_cast<int64_t>(p) + B + 1 > static_cast<int64_t>(s.kv_seq_cap)) break;

                host_block_tok[0] = anchor_tok;
                for (int64_t i = 1; i < B; ++i) host_block_tok[i] = mask_id;
                for (int64_t i = 0; i < B; ++i) host_block_pos[i] = p + static_cast<int32_t>(i);
                host_seq_len[0] = p + static_cast<int32_t>(B);
                host_anchor[0] = anchor_tok;

                const auto t_dr0 = std::chrono::steady_clock::now();
                if (s.h_embed_pin && s.d_emb_block) {
                    std::string gerr;
                    if (!s.gather_embed_rows(host_block_tok, static_cast<size_t>(B), s.h_emb_block_pin, gerr) ||
                        !hip_ok(hipMemcpyAsync(s.d_emb_block, s.h_emb_block_pin,
                                               static_cast<size_t>(B) * s.h_row_bytes,
                                               hipMemcpyHostToDevice, s.stream), "H2D dflash2 block emb")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "DFlash2 block embed gather failed");
                    }
                }
                if (!hip_ok(hipMemcpyAsync(s.d_block_tok, host_block_tok, static_cast<size_t>(B) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 block_tok") ||
                    !hip_ok(hipMemcpyAsync(s.d_block_pos, host_block_pos, static_cast<size_t>(B) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 block_pos") ||
                    !hip_ok(hipMemcpyAsync(s.d_block_seq, host_seq_len, sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 seq_len") ||
                    !hip_ok(hipMemcpyAsync(s.d_prev_id, host_anchor, sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 anchor")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "DFlash2 draft H2D failed");
                }
                if (Status st = s.dflash2_block_exec.run(*s.dflash2_block_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (Status st = s.dflash2_head_exec.run(*s.dflash2_head_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (s.dflash2_chain) {
                    if (!hip_ok(hipMemcpyAsync(host_tree_tok, s.d_tree_tokens,
                                               static_cast<size_t>(B) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H dflash2 chain tokens") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync dflash2 chain head")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "DFlash2 chain head D2H/sync failed");
                    }
                    host_tree_tok[0] = anchor_tok;
                    host_tree_par[0] = -1;
                    for (int64_t i = 1; i < B; ++i) host_tree_par[i] = static_cast<int32_t>(i - 1);
                    if (!hip_ok(hipMemcpyAsync(s.d_tree_tokens, host_tree_tok,
                                               static_cast<size_t>(B) * sizeof(int32_t),
                                               hipMemcpyHostToDevice, s.stream), "H2D dflash2 chain tokens")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "DFlash2 chain H2D failed");
                    }
                    if (s.h_embed_pin && s.d_emb_verify) {
                        std::string gerr;
                        if (!s.gather_embed_rows(host_tree_tok, static_cast<size_t>(B), s.h_emb_verify_pin, gerr) ||
                            !hip_ok(hipMemcpyAsync(s.d_emb_verify, s.h_emb_verify_pin,
                                                   static_cast<size_t>(B) * s.h_row_bytes,
                                                   hipMemcpyHostToDevice, s.stream), "H2D dflash2 verify emb")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "DFlash2 verify embed gather failed");
                        }
                    }
                }
                const auto t_dr1 = std::chrono::steady_clock::now();
                out.spec_draft_ms += std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();

                const auto t_vf0 = std::chrono::steady_clock::now();
                if (s.lfm3_conv_backup_slab && s.lfm3_conv_slab && s.lfm3_conv_bytes > 0) {
                    if (!hip_ok(hipMemcpyAsync(s.lfm3_conv_backup_slab, s.lfm3_conv_slab, s.lfm3_conv_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D dflash2 conv backup")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "DFlash2 conv state backup failed");
                    }
                }
                if (Status st = s.kv.prepare_explicit(host_block_pos, static_cast<int32_t>(B),
                                                      p + static_cast<int32_t>(B), s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (Status st = s.dflash2_verify_exec.run(*s.dflash2_verify_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (Status st = s.dflash2_verify_lm_exec.run(*s.dflash2_verify_lm_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (!hip_ok(hipMemcpyAsync(host_verify_argmax, s.d_verify_argmax,
                                           static_cast<size_t>(B) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, s.stream), "D2H dflash2 verify argmax")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "DFlash2 verify argmax D2H failed");
                }
                if (!s.dflash2_chain) {
                    if (!hip_ok(hipMemcpyAsync(host_tree_tok, s.d_tree_tokens,
                                               static_cast<size_t>(B) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H dflash2 tree tokens") ||
                        !hip_ok(hipMemcpyAsync(host_tree_par, s.d_tree_parent,
                                               static_cast<size_t>(B) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H dflash2 tree parent") ||
                        (df2_trace &&
                         (!hip_ok(hipMemcpyAsync(dbg_depth.data(), s.d_tree_depth,
                                                 static_cast<size_t>(B) * sizeof(int32_t),
                                                 hipMemcpyDeviceToHost, s.stream), "D2H dflash2 tree depth") ||
                          !hip_ok(hipMemcpyAsync(dbg_anc.data(), s.d_tree_anc,
                                                 static_cast<size_t>(B) * sizeof(int32_t),
                                                 hipMemcpyDeviceToHost, s.stream), "D2H dflash2 tree anc")))) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "DFlash2 tree D2H failed");
                    }
                }
                if ((sampling_req &&
                     !hip_ok(hipMemcpyAsync(h_dflash_logits.data(), s.d_verify_logits,
                                            static_cast<size_t>(B) * static_cast<size_t>(Vrow) * sizeof(uint16_t),
                                            hipMemcpyDeviceToHost, s.stream), "D2H dflash2 verify logits")) ||
                    !hip_ok(hipStreamSynchronize(s.stream), "sync dflash2 verify")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "DFlash2 verify D2H/sync failed");
                }

                int accepted_drafts = 0;
                int32_t bonus = 0;
                double bonus_lp = 0.0;
                std::vector<int32_t> accepted_tokens;
                std::vector<double> accepted_lps;
                host_tree_path[0] = 0;
                for (int64_t i = 1; i < B; ++i) host_tree_path[i] = 0;
                if (!sampling_req) {
                    int row = 0;
                    while (true) {
                        const int32_t v = host_verify_argmax[row];
                        int child = -1;
                        if (accepted_drafts < s.draft_cap_limit) {
                            for (int64_t r = 1; r < B; ++r) {
                                if (host_tree_par[r] == row && host_tree_tok[r] == v) {
                                    child = static_cast<int>(r);
                                    break;
                                }
                            }
                        }
                        if (child < 0) {
                            bonus = v;
                            break;
                        }
                        host_tree_path[++accepted_drafts] = child;
                        accepted_tokens.push_back(host_tree_tok[child]);
                        row = child;
                    }
                } else {
                    std::vector<int32_t> sample_hist(penalty_history);
                    int row = 0;
                    while (true) {
                        SampleResult sr;
                        const uint16_t* row_lg = h_dflash_logits.data() +
                                                 static_cast<size_t>(row) * static_cast<size_t>(Vrow);
                        if (Status st = sampler.sample_bf16(row_lg, static_cast<size_t>(Veff),
                                                            sample_hist.data(), sample_hist.size(), sr); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        const int32_t v = sr.token;
                        int child = -1;
                        if (accepted_drafts < s.draft_cap_limit) {
                            for (int64_t r = 1; r < B; ++r) {
                                if (host_tree_par[r] == row && host_tree_tok[r] == v) {
                                    child = static_cast<int>(r);
                                    break;
                                }
                            }
                        }
                        if (child < 0) {
                            bonus = v;
                            bonus_lp = sr.logprob;
                            break;
                        }
                        host_tree_path[++accepted_drafts] = child;
                        accepted_tokens.push_back(v);
                        accepted_lps.push_back(sr.logprob);
                        sample_hist.push_back(v);
                        row = child;
                    }
                }

                host_accept_rows[0] = static_cast<int32_t>(accepted_drafts + 1);
                const int32_t accepted_rows = host_accept_rows[0];
                if (df2_trace) {
                    std::fprintf(stderr, "[df2] p=%d anchor=%d acc=%d path:", p, anchor_tok, accepted_drafts);
                    for (int i = 0; i <= accepted_drafts; ++i) {
                        const int r = host_tree_path[i];
                        std::fprintf(stderr, " %d(tok=%d,d=%d,a=%x)", r, host_tree_tok[r],
                                     dbg_depth.empty() ? 0 : dbg_depth[r],
                                     dbg_anc.empty() ? 0 : dbg_anc[r]);
                    }
                    std::fprintf(stderr, " root_arg=%d bonus=%d\n", host_verify_argmax[0], bonus);
                    std::fflush(stderr);
                }
                if (!hip_ok(hipMemcpyAsync(s.d_spec_count, host_accept_rows, sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 commit count") ||
                    !hip_ok(hipMemcpyAsync(s.d_tree_path, host_tree_path,
                                           static_cast<size_t>(B) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 tree path")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "DFlash2 commit/compact H2D failed");
                }
                if (s.dflash2_compact_b) {
                    if (Status st = s.dflash2_compact_exec.run(*s.dflash2_compact_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                }
                if (s.dflash2_commit_b) {
                    if (Status st = s.dflash2_commit_exec.run(*s.dflash2_commit_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                }
                for (int64_t i = 0; i < B; ++i) {
                    host_ctx_pos[i] = (i < accepted_rows) ? (p + static_cast<int32_t>(i)) : -1;
                }
                if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_verify, host_ctx_pos, static_cast<size_t>(B) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D dflash2 ctx pos")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "DFlash2 ctx pos H2D failed");
                }
                if (Status st = s.dflash2_ctx_verify_exec.run(*s.dflash2_ctx_verify_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                const auto t_vf1 = std::chrono::steady_clock::now();

                out.spec_rounds += 1;
                out.spec_proposed += static_cast<int>(proposed_limit);
                out.spec_accepted += accepted_drafts;
                out.spec_verify_ms += std::chrono::duration<double, std::milli>(t_vf1 - t_vf0).count();
                s.cached_kv_tokens.push_back(anchor_tok);
                for (int i = 0; i < accepted_drafts && out.generated_ids.size() < static_cast<size_t>(req.max_new_tokens); ++i) {
                    const int32_t dtok = accepted_tokens[static_cast<size_t>(i)];
                    s.cached_kv_tokens.push_back(dtok);
                    penalty_history.push_back(dtok);
                    const double lp = (sampling_req && i < static_cast<int>(accepted_lps.size()))
                                          ? accepted_lps[static_cast<size_t>(i)] : 0.0;
                    emit_tok(dtok, lp, stop_hit, cancelled);
                    if (stop_hit || cancelled) break;
                }
                if (!stop_hit && !cancelled &&
                    out.generated_ids.size() < static_cast<size_t>(req.max_new_tokens)) {
                    penalty_history.push_back(bonus);
                    emit_tok(bonus, bonus_lp, stop_hit, cancelled);
                }
                p += accepted_rows;
                anchor_tok = bonus;
                next_tok = bonus;
                if (stop_hit || cancelled ||
                    out.generated_ids.size() >= static_cast<size_t>(req.max_new_tokens)) {
                    break;
                }
            }
            pos = p;
        } else if (s.use_sf) {
            const int64_t M = s.sf_M;
            const int64_t VR = s.sf_verify_rows;
            const int64_t CR = s.sf_canvas_rows;
            const int64_t STEPS = s.sf_steps;
            const int64_t V = static_cast<int64_t>(s.cfg.vocab_size);
            std::vector<int32_t> cur_drafts(static_cast<size_t>(STEPS), 0);
            std::vector<int32_t> host_tok_buf(static_cast<size_t>(M), 0);
            std::vector<int32_t> host_pos_buf(static_cast<size_t>(M), 0);
            std::vector<int32_t> host_kvpos_buf(static_cast<size_t>(M), -1);
            std::vector<int32_t> host_prev_buf(1, 0);
            std::vector<int32_t> host_argmax_buf(static_cast<size_t>(VR), 0);
            std::vector<int32_t> host_newdrafts_buf(static_cast<size_t>(STEPS), 0);
            std::vector<uint16_t> h_verify_logits;
            if (sampling_req) {
                h_verify_logits.resize(static_cast<size_t>(VR) * static_cast<size_t>(V));
            }
            int32_t* host_tok = host_tok_buf.data();
            int32_t* host_pos = host_pos_buf.data();
            int32_t* host_kvpos = host_kvpos_buf.data();
            int32_t* host_prev = host_prev_buf.data();
            int32_t* host_argmax = host_argmax_buf.data();
            int32_t* host_newdrafts = host_newdrafts_buf.data();
            if (s.h_sf_pinned) {
                int32_t* sp = s.h_sf_pinned;
                host_tok = sp; sp += M;
                host_pos = sp; sp += M;
                host_kvpos = sp; sp += M;
                host_prev = sp; sp += 1;
                host_argmax = sp; sp += VR;
                host_newdrafts = sp;
            }
            int32_t p = pos;
            int64_t proposed_count = 0;
            const int32_t mask_id = static_cast<int32_t>(s.sfcfg.mask_token_id);
            while (static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens) {
                if (is_cancelled()) { cancelled = true; break; }
                if (static_cast<int64_t>(p) + CR + 2 > static_cast<int64_t>(s.kv_seq_cap)) break;
                host_tok[0] = next_tok;
                host_pos[0] = p;
                host_kvpos[0] = p;
                for (int64_t i = 1; i < VR; ++i) {
                    host_tok[i] = (i <= proposed_count)
                                      ? cur_drafts[static_cast<size_t>(i - 1)]
                                      : mask_id;
                    host_pos[i] = p + static_cast<int32_t>(i);
                    host_kvpos[i] = p + static_cast<int32_t>(i);
                }
                for (int64_t c = 0; c < CR; ++c) {
                    const int64_t row = VR + c;
                    host_tok[row] = mask_id;
                    host_pos[row] = p + 1 + static_cast<int32_t>(c);
                    host_kvpos[row] = -1;
                }
                const auto t_s0 = std::chrono::steady_clock::now();
                if (s.d_emb_sf) {
                    if (!s.gather_embed_rows(host_tok, static_cast<size_t>(M), s.h_emb_sf_pin, err) ||
                        !hip_ok(hipMemcpyAsync(s.d_emb_sf, s.h_emb_sf_pin,
                                               static_cast<size_t>(M) * s.h_row_bytes,
                                               hipMemcpyHostToDevice, s.stream), "H2D sf_emb")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, err.empty() ? "single-forward H2D emb failed" : err);
                    }
                } else if (!hip_ok(hipMemcpyAsync(s.d_sf_tok, host_tok,
                                                  static_cast<size_t>(M) * sizeof(int32_t),
                                                  hipMemcpyHostToDevice, s.stream), "H2D sf_tok")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "single-forward H2D tok failed");
                }
                if (!hip_ok(hipMemcpyAsync(s.d_sf_pos, host_pos,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D sf_pos") ||
                    !hip_ok(hipMemcpyAsync(s.d_sf_kvpos, host_kvpos,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D sf_kvpos")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "single-forward H2D inputs failed");
                }
                if (Status st = s.kv.prepare_explicit(host_kvpos, static_cast<int32_t>(M),
                                                      p + static_cast<int32_t>(VR), s.stream); !st) return st;
                if (Status st = s.sf_exec.run(*s.sf_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (!hip_ok(hipMemcpyAsync(s.d_sf_verify_hidden_pad, s.d_sf_hidden,
                                           static_cast<size_t>(VR) * s.h_row_bytes,
                                           hipMemcpyDeviceToDevice, s.stream), "D2D sf verify hidden")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "single-forward verify hidden copy failed");
                }
                if (Status st = s.sf_verify_lm_exec.run(*s.sf_verify_lm_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                int64_t m = 0;
                int32_t bonus = 0;
                double bonus_lp = 0.0;
                std::vector<double> accepted_lps;
                if (!sampling_req) {
                    if (!hip_ok(hipMemcpyAsync(host_argmax, s.d_sf_verify_argmax,
                                               static_cast<size_t>(VR) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H sf argmax") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync sf argmax")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "single-forward argmax D2H/sync failed");
                    }
                    while (m < proposed_count) {
                        if (host_argmax[m] != cur_drafts[static_cast<size_t>(m)]) break;
                        ++m;
                    }
                    bonus = host_argmax[static_cast<size_t>(m)];
                } else {
                    if (!hip_ok(hipMemcpyAsync(h_verify_logits.data(), s.d_sf_verify_logits,
                                               static_cast<size_t>(VR) * static_cast<size_t>(V) * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H sf verify logits") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync sf verify logits")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "single-forward logits D2H/sync failed");
                    }
                    accepted_lps.reserve(static_cast<size_t>(proposed_count));
                    const size_t base_hist_len = penalty_history.size();
                    while (m < proposed_count) {
                        bool acc = false;
                        SampleResult sr;
                        const uint16_t* row = h_verify_logits.data() +
                                              static_cast<size_t>(m) * static_cast<size_t>(V);
                        if (Status st = sampler.verify_draft_bf16(row, static_cast<size_t>(V),
                                                                  penalty_history.data(), penalty_history.size(),
                                                                  cur_drafts[static_cast<size_t>(m)], acc, sr); !st) {
                            return st;
                        }
                        if (!acc) {
                            bonus = sr.token;
                            bonus_lp = sr.logprob;
                            break;
                        }
                        accepted_lps.push_back(sr.logprob);
                        penalty_history.push_back(cur_drafts[static_cast<size_t>(m)]);
                        ++m;
                    }
                    if (m == proposed_count) {
                        SampleResult sr;
                        const uint16_t* row = h_verify_logits.data() +
                                              static_cast<size_t>(m) * static_cast<size_t>(V);
                        if (Status st = sampler.sample_bf16(row, static_cast<size_t>(V),
                                                            penalty_history.data(), penalty_history.size(), sr); !st) {
                            return st;
                        }
                        bonus = sr.token;
                        bonus_lp = sr.logprob;
                    }
                    penalty_history.resize(base_hist_len);
                }
                const auto t_v1 = std::chrono::steady_clock::now();
                out.spec_verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_s0).count();
                out.spec_rounds += 1;
                out.spec_proposed += static_cast<int>(proposed_count);
                out.spec_accepted += static_cast<int>(m);

                for (int64_t i = 0; i < m &&
                                   out.generated_ids.size() < static_cast<size_t>(req.max_new_tokens); ++i) {
                    penalty_history.push_back(cur_drafts[static_cast<size_t>(i)]);
                    const double lp = sampling_req ? accepted_lps[static_cast<size_t>(i)] : 0.0;
                    emit_tok(cur_drafts[static_cast<size_t>(i)], lp, stop_hit, cancelled);
                    if (stop_hit || cancelled) break;
                }
                if (!stop_hit && !cancelled &&
                    out.generated_ids.size() < static_cast<size_t>(req.max_new_tokens)) {
                    penalty_history.push_back(bonus);
                    emit_tok(bonus, sampling_req ? bonus_lp : 0.0, stop_hit, cancelled);
                }
                if (stop_hit || cancelled ||
                    out.generated_ids.size() >= static_cast<size_t>(req.max_new_tokens)) {
                    break;
                }

                const int64_t start_row = VR + (m + 1);
                if (start_row + STEPS > M) break;
                const auto t_d0 = std::chrono::steady_clock::now();
                if (!hip_ok(hipMemcpyAsync(s.d_sf_draft_hidden_pad,
                                           static_cast<uint8_t*>(s.d_sf_hidden) +
                                               static_cast<size_t>(start_row) * s.h_row_bytes,
                                           static_cast<size_t>(STEPS) * s.h_row_bytes,
                                           hipMemcpyDeviceToDevice, s.stream), "D2D sf draft hidden")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "single-forward draft hidden copy failed");
                }
                *host_prev = bonus;
                if (!hip_ok(hipMemcpyAsync(s.d_sf_prev_id, host_prev, sizeof(int32_t),
                                           hipMemcpyHostToDevice, s.stream), "H2D sf prev_id")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "single-forward prev_id H2D failed");
                }
                if (Status st = s.sf_draft_head_exec.run(*s.sf_draft_head_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                const auto t_d1 = std::chrono::steady_clock::now();
                if (Status st = s.sf_markov_exec.run(*s.sf_markov_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (!hip_ok(hipMemcpyAsync(host_newdrafts, s.d_sf_draft_tokens,
                                           static_cast<size_t>(STEPS) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, s.stream), "D2H sf drafts") ||
                    !hip_ok(hipStreamSynchronize(s.stream), "sync sf drafts")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "single-forward drafts D2H/sync failed");
                }
                const auto t_d2 = std::chrono::steady_clock::now();
                out.spec_draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                out.spec_markov_ms += std::chrono::duration<double, std::milli>(t_d2 - t_d1).count();
                for (int64_t i = 0; i < STEPS; ++i) {
                    cur_drafts[static_cast<size_t>(i)] = host_newdrafts[static_cast<size_t>(i)];
                }
                proposed_count = STEPS;
                p += static_cast<int32_t>(m + 1);
                next_tok = bonus;
            }
        } else {
            const int64_t B = s.draft_B;
            const int64_t V = s.dcfg.draft_vocab_size;
            std::vector<uint16_t> h_verify_logits(static_cast<size_t>(s.verify_M) * static_cast<size_t>(V));
            std::vector<uint16_t> h_step_logits(static_cast<size_t>(V));
            std::vector<uint16_t> h_conf_buf(1, 0);
            std::vector<int32_t> draft_tokens_buf(static_cast<size_t>(B), 0);
            std::vector<int32_t> block_tok_buf(static_cast<size_t>(B));
            std::vector<int32_t> block_pos_buf(static_cast<size_t>(B));
            std::vector<int32_t> block_store_buf(static_cast<size_t>(B));
            std::vector<int32_t> block_seq_buf(1);
            std::vector<int32_t> prev_id_buf(1);
            std::vector<int32_t> host_verify_argmax(static_cast<size_t>(std::max<int64_t>(s.pad_lm_m, s.verify_M)), 0);
            std::vector<int32_t> verify_tokens_buf(static_cast<size_t>(s.verify_M));
            std::vector<int32_t> host_verify_pos(static_cast<size_t>(s.verify_M));
            std::vector<int32_t> ctx_pos_buf(static_cast<size_t>(s.verify_M));
            std::vector<int32_t> ctx_append_buf(static_cast<size_t>(s.verify_M));
            int32_t* draft_tokens = draft_tokens_buf.data();
            int32_t* host_block_tok = block_tok_buf.data();
            int32_t* host_block_pos = block_pos_buf.data();
            int32_t* host_block_store = block_store_buf.data();
            int32_t* host_block_seq = block_seq_buf.data();
            int32_t* host_prev_id = prev_id_buf.data();
            int32_t* host_verify_tokens = verify_tokens_buf.data();
            int32_t* host_ctx_pos = ctx_pos_buf.data();
            int32_t* host_ctx_append = ctx_append_buf.data();
            if (s.h_spec_pinned) {
                int32_t* sp = s.h_spec_pinned;
                draft_tokens = sp; sp += B;
                host_block_tok = sp; sp += B;
                host_block_pos = sp; sp += B;
                host_block_store = sp; sp += B;
                host_block_seq = sp; sp += 1;
                host_prev_id = sp; sp += 1;
                host_verify_tokens = sp; sp += s.verify_M;
                host_ctx_pos = sp; sp += s.verify_M;
                host_ctx_append = sp;
            }

            int32_t anchor_tok = next_tok;
            int32_t p = pos;
            int64_t cur_cap = s.dcfg.dflare
                                  ? std::min<int64_t>(B - 1, s.draft_cap_limit)
                                  : (s.markov_chain_caps.empty()
                                         ? std::min<int64_t>(s.fast_markov_steps, s.draft_cap_limit)
                                         : s.markov_chain_caps.front());
            int full_streak = 0;
            while (static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens) {
                if (is_cancelled()) { cancelled = true; break; }
                if (static_cast<int64_t>(p) + s.verify_M + 1 > static_cast<int64_t>(s.kv_seq_cap)) break;

                host_block_tok[0] = anchor_tok;
                for (int64_t i = 1; i < B; ++i) host_block_tok[static_cast<size_t>(i)] = static_cast<int32_t>(s.dcfg.mask_token_id);
                for (int64_t i = 0; i < B; ++i) host_block_pos[static_cast<size_t>(i)] = p + static_cast<int32_t>(i);
                for (int64_t i = 0; i < B; ++i) host_block_store[static_cast<size_t>(i)] = static_cast<int32_t>(s.draft_ctx_len + i);
                const int32_t block_seq = static_cast<int32_t>(s.draft_ctx_len) + static_cast<int32_t>(B);
                *host_block_seq = block_seq;
                if (s.d_emb_block) {
                    const bool use_mask_emb = s.dcfg.dflare && !s.h_dflare_mask_embed.empty();
                    const bool gather_ok = use_mask_emb
                        ? s.gather_embed_rows(host_block_tok, 1u, s.h_emb_block_pin, err)
                        : s.gather_embed_rows(host_block_tok, static_cast<size_t>(B), s.h_emb_block_pin, err);
                    if (gather_ok && use_mask_emb) {
                        if (!s.h_dflare_embed_norm.empty()) {
                            uint16_t* row0 = static_cast<uint16_t*>(s.h_emb_block_pin);
                            const size_t H = static_cast<size_t>(s.dcfg.hidden_size);
                            double s2 = 0.0;
                            for (size_t j = 0; j < H; ++j) {
                                double x = bf16_to_f32(row0[j]);
                                s2 += x * x;
                            }
                            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(s2 / static_cast<double>(H)) + static_cast<float>(s.cfg.rms_norm_eps));
                            for (size_t j = 0; j < H; ++j) {
                                float v = bf16_to_f32(row0[j]) * inv_rms * bf16_to_f32(s.h_dflare_embed_norm[j]);
                                uint32_t u = 0; std::memcpy(&u, &v, 4);
                                u += 0x7FFFu + ((u >> 16) & 1u);
                                row0[j] = static_cast<uint16_t>(u >> 16);
                            }
                        }
                        for (int64_t i = 1; i < B; ++i) {
                            std::memcpy(static_cast<uint8_t*>(s.h_emb_block_pin) + static_cast<size_t>(i) * s.h_row_bytes,
                                        s.h_dflare_mask_embed.data(), s.h_row_bytes);
                        }
                    }
                    if (!gather_ok ||
                        !hip_ok(hipMemcpyAsync(s.d_emb_block, s.h_emb_block_pin,
                                               static_cast<size_t>(B) * s.h_row_bytes,
                                               hipMemcpyHostToDevice, s.stream), "H2D block_emb")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, err.empty() ? "draft block H2D emb failed" : err);
                    }
                } else if (!hip_ok(hipMemcpyAsync(s.d_block_tok, host_block_tok, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D block_tok")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "draft block H2D failed");
                }
                if (!hip_ok(hipMemcpyAsync(s.d_block_pos, host_block_pos, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D block_pos") ||
                    !hip_ok(hipMemcpyAsync(s.d_block_store_pos, host_block_store, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D block_store_pos") ||
                    !hip_ok(hipMemcpyAsync(s.d_block_seq, host_block_seq, sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D block_seq")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "draft block H2D failed");
                }

                const auto t_dr0 = std::chrono::steady_clock::now();
                if (Status st = s.block_exec.run(*s.block_b, s.stream); !st) { s.clear_prefix_cache_unlocked(); return st; }
                if (!hip_ok(hipMemcpyAsync(s.d_draft_hn_pad, s.d_draft_hn,
                                           static_cast<size_t>(s.draft_B) * static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t),
                                           hipMemcpyDeviceToDevice, s.stream), "D2D draft hn pad")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "draft hn pad copy failed");
                }
                if (!s.dcfg.dflare) {
                    if (Status st = s.draft_lm_exec.run(*s.draft_lm_b, s.stream); !st) { s.clear_prefix_cache_unlocked(); return st; }
                }
                const auto t_dr1 = std::chrono::steady_clock::now();
                out.spec_draft_ms += std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();

                int64_t proposed_count = 0;
                if (s.dcfg.markov_rank > 0) {
                    if (s.use_fast_markov) {
                        proposed_count = cur_cap;
                        *host_prev_id = anchor_tok;
                        if (!hip_ok(hipMemcpyAsync(s.d_prev_id, host_prev_id, sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D prev_id")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D prev_id failed");
                        }
                        size_t mci = 0;
                        while (mci + 1 < s.markov_chain_caps.size() &&
                               s.markov_chain_caps[mci] != proposed_count) {
                            ++mci;
                        }
                        if (s.markov_chain_caps.empty() || s.markov_chain_caps[mci] != proposed_count) mci = 0;
                        if (Status st = s.markov_chain_execs[mci].run(*s.markov_chain_bs[mci], s.stream); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (!hip_ok(hipMemcpyAsync(draft_tokens, s.d_draft_tokens,
                                                   static_cast<size_t>(proposed_count) * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, s.stream), "D2H draft_tokens") ||
                            !hip_ok(hipStreamSynchronize(s.stream), "sync markov")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "markov chain D2H/sync failed");
                        }
                    } else if (s.dcfg.dflare) {
                        proposed_count = cur_cap;
                        *host_prev_id = anchor_tok;
                        if (!hip_ok(hipMemcpyAsync(s.d_prev_id, host_prev_id, sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D prev_id") ||
                            !hip_ok(hipMemsetAsync(s.d_dflare_state, 0,
                                                   static_cast<size_t>(s.dcfg.markov_rank) * sizeof(uint16_t), s.stream), "zero dflare state")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "dflare markov setup failed");
                        }
                        for (int64_t i = 0; i < proposed_count; ++i) {
                            if (Status st = s.markov_execs[static_cast<size_t>(i)].run(*s.markov_bs[static_cast<size_t>(i)], s.stream); !st) {
                                s.clear_prefix_cache_unlocked();
                                return st;
                            }
                        }
                        if (!hip_ok(hipMemcpyAsync(draft_tokens, s.d_draft_tokens,
                                                   static_cast<size_t>(proposed_count) * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, s.stream), "D2H draft_tokens") ||
                            !hip_ok(hipStreamSynchronize(s.stream), "sync dflare markov")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "dflare markov D2H/sync failed");
                        }
                    } else {
                        for (int64_t i = 0; i < B && i < s.draft_cap_limit; ++i) {
                            const int32_t prev = (i == 0) ? anchor_tok : draft_tokens[static_cast<size_t>(i - 1)];
                            *host_prev_id = prev;
                            if (!hip_ok(hipMemcpyAsync(s.d_prev_id, host_prev_id, sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D prev_id")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "H2D prev_id failed");
                            }
                            if (Status st = s.markov_execs[static_cast<size_t>(i)].run(*s.markov_bs[static_cast<size_t>(i)], s.stream); !st) {
                                s.clear_prefix_cache_unlocked();
                                return st;
                            }
                            if (!hip_ok(hipMemcpyAsync(h_step_logits.data(), s.d_markov_logits,
                                                       static_cast<size_t>(V) * sizeof(uint16_t), hipMemcpyDeviceToHost, s.stream), "D2H markov")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "D2H markov failed");
                            }
                            if (s.dcfg.enable_confidence_head && s.d_conf_raw) {
                                if (!hip_ok(hipMemcpyAsync(h_conf_buf.data(), s.d_conf_raw, sizeof(uint16_t), hipMemcpyDeviceToHost, s.stream), "D2H conf")) {
                                    s.clear_prefix_cache_unlocked();
                                    return Status::error(StatusCode::BackendError, "D2H conf failed");
                                }
                            }
                            if (!hip_ok(hipStreamSynchronize(s.stream), "sync markov")) {
                                s.clear_prefix_cache_unlocked();
                                return Status::error(StatusCode::BackendError, "sync markov failed");
                            }
                            if (s.dcfg.enable_confidence_head && s.d_conf_raw && s.eng_cfg.conf_threshold > 0.0) {
                                const float raw_conf = bf16_to_f32(h_conf_buf[0]);
                                const float conf = 1.0f / (1.0f + std::exp(-raw_conf));
                                if (conf < s.eng_cfg.conf_threshold) break;
                            }
                            draft_tokens[static_cast<size_t>(i)] = argmax_bf16_row(h_step_logits.data(), V);
                            proposed_count = i + 1;
                        }
                    }
                } else {
                    // Pure DFlash: the LM-head graph already ran lowest-index argmax
                    // per row on device, so only B-1 int32 rows cross PCIe. Rows 0 is
                    // the anchor (not proposed); rows 1..B-1 are the draft tokens.
                    proposed_count = std::min<int64_t>(B - 1, s.draft_cap_limit);
                    if (!hip_ok(hipMemcpyAsync(draft_tokens, static_cast<const int32_t*>(s.d_draft_base_argmax) + 1,
                                               static_cast<size_t>(proposed_count) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H base argmax") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync base argmax")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H/sync base argmax failed");
                    }
                }
                out.spec_rounds += 1;
                out.spec_proposed += static_cast<int>(proposed_count);
                const auto t_mk1 = std::chrono::steady_clock::now();
                out.spec_markov_ms += std::chrono::duration<double, std::milli>(t_mk1 - t_dr1).count();

                const int64_t verify_n = proposed_count + 1;
                host_verify_tokens[0] = anchor_tok;
                for (int64_t i = 0; i < proposed_count; ++i) host_verify_tokens[static_cast<size_t>(i + 1)] = draft_tokens[static_cast<size_t>(i)];
                for (int64_t i = 0; i < verify_n; ++i) host_verify_pos[static_cast<size_t>(i)] = p + static_cast<int32_t>(i);
                if (s.d_emb_verify) {
                    if (!s.gather_embed_rows(host_verify_tokens, static_cast<size_t>(verify_n), s.h_emb_verify_pin, err) ||
                        !hip_ok(hipMemcpyAsync(s.d_emb_verify, s.h_emb_verify_pin,
                                               static_cast<size_t>(verify_n) * s.h_row_bytes,
                                               hipMemcpyHostToDevice, s.stream), "H2D verify_emb")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, err.empty() ? "H2D verify_emb failed" : err);
                    }
                } else if (!hip_ok(hipMemcpyAsync(s.d_verify_tok, host_verify_tokens,
                                                  static_cast<size_t>(verify_n) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D verify_tok")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "H2D verify_tok failed");
                }
                if (Status st = s.kv.prepare_explicit(host_verify_pos.data(), static_cast<int32_t>(verify_n),
                                                      p + static_cast<int32_t>(verify_n), s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                const bool vf_paged = (s.expert_tier && s.expert_tier->gpu_paging() &&
                                       static_cast<size_t>(proposed_count) < s.vf_gpu_paged.size() &&
                                       s.vf_gpu_paged[static_cast<size_t>(proposed_count)] != 0u);
                struct VerifyTierGuard {
                    ExpertTier* t = nullptr;
                    hipStream_t s = nullptr;
                    bool need_sync = false;
                    ~VerifyTierGuard() {
                        if (t) {
                            if (need_sync) (void)hipStreamSynchronize(s);
                            t->release_all_layers();
                        }
                    }
                } vtg{(s.expert_tier && s.expert_tier->active() && !vf_paged) ? s.expert_tier.get() : nullptr, s.stream, true};
                if (vf_paged) {
                    if (Status st = s.expert_tier->prepare_gpu_paging(s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                }
                if (s.use_lfm2_moe && s.lfm3_conv_backup_slab && s.lfm3_conv_slab && s.lfm3_conv_bytes > 0) {
                    if (!hip_ok(hipMemcpyAsync(s.lfm3_conv_backup_slab, s.lfm3_conv_slab, s.lfm3_conv_bytes,
                                               hipMemcpyDeviceToDevice, s.stream), "D2D lfm2 conv backup")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "LFM2 MoE conv state backup failed");
                    }
                }
                if (Status st = s.vf_execs[static_cast<size_t>(proposed_count)].run_async(
                        *s.vf_bs[static_cast<size_t>(proposed_count)], s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (!hip_ok(hipMemcpyAsync(s.d_verify_hidden_pad, s.d_verify_hidden,
                                           static_cast<size_t>(verify_n) * s.h_row_bytes,
                                           hipMemcpyDeviceToDevice, s.stream), "D2D verify hidden pad")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "D2D verify hidden pad failed");
                }
                if (Status st = s.vf_lm_exec.run_async(*s.vf_lm_b, s.stream); !st) { s.clear_prefix_cache_unlocked(); return st; }
                int64_t m = 0;
                int32_t bonus = 0;
                double bonus_lp = 0.0;
                std::vector<double> accepted_lps;
                if (!sampling_req) {
                    // Greedy verification: the LM-head graph already ran per-row argmax
                    // on device, so only verify_n int32 tokens cross PCIe.
                    int32_t* dst = s.h_verify_argmax ? s.h_verify_argmax : host_verify_argmax.data();
                    if (!hip_ok(hipMemcpyAsync(dst, s.d_verify_argmax,
                                               static_cast<size_t>(verify_n) * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H verify argmax") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync verify argmax")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H/sync verify argmax failed");
                    }
                    vtg.need_sync = false;
                    while (m < proposed_count) {
                        if (dst[static_cast<size_t>(m)] != draft_tokens[static_cast<size_t>(m)]) break;
                        ++m;
                    }
                    bonus = dst[static_cast<size_t>(m)];
                } else {
                    if (!hip_ok(hipMemcpyAsync(h_verify_logits.data(), s.d_verify_logits,
                                               static_cast<size_t>(verify_n) * static_cast<size_t>(V) * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, s.stream), "D2H verify logits") ||
                        !hip_ok(hipStreamSynchronize(s.stream), "sync verify logits")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2H/sync verify logits failed");
                    }
                    vtg.need_sync = false;
                    // Exact speculative rejection sampling (one-hot proposal q = delta(draft_tokens[m])).
                    // Accepts draft_tokens[m] with probability p(draft_tokens[m]), else resamples from p \ {d}.
                    accepted_lps.reserve(static_cast<size_t>(proposed_count));
                    const size_t base_hist_len = penalty_history.size();
                    while (m < proposed_count) {
                        bool acc = false;
                        SampleResult sr;
                        const uint16_t* row = h_verify_logits.data() + static_cast<size_t>(m) * static_cast<size_t>(V);
                        if (Status st = sampler.verify_draft_bf16(row, static_cast<size_t>(V),
                                                                  penalty_history.data(), penalty_history.size(),
                                                                  draft_tokens[static_cast<size_t>(m)], acc, sr); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        if (!acc) {
                            bonus = sr.token;
                            bonus_lp = sr.logprob;
                            break;
                        }
                        accepted_lps.push_back(sr.logprob);
                        penalty_history.push_back(draft_tokens[static_cast<size_t>(m)]);
                        ++m;
                    }
                    if (m == proposed_count) {
                        SampleResult sr;
                        const uint16_t* row = h_verify_logits.data() + static_cast<size_t>(m) * static_cast<size_t>(V);
                        if (Status st = sampler.sample_bf16(row, static_cast<size_t>(V),
                                                            penalty_history.data(), penalty_history.size(), sr); !st) {
                            s.clear_prefix_cache_unlocked();
                            return st;
                        }
                        bonus = sr.token;
                        bonus_lp = sr.logprob;
                    }
                    // Trim penalty_history back before re-committing below (bounded by max_new_tokens).
                    penalty_history.resize(base_hist_len);
                }
                out.spec_accepted += static_cast<int>(m);
                const auto t_vf1 = std::chrono::steady_clock::now();
                out.spec_verify_ms += std::chrono::duration<double, std::milli>(t_vf1 - t_mk1).count();
                if (s.adaptive_draft_cap && s.markov_chain_caps.size() > 1 && proposed_count > 0) {
                    if (m == proposed_count) {
                        ++full_streak;
                    } else {
                        full_streak = 0;
                        cur_cap = s.markov_chain_caps.front();
                    }
                    if (full_streak >= 2) {
                        cur_cap = s.markov_chain_caps.back();
                    }
                }
                const int64_t accepted_rows = m + 1;
                if (s.use_lfm2_moe && s.d_spec_count && s.dflash2_commit_b) {
                    int32_t acc_i32 = static_cast<int32_t>(accepted_rows);
                    if (s.h_spec_count_pin) {
                        *s.h_spec_count_pin = acc_i32;
                        if (!hip_ok(hipMemcpyAsync(s.d_spec_count, s.h_spec_count_pin, sizeof(int32_t),
                                                   hipMemcpyHostToDevice, s.stream), "H2D lfm2 conv accept count")) {
                            s.clear_prefix_cache_unlocked();
                            return Status::error(StatusCode::BackendError, "H2D LFM2 conv accept count failed");
                        }
                    } else if (!hip_ok(hipMemcpy(s.d_spec_count, &acc_i32, sizeof(int32_t),
                                                 hipMemcpyHostToDevice), "H2D lfm2 conv accept count sync")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "H2D LFM2 conv accept count failed");
                    }
                    if (Status st = s.dflash2_commit_exec.run(*s.dflash2_commit_b, s.stream); !st) {
                        s.clear_prefix_cache_unlocked();
                        return st;
                    }
                }
                const int64_t old_cur = s.draft_ctx_len;
                int64_t ctx_drop = 0, ctx_new_len = 0;
                s.compute_ctx_update(p, accepted_rows, ctx_drop, ctx_new_len, planned_pos, planned_slots);
                if (ctx_drop > 0 && !s.shift_draft_cache(ctx_drop, err)) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, err);
                }
                for (int64_t i = 0; i < s.verify_M; ++i) {
                    host_ctx_pos[static_cast<size_t>(i)] = (i < accepted_rows) ? planned_pos[static_cast<size_t>(i)] : 0;
                    host_ctx_append[static_cast<size_t>(i)] = (i < accepted_rows) ? planned_slots[static_cast<size_t>(i)] : -1;
                }
                if (!hip_ok(hipMemcpyAsync(s.d_ctx_pos_verify, host_ctx_pos,
                                           static_cast<size_t>(s.verify_M) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx_verify pos") ||
                    !hip_ok(hipMemcpyAsync(s.d_ctx_append_verify, host_ctx_append,
                                           static_cast<size_t>(s.verify_M) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream), "H2D ctx_verify append")) {
                    s.clear_prefix_cache_unlocked();
                    return Status::error(StatusCode::BackendError, "H2D ctx_verify failed");
                }
                if (Status st = s.ctx_verify_exec.run(*s.ctx_verify_b, s.stream); !st) {
                    s.clear_prefix_cache_unlocked();
                    return st;
                }
                if (s.dcfg.dflare) {
                    const size_t hb = static_cast<size_t>(s.dcfg.hidden_size) * sizeof(uint16_t);
                    const uint8_t* src = static_cast<const uint8_t*>(s.d_ctx_out_verify) +
                                         static_cast<size_t>(m) * hb;
                    if (!hip_ok(hipMemcpyAsync(s.d_dflare_ctx_row, src, hb, hipMemcpyDeviceToDevice, s.stream), "D2D dflare ctx verify")) {
                        s.clear_prefix_cache_unlocked();
                        return Status::error(StatusCode::BackendError, "D2D dflare ctx verify failed");
                    }
                }
                s.advance_draft_start(p, accepted_rows, old_cur, ctx_drop);
                s.draft_ctx_len = ctx_new_len;
                // Commit verified KV tokens [anchor_tok, draft_tokens[0..m-1]] into prefix cache tracker.
                s.cached_kv_tokens.push_back(anchor_tok);
                for (int64_t i = 0; i < m; ++i) s.cached_kv_tokens.push_back(draft_tokens[static_cast<size_t>(i)]);
                const auto t_ctx1 = std::chrono::steady_clock::now();
                out.spec_ctx_ms += std::chrono::duration<double, std::milli>(t_ctx1 - t_vf1).count();

                for (int64_t i = 0; i < m && static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens; ++i) {
                    penalty_history.push_back(draft_tokens[static_cast<size_t>(i)]);
                    const double lp = sampling_req ? accepted_lps[static_cast<size_t>(i)] : 0.0;
                    emit_tok(draft_tokens[static_cast<size_t>(i)], lp, stop_hit, cancelled);
                    if (stop_hit || cancelled) break;
                }
                if (!stop_hit && !cancelled && static_cast<int32_t>(out.generated_ids.size()) < req.max_new_tokens) {
                    penalty_history.push_back(bonus);
                    emit_tok(bonus, sampling_req ? bonus_lp : 0.0, stop_hit, cancelled);
                }
                p += static_cast<int32_t>(m + 1);
                anchor_tok = bonus;
                if (stop_hit || cancelled) break;
            }
        }
    }

    if (s.expert_tier && s.expert_tier->gpu_paging()) {
        (void)s.expert_tier->sync_gpu_to_policy(s.stream);
    }
    const auto t_dc1 = std::chrono::steady_clock::now();
    out.decode_ms = std::chrono::duration<double, std::milli>(t_dc1 - t_dc0).count();
    out.completion_tokens = out.generated_ids.size();
    out.finish_reason = cancelled ? FinishReason::Cancelled : (stop_hit ? FinishReason::Stop : FinishReason::Length);
    out.prefill_replays = s.use_chunked ? (s.pf_exec.hip_graph_replay_count() - pf_rep0) : 0u;
    out.decode_replays = run_sf ? (s.sf_exec.hip_graph_replay_count() - dc_rep0)
                                : (run_dory2_loop_draft ? (d2_vf_replays() - dc_rep0)
                                                        : (s.exec.hip_graph_replay_count() - dc_rep0));
    return Status::ok();
}

Status LoomEngine::profile(size_t prompt_len, ProfileReport& out) {
    out = ProfileReport{};
    std::lock_guard<std::mutex> lock(impl_->mu);
    Impl& s = *impl_;
    const auto section_enabled = [](const char* name) -> bool {
        const char* filt = std::getenv("LOOM_PROFILE_SECTIONS");
        if (!filt || !filt[0]) return true;
        const std::string fs(filt);
        const std::string ns(name);
        size_t s0 = 0;
        while (s0 <= fs.size()) {
            size_t s1 = fs.find(',', s0);
            if (s1 == std::string::npos) s1 = fs.size();
            const std::string tok = fs.substr(s0, s1 - s0);
            if (!tok.empty() && ns.find(tok) != std::string::npos) return true;
            s0 = s1 + 1;
        }
        return false;
    };
    if (s.use_chunked && s.use_inkling_lm_pf) {
        const bool have_prompt = !s.last_prompt_ids.empty();
        auto prep_lm_pf = [&](size_t M, uint32_t seed) -> Status {
            std::vector<int32_t> toks = make_profile_tokens(
                M, s.cfg.vocab_size, seed, have_prompt ? &s.last_prompt_ids : nullptr);
            if (s.h_embed_pin) {
                std::string gerr;
                if (!s.gather_embed_rows(toks.data(), M, s.h_emb_chunk_pin, gerr)) {
                    return Status::error(StatusCode::InvalidArg, gerr);
                }
                if (hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin, M * s.h_row_bytes,
                                   hipMemcpyHostToDevice, s.stream) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "profile H2D prefill emb failed");
                }
            } else if (hipMemcpyAsync(s.d_chunk_tok, toks.data(), M * sizeof(int32_t),
                                      hipMemcpyHostToDevice, s.stream) != hipSuccess) {
                return Status::error(StatusCode::BackendError, "profile H2D prefill tokens failed");
            }
            (void)s.kv.prepare_step(0, static_cast<int32_t>(M), static_cast<int32_t>(M), s.stream);
            return Status::ok();
        };
        if (!s.lm_pf_buckets.empty()) {
            auto& bk = s.lm_pf_buckets.back();
            if (section_enabled("prefill M=chunk")) {
                bk.body_exec.set_profile_ablate(true);
                if (Status st = prep_lm_pf(bk.m, 0x5eedu); !st) return st;
                std::vector<Executable::NodeProfile> bprof;
                double bwall_ms = 0.0;
                if (Status st = bk.body_exec.profile_nodes(*bk.body_bind, s.stream, 5, bprof, &bwall_ms); st) {
                    dump_profile_section("prefill body M=chunk", bprof, bwall_ms, out);
                }
                if (s.use_inkling_grp_stage) {
                    const uint32_t mi = 0u;
                    if (!bk.epi_pre_exec.empty()) {
                        std::vector<Executable::NodeProfile> preprof, postprof;
                        double prew = 0.0, postw = 0.0;
                        if (Status st = bk.epi_pre_exec[mi].profile_nodes(*bk.epi_pre_bind[mi], s.stream, 5, preprof, &prew); st) {
                            dump_profile_section("prefill epi_pre L20 M=chunk", preprof, prew, out);
                        }
                        if (Status st = bk.epi_post_exec[mi].profile_nodes(*bk.epi_post_bind[mi], s.stream, 5, postprof, &postw); st) {
                            dump_profile_section("prefill epi_post L20 M=chunk", postprof, postw, out);
                        }
                    }
                    // Time one group-staged MoE pass (DMA + w13 + quant_mid + w2 + reduce) in GDDR6.
                    const size_t H = static_cast<size_t>(s.cfg.hidden_size);
                    const size_t I = static_cast<size_t>(s.cfg.moe_intermediate_size);
                    const size_t TK = static_cast<size_t>(s.cfg.num_experts_per_tok);
                    const uint32_t E = s.cfg.num_experts;
                    const size_t m = bk.m, mp = m * TK;
                    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
                    void *pxq=nullptr, *pxs=nullptr, *psl=nullptr, *pof=nullptr, *ppt=nullptr;
                    if (hipMalloc(&pxq, a256(m * H)) == hipSuccess &&
                        hipMalloc(&pxs, a256(m * 4u)) == hipSuccess &&
                        hipMalloc(&psl, a256(mp * 4u)) == hipSuccess &&
                        hipMalloc(&pof, a256((E + 1u) * 4u)) == hipSuccess &&
                        hipMalloc(&ppt, a256(m * H * 2u)) == hipSuccess) {
                        uint8_t* wp = static_cast<uint8_t*>(s.d_lm_ws);
                        void* pmid = wp; wp += a256(mp * I * 2u);
                        void* pmq = wp; wp += a256(mp * I);
                        void* pms = wp; wp += a256(mp * 4u);
                        void* pmsum = wp; wp += a256(mp * 4u);
                        void* pxsum = wp;
                        (void)loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(
                            s.d_ep_mlp_in, pxq, pxs, pxsum, static_cast<int32_t>(m), static_cast<int32_t>(H), static_cast<int32_t>(H), 0, 0, s.stream);
                        (void)loom_aot_flydsl_moe_align_sort_int32_gfx1201_call(
                            s.d_ep_ids, psl, pof, static_cast<int32_t>(mp), static_cast<int32_t>(E), s.stream);
                        (void)hipStreamSynchronize(s.stream);
                        hipEvent_t e0, e1;
                        (void)hipEventCreate(&e0);
                        (void)hipEventCreate(&e1);
                        double t_dma = 0.0, t_dma_enq = 0.0;
                        float t_cmp = 0.0f;
                        const uint64_t dma_bytes_0 = s.expert_tier->stats().stage_bytes_h2d;
                        for (uint32_t eg = 0; eg < E; eg += s.inkling_grp_experts) {
                            const uint32_t ec = std::min<uint32_t>(s.inkling_grp_experts, E - eg);
                            void* gptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                            // Use wall-clock + stream sync for H2D DMA: hipEventElapsedTime on Windows ROCm
                            // does not bracket SDMA hipMemcpyAsync transfers accurately.
                            const auto td0 = std::chrono::steady_clock::now();
                            (void)s.expert_tier->stage_expert_group(mi, eg, ec, s.stream, gptrs, 4u);
                            const auto td_enq = std::chrono::steady_clock::now();
                            (void)hipStreamSynchronize(s.stream);
                            const auto td1 = std::chrono::steady_clock::now();
                            t_dma_enq += std::chrono::duration<double, std::milli>(td_enq - td0).count();
                            t_dma += std::chrono::duration<double, std::milli>(td1 - td0).count();
                            (void)hipMemsetAsync(pmid, 0, mp * I * 2u, s.stream);
                            (void)hipMemsetAsync(ppt, 0, m * H * 2u, s.stream);
                            (void)hipEventRecord(e0, s.stream);
                            (void)loom_aot_flydsl_inkling_moe_i8_w13_silu_wmma_bf16_gfx1201_call(
                                pxq, pxs, psl, static_cast<int32_t*>(pof) + eg, gptrs[0], gptrs[1], pmid,
                                static_cast<int32_t>(m), static_cast<int32_t>(TK), static_cast<int32_t>(ec),
                                static_cast<int32_t>(I), static_cast<int32_t>(H),
                                static_cast<float>(s.cfg.mlp_gate_softcap), static_cast<float>(s.cfg.mlp_up_softcap), s.stream);
                            (void)loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_gfx1201_call(
                                pmid, pmq, pms, pmsum, static_cast<int32_t>(mp), static_cast<int32_t>(I), static_cast<int32_t>(I), 0, 0, s.stream);
                            (void)loom_aot_flydsl_inkling_moe_i8_w2_acc_bf16_gfx1201_call(
                                pmq, pms, psl, s.d_ep_w, static_cast<int32_t*>(pof) + eg, gptrs[2], gptrs[3], ppt,
                                static_cast<int32_t>(m), static_cast<int32_t>(TK), static_cast<int32_t>(ec),
                                static_cast<int32_t>(H), static_cast<int32_t>(I), s.stream);
                            (void)hipEventRecord(e1, s.stream);
                            (void)hipEventSynchronize(e1);
                            float tc = 0.0f; (void)hipEventElapsedTime(&tc, e0, e1); t_cmp += tc;
                        }
                        const uint64_t dma_bytes = s.expert_tier->stats().stage_bytes_h2d - dma_bytes_0;
                        const double dma_gbps = (t_dma > 0.0) ? (static_cast<double>(dma_bytes) / 1e9) / (t_dma / 1000.0) : 0.0;
                        std::fprintf(stderr, "[profile epi L%u grp-moe M=%zu E_grp=%u] dma=%.3f ms (%.1f GB/s, enq=%.3f ms, %.1f MB) compute=%.3f ms\n",
                                     s.inkling_lm_split_layer + mi, m, s.inkling_grp_experts, t_dma,
                                     dma_gbps, t_dma_enq, static_cast<double>(dma_bytes) / 1e6, t_cmp);
                        (void)hipEventDestroy(e0);
                        (void)hipEventDestroy(e1);
                        s.expert_tier->invalidate_vram_cache();
                    }
                    if (pxq) (void)hipFree(pxq);
                    if (pxs) (void)hipFree(pxs);
                    if (psl) (void)hipFree(psl);
                    if (pof) (void)hipFree(pof);
                    if (ppt) (void)hipFree(ppt);
                } else {
                    for (uint32_t mi = 0; mi < static_cast<uint32_t>(bk.epi_exec.size()); ++mi) {
                        bk.epi_exec[mi].set_profile_ablate(true);
                        std::vector<Executable::NodeProfile> eprof;
                        double ewall_ms = 0.0;
                        if (Status st = bk.epi_exec[mi].profile_nodes(*bk.epi_bind[mi], s.stream, 5, eprof, &ewall_ms); st) {
                            char en[48];
                            std::snprintf(en, sizeof(en), "prefill epi L%u M=chunk", s.inkling_lm_split_layer + mi);
                            dump_profile_section(en, eprof, ewall_ms, out);
                        }
                    }
                }
            }
        }
    } else if (s.use_chunked) {
        s.pf_exec.set_profile_ablate(true);
        const bool have_prompt = !s.last_prompt_ids.empty();
        auto prep_prefill = [&](size_t M, uint32_t seed) -> Status {
            std::vector<int32_t> toks = make_profile_tokens(
                M, s.cfg.vocab_size, seed, have_prompt ? &s.last_prompt_ids : nullptr);
            if (s.h_embed_pin) {
                std::string gerr;
                if (!s.gather_embed_rows(toks.data(), M, s.h_emb_chunk_pin, gerr)) {
                    return Status::error(StatusCode::InvalidArg, gerr);
                }
                if (hipMemcpyAsync(s.d_emb_chunk, s.h_emb_chunk_pin, M * s.h_row_bytes,
                                   hipMemcpyHostToDevice, s.stream) != hipSuccess) {
                    return Status::error(StatusCode::BackendError, "profile H2D prefill emb failed");
                }
            } else if (hipMemcpyAsync(s.d_chunk_tok, toks.data(), M * sizeof(int32_t),
                                      hipMemcpyHostToDevice, s.stream) != hipSuccess) {
                return Status::error(StatusCode::BackendError, "profile H2D prefill tokens failed");
            }
            // Always profile a full M-token chunk (matches prep_lm_pf) so short and long
            // prompts report comparable SDPA and linear timings.
            return s.kv.prepare_step(0, static_cast<int32_t>(M), static_cast<int32_t>(M), s.stream);
        };
        if (section_enabled("prefill M=chunk")) {
            if (Status st = prep_prefill(s.chunk_size, 0x5eedu); !st) return st;
            std::vector<Executable::NodeProfile> pprof;
            double wall_ms = 0.0;
            if (Status st = s.pf_exec.profile_nodes(*s.pf_b, s.stream, 5, pprof, &wall_ms); st) {
                dump_profile_section("prefill M=chunk", pprof, wall_ms, out);
            }
        }
        for (auto& tp : s.pf_tails) {
            char tname[48];
            std::snprintf(tname, sizeof(tname), "prefill M=%u", tp.m);
            if (!section_enabled(tname)) continue;
            tp.exec.set_profile_ablate(true);
            if (Status st = prep_prefill(tp.m, 0x5eedu + tp.m); !st) return st;
            std::vector<Executable::NodeProfile> tprof;
            double twall_ms = 0.0;
            if (Status st = tp.exec.profile_nodes(*tp.bind, s.stream, 5, tprof, &twall_ms); st) {
                dump_profile_section(tname, tprof, twall_ms, out);
            }
        }
    }
    const char* explicit_prof_filter = std::getenv("LOOM_PROFILE_SECTIONS");
    const bool has_prof_filter = (explicit_prof_filter != nullptr && explicit_prof_filter[0] != '\0');
    // Under DFlash2, the M=1 graph uses m1_exact_attention (naive SDPA) and is unused by M=16 verify;
    // skip it by default unless explicitly requested via LOOM_PROFILE_SECTIONS.
    if ((!s.use_dflash2 || has_prof_filter) && section_enabled("decode M=1")) {
        std::vector<int32_t> dtok = make_profile_tokens(
            1, s.cfg.effective_vocab_size(), 0xdec0deu, s.last_prompt_ids.empty() ? nullptr : &s.last_prompt_ids);
        int32_t dval = dtok[0];
        if (!s.last_prompt_ids.empty()) dval = s.last_prompt_ids.back();
        if (s.h_embed_pin) {
            if (dval < 0 || static_cast<uint64_t>(dval) >= s.embed_vocab ||
                hipMemcpyAsync(s.d_emb_1,
                               static_cast<const uint8_t*>(s.h_embed_pin) +
                                   static_cast<size_t>(dval) * s.h_row_bytes,
                               s.h_row_bytes, hipMemcpyHostToDevice, s.stream) != hipSuccess) {
                return Status::error(StatusCode::BackendError, "profile H2D decode emb failed");
            }
        } else if (hipMemcpyAsync(s.d_tok, &dval, sizeof(int32_t), hipMemcpyHostToDevice, s.stream) != hipSuccess) {
            return Status::error(StatusCode::BackendError, "profile H2D decode token failed");
        }
        std::vector<Executable::NodeProfile> dprof;
        double dwall_ms = 0.0;
        (void)s.kv.prepare_step(static_cast<int32_t>(prompt_len), 1, 1, s.stream);
        s.exec.set_profile_ablate(true);
        if (Status st = s.exec.profile_nodes(*s.b, s.stream, 10, dprof, &dwall_ms); st) {
            dump_profile_section("decode M=1", dprof, dwall_ms, out);
        }
    }
    if (s.use_dory2_loop_draft) {
        const int32_t p = static_cast<int32_t>(prompt_len);
        const int32_t vn = static_cast<int32_t>(s.d2_verify_n);
        const int32_t prof_tok = s.last_prompt_ids.empty() ? 0 : s.last_prompt_ids.back();
        auto run_d2_prof = [&](const char* label, Executable& ex, Bindings& b) -> Status {
            if (!section_enabled(label)) return Status::ok();
            std::vector<Executable::NodeProfile> prof;
            double wall_ms = 0.0;
            ex.set_profile_ablate(true);
            if (Status st = ex.profile_nodes(b, s.stream, 5, prof, &wall_ms); !st) return st;
            dump_profile_section(label, prof, wall_ms, out);
            return Status::ok();
        };
        // Draft M=1 step (Full stage, emits input_h) at position prompt_len.
        if (section_enabled("dory2 draft M=1")) {
            if (s.h_embed_pin) {
                if (prof_tok >= 0 && static_cast<uint64_t>(prof_tok) < s.embed_vocab) {
                    (void)hipMemcpyAsync(s.d2_dft_emb_1,
                                         static_cast<const uint8_t*>(s.h_embed_pin) +
                                             static_cast<size_t>(prof_tok) * s.h_row_bytes,
                                         s.h_row_bytes, hipMemcpyHostToDevice, s.stream);
                }
            } else {
                (void)hipMemcpyAsync(s.d2_dft_tok, &prof_tok, sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
            }
            (void)s.dory2_draft_kv.prepare_step(p, 1, 1, s.stream);
            if (Status st = run_d2_prof("dory2 draft M=1", s.d2_dft_dec_exec, *s.d2_dft_dec_b); !st) return st;
        }
        // Draft M=2 RecAndOut catch-up graph (used after a fully-accepted round).
        if (section_enabled("dory2 draft M=2") && p >= 1) {
            if (s.d2_dft_ih_m2 && s.d2_dft_ih_1) {
                (void)hipMemcpyAsync(s.d2_dft_ih_m2, s.d2_dft_ih_1, s.h_row_bytes,
                                     hipMemcpyDeviceToDevice, s.stream);
                (void)hipMemcpyAsync(static_cast<uint8_t*>(s.d2_dft_ih_m2) + s.h_row_bytes,
                                     s.d2_dft_ih_1, s.h_row_bytes, hipMemcpyDeviceToDevice, s.stream);
            }
            (void)s.dory2_draft_kv.prepare_step(p - 1, 2, 2, s.stream);
            if (Status st = run_d2_prof("dory2 draft M=2", s.d2_dft_ro_m2_exec, *s.d2_dft_ro_m2_b); !st) return st;
        }
        // Target M=vn RecAndOut verify graph (input_h rows staged from draft's M=1 output).
        if (section_enabled("dory2 verify") && p + vn <= static_cast<int32_t>(s.kv_seq_cap)) {
            if (s.d2_dft_ih_buf && s.d2_dft_ih_1) {
                for (int32_t i = 0; i < vn; ++i) {
                    (void)hipMemcpyAsync(static_cast<uint8_t*>(s.d2_dft_ih_buf) +
                                             static_cast<size_t>(i) * s.h_row_bytes,
                                         s.d2_dft_ih_1, s.h_row_bytes, hipMemcpyDeviceToDevice, s.stream);
                }
            }
            (void)s.kv.prepare_step(p, vn, vn, s.stream);
            char vlabel[64];
            std::snprintf(vlabel, sizeof(vlabel), "dory2 verify M=%d", vn);
            if (Status st = run_d2_prof(vlabel, s.d2_vf_execs[static_cast<size_t>(vn)],
                                        *s.d2_vf_bs[static_cast<size_t>(vn)]); !st) return st;
        }
    }
    if (s.use_sf && (section_enabled("single-forward mixed M") ||
                     section_enabled("single-forward draft head") ||
                     section_enabled("single-forward markov"))) {
        const int64_t M = s.sf_M;
        const int32_t prof_anchor = 0;
        std::vector<int32_t> vtok = make_profile_tokens(static_cast<size_t>(s.sf_verify_rows), s.cfg.vocab_size, 0x5f00du);
        std::vector<int32_t> tok(static_cast<size_t>(M), static_cast<int32_t>(s.sfcfg.mask_token_id));
        for (int64_t i = 0; i < s.sf_verify_rows; ++i) tok[static_cast<size_t>(i)] = vtok[static_cast<size_t>(i)];
        std::vector<int32_t> pos(static_cast<size_t>(M), 0);
        std::vector<int32_t> kvpos(static_cast<size_t>(M), -1);
        for (int64_t i = 0; i < s.sf_verify_rows; ++i) {
            pos[static_cast<size_t>(i)] = prof_anchor + static_cast<int32_t>(i);
            kvpos[static_cast<size_t>(i)] = prof_anchor + static_cast<int32_t>(i);
        }
        for (int64_t c = 0; c < s.sf_canvas_rows; ++c) {
            pos[static_cast<size_t>(s.sf_verify_rows + c)] = prof_anchor + static_cast<int32_t>(1 + c);
        }
        if (s.d_emb_sf) {
            std::string gerr;
            if (s.gather_embed_rows(tok.data(), static_cast<size_t>(M), s.h_emb_sf_pin, gerr)) {
                (void)hipMemcpyAsync(s.d_emb_sf, s.h_emb_sf_pin, static_cast<size_t>(M) * s.h_row_bytes,
                                     hipMemcpyHostToDevice, s.stream);
            }
        } else {
            (void)hipMemcpyAsync(s.d_sf_tok, tok.data(), static_cast<size_t>(M) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        }
        (void)hipMemcpyAsync(s.d_sf_pos, pos.data(), static_cast<size_t>(M) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_sf_kvpos, kvpos.data(), static_cast<size_t>(M) * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)s.kv.prepare_explicit(kvpos.data(), static_cast<int32_t>(M), static_cast<int32_t>(s.sf_verify_rows), s.stream);
        if (section_enabled("single-forward mixed M")) {
            std::vector<Executable::NodeProfile> sfprof;
            double sfwall_ms = 0.0;
            s.sf_exec.set_profile_ablate(true);
            if (Status st = s.sf_exec.profile_nodes(*s.sf_b, s.stream, 5, sfprof, &sfwall_ms); st) {
                dump_profile_section("single-forward mixed M", sfprof, sfwall_ms, out);
            }
        }
        if (section_enabled("single-forward draft head")) {
            std::vector<Executable::NodeProfile> dhprof;
            double dhwall_ms = 0.0;
            if (Status st = s.sf_draft_head_exec.profile_nodes(*s.sf_draft_head_b, s.stream, 5, dhprof, &dhwall_ms); st) {
                dump_profile_section("single-forward draft head", dhprof, dhwall_ms, out);
            }
        }
        if (section_enabled("single-forward markov")) {
            std::vector<Executable::NodeProfile> mkprof;
            double mkwall_ms = 0.0;
            if (Status st = s.sf_markov_exec.profile_nodes(*s.sf_markov_b, s.stream, 5, mkprof, &mkwall_ms); st) {
                dump_profile_section("single-forward markov", mkprof, mkwall_ms, out);
            }
        }
    }
    if (s.use_dflash2) {
        std::vector<int32_t> btok = make_profile_tokens(static_cast<size_t>(s.draft_B), s.cfg.vocab_size, 0xb10c);
        std::vector<int32_t> bpos(static_cast<size_t>(s.draft_B), 0);
        for (int64_t i = 0; i < s.draft_B; ++i) bpos[static_cast<size_t>(i)] = static_cast<int32_t>(prompt_len) + static_cast<int32_t>(i);
        int32_t bseq = static_cast<int32_t>(prompt_len) + static_cast<int32_t>(s.draft_B);
        int32_t anc = btok[0];
        std::vector<int32_t> tpar(static_cast<size_t>(s.draft_B), 0), tdep(static_cast<size_t>(s.draft_B), 0), tanc(static_cast<size_t>(s.draft_B), 1);
        tpar[0] = -1;
        for (int64_t i = 1; i < s.draft_B; ++i) {
            tpar[static_cast<size_t>(i)] = static_cast<int32_t>(i - 1);
            tdep[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            tanc[static_cast<size_t>(i)] = (1 << (i + 1)) - 1;
        }
        (void)hipMemcpyAsync(s.d_block_tok, btok.data(), btok.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_block_pos, bpos.data(), bpos.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_block_seq, &bseq, sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_prev_id, &anc, sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_tree_tokens, btok.data(), btok.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_tree_parent, tpar.data(), tpar.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_tree_depth, tdep.data(), tdep.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_tree_anc, tanc.data(), tanc.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_tree_path, tdep.data(), tdep.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)hipMemcpyAsync(s.d_ctx_pos_verify, bpos.data(), bpos.size() * sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        int32_t cnt = 4;
        (void)hipMemcpyAsync(s.d_spec_count, &cnt, sizeof(int32_t), hipMemcpyHostToDevice, s.stream);
        (void)s.kv.prepare_explicit(bpos.data(), static_cast<int32_t>(s.draft_B), bseq, s.stream);
        auto run_prof = [&](const char* label, Executable& ex, Bindings& b, bool ablate) {
            if (!section_enabled(label)) return;
            std::vector<Executable::NodeProfile> prof;
            double wall_ms = 0.0;
            ex.set_profile_ablate(ablate);
            if (Status st = ex.profile_nodes(b, s.stream, 10, prof, &wall_ms); st) {
                dump_profile_section(label, prof, wall_ms, out);
            }
        };
        run_prof("draft block", s.dflash2_block_exec, *s.dflash2_block_b, false);
        run_prof("dflash2 head", s.dflash2_head_exec, *s.dflash2_head_b, false);
        run_prof("target verify", s.dflash2_verify_exec, *s.dflash2_verify_b, true);
        run_prof("dflash2 verify lm", s.dflash2_verify_lm_exec, *s.dflash2_verify_lm_b, false);
        run_prof("dflash2 ctx", s.dflash2_ctx_verify_exec, *s.dflash2_ctx_verify_b, false);
        if (s.dflash2_commit_b) run_prof("dflash2 commit", s.dflash2_commit_exec, *s.dflash2_commit_b, false);
        if (s.dflash2_compact_b) run_prof("dflash2 compact", s.dflash2_compact_exec, *s.dflash2_compact_b, false);
    } else if (s.use_draft) {
        if (section_enabled("draft block")) {
            if (s.d_emb_block) {
                std::vector<int32_t> btok = make_profile_tokens(static_cast<size_t>(s.draft_B), s.cfg.vocab_size, 0xb10c);
                std::string gerr;
                if (s.gather_embed_rows(btok.data(), static_cast<size_t>(s.draft_B), s.h_emb_block_pin, gerr)) {
                    (void)hipMemcpyAsync(s.d_emb_block, s.h_emb_block_pin,
                                         static_cast<size_t>(s.draft_B) * s.h_row_bytes,
                                         hipMemcpyHostToDevice, s.stream);
                }
            }
            std::vector<Executable::NodeProfile> bprof;
            double bwall_ms = 0.0;
            if (Status st = s.block_exec.profile_nodes(*s.block_b, s.stream, 5, bprof, &bwall_ms); st) {
                dump_profile_section("draft block", bprof, bwall_ms, out);
            }
        }
        if (section_enabled("target verify")) {
            std::vector<Executable::NodeProfile> vprof;
            size_t vidx = s.vf_execs.size() - 1;
            if (const char* vm = std::getenv("LOOM_PROFILE_VERIFY_M"); vm && vm[0]) {
                const long m = std::strtol(vm, nullptr, 10);
                if (m >= 1 && static_cast<size_t>(m) <= s.vf_execs.size()) vidx = static_cast<size_t>(m - 1);
            }
            if (s.d_emb_verify) {
                std::vector<int32_t> vtok = make_profile_tokens(vidx + 1u, s.cfg.vocab_size, 0x9e1f);
                std::string gerr;
                if (s.gather_embed_rows(vtok.data(), vidx + 1u, s.h_emb_verify_pin, gerr)) {
                    (void)hipMemcpyAsync(s.d_emb_verify, s.h_emb_verify_pin,
                                         (vidx + 1u) * s.h_row_bytes,
                                         hipMemcpyHostToDevice, s.stream);
                }
            }
            std::fprintf(stderr, "[profile] target verify graph M=%zu\n", vidx + 1);
            s.vf_execs[vidx].set_profile_ablate(true);
            double vwall_ms = 0.0;
            if (Status st = s.vf_execs[vidx].profile_nodes(*s.vf_bs[vidx], s.stream, 5, vprof, &vwall_ms); st) {
                dump_profile_section("target verify", vprof, vwall_ms, out);
            }
        }
    }
    s.clear_prefix_cache_unlocked();
    return Status::ok();
}

const ModelConfig& LoomEngine::model_config() const { return impl_->cfg; }
bool LoomEngine::has_tokenizer() const { return impl_->have_tokenizer; }
const Tokenizer& LoomEngine::tokenizer() const { return impl_->tokenizer; }
const std::string& LoomEngine::chat_template() const { return impl_->chat_template; }
bool LoomEngine::has_draft() const { return impl_->use_draft || impl_->use_sf || impl_->use_dory2_loop_draft; }
const DraftInfo& LoomEngine::draft_info() const { return impl_->draft_info; }
bool LoomEngine::is_loom_container() const { return impl_->loom_weights != nullptr; }
size_t LoomEngine::tensor_count() const { return impl_->weights ? impl_->weights->tensor_count() : 0u; }
size_t LoomEngine::weight_vram_bytes() const { return impl_->weights ? impl_->weights->vram_bytes() : 0u; }
size_t LoomEngine::kv_vram_bytes() const { return impl_->kv.memory_bytes() + impl_->inkling_kv_bytes + impl_->inkling_conv_bytes; }
double LoomEngine::load_ms() const { return impl_->load_ms; }
uint32_t LoomEngine::max_seq() const { return impl_->eng_cfg.max_seq; }
uint32_t LoomEngine::chunk_size() const { return impl_->chunk_size; }
int LoomEngine::device_index() const { return impl_->dev_idx; }
const std::string& LoomEngine::device_name() const { return impl_->dev_name; }
const std::string& LoomEngine::device_arch() const { return impl_->dev_arch; }
const std::string& LoomEngine::vision_summary() const { return impl_->vision_summary; }
bool LoomEngine::has_vision() const { return impl_->has_vision; }
const std::string& LoomEngine::audio_summary() const { return impl_->audio_summary; }
bool LoomEngine::has_audio() const { return impl_->has_audio; }
size_t LoomEngine::decode_node_count() const { return impl_->exec.node_count(); }
size_t LoomEngine::decode_arena_bytes() const { return impl_->exec.arena_bytes(); }
size_t LoomEngine::decode_workspace_bytes() const { return impl_->exec.workspace_bytes(); }
bool LoomEngine::decode_hip_graph_eligible() const { return impl_->exec.hip_graph_eligible(); }
size_t LoomEngine::verify_node_count() const { return impl_->vf_execs.empty() ? 0u : impl_->vf_execs.back().node_count(); }
size_t LoomEngine::verify_arena_bytes() const { return impl_->vf_execs.empty() ? 0u : impl_->vf_execs.back().arena_bytes(); }
size_t LoomEngine::verify_workspace_bytes() const { return impl_->vf_execs.empty() ? 0u : impl_->vf_execs.back().workspace_bytes(); }
size_t LoomEngine::block_node_count() const { return impl_->use_draft ? impl_->block_exec.node_count() : 0u; }
size_t LoomEngine::block_arena_bytes() const { return impl_->use_draft ? impl_->block_exec.arena_bytes() : 0u; }
size_t LoomEngine::block_workspace_bytes() const { return impl_->use_draft ? impl_->block_exec.workspace_bytes() : 0u; }
bool LoomEngine::has_expert_tier() const { return impl_->expert_tier && impl_->expert_tier->active(); }
std::string LoomEngine::expert_tier_summary() const {
    if (!impl_->expert_tier || !impl_->expert_tier->active()) return {};
    const ExpertTierStats st = impl_->expert_tier->stats();
    const double hit_pct = st.lookups > 0 ? (100.0 * static_cast<double>(st.hits) / static_cast<double>(st.lookups)) : 0.0;
    const double h2d_mb = static_cast<double>(st.bytes_h2d) / 1e6;
    const double stage_h2d_mb = static_cast<double>(st.stage_bytes_h2d) / 1e6;
    const double vf_d2d_mb = static_cast<double>(st.verify_d2d_bytes) / 1e6;
    const double pref_h2d_mb = static_cast<double>(st.pref_h2d_bytes) / 1e6;
    const double pref_prec = st.pref_issued > 0 ? (100.0 * static_cast<double>(st.pref_hits) / static_cast<double>(st.pref_issued)) : 0.0;
    char buf[704];
    std::snprintf(buf, sizeof(buf),
                  "[expert_tier] slots=%u/%u (perm=%u scratch=%u) gpu_page=%d hit=%.1f%% (%llu/%llu dup=%llu) "
                  "miss=%llu (promo=%llu scratch=%llu evict=%llu) h2d=%.1fMB (enq=%.1fms) "
                  "pf_stage=%llu (%.1fMB enq=%.1fms) vf_sparse=%llu (hit=%llu miss=%llu max_u=%u d2d=%.1fMB) "
                  "les=%llu/%llu (%.1f%%, %.1fMB, cap=%s%u/%u bw=%.1fGB/s sh=%.2fms) "
                  "cache=%.1fMiB stage=%.1fMiB host=%.1fMiB",
                  st.n_total, st.n_experts, st.n_perm, st.n_scratch, st.gpu_paging ? 1 : 0, hit_pct,
                  static_cast<unsigned long long>(st.hits),
                  static_cast<unsigned long long>(st.lookups),
                  static_cast<unsigned long long>(st.gpu_dup_reuses),
                  static_cast<unsigned long long>(st.cold_misses),
                  static_cast<unsigned long long>(st.promotions),
                  static_cast<unsigned long long>(st.scratch_stages),
                  static_cast<unsigned long long>(st.evictions),
                  h2d_mb, st.dma_enqueue_ms,
                  static_cast<unsigned long long>(st.full_stage_calls), stage_h2d_mb, st.full_stage_enqueue_ms,
                  static_cast<unsigned long long>(st.verify_calls),
                  static_cast<unsigned long long>(st.verify_hits),
                  static_cast<unsigned long long>(st.verify_misses),
                  st.max_verify_unique,
                  vf_d2d_mb,
                  static_cast<unsigned long long>(st.pref_hits),
                  static_cast<unsigned long long>(st.pref_issued),
                  pref_prec, pref_h2d_mb,
                  st.les_auto_tune ? "auto:" : "",
                  st.les_active_cap, st.les_cap_ceiling, st.bw_h2d_gbps, st.est_shadow_ms,
                  static_cast<double>(st.cache_vram_bytes) / (1024.0 * 1024.0),
                  static_cast<double>(st.stage_vram_bytes) / (1024.0 * 1024.0),
                  static_cast<double>(st.host_pinned_bytes) / (1024.0 * 1024.0));
    std::string out(buf);
    if (st.cpu_miss) {
        char cbuf[256];
        const double avg_ms = st.cpu_miss_experts > 0
            ? (st.cpu_miss_ms / static_cast<double>(st.cpu_miss_experts)) : 0.0;
        std::snprintf(cbuf, sizeof(cbuf),
                      " | cpu_miss=%llu exp (%llu hits, %llu calls, %.2fms total, %.3fms/exp)",
                      static_cast<unsigned long long>(st.cpu_miss_experts),
                      static_cast<unsigned long long>(st.cpu_miss_hits),
                      static_cast<unsigned long long>(st.cpu_miss_calls),
                      st.cpu_miss_ms, avg_ms);
        out += cbuf;
    }
    return out;
}

bool maybe_reexec_single_hip_device(const EngineConfig& cfg, int& out_exit_code) {
    out_exit_code = 0;
#if defined(_WIN32)
    if (cfg.expert_cache_gb <= 0.0) return false;
    if (const char* hvd = std::getenv("HIP_VISIBLE_DEVICES"); hvd && hvd[0] != '\0') return false;
    if (const char* re = std::getenv("LOOM_GPU_REEXEC"); re && re[0] != '\0') return false;
    if (const char* dis = std::getenv("LOOM_DISABLE_GPU_ISOLATE"); dis && std::strcmp(dis, "1") == 0) return false;

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 1) return false;

    std::string dev_name, dev_arch;
    const int dev_idx = select_hip_device(cfg.target_arch, cfg.device_index, dev_name, dev_arch);
    if (dev_idx < 0 || dev_idx >= count) return false;

    std::wstring exe_path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, exe_path.data(), static_cast<DWORD>(exe_path.size()));
        if (n == 0) return false;
        if (n < exe_path.size()) {
            exe_path.resize(n);
            break;
        }
        if (exe_path.size() >= 32768u) return false;
        exe_path.resize(exe_path.size() * 2u);
    }

    const wchar_t* raw_cmd = GetCommandLineW();
    if (!raw_cmd) return false;
    std::wstring cmdline(raw_cmd);
    const std::wstring idx_w = std::to_wstring(dev_idx);

    std::fprintf(stderr,
                 "[loom] %d HIP devices visible on Windows; re-launching with HIP_VISIBLE_DEVICES=%d (%s) "
                 "to avoid ROCm WDDM dual-adapter pinned-RAM TDR\n",
                 count, dev_idx, dev_arch.empty() ? dev_name.c_str() : dev_arch.c_str());
    std::fflush(stderr);

    if (!SetEnvironmentVariableW(L"HIP_VISIBLE_DEVICES", idx_w.c_str()) ||
        !SetEnvironmentVariableW(L"LOOM_GPU_REEXEC", L"1")) {
        (void)SetEnvironmentVariableW(L"HIP_VISIBLE_DEVICES", nullptr);
        (void)SetEnvironmentVariableW(L"LOOM_GPU_REEXEC", nullptr);
        return false;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe_path.c_str(), cmdline.data(), nullptr, nullptr, TRUE,
                        0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "[loom] warning: single-GPU re-launch failed (win32=%lu); continuing in-process\n",
                     static_cast<unsigned long>(GetLastError()));
        (void)SetEnvironmentVariableW(L"HIP_VISIBLE_DEVICES", nullptr);
        (void)SetEnvironmentVariableW(L"LOOM_GPU_REEXEC", nullptr);
        return false;
    }

    HANDLE hJob = CreateJobObjectW(nullptr, nullptr);
    if (hJob) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli)) ||
            !AssignProcessToJobObject(hJob, pi.hProcess)) {
            CloseHandle(hJob);
            hJob = nullptr;
        }
    }

    (void)SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    (void)GetExitCodeProcess(pi.hProcess, &exit_code);
    (void)SetConsoleCtrlHandler(nullptr, FALSE);

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (hJob) CloseHandle(hJob);

    out_exit_code = static_cast<int>(exit_code);
    return true;
#else
    (void)cfg;
    return false;
#endif
}

} // namespace loom
