#!/usr/bin/env python3
"""Manifest-driven FlyDSL AOT compiler for Loom.

Compiles each kernel entry in kernels/flydsl/manifest.json into native
<id>.obj + <id>.h + <id>.meta.json using flyc.compile(...).export_to_c(...),
with content-hash caching so unchanged kernels are skipped on rebuild, and
emits register_kernels_<arch>.hpp/.cpp to wire them into loom::KernelRegistry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List


_DTYPE_CPP = {
    "fp32": "DType::FP32",
    "fp16": "DType::FP16",
    "bf16": "DType::BF16",
    "int8": "DType::INT8",
    "int32": "DType::INT32",
}


def _sha256_files(paths: List[Path], extra: str) -> str:
    h = hashlib.sha256()
    h.update(extra.encode("utf-8"))
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def _emit_wrapper_cpp(entry: Dict[str, Any], arch: str) -> str:
    kid = entry["id"]
    sym = f"loom_aot_{kid}_{arch}"
    abi = entry["abi_kind"]

    if abi == "eltwise_unary_n":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    size_t n = 0;
    if (Status st = ctx.inputs[0].numel(n); !st) return st;
    if (n == 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], static_cast<int32_t>(n), ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "eltwise_binary_n":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    size_t n = 0;
    if (Status st = ctx.inputs[0].numel(n); !st) return st;
    if (n == 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], static_cast<int32_t>(n), ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "rmsnorm_2d":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    size_t total = 0;
    if (Status st = xd.numel(total); !st) return st;
    if (total == 0) return Status::ok();
    const int32_t cols = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    const int32_t rows = static_cast<int32_t>(total / static_cast<size_t>(cols));
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], rows, cols, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "linear_2d":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[1];
    if (!ctx.attrs->get_bool("trans_b", true)) {{
        return Status::error(StatusCode::Unsupported, "{kid} requires trans_b=true");
    }}
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    if (M == 0 || N == 0 || K == 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[ctx.num_inputs], M, N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "rope_3d":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t interleaved = ctx.attrs->get_bool("interleaved", false) ? 1 : 0;
    if (M == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        M, HQ, HKV, D, interleaved, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "sdpa_gqa":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t KV = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(D)));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    if (M == 0 || KV == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs],
        M, KV, HQ, HKV, D, scale, causal, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "kv_append":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& kn = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(kn.dims[0]);
    const int32_t KV_CAP = static_cast<int32_t>(kc.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kc.dims[1]);
    const int32_t D = static_cast<int32_t>(kc.dims[2]);
    if (M == 0 || KV_CAP == 0 || HKV == 0 || D == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4],
        M, KV_CAP, HKV, D, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "embedding":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& wd = ctx.inputs[0];
    const TensorDesc& idd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t V = static_cast<int32_t>(wd.dims[0]);
    const int32_t H = static_cast<int32_t>(wd.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[ctx.num_inputs], M, V, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "rope_kv_append":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[6];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t KV_CAP = static_cast<int32_t>(kc.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kc.dims[1]);
    const int32_t interleaved = ctx.attrs->get_bool("interleaved", false) ? 1 : 0;
    if (M == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[ctx.num_inputs],
        M, HQ, HKV, D, KV_CAP, interleaved, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "rope_kv_append_i8":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[6];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kc.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kc.dims[0]);
    if (M == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        bufs[6], bufs[7], bufs[8], bufs[9], bufs[ctx.num_inputs],
        M, HQ, HKV, KV_CAP, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "internal_only":
        return f"""
static void init_{kid}() {{
    (void){sym}__module_init();
    (void){sym}__module_load(-1);
}}
static void unload_{kid}() {{
    (void){sym}__module_unload();
}}
"""
    else:
        raise ValueError(f"Unsupported abi_kind: {abi}")

    hooks = f"""
static void init_{kid}() {{
    (void){sym}__module_init();
    (void){sym}__module_load(-1);
}}
static void unload_{kid}() {{
    (void){sym}__module_unload();
}}
"""
    return hooks + body


def _emit_kv_i8_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    if (
        "flydsl_loom_decode_i8_splitk_bf16" in entry_ids
        and "flydsl_loom_decode_combine_bf16" in entry_ids
    ):
        sk_sym = f"loom_aot_flydsl_loom_decode_i8_splitk_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_combine_bf16_{arch}"
        parts.append(f"""
static int32_t loom_decode_i8_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 32) return 1;
    if (kv_cap <= 256) return 8;
    if (kv_cap <= 1024) return 16;
    if (kv_cap <= 4096) return 32;
    if (kv_cap <= 16384) return 64;
    return 128;
}}

static void init_loom_decode_i8_pair_bf16() {{
    init_flydsl_loom_decode_i8_splitk_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_loom_decode_i8_pair_bf16() {{
    unload_flydsl_loom_decode_i8_splitk_bf16();
    unload_flydsl_loom_decode_combine_bf16();
}}

static Status launch_loom_decode_i8_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(D)));
    const int32_t num_splits = loom_decode_i8_pick_splits(KV_CAP);

    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0];
    if (ctx.num_inputs == 6 && ctx.inputs[5].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[5];
    }}

    void* out_ptr = bufs[ctx.num_inputs];
    float* ws = static_cast<float*>(ctx.workspace);
    const size_t acc_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(HQ) * 128u;
    const size_t ml_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(HQ);
    const size_t need_bytes = (acc_elems + 2u * ml_elems) * sizeof(float);
    if (num_splits > 1 && (!ws || ctx.workspace_bytes < need_bytes)) {{
        return Status::error(StatusCode::OutOfMemory, "loom_decode_i8 workspace too small");
    }}
    void* p_acc = ws ? static_cast<void*>(ws) : out_ptr;
    void* p_m = ws ? static_cast<void*>(ws + acc_elems) : out_ptr;
    void* p_l = ws ? static_cast<void*>(ws + acc_elems + ml_elems) : out_ptr;

    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
        KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_decode_i8 splitk failed (rc=" + std::to_string(rc) + ")");
    }}
    if (num_splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, HQ, num_splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "loom_decode_i8 combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    if {
        "flydsl_loom_prefill_kv_stats_i8_bf16",
        "flydsl_loom_prefill_kv_pack_i8_bf16",
        "flydsl_loom_prefill_i8_bf16",
    }.issubset(entry_ids):
        st_sym = f"loom_aot_flydsl_loom_prefill_kv_stats_i8_bf16_{arch}"
        pk_sym = f"loom_aot_flydsl_loom_prefill_kv_pack_i8_bf16_{arch}"
        at_sym = f"loom_aot_flydsl_loom_prefill_i8_bf16_{arch}"
        parts.append(f"""
static void init_loom_prefill_i8_kv_i8_pair_bf16() {{
    init_flydsl_loom_prefill_kv_stats_i8_bf16();
    init_flydsl_loom_prefill_kv_pack_i8_bf16();
    init_flydsl_loom_prefill_i8_bf16();
}}

static void unload_loom_prefill_i8_kv_i8_pair_bf16() {{
    unload_flydsl_loom_prefill_kv_stats_i8_bf16();
    unload_flydsl_loom_prefill_kv_pack_i8_bf16();
    unload_flydsl_loom_prefill_i8_bf16();
}}

static Status launch_loom_prefill_i8_kv_i8_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t KV = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV == 0) return Status::ok();

    const int32_t s_pad = ((KV + 63) / 64) * 64;
    const size_t nb = static_cast<size_t>(s_pad / 64);
    const size_t h = static_cast<size_t>(HKV);
    const size_t need = loom_prefill_i8_workspace_bytes(KV, HKV);
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "loom_prefill_i8_kv_i8 workspace too small");
    }}

    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    size_t off = 0;
    void* k_amax_part = base + off; off += loom_align256(16u * h * 128u * sizeof(float));
    void* v_amax_part = base + off; off += loom_align256(16u * h * 128u * sizeof(float));
    void* k_ch_scale  = base + off; off += loom_align256(h * 128u * sizeof(float));
    void* v_scale     = base + off; off += loom_align256(h * 128u * sizeof(float));
    void* k_scale     = base + off; off += loom_align256(h * nb * 4u * sizeof(float));
    void* k_packed    = base + off; off += loom_align256(h * static_cast<size_t>(s_pad) * 32u * sizeof(int32_t));
    void* v_packed    = base + off;

    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(D)));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t n_q_tiles = (M * 8 + 127) / 128;
    const int32_t swizzle = loom_prefill_choose_swizzle(s_pad, HKV, n_q_tiles);
    const float sm_scale_log2 = scale * 1.4426950408889634f;

    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0];
    if (ctx.num_inputs == 6 && ctx.inputs[5].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[5];
    }}

    int32_t rc = {st_sym}_call(bufs[1], bufs[2], bufs[3], bufs[4], k_amax_part, v_amax_part, seq_len_ptr, KV, HKV, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 kv_stats_i8 failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {pk_sym}_call(
        bufs[1], bufs[2], bufs[3], bufs[4], k_amax_part, v_amax_part,
        k_ch_scale, v_scale, k_scale, k_packed, v_packed,
        seq_len_ptr, KV, HKV, s_pad, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 kv_pack_i8 failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {at_sym}_call(
        bufs[0], k_packed, k_scale, k_ch_scale, v_packed, v_scale, bufs[ctx.num_inputs], seq_len_ptr,
        M, KV, s_pad, HQ, HKV, causal, n_q_tiles, swizzle, sm_scale_log2, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 attn (kv_i8) failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    return "\n".join(parts)


def _emit_kv_i8_reg(entry_ids: set, arch: str) -> str:
    parts = []
    if (
        "flydsl_loom_decode_i8_splitk_bf16" in entry_ids
        and "flydsl_loom_decode_combine_bf16" in entry_ids
    ):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_loom_decode_i8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 250;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 5 && q.inputs->size() != 6) || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::INT8) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[0] != 1 || qd.dims[2] != 128) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 8) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = loom_decode_i8_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_loom_decode_i8_pair_bf16;
        ke.init_module = init_loom_decode_i8_pair_bf16;
        ke.unload_module = unload_loom_decode_i8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if {
        "flydsl_loom_prefill_kv_stats_i8_bf16",
        "flydsl_loom_prefill_kv_pack_i8_bf16",
        "flydsl_loom_prefill_i8_bf16",
    }.issubset(entry_ids):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_loom_prefill_i8_kv_i8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 240;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 5 && q.inputs->size() != 6) || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::INT8) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128 || qd.dims[0] < 16) return false;
            if (kd.dims[0] < 1 || kd.dims[0] > 65536 || qd.dims[0] > kd.dims[0]) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && (hq / hkv) == 8;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            return loom_prefill_i8_workspace_bytes(
                static_cast<int32_t>((*q.inputs)[1].dims[0]),
                static_cast<int32_t>((*q.inputs)[1].dims[1]));
        }};
        ke.launch = launch_loom_prefill_i8_kv_i8_pair_bf16;
        ke.init_module = init_loom_prefill_i8_kv_i8_pair_bf16;
        ke.unload_module = unload_loom_prefill_i8_kv_i8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    return "\n".join(parts)


def _emit_registration(entries: List[Dict[str, Any]], arch: str, out_dir: Path) -> None:
    hpp = out_dir / f"register_kernels_{arch}.hpp"
    cpp = out_dir / f"register_kernels_{arch}.cpp"

    hpp_text = f"""#pragma once

#include "loom/opset.hpp"
#include "loom/registry.hpp"

namespace loom {{

Status register_flydsl_kernels_{arch}(const OpsetRegistry& opset, KernelRegistry& kernels);

}} // namespace loom
"""
    hpp.write_text(hpp_text, encoding="utf-8")

    includes = [
        f'#include "register_kernels_{arch}.hpp"',
        "#include <hip/hip_runtime.h>",
        "#include <cmath>",
        "#include <cstdint>",
        "#include <string>",
        "",
    ]
    for e in entries:
        includes.append(f'#include "{e["id"]}.h"')

    wrappers = "\n".join(_emit_wrapper_cpp(e, arch) for e in entries)

    reg_lines = []
    entry_ids = {e["id"] for e in entries}
    for e in entries:
        if e["abi_kind"] == "internal_only":
            continue
        kid = e["id"]
        in_dts = ", ".join(_DTYPE_CPP[d] for d in e["in_dtypes"])
        out_dts = ", ".join(_DTYPE_CPP[d] for d in e["out_dtypes"])
        pred_line = ""
        if e.get("factory") == "linear_wmma":
            p = e["_active_params"]
            bm = 16 * int(p.get("reg_m", 2)) * int(p.get("waves_m", 2))
            bn = 16 * int(p.get("reg_n", 2)) * int(p.get("waves_n", 2))
            bk2 = 32 * int(p.get("reg_k", 2))
            min_n = int(e.get("min_n", bn))
            max_m_cond = f" && M <= {int(e['max_m'])}" if "max_m" in e else ""
            max_n_cond = f" && N <= {int(e['max_n'])}" if "max_n" in e else ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() < 2) return false;
            if (q.attrs && !q.attrs->get_bool("trans_b", true)) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& w = (*q.inputs)[1];
            const int64_t K = x.dims[x.rank - 1];
            size_t x_numel = 0;
            if (!x.numel(x_numel) || K == 0) return false;
            const int64_t M = static_cast<int64_t>(x_numel / static_cast<size_t>(K));
            const int64_t N = w.dims[0];
            return M >= {bm}{max_m_cond} && (M % {bm}) == 0 && N >= {min_n}{max_n_cond} && (N % {bn}) == 0 && K >= {bk2} && (K % {bk2}) == 0;
        }};
"""
        elif e.get("factory") == "sdpa_tiled":
            pred_line = """        ke.predicate = [](const KernelMatchQuery& q) {
            if (!q.inputs || q.inputs->size() < 3) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0;
        };
"""
        vers = "{1u, 2u}" if e["op_name"] == "sdpa" else f"{{{e['since_version']}u}}"
        reg_lines.append(
            f"""    for (uint32_t _v : {vers}) {{
        const OpSchema* s = opset.resolve("{e['domain']}", "{e['op_name']}", _v);
        if (!s || s->since_version != _v) continue;
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{kid}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{{in_dts}}};
        ke.output_dtypes = {{{out_dts}}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = {e['priority']};
{pred_line}        ke.launch = launch_{kid};
        ke.init_module = init_{kid};
        ke.unload_module = unload_{kid};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}"""
        )

    # Add built-in zero-copy reshape view adapter when core.reshape@v2 is registered.
    reshape_cpp = """
static Status launch_hip_reshape_view(void* const* bufs, const LaunchContext& ctx) {
    if (bufs[0] == bufs[1]) return Status::ok(); // Zero-copy arena alias.
    size_t bytes = 0;
    if (Status st = ctx.inputs[0].byte_size(bytes); !st) return st;
    if (bytes == 0) return Status::ok();
    const hipError_t e = hipMemcpyAsync(
        bufs[1], bufs[0], bytes, hipMemcpyDeviceToDevice, static_cast<hipStream_t>(ctx.stream));
    if (e != hipSuccess) {
        return Status::error(StatusCode::BackendError, std::string("reshape copy failed: ") + hipGetErrorString(e));
    }
    return Status::ok();
}
"""
    reshape_reg = f"""    if (const OpSchema* rs = opset.resolve("core", "reshape", 2)) {{
        KernelEntry ke;
        ke.op_id = rs->id;
        ke.op_qualified_name = rs->qualified_name();
        ke.variant_id = "hip_reshape_view";
        ke.arch = "{arch}";
        ke.backend = Backend::Hip;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.launch = launch_hip_reshape_view;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}"""

    # Register paired two-stage Loom Decode Split-KV kernel when both helpers are present.
    decode_cpp = ""
    decode_reg = ""
    if "flydsl_loom_decode_splitk_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        sk_sym = f"loom_aot_flydsl_loom_decode_splitk_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_combine_bf16_{arch}"
        decode_cpp = f"""
static int32_t loom_decode_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 32) return 1;
    if (kv_cap <= 256) return 8;
    if (kv_cap <= 1024) return 16;
    if (kv_cap <= 4096) return 32;
    if (kv_cap <= 16384) return 64;
    return 128;
}}

static void init_loom_decode_pair_bf16() {{
    init_flydsl_loom_decode_splitk_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_loom_decode_pair_bf16() {{
    unload_flydsl_loom_decode_splitk_bf16();
    unload_flydsl_loom_decode_combine_bf16();
}}

static Status launch_loom_decode_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(D)));
    const int32_t num_splits = loom_decode_pick_splits(KV_CAP);

    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0]; // Unused when has_seq_len == 0; stays non-null valid pointer.
    if (ctx.num_inputs >= 5 && ctx.inputs[4].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[4];
    }} else if (ctx.num_inputs == 4 && ctx.inputs[3].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[3];
    }}

    void* out_ptr = bufs[ctx.num_inputs];
    float* ws = static_cast<float*>(ctx.workspace);
    const size_t acc_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(HQ) * 128u;
    const size_t ml_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(HQ);
    const size_t need_bytes = (acc_elems + 2u * ml_elems) * sizeof(float);
    if (num_splits > 1 && (!ws || ctx.workspace_bytes < need_bytes)) {{
        return Status::error(StatusCode::OutOfMemory, "loom_decode workspace too small");
    }}
    void* p_acc = ws ? static_cast<void*>(ws) : out_ptr;
    void* p_m = ws ? static_cast<void*>(ws + acc_elems) : out_ptr;
    void* p_l = ws ? static_cast<void*>(ws + acc_elems + ml_elems) : out_ptr;

    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
        KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_decode splitk failed (rc=" + std::to_string(rc) + ")");
    }}
    if (num_splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, HQ, num_splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "loom_decode combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
"""
        decode_reg = f"""    for (uint32_t sdpa_ver : {{1u, 2u}}) {{
        const OpSchema* ds = opset.resolve("core", "sdpa", sdpa_ver);
        if (!ds || ds->since_version != sdpa_ver) continue;
        KernelEntry ke;
        ke.op_id = ds->id;
        ke.op_qualified_name = ds->qualified_name();
        ke.variant_id = "flydsl_loom_decode_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 250;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() < 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[0] != 1 || qd.dims[2] != 128) return false;
            if (q.inputs->size() >= 4 && (*q.inputs)[3].dtype != DType::INT32) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 8) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = loom_decode_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_loom_decode_pair_bf16;
        ke.init_module = init_loom_decode_pair_bf16;
        ke.unload_module = unload_loom_decode_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}"""

    # Register paired Loom Prefill INT8 pipeline when all three helpers are present.
    prefill_cpp = ""
    prefill_reg = ""
    if {
        "flydsl_loom_prefill_kv_stats_bf16",
        "flydsl_loom_prefill_kv_pack_bf16",
        "flydsl_loom_prefill_i8_bf16",
    }.issubset(entry_ids):
        pf_st_sym = f"loom_aot_flydsl_loom_prefill_kv_stats_bf16_{arch}"
        pf_pk_sym = f"loom_aot_flydsl_loom_prefill_kv_pack_bf16_{arch}"
        pf_at_sym = f"loom_aot_flydsl_loom_prefill_i8_bf16_{arch}"
        prefill_cpp = f"""
static size_t loom_align256(size_t n) {{
    return (n + 255u) & ~size_t{{255u}};
}}

static size_t loom_prefill_i8_workspace_bytes(int32_t kv, int32_t hkv) {{
    if (kv <= 0 || hkv <= 0) return 0;
    const size_t s_pad = static_cast<size_t>(((kv + 63) / 64) * 64);
    const size_t nb = s_pad / 64u;
    const size_t h = static_cast<size_t>(hkv);
    size_t off = 0;
    off += loom_align256(16u * h * 128u * sizeof(float));
    off += loom_align256(16u * h * 128u * sizeof(float));
    off += loom_align256(h * 128u * sizeof(float));
    off += loom_align256(h * 128u * sizeof(float));
    off += loom_align256(h * nb * 4u * sizeof(float));
    off += loom_align256(h * s_pad * 32u * sizeof(int32_t));
    off += loom_align256(h * nb * 2048u * sizeof(int32_t));
    return off;
}}

static int32_t loom_prefill_choose_swizzle(int32_t s_pad, int32_t hkv, int32_t n_q_tiles) {{
    constexpr int32_t kNumCus = 64;
    constexpr int64_t kCacheBytes = 32LL * 1024LL * 1024LL;
    if (n_q_tiles > 2 * kNumCus) return 1;
    const int32_t total_tiles = hkv * n_q_tiles;
    if (total_tiles <= (9 * kNumCus) / 4) {{
        int32_t sw = 1;
        while (sw < hkv) sw <<= 1;
        return sw < hkv ? sw : hkv;
    }}
    const int64_t size_one_head = static_cast<int64_t>(s_pad) * 128LL * 2LL;
    if (size_one_head <= 0 || kCacheBytes < size_one_head) return 1;
    int64_t ratio = kCacheBytes / size_one_head;
    int32_t sw = 1;
    while ((static_cast<int64_t>(sw) << 1) <= ratio) sw <<= 1;
    if (sw > hkv) sw = hkv;
    return sw < 1 ? 1 : sw;
}}

static void init_loom_prefill_i8_pair_bf16() {{
    init_flydsl_loom_prefill_kv_stats_bf16();
    init_flydsl_loom_prefill_kv_pack_bf16();
    init_flydsl_loom_prefill_i8_bf16();
}}

static void unload_loom_prefill_i8_pair_bf16() {{
    unload_flydsl_loom_prefill_kv_stats_bf16();
    unload_flydsl_loom_prefill_kv_pack_bf16();
    unload_flydsl_loom_prefill_i8_bf16();
}}

static Status launch_loom_prefill_i8_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t D = static_cast<int32_t>(qd.dims[2]);
    const int32_t KV = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV == 0) return Status::ok();

    const int32_t s_pad = ((KV + 63) / 64) * 64;
    const size_t nb = static_cast<size_t>(s_pad / 64);
    const size_t h = static_cast<size_t>(HKV);
    const size_t need = loom_prefill_i8_workspace_bytes(KV, HKV);
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "loom_prefill_i8 workspace too small");
    }}

    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    size_t off = 0;
    void* k_amax_part = base + off; off += loom_align256(16u * h * 128u * sizeof(float));
    void* v_amax_part = base + off; off += loom_align256(16u * h * 128u * sizeof(float));
    void* k_ch_scale  = base + off; off += loom_align256(h * 128u * sizeof(float));
    void* v_scale     = base + off; off += loom_align256(h * 128u * sizeof(float));
    void* k_scale     = base + off; off += loom_align256(h * nb * 4u * sizeof(float));
    void* k_packed    = base + off; off += loom_align256(h * static_cast<size_t>(s_pad) * 32u * sizeof(int32_t));
    void* v_packed    = base + off;

    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(D)));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t n_q_tiles = (M * 8 + 127) / 128;
    const int32_t swizzle = loom_prefill_choose_swizzle(s_pad, HKV, n_q_tiles);
    const float sm_scale_log2 = scale * 1.4426950408889634f;

    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0];
    if (ctx.num_inputs == 4 && ctx.inputs[3].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[3];
    }}

    int32_t rc = {pf_st_sym}_call(bufs[1], bufs[2], k_amax_part, v_amax_part, seq_len_ptr, KV, HKV, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 kv_stats failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {pf_pk_sym}_call(
        bufs[1], bufs[2], k_amax_part, v_amax_part,
        k_ch_scale, v_scale, k_scale, k_packed, v_packed,
        seq_len_ptr, KV, HKV, s_pad, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 kv_pack failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {pf_at_sym}_call(
        bufs[0], k_packed, k_scale, k_ch_scale, v_packed, v_scale, bufs[ctx.num_inputs], seq_len_ptr,
        M, KV, s_pad, HQ, HKV, causal, n_q_tiles, swizzle, sm_scale_log2, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 attn failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
        prefill_reg = f"""    for (uint32_t sdpa_ver : {{1u, 2u}}) {{
        const OpSchema* ps = opset.resolve("core", "sdpa", sdpa_ver);
        if (!ps || ps->since_version != sdpa_ver) continue;
        KernelEntry ke;
        ke.op_id = ps->id;
        ke.op_qualified_name = ps->qualified_name();
        ke.variant_id = "flydsl_loom_prefill_i8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 240;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 3 && q.inputs->size() != 4) || !q.outputs || q.outputs->empty()) return false;
            if (q.inputs->size() == 4 && (*q.inputs)[3].dtype != DType::INT32) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[2] != 128 || qd.dims[0] < 16) return false;
            if (kd.dims[0] < 1 || kd.dims[0] > 65536 || qd.dims[0] > kd.dims[0]) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && (hq / hkv) == 8;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            return loom_prefill_i8_workspace_bytes(
                static_cast<int32_t>((*q.inputs)[1].dims[0]),
                static_cast<int32_t>((*q.inputs)[1].dims[1]));
        }};
        ke.launch = launch_loom_prefill_i8_pair_bf16;
        ke.init_module = init_loom_prefill_i8_pair_bf16;
        ke.unload_module = unload_loom_prefill_i8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}"""

    cpp_text = (
        "\n".join(includes)
        + "\n\nnamespace loom {\nnamespace {\n"
        + wrappers
        + decode_cpp
        + prefill_cpp
        + reshape_cpp
        + _emit_kv_i8_cpp(entry_ids, arch)
        + "\n} // namespace\n\n"
        + f"Status register_flydsl_kernels_{arch}(const OpsetRegistry& opset, KernelRegistry& kernels) {{\n"
        + "\n".join(reg_lines)
        + "\n"
        + decode_reg
        + "\n"
        + prefill_reg
        + "\n"
        + _emit_kv_i8_reg(entry_ids, arch)
        + "\n"
        + reshape_reg
        + "\n    return Status::ok();\n}\n\n} // namespace loom\n"
    )
    cpp.write_text(cpp_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arch", type=str, default="gfx1201")
    parser.add_argument("--dispatch", type=Path, default=None, help="Optional dispatch_v1.json for tuned params")
    args = parser.parse_args()

    os.environ["FLYDSL_GPU_ARCH"] = args.arch
    if not os.environ.get("ROCM_PATH") and os.environ.get("HIP_PATH"):
        os.environ["ROCM_PATH"] = os.environ["HIP_PATH"].rstrip("\\/")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = args.manifest.resolve()
    kernels_dir = manifest_path.parent
    sys.path.insert(0, str(kernels_dir))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: List[Dict[str, Any]] = manifest["kernels"]

    import core_v1_kernels  # noqa: E402
    import flydsl  # noqa: E402
    import flydsl.compiler as flyc  # noqa: E402

    src_file = Path(core_v1_kernels.__file__).resolve()
    dep_files = [src_file, manifest_path]
    loom_dec_file = kernels_dir / "loom_decode.py"
    if loom_dec_file.is_file():
        dep_files.append(loom_dec_file.resolve())
    loom_pf_file = kernels_dir / "loom_prefill_i8.py"
    if loom_pf_file.is_file():
        dep_files.append(loom_pf_file.resolve())
    kv_cache_file = kernels_dir / "kv_cache.py"
    if kv_cache_file.is_file():
        dep_files.append(kv_cache_file.resolve())
    emb_file = kernels_dir / "embedding.py"
    if emb_file.is_file():
        dep_files.append(emb_file.resolve())
    rk_file = kernels_dir / "rope_kv.py"
    if rk_file.is_file():
        dep_files.append(rk_file.resolve())
    kvi8_file = kernels_dir / "kv_i8.py"
    if kvi8_file.is_file():
        dep_files.append(kvi8_file.resolve())
    src_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()

    # One-way read of tuned params from dispatch_v1.json (never triggers tuning).
    tuned_params_by_factory_dtype: Dict[tuple, Dict[str, Any]] = {}
    if args.dispatch and args.dispatch.is_file():
        disp = json.loads(args.dispatch.read_text(encoding="utf-8"))
        disp_sha = disp.get("kernel_source_sha256")
        if disp_sha and disp_sha != src_sha:
            print(f"[AOT WARNING] dispatch file kernel_source_sha256 mismatch ({disp_sha[:12]} != {src_sha[:12]})")
        for de in disp.get("entries", []):
            fkey = de.get("factory") or de.get("op_name")
            if fkey == "linear_wmma":
                continue  # Explicit per-tile params in manifest.json keep 64x64 + 128x128 distinct.
            key = (fkey, de.get("dtype"))
            if key not in tuned_params_by_factory_dtype and isinstance(de.get("params"), dict):
                tuned_params_by_factory_dtype[key] = de["params"]

    compiled_count = 0
    cached_count = 0
    obj_suffix = ".obj" if sys.platform == "win32" else ".o"

    for e in entries:
        kid = e["id"]
        params = dict(e.get("params", {}))
        tuned = tuned_params_by_factory_dtype.get((e["factory"], e["dtype"]))
        if tuned:
            params = dict(tuned)
        e["_active_params"] = params
        sym = f"loom_aot_{kid}_{args.arch}"
        obj_path = out_dir / f"{kid}{obj_suffix}"
        hdr_path = out_dir / f"{kid}.h"
        meta_path = out_dir / f"{kid}.meta.json"
        stamp_path = out_dir / f"{kid}.stamp.json"

        sig = json.dumps({"entry": e, "params": params, "arch": args.arch, "flydsl": flydsl.__version__}, sort_keys=True)
        digest = _sha256_files(dep_files, sig)

        if obj_path.is_file() and hdr_path.is_file() and stamp_path.is_file():
            old = json.loads(stamp_path.read_text(encoding="utf-8"))
            if old.get("sha256") == digest:
                cached_count += 1
                print(f"[AOT cache] {kid} ({args.arch}) params={params}")
                continue

        print(f"[AOT compile] {kid} ({args.arch}) params={params}...")
        factory = core_v1_kernels.FACTORIES[e["factory"]]
        launcher, sample_args_fn = factory(e["dtype"], **params)
        if e["factory"] == "loom_prefill_i8" and int(params.get("n_waves", 8)) == 8:
            from flydsl.compiler.kernel_function import CompilationContext
            with CompilationContext.compile_hints({"waves_per_eu": 4}):
                compiled = flyc.compile(launcher, *sample_args_fn())
        else:
            compiled = flyc.compile(launcher, *sample_args_fn())
        metadata = compiled.export_to_c(
            file_path=out_dir,
            file_name=kid,
            function_prefix=sym,
        )
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        stamp_path.write_text(json.dumps({"sha256": digest, "id": kid, "arch": args.arch}, indent=2), encoding="utf-8")
        compiled_count += 1

    _emit_registration(entries, args.arch, out_dir)
    print(f"[AOT done] compiled={compiled_count} cached={cached_count} total={len(entries)} out={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
