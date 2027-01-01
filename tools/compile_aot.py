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
    "fp8_e4m3": "DType::FP8_E4M3",
    "int4_sym_g": "DType::INT4_SYM_G",
    "lloyd3nz": "DType::LLOYD3NZ",
}

ZAYA_MOE_WMMA_MIN_M = 8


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
    elif abi == "argmax_2d":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    if (xd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 input");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t N = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || N <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], M, N, ctx.stream);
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
    const int32_t centered = ctx.attrs->get_bool("centered", false) ? 1 : 0;
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], rows, cols, eps, centered, ctx.stream);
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
    elif abi == "linear_2d_epilogue":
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
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs], M, N, K, ctx.stream);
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
    const int32_t ROPE_CAP = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t HKV = static_cast<int32_t>(kc.dims[1]);
    const int32_t interleaved = ctx.attrs->get_bool("interleaved", false) ? 1 : 0;
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    if (M == 0) return Status::ok();
    const int32_t tree_mode = (ctx.num_inputs > 8) ? 1 : 0;
    void* tree_depth = tree_mode ? bufs[8] : bufs[5];
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], tree_depth, bufs[6], bufs[7], bufs[ctx.num_inputs],
        M, HQ, HKV, D, KV_CAP, ROPE_CAP, interleaved, tree_mode, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "kv_append_i8":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& kd = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kc.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kc.dims[0]);
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    if (M == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        M, HKV, KV_CAP, ring, ctx.stream);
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
    const int32_t ROPE_CAP = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    if (M == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        bufs[6], bufs[7], bufs[8], bufs[9], bufs[ctx.num_inputs],
        M, HQ, HKV, KV_CAP, ROPE_CAP, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "moe_lin_bf16":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[1];
    const TensorDesc& idd = ctx.inputs[2];
    if (xd.rank < 2 || wd.rank != 3 || idd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: bad input ranks");
    }}
    if (ctx.num_inputs != 3 && ctx.num_inputs != 5) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: expected 3 or 5 inputs");
    }}
    const bool grouped = (ctx.num_inputs == 5);
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t top_k = static_cast<int32_t>(idd.dims[1]);
    const int32_t E = static_cast<int32_t>(wd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[1]);
    const int32_t K = static_cast<int32_t>(wd.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    if (M == 0 || top_k == 0 || N == 0 || K == 0) return Status::ok();
    void* p_sts = grouped ? bufs[3] : bufs[0];
    void* p_eo = grouped ? bufs[4] : bufs[0];
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], p_sts, p_eo, bufs[ctx.num_inputs],
        M, E, N, K, top_k, per_slot, grouped ? 1 : 0, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "moe_lin_i8_preq":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[2];
    const TensorDesc& idd = ctx.inputs[4];
    if (xqd.rank != 2 || wd.rank != 3 || idd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: bad input ranks");
    }}
    if (ctx.num_inputs != 5 && ctx.num_inputs != 7) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: expected 5 or 7 inputs");
    }}
    const bool grouped = (ctx.num_inputs == 7);
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t top_k = static_cast<int32_t>(idd.dims[1]);
    const int32_t E = static_cast<int32_t>(wd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[1]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    if (M == 0 || top_k == 0 || N == 0 || K == 0) return Status::ok();
    void* p_sts = grouped ? bufs[5] : bufs[0];
    void* p_eo = grouped ? bufs[6] : bufs[0];
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], p_sts, p_eo, bufs[ctx.num_inputs],
        M, E, N, K, top_k, per_slot, grouped ? 1 : 0, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "moe_lin_i4_preq":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[3];
    const TensorDesc& idd = ctx.inputs[5];
    if (xqd.rank != 2 || wd.rank != 3 || idd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: bad input ranks");
    }}
    if (ctx.num_inputs != 6 && ctx.num_inputs != 8) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: expected 6 or 8 inputs");
    }}
    const bool grouped = (ctx.num_inputs == 8);
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t top_k = static_cast<int32_t>(idd.dims[1]);
    const int32_t E = static_cast<int32_t>(wd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[1]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    const int32_t w_g = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("group_size", 32) : 32);
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("act_group_size", 32) : 32);
    const int32_t a_g = (raw_ag <= 0) ? K : raw_ag;
    const int32_t s_g = (w_g < a_g) ? w_g : a_g;
    if (M == 0 || top_k == 0 || N == 0 || K == 0) return Status::ok();
    void* p_sts = grouped ? bufs[6] : bufs[0];
    void* p_eo = grouped ? bufs[7] : bufs[0];
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], p_sts, p_eo, bufs[ctx.num_inputs],
        M, E, N, K, top_k, per_slot, grouped ? 1 : 0, w_g, a_g, s_g, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "moe_lin_bf16_wmma":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& wd = ctx.inputs[1];
    const TensorDesc& idd = ctx.inputs[2];
    if (wd.rank != 3 || idd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: bad input ranks");
    }}
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t top_k = static_cast<int32_t>(idd.dims[1]);
    const int32_t E = static_cast<int32_t>(wd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[1]);
    const int32_t K = static_cast<int32_t>(wd.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    if (M == 0 || top_k == 0 || N == 0 || K == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[3], bufs[4], bufs[5],
        M, E, N, K, top_k, per_slot, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "moe_lin_i8_wmma":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[2];
    const TensorDesc& idd = ctx.inputs[4];
    if (xqd.rank != 2 || wd.rank != 3 || idd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: bad input ranks");
    }}
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t top_k = static_cast<int32_t>(idd.dims[1]);
    const int32_t E = static_cast<int32_t>(wd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[1]);
    const int32_t K = static_cast<int32_t>(wd.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    if (M == 0 || top_k == 0 || N == 0 || K == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[5], bufs[6], bufs[7],
        M, E, N, K, top_k, per_slot, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "moe_lin_i4_wmma":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[3];
    const TensorDesc& idd = ctx.inputs[5];
    if (xqd.rank != 2 || wd.rank != 3 || idd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: bad input ranks");
    }}
    const int32_t M = static_cast<int32_t>(idd.dims[0]);
    const int32_t top_k = static_cast<int32_t>(idd.dims[1]);
    const int32_t E = static_cast<int32_t>(wd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[1]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    const int32_t w_g = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("group_size", 32) : 32);
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("act_group_size", 32) : 32);
    const int32_t a_g = (raw_ag <= 0) ? K : raw_ag;
    const int32_t s_g = (w_g < a_g) ? w_g : a_g;
    if (M == 0 || top_k == 0 || N == 0 || K == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[6], bufs[7], bufs[8],
        M, E, N, K, top_k, per_slot, w_g, a_g, s_g, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "rmsnorm_quant_out":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    if (xd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: x must be rank 2");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    const float eps = static_cast<float>(ctx.attrs ? ctx.attrs->get_f64("eps", 1e-6) : 1e-6);
    const int32_t w_g = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("group_size", 32) : 32);
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("act_group_size", 32) : 32);
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (M == 0 || K == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        M, K, eps, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "silu_mul_quant_out":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& gd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(gd.dims[gd.rank - 1]);
    size_t numel = 0;
    if (Status st = gd.numel(numel); !st) return st;
    const int32_t ROWS = static_cast<int32_t>(numel / static_cast<size_t>(K));
    const int32_t w_g = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("group_size", 32) : 32);
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("act_group_size", 32) : 32);
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (ROWS == 0 || K == 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        ROWS, K, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_act_prep":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    if (xd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 x");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || K <= 0) return Status::ok();
    const int32_t has_smooth = (ctx.num_inputs >= 2) ? 1 : 0;
    const void* smooth_ptr = has_smooth ? bufs[1] : bufs[0];
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    const int32_t rc = {sym}_call(
        bufs[0], const_cast<void*>(smooth_ptr), bufs[ctx.num_inputs],
        M, K, has_smooth, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_act_quant":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    if (xd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 x");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || K <= 0) return Status::ok();
    const int32_t has_smooth = (ctx.num_inputs >= 2) ? 1 : 0;
    const void* smooth_ptr = has_smooth ? bufs[1] : bufs[0];
    const int32_t xs_stride = static_cast<int32_t>(ctx.outputs[1].dims[1]);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    const int32_t rc = {sym}_call(
        bufs[0], const_cast<void*>(smooth_ptr), bufs[ctx.num_inputs], bufs[ctx.num_inputs + 1],
        M, K, xs_stride, has_smooth, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "linear_lloyd3nz_i8":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& xsd = ctx.inputs[1];
    const TensorDesc& wd = ctx.inputs[2];
    if (xqd.rank != 2 || wd.rank != 2 || xsd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 xq/xs/w");
    }}
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]);
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    const int32_t xs_stride = static_cast<int32_t>(xsd.dims[1]);
    if (M <= 0 || N <= 0 || K <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        M, N, K, xs_stride, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_xs_row_max":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xsd = ctx.inputs[0];
    if (xsd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 xs");
    const int32_t G = static_cast<int32_t>(xsd.dims[0]);
    const int32_t stride = static_cast<int32_t>(xsd.dims[1]);
    if (G <= 0 || stride <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[ctx.num_inputs], G, stride, stride, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_act_rescale_row":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& xsd = ctx.inputs[1];
    if (xqd.rank != 2 || xsd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 xq/xs");
    }}
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]);
    const int32_t xs_stride = static_cast<int32_t>(xsd.dims[1]);
    if (M <= 0 || K <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs],
        M, K, xs_stride, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "linear_lloyd3nz_i8_row":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& xsd = ctx.inputs[1];
    const TensorDesc& wd = ctx.inputs[3];
    if (xqd.rank != 2 || xsd.rank != 2 || wd.rank != 2) {{
        return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 xq/xs/w");
    }}
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]);
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    const int32_t xs_stride = static_cast<int32_t>(xsd.dims[1]);
    if (M <= 0 || N <= 0 || K <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[ctx.num_inputs],
        M, N, K, xs_stride, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "linear_lloyd3nz":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[1];
    if (xd.rank != 2 || wd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 x/w");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    if (M <= 0 || N <= 0 || K <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], M, N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_rmsnorm_act_prep":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    if (xd.rank != 2) return Status::error(StatusCode::InvalidArg, "{kid}: expected rank-2 x");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || K <= 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs ? ctx.attrs->get_f64("eps", 1e-6) : 1e-6);
    const int32_t has_smooth = (ctx.num_inputs >= 3) ? 1 : 0;
    void* smooth_ptr = has_smooth ? bufs[2] : bufs[0];
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], smooth_ptr, bufs[ctx.num_inputs],
        M, K, eps, has_smooth, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_qkv":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    const int32_t NQ = static_cast<int32_t>(ctx.inputs[1].dims[0]);
    const int32_t NK = static_cast<int32_t>(ctx.inputs[4].dims[0]);
    const int32_t NV = static_cast<int32_t>(ctx.inputs[7].dims[0]);
    if (M <= 0 || K <= 0) return Status::ok();
    const bool split_prep = (ctx.num_inputs == 12);
    void* xk = split_prep ? bufs[10] : bufs[0];
    void* xv = split_prep ? bufs[11] : bufs[0];
    const size_t ob = split_prep ? 12u : 10u;
    const int32_t rc = {sym}_call(
        bufs[0], xk, xv,
        bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        bufs[7], bufs[8], bufs[9], bufs[ob], bufs[ob + 1], bufs[ob + 2],
        M, NQ, NK, NV, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_moe_act_prep":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    size_t numel = 0;
    if (Status st = xd.numel(numel); !st) return st;
    const int32_t SLOTS = static_cast<int32_t>(numel / static_cast<size_t>(K));
    if (SLOTS <= 0 || K <= 0) return Status::ok();
    int32_t smooth_mode = 0;
    void* smooth_ptr = bufs[0];
    void* ids_ptr = bufs[0];
    if (ctx.num_inputs >= 2) {{
        smooth_ptr = bufs[1];
        if (ctx.inputs[1].rank == 2 && ctx.num_inputs >= 3) {{
            smooth_mode = 2;
            ids_ptr = bufs[2];
        }} else {{
            smooth_mode = 1;
        }}
    }}
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    const int32_t rc = {sym}_call(
        bufs[0], smooth_ptr, ids_ptr, bufs[ctx.num_inputs],
        SLOTS, K, smooth_mode, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_moe_w13_silu":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w1 = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t TK = static_cast<int32_t>(ids.dims[1]);
    const int32_t I = static_cast<int32_t>(w1.dims[1]);
    const int32_t H = static_cast<int32_t>(w1.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    if (M <= 0 || TK <= 0 || I <= 0 || H <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
        M, TK, H, I, per_slot, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_moe_w13_silu_prep":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w1 = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t TK = static_cast<int32_t>(ids.dims[1]);
    const int32_t I = static_cast<int32_t>(w1.dims[1]);
    const int32_t H = static_cast<int32_t>(w1.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    const int32_t smooth_mode = (ctx.num_inputs == 9) ? ((ctx.inputs[8].rank == 2) ? 2 : 1) : 0;
    void* d_ptr = (ctx.num_inputs == 9) ? bufs[8] : bufs[0];
    void* out_ptr = (ctx.num_inputs == 9) ? bufs[9] : bufs[8];
    if (M <= 0 || TK <= 0 || I <= 0 || H <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], d_ptr, out_ptr,
        M, TK, H, I, per_slot, smooth_mode, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_moe_w2":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w2 = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t TK = static_cast<int32_t>(ids.dims[1]);
    const int32_t SLOTS = M * TK;
    const int32_t H = static_cast<int32_t>(w2.dims[1]);
    const int32_t I = static_cast<int32_t>(w2.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", true)) ? 1 : 0;
    if (SLOTS <= 0 || TK <= 0 || H <= 0 || I <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        SLOTS, TK, H, I, per_slot, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_moe_w13_silu_prep_grouped":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w1 = ctx.inputs[4];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t TK = static_cast<int32_t>(ids.dims[1]);
    const int32_t E = static_cast<int32_t>(w1.dims[0]);
    const int32_t I = static_cast<int32_t>(w1.dims[1]);
    const int32_t H = static_cast<int32_t>(w1.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", false)) ? 1 : 0;
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    const int32_t smooth_mode = (ctx.num_inputs == 11) ? ((ctx.inputs[10].rank == 2) ? 2 : 1) : 0;
    void* d_ptr = (ctx.num_inputs == 11) ? bufs[10] : bufs[0];
    void* out_ptr = bufs[ctx.num_inputs];
    if (M <= 0 || TK <= 0 || E <= 0 || I <= 0 || H <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[2], bufs[3],
        bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], d_ptr, out_ptr,
        M, E, H, I, TK, per_slot, smooth_mode, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{kid} launch failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    elif abi == "lloyd3nz_moe_w2_grouped":
        body = f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w2 = ctx.inputs[4];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t TK = static_cast<int32_t>(ids.dims[1]);
    const int32_t E = static_cast<int32_t>(w2.dims[0]);
    const int32_t H = static_cast<int32_t>(w2.dims[1]);
    const int32_t I = static_cast<int32_t>(w2.dims[2]);
    const int32_t per_slot = (ctx.attrs && ctx.attrs->get_bool("per_slot", true)) ? 1 : 0;
    if (M <= 0 || TK <= 0 || E <= 0 || H <= 0 || I <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[2], bufs[3],
        bufs[4], bufs[5], bufs[6], bufs[7],
        M, E, H, I, TK, per_slot, ctx.stream);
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

    const int32_t sliding_w = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
        KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_w, ring, ctx.stream);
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
    if (
        "flydsl_loom_decode_i8_splitk_g4_bf16" in entry_ids
        and "flydsl_loom_decode_combine_bf16" in entry_ids
    ):
        sk4_sym = f"loom_aot_flydsl_loom_decode_i8_splitk_g4_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_combine_bf16_{arch}"
        parts.append(f"""
static void init_loom_decode_i8_g4_pair_bf16() {{
    init_flydsl_loom_decode_i8_splitk_g4_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_loom_decode_i8_g4_pair_bf16() {{
    unload_flydsl_loom_decode_i8_splitk_g4_bf16();
    unload_flydsl_loom_decode_combine_bf16();
}}

static Status launch_loom_decode_i8_g4_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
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
        return Status::error(StatusCode::OutOfMemory, "loom_decode_i8_g4 workspace too small");
    }}
    void* p_acc = ws ? static_cast<void*>(ws) : out_ptr;
    void* p_m = ws ? static_cast<void*>(ws + acc_elems) : out_ptr;
    void* p_l = ws ? static_cast<void*>(ws + acc_elems + ml_elems) : out_ptr;

    const int32_t sliding_w = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    int32_t rc = {sk4_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
        KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_w, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_decode_i8_g4 splitk failed (rc=" + std::to_string(rc) + ")");
    }}
    if (num_splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, HQ, num_splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "loom_decode_i8_g4 combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    if (
        "flydsl_loom_decode_i8_splitk_g3_bf16" in entry_ids
        and "flydsl_loom_decode_combine_bf16" in entry_ids
    ):
        sk3_sym = f"loom_aot_flydsl_loom_decode_i8_splitk_g3_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_combine_bf16_{arch}"
        parts.append(f"""
static void init_loom_decode_i8_g3_pair_bf16() {{
    init_flydsl_loom_decode_i8_splitk_g3_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_loom_decode_i8_g3_pair_bf16() {{
    unload_flydsl_loom_decode_i8_splitk_g3_bf16();
    unload_flydsl_loom_decode_combine_bf16();
}}

static Status launch_loom_decode_i8_g3_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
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
        return Status::error(StatusCode::OutOfMemory, "loom_decode_i8_g3 workspace too small");
    }}
    void* p_acc = ws ? static_cast<void*>(ws) : out_ptr;
    void* p_m = ws ? static_cast<void*>(ws + acc_elems) : out_ptr;
    void* p_l = ws ? static_cast<void*>(ws + acc_elems + ml_elems) : out_ptr;

    const int32_t sliding_w = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    int32_t rc = {sk3_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
        KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_w, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_decode_i8_g3 splitk failed (rc=" + std::to_string(rc) + ")");
    }}
    if (num_splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, HQ, num_splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "loom_decode_i8_g3 combine failed (rc=" + std::to_string(rc) + ")");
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
    const int32_t gqa = HQ / HKV;
    const int32_t n_q_tiles = (M * gqa + 127) / 128;
    const int32_t swizzle = loom_prefill_choose_swizzle(s_pad, HKV, n_q_tiles);
    const float sm_scale_log2 = scale * 1.4426950408889634f;

    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0];
    if (ctx.num_inputs == 6 && ctx.inputs[5].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[5];
    }}

    const int32_t sliding_w = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    int32_t rc = {st_sym}_call(
        bufs[1], bufs[2], bufs[3], bufs[4], k_amax_part, v_amax_part,
        seq_len_ptr, KV, HKV, M, sliding_w, has_seq_len, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 kv_stats_i8 failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {pk_sym}_call(
        bufs[1], bufs[2], bufs[3], bufs[4], k_amax_part, v_amax_part,
        k_ch_scale, v_scale, k_scale, k_packed, v_packed,
        seq_len_ptr, KV, HKV, s_pad, M, sliding_w, has_seq_len, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 kv_pack_i8 failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {at_sym}_call(
        bufs[0], k_packed, k_scale, k_ch_scale, v_packed, v_scale, bufs[ctx.num_inputs], seq_len_ptr,
        M, KV, s_pad, HQ, HKV, causal, n_q_tiles, swizzle, sm_scale_log2, has_seq_len, sliding_w, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_prefill_i8 attn (kv_i8) failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_i8_tiled_bf16" in entry_ids:
        t_sym = f"loom_aot_flydsl_sdpa_kv_i8_tiled_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_i8_tiled_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0];
    if (ctx.num_inputs == 6 && ctx.inputs[5].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[5];
    }}
    const int32_t rc = {t_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], seq_len_ptr, bufs[ctx.num_inputs],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ring, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_i8 tiled failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_i8_wmma_bf16" in entry_ids:
        w_sym = f"loom_aot_flydsl_sdpa_kv_i8_wmma_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_i8_wmma_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    int32_t has_seq_len = 0;
    void* seq_len_ptr = bufs[0];
    if (ctx.num_inputs == 6 && ctx.inputs[5].dtype == DType::INT32) {{
        has_seq_len = 1;
        seq_len_ptr = bufs[5];
    }}
    const int32_t rc = {w_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], seq_len_ptr, bufs[ctx.num_inputs],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ring, has_seq_len, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_i8 wmma failed (rc=" + std::to_string(rc) + ")");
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
    if (
        "flydsl_loom_decode_i8_splitk_g4_bf16" in entry_ids
        and "flydsl_loom_decode_combine_bf16" in entry_ids
    ):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_loom_decode_i8_g4_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 245;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 5 && q.inputs->size() != 6) || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::INT8) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[0] != 1 || qd.dims[2] != 128) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0 && ((hq / hkv) % 8) != 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = loom_decode_i8_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_loom_decode_i8_g4_pair_bf16;
        ke.init_module = init_loom_decode_i8_g4_pair_bf16;
        ke.unload_module = unload_loom_decode_i8_g4_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if (
        "flydsl_loom_decode_i8_splitk_g3_bf16" in entry_ids
        and "flydsl_loom_decode_combine_bf16" in entry_ids
    ):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_loom_decode_i8_g3_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 242;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 5 && q.inputs->size() != 6) || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::INT8) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[0] != 1 || qd.dims[2] != 128) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            if (hkv <= 0 || (hq % hkv) != 0) return false;
            const int64_t g = hq / hkv;
            return (g % 3) == 0 && (g % 4) != 0 && (g % 8) != 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = loom_decode_i8_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_loom_decode_i8_g3_pair_bf16;
        ke.init_module = init_loom_decode_i8_g3_pair_bf16;
        ke.unload_module = unload_loom_decode_i8_g3_pair_bf16;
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
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128 || qd.dims[0] < 1) return false;
            if (kd.dims[0] < 1 || qd.dims[0] > kd.dims[0]) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0;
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
    if "flydsl_sdpa_kv_i8_tiled_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_i8_tiled_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT8, DType::INT8, DType::FP16, DType::FP16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 230;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 5 && q.inputs->size() != 6) || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::INT8) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128 || kd.dims[2] != 128) return false;
            if (kd.dims[0] < 1 || qd.dims[0] < 1) return false;
            if (!q.attrs || !q.attrs->get_bool("ring", false)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0;
        }};
        ke.launch = launch_flydsl_sdpa_kv_i8_tiled_bf16;
        ke.init_module = init_flydsl_sdpa_kv_i8_tiled_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_i8_tiled_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_i8_wmma_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_i8_wmma_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT8, DType::INT8, DType::FP16, DType::FP16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 260;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 5 && q.inputs->size() != 6) || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::INT8) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128 || kd.dims[2] != 128) return false;
            if (kd.dims[0] < 1 || qd.dims[0] < 2) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0;
        }};
        ke.launch = launch_flydsl_sdpa_kv_i8_wmma_bf16;
        ke.init_module = init_flydsl_sdpa_kv_i8_wmma_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_i8_wmma_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    return "\n".join(parts)


def _emit_linear_i4_w4a8_cpp(entry_ids: set, arch: str) -> str:
    need = {
        "flydsl_act_rwht_quant_a8_g_bf16",
        "flydsl_act_rwht_quant_a8_pt_bf16",
        "flydsl_linear_i4_w4a8_gemv_bf16",
    }
    if not need.issubset(entry_ids):
        return ""
    qg_sym = f"loom_aot_flydsl_act_rwht_quant_a8_g_bf16_{arch}"
    qpt_sym = f"loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_{arch}"
    gv_sym = f"loom_aot_flydsl_linear_i4_w4a8_gemv_bf16_{arch}"
    has_wmma = "flydsl_linear_i4_w4a8_wmma_bf16" in entry_ids
    wm_sym = f"loom_aot_flydsl_linear_i4_w4a8_wmma_bf16_{arch}"
    has_rms = "flydsl_rmsnorm_rwht_quant_a8_bf16" in entry_ids
    rms_sym = f"loom_aot_flydsl_rmsnorm_rwht_quant_a8_bf16_{arch}"

    def _sym_or_fallback(kid: str, fallback: str) -> str:
        return f"loom_aot_{kid}_{arch}" if kid in entry_ids else fallback

    gv_pc_r2_sym = _sym_or_fallback("flydsl_linear_i4_w4a8_gemv_pc_pt_r2_bf16", gv_sym)
    gv_pc_r1_sym = _sym_or_fallback("flydsl_linear_i4_w4a8_gemv_pc_pt_r1_bf16", gv_sym)
    gv_pc_128_sym = _sym_or_fallback("flydsl_linear_i4_w4a8_gemv_pc_a128_bf16", gv_sym)
    gv_g32_128_r2_sym = _sym_or_fallback("flydsl_linear_i4_w4a8_gemv_g32_a128_r2_bf16", gv_sym)
    gv_g32_128_sym = _sym_or_fallback("flydsl_linear_i4_w4a8_gemv_g32_a128_bf16", gv_sym)
    gv_g32_32_sym = _sym_or_fallback("flydsl_linear_i4_w4a8_gemv_g32_a32_bf16", gv_sym)

    out = f"""
static size_t linear_i4_w4a8_workspace_bytes(int32_t M, int32_t K, int32_t w_g, int32_t a_g) {{
    const int32_t eff_ag = (a_g <= 0) ? K : a_g;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const size_t xq_b = loom_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = loom_align256(static_cast<size_t>(M) * static_cast<size_t>(K / eff_ag) * sizeof(float));
    const size_t xsum_b = loom_align256(static_cast<size_t>(M) * static_cast<size_t>(K / sum_g) * sizeof(int32_t));
    return xq_b + xs_b + xsum_b;
}}

static int32_t call_best_i4_gemv_bf16(
    void* x_q, void* x_s, void* x_sum, void* w, void* ws, void* y,
    int32_t M, int32_t N, int32_t K, int32_t w_g, int32_t eff_ag, int32_t sum_g, void* stream) {{
    if (w_g == K && eff_ag == K) {{
        if (N <= 2048 && K <= 2048) {{
            return {gv_pc_r2_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
        }}
        return {gv_pc_r1_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
    }}
    if (w_g == K && eff_ag == 128) {{
        return {gv_pc_128_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
    }}
    if (w_g == 32 && eff_ag == 128) {{
        if (N <= 2048 && K <= 2048) {{
            return {gv_g32_128_r2_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
        }}
        return {gv_g32_128_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
    }}
    if (w_g == 32 && eff_ag == 32) {{
        return {gv_g32_32_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
    }}
    return {gv_sym}_call(x_q, x_s, x_sum, w, ws, y, M, N, K, w_g, eff_ag, sum_g, stream);
}}

static void init_i4_gemv_all_bf16() {{
    init_flydsl_linear_i4_w4a8_gemv_bf16();
    {"init_flydsl_linear_i4_w4a8_gemv_pc_pt_r2_bf16();" if "flydsl_linear_i4_w4a8_gemv_pc_pt_r2_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gemv_pc_pt_r1_bf16();" if "flydsl_linear_i4_w4a8_gemv_pc_pt_r1_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gemv_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_gemv_pc_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gemv_g32_a128_r2_bf16();" if "flydsl_linear_i4_w4a8_gemv_g32_a128_r2_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gemv_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_gemv_g32_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gemv_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_gemv_g32_a32_bf16" in entry_ids else ""}
}}

static void unload_i4_gemv_all_bf16() {{
    unload_flydsl_linear_i4_w4a8_gemv_bf16();
    {"unload_flydsl_linear_i4_w4a8_gemv_pc_pt_r2_bf16();" if "flydsl_linear_i4_w4a8_gemv_pc_pt_r2_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gemv_pc_pt_r1_bf16();" if "flydsl_linear_i4_w4a8_gemv_pc_pt_r1_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gemv_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_gemv_pc_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gemv_g32_a128_r2_bf16();" if "flydsl_linear_i4_w4a8_gemv_g32_a128_r2_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gemv_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_gemv_g32_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gemv_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_gemv_g32_a32_bf16" in entry_ids else ""}
}}

static void init_act_rwht_quant_a8_pair_bf16() {{
    init_flydsl_act_rwht_quant_a8_g_bf16();
    init_flydsl_act_rwht_quant_a8_pt_bf16();
}}

static void unload_act_rwht_quant_a8_pair_bf16() {{
    unload_flydsl_act_rwht_quant_a8_g_bf16();
    unload_flydsl_act_rwht_quant_a8_pt_bf16();
}}

static Status launch_act_rwht_quant_a8_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    if (M == 0 || K == 0) return Status::ok();
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    int32_t rc = 0;
    if (eff_ag == 32 || eff_ag == 128) {{
        rc = {qg_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], M, K, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    }} else {{
        rc = {qpt_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], M, K, sum_g, rot_block, rot_seed, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}

static void init_linear_i4_w4a8_gemv_pair_bf16() {{
    init_act_rwht_quant_a8_pair_bf16();
    init_i4_gemv_all_bf16();
}}

static void unload_linear_i4_w4a8_gemv_pair_bf16() {{
    unload_act_rwht_quant_a8_pair_bf16();
    unload_i4_gemv_all_bf16();
}}

static Status launch_linear_i4_w4a8_preq_gemv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[3];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    const int32_t K = static_cast<int32_t>(wd.dims[1]);
    if (M == 0 || N == 0 || K == 0) return Status::ok();
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rc = call_best_i4_gemv_bf16(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i4_w4a8_preq gemv failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}

static Status launch_linear_i4_w4a8_common(void* const* bufs, const LaunchContext& ctx, bool use_wmma) {{
    const TensorDesc& xd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[1];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    if (M == 0 || N == 0 || K == 0) return Status::ok();

    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));

    const size_t xq_b = loom_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = loom_align256(static_cast<size_t>(M) * static_cast<size_t>(K / eff_ag) * sizeof(float));
    const size_t need = linear_i4_w4a8_workspace_bytes(M, K, w_g, eff_ag);
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "linear_i4_w4a8 workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;

    int32_t rc = 0;
    if (eff_ag == 32 || eff_ag == 128) {{
        rc = {qg_sym}_call(bufs[0], x_q, x_s, x_sum, M, K, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    }} else {{
        rc = {qpt_sym}_call(bufs[0], x_q, x_s, x_sum, M, K, sum_g, rot_block, rot_seed, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8 failed (rc=" + std::to_string(rc) + ")");
    }}
    if (use_wmma) {{
"""
    if has_wmma:
        wm_pc = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_pc_pt_bf16", wm_sym)
        wm_pc128 = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_pc_a128_bf16", wm_sym)
        wm_g128 = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_g32_a128_bf16", wm_sym)
        wm_g32 = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_g32_a32_bf16", wm_sym)
        out += f"""        if (w_g == K && eff_ag == K) {{
            rc = {wm_pc}_call(x_q, x_s, x_sum, bufs[1], bufs[2], bufs[3], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
        }} else if (w_g == K && eff_ag == 128) {{
            rc = {wm_pc128}_call(x_q, x_s, x_sum, bufs[1], bufs[2], bufs[3], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
        }} else if (w_g == 32 && eff_ag == 128) {{
            rc = {wm_g128}_call(x_q, x_s, x_sum, bufs[1], bufs[2], bufs[3], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
        }} else if (w_g == 32 && eff_ag == 32) {{
            rc = {wm_g32}_call(x_q, x_s, x_sum, bufs[1], bufs[2], bufs[3], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
        }} else {{
            rc = {wm_sym}_call(x_q, x_s, x_sum, bufs[1], bufs[2], bufs[3], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
        }}
"""
    else:
        out += """        return Status::error(StatusCode::Unsupported, "linear_i4_w4a8 wmma not linked");
"""
    out += """    } else {
        rc = call_best_i4_gemv_bf16(x_q, x_s, x_sum, bufs[1], bufs[2], bufs[3], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    }
    if (rc != FLYDSL_AOT_SUCCESS) {
        return Status::error(StatusCode::BackendError, "linear_i4_w4a8 compute failed (rc=" + std::to_string(rc) + ")");
    }
    return Status::ok();
}

static Status launch_linear_i4_w4a8_gemv_pair_bf16(void* const* bufs, const LaunchContext& ctx) {
    return launch_linear_i4_w4a8_common(bufs, ctx, false);
}
"""
    if has_wmma:
        wm_pc = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_pc_pt_bf16", wm_sym)
        wm_pc128 = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_pc_a128_bf16", wm_sym)
        wm_g128 = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_g32_a128_bf16", wm_sym)
        wm_g32 = _sym_or_fallback("flydsl_linear_i4_w4a8_wmma_g32_a32_bf16", wm_sym)
        out += f"""
static void init_i4_wmma_all_bf16() {{
    init_flydsl_linear_i4_w4a8_wmma_bf16();
    {"init_flydsl_linear_i4_w4a8_wmma_pc_pt_bf16();" if "flydsl_linear_i4_w4a8_wmma_pc_pt_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_wmma_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_wmma_pc_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_wmma_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_wmma_g32_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_wmma_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_wmma_g32_a32_bf16" in entry_ids else ""}
}}

static void unload_i4_wmma_all_bf16() {{
    unload_flydsl_linear_i4_w4a8_wmma_bf16();
    {"unload_flydsl_linear_i4_w4a8_wmma_pc_pt_bf16();" if "flydsl_linear_i4_w4a8_wmma_pc_pt_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_wmma_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_wmma_pc_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_wmma_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_wmma_g32_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_wmma_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_wmma_g32_a32_bf16" in entry_ids else ""}
}}

static void init_linear_i4_w4a8_wmma_pair_bf16() {{
    init_act_rwht_quant_a8_pair_bf16();
    init_i4_wmma_all_bf16();
}}

static void unload_linear_i4_w4a8_wmma_pair_bf16() {{
    unload_act_rwht_quant_a8_pair_bf16();
    unload_i4_wmma_all_bf16();
}}

static Status launch_linear_i4_w4a8_wmma_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    return launch_linear_i4_w4a8_common(bufs, ctx, true);
}}

static Status launch_linear_i4_w4a8_preq_wmma_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[3];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    const int32_t K = static_cast<int32_t>(wd.dims[1]);
    if (M == 0 || N == 0 || K == 0) return Status::ok();
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    int32_t rc = 0;
    if (w_g == K && eff_ag == K) {{
        rc = {wm_pc}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == K && eff_ag == 128) {{
        rc = {wm_pc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 128) {{
        rc = {wm_g128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 32) {{
        rc = {wm_g32}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else {{
        rc = {wm_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, N, K, w_g, eff_ag, sum_g, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i4_w4a8_preq wmma failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if has_rms:
        out += f"""
static Status launch_rmsnorm_rwht_quant_a8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    if (M == 0 || K == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t rc = {rms_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4],
        M, K, eps, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "rmsnorm_rwht_quant_a8 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if "flydsl_rmsnorm_bf16_rwht_quant_a8_bf16" in entry_ids:
        rmsb_sym = f"loom_aot_flydsl_rmsnorm_bf16_rwht_quant_a8_bf16_{arch}"
        out += f"""
static Status launch_rmsnorm_bf16_rwht_quant_a8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    if (M == 0 || K == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t rc = {rmsb_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4],
        M, K, eps, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "rmsnorm_rwht_quant_a8(bf16_round) failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if "flydsl_add_rmsnorm_rwht_quant_a8_bf16" in entry_ids:
        arms_sym = f"loom_aot_flydsl_add_rmsnorm_rwht_quant_a8_bf16_{arch}"
        out += f"""
static Status launch_add_rmsnorm_rwht_quant_a8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& hd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(hd.dims[hd.rank - 1]);
    size_t numel = 0;
    if (Status st = hd.numel(numel); !st) return st;
    const int32_t M = static_cast<int32_t>(numel / static_cast<size_t>(K));
    if (M == 0 || K == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t rc = {arms_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        M, K, eps, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "add_rmsnorm_rwht_quant_a8 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if "flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16" in entry_ids:
        armsb_sym = f"loom_aot_flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16_{arch}"
        out += f"""
static Status launch_add_rmsnorm_bf16_rwht_quant_a8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& hd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(hd.dims[hd.rank - 1]);
    size_t numel = 0;
    if (Status st = hd.numel(numel); !st) return st;
    const int32_t M = static_cast<int32_t>(numel / static_cast<size_t>(K));
    if (M == 0 || K == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t rc = {armsb_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        M, K, eps, eff_ag, sum_g, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "add_rmsnorm_rwht_quant_a8(bf16_round) failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if "flydsl_linear_i4_w4a8_qkv_bf16" in entry_ids:
        qkv_any = f"loom_aot_flydsl_linear_i4_w4a8_qkv_bf16_{arch}"
        qkv_pc = _sym_or_fallback("flydsl_linear_i4_w4a8_qkv_pc_pt_bf16", qkv_any)
        qkv_pc128 = _sym_or_fallback("flydsl_linear_i4_w4a8_qkv_pc_a128_bf16", qkv_any)
        qkv_g128 = _sym_or_fallback("flydsl_linear_i4_w4a8_qkv_g32_a128_bf16", qkv_any)
        qkv_g32 = _sym_or_fallback("flydsl_linear_i4_w4a8_qkv_g32_a32_bf16", qkv_any)
        out += f"""
static void init_i4_qkv_all_bf16() {{
    init_flydsl_linear_i4_w4a8_qkv_bf16();
    {"init_flydsl_linear_i4_w4a8_qkv_pc_pt_bf16();" if "flydsl_linear_i4_w4a8_qkv_pc_pt_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_qkv_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_qkv_pc_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_qkv_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_qkv_g32_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_qkv_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_qkv_g32_a32_bf16" in entry_ids else ""}
}}

static void unload_i4_qkv_all_bf16() {{
    unload_flydsl_linear_i4_w4a8_qkv_bf16();
    {"unload_flydsl_linear_i4_w4a8_qkv_pc_pt_bf16();" if "flydsl_linear_i4_w4a8_qkv_pc_pt_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_qkv_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_qkv_pc_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_qkv_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_qkv_g32_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_qkv_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_qkv_g32_a32_bf16" in entry_ids else ""}
}}

static Status launch_linear_i4_w4a8_qkv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t NQ = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t NK = static_cast<int32_t>(ctx.inputs[5].dims[0]);
    const int32_t NV = static_cast<int32_t>(ctx.inputs[7].dims[0]);
    const int32_t K = static_cast<int32_t>(ctx.inputs[3].dims[1]);
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    int32_t rc = 0;
    if (w_g == K && eff_ag == K) {{
        rc = {qkv_pc}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], NQ, NK, NV, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == K && eff_ag == 128) {{
        rc = {qkv_pc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], NQ, NK, NV, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 128) {{
        rc = {qkv_g128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], NQ, NK, NV, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 32) {{
        rc = {qkv_g32}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], NQ, NK, NV, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else {{
        rc = {qkv_any}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], NQ, NK, NV, K, w_g, eff_ag, sum_g, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i4_w4a8_qkv failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if "flydsl_linear_i4_w4a8_gu_silu_bf16" in entry_ids:
        gu_any = f"loom_aot_flydsl_linear_i4_w4a8_gu_silu_bf16_{arch}"
        gu_pc = _sym_or_fallback("flydsl_linear_i4_w4a8_gu_silu_pc_pt_bf16", gu_any)
        gu_pc128 = _sym_or_fallback("flydsl_linear_i4_w4a8_gu_silu_pc_a128_bf16", gu_any)
        gu_g128 = _sym_or_fallback("flydsl_linear_i4_w4a8_gu_silu_g32_a128_bf16", gu_any)
        gu_g32 = _sym_or_fallback("flydsl_linear_i4_w4a8_gu_silu_g32_a32_bf16", gu_any)
        out += f"""
static void init_i4_gu_silu_all_bf16() {{
    init_flydsl_linear_i4_w4a8_gu_silu_bf16();
    {"init_flydsl_linear_i4_w4a8_gu_silu_pc_pt_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_pc_pt_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gu_silu_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_pc_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gu_silu_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_g32_a128_bf16" in entry_ids else ""}
    {"init_flydsl_linear_i4_w4a8_gu_silu_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_g32_a32_bf16" in entry_ids else ""}
}}

static void unload_i4_gu_silu_all_bf16() {{
    unload_flydsl_linear_i4_w4a8_gu_silu_bf16();
    {"unload_flydsl_linear_i4_w4a8_gu_silu_pc_pt_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_pc_pt_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gu_silu_pc_a128_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_pc_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gu_silu_g32_a128_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_g32_a128_bf16" in entry_ids else ""}
    {"unload_flydsl_linear_i4_w4a8_gu_silu_g32_a32_bf16();" if "flydsl_linear_i4_w4a8_gu_silu_g32_a32_bf16" in entry_ids else ""}
}}

static Status launch_linear_i4_w4a8_gu_silu_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t N = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t K = static_cast<int32_t>(ctx.inputs[3].dims[1]);
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    int32_t rc = 0;
    if (w_g == K && eff_ag == K) {{
        rc = {gu_pc}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == K && eff_ag == 128) {{
        rc = {gu_pc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 128) {{
        rc = {gu_g128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 32) {{
        rc = {gu_g32}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], N, K, w_g, eff_ag, sum_g, ctx.stream);
    }} else {{
        rc = {gu_any}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], N, K, w_g, eff_ag, sum_g, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i4_w4a8_gu_silu failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    if {"flydsl_linear_i4_w4a8_gu_silu_q8_g32_a128_bf16", "flydsl_linear_i4_w4a8_gu_silu_q8_g32_a32_bf16", "flydsl_linear_i4_w4a8_gu_silu_q8_pc_a128_bf16"}.issubset(entry_ids):
        guq_g128 = f"loom_aot_flydsl_linear_i4_w4a8_gu_silu_q8_g32_a128_bf16_{arch}"
        guq_g32 = f"loom_aot_flydsl_linear_i4_w4a8_gu_silu_q8_g32_a32_bf16_{arch}"
        guq_pc128 = f"loom_aot_flydsl_linear_i4_w4a8_gu_silu_q8_pc_a128_bf16_{arch}"
        out += f"""
static void init_i4_gu_silu_q8_all_bf16() {{
    init_flydsl_linear_i4_w4a8_gu_silu_q8_g32_a128_bf16();
    init_flydsl_linear_i4_w4a8_gu_silu_q8_g32_a32_bf16();
    init_flydsl_linear_i4_w4a8_gu_silu_q8_pc_a128_bf16();
}}

static void unload_i4_gu_silu_q8_all_bf16() {{
    unload_flydsl_linear_i4_w4a8_gu_silu_q8_g32_a128_bf16();
    unload_flydsl_linear_i4_w4a8_gu_silu_q8_g32_a32_bf16();
    unload_flydsl_linear_i4_w4a8_gu_silu_q8_pc_a128_bf16();
}}

static Status launch_linear_i4_w4a8_gu_silu_q8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t N = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t K = static_cast<int32_t>(ctx.inputs[3].dims[1]);
    const int32_t w_g = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    const int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 128));
    const int32_t eff_ag = (raw_ag <= 0) ? K : raw_ag;
    const int32_t sum_g = (w_g < eff_ag) ? w_g : eff_ag;
    const int32_t orb = static_cast<int32_t>(ctx.attrs->get_i64("out_rot_block", 128));
    const int32_t ors = static_cast<int32_t>(ctx.attrs->get_i64("out_rot_seed", 1337));
    int32_t rc = 0;
    if (w_g == 32 && eff_ag == 128 && orb == 128) {{
        rc = {guq_g128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], N, K, w_g, eff_ag, sum_g, ors, ctx.stream);
    }} else if (w_g == 32 && eff_ag == 32 && orb == 0) {{
        rc = {guq_g32}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], N, K, w_g, eff_ag, sum_g, ors, ctx.stream);
    }} else if (w_g == K && eff_ag == 128 && orb == 128) {{
        rc = {guq_pc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], N, K, w_g, eff_ag, sum_g, ors, ctx.stream);
    }} else {{
        return Status::error(StatusCode::Unsupported, "linear_i4_w4a8_gu_silu_q8: unsupported mode");
    }}
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i4_w4a8_gu_silu_q8 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
"""
    return out


def _emit_linear_i4_w4a8_reg(entry_ids: set, arch: str) -> str:
    need = {
        "flydsl_act_rwht_quant_a8_g_bf16",
        "flydsl_act_rwht_quant_a8_pt_bf16",
        "flydsl_linear_i4_w4a8_gemv_bf16",
    }
    if not need.issubset(entry_ids):
        return ""
    has_wmma = "flydsl_linear_i4_w4a8_wmma_bf16" in entry_ids
    parts = [f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_gemv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            const TensorDesc& wd = (*q.inputs)[1];
            const int64_t K = xd.dims[xd.rank - 1];
            if (K <= 0 || (K % 32) != 0) return false;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 0) : 0;
            const int64_t ag = q.attrs ? q.attrs->get_i64("act_group_size", 32) : 32;
            if ((rb == 128 || ag == 32 || ag == 128) && (K % 128) != 0) return false;
            return wd.layout == LayoutKind::PackedI4NibbleK;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const TensorDesc& xd = (*q.inputs)[0];
            const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
            size_t x_numel = 0;
            if (!xd.numel(x_numel) || K <= 0) return 0;
            const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
            const int32_t w_g = q.attrs ? static_cast<int32_t>(q.attrs->get_i64("group_size", 32)) : 32;
            const int32_t a_g = q.attrs ? static_cast<int32_t>(q.attrs->get_i64("act_group_size", 32)) : 32;
            return linear_i4_w4a8_workspace_bytes(M, K, w_g, a_g);
        }};
        ke.launch = launch_linear_i4_w4a8_gemv_pair_bf16;
        ke.init_module = init_linear_i4_w4a8_gemv_pair_bf16;
        ke.unload_module = unload_linear_i4_w4a8_gemv_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""", f"""    if (const OpSchema* s = opset.resolve("core", "act_rwht_quant_a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_act_rwht_quant_a8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32, DType::INT32}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.launch = launch_act_rwht_quant_a8_pair_bf16;
        ke.init_module = init_act_rwht_quant_a8_pair_bf16;
        ke.unload_module = unload_act_rwht_quant_a8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""", f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8_preq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_preq_gemv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return q.inputs && q.inputs->size() == 5 && (*q.inputs)[3].layout == LayoutKind::PackedI4NibbleK;
        }};
        ke.launch = launch_linear_i4_w4a8_preq_gemv_bf16;
        ke.init_module = init_i4_gemv_all_bf16;
        ke.unload_module = unload_i4_gemv_all_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}"""]
    if has_wmma:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_wmma_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 220;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            const TensorDesc& wd = (*q.inputs)[1];
            const int64_t K = xd.dims[xd.rank - 1];
            size_t x_numel = 0;
            if (!xd.numel(x_numel) || K <= 0 || (K % 32) != 0) return false;
            const int64_t M = static_cast<int64_t>(x_numel / static_cast<size_t>(K));
            const int64_t N = wd.dims[0];
            if (M < 16 || N < 64 || (N % 64) != 0) return false;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 0) : 0;
            const int64_t ag = q.attrs ? q.attrs->get_i64("act_group_size", 32) : 32;
            if ((rb == 128 || ag == 32 || ag == 128) && (K % 128) != 0) return false;
            return wd.layout == LayoutKind::PackedI4NibbleK;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const TensorDesc& xd = (*q.inputs)[0];
            const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
            size_t x_numel = 0;
            if (!xd.numel(x_numel) || K <= 0) return 0;
            const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
            const int32_t w_g = q.attrs ? static_cast<int32_t>(q.attrs->get_i64("group_size", 32)) : 32;
            const int32_t a_g = q.attrs ? static_cast<int32_t>(q.attrs->get_i64("act_group_size", 32)) : 32;
            return linear_i4_w4a8_workspace_bytes(M, K, w_g, a_g);
        }};
        ke.launch = launch_linear_i4_w4a8_wmma_pair_bf16;
        ke.init_module = init_linear_i4_w4a8_wmma_pair_bf16;
        ke.unload_module = unload_linear_i4_w4a8_wmma_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8_preq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_preq_wmma_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 220;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 5) return false;
            const int64_t M = (*q.inputs)[0].dims[0];
            const int64_t N = (*q.inputs)[3].dims[0];
            const int64_t K = (*q.inputs)[3].dims[1];
            return M >= 64 && (M % 64) == 0 && N >= 64 && (N % 64) == 0 && K > 0 && (K % 32) == 0 &&
                   (*q.inputs)[3].layout == LayoutKind::PackedI4NibbleK;
        }};
        ke.launch = launch_linear_i4_w4a8_preq_wmma_bf16;
        ke.init_module = init_i4_wmma_all_bf16;
        ke.unload_module = unload_i4_wmma_all_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_rmsnorm_rwht_quant_a8_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "rmsnorm_rwht_quant_a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_rmsnorm_rwht_quant_a8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32, DType::INT32}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return !(q.attrs && q.attrs->get_bool("bf16_round", false));
        }};
        ke.launch = launch_rmsnorm_rwht_quant_a8_bf16;
        ke.init_module = init_flydsl_rmsnorm_rwht_quant_a8_bf16;
        ke.unload_module = unload_flydsl_rmsnorm_rwht_quant_a8_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_rmsnorm_bf16_rwht_quant_a8_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "rmsnorm_rwht_quant_a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_rmsnorm_bf16_rwht_quant_a8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32, DType::INT32}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 250;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return q.attrs && q.attrs->get_bool("bf16_round", false);
        }};
        ke.launch = launch_rmsnorm_bf16_rwht_quant_a8_bf16;
        ke.init_module = init_flydsl_rmsnorm_bf16_rwht_quant_a8_bf16;
        ke.unload_module = unload_flydsl_rmsnorm_bf16_rwht_quant_a8_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_linear_i4_w4a8_qkv_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8_qkv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_qkv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::INT4_SYM_G, DType::FP16, DType::INT4_SYM_G, DType::FP16, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return q.inputs && q.inputs->size() == 9 && (*q.inputs)[0].dims[0] == 1 &&
                   (*q.inputs)[3].layout == LayoutKind::PackedI4NibbleK &&
                   (*q.inputs)[5].layout == LayoutKind::PackedI4NibbleK &&
                   (*q.inputs)[7].layout == LayoutKind::PackedI4NibbleK;
        }};
        ke.launch = launch_linear_i4_w4a8_qkv_bf16;
        ke.init_module = init_i4_qkv_all_bf16;
        ke.unload_module = unload_i4_qkv_all_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_linear_i4_w4a8_gu_silu_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8_gu_silu", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_gu_silu_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::INT4_SYM_G, DType::FP16, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return q.inputs && q.inputs->size() == 7 && (*q.inputs)[0].dims[0] == 1 &&
                   (*q.inputs)[3].layout == LayoutKind::PackedI4NibbleK &&
                   (*q.inputs)[5].layout == LayoutKind::PackedI4NibbleK;
        }};
        ke.launch = launch_linear_i4_w4a8_gu_silu_bf16;
        ke.init_module = init_i4_gu_silu_all_bf16;
        ke.unload_module = unload_i4_gu_silu_all_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_add_rmsnorm_rwht_quant_a8_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "add_rmsnorm_rwht_quant_a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_add_rmsnorm_rwht_quant_a8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16, DType::INT32, DType::FP32, DType::INT32}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return !(q.attrs && q.attrs->get_bool("bf16_round", false));
        }};
        ke.launch = launch_add_rmsnorm_rwht_quant_a8_bf16;
        ke.init_module = init_flydsl_add_rmsnorm_rwht_quant_a8_bf16;
        ke.unload_module = unload_flydsl_add_rmsnorm_rwht_quant_a8_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "add_rmsnorm_rwht_quant_a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16, DType::INT32, DType::FP32, DType::INT32}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 250;
        ke.predicate = [](const KernelMatchQuery& q) {{
            return q.attrs && q.attrs->get_bool("bf16_round", false);
        }};
        ke.launch = launch_add_rmsnorm_bf16_rwht_quant_a8_bf16;
        ke.init_module = init_flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16;
        ke.unload_module = unload_flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if {"flydsl_linear_i4_w4a8_gu_silu_q8_g32_a128_bf16", "flydsl_linear_i4_w4a8_gu_silu_q8_g32_a32_bf16", "flydsl_linear_i4_w4a8_gu_silu_q8_pc_a128_bf16"}.issubset(entry_ids):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "linear_i4_w4a8_gu_silu_q8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i4_w4a8_gu_silu_q8_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::INT4_SYM_G, DType::FP16, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32, DType::INT32}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 7 || !q.attrs) return false;
            const int64_t K = (*q.inputs)[3].dims[1];
            const int64_t N = (*q.inputs)[3].dims[0];
            const int64_t wg = q.attrs->get_i64("group_size", 32);
            const int64_t ag = q.attrs->get_i64("act_group_size", 128);
            const int64_t owg = q.attrs->get_i64("out_group_size", 32);
            const int64_t oag = q.attrs->get_i64("out_act_group_size", 128);
            const int64_t orb = q.attrs->get_i64("out_rot_block", 128);
            if ((*q.inputs)[0].dims[0] != 1 || (*q.inputs)[3].layout != LayoutKind::PackedI4NibbleK || (*q.inputs)[5].layout != LayoutKind::PackedI4NibbleK) return false;
            if (wg == 32 && ag == 128 && owg == 32 && oag == 128 && orb == 128 && (N % 128) == 0) return true;
            if (wg == 32 && ag == 32 && owg == 32 && oag == 32 && orb == 0 && (N % 32) == 0) return true;
            if (wg == K && ag == 128 && owg == N && oag == 128 && orb == 128 && (N % 128) == 0) return true;
            return false;
        }};
        ke.launch = launch_linear_i4_w4a8_gu_silu_q8_bf16;
        ke.init_module = init_i4_gu_silu_q8_all_bf16;
        ke.unload_module = unload_i4_gu_silu_q8_all_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    return "\n".join(parts)


def _emit_moe_v2_cpp(entry_ids: set, arch: str) -> str:
    parts: List[str] = []

    def _has(kid: str) -> bool:
        return kid in entry_ids

    # 1. split_axis (2-way fused + 3..8-way slice copy)
    for dt in ("bf16", "fp32"):
        p2 = f"flydsl_split_axis_pair_{dt}"
        ps = f"flydsl_split_axis_slice_{dt}"
        if _has(p2) and _has(ps):
            sp2 = f"loom_aot_{p2}_{arch}"
            sps = f"loom_aot_{ps}_{arch}"
            parts.append(f"""
static void init_moe_split_axis_{dt}() {{
    init_{p2}();
    init_{ps}();
}}
static void unload_moe_split_axis_{dt}() {{
    unload_{p2}();
    unload_{ps}();
}}
static Status launch_split_axis_{dt}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    int64_t axis = ctx.attrs->get_i64("axis", 0);
    if (axis < 0) axis += static_cast<int64_t>(x.rank);
    const auto* sizes = ctx.attrs->get_i64_array("sizes");
    if (!sizes || sizes->size() < 2) {{
        return Status::error(StatusCode::InvalidArg, "split_axis: invalid sizes");
    }}
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= x.dims[static_cast<size_t>(i)];
    for (int64_t i = axis + 1; i < static_cast<int64_t>(x.rank); ++i) inner *= x.dims[static_cast<size_t>(i)];
    if (sizes->size() == 2) {{
        int32_t rc = {sp2}_call(bufs[0], bufs[1], bufs[2],
            static_cast<int32_t>(outer), static_cast<int32_t>((*sizes)[0]),
            static_cast<int32_t>((*sizes)[1]), static_cast<int32_t>(inner), ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "split_axis_pair failed (rc=" + std::to_string(rc) + ")");
        return Status::ok();
    }}
    int32_t s_total = static_cast<int32_t>(x.dims[static_cast<size_t>(axis)]);
    int32_t s_off = 0;
    for (size_t i = 0; i < sizes->size(); ++i) {{
        int32_t s_out = static_cast<int32_t>((*sizes)[i]);
        int32_t rc = {sps}_call(bufs[0], bufs[1 + i],
            static_cast<int32_t>(outer), s_total, s_off, s_out, static_cast<int32_t>(inner), ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "split_axis_slice failed (rc=" + std::to_string(rc) + ")");
        s_off += s_out;
    }}
    return Status::ok();
}}""")

    # 2. sigmoid_mul
    for dt in ("bf16", "fp32"):
        kid = f"flydsl_sigmoid_mul_{dt}"
        if _has(kid):
            sym = f"loom_aot_{kid}_{arch}"
            parts.append(f"""
static void init_moe_sigmoid_mul_{dt}() {{ init_{kid}(); }}
static void unload_moe_sigmoid_mul_{dt}() {{ unload_{kid}(); }}
static Status launch_sigmoid_mul_{dt}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& a = ctx.inputs[0];
    const TensorDesc& b = ctx.inputs[1];
    size_t n_total = 0;
    if (Status st = a.numel(n_total); !st) return st;
    int32_t last_d = static_cast<int32_t>(a.dims[a.rank - 1]);
    int32_t bc = (b.dims[b.rank - 1] == 1 && last_d > 1) ? 1 : 0;
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], static_cast<int32_t>(n_total), last_d, bc, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sigmoid_mul failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 3. moe_topk_route
    for dt in ("bf16", "fp32"):
        kid = f"flydsl_moe_topk_route_{dt}"
        if _has(kid):
            sym = f"loom_aot_{kid}_{arch}"
            parts.append(f"""
static void init_moe_topk_route_{dt}() {{ init_{kid}(); }}
static void unload_moe_topk_route_{dt}() {{ unload_{kid}(); }}
static Status launch_moe_topk_route_{dt}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& logits = ctx.inputs[0];
    const bool has_bias = (ctx.num_inputs == 2);
    void* p_l = bufs[0];
    void* p_bf = has_bias && ctx.inputs[1].dtype == DType::FP32 ? bufs[1] : p_l;
    void* p_bs = has_bias && ctx.inputs[1].dtype != DType::FP32 ? bufs[1] : p_l;
    void* p_ids = bufs[has_bias ? 2 : 1];
    void* p_w = bufs[has_bias ? 3 : 2];
    const std::string_view sf = ctx.attrs->get_string("score_fn", "softmax");
    int32_t score_mode = (sf == "sigmoid") ? 1 : 0;
    int32_t bias_mode = !has_bias ? 0 : (ctx.inputs[1].dtype == DType::FP32 ? 1 : 2);
    int32_t norm_topk = ctx.attrs->get_bool("norm_topk_prob", true) ? 1 : 0;
    int32_t rc = {sym}_call(p_l, p_bf, p_bs, p_ids, p_w,
        static_cast<int32_t>(logits.dims[0]), static_cast<int32_t>(logits.dims[1]),
        static_cast<int32_t>(ctx.attrs->get_i64("top_k", 1)),
        score_mode, bias_mode, norm_topk,
        static_cast<float>(ctx.attrs->get_f64("route_scale", 1.0)),
        static_cast<float>(ctx.attrs->get_f64("norm_eps", 1e-20)),
        ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_topk_route failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 4. moe_align_sort
    if _has("flydsl_moe_align_sort_int32"):
        sym = f"loom_aot_flydsl_moe_align_sort_int32_{arch}"
        parts.append(f"""
static void init_moe_align_sort() {{ init_flydsl_moe_align_sort_int32(); }}
static void unload_moe_align_sort() {{ unload_flydsl_moe_align_sort_int32(); }}
static Status launch_moe_align_sort(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[0];
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2],
        static_cast<int32_t>(ids.dims[0] * ids.dims[1]),
        static_cast<int32_t>(ctx.attrs->get_i64("num_experts", 1)),
        ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_align_sort failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 4b. moe_page_remap (GPU-managed LRU planner + 1-way mapped H2D multi-plane copy)
    if _has("flydsl_expert_page_plan_i32") and _has("flydsl_expert_copy_batch_i32"):
        plan_sym = f"loom_aot_flydsl_expert_page_plan_i32_{arch}"
        copy_sym = f"loom_aot_flydsl_expert_copy_batch_i32_{arch}"
        parts.append(f"""
static void init_moe_page_remap() {{
    init_flydsl_expert_page_plan_i32();
    init_flydsl_expert_copy_batch_i32();
}}
static void unload_moe_page_remap() {{
    unload_flydsl_expert_page_plan_i32();
    unload_flydsl_expert_copy_batch_i32();
}}
static size_t workspace_moe_page_remap(const KernelMatchQuery& q) {{
    const int64_t mm = q.attrs ? q.attrs->get_i64("max_moves", 1) : 1;
    const size_t raw = static_cast<size_t>(mm > 0 ? mm : 1) * 3u * sizeof(int32_t);
    return (raw + 255u) & ~size_t(255u);
}}
static Status launch_moe_page_remap(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[0];
    const int32_t n_req = static_cast<int32_t>(ids.dims[0] * ids.dims[1]);
    const int32_t ne = static_cast<int32_t>(ctx.attrs->get_i64("num_experts", 1));
    const int32_t nt = static_cast<int32_t>(ctx.attrs->get_i64("n_total", 1));
    const int32_t mm = static_cast<int32_t>(ctx.attrs->get_i64("max_moves", 1));
    const int32_t np = static_cast<int32_t>(ctx.attrs->get_i64("num_planes", 6));
    const int32_t sp = static_cast<int32_t>(ctx.attrs->get_i64("splits", 4));
    const int32_t su = static_cast<int32_t>(ctx.attrs->get_i64("src_total_u4", 0));
    const int32_t du = static_cast<int32_t>(ctx.attrs->get_i64("dst_total_u4", 0));
    if (!ctx.workspace || ctx.workspace_bytes < static_cast<size_t>(mm) * 3u * sizeof(int32_t)) {{
        return Status::error(StatusCode::InvalidArg, "moe_page_remap workspace too small");
    }}
    int32_t rc = {plan_sym}_call(bufs[0], bufs[4], bufs[5], ctx.workspace, n_req, ne, nt, mm, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_page_remap plan failed (rc=" + std::to_string(rc) + ")");
    rc = {copy_sym}_call(bufs[1], bufs[2], bufs[2], bufs[3], ctx.workspace, su, du, du, mm, np, sp, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_page_remap copy failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_les_tap_f32"):
        tap_sym = f"loom_aot_flydsl_les_tap_f32_{arch}"
        parts.append(f"""
static Status launch_les_tap(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t src_off = static_cast<int32_t>(ctx.attrs->get_i64("src_off", 0));
    const int32_t dst_off = static_cast<int32_t>(ctx.attrs->get_i64("dst_off", 0));
    const int32_t n_words = static_cast<int32_t>(ctx.attrs->get_i64("n_words", 0));
    const int32_t ring = static_cast<int32_t>(ctx.attrs->get_i64("ring_doorbell", 0));
    int32_t rc = {tap_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], src_off, dst_off, n_words, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "les_tap failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_expert_page_plan_les_i32") and _has("flydsl_expert_copy_batch_i32"):
        planl_sym = f"loom_aot_flydsl_expert_page_plan_les_i32_{arch}"
        copy_sym = f"loom_aot_flydsl_expert_copy_batch_i32_{arch}"
        parts.append(f"""
static void init_moe_page_remap_les() {{
    init_flydsl_expert_page_plan_les_i32();
    init_flydsl_expert_copy_batch_i32();
}}
static void unload_moe_page_remap_les() {{
    unload_flydsl_expert_page_plan_les_i32();
    unload_flydsl_expert_copy_batch_i32();
}}
static Status launch_moe_page_remap_les(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[0];
    const int32_t n_req = static_cast<int32_t>(ids.dims[0] * ids.dims[1]);
    const int32_t ne = static_cast<int32_t>(ctx.attrs->get_i64("num_experts", 1));
    const int32_t nt = static_cast<int32_t>(ctx.attrs->get_i64("n_total", 1));
    const int32_t mm = static_cast<int32_t>(ctx.attrs->get_i64("max_moves", 1));
    const int32_t np = static_cast<int32_t>(ctx.attrs->get_i64("num_planes", 4));
    const int32_t sp = static_cast<int32_t>(ctx.attrs->get_i64("splits", 4));
    const int32_t su = static_cast<int32_t>(ctx.attrs->get_i64("src_total_u4", 0));
    const int32_t du = static_cast<int32_t>(ctx.attrs->get_i64("dst_total_u4", 0));
    const int32_t pfk = static_cast<int32_t>(ctx.attrs->get_i64("pf_k", 1));
    if (!ctx.workspace || ctx.workspace_bytes < static_cast<size_t>(mm) * 3u * sizeof(int32_t)) {{
        return Status::error(StatusCode::InvalidArg, "moe_page_remap_les workspace too small");
    }}
    int32_t rc = {planl_sym}_call(bufs[0], bufs[4], bufs[7], ctx.workspace, bufs[5], bufs[6], n_req, ne, nt, mm, pfk, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_page_remap_les plan failed (rc=" + std::to_string(rc) + ")");
    rc = {copy_sym}_call(bufs[1], bufs[2], bufs[2], bufs[3], ctx.workspace, su, du, du, mm, np, sp, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_page_remap_les copy failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 4c. Native lossless NVFP4 MoE W4A8 kernels
    if _has("flydsl_moe_nvfp4_w13_silu_bf16") and _has("flydsl_moe_nvfp4_w13_silu_packed_bf16"):
        sym = f"loom_aot_flydsl_moe_nvfp4_w13_silu_bf16_{arch}"
        sym_p = f"loom_aot_flydsl_moe_nvfp4_w13_silu_packed_bf16_{arch}"
        parts.append(f"""
static void init_moe_nvfp4_w13_silu() {{
    init_flydsl_moe_nvfp4_w13_silu_bf16();
    init_flydsl_moe_nvfp4_w13_silu_packed_bf16();
}}
static void unload_moe_nvfp4_w13_silu() {{
    unload_flydsl_moe_nvfp4_w13_silu_packed_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_bf16();
}}
static Status launch_moe_nvfp4_w13_silu(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xq = ctx.inputs[0];
    const TensorDesc& ids = ctx.inputs[2];
    const TensorDesc& w = ctx.inputs[3];
    const int32_t M = static_cast<int32_t>(xq.dims[0]);
    const int32_t K = static_cast<int32_t>(xq.dims[1] * 4);
    const int32_t tk = static_cast<int32_t>(ids.dims[1]);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t I = static_cast<int32_t>(w.dims[1] / 2);
    const int32_t ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    if (ag != 32) {{
        return Status::error(StatusCode::Unsupported, "moe_nvfp4_w13_silu compiled kernel only supports act_group_size=32");
    }}
    const float gcap = static_cast<float>(ctx.attrs->get_f64("gate_softcap", 0.0));
    const float ucap = static_cast<float>(ctx.attrs->get_f64("up_softcap", 0.0));
    const bool packed = ctx.inputs[4].layout == LayoutKind::PackedFP8RowDelta;
    int32_t rc = 0;
    if (packed) {{
        rc = {sym_p}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
            M, tk, I, K, ag, gcap, ucap, E, ctx.stream);
    }} else {{
        rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
            M, tk, I, K, ag, gcap, ucap, E, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_w13_silu failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_moe_nvfp4_w2_reduce_bf16") and _has("flydsl_moe_nvfp4_w2_reduce_packed_bf16"):
        sym = f"loom_aot_flydsl_moe_nvfp4_w2_reduce_bf16_{arch}"
        sym_p = f"loom_aot_flydsl_moe_nvfp4_w2_reduce_packed_bf16_{arch}"
        parts.append(f"""
static void init_moe_nvfp4_w2_reduce() {{
    init_flydsl_moe_nvfp4_w2_reduce_bf16();
    init_flydsl_moe_nvfp4_w2_reduce_packed_bf16();
}}
static void unload_moe_nvfp4_w2_reduce() {{
    unload_flydsl_moe_nvfp4_w2_reduce_packed_bf16();
    unload_flydsl_moe_nvfp4_w2_reduce_bf16();
}}
static Status launch_moe_nvfp4_w2_reduce(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xq = ctx.inputs[0];
    const TensorDesc& ids = ctx.inputs[2];
    const TensorDesc& w = ctx.inputs[4];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t tk = static_cast<int32_t>(ids.dims[1]);
    const int32_t K = static_cast<int32_t>(xq.dims[2] * 4);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t H = static_cast<int32_t>(w.dims[1]);
    const int32_t ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 32));
    if (ag != 32) {{
        return Status::error(StatusCode::Unsupported, "moe_nvfp4_w2_reduce compiled kernel only supports act_group_size=32");
    }}
    const bool packed = ctx.inputs[5].layout == LayoutKind::PackedFP8RowDelta;
    int32_t rc = 0;
    if (packed) {{
        rc = {sym_p}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
            M, tk, H, K, ag, E, ctx.stream);
    }} else {{
        rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
            M, tk, H, K, ag, E, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_w2_reduce failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if (_has("flydsl_moe_align_sort_int32") and _has("flydsl_moe_build_tiles_int32") and
        _has("flydsl_moe_weighted_reduce_bf16") and
        _has("flydsl_moe_nvfp4_w13_silu_wmma_bf16") and _has("flydsl_moe_nvfp4_w13_silu_wmma_small_bf16") and
        _has("flydsl_moe_nvfp4_w2_wmma_bf16") and _has("flydsl_moe_nvfp4_w2_wmma_small_bf16") and
        _has("flydsl_moe_nvfp4_w13_silu_wmma_packed_bf16") and
        _has("flydsl_moe_nvfp4_w13_silu_wmma_small_packed_bf16") and
        _has("flydsl_moe_nvfp4_w2_wmma_packed_bf16") and
        _has("flydsl_moe_nvfp4_w2_wmma_small_packed_bf16")):
        s_sort = f"loom_aot_flydsl_moe_align_sort_int32_{arch}"
        s_bt = f"loom_aot_flydsl_moe_build_tiles_int32_{arch}"
        s_w13_l = f"loom_aot_flydsl_moe_nvfp4_w13_silu_wmma_bf16_{arch}"
        s_w13_s = f"loom_aot_flydsl_moe_nvfp4_w13_silu_wmma_small_bf16_{arch}"
        s_w2_l = f"loom_aot_flydsl_moe_nvfp4_w2_wmma_bf16_{arch}"
        s_w2_s = f"loom_aot_flydsl_moe_nvfp4_w2_wmma_small_bf16_{arch}"
        s_w13_lp = f"loom_aot_flydsl_moe_nvfp4_w13_silu_wmma_packed_bf16_{arch}"
        s_w13_sp = f"loom_aot_flydsl_moe_nvfp4_w13_silu_wmma_small_packed_bf16_{arch}"
        s_w2_lp = f"loom_aot_flydsl_moe_nvfp4_w2_wmma_packed_bf16_{arch}"
        s_w2_sp = f"loom_aot_flydsl_moe_nvfp4_w2_wmma_small_packed_bf16_{arch}"
        has_fp8_wmma = (
            _has("flydsl_moe_nvfp4_w13_silu_fp8_wmma_bf16") and
            _has("flydsl_moe_nvfp4_w13_silu_fp8_wmma_packed_bf16") and
            _has("flydsl_moe_nvfp4_w2_fp8_wmma_bf16") and
            _has("flydsl_moe_nvfp4_w2_fp8_wmma_packed_bf16")
        )
        s_w13_fl = f"loom_aot_flydsl_moe_nvfp4_w13_silu_fp8_wmma_bf16_{arch}"
        s_w13_flp = f"loom_aot_flydsl_moe_nvfp4_w13_silu_fp8_wmma_packed_bf16_{arch}"
        s_w2_fl = f"loom_aot_flydsl_moe_nvfp4_w2_fp8_wmma_bf16_{arch}"
        s_w2_flp = f"loom_aot_flydsl_moe_nvfp4_w2_fp8_wmma_packed_bf16_{arch}"
        fp8_init = """
    init_flydsl_moe_nvfp4_w13_silu_fp8_wmma_bf16();
    init_flydsl_moe_nvfp4_w13_silu_fp8_wmma_packed_bf16();
    init_flydsl_moe_nvfp4_w2_fp8_wmma_bf16();
    init_flydsl_moe_nvfp4_w2_fp8_wmma_packed_bf16();""" if has_fp8_wmma else ""
        fp8_unload = """
    unload_flydsl_moe_nvfp4_w2_fp8_wmma_packed_bf16();
    unload_flydsl_moe_nvfp4_w2_fp8_wmma_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_fp8_wmma_packed_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_fp8_wmma_bf16();""" if has_fp8_wmma else ""
        fp8_w13_p = f"{s_w13_flp}_call" if has_fp8_wmma else f"{s_w13_lp}_call"
        fp8_w13_d = f"{s_w13_fl}_call" if has_fp8_wmma else f"{s_w13_l}_call"
        fp8_w2_p = f"{s_w2_flp}_call" if has_fp8_wmma else f"{s_w2_lp}_call"
        fp8_w2_d = f"{s_w2_fl}_call" if has_fp8_wmma else f"{s_w2_l}_call"
        s_red = f"loom_aot_flydsl_moe_weighted_reduce_bf16_{arch}"
        parts.append(f"""
static void init_moe_nvfp4_bf16_wmma() {{
    init_flydsl_moe_align_sort_int32();
    init_flydsl_moe_build_tiles_int32();
    init_flydsl_moe_nvfp4_w13_silu_wmma_bf16();
    init_flydsl_moe_nvfp4_w13_silu_wmma_small_bf16();
    init_flydsl_moe_nvfp4_w2_wmma_bf16();
    init_flydsl_moe_nvfp4_w2_wmma_small_bf16();
    init_flydsl_moe_nvfp4_w13_silu_wmma_packed_bf16();
    init_flydsl_moe_nvfp4_w13_silu_wmma_small_packed_bf16();
    init_flydsl_moe_nvfp4_w2_wmma_packed_bf16();
    init_flydsl_moe_nvfp4_w2_wmma_small_packed_bf16();{fp8_init}
    init_flydsl_moe_weighted_reduce_bf16();
}}
static void unload_moe_nvfp4_bf16_wmma() {{
    unload_flydsl_moe_weighted_reduce_bf16();{fp8_unload}
    unload_flydsl_moe_nvfp4_w2_wmma_small_packed_bf16();
    unload_flydsl_moe_nvfp4_w2_wmma_packed_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_wmma_small_packed_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_wmma_packed_bf16();
    unload_flydsl_moe_nvfp4_w2_wmma_small_bf16();
    unload_flydsl_moe_nvfp4_w2_wmma_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_wmma_small_bf16();
    unload_flydsl_moe_nvfp4_w13_silu_wmma_bf16();
    unload_flydsl_moe_build_tiles_int32();
    unload_flydsl_moe_align_sort_int32();
}}
static size_t align256_nvfp4(size_t x) {{ return (x + 255u) & ~size_t(255u); }}
static size_t workspace_moe_nvfp4_bf16_wmma(const KernelMatchQuery& q) {{
    if (!q.inputs || q.inputs->size() < 9) return 0;
    const auto& ins = *q.inputs;
    const size_t M = static_cast<size_t>(ins[0].dims[0]);
    const size_t tk = static_cast<size_t>(ins[1].dims[1]);
    const size_t E = static_cast<size_t>(ins[3].dims[0]);
    const size_t I = static_cast<size_t>(ins[3].dims[1] / 2);
    const size_t H = static_cast<size_t>(ins[6].dims[1]);
    const size_t mp = M * tk;
    const size_t max_tiles = (mp + 31u) / 32u + E;
    return align256_nvfp4(mp * 4u) + align256_nvfp4((E + 1u) * 4u) +
           align256_nvfp4(max_tiles * 4u) * 2u + 256u +
           align256_nvfp4(mp * I * 2u) + align256_nvfp4(mp * H * 2u);
}}
static Status launch_moe_nvfp4_bf16_wmma(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w13 = ctx.inputs[3];
    const TensorDesc& ws13 = ctx.inputs[4];
    const TensorDesc& w2 = ctx.inputs[6];
    const TensorDesc& ws2 = ctx.inputs[7];
    const bool p13 = ws13.layout == LayoutKind::PackedFP8RowDelta;
    const bool p2 = ws2.layout == LayoutKind::PackedFP8RowDelta;
    if (p13 != p2) {{
        return Status::error(StatusCode::Unsupported, "moe_nvfp4_bf16_wmma mixed packed/dense scale layouts");
    }}
    const bool packed = p13;
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t K = static_cast<int32_t>(x.dims[1]);
    const int32_t tk = static_cast<int32_t>(ids.dims[1]);
    const int32_t E = static_cast<int32_t>(w13.dims[0]);
    const int32_t I = static_cast<int32_t>(w13.dims[1] / 2);
    const int32_t H = static_cast<int32_t>(w2.dims[1]);
    if (M <= 0 || tk <= 0 || E <= 0) return Status::ok();
    const size_t mp = static_cast<size_t>(M) * static_cast<size_t>(tk);
    const bool use_large = (M >= 384) && ((H % 128) == 0) && (((I * 2) % 128) == 0) && ((K % 128) == 0) && ((I % 128) == 0);
    const int32_t bm = use_large ? 96 : 32;
    const int32_t max_tiles = static_cast<int32_t>((mp + static_cast<size_t>(bm) - 1u) / static_cast<size_t>(bm) + static_cast<size_t>(E));
    const size_t b_slot = align256_nvfp4(mp * 4u);
    const size_t b_off = align256_nvfp4(static_cast<size_t>(E + 1) * 4u);
    const size_t b_tile = align256_nvfp4(static_cast<size_t>(max_tiles) * 4u);
    const size_t b_mid = align256_nvfp4(mp * static_cast<size_t>(I) * 2u);
    const size_t b_part = align256_nvfp4(mp * static_cast<size_t>(H) * 2u);
    if (!ctx.workspace || ctx.workspace_bytes < (b_slot + b_off + b_tile * 2u + 256u + b_mid + b_part)) {{
        return Status::error(StatusCode::OutOfMemory, "moe_nvfp4_bf16_wmma workspace too small");
    }}
    uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
    void* p_slot = ws; ws += b_slot;
    void* p_off = ws; ws += b_off;
    void* p_te = ws; ws += b_tile;
    void* p_tm = ws; ws += b_tile;
    void* p_tcnt = ws; ws += 256u;
    void* p_mid = ws; ws += b_mid;
    void* p_part = ws;
    const float gcap = static_cast<float>(ctx.attrs->get_f64("gate_softcap", 0.0));
    const float ucap = static_cast<float>(ctx.attrs->get_f64("up_softcap", 0.0));
    int32_t rc = {s_sort}_call(bufs[1], p_slot, p_off, M * tk, E, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_bf16_wmma align_sort failed (rc=" + std::to_string(rc) + ")");
    rc = {s_bt}_call(p_off, p_te, p_tm, p_tcnt, E, bm, max_tiles, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_bf16_wmma build_tiles failed (rc=" + std::to_string(rc) + ")");
    static const bool use_fp8_wmma = []() {{
        const char* e = std::getenv("LOOM_NVFP4_FP8_WMMA");
        return e && e[0] == '1';
    }}();
    if (packed) {{
        if (use_large) {{
            if (use_fp8_wmma) {{
                rc = {fp8_w13_p}(bufs[0], p_slot, p_off, p_te, p_tm, p_tcnt, bufs[3], bufs[4], bufs[5], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
            }} else {{
                rc = {s_w13_lp}_call(bufs[0], p_slot, p_off, p_te, p_tm, p_tcnt, bufs[3], bufs[4], bufs[5], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
            }}
        }} else {{
            rc = {s_w13_sp}_call(bufs[0], p_slot, p_off, p_te, p_tm, p_tcnt, bufs[3], bufs[4], bufs[5], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
        }}
    }} else {{
        if (use_large) {{
            if (use_fp8_wmma) {{
                rc = {fp8_w13_d}(bufs[0], p_slot, p_off, p_te, p_tm, p_tcnt, bufs[3], bufs[4], bufs[5], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
            }} else {{
                rc = {s_w13_l}_call(bufs[0], p_slot, p_off, p_te, p_tm, p_tcnt, bufs[3], bufs[4], bufs[5], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
            }}
        }} else {{
            rc = {s_w13_s}_call(bufs[0], p_slot, p_off, p_te, p_tm, p_tcnt, bufs[3], bufs[4], bufs[5], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
        }}
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_bf16_wmma w13 failed (rc=" + std::to_string(rc) + ")");
    if (packed) {{
        if (use_large) {{
            if (use_fp8_wmma) {{
                rc = {fp8_w2_p}(p_mid, p_slot, p_off, p_te, p_tm, p_tcnt, bufs[6], bufs[7], bufs[8], p_part, M, tk, E, H, I, ctx.stream);
            }} else {{
                rc = {s_w2_lp}_call(p_mid, p_slot, p_off, p_te, p_tm, p_tcnt, bufs[6], bufs[7], bufs[8], p_part, M, tk, E, H, I, ctx.stream);
            }}
        }} else {{
            rc = {s_w2_sp}_call(p_mid, p_slot, p_off, p_te, p_tm, p_tcnt, bufs[6], bufs[7], bufs[8], p_part, M, tk, E, H, I, ctx.stream);
        }}
    }} else {{
        if (use_large) {{
            if (use_fp8_wmma) {{
                rc = {fp8_w2_d}(p_mid, p_slot, p_off, p_te, p_tm, p_tcnt, bufs[6], bufs[7], bufs[8], p_part, M, tk, E, H, I, ctx.stream);
            }} else {{
                rc = {s_w2_l}_call(p_mid, p_slot, p_off, p_te, p_tm, p_tcnt, bufs[6], bufs[7], bufs[8], p_part, M, tk, E, H, I, ctx.stream);
            }}
        }} else {{
            rc = {s_w2_s}_call(p_mid, p_slot, p_off, p_te, p_tm, p_tcnt, bufs[6], bufs[7], bufs[8], p_part, M, tk, E, H, I, ctx.stream);
        }}
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_bf16_wmma w2 failed (rc=" + std::to_string(rc) + ")");
    rc = {s_red}_call(p_part, bufs[2], bufs[9], M, tk, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_nvfp4_bf16_wmma reduce failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 4d. Inkling-2-Mini kernels
    if _has("flydsl_inkling_attn_res_fp32"):
        sym = f"loom_aot_flydsl_inkling_attn_res_fp32_{arch}"
        parts.append(f"""
static void init_inkling_attn_res() {{ init_flydsl_inkling_attn_res_fp32(); }}
static void unload_inkling_attn_res() {{ unload_flydsl_inkling_attn_res_fp32(); }}
static Status launch_inkling_attn_res(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& s0 = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(s0.dims[0]);
    const int32_t H = static_cast<int32_t>(s0.dims[1]);
    const int32_t ns = static_cast<int32_t>(ctx.attrs->get_i64("num_sources", 1));
    const int32_t nq = static_cast<int32_t>(ctx.attrs->get_i64("nq", 1));
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    void* o0 = bufs[6];
    void* o1 = (nq >= 2) ? bufs[7] : o0;
    void* o2 = (nq >= 3) ? bufs[8] : o0;
    void* o3 = (nq >= 4) ? bufs[9] : o0;
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], o0, o1, o2, o3, M, H, ns, nq, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_attn_res failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_msg_gate_fp32"):
        sym = f"loom_aot_flydsl_inkling_msg_gate_fp32_{arch}"
        has_fast_mg = all(_has(k) for k in (
            "flydsl_inkling_msg_gate_norm_cat_fp32",
            "flydsl_inkling_msg_gate_down_gemv_bf16",
            "flydsl_inkling_msg_gate_down_wmma_bf16",
            "flydsl_inkling_msg_gate_apply_gemv_fp32",
            "flydsl_inkling_msg_gate_apply_tiled_fp32",
        ))
        has_mg_m1_fast = all(_has(k) for k in (
            "flydsl_inkling_msg_gate_m1_norm_down_fp32",
            "flydsl_inkling_msg_gate_m1_apply_v4_fp32",
        ))
        if has_fast_mg:
            snc = f"loom_aot_flydsl_inkling_msg_gate_norm_cat_fp32_{arch}"
            sdg = f"loom_aot_flydsl_inkling_msg_gate_down_gemv_bf16_{arch}"
            sdw = f"loom_aot_flydsl_inkling_msg_gate_down_wmma_bf16_{arch}"
            sag = f"loom_aot_flydsl_inkling_msg_gate_apply_gemv_fp32_{arch}"
            sat = f"loom_aot_flydsl_inkling_msg_gate_apply_tiled_fp32_{arch}"
            sm1nd = f"loom_aot_flydsl_inkling_msg_gate_m1_norm_down_fp32_{arch}" if has_mg_m1_fast else ""
            sm1ap = f"loom_aot_flydsl_inkling_msg_gate_m1_apply_v4_fp32_{arch}" if has_mg_m1_fast else ""
            parts.append(f"""
static void init_inkling_msg_gate() {{
    init_flydsl_inkling_msg_gate_fp32();
    init_flydsl_inkling_msg_gate_norm_cat_fp32();
    init_flydsl_inkling_msg_gate_down_gemv_bf16();
    init_flydsl_inkling_msg_gate_down_wmma_bf16();
    init_flydsl_inkling_msg_gate_apply_gemv_fp32();
    init_flydsl_inkling_msg_gate_apply_tiled_fp32();
{"    init_flydsl_inkling_msg_gate_m1_norm_down_fp32();\n    init_flydsl_inkling_msg_gate_m1_apply_v4_fp32();" if has_mg_m1_fast else ""}
}}
static void unload_inkling_msg_gate() {{
{"    unload_flydsl_inkling_msg_gate_m1_apply_v4_fp32();\n    unload_flydsl_inkling_msg_gate_m1_norm_down_fp32();" if has_mg_m1_fast else ""}
    unload_flydsl_inkling_msg_gate_apply_tiled_fp32();
    unload_flydsl_inkling_msg_gate_apply_gemv_fp32();
    unload_flydsl_inkling_msg_gate_down_wmma_bf16();
    unload_flydsl_inkling_msg_gate_down_gemv_bf16();
    unload_flydsl_inkling_msg_gate_norm_cat_fp32();
    unload_flydsl_inkling_msg_gate_fp32();
}}
static size_t align256_mg(size_t x) {{ return (x + 255u) & ~size_t(255u); }}
static size_t workspace_inkling_msg_gate(const KernelMatchQuery& q) {{
    if (!q.inputs || q.inputs->size() < 3) return 0;
    const auto& ins = *q.inputs;
    const size_t M = static_cast<size_t>(ins[0].dims[0]);
    const size_t H = static_cast<size_t>(ins[0].dims[1]);
    const size_t R = static_cast<size_t>(ins[2].dims[0]);
    if (R != 64u || (H % 8u) != 0u) return 0;
    return align256_mg(M * 2u * H * 2u) + align256_mg(M * R * 2u);
}}
static Status launch_inkling_msg_gate(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& hs = ctx.inputs[0];
    const TensorDesc& dw = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(hs.dims[0]);
    const int32_t H = static_cast<int32_t>(hs.dims[1]);
    const int32_t R = static_cast<int32_t>(dw.dims[0]);
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    if (M <= 0 || H <= 0) return Status::ok();
    const size_t b_cat = align256_mg(static_cast<size_t>(M) * 2u * static_cast<size_t>(H) * 2u);
    const size_t b_g = align256_mg(static_cast<size_t>(M) * static_cast<size_t>(R) * 2u);
    if (R == 64 && ((H % 8) == 0) && ctx.workspace && ctx.workspace_bytes >= (b_cat + b_g)) {{
        uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
        void* p_cat = ws;
        void* p_g = ws + b_cat;
        int32_t rc = 0;
        if (M < 16 && H <= 4096 && ((H % 16) == 0) && {int(has_mg_m1_fast)}) {{
            {f"rc = {sm1nd}_call(bufs[0], bufs[1], bufs[2], p_g, M, H, R, eps, ctx.stream);" if has_mg_m1_fast else ""}
            if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate m1_norm_down failed (rc=" + std::to_string(rc) + ")");
            {f"rc = {sm1ap}_call(bufs[0], bufs[1], p_g, bufs[3], bufs[4], bufs[5], M, H, R, ctx.stream);" if has_mg_m1_fast else ""}
            if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate m1_apply_v4 failed (rc=" + std::to_string(rc) + ")");
            return Status::ok();
        }}
        rc = {snc}_call(bufs[0], bufs[1], p_cat, M, H, eps, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate norm_cat failed (rc=" + std::to_string(rc) + ")");
        if (M >= 16) {{
            rc = {sdw}_call(p_cat, bufs[2], p_g, M, 2 * H, R, ctx.stream);
            if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate down_wmma failed (rc=" + std::to_string(rc) + ")");
            rc = {sat}_call(bufs[0], bufs[1], p_g, bufs[3], bufs[4], bufs[5], M, H, R, ctx.stream);
        }} else {{
            rc = {sdg}_call(p_cat, bufs[2], p_g, M, 2 * H, R, ctx.stream);
            if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate down_gemv failed (rc=" + std::to_string(rc) + ")");
            rc = {sag}_call(bufs[0], bufs[1], p_g, bufs[3], bufs[4], bufs[5], M, H, R, ctx.stream);
        }}
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate apply failed (rc=" + std::to_string(rc) + ")");
        return Status::ok();
    }}
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, H, R, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")
        else:
            parts.append(f"""
static void init_inkling_msg_gate() {{ init_flydsl_inkling_msg_gate_fp32(); }}
static void unload_inkling_msg_gate() {{ unload_flydsl_inkling_msg_gate_fp32(); }}
static size_t workspace_inkling_msg_gate(const KernelMatchQuery&) {{ return 0; }}
static Status launch_inkling_msg_gate(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& hs = ctx.inputs[0];
    const TensorDesc& dw = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(hs.dims[0]);
    const int32_t H = static_cast<int32_t>(hs.dims[1]);
    const int32_t R = static_cast<int32_t>(dw.dims[0]);
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, H, R, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_msg_gate failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_shortconv_static_bf16") and _has("flydsl_inkling_shortconv_dyn_bf16"):
        syms = f"loom_aot_flydsl_inkling_shortconv_static_bf16_{arch}"
        symd = f"loom_aot_flydsl_inkling_shortconv_dyn_bf16_{arch}"
        parts.append(f"""
static void init_inkling_shortconv() {{ init_flydsl_inkling_shortconv_static_bf16(); init_flydsl_inkling_shortconv_dyn_bf16(); }}
static void unload_inkling_shortconv() {{ unload_flydsl_inkling_shortconv_static_bf16(); unload_flydsl_inkling_shortconv_dyn_bf16(); }}
static Status launch_inkling_shortconv(void* const* bufs, const LaunchContext& ctx) {{
    const bool dyn = ctx.attrs->get_bool("dynamic", false);
    const TensorDesc& x = ctx.inputs[0];
    const TensorDesc& st = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    const int32_t sw = static_cast<int32_t>(st.dims[0]);
    const int32_t hd = static_cast<int32_t>(ctx.attrs->get_i64("head_dim", 128));
    const int32_t nh = static_cast<int32_t>(ctx.attrs->get_i64("n_heads", 8));
    int32_t rc = 0;
    if (!dyn) {{
        rc = {syms}_call(bufs[0], bufs[1], bufs[0], bufs[2], bufs[3], bufs[4], M, C, hd, nh, sw, ctx.stream);
    }} else {{
        rc = {symd}_call(bufs[0], bufs[1], bufs[4], bufs[2], bufs[3], bufs[5], M, C, hd, nh, sw, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_shortconv failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_norm_clip_bf16"):
        sym = f"loom_aot_flydsl_inkling_norm_clip_bf16_{arch}"
        parts.append(f"""
static void init_inkling_norm_clip() {{ init_flydsl_inkling_norm_clip_bf16(); }}
static void unload_inkling_norm_clip() {{ unload_flydsl_inkling_norm_clip_bf16(); }}
static Status launch_inkling_norm_clip(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t NH = static_cast<int32_t>(x.dims[1]);
    const int32_t D = static_cast<int32_t>(x.dims[2]);
    const int32_t mode = static_cast<int32_t>(ctx.attrs->get_i64("mode", 0));
    const int32_t usc = ctx.attrs->get_bool("use_scale", false) ? 1 : 0;
    const int32_t ulg = ctx.attrs->get_bool("use_log", false) ? 1 : 0;
    const float th = static_cast<float>(ctx.attrs->get_f64("thresh", 22.627416997969522));
    const float al = static_cast<float>(ctx.attrs->get_f64("alpha", 0.1));
    const float nf = static_cast<float>(ctx.attrs->get_f64("n_floor", 8192.0));
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], M, NH, D, mode, usc, ulg, th, al, nf, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_norm_clip failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_kv_append_bf16"):
        sym = f"loom_aot_flydsl_inkling_kv_append_bf16_{arch}"
        parts.append(f"""
static void init_inkling_kv_append() {{ init_flydsl_inkling_kv_append_bf16(); }}
static void unload_inkling_kv_append() {{ unload_flydsl_inkling_kv_append_bf16(); }}
static Status launch_inkling_kv_append(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& k = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(k.dims[0]);
    const int32_t KVH = static_cast<int32_t>(k.dims[1]);
    const int32_t D = static_cast<int32_t>(k.dims[2]);
    const int32_t cap = static_cast<int32_t>(kc.dims[0]);
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], M, KVH, D, cap, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_kv_append failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_kv_append_i8_bf16"):
        sym = f"loom_aot_flydsl_inkling_kv_append_i8_bf16_{arch}"
        parts.append(f"""
static void init_inkling_kv_append_i8() {{ init_flydsl_inkling_kv_append_i8_bf16(); }}
static void unload_inkling_kv_append_i8() {{ unload_flydsl_inkling_kv_append_i8_bf16(); }}
static Status launch_inkling_kv_append_i8(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& k = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(k.dims[0]);
    const int32_t KVH = static_cast<int32_t>(k.dims[1]);
    const int32_t D = static_cast<int32_t>(k.dims[2]);
    const int32_t cap = static_cast<int32_t>(kc.dims[0]);
    if (M <= 0) return Status::ok();
    if (D != 128) return Status::error(StatusCode::Unsupported, "inkling_kv_append_i8 requires head_dim == 128");
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], M, KVH, cap, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_kv_append_i8 failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_sdpa_combine_bf16"):
        parts.append("""
static int g_inkling_sdpa_combine_ref = 0;
static void inkling_sdpa_combine_acquire() {
    if (g_inkling_sdpa_combine_ref++ == 0) init_flydsl_inkling_sdpa_combine_bf16();
}
static void inkling_sdpa_combine_release() {
    if (g_inkling_sdpa_combine_ref > 0 && --g_inkling_sdpa_combine_ref == 0) unload_flydsl_inkling_sdpa_combine_bf16();
}""")

    if _has("flydsl_inkling_sdpa_bf16"):
        sym = f"loom_aot_flydsl_inkling_sdpa_bf16_{arch}"
        have_fast_sdpa = all(_has(k) for k in (
            "flydsl_inkling_sdpa_decode_splitk_bf16",
            "flydsl_inkling_sdpa_wmma_bf16",
            "flydsl_inkling_sdpa_combine_bf16",
        ))
        if have_fast_sdpa:
            sds = f"loom_aot_flydsl_inkling_sdpa_decode_splitk_bf16_{arch}"
            swm = f"loom_aot_flydsl_inkling_sdpa_wmma_bf16_{arch}"
            scb = f"loom_aot_flydsl_inkling_sdpa_combine_bf16_{arch}"
            parts.append(f"""
static void init_inkling_sdpa() {{
    init_flydsl_inkling_sdpa_bf16();
    init_flydsl_inkling_sdpa_decode_splitk_bf16();
    init_flydsl_inkling_sdpa_wmma_bf16();
    inkling_sdpa_combine_acquire();
}}
static void unload_inkling_sdpa() {{
    inkling_sdpa_combine_release();
    unload_flydsl_inkling_sdpa_wmma_bf16();
    unload_flydsl_inkling_sdpa_decode_splitk_bf16();
    unload_flydsl_inkling_sdpa_bf16();
}}
static inline size_t align256_sdpa(size_t x) {{ return (x + 255u) & ~size_t(255u); }}
static inline int32_t inkling_sdpa_splits(int32_t M, int32_t KVH, int32_t cap) {{
    if (M < 16) return (cap >= 2048) ? 32 : 16;
    const int32_t q_blks = (M * 3 + 95) / 96;
    const int32_t gx = q_blks * KVH;
    return (gx < 32) ? 4 : 1;
}}
static size_t workspace_inkling_sdpa(const KernelMatchQuery& q) {{
    if (!q.inputs || q.inputs->size() < 5) return 0;
    const auto& ins = *q.inputs;
    const int32_t M = static_cast<int32_t>(ins[0].dims[0]);
    const int32_t NH = static_cast<int32_t>(ins[0].dims[1]);
    const int32_t D = static_cast<int32_t>(ins[0].dims[2]);
    const int32_t KVH = static_cast<int32_t>(ins[1].dims[1]);
    const int32_t cap = static_cast<int32_t>(ins[1].dims[0]);
    const int32_t dr = static_cast<int32_t>(ins[4].dims[0]);
    if (M <= 0 || D != 128 || dr != 16 || KVH <= 0 || NH != KVH * 3) return 0;
    const int32_t nsp = inkling_sdpa_splits(M, KVH, cap);
    if (nsp <= 1) return 0;
    const size_t n = static_cast<size_t>(nsp) * static_cast<size_t>(M) * static_cast<size_t>(NH);
    return align256_sdpa(n * 128u * 4u) + align256_sdpa(n * 4u) + align256_sdpa(n * 4u);
}}
static Status launch_inkling_sdpa(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[1];
    const TensorDesc& rp = ctx.inputs[4];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t NH = static_cast<int32_t>(q.dims[1]);
    const int32_t D = static_cast<int32_t>(q.dims[2]);
    const int32_t KVH = static_cast<int32_t>(kc.dims[1]);
    const int32_t cap = static_cast<int32_t>(kc.dims[0]);
    const int32_t dr = static_cast<int32_t>(rp.dims[0]);
    const int32_t sw = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t re = static_cast<int32_t>(ctx.attrs->get_i64("rel_extent", 1024));
    const float sc = static_cast<float>(ctx.attrs->get_f64("scaling", 0.08838834764831845));
    if (M <= 0) return Status::ok();
    const bool has_kv_in = (ctx.num_inputs >= 10u);
    void* out_ptr = has_kv_in ? bufs[10] : bufs[8];
    void* kin_ptr = has_kv_in ? bufs[8] : bufs[1];
    void* vin_ptr = has_kv_in ? bufs[9] : bufs[2];
    const int32_t use_kv_in = has_kv_in ? 1 : 0;
    if (D == 128 && dr == 16 && KVH > 0 && NH == KVH * 3) {{
        const int32_t nsp = inkling_sdpa_splits(M, KVH, cap);
        if (nsp <= 1) {{
            // M >= 256 (gx >= 64): direct sink+gate fused BF16 output, zero workspace.
            int32_t rc = {swm}_call(
                bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], out_ptr,
                out_ptr, out_ptr, out_ptr, kin_ptr, vin_ptr,
                M, NH, KVH, cap, sw, re, sc, 1, use_kv_in, ctx.stream);
            if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa wmma failed (rc=" + std::to_string(rc) + ")");
            return Status::ok();
        }}
        const size_t n = static_cast<size_t>(nsp) * static_cast<size_t>(M) * static_cast<size_t>(NH);
        const size_t b_acc = align256_sdpa(n * 128u * 4u);
        const size_t b_m = align256_sdpa(n * 4u);
        const size_t b_l = align256_sdpa(n * 4u);
        if (ctx.workspace && ctx.workspace_bytes >= b_acc + b_m + b_l) {{
            uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
            void* p_acc = ws; ws += b_acc;
            void* p_m = ws; ws += b_m;
            void* p_l = ws;
            int32_t rc = 0;
            if (M < 16) {{
                if (has_kv_in) return Status::error(StatusCode::Unsupported, "inkling_sdpa k_in/v_in requires M >= 16");
                rc = {sds}_call(
                    bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[7],
                    p_acc, p_m, p_l,
                    M, NH, KVH, cap, sw, re, sc, nsp, ctx.stream);
                if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa decode_splitk failed (rc=" + std::to_string(rc) + ")");
            }} else {{
                rc = {swm}_call(
                    bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], out_ptr,
                    p_acc, p_m, p_l, kin_ptr, vin_ptr,
                    M, NH, KVH, cap, sw, re, sc, nsp, use_kv_in, ctx.stream);
                if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa wmma failed (rc=" + std::to_string(rc) + ")");
            }}
            rc = {scb}_call(p_acc, p_m, p_l, bufs[5], bufs[6], bufs[7], out_ptr, M, NH, nsp, ctx.stream);
            if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa combine failed (rc=" + std::to_string(rc) + ")");
            return Status::ok();
        }}
    }}
    if (has_kv_in) return Status::error(StatusCode::Unsupported, "inkling_sdpa fallback does not support k_in/v_in");
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], out_ptr,
        M, NH, KVH, D, cap, sw, re, dr, sc, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")
        else:
            parts.append(f"""
static void init_inkling_sdpa() {{ init_flydsl_inkling_sdpa_bf16(); }}
static void unload_inkling_sdpa() {{ unload_flydsl_inkling_sdpa_bf16(); }}
static size_t workspace_inkling_sdpa(const KernelMatchQuery&) {{ return 0; }}
static Status launch_inkling_sdpa(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[1];
    const TensorDesc& rp = ctx.inputs[4];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t NH = static_cast<int32_t>(q.dims[1]);
    const int32_t D = static_cast<int32_t>(q.dims[2]);
    const int32_t KVH = static_cast<int32_t>(kc.dims[1]);
    const int32_t cap = static_cast<int32_t>(kc.dims[0]);
    const int32_t dr = static_cast<int32_t>(rp.dims[0]);
    const int32_t sw = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t re = static_cast<int32_t>(ctx.attrs->get_i64("rel_extent", 1024));
    const float sc = static_cast<float>(ctx.attrs->get_f64("scaling", 0.08838834764831845));
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
        M, NH, KVH, D, cap, sw, re, dr, sc, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_sdpa_decode_splitk_i8_bf16") and _has("flydsl_inkling_sdpa_wmma_i8_bf16") and _has("flydsl_inkling_sdpa_combine_bf16"):
        sds8 = f"loom_aot_flydsl_inkling_sdpa_decode_splitk_i8_bf16_{arch}"
        swm8 = f"loom_aot_flydsl_inkling_sdpa_wmma_i8_bf16_{arch}"
        scb8 = f"loom_aot_flydsl_inkling_sdpa_combine_bf16_{arch}"
        parts.append(f"""
static void init_inkling_sdpa_i8() {{
    init_flydsl_inkling_sdpa_decode_splitk_i8_bf16();
    init_flydsl_inkling_sdpa_wmma_i8_bf16();
    inkling_sdpa_combine_acquire();
}}
static void unload_inkling_sdpa_i8() {{
    inkling_sdpa_combine_release();
    unload_flydsl_inkling_sdpa_wmma_i8_bf16();
    unload_flydsl_inkling_sdpa_decode_splitk_i8_bf16();
}}
static inline size_t align256_sdpa_i8(size_t x) {{ return (x + 255u) & ~size_t(255u); }}
static inline int32_t inkling_sdpa_i8_splits(int32_t M, int32_t KVH, int32_t cap) {{
    if (M < 16) {{
        if (cap >= 16384) return 64;
        return (cap >= 2048) ? 32 : 16;
    }}
    const int32_t q_blks = (M * 3 + 95) / 96;
    const int32_t gx = q_blks * KVH;
    return (gx < 32) ? 4 : 1;
}}
static size_t workspace_inkling_sdpa_i8(const KernelMatchQuery& q) {{
    if (!q.inputs || q.inputs->size() < 7) return 0;
    const auto& ins = *q.inputs;
    const int32_t M = static_cast<int32_t>(ins[0].dims[0]);
    const int32_t NH = static_cast<int32_t>(ins[0].dims[1]);
    const int32_t D = static_cast<int32_t>(ins[0].dims[2]);
    const int32_t KVH = static_cast<int32_t>(ins[1].dims[1]);
    const int32_t cap = static_cast<int32_t>(ins[1].dims[0]);
    const int32_t dr = static_cast<int32_t>(ins[6].dims[0]);
    if (M <= 0 || D != 128 || dr != 16 || KVH <= 0 || NH != KVH * 3) return 0;
    const int32_t nsp = inkling_sdpa_i8_splits(M, KVH, cap);
    if (nsp <= 1) return 0;
    const size_t n = static_cast<size_t>(nsp) * static_cast<size_t>(M) * static_cast<size_t>(NH);
    return align256_sdpa_i8(n * 128u * 4u) + align256_sdpa_i8(n * 4u) + align256_sdpa_i8(n * 4u);
}}
static Status launch_inkling_sdpa_i8(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& kc = ctx.inputs[1];
    const TensorDesc& rp = ctx.inputs[6];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t NH = static_cast<int32_t>(q.dims[1]);
    const int32_t D = static_cast<int32_t>(q.dims[2]);
    const int32_t KVH = static_cast<int32_t>(kc.dims[1]);
    const int32_t cap = static_cast<int32_t>(kc.dims[0]);
    const int32_t dr = static_cast<int32_t>(rp.dims[0]);
    const int32_t sw = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t re = static_cast<int32_t>(ctx.attrs->get_i64("rel_extent", 1024));
    const float sc = static_cast<float>(ctx.attrs->get_f64("scaling", 0.08838834764831845));
    if (M <= 0) return Status::ok();
    if (D != 128 || dr != 16 || KVH <= 0 || NH != KVH * 3) {{
        return Status::error(StatusCode::Unsupported, "inkling_sdpa_i8 requires D=128, dr=16, GQA=3");
    }}
    const bool has_kv_in = (ctx.num_inputs >= 12u);
    void* out_ptr = has_kv_in ? bufs[12] : bufs[10];
    void* kin_ptr = has_kv_in ? bufs[10] : bufs[0];
    void* vin_ptr = has_kv_in ? bufs[11] : bufs[0];
    const int32_t use_kv_in = has_kv_in ? 1 : 0;
    const int32_t nsp = inkling_sdpa_i8_splits(M, KVH, cap);
    if (nsp <= 1) {{
        int32_t rc = {swm8}_call(
            bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], out_ptr,
            out_ptr, out_ptr, out_ptr, kin_ptr, vin_ptr,
            M, NH, KVH, cap, sw, re, sc, 1, use_kv_in, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa_i8 wmma failed (rc=" + std::to_string(rc) + ")");
        return Status::ok();
    }}
    const size_t n = static_cast<size_t>(nsp) * static_cast<size_t>(M) * static_cast<size_t>(NH);
    const size_t b_acc = align256_sdpa_i8(n * 128u * 4u);
    const size_t b_m = align256_sdpa_i8(n * 4u);
    const size_t b_l = align256_sdpa_i8(n * 4u);
    if (!ctx.workspace || ctx.workspace_bytes < b_acc + b_m + b_l) {{
        return Status::error(StatusCode::OutOfMemory, "inkling_sdpa_i8 workspace too small");
    }}
    uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
    void* p_acc = ws; ws += b_acc;
    void* p_m = ws; ws += b_m;
    void* p_l = ws;
    int32_t rc = 0;
    if (M < 16) {{
        if (has_kv_in) return Status::error(StatusCode::Unsupported, "inkling_sdpa_i8 k_in/v_in requires M >= 16");
        rc = {sds8}_call(
            bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[9],
            p_acc, p_m, p_l,
            M, NH, KVH, cap, sw, re, sc, nsp, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa_i8 decode_splitk failed (rc=" + std::to_string(rc) + ")");
    }} else {{
        rc = {swm8}_call(
            bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], out_ptr,
            p_acc, p_m, p_l, kin_ptr, vin_ptr,
            M, NH, KVH, cap, sw, re, sc, nsp, use_kv_in, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa_i8 wmma failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {scb8}_call(p_acc, p_m, p_l, bufs[7], bufs[8], bufs[9], out_ptr, M, NH, nsp, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_sdpa_i8 combine failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_moe_i8_w13_silu_wmma_bf16") and _has("flydsl_inkling_moe_i8_w2_wmma_bf16") and \
       _has("flydsl_act_rwht_quant_a8_pt_bf16") and _has("flydsl_moe_align_sort_int32") and _has("flydsl_moe_weighted_reduce_bf16"):
        qpt = f"loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_{arch}"
        srt = f"loom_aot_flydsl_moe_align_sort_int32_{arch}"
        sw13 = f"loom_aot_flydsl_inkling_moe_i8_w13_silu_wmma_bf16_{arch}"
        sw2 = f"loom_aot_flydsl_inkling_moe_i8_w2_wmma_bf16_{arch}"
        sred = f"loom_aot_flydsl_moe_weighted_reduce_bf16_{arch}"
        parts.append(f"""
static void init_inkling_moe_i8_wmma() {{
    init_flydsl_act_rwht_quant_a8_pt_bf16();
    init_flydsl_moe_align_sort_int32();
    init_flydsl_inkling_moe_i8_w13_silu_wmma_bf16();
    init_flydsl_inkling_moe_i8_w2_wmma_bf16();
    init_flydsl_moe_weighted_reduce_bf16();
}}
static void unload_inkling_moe_i8_wmma() {{
    unload_flydsl_moe_weighted_reduce_bf16();
    unload_flydsl_inkling_moe_i8_w2_wmma_bf16();
    unload_flydsl_inkling_moe_i8_w13_silu_wmma_bf16();
    unload_flydsl_moe_align_sort_int32();
    unload_flydsl_act_rwht_quant_a8_pt_bf16();
}}
static size_t align256_i8w(size_t x) {{ return (x + 255u) & ~size_t(255u); }}
static size_t workspace_inkling_moe_i8_wmma(const KernelMatchQuery& q) {{
    if (!q.inputs || q.inputs->size() < 7) return 0;
    const auto& ins = *q.inputs;
    const size_t M = static_cast<size_t>(ins[0].dims[0]);
    const size_t K = static_cast<size_t>(ins[0].dims[1]);
    const size_t tk = static_cast<size_t>(ins[1].dims[1]);
    const size_t E = static_cast<size_t>(ins[3].dims[0]);
    const size_t I = static_cast<size_t>(ins[3].dims[1] / 2);
    const size_t H = static_cast<size_t>(ins[5].dims[1]);
    const size_t mp = M * tk;
    return align256_i8w(M * (K / 4u) * 4u) + align256_i8w(M * 4u) + align256_i8w(M * 4u) +
           align256_i8w(mp * 4u) + align256_i8w((E + 1u) * 4u) +
           align256_i8w(mp * I * 2u) +
           align256_i8w(mp * (I / 4u) * 4u) + align256_i8w(mp * 4u) + align256_i8w(mp * 4u) +
           align256_i8w(mp * H * 2u);
}}
static Status launch_inkling_moe_i8_wmma(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const TensorDesc& ids = ctx.inputs[1];
    const TensorDesc& w13 = ctx.inputs[3];
    const TensorDesc& w2 = ctx.inputs[5];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t K = static_cast<int32_t>(x.dims[1]);
    const int32_t tk = static_cast<int32_t>(ids.dims[1]);
    const int32_t E = static_cast<int32_t>(w13.dims[0]);
    const int32_t I = static_cast<int32_t>(w13.dims[1] / 2);
    const int32_t H = static_cast<int32_t>(w2.dims[1]);
    if (M <= 0 || tk <= 0 || E <= 0) return Status::ok();
    const size_t mp = static_cast<size_t>(M) * static_cast<size_t>(tk);
    const size_t b_xq = align256_i8w(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * 4u);
    const size_t b_xs = align256_i8w(static_cast<size_t>(M) * 4u);
    const size_t b_xsum = align256_i8w(static_cast<size_t>(M) * 4u);
    const size_t b_slot = align256_i8w(mp * 4u);
    const size_t b_off = align256_i8w(static_cast<size_t>(E + 1) * 4u);
    const size_t b_mid = align256_i8w(mp * static_cast<size_t>(I) * 2u);
    const size_t b_mq = align256_i8w(mp * static_cast<size_t>(I / 4) * 4u);
    const size_t b_ms = align256_i8w(mp * 4u);
    const size_t b_msum = align256_i8w(mp * 4u);
    const size_t b_part = align256_i8w(mp * static_cast<size_t>(H) * 2u);
    const size_t total = b_xq + b_xs + b_xsum + b_slot + b_off + b_mid + b_mq + b_ms + b_msum + b_part;
    if (!ctx.workspace || ctx.workspace_bytes < total) {{
        return Status::error(StatusCode::OutOfMemory, "inkling_moe_i8_wmma workspace too small");
    }}
    uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
    void* p_xq = ws; ws += b_xq;
    void* p_xs = ws; ws += b_xs;
    void* p_xsum = ws; ws += b_xsum;
    void* p_slot = ws; ws += b_slot;
    void* p_off = ws; ws += b_off;
    void* p_mid = ws; ws += b_mid;
    void* p_mq = ws; ws += b_mq;
    void* p_ms = ws; ws += b_ms;
    void* p_msum = ws; ws += b_msum;
    void* p_part = ws;
    const float gcap = static_cast<float>(ctx.attrs->get_f64("gate_softcap", 4.0));
    const float ucap = static_cast<float>(ctx.attrs->get_f64("up_softcap", 25.0));
    int32_t rc = {qpt}_call(bufs[0], p_xq, p_xs, p_xsum, M, K, K, 0, 0, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_wmma quant x failed (rc=" + std::to_string(rc) + ")");
    rc = {srt}_call(bufs[1], p_slot, p_off, M * tk, E, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_wmma align_sort failed (rc=" + std::to_string(rc) + ")");
    rc = {sw13}_call(p_xq, p_xs, p_slot, p_off, bufs[3], bufs[4], p_mid, M, tk, E, I, K, gcap, ucap, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_wmma w13 failed (rc=" + std::to_string(rc) + ")");
    rc = {qpt}_call(p_mid, p_mq, p_ms, p_msum, M * tk, I, I, 0, 0, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_wmma quant mid failed (rc=" + std::to_string(rc) + ")");
    rc = {sw2}_call(p_mq, p_ms, p_slot, p_off, bufs[5], bufs[6], p_part, M, tk, E, H, I, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_wmma w2 failed (rc=" + std::to_string(rc) + ")");
    rc = {sred}_call(p_part, bufs[2], bufs[7], M, tk, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_wmma reduce failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_moe_i8_w13_silu_bf16"):
        sym = f"loom_aot_flydsl_inkling_moe_i8_w13_silu_bf16_{arch}"
        parts.append(f"""
static void init_inkling_moe_i8_w13_silu() {{ init_flydsl_inkling_moe_i8_w13_silu_bf16(); }}
static void unload_inkling_moe_i8_w13_silu() {{ unload_flydsl_inkling_moe_i8_w13_silu_bf16(); }}
static Status launch_inkling_moe_i8_w13_silu(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xq = ctx.inputs[0];
    const TensorDesc& ids = ctx.inputs[2];
    const TensorDesc& w = ctx.inputs[3];
    const int32_t M = static_cast<int32_t>(xq.dims[0]);
    const int32_t K = static_cast<int32_t>(xq.dims[1] * 4);
    const int32_t tk = static_cast<int32_t>(ids.dims[1]);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t I = static_cast<int32_t>(w.dims[1] / 2);
    const float gcap = static_cast<float>(ctx.attrs->get_f64("gate_softcap", 4.0));
    const float ucap = static_cast<float>(ctx.attrs->get_f64("up_softcap", 25.0));
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, tk, I, K, gcap, ucap, E, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_w13_silu failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_moe_i8_w2_reduce_bf16"):
        sym = f"loom_aot_flydsl_inkling_moe_i8_w2_reduce_bf16_{arch}"
        parts.append(f"""
static void init_inkling_moe_i8_w2_reduce() {{ init_flydsl_inkling_moe_i8_w2_reduce_bf16(); }}
static void unload_inkling_moe_i8_w2_reduce() {{ unload_flydsl_inkling_moe_i8_w2_reduce_bf16(); }}
static Status launch_inkling_moe_i8_w2_reduce(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xq = ctx.inputs[0];
    const TensorDesc& ids = ctx.inputs[2];
    const TensorDesc& w = ctx.inputs[4];
    const int32_t M = static_cast<int32_t>(ids.dims[0]);
    const int32_t tk = static_cast<int32_t>(ids.dims[1]);
    const int32_t K = static_cast<int32_t>(xq.dims[2] * 4);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t H = static_cast<int32_t>(w.dims[1]);
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], M, tk, H, K, E, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_moe_i8_w2_reduce failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_softcap_bf16"):
        sym = f"loom_aot_flydsl_inkling_softcap_bf16_{arch}"
        parts.append(f"""
static void init_inkling_softcap() {{ init_flydsl_inkling_softcap_bf16(); }}
static void unload_inkling_softcap() {{ unload_flydsl_inkling_softcap_bf16(); }}
static Status launch_inkling_softcap(void* const* bufs, const LaunchContext& ctx) {{
    int64_t n = 1;
    for (uint32_t i = 0; i < ctx.inputs[0].rank; ++i) n *= ctx.inputs[0].dims[i];
    const float cap = static_cast<float>(ctx.attrs->get_f64("cap", 30.0));
    const float scale = static_cast<float>(ctx.attrs->get_f64("scale", 1.0));
    int32_t rc = {sym}_call(bufs[0], bufs[1], static_cast<int32_t>(n), cap, scale, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "softcap failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    for kid, nm, out_dt in (("flydsl_inkling_cast_f32_bf16", "f32_bf16", "bf16"),
                            ("flydsl_inkling_cast_bf16_f32", "bf16_f32", "fp32")):
        if _has(kid):
            sym = f"loom_aot_{kid}_{arch}"
            parts.append(f"""
static void init_inkling_cast_{nm}() {{ init_{kid}(); }}
static void unload_inkling_cast_{nm}() {{ unload_{kid}(); }}
static Status launch_inkling_cast_{nm}(void* const* bufs, const LaunchContext& ctx) {{
    int64_t n = 1;
    for (uint32_t i = 0; i < ctx.inputs[0].rank; ++i) n *= ctx.inputs[0].dims[i];
    int32_t rc = {sym}_call(bufs[0], bufs[1], static_cast<int32_t>(n), ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "cast failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_rmsnorm_f32_bf16"):
        sym = f"loom_aot_flydsl_inkling_rmsnorm_f32_bf16_{arch}"
        has_rmsv4 = _has("flydsl_inkling_rmsnorm_f32_v4_bf16")
        symv4 = f"loom_aot_flydsl_inkling_rmsnorm_f32_v4_bf16_{arch}" if has_rmsv4 else ""
        parts.append(f"""
static void init_inkling_rmsnorm_f32() {{
    init_flydsl_inkling_rmsnorm_f32_bf16();
{"    init_flydsl_inkling_rmsnorm_f32_v4_bf16();" if has_rmsv4 else ""}
}}
static void unload_inkling_rmsnorm_f32() {{
{"    unload_flydsl_inkling_rmsnorm_f32_v4_bf16();" if has_rmsv4 else ""}
    unload_flydsl_inkling_rmsnorm_f32_bf16();
}}
static Status launch_inkling_rmsnorm_f32(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t M = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t H = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    if (M <= 0 || H <= 0) return Status::ok();
    int32_t rc = 0;
    if (H <= 4096 && ((H % 4) == 0) && {int(has_rmsv4)}) {{
        {f"rc = {symv4}_call(bufs[0], bufs[1], bufs[2], M, H, eps, ctx.stream);" if has_rmsv4 else ""}
    }} else {{
        rc = {sym}_call(bufs[0], bufs[1], bufs[2], M, H, eps, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_rmsnorm_f32 failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_shortconv_m1_res_bf16"):
        sym = f"loom_aot_flydsl_inkling_shortconv_m1_res_bf16_{arch}"
        parts.append(f"""
static void init_inkling_shortconv_res() {{ init_flydsl_inkling_shortconv_m1_res_bf16(); }}
static void unload_inkling_shortconv_res() {{ unload_flydsl_inkling_shortconv_m1_res_bf16(); }}
static Status launch_inkling_shortconv_res(void* const* bufs, const LaunchContext& ctx) {{
    const bool has_res = (ctx.num_inputs >= 5u);
    const int32_t M = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t C = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const int32_t sw = static_cast<int32_t>(ctx.inputs[2].dims[0]);
    const int32_t rb = ctx.attrs->get_bool("round_bf16", false) ? 1 : 0;
    void* res_ptr = has_res ? bufs[4] : bufs[2];
    void* out_ptr = has_res ? bufs[5] : bufs[4];
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], res_ptr, out_ptr, M, C, sw, has_res ? 1 : 0, rb, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_shortconv_res failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_shortconv_m1_nc_static_bf16") and _has("flydsl_inkling_shortconv_m1_nc_dyn_bf16"):
        syms = f"loom_aot_flydsl_inkling_shortconv_m1_nc_static_bf16_{arch}"
        symd = f"loom_aot_flydsl_inkling_shortconv_m1_nc_dyn_bf16_{arch}"
        parts.append(f"""
static void init_inkling_shortconv_nc() {{
    init_flydsl_inkling_shortconv_m1_nc_static_bf16();
    init_flydsl_inkling_shortconv_m1_nc_dyn_bf16();
}}
static void unload_inkling_shortconv_nc() {{
    unload_flydsl_inkling_shortconv_m1_nc_dyn_bf16();
    unload_flydsl_inkling_shortconv_m1_nc_static_bf16();
}}
static Status launch_inkling_shortconv_nc(void* const* bufs, const LaunchContext& ctx) {{
    const bool dyn = ctx.attrs->get_bool("dynamic", false);
    const int32_t M = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t KVH = static_cast<int32_t>(ctx.attrs->get_i64("n_heads", 8));
    const int32_t sw = static_cast<int32_t>(ctx.inputs[2].dims[0]);
    const int32_t mode = static_cast<int32_t>(ctx.attrs->get_i64("mode", 1));
    const float th = static_cast<float>(ctx.attrs->get_f64("thresh", 22.627416997969522));
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    int32_t rc = 0;
    if (!dyn) {{
        rc = {syms}_call(bufs[0], bufs[1], bufs[0], bufs[2], bufs[3], bufs[4], M, KVH, sw, mode, th, eps, ctx.stream);
    }} else {{
        rc = {symd}_call(bufs[0], bufs[1], bufs[4], bufs[2], bufs[3], bufs[5], M, KVH, sw, mode, th, eps, ctx.stream);
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_shortconv_nc failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    if _has("flydsl_inkling_router_m1_bf16"):
        sym = f"loom_aot_flydsl_inkling_router_m1_bf16_{arch}"
        parts.append(f"""
static void init_inkling_router_bf16() {{ init_flydsl_inkling_router_m1_bf16(); }}
static void unload_inkling_router_bf16() {{ unload_flydsl_inkling_router_m1_bf16(); }}
static Status launch_inkling_router_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t N = static_cast<int32_t>(ctx.inputs[1].dims[0]);
    const int32_t K = static_cast<int32_t>(ctx.inputs[1].dims[1]);
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "inkling_router_bf16 failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 5. moe_weighted_reduce
    for dt in ("bf16", "fp32"):
        kid = f"flydsl_moe_weighted_reduce_{dt}"
        if _has(kid):
            sym = f"loom_aot_{kid}_{arch}"
            parts.append(f"""
static void init_moe_weighted_reduce_{dt}() {{ init_{kid}(); }}
static void unload_moe_weighted_reduce_{dt}() {{ unload_{kid}(); }}
static Status launch_moe_weighted_reduce_{dt}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2],
        static_cast<int32_t>(x.dims[0]), static_cast<int32_t>(x.dims[1]),
        static_cast<int32_t>(x.dims[2]), ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_weighted_reduce failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 5b. fused M=1 g32_a128 down + weighted reduce
    if _has("flydsl_moe_i4_down_reduce_bf16"):
        sym = f"loom_aot_flydsl_moe_i4_down_reduce_bf16_{arch}"
        parts.append(f"""
static void init_moe_i4_down_reduce_bf16() {{ init_flydsl_moe_i4_down_reduce_bf16(); }}
static void unload_moe_i4_down_reduce_bf16() {{ unload_flydsl_moe_i4_down_reduce_bf16(); }}
static Status launch_moe_i4_down_reduce_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& ids = ctx.inputs[3];
    const TensorDesc& wd = ctx.inputs[5];
    const int32_t m_i = static_cast<int32_t>(ids.dims[0]);
    const int32_t top_k = static_cast<int32_t>(ids.dims[1]);
    const int32_t e_i = static_cast<int32_t>(wd.dims[0]);
    const int32_t h_dim = static_cast<int32_t>(wd.dims[1]);
    const int32_t k_dim = static_cast<int32_t>(wd.dims[2]);
    int32_t wg = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 128));
    int32_t ag = (raw_ag <= 0) ? k_dim : raw_ag;
    int32_t sg = (wg < ag) ? wg : ag;
    if (m_i != 1 || wg != 32 || ag != 128) {{
        return Status::error(StatusCode::Unsupported, "moe_i4_w4a8_down_reduce requires M=1 g32_a128");
    }}
    int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "moe_i4_w4a8_down_reduce failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}""")

    # 6. moe_i4_w4a8_gu_silu_q8 (direct + grouped)
    gu_ids = [
        "flydsl_moe_i4_gu_q8_g32_a128_bf16",
        "flydsl_moe_i4_gu_q8_g32_a32_bf16",
        "flydsl_moe_i4_gu_q8_pc_a128_bf16",
        "flydsl_moe_i4_gu_q8_grp_g32_a128_bf16",
        "flydsl_moe_i4_gu_q8_grp_g32_a32_bf16",
        "flydsl_moe_i4_gu_q8_grp_pc_a128_bf16",
    ]
    gu_wm_ids = [
        "flydsl_moe_i4_gu_q8_wmma_g32_a128_bf16",
        "flydsl_moe_i4_gu_q8_wmma_pc_a128_bf16",
    ]
    has_gu_wm = all(_has(k) for k in gu_wm_ids)
    if all(_has(k) for k in gu_ids):
        dg128, dg32, dpc128, gg128, gg32, gpc128 = [f"loom_aot_{k}_{arch}" for k in gu_ids]
        wgg128 = f"loom_aot_{gu_wm_ids[0]}_{arch}" if has_gu_wm else gg128
        wgpc128 = f"loom_aot_{gu_wm_ids[1]}_{arch}" if has_gu_wm else gpc128
        inits = " ".join(f"init_{k}();" for k in (gu_ids + (gu_wm_ids if has_gu_wm else [])))
        unloads = " ".join(f"unload_{k}();" for k in (gu_ids + (gu_wm_ids if has_gu_wm else [])))
        parts.append(f"""
static void init_moe_i4_gu_q8_bf16() {{ {inits} }}
static void unload_moe_i4_gu_q8_bf16() {{ {unloads} }}
static Status launch_moe_i4_gu_q8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const bool grouped = (ctx.num_inputs == 10);
    const TensorDesc& ids = ctx.inputs[3];
    const TensorDesc& wg_t = ctx.inputs[4];
    int32_t m_i = static_cast<int32_t>(ids.dims[0]);
    int32_t top_k = static_cast<int32_t>(ids.dims[1]);
    int32_t e_i = static_cast<int32_t>(wg_t.dims[0]);
    int32_t i_dim = static_cast<int32_t>(wg_t.dims[1]);
    int32_t k_dim = static_cast<int32_t>(wg_t.dims[2]);
    int32_t wg = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 128));
    int32_t ag = (raw_ag <= 0) ? k_dim : raw_ag;
    int32_t sg = (wg < ag) ? wg : ag;
    int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("out_rot_seed", 1337));
    void* p_sts = grouped ? bufs[8] : bufs[3];
    void* p_eo = grouped ? bufs[9] : bufs[3];
    const size_t ob = grouped ? 10u : 8u;
    const bool use_wmma = grouped && ((k_dim % 128) == 0) && ((i_dim % 128) == 0) && (m_i >= 4);
    int32_t rc = 0;
    if (wg == 32 && ag == 128) {{
        const bool fast_grp = !use_wmma || (m_i <= 15);
        rc = grouped
            ? (fast_grp ? {gg128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream)
                        : {wgg128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream))
            : {dg128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream);
    }} else if (wg == 32 && ag == 32) {{
        rc = grouped
            ? {gg32}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream)
            : {dg32}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream);
    }} else if (wg == k_dim && ag == 128) {{
        rc = grouped
            ? (use_wmma ? {wgpc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream)
                        : {gpc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream))
            : {dpc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], bufs[6], bufs[7], bufs[ob], bufs[ob+1], bufs[ob+2], m_i, e_i, i_dim, k_dim, top_k, wg, ag, sg, rot_seed, ctx.stream);
    }} else {{
        return Status::error(StatusCode::Unsupported, "moe_i4_w4a8_gu_silu_q8: unsupported (wg, ag) mode");
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_i4_w4a8_gu_silu_q8 failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    # 7. moe_i4_w4a8_down (direct + grouped)
    dn_ids = [
        "flydsl_moe_i4_down_g32_a128_bf16",
        "flydsl_moe_i4_down_g32_a32_bf16",
        "flydsl_moe_i4_down_pc_a128_bf16",
        "flydsl_moe_i4_down_pc_pt_bf16",
        "flydsl_moe_i4_down_grp_g32_a128_bf16",
        "flydsl_moe_i4_down_grp_g32_a32_bf16",
        "flydsl_moe_i4_down_grp_pc_a128_bf16",
        "flydsl_moe_i4_down_grp_pc_pt_bf16",
    ]
    dn_wm_ids = [
        "flydsl_moe_i4_down_wmma_g32_a128_bf16",
        "flydsl_moe_i4_down_wmma_g32_a32_bf16",
        "flydsl_moe_i4_down_wmma_pc_a128_bf16",
        "flydsl_moe_i4_down_wmma_pc_pt_bf16",
    ]
    has_dn_wm = all(_has(k) for k in dn_wm_ids)
    if all(_has(k) for k in dn_ids):
        dg128, dg32, dpc128, dpcpt, gg128, gg32, gpc128, gpcpt = [f"loom_aot_{k}_{arch}" for k in dn_ids]
        wgg128, wgg32, wgpc128, wgpcpt = ([f"loom_aot_{k}_{arch}" for k in dn_wm_ids] if has_dn_wm else [gg128, gg32, gpc128, gpcpt])
        inits = " ".join(f"init_{k}();" for k in (dn_ids + (dn_wm_ids if has_dn_wm else [])))
        unloads = " ".join(f"unload_{k}();" for k in (dn_ids + (dn_wm_ids if has_dn_wm else [])))
        parts.append(f"""
static void init_moe_i4_down_bf16() {{ {inits} }}
static void unload_moe_i4_down_bf16() {{ {unloads} }}
static Status launch_moe_i4_down_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const bool grouped = (ctx.num_inputs == 8);
    const TensorDesc& ids = ctx.inputs[3];
    const TensorDesc& wd_t = ctx.inputs[4];
    int32_t m_i = static_cast<int32_t>(ids.dims[0]);
    int32_t top_k = static_cast<int32_t>(ids.dims[1]);
    int32_t e_i = static_cast<int32_t>(wd_t.dims[0]);
    int32_t h_dim = static_cast<int32_t>(wd_t.dims[1]);
    int32_t k_dim = static_cast<int32_t>(wd_t.dims[2]);
    int32_t wg = static_cast<int32_t>(ctx.attrs->get_i64("group_size", 32));
    int32_t raw_ag = static_cast<int32_t>(ctx.attrs->get_i64("act_group_size", 128));
    int32_t ag = (raw_ag <= 0) ? k_dim : raw_ag;
    int32_t sg = (wg < ag) ? wg : ag;
    void* p_sts = grouped ? bufs[6] : bufs[3];
    void* p_eo = grouped ? bufs[7] : bufs[3];
    void* p_y = bufs[grouped ? 8 : 6];
    const bool use_wmma = grouped && ((k_dim % 128) == 0) && ((h_dim % 128) == 0) && (m_i >= 4);
    int32_t rc = 0;
    if (wg == 32 && ag == 128) {{
        const bool fast_grp = !use_wmma || (m_i <= 15);
        rc = grouped
            ? (fast_grp ? {gg128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream)
                        : {wgg128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream))
            : {dg128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream);
    }} else if (wg == 32 && ag == 32) {{
        rc = grouped
            ? (use_wmma ? {wgg32}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream)
                        : {gg32}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream))
            : {dg32}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream);
    }} else if (wg == k_dim && ag == 128) {{
        const bool fast_grp = !use_wmma || (m_i <= 8);
        rc = grouped
            ? (fast_grp ? {gpc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream)
                        : {wgpc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream))
            : {dpc128}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream);
    }} else if (wg == k_dim && ag == k_dim) {{
        rc = grouped
            ? (use_wmma ? {wgpcpt}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream)
                        : {gpcpt}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream))
            : {dpcpt}_call(bufs[0], bufs[1], bufs[2], bufs[3], p_sts, p_eo, bufs[4], bufs[5], p_y, m_i, e_i, h_dim, k_dim, top_k, wg, ag, sg, ctx.stream);
    }} else {{
        return Status::error(StatusCode::Unsupported, "moe_i4_w4a8_down: unsupported (wg, ag) mode");
    }}
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_i4_w4a8_down failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}""")

    return "\n".join(parts)


def _emit_moe_v2_reg(entry_ids: set, arch: str) -> str:
    parts: List[str] = []

    def _has(kid: str) -> bool:
        return kid in entry_ids

    for dt, dt_cpp in (("bf16", "DType::BF16"), ("fp32", "DType::FP32")):
        if _has(f"flydsl_split_axis_pair_{dt}") and _has(f"flydsl_split_axis_slice_{dt}"):
            for nout in range(2, 9):
                outs = ", ".join([dt_cpp] * nout)
                parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "split_axis", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_split_axis_{nout}_{dt}";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {{{dt_cpp}}};
        ke.output_dtypes = {{{outs}}};
        ke.launch = launch_split_axis_{dt};
        ke.init_module = init_moe_split_axis_{dt};
        ke.unload_module = unload_moe_split_axis_{dt};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    for dt, dt_cpp in (("bf16", "DType::BF16"), ("fp32", "DType::FP32")):
        if _has(f"flydsl_sigmoid_mul_{dt}"):
            parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sigmoid_mul", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_sigmoid_mul_{dt}";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {{{dt_cpp}, {dt_cpp}}};
        ke.output_dtypes = {{{dt_cpp}}};
        ke.launch = launch_sigmoid_mul_{dt};
        ke.init_module = init_moe_sigmoid_mul_{dt};
        ke.unload_module = unload_moe_sigmoid_mul_{dt};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    for dt, dt_cpp in (("bf16", "DType::BF16"), ("fp32", "DType::FP32")):
        if _has(f"flydsl_moe_topk_route_{dt}"):
            sigs = [
                (f"{{{dt_cpp}}}", "nobias"),
                (f"{{{dt_cpp}, DType::FP32}}", "bias_f32"),
            ]
            if dt != "fp32":
                sigs.append((f"{{{dt_cpp}, {dt_cpp}}}", f"bias_{dt}"))
            for in_s, tag in sigs:
                parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_topk_route", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_topk_route_{dt}_{tag}";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {in_s};
        ke.output_dtypes = {{DType::INT32, DType::FP32}};
        ke.launch = launch_moe_topk_route_{dt};
        ke.init_module = init_moe_topk_route_{dt};
        ke.unload_module = unload_moe_topk_route_{dt};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_moe_align_sort_int32"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_align_sort", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_align_sort_int32";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {{DType::INT32}};
        ke.output_dtypes = {{DType::INT32, DType::INT32}};
        ke.launch = launch_moe_align_sort;
        ke.init_module = init_moe_align_sort;
        ke.unload_module = unload_moe_align_sort;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_expert_page_plan_i32") and _has("flydsl_expert_copy_batch_i32"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_page_remap", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_page_remap_i32";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::INT32, DType::INT32, DType::INT32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::INT32}};
        ke.workspace_fn = workspace_moe_page_remap;
        ke.launch = launch_moe_page_remap;
        ke.init_module = init_moe_page_remap;
        ke.unload_module = unload_moe_page_remap;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_les_tap_f32"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "les_tap", 2)) {{
        for (int m = 0; m < 2; ++m) {{
            const DType dt = (m == 0) ? DType::FP32 : DType::INT32;
            KernelEntry ke;
            ke.op_id = s->id;
            ke.variant_id = (m == 0) ? "flydsl_les_tap_f32" : "flydsl_les_tap_i32";
            ke.arch = "{arch}";
            ke.device = DeviceType::Hip;
            ke.backend = Backend::FlyDsl;
            ke.priority = 100;
            ke.hip_graph_safe = true;
            ke.input_dtypes = {{dt, DType::INT32, DType::INT32, DType::INT32, dt}};
            ke.output_dtypes = {{DType::INT32}};
            ke.launch = launch_les_tap;
            ke.init_module = init_flydsl_les_tap_f32;
            ke.unload_module = unload_flydsl_les_tap_f32;
            if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
        }}
    }}""")

    if _has("flydsl_expert_page_plan_les_i32") and _has("flydsl_expert_copy_batch_i32"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_page_remap_les", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_page_remap_les_i32";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::INT32, DType::INT32, DType::INT32, DType::INT32, DType::INT32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::INT32}};
        ke.workspace_fn = workspace_moe_page_remap;
        ke.launch = launch_moe_page_remap_les;
        ke.init_module = init_moe_page_remap_les;
        ke.unload_module = unload_moe_page_remap_les;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_moe_nvfp4_w13_silu_bf16"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_nvfp4_w13_silu", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_nvfp4_w13_silu_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::NVFP4, DType::FP8_E4M3, DType::FP32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.launch = launch_moe_nvfp4_w13_silu;
        ke.init_module = init_moe_nvfp4_w13_silu;
        ke.unload_module = unload_moe_nvfp4_w13_silu;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_moe_nvfp4_w2_reduce_bf16"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_nvfp4_w2_reduce", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_nvfp4_w2_reduce_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::FP32, DType::NVFP4, DType::FP8_E4M3, DType::FP32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.launch = launch_moe_nvfp4_w2_reduce;
        ke.init_module = init_moe_nvfp4_w2_reduce;
        ke.unload_module = unload_moe_nvfp4_w2_reduce;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if (_has("flydsl_moe_align_sort_int32") and _has("flydsl_moe_build_tiles_int32") and
        _has("flydsl_moe_weighted_reduce_bf16") and
        _has("flydsl_moe_nvfp4_w13_silu_wmma_bf16") and _has("flydsl_moe_nvfp4_w13_silu_wmma_small_bf16") and
        _has("flydsl_moe_nvfp4_w2_wmma_bf16") and _has("flydsl_moe_nvfp4_w2_wmma_small_bf16")):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_nvfp4_bf16_wmma", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_nvfp4_bf16_wmma";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::BF16, DType::INT32, DType::FP32, DType::NVFP4, DType::FP8_E4M3, DType::FP32, DType::NVFP4, DType::FP8_E4M3, DType::FP32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.workspace_fn = workspace_moe_nvfp4_bf16_wmma;
        ke.launch = launch_moe_nvfp4_bf16_wmma;
        ke.init_module = init_moe_nvfp4_bf16_wmma;
        ke.unload_module = unload_moe_nvfp4_bf16_wmma;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if (_has("flydsl_inkling_moe_i8_w13_silu_wmma_bf16") and _has("flydsl_inkling_moe_i8_w2_wmma_bf16") and
        _has("flydsl_act_rwht_quant_a8_pt_bf16") and _has("flydsl_moe_align_sort_int32") and _has("flydsl_moe_weighted_reduce_bf16")):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "inkling_moe_i8_wmma", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_inkling_moe_i8_wmma";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::BF16, DType::INT32, DType::FP32, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.workspace_fn = workspace_inkling_moe_i8_wmma;
        ke.launch = launch_inkling_moe_i8_wmma;
        ke.init_module = init_inkling_moe_i8_wmma;
        ke.unload_module = unload_inkling_moe_i8_wmma;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_inkling_msg_gate_fp32"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "inkling_msg_gate", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_inkling_msg_gate_fp32";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{DType::FP32, DType::FP32, DType::BF16, DType::FP32, DType::FP32}};
        ke.output_dtypes = {{DType::FP32}};
        ke.workspace_fn = workspace_inkling_msg_gate;
        ke.launch = launch_inkling_msg_gate;
        ke.init_module = init_inkling_msg_gate;
        ke.unload_module = unload_inkling_msg_gate;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_inkling_sdpa_bf16"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "inkling_sdpa", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_inkling_sdpa_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{}};
        ke.output_dtypes = {{DType::BF16}};
        ke.workspace_fn = workspace_inkling_sdpa;
        ke.launch = launch_inkling_sdpa;
        ke.init_module = init_inkling_sdpa;
        ke.unload_module = unload_inkling_sdpa;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_inkling_sdpa_decode_splitk_i8_bf16") and _has("flydsl_inkling_sdpa_wmma_i8_bf16") and _has("flydsl_inkling_sdpa_combine_bf16"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "inkling_sdpa_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_inkling_sdpa_i8_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {{}};
        ke.output_dtypes = {{DType::BF16}};
        ke.workspace_fn = workspace_inkling_sdpa_i8;
        ke.launch = launch_inkling_sdpa_i8;
        ke.init_module = init_inkling_sdpa_i8;
        ke.unload_module = unload_inkling_sdpa_i8;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    for op_n, vid, fn_n, ins, outs in (
        ("inkling_attn_res", "flydsl_inkling_attn_res_fp32", "inkling_attn_res", "{}", "{}"),
        ("inkling_shortconv", "flydsl_inkling_shortconv_bf16", "inkling_shortconv", "{}", "{DType::BF16}"),
        ("inkling_norm_clip", "flydsl_inkling_norm_clip_bf16", "inkling_norm_clip",
         "{DType::BF16, DType::BF16, DType::INT32}", "{DType::BF16}"),
        ("inkling_kv_append", "flydsl_inkling_kv_append_bf16", "inkling_kv_append",
         "{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::INT32}", "{}"),
        ("inkling_kv_append_i8", "flydsl_inkling_kv_append_i8_bf16", "inkling_kv_append_i8",
         "{DType::BF16, DType::BF16, DType::INT8, DType::INT8, DType::FP16, DType::FP16, DType::INT32}", "{}"),
        ("inkling_moe_i8_w13_silu", "flydsl_inkling_moe_i8_w13_silu_bf16", "inkling_moe_i8_w13_silu",
         "{DType::INT32, DType::FP32, DType::INT32, DType::INT8, DType::FP16}", "{DType::BF16}"),
        ("inkling_moe_i8_w2_reduce", "flydsl_inkling_moe_i8_w2_reduce_bf16", "inkling_moe_i8_w2_reduce",
         "{DType::INT32, DType::FP32, DType::INT32, DType::FP32, DType::INT8, DType::FP16}", "{DType::BF16}"),
        ("softcap", "flydsl_inkling_softcap_bf16", "inkling_softcap", "{DType::BF16}", "{DType::BF16}"),
        ("cast", "flydsl_inkling_cast_f32_bf16", "inkling_cast_f32_bf16", "{DType::FP32}", "{DType::BF16}"),
        ("cast", "flydsl_inkling_cast_bf16_f32", "inkling_cast_bf16_f32", "{DType::BF16}", "{DType::FP32}"),
        ("inkling_rmsnorm_f32", "flydsl_inkling_rmsnorm_f32_bf16", "inkling_rmsnorm_f32",
         "{DType::FP32, DType::BF16}", "{DType::BF16}"),
        ("inkling_shortconv_res", "flydsl_inkling_shortconv_m1_res_bf16", "inkling_shortconv_res",
         "{}", "{DType::FP32}"),
        ("inkling_shortconv_norm_clip", "flydsl_inkling_shortconv_m1_nc_static_bf16", "inkling_shortconv_nc",
         "{}", "{DType::BF16}"),
        ("inkling_router_bf16", "flydsl_inkling_router_m1_bf16", "inkling_router_bf16",
         "{DType::BF16, DType::FP32}", "{DType::FP32}"),
    ):
        chk_id = (
            "flydsl_inkling_shortconv_static_bf16"
            if op_n == "inkling_shortconv"
            else ("flydsl_inkling_shortconv_m1_nc_static_bf16" if op_n == "inkling_shortconv_norm_clip" else vid)
        )
        if _has(chk_id):
            parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "{op_n}", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "{vid}";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.hip_graph_safe = true;
        ke.input_dtypes = {ins};
        ke.output_dtypes = {outs};
        ke.launch = launch_{fn_n};
        ke.init_module = init_{fn_n};
        ke.unload_module = unload_{fn_n};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    for dt, dt_cpp in (("bf16", "DType::BF16"), ("fp32", "DType::FP32")):
        if _has(f"flydsl_moe_weighted_reduce_{dt}"):
            parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_weighted_reduce", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_weighted_reduce_{dt}";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {{{dt_cpp}, DType::FP32}};
        ke.output_dtypes = {{{dt_cpp}}};
        ke.launch = launch_moe_weighted_reduce_{dt};
        ke.init_module = init_moe_weighted_reduce_{dt};
        ke.unload_module = unload_moe_weighted_reduce_{dt};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    if _has("flydsl_moe_i4_down_reduce_bf16"):
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_i4_w4a8_down_reduce", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_moe_i4_down_reduce_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT32, DType::INT32, DType::FP32, DType::INT4_SYM_G, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.launch = launch_moe_i4_down_reduce_bf16;
        ke.init_module = init_moe_i4_down_reduce_bf16;
        ke.unload_module = unload_moe_i4_down_reduce_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    gu_ids = {
        "flydsl_moe_i4_gu_q8_g32_a128_bf16",
        "flydsl_moe_i4_gu_q8_g32_a32_bf16",
        "flydsl_moe_i4_gu_q8_pc_a128_bf16",
        "flydsl_moe_i4_gu_q8_grp_g32_a128_bf16",
        "flydsl_moe_i4_gu_q8_grp_g32_a32_bf16",
        "flydsl_moe_i4_gu_q8_grp_pc_a128_bf16",
    }
    if gu_ids.issubset(entry_ids):
        for in_s, tag in (
            ("{DType::INT32, DType::FP32, DType::INT32, DType::INT32, DType::INT4_SYM_G, DType::FP16, DType::INT4_SYM_G, DType::FP16}", "direct"),
            ("{DType::INT32, DType::FP32, DType::INT32, DType::INT32, DType::INT4_SYM_G, DType::FP16, DType::INT4_SYM_G, DType::FP16, DType::INT32, DType::INT32}", "grouped"),
        ):
            parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_i4_w4a8_gu_silu_q8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_i4_gu_q8_{tag}_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {in_s};
        ke.output_dtypes = {{DType::INT32, DType::FP32, DType::INT32}};
        ke.launch = launch_moe_i4_gu_q8_bf16;
        ke.init_module = init_moe_i4_gu_q8_bf16;
        ke.unload_module = unload_moe_i4_gu_q8_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    dn_ids = {
        "flydsl_moe_i4_down_g32_a128_bf16",
        "flydsl_moe_i4_down_g32_a32_bf16",
        "flydsl_moe_i4_down_pc_a128_bf16",
        "flydsl_moe_i4_down_pc_pt_bf16",
        "flydsl_moe_i4_down_grp_g32_a128_bf16",
        "flydsl_moe_i4_down_grp_g32_a32_bf16",
        "flydsl_moe_i4_down_grp_pc_a128_bf16",
        "flydsl_moe_i4_down_grp_pc_pt_bf16",
    }
    if dn_ids.issubset(entry_ids):
        for in_s, tag in (
            ("{DType::INT32, DType::FP32, DType::INT32, DType::INT32, DType::INT4_SYM_G, DType::FP16}", "direct"),
            ("{DType::INT32, DType::FP32, DType::INT32, DType::INT32, DType::INT4_SYM_G, DType::FP16, DType::INT32, DType::INT32}", "grouped"),
        ):
            parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "moe_i4_w4a8_down", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.variant_id = "flydsl_moe_i4_down_{tag}_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.priority = 100;
        ke.input_dtypes = {in_s};
        ke.output_dtypes = {{DType::BF16}};
        ke.launch = launch_moe_i4_down_bf16;
        ke.init_module = init_moe_i4_down_bf16;
        ke.unload_module = unload_moe_i4_down_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")

    return "\n".join(parts)


def _emit_linear_i8_w8a8_cpp(entry_ids: set, arch: str) -> str:
    need = {
        "flydsl_act_rwht_quant_a8_pt_bf16",
        "flydsl_linear_i8_w8a8_gemv_bf16",
    }
    if not need.issubset(entry_ids):
        return ""
    qpt_sym = f"loom_aot_flydsl_act_rwht_quant_a8_pt_bf16_{arch}"
    gv_sym = f"loom_aot_flydsl_linear_i8_w8a8_gemv_bf16_{arch}"
    has_u2 = "flydsl_linear_i8_w8a8_mt8_u2_bf16" in entry_ids
    has_m1 = "flydsl_linear_i8_w8a8_m1_bf16" in entry_ids
    has_m16 = "flydsl_linear_i8_w8a8_m16_bf16" in entry_ids
    has_wmma_m16 = "flydsl_linear_i8_w8a8_wmma_m16_bf16" in entry_ids
    has_sk8 = "flydsl_linear_i8_w8a8_sk8_bf16" in entry_ids
    has_wmma = "flydsl_linear_i8_w8a8_wmma_bf16" in entry_ids
    has_wmma_s = "flydsl_linear_i8_w8a8_wmma_s_bf16" in entry_ids
    has_qkv_wmma = "flydsl_linear_i8_w8a8_qkv_wmma_bf16" in entry_ids
    has_m8r4 = "flydsl_linear_i8_w8a8_m8r4_bf16" in entry_ids
    has_qkv_m1 = "flydsl_linear_i8_w8a8_qkv_m1_bf16" in entry_ids
    has_qkv_m8 = "flydsl_linear_i8_w8a8_qkv_m8_bf16" in entry_ids
    has_qkv4 = "flydsl_linear_i8_w8a8_qkv4_bf16" in entry_ids
    has_qkv4_wmma = "flydsl_linear_i8_w8a8_qkv4_wmma_bf16" in entry_ids
    has_gu_m1 = "flydsl_linear_i8_w8a8_gu_silu_m1_bf16" in entry_ids
    has_gu_m8 = "flydsl_linear_i8_w8a8_gu_silu_m8_bf16" in entry_ids
    has_gu_m16 = "flydsl_linear_i8_w8a8_gu_silu_m16_bf16" in entry_ids
    has_gu_wmma_m16 = "flydsl_linear_i8_w8a8_gu_silu_wmma_m16_bf16" in entry_ids
    has_reg4 = "flydsl_act_rwht_quant_a8_pt_reg4_bf16" in entry_ids
    has_reg16 = "flydsl_act_rwht_quant_a8_pt_reg16_bf16" in entry_ids
    has_reg32 = "flydsl_act_rwht_quant_a8_pt_reg32_bf16" in entry_ids
    has_nosum = "flydsl_act_rwht_quant_a8_pt_nosum_bf16" in entry_ids
    nosum_sym = f"loom_aot_flydsl_act_rwht_quant_a8_pt_nosum_bf16_{arch}" if has_nosum else qpt_sym
    has_coal = "flydsl_linear_i8_w8a8_coal_r2c1_bf16" in entry_ids
    reg4_sym = f"loom_aot_flydsl_act_rwht_quant_a8_pt_reg4_bf16_{arch}" if has_reg4 else nosum_sym
    reg16_sym = f"loom_aot_flydsl_act_rwht_quant_a8_pt_reg16_bf16_{arch}" if has_reg16 else nosum_sym
    reg32_sym = f"loom_aot_flydsl_act_rwht_quant_a8_pt_reg32_bf16_{arch}" if has_reg32 else nosum_sym
    coal_sym = f"loom_aot_flydsl_linear_i8_w8a8_coal_r2c1_bf16_{arch}" if has_coal else m1_sym
    reg_init = "\n".join(
        f"    init_{kid}();"
        for kid, ok in [
            ("flydsl_act_rwht_quant_a8_pt_reg4_bf16", has_reg4),
            ("flydsl_act_rwht_quant_a8_pt_reg16_bf16", has_reg16),
            ("flydsl_act_rwht_quant_a8_pt_reg32_bf16", has_reg32),
        ]
        if ok
    )
    reg_unload = "\n".join(
        f"    unload_{kid}();"
        for kid, ok in [
            ("flydsl_act_rwht_quant_a8_pt_reg32_bf16", has_reg32),
            ("flydsl_act_rwht_quant_a8_pt_reg16_bf16", has_reg16),
            ("flydsl_act_rwht_quant_a8_pt_reg4_bf16", has_reg4),
        ]
        if ok
    )
    u2_sym = f"loom_aot_flydsl_linear_i8_w8a8_mt8_u2_bf16_{arch}" if has_u2 else gv_sym
    m1_sym = f"loom_aot_flydsl_linear_i8_w8a8_m1_bf16_{arch}" if has_m1 else gv_sym
    m16_sym = f"loom_aot_flydsl_linear_i8_w8a8_m16_bf16_{arch}" if has_m16 else wmma_s_sym
    wmma_m16_sym = f"loom_aot_flydsl_linear_i8_w8a8_wmma_m16_bf16_{arch}" if has_wmma_m16 else m16_sym
    sk8_sym = f"loom_aot_flydsl_linear_i8_w8a8_sk8_bf16_{arch}" if has_sk8 else m1_sym
    wmma_sym = f"loom_aot_flydsl_linear_i8_w8a8_wmma_bf16_{arch}" if has_wmma else gv_sym
    wmma_s_sym = f"loom_aot_flydsl_linear_i8_w8a8_wmma_s_bf16_{arch}" if has_wmma_s else wmma_sym
    m8r4_sym = f"loom_aot_flydsl_linear_i8_w8a8_m8r4_bf16_{arch}" if has_m8r4 else gv_sym
    qkv_base_sym = f"loom_aot_flydsl_linear_i8_w8a8_qkv_bf16_{arch}"
    qkv_m1_sym = f"loom_aot_flydsl_linear_i8_w8a8_qkv_m1_bf16_{arch}" if has_qkv_m1 else qkv_base_sym
    qkv_m8_sym = f"loom_aot_flydsl_linear_i8_w8a8_qkv_m8_bf16_{arch}" if has_qkv_m8 else qkv_base_sym
    gu_base_sym = f"loom_aot_flydsl_linear_i8_w8a8_gu_silu_bf16_{arch}"
    gu_m1_sym = f"loom_aot_flydsl_linear_i8_w8a8_gu_silu_m1_bf16_{arch}" if has_gu_m1 else gu_base_sym
    gu_m8_sym = f"loom_aot_flydsl_linear_i8_w8a8_gu_silu_m8_bf16_{arch}" if has_gu_m8 else gu_base_sym
    gu_m16_sym = f"loom_aot_flydsl_linear_i8_w8a8_gu_silu_m16_bf16_{arch}" if has_gu_m16 else gu_m8_sym
    gu_wmma_m16_sym = f"loom_aot_flydsl_linear_i8_w8a8_gu_silu_wmma_m16_bf16_{arch}" if has_gu_wmma_m16 else gu_m16_sym
    qkv_wmma_sym = f"loom_aot_flydsl_linear_i8_w8a8_qkv_wmma_bf16_{arch}" if has_qkv_wmma else ""
    qkv4_sym = f"loom_aot_flydsl_linear_i8_w8a8_qkv4_bf16_{arch}" if has_qkv4 else ""
    qkv4_wmma_sym = f"loom_aot_flydsl_linear_i8_w8a8_qkv4_wmma_bf16_{arch}" if has_qkv4_wmma else ""
    init_extras = "\n".join(
        f"    init_{kid}();"
        for kid, ok in [
            ("flydsl_act_rwht_quant_a8_pt_nosum_bf16", has_nosum),
            ("flydsl_linear_i8_w8a8_mt8_u2_bf16", has_u2),
            ("flydsl_linear_i8_w8a8_m1_bf16", has_m1),
            ("flydsl_linear_i8_w8a8_m16_bf16", has_m16),
            ("flydsl_linear_i8_w8a8_wmma_m16_bf16", has_wmma_m16),
            ("flydsl_linear_i8_w8a8_sk8_bf16", has_sk8),
            ("flydsl_linear_i8_w8a8_wmma_bf16", has_wmma),
            ("flydsl_linear_i8_w8a8_wmma_s_bf16", has_wmma_s),
            ("flydsl_linear_i8_w8a8_m8r4_bf16", has_m8r4),
            ("flydsl_linear_i8_w8a8_qkv4_bf16", has_qkv4),
            ("flydsl_linear_i8_w8a8_qkv4_wmma_bf16", has_qkv4_wmma),
            ("flydsl_linear_i8_w8a8_coal_r2c1_bf16", has_coal),
        ]
        if ok
    )
    unload_extras = "\n".join(
        f"    unload_{kid}();"
        for kid, ok in [
            ("flydsl_linear_i8_w8a8_coal_r2c1_bf16", has_coal),
            ("flydsl_act_rwht_quant_a8_pt_nosum_bf16", has_nosum),
            ("flydsl_linear_i8_w8a8_qkv4_bf16", has_qkv4),
            ("flydsl_linear_i8_w8a8_qkv4_wmma_bf16", has_qkv4_wmma),
            ("flydsl_linear_i8_w8a8_m8r4_bf16", has_m8r4),
            ("flydsl_linear_i8_w8a8_wmma_s_bf16", has_wmma_s),
            ("flydsl_linear_i8_w8a8_wmma_bf16", has_wmma),
            ("flydsl_linear_i8_w8a8_sk8_bf16", has_sk8),
            ("flydsl_linear_i8_w8a8_m1_bf16", has_m1),
            ("flydsl_linear_i8_w8a8_m16_bf16", has_m16),
            ("flydsl_linear_i8_w8a8_wmma_m16_bf16", has_wmma_m16),
            ("flydsl_linear_i8_w8a8_mt8_u2_bf16", has_u2),
        ]
        if ok
    )
    return f"""
static size_t linear_i8_w8a8_align256(size_t n) {{
    return (n + 255u) & ~size_t{{255u}};
}}

static size_t linear_i8_w8a8_workspace_bytes(int32_t M, int32_t K) {{
    const size_t xq_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t xsum_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    return xq_b + xs_b + xsum_b;
}}

static int32_t linear_i8_w8a8_quant_pt(
    void* x, void* x_q, void* x_s, void* x_sum,
    int32_t M, int32_t K, int32_t rot_block, int32_t rot_seed, void* stream) {{
    // Register-resident per-token quant variants cover the common decode K values;
    // they skip the unused XSUM reduction. Fall back to the LDS-cached kernel otherwise.
    const bool m1_or_verify = (M == 1 || M == 16);
    if (m1_or_verify && K <= 1024 && {int(has_reg4)}) {{
        return {reg4_sym}_call(x, x_q, x_s, x_sum, M, K, K, rot_block, rot_seed, stream);
    }}
    if (m1_or_verify && K <= 2048 && {int(has_reg16)}) {{
        return {reg16_sym}_call(x, x_q, x_s, x_sum, M, K, K, rot_block, rot_seed, stream);
    }}
    if (m1_or_verify && K <= 8192 && {int(has_reg32)}) {{
        return {reg32_sym}_call(x, x_q, x_s, x_sum, M, K, K, rot_block, rot_seed, stream);
    }}
    return {nosum_sym}_call(x, x_q, x_s, x_sum, M, K, K, rot_block, rot_seed, stream);
}}

static void init_linear_i8_w8a8_pair_bf16() {{
    init_flydsl_act_rwht_quant_a8_pt_bf16();
{reg_init}
    init_flydsl_linear_i8_w8a8_gemv_bf16();
{init_extras}
}}

static void unload_linear_i8_w8a8_pair_bf16() {{
{unload_extras}
    unload_flydsl_linear_i8_w8a8_gemv_bf16();
{reg_unload}
    unload_flydsl_act_rwht_quant_a8_pt_bf16();
}}

static int32_t linear_i8_w8a8_run_gemm(
    void* x_q, void* x_s, void* w, void* ws, void* y,
    int32_t M, int32_t N, int32_t K, void* stream) {{
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (M == 1 && K == 256) {{
        return {sk8_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
    }} else if (M == 1) {{
        return {coal_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
    }} else if (M >= 9) {{
        const int64_t grid_l = ((static_cast<int64_t>(M) + 127) / 128) * ((static_cast<int64_t>(N) + 255) / 256);
        if (M >= 512 && grid_l >= 96) {{
            return {wmma_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
        }} else if (((M <= 32 && N <= 4096) || M <= 16) && N >= 32 && (K % 128) == 0 && {int(has_wmma_m16)}) {{
            return {wmma_m16_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
        }} else if (M <= 16 && N < 16384 && {int(has_m16)}) {{
            return {m16_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
        }} else {{
            return {wmma_s_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
        }}
    }} else if (w_bytes <= (2u << 20)) {{
        return {u2_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
    }}
    return {gv_sym}_call(x_q, x_s, w, ws, y, M, N, K, stream);
}}

static Status launch_linear_i8_w8a8_gemv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const TensorDesc& wd = ctx.inputs[1];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    if (K <= 0 || (K % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8: K must be a positive multiple of 128");
    }}
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    const int32_t N = static_cast<int32_t>(wd.dims[0]);
    if (M == 0 || N == 0) return Status::ok();
    const size_t xq_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t xsum_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t need = xq_b + xs_b + xsum_b;
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "linear_i8_w8a8 workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (rot_block != 0 && rot_block != 128) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8: rot_block must be 0 or 128");
    }}
    int32_t rc = linear_i8_w8a8_quant_pt(bufs[0], x_q, x_s, x_sum, M, K, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8_pt failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = linear_i8_w8a8_run_gemm(x_q, x_s, bufs[1], bufs[2], bufs[3], M, N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8 gemv failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}

static Status launch_act_rwht_quant_a8_pt_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t K = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || K <= 0 || (K % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "act_rwht_quant_a8_pt: invalid M/K");
    }}
    const size_t xsum_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    if (!ctx.workspace || ctx.workspace_bytes < xsum_b) {{
        return Status::error(StatusCode::OutOfMemory, "act_rwht_quant_a8_pt workspace too small");
    }}
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (rot_block != 0 && rot_block != 128) {{
        return Status::error(StatusCode::InvalidArg, "act_rwht_quant_a8_pt: rot_block must be 0 or 128");
    }}
    const int32_t rc = linear_i8_w8a8_quant_pt(
        bufs[0], bufs[ctx.num_inputs], bufs[ctx.num_inputs + 1], ctx.workspace,
        M, K, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8_pt failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}

static Status launch_linear_i8_w8a8_preq_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t N = static_cast<int32_t>(ctx.inputs[2].dims[0]);
    if (M == 0 || N == 0) return Status::ok();
    const int32_t rc = linear_i8_w8a8_run_gemm(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], M, N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_preq failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""" + ("" if "flydsl_linear_i8_w8a8_qkv_bf16" not in entry_ids else f"""
static void init_linear_i8_w8a8_qkv_pair_bf16() {{
    init_flydsl_act_rwht_quant_a8_pt_bf16();
{reg_init}
    init_flydsl_linear_i8_w8a8_qkv_bf16();
{"    init_flydsl_linear_i8_w8a8_qkv_m1_bf16();" if has_qkv_m1 else ""}
{"    init_flydsl_linear_i8_w8a8_qkv_m8_bf16();" if has_qkv_m8 else ""}
{"    init_flydsl_linear_i8_w8a8_wmma_bf16();" if has_wmma else ""}
{"    init_flydsl_linear_i8_w8a8_wmma_s_bf16();" if has_wmma_s else ""}
{"    init_flydsl_linear_i8_w8a8_qkv_wmma_bf16();" if has_qkv_wmma else ""}
}}

static void unload_linear_i8_w8a8_qkv_pair_bf16() {{
{"    unload_flydsl_linear_i8_w8a8_qkv_wmma_bf16();" if has_qkv_wmma else ""}
{"    unload_flydsl_linear_i8_w8a8_wmma_s_bf16();" if has_wmma_s else ""}
{"    unload_flydsl_linear_i8_w8a8_wmma_bf16();" if has_wmma else ""}
{"    unload_flydsl_linear_i8_w8a8_qkv_m8_bf16();" if has_qkv_m8 else ""}
{"    unload_flydsl_linear_i8_w8a8_qkv_m1_bf16();" if has_qkv_m1 else ""}
    unload_flydsl_linear_i8_w8a8_qkv_bf16();
{reg_unload}
    unload_flydsl_act_rwht_quant_a8_pt_bf16();
}}

static int32_t linear_i8_w8a8_run_qkv(
    void* x_q, void* x_s,
    void* wq, void* wsq, void* wk, void* wsk, void* wv, void* wsv,
    void* yq, void* yk, void* yv,
    int32_t M, int32_t NQ, int32_t NK, int32_t NV, int32_t K, void* stream) {{
    int32_t rc = FLYDSL_AOT_SUCCESS;
    if (M >= 9 && (K % 128) == 0) {{
        {"if (M >= 768 && (NQ >= 4096 || (M >= 1536 && NQ >= 3072 && (NK + NV) <= 512))) {" if has_qkv_wmma else ""}
        {"    const int64_t grid_k = ((static_cast<int64_t>(M) + 127) / 128) * ((static_cast<int64_t>(NK) + 255) / 256);" if has_qkv_wmma else ""}
        {"    const int64_t grid_v = ((static_cast<int64_t>(M) + 127) / 128) * ((static_cast<int64_t>(NV) + 255) / 256);" if has_qkv_wmma else ""}
        {"    rc = " + wmma_sym + "_call(x_q, x_s, wq, wsq, yq, M, NQ, K, stream);" if has_qkv_wmma else ""}
        {"    if (rc == FLYDSL_AOT_SUCCESS && (NK + NV) > 0) {" if has_qkv_wmma else ""}
        {"        if (grid_k < 96 && grid_v < 96) {" if has_qkv_wmma else ""}
        {"            rc = " + qkv_wmma_sym + "_call(x_q, x_s, wk, wsk, wv, wsv, wv, wsv, yk, yv, yv, M, NK, NV, 0, K, stream);" if has_qkv_wmma else ""}
        {"        } else {" if has_qkv_wmma else ""}
        {"            rc = linear_i8_w8a8_run_gemm(x_q, x_s, wk, wsk, yk, M, NK, K, stream);" if has_qkv_wmma else ""}
        {"            if (rc == FLYDSL_AOT_SUCCESS) rc = linear_i8_w8a8_run_gemm(x_q, x_s, wv, wsv, yv, M, NV, K, stream);" if has_qkv_wmma else ""}
        {"        }" if has_qkv_wmma else ""}
        {"    }" if has_qkv_wmma else ""}
        {"} else {" if has_qkv_wmma else ""}
        {"    rc = " + qkv_wmma_sym + "_call(x_q, x_s, wq, wsq, wk, wsk, wv, wsv, yq, yk, yv, M, NQ, NK, NV, K, stream);" if has_qkv_wmma else ""}
        {"}" if has_qkv_wmma else ""}
        {"" if has_qkv_wmma else "rc = linear_i8_w8a8_run_gemm(x_q, x_s, wq, wsq, yq, M, NQ, K, stream);"}
        {"" if has_qkv_wmma else "if (rc == FLYDSL_AOT_SUCCESS) rc = linear_i8_w8a8_run_gemm(x_q, x_s, wk, wsk, yk, M, NK, K, stream);"}
        {"" if has_qkv_wmma else "if (rc == FLYDSL_AOT_SUCCESS) rc = linear_i8_w8a8_run_gemm(x_q, x_s, wv, wsv, yv, M, NV, K, stream);"}
    }} else if (M == 1) {{
        rc = {qkv_m1_sym}_call(
            x_q, x_s, wq, wsq, wk, wsk, wv, wsv, yq, yk, yv, M, NQ, NK, NV, K, stream);
    }} else if (M == 7) {{
        rc = {qkv_base_sym}_call(
            x_q, x_s, wq, wsq, wk, wsk, wv, wsv, yq, yk, yv, M, NQ, NK, NV, K, stream);
    }} else {{
        rc = {qkv_m8_sym}_call(
            x_q, x_s, wq, wsq, wk, wsk, wv, wsv, yq, yk, yv, M, NQ, NK, NV, K, stream);
    }}
    return rc;
}}

static Status launch_linear_i8_w8a8_qkv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    if (K <= 0 || (K % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8_qkv: K must be a positive multiple of 128");
    }}
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    const int32_t NQ = static_cast<int32_t>(ctx.inputs[1].dims[0]);
    const int32_t NK = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t NV = static_cast<int32_t>(ctx.inputs[5].dims[0]);
    if (M == 0 || (NQ + NK + NV) == 0) return Status::ok();
    const size_t xq_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t xsum_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t need = xq_b + xs_b + xsum_b;
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "linear_i8_w8a8_qkv workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (rot_block != 0 && rot_block != 128) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8_qkv: rot_block must be 0 or 128");
    }}
    int32_t rc = linear_i8_w8a8_quant_pt(bufs[0], x_q, x_s, x_sum, M, K, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8_pt failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = linear_i8_w8a8_run_qkv(
        x_q, x_s, bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        bufs[7], bufs[8], bufs[9], M, NQ, NK, NV, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_qkv failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}

static Status launch_linear_i8_w8a8_qkv_preq_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t NQ = static_cast<int32_t>(ctx.inputs[2].dims[0]);
    const int32_t NK = static_cast<int32_t>(ctx.inputs[4].dims[0]);
    const int32_t NV = static_cast<int32_t>(ctx.inputs[6].dims[0]);
    if (M == 0 || (NQ + NK + NV) == 0) return Status::ok();
    const int32_t rc = linear_i8_w8a8_run_qkv(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        bufs[8], bufs[9], bufs[10], M, NQ, NK, NV, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_qkv_preq failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""") + ("" if "flydsl_linear_i8_w8a8_qkv4_bf16" not in entry_ids else f"""
static Status launch_linear_i8_w8a8_qkv4_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    if (K <= 0 || (K % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8_qkv4: K must be a positive multiple of 128");
    }}
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    const int32_t N0 = static_cast<int32_t>(ctx.inputs[1].dims[0]);
    const int32_t N1 = static_cast<int32_t>(ctx.inputs[3].dims[0]);
    const int32_t N2 = static_cast<int32_t>(ctx.inputs[5].dims[0]);
    const int32_t N3 = static_cast<int32_t>(ctx.inputs[7].dims[0]);
    if (M == 0 || (N0 + N1 + N2 + N3) == 0) return Status::ok();
    const size_t xq_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t xsum_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t need = xq_b + xs_b + xsum_b;
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "linear_i8_w8a8_qkv4 workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (rot_block != 0 && rot_block != 128) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8_qkv4: rot_block must be 0 or 128");
    }}
    int32_t rc = linear_i8_w8a8_quant_pt(bufs[0], x_q, x_s, x_sum, M, K, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8_pt failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {qkv4_sym}_call(
        x_q, x_s, bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
        bufs[9], bufs[10], bufs[11], bufs[12], M, N0, N1, N2, N3, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_qkv4 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""") + ("" if "flydsl_linear_i8_w8a8_qkv4_bf16" not in entry_ids else f"""
static Status launch_linear_i8_w8a8_qkv4_preq_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t N0 = static_cast<int32_t>(ctx.inputs[2].dims[0]);
    const int32_t N1 = static_cast<int32_t>(ctx.inputs[4].dims[0]);
    const int32_t N2 = static_cast<int32_t>(ctx.inputs[6].dims[0]);
    const int32_t N3 = static_cast<int32_t>(ctx.inputs[8].dims[0]);
    if (M == 0 || (N0 + N1 + N2 + N3) == 0) return Status::ok();
    if (M >= 16 && {int(has_qkv4_wmma)}) {{
        int32_t rcm = {qkv4_wmma_sym}_call(
            bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9],
            bufs[10], bufs[11], bufs[12], bufs[13], M, N0, N1, N2, N3, K, ctx.stream);
        if (rcm != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "linear_i8_w8a8_qkv4_preq wmma failed (rc=" + std::to_string(rcm) + ")");
        }}
        return Status::ok();
    }}
    int32_t rc = {qkv4_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9],
        bufs[10], bufs[11], bufs[12], bufs[13], M, N0, N1, N2, N3, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_qkv4_preq failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""") + ("" if "flydsl_linear_i8_w8a8_gu_silu_bf16" not in entry_ids else f"""
static void init_linear_i8_w8a8_gu_silu_pair_bf16() {{
    init_flydsl_act_rwht_quant_a8_pt_bf16();
{reg_init}
    init_flydsl_linear_i8_w8a8_gu_silu_bf16();
{"    init_flydsl_linear_i8_w8a8_gu_silu_m1_bf16();" if has_gu_m1 else ""}
{"    init_flydsl_linear_i8_w8a8_gu_silu_m8_bf16();" if has_gu_m8 else ""}
{"    init_flydsl_linear_i8_w8a8_gu_silu_m16_bf16();" if has_gu_m16 else ""}
{"    init_flydsl_linear_i8_w8a8_gu_silu_wmma_m16_bf16();" if has_gu_wmma_m16 else ""}
}}

static void unload_linear_i8_w8a8_gu_silu_pair_bf16() {{
{"    unload_flydsl_linear_i8_w8a8_gu_silu_wmma_m16_bf16();" if has_gu_wmma_m16 else ""}
{"    unload_flydsl_linear_i8_w8a8_gu_silu_m16_bf16();" if has_gu_m16 else ""}
{"    unload_flydsl_linear_i8_w8a8_gu_silu_m8_bf16();" if has_gu_m8 else ""}
{"    unload_flydsl_linear_i8_w8a8_gu_silu_m1_bf16();" if has_gu_m1 else ""}
    unload_flydsl_linear_i8_w8a8_gu_silu_bf16();
{reg_unload}
    unload_flydsl_act_rwht_quant_a8_pt_bf16();
}}

static int32_t linear_i8_w8a8_run_gu_silu(
    void* x_q, void* x_s, void* wg, void* wsg, void* wu, void* wsu, void* y,
    int32_t M, int32_t N, int32_t K, void* stream) {{
    if (M == 1) {{
        return {gu_m1_sym}_call(x_q, x_s, wg, wsg, wu, wsu, y, M, N, K, stream);
    }} else if (M == 7) {{
        return {gu_base_sym}_call(x_q, x_s, wg, wsg, wu, wsu, y, M, N, K, stream);
    }} else if (M >= 9 && M <= 32 && (K % 128) == 0 && {int(has_gu_wmma_m16)}) {{
        return {gu_wmma_m16_sym}_call(x_q, x_s, wg, wsg, wu, wsu, y, M, N, K, stream);
    }} else if (M >= 12) {{
        return {gu_m16_sym}_call(x_q, x_s, wg, wsg, wu, wsu, y, M, N, K, stream);
    }}
    return {gu_m8_sym}_call(x_q, x_s, wg, wsg, wu, wsu, y, M, N, K, stream);
}}

static Status launch_linear_i8_w8a8_gu_silu_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t K = static_cast<int32_t>(xd.dims[xd.rank - 1]);
    if (K <= 0 || (K % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8_gu_silu: K must be a positive multiple of 128");
    }}
    size_t x_numel = 0;
    if (Status st = xd.numel(x_numel); !st) return st;
    const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
    const int32_t N = static_cast<int32_t>(ctx.inputs[1].dims[0]);
    if (M == 0 || N == 0) return Status::ok();
    const size_t xq_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t xsum_b = linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t need = xq_b + xs_b + xsum_b;
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "linear_i8_w8a8_gu_silu workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_block", 0) : 0);
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("rot_seed", 1337) : 1337);
    if (rot_block != 0 && rot_block != 128) {{
        return Status::error(StatusCode::InvalidArg, "linear_i8_w8a8_gu_silu: rot_block must be 0 or 128");
    }}
    int32_t rc = linear_i8_w8a8_quant_pt(bufs[0], x_q, x_s, x_sum, M, K, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "act_rwht_quant_a8_pt failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = linear_i8_w8a8_run_gu_silu(
        x_q, x_s, bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_gu_silu failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}

static Status launch_linear_i8_w8a8_gu_silu_preq_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t K = static_cast<int32_t>(xqd.dims[1]) * 4;
    const int32_t N = static_cast<int32_t>(ctx.inputs[2].dims[0]);
    if (M == 0 || N == 0) return Status::ok();
    const int32_t rc = linear_i8_w8a8_run_gu_silu(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], M, N, K, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "linear_i8_w8a8_gu_silu_preq failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""") + ("" if not {"flydsl_markov_i8_w8a8_argmax_part_bf16", "flydsl_markov_i8_w8a8_argmax_final_bf16"}.issubset(entry_ids) else f"""
static constexpr int32_t kMarkovI8PartCtas = 256;

static size_t markov_i8_w8a8_chain_workspace_bytes() {{
    const size_t pv_b = linear_i8_w8a8_align256(static_cast<size_t>(kMarkovI8PartCtas) * sizeof(float));
    const size_t pi_b = linear_i8_w8a8_align256(static_cast<size_t>(kMarkovI8PartCtas) * sizeof(int32_t));
    const size_t prev_b = linear_i8_w8a8_align256(sizeof(int32_t));
    return pv_b + pi_b + prev_b;
}}

static void init_markov_i8_w8a8_chain_bf16() {{
    init_flydsl_markov_i8_w8a8_argmax_part_bf16();
    init_flydsl_markov_i8_w8a8_argmax_final_bf16();
}}

static void unload_markov_i8_w8a8_chain_bf16() {{
    unload_flydsl_markov_i8_w8a8_argmax_final_bf16();
    unload_flydsl_markov_i8_w8a8_argmax_part_bf16();
}}

static Status launch_markov_i8_w8a8_chain_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& bd = ctx.inputs[1];
    const int32_t B = static_cast<int32_t>(bd.dims[0]);
    const int32_t V = static_cast<int32_t>(bd.dims[1]);
    if (B == 0 || V == 0) return Status::ok();
    const size_t pv_b = linear_i8_w8a8_align256(static_cast<size_t>(kMarkovI8PartCtas) * sizeof(float));
    const size_t pi_b = linear_i8_w8a8_align256(static_cast<size_t>(kMarkovI8PartCtas) * sizeof(int32_t));
    const size_t prev_b = linear_i8_w8a8_align256(sizeof(int32_t));
    if (!ctx.workspace || ctx.workspace_bytes < (pv_b + pi_b + prev_b)) {{
        return Status::error(StatusCode::OutOfMemory, "markov_i8_w8a8_chain workspace too small");
    }}
    uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
    void* part_v = ws;
    void* part_i = ws + pv_b;
    void* cur_prev = ws + pv_b + pi_b;
    uint8_t* base_ptr = static_cast<uint8_t*>(bufs[1]);
    uint8_t* out_ptr = static_cast<uint8_t*>(bufs[5]);
    const size_t row_bytes = static_cast<size_t>(V) * sizeof(uint16_t);
    for (int32_t i = 0; i < B; ++i) {{
        void* prev_in = (i == 0) ? bufs[0] : cur_prev;
        void* base_i = base_ptr + static_cast<size_t>(i) * row_bytes;
        void* out_i = out_ptr + static_cast<size_t>(i) * sizeof(int32_t);
        int32_t rc = loom_aot_flydsl_markov_i8_w8a8_argmax_part_bf16_{arch}_call(
            prev_in, base_i, bufs[2], bufs[3], bufs[4], part_v, part_i, V, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "markov_i8_w8a8_argmax_part failed (rc=" + std::to_string(rc) + ")");
        }}
        rc = loom_aot_flydsl_markov_i8_w8a8_argmax_final_bf16_{arch}_call(
            part_v, part_i, out_i, cur_prev, kMarkovI8PartCtas, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "markov_i8_w8a8_argmax_final failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")


def _emit_linear_i8_w8a8_reg(entry_ids: set, arch: str) -> str:
    if "flydsl_linear_i8_w8a8_gemv_bf16" not in entry_ids:
        return ""
    return f"""    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_gemv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            const TensorDesc& wd = (*q.inputs)[1];
            const TensorDesc& sd = (*q.inputs)[2];
            if (xd.dtype != DType::BF16 || wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
            if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
            if (sd.rank != 1 || sd.dims[0] != wd.dims[0]) return false;
            const int64_t K = xd.dims[xd.rank - 1];
            return K > 0 && (K % 128) == 0 && wd.dims[1] == K;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const TensorDesc& xd = (*q.inputs)[0];
            size_t x_numel = 0;
            const int64_t K = xd.dims[xd.rank - 1];
            if (!xd.numel(x_numel) || K <= 0) return 0;
            const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
            if (M <= 0) return 0;
            return linear_i8_w8a8_workspace_bytes(M, static_cast<int32_t>(K));
        }};
        ke.launch = launch_linear_i8_w8a8_gemv_bf16;
        ke.init_module = init_linear_i8_w8a8_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
    if (const OpSchema* s = opset.resolve("core", "act_rwht_quant_a8_pt", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_act_rwht_quant_a8_pt_nosum_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 1 || !q.outputs || q.outputs->size() != 2) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            return xd.rank == 2 && xd.dtype == DType::BF16 && xd.layout == LayoutKind::DenseContiguous &&
                   xd.dims[0] > 0 && xd.dims[1] > 0 && (xd.dims[1] % 128) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->empty()) return 0;
            const int64_t M = (*q.inputs)[0].dims[0];
            return (M > 0) ? linear_i8_w8a8_align256(static_cast<size_t>(M) * sizeof(int32_t)) : 0;
        }};
        ke.launch = launch_act_rwht_quant_a8_pt_bf16;
        ke.init_module = init_linear_i8_w8a8_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_preq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_preq_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->size() != 1) return false;
            const TensorDesc& xq = (*q.inputs)[0];
            const TensorDesc& xs = (*q.inputs)[1];
            const TensorDesc& wd = (*q.inputs)[2];
            const TensorDesc& sd = (*q.inputs)[3];
            if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32) return false;
            if (xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) return false;
            if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
            if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
            const int64_t K = xq.dims[1] * 4;
            return K > 0 && (K % 128) == 0 && sd.rank == 1 && sd.dims[0] == wd.dims[0] && wd.dims[1] == K;
        }};
        ke.launch = launch_linear_i8_w8a8_preq_bf16;
        ke.init_module = init_linear_i8_w8a8_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""" + ("" if "flydsl_linear_i8_w8a8_qkv_bf16" not in entry_ids else f"""
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_qkv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_qkv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT8, DType::FP16, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 7 || !q.outputs || q.outputs->size() != 3) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            if (xd.dtype != DType::BF16) return false;
            const int64_t K = xd.dims[xd.rank - 1];
            if (K <= 0 || (K % 128) != 0) return false;
            for (size_t i = 0; i < 3; ++i) {{
                const TensorDesc& wd = (*q.inputs)[1 + i * 2];
                const TensorDesc& sd = (*q.inputs)[2 + i * 2];
                if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
                if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
                if (sd.rank != 1 || sd.dims[0] != wd.dims[0] || wd.dims[1] != K) return false;
            }}
            return true;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->empty()) return 0;
            const TensorDesc& xd = (*q.inputs)[0];
            size_t x_numel = 0;
            const int64_t K = xd.dims[xd.rank - 1];
            if (!xd.numel(x_numel) || K <= 0) return 0;
            const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
            if (M <= 0) return 0;
            return linear_i8_w8a8_workspace_bytes(M, static_cast<int32_t>(K));
        }};
        ke.launch = launch_linear_i8_w8a8_qkv_bf16;
        ke.init_module = init_linear_i8_w8a8_qkv_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_qkv_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_qkv_preq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_qkv_preq_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT8, DType::FP16, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 8 || !q.outputs || q.outputs->size() != 3) return false;
            const TensorDesc& xq = (*q.inputs)[0];
            const TensorDesc& xs = (*q.inputs)[1];
            if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32) return false;
            if (xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) return false;
            const int64_t K = xq.dims[1] * 4;
            if (K <= 0 || (K % 128) != 0) return false;
            for (size_t i = 0; i < 3; ++i) {{
                const TensorDesc& wd = (*q.inputs)[2 + i * 2];
                const TensorDesc& sd = (*q.inputs)[3 + i * 2];
                if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
                if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
                if (sd.rank != 1 || sd.dims[0] != wd.dims[0] || wd.dims[1] != K) return false;
            }}
            return true;
        }};
        ke.launch = launch_linear_i8_w8a8_qkv_preq_bf16;
        ke.init_module = init_linear_i8_w8a8_qkv_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_qkv_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""") + ("" if "flydsl_linear_i8_w8a8_qkv4_bf16" not in entry_ids else f"""
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_qkv4", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_qkv4_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT8, DType::FP16, DType::INT8, DType::FP16, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 9 || !q.outputs || q.outputs->size() != 4) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            if (xd.dtype != DType::BF16) return false;
            const int64_t K = xd.dims[xd.rank - 1];
            if (K <= 0 || (K % 128) != 0) return false;
            for (size_t i = 0; i < 4; ++i) {{
                const TensorDesc& wd = (*q.inputs)[1 + i * 2];
                const TensorDesc& sd = (*q.inputs)[2 + i * 2];
                if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
                if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
                if (sd.rank != 1 || sd.dims[0] != wd.dims[0] || wd.dims[1] != K) return false;
            }}
            return true;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->empty()) return 0;
            const TensorDesc& xd = (*q.inputs)[0];
            size_t x_numel = 0;
            const int64_t K = xd.dims[xd.rank - 1];
            if (!xd.numel(x_numel) || K <= 0) return 0;
            const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
            if (M <= 0) return 0;
            return linear_i8_w8a8_workspace_bytes(M, static_cast<int32_t>(K));
        }};
        ke.launch = launch_linear_i8_w8a8_qkv4_bf16;
        ke.init_module = init_linear_i8_w8a8_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""") + ("" if "flydsl_linear_i8_w8a8_qkv4_bf16" not in entry_ids else f"""
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_qkv4_preq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_qkv4_preq_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT8, DType::FP16, DType::INT8, DType::FP16, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 10 || !q.outputs || q.outputs->size() != 4) return false;
            const TensorDesc& xq = (*q.inputs)[0];
            const TensorDesc& xs = (*q.inputs)[1];
            if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32) return false;
            if (xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) return false;
            const int64_t K = xq.dims[1] * 4;
            if (K <= 0 || (K % 128) != 0) return false;
            for (size_t i = 0; i < 4; ++i) {{
                const TensorDesc& wd = (*q.inputs)[2 + i * 2];
                const TensorDesc& sd = (*q.inputs)[3 + i * 2];
                if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
                if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
                if (sd.rank != 1 || sd.dims[0] != wd.dims[0] || wd.dims[1] != K) return false;
            }}
            return true;
        }};
        ke.launch = launch_linear_i8_w8a8_qkv4_preq_bf16;
        ke.init_module = init_linear_i8_w8a8_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""") + ("" if "flydsl_linear_i8_w8a8_gu_silu_bf16" not in entry_ids else f"""
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_gu_silu", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_gu_silu_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 5 || !q.outputs || q.outputs->size() != 1) return false;
            const TensorDesc& xd = (*q.inputs)[0];
            if (xd.dtype != DType::BF16) return false;
            const int64_t K = xd.dims[xd.rank - 1];
            if (K <= 0 || (K % 128) != 0) return false;
            for (size_t i = 0; i < 2; ++i) {{
                const TensorDesc& wd = (*q.inputs)[1 + i * 2];
                const TensorDesc& sd = (*q.inputs)[2 + i * 2];
                if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
                if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
                if (sd.rank != 1 || sd.dims[0] != wd.dims[0] || wd.dims[1] != K) return false;
            }}
            return (*q.inputs)[1].dims[0] == (*q.inputs)[3].dims[0];
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->empty()) return 0;
            const TensorDesc& xd = (*q.inputs)[0];
            size_t x_numel = 0;
            const int64_t K = xd.dims[xd.rank - 1];
            if (!xd.numel(x_numel) || K <= 0) return 0;
            const int32_t M = static_cast<int32_t>(x_numel / static_cast<size_t>(K));
            if (M <= 0) return 0;
            return linear_i8_w8a8_workspace_bytes(M, static_cast<int32_t>(K));
        }};
        ke.launch = launch_linear_i8_w8a8_gu_silu_bf16;
        ke.init_module = init_linear_i8_w8a8_gu_silu_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_gu_silu_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
    if (const OpSchema* s = opset.resolve("core", "linear_i8_w8a8_gu_silu_preq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_linear_i8_w8a8_gu_silu_preq_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::FP32, DType::INT8, DType::FP16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.workspace_bytes = 0;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 6 || !q.outputs || q.outputs->size() != 1) return false;
            const TensorDesc& xq = (*q.inputs)[0];
            const TensorDesc& xs = (*q.inputs)[1];
            if (xq.rank != 2 || xq.dtype != DType::INT32 || xs.rank != 2 || xs.dtype != DType::FP32) return false;
            if (xs.dims[0] != xq.dims[0] || xs.dims[1] != 1) return false;
            const int64_t K = xq.dims[1] * 4;
            if (K <= 0 || (K % 128) != 0) return false;
            for (size_t i = 0; i < 2; ++i) {{
                const TensorDesc& wd = (*q.inputs)[2 + i * 2];
                const TensorDesc& sd = (*q.inputs)[3 + i * 2];
                if (wd.dtype != DType::INT8 || sd.dtype != DType::FP16) return false;
                if (wd.layout != LayoutKind::DenseContiguous || sd.layout != LayoutKind::DenseContiguous) return false;
                if (sd.rank != 1 || sd.dims[0] != wd.dims[0] || wd.dims[1] != K) return false;
            }}
            return (*q.inputs)[2].dims[0] == (*q.inputs)[4].dims[0];
        }};
        ke.launch = launch_linear_i8_w8a8_gu_silu_preq_bf16;
        ke.init_module = init_linear_i8_w8a8_gu_silu_pair_bf16;
        ke.unload_module = unload_linear_i8_w8a8_gu_silu_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""") + ("" if not {"flydsl_markov_i8_w8a8_argmax_part_bf16", "flydsl_markov_i8_w8a8_argmax_final_bf16"}.issubset(entry_ids) else f"""
    if (const OpSchema* s = opset.resolve("core", "markov_i8_w8a8_chain", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_markov_i8_w8a8_chain_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::INT32, DType::BF16, DType::BF16, DType::INT8, DType::FP16}};
        ke.output_dtypes = {{DType::INT32}};
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 5 || !q.outputs || q.outputs->size() != 1) return false;
            const TensorDesc& prev = (*q.inputs)[0];
            const TensorDesc& base = (*q.inputs)[1];
            const TensorDesc& w1 = (*q.inputs)[2];
            const TensorDesc& w2 = (*q.inputs)[3];
            const TensorDesc& ws2 = (*q.inputs)[4];
            if (prev.dtype != DType::INT32 || base.dtype != DType::BF16 ||
                w1.dtype != DType::BF16 || w2.dtype != DType::INT8 || ws2.dtype != DType::FP16) return false;
            return prev.rank == 1 && prev.dims[0] == 1 && base.rank == 2 &&
                   w1.dims[1] == 256 && w2.dims[1] == 256 &&
                   w1.dims[0] == base.dims[1] && w2.dims[0] == base.dims[1] && ws2.dims[0] == base.dims[1];
        }};
        ke.workspace_fn = [](const KernelMatchQuery&) -> size_t {{
            return markov_i8_w8a8_chain_workspace_bytes();
        }};
        ke.launch = launch_markov_i8_w8a8_chain_bf16;
        ke.init_module = init_markov_i8_w8a8_chain_bf16;
        ke.unload_module = unload_markov_i8_w8a8_chain_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")



def _emit_zaya_cpp(entry_ids: set, arch: str) -> str:
    def sym(kid: str) -> str:
        return f"loom_aot_{kid}_{arch}"

    parts: List[str] = []
    zaya_has_nosum = "flydsl_act_rwht_quant_a8_pt_nosum_bf16" in entry_ids
    zaya_quant_sym = (f"loom_aot_flydsl_act_rwht_quant_a8_pt_nosum_bf16_{arch}"
                      if zaya_has_nosum else sym("flydsl_act_rwht_quant_a8_pt_bf16"))
    has_align_sort = "flydsl_moe_align_sort_int32" in entry_ids
    has_gu_wmma = has_align_sort and "flydsl_moe_gu_i8_wmma_bf16" in entry_ids
    has_dn_wmma = has_align_sort and "flydsl_moe_down_i8_wmma_bf16" in entry_ids
    has_gu_wmma_small = has_align_sort and "flydsl_moe_gu_i8_wmma_small_bf16" in entry_ids
    has_dn_wmma_small = has_align_sort and "flydsl_moe_down_i8_wmma_small_bf16" in entry_ids
    if has_gu_wmma or has_dn_wmma:
        parts.append(f"""
static constexpr int32_t kZayaMoeWmmaMinM = {ZAYA_MOE_WMMA_MIN_M};

static size_t zaya_moe_wmma_align256(size_t n) {{
    return (n + 255u) & ~size_t{{255u}};
}}

static size_t zaya_moe_gu_i8_wmma_ws_bytes(int32_t M, int32_t E) {{
    const size_t slot_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t off_b = zaya_moe_wmma_align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
    return slot_b + off_b;
}}

static size_t zaya_moe_down_i8_wmma_ws_bytes(int32_t M, int32_t E, int32_t H, int32_t I) {{
    (void)H;
    const size_t xq_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * static_cast<size_t>(I / 4) * sizeof(int32_t));
    const size_t xs_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t slot_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t off_b = zaya_moe_wmma_align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
    return xq_b + xs_b + slot_b + off_b;
}}
""")
    if "flydsl_rmsnorm_mixed_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_rmsnorm_mixed_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t H = static_cast<int32_t>(x.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t rc = {sym("flydsl_rmsnorm_mixed_bf16")}_call(bufs[0], bufs[1], bufs[2], M, H, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "rmsnorm_mixed failed");
    return Status::ok();
}}
""")
    if "flydsl_rmsnorm_mixed_quant_a8_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_rmsnorm_mixed_quant_a8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t H = static_cast<int32_t>(x.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t rc = {sym("flydsl_rmsnorm_mixed_quant_a8_bf16")}_call(
        bufs[0], bufs[1], bufs[0], bufs[2], bufs[3], M, H, eps, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "rmsnorm_mixed_quant_a8 failed");
    return Status::ok();
}}
""")
    if "flydsl_rmsnorm_mixed_quant_a8_out_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_rmsnorm_mixed_quant_a8_out_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t H = static_cast<int32_t>(x.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t rc = {sym("flydsl_rmsnorm_mixed_quant_a8_out_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], M, H, eps, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "rmsnorm_mixed_quant_a8_out failed");
    return Status::ok();
}}
""")
    if "flydsl_residual_rmsnorm_quant_a8_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_residual_rmsnorm_quant_a8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& h = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(h.dims[0]);
    const int32_t H = static_cast<int32_t>(h.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_residual_rmsnorm_quant_a8_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        bufs[ob], bufs[0], bufs[ob + 1], bufs[ob + 2],
        M, H, eps, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "residual_rmsnorm_quant_a8 failed");
    return Status::ok();
}}
""")
    if "flydsl_residual_rmsnorm_quant_a8_out_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_residual_rmsnorm_quant_a8_out_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& h = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(h.dims[0]);
    const int32_t H = static_cast<int32_t>(h.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-6));
    const int32_t rot_block = static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0));
    const int32_t rot_seed = static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337));
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_residual_rmsnorm_quant_a8_out_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        bufs[ob], bufs[ob + 1], bufs[ob + 2], bufs[ob + 3],
        M, H, eps, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "residual_rmsnorm_quant_a8_out failed");
    return Status::ok();
}}
""")
    if "flydsl_affine_scale_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_affine_scale_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t H = static_cast<int32_t>(x.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const int32_t rc = {sym("flydsl_affine_scale_bf16")}_call(bufs[0], bufs[1], bufs[2], bufs[3], M, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "affine_scale failed");
    return Status::ok();
}}
""")
    for kid in ("flydsl_residual_merge_bf16", "flydsl_residual_merge_bf16out_bf16"):
        if kid in entry_ids:
            parts.append(f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& h = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(h.dims[0]);
    const int32_t H = static_cast<int32_t>(h.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym(kid)}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[oi], M, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "residual_merge failed");
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_sdpa_kv_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sdpa_kv failed");
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_tiled_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_tiled_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_sdpa_kv_tiled_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sdpa_kv tiled failed");
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_splitk_g4_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        sk_sym = sym("flydsl_sdpa_kv_splitk_g4_bf16")
        cb_sym = sym("flydsl_loom_decode_combine_bf16")
        parts.append(f"""
static int32_t sdpa_kv_splitk_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 4096) return 1;
    if (kv_cap <= 16384) return 16;
    if (kv_cap <= 65536) return 32;
    return 64;
}}

static void init_sdpa_kv_splitk_g4_pair_bf16() {{
    init_flydsl_sdpa_kv_splitk_g4_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_sdpa_kv_splitk_g4_pair_bf16() {{
    unload_flydsl_loom_decode_combine_bf16();
    unload_flydsl_sdpa_kv_splitk_g4_bf16();
}}

static Status launch_flydsl_sdpa_kv_splitk_g4_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs ? ctx.attrs->get_f64("scale", 0.0) : 0.0;
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = (!ctx.attrs || ctx.attrs->get_bool("causal", true)) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("sliding_window", 0) : 0);
    const int32_t num_splits = sdpa_kv_splitk_pick_splits(KV_CAP);
    const int32_t num_rows = M * HQ;
    const size_t acc_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(num_rows) * 128u;
    const size_t ml_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(num_rows);
    const size_t need_bytes = (acc_elems + 2u * ml_elems) * sizeof(float);
    float* ws = static_cast<float*>(ctx.workspace);
    if (!ws || ctx.workspace_bytes < need_bytes) {{
        return Status::error(StatusCode::OutOfMemory, "sdpa_kv_splitk_g4 workspace too small");
    }}
    void* p_acc = static_cast<void*>(ws);
    void* p_m = static_cast<void*>(ws + acc_elems);
    void* p_l = static_cast<void*>(ws + acc_elems + ml_elems);
    void* out_ptr = bufs[ctx.num_inputs];
    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3],
        p_acc, p_m, p_l,
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, num_splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_splitk_g4 failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, num_rows, num_splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_splitk_g4 combine failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_wmma_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_wmma_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t ring = ctx.attrs->get_bool("ring", false) ? 1 : 0;
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_sdpa_kv_wmma_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ring, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sdpa_kv wmma failed");
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_sf_wmma_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        cb_sym = sym("flydsl_loom_decode_combine_bf16")
        parts.append(f"""
static int32_t sdpa_kv_sf_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 32) return 1;
    if (kv_cap <= 256) return 16;
    if (kv_cap <= 4096) return 32;
    return 64;
}}

static void init_sdpa_kv_sf_wmma_pair_bf16() {{
    init_flydsl_sdpa_kv_sf_wmma_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_sdpa_kv_sf_wmma_pair_bf16() {{
    unload_flydsl_loom_decode_combine_bf16();
    unload_flydsl_sdpa_kv_sf_wmma_bf16();
}}

static Status launch_flydsl_sdpa_kv_sf_wmma_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kcache = ctx.inputs[3];
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kcache.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kcache.dims[0]);
    const int32_t verify_rows = static_cast<int32_t>(ctx.attrs->get_i64("verify_rows", 8));
    const int32_t canvas_rows = static_cast<int32_t>(ctx.attrs->get_i64("canvas_rows", 16));
    const int32_t M = verify_rows + canvas_rows;
    if (verify_rows <= 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t num_splits = sdpa_kv_sf_pick_splits(KV_CAP);
    const int32_t hq_total = M * HQ;
    void* out_ptr = bufs[ctx.num_inputs];
    float* ws = static_cast<float*>(ctx.workspace);
    const size_t acc_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(hq_total) * 128u;
    const size_t ml_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(hq_total);
    const size_t need_bytes = (acc_elems + 2u * ml_elems) * sizeof(float);
    if (num_splits > 1 && (!ws || ctx.workspace_bytes < need_bytes)) {{
        return Status::error(StatusCode::OutOfMemory, "sdpa_kv_sf_wmma workspace too small");
    }}
    void* p_acc = ws ? static_cast<void*>(ws) : out_ptr;
    void* p_m = ws ? static_cast<void*>(ws + acc_elems) : out_ptr;
    void* p_l = ws ? static_cast<void*>(ws + acc_elems + ml_elems) : out_ptr;
    int32_t rc = {sym("flydsl_sdpa_kv_sf_wmma_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        out_ptr, p_acc, p_m, p_l,
        HQ, HKV, KV_CAP, scale, verify_rows, canvas_rows, num_splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_sf_wmma failed (rc=" + std::to_string(rc) + ")");
    }}
    if (num_splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, hq_total, num_splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "sdpa_kv_sf_wmma combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_sf_wmma_i8_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        cb_sym = sym("flydsl_loom_decode_combine_bf16")
        parts.append(f"""
static void init_sdpa_kv_sf_wmma_i8_pair_bf16() {{
    init_flydsl_sdpa_kv_sf_wmma_i8_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_sdpa_kv_sf_wmma_i8_pair_bf16() {{
    unload_flydsl_loom_decode_combine_bf16();
    unload_flydsl_sdpa_kv_sf_wmma_i8_bf16();
}}

static Status launch_flydsl_sdpa_kv_sf_wmma_i8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kcache = ctx.inputs[3];
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kcache.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kcache.dims[0]);
    const int32_t verify_rows = static_cast<int32_t>(ctx.attrs->get_i64("verify_rows", 8));
    const int32_t canvas_rows = static_cast<int32_t>(ctx.attrs->get_i64("canvas_rows", 16));
    const int32_t M = verify_rows + canvas_rows;
    if (verify_rows <= 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t num_splits = sdpa_kv_sf_pick_splits(KV_CAP);
    const int32_t hq_total = M * HQ;
    void* out_ptr = bufs[ctx.num_inputs];
    float* ws = static_cast<float*>(ctx.workspace);
    const size_t acc_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(hq_total) * 128u;
    const size_t ml_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(hq_total);
    const size_t need_bytes = (acc_elems + 2u * ml_elems) * sizeof(float);
    if (num_splits > 1 && (!ws || ctx.workspace_bytes < need_bytes)) {{
        return Status::error(StatusCode::OutOfMemory, "sdpa_kv_sf_wmma_i8 workspace too small");
    }}
    void* p_acc = ws ? static_cast<void*>(ws) : out_ptr;
    void* p_m = ws ? static_cast<void*>(ws + acc_elems) : out_ptr;
    void* p_l = ws ? static_cast<void*>(ws + acc_elems + ml_elems) : out_ptr;
    int32_t rc = {sym("flydsl_sdpa_kv_sf_wmma_i8_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        out_ptr, p_acc, p_m, p_l,
        HQ, HKV, KV_CAP, scale, verify_rows, canvas_rows, num_splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_sf_wmma_i8 failed (rc=" + std::to_string(rc) + ")");
    }}
    if (num_splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, hq_total, num_splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "sdpa_kv_sf_wmma_i8 combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_sf_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_sf_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kcache = ctx.inputs[3];
    const TensorDesc& vcache = ctx.inputs[4];
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kcache.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kcache.dims[0]);
    const int32_t verify_rows = static_cast<int32_t>(ctx.attrs->get_i64("verify_rows", 8));
    const int32_t canvas_rows = static_cast<int32_t>(ctx.attrs->get_i64("canvas_rows", 16));
    if (verify_rows <= 0 || KV_CAP == 0) return Status::ok();
    (void)vcache;
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t rc = {sym("flydsl_sdpa_kv_sf_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        HQ, HKV, KV_CAP, scale, verify_rows, canvas_rows, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sdpa_kv_sf failed");
    return Status::ok();
}}
""")
    if "flydsl_cca_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_cca_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const TensorDesc& cs = ctx.inputs[9];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    const int32_t ROT = static_cast<int32_t>(cs.dims[1]);
    const int32_t STATE_W = static_cast<int32_t>(ctx.inputs[12].dims[0]);
    const int32_t STATE_W_V = static_cast<int32_t>(ctx.inputs[13].dims[0]);
    const int32_t verify_rows = static_cast<int32_t>(ctx.attrs->get_i64("verify_rows", 0));
    const int32_t canvas_rows = static_cast<int32_t>(ctx.attrs->get_i64("canvas_rows", 0));
    if (M == 0) return Status::ok();
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_cca_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        bufs[8], bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
        bufs[ob], bufs[ob + 1], bufs[ob + 2], M, HQ, HKV, ROT,
        STATE_W, STATE_W_V, verify_rows, canvas_rows, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "cca_mix failed");
    return Status::ok();
}}
""")
    if "flydsl_cca_state_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_cca_state_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    const int32_t STATE_W = static_cast<int32_t>(ctx.inputs[4].dims[0]);
    const int32_t STATE_W_V = static_cast<int32_t>(ctx.inputs[5].dims[0]);
    const int32_t write_rows = static_cast<int32_t>(ctx.attrs->get_i64("write_rows", 0));
    if (M == 0) return Status::ok();
    const int32_t rc = {sym("flydsl_cca_state_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        M, HQ, HKV, STATE_W, STATE_W_V, write_rows, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "cca_state failed");
    return Status::ok();
}}
""")
    if "flydsl_zaya_router_bf16" in entry_ids:
        router_has_down = "flydsl_zaya_router_down_bf16" in entry_ids
        router_has_m4 = "flydsl_zaya_router_down_m4_bf16" in entry_ids
        router_has_m16 = "flydsl_zaya_router_down_m16_bf16" in entry_ids
        router_has_m = "flydsl_zaya_router_m_bf16" in entry_ids
        router_init = (
            "static void init_zaya_router_pair_bf16() {\n"
            "    init_flydsl_zaya_router_down_bf16();\n"
            + ("    init_flydsl_zaya_router_down_m4_bf16();\n" if router_has_m4 else "")
            + ("    init_flydsl_zaya_router_down_m16_bf16();\n" if router_has_m16 else "")
            + "    init_flydsl_zaya_router_bf16();\n"
            + ("    init_flydsl_zaya_router_m_bf16();\n" if router_has_m else "")
            + "}\n"
            "static void unload_zaya_router_pair_bf16() {\n"
            + ("    unload_flydsl_zaya_router_m_bf16();\n" if router_has_m else "")
            + "    unload_flydsl_zaya_router_bf16();\n"
            + ("    unload_flydsl_zaya_router_down_m16_bf16();\n" if router_has_m16 else "")
            + ("    unload_flydsl_zaya_router_down_m4_bf16();\n" if router_has_m4 else "")
            + "    unload_flydsl_zaya_router_down_bf16();\n"
            "}\n"
        ) if router_has_down else ""
        if router_has_down:
            down_sym = sym("flydsl_zaya_router_down_bf16")
            down_m4_sym = sym("flydsl_zaya_router_down_m4_bf16") if router_has_m4 else down_sym
            down_m16_sym = sym("flydsl_zaya_router_down_m16_bf16") if router_has_m16 else down_m4_sym
            router_down_call = f"""
    const int32_t rc_down = ((M >= 64 && (M % 16) == 0 && {1 if router_has_m16 else 0}) ? {down_m16_sym}_call(
        bufs[0], bufs[1], bufs[2], prev, rscale, bufs[ob + 2], M, K, use_eda, ctx.stream)
        : (M >= 4 && (M % 4) == 0 && {1 if router_has_m4 else 0}) ? {down_m4_sym}_call(
        bufs[0], bufs[1], bufs[2], prev, rscale, bufs[ob + 2], M, K, use_eda, ctx.stream)
        : {down_sym}_call(
        bufs[0], bufs[1], bufs[2], prev, rscale, bufs[ob + 2], M, K, use_eda, ctx.stream));
    if (rc_down != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "zaya_router down failed");
    }}"""
        else:
            router_down_call = ""
        rt_sym = sym("flydsl_zaya_router_bf16")
        rt_m_sym = sym("flydsl_zaya_router_m_bf16") if router_has_m else rt_sym
        parts.append(f"""
{router_init}static Status launch_flydsl_zaya_router_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& h = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(h.dims[0]);
    const int32_t K = static_cast<int32_t>(h.dims[1]);
    const int32_t use_eda = ctx.attrs->get_bool("use_eda", false) ? 1 : 0;
    const int32_t skip_id = static_cast<int32_t>(ctx.attrs->get_i64("skip_id", 16));
    const float eps = static_cast<float>(ctx.attrs->get_f64("eps", 1e-5));
    void* prev = (ctx.num_inputs > 10) ? bufs[10] : bufs[0];
    void* rscale = (ctx.num_inputs > 11) ? bufs[11] : bufs[3];
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    if (M == 0) return Status::ok();{router_down_call}
    const int32_t rc = ((M >= 64 && {1 if router_has_m else 0}) ? {rt_m_sym}_call(
        bufs[ob + 2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9],
        bufs[ob], bufs[ob + 1], M, skip_id, eps, ctx.stream)
        : {rt_sym}_call(
        bufs[ob + 2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9],
        bufs[ob], bufs[ob + 1], M, skip_id, eps, ctx.stream));
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "zaya_router failed");
    return Status::ok();
}}
""")
    if {"flydsl_act_rwht_quant_a8_pt_bf16", "flydsl_moe_gu_i8_bf16", "flydsl_moe_down_i8_bf16"}.issubset(entry_ids):
        pair_init = [
            "    init_flydsl_act_rwht_quant_a8_pt_bf16();",
            "    init_flydsl_moe_gu_i8_bf16();",
            "    init_flydsl_moe_down_i8_bf16();",
        ]
        pair_unload = [
            "    unload_flydsl_moe_down_i8_bf16();",
            "    unload_flydsl_moe_gu_i8_bf16();",
            "    unload_flydsl_act_rwht_quant_a8_pt_bf16();",
        ]
        if "flydsl_moe_down_i8_fused_bf16" in entry_ids:
            pair_init.append("    init_flydsl_moe_down_i8_fused_bf16();")
            pair_unload.insert(0, "    unload_flydsl_moe_down_i8_fused_bf16();")
        if zaya_has_nosum:
            pair_init.append("    init_flydsl_act_rwht_quant_a8_pt_nosum_bf16();")
            pair_unload.append("    unload_flydsl_act_rwht_quant_a8_pt_nosum_bf16();")
        if has_align_sort:
            pair_init.append("    init_flydsl_moe_align_sort_int32();")
            pair_unload.append("    unload_flydsl_moe_align_sort_int32();")
        if "flydsl_moe_gu_i8_wmma_bf16" in entry_ids:
            pair_init.append("    init_flydsl_moe_gu_i8_wmma_bf16();")
            pair_unload.insert(0, "    unload_flydsl_moe_gu_i8_wmma_bf16();")
        if "flydsl_moe_gu_i8_wmma_small_bf16" in entry_ids:
            pair_init.append("    init_flydsl_moe_gu_i8_wmma_small_bf16();")
            pair_unload.insert(0, "    unload_flydsl_moe_gu_i8_wmma_small_bf16();")
        if "flydsl_moe_down_i8_wmma_bf16" in entry_ids:
            pair_init.append("    init_flydsl_moe_down_i8_wmma_bf16();")
            pair_unload.insert(0, "    unload_flydsl_moe_down_i8_wmma_bf16();")
        if "flydsl_moe_down_i8_wmma_small_bf16" in entry_ids:
            pair_init.append("    init_flydsl_moe_down_i8_wmma_small_bf16();")
            pair_unload.insert(0, "    unload_flydsl_moe_down_i8_wmma_small_bf16();")
        pair_init_s = "\n".join(pair_init)
        pair_unload_s = "\n".join(pair_unload)
        parts.append(f"""
static size_t zaya_moe_i8_align256(size_t n) {{
    return (n + 255u) & ~size_t{{255u}};
}}

static size_t zaya_moe_i8_ws_bytes(int32_t M, int32_t K) {{
    const size_t xq_b = zaya_moe_i8_align256(static_cast<size_t>(M) * static_cast<size_t>(K / 4) * sizeof(int32_t));
    const size_t xs_b = zaya_moe_i8_align256(static_cast<size_t>(M) * sizeof(float));
    const size_t xsum_b = zaya_moe_i8_align256(static_cast<size_t>(M) * sizeof(int32_t));
    return xq_b + xs_b + xsum_b;
}}

static void init_zaya_moe_i8_pair_bf16() {{
{pair_init_s}
}}

static void unload_zaya_moe_i8_pair_bf16() {{
{pair_unload_s}
}}
""")
    if "flydsl_moe_gu_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_moe_gu_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& h = ctx.inputs[0];
    const TensorDesc& w = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(h.dims[0]);
    const int32_t H = static_cast<int32_t>(h.dims[1]);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t I = static_cast<int32_t>(w.dims[1] / 2);
    if (M == 0 || I == 0) return Status::ok();
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_moe_gu_bf16")}_call(
        bufs[0], bufs[1], bufs[1], bufs[2], bufs[ob], M, E, I, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_gu failed");
    return Status::ok();
}}
""")
    if "flydsl_moe_gu_i8_bf16" in entry_ids:
        gu_preq_wmma = ""
        if has_gu_wmma:
            small_gu_call = (f"""{sym("flydsl_moe_gu_i8_wmma_small_bf16")}""") if has_gu_wmma_small else None
            gu_preq_wmma = f"""    const bool wmma_ok = M >= kZayaMoeWmmaMinM &&
                         H > 0 && (H % 128) == 0 &&
                         I > 0 && (I % 128) == 0 && E > 0 && E <= 1024;
    if (wmma_ok) {{
        const size_t need = zaya_moe_gu_i8_wmma_ws_bytes(M, E);
        if (!ctx.workspace || ctx.workspace_bytes < need) {{
            return Status::error(StatusCode::OutOfMemory, "moe_gu_i8_preq wmma workspace too small");
        }}
        uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
        const size_t slot_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * sizeof(int32_t));
        void* sorted_slot = ws;
        void* offsets = ws + slot_b;
        int32_t wrc = {sym("flydsl_moe_align_sort_int32")}_call(
            bufs[4], sorted_slot, offsets, M, E, ctx.stream);
        if (wrc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "moe_gu_i8_preq align_sort failed (rc=" + std::to_string(wrc) + ")");
        }}
        if (M < 64) {{
            wrc = {sym("flydsl_moe_gu_i8_wmma_small_bf16")}_call(
                bufs[0], bufs[1], sorted_slot, offsets, bufs[2], bufs[3], bufs[ob], M, E, I, H, ctx.stream);
        }} else {{
            wrc = {sym("flydsl_moe_gu_i8_wmma_bf16")}_call(
                bufs[0], bufs[1], sorted_slot, offsets, bufs[2], bufs[3], bufs[ob], M, E, I, H, ctx.stream);
        }}
        if (wrc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "moe_gu_i8_preq wmma failed (rc=" + std::to_string(wrc) + ")");
        }}
        return Status::ok();
    }}
"""
        parts.append(f"""
static Status launch_flydsl_moe_gu_i8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& h = ctx.inputs[0];
    const TensorDesc& w = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(h.dims[0]);
    const int32_t H = static_cast<int32_t>(h.dims[1]);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t I = static_cast<int32_t>(w.dims[1] / 2);
    if (M == 0 || I == 0) return Status::ok();
    if (H <= 0 || (H % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "moe_gu_i8: H must be a positive multiple of 128");
    }}
    const size_t need = zaya_moe_i8_ws_bytes(M, H);
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "moe_gu_i8 workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    const size_t xq_b = zaya_moe_i8_align256(static_cast<size_t>(M) * static_cast<size_t>(H / 4) * sizeof(int32_t));
    const size_t xs_b = zaya_moe_i8_align256(static_cast<size_t>(M) * sizeof(float));
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;
    int32_t rc = {zaya_quant_sym}_call(
        bufs[0], x_q, x_s, x_sum, M, H, H, 0, 0, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "moe_gu_i8 activation quant failed (rc=" + std::to_string(rc) + ")");
    }}
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    rc = {sym("flydsl_moe_gu_i8_bf16")}_call(
        x_q, x_s, bufs[1], bufs[2], bufs[3], bufs[ob], M, E, I, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_gu_i8 failed");
    return Status::ok();
}}

static Status launch_flydsl_moe_gu_i8_preq_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xqd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xqd.dims[0]);
    const int32_t H = static_cast<int32_t>(xqd.dims[1]) * 4;
    const TensorDesc& w = ctx.inputs[2];
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t I = static_cast<int32_t>(w.dims[1] / 2);
    if (M == 0 || I == 0) return Status::ok();
    if (H <= 0 || (H % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "moe_gu_i8_preq: H must be a positive multiple of 128");
    }}
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
{gu_preq_wmma}    const int32_t rc = {sym("flydsl_moe_gu_i8_bf16")}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[ob], M, E, I, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_gu_i8_preq failed");
    return Status::ok();
}}
""")
    if "flydsl_moe_down_bf16" in entry_ids:
        parts.append(f"""
static Status launch_flydsl_moe_down_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& a = ctx.inputs[0];
    const TensorDesc& w = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(a.dims[0]);
    const int32_t I = static_cast<int32_t>(a.dims[1]);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t H = static_cast<int32_t>(w.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym("flydsl_moe_down_bf16")}_call(
        bufs[0], bufs[1], bufs[1], bufs[2], bufs[3], bufs[ob], M, E, H, I, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_down failed");
    return Status::ok();
}}
""")
    if "flydsl_moe_down_i8_bf16" in entry_ids:
        fused_down_probe = ""
        if "flydsl_moe_down_i8_fused_bf16" in entry_ids:
            fused_down_probe = f"""    if (I <= 4096) {{
        int32_t rcf = {sym("flydsl_moe_down_i8_fused_bf16")}_call(
            bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[ob], M, E, H, I, ctx.stream);
        if (rcf != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "moe_down_i8 fused failed (rc=" + std::to_string(rcf) + ")");
        }}
        return Status::ok();
    }}
"""
        down_wmma_probe = ""
        if has_dn_wmma:
            down_wmma_probe = f"""    const bool wmma_ok = M >= kZayaMoeWmmaMinM &&
                         I > 0 && (I % 128) == 0 &&
                         H > 0 && (H % 128) == 0 && E > 0 && E <= 1024;
    if (wmma_ok) {{
        const size_t need = zaya_moe_down_i8_wmma_ws_bytes(M, E, H, I);
        if (!ctx.workspace || ctx.workspace_bytes < need) {{
            return Status::error(StatusCode::OutOfMemory, "moe_down_i8 wmma workspace too small");
        }}
        uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
        const size_t xq_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * static_cast<size_t>(I / 4) * sizeof(int32_t));
        const size_t xs_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * sizeof(float));
        const size_t slot_b = zaya_moe_wmma_align256(static_cast<size_t>(M) * sizeof(int32_t));
        void* x_q = ws;
        void* x_s = ws + xq_b;
        void* sorted_slot = ws + xq_b + xs_b;
        void* offsets = ws + xq_b + xs_b + slot_b;
        int32_t wrc = {zaya_quant_sym}_call(
            bufs[0], x_q, x_s, sorted_slot, M, I, I, 0, 0, ctx.stream);
        if (wrc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "moe_down_i8 wmma quant failed (rc=" + std::to_string(wrc) + ")");
        }}
        wrc = {sym("flydsl_moe_align_sort_int32")}_call(
            bufs[3], sorted_slot, offsets, M, E, ctx.stream);
        if (wrc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "moe_down_i8 align_sort failed (rc=" + std::to_string(wrc) + ")");
        }}
        if (M < 64) {{
            wrc = {sym("flydsl_moe_down_i8_wmma_small_bf16")}_call(
                x_q, x_s, sorted_slot, offsets, bufs[1], bufs[2], bufs[4], bufs[ob], M, E, H, I, ctx.stream);
        }} else {{
            wrc = {sym("flydsl_moe_down_i8_wmma_bf16")}_call(
                x_q, x_s, sorted_slot, offsets, bufs[1], bufs[2], bufs[4], bufs[ob], M, E, H, I, ctx.stream);
        }}
        if (wrc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "moe_down_i8 wmma failed (rc=" + std::to_string(wrc) + ")");
        }}
        return Status::ok();
    }}
"""
        parts.append(f"""
static Status launch_flydsl_moe_down_i8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& a = ctx.inputs[0];
    const TensorDesc& w = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(a.dims[0]);
    const int32_t I = static_cast<int32_t>(a.dims[1]);
    const int32_t E = static_cast<int32_t>(w.dims[0]);
    const int32_t H = static_cast<int32_t>(w.dims[1]);
    if (M == 0 || H == 0) return Status::ok();
    if (I <= 0 || (I % 128) != 0) {{
        return Status::error(StatusCode::InvalidArg, "moe_down_i8: I must be a positive multiple of 128");
    }}
    const int32_t ob = static_cast<int32_t>(ctx.num_inputs);
{down_wmma_probe}{fused_down_probe}    const size_t need = zaya_moe_i8_ws_bytes(M, I);
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::OutOfMemory, "moe_down_i8 workspace too small");
    }}
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    const size_t xq_b = zaya_moe_i8_align256(static_cast<size_t>(M) * static_cast<size_t>(I / 4) * sizeof(int32_t));
    const size_t xs_b = zaya_moe_i8_align256(static_cast<size_t>(M) * sizeof(float));
    void* x_q = base;
    void* x_s = base + xq_b;
    void* x_sum = base + xq_b + xs_b;
    int32_t rc = {zaya_quant_sym}_call(
        bufs[0], x_q, x_s, x_sum, M, I, I, 0, 0, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "moe_down_i8 activation quant failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {sym("flydsl_moe_down_i8_bf16")}_call(
        x_q, x_s, bufs[1], bufs[2], bufs[3], bufs[4], bufs[ob], M, E, H, I, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "moe_down_i8 failed");
    return Status::ok();
}}
""")
    return "\n".join(parts)


def _emit_zaya_reg(entry_ids: set, arch: str) -> str:
    parts: List[str] = []
    has_align_sort = "flydsl_moe_align_sort_int32" in entry_ids
    has_gu_wmma = has_align_sort and "flydsl_moe_gu_i8_wmma_bf16" in entry_ids
    has_dn_wmma = has_align_sort and "flydsl_moe_down_i8_wmma_bf16" in entry_ids
    has_gu_wmma_small = has_align_sort and "flydsl_moe_gu_i8_wmma_small_bf16" in entry_ids
    has_dn_wmma_small = has_align_sort and "flydsl_moe_down_i8_wmma_small_bf16" in entry_ids

    def reg(op_name: str, variant: str, launch: str, init_kid: str,
            in_pat: str = "{}", out_pat: str = "{}", workspace: str = "",
            init_fn: str = "", unload_fn: str = "") -> None:
        ws_line = f"        ke.workspace_fn = {workspace};\n" if workspace else ""
        init_expr = init_fn or f"init_{init_kid}"
        unload_expr = unload_fn or f"unload_{init_kid}"
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "{op_name}", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{variant}";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {in_pat};
        ke.output_dtypes = {out_pat};
{ws_line}        ke.launch = {launch};
        ke.init_module = {init_expr};
        ke.unload_module = {unload_expr};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")

    if "flydsl_rmsnorm_mixed_bf16" in entry_ids:
        reg("rmsnorm_mixed", "flydsl_rmsnorm_mixed_bf16", "launch_flydsl_rmsnorm_mixed_bf16", "flydsl_rmsnorm_mixed_bf16")
    if "flydsl_rmsnorm_mixed_quant_a8_bf16" in entry_ids:
        reg("rmsnorm_mixed_quant_a8", "flydsl_rmsnorm_mixed_quant_a8_bf16",
            "launch_flydsl_rmsnorm_mixed_quant_a8_bf16", "flydsl_rmsnorm_mixed_quant_a8_bf16",
            in_pat="{DType::FP32, DType::BF16}", out_pat="{DType::INT32, DType::FP32}")
    if "flydsl_rmsnorm_mixed_quant_a8_out_bf16" in entry_ids:
        reg("rmsnorm_mixed_quant_a8_out", "flydsl_rmsnorm_mixed_quant_a8_out_bf16",
            "launch_flydsl_rmsnorm_mixed_quant_a8_out_bf16", "flydsl_rmsnorm_mixed_quant_a8_out_bf16",
            in_pat="{DType::FP32, DType::BF16}", out_pat="{DType::BF16, DType::INT32, DType::FP32}")
    if "flydsl_residual_rmsnorm_quant_a8_bf16" in entry_ids:
        reg("residual_rmsnorm_quant_a8", "flydsl_residual_rmsnorm_quant_a8_bf16",
            "launch_flydsl_residual_rmsnorm_quant_a8_bf16", "flydsl_residual_rmsnorm_quant_a8_bf16",
            in_pat="{DType::BF16, DType::BF16, DType::BF16, DType::FP32, DType::BF16, DType::BF16, DType::BF16}",
            out_pat="{DType::FP32, DType::INT32, DType::FP32}")
    if "flydsl_residual_rmsnorm_quant_a8_out_bf16" in entry_ids:
        reg("residual_rmsnorm_quant_a8_out", "flydsl_residual_rmsnorm_quant_a8_out_bf16",
            "launch_flydsl_residual_rmsnorm_quant_a8_out_bf16", "flydsl_residual_rmsnorm_quant_a8_out_bf16",
            in_pat="{DType::BF16, DType::BF16, DType::BF16, DType::FP32, DType::BF16, DType::BF16, DType::BF16}",
            out_pat="{DType::FP32, DType::BF16, DType::INT32, DType::FP32}")
    if "flydsl_affine_scale_bf16" in entry_ids:
        reg("affine_scale", "flydsl_affine_scale_bf16", "launch_flydsl_affine_scale_bf16", "flydsl_affine_scale_bf16")
    if "flydsl_residual_merge_bf16" in entry_ids:
        reg("residual_merge", "flydsl_residual_merge_bf16", "launch_flydsl_residual_merge_bf16",
            "flydsl_residual_merge_bf16", out_pat="{DType::FP32}")
    if "flydsl_residual_merge_bf16out_bf16" in entry_ids:
        reg("residual_merge", "flydsl_residual_merge_bf16out_bf16", "launch_flydsl_residual_merge_bf16out_bf16",
            "flydsl_residual_merge_bf16out_bf16", out_pat="{DType::BF16}")
    if "flydsl_sdpa_kv_bf16" in entry_ids:
        reg("sdpa_kv", "flydsl_sdpa_kv_bf16", "launch_flydsl_sdpa_kv_bf16", "flydsl_sdpa_kv_bf16")
    if "flydsl_sdpa_kv_tiled_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_tiled_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 350;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] < 16 || qd.dims[2] != 128 || !kd.same_shape(vd) || kd.dims[2] != 128) return false;
            if (q.attrs && !q.attrs->get_bool("tiled", true)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0;
        }};
        ke.launch = launch_flydsl_sdpa_kv_tiled_bf16;
        ke.init_module = init_flydsl_sdpa_kv_tiled_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_tiled_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_splitk_g4_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_splitk_g4_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 375;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] < 16 || qd.dims[0] >= 64 || kd.dims[0] <= 4096) return false;
            if (qd.dims[2] != 128 || !kd.same_shape(vd) || kd.dims[2] != 128) return false;
            if (q.attrs && !q.attrs->get_bool("tiled", true)) return false;
            if (q.attrs && q.attrs->get_bool("ring", false)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t m = (*q.inputs)[0].dims[0];
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = sdpa_kv_splitk_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(m * hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_flydsl_sdpa_kv_splitk_g4_bf16;
        ke.init_module = init_sdpa_kv_splitk_g4_pair_bf16;
        ke.unload_module = unload_sdpa_kv_splitk_g4_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_wmma_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_wmma_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 400;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] < 64 || qd.dims[2] != 128 || !kd.same_shape(vd) || kd.dims[2] != 128) return false;
            if (q.attrs && !q.attrs->get_bool("tiled", true)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0;
        }};
        ke.launch = launch_flydsl_sdpa_kv_wmma_bf16;
        ke.init_module = init_flydsl_sdpa_kv_wmma_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_wmma_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_sf_wmma_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_sf", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_sf_wmma_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.hip_graph_safe = true;
        ke.priority = 300;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 6 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kcache = (*q.inputs)[3];
            return qd.rank == 3 && kcache.rank == 3 && qd.dims[2] == 128 &&
                   kcache.dims[1] > 0 && (qd.dims[1] % kcache.dims[1]) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 4) return 0;
            const int64_t m = (*q.inputs)[0].dims[0];
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[3].dims[0]);
            const int32_t splits = sdpa_kv_sf_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(m * hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_flydsl_sdpa_kv_sf_wmma_bf16;
        ke.init_module = init_sdpa_kv_sf_wmma_pair_bf16;
        ke.unload_module = unload_sdpa_kv_sf_wmma_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    if "flydsl_sdpa_kv_sf_wmma_i8_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_sf_i8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_sf_wmma_i8_bf16";
        ke.arch = "{arch}";
        ke.device = DeviceType::Hip;
        ke.backend = Backend::FlyDsl;
        ke.hip_graph_safe = true;
        ke.priority = 300;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT8, DType::INT8, DType::FP16, DType::FP16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 8 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kcache = (*q.inputs)[3];
            return qd.rank == 3 && kcache.rank == 3 && qd.dims[2] == 128 &&
                   kcache.dims[1] > 0 && (qd.dims[1] % kcache.dims[1]) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 4) return 0;
            const int64_t m = (*q.inputs)[0].dims[0];
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[3].dims[0]);
            const int32_t splits = sdpa_kv_sf_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(m * hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_flydsl_sdpa_kv_sf_wmma_i8_bf16;
        ke.init_module = init_sdpa_kv_sf_wmma_i8_pair_bf16;
        ke.unload_module = unload_sdpa_kv_sf_wmma_i8_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    if "flydsl_sdpa_kv_sf_bf16" in entry_ids:
        reg("sdpa_kv_sf", "flydsl_sdpa_kv_sf_bf16", "launch_flydsl_sdpa_kv_sf_bf16", "flydsl_sdpa_kv_sf_bf16",
            in_pat="{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::INT32}",
            out_pat="{DType::BF16}")
    if "flydsl_cca_bf16" in entry_ids:
        reg("cca_mix", "flydsl_cca_bf16", "launch_flydsl_cca_bf16", "flydsl_cca_bf16")
    if "flydsl_cca_state_bf16" in entry_ids:
        reg("cca_state", "flydsl_cca_state_bf16", "launch_flydsl_cca_state_bf16", "flydsl_cca_state_bf16")
    if "flydsl_zaya_router_bf16" in entry_ids:
        reg("zaya_router", "flydsl_zaya_router_bf16", "launch_flydsl_zaya_router_bf16", "flydsl_zaya_router_bf16",
            init_fn=("init_zaya_router_pair_bf16" if "flydsl_zaya_router_down_bf16" in entry_ids else ""),
            unload_fn=("unload_zaya_router_pair_bf16" if "flydsl_zaya_router_down_bf16" in entry_ids else ""))
    if "flydsl_moe_gu_bf16" in entry_ids:
        reg("moe_gu", "flydsl_moe_gu_bf16", "launch_flydsl_moe_gu_bf16", "flydsl_moe_gu_bf16")
    moe_i8_ws = "[](const KernelMatchQuery& q) -> size_t { if (!q.inputs || q.inputs->size() < 1) return 0; const TensorDesc& x = (*q.inputs)[0]; if (x.rank < 2) return 0; return zaya_moe_i8_ws_bytes(static_cast<int32_t>(x.dims[0]), static_cast<int32_t>(x.dims[1])); }"
    gu_preq_ws = "[](const KernelMatchQuery& q) -> size_t { if (!q.inputs || q.inputs->size() < 3) return 0; const TensorDesc& xq = (*q.inputs)[0]; const TensorDesc& w = (*q.inputs)[2]; if (xq.rank < 2 || w.rank < 3) return 0; const int32_t M = static_cast<int32_t>(xq.dims[0]); if (M < kZayaMoeWmmaMinM) return 0; return zaya_moe_gu_i8_wmma_ws_bytes(M, static_cast<int32_t>(w.dims[0])); }"
    down_i8_ws = moe_i8_ws
    if has_dn_wmma:
        down_i8_ws = "[](const KernelMatchQuery& q) -> size_t { if (!q.inputs || q.inputs->size() < 2) return 0; const TensorDesc& a = (*q.inputs)[0]; const TensorDesc& w = (*q.inputs)[1]; if (a.rank < 2 || w.rank < 3) return 0; const int32_t M = static_cast<int32_t>(a.dims[0]); const int32_t I = static_cast<int32_t>(a.dims[1]); const int32_t E = static_cast<int32_t>(w.dims[0]); const int32_t H = static_cast<int32_t>(w.dims[1]); size_t need = zaya_moe_i8_ws_bytes(M, I); if (M >= kZayaMoeWmmaMinM) { const size_t wn = zaya_moe_down_i8_wmma_ws_bytes(M, E, H, I); if (wn > need) need = wn; } return need; }"
    if "flydsl_moe_gu_i8_bf16" in entry_ids:
        reg("moe_gu_i8", "flydsl_moe_gu_i8_bf16", "launch_flydsl_moe_gu_i8_bf16", "flydsl_moe_gu_i8_bf16",
            workspace=moe_i8_ws, init_fn="init_zaya_moe_i8_pair_bf16", unload_fn="unload_zaya_moe_i8_pair_bf16")
        reg("moe_gu_i8_preq", "flydsl_moe_gu_i8_preq_bf16", "launch_flydsl_moe_gu_i8_preq_bf16",
            "flydsl_moe_gu_i8_bf16",
            in_pat="{DType::INT32, DType::FP32, DType::INT8, DType::FP16, DType::INT32}",
            out_pat="{DType::BF16}",
            workspace=(gu_preq_ws if has_gu_wmma else ""),
            init_fn="init_zaya_moe_i8_pair_bf16", unload_fn="unload_zaya_moe_i8_pair_bf16")
    if "flydsl_moe_down_bf16" in entry_ids:
        reg("moe_down", "flydsl_moe_down_bf16", "launch_flydsl_moe_down_bf16", "flydsl_moe_down_bf16")
    if "flydsl_moe_down_i8_bf16" in entry_ids:
        reg("moe_down_i8", "flydsl_moe_down_i8_bf16", "launch_flydsl_moe_down_i8_bf16", "flydsl_moe_down_i8_bf16",
            workspace=down_i8_ws, init_fn="init_zaya_moe_i8_pair_bf16", unload_fn="unload_zaya_moe_i8_pair_bf16")
    return "\n".join(parts)


def _emit_vision_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    if "flydsl_layernorm_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_layernorm_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_layernorm_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs ? ctx.attrs->get_f64("eps", 1e-6) : 1e-6);
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs], M, C, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "layernorm failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_bias_gelu_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_bias_gelu_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_bias_gelu_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[ctx.num_inputs], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "bias_gelu failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_bias_add_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_bias_add_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_bias_add_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[ctx.num_inputs], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "bias_add failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_lfm3_vision_conv2d_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_lfm3_vision_conv2d_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_lfm3_vision_conv2d_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& bg = ctx.inputs[0];
    const int32_t N = static_cast<int32_t>(bg.dims[0]);
    const int32_t C = static_cast<int32_t>(bg.dims[1]);
    if (N <= 0 || C <= 0) return Status::ok();
    const int32_t H = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("height", 0) : 0);
    const int32_t W = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("width", 0) : 0);
    const int32_t merge = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("merge_size", 2) : 2);
    if (H <= 0 || W <= 0 || merge <= 0 || H * W != N) {{
        return Status::error(StatusCode::InvalidArg, "lfm3_vision_conv2d: invalid height/width/merge_size");
    }}
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs], N, C, H, W, merge, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "lfm3_vision_conv2d failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_lfm3_audio_shortconv_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_lfm3_audio_shortconv_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_lfm3_audio_shortconv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& bcx = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(bcx.dims[0]);
    const int32_t C = static_cast<int32_t>(bcx.dims[1] / 3);
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[ctx.num_inputs], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "lfm3_audio_shortconv failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_dflare_fuse_norm_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflare_fuse_norm_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflare_fuse_norm_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& t0 = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(t0.dims[0]);
    const int32_t H = static_cast<int32_t>(t0.dims[1]);
    const int32_t row = ctx.attrs ? static_cast<int32_t>(ctx.attrs->get_i64("row", 0)) : 0;
    const float eps = ctx.attrs ? static_cast<float>(ctx.attrs->get_f64("eps", 1e-6)) : 1e-6f;
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[ctx.num_inputs], M, H, row, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "dflare_fuse_norm failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_dflare_rnn_gates_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflare_rnn_gates_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflare_rnn_gates_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t R = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const int32_t H = static_cast<int32_t>(ctx.inputs[2].dims[1]);
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[ctx.num_inputs], R, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "dflare_rnn_gates failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_dflare_emb_i8_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflare_emb_i8_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflare_emb_i8_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t V = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t R = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs], V, R, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "dflare_emb_i8 failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    if "flydsl_lfm3_audio_sdpa_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_lfm3_audio_sdpa_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_lfm3_audio_sdpa_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& k = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t HQ = static_cast<int32_t>(q.dims[1]);
    const int32_t D = static_cast<int32_t>(q.dims[2]);
    const int32_t HKV = static_cast<int32_t>(k.dims[1]);
    const float scale = static_cast<float>(ctx.attrs->get_f64("scale", 1.0 / std::sqrt(static_cast<double>(D))));
    const int32_t sw = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[ctx.num_inputs], M, HQ, HKV, D, scale, sw, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "lfm3_audio_sdpa failed (rc=" + std::to_string(rc) + ")");
    return Status::ok();
}}
""")
    return "\n".join(parts)


def _emit_vision_reg(entry_ids: set, arch: str) -> str:
    parts = []
    specs = [
        ("flydsl_layernorm_bf16", "layernorm", "{DType::BF16, DType::BF16, DType::BF16}"),
        ("flydsl_bias_gelu_bf16", "bias_gelu", "{DType::BF16, DType::BF16}"),
        ("flydsl_bias_add_bf16", "bias_add", "{DType::BF16, DType::BF16}"),
        ("flydsl_lfm3_vision_conv2d_bf16", "lfm3_vision_conv2d", "{DType::BF16, DType::BF16, DType::BF16}"),
        ("flydsl_lfm3_audio_shortconv_bf16", "lfm3_audio_shortconv", "{DType::BF16, DType::BF16}"),
        ("flydsl_dflare_fuse_norm_bf16", "dflare_fuse_norm", "{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16}"),
        ("flydsl_dflare_rnn_gates_bf16", "dflare_rnn_gates", "{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16}"),
        ("flydsl_dflare_emb_i8_bf16", "dflare_emb_i8", "{DType::INT8, DType::FP16, DType::INT32}"),
        ("flydsl_lfm3_audio_sdpa_bf16", "lfm3_audio_sdpa", "{DType::BF16, DType::BF16, DType::BF16}"),
    ]
    for kid, op_name, in_dt in specs:
        if kid in entry_ids:
            parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "{op_name}", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{kid}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {in_dt};
        ke.output_dtypes = {{DType::BF16}};
        ke.launch = launch_{kid};
        ke.init_module = init_{kid};
        ke.unload_module = unload_{kid};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    return "\n".join(parts)


def _emit_dory2_gdp_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    if "flydsl_dory2_gdp_decode_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dory2_gdp_decode_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dory2_gdp_decode_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& v = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t KH = static_cast<int32_t>(q.dims[1]);
    const int32_t VH = static_cast<int32_t>(v.dims[2]);
    if (M <= 0 || KH <= 0 || VH <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        bufs[oi], M, KH, VH, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_gdp_decode failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_dory2_gdp_decode_snap_bf16" in entry_ids:
        snap_sym = f"loom_aot_flydsl_dory2_gdp_decode_snap_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dory2_gdp_decode_snap_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& v = ctx.inputs[2];
    const TensorDesc& sn = ctx.inputs[8];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t KH = static_cast<int32_t>(q.dims[1]);
    const int32_t VH = static_cast<int32_t>(v.dims[2]);
    if (M <= 0 || KH <= 0 || VH <= 0) return Status::ok();
    const int32_t slot = static_cast<int32_t>(ctx.attrs->get_i64("slot", 0));
    const int32_t n_slots = static_cast<int32_t>(ctx.attrs->get_i64("n_slots", 1));
    const int32_t snap_toks = static_cast<int32_t>(sn.dims[0]);
    const int32_t stride_elems = static_cast<int32_t>(((VH * 64 * 32) + 63) & ~63);
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {snap_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
        bufs[oi], M, KH, VH, n_slots, slot, snap_toks, stride_elems, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_gdp_decode_snap failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    s0_id = "flydsl_dory2_gdp_wy_s0_bf16"
    s1_id = "flydsl_dory2_gdp_wy_s1_bf16"
    s2_id = "flydsl_dory2_gdp_wy_s2_bf16"
    if s0_id in entry_ids and s1_id in entry_ids and s2_id in entry_ids:
        s0_sym = f"loom_aot_{s0_id}_{arch}"
        s1_sym = f"loom_aot_{s1_id}_{arch}"
        s2_sym = f"loom_aot_{s2_id}_{arch}"
        parts.append(f"""
static constexpr int64_t kDory2GdpWyWin = 1024;
static constexpr size_t dory2_gdp_align256(size_t n) {{ return (n + 255u) & ~size_t(255u); }}

static size_t dory2_gdp_wy_ws_bytes(int64_t M, int64_t KH, int64_t VH) {{
    if (M <= 0 || KH <= 0 || VH <= 0) return 0;
    const int64_t win = M < kDory2GdpWyWin ? M : kDory2GdpWyWin;
    const size_t nc = static_cast<size_t>((win + 15) / 16);
    const size_t vh = static_cast<size_t>(VH);
    const size_t kh = static_cast<size_t>(KH);
    return dory2_gdp_align256(nc * vh * 6u * 256u * 2u) +
           dory2_gdp_align256(nc * vh * 16u * 48u * 2u) +
           dory2_gdp_align256(nc * vh * 48u * 2u) +
           dory2_gdp_align256(nc * vh * 16u * 4u) +
           dory2_gdp_align256(nc * kh * 16u * 64u * 2u) +
           dory2_gdp_align256(nc * kh * 48u * 64u * 2u) +
           dory2_gdp_align256(nc * kh * 48u * 64u * 2u) +
           dory2_gdp_align256(nc * kh * 6u * 256u * 2u) +
           dory2_gdp_align256(nc * kh * 3u * 256u * 2u);
}}

static size_t workspace_dory2_gdp_prefill(const KernelMatchQuery& q) {{
    if (!q.inputs || q.inputs->size() != 8) return 0;
    return dory2_gdp_wy_ws_bytes((*q.inputs)[0].dims[0], (*q.inputs)[0].dims[1], (*q.inputs)[2].dims[2]);
}}

static void init_flydsl_dory2_gdp_prefill_bundle() {{
    init_{s0_id}();
    init_{s1_id}();
    init_{s2_id}();
}}

static void unload_flydsl_dory2_gdp_prefill_bundle() {{
    unload_{s0_id}();
    unload_{s1_id}();
    unload_{s2_id}();
}}

static Status launch_flydsl_dory2_gdp_prefill_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& q = ctx.inputs[0];
    const TensorDesc& v = ctx.inputs[2];
    const int32_t M = static_cast<int32_t>(q.dims[0]);
    const int32_t KH = static_cast<int32_t>(q.dims[1]);
    const int32_t VH = static_cast<int32_t>(v.dims[2]);
    if (M <= 0 || KH <= 0 || VH <= 0) return Status::ok();
    const size_t need = dory2_gdp_wy_ws_bytes(M, KH, VH);
    if (!ctx.workspace || ctx.workspace_bytes < need) {{
        return Status::error(StatusCode::InvalidArg, "dory2_gdp_prefill workspace too small");
    }}
    const int64_t win = M < kDory2GdpWyWin ? M : kDory2GdpWyWin;
    const size_t nc = static_cast<size_t>((win + 15) / 16);
    const size_t vh = static_cast<size_t>(VH);
    const size_t kh = static_cast<size_t>(KH);
    const size_t st = dory2_gdp_align256(nc * vh * 6u * 256u * 2u);
    const size_t sa = dory2_gdp_align256(nc * vh * 16u * 48u * 2u);
    const size_t sb = dory2_gdp_align256(nc * vh * 48u * 2u);
    const size_t sg = dory2_gdp_align256(nc * vh * 16u * 4u);
    const size_t sq = dory2_gdp_align256(nc * kh * 16u * 64u * 2u);
    const size_t sk = dory2_gdp_align256(nc * kh * 48u * 64u * 2u);
    const size_t skr = dory2_gdp_align256(nc * kh * 48u * 64u * 2u);
    const size_t skk = dory2_gdp_align256(nc * kh * 6u * 256u * 2u);
    uint8_t* base = static_cast<uint8_t*>(ctx.workspace);
    size_t off = 0;
    void* ws_t = base + off; off += st;
    void* ws_a = base + off; off += sa;
    void* ws_b = base + off; off += sb;
    void* ws_g = base + off; off += sg;
    void* ws_qn = base + off; off += sq;
    void* ws_kn = base + off; off += sk;
    void* ws_kr = base + off; off += skr;
    void* ws_kk = base + off; off += skk;
    void* ws_qk = base + off;
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    for (int32_t m_off = 0; m_off < M; m_off += static_cast<int32_t>(kDory2GdpWyWin)) {{
        const int32_t mw = (M - m_off) < static_cast<int32_t>(kDory2GdpWyWin) ? (M - m_off) : static_cast<int32_t>(kDory2GdpWyWin);
        int32_t rc = {s0_sym}_call(bufs[0], bufs[1], ws_qn, ws_kn, ws_kr, ws_kk, ws_qk, m_off, mw, M, KH, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "dory2_gdp_wy_s0 failed (rc=" + std::to_string(rc) + ")");
        }}
        rc = {s1_sym}_call(bufs[3], bufs[4], bufs[5], bufs[6],
                            ws_t, ws_a, ws_b, ws_g, ws_kk, ws_qk,
                            m_off, mw, M, KH, VH, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "dory2_gdp_wy_s1 failed (rc=" + std::to_string(rc) + ")");
        }}
        rc = {s2_sym}_call(ws_t, ws_a, ws_b, ws_g, bufs[2], ws_qn, ws_kn, ws_kr, bufs[7], bufs[oi],
                            m_off, mw, M, KH, VH, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "dory2_gdp_wy_s2 failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    return "".join(parts)


def _emit_dory2_ops_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    dec_id = "flydsl_dory2_conv1d_silu_k4_dec_bf16"
    pf_id = "flydsl_dory2_conv1d_silu_k4_pf_bf16"
    cmt_id = "flydsl_dory2_conv1d_k4_commit_bf16"
    if dec_id in entry_ids:
        dec_sym = f"loom_aot_{dec_id}_{arch}"
        parts.append(f"""
static Status launch_{dec_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {dec_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_silu_k4_dec failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if pf_id in entry_ids and cmt_id in entry_ids:
        pf_sym = f"loom_aot_{pf_id}_{arch}"
        cmt_sym = f"loom_aot_{cmt_id}_{arch}"
        parts.append(f"""
static void init_flydsl_dory2_conv1d_silu_k4_pf_bundle() {{
    init_{pf_id}();
    init_{cmt_id}();
}}

static void unload_flydsl_dory2_conv1d_silu_k4_pf_bundle() {{
    unload_{pf_id}();
    unload_{cmt_id}();
}}

static Status launch_flydsl_dory2_conv1d_silu_k4_pf_bundle(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    int32_t rc = {pf_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_silu_k4_pf failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {cmt_sym}_call(bufs[0], bufs[2], bufs[3], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_k4_commit failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    vkq_dec_id = "flydsl_dory2_conv1d_silu_k4_vkq_dec_bf16"
    vkq_snap_id = "flydsl_dory2_conv1d_silu_k4_vkq_snap_bf16"
    if vkq_snap_id in entry_ids:
        vkq_snap_sym = f"loom_aot_{vkq_snap_id}_{arch}"
        parts.append(f"""
static Status launch_{vkq_snap_id}(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t M = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t CV = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const int32_t CK = static_cast<int32_t>(ctx.inputs[1].dims[1]);
    const int32_t CQ = static_cast<int32_t>(ctx.inputs[2].dims[1]);
    if (M <= 0 || CV <= 0 || CK <= 0 || CQ <= 0) return Status::ok();
    auto a256 = [](size_t n) -> size_t {{ return (n + 255u) & ~size_t(255u); }};
    const int32_t cv_e = static_cast<int32_t>(a256(3u * static_cast<size_t>(CV) * 2u) / 2u);
    const int32_t ck_e = static_cast<int32_t>(a256(3u * static_cast<size_t>(CK) * 2u) / 2u);
    const int32_t cq_e = static_cast<int32_t>(a256(3u * static_cast<size_t>(CQ) * 2u) / 2u);
    const int32_t slot = static_cast<int32_t>(ctx.attrs->get_i64("slot", 0));
    const int32_t n_slots = static_cast<int32_t>(ctx.attrs->get_i64("n_slots", 1));
    const int32_t snap_toks = static_cast<int32_t>(ctx.inputs[8].dims[0]);
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {vkq_snap_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
        bufs[oi], bufs[oi + 1], bufs[oi + 2],
        M, CV, CK, CQ, n_slots, slot, snap_toks, cv_e, cv_e + ck_e, cv_e + ck_e + cq_e, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_silu_k4_vkq_snap failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    vkq_pf_id = "flydsl_dory2_conv1d_silu_k4_vkq_pf_bf16"
    vkq_cmt_id = "flydsl_dory2_conv1d_k4_vkq_commit_bf16"
    if vkq_dec_id in entry_ids:
        vkq_dec_sym = f"loom_aot_{vkq_dec_id}_{arch}"
        parts.append(f"""
static Status launch_{vkq_dec_id}(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t M = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t CV = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const int32_t CK = static_cast<int32_t>(ctx.inputs[1].dims[1]);
    const int32_t CQ = static_cast<int32_t>(ctx.inputs[2].dims[1]);
    if (M <= 0 || CV <= 0 || CK <= 0 || CQ <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {vkq_dec_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        bufs[oi], bufs[oi + 1], bufs[oi + 2], M, CV, CK, CQ, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_silu_k4_vkq_dec failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if vkq_pf_id in entry_ids and vkq_cmt_id in entry_ids:
        vkq_pf_sym = f"loom_aot_{vkq_pf_id}_{arch}"
        vkq_cmt_sym = f"loom_aot_{vkq_cmt_id}_{arch}"
        parts.append(f"""
static void init_flydsl_dory2_conv1d_silu_k4_vkq_pf_bundle() {{
    init_{vkq_pf_id}();
    init_{vkq_cmt_id}();
}}

static void unload_flydsl_dory2_conv1d_silu_k4_vkq_pf_bundle() {{
    unload_{vkq_pf_id}();
    unload_{vkq_cmt_id}();
}}

static Status launch_flydsl_dory2_conv1d_silu_k4_vkq_pf_bundle(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t M = static_cast<int32_t>(ctx.inputs[0].dims[0]);
    const int32_t CV = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    const int32_t CK = static_cast<int32_t>(ctx.inputs[1].dims[1]);
    const int32_t CQ = static_cast<int32_t>(ctx.inputs[2].dims[1]);
    if (M <= 0 || CV <= 0 || CK <= 0 || CQ <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    int32_t rc = {vkq_pf_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7],
        bufs[oi], bufs[oi + 1], bufs[oi + 2], M, CV, CK, CQ, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_silu_k4_vkq_pf failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {vkq_cmt_sym}_call(bufs[0], bufs[1], bufs[2], bufs[4], bufs[5], bufs[6], bufs[7], M, CV, CK, CQ, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_conv1d_k4_vkq_commit failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    gn_id = "flydsl_dory2_gated_rmsnorm_bf16"
    if gn_id in entry_ids:
        gn_sym = f"loom_aot_{gn_id}_{arch}"
        parts.append(f"""
static Status launch_{gn_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t D = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || D <= 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs ? ctx.attrs->get_f64("eps", 1e-5) : 1e-5);
    const int32_t G = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("group_size", 384) : 384);
    const int32_t gate_first = (ctx.attrs ? ctx.attrs->get_bool("gate_before_norm", true) : true) ? 1 : 0;
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {gn_sym}_call(bufs[0], bufs[1], bufs[2], bufs[oi], M, D, G, eps, gate_first, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_gated_rmsnorm failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    r2_id = "flydsl_relu2_bf16"
    if r2_id in entry_ids:
        r2_sym = f"loom_aot_{r2_id}_{arch}"
        parts.append(f"""
static Status launch_{r2_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    int64_t n64 = 1;
    for (uint32_t i = 0; i < x.rank; ++i) n64 *= x.dims[i];
    if (n64 <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {r2_sym}_call(bufs[0], bufs[oi], static_cast<int32_t>(n64), ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "relu2 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    al_id = "flydsl_dory2_adaln_bf16"
    if al_id in entry_ids:
        al_sym = f"loom_aot_{al_id}_{arch}"
        parts.append(f"""
static Status launch_{al_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t D = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || D <= 0) return Status::ok();
    const float eps = static_cast<float>(ctx.attrs ? ctx.attrs->get_f64("eps", 1e-5) : 1e-5);
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {al_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi], M, D, eps, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_adaln failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    rg_id = "flydsl_dory2_res_gate_bf16"
    if rg_id in entry_ids:
        rg_sym = f"loom_aot_{rg_id}_{arch}"
        parts.append(f"""
static Status launch_{rg_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t D = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || D <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {rg_sym}_call(bufs[0], bufs[1], bufs[2], bufs[oi], M, D, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_res_gate failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    mv_id = "flydsl_dory2_mul_vec_bf16"
    if mv_id in entry_ids:
        mv_sym = f"loom_aot_{mv_id}_{arch}"
        parts.append(f"""
static Status launch_{mv_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t D = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || D <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {mv_sym}_call(bufs[0], bufs[1], bufs[oi], M, D, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_mul_vec failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    se_id = "flydsl_dory2_state_exit_bf16"
    if se_id in entry_ids:
        se_sym = f"loom_aot_{se_id}_{arch}"
        parts.append(f"""
static Status launch_{se_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t D = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || D <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {se_sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[oi], M, D, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_state_exit failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    aa_id = "flydsl_dory2_adaln_adapter_bf16"
    if aa_id in entry_ids:
        aa_sym = f"loom_aot_{aa_id}_{arch}"
        parts.append(f"""
static void* g_dory2_aa_scratch = nullptr;
static int32_t g_dory2_aa_ctas = 64;
static void init_flydsl_dory2_adaln_adapter_bundle() {{
    init_{aa_id}();
    int dev = 0;
    if (hipGetDevice(&dev) == hipSuccess) {{
        int cu = 64;
        if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cu > 0) {{
            g_dory2_aa_ctas = (cu < 64) ? cu : 64;
        }}
    }}
    if (!g_dory2_aa_scratch) {{
        if (hipMalloc(&g_dory2_aa_scratch, 768u) == hipSuccess) {{
            (void)hipMemset(g_dory2_aa_scratch, 0, 768u);
        }}
    }}
}}
static void unload_flydsl_dory2_adaln_adapter_bundle() {{
    if (g_dory2_aa_scratch) {{
        (void)hipFree(g_dory2_aa_scratch);
        g_dory2_aa_scratch = nullptr;
    }}
    unload_{aa_id}();
}}
static Status launch_{aa_id}(void* const* bufs, const LaunchContext& ctx) {{
    if (!g_dory2_aa_scratch) {{
        return Status::error(StatusCode::BackendError, "dory2_adaln_adapter scratch not initialized");
    }}
    uint8_t* sc = static_cast<uint8_t*>(g_dory2_aa_scratch);
    const float eps = static_cast<float>(ctx.attrs ? ctx.attrs->get_f64("eps", 1e-5) : 1e-5);
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {aa_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[oi],
        sc, sc + 4, sc + 256, eps, g_dory2_aa_ctas, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dory2_adaln_adapter failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    r2q_id = "flydsl_relu2_rwht_quant_a8_bf16"
    if r2q_id in entry_ids:
        r2q_sym = f"loom_aot_{r2q_id}_{arch}"
        parts.append(f"""
static Status launch_{r2q_id}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t rot_block = ctx.attrs ? static_cast<int32_t>(ctx.attrs->get_i64("rot_block", 0)) : 0;
    const int32_t rot_seed = ctx.attrs ? static_cast<int32_t>(ctx.attrs->get_i64("rot_seed", 1337)) : 1337;
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {r2q_sym}_call(bufs[0], bufs[oi], bufs[oi + 1], M, rot_block, rot_seed, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "relu2_rwht_quant_a8 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    return "".join(parts)


def _emit_dory2_ops_reg(entry_ids: set, arch: str) -> str:
    parts = []
    dec_id = "flydsl_dory2_conv1d_silu_k4_dec_bf16"
    pf_id = "flydsl_dory2_conv1d_silu_k4_pf_bf16"
    cmt_id = "flydsl_dory2_conv1d_k4_commit_bf16"
    conv_entries = []
    if dec_id in entry_ids:
        conv_entries.append((dec_id, 200, False))
    if pf_id in entry_ids and cmt_id in entry_ids:
        conv_entries.append((pf_id, 300, True))
    for kid, prio, is_pf in conv_entries:
        m_cond = "x_d.dims[0] >= 16" if is_pf else "x_d.dims[0] >= 1"
        launch_fn = "launch_flydsl_dory2_conv1d_silu_k4_pf_bundle" if is_pf else f"launch_{kid}"
        init_fn = "init_flydsl_dory2_conv1d_silu_k4_pf_bundle" if is_pf else f"init_{kid}"
        unload_fn = "unload_flydsl_dory2_conv1d_silu_k4_pf_bundle" if is_pf else f"unload_{kid}"
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_conv1d_silu", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{kid}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = {prio};
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x_d = (*q.inputs)[0];
            const TensorDesc& w_d = (*q.inputs)[1];
            const TensorDesc& st_d = (*q.inputs)[2];
            const TensorDesc& p_d = (*q.inputs)[3];
            if (x_d.dtype != DType::BF16 || w_d.dtype != DType::BF16 || st_d.dtype != DType::BF16 ||
                p_d.dtype != DType::INT32 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (x_d.rank != 2 || w_d.rank != 3 || st_d.rank != 2 || p_d.rank != 1) return false;
            if (w_d.dims[1] != 1 || w_d.dims[2] != 4 || st_d.dims[0] != 3) return false;
            return x_d.dims[1] > 0 && {m_cond};
        }};
        ke.launch = {launch_fn};
        ke.init_module = {init_fn};
        ke.unload_module = {unload_fn};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    vkq_dec_id = "flydsl_dory2_conv1d_silu_k4_vkq_dec_bf16"
    vkq_pf_id = "flydsl_dory2_conv1d_silu_k4_vkq_pf_bf16"
    vkq_cmt_id = "flydsl_dory2_conv1d_k4_vkq_commit_bf16"
    vkq_entries = []
    if vkq_dec_id in entry_ids:
        vkq_entries.append((vkq_dec_id, 200, False))
    if vkq_pf_id in entry_ids and vkq_cmt_id in entry_ids:
        vkq_entries.append((vkq_pf_id, 300, True))
    for kid, prio, is_pf in vkq_entries:
        m_cond = "v_d.dims[0] >= 16" if is_pf else "v_d.dims[0] >= 1"
        launch_fn = "launch_flydsl_dory2_conv1d_silu_k4_vkq_pf_bundle" if is_pf else f"launch_{kid}"
        init_fn = "init_flydsl_dory2_conv1d_silu_k4_vkq_pf_bundle" if is_pf else f"init_{kid}"
        unload_fn = "unload_flydsl_dory2_conv1d_silu_k4_vkq_pf_bundle" if is_pf else f"unload_{kid}"
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_conv1d_silu_vkq", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{kid}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = {prio};
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 8 || !q.outputs || q.outputs->size() != 3) return false;
            const TensorDesc& v_d = (*q.inputs)[0];
            const TensorDesc& k_d = (*q.inputs)[1];
            const TensorDesc& q_d = (*q.inputs)[2];
            const TensorDesc& w_d = (*q.inputs)[3];
            const TensorDesc& sv_d = (*q.inputs)[4];
            const TensorDesc& sk_d = (*q.inputs)[5];
            const TensorDesc& sq_d = (*q.inputs)[6];
            const TensorDesc& p_d = (*q.inputs)[7];
            if (v_d.dtype != DType::BF16 || k_d.dtype != DType::BF16 || q_d.dtype != DType::BF16 ||
                w_d.dtype != DType::BF16 || sv_d.dtype != DType::BF16 || sk_d.dtype != DType::BF16 ||
                sq_d.dtype != DType::BF16 || p_d.dtype != DType::INT32) return false;
            if (v_d.rank != 2 || k_d.rank != 2 || q_d.rank != 2 || w_d.rank != 3 ||
                sv_d.rank != 2 || sk_d.rank != 2 || sq_d.rank != 2 || p_d.rank != 1) return false;
            if (w_d.dims[1] != 1 || w_d.dims[2] != 4 || sv_d.dims[0] != 3 || sk_d.dims[0] != 3 || sq_d.dims[0] != 3) return false;
            const int64_t cv = v_d.dims[1], ck = k_d.dims[1], cq = q_d.dims[1];
            return cv > 0 && ck > 0 && cq > 0 && (cv % 8 == 0) && (ck % 8 == 0) && (cq % 8 == 0) && {m_cond};
        }};
        ke.launch = {launch_fn};
        ke.init_module = {init_fn};
        ke.unload_module = {unload_fn};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    vkq_snap_id = "flydsl_dory2_conv1d_silu_k4_vkq_snap_bf16"
    if vkq_snap_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_conv1d_silu_vkq_snap", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{vkq_snap_id}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::INT32, DType::BF16}};
        ke.output_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 9 || !q.outputs || q.outputs->size() != 3) return false;
            const TensorDesc& v_d = (*q.inputs)[0];
            const TensorDesc& k_d = (*q.inputs)[1];
            const TensorDesc& q_d = (*q.inputs)[2];
            const TensorDesc& w_d = (*q.inputs)[3];
            const TensorDesc& sv_d = (*q.inputs)[4];
            const TensorDesc& sk_d = (*q.inputs)[5];
            const TensorDesc& sq_d = (*q.inputs)[6];
            const TensorDesc& p_d = (*q.inputs)[7];
            const TensorDesc& sn_d = (*q.inputs)[8];
            if (v_d.dtype != DType::BF16 || k_d.dtype != DType::BF16 || q_d.dtype != DType::BF16 ||
                w_d.dtype != DType::BF16 || sv_d.dtype != DType::BF16 || sk_d.dtype != DType::BF16 ||
                sq_d.dtype != DType::BF16 || p_d.dtype != DType::INT32 || sn_d.dtype != DType::BF16) return false;
            if (v_d.rank != 2 || k_d.rank != 2 || q_d.rank != 2 || w_d.rank != 3 ||
                sv_d.rank != 2 || sk_d.rank != 2 || sq_d.rank != 2 || p_d.rank != 1 || sn_d.rank != 2) return false;
            const int64_t cv = v_d.dims[1], ck = k_d.dims[1], cq = q_d.dims[1];
            return v_d.dims[0] >= 1 && cv > 0 && ck > 0 && cq > 0 &&
                   (cv % 8 == 0) && (ck % 8 == 0) && (cq % 8 == 0) && sn_d.dims[0] >= 1;
        }};
        ke.launch = launch_{vkq_snap_id};
        ke.init_module = init_{vkq_snap_id};
        ke.unload_module = unload_{vkq_snap_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    gn_id = "flydsl_dory2_gated_rmsnorm_bf16"
    if gn_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_gated_rmsnorm", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{gn_id}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x_d = (*q.inputs)[0];
            if (x_d.dtype != DType::BF16 || (*q.inputs)[1].dtype != DType::BF16 ||
                (*q.inputs)[2].dtype != DType::BF16 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (x_d.rank != 2 || x_d.dims[0] < 1 || x_d.dims[1] <= 0) return false;
            const int64_t G = q.attrs ? q.attrs->get_i64("group_size", 384) : 384;
            return G > 0 && (G % 8) == 0 && (x_d.dims[1] % G) == 0;
        }};
        ke.launch = launch_{gn_id};
        ke.init_module = init_{gn_id};
        ke.unload_module = unload_{gn_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    r2_id = "flydsl_relu2_bf16"
    if r2_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "relu2", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{r2_id}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.input_dtypes = {{DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 1 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x_d = (*q.inputs)[0];
            if (x_d.dtype != DType::BF16 || (*q.outputs)[0].dtype != DType::BF16) return false;
            int64_t n = 1;
            for (int i = 0; i < x_d.rank; ++i) n *= x_d.dims[i];
            return n > 0 && n <= INT32_MAX;
        }};
        ke.launch = launch_{r2_id};
        ke.init_module = init_{r2_id};
        ke.unload_module = unload_{r2_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    al_id = "flydsl_dory2_adaln_bf16"
    if al_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_adaln", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id; ke.op_qualified_name = s->qualified_name(); ke.variant_id = "{al_id}";
        ke.arch = "{arch}"; ke.backend = Backend::FlyDsl; ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true; ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            return x.dtype == DType::BF16 && x.rank == 2 && x.dims[0] >= 1 && x.dims[1] > 0 && (x.dims[1] % 8) == 0;
        }};
        ke.launch = launch_{al_id}; ke.init_module = init_{al_id}; ke.unload_module = unload_{al_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    rg_id = "flydsl_dory2_res_gate_bf16"
    if rg_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_res_gate", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id; ke.op_qualified_name = s->qualified_name(); ke.variant_id = "{rg_id}";
        ke.arch = "{arch}"; ke.backend = Backend::FlyDsl; ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true; ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            return x.dtype == DType::BF16 && x.rank == 2 && x.dims[0] >= 1 && x.dims[1] > 0 && (x.dims[1] % 8) == 0;
        }};
        ke.launch = launch_{rg_id}; ke.init_module = init_{rg_id}; ke.unload_module = unload_{rg_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    mv_id = "flydsl_dory2_mul_vec_bf16"
    if mv_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_mul_vec", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id; ke.op_qualified_name = s->qualified_name(); ke.variant_id = "{mv_id}";
        ke.arch = "{arch}"; ke.backend = Backend::FlyDsl; ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true; ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 2 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            return x.dtype == DType::BF16 && x.rank == 2 && x.dims[0] >= 1 && x.dims[1] > 0 && (x.dims[1] % 8) == 0;
        }};
        ke.launch = launch_{mv_id}; ke.init_module = init_{mv_id}; ke.unload_module = unload_{mv_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    se_id = "flydsl_dory2_state_exit_bf16"
    if se_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_state_exit", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id; ke.op_qualified_name = s->qualified_name(); ke.variant_id = "{se_id}";
        ke.arch = "{arch}"; ke.backend = Backend::FlyDsl; ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true; ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 6 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            return x.dtype == DType::BF16 && x.rank == 2 && x.dims[0] >= 1 && x.dims[1] > 0 && (x.dims[1] % 8) == 0;
        }};
        ke.launch = launch_{se_id}; ke.init_module = init_{se_id}; ke.unload_module = unload_{se_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    aa_id = "flydsl_dory2_adaln_adapter_bf16"
    if aa_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_adaln_adapter", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id; ke.op_qualified_name = s->qualified_name(); ke.variant_id = "{aa_id}";
        ke.arch = "{arch}"; ke.backend = Backend::FlyDsl; ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true; ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 7 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& wd = (*q.inputs)[4];
            const TensorDesc& wu = (*q.inputs)[6];
            return x.dtype == DType::BF16 && x.rank == 2 && x.dims[0] == 1 && x.dims[1] == 3072 &&
                   wd.dtype == DType::BF16 && wd.rank == 2 && wd.dims[0] == 256 && wd.dims[1] == 3072 &&
                   wu.dtype == DType::BF16 && wu.rank == 2 && wu.dims[0] == 3072 && wu.dims[1] == 256;
        }};
        ke.launch = launch_{aa_id};
        ke.init_module = init_flydsl_dory2_adaln_adapter_bundle;
        ke.unload_module = unload_flydsl_dory2_adaln_adapter_bundle;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    r2q_id = "flydsl_relu2_rwht_quant_a8_bf16"
    if r2q_id in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "relu2_rwht_quant_a8", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id; ke.op_qualified_name = s->qualified_name(); ke.variant_id = "{r2q_id}";
        ke.arch = "{arch}"; ke.backend = Backend::FlyDsl; ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true; ke.priority = 200;
        ke.input_dtypes = {{DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 1 || !q.outputs || q.outputs->size() != 2) return false;
            const TensorDesc& x = (*q.inputs)[0];
            return x.dtype == DType::BF16 && x.rank == 2 && x.dims[0] > 0 && x.dims[1] == 12288;
        }};
        ke.launch = launch_{r2q_id}; ke.init_module = init_{r2q_id}; ke.unload_module = unload_{r2q_id};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    return "".join(parts)


def _emit_dory2_gdp_reg(entry_ids: set, arch: str) -> str:
    parts = []
    has_prefill = (
        "flydsl_dory2_gdp_wy_s0_bf16" in entry_ids
        and "flydsl_dory2_gdp_wy_s1_bf16" in entry_ids
        and "flydsl_dory2_gdp_wy_s2_bf16" in entry_ids
    )
    entries = []
    if "flydsl_dory2_gdp_decode_bf16" in entry_ids:
        entries.append(("flydsl_dory2_gdp_decode_bf16", 200, False))
    if has_prefill:
        entries.append(("flydsl_dory2_gdp_prefill_bf16", 300, True))
    for kid, prio, is_prefill in entries:
        m_cond = "q_d.dims[0] >= 2" if is_prefill else "q_d.dims[0] >= 1"
        ws_line = "        ke.workspace_fn = workspace_dory2_gdp_prefill;\n" if is_prefill else ""
        init_fn = "init_flydsl_dory2_gdp_prefill_bundle" if is_prefill else f"init_{kid}"
        unload_fn = "unload_flydsl_dory2_gdp_prefill_bundle" if is_prefill else f"unload_{kid}"
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_gdp", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{kid}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = {prio};
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::FP32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 8 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& q_d = (*q.inputs)[0];
            const TensorDesc& k_d = (*q.inputs)[1];
            const TensorDesc& v_d = (*q.inputs)[2];
            const TensorDesc& st_d = (*q.inputs)[7];
            if (q_d.dtype != DType::BF16 || st_d.dtype != DType::FP32 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (q_d.rank != 3 || k_d.rank != 4 || v_d.rank != 4 || st_d.rank != 3) return false;
            if (q_d.dims[2] != 64 || v_d.dims[3] != 32 || k_d.dims[1] != 3) return false;
            const int64_t kh = q_d.dims[1];
            const int64_t vh = v_d.dims[2];
            if (kh <= 0 || vh <= 0 || (vh % kh) != 0) return false;
            return {m_cond};
        }};
{ws_line}        ke.launch = launch_{kid};
        ke.init_module = {init_fn};
        ke.unload_module = {unload_fn};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    if "flydsl_dory2_gdp_decode_snap_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dory2_gdp_snap", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dory2_gdp_decode_snap_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 200;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::BF16, DType::FP32, DType::FP32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 9 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& q_d = (*q.inputs)[0];
            const TensorDesc& k_d = (*q.inputs)[1];
            const TensorDesc& v_d = (*q.inputs)[2];
            const TensorDesc& st_d = (*q.inputs)[7];
            const TensorDesc& sn_d = (*q.inputs)[8];
            if (q_d.dtype != DType::BF16 || st_d.dtype != DType::FP32 || sn_d.dtype != DType::FP32 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (q_d.rank != 3 || k_d.rank != 4 || v_d.rank != 4 || st_d.rank != 3 || sn_d.rank != 2) return false;
            if (q_d.dims[2] != 64 || v_d.dims[3] != 32 || k_d.dims[1] != 3) return false;
            const int64_t kh = q_d.dims[1], vh = v_d.dims[2];
            return kh > 0 && vh > 0 && (vh % kh) == 0 && q_d.dims[0] >= 1 && sn_d.dims[0] >= 1;
        }};
        ke.launch = launch_flydsl_dory2_gdp_decode_snap_bf16;
        ke.init_module = init_flydsl_dory2_gdp_decode_snap_bf16;
        ke.unload_module = unload_flydsl_dory2_gdp_decode_snap_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    return "".join(parts)



def _emit_lfm3_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    for kid, label in (
        ("flydsl_lfm3_shortconv_bf16", "lfm3_shortconv"),
        ("flydsl_lfm3_shortconv_k3_bf16", "lfm3_shortconv_k3"),
    ):
        if kid not in entry_ids:
            continue
        sym = f"loom_aot_{kid}_{arch}"
        parts.append(f"""
static Status launch_{kid}(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& x = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(x.dims[0]);
    const int32_t C = static_cast<int32_t>(x.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "{label} failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    return "".join(parts)



def _emit_lfm3_reg(entry_ids: set, arch: str) -> str:
    parts = []
    for kid, ksz, srows in (
        ("flydsl_lfm3_shortconv_bf16", 7, 6),
        ("flydsl_lfm3_shortconv_k3_bf16", 3, 2),
    ):
        if kid not in entry_ids:
            continue
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "lfm3_shortconv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "{kid}";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& w = (*q.inputs)[1];
            const TensorDesc& st = (*q.inputs)[2];
            const TensorDesc& pos = (*q.inputs)[3];
            if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || st.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (x.rank != 2 || w.rank != 3 || st.rank != 2 || pos.rank != 1 || pos.dtype != DType::INT32) return false;
            return x.dims[0] == pos.dims[0] && x.dims[1] > 0 && st.dims[0] == {srows} && st.dims[1] == x.dims[1] && w.dims[0] == x.dims[1] && w.dims[2] == {ksz};
        }};
        ke.launch = launch_{kid};
        ke.init_module = init_{kid};
        ke.unload_module = unload_{kid};
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    return "".join(parts)



def _emit_sdpa_d64_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    if "flydsl_sdpa_kv_d64_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_sdpa_kv_d64_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_d64_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sdpa_kv_d64 failed");
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_wmma_d64_splitk_bf16" in entry_ids and "flydsl_loom_decode_d64_combine_bf16" in entry_ids:
        sk_sym = f"loom_aot_flydsl_sdpa_kv_wmma_d64_splitk_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_d64_combine_bf16_{arch}"
        parts.append(f"""
static int32_t loom_sdpa_d64_m_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 256) return 1;
    if (kv_cap <= 4096) return 16;
    return 32;
}}
static void init_sdpa_kv_wmma_d64_splitk_pair_bf16() {{
    init_flydsl_sdpa_kv_wmma_d64_splitk_bf16();
    init_flydsl_loom_decode_d64_combine_bf16();
}}
static void unload_sdpa_kv_wmma_d64_splitk_pair_bf16() {{
    unload_flydsl_loom_decode_d64_combine_bf16();
    unload_flydsl_sdpa_kv_wmma_d64_splitk_bf16();
}}
static Status launch_sdpa_kv_wmma_d64_splitk_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t splits = loom_sdpa_d64_m_pick_splits(KV_CAP);
    const int32_t total_r = M * HQ;
    void* out_ptr = bufs[ctx.num_inputs];
    float* p_acc = nullptr;
    float* p_m = nullptr;
    float* p_l = nullptr;
    if (splits > 1) {{
        const size_t acc_b = static_cast<size_t>(splits) * static_cast<size_t>(total_r) * 64u * sizeof(float);
        const size_t ml_b = (static_cast<size_t>(splits) * static_cast<size_t>(total_r) * sizeof(float) + 255u) & ~size_t{{255u}};
        if (!ctx.workspace || ctx.workspace_bytes < acc_b + 2u * ml_b) {{
            return Status::error(StatusCode::OutOfMemory, "sdpa_kv_wmma_d64_splitk workspace too small");
        }}
        uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
        p_acc = reinterpret_cast<float*>(ws);
        p_m = reinterpret_cast<float*>(ws + acc_b);
        p_l = reinterpret_cast<float*>(ws + acc_b + ml_b);
    }}
    void* pa_arg = splits > 1 ? static_cast<void*>(p_acc) : out_ptr;
    void* pm_arg = splits > 1 ? static_cast<void*>(p_m) : out_ptr;
    void* pl_arg = splits > 1 ? static_cast<void*>(p_l) : out_ptr;
    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], out_ptr, pa_arg, pm_arg, pl_arg,
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_wmma_d64_splitk failed (rc=" + std::to_string(rc) + ")");
    }}
    if (splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, total_r, splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "sdpa_kv_wmma_d64_splitk combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_wmma_d64_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_sdpa_kv_wmma_d64_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_wmma_d64_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t causal = ctx.attrs->get_bool("causal", true) ? 1 : 0;
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    const int32_t oi = static_cast<int32_t>(ctx.num_inputs);
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[oi],
        M, KV_CAP, HQ, HKV, scale, causal, sliding_window, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) return Status::error(StatusCode::BackendError, "sdpa_kv_wmma_d64 failed");
    return Status::ok();
}}
""")
    if "flydsl_loom_decode_d64_splitk_bf16" in entry_ids and "flydsl_loom_decode_d64_combine_bf16" in entry_ids:
        sk_sym = f"loom_aot_flydsl_loom_decode_d64_splitk_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_d64_combine_bf16_{arch}"
        parts.append(f"""
static int32_t loom_decode_d64_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 256) return 1;
    if (kv_cap <= 4096) return 16;
    if (kv_cap <= 16384) return 32;
    return 64;
}}
static void init_loom_decode_d64_pair_bf16() {{
    init_flydsl_loom_decode_d64_splitk_bf16();
    init_flydsl_loom_decode_d64_combine_bf16();
}}
static void unload_loom_decode_d64_pair_bf16() {{
    unload_flydsl_loom_decode_d64_combine_bf16();
    unload_flydsl_loom_decode_d64_splitk_bf16();
}}
static Status launch_loom_decode_d64_pair_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs->get_f64("scale", 0.0);
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t splits = loom_decode_d64_pick_splits(KV_CAP);
    void* out_ptr = bufs[ctx.num_inputs];
    float* p_acc = nullptr;
    float* p_m = nullptr;
    float* p_l = nullptr;
    if (splits > 1) {{
        const size_t acc_b = static_cast<size_t>(splits) * static_cast<size_t>(HQ) * 64u * sizeof(float);
        const size_t ml_b = static_cast<size_t>(splits) * static_cast<size_t>(HQ) * sizeof(float);
        if (!ctx.workspace || ctx.workspace_bytes < acc_b + 2u * ml_b) {{
            return Status::error(StatusCode::OutOfMemory, "loom_decode_d64 workspace too small");
        }}
        uint8_t* ws = static_cast<uint8_t*>(ctx.workspace);
        p_acc = reinterpret_cast<float*>(ws);
        p_m = reinterpret_cast<float*>(ws + acc_b);
        p_l = reinterpret_cast<float*>(ws + acc_b + ml_b);
    }}
    void* pa_arg = splits > 1 ? static_cast<void*>(p_acc) : out_ptr;
    void* pm_arg = splits > 1 ? static_cast<void*>(p_m) : out_ptr;
    void* pl_arg = splits > 1 ? static_cast<void*>(p_l) : out_ptr;
    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], out_ptr, pa_arg, pm_arg, pl_arg, bufs[3],
        KV_CAP, HQ, HKV, scale, splits, 1, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "loom_decode_d64 splitk failed (rc=" + std::to_string(rc) + ")");
    }}
    if (splits > 1) {{
        rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, HQ, splits, ctx.stream);
        if (rc != FLYDSL_AOT_SUCCESS) {{
            return Status::error(StatusCode::BackendError, "loom_decode_d64 combine failed (rc=" + std::to_string(rc) + ")");
        }}
    }}
    return Status::ok();
}}
""")
    return "".join(parts)



def _emit_sdpa_d64_reg(entry_ids: set, arch: str) -> str:
    parts = []
    if "flydsl_sdpa_kv_d64_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_d64_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 150;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            return qd.dims[2] == 64 && kd.same_shape(vd) && kd.dims[2] == 64 && kd.dims[1] > 0 && (qd.dims[1] % kd.dims[1]) == 0;
        }};
        ke.launch = launch_flydsl_sdpa_kv_d64_bf16;
        ke.init_module = init_flydsl_sdpa_kv_d64_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_d64_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    if "flydsl_loom_decode_d64_splitk_bf16" in entry_ids and "flydsl_loom_decode_d64_combine_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_loom_decode_d64_kv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 300;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            if (!q.attrs || !q.attrs->get_bool("causal", false)) return false;
            if (!q.attrs->get_bool("tiled", true)) return false;
            if (q.attrs->get_i64("sliding_window", 0) != 0) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] != 1 || qd.dims[2] != 64 || !kd.same_shape(vd) || kd.dims[2] != 64) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = loom_decode_d64_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(hq) * (64u + 2u) * sizeof(float);
        }};
        ke.launch = launch_loom_decode_d64_pair_bf16;
        ke.init_module = init_loom_decode_d64_pair_bf16;
        ke.unload_module = unload_loom_decode_d64_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    if "flydsl_sdpa_kv_wmma_d64_splitk_bf16" in entry_ids and "flydsl_loom_decode_d64_combine_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_wmma_d64_splitk_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 350;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] < 2 || qd.dims[0] > 15 || qd.dims[2] != 64 || !kd.same_shape(vd) || kd.dims[2] != 64) return false;
            if (q.attrs && !q.attrs->get_bool("tiled", true)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t total_r = (*q.inputs)[0].dims[0] * (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = loom_sdpa_d64_m_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            const size_t acc_b = static_cast<size_t>(splits) * static_cast<size_t>(total_r) * 64u * sizeof(float);
            const size_t ml_b = (static_cast<size_t>(splits) * static_cast<size_t>(total_r) * sizeof(float) + 255u) & ~size_t{{255u}};
            return acc_b + 2u * ml_b;
        }};
        ke.launch = launch_sdpa_kv_wmma_d64_splitk_pair_bf16;
        ke.init_module = init_sdpa_kv_wmma_d64_splitk_pair_bf16;
        ke.unload_module = unload_sdpa_kv_wmma_d64_splitk_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    if "flydsl_sdpa_kv_wmma_d64_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_wmma_d64_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.hip_graph_safe = true;
        ke.priority = 400;
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] < 16 || qd.dims[2] != 64 || !kd.same_shape(vd) || kd.dims[2] != 64) return false;
            if (q.attrs && !q.attrs->get_bool("tiled", true)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0;
        }};
        ke.launch = launch_flydsl_sdpa_kv_wmma_d64_bf16;
        ke.init_module = init_flydsl_sdpa_kv_wmma_d64_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_wmma_d64_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}
""")
    return "".join(parts)



def _emit_dflash2_cpp(entry_ids: set, arch: str) -> str:
    parts = []
    if "flydsl_dflash2_dconv_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflash2_dconv_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflash2_dconv_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    if (xd.rank != 2) return Status::error(StatusCode::InvalidArg, "dflash2_dconv: x must be rank 2");
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t H = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || H <= 0) return Status::ok();
    const int32_t gs = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("group_size", 16) : 16);
    const int32_t side = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("side", 0) : 0);
    if (gs <= 0 || (H % gs) != 0) return Status::error(StatusCode::InvalidArg, "dflash2_dconv: H must be a multiple of group_size");
    if (side != 0 && side != 1) return Status::error(StatusCode::InvalidArg, "dflash2_dconv: side must be 0 or 1");
    const int32_t ng = H / gs;
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], M, H, ng, gs, side, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dflash2_dconv failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_dflash2_topk_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflash2_topk_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflash2_topk_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& lg = ctx.inputs[0];
    const int32_t sr = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("start_row", 1) : 1);
    const int32_t M = static_cast<int32_t>(lg.dims[0]);
    const int32_t V = static_cast<int32_t>(lg.dims[1]);
    const int32_t rows = M - sr;
    if (rows <= 0 || V <= 0) return Status::ok();
    if (!ctx.workspace || ctx.workspace_bytes < static_cast<size_t>(rows) * static_cast<size_t>(V) * sizeof(uint16_t)) {{
        return Status::error(StatusCode::OutOfMemory, "dflash2_topk workspace too small");
    }}
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], ctx.workspace, rows, V, sr, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dflash2_topk failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_dflash2_top2_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflash2_top2_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflash2_top2_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& lg = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(lg.dims[0]);
    const int32_t N = static_cast<int32_t>(lg.dims[1]);
    if (M <= 0 || N <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], M, N, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dflash2_top2 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_dflash2_lattice_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflash2_lattice_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflash2_lattice_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& pd = ctx.inputs[0];
    const TensorDesc& cand = ctx.inputs[3];
    const int32_t sr = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("start_row", 1) : 1);
    const int32_t rows = static_cast<int32_t>(cand.dims[0]);
    const int32_t R = static_cast<int32_t>(pd.dims[1]);
    if (rows <= 0 || R != 256) return Status::error(StatusCode::InvalidArg, "dflash2_lattice: rank must be 256");
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[ctx.num_inputs], rows, R, sr, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dflash2_lattice failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_dflash2_tree_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflash2_tree_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflash2_tree_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& cand = ctx.inputs[1];
    const int32_t rows = static_cast<int32_t>(cand.dims[0]);
    const int32_t nodes = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("nodes", 15) : 15);
    const int32_t max_depth = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("max_depth", 15) : 15);
    if (rows <= 0) return Status::ok();
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
        rows, nodes, max_depth, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dflash2_tree failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_dflash2_gather_rows_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_dflash2_gather_rows_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_dflash2_gather_rows_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& src = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(src.dims[0]);
    const int32_t H = static_cast<int32_t>(src.dims[1]);
    if (M <= 0 || H <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], M, H, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "dflash2_gather_rows failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_kv_tree_compact_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_kv_tree_compact_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_kv_tree_compact_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& kd = ctx.inputs[0];
    const int32_t kv_cap = static_cast<int32_t>(kd.dims[0]);
    const int32_t row_elems = static_cast<int32_t>(kd.dims[1] * kd.dims[2]);
    if (kv_cap <= 0 || row_elems <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[ctx.num_inputs],
                                  row_elems, kv_cap, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "kv_tree_compact failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_lfm3_shortconv_tree_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_lfm3_shortconv_tree_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_lfm3_shortconv_tree_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& xd = ctx.inputs[0];
    const int32_t M = static_cast<int32_t>(xd.dims[0]);
    const int32_t C = static_cast<int32_t>(xd.dims[1]);
    if (M <= 0 || C <= 0) return Status::ok();
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], M, C, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "lfm3_shortconv_tree failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_tree_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_sdpa_kv_tree_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_tree_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs ? ctx.attrs->get_f64("scale", 0.0) : 0.0;
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("sliding_window", 0) : 0);
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[ctx.num_inputs],
        M, KV_CAP, HQ, HKV, scale, sliding_window, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_tree failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_tree_g4_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_sdpa_kv_tree_g4_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_sdpa_kv_tree_g4_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs ? ctx.attrs->get_f64("scale", 0.0) : 0.0;
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("sliding_window", 0) : 0);
    const int32_t rc = {sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[ctx.num_inputs],
        M, KV_CAP, HQ, HKV, scale, sliding_window, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_tree_g4 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_sdpa_kv_tree_splitk_g4_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        sk_sym = f"loom_aot_flydsl_sdpa_kv_tree_splitk_g4_bf16_{arch}"
        cb_sym = f"loom_aot_flydsl_loom_decode_combine_bf16_{arch}"
        parts.append(f"""
static int32_t sdpa_kv_tree_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 4096) return 1;
    if (kv_cap <= 16384) return 16;
    if (kv_cap <= 65536) return 32;
    return 64;
}}

static void init_sdpa_kv_tree_splitk_g4_pair_bf16() {{
    init_flydsl_sdpa_kv_tree_splitk_g4_bf16();
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_sdpa_kv_tree_splitk_g4_pair_bf16() {{
    unload_flydsl_loom_decode_combine_bf16();
    unload_flydsl_sdpa_kv_tree_splitk_g4_bf16();
}}

static Status launch_flydsl_sdpa_kv_tree_splitk_g4_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const TensorDesc& qd = ctx.inputs[0];
    const TensorDesc& kd = ctx.inputs[1];
    const int32_t M = static_cast<int32_t>(qd.dims[0]);
    const int32_t HQ = static_cast<int32_t>(qd.dims[1]);
    const int32_t KV_CAP = static_cast<int32_t>(kd.dims[0]);
    const int32_t HKV = static_cast<int32_t>(kd.dims[1]);
    if (M == 0 || KV_CAP == 0) return Status::ok();
    const double attr_scale = ctx.attrs ? ctx.attrs->get_f64("scale", 0.0) : 0.0;
    const float scale = attr_scale > 0.0 ? static_cast<float>(attr_scale)
                                         : (1.0f / std::sqrt(static_cast<float>(qd.dims[2])));
    const int32_t sliding_window = static_cast<int32_t>(ctx.attrs ? ctx.attrs->get_i64("sliding_window", 0) : 0);
    const int32_t num_splits = sdpa_kv_tree_pick_splits(KV_CAP);
    const int32_t num_rows = M * HQ;
    const size_t acc_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(num_rows) * 128u;
    const size_t ml_elems = static_cast<size_t>(num_splits) * static_cast<size_t>(num_rows);
    const size_t need_bytes = (acc_elems + 2u * ml_elems) * sizeof(float);
    float* ws = static_cast<float*>(ctx.workspace);
    if (!ws || ctx.workspace_bytes < need_bytes) {{
        return Status::error(StatusCode::OutOfMemory, "sdpa_kv_tree_splitk_g4 workspace too small");
    }}
    void* p_acc = static_cast<void*>(ws);
    void* p_m = static_cast<void*>(ws + acc_elems);
    void* p_l = static_cast<void*>(ws + acc_elems + ml_elems);
    void* out_ptr = bufs[ctx.num_inputs];
    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
        p_acc, p_m, p_l,
        M, KV_CAP, HQ, HKV, scale, sliding_window, num_splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_tree_splitk_g4 failed (rc=" + std::to_string(rc) + ")");
    }}
    rc = {cb_sym}_call(p_acc, p_m, p_l, out_ptr, num_rows, num_splits, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "sdpa_kv_tree_splitk_g4 combine failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_lfm3_shortconv_commit_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_lfm3_shortconv_commit_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_lfm3_shortconv_commit_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t H = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    if (H <= 0) return Status::ok();
    const int32_t has_path = (ctx.num_inputs >= 4) ? 1 : 0;
    void* path_ptr = has_path ? bufs[3] : bufs[0];
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], path_ptr, bufs[ctx.num_inputs], H, has_path, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "lfm3_shortconv_commit failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    if "flydsl_lfm3_shortconv_commit_k3_bf16" in entry_ids:
        sym = f"loom_aot_flydsl_lfm3_shortconv_commit_k3_bf16_{arch}"
        parts.append(f"""
static Status launch_flydsl_lfm3_shortconv_commit_k3_bf16(void* const* bufs, const LaunchContext& ctx) {{
    const int32_t H = static_cast<int32_t>(ctx.inputs[0].dims[1]);
    if (H <= 0) return Status::ok();
    const int32_t has_path = (ctx.num_inputs >= 4) ? 1 : 0;
    void* path_ptr = has_path ? bufs[3] : bufs[0];
    const int32_t rc = {sym}_call(bufs[0], bufs[1], bufs[2], path_ptr, bufs[ctx.num_inputs], H, has_path, ctx.stream);
    if (rc != FLYDSL_AOT_SUCCESS) {{
        return Status::error(StatusCode::BackendError, "lfm3_shortconv_commit_k3 failed (rc=" + std::to_string(rc) + ")");
    }}
    return Status::ok();
}}
""")
    return "\n".join(parts)


def _emit_dflash2_reg(entry_ids: set, arch: str) -> str:
    parts = []
    if "flydsl_dflash2_dconv_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dflash2_dconv", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dflash2_dconv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& d = (*q.inputs)[1];
            const TensorDesc& b = (*q.inputs)[2];
            if (x.dtype != DType::BF16 || d.dtype != DType::BF16 || b.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (x.rank != 2 || d.rank != 2 || b.rank != 3) return false;
            return x.dims[0] > 0 && x.dims[1] > 0 && b.dims[0] == 2 && b.dims[1] == 2 && b.dims[2] == x.dims[1];
        }};
        ke.launch = launch_flydsl_dflash2_dconv_bf16;
        ke.init_module = init_flydsl_dflash2_dconv_bf16;
        ke.unload_module = unload_flydsl_dflash2_dconv_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_dflash2_topk_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dflash2_topk", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dflash2_topk_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32, DType::FP32}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 1 || !q.outputs || q.outputs->size() != 3) return false;
            const TensorDesc& lg = (*q.inputs)[0];
            if (lg.dtype != DType::BF16 || lg.rank != 2) return false;
            return (*q.outputs)[0].dtype == DType::INT32 && (*q.outputs)[1].dtype == DType::FP32 &&
                   (*q.outputs)[2].dtype == DType::FP32;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() != 1 || !q.outputs || q.outputs->empty()) return 0;
            const int64_t rows = (*q.outputs)[0].dims[0];
            const int64_t V = (*q.inputs)[0].dims[1];
            const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(V) * sizeof(uint16_t);
            return (need + 255u) & ~size_t{{255u}};
        }};
        ke.launch = launch_flydsl_dflash2_topk_bf16;
        ke.init_module = init_flydsl_dflash2_topk_bf16;
        ke.unload_module = unload_flydsl_dflash2_topk_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_dflash2_top2_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dflash2_top2", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dflash2_top2_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16}};
        ke.output_dtypes = {{DType::INT32, DType::FP32}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 1 || !q.outputs || q.outputs->size() != 2) return false;
            const TensorDesc& lg = (*q.inputs)[0];
            if (lg.dtype != DType::BF16 || lg.rank != 2) return false;
            return (*q.outputs)[0].dtype == DType::INT32 && (*q.outputs)[1].dtype == DType::FP32;
        }};
        ke.launch = launch_flydsl_dflash2_top2_bf16;
        ke.init_module = init_flydsl_dflash2_top2_bf16;
        ke.unload_module = unload_flydsl_dflash2_top2_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_dflash2_lattice_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dflash2_lattice", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dflash2_lattice_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32, DType::FP32, DType::FP32, DType::INT32}};
        ke.output_dtypes = {{DType::FP32}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 7 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& p = (*q.inputs)[0];
            const TensorDesc& hp = (*q.inputs)[2];
            const TensorDesc& cand = (*q.inputs)[3];
            if (p.dtype != DType::BF16 || hp.dtype != DType::BF16 || p.rank != 2 || p.dims[1] != 256) return false;
            if (cand.dtype != DType::INT32 || cand.rank != 2 || cand.dims[1] != 16) return false;
            return (*q.outputs)[0].dtype == DType::FP32 && (*q.outputs)[0].rank == 3;
        }};
        ke.launch = launch_flydsl_dflash2_lattice_bf16;
        ke.init_module = init_flydsl_dflash2_lattice_bf16;
        ke.unload_module = unload_flydsl_dflash2_lattice_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_dflash2_tree_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dflash2_tree", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dflash2_tree_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::FP32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::INT32, DType::INT32, DType::INT32, DType::INT32}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 3 || !q.outputs || q.outputs->size() != 4) return false;
            const TensorDesc& lpo = (*q.inputs)[0];
            const TensorDesc& cand = (*q.inputs)[1];
            if (lpo.dtype != DType::FP32 || lpo.rank != 3 || lpo.dims[2] != 16) return false;
            if (cand.dtype != DType::INT32 || cand.rank != 2 || cand.dims[1] != 16) return false;
            return (*q.outputs)[0].dtype == DType::INT32 && (*q.outputs)[1].dtype == DType::INT32 &&
                   (*q.outputs)[2].dtype == DType::INT32 && (*q.outputs)[3].dtype == DType::INT32;
        }};
        ke.launch = launch_flydsl_dflash2_tree_bf16;
        ke.init_module = init_flydsl_dflash2_tree_bf16;
        ke.unload_module = unload_flydsl_dflash2_tree_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_dflash2_gather_rows_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "dflash2_gather_rows", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_dflash2_gather_rows_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 2 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& src = (*q.inputs)[0];
            const TensorDesc& rows = (*q.inputs)[1];
            return src.dtype == DType::BF16 && src.rank == 2 && rows.dtype == DType::INT32 &&
                   rows.rank == 1 && (*q.outputs)[0].dtype == DType::BF16;
        }};
        ke.launch = launch_flydsl_dflash2_gather_rows_bf16;
        ke.init_module = init_flydsl_dflash2_gather_rows_bf16;
        ke.unload_module = unload_flydsl_dflash2_gather_rows_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_kv_tree_compact_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "kv_tree_compact", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_kv_tree_compact_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::INT32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::INT32}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 5 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& k = (*q.inputs)[0];
            const TensorDesc& v = (*q.inputs)[1];
            return k.dtype == DType::BF16 && v.dtype == DType::BF16 && k.rank == 3 && v.same_shape(k) &&
                   (*q.inputs)[4].dtype == DType::INT32 && (*q.outputs)[0].dtype == DType::INT32;
        }};
        ke.launch = launch_flydsl_kv_tree_compact_bf16;
        ke.init_module = init_flydsl_kv_tree_compact_bf16;
        ke.unload_module = unload_flydsl_kv_tree_compact_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_lfm3_shortconv_tree_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "lfm3_shortconv_tree", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_lfm3_shortconv_tree_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 5 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& w = (*q.inputs)[1];
            const TensorDesc& st = (*q.inputs)[2];
            return x.dtype == DType::BF16 && w.dtype == DType::BF16 && st.dtype == DType::BF16 &&
                   x.rank == 2 && w.rank == 3 && st.rank == 2 && st.dims[0] == 6 &&
                   w.dims[0] == x.dims[1] && w.dims[1] == 1 && w.dims[2] == 7 &&
                   (*q.outputs)[0].dtype == DType::BF16;
        }};
        ke.launch = launch_flydsl_lfm3_shortconv_tree_bf16;
        ke.init_module = init_flydsl_lfm3_shortconv_tree_bf16;
        ke.unload_module = unload_flydsl_lfm3_shortconv_tree_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_tree_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_tree", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_tree_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 6 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128) return false;
            const int64_t hq = qd.dims[1], hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && (*q.outputs)[0].dtype == DType::BF16;
        }};
        ke.launch = launch_flydsl_sdpa_kv_tree_bf16;
        ke.init_module = init_flydsl_sdpa_kv_tree_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_tree_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_tree_g4_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_tree", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_tree_g4_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 150;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 6 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128) return false;
            const int64_t hq = qd.dims[1], hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0 && (*q.outputs)[0].dtype == DType::BF16;
        }};
        ke.launch = launch_flydsl_sdpa_kv_tree_g4_bf16;
        ke.init_module = init_flydsl_sdpa_kv_tree_g4_bf16;
        ke.unload_module = unload_flydsl_sdpa_kv_tree_g4_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_sdpa_kv_tree_splitk_g4_bf16" in entry_ids and "flydsl_loom_decode_combine_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "sdpa_kv_tree", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_sdpa_kv_tree_splitk_g4_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 250;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 6 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || qd.rank != 3 || kd.rank != 3 || qd.dims[2] != 128) return false;
            if (kd.dims[0] <= 4096) return false;
            const int64_t hq = qd.dims[1], hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0 && ((hq / hkv) % 4) == 0 && (*q.outputs)[0].dtype == DType::BF16;
        }};
        ke.workspace_fn = [](const KernelMatchQuery& q) -> size_t {{
            if (!q.inputs || q.inputs->size() < 2) return 0;
            const int64_t m = (*q.inputs)[0].dims[0];
            const int64_t hq = (*q.inputs)[0].dims[1];
            const int32_t kv_cap = static_cast<int32_t>((*q.inputs)[1].dims[0]);
            const int32_t splits = sdpa_kv_tree_pick_splits(kv_cap);
            if (splits <= 1) return 0;
            return static_cast<size_t>(splits) * static_cast<size_t>(m * hq) * (128u + 2u) * sizeof(float);
        }};
        ke.launch = launch_flydsl_sdpa_kv_tree_splitk_g4_bf16;
        ke.init_module = init_sdpa_kv_tree_splitk_g4_pair_bf16;
        ke.unload_module = unload_sdpa_kv_tree_splitk_g4_pair_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_lfm3_shortconv_commit_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "lfm3_shortconv_commit", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_lfm3_shortconv_commit_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& b = (*q.inputs)[0];
            const TensorDesc& g = (*q.inputs)[1];
            return b.dtype == DType::BF16 && g.dtype == DType::BF16 && b.rank == 2 && b.dims[0] == 6;
        }};
        ke.launch = launch_flydsl_lfm3_shortconv_commit_bf16;
        ke.init_module = init_flydsl_lfm3_shortconv_commit_bf16;
        ke.unload_module = unload_flydsl_lfm3_shortconv_commit_bf16;
        if (Status st = kernels.register_kernel(std::move(ke)); !st) return st;
    }}""")
    if "flydsl_lfm3_shortconv_commit_k3_bf16" in entry_ids:
        parts.append(f"""    if (const OpSchema* s = opset.resolve("core", "lfm3_shortconv_commit", 2)) {{
        KernelEntry ke;
        ke.op_id = s->id;
        ke.op_qualified_name = s->qualified_name();
        ke.variant_id = "flydsl_lfm3_shortconv_commit_k3_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 100;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::INT32, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            const TensorDesc& b = (*q.inputs)[0];
            const TensorDesc& g = (*q.inputs)[1];
            return b.dtype == DType::BF16 && g.dtype == DType::BF16 && b.rank == 2 && b.dims[0] == 2;
        }};
        ke.launch = launch_flydsl_lfm3_shortconv_commit_k3_bf16;
        ke.init_module = init_flydsl_lfm3_shortconv_commit_k3_bf16;
        ke.unload_module = unload_flydsl_lfm3_shortconv_commit_k3_bf16;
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
        if str(e.get("factory", "")).startswith("moe_lin_"):
            # Optional trailing (sorted_tok_slot, expert_offsets) INT32 group inputs.
            factory = str(e.get("factory", ""))
            base_n = len(e["in_dtypes"])
            checks = " && ".join(
                f"in[{i}].dtype == {_DTYPE_CPP[d]}" for i, d in enumerate(e["in_dtypes"])
            )
            out0 = _DTYPE_CPP[e["out_dtypes"][0]]
            in_dts = ""
            if factory.endswith("_wmma"):
                shape = {
                    "moe_lin_bf16_wmma": "in[1].rank == 3 && (in[1].dims[2] % 64) == 0 && (in[1].dims[1] % 64) == 0",
                    "moe_lin_i8_wmma": "in[2].rank == 3 && (in[2].dims[2] % 128) == 0 && (in[2].dims[1] % 64) == 0",
                    "moe_lin_i4_wmma": "in[3].rank == 3 && (in[3].dims[2] % 128) == 0 && (in[3].dims[1] % 128) == 0",
                }.get(factory, "true")
                extra = ""
                if factory == "moe_lin_i4_wmma":
                    mode = str(e.get("_active_params", e.get("params", {})).get("mode", "g32_a128"))
                    mode_cond = {
                        "pc_pt": "(wg == K && ag == K)",
                        "pc_a128": "(wg == K && ag == 128)",
                        "g32_a128": "(wg == 32 && ag == 128)",
                        "g32_a32": "(wg == 32 && ag == 32)",
                    }.get(mode, "true")
                    extra = (
                        "            const int64_t K = in[3].dims[2];\n"
                        "            const int64_t wg = q.attrs ? q.attrs->get_i64(\"group_size\", 32) : 32;\n"
                        "            const int64_t raw_ag = q.attrs ? q.attrs->get_i64(\"act_group_size\", 32) : 32;\n"
                        "            const int64_t ag = (raw_ag <= 0) ? K : raw_ag;\n"
                        f"            if (!{mode_cond}) return false;\n"
                    )
                pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in.size() != {base_n}) return false;
            if (!({checks})) return false;
            if (!({shape})) return false;
{extra}            return (*q.outputs)[0].dtype == {out0};
        }};
"""
            else:
                pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in.size() != {base_n} && in.size() != {base_n + 2}) return false;
            if (!({checks})) return false;
            if (in.size() == {base_n + 2} &&
                (in[{base_n}].dtype != DType::INT32 || in[{base_n + 1}].dtype != DType::INT32)) return false;
            return (*q.outputs)[0].dtype == {out0};
        }};
"""
        if e.get("factory") == "lloyd3nz_act_prep":
            rb_val = int(e.get("_active_params", e.get("params", {})).get("rot_block", 128))
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 1 && q.inputs->size() != 2) || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (in.size() == 2 && in[1].dtype != DType::FP16) return false;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 128) : 128;
            return rb == {rb_val};
        }};
"""
        if e.get("factory") == "lloyd3nz_act_quant":
            act_p = e.get("_active_params", e.get("params", {}))
            rb_val = int(act_p.get("rot_block", 128))
            g_val = int(act_p.get("group_size", 32))
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 1 && q.inputs->size() != 2) || !q.outputs || q.outputs->size() != 2) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || (*q.outputs)[0].dtype != DType::INT8 || (*q.outputs)[1].dtype != DType::FP32) return false;
            if (in.size() == 2 && in[1].dtype != DType::FP16) return false;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 128) : 128;
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            return rb == {rb_val} && g == {g_val};
        }};
"""
        if e.get("factory") == "lloyd3nz_linear_wmma_i8":
            act_p = e.get("_active_params", e.get("params", {}))
            g_val = int(act_p.get("group_size", 32))
            bm_v = int(act_p.get("bm", 128))
            bn_v = int(act_p.get("bn", 64))
            bn_cond = " && in[2].dims[0] >= 512" if bn_v >= 128 else ""
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 5 || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::INT8 || in[1].dtype != DType::FP32 ||
                in[2].dtype != DType::LLOYD3NZ || in[3].dtype != DType::FP8_E4M3 ||
                in[4].dtype != DType::FP32 || (*q.outputs)[0].dtype != DType::BF16) return false;
            const TensorDesc& xq = in[0];
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            return g == {g_val} && xq.rank == 2 && xq.dims[0] >= {bm_v} && (xq.dims[1] % 64) == 0{bn_cond};
        }};
"""
        if e.get("factory") in ("lloyd3nz_linear_gemv", "lloyd3nz_linear_wmma", "lloyd3nz_linear_wmma_db"):
            act_p = e.get("_active_params", e.get("params", {}))
            g_val = int(act_p.get("group_size", 32))
            if e.get("factory") in ("lloyd3nz_linear_wmma", "lloyd3nz_linear_wmma_db"):
                bm_v = int(act_p.get("bm", 64))
                bn_v = int(act_p.get("bn", 64))
                if bm_v == 16:
                    m_cond = "x.dims[0] == 16"
                    if int(act_p.get("bk", 32)) > 32:
                        m_cond += f" && (x.dims[1] % {int(act_p.get('bk', 32))}) == 0"
                elif bm_v == 32:
                    m_cond = "x.dims[0] > 16 && x.dims[0] <= 32"
                else:
                    m_cond = f"x.dims[0] >= {16 if bm_v <= 64 else bm_v}"
                if bn_v >= 128:
                    if e.get("factory") == "lloyd3nz_linear_wmma_db":
                        m_cond += " && w.dims[0] >= 512"
                    else:
                        m_cond += f" && x.dims.size() >= 2 && x.dims[1] >= {int(act_p.get('bn128_min_k', 8192))}"
            else:
                m_cond = "x.dims[0] >= 1"
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->size() != 1) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& w = (*q.inputs)[1];
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            return g == {g_val} && x.rank == 2 && {m_cond};
        }};
"""
        if e.get("factory") == "lloyd3nz_rmsnorm_act_prep":
            rb_val = int(e.get("_active_params", e.get("params", {})).get("rot_block", 128))
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 2 && q.inputs->size() != 3) || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || in[1].dtype != DType::BF16 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (in.size() == 3 && in[2].dtype != DType::FP16) return false;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 128) : 128;
            return rb == {rb_val};
        }};
"""
        if e.get("factory") == "lloyd3nz_moe_act_prep":
            rb_val = int(e.get("_active_params", e.get("params", {})).get("rot_block", 128))
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() < 1 || q.inputs->size() > 3 || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || (*q.outputs)[0].dtype != DType::BF16) return false;
            if (in.size() >= 2 && in[1].dtype != DType::FP16) return false;
            if (in.size() == 3 && in[2].dtype != DType::INT32) return false;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 128) : 128;
            return rb == {rb_val};
        }};
"""
        if e.get("factory") in ("lloyd3nz_qkv", "lloyd3nz_qkv_wmma"):
            g_val = int(e.get("_active_params", e.get("params", {})).get("group_size", 32))
            m_cond = "M >= 16" if e.get("factory") == "lloyd3nz_qkv_wmma" else "true"
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 10 && q.inputs->size() != 12) ||
                !q.outputs || q.outputs->size() != 3) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || in[0].rank != 2) return false;
            if (in.size() == 12 && (in[10].dtype != DType::BF16 || in[10].rank != 2 ||
                                    in[11].dtype != DType::BF16 || in[11].rank != 2)) return false;
            if (in[1].dtype != DType::LLOYD3NZ || in[2].dtype != DType::FP8_E4M3 || in[3].dtype != DType::FP32 ||
                in[4].dtype != DType::LLOYD3NZ || in[5].dtype != DType::FP8_E4M3 || in[6].dtype != DType::FP32 ||
                in[7].dtype != DType::LLOYD3NZ || in[8].dtype != DType::FP8_E4M3 || in[9].dtype != DType::FP32) return false;
            if ((*q.outputs)[0].dtype != DType::BF16 || (*q.outputs)[1].dtype != DType::BF16 ||
                (*q.outputs)[2].dtype != DType::BF16) return false;
            const int64_t M = in[0].dims[0];
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            return g == {g_val} && {m_cond};
        }};
"""
        if e.get("factory") in ("lloyd3nz_moe_w13_silu", "lloyd3nz_moe_w2"):
            g_val = int(e.get("_active_params", e.get("params", {})).get("group_size", 32))
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            return g == {g_val};
        }};
"""
        if e.get("factory") == "lloyd3nz_moe_w13_silu_prep":
            params = e.get("_active_params", e.get("params", {}))
            g_val = int(params.get("group_size", 32))
            rb_val = int(params.get("rot_block", 128))
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 8 && q.inputs->size() != 9) || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || in[1].dtype != DType::INT32 ||
                in[2].dtype != DType::LLOYD3NZ || in[3].dtype != DType::FP8_E4M3 || in[4].dtype != DType::FP32 ||
                in[5].dtype != DType::LLOYD3NZ || in[6].dtype != DType::FP8_E4M3 || in[7].dtype != DType::FP32 ||
                (*q.outputs)[0].dtype != DType::BF16) return false;
            if (in.size() == 9 && in[8].dtype != DType::FP16) return false;
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 128) : 128;
            return g == {g_val} && rb == {rb_val};
        }};
"""
        if e.get("factory") == "lloyd3nz_moe_w13_silu_prep_wmma":
            params = e.get("_active_params", e.get("params", {}))
            g_val = int(params.get("group_size", 32))
            rb_val = int(params.get("rot_block", 128))
            bm_val = int(params.get("bm", 16))
            m_cond = "M >= 256" if bm_val >= 32 else "M < 256"
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 10 && q.inputs->size() != 11) || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || in[1].dtype != DType::INT32 ||
                in[2].dtype != DType::INT32 || in[3].dtype != DType::INT32 ||
                in[4].dtype != DType::LLOYD3NZ || in[5].dtype != DType::FP8_E4M3 || in[6].dtype != DType::FP32 ||
                in[7].dtype != DType::LLOYD3NZ || in[8].dtype != DType::FP8_E4M3 || in[9].dtype != DType::FP32 ||
                (*q.outputs)[0].dtype != DType::BF16) return false;
            if (in.size() == 11 && in[10].dtype != DType::FP16) return false;
            if (in[4].rank != 3 || (in[4].dims[1] % 128) != 0 || (in[4].dims[2] % 32) != 0) return false;
            if (in[2].dims[0] != in[1].dims[0] * in[1].dims[1] || in[3].dims[0] != in[4].dims[0] + 1) return false;
            const int64_t M = in[0].dims[0];
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            const int64_t rb = q.attrs ? q.attrs->get_i64("rot_block", 128) : 128;
            return g == {g_val} && rb == {rb_val} && {m_cond};
        }};
"""
        if e.get("factory") == "lloyd3nz_moe_w2_wmma":
            params = e.get("_active_params", e.get("params", {}))
            g_val = int(params.get("group_size", 32))
            bm_val = int(params.get("bm", 16))
            m_cond = "M >= 256" if bm_val >= 32 else "M < 256"
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 7 || !q.outputs || q.outputs->size() != 1) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != DType::BF16 || in[1].dtype != DType::INT32 ||
                in[2].dtype != DType::INT32 || in[3].dtype != DType::INT32 ||
                in[4].dtype != DType::LLOYD3NZ || in[5].dtype != DType::FP8_E4M3 || in[6].dtype != DType::FP32 ||
                (*q.outputs)[0].dtype != DType::BF16) return false;
            if (in[4].rank != 3 || (in[4].dims[1] % 128) != 0 || (in[4].dims[2] % 32) != 0) return false;
            if (in[2].dims[0] != in[1].dims[0] * in[1].dims[1] || in[3].dims[0] != in[4].dims[0] + 1) return false;
            const int64_t M = in[0].dims[0];
            const int64_t g = q.attrs ? q.attrs->get_i64("group_size", 32) : 32;
            return g == {g_val} && {m_cond};
        }};
"""
        if e.get("factory") == "rope_kv_append":
            dt = _DTYPE_CPP[e["dtype"]]
            in_dts = ""
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || (q.inputs->size() != 8 && q.inputs->size() != 9) || !q.outputs || q.outputs->empty()) return false;
            const auto& in = *q.inputs;
            if (in[0].dtype != {dt} || in[1].dtype != {dt} || in[2].dtype != {dt} ||
                in[3].dtype != {dt} || in[4].dtype != {dt} || in[5].dtype != DType::INT32 ||
                in[6].dtype != {dt} || in[7].dtype != {dt}) return false;
            if (in.size() == 9 && in[8].dtype != DType::INT32) return false;
            return (*q.outputs)[0].dtype == {dt};
        }};
"""
        if e.get("factory") in ("linear_wmma", "dory2_adapter_linear_wmma"):
            p = e["_active_params"]
            bm = 16 * int(p.get("reg_m", 2)) * int(p.get("waves_m", 2))
            bn = 16 * int(p.get("reg_n", 2)) * int(p.get("waves_n", 2))
            bk2 = 32 * int(p.get("reg_k", 2))
            min_n = int(e.get("min_n", bn))
            max_n_cond = f" && N <= {int(e['max_n'])}" if "max_n" in e else ""
            min_k = int(e.get("min_k", bk2))
            max_k_cond = f" && K <= {int(e['max_k'])}" if "max_k" in e else ""
            if "m_small_or_not_multiple_of" in e:
                cut = int(e["m_small_or_not_multiple_of"])
                m_cond = f"M >= {bm} && ((M <= {cut}) || ((M % {cut}) != 0))"
            else:
                min_m = max(bm, int(e.get("min_m", bm)))
                max_m_cond = f" && M <= {int(e['max_m'])}" if "max_m" in e else ""
                m_cond = f"M >= {min_m}{max_m_cond}"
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
            return {m_cond} && (M % {bm}) == 0 && N >= {min_n}{max_n_cond} && (N % {bn}) == 0 && K >= {min_k}{max_k_cond} && (K % {bk2}) == 0;
        }};
"""
        elif e.get("factory") == "linear_fp32_tiled":
            min_m = int(e.get("min_m", 16))
            pred_line = f"""        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() < 2) return false;
            if (q.attrs && !q.attrs->get_bool("trans_b", true)) return false;
            const TensorDesc& x = (*q.inputs)[0];
            const TensorDesc& w = (*q.inputs)[1];
            const int64_t K = x.dims[x.rank - 1];
            size_t x_numel = 0;
            if (!x.numel(x_numel) || K <= 0 || (K % 4) != 0) return false;
            const int64_t M = static_cast<int64_t>(x_numel / static_cast<size_t>(K));
            const int64_t N = w.dims[0];
            return M >= {min_m} && N > 0;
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
        has_g4 = "flydsl_loom_decode_splitk_g4_bf16" in entry_ids
        has_g3 = "flydsl_loom_decode_splitk_g3_bf16" in entry_ids
        sk4_sym = f"loom_aot_flydsl_loom_decode_splitk_g4_bf16_{arch}" if has_g4 else ""
        sk3_sym = f"loom_aot_flydsl_loom_decode_splitk_g3_bf16_{arch}" if has_g3 else ""
        g4_init = ("    init_flydsl_loom_decode_splitk_g4_bf16();\n" if has_g4 else "") + ("    init_flydsl_loom_decode_splitk_g3_bf16();" if has_g3 else "")
        g4_unload = ("    unload_flydsl_loom_decode_splitk_g3_bf16();\n" if has_g3 else "") + ("    unload_flydsl_loom_decode_splitk_g4_bf16();" if has_g4 else "")
        if has_g4 and has_g3:
            group_pred = "((g % 8) == 0 || (g % 4) == 0 || (g % 3) == 0)"
            dispatch_block = f"""    int32_t rc = 0;
    const int64_t group = static_cast<int64_t>(HQ) / static_cast<int64_t>(HKV);
    if ((group % 8) == 0) {{
        rc = {sk_sym}_call(
            bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_window, ring, ctx.stream);
    }} else if ((group % 4) == 0) {{
        rc = {sk4_sym}_call(
            bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_window, ring, ctx.stream);
    }} else if ((group % 3) == 0) {{
        rc = {sk3_sym}_call(
            bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_window, ring, ctx.stream);
    }} else {{
        return Status::error(StatusCode::Unsupported, "loom_decode requires GQA group multiple of 3 or 4");
    }}"""
        elif has_g4:
            group_pred = "((g % 4) == 0)"
            dispatch_block = f"""    int32_t rc = 0;
    const int64_t group = static_cast<int64_t>(HQ) / static_cast<int64_t>(HKV);
    if ((group % 8) == 0) {{
        rc = {sk_sym}_call(
            bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_window, ring, ctx.stream);
    }} else if ((group % 4) == 0) {{
        rc = {sk4_sym}_call(
            bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_window, ring, ctx.stream);
    }} else {{
        return Status::error(StatusCode::Unsupported, "loom_decode requires GQA group multiple of 4");
    }}"""
        else:
            group_pred = "((g % 8) == 0)"
            dispatch_block = f"""    int32_t rc = {sk_sym}_call(
        bufs[0], bufs[1], bufs[2], out_ptr, p_acc, p_m, p_l, seq_len_ptr,
        KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_window, ring, ctx.stream);"""
        decode_cpp = f"""
static int32_t loom_decode_pick_splits(int32_t kv_cap) {{
    if (kv_cap <= 32) return 1;
    if (kv_cap <= 256) return 8;
    if (kv_cap <= 1024) return 16;
    if (kv_cap <= 65536) return 32;
    return 64;
}}

static void init_loom_decode_pair_bf16() {{
    init_flydsl_loom_decode_splitk_bf16();
{g4_init}
    init_flydsl_loom_decode_combine_bf16();
}}

static void unload_loom_decode_pair_bf16() {{
    unload_flydsl_loom_decode_combine_bf16();
{g4_unload}
    unload_flydsl_loom_decode_splitk_bf16();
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
    const int32_t sliding_window = static_cast<int32_t>(
        ctx.attrs ? ctx.attrs->get_i64("sliding_window", 0) : 0);
    const int32_t ring = (ctx.attrs && ctx.attrs->get_bool("ring", false)) ? 1 : 0;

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

{dispatch_block}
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
            if (hkv <= 0 || (hq % hkv) != 0) return false;
            const int64_t g = hq / hkv;
            return {group_pred};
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
    }}
    if (const OpSchema* dskv = opset.resolve("core", "sdpa_kv", 2)) {{
        KernelEntry ke;
        ke.op_id = dskv->id;
        ke.op_qualified_name = dskv->qualified_name();
        ke.variant_id = "flydsl_loom_decode_kv_bf16";
        ke.arch = "{arch}";
        ke.backend = Backend::FlyDsl;
        ke.device = DeviceType::Hip;
        ke.hip_graph_safe = true;
        ke.priority = 300;
        ke.input_dtypes = {{DType::BF16, DType::BF16, DType::BF16, DType::INT32}};
        ke.output_dtypes = {{DType::BF16}};
        ke.predicate = [](const KernelMatchQuery& q) {{
            if (!q.inputs || q.inputs->size() != 4 || !q.outputs || q.outputs->empty()) return false;
            if (!q.attrs || !q.attrs->get_bool("causal", false)) return false;
            if (!q.attrs->get_bool("tiled", true)) return false;
            const TensorDesc& qd = (*q.inputs)[0];
            const TensorDesc& kd = (*q.inputs)[1];
            const TensorDesc& vd = (*q.inputs)[2];
            if (qd.dtype != DType::BF16 || kd.dtype != DType::BF16 || vd.dtype != DType::BF16) return false;
            if ((*q.outputs)[0].dtype != DType::BF16) return false;
            if (qd.rank != 3 || kd.rank != 3 || vd.rank != 3) return false;
            if (qd.dims[0] != 1 || qd.dims[2] != 128 || !kd.same_shape(vd) || kd.dims[2] != 128) return false;
            if (q.attrs->get_i64("sliding_window", 0) > 0 &&
                !(q.inputs->size() == 4 && (*q.inputs)[3].dtype == DType::INT32)) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            if (hkv <= 0 || (hq % hkv) != 0) return false;
            const int64_t g = hq / hkv;
            return {group_pred};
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
    const int32_t gqa = HQ / HKV;
    const int32_t n_q_tiles = (M * gqa + 127) / 128;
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
    const int32_t sliding_w = static_cast<int32_t>(ctx.attrs->get_i64("sliding_window", 0));
    rc = {pf_at_sym}_call(
        bufs[0], k_packed, k_scale, k_ch_scale, v_packed, v_scale, bufs[ctx.num_inputs], seq_len_ptr,
        M, KV, s_pad, HQ, HKV, causal, n_q_tiles, swizzle, sm_scale_log2, has_seq_len, sliding_w, 0, ctx.stream);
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
            if (qd.dims[2] != 128 || qd.dims[0] < 1) return false;
            if (kd.dims[0] < 1 || qd.dims[0] > kd.dims[0]) return false;
            const int64_t hq = qd.dims[1];
            const int64_t hkv = kd.dims[1];
            return hkv > 0 && (hq % hkv) == 0;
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
        + _emit_linear_i4_w4a8_cpp(entry_ids, arch)
        + _emit_linear_i8_w8a8_cpp(entry_ids, arch)
        + _emit_moe_v2_cpp(entry_ids, arch)
        + _emit_zaya_cpp(entry_ids, arch)
        + _emit_lfm3_cpp(entry_ids, arch)
        + _emit_dory2_gdp_cpp(entry_ids, arch)
        + _emit_dory2_ops_cpp(entry_ids, arch)
        + _emit_sdpa_d64_cpp(entry_ids, arch)
        + _emit_vision_cpp(entry_ids, arch)
        + _emit_dflash2_cpp(entry_ids, arch)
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
        + _emit_linear_i4_w4a8_reg(entry_ids, arch)
        + "\n"
        + _emit_linear_i8_w8a8_reg(entry_ids, arch)
        + "\n"
        + _emit_moe_v2_reg(entry_ids, arch)
        + "\n"
        + _emit_zaya_reg(entry_ids, arch)
        + "\n"
        + _emit_lfm3_reg(entry_ids, arch)
        + "\n"
        + _emit_dory2_gdp_reg(entry_ids, arch)
        + "\n"
        + _emit_dory2_ops_reg(entry_ids, arch)
        + "\n"
        + _emit_sdpa_d64_reg(entry_ids, arch)
        + "\n"
        + _emit_vision_reg(entry_ids, arch)
        + "\n"
        + _emit_dflash2_reg(entry_ids, arch)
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
    i4_file = kernels_dir / "linear_i4_w4a8.py"
    if i4_file.is_file():
        dep_files.append(i4_file.resolve())
    i8_file = kernels_dir / "linear_i8_w8a8.py"
    if i8_file.is_file():
        dep_files.append(i8_file.resolve())
    moe_file = kernels_dir / "moe_v2.py"
    if moe_file.is_file():
        dep_files.append(moe_file.resolve())
    moe_mix_file = kernels_dir / "moe_mix.py"
    moe_mix_file = moe_mix_file.resolve() if moe_mix_file.is_file() else None
    zaya_file = kernels_dir / "zaya.py"
    if zaya_file.is_file():
        dep_files.append(zaya_file.resolve())
    vision_file = kernels_dir / "vision_v2.py"
    if vision_file.is_file():
        dep_files.append(vision_file.resolve())
    audio_file = kernels_dir / "audio_v2.py"
    if audio_file.is_file():
        dep_files.append(audio_file.resolve())
    dflare_file = kernels_dir / "dflare.py"
    if dflare_file.is_file():
        dep_files.append(dflare_file.resolve())
    expert_copy_file = kernels_dir / "expert_copy.py"
    expert_copy_file = expert_copy_file.resolve() if expert_copy_file.is_file() else None
    expert_page_file = kernels_dir / "expert_page.py"
    expert_page_file = expert_page_file.resolve() if expert_page_file.is_file() else None
    expert_les_file = kernels_dir / "expert_les.py"
    expert_les_file = expert_les_file.resolve() if expert_les_file.is_file() else None
    nvfp4_file = kernels_dir / "nvfp4.py"
    nvfp4_file = nvfp4_file.resolve() if nvfp4_file.is_file() else None
    nvfp4_wmma_file = kernels_dir / "nvfp4_wmma.py"
    nvfp4_wmma_file = nvfp4_wmma_file.resolve() if nvfp4_wmma_file.is_file() else None
    nvfp4_fp8_wmma_file = kernels_dir / "nvfp4_fp8_wmma.py"
    nvfp4_fp8_wmma_file = nvfp4_fp8_wmma_file.resolve() if nvfp4_fp8_wmma_file.is_file() else None
    nvfp4_scale_file = kernels_dir / "nvfp4_scale.py"
    nvfp4_scale_file = nvfp4_scale_file.resolve() if nvfp4_scale_file.is_file() else None
    inkling_file = kernels_dir / "inkling.py"
    inkling_file = inkling_file.resolve() if inkling_file.is_file() else None
    inkling_i8_wmma_file = kernels_dir / "inkling_i8_wmma.py"
    inkling_i8_wmma_file = inkling_i8_wmma_file.resolve() if inkling_i8_wmma_file.is_file() else None
    inkling_msg_gate_file = kernels_dir / "inkling_msg_gate.py"
    inkling_msg_gate_file = inkling_msg_gate_file.resolve() if inkling_msg_gate_file.is_file() else None
    inkling_sdpa_file = kernels_dir / "inkling_sdpa.py"
    inkling_sdpa_file = inkling_sdpa_file.resolve() if inkling_sdpa_file.is_file() else None
    inkling_kv_i8_file = kernels_dir / "inkling_kv_i8.py"
    inkling_kv_i8_file = inkling_kv_i8_file.resolve() if inkling_kv_i8_file.is_file() else None
    inkling_dec_opt_file = kernels_dir / "inkling_decode_opt.py"
    inkling_dec_opt_file = inkling_dec_opt_file.resolve() if inkling_dec_opt_file.is_file() else None
    lfm3_file = kernels_dir / "lfm3.py"
    lfm3_file = lfm3_file.resolve() if lfm3_file.is_file() else None
    dory2_gdp_file = kernels_dir / "dory2_gdp.py"
    dory2_gdp_file = dory2_gdp_file.resolve() if dory2_gdp_file.is_file() else None
    dory2_ops_file = kernels_dir / "dory2_ops.py"
    dory2_ops_file = dory2_ops_file.resolve() if dory2_ops_file.is_file() else None
    sdpa_d64_file = kernels_dir / "sdpa_d64.py"
    sdpa_d64_file = sdpa_d64_file.resolve() if sdpa_d64_file.is_file() else None
    dflash2_file = kernels_dir / "dflash2.py"
    dflash2_file = dflash2_file.resolve() if dflash2_file.is_file() else None
    lloyd3nz_file = kernels_dir / "lloyd3nz.py"
    lloyd3nz_file = lloyd3nz_file.resolve() if lloyd3nz_file.is_file() else None
    src_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()

    # One-way read of tuned params from dispatch_v2.json (preferred) or dispatch_v1.json (fallback).
    tuned_params_by_id: Dict[str, Dict[str, Any]] = {}
    tuned_params_by_factory_dtype: Dict[tuple, Dict[str, Any]] = {}
    if args.dispatch and args.dispatch.is_file():
        disp = json.loads(args.dispatch.read_text(encoding="utf-8"))
        if int(disp.get("schema_version", 1)) == 2:
            disp_hashes = disp.get("file_hashes", {})
            if isinstance(disp_hashes, dict):
                for fname, old_sha in sorted(disp_hashes.items()):
                    fpath = kernels_dir / fname
                    if fpath.is_file():
                        cur_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                        if old_sha and cur_sha != old_sha:
                            print(f"[AOT WARNING] dispatch v2 drift in {fname} ({old_sha[:12]} != {cur_sha[:12]})")
            for kid, ov in disp.get("manifest_overrides", {}).items():
                if isinstance(ov, dict) and isinstance(ov.get("params"), dict):
                    tuned_params_by_id[kid] = ov["params"]
            # v2 only stores overrides for kernels whose v2 tuning run changed them.
            # Fall back to the legacy v1 winners (sibling file) for the remaining
            # factory/dtype kernels so their tuned defaults are not silently ignored.
            v1_path = args.dispatch.parent / "dispatch_v1.json"
            if v1_path.is_file():
                v1disp = json.loads(v1_path.read_text(encoding="utf-8"))
                if int(v1disp.get("schema_version", 1)) != 2:
                    for de in v1disp.get("entries", []):
                        fkey = de.get("factory") or de.get("op_name")
                        if fkey == "linear_wmma":
                            continue  # Explicit per-tile params in manifest.json keep 64x64 + 128x128 distinct.
                        key = (fkey, de.get("dtype"))
                        if key not in tuned_params_by_factory_dtype and isinstance(de.get("params"), dict):
                            tuned_params_by_factory_dtype[key] = de["params"]
        else:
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
        tuned = tuned_params_by_id.get(kid) or tuned_params_by_factory_dtype.get((e["factory"], e["dtype"]))
        if tuned:
            explicit_packed = params.get("packed")
            params = dict(tuned)
            if explicit_packed is not None:
                params["packed"] = explicit_packed
        e["_active_params"] = params
        sym = f"loom_aot_{kid}_{args.arch}"
        obj_path = out_dir / f"{kid}{obj_suffix}"
        hdr_path = out_dir / f"{kid}.h"
        meta_path = out_dir / f"{kid}.meta.json"
        stamp_path = out_dir / f"{kid}.stamp.json"

        sig = json.dumps({"entry": e, "params": params, "arch": args.arch, "flydsl": flydsl.__version__}, sort_keys=True)
        extra_deps = []
        if moe_mix_file and (str(e.get("factory", "")).startswith("moe_lin_") or
                             e.get("factory") in ("rmsnorm_quant_out", "silu_mul_quant_out")):
            extra_deps.append(moe_mix_file)
        if expert_copy_file and e.get("factory") == "expert_copy_batch":
            extra_deps.append(expert_copy_file)
        if expert_page_file and e.get("factory") == "expert_page_plan":
            extra_deps.append(expert_page_file)
        if expert_les_file and e.get("factory") in ("les_tap", "expert_page_plan_les"):
            extra_deps.append(expert_les_file)
            if expert_page_file:
                extra_deps.append(expert_page_file)
        if nvfp4_file and e.get("factory") in ("nvfp4_moe_w13_silu", "nvfp4_moe_w2"):
            extra_deps.append(nvfp4_file)
            if nvfp4_scale_file:
                extra_deps.append(nvfp4_scale_file)
        if nvfp4_wmma_file and e.get("factory") in ("nvfp4_moe_w13_silu_bf16_wmma", "nvfp4_moe_w2_bf16_wmma"):
            extra_deps.append(nvfp4_wmma_file)
            if nvfp4_file:
                extra_deps.append(nvfp4_file)
            if nvfp4_scale_file:
                extra_deps.append(nvfp4_scale_file)
        if nvfp4_fp8_wmma_file and e.get("factory") in ("nvfp4_moe_w13_silu_fp8_wmma", "nvfp4_moe_w2_fp8_wmma"):
            extra_deps.append(nvfp4_fp8_wmma_file)
            if nvfp4_wmma_file:
                extra_deps.append(nvfp4_wmma_file)
            if nvfp4_file:
                extra_deps.append(nvfp4_file)
            if nvfp4_scale_file:
                extra_deps.append(nvfp4_scale_file)
        if inkling_sdpa_file and str(e.get("factory", "")).startswith("inkling_sdpa_"):
            extra_deps.append(inkling_sdpa_file)
        if inkling_kv_i8_file and str(e.get("factory", "")) in (
            "inkling_kv_append_i8",
            "inkling_sdpa_decode_splitk_i8",
            "inkling_sdpa_wmma_i8",
        ):
            extra_deps.append(inkling_kv_i8_file)
            if inkling_sdpa_file:
                extra_deps.append(inkling_sdpa_file)
        if inkling_dec_opt_file and str(e.get("factory", "")) in (
            "inkling_msg_gate_m1_norm_down",
            "inkling_msg_gate_m1_apply_v4",
            "inkling_rmsnorm_f32_v4",
            "inkling_shortconv_m1_res",
            "inkling_shortconv_m1_norm_clip",
            "inkling_router_m1_bf16",
        ):
            extra_deps.append(inkling_dec_opt_file)
            if inkling_msg_gate_file:
                extra_deps.append(inkling_msg_gate_file)
        if inkling_msg_gate_file and str(e.get("factory", "")).startswith("inkling_msg_gate_"):
            extra_deps.append(inkling_msg_gate_file)
            if nvfp4_file:
                extra_deps.append(nvfp4_file)
        if inkling_i8_wmma_file and e.get("factory") in ("inkling_moe_i8_w13_silu_wmma", "inkling_moe_i8_w2_wmma", "inkling_moe_i8_w2_acc_wmma"):
            extra_deps.append(inkling_i8_wmma_file)
            if nvfp4_file:
                extra_deps.append(nvfp4_file)
        if inkling_file and str(e.get("factory", "")).startswith("inkling_"):
            extra_deps.append(inkling_file)
            if nvfp4_file:
                extra_deps.append(nvfp4_file)
        if lfm3_file and e.get("factory") in ("lfm3_shortconv", "lfm3_shortconv_k3", "lfm3_shortconv_tree"):
            extra_deps.append(lfm3_file)
        if dory2_gdp_file and e.get("factory") in (
            "dory2_gdp_decode",
            "dory2_gdp_decode_snap",
            "dory2_gdp_wy_s0",
            "dory2_gdp_wy_s1",
            "dory2_gdp_wy_s2",
        ):
            extra_deps.append(dory2_gdp_file)
        if dory2_ops_file and e.get("factory") in (
            "dory2_conv1d_silu_k4_dec",
            "dory2_conv1d_silu_k4_pf",
            "dory2_conv1d_k4_commit",
            "dory2_conv1d_silu_k4_vkq_dec",
            "dory2_conv1d_silu_k4_vkq_snap",
            "dory2_conv1d_silu_k4_vkq_pf",
            "dory2_conv1d_k4_vkq_commit",
            "dory2_gated_rmsnorm",
            "relu2",
            "dory2_adaln",
            "dory2_res_gate",
            "dory2_mul_vec",
            "dory2_state_exit",
            "dory2_adaln_adapter",
            "dory2_adapter_linear_wmma",
            "relu2_rwht_quant_a8",
        ):
            extra_deps.append(dory2_ops_file)
        if sdpa_d64_file and e.get("factory") in (
            "sdpa_kv_d64",
            "loom_decode_d64_splitk",
            "loom_decode_d64_combine",
            "sdpa_kv_wmma_d64",
            "sdpa_kv_wmma_d64_splitk",
        ):
            extra_deps.append(sdpa_d64_file)
        if dflash2_file and (str(e.get("factory", "")).startswith("dflash2_") or
                             e.get("factory") in ("lfm3_shortconv_commit", "lfm3_shortconv_commit_k3", "kv_tree_compact")):
            extra_deps.append(dflash2_file)
        if lloyd3nz_file and str(e.get("factory", "")).startswith("lloyd3nz_"):
            extra_deps.append(lloyd3nz_file)
            if nvfp4_file:
                extra_deps.append(nvfp4_file)
        entry_deps = dep_files + extra_deps
        digest = _sha256_files(entry_deps, sig)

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
