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
    for e in entries:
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
            return M >= {bm} && (M % {bm}) == 0 && N >= {min_n} && (N % {bn}) == 0 && K >= {bk2} && (K % {bk2}) == 0;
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
        reg_lines.append(
            f"""    {{
        const OpSchema* s = opset.resolve("{e['domain']}", "{e['op_name']}", {e['since_version']});
        if (!s) return Status::error(StatusCode::NotFound, "missing schema for {e['domain']}.{e['op_name']}@v{e['since_version']}");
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

    cpp_text = (
        "\n".join(includes)
        + "\n\nnamespace loom {\nnamespace {\n"
        + wrappers
        + reshape_cpp
        + "\n} // namespace\n\n"
        + f"Status register_flydsl_kernels_{arch}(const OpsetRegistry& opset, KernelRegistry& kernels) {{\n"
        + "\n".join(reg_lines)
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
        digest = _sha256_files([src_file, manifest_path], sig)

        if obj_path.is_file() and hdr_path.is_file() and stamp_path.is_file():
            old = json.loads(stamp_path.read_text(encoding="utf-8"))
            if old.get("sha256") == digest:
                cached_count += 1
                print(f"[AOT cache] {kid} ({args.arch}) params={params}")
                continue

        print(f"[AOT compile] {kid} ({args.arch}) params={params}...")
        factory = core_v1_kernels.FACTORIES[e["factory"]]
        launcher, sample_args_fn = factory(e["dtype"], **params)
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
