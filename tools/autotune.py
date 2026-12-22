#!/usr/bin/env python3
"""Paranoid day-0 autotuner for Loom (FlyDSL AOT -> DLL -> native loom_bench).

Safety properties built in by design:
  1. One-way dataflow: writes tuning/<arch>/dispatch_v1.json atomically;
     never triggers from CMake and never mutates build/windows-release/aot/.
  2. Per-candidate isolation + hard subprocess timeouts on compile and bench.
  3. Accuracy gate vs CPU-only PyTorch FP64 reference (isfinite + allclose + cos)
     BEFORE any candidate can win.
  4. Optional L2 cache flush (> L2 size) and HIP Graph replay timing mode.
  5. Same-session ABBA interleaved confirmation for top finalists against the
     incumbent winner (plus baseline default).
  6. Hysteresis guard: challenger must beat incumbent by >= --min-gain AND
     clear half the combined IQR jitter band, preventing noisy flip-flopping.
  7. Full provenance (device, clocks, ROCm/FlyDSL versions, kernel source hash)
     and resumable per-candidate hash cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


_TORCH_DTYPE = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

_TOL = {
    "fp32": (1e-5, 1e-5),
    "fp16": (3e-3, 3e-3),
    "bf16": (2e-2, 2e-2),
}

_VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
_CLANG_CL = r"C:\Program Files\AMD\ROCm\7.2\bin\clang-cl.exe"
_HIP_LIB = r"C:\Program Files\AMD\ROCm\7.2\lib"

# Search space races scalar baselines against true 128-bit BufferCopy128b
# vectorized and non-temporal streaming (cache_mod=2) candidates.
DEFAULT_SEARCH_SPACE: Dict[str, List[Dict[str, Any]]] = {
    "copy": [
        {"block_size": 256, "ilp": 1, "vec_bits": 0, "cache_mod": 0},
        {"block_size": 128, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 128, "ilp": 2, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 2, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 512, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 1, "vec_bits": 128, "cache_mod": 2},
        {"block_size": 256, "ilp": 2, "vec_bits": 128, "cache_mod": 2},
        {"block_size": 512, "ilp": 1, "vec_bits": 128, "cache_mod": 2},
    ],
    "add": [
        {"block_size": 256, "ilp": 1, "vec_bits": 0, "cache_mod": 0},
        {"block_size": 128, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 128, "ilp": 2, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 2, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 512, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 1, "vec_bits": 128, "cache_mod": 2},
        {"block_size": 256, "ilp": 2, "vec_bits": 128, "cache_mod": 2},
        {"block_size": 512, "ilp": 1, "vec_bits": 128, "cache_mod": 2},
    ],
    "rmsnorm": [
        {"block_size": 256, "vec_pass": 1, "vec_bits": 0, "cache_mod": 0},
        {"block_size": 256, "vec_pass": 2, "vec_bits": 0, "cache_mod": 0},
        {"block_size": 512, "vec_pass": 2, "vec_bits": 0, "cache_mod": 0},
        {"block_size": 64, "vec_pass": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 128, "vec_pass": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "vec_pass": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 128, "vec_pass": 1, "vec_bits": 128, "cache_mod": 2},
        {"block_size": 256, "vec_pass": 1, "vec_bits": 128, "cache_mod": 2},
    ],
    "silu_mul": [
        {"block_size": 256, "ilp": 1, "vec_bits": 0, "cache_mod": 0},
        {"block_size": 256, "ilp": 1, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 2, "vec_bits": 128, "cache_mod": 0},
        {"block_size": 256, "ilp": 1, "vec_bits": 128, "cache_mod": 2},
        {"block_size": 512, "ilp": 1, "vec_bits": 128, "cache_mod": 2},
    ],
    "linear": [
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 0, "cache_mod": 0, "use_fdot2": 0, "ilp": 1},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 0, "ilp": 1},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 0, "ilp": 2},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 0, "ilp": 4},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 0, "use_fdot2": 0, "ilp": 2},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 1, "ilp": 1},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 1, "ilp": 2},
        {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 1, "ilp": 4},
        {"warps_per_block": 8, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 1, "ilp": 2},
        {"warps_per_block": 2, "rows_per_warp": 1, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 1, "ilp": 2},
        {"warps_per_block": 4, "rows_per_warp": 2, "vec_bits": 128, "cache_mod": 2, "use_fdot2": 1, "ilp": 1},
    ],
    "linear_wmma": [
        {"reg_m": 1, "reg_n": 2, "reg_k": 2, "waves_m": 2, "waves_n": 2},
        {"reg_m": 2, "reg_n": 2, "reg_k": 2, "waves_m": 2, "waves_n": 2},
        {"reg_m": 2, "reg_n": 4, "reg_k": 2, "waves_m": 2, "waves_n": 2},
        {"reg_m": 4, "reg_n": 2, "reg_k": 2, "waves_m": 2, "waves_n": 2},
        {"reg_m": 4, "reg_n": 4, "reg_k": 2, "waves_m": 2, "waves_n": 2},
    ],
}

# Representative v0 / MiniCPM5-shaped buckets:
# - DRAM-sized (4096x2048 = 16 MB/tensor) with 128 MB flush (> 64 MB gfx1201 MALL/L3!)
# - Decode/tail shapes measured with --batch 50 --hip-graph so they clear timer floor.
DEFAULT_BENCH_SPECS: List[Dict[str, Any]] = [
    {"op": "copy", "dtype": "bf16", "rows": 4096, "cols": 2048, "batch": 1, "l2_flush_mb": 128, "hip_graph": False, "in_dtypes": ["bf16"], "out_dtypes": ["bf16"]},
    {"op": "add", "dtype": "bf16", "rows": 4096, "cols": 2048, "batch": 1, "l2_flush_mb": 128, "hip_graph": False, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "silu_mul", "dtype": "bf16", "rows": 128, "cols": 6144, "batch": 20, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "rmsnorm", "dtype": "bf16", "rows": 4096, "cols": 2048, "eps": 1e-6, "batch": 1, "l2_flush_mb": 128, "hip_graph": False, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "rmsnorm", "dtype": "bf16", "rows": 128, "cols": 2048, "eps": 1e-6, "batch": 20, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "rmsnorm", "dtype": "bf16", "rows": 1, "cols": 2048, "eps": 1e-6, "batch": 50, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "rmsnorm", "dtype": "fp32", "rows": 7, "cols": 300, "eps": 1e-6, "batch": 50, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["fp32", "fp32"], "out_dtypes": ["fp32"]},
    {"op": "linear", "dtype": "bf16", "rows": 1, "cols": 2048, "n_dim": 6144, "batch": 1, "l2_flush_mb": 128, "hip_graph": False, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "linear", "dtype": "bf16", "rows": 1, "cols": 6144, "n_dim": 2048, "batch": 1, "l2_flush_mb": 128, "hip_graph": False, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "linear_wmma", "dtype": "bf16", "rows": 128, "cols": 2048, "n_dim": 6144, "batch": 10, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "linear_wmma", "dtype": "bf16", "rows": 128, "cols": 2048, "n_dim": 2048, "batch": 10, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
    {"op": "linear_wmma", "dtype": "bf16", "rows": 128, "cols": 6144, "n_dim": 2048, "batch": 10, "l2_flush_mb": 0, "hip_graph": True, "in_dtypes": ["bf16", "bf16"], "out_dtypes": ["bf16"]},
]

# Known safe baseline defaults (prevents winner's-curse anchoring on a lucky noisy run).
DEFAULT_BASELINE_PARAMS: Dict[str, Dict[str, Any]] = {
    "copy": {"block_size": 256, "ilp": 1, "vec_bits": 0, "cache_mod": 0},
    "add": {"block_size": 256, "ilp": 1, "vec_bits": 0, "cache_mod": 0},
    "silu_mul": {"block_size": 256, "ilp": 1, "vec_bits": 0, "cache_mod": 0},
    "rmsnorm": {"block_size": 256, "vec_pass": 1, "vec_bits": 0, "cache_mod": 0},
    "linear": {"warps_per_block": 4, "rows_per_warp": 1, "vec_bits": 0, "cache_mod": 0, "use_fdot2": 0, "ilp": 1},
    "linear_wmma": {"reg_m": 4, "reg_n": 4, "reg_k": 2, "waves_m": 2, "waves_n": 2},
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_PARAM_ABBR = {
    "block_size": "b",
    "ilp": "i",
    "vec_pass": "vp",
    "vec_bits": "vb",
    "cache_mod": "cm",
    "warps_per_block": "w",
    "rows_per_warp": "rpw",
    "use_fdot2": "fd",
    "reg_m": "rm",
    "reg_n": "rn",
    "reg_k": "rk",
    "waves_m": "wm",
    "waves_n": "wn",
}


def _variant_id(op: str, dtype: str, params: Dict[str, Any]) -> str:
    parts = [f"flydsl_{op}_{dtype}"]
    for k in sorted(params.keys()):
        parts.append(f"{_PARAM_ABBR.get(k, k[:2])}{params[k]}")
    return "_".join(parts)


def _write_tensor(path: Path, t: torch.Tensor) -> None:
    if t.dtype == torch.bfloat16:
        path.write_bytes(t.contiguous().view(torch.uint16).numpy().tobytes())
    else:
        path.write_bytes(t.contiguous().numpy().tobytes())


def _read_tensor(path: Path, dtype: torch.dtype, shape: Tuple[int, ...]) -> torch.Tensor:
    raw = path.read_bytes()
    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    np_dt = np.float32 if dtype == torch.float32 else np.float16
    return torch.from_numpy(np.frombuffer(raw, dtype=np_dt).copy()).reshape(shape)


def _make_golden_io(spec: Dict[str, Any], out_dir: Path) -> Tuple[Path, torch.Tensor]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1337)
    op = spec["op"]
    dt_str = spec["dtype"]
    tdt = _TORCH_DTYPE[dt_str]
    rows, cols = spec["rows"], spec["cols"]
    eps = float(spec.get("eps", 1e-6))

    a = torch.randn(rows, cols, dtype=torch.float32).to(tdt)
    _write_tensor(out_dir / "a.bin", a)

    if op == "copy":
        ref = a.float()
    elif op == "add":
        b = (torch.randn(rows, cols, dtype=torch.float32) * 0.5).to(tdt)
        _write_tensor(out_dir / "b.bin", b)
        ref = (a.double() + b.double()).float()
    elif op == "silu_mul":
        b = (torch.randn(rows, cols, dtype=torch.float32) * 0.5).to(tdt)
        _write_tensor(out_dir / "b.bin", b)
        af, bf = a.double(), b.double()
        ref = (torch.nn.functional.silu(af) * bf).float()
    elif op == "rmsnorm":
        b = (torch.randn(cols, dtype=torch.float32) * 0.25 + 1.0).to(tdt)
        _write_tensor(out_dir / "b.bin", b)
        af, bf = a.double(), b.double()
        inv = torch.rsqrt((af * af).mean(dim=-1, keepdim=True) + eps)
        ref = (af * inv * bf).float()
    elif op in ("linear", "linear_wmma"):
        n_dim = int(spec["n_dim"])
        scale = 1.0 / (cols ** 0.5)
        b = (torch.randn(n_dim, cols, dtype=torch.float32) * scale).to(tdt)
        _write_tensor(out_dir / "b.bin", b)
        ref = torch.nn.functional.linear(a.float(), b.float())
    else:
        raise ValueError(f"unsupported op: {op}")
    return out_dir, ref


def _check_accuracy(out_path: Path, ref: torch.Tensor, dt_str: str) -> Tuple[bool, Dict[str, Any]]:
    if not out_path.is_file():
        return False, {"reason": "missing_output_file"}
    tdt = _TORCH_DTYPE[dt_str]
    try:
        got = _read_tensor(out_path, tdt, tuple(ref.shape)).float()
    except Exception as e:
        return False, {"reason": f"read_error:{e}"}
    if not torch.isfinite(got).all():
        return False, {"reason": "non_finite_output"}
    diff = (got - ref).abs()
    max_abs = float(diff.max().item())
    rel = diff / (ref.abs() + 1e-6)
    max_rel = float(rel.max().item())
    cos = float(torch.nn.functional.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item())
    atol, rtol = _TOL[dt_str]
    passed = bool(torch.allclose(got, ref, atol=atol, rtol=rtol)) and cos > 0.999
    return passed, {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "cos": cos,
        "reason": "ok" if passed else "tolerance_failed",
    }


def _build_candidate_dll(
    core_kernels_mod: Any,
    op: str,
    dt_str: str,
    params: Dict[str, Any],
    arch: str,
    cand_dir: Path,
    timeout_s: int,
) -> Tuple[Optional[Path], Optional[str]]:
    import flydsl.compiler as flyc

    cand_dir.mkdir(parents=True, exist_ok=True)
    cid = _variant_id(op, dt_str, params)
    dll_path = cand_dir / f"{cid}.dll"
    obj_path = cand_dir / f"{cid}.obj"
    shim_c = cand_dir / f"{cid}_shim.c"
    shim_obj = cand_dir / f"{cid}_shim.obj"
    sym = f"loom_cand_{cid}_{arch}"

    if dll_path.is_file():
        return dll_path, None

    if not obj_path.is_file():
        try:
            factory = core_kernels_mod.FACTORIES[op]
            launcher, sample_args_fn = factory(dt_str, **params)
            compiled = flyc.compile(launcher, *sample_args_fn())
            compiled.export_to_c(file_path=cand_dir, file_name=cid, function_prefix=sym)
        except Exception as e:
            return None, f"flydsl_compile_failed:{type(e).__name__}:{e}"

    shim_code = f"""#include "{cid}.h"
__declspec(dllexport) int32_t loom_cand_init(void) {{ return {sym}__module_init(); }}
__declspec(dllexport) int32_t loom_cand_load(int32_t dev) {{ return {sym}__module_load(dev); }}
__declspec(dllexport) int32_t loom_cand_unload(void) {{ return {sym}__module_unload(); }}
__declspec(dllexport) int32_t loom_cand_entry(void **args) {{ return {sym}(args); }}
"""
    shim_c.write_text(shim_code, encoding="utf-8")

    # Write a batch file to avoid cmd.exe /c quote-escaping pitfalls on Windows.
    link_bat = cand_dir / "link.bat"
    link_bat.write_text(
        "@echo off\r\n"
        f'call "{_VCVARS}" >nul || exit /b 1\r\n'
        f'"{_CLANG_CL}" /nologo /c /MD /O2 /std:c11 /I"{cand_dir}" "{shim_c}" /Fo"{shim_obj}" || exit /b 1\r\n'
        f'"{_CLANG_CL}" /nologo /LD "{obj_path}" "{shim_obj}" amdhip64.lib msvcrt.lib '
        f'/Fe"{dll_path}" /link /LIBPATH:"{_HIP_LIB}" || exit /b 1\r\n',
        encoding="utf-8",
    )
    try:
        res = subprocess.run(
            ["cmd.exe", "/c", str(link_bat)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None, "dll_link_timeout"
    if res.returncode != 0 or not dll_path.is_file():
        tail = (res.stderr or res.stdout or "").strip()[-400:]
        return None, f"dll_link_failed:{tail}"
    return dll_path, None


def _run_bench(cmd: List[str], timeout_s: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None, "bench_timeout"
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip()[-300:]
        return None, f"bench_rc_{res.returncode}:{tail}"
    line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
    try:
        return json.loads(line), None
    except Exception as e:
        return None, f"bad_json:{e}:{line[:200]}"


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _get_flydsl_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "-C", r"C:\flyb\src\FlyDSL", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="gfx1201")
    parser.add_argument("--bench-exe", type=Path, default=Path("build/windows-release/loom_bench.exe"))
    parser.add_argument("--work-dir", type=Path, default=Path("build/autotune"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--l2-flush-mb", type=int, default=32)
    parser.add_argument("--hip-graph", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--timeout-s", type=int, default=45)
    parser.add_argument("--power-label", default="n/a")
    parser.add_argument("--ops", default="", help="Comma-separated op filter (e.g. linear,linear_wmma,silu_mul)")
    args = parser.parse_args()

    out_path = args.out or Path(f"tuning/{args.arch}/dispatch_v1.json")
    bench_exe = args.bench_exe.resolve()
    if not bench_exe.is_file():
        print(f"ERROR: loom_bench not found: {bench_exe}", file=sys.stderr)
        return 1

    os.environ["FLYDSL_GPU_ARCH"] = args.arch
    os.environ.setdefault("ROCM_PATH", r"C:\TheRock\build-10.1")
    if r"C:\TheRock\build-10.1\lib\llvm\bin" not in os.environ.get("PATH", ""):
        os.environ["PATH"] = r"C:\TheRock\build-10.1\lib\llvm\bin;C:\TheRock\build-10.1\bin;" + os.environ.get("PATH", "")

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "kernels" / "flydsl"))
    import core_v1_kernels
    import flydsl

    src_path = Path(core_v1_kernels.__file__).resolve()
    src_sha = _sha256_file(src_path)
    flydsl_commit = _get_flydsl_commit()

    work_dir = args.work_dir.resolve() / args.arch
    cache_path = work_dir / "cache.json"
    cache: Dict[str, Any] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    # Load incumbent winners if present (for hysteresis comparison).
    incumbents: Dict[str, Dict[str, Any]] = {}
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for e in prev.get("entries", []):
                k = f"{e['op']}|{e['dtypes_key']}|{e['shape_key']}|{e['attrs_key']}"
                incumbents[k] = e
        except Exception:
            pass

    op_filter = {s.strip() for s in args.ops.split(",") if s.strip()}
    specs = [s for s in DEFAULT_BENCH_SPECS if not op_filter or s["op"] in op_filter]
    results_entries: List[Dict[str, Any]] = []
    # Preserve untouched entries when running with --ops.
    if op_filter and out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for e in prev.get("entries", []):
                fkey = e.get("factory") or e.get("op_name")
                if fkey not in op_filter:
                    results_entries.append(e)
        except Exception:
            pass
    device_meta: Dict[str, Any] = {}
    total_tested = 0
    total_rejected = 0

    for spec in specs:
        op = spec["op"]
        dt_str = spec["dtype"]
        rows, cols = spec["rows"], spec["cols"]
        n_dim = int(spec.get("n_dim", 0))
        eps = float(spec.get("eps", 1e-6))
        schema_op = "linear" if op == "linear_wmma" else op
        op_q = f"core.{schema_op}@v1"
        in_dtypes = spec["in_dtypes"]
        out_dtypes = spec["out_dtypes"]
        dtypes_key = f"{','.join(in_dtypes)}->{','.join(out_dtypes)}"
        if op in ("linear", "linear_wmma"):
            shape_key = f"{rows}x{cols};{n_dim}x{cols}"
            attrs_key = "trans_b=1"
        else:
            shape_key = f"{rows}x{cols}" + (f";{cols}" if op == "rmsnorm" else f";{rows}x{cols}" if op in ("add", "silu_mul") else "")
            attrs_key = f"eps={eps:g}" if op == "rmsnorm" else "*"
        full_key = f"{op_q}|{op}|{dtypes_key}|{shape_key}|{attrs_key}"

        spec_batch = int(spec.get("batch", args.batch))
        spec_flush = int(spec.get("l2_flush_mb", args.l2_flush_mb))
        spec_graph = bool(spec.get("hip_graph", args.hip_graph))

        print(f"\n=== Tuning {op_q} [{op}] [{dtypes_key}] shape={shape_key} (batch={spec_batch} flush={spec_flush}MB graph={spec_graph}) ===")
        golden_dir, ref = _make_golden_io(spec, work_dir / "golden" / f"{op}_{dt_str}_{rows}x{cols}x{n_dim}")

        valid: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for params in DEFAULT_SEARCH_SPACE[op]:
            total_tested += 1
            vid = _variant_id(op, dt_str, params)
            ck = _sha256_text(json.dumps({
                "arch": args.arch, "op": op, "dt": dt_str, "rows": rows, "cols": cols, "n_dim": n_dim,
                "eps": eps, "params": params, "src_sha": src_sha,
                "flydsl": flydsl.__version__, "l2_flush_mb": spec_flush,
                "hip_graph": spec_graph, "batch": spec_batch,
            }, sort_keys=True))

            cand_dir = work_dir / "cands" / f"{vid}_{src_sha[:8]}"
            dll_path, build_err = _build_candidate_dll(
                core_v1_kernels, op, dt_str, params, args.arch, cand_dir, args.timeout_s
            )
            if build_err or dll_path is None:
                total_rejected += 1
                rejected.append({"variant": vid, "params": params, "reason": build_err})
                print(f"  [SKIP] {vid}: {build_err}")
                continue

            if ck in cache and cache[ck].get("ok"):
                rec = dict(cache[ck])
                rec["dll"] = str(dll_path)
                valid.append(rec)
                print(f"  [CACHE] {vid:38s} med={rec['median_us']:7.2f} us  {rec['gb_s']:7.1f} GB/s  {rec.get('tflops', 0.0):5.2f} TF")
                continue

            out_bin = cand_dir / f"out_{rows}x{cols}x{n_dim}.bin"
            cmd = [
                str(bench_exe), "--dll", str(dll_path),
                "--op", op, "--dtype", dt_str, "--arch", args.arch,
                "--rows", str(rows), "--cols", str(cols), "--eps", str(eps),
                "--warmup", str(args.warmup), "--reps", str(args.reps),
                "--batch", str(spec_batch), "--l2-flush-mb", str(spec_flush),
                "--input-dir", str(golden_dir), "--out-file", str(out_bin),
                "--power-label", args.power_label, "--json",
            ]
            if n_dim > 0:
                cmd.extend(["--n-dim", str(n_dim)])
            if spec_graph:
                cmd.append("--hip-graph")

            bdata, berr = _run_bench(cmd, args.timeout_s)
            if berr or bdata is None:
                total_rejected += 1
                rejected.append({"variant": vid, "params": params, "reason": berr})
                print(f"  [FAIL] {vid}: {berr}")
                continue

            acc_ok, acc = _check_accuracy(out_bin, ref, dt_str)
            if not acc_ok:
                total_rejected += 1
                rejected.append({"variant": vid, "params": params, "reason": acc["reason"], "accuracy": acc})
                print(f"  [BAD-ACC] {vid}: {acc}")
                continue

            device_meta = {
                "device": bdata.get("device"),
                "arch": bdata.get("arch"),
                "sm_mhz": bdata.get("sm_mhz"),
                "mem_mhz": bdata.get("mem_mhz"),
                "l2_bytes": bdata.get("l2_bytes"),
                "wgp_or_cu": bdata.get("wgp_or_cu"),
            }
            # Check whether timing resolution is coarse on tiny kernels without batching.
            st = bdata["stats"]
            noise_flag = st["cv"] > 0.15
            rec = {
                "ok": True,
                "variant": vid,
                "params": params,
                "dll": str(dll_path),
                "median_us": st["median_us"],
                "iqr_us": st["iqr_us"],
                "p10_us": st["p10_us"],
                "p90_us": st["p90_us"],
                "cv": st["cv"],
                "high_noise": noise_flag,
                "gb_s": st["gb_s"],
                "tflops": st.get("tflops", 0.0),
                "ms_per_window": st["ms_per_window"],
                "passes_per_s": st["passes_per_s"],
                "accuracy": acc,
            }
            cache[ck] = {k: v for k, v in rec.items() if k != "dll"}
            _atomic_write_json(cache_path, cache)
            valid.append(rec)
            flag = " [NOISY]" if noise_flag else ""
            print(f"  [OK]   {vid:38s} med={st['median_us']:7.2f} us  iqr={st['iqr_us']:5.2f}  {st['gb_s']:7.1f} GB/s  {st.get('tflops', 0.0):5.2f} TF  cos={acc['cos']:.6f}{flag}")

        if not valid:
            raise RuntimeError(f"All candidates failed for {full_key}")

        valid.sort(key=lambda r: r["median_us"])
        finalists = valid[: max(1, min(args.top_k, len(valid)))]

        # Always anchor Phase 2 ABBA on incumbent (if present) or the known baseline default
        # to eliminate winner's-curse selection bias from a lucky screening sample!
        base_vid = _variant_id(op, dt_str, DEFAULT_BASELINE_PARAMS[op])
        base_matches = [r for r in valid if r["variant"] == base_vid]
        inc = incumbents.get(f"{op_q}|{dtypes_key}|{shape_key}|{attrs_key}")
        inc_rec = None
        if inc:
            inc_matches = [r for r in valid if r["variant"] == inc.get("winner_variant")]
            if inc_matches:
                inc_rec = inc_matches[0]
        anchor = inc_rec or (base_matches[0] if base_matches else finalists[0])
        if anchor not in finalists:
            finalists.append(anchor)
        champion = anchor
        abba_log: List[Dict[str, Any]] = []

        for chal in finalists:
            if chal["variant"] == champion["variant"]:
                continue
            cmd = [
                str(bench_exe),
                "--dll-a", champion["dll"],
                "--dll-b", chal["dll"],
                "--op", op, "--dtype", dt_str, "--arch", args.arch,
                "--rows", str(rows), "--cols", str(cols), "--eps", str(eps),
                "--warmup", str(args.warmup), "--reps", str(args.reps),
                "--batch", str(spec_batch), "--l2-flush-mb", str(spec_flush),
                "--power-label", args.power_label, "--json",
            ]
            if n_dim > 0:
                cmd.extend(["--n-dim", str(n_dim)])
            if spec_graph:
                cmd.append("--hip-graph")
            adata, aerr = _run_bench(cmd, args.timeout_s)
            if aerr or adata is None:
                abba_log.append({"a": champion["variant"], "b": chal["variant"], "error": aerr})
                continue
            gain = float(adata["b_vs_a_rel_gain"])
            a_med = float(adata["a_median_us"])
            b_med = float(adata["b_median_us"])
            iqr_margin = 0.25 * (float(adata["a_max_iqr_us"]) + float(adata["b_max_iqr_us"]))
            promoted = (gain >= args.min_gain) and (b_med + iqr_margin < a_med)
            abba_log.append({
                "a": champion["variant"],
                "b": chal["variant"],
                "a_median_us": a_med,
                "b_median_us": b_med,
                "b_vs_a_rel_gain": round(gain, 5),
                "iqr_guard_us": round(iqr_margin, 4),
                "promoted": promoted,
            })
            print(f"  [ABBA] {champion['variant']} ({a_med:.2f}us) vs {chal['variant']} ({b_med:.2f}us)  gain={gain*100:+.2f}%  promoted={promoted}")
            if promoted:
                champion = chal

        print(f"  >>> WINNER: {champion['variant']}  params={champion['params']}  med={champion['median_us']:.2f} us  {champion['gb_s']:.1f} GB/s  {champion.get('tflops', 0.0):.2f} TF")

        results_entries.append({
            "op": op_q,
            "domain": "core",
            "op_name": schema_op,
            "since_version": 1,
            "factory": op,
            "dtype": dt_str,
            "in_dtypes": in_dtypes,
            "out_dtypes": out_dtypes,
            "dtypes_key": dtypes_key,
            "shape_key": shape_key,
            "attrs_key": attrs_key,
            "winner_variant": champion["variant"],
            "params": champion["params"],
            "backend": "flydsl",
            "median_us": champion["median_us"],
            "iqr_us": champion["iqr_us"],
            "cv": champion["cv"],
            "high_noise": champion["high_noise"],
            "ms_per_window": champion["ms_per_window"],
            "passes_per_s": champion["passes_per_s"],
            "gb_s": champion["gb_s"],
            "tflops": champion.get("tflops", 0.0),
            "max_abs_err": champion["accuracy"]["max_abs"],
            "cosine_sim": champion["accuracy"]["cos"],
            "bench_mode": {
                "batch": spec_batch,
                "l2_flush_mb": spec_flush,
                "hip_graph": spec_graph,
            },
            "abba_checks": abba_log,
            "candidates_valid": len(valid),
            "candidates_rejected": len(rejected),
        })

    # Sort deterministically for clean git diffs.
    results_entries.sort(key=lambda e: (e["op"], e.get("factory", e["op_name"]), e["dtypes_key"], e["shape_key"], e["attrs_key"]))

    dispatch_doc = {
        "schema_version": 1,
        "arch": args.arch,
        "device_meta": device_meta,
        "power_limit": args.power_label,
        "rocm_version": "7.2",
        "flydsl_commit": flydsl_commit,
        "flydsl_version": flydsl.__version__,
        "kernel_source_sha256": src_sha,
        "bench_config": {
            "warmup": args.warmup,
            "reps": args.reps,
            "batch": args.batch,
            "l2_flush_mb": args.l2_flush_mb,
            "hip_graph": args.hip_graph,
            "top_k": args.top_k,
            "min_gain": args.min_gain,
        },
        "summary": {
            "total_tested": total_tested,
            "total_rejected": total_rejected,
            "generated_at_unix": int(time.time()),
        },
        "entries": results_entries,
    }
    _atomic_write_json(out_path, dispatch_doc)
    print(f"\n[AUTOTUNE DONE] wrote {out_path} ({len(results_entries)} entries, tested={total_tested}, rejected={total_rejected})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
