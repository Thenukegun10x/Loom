#!/usr/bin/env python3
"""Full-stack, model-agnostic FlyDSL autotuner for Loom (dispatch_v2.json).

Safety & design properties:
  1. Strict one-way dataflow: writes tuning/<arch>/dispatch_v2.json atomically;
     never mutates manifest.json or build/windows-release/aot/, and CMake never
     triggers tuning.
  2. Model-agnostic workloads: extracts shapes & quant modes from any .loom/.vloom
     (via loom_inspect --tensors), HuggingFace config.json, saved JSON profile,
     or generic presets (default, small, dense-7b).
  3. Direct manifest kernel-ID keying: tunes every tunable entry in
     kernels/flydsl/manifest.json independently (v1, INT4 W4A8, MoE, INT8 W8A8,
     NVFP4/INT8 Inkling MoE GEMV, Markov chain, split-K decode attention) with
     per-file SHA256 drift tracking.
  4. Cold-cache measurement: ring buffer rotation (> 64 MB MALL) where applicable
     and 128 MB L2/MALL flush fallback when ring == 1.
  5. CPU accuracy gate on every workload BEFORE any candidate enters ranking.
  6. Weighted multi-shape scoring across all extracted shapes for each kernel ID.
  7. Same-session ABBA confirmation on the dominant workload (interleaved A1/B1/B2/A2
     fallback when launch specs differ, e.g., Markov persistent_ctas) with IQR
     hysteresis against incumbent / manifest default.
  8. Per-candidate isolation, hard timeouts, and resumable per-file-SHA256 cache.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from autotune_specs import (  # noqa: E402
    FACTORY_SOURCE_FILE,
    PRESETS,
    build_spec_and_checker,
    detect_toolchain,
    extract_profile,
    search_space_for_entry,
    workloads_for_entry,
)


_FAMILY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "v1": ("copy", "add", "mul", "silu_mul", "rmsnorm", "linear", "linear_wmma"),
    "i4": (
        "linear_i4_w4a8_gemv",
        "linear_i4_w4a8_qkv",
        "linear_i4_w4a8_gu_silu",
        "linear_i4_w4a8_gu_silu_q8",
    ),
    "moe": ("moe_i4_w4a8_gu_silu_q8", "moe_i4_w4a8_down"),
    "i8": (
        "linear_i8_w8a8_gemv",
        "linear_i8_w8a8_smallk",
        "linear_i8_w8a8_qkv",
        "linear_i8_w8a8_gu_silu",
        "markov_i8_w8a8_argmax_part",
    ),
    "markov": ("markov_i8_w8a8_argmax_part",),
    "attn": ("loom_decode_splitk", "loom_decode_i8_splitk"),
    "nvfp4": ("nvfp4_moe_w13_silu", "nvfp4_moe_w2"),
    "inkling": ("inkling_moe_i8_w13_silu", "inkling_moe_i8_w2_reduce"),
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _param_key(params: Dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True)


def _variant_tag(fac: str, dt: str, params: Dict[str, Any]) -> str:
    ph = _sha256_text(_param_key(params))[:10]
    return f"{fac}_{dt}_{ph}"


def _build_dll(
    core_kernels_mod: Any,
    fac: str,
    dt_str: str,
    params: Dict[str, Any],
    arch: str,
    cand_dir: Path,
    tc: Dict[str, str],
    timeout_s: int,
) -> Tuple[Optional[Path], Optional[str]]:
    import flydsl.compiler as flyc

    cand_dir.mkdir(parents=True, exist_ok=True)
    cid = _variant_tag(fac, dt_str, params)
    dll_path = cand_dir / f"{cid}.dll"
    obj_path = cand_dir / f"{cid}.obj"
    shim_c = cand_dir / f"{cid}_shim.c"
    shim_obj = cand_dir / f"{cid}_shim.obj"
    sym = f"loom_cand_{cid}_{arch}"

    if dll_path.is_file():
        return dll_path, None

    if not tc.get("vcvars") or not Path(tc["vcvars"]).is_file():
        return None, "missing_vcvars64_bat"
    if not tc.get("hip_lib") or not Path(tc["hip_lib"]).is_dir():
        return None, "missing_rocm_hip_lib"

    if not obj_path.is_file():
        try:
            factory = core_kernels_mod.FACTORIES[fac]
            launcher, sample_args_fn = factory(dt_str, **params)
            compiled = flyc.compile(launcher, *sample_args_fn())
            compiled.export_to_c(file_path=cand_dir, file_name=cid, function_prefix=sym)
        except Exception as e:
            return None, f"flydsl_compile_failed:{type(e).__name__}:{str(e)[:240]}"

    shim_code = f"""#include "{cid}.h"
__declspec(dllexport) int32_t loom_cand_init(void) {{ return {sym}__module_init(); }}
__declspec(dllexport) int32_t loom_cand_load(int32_t dev) {{ return {sym}__module_load(dev); }}
__declspec(dllexport) int32_t loom_cand_unload(void) {{ return {sym}__module_unload(); }}
__declspec(dllexport) int32_t loom_cand_entry(void **args) {{ return {sym}(args); }}
"""
    shim_c.write_text(shim_code, encoding="utf-8")

    link_bat = cand_dir / "link.bat"
    link_bat.write_text(
        "@echo off\r\n"
        f'call "{tc["vcvars"]}" >nul || exit /b 1\r\n'
        f'"{tc["clang_cl"]}" /nologo /c /MD /O2 /std:c11 /I"{cand_dir}" "{shim_c}" /Fo"{shim_obj}" || exit /b 1\r\n'
        f'"{tc["clang_cl"]}" /nologo /LD "{obj_path}" "{shim_obj}" amdhip64.lib msvcrt.lib '
        f'/Fe"{dll_path}" /link /LIBPATH:"{tc["hip_lib"]}" || exit /b 1\r\n',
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
        tail = (res.stderr or res.stdout or "").strip()[-320:]
        return None, f"bench_rc_{res.returncode}:{tail}"
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None, "empty_bench_stdout"
    line = lines[-1]
    try:
        return json.loads(line), None
    except Exception as e:
        return None, f"bad_json:{e}:{line[:200]}"


def _default_params_for_entry(entry: Dict[str, Any], core_kernels_mod: Optional[Any]) -> Dict[str, Any]:
    if isinstance(entry.get("params"), dict) and entry["params"]:
        return dict(entry["params"])
    if core_kernels_mod is None:
        return {}
    fac_fn = core_kernels_mod.FACTORIES.get(entry["factory"])
    if fac_fn is None:
        return {}
    sig = inspect.signature(fac_fn)
    out: Dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if name in ("dtype_str", "dtype"):
            continue
        if param.default is not inspect.Parameter.empty and isinstance(param.default, (int, float, bool, str)):
            out[name] = param.default
    return out


def _effective_flush_mb(wl: Dict[str, Any], spec: Dict[str, Any]) -> int:
    if "l2_flush_mb" in wl:
        return int(wl["l2_flush_mb"])
    max_ring = max((int(b.get("ring", 1)) for b in spec.get("buffers", [])), default=1)
    if wl.get("use_ring") and max_ring > 1:
        return 0
    return 128


def _spec_output_paths(spec: Dict[str, Any]) -> List[Path]:
    return [Path(o["file"]) for o in spec.get("outputs", []) if o.get("file")]


def _expand_family_filter(raw: str) -> set[str]:
    out: set[str] = set()
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        if t in _FAMILY_ALIASES:
            out.update(_FAMILY_ALIASES[t])
        else:
            out.add(t)
    return out


def _filter_entries(
    manifest_entries: List[Dict[str, Any]],
    ids_filter: set[str],
    fam_filter: set[str],
    ops_filter: set[str],
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for e in manifest_entries:
        fac = e.get("factory", "")
        if fac not in FACTORY_SOURCE_FILE:
            continue
        if ids_filter and e["id"] not in ids_filter:
            continue
        if fam_filter and fac not in fam_filter:
            continue
        if ops_filter and (fac not in ops_filter and e.get("op_name", "") not in ops_filter):
            continue
        if not search_space_for_entry(e):
            continue
        selected.append(e)
    return selected


def _cap_candidates(cands: List[Dict[str, Any]], max_cands: int, anchor: Dict[str, Any], incumbent: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if max_cands <= 0 or len(cands) <= max_cands:
        return cands
    keep: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for p in ([anchor] + ([incumbent] if incumbent else []) + cands):
        k = _param_key(p)
        if k not in seen:
            seen.add(k)
            keep.append(p)
        if len(keep) >= max_cands:
            break
    return keep


def _profile_summary(prof: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": prof.get("name"),
        "sources": prof.get("sources", []),
        "hidden_size": prof.get("hidden_size"),
        "intermediate_size": prof.get("intermediate_size"),
        "moe_intermediate_size": prof.get("moe_intermediate_size"),
        "num_experts": prof.get("num_experts"),
        "top_k": prof.get("top_k"),
        "num_heads": prof.get("num_heads"),
        "num_kv_heads": prof.get("num_kv_heads"),
        "head_dim": prof.get("head_dim"),
        "vocab_size": prof.get("vocab_size"),
        "draft_block_size": prof.get("draft_block_size"),
        "verify_m": prof.get("verify_m"),
        "markov_rank": prof.get("markov_rank"),
        "i4_modes": prof.get("i4_modes", []),
        "kv_lens": prof.get("kv_lens", []),
        "n_i4_linear": len(prof.get("i4_linear_shapes", [])),
        "n_i8_linear": len(prof.get("i8_linear_shapes", [])),
        "n_moe": len(prof.get("moe_shapes", [])),
        "n_bf16_linear": len(prof.get("bf16_linear_shapes", [])),
        "n_bf16_wmma": len(prof.get("bf16_wmma_shapes", [])),
    }


def _interleaved_abba(
    bench_exe: Path,
    arch: str,
    power_label: str,
    dll_a: Path,
    spec_a: Path,
    dll_b: Path,
    spec_b: Path,
    batch: int,
    warmup: int,
    reps: int,
    flush_mb: int,
    hip_graph: bool,
    timeout_s: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    def _one(dll: Path, sp: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        cmd = [
            str(bench_exe), "--spec", str(sp), "--dll", str(dll),
            "--arch", arch, "--warmup", str(warmup), "--reps", str(reps),
            "--batch", str(batch), "--l2-flush-mb", str(flush_mb),
            "--power-label", power_label, "--json",
        ]
        if hip_graph:
            cmd.append("--hip-graph")
        return _run_bench(cmd, timeout_s)

    if spec_a == spec_b:
        cmd = [
            str(bench_exe), "--spec", str(spec_a),
            "--dll-a", str(dll_a), "--dll-b", str(dll_b),
            "--arch", arch, "--warmup", str(warmup), "--reps", str(reps),
            "--batch", str(batch), "--l2-flush-mb", str(flush_mb),
            "--power-label", power_label, "--json",
        ]
        if hip_graph:
            cmd.append("--hip-graph")
        return _run_bench(cmd, timeout_s)

    # Distinct launch specs (e.g., Markov persistent_ctas 256 vs 512): run interleaved A1, B1, B2, A2.
    runs = []
    for dll, sp in ((dll_a, spec_a), (dll_b, spec_b), (dll_b, spec_b), (dll_a, spec_a)):
        data, err = _one(dll, sp)
        if err or data is None:
            return None, err or "interleaved_abba_failed"
        runs.append(data["stats"])
    a1, b1, b2, a2 = runs
    a_med = 0.5 * (float(a1["median_us"]) + float(a2["median_us"]))
    b_med = 0.5 * (float(b1["median_us"]) + float(b2["median_us"]))
    a_iqr = max(float(a1["iqr_us"]), float(a2["iqr_us"]))
    b_iqr = max(float(b1["iqr_us"]), float(b2["iqr_us"]))
    rel_gain = ((a_med - b_med) / a_med) if a_med > 0.0 else 0.0
    return {
        "mode": "abba_interleaved",
        "a1": a1, "b1": b1, "b2": b2, "a2": a2,
        "a_median_us": a_med, "b_median_us": b_med,
        "a_max_iqr_us": a_iqr, "b_max_iqr_us": b_iqr,
        "b_vs_a_rel_gain": rel_gain,
    }, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-stack model-agnostic Loom FlyDSL autotuner")
    parser.add_argument("--arch", default="gfx1201")
    parser.add_argument("--bench-exe", type=Path, default=Path("build/windows-release/loom_bench.exe"))
    parser.add_argument("--inspect-exe", type=Path, default=Path("build/windows-release/loom_inspect.exe"))
    parser.add_argument("--manifest", type=Path, default=Path("kernels/flydsl/manifest.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("build/autotune"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--model", type=Path, action="append", default=[], help="Repeatable .loom/.vloom or HF config.json/dir")
    parser.add_argument("--profile", type=Path, default=None, help="Load saved JSON workload profile")
    parser.add_argument("--save-profile", type=Path, default=None, help="Write extracted workload profile JSON")
    parser.add_argument("--preset", default="default", choices=sorted(PRESETS.keys()))
    parser.add_argument("--families", default="", help="Comma-separated families/aliases (v1,i4,moe,i8,markov,attn,nvfp4,inkling or factory names)")
    parser.add_argument("--ids", default="", help="Comma-separated manifest kernel IDs")
    parser.add_argument("--ops", default="", help="Backward-compat comma-separated op/factory filter")
    parser.add_argument("--dry-run", action="store_true", help="Extract profile and print tuning plan without compiling/running GPU")
    parser.add_argument("--max-cands", type=int, default=0, help="Optional cap on candidates per kernel ID (0 = all)")
    parser.add_argument("--target-ring-mb", type=int, default=192)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--power-label", default="n/a")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    repo_root = SCRIPT_DIR.parent
    kernels_dir = repo_root / "kernels" / "flydsl"
    manifest_path = args.manifest if args.manifest.is_absolute() else (repo_root / args.manifest)
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    manifest_entries = json.loads(manifest_path.read_text(encoding="utf-8")).get("kernels", [])

    inspect_exe = args.inspect_exe.resolve()
    if args.profile:
        prof = json.loads(args.profile.read_text(encoding="utf-8"))
    else:
        prof = extract_profile(args.model, preset=args.preset, loom_inspect_exe=inspect_exe if inspect_exe.is_file() else None)
    if args.save_profile:
        _atomic_write_json(args.save_profile, prof)

    ids_filter = {s.strip() for s in args.ids.split(",") if s.strip()}
    fam_filter = _expand_family_filter(args.families)
    ops_filter = {s.strip() for s in args.ops.split(",") if s.strip()}
    selected = _filter_entries(manifest_entries, ids_filter, fam_filter, ops_filter)

    out_path = args.out or Path(f"tuning/{args.arch}/dispatch_v2.json")
    print(f"[PROFILE] name={prof.get('name')} H={prof.get('hidden_size')} I={prof.get('intermediate_size')} "
          f"MoE={prof.get('num_experts')}x{prof.get('moe_intermediate_size')}(top{prof.get('top_k')}) "
          f"HQ={prof.get('num_heads')} HKV={prof.get('num_kv_heads')} D={prof.get('head_dim')} "
          f"V={prof.get('vocab_size')} block={prof.get('draft_block_size')} i4_modes={prof.get('i4_modes')}")

    if args.dry_run:
        total_cands = 0
        total_wl = 0
        print(f"[DRY-RUN] {len(selected)} tunable manifest kernels -> {out_path}")
        for e in selected:
            wls = workloads_for_entry(e, prof)
            if not wls:
                print(f"  [SKIP-NO-WL] {e['id']:44s} fac={e['factory']}")
                continue
            anchor = dict(e.get("params") or {})
            cands = _cap_candidates(search_space_for_entry(e), args.max_cands, anchor, None)
            total_cands += len(cands)
            total_wl += len(wls)
            wl_s = ", ".join(f"{w['label']}(w={w.get('weight', 1.0):g})" for w in wls)
            print(f"  [PLAN]       {e['id']:44s} cands={len(cands):2d}  wls={len(wls):2d}  [{wl_s}]")
        print(f"[DRY-RUN DONE] active_kernels={sum(1 for e in selected if workloads_for_entry(e, prof))} total_cands={total_cands} total_workloads={total_wl}")
        return 0

    bench_exe = args.bench_exe.resolve()
    if not bench_exe.is_file():
        print(f"ERROR: loom_bench not found: {bench_exe}", file=sys.stderr)
        return 1

    tc = detect_toolchain()
    os.environ["FLYDSL_GPU_ARCH"] = args.arch
    if tc.get("rocm_path"):
        os.environ.setdefault("ROCM_PATH", tc["rocm_path"])
        llvm_bin = str(Path(tc["rocm_path"]) / "lib" / "llvm" / "bin")
        rocm_bin = str(Path(tc["rocm_path"]) / "bin")
        cur_path = os.environ.get("PATH", "")
        prefixes = [p for p in (llvm_bin, rocm_bin) if Path(p).is_dir() and p not in cur_path]
        if prefixes:
            os.environ["PATH"] = ";".join(prefixes) + ";" + cur_path

    sys.path.insert(0, str(kernels_dir))
    import core_v1_kernels
    import flydsl

    file_hashes: Dict[str, str] = {}
    for py_name in sorted(set(FACTORY_SOURCE_FILE.values())):
        py_path = kernels_dir / py_name
        if py_path.is_file():
            file_hashes[py_name] = _sha256_file(py_path)

    work_dir = args.work_dir.resolve() / args.arch
    cache_path = work_dir / "cache_v2.json"
    cache: Dict[str, Any] = {}
    if (not args.no_cache) and cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    prev_overrides: Dict[str, Dict[str, Any]] = {}
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if int(prev.get("schema_version", 1)) == 2:
                prev_overrides = dict(prev.get("manifest_overrides", {}))
        except Exception:
            prev_overrides = {}

    is_filtered = bool(ids_filter or fam_filter or ops_filter)
    manifest_overrides: Dict[str, Dict[str, Any]] = dict(prev_overrides) if is_filtered else {}
    helper_dlls: Dict[str, Path] = {}

    def _ensure_helpers(needed: List[Tuple[str, str, Dict[str, Any]]]) -> Optional[str]:
        for hfac, hdt, hparams in needed:
            if hfac in helper_dlls and helper_dlls[hfac].is_file():
                continue
            hsrc = FACTORY_SOURCE_FILE.get(hfac, "core_v1_kernels.py")
            hsha = file_hashes.get(hsrc, "00000000")[:8]
            hdir = work_dir / "helpers" / f"{_variant_tag(hfac, hdt, hparams)}_{hsha}"
            hdll, herr = _build_dll(core_v1_kernels, hfac, hdt, hparams, args.arch, hdir, tc, args.timeout_s)
            if herr or hdll is None:
                return f"helper_build_failed({hfac}):{herr}"
            helper_dlls[hfac] = hdll
        return None

    device_meta: Dict[str, Any] = {}
    total_tested = 0
    total_rejected = 0
    total_promoted = 0
    total_tuned = 0

    for entry in selected:
        kid = entry["id"]
        fac = entry["factory"]
        dt_str = entry["dtype"]
        src_file = FACTORY_SOURCE_FILE[fac]
        src_sha = file_hashes.get(src_file, "unknown")
        wls = workloads_for_entry(entry, prof)
        if not wls:
            print(f"\n=== Skipping {kid} (no matching workload in profile) ===")
            continue

        default_params = _default_params_for_entry(entry, core_v1_kernels)
        raw_cands = search_space_for_entry(entry)
        inc_ov = prev_overrides.get(kid)
        inc_params = inc_ov.get("params") if isinstance(inc_ov, dict) and isinstance(inc_ov.get("params"), dict) else None
        # Ensure manifest default & incumbent are both present in search space.
        merged_cands: List[Dict[str, Any]] = []
        seen_p: set[str] = set()
        for p in ([default_params] + ([inc_params] if inc_params else []) + raw_cands):
            pk = _param_key(p)
            if pk not in seen_p:
                seen_p.add(pk)
                merged_cands.append(dict(p))
        cands = _cap_candidates(merged_cands, args.max_cands, default_params, inc_params)

        print(f"\n=== Tuning {kid} (fac={fac}, dt={dt_str}, src={src_file}#{src_sha[:8]}, cands={len(cands)}, wls={len(wls)}) ===")
        wl_dirs: List[Path] = []
        for wi, wl in enumerate(wls):
            wl_slug = _sha256_text(json.dumps(wl, sort_keys=True))[:8]
            gdir = work_dir / "golden" / f"{fac}_{dt_str}_{wl_slug}"
            gdir.mkdir(parents=True, exist_ok=True)
            # Clear anchor-relative outputs if source file hash changed.
            sha_marker = gdir / "anchor_sha.txt"
            if not sha_marker.is_file() or sha_marker.read_text(encoding="utf-8").strip() != src_sha:
                for stale in ("anchor_out_gu.bin", "anchor_out_dn.bin", "ref_oxs.bin"):
                    sp = gdir / stale
                    if sp.is_file():
                        sp.unlink()
                sha_marker.write_text(src_sha, encoding="utf-8")
            wl_dirs.append(gdir)

        valid: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for ci, params in enumerate(cands):
            total_tested += 1
            vid = _variant_tag(fac, dt_str, params)
            cdir = work_dir / "cands" / f"{vid}_{src_sha[:8]}"
            dll_path, berr = _build_dll(core_kernels_mod=core_v1_kernels, fac=fac, dt_str=dt_str, params=params, arch=args.arch, cand_dir=cdir, tc=tc, timeout_s=args.timeout_s)
            if berr or dll_path is None:
                total_rejected += 1
                rejected.append({"variant": vid, "params": params, "reason": berr})
                print(f"  [SKIP] {vid} {params}: {berr}")
                continue

            wl_records: List[Dict[str, Any]] = []
            cand_ok = True
            fail_reason = ""
            total_w = 0.0
            weighted_sum = 0.0
            all_cached = True

            for wi, wl in enumerate(wls):
                gdir = wl_dirs[wi]
                odir = cdir / f"out_wl{wi}"
                # First call may request helper DLLs before helper_dlls is populated.
                spec, chk_fn, helpers_needed = build_spec_and_checker(
                    entry, wl, gdir, odir, helper_dlls, target_ring_mb=args.target_ring_mb, cand_params=params,
                )
                if helpers_needed:
                    herr = _ensure_helpers(helpers_needed)
                    if herr:
                        cand_ok = False
                        fail_reason = herr
                        break
                    spec, chk_fn, _ = build_spec_and_checker(
                        entry, wl, gdir, odir, helper_dlls, target_ring_mb=args.target_ring_mb, cand_params=params,
                    )

                flush_mb = _effective_flush_mb(wl, spec)
                batch = int(wl.get("batch", 1))
                hip_graph = bool(wl.get("hip_graph", False))
                spec_path = cdir / f"spec_wl{wi}.json"
                _atomic_write_json(spec_path, spec)

                ck = _sha256_text(json.dumps({
                    "v": 2, "arch": args.arch, "fac": fac, "dt": dt_str, "params": params,
                    "src_sha": src_sha, "flydsl": flydsl.__version__,
                    "wl": wl, "flush_mb": flush_mb, "batch": batch, "hip_graph": hip_graph,
                    "ring_mb": args.target_ring_mb, "reps": args.reps, "warmup": args.warmup,
                }, sort_keys=True))

                if (not args.no_cache) and ck in cache and cache[ck].get("ok"):
                    rec = dict(cache[ck])
                    rec["spec_path"] = str(spec_path)
                    rec["flush_mb"] = flush_mb
                    rec["batch"] = batch
                    rec["hip_graph"] = hip_graph
                    rec["weight"] = float(wl.get("weight", 1.0))
                    rec["label"] = wl["label"]
                else:
                    all_cached = False
                    cmd = [
                        str(bench_exe), "--spec", str(spec_path), "--dll", str(dll_path),
                        "--arch", args.arch, "--warmup", str(args.warmup), "--reps", str(args.reps),
                        "--batch", str(batch), "--l2-flush-mb", str(flush_mb),
                        "--power-label", args.power_label, "--json",
                    ]
                    if hip_graph:
                        cmd.append("--hip-graph")
                    bdata, rerr = _run_bench(cmd, args.timeout_s)
                    if rerr or bdata is None:
                        cand_ok = False
                        fail_reason = f"wl{wi}:{rerr}"
                        break
                    acc_ok, acc = chk_fn(_spec_output_paths(spec))
                    if not acc_ok:
                        cand_ok = False
                        fail_reason = f"wl{wi}:bad_acc:{acc}"
                        break
                    device_meta = {
                        "device": bdata.get("device"),
                        "arch": bdata.get("arch"),
                        "sm_mhz": bdata.get("sm_mhz"),
                        "mem_mhz": bdata.get("mem_mhz"),
                        "l2_bytes": bdata.get("l2_bytes"),
                        "wgp_or_cu": bdata.get("wgp_or_cu"),
                    }
                    st = bdata["stats"]
                    rec = {
                        "ok": True,
                        "label": wl["label"],
                        "weight": float(wl.get("weight", 1.0)),
                        "median_us": float(st["median_us"]),
                        "iqr_us": float(st["iqr_us"]),
                        "p10_us": float(st["p10_us"]),
                        "p90_us": float(st["p90_us"]),
                        "cv": float(st["cv"]),
                        "high_noise": float(st["cv"]) > 0.15,
                        "gb_s": float(st["gb_s"]),
                        "tflops": float(st.get("tflops", 0.0)),
                        "accuracy": acc,
                        "spec_path": str(spec_path),
                        "flush_mb": flush_mb,
                        "batch": batch,
                        "hip_graph": hip_graph,
                    }
                    cache[ck] = {k: v for k, v in rec.items() if k != "spec_path"}
                    _atomic_write_json(cache_path, cache)

                w = float(wl.get("weight", 1.0))
                total_w += w
                weighted_sum += w * rec["median_us"]
                wl_records.append(rec)

            if not cand_ok:
                total_rejected += 1
                rejected.append({"variant": vid, "params": params, "reason": fail_reason})
                print(f"  [FAIL] {vid} {params}: {fail_reason}")
                continue

            w_us = weighted_sum / max(total_w, 1e-9)
            cand_rec = {
                "variant": vid,
                "params": params,
                "dll": str(dll_path),
                "weighted_us": w_us,
                "workloads": wl_records,
                "min_cos": min(float(r["accuracy"].get("cos", 1.0)) for r in wl_records),
                "max_abs": max(float(r["accuracy"].get("max_abs", 0.0)) for r in wl_records),
            }
            valid.append(cand_rec)
            dom_r = max(wl_records, key=lambda r: r["weight"] * r["median_us"])
            tag = "CACHE" if all_cached else "OK   "
            print(f"  [{tag}] w_us={w_us:7.2f}  dom({dom_r['label']})={dom_r['median_us']:7.2f}us {dom_r['gb_s']:6.1f}GB/s  cos={cand_rec['min_cos']:.6f}  {params}")

        if not valid:
            print(f"  [ERROR] All candidates failed for {kid}; keeping manifest default.")
            continue

        total_tuned += 1
        valid.sort(key=lambda r: r["weighted_us"])
        def_key = _param_key(default_params)
        def_matches = [r for r in valid if _param_key(r["params"]) == def_key]
        def_rec = def_matches[0] if def_matches else None
        inc_rec = None
        if inc_params:
            ik = _param_key(inc_params)
            im = [r for r in valid if _param_key(r["params"]) == ik]
            if im:
                inc_rec = im[0]

        anchor = inc_rec or def_rec or valid[0]
        finalists = list(valid[: max(1, min(args.top_k, len(valid)))])
        for must in (anchor, def_rec):
            if must is not None and all(_param_key(f["params"]) != _param_key(must["params"]) for f in finalists):
                finalists.append(must)

        # Dominant workload = highest weighted anchor time.
        dom_idx = max(range(len(wls)), key=lambda i: anchor["workloads"][i]["weight"] * anchor["workloads"][i]["median_us"])
        champion = anchor
        abba_log: List[Dict[str, Any]] = []

        for chal in finalists:
            if _param_key(chal["params"]) == _param_key(champion["params"]):
                continue
            aw = champion["workloads"][dom_idx]
            bw = chal["workloads"][dom_idx]
            adata, aerr = _interleaved_abba(
                bench_exe, args.arch, args.power_label,
                Path(champion["dll"]), Path(aw["spec_path"]),
                Path(chal["dll"]), Path(bw["spec_path"]),
                batch=int(aw["batch"]), warmup=args.warmup, reps=args.reps,
                flush_mb=int(aw["flush_mb"]), hip_graph=bool(aw["hip_graph"]),
                timeout_s=args.timeout_s,
            )
            if aerr or adata is None:
                abba_log.append({"a": champion["params"], "b": chal["params"], "error": aerr})
                continue
            gain = float(adata["b_vs_a_rel_gain"])
            a_med = float(adata["a_median_us"])
            b_med = float(adata["b_median_us"])
            iqr_guard = 0.25 * (float(adata["a_max_iqr_us"]) + float(adata["b_max_iqr_us"]))
            promoted = (gain >= args.min_gain) and (b_med + iqr_guard < a_med)
            abba_log.append({
                "workload": aw["label"],
                "a_params": champion["params"],
                "b_params": chal["params"],
                "a_median_us": round(a_med, 4),
                "b_median_us": round(b_med, 4),
                "b_vs_a_rel_gain": round(gain, 5),
                "iqr_guard_us": round(iqr_guard, 4),
                "promoted": promoted,
            })
            print(f"  [ABBA {aw['label']}] {a_med:.2f}us -> {b_med:.2f}us  gain={gain*100:+.2f}%  guard={iqr_guard:.2f}us  promoted={promoted}  {chal['params']}")
            if promoted:
                champion = chal

        def_w_us = def_rec["weighted_us"] if def_rec else champion["weighted_us"]
        gain_vs_default = ((def_w_us - champion["weighted_us"]) / def_w_us) if def_w_us > 0.0 else 0.0
        promoted_vs_default = _param_key(champion["params"]) != def_key
        if promoted_vs_default:
            total_promoted += 1
        print(f"  >>> WINNER {kid}: {champion['params']}  w_us={champion['weighted_us']:.2f} (default={def_w_us:.2f}, gain={gain_vs_default*100:+.2f}%, promoted={promoted_vs_default})")

        manifest_overrides[kid] = {
            "op": f"{entry['domain']}.{entry['op_name']}@v{entry['since_version']}",
            "factory": fac,
            "dtype": dt_str,
            "source_file": src_file,
            "params": champion["params"],
            "default_params": default_params,
            "promoted_vs_default": promoted_vs_default,
            "gain_vs_default": round(gain_vs_default, 5),
            "weighted_us": round(champion["weighted_us"], 4),
            "default_weighted_us": round(def_w_us, 4),
            "workloads": [
                {
                    "label": r["label"],
                    "weight": r["weight"],
                    "median_us": round(r["median_us"], 4),
                    "iqr_us": round(r["iqr_us"], 4),
                    "cv": round(r["cv"], 5),
                    "gb_s": round(r["gb_s"], 2),
                    "tflops": round(r["tflops"], 3),
                    "flush_mb": r["flush_mb"],
                    "batch": r["batch"],
                    "hip_graph": r["hip_graph"],
                }
                for r in champion["workloads"]
            ],
            "abba_checks": abba_log,
            "accuracy": {"min_cos": champion["min_cos"], "max_abs": champion["max_abs"]},
            "candidates_valid": len(valid),
            "candidates_rejected": len(rejected),
        }

    # Sort deterministically for clean git diffs.
    sorted_overrides = {k: manifest_overrides[k] for k in sorted(manifest_overrides.keys())}
    dispatch_doc = {
        "schema_version": 2,
        "arch": args.arch,
        "device_meta": device_meta,
        "power_limit": args.power_label,
        "toolchain": {
            "rocm_path": tc.get("rocm_path", ""),
            "rocm_version": tc.get("rocm_version", "unknown"),
        },
        "flydsl_version": flydsl.__version__,
        "file_hashes": file_hashes,
        "model_profile_summary": _profile_summary(prof),
        "bench_config": {
            "warmup": args.warmup,
            "reps": args.reps,
            "top_k": args.top_k,
            "min_gain": args.min_gain,
            "target_ring_mb": args.target_ring_mb,
            "max_cands": args.max_cands,
        },
        "summary": {
            "total_kernels_tuned": total_tuned,
            "total_overrides": len(sorted_overrides),
            "total_promoted": total_promoted,
            "total_tested": total_tested,
            "total_rejected": total_rejected,
            "generated_at_unix": int(time.time()),
        },
        "manifest_overrides": sorted_overrides,
    }
    _atomic_write_json(out_path, dispatch_doc)
    print(f"\n[AUTOTUNE v2 DONE] wrote {out_path} (overrides={len(sorted_overrides)}, tuned={total_tuned}, promoted={total_promoted}, tested={total_tested}, rejected={total_rejected})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
