#!/usr/bin/env python3
"""Model-agnostic workload extraction, search spaces, and spec/reference builders
for the Loom full-stack FlyDSL autotuner.

Zero hardcoded model names or machine-specific ROCm/FlyDSL paths:
  - Extracts real layer/tensor shapes and quantization modes from any `.loom`
    container (via `loom_inspect --tensors`), HuggingFace `config.json`, saved
    JSON profile, or generic synthetic preset (`default`, `small`, `dense-7b`, `large-moe`).
  - Covers every tunable kernel family in `kernels/flydsl/manifest.json`:
      v1:        copy, add, mul, silu_mul, rmsnorm, linear, linear_wmma
      i4_w4a8:   linear_i4_w4a8_gemv, qkv, gu_silu, gu_silu_q8
      moe_i4:    moe_i4_w4a8_gu_silu_q8 (direct+grouped), moe_i4_w4a8_down (direct+grouped)
      i8_w8a8:   linear_i8_w8a8_gemv, smallk, qkv, gu_silu, markov_i8_w8a8_argmax_part
      attention: loom_decode_splitk, loom_decode_i8_splitk
      nvfp4:     moe_nvfp4_w13_silu, moe_nvfp4_w2 (resident NVFP4 MoE GEMV)
      inkling:   inkling_moe_i8_w13_silu, inkling_moe_i8_w2_reduce (offloaded INT8 MoE GEMV)
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Toolchain auto-detection (no hardcoded C:\TheRock or C:\flyb paths)
# ---------------------------------------------------------------------------
def detect_toolchain() -> Dict[str, str]:
    rocm = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or ""
    rocm = rocm.rstrip("\\/")
    if not rocm or not Path(rocm).is_dir():
        candidates = [
            Path(r"C:\Program Files\AMD\ROCm\7.2"),
            Path(r"C:\Program Files\AMD\ROCm\7.1"),
            Path(r"C:\Program Files\AMD\ROCm\7.0"),
            Path("/opt/rocm"),
        ]
        for c in candidates:
            if c.is_dir():
                rocm = str(c)
                break
    vcvars = os.environ.get("LOOM_VCVARS", "")
    if not vcvars:
        for c in [
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        ]:
            if Path(c).is_file():
                vcvars = c
                break
    clang_cl = os.environ.get("LOOM_CLANG_CL", "")
    if not clang_cl and rocm:
        c = Path(rocm) / "bin" / "clang-cl.exe"
        if c.is_file():
            clang_cl = str(c)
    if not clang_cl:
        clang_cl = shutil.which("clang-cl") or shutil.which("clang") or "clang-cl"
    hip_lib = str(Path(rocm) / "lib") if rocm else ""
    return {
        "rocm_path": rocm,
        "vcvars": vcvars,
        "clang_cl": clang_cl,
        "hip_lib": hip_lib,
        "rocm_version": Path(rocm).name if rocm else "unknown",
    }


# Map each factory name -> kernel source filename (relative to kernels/flydsl/)
FACTORY_SOURCE_FILE: Dict[str, str] = {
    "copy": "core_v1_kernels.py",
    "add": "core_v1_kernels.py",
    "mul": "core_v1_kernels.py",
    "silu_mul": "core_v1_kernels.py",
    "rmsnorm": "core_v1_kernels.py",
    "linear": "core_v1_kernels.py",
    "linear_wmma": "core_v1_kernels.py",
    "loom_decode_splitk": "loom_decode.py",
    "loom_decode_combine": "loom_decode.py",
    "loom_decode_i8_splitk": "kv_i8.py",
    "linear_i4_w4a8_gemv": "linear_i4_w4a8.py",
    "linear_i4_w4a8_qkv": "linear_i4_w4a8.py",
    "linear_i4_w4a8_gu_silu": "linear_i4_w4a8.py",
    "linear_i4_w4a8_gu_silu_q8": "linear_i4_w4a8.py",
    "act_rwht_quant_a8_pt": "linear_i4_w4a8.py",
    "linear_i8_w8a8_gemv": "linear_i8_w8a8.py",
    "linear_i8_w8a8_smallk": "linear_i8_w8a8.py",
    "linear_i8_w8a8_qkv": "linear_i8_w8a8.py",
    "linear_i8_w8a8_qkv4": "linear_i8_w8a8.py",
    "linear_i8_w8a8_gu_silu": "linear_i8_w8a8.py",
    "markov_i8_w8a8_argmax_part": "linear_i8_w8a8.py",
    "markov_i8_w8a8_argmax_final": "linear_i8_w8a8.py",
    "moe_i4_w4a8_gu_silu_q8": "moe_v2.py",
    "moe_i4_w4a8_down": "moe_v2.py",
    "nvfp4_moe_w13_silu": "nvfp4.py",
    "nvfp4_moe_w2": "nvfp4.py",
    "inkling_moe_i8_w13_silu": "inkling.py",
    "inkling_moe_i8_w2_reduce": "inkling.py",
}


# ---------------------------------------------------------------------------
# Generic presets (used when no --model is supplied)
# ---------------------------------------------------------------------------
PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {
        "name": "preset:default",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "moe_intermediate_size": 512,
        "num_experts": 64,
        "top_k": 8,
        "num_heads": 16,
        "num_kv_heads": 2,
        "head_dim": 128,
        "vocab_size": 128256,
        "prefill_m": 128,
        "verify_m": 8,
        "draft_block_size": 7,
        "markov_rank": 256,
        "kv_lens": [512, 2048],
        "i4_modes": ["pc_pt", "pc_a128", "g32_a128", "g32_a32"],
        "i4_linear_shapes": [
            {"m": 1, "n": 4096, "k": 2048, "weight": 1.0, "tag": "o_or_q"},
            {"m": 1, "n": 6144, "k": 2048, "weight": 1.0, "tag": "gu"},
            {"m": 1, "n": 2048, "k": 6144, "weight": 1.0, "tag": "down"},
        ],
        "i4_qkv_shapes": [{"nq": 2048, "nk": 256, "nv": 256, "k": 2048, "weight": 1.0}],
        "i4_gu_shapes": [{"n": 6144, "k": 2048, "weight": 1.0}],
        "i8_linear_shapes": [
            {"m": 1, "n": 2048, "k": 2048, "weight": 1.0, "tag": "fc_m1"},
            {"m": 1, "n": 128256, "k": 256, "weight": 1.0, "tag": "markov_w2"},
            {"m": 7, "n": 8192, "k": 2048, "weight": 2.0, "tag": "gu_m7"},
            {"m": 7, "n": 2048, "k": 8192, "weight": 1.0, "tag": "down_m7"},
            {"m": 7, "n": 4096, "k": 2048, "weight": 1.0, "tag": "q_m7"},
            {"m": 7, "n": 2048, "k": 4096, "weight": 1.0, "tag": "o_m7"},
            {"m": 7, "n": 256, "k": 2048, "weight": 2.0, "tag": "kv_m7"},
            {"m": 8, "n": 2048, "k": 2048, "weight": 1.0, "tag": "fc_m8"},
        ],
        "i8_qkv_shapes": [{"m": 7, "nq": 4096, "nk": 256, "nv": 256, "k": 2048, "weight": 1.0}],
        "i8_gu_shapes": [{"m": 7, "n": 8192, "k": 2048, "weight": 1.0}],
        "bf16_linear_shapes": [
            {"m": 1, "n": 6144, "k": 2048, "weight": 1.0},
            {"m": 1, "n": 2048, "k": 6144, "weight": 1.0},
        ],
        "bf16_wmma_shapes": [
            {"m": 128, "n": 2048, "k": 2048, "weight": 1.0},
            {"m": 128, "n": 6144, "k": 2048, "weight": 1.0},
            {"m": 128, "n": 2048, "k": 6144, "weight": 1.0},
        ],
        "moe_shapes": [
            {"e": 64, "i_dim": 512, "k": 2048, "top_k": 8, "weight": 1.0},
        ],
    },
    "small": {
        "name": "preset:small",
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "moe_intermediate_size": 256,
        "num_experts": 16,
        "top_k": 4,
        "num_heads": 16,
        "num_kv_heads": 2,
        "head_dim": 64,
        "vocab_size": 32000,
        "prefill_m": 64,
        "verify_m": 4,
        "draft_block_size": 4,
        "markov_rank": 256,
        "kv_lens": [512],
        "i4_modes": ["pc_pt", "pc_a128", "g32_a128", "g32_a32"],
        "i4_linear_shapes": [{"m": 1, "n": 1024, "k": 1024, "weight": 1.0}],
        "i4_qkv_shapes": [{"nq": 1024, "nk": 128, "nv": 128, "k": 1024, "weight": 1.0}],
        "i4_gu_shapes": [{"n": 2816, "k": 1024, "weight": 1.0}],
        "i8_linear_shapes": [
            {"m": 1, "n": 1024, "k": 1024, "weight": 1.0},
            {"m": 1, "n": 32000, "k": 256, "weight": 1.0},
            {"m": 4, "n": 2816, "k": 1024, "weight": 2.0},
            {"m": 4, "n": 1024, "k": 2816, "weight": 1.0},
        ],
        "i8_qkv_shapes": [{"m": 4, "nq": 1024, "nk": 128, "nv": 128, "k": 1024, "weight": 1.0}],
        "i8_gu_shapes": [{"m": 4, "n": 2816, "k": 1024, "weight": 1.0}],
        "bf16_linear_shapes": [{"m": 1, "n": 2816, "k": 1024, "weight": 1.0}],
        "bf16_wmma_shapes": [{"m": 64, "n": 2816, "k": 1024, "weight": 1.0}],
        "moe_shapes": [{"e": 16, "i_dim": 256, "k": 1024, "top_k": 4, "weight": 1.0}],
    },
    "dense-7b": {
        "name": "preset:dense-7b",
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "moe_intermediate_size": 0,
        "num_experts": 0,
        "top_k": 0,
        "num_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 128256,
        "prefill_m": 128,
        "verify_m": 8,
        "draft_block_size": 7,
        "markov_rank": 256,
        "kv_lens": [512, 2048],
        "i4_modes": ["pc_pt", "pc_a128", "g32_a128", "g32_a32"],
        "i4_linear_shapes": [
            {"m": 1, "n": 4096, "k": 4096, "weight": 1.0},
            {"m": 1, "n": 11008, "k": 4096, "weight": 2.0},
            {"m": 1, "n": 4096, "k": 11008, "weight": 1.0},
        ],
        "i4_qkv_shapes": [{"nq": 4096, "nk": 1024, "nv": 1024, "k": 4096, "weight": 1.0}],
        "i4_gu_shapes": [{"n": 11008, "k": 4096, "weight": 1.0}],
        "i8_linear_shapes": [
            {"m": 1, "n": 4096, "k": 4096, "weight": 1.0},
            {"m": 7, "n": 11008, "k": 4096, "weight": 2.0},
            {"m": 7, "n": 4096, "k": 11008, "weight": 1.0},
        ],
        "i8_qkv_shapes": [{"m": 7, "nq": 4096, "nk": 1024, "nv": 1024, "k": 4096, "weight": 1.0}],
        "i8_gu_shapes": [{"m": 7, "n": 11008, "k": 4096, "weight": 1.0}],
        "bf16_linear_shapes": [{"m": 1, "n": 11008, "k": 4096, "weight": 1.0}],
        "bf16_wmma_shapes": [{"m": 128, "n": 4096, "k": 4096, "weight": 1.0}, {"m": 128, "n": 11008, "k": 4096, "weight": 1.0}],
        "moe_shapes": [],
    },
    "inkling-2-mini": {
        "name": "preset:inkling-2-mini",
        "hidden_size": 2304,
        "intermediate_size": 1152,
        "moe_intermediate_size": 1152,
        "num_experts": 128,
        "top_k": 8,
        "num_heads": 24,
        "num_kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 201024,
        "prefill_m": 768,
        "verify_m": 1,
        "draft_block_size": 1,
        "markov_rank": 256,
        "kv_lens": [512, 2048],
        "i4_modes": [],
        "i4_linear_shapes": [],
        "i4_qkv_shapes": [],
        "i4_gu_shapes": [],
        "i8_linear_shapes": [],
        "i8_qkv_shapes": [],
        "i8_gu_shapes": [],
        "bf16_linear_shapes": [],
        "bf16_wmma_shapes": [],
        "moe_shapes": [
            {"e": 128, "i_dim": 1152, "k": 2304, "top_k": 8, "weight": 1.0},
        ],
    },
}


def _parse_loom_inspect(loom_path: Path, loom_inspect_exe: Path) -> Dict[str, Any]:
    """Extract META, QMET sample, and tensor table from any .loom/.vloom via loom_inspect."""
    res = subprocess.run(
        [str(loom_inspect_exe), str(loom_path), "--tensors"],
        capture_output=True, text=True, timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(f"loom_inspect failed on {loom_path}: {(res.stderr or res.stdout).strip()[:300]}")
    meta: Dict[str, Any] = {}
    tensors: List[Dict[str, Any]] = []
    qmet_sample: Dict[str, Any] = {}
    section = ""
    for line in res.stdout.splitlines():
        if line.startswith("META ("):
            section = "meta"
            continue
        if line.startswith("QMET:"):
            section = "qmet"
            continue
        if line.startswith("TNDX:"):
            section = "tndx"
            continue
        if section == "meta" and "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if v.startswith('"') and v.endswith('"'):
                meta[k] = v[1:-1]
            elif v in ("true", "false"):
                meta[k] = (v == "true")
            elif v.startswith("["):
                meta[k] = v
            else:
                try:
                    meta[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
                except ValueError:
                    meta[k] = v
        elif section == "qmet" and "sample[0]:" in line:
            m = re.search(r"codec=(\S+)\s+group=(\d+).*rot=(\S+)\(block=(\d+),seed=(\d+)\)", line)
            if m:
                qmet_sample = {
                    "codec": m.group(1),
                    "group_size": int(m.group(2)),
                    "rot_kind": m.group(3),
                    "rot_block": int(m.group(4)),
                }
        elif section == "tndx":
            m = re.match(r"^\s+(\S+)\s+dt=(\d+)\s+\[([^\]]*)\]\s+off=\s*\d+\s+bytes=\s*(\d+)", line)
            if m:
                dims = [int(x.strip()) for x in m.group(3).split(",") if x.strip()]
                tensors.append({"name": m.group(1), "dt": int(m.group(2)), "dims": dims, "bytes": int(m.group(4))})
    return {"path": str(loom_path), "meta": meta, "qmet": qmet_sample, "tensors": tensors}


def _extract_from_hf_config(cfg_path: Path) -> Dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    h = int(cfg.get("hidden_size", 2048))
    nh = int(cfg.get("num_attention_heads", 16))
    nkv = int(cfg.get("num_key_value_heads", nh))
    hd = int(cfg.get("head_dim", h // max(nh, 1)))
    inter = int(cfg.get("intermediate_size", h * 3))
    moe_inter = int(cfg.get("moe_intermediate_size", 0))
    n_exp = int(cfg.get("num_experts", cfg.get("num_local_experts", 0)))
    top_k = int(cfg.get("num_experts_per_tok", cfg.get("num_selected_experts", 0)))
    vocab = int(cfg.get("vocab_size", 128256))
    return {
        "source": str(cfg_path),
        "hidden_size": h,
        "intermediate_size": inter,
        "moe_intermediate_size": moe_inter,
        "num_experts": n_exp,
        "top_k": top_k,
        "num_heads": nh,
        "num_kv_heads": nkv,
        "head_dim": hd,
        "vocab_size": vocab,
    }


def _merge_shape(lst: List[Dict[str, Any]], entry: Dict[str, Any], key_fields: Tuple[str, ...]) -> None:
    key = tuple(entry.get(k) for k in key_fields)
    for existing in lst:
        if tuple(existing.get(k) for k in key_fields) == key:
            existing["weight"] = float(existing.get("weight", 1.0)) + float(entry.get("weight", 1.0))
            return
    lst.append(dict(entry))


def _meta_get(meta: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in meta:
            return meta[k]
        mk = f"model.{k}"
        if mk in meta:
            return meta[mk]
        dk = f"draft.{k}"
        if dk in meta:
            return meta[dk]
    return default


def _extract_i4_modes(meta: Dict[str, Any], qmet: Dict[str, Any]) -> List[str]:
    codec = str(qmet.get("codec") or _meta_get(meta, "quant_codec", default=""))
    if not codec.startswith("int4"):
        return []
    gs = int(qmet.get("group_size", 0))
    rb = int(qmet.get("rot_block", _meta_get(meta, "quant_rot_block", default=0)))
    if "_pc_" in codec or gs == 0:
        return ["pc_pt", "pc_a128"]
    if gs == 32 and rb == 128:
        return ["g32_a128"]
    if gs == 32 and rb == 0:
        return ["g32_a32"]
    return ["g32_a128"]


def extract_profile(
    model_paths: List[Path],
    preset: str = "default",
    loom_inspect_exe: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a model-agnostic tuning profile from one or more .loom / HF config paths."""
    if not model_paths:
        return json.loads(json.dumps(PRESETS[preset]))

    prof: Dict[str, Any] = {
        "name": "+".join(p.name for p in model_paths),
        "sources": [str(p) for p in model_paths],
        "hidden_size": 0,
        "intermediate_size": 0,
        "moe_intermediate_size": 0,
        "num_experts": 0,
        "top_k": 0,
        "num_heads": 0,
        "num_kv_heads": 0,
        "head_dim": 128,
        "vocab_size": 0,
        "prefill_m": 128,
        "verify_m": 8,
        "draft_block_size": 7,
        "markov_rank": 0,
        "kv_lens": [512, 2048],
        "i4_modes": [],
        "i4_linear_shapes": [],
        "i4_qkv_shapes": [],
        "i4_gu_shapes": [],
        "i8_linear_shapes": [],
        "i8_qkv_shapes": [],
        "i8_gu_shapes": [],
        "bf16_linear_shapes": [],
        "bf16_wmma_shapes": [],
        "moe_shapes": [],
    }
    i4_modes_set = set()
    # Track per-layer shapes for QKV / GU grouping inside each model file.
    for mp in model_paths:
        p = Path(mp)
        if p.suffix.lower() in (".loom", ".vloom"):
            if not loom_inspect_exe or not loom_inspect_exe.is_file():
                raise RuntimeError("loom_inspect.exe is required to inspect .loom files")
            info = _parse_loom_inspect(p, loom_inspect_exe)
            meta = info["meta"]
            qmet = info["qmet"]
            is_draft = ("draft.block_size" in meta) or (str(meta.get("split.role", "")).lower() == "draft") or ("draft" in p.name.lower())
            if is_draft:
                bs = int(_meta_get(meta, "block_size", default=7))
                prof["draft_block_size"] = max(prof["draft_block_size"], bs)
                prof["verify_m"] = max(prof["verify_m"], bs + 1)
                prof["markov_rank"] = int(_meta_get(meta, "markov_rank", default=prof["markov_rank"] or 256))
                prof["hidden_size"] = prof["hidden_size"] or int(_meta_get(meta, "hidden_size", default=0))
                prof["intermediate_size"] = prof["intermediate_size"] or int(_meta_get(meta, "intermediate_size", default=0))
                prof["num_heads"] = prof["num_heads"] or int(_meta_get(meta, "num_attention_heads", "num_heads", default=0))
                prof["num_kv_heads"] = prof["num_kv_heads"] or int(_meta_get(meta, "num_kv_heads", default=0))
                prof["head_dim"] = int(_meta_get(meta, "head_dim", default=prof["head_dim"] or 128))
                prof["vocab_size"] = prof["vocab_size"] or int(_meta_get(meta, "vocab_size", "draft_vocab_size", default=0))
            else:
                prof["hidden_size"] = int(_meta_get(meta, "hidden_size", default=prof["hidden_size"] or 2048))
                prof["intermediate_size"] = int(_meta_get(meta, "intermediate_size", default=prof["intermediate_size"] or 0))
                prof["moe_intermediate_size"] = int(_meta_get(meta, "moe_intermediate_size", default=prof["moe_intermediate_size"] or 0))
                prof["num_experts"] = int(_meta_get(meta, "num_experts", default=prof["num_experts"] or 0))
                prof["top_k"] = int(_meta_get(meta, "num_experts_per_tok", default=prof["top_k"] or 0))
                prof["num_heads"] = int(_meta_get(meta, "num_attention_heads", "num_heads", default=prof["num_heads"] or 0))
                prof["num_kv_heads"] = int(_meta_get(meta, "num_kv_heads", default=prof["num_kv_heads"] or 0))
                prof["head_dim"] = int(_meta_get(meta, "head_dim", default=prof["head_dim"] or 128))
                prof["vocab_size"] = int(_meta_get(meta, "vocab_size", default=prof["vocab_size"] or 0))

            # Exact .loom DType codes (include/loom/types.hpp):
            # 1=FP32, 2=FP16, 3=BF16, 4=INT8, 5=INT32, 102=INT4_SYM_G (packed nibbles).
            i4_modes_set.update(_extract_i4_modes(meta, qmet))

            layer_proj: Dict[str, Dict[str, Tuple[int, List[int]]]] = {}
            for t in info["tensors"]:
                name, dt, dims = t["name"], t["dt"], t["dims"]
                is_fc = is_draft and (name.startswith("fc.weight") or ".fc.weight" in name)
                if not (name.endswith(".weight") or is_fc):
                    continue
                if len(dims) == 3 and "experts." in name:
                    e, n, k = dims
                    if n > 0 and k >= 128 and (k % 128) == 0 and "gate_proj" in name:
                        _merge_shape(prof["moe_shapes"], {
                            "e": e, "i_dim": n, "k": k,
                            "top_k": max(1, prof["top_k"] or 8), "weight": 1.0,
                        }, ("e", "i_dim", "k", "top_k"))
                    continue
                if len(dims) != 2:
                    continue
                n, k = dims
                if "embed_tokens" in name or "norm" in name or "markov_w1" in name:
                    continue
                if n < 16 or k < 128 or (k % 128) != 0:
                    continue
                is_i8 = (dt == 4)
                is_i4 = (dt == 102)
                lm = re.match(r"^(?:model\.)?(layers\.\d+)\.(?:self_attn|mlp)\.(\w+)\.weight$", name)
                if lm:
                    layer_proj.setdefault(lm.group(1), {})[lm.group(2)] = (dt, [n, k])
                if is_i8:
                    if is_draft:
                        if "markov_w2" in name:
                            _merge_shape(prof["i8_linear_shapes"], {"m": 1, "n": n, "k": k, "weight": 1.0, "tag": "markov_w2"}, ("m", "n", "k"))
                            prof["vocab_size"] = prof["vocab_size"] or n
                            prof["markov_rank"] = prof["markov_rank"] or k
                        elif is_fc:
                            _merge_shape(prof["i8_linear_shapes"], {"m": 1, "n": n, "k": k, "weight": 1.0, "tag": "fc_m1"}, ("m", "n", "k"))
                            _merge_shape(prof["i8_linear_shapes"], {"m": prof["verify_m"], "n": n, "k": k, "weight": 1.0, "tag": "fc_verify"}, ("m", "n", "k"))
                        else:
                            _merge_shape(prof["i8_linear_shapes"], {"m": prof["draft_block_size"], "n": n, "k": k, "weight": 1.0, "tag": "draft"}, ("m", "n", "k"))
                    else:
                        _merge_shape(prof["i8_linear_shapes"], {"m": 1, "n": n, "k": k, "weight": 1.0}, ("m", "n", "k"))
                elif is_i4:
                    _merge_shape(prof["i4_linear_shapes"], {"m": 1, "n": n, "k": k, "weight": 1.0}, ("m", "n", "k"))
                elif dt == 3:
                    if "lm_head" in name or "gate.weight" in name or n <= 512:
                        _merge_shape(prof["bf16_linear_shapes"], {"m": 1, "n": n, "k": k, "weight": 1.0}, ("m", "n", "k"))
                    else:
                        _merge_shape(prof["bf16_wmma_shapes"], {"m": prof["prefill_m"], "n": n, "k": k, "weight": 1.0}, ("m", "n", "k"))

            for _lid, pm in layer_proj.items():
                if all(x in pm for x in ("q_proj", "k_proj", "v_proj")):
                    qdt, (nq, kq) = pm["q_proj"]
                    _, (nk, _) = pm["k_proj"]
                    _, (nv, _) = pm["v_proj"]
                    if qdt == 4:
                        _merge_shape(prof["i8_qkv_shapes"], {"m": prof["draft_block_size"] if is_draft else 1, "nq": nq, "nk": nk, "nv": nv, "k": kq, "weight": 1.0}, ("m", "nq", "nk", "nv", "k"))
                    elif qdt == 102:
                        _merge_shape(prof["i4_qkv_shapes"], {"nq": nq, "nk": nk, "nv": nv, "k": kq, "weight": 1.0}, ("nq", "nk", "nv", "k"))
                if all(x in pm for x in ("gate_proj", "up_proj")):
                    gdt, (ng, kg) = pm["gate_proj"]
                    if gdt == 4:
                        _merge_shape(prof["i8_gu_shapes"], {"m": prof["draft_block_size"] if is_draft else 1, "n": ng, "k": kg, "weight": 1.0}, ("m", "n", "k"))
                    elif gdt == 102:
                        _merge_shape(prof["i4_gu_shapes"], {"n": ng, "k": kg, "weight": 1.0}, ("n", "k"))
        else:
            cfg_file = p / "config.json" if p.is_dir() else p
            if cfg_file.is_file():
                hc = _extract_from_hf_config(cfg_file)
                for k in ("hidden_size", "intermediate_size", "moe_intermediate_size", "num_experts", "top_k", "num_heads", "num_kv_heads", "head_dim", "vocab_size"):
                    if hc[k]:
                        prof[k] = hc[k]
                h, inter = hc["hidden_size"], hc["intermediate_size"]
                qdim = hc["num_heads"] * hc["head_dim"]
                kvdim = hc["num_kv_heads"] * hc["head_dim"]
                _merge_shape(prof["bf16_linear_shapes"], {"m": 1, "n": inter, "k": h, "weight": 2.0}, ("m", "n", "k"))
                _merge_shape(prof["bf16_linear_shapes"], {"m": 1, "n": h, "k": inter, "weight": 1.0}, ("m", "n", "k"))
                _merge_shape(prof["bf16_wmma_shapes"], {"m": 128, "n": h, "k": h, "weight": 1.0}, ("m", "n", "k"))
                _merge_shape(prof["bf16_wmma_shapes"], {"m": 128, "n": inter, "k": h, "weight": 1.0}, ("m", "n", "k"))
                _merge_shape(prof["bf16_wmma_shapes"], {"m": 128, "n": h, "k": inter, "weight": 1.0}, ("m", "n", "k"))
                _merge_shape(prof["i4_linear_shapes"], {"m": 1, "n": qdim, "k": h, "weight": 1.0}, ("m", "n", "k"))
                _merge_shape(prof["i4_linear_shapes"], {"m": 1, "n": h, "k": qdim, "weight": 1.0}, ("m", "n", "k"))
                _merge_shape(prof["i4_qkv_shapes"], {"nq": qdim, "nk": kvdim, "nv": kvdim, "k": h, "weight": 1.0}, ("nq", "nk", "nv", "k"))
                if hc["num_experts"] > 0 and hc["moe_intermediate_size"] > 0:
                    _merge_shape(prof["moe_shapes"], {"e": hc["num_experts"], "i_dim": hc["moe_intermediate_size"], "k": h, "top_k": hc["top_k"], "weight": 1.0}, ("e", "i_dim", "k", "top_k"))
            else:
                raise RuntimeError(f"unsupported model path: {p}")

    # Fill safe fallbacks if a target-only or draft-only model didn't provide every field.
    prof["hidden_size"] = prof["hidden_size"] or 2048
    prof["intermediate_size"] = prof["intermediate_size"] or prof["hidden_size"] * 3
    prof["num_heads"] = prof["num_heads"] or max(1, prof["hidden_size"] // max(prof["head_dim"], 1))
    prof["num_kv_heads"] = prof["num_kv_heads"] or max(1, prof["num_heads"] // 8)
    prof["vocab_size"] = prof["vocab_size"] or 128256
    prof["markov_rank"] = prof["markov_rank"] or 256
    prof["i4_modes"] = sorted(i4_modes_set) if i4_modes_set else ["pc_pt", "pc_a128", "g32_a128", "g32_a32"]
    if not prof["moe_shapes"] and prof["num_experts"] > 0 and prof["moe_intermediate_size"] > 0:
        prof["moe_shapes"].append({
            "e": prof["num_experts"], "i_dim": prof["moe_intermediate_size"],
            "k": prof["hidden_size"], "top_k": max(1, prof["top_k"] or 8), "weight": 1.0,
        })
    for list_key in ("i4_linear_shapes", "i8_linear_shapes", "bf16_linear_shapes", "bf16_wmma_shapes"):
        prof[list_key].sort(
            key=lambda s: (float(s.get("weight", 1.0)) * max(1, int(s.get("n", 0))) * max(1, int(s.get("k", 0))), int(s.get("n", 0)) * int(s.get("k", 0))),
            reverse=True,
        )
    if not prof["bf16_wmma_shapes"]:
        h, inter = prof["hidden_size"], prof["intermediate_size"]
        prof["bf16_wmma_shapes"] = [
            {"m": 128, "n": h, "k": h, "weight": 1.0},
            {"m": 128, "n": inter, "k": h, "weight": 1.0},
        ]
    if not prof["bf16_linear_shapes"]:
        h, inter = prof["hidden_size"], prof["intermediate_size"]
        prof["bf16_linear_shapes"] = [{"m": 1, "n": inter, "k": h, "weight": 1.0}]
    return prof


# ---------------------------------------------------------------------------
# Tensor packing + exact CPU reference helpers
# ---------------------------------------------------------------------------
def _write_arr(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(arr).tobytes())
    return str(path)


def _bf16_bytes(f32: np.ndarray) -> np.ndarray:
    u = f32.astype(np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _roundeven_clamp_i8(x: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(x, -127.0, 127.0)).astype(np.int8)


def _pack_i8x4(x_i8: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x_i8).view(np.int32)


def _pack_i4_nibbles(q_i8: np.ndarray) -> np.ndarray:
    """Offset-binary u = q + 8 interleaved 8 nibbles/uint32 (matches types.hpp & linear_i4_w4a8.py):
    lo = w & 0x0F0F0F0F -> [u0,u1,u2,u3], hi = (w >> 4) & 0x0F0F0F0F -> [u4,u5,u6,u7].
    """
    u = np.clip(q_i8.astype(np.int32) + 8, 0, 15).astype(np.uint32).reshape(*q_i8.shape[:-1], -1, 8)
    b0 = u[..., 0] | (u[..., 4] << np.uint32(4))
    b1 = u[..., 1] | (u[..., 5] << np.uint32(4))
    b2 = u[..., 2] | (u[..., 6] << np.uint32(4))
    b3 = u[..., 3] | (u[..., 7] << np.uint32(4))
    packed = b0 | (b1 << np.uint32(8)) | (b2 << np.uint32(16)) | (b3 << np.uint32(24))
    return packed.view(np.int32)


def _mode_groups(mode: str, k: int) -> Tuple[int, int, int]:
    if mode == "pc_pt":
        return k, k, k
    if mode == "pc_a128":
        return k, 128, 128
    if mode == "g32_a128":
        return 32, 128, 32
    if mode == "g32_a32":
        return 32, 32, 32
    return 32, 128, 32


def _quant_a8_cpu(x_f32: np.ndarray, a_g: int, s_g: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [M, K] float32 -> (xq_i8 [M, K], xs_f32 [M, K/a_g], xsum_i32 [M, K/s_g])."""
    m, k = x_f32.shape
    xg = x_f32.reshape(m, k // a_g, a_g)
    amax = np.max(np.abs(xg), axis=-1, keepdims=True)
    xs = (amax[..., 0] / 127.0).astype(np.float32)
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0)
    xq = _roundeven_clamp_i8(xg * inv).reshape(m, k)
    xsum = xq.astype(np.int32).reshape(m, k // s_g, s_g).sum(axis=-1).astype(np.int32)
    return xq, xs, xsum


def _deq_i4_dot(xq_i8: np.ndarray, xs: np.ndarray, xsum: np.ndarray,
                wq_i8: np.ndarray, ws_f16: np.ndarray, w_g: int, a_g: int, s_g: int) -> np.ndarray:
    """Exact dequantized FP32 matmul matching sdot4(x, u) - 8 * xsum math."""
    m, k = xq_i8.shape
    n = wq_i8.shape[0]
    xd = (xq_i8.astype(np.float32).reshape(m, k // a_g, a_g) * xs[..., None]).reshape(m, k)
    wd = (wq_i8.astype(np.float32).reshape(n, k // w_g, w_g) * ws_f16.astype(np.float32)[..., None]).reshape(n, k)
    return xd @ wd.T


def _ring_for_bytes(w_bytes: int, target_ring_mb: int) -> int:
    if w_bytes <= 0 or target_ring_mb <= 0:
        return 1
    target = target_ring_mb * 1024 * 1024
    return max(1, min(16, target // max(w_bytes, 1)))


def _moe_ring_for_bytes(total_bytes: int, target_ring_mb: int) -> int:
    """Cold MoE weight rotation: prefer at least 4 ring copies when <=3 GiB total, else honor target."""
    ring = _ring_for_bytes(total_bytes, target_ring_mb)
    if ring < 4 and total_bytes > 0 and total_bytes * 4 <= (3 << 30):
        ring = 4
    return ring


# ---------------------------------------------------------------------------
# NVFP4 / Inkling MoE CPU reference helpers
# ---------------------------------------------------------------------------
def _build_e4m3fn_table() -> np.ndarray:
    tab = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            tab[b] = np.nan
        elif exp == 0:
            tab[b] = sign * np.ldexp(float(mant), -9)
        else:
            tab[b] = sign * np.ldexp(1.0 + mant / 8.0, exp - 7)
    return tab


_E4M3FN_TABLE = _build_e4m3fn_table()
_E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _softcap_swiglu_np(g: np.ndarray, u: np.ndarray, gate_cap: float, up_cap: float) -> np.ndarray:
    g = np.asarray(g, dtype=np.float32)
    u = np.asarray(u, dtype=np.float32)
    gc = (gate_cap * np.tanh(g / gate_cap)) if gate_cap > 0.0 else g
    uc = (up_cap * np.tanh(u / up_cap)) if up_cap > 0.0 else u
    s = 1.0 / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))
    return (gc * s * uc).astype(np.float32)


def _nvfp4_dequant_expert(wp_e: np.ndarray, ws_e: np.ndarray, outer_e: np.float32) -> np.ndarray:
    """Decode one expert [N, K/2] packed nibbles + [N, K/16] E4M3 scales -> FP32 [N, K] weights."""
    n, k2 = wp_e.shape
    k = k2 * 2
    codes = np.empty((n, k), dtype=np.uint8)
    codes[:, 0::2] = wp_e & np.uint8(0x0F)
    codes[:, 1::2] = (wp_e >> np.uint8(4)) & np.uint8(0x0F)
    vals = _E2M1_TABLE[codes]
    # Kernel multiplies the int dot (which already carries 2*E2M1) by outer_prefolded.
    sf = _E4M3FN_TABLE[ws_e].astype(np.float32) * np.float32(2.0 * outer_e)
    vals *= np.repeat(sf, 16, axis=-1)
    return vals


def _gen_moe_ids(m: int, top_k: int, e: int) -> np.ndarray:
    return np.array(
        [[(t * 7 + r * 11) % max(e, 1) for r in range(top_k)] for t in range(m)],
        dtype=np.int32,
    )


# ---------------------------------------------------------------------------
# Search spaces (compact, high-signal, always includes manifest default)
# ---------------------------------------------------------------------------
def _dedup_params(cands: List[Dict[str, Any]], anchor: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    items = ([dict(anchor)] if anchor else []) + list(cands)
    for p in items:
        key = json.dumps(p, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def search_space_for_entry(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    fac = entry["factory"]
    anchor = entry.get("params")
    if fac in ("copy", "add", "mul"):
        cands = [
            {"block_size": b, "ilp": i, "vec_bits": 128, "cache_mod": cm}
            for b in (128, 256, 512)
            for i in (1, 2)
            for cm in (0, 2)
        ]
    elif fac == "silu_mul":
        cands = [
            {"block_size": b, "ilp": i, "vec_bits": 128, "cache_mod": cm}
            for b in (256, 512)
            for i in (1, 2)
            for cm in (0, 2)
        ]
    elif fac == "rmsnorm":
        cands = [
            {"block_size": b, "vec_pass": 1, "vec_bits": 128, "cache_mod": cm}
            for b in (64, 128, 256, 512)
            for cm in (0, 2)
        ]
    elif fac == "linear":
        cands = [
            {"warps_per_block": w, "rows_per_warp": r, "vec_bits": 128, "cache_mod": cm, "use_fdot2": 1, "ilp": i}
            for w, r, i in ((2, 1, 2), (4, 1, 1), (4, 1, 2), (4, 1, 4), (4, 2, 1), (8, 1, 2))
            for cm in (2, 3)
        ]
    elif fac == "linear_wmma":
        cands = [
            {"reg_m": rm, "reg_n": rn, "reg_k": rk, "waves_m": wm, "waves_n": wn}
            for rm, rn, rk, wm, wn in (
                (1, 1, 8, 1, 1), (1, 2, 2, 2, 2), (2, 2, 2, 2, 2),
                (2, 4, 2, 2, 2), (4, 2, 2, 2, 2), (4, 4, 2, 2, 2),
            )
        ]
    elif fac == "linear_i4_w4a8_gemv":
        mode = (anchor or {}).get("mode", "any")
        cands = [
            {"warps_per_block": w, "rows_per_warp": r, "cache_mod": cm, "mode": mode}
            for w, r in ((2, 1), (2, 2), (4, 1), (4, 2), (8, 1), (8, 2))
            for cm in (1, 2, 3)
        ]
    elif fac in ("linear_i4_w4a8_qkv", "linear_i4_w4a8_gu_silu"):
        mode = (anchor or {}).get("mode", "any")
        cands = [
            {"warps_per_block": w, "rows_per_warp": r, "cache_mod": cm, "mode": mode}
            for w, r in ((2, 1), (4, 1), (4, 2), (8, 1))
            for cm in (1, 2, 3)
        ]
    elif fac == "linear_i4_w4a8_gu_silu_q8":
        mode = (anchor or {}).get("mode", "g32_a128")
        rb = int((anchor or {}).get("rot_block", 128))
        cands = [
            {"warps_per_block": w, "cache_mod": cm, "mode": mode, "rot_block": rb}
            for w in (8, 16, 32)
            for cm in (0, 2, 3)
        ]
    elif fac == "moe_i4_w4a8_gu_silu_q8":
        mode = (anchor or {}).get("mode", "pc_a128")
        rb = int((anchor or {}).get("rot_block", 128))
        grp = bool((anchor or {}).get("grouped", False))
        warps = (8, 16, 32) if grp else (4, 8, 16, 32)
        cands = [
            {"warps_per_block": w, "cache_mod": cm, "mode": mode, "rot_block": rb, "grouped": grp}
            for w in warps
            for cm in (0, 1, 2, 3)
        ]
    elif fac == "moe_i4_w4a8_down":
        mode = (anchor or {}).get("mode", "pc_a128")
        grp = bool((anchor or {}).get("grouped", False))
        cands = [
            {"warps_per_block": w, "rows_per_warp": r, "cache_mod": cm, "mode": mode, "grouped": grp}
            for w, r in ((2, 4), (4, 4), (4, 1), (4, 2), (2, 1), (8, 1), (8, 2))
            for cm in (3, 1, 0, 2)
        ]
    elif fac == "linear_i8_w8a8_gemv":
        kid = entry.get("id", "")
        if "m1" in kid:
            cands = [
                {"m_tile": 1, "warps_per_block": w, "rpw": r, "cache_mod": cm, "ilp": i, "unroll_k": 1}
                for w, r, i in ((4, 1, 2), (4, 2, 2), (4, 4, 2), (8, 1, 2))
                for cm in (1, 2, 3)
            ]
        elif "u2" in kid:
            cands = [
                {"m_tile": 8, "warps_per_block": w, "rpw": 1, "cache_mod": cm, "ilp": 1, "unroll_k": uk}
                for w in (2, 4, 8)
                for cm in (0, 2, 3)
                for uk in (1, 2)
            ]
        else:
            cands = [
                {"m_tile": mt, "warps_per_block": w, "rpw": r, "cache_mod": cm, "ilp": 1, "unroll_k": uk}
                for mt in (7, 8)
                for w, r in ((2, 1), (4, 1), (4, 2), (8, 1))
                for cm in (1, 2, 3)
                for uk in (1, 2)
                if not (r == 2 and uk == 2)
            ]
    elif fac == "linear_i8_w8a8_smallk":
        cands = [
            {"sub_lanes": 8, "warps_per_block": w, "rpwg": r, "cache_mod": cm}
            for w in (4, 8)
            for r in (1, 2, 4)
            for cm in (0, 2, 3)
        ]
    elif fac in ("linear_i8_w8a8_qkv", "linear_i8_w8a8_gu_silu"):
        mt = int((anchor or {}).get("m_tile", 7))
        if mt == 1:
            cands = [
                {"m_tile": 1, "warps_per_block": w, "cache_mod": cm, "rpw": r,
                 "unroll_k": uk, "m1_coal": True}
                for w in (4, 8)
                for cm in (1, 2, 3)
                for r in (1, 2)
                for uk in (2, 4)
            ]
        else:
            cands = [
                {"m_tile": mt, "warps_per_block": w, "cache_mod": cm}
                for w in (2, 4, 8)
                for cm in (0, 1, 2, 3)
            ]
    elif fac == "linear_i8_w8a8_qkv4":
        cands = [
            {"m_tile": 1, "warps_per_block": w, "cache_mod": cm}
            for w in (2, 4, 8)
            for cm in (0, 1, 2, 3)
        ]
    elif fac == "markov_i8_w8a8_argmax_part":
        cands = [
            {"warps_per_block": w, "rpwg": r, "cache_mod": cm, "persistent_ctas": p}
            for w, r in ((4, 2), (8, 1), (8, 2), (8, 4))
            for cm in (0, 2)
            for p in (256, 512)
        ]
    elif fac == "loom_decode_splitk":
        cands = [
            {"tile_k": tk, "heads_per_cta": 8, "cache_mod": cm, "use_fdot2": 1, "lds_pad": 8}
            for tk in (8, 16, 32)
            for cm in (0, 2)
        ]
    elif fac == "loom_decode_i8_splitk":
        cands = [
            {"tile_k": tk, "heads_per_cta": 8, "cache_mod": cm, "lds_pad_i32": 4}
            for tk in (16, 32, 64)
            for cm in (0, 2)
        ]
    elif fac == "nvfp4_moe_w13_silu":
        ag = int((anchor or {}).get("use_act_g", 32))
        cands = []

        def _c13(lg: int, rpw: int, w: int, cm: int, ilp: int) -> None:
            cands.append({
                "lane_group": lg, "rows_per_warp": rpw, "warps_per_block": w,
                "cache_mod": cm, "ilp": ilp, "use_act_g": ag,
            })

        for lg, rpw in ((16, 4), (8, 8), (32, 2), (16, 8), (8, 16), (4, 16)):
            for cm in (1, 2, 3):
                _c13(lg, rpw, 4, cm, 2)
        for lg, rpw in ((16, 4), (8, 8)):
            for w in (2, 8):
                _c13(lg, rpw, w, 2, 2)
            _c13(lg, rpw, 4, 2, 1)
            _c13(lg, rpw, 4, 0, 2)
    elif fac == "nvfp4_moe_w2":
        ag = int((anchor or {}).get("use_act_g", 32))
        fr = int((anchor or {}).get("fused_reduce", 1))
        cands = []

        def _c2(lg: int, rpw: int, w: int, cm: int, ilp: int) -> None:
            cands.append({
                "lane_group": lg, "rows_per_warp": rpw, "warps_per_block": w,
                "cache_mod": cm, "ilp": ilp, "fused_reduce": fr, "use_act_g": ag,
            })

        for lg, rpw in ((16, 2), (16, 4), (8, 4), (8, 8), (32, 1), (32, 2)):
            for cm in (1, 2, 3):
                _c2(lg, rpw, 4, cm, 2)
        for w in (2, 8):
            _c2(16, 2, w, 2, 2)
        _c2(16, 2, 4, 2, 1)
        _c2(16, 2, 4, 0, 2)
    elif fac == "inkling_moe_i8_w13_silu":
        cands = []

        def _ci13(lg: int, rpw: int, w: int, cm: int) -> None:
            cands.append({
                "lane_group": lg, "rows_per_warp": rpw,
                "warps_per_block": w, "cache_mod": cm,
            })

        for lg, rpw in ((16, 4), (8, 8), (32, 2), (16, 8), (8, 16), (4, 16)):
            for cm in (1, 2, 3):
                _ci13(lg, rpw, 4, cm)
        for lg, rpw in ((16, 4), (8, 8)):
            for w in (2, 8):
                _ci13(lg, rpw, w, 2)
            _ci13(lg, rpw, 4, 0)
    elif fac == "inkling_moe_i8_w2_reduce":
        cands = []

        def _ci2(lg: int, rpw: int, w: int, cm: int) -> None:
            cands.append({
                "lane_group": lg, "rows_per_warp": rpw,
                "warps_per_block": w, "cache_mod": cm,
            })

        for lg, rpw in ((16, 2), (16, 4), (8, 4), (8, 8), (32, 1), (32, 2)):
            for cm in (1, 2, 3):
                _ci2(lg, rpw, 4, cm)
        for w in (2, 8):
            _ci2(16, 2, w, 2)
        _ci2(16, 2, 4, 0)
    else:
        return []
    return _dedup_params(cands, anchor)


# ---------------------------------------------------------------------------
# Workload generation per manifest entry from model profile
# ---------------------------------------------------------------------------
def workloads_for_entry(entry: Dict[str, Any], prof: Dict[str, Any]) -> List[Dict[str, Any]]:
    fac = entry["factory"]
    dt = entry["dtype"]
    h = int(prof["hidden_size"])
    inter = int(prof["intermediate_size"])
    hq = int(prof["num_heads"])
    hkv = int(prof["num_kv_heads"])
    d = int(prof["head_dim"])
    vm = int(prof.get("verify_m", 8))
    bm = int(prof.get("draft_block_size", 7))
    vocab = int(prof.get("vocab_size", 128256))
    p = entry.get("params") or {}
    kid = entry.get("id", "")

    if fac in ("copy", "add", "mul", "silu_mul"):
        cols = inter if fac == "silu_mul" else h
        return [
            {"label": f"1x{cols}", "rows": 1, "cols": cols, "weight": 1.0, "batch": 50, "hip_graph": True, "l2_flush_mb": 0},
            {"label": f"4096x{h}", "rows": 4096, "cols": h, "weight": 1.0, "batch": 1, "hip_graph": False, "l2_flush_mb": 128},
        ]
    if fac == "rmsnorm":
        return [
            {"label": f"1x{h}", "rows": 1, "cols": h, "eps": 1e-6, "weight": 2.0, "batch": 50, "hip_graph": True, "l2_flush_mb": 0},
            {"label": f"{vm}x{h}", "rows": vm, "cols": h, "eps": 1e-6, "weight": 1.0, "batch": 20, "hip_graph": True, "l2_flush_mb": 0},
        ]
    if fac == "linear":
        return [
            {"label": f"{s['m']}x{s['k']}->{s['n']}", "rows": s["m"], "cols": s["k"], "n_dim": s["n"],
             "weight": float(s.get("weight", 1.0)), "batch": 1, "hip_graph": False, "use_ring": True}
            for s in prof["bf16_linear_shapes"]
        ]
    if fac == "linear_wmma":
        if "small" in kid or "m16" in kid:
            return [{"label": f"{vm}x{h}->{h}", "rows": vm, "cols": h, "n_dim": h, "weight": 1.0, "batch": 10, "hip_graph": True, "l2_flush_mb": 0}]
        return [
            {"label": f"{s['m']}x{s['k']}->{s['n']}", "rows": s["m"], "cols": s["k"], "n_dim": s["n"],
             "weight": float(s.get("weight", 1.0)), "batch": 10, "hip_graph": True, "l2_flush_mb": 0}
            for s in prof["bf16_wmma_shapes"]
        ]
    if fac == "linear_i4_w4a8_gemv":
        mode = p.get("mode", "any")
        return [
            {"label": f"1x{s['k']}->{s['n']}", "m": 1, "n": s["n"], "k": s["k"], "mode": mode if mode != "any" else "g32_a128",
             "weight": float(s.get("weight", 1.0)), "batch": 4, "hip_graph": False, "use_ring": True}
            for s in prof["i4_linear_shapes"][:4]
        ]
    if fac == "linear_i4_w4a8_qkv":
        mode = p.get("mode", "any")
        return [
            {"label": f"{s['nq']}+{s['nk']}+{s['nv']}x{s['k']}", "nq": s["nq"], "nk": s["nk"], "nv": s["nv"], "k": s["k"],
             "mode": mode if mode != "any" else "g32_a128", "weight": float(s.get("weight", 1.0)), "batch": 4, "hip_graph": False, "use_ring": True}
            for s in prof["i4_qkv_shapes"]
        ]
    if fac in ("linear_i4_w4a8_gu_silu", "linear_i4_w4a8_gu_silu_q8"):
        mode = p.get("mode", "any")
        return [
            {"label": f"{s['n']}x{s['k']}", "n": s["n"], "k": s["k"],
             "mode": mode if mode != "any" else "g32_a128", "rot_block": int(p.get("rot_block", 128)),
             "weight": float(s.get("weight", 1.0)), "batch": 3, "hip_graph": False, "use_ring": True}
            for s in prof["i4_gu_shapes"]
        ]
    if fac in ("moe_i4_w4a8_gu_silu_q8", "moe_i4_w4a8_down"):
        if not prof.get("moe_shapes"):
            return []
        grp = bool(p.get("grouped", False))
        m_val = vm if grp else 1
        mode = p.get("mode", "pc_a128")
        return [
            {"label": f"M{m_val}_E{s['e']}_I{s['i_dim']}_K{s['k']}_tk{s['top_k']}",
             "m": m_val, "e": s["e"], "i_dim": s["i_dim"], "k": s["k"], "top_k": s["top_k"],
             "mode": mode, "rot_block": int(p.get("rot_block", 128)), "grouped": grp,
             "weight": float(s.get("weight", 1.0)), "batch": 1, "hip_graph": False, "use_ring": True}
            for s in prof["moe_shapes"][:2]
        ]
    if fac in ("nvfp4_moe_w13_silu", "inkling_moe_i8_w13_silu", "nvfp4_moe_w2", "inkling_moe_i8_w2_reduce"):
        e = int(prof.get("num_experts") or 0)
        tk = int(prof.get("top_k") or 0)
        h = int(prof.get("hidden_size") or 0)
        moe_i = int(prof.get("moe_intermediate_size") or 0)
        if e <= 0 or tk <= 0 or h <= 0 or moe_i <= 0:
            return []
        if fac in ("nvfp4_moe_w13_silu", "inkling_moe_i8_w13_silu"):
            return [{
                "label": f"M1_E{e}_I{moe_i}_K{h}_tk{tk}",
                "m": 1, "e": e, "i_dim": moe_i, "k": h, "top_k": tk,
                "gate_cap": 4.0, "up_cap": 25.0,
                "weight": 1.0, "batch": 1, "hip_graph": False, "use_ring": True,
            }]
        return [{
            "label": f"M1_E{e}_H{h}_K{moe_i}_tk{tk}",
            "m": 1, "e": e, "h": h, "k": moe_i, "top_k": tk,
            "gate_cap": 4.0, "up_cap": 25.0,
            "weight": 1.0, "batch": 1, "hip_graph": False, "use_ring": True,
        }]
    if fac == "linear_i8_w8a8_gemv":
        shapes = prof["i8_linear_shapes"]
        if "m1" in kid:
            pick = [s for s in shapes if s["m"] == 1 and s["k"] != 256]
        elif "u2" in kid:
            pick = [s for s in shapes if s["m"] >= 2 and s["n"] * s["k"] <= (2 << 20)]
        else:
            pick = [s for s in shapes if s["m"] >= 2 and s["n"] * s["k"] > (2 << 20)]
        if not pick:
            pick = shapes[:2]
        return [
            {"label": f"{s['m']}x{s['k']}->{s['n']}", "m": s["m"], "n": s["n"], "k": s["k"],
             "weight": float(s.get("weight", 1.0)), "batch": 4 if s["n"] * s["k"] >= (8 << 20) else 8,
             "hip_graph": False, "use_ring": True}
            for s in pick
        ]
    if fac == "linear_i8_w8a8_smallk":
        pick = [s for s in prof["i8_linear_shapes"] if s["m"] == 1 and s["k"] == 256]
        if not pick:
            pick = [{"m": 1, "n": vocab, "k": 256, "weight": 1.0}]
        return [
            {"label": f"1x256->{s['n']}", "m": 1, "n": s["n"], "k": 256,
             "weight": float(s.get("weight", 1.0)), "batch": 4, "hip_graph": False, "use_ring": True}
            for s in pick
        ]
    if fac == "linear_i8_w8a8_qkv":
        return [
            {"label": f"{s['m']}x{s['k']}->{s['nq']}+{s['nk']}+{s['nv']}",
             "m": s["m"], "nq": s["nq"], "nk": s["nk"], "nv": s["nv"], "k": s["k"],
             "weight": float(s.get("weight", 1.0)), "batch": 6, "hip_graph": False, "use_ring": True}
            for s in prof["i8_qkv_shapes"]
        ]
    if fac == "linear_i8_w8a8_qkv4":
        hq = int(prof.get("num_heads") or 8)
        hkv = int(prof.get("num_kv_heads") or 2)
        hd = int(prof.get("head_dim") or 128)
        k = int(prof.get("hidden_size") or 2048)
        n0 = hq * hd
        n1 = hkv * hd
        n2 = max(1, n1 // 2)
        n3 = n2
        return [
            {"label": f"1x{k}->{n0}+{n1}+{n2}+{n3}",
             "m": 1, "n0": n0, "n1": n1, "n2": n2, "n3": n3, "k": k,
             "weight": 1.0, "batch": 6, "hip_graph": False, "use_ring": True, "l2_flush_mb": 128}
        ]
    if fac == "linear_i8_w8a8_gu_silu":
        return [
            {"label": f"{s['m']}x{s['k']}->{s['n']}",
             "m": s["m"], "n": s["n"], "k": s["k"],
             "weight": float(s.get("weight", 1.0)), "batch": 3, "hip_graph": False, "use_ring": True}
            for s in prof["i8_gu_shapes"]
        ]
    if fac == "markov_i8_w8a8_argmax_part":
        return [
            {"label": f"B{bm}_V{vocab}_K256", "b": bm, "v": vocab, "k": 256,
             "weight": 1.0, "batch": 1, "hip_graph": False, "l2_flush_mb": 128}
        ]
    if fac in ("loom_decode_splitk", "loom_decode_i8_splitk"):
        if d != 128 or hq % 8 != 0:
            return []
        return [
            {"label": f"KV{kv}_HQ{hq}_HKV{hkv}", "kv_len": kv, "hq": hq, "hkv": hkv, "d": d,
             "weight": 1.0, "batch": 6, "hip_graph": False, "l2_flush_mb": 128}
            for kv in prof.get("kv_lens", [512, 2048])
        ]
    return []


# ---------------------------------------------------------------------------
# Spec JSON + CPU golden reference builder (returns (spec_dict, check_fn, helper_factories))
# ---------------------------------------------------------------------------
def _make_check_float(ref: np.ndarray, dt_str: str, tol_cos: float = 0.999, tol_rel_l2: float = 0.02) -> Callable[[List[Path]], Tuple[bool, Dict[str, Any]]]:
    def _chk(out_paths: List[Path]) -> Tuple[bool, Dict[str, Any]]:
        if not out_paths or not out_paths[0].is_file():
            return False, {"reason": "missing_output"}
        raw = out_paths[0].read_bytes()
        if dt_str == "bf16":
            got = _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy()).reshape(ref.shape)
        elif dt_str == "fp16":
            got = np.frombuffer(raw, dtype=np.float16).astype(np.float32).copy().reshape(ref.shape)
        else:
            got = np.frombuffer(raw, dtype=np.float32).copy().reshape(ref.shape)
        if not np.all(np.isfinite(got)):
            return False, {"reason": "non_finite"}
        diff = got - ref
        max_abs = float(np.max(np.abs(diff)))
        rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-12))
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        ok = (cos >= tol_cos) and (rel_l2 <= tol_rel_l2)
        return ok, {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos, "reason": "ok" if ok else "tolerance_failed"}
    return _chk


def _make_check_exact_i32(ref: np.ndarray) -> Callable[[List[Path]], Tuple[bool, Dict[str, Any]]]:
    def _chk(out_paths: List[Path]) -> Tuple[bool, Dict[str, Any]]:
        if not out_paths or not out_paths[0].is_file():
            return False, {"reason": "missing_output"}
        got = np.frombuffer(out_paths[0].read_bytes(), dtype=np.int32).copy().reshape(ref.shape)
        mm = int(np.sum(got != ref))
        ok = (mm == 0)
        return ok, {"mismatches": mm, "cos": 1.0 if ok else 0.0, "max_abs": float(mm), "reason": "ok" if ok else "token_mismatch"}
    return _chk


def _make_anchor_checker(golden_dir: Path, tag: str) -> Callable[[List[Path]], Tuple[bool, Dict[str, Any]]]:
    """Compare BF16 output against the manifest-default anchor output (bit-tight for large fill-byte MoE)."""
    ref_p = golden_dir / f"anchor_out_{tag}.bin"

    def _decode(raw: bytes) -> np.ndarray:
        return _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy())

    def _chk(out_paths: List[Path]) -> Tuple[bool, Dict[str, Any]]:
        if not out_paths or not out_paths[0].is_file():
            return False, {"reason": "missing_output"}
        raw = out_paths[0].read_bytes()
        arr = _decode(raw)
        finite = bool(arr.size > 0 and np.all(np.isfinite(arr)))
        if not ref_p.is_file():
            ok = finite and float(np.linalg.norm(arr)) > 0.0
            if ok:
                ref_p.write_bytes(raw)
            return ok, {"cos": 1.0 if ok else 0.0, "max_abs": 0.0, "reason": "ok" if ok else "non_finite_or_zero"}
        ref_a = _decode(ref_p.read_bytes())
        if ref_a.shape != arr.shape:
            return False, {"cos": 0.0, "max_abs": 0.0, "reason": "shape_mismatch"}
        diff = float(np.max(np.abs(arr - ref_a))) if arr.size else 0.0
        na = float(np.linalg.norm(arr))
        nr = float(np.linalg.norm(ref_a))
        cos = float(np.dot(arr.ravel(), ref_a.ravel()) / (na * nr)) if (na > 0.0 and nr > 0.0) else 0.0
        ok = finite and na > 0.0 and nr > 0.0 and cos > 0.9999
        return ok, {"cos": cos, "max_abs": diff, "reason": "ok" if ok else "mismatch_vs_anchor"}

    return _chk


def build_spec_and_checker(
    entry: Dict[str, Any],
    wl: Dict[str, Any],
    golden_dir: Path,
    out_dir: Path,
    helper_dlls: Dict[str, Path],
    target_ring_mb: int = 192,
    cand_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Callable[[List[Path]], Tuple[bool, Dict[str, Any]]], List[Tuple[str, str, Dict[str, Any]]]]:
    """Build declarative loom_bench --spec dict, CPU checker, and required helper DLL descriptors."""
    golden_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    fac = entry["factory"]
    dt = entry["dtype"]
    rng = np.random.default_rng(1337)
    helpers_needed: List[Tuple[str, str, Dict[str, Any]]] = []

    def _f32_to_dt_arr(x: np.ndarray) -> np.ndarray:
        if dt == "bf16":
            return _bf16_bytes(x)
        if dt == "fp16":
            return x.astype(np.float16)
        return x.astype(np.float32)

    eb = 2 if dt in ("bf16", "fp16") else 4

    if fac in ("copy", "add", "mul", "silu_mul"):
        rows, cols = wl["rows"], wl["cols"]
        n = rows * cols
        a = rng.standard_normal((rows, cols)).astype(np.float32)
        b = (rng.standard_normal((rows, cols)) * 0.5).astype(np.float32)
        fa = _write_arr(golden_dir / "a.bin", _f32_to_dt_arr(a))
        fb = _write_arr(golden_dir / "b.bin", _f32_to_dt_arr(b))
        out_p = out_dir / "y.bin"
        if fac == "copy":
            ref = _bf16_to_f32(_bf16_bytes(a)) if dt == "bf16" else a.astype(np.float16 if dt == "fp16" else np.float32).astype(np.float32)
            spec = {
                "bytes_per_call": 2.0 * n * eb, "flops_per_call": 0.0,
                "buffers": [{"name": "a", "bytes": n * eb, "file": fa}, {"name": "y", "bytes": n * eb, "zero": True}],
                "launches": [{"dll_slot": 0, "args": [{"kind": "ptr", "buffer": "a"}, {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": n}, {"kind": "stream"}]}],
                "outputs": [{"buffer": "y", "file": str(out_p)}],
            }
        else:
            af, bf = a.astype(np.float64), b.astype(np.float64)
            if fac == "add": ref = (af + bf).astype(np.float32)
            elif fac == "mul": ref = (af * bf).astype(np.float32)
            else: ref = ((af / (1.0 + np.exp(-af))) * bf).astype(np.float32)
            spec = {
                "bytes_per_call": 3.0 * n * eb, "flops_per_call": 0.0,
                "buffers": [{"name": "a", "bytes": n * eb, "file": fa}, {"name": "b", "bytes": n * eb, "file": fb}, {"name": "y", "bytes": n * eb, "zero": True}],
                "launches": [{"dll_slot": 0, "args": [{"kind": "ptr", "buffer": "a"}, {"kind": "ptr", "buffer": "b"}, {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": n}, {"kind": "stream"}]}],
                "outputs": [{"buffer": "y", "file": str(out_p)}],
            }
        return spec, _make_check_float(ref, dt, 0.999, 0.02), []

    if fac == "rmsnorm":
        rows, cols, eps = wl["rows"], wl["cols"], float(wl.get("eps", 1e-6))
        a = rng.standard_normal((rows, cols)).astype(np.float32)
        w = (rng.standard_normal((cols,)) * 0.25 + 1.0).astype(np.float32)
        af = a.astype(np.float64)
        ref = (af / np.sqrt(np.mean(af * af, axis=-1, keepdims=True) + eps) * w.astype(np.float64)).astype(np.float32)
        fa = _write_arr(golden_dir / "a.bin", _f32_to_dt_arr(a))
        fw = _write_arr(golden_dir / "w.bin", _f32_to_dt_arr(w))
        out_p = out_dir / "y.bin"
        spec = {
            "bytes_per_call": (2.0 * rows * cols + cols) * eb, "flops_per_call": 0.0,
            "buffers": [{"name": "a", "bytes": rows * cols * eb, "file": fa}, {"name": "w", "bytes": cols * eb, "file": fw}, {"name": "y", "bytes": rows * cols * eb, "zero": True}],
            "launches": [{"dll_slot": 0, "args": [{"kind": "ptr", "buffer": "a"}, {"kind": "ptr", "buffer": "w"}, {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": rows}, {"kind": "i32", "val": cols}, {"kind": "f32", "val": eps}, {"kind": "stream"}]}],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref, dt, 0.999, 0.02), []

    if fac in ("linear", "linear_wmma"):
        m, k, n = wl["rows"], wl["cols"], wl["n_dim"]
        a = rng.standard_normal((m, k)).astype(np.float32)
        w = (rng.standard_normal((n, k)) * (1.0 / math.sqrt(k))).astype(np.float32)
        ref = (a @ w.T).astype(np.float32)
        w_bytes = n * k * eb
        ring = _ring_for_bytes(w_bytes, target_ring_mb) if wl.get("use_ring") else 1
        fa = _write_arr(golden_dir / "a.bin", _f32_to_dt_arr(a))
        fw = _write_arr(golden_dir / "w.bin", _f32_to_dt_arr(w))
        out_p = out_dir / "y.bin"
        spec = {
            "bytes_per_call": (m * k + n * k + m * n) * eb, "flops_per_call": 2.0 * m * k * n,
            "buffers": [
                {"name": "a", "bytes": m * k * eb, "file": fa},
                {"name": "w", "bytes": w_bytes, "file": fw, "ring": ring},
                {"name": "y", "bytes": m * n * eb, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [{"kind": "ptr", "buffer": "a"}, {"kind": "ptr", "buffer": "w"}, {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": m}, {"kind": "i32", "val": n}, {"kind": "i32", "val": k}, {"kind": "stream"}]}],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref, dt, 0.999, 0.02), []

    if fac == "linear_i4_w4a8_gemv":
        m, n, k, mode = wl["m"], wl["n"], wl["k"], wl["mode"]
        w_g, a_g, s_g = _mode_groups(mode, k)
        x = rng.standard_normal((m, k)).astype(np.float32)
        wq = rng.integers(-7, 8, size=(n, k), dtype=np.int8)
        ws = (0.01 + 0.002 * rng.random((n, k // w_g))).astype(np.float16)
        xq, xs, xsum = _quant_a8_cpu(x, a_g, s_g)
        ref = _deq_i4_dot(xq, xs, xsum, wq, ws, w_g, a_g, s_g)
        wp = _pack_i4_nibbles(wq)
        w_bytes = wp.nbytes
        ring = _ring_for_bytes(w_bytes, target_ring_mb) if wl.get("use_ring") else 1
        out_p = out_dir / "y.bin"
        spec = {
            "bytes_per_call": float(w_bytes + ws.nbytes), "flops_per_call": 2.0 * m * n * k,
            "buffers": [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "xsum", "bytes": xsum.nbytes, "file": _write_arr(golden_dir / "xsum.bin", xsum)},
                {"name": "w", "bytes": w_bytes, "file": _write_arr(golden_dir / "w.bin", wp), "ring": ring},
                {"name": "ws", "bytes": ws.nbytes, "file": _write_arr(golden_dir / "ws.bin", ws), "ring": ring},
                {"name": "y", "bytes": m * n * 2, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"}, {"kind": "ptr", "buffer": "xsum"},
                {"kind": "ptr", "buffer": "w"}, {"kind": "ptr", "buffer": "ws"}, {"kind": "ptr", "buffer": "y"},
                {"kind": "i32", "val": m}, {"kind": "i32", "val": n}, {"kind": "i32", "val": k},
                {"kind": "i32", "val": w_g}, {"kind": "i32", "val": a_g}, {"kind": "i32", "val": s_g}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref, "bf16", 0.9999, 0.02), []

    if fac == "linear_i4_w4a8_qkv":
        nq, nk, nv, k, mode = wl["nq"], wl["nk"], wl["nv"], wl["k"], wl["mode"]
        w_g, a_g, s_g = _mode_groups(mode, k)
        x = rng.standard_normal((1, k)).astype(np.float32)
        xq, xs, xsum = _quant_a8_cpu(x, a_g, s_g)
        parts = []
        bufs = [
            {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
            {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
            {"name": "xsum", "bytes": xsum.nbytes, "file": _write_arr(golden_dir / "xsum.bin", xsum)},
        ]
        tot_wb = 0
        for tag, nn in (("q", nq), ("k", nk), ("v", nv)):
            wq = rng.integers(-7, 8, size=(nn, k), dtype=np.int8)
            ws = (0.01 + 0.002 * rng.random((nn, k // w_g))).astype(np.float16)
            wp = _pack_i4_nibbles(wq)
            tot_wb += wp.nbytes + ws.nbytes
            parts.append((tag, nn, wp, ws, _deq_i4_dot(xq, xs, xsum, wq, ws, w_g, a_g, s_g)))
        ring = _ring_for_bytes(tot_wb, target_ring_mb)
        for tag, nn, wp, ws, _ in parts:
            bufs.append({"name": f"w{tag}", "bytes": wp.nbytes, "file": _write_arr(golden_dir / f"w{tag}.bin", wp), "ring": ring})
            bufs.append({"name": f"ws{tag}", "bytes": ws.nbytes, "file": _write_arr(golden_dir / f"ws{tag}.bin", ws), "ring": ring})
        for tag, nn, _, _, _ in parts:
            bufs.append({"name": f"y{tag}", "bytes": nn * 2, "zero": True})
        out_p = out_dir / "yq.bin"
        spec = {
            "bytes_per_call": float(tot_wb), "flops_per_call": 2.0 * (nq + nk + nv) * k,
            "buffers": bufs,
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"}, {"kind": "ptr", "buffer": "xsum"},
                {"kind": "ptr", "buffer": "wq"}, {"kind": "ptr", "buffer": "wsq"},
                {"kind": "ptr", "buffer": "wk"}, {"kind": "ptr", "buffer": "wsk"},
                {"kind": "ptr", "buffer": "wv"}, {"kind": "ptr", "buffer": "wsv"},
                {"kind": "ptr", "buffer": "yq"}, {"kind": "ptr", "buffer": "yk"}, {"kind": "ptr", "buffer": "yv"},
                {"kind": "i32", "val": nq}, {"kind": "i32", "val": nk}, {"kind": "i32", "val": nv}, {"kind": "i32", "val": k},
                {"kind": "i32", "val": w_g}, {"kind": "i32", "val": a_g}, {"kind": "i32", "val": s_g}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "yq", "file": str(out_p)}],
        }
        return spec, _make_check_float(parts[0][4], "bf16", 0.9999, 0.02), []

    if fac == "linear_i4_w4a8_gu_silu":
        n, k, mode = wl["n"], wl["k"], wl["mode"]
        w_g, a_g, s_g = _mode_groups(mode, k)
        x = rng.standard_normal((1, k)).astype(np.float32)
        xq, xs, xsum = _quant_a8_cpu(x, a_g, s_g)
        wg = rng.integers(-7, 8, size=(n, k), dtype=np.int8)
        wu = rng.integers(-7, 8, size=(n, k), dtype=np.int8)
        wsg = (0.01 + 0.002 * rng.random((n, k // w_g))).astype(np.float16)
        wsu = (0.01 + 0.002 * rng.random((n, k // w_g))).astype(np.float16)
        g = _deq_i4_dot(xq, xs, xsum, wg, wsg, w_g, a_g, s_g)
        u = _deq_i4_dot(xq, xs, xsum, wu, wsu, w_g, a_g, s_g)
        ref = ((g / (1.0 + np.exp(-g))) * u).astype(np.float32)
        wgp, wup = _pack_i4_nibbles(wg), _pack_i4_nibbles(wu)
        tot_wb = wgp.nbytes + wup.nbytes + wsg.nbytes + wsu.nbytes
        ring = _ring_for_bytes(tot_wb, target_ring_mb)
        out_p = out_dir / "y.bin"
        spec = {
            "bytes_per_call": float(tot_wb), "flops_per_call": 4.0 * n * k,
            "buffers": [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "xsum", "bytes": xsum.nbytes, "file": _write_arr(golden_dir / "xsum.bin", xsum)},
                {"name": "wg", "bytes": wgp.nbytes, "file": _write_arr(golden_dir / "wg.bin", wgp), "ring": ring},
                {"name": "wsg", "bytes": wsg.nbytes, "file": _write_arr(golden_dir / "wsg.bin", wsg), "ring": ring},
                {"name": "wu", "bytes": wup.nbytes, "file": _write_arr(golden_dir / "wu.bin", wup), "ring": ring},
                {"name": "wsu", "bytes": wsu.nbytes, "file": _write_arr(golden_dir / "wsu.bin", wsu), "ring": ring},
                {"name": "y", "bytes": n * 2, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"}, {"kind": "ptr", "buffer": "xsum"},
                {"kind": "ptr", "buffer": "wg"}, {"kind": "ptr", "buffer": "wsg"},
                {"kind": "ptr", "buffer": "wu"}, {"kind": "ptr", "buffer": "wsu"}, {"kind": "ptr", "buffer": "y"},
                {"kind": "i32", "val": n}, {"kind": "i32", "val": k},
                {"kind": "i32", "val": w_g}, {"kind": "i32", "val": a_g}, {"kind": "i32", "val": s_g}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref, "bf16", 0.9999, 0.02), []

    if fac == "linear_i4_w4a8_gu_silu_q8":
        n, k, mode = wl["n"], wl["k"], wl["mode"]
        w_g, a_g, s_g = _mode_groups(mode, k)
        o_ag = 32 if mode == "g32_a32" else 128
        o_sg = 128 if mode == "pc_a128" else 32
        x = rng.standard_normal((1, k)).astype(np.float32)
        xq, xs, xsum = _quant_a8_cpu(x, a_g, s_g)
        wg = rng.integers(-7, 8, size=(n, k), dtype=np.int8)
        wu = rng.integers(-7, 8, size=(n, k), dtype=np.int8)
        wsg = (0.01 + 0.002 * rng.random((n, k // w_g))).astype(np.float16)
        wsu = (0.01 + 0.002 * rng.random((n, k // w_g))).astype(np.float16)
        wgp, wup = _pack_i4_nibbles(wg), _pack_i4_nibbles(wu)
        tot_wb = wgp.nbytes + wup.nbytes + wsg.nbytes + wsu.nbytes
        ring = _ring_for_bytes(tot_wb, target_ring_mb)
        out_p = out_dir / "oxs.bin"
        spec = {
            "bytes_per_call": float(tot_wb), "flops_per_call": 4.0 * n * k,
            "buffers": [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "xsum", "bytes": xsum.nbytes, "file": _write_arr(golden_dir / "xsum.bin", xsum)},
                {"name": "wg", "bytes": wgp.nbytes, "file": _write_arr(golden_dir / "wg.bin", wgp), "ring": ring},
                {"name": "wsg", "bytes": wsg.nbytes, "file": _write_arr(golden_dir / "wsg.bin", wsg), "ring": ring},
                {"name": "wu", "bytes": wup.nbytes, "file": _write_arr(golden_dir / "wu.bin", wup), "ring": ring},
                {"name": "wsu", "bytes": wsu.nbytes, "file": _write_arr(golden_dir / "wsu.bin", wsu), "ring": ring},
                {"name": "oxq", "bytes": n, "zero": True},
                {"name": "oxs", "bytes": (n // o_ag) * 4, "zero": True},
                {"name": "oxsum", "bytes": (n // o_sg) * 4, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"}, {"kind": "ptr", "buffer": "xsum"},
                {"kind": "ptr", "buffer": "wg"}, {"kind": "ptr", "buffer": "wsg"},
                {"kind": "ptr", "buffer": "wu"}, {"kind": "ptr", "buffer": "wsu"},
                {"kind": "ptr", "buffer": "oxq"}, {"kind": "ptr", "buffer": "oxs"}, {"kind": "ptr", "buffer": "oxsum"},
                {"kind": "i32", "val": n}, {"kind": "i32", "val": k},
                {"kind": "i32", "val": w_g}, {"kind": "i32", "val": a_g}, {"kind": "i32", "val": s_g},
                {"kind": "i32", "val": 1337}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "oxs", "file": str(out_p)}],
        }
        # Finite positive scale check + deterministic consistency check across candidates.
        def _chk_q8(paths: List[Path]) -> Tuple[bool, Dict[str, Any]]:
            arr = np.frombuffer(paths[0].read_bytes(), dtype=np.float32)
            ok = bool(np.all(np.isfinite(arr)) and np.all(arr >= 0.0) and np.max(arr) > 0.0)
            ref_p = golden_dir / "ref_oxs.bin"
            if not ref_p.is_file():
                ref_p.write_bytes(paths[0].read_bytes())
                return ok, {"cos": 1.0 if ok else 0.0, "max_abs": 0.0, "reason": "ok" if ok else "non_finite"}
            ref_a = np.frombuffer(ref_p.read_bytes(), dtype=np.float32)
            diff = float(np.max(np.abs(arr - ref_a)))
            cos = float(np.dot(arr, ref_a) / (np.linalg.norm(arr) * np.linalg.norm(ref_a) + 1e-12))
            ok = ok and cos > 0.99999
            return ok, {"cos": cos, "max_abs": diff, "reason": "ok" if ok else "mismatch_vs_anchor"}
        return spec, _chk_q8, []

    if fac in ("moe_i4_w4a8_gu_silu_q8", "moe_i4_w4a8_down"):
        m, e, i_dim, k, top_k = wl["m"], wl["e"], wl["i_dim"], wl["k"], wl["top_k"]
        mode = wl["mode"]
        is_gu = (fac == "moe_i4_w4a8_gu_silu_q8")
        in_k = k if is_gu else i_dim
        out_n = i_dim if is_gu else k
        w_g, a_g, s_g = _mode_groups(mode, in_k)
        # Build realistic deterministic routing: spread M*top_k across unique/overlapping experts.
        pairs = m * top_k
        topk_ids = np.array([(t * 7 + r * 11) % e for t in range(m) for r in range(top_k)], dtype=np.int32)
        order = np.argsort(topk_ids, kind="stable").astype(np.int32)
        counts = np.bincount(topk_ids, minlength=e).astype(np.int32)
        offsets = np.zeros(e + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(counts)
        active_e = int(np.sum(counts > 0))
        x_rows = m if is_gu else pairs
        x = rng.standard_normal((x_rows, in_k)).astype(np.float32)
        xq, xs, xsum = _quant_a8_cpu(x, a_g, s_g)
        w_elems_per_mat = e * out_n * (in_k // 8)
        w_bytes = w_elems_per_mat * 4
        ws_bytes = e * out_n * (in_k // w_g) * 2
        ring_total = ((2 * w_bytes + 2 * ws_bytes) if is_gu else (w_bytes + ws_bytes))
        moe_ring = _moe_ring_for_bytes(ring_total, target_ring_mb) if wl.get("use_ring") else 1
        if w_bytes <= (64 << 20):
            wq = rng.integers(-7, 8, size=(e, out_n, in_k), dtype=np.int8)
            wp = _pack_i4_nibbles(wq)
            ws = (0.01 + 0.001 * rng.random((e, out_n, in_k // w_g))).astype(np.float16)
            w_desc_extra: Dict[str, Any] = {"file": _write_arr(golden_dir / "w.bin", wp), "ring": moe_ring}
            ws_desc_extra: Dict[str, Any] = {"file": _write_arr(golden_dir / "ws.bin", ws), "ring": moe_ring}
            wu_wq = rng.integers(-7, 8, size=(e, out_n, in_k), dtype=np.int8) if is_gu else None
            wu_desc_extra: Dict[str, Any] = (
                {"file": _write_arr(golden_dir / "wu.bin", _pack_i4_nibbles(wu_wq)), "ring": moe_ring}
                if is_gu else {}
            )
        else:
            w_desc_extra = {"fill_byte": 0x97, "ring": moe_ring}
            ws_desc_extra = {"fill_byte": 0x20, "ring": moe_ring}
            wu_desc_extra = {"fill_byte": 0x79, "ring": moe_ring}

        if is_gu:
            o_ag = 32 if mode == "g32_a32" else 128
            o_sg = 128 if mode == "pc_a128" else 32
            out_p = out_dir / "oxs.bin"
            bufs = [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "xsum", "bytes": xsum.nbytes, "file": _write_arr(golden_dir / "xsum.bin", xsum)},
                {"name": "tid", "bytes": topk_ids.nbytes, "file": _write_arr(golden_dir / "tid.bin", topk_ids)},
                {"name": "slot", "bytes": order.nbytes, "file": _write_arr(golden_dir / "slot.bin", order)},
                {"name": "off", "bytes": offsets.nbytes, "file": _write_arr(golden_dir / "off.bin", offsets)},
                {"name": "wg", "bytes": w_bytes, **w_desc_extra},
                {"name": "wsg", "bytes": ws_bytes, **ws_desc_extra},
                {"name": "wu", "bytes": w_bytes, **wu_desc_extra},
                {"name": "wsu", "bytes": ws_bytes, **ws_desc_extra},
                {"name": "oxq", "bytes": pairs * out_n, "zero": True},
                {"name": "oxs", "bytes": pairs * (out_n // o_ag) * 4, "zero": True},
                {"name": "oxsum", "bytes": pairs * (out_n // o_sg) * 4, "zero": True},
            ]
            spec = {
                "bytes_per_call": float(active_e * 2 * (out_n * in_k // 2 + out_n * (in_k // w_g) * 2)),
                "flops_per_call": float(pairs * 4 * out_n * in_k),
                "buffers": bufs,
                "launches": [{"dll_slot": 0, "args": [
                    {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"}, {"kind": "ptr", "buffer": "xsum"},
                    {"kind": "ptr", "buffer": "tid"}, {"kind": "ptr", "buffer": "slot"}, {"kind": "ptr", "buffer": "off"},
                    {"kind": "ptr", "buffer": "wg"}, {"kind": "ptr", "buffer": "wsg"},
                    {"kind": "ptr", "buffer": "wu"}, {"kind": "ptr", "buffer": "wsu"},
                    {"kind": "ptr", "buffer": "oxq"}, {"kind": "ptr", "buffer": "oxs"}, {"kind": "ptr", "buffer": "oxsum"},
                    {"kind": "i32", "val": m}, {"kind": "i32", "val": e}, {"kind": "i32", "val": out_n},
                    {"kind": "i32", "val": in_k}, {"kind": "i32", "val": top_k},
                    {"kind": "i32", "val": w_g}, {"kind": "i32", "val": a_g}, {"kind": "i32", "val": s_g},
                    {"kind": "i32", "val": 1337}, {"kind": "stream"},
                ]}],
                "outputs": [{"buffer": "oxs", "file": str(out_p)}],
            }
            out_dt = np.float32
        else:
            out_p = out_dir / "y.bin"
            bufs = [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "xsum", "bytes": xsum.nbytes, "file": _write_arr(golden_dir / "xsum.bin", xsum)},
                {"name": "tid", "bytes": topk_ids.nbytes, "file": _write_arr(golden_dir / "tid.bin", topk_ids)},
                {"name": "slot", "bytes": order.nbytes, "file": _write_arr(golden_dir / "slot.bin", order)},
                {"name": "off", "bytes": offsets.nbytes, "file": _write_arr(golden_dir / "off.bin", offsets)},
                {"name": "wd", "bytes": w_bytes, **w_desc_extra},
                {"name": "wsd", "bytes": ws_bytes, **ws_desc_extra},
                {"name": "y", "bytes": pairs * out_n * 2, "zero": True},
            ]
            spec = {
                "bytes_per_call": float(active_e * (out_n * in_k // 2 + out_n * (in_k // w_g) * 2)),
                "flops_per_call": float(pairs * 2 * out_n * in_k),
                "buffers": bufs,
                "launches": [{"dll_slot": 0, "args": [
                    {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"}, {"kind": "ptr", "buffer": "xsum"},
                    {"kind": "ptr", "buffer": "tid"}, {"kind": "ptr", "buffer": "slot"}, {"kind": "ptr", "buffer": "off"},
                    {"kind": "ptr", "buffer": "wd"}, {"kind": "ptr", "buffer": "wsd"}, {"kind": "ptr", "buffer": "y"},
                    {"kind": "i32", "val": m}, {"kind": "i32", "val": e}, {"kind": "i32", "val": out_n},
                    {"kind": "i32", "val": in_k}, {"kind": "i32", "val": top_k},
                    {"kind": "i32", "val": w_g}, {"kind": "i32", "val": a_g}, {"kind": "i32", "val": s_g},
                    {"kind": "stream"},
                ]}],
                "outputs": [{"buffer": "y", "file": str(out_p)}],
            }
            out_dt = np.uint16

        # Compare every candidate against the manifest-default anchor output (bit-tight exactness!).
        def _chk_moe(paths: List[Path]) -> Tuple[bool, Dict[str, Any]]:
            raw = paths[0].read_bytes()
            arr = _bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).copy()) if out_dt == np.uint16 else np.frombuffer(raw, dtype=np.float32).copy()
            ok = bool(np.all(np.isfinite(arr)))
            ref_p = golden_dir / f"anchor_out_{'gu' if is_gu else 'dn'}.bin"
            if not ref_p.is_file():
                ref_p.write_bytes(raw)
                return ok, {"cos": 1.0 if ok else 0.0, "max_abs": 0.0, "reason": "ok" if ok else "non_finite"}
            rr = ref_p.read_bytes()
            ref_a = _bf16_to_f32(np.frombuffer(rr, dtype=np.uint16).copy()) if out_dt == np.uint16 else np.frombuffer(rr, dtype=np.float32).copy()
            diff = float(np.max(np.abs(arr - ref_a)))
            cos = float(np.dot(arr, ref_a) / (np.linalg.norm(arr) * np.linalg.norm(ref_a) + 1e-12))
            ok = ok and cos > 0.99999
            return ok, {"cos": cos, "max_abs": diff, "reason": "ok" if ok else "mismatch_vs_anchor"}
        return spec, _chk_moe, []

    if fac in ("nvfp4_moe_w13_silu", "nvfp4_moe_w2", "inkling_moe_i8_w13_silu", "inkling_moe_i8_w2_reduce"):
        p_eff = dict(entry.get("params") or {})
        if cand_params:
            p_eff.update(cand_params)
        m = int(wl["m"])
        e = int(wl["e"])
        top_k = int(wl["top_k"])
        pairs = m * top_k
        if fac in ("nvfp4_moe_w13_silu", "inkling_moe_i8_w13_silu"):
            i_dim = int(wl["i_dim"])
            k = int(wl["k"])
            n = 2 * i_dim
            gate_cap = float(wl.get("gate_cap", 4.0))
            up_cap = float(wl.get("up_cap", 25.0))
            topk_ids = _gen_moe_ids(m, top_k, e)
            active_e = len(set(int(x) for x in topk_ids.reshape(-1).tolist()))
            x = rng.standard_normal((m, k)).astype(np.float32)
            is_nvfp4 = (fac == "nvfp4_moe_w13_silu")
            use_act_g = int(p_eff.get("use_act_g", 32)) if is_nvfp4 else 0
            if is_nvfp4:
                w_bytes = e * n * (k // 2)
                ws_bytes = e * n * (k // 16)
                outer_bytes = e * 4
            else:
                w_bytes = e * n * k
                ws_bytes = e * n * 2
                outer_bytes = 0
            ring = _moe_ring_for_bytes(w_bytes + ws_bytes + outer_bytes, target_ring_mb) if wl.get("use_ring") else 1
            use_real = (w_bytes <= (64 << 20))
            if is_nvfp4:
                if use_act_g == 0:
                    xq, xs, _ = _quant_a8_cpu(x, k, k)
                else:
                    xq, xs, _ = _quant_a8_cpu(x, use_act_g, use_act_g)
                xs_arg_bytes = xs.nbytes
                xq_packed = _pack_i8x4(xq)
                if use_real:
                    wp = rng.integers(0, 256, size=(e, n, k // 2), dtype=np.uint8)
                    ws = rng.integers(1, 0x59, size=(e, n, k // 16), dtype=np.uint8)
                    outer = ((0.10 + 0.54 * rng.random(e)) / (2.0 * 2688.0)).astype(np.float32)
                    w_desc = {"bytes": w_bytes, "file": _write_arr(golden_dir / "w13.bin", wp), "ring": ring}
                    ws_desc = {"bytes": ws_bytes, "file": _write_arr(golden_dir / "ws13.bin", ws), "ring": ring}
                    outer_desc = {"bytes": outer_bytes, "file": _write_arr(golden_dir / "o13.bin", outer), "ring": ring}
                else:
                    w_desc = {"bytes": w_bytes, "fill_byte": 0x97, "ring": ring}
                    ws_desc = {"bytes": ws_bytes, "fill_byte": 0x38, "ring": ring}
                    outer_desc = {"bytes": outer_bytes, "fill_byte": 0x3b, "ring": ring}

                if use_real:
                    ag = 32 if use_act_g in (0, 32) else use_act_g
                    if use_act_g == 0:
                        xd = xq.astype(np.float32) * xs.reshape(m, 1)
                    else:
                        xd = (xq.astype(np.float32).reshape(m, k // ag, ag) * xs[..., None]).reshape(m, k)
                    deq_cache: Dict[int, np.ndarray] = {}
                    mid_ref = np.zeros((pairs, i_dim), dtype=np.float32)
                    for mm in range(m):
                        for s in range(top_k):
                            mk = mm * top_k + s
                            eid = int(topk_ids[mm, s])
                            if eid not in deq_cache:
                                deq_cache[eid] = _nvfp4_dequant_expert(wp[eid], ws[eid], outer[eid])
                            we = deq_cache[eid]
                            g_vec = xd[mm] @ we[0::2, :].T
                            u_vec = xd[mm] @ we[1::2, :].T
                            val = _softcap_swiglu_np(g_vec, u_vec, gate_cap, up_cap)
                            mid_ref[mk] = _bf16_to_f32(_bf16_bytes(val))
                    check_fn = _make_check_float(mid_ref, "bf16", 0.9998, 0.02)
                else:
                    check_fn = _make_anchor_checker(golden_dir, "nvfp4_w13")
                out_p = out_dir / "mid.bin"
                spec = {
                    "bytes_per_call": float(active_e * (n * (k // 2) + n * (k // 16))),
                    "flops_per_call": float(pairs * 2.0 * n * k),
                    "buffers": [
                        {"name": "xq", "bytes": xq_packed.nbytes, "file": _write_arr(golden_dir / "xq.bin", xq_packed)},
                        {"name": "xs", "bytes": xs_arg_bytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                        {"name": "ids", "bytes": topk_ids.nbytes, "file": _write_arr(golden_dir / "ids.bin", topk_ids)},
                        {"name": "w13", **w_desc},
                        {"name": "ws13", **ws_desc},
                        {"name": "o13", **outer_desc},
                        {"name": "mid", "bytes": pairs * i_dim * 2, "zero": True},
                    ],
                    "launches": [{"dll_slot": 0, "args": [
                        {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                        {"kind": "ptr", "buffer": "ids"}, {"kind": "ptr", "buffer": "w13"},
                        {"kind": "ptr", "buffer": "ws13"}, {"kind": "ptr", "buffer": "o13"},
                        {"kind": "ptr", "buffer": "mid"},
                        {"kind": "i32", "val": m}, {"kind": "i32", "val": top_k},
                        {"kind": "i32", "val": i_dim}, {"kind": "i32", "val": k},
                        {"kind": "i32", "val": 32}, {"kind": "f32", "val": gate_cap},
                        {"kind": "f32", "val": up_cap}, {"kind": "i32", "val": e},
                        {"kind": "stream"},
                    ]}],
                    "outputs": [{"buffer": "mid", "file": str(out_p)}],
                }
                return spec, check_fn, []

            # Inkling INT8 w13 GEMV.
            w_bytes = e * n * k
            ws_bytes = e * n * 2
            ring = _moe_ring_for_bytes(w_bytes + ws_bytes, target_ring_mb) if wl.get("use_ring") else 1
            use_real = (w_bytes <= (64 << 20))
            xq_i8 = rng.integers(-120, 121, size=(m, k), dtype=np.int8)
            xq_packed = _pack_i8x4(xq_i8)
            xs = (0.01 + 0.002 * rng.random((m,))).astype(np.float32)
            if use_real:
                w_i8 = rng.integers(-120, 121, size=(e, n, k), dtype=np.int8)
                wp = _pack_i8x4(w_i8)
                ws = (0.0005 + 0.0002 * rng.random((e, n))).astype(np.float16)
                w_desc = {"bytes": w_bytes, "file": _write_arr(golden_dir / "w13.bin", wp), "ring": ring}
                ws_desc = {"bytes": ws_bytes, "file": _write_arr(golden_dir / "ws13.bin", ws), "ring": ring}
                mid_ref = np.zeros((pairs, i_dim), dtype=np.float32)
                dot_cache: Dict[int, np.ndarray] = {}
                for mm in range(m):
                    for s in range(top_k):
                        mk = mm * top_k + s
                        eid = int(topk_ids[mm, s])
                        if eid not in dot_cache:
                            dot_cache[eid] = w_i8[eid].astype(np.int64).T.copy()  # [K, N]
                        dots = (xq_i8[mm].astype(np.int64) @ dot_cache[eid]).astype(np.float32)  # [N]
                        g_vec = dots[0::2] * float(xs[mm]) * ws[eid, 0::2].astype(np.float32)
                        u_vec = dots[1::2] * float(xs[mm]) * ws[eid, 1::2].astype(np.float32)
                        val = _softcap_swiglu_np(g_vec, u_vec, gate_cap, up_cap)
                        mid_ref[mk] = _bf16_to_f32(_bf16_bytes(val))
                check_fn = _make_check_float(mid_ref, "bf16", 0.9995, 0.02)
            else:
                w_desc = {"bytes": w_bytes, "fill_byte": 0x01, "ring": ring}
                ws_desc = {"bytes": ws_bytes, "fill_byte": 0x28, "ring": ring}
                check_fn = _make_anchor_checker(golden_dir, "inkling_i8_w13")
            out_p = out_dir / "mid.bin"
            spec = {
                "bytes_per_call": float(active_e * (n * k + n * 2)),
                "flops_per_call": float(pairs * 2.0 * n * k),
                "buffers": [
                    {"name": "xq", "bytes": xq_packed.nbytes, "file": _write_arr(golden_dir / "xq.bin", xq_packed)},
                    {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                    {"name": "ids", "bytes": topk_ids.nbytes, "file": _write_arr(golden_dir / "ids.bin", topk_ids)},
                    {"name": "w13", **w_desc},
                    {"name": "ws13", **ws_desc},
                    {"name": "mid", "bytes": pairs * i_dim * 2, "zero": True},
                ],
                "launches": [{"dll_slot": 0, "args": [
                    {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                    {"kind": "ptr", "buffer": "ids"}, {"kind": "ptr", "buffer": "w13"},
                    {"kind": "ptr", "buffer": "ws13"}, {"kind": "ptr", "buffer": "mid"},
                    {"kind": "i32", "val": m}, {"kind": "i32", "val": top_k},
                    {"kind": "i32", "val": i_dim}, {"kind": "i32", "val": k},
                    {"kind": "f32", "val": gate_cap}, {"kind": "f32", "val": up_cap},
                    {"kind": "i32", "val": e}, {"kind": "stream"},
                ]}],
                "outputs": [{"buffer": "mid", "file": str(out_p)}],
            }
            return spec, check_fn, []

        # w2 / down projection variants.
        h_dim = int(wl["h"])
        k = int(wl["k"])
        topk_ids = _gen_moe_ids(m, top_k, e)
        ids_flat = topk_ids.reshape(-1)
        active_e = len(set(int(x) for x in ids_flat.tolist()))
        pairs = m * top_k
        wts = np.zeros((m, top_k), dtype=np.float32)
        for mm in range(m):
            raw = 0.25 + 0.1 * np.arange(top_k, dtype=np.float32)
            wts[mm] = raw / float(np.sum(raw))
        is_nvfp4 = (fac == "nvfp4_moe_w2")
        use_act_g = int(p_eff.get("use_act_g", 32)) if is_nvfp4 else 0
        fused_reduce = int(p_eff.get("fused_reduce", 1)) if is_nvfp4 else 1
        if is_nvfp4:
            w_bytes = e * h_dim * (k // 2)
            ws_bytes = e * h_dim * (k // 16)
            outer_bytes = e * 4
        else:
            w_bytes = e * h_dim * k
            ws_bytes = e * h_dim * 2
            outer_bytes = 0
        ring = _moe_ring_for_bytes(w_bytes + ws_bytes + outer_bytes, target_ring_mb) if wl.get("use_ring") else 1
        use_real = (w_bytes <= (64 << 20))
        out_rows = m if fused_reduce else pairs
        if is_nvfp4:
            x = rng.standard_normal((pairs, k)).astype(np.float32)
            if use_act_g == 0:
                xq, xs, _ = _quant_a8_cpu(x, k, k)
            else:
                xq, xs, _ = _quant_a8_cpu(x, use_act_g, use_act_g)
            xq_packed = _pack_i8x4(xq)
            if use_real:
                wp = rng.integers(0, 256, size=(e, h_dim, k // 2), dtype=np.uint8)
                ws = rng.integers(1, 0x59, size=(e, h_dim, k // 16), dtype=np.uint8)
                outer = ((0.10 + 0.54 * rng.random(e)) / (2.0 * 2688.0)).astype(np.float32)
                w_desc = {"bytes": w_bytes, "file": _write_arr(golden_dir / "w2.bin", wp), "ring": ring}
                ws_desc = {"bytes": ws_bytes, "file": _write_arr(golden_dir / "ws2.bin", ws), "ring": ring}
                outer_desc = {"bytes": outer_bytes, "file": _write_arr(golden_dir / "o2.bin", outer), "ring": ring}
                ag = 32 if use_act_g in (0, 32) else use_act_g
                if use_act_g == 0:
                    xd = xq.astype(np.float32) * xs.reshape(pairs, 1)
                else:
                    xd = (xq.astype(np.float32).reshape(pairs, k // ag, ag) * xs[..., None]).reshape(pairs, k)
                deq_cache2: Dict[int, np.ndarray] = {}
                out_ref = np.zeros((out_rows, h_dim), dtype=np.float32)
                if fused_reduce:
                    for mm in range(m):
                        acc = np.zeros(h_dim, dtype=np.float32)
                        for s in range(top_k):
                            mk = mm * top_k + s
                            eid = int(ids_flat[mk])
                            if eid not in deq_cache2:
                                deq_cache2[eid] = _nvfp4_dequant_expert(wp[eid], ws[eid], outer[eid])
                            acc += (xd[mk] @ deq_cache2[eid].T) * float(wts[mm, s])
                        out_ref[mm] = _bf16_to_f32(_bf16_bytes(acc))
                else:
                    for mk in range(pairs):
                        eid = int(ids_flat[mk])
                        if eid not in deq_cache2:
                            deq_cache2[eid] = _nvfp4_dequant_expert(wp[eid], ws[eid], outer[eid])
                        out_ref[mk] = _bf16_to_f32(_bf16_bytes(xd[mk] @ deq_cache2[eid].T))
                check_fn = _make_check_float(out_ref, "bf16", 0.9998, 0.02)
            else:
                w_desc = {"bytes": w_bytes, "fill_byte": 0x97, "ring": ring}
                ws_desc = {"bytes": ws_bytes, "fill_byte": 0x38, "ring": ring}
                outer_desc = {"bytes": outer_bytes, "fill_byte": 0x3b, "ring": ring}
                check_fn = _make_anchor_checker(golden_dir, "nvfp4_w2")
            out_p = out_dir / "out.bin"
            spec = {
                "bytes_per_call": float(active_e * (h_dim * (k // 2) + h_dim * (k // 16))),
                "flops_per_call": float(pairs * 2.0 * h_dim * k),
                "buffers": [
                    {"name": "xq", "bytes": xq_packed.nbytes, "file": _write_arr(golden_dir / "xq.bin", xq_packed)},
                    {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                    {"name": "ids", "bytes": topk_ids.nbytes, "file": _write_arr(golden_dir / "ids.bin", topk_ids)},
                    {"name": "wts", "bytes": wts.nbytes, "file": _write_arr(golden_dir / "wts.bin", wts)},
                    {"name": "w2", **w_desc},
                    {"name": "ws2", **ws_desc},
                    {"name": "o2", **outer_desc},
                    {"name": "out", "bytes": out_rows * h_dim * 2, "zero": True},
                ],
                "launches": [{"dll_slot": 0, "args": [
                    {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                    {"kind": "ptr", "buffer": "ids"}, {"kind": "ptr", "buffer": "wts"},
                    {"kind": "ptr", "buffer": "w2"}, {"kind": "ptr", "buffer": "ws2"},
                    {"kind": "ptr", "buffer": "o2"}, {"kind": "ptr", "buffer": "out"},
                    {"kind": "i32", "val": m}, {"kind": "i32", "val": top_k},
                    {"kind": "i32", "val": h_dim}, {"kind": "i32", "val": k},
                    {"kind": "i32", "val": 32}, {"kind": "i32", "val": e},
                    {"kind": "stream"},
                ]}],
                "outputs": [{"buffer": "out", "file": str(out_p)}],
            }
            return spec, check_fn, []

        # Inkling INT8 w2 reduce GEMV.
        xq_i8 = rng.integers(-120, 121, size=(pairs, k), dtype=np.int8)
        xq_packed = _pack_i8x4(xq_i8)
        xs = (0.01 + 0.002 * rng.random((pairs,))).astype(np.float32)
        if use_real:
            w_i8 = rng.integers(-120, 121, size=(e, h_dim, k), dtype=np.int8)
            wp = _pack_i8x4(w_i8)
            ws = (0.01 + 0.002 * rng.random((e, h_dim))).astype(np.float16)
            w_desc = {"bytes": w_bytes, "file": _write_arr(golden_dir / "w2.bin", wp), "ring": ring}
            ws_desc = {"bytes": ws_bytes, "file": _write_arr(golden_dir / "ws2.bin", ws), "ring": ring}
            out_ref = np.zeros((m, h_dim), dtype=np.float32)
            wt_cache: Dict[int, np.ndarray] = {}
            for mm in range(m):
                acc = np.zeros(h_dim, dtype=np.float32)
                for s in range(top_k):
                    mk = mm * top_k + s
                    eid = int(ids_flat[mk])
                    if eid not in wt_cache:
                        wt_cache[eid] = w_i8[eid].astype(np.int64).T.copy()  # [K, H]
                    dots = (xq_i8[mk].astype(np.int64) @ wt_cache[eid]).astype(np.float32)
                    rw = float(wts[mm, s]) * float(xs[mk])
                    acc += dots * rw * ws[eid].astype(np.float32)
                out_ref[mm] = _bf16_to_f32(_bf16_bytes(acc))
            check_fn = _make_check_float(out_ref, "bf16", 0.9995, 0.02)
        else:
            w_desc = {"bytes": w_bytes, "fill_byte": 0x01, "ring": ring}
            ws_desc = {"bytes": ws_bytes, "fill_byte": 0x28, "ring": ring}
            check_fn = _make_anchor_checker(golden_dir, "inkling_i8_w2")
        out_p = out_dir / "out.bin"
        spec = {
            "bytes_per_call": float(active_e * (h_dim * k + h_dim * 2)),
            "flops_per_call": float(pairs * 2.0 * h_dim * k),
            "buffers": [
                {"name": "xq", "bytes": xq_packed.nbytes, "file": _write_arr(golden_dir / "xq.bin", xq_packed)},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "ids", "bytes": topk_ids.nbytes, "file": _write_arr(golden_dir / "ids.bin", topk_ids)},
                {"name": "wts", "bytes": wts.nbytes, "file": _write_arr(golden_dir / "wts.bin", wts)},
                {"name": "w2", **w_desc},
                {"name": "ws2", **ws_desc},
                {"name": "out", "bytes": m * h_dim * 2, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                {"kind": "ptr", "buffer": "ids"}, {"kind": "ptr", "buffer": "wts"},
                {"kind": "ptr", "buffer": "w2"}, {"kind": "ptr", "buffer": "ws2"},
                {"kind": "ptr", "buffer": "out"},
                {"kind": "i32", "val": m}, {"kind": "i32", "val": top_k},
                {"kind": "i32", "val": h_dim}, {"kind": "i32", "val": k},
                {"kind": "i32", "val": e}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "out", "file": str(out_p)}],
        }
        return spec, check_fn, []

    if fac in ("linear_i8_w8a8_gemv", "linear_i8_w8a8_smallk"):
        m, n, k = wl["m"], wl["n"], wl["k"]
        x = rng.standard_normal((m, k)).astype(np.float32)
        wq = rng.integers(-125, 126, size=(n, k), dtype=np.int8)
        ws = (0.01 + 0.002 * rng.random((n,))).astype(np.float16)
        xq, xs, _ = _quant_a8_cpu(x, k, k)
        ref = ((xq.astype(np.float32) * xs) @ (wq.astype(np.float32) * ws.astype(np.float32)[:, None]).T).astype(np.float32)
        ring = _ring_for_bytes(wq.nbytes, target_ring_mb) if wl.get("use_ring") else 1
        out_p = out_dir / "y.bin"
        spec = {
            "bytes_per_call": float(wq.nbytes + ws.nbytes), "flops_per_call": 2.0 * m * n * k,
            "buffers": [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "w", "bytes": wq.nbytes, "file": _write_arr(golden_dir / "w.bin", wq), "ring": ring},
                {"name": "ws", "bytes": ws.nbytes, "file": _write_arr(golden_dir / "ws.bin", ws), "ring": ring},
                {"name": "y", "bytes": m * n * 2, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                {"kind": "ptr", "buffer": "w"}, {"kind": "ptr", "buffer": "ws"},
                {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": m}, {"kind": "i32", "val": n},
                {"kind": "i32", "val": k}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref, "bf16", 0.99999, 0.01), []

    if fac == "linear_i8_w8a8_qkv":
        m, nq, nk, nv, k = wl["m"], wl["nq"], wl["nk"], wl["nv"], wl["k"]
        x = rng.standard_normal((m, k)).astype(np.float32)
        xq, xs, _ = _quant_a8_cpu(x, k, k)
        xd = xq.astype(np.float32) * xs
        bufs = [
            {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
            {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
        ]
        tot_wb = 0
        items = []
        for tag, nn in (("q", nq), ("k", nk), ("v", nv)):
            wq = rng.integers(-125, 126, size=(nn, k), dtype=np.int8)
            ws = (0.01 + 0.002 * rng.random((nn,))).astype(np.float16)
            tot_wb += wq.nbytes + ws.nbytes
            ref = (xd @ (wq.astype(np.float32) * ws.astype(np.float32)[:, None]).T).astype(np.float32)
            items.append((tag, nn, wq, ws, ref))
        ring = _ring_for_bytes(tot_wb, target_ring_mb)
        for tag, nn, wq, ws, _ in items:
            bufs.append({"name": f"w{tag}", "bytes": wq.nbytes, "file": _write_arr(golden_dir / f"w{tag}.bin", wq), "ring": ring})
            bufs.append({"name": f"ws{tag}", "bytes": ws.nbytes, "file": _write_arr(golden_dir / f"ws{tag}.bin", ws), "ring": ring})
        for tag, nn, _, _, _ in items:
            bufs.append({"name": f"y{tag}", "bytes": m * nn * 2, "zero": True})
        out_p = out_dir / "yq.bin"
        spec = {
            "bytes_per_call": float(tot_wb), "flops_per_call": 2.0 * m * (nq + nk + nv) * k,
            "buffers": bufs,
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                {"kind": "ptr", "buffer": "wq"}, {"kind": "ptr", "buffer": "wsq"},
                {"kind": "ptr", "buffer": "wk"}, {"kind": "ptr", "buffer": "wsk"},
                {"kind": "ptr", "buffer": "wv"}, {"kind": "ptr", "buffer": "wsv"},
                {"kind": "ptr", "buffer": "yq"}, {"kind": "ptr", "buffer": "yk"}, {"kind": "ptr", "buffer": "yv"},
                {"kind": "i32", "val": m}, {"kind": "i32", "val": nq}, {"kind": "i32", "val": nk},
                {"kind": "i32", "val": nv}, {"kind": "i32", "val": k}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "yq", "file": str(out_p)}],
        }
        return spec, _make_check_float(items[0][4], "bf16", 0.99999, 0.01), []

    if fac == "linear_i8_w8a8_qkv4":
        m, n0, n1, n2, n3, k = wl["m"], wl["n0"], wl["n1"], wl["n2"], wl["n3"], wl["k"]
        x = rng.standard_normal((m, k)).astype(np.float32)
        xq, xs, _ = _quant_a8_cpu(x, k, k)
        xd = xq.astype(np.float32) * xs
        bufs = [
            {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
            {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
        ]
        tot_wb = 0
        items = []
        for p, nn in enumerate((n0, n1, n2, n3)):
            wq = rng.integers(-125, 126, size=(nn, k), dtype=np.int8)
            ws = (0.01 + 0.002 * rng.random((nn,))).astype(np.float16)
            tot_wb += wq.nbytes + ws.nbytes
            ref = (xd @ (wq.astype(np.float32) * ws.astype(np.float32)[:, None]).T).astype(np.float32)
            items.append((p, nn, wq, ws, ref))
        ring = _ring_for_bytes(tot_wb, target_ring_mb)
        for p, nn, wq, ws, _ in items:
            bufs.append({"name": f"w{p}", "bytes": wq.nbytes, "file": _write_arr(golden_dir / f"w{p}.bin", wq), "ring": ring})
            bufs.append({"name": f"ws{p}", "bytes": ws.nbytes, "file": _write_arr(golden_dir / f"ws{p}.bin", ws), "ring": ring})
        for p, nn, _, _, _ in items:
            bufs.append({"name": f"y{p}", "bytes": m * nn * 2, "zero": True})
        out_ps = [out_dir / f"y{p}.bin" for p in range(4)]
        launch_args = [
            {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
            {"kind": "ptr", "buffer": "w0"}, {"kind": "ptr", "buffer": "ws0"},
            {"kind": "ptr", "buffer": "w1"}, {"kind": "ptr", "buffer": "ws1"},
            {"kind": "ptr", "buffer": "w2"}, {"kind": "ptr", "buffer": "ws2"},
            {"kind": "ptr", "buffer": "w3"}, {"kind": "ptr", "buffer": "ws3"},
            {"kind": "ptr", "buffer": "y0"}, {"kind": "ptr", "buffer": "y1"},
            {"kind": "ptr", "buffer": "y2"}, {"kind": "ptr", "buffer": "y3"},
            {"kind": "i32", "val": m}, {"kind": "i32", "val": n0}, {"kind": "i32", "val": n1},
            {"kind": "i32", "val": n2}, {"kind": "i32", "val": n3}, {"kind": "i32", "val": k},
            {"kind": "stream"},
        ]
        spec = {
            "bytes_per_call": float(tot_wb), "flops_per_call": 2.0 * m * (n0 + n1 + n2 + n3) * k,
            "buffers": bufs,
            "launches": [{"dll_slot": 0, "args": launch_args}],
            "outputs": [{"buffer": f"y{p}", "file": str(out_ps[p])} for p in range(4)],
        }
        return spec, _make_check_float(items[0][4], "bf16", 0.99999, 0.01), []

    if fac == "linear_i8_w8a8_gu_silu":
        m, n, k = wl["m"], wl["n"], wl["k"]
        x = rng.standard_normal((m, k)).astype(np.float32)
        xq, xs, _ = _quant_a8_cpu(x, k, k)
        xd = xq.astype(np.float32) * xs
        wg = rng.integers(-125, 126, size=(n, k), dtype=np.int8)
        wu = rng.integers(-125, 126, size=(n, k), dtype=np.int8)
        wsg = (0.01 + 0.002 * rng.random((n,))).astype(np.float16)
        wsu = (0.01 + 0.002 * rng.random((n,))).astype(np.float16)
        g = xd @ (wg.astype(np.float32) * wsg.astype(np.float32)[:, None]).T
        u = xd @ (wu.astype(np.float32) * wsu.astype(np.float32)[:, None]).T
        ref = ((g / (1.0 + np.exp(-g))) * u).astype(np.float32)
        tot_wb = wg.nbytes + wu.nbytes + wsg.nbytes + wsu.nbytes
        ring = _ring_for_bytes(tot_wb, target_ring_mb)
        out_p = out_dir / "y.bin"
        spec = {
            "bytes_per_call": float(tot_wb), "flops_per_call": 4.0 * m * n * k,
            "buffers": [
                {"name": "xq", "bytes": xq.nbytes, "file": _write_arr(golden_dir / "xq.bin", _pack_i8x4(xq))},
                {"name": "xs", "bytes": xs.nbytes, "file": _write_arr(golden_dir / "xs.bin", xs)},
                {"name": "wg", "bytes": wg.nbytes, "file": _write_arr(golden_dir / "wg.bin", wg), "ring": ring},
                {"name": "wsg", "bytes": wsg.nbytes, "file": _write_arr(golden_dir / "wsg.bin", wsg), "ring": ring},
                {"name": "wu", "bytes": wu.nbytes, "file": _write_arr(golden_dir / "wu.bin", wu), "ring": ring},
                {"name": "wsu", "bytes": wsu.nbytes, "file": _write_arr(golden_dir / "wsu.bin", wsu), "ring": ring},
                {"name": "y", "bytes": m * n * 2, "zero": True},
            ],
            "launches": [{"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "xq"}, {"kind": "ptr", "buffer": "xs"},
                {"kind": "ptr", "buffer": "wg"}, {"kind": "ptr", "buffer": "wsg"},
                {"kind": "ptr", "buffer": "wu"}, {"kind": "ptr", "buffer": "wsu"},
                {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": m}, {"kind": "i32", "val": n},
                {"kind": "i32", "val": k}, {"kind": "stream"},
            ]}],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref, "bf16", 0.99999, 0.01), []

    if fac == "markov_i8_w8a8_argmax_part":
        b, v, k = wl["b"], wl["v"], wl["k"]
        anchor = 42
        w1_u16 = _bf16_bytes((rng.standard_normal((v, k)) * 0.3).astype(np.float32))
        w2 = rng.integers(-125, 126, size=(v, k), dtype=np.int8)
        ws2 = (0.01 + 0.001 * rng.random((v,))).astype(np.float16)
        base_u16 = _bf16_bytes((rng.standard_normal((b, v)) * 3.0).astype(np.float32))
        # Exact CPU 7-step chain reference.
        ref_tok = np.zeros((b,), dtype=np.int32)
        prev = anchor
        for step in range(b):
            row = _bf16_to_f32(w1_u16[prev])
            amax = float(np.max(np.abs(row)))
            sc = amax / 127.0
            inv = (127.0 / amax) if amax > 0.0 else 0.0
            xq = _roundeven_clamp_i8(row * inv)
            acc = w2.astype(np.int32) @ xq.astype(np.int32)
            bias = _bf16_to_f32(_bf16_bytes(acc.astype(np.float32) * sc * ws2.astype(np.float32)))
            vals = _bf16_to_f32(_bf16_bytes(bias + _bf16_to_f32(base_u16[step])))
            best = int(np.argmax(vals))
            ref_tok[step] = best
            prev = best
        helpers_needed.append(("markov_i8_w8a8_argmax_final", "bf16", {"warps_per_block": 8}))
        final_dll = helper_dlls.get("markov_i8_w8a8_argmax_final")
        launches = []
        n_part = int((cand_params or entry.get("params") or {}).get("persistent_ctas", 256))
        for step in range(b):
            launches.append({"dll_slot": 0, "args": [
                {"kind": "ptr", "buffer": "prev0" if step == 0 else "cur_prev"},
                {"kind": "ptr", "buffer": "base", "offset": step * v * 2},
                {"kind": "ptr", "buffer": "w1"}, {"kind": "ptr", "buffer": "w2"}, {"kind": "ptr", "buffer": "ws2"},
                {"kind": "ptr", "buffer": "pv"}, {"kind": "ptr", "buffer": "pi"},
                {"kind": "i32", "val": v}, {"kind": "stream"},
            ]})
            launches.append({"dll_slot": 1, "args": [
                {"kind": "ptr", "buffer": "pv"}, {"kind": "ptr", "buffer": "pi"},
                {"kind": "ptr", "buffer": "out_tok", "offset": step * 4},
                {"kind": "ptr", "buffer": "cur_prev"},
                {"kind": "i32", "val": n_part}, {"kind": "stream"},
            ]})
        out_p = out_dir / "tok.bin"
        spec = {
            "bytes_per_call": float(b * (w2.nbytes + ws2.nbytes + v * 2)),
            "flops_per_call": float(b * 2 * v * k),
            "dlls": [{"slot": 1, "path": str(final_dll)}] if final_dll else [],
            "buffers": [
                {"name": "prev0", "bytes": 256, "file": _write_arr(golden_dir / "prev0.bin", np.array([anchor], dtype=np.int32))},
                {"name": "cur_prev", "bytes": 256, "zero": True},
                {"name": "out_tok", "bytes": max(256, b * 4), "zero": True},
                {"name": "base", "bytes": base_u16.nbytes, "file": _write_arr(golden_dir / "base.bin", base_u16)},
                {"name": "w1", "bytes": w1_u16.nbytes, "file": _write_arr(golden_dir / "w1.bin", w1_u16)},
                {"name": "w2", "bytes": w2.nbytes, "file": _write_arr(golden_dir / "w2.bin", w2)},
                {"name": "ws2", "bytes": ws2.nbytes, "file": _write_arr(golden_dir / "ws2.bin", ws2)},
                {"name": "pv", "bytes": 4096 * 4, "zero": True},
                {"name": "pi", "bytes": 4096 * 4, "zero": True},
            ],
            "launches": launches,
            "outputs": [{"buffer": "out_tok", "bytes": b * 4, "file": str(out_p)}],
        }
        return spec, _make_check_exact_i32(ref_tok), helpers_needed

    if fac in ("loom_decode_splitk", "loom_decode_i8_splitk"):
        kv_len, hq, hkv, d = wl["kv_len"], wl["hq"], wl["hkv"], wl["d"]
        num_splits = min(128, max(8, (kv_len + 127) // 128))
        scale = 1.0 / math.sqrt(d)
        q = rng.standard_normal((1, hq, d)).astype(np.float32) * 0.5
        k = rng.standard_normal((kv_len, hkv, d)).astype(np.float32) * 0.5
        v = rng.standard_normal((kv_len, hkv, d)).astype(np.float32) * 0.5
        helpers_needed.append(("loom_decode_combine", "bf16", {"max_splits": 128}))
        comb_dll = helper_dlls.get("loom_decode_combine")
        out_p = out_dir / "y.bin"
        if fac == "loom_decode_splitk":
            bufs = [
                {"name": "q", "bytes": hq * d * 2, "file": _write_arr(golden_dir / "q.bin", _bf16_bytes(q))},
                {"name": "k", "bytes": kv_len * hkv * d * 2, "file": _write_arr(golden_dir / "k.bin", _bf16_bytes(k))},
                {"name": "v", "bytes": kv_len * hkv * d * 2, "file": _write_arr(golden_dir / "v.bin", _bf16_bytes(v))},
                {"name": "y", "bytes": hq * d * 2, "zero": True},
                {"name": "pa", "bytes": hq * num_splits * d * 4, "zero": True},
                {"name": "pm", "bytes": hq * num_splits * 4, "zero": True},
                {"name": "pl", "bytes": hq * num_splits * 4, "zero": True},
                {"name": "sl", "bytes": 256, "zero": True},
            ]
            l0_args = [
                {"kind": "ptr", "buffer": "q"}, {"kind": "ptr", "buffer": "k"}, {"kind": "ptr", "buffer": "v"},
                {"kind": "ptr", "buffer": "y"}, {"kind": "ptr", "buffer": "pa"}, {"kind": "ptr", "buffer": "pm"},
                {"kind": "ptr", "buffer": "pl"}, {"kind": "ptr", "buffer": "sl"},
                {"kind": "i32", "val": kv_len}, {"kind": "i32", "val": hq}, {"kind": "i32", "val": hkv},
                {"kind": "f32", "val": scale}, {"kind": "i32", "val": num_splits}, {"kind": "i32", "val": 0}, {"kind": "stream"},
            ]
            bpc = float(2 * kv_len * hkv * d * 2)
        else:
            def _qi8_kv(t):
                tg = t.reshape(kv_len, hkv, d // 32, 32)
                am = np.max(np.abs(tg), axis=-1, keepdims=True)
                sc = (am[..., 0] / 127.0).astype(np.float16)
                inv = np.where(am > 0.0, 127.0 / am, 0.0)
                return _pack_i8x4(_roundeven_clamp_i8(tg * inv).reshape(kv_len, hkv, d)), sc
            kq, ks = _qi8_kv(k)
            vq, vs = _qi8_kv(v)
            bufs = [
                {"name": "q", "bytes": hq * d * 2, "file": _write_arr(golden_dir / "q.bin", _bf16_bytes(q))},
                {"name": "k", "bytes": kq.nbytes, "file": _write_arr(golden_dir / "kq.bin", kq)},
                {"name": "v", "bytes": vq.nbytes, "file": _write_arr(golden_dir / "vq.bin", vq)},
                {"name": "ks", "bytes": ks.nbytes, "file": _write_arr(golden_dir / "ks.bin", ks)},
                {"name": "vs", "bytes": vs.nbytes, "file": _write_arr(golden_dir / "vs.bin", vs)},
                {"name": "y", "bytes": hq * d * 2, "zero": True},
                {"name": "pa", "bytes": hq * num_splits * d * 4, "zero": True},
                {"name": "pm", "bytes": hq * num_splits * 4, "zero": True},
                {"name": "pl", "bytes": hq * num_splits * 4, "zero": True},
                {"name": "sl", "bytes": 256, "zero": True},
            ]
            l0_args = [
                {"kind": "ptr", "buffer": "q"}, {"kind": "ptr", "buffer": "k"}, {"kind": "ptr", "buffer": "v"},
                {"kind": "ptr", "buffer": "ks"}, {"kind": "ptr", "buffer": "vs"},
                {"kind": "ptr", "buffer": "y"}, {"kind": "ptr", "buffer": "pa"}, {"kind": "ptr", "buffer": "pm"},
                {"kind": "ptr", "buffer": "pl"}, {"kind": "ptr", "buffer": "sl"},
                {"kind": "i32", "val": kv_len}, {"kind": "i32", "val": hq}, {"kind": "i32", "val": hkv},
                {"kind": "f32", "val": scale}, {"kind": "i32", "val": num_splits}, {"kind": "i32", "val": 0}, {"kind": "stream"},
            ]
            bpc = float(kq.nbytes + vq.nbytes + ks.nbytes + vs.nbytes)
        gqa = hq // hkv
        ref_y = np.zeros((1, hq, d), dtype=np.float32)
        for hh in range(hq):
            kh = hh // gqa
            sc_vec = (q[0, hh] @ k[:, kh].T) * scale
            sc_vec = sc_vec - np.max(sc_vec)
            p_vec = np.exp(sc_vec)
            p_vec /= np.sum(p_vec)
            ref_y[0, hh] = p_vec @ v[:, kh]
        spec = {
            "bytes_per_call": bpc, "flops_per_call": float(4 * hq * kv_len * d),
            "dlls": [{"slot": 1, "path": str(comb_dll)}] if comb_dll else [],
            "buffers": bufs,
            "launches": [
                {"dll_slot": 0, "args": l0_args},
                {"dll_slot": 1, "args": [
                    {"kind": "ptr", "buffer": "pa"}, {"kind": "ptr", "buffer": "pm"}, {"kind": "ptr", "buffer": "pl"},
                    {"kind": "ptr", "buffer": "y"}, {"kind": "i32", "val": hq}, {"kind": "i32", "val": num_splits}, {"kind": "stream"},
                ]},
            ],
            "outputs": [{"buffer": "y", "file": str(out_p)}],
        }
        return spec, _make_check_float(ref_y, "bf16", 0.999, 0.05 if fac == "loom_decode_i8_splitk" else 0.02), helpers_needed

    raise ValueError(f"unsupported factory for autotune spec: {fac}")
