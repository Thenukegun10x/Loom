#!/usr/bin/env python3
"""Parity test for Loom KV infrastructure: kv_append + captured sdpa@v2 decode + rollback.

Compares against CPU PyTorch FP32 reference across:
  - Prefill M=16 into KV_CAP=512
  - Step-by-step decode at pos=16, 17, 18, 19 replaying ONE captured HIP Graph
  - Speculative rollback truncate(17), then overwrite pos=17, 18 using the same graph
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _write_bf16(path: Path, t: torch.Tensor) -> None:
    path.write_bytes(t.contiguous().view(torch.uint16).numpy().tobytes())


def _read_bf16(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint16).copy()
    return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)


def _ref_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # q: [1, HQ, D], k/v: [S, HKV, D]
    qf, kf, vf = q.float(), k.float(), v.float()
    g = qf.shape[1] // kf.shape[1]
    kr = kf.repeat_interleave(g, dim=1)
    vr = vf.repeat_interleave(g, dim=1)
    scores = torch.einsum("hd,shd->hs", qf[0], kr) / math.sqrt(qf.shape[2])
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hs,shd->hd", probs, vr).unsqueeze(0)


def _check(label: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
    finite = bool(torch.isfinite(got).all().item())
    diff = (got - ref).abs()
    max_abs = float(diff.max().item()) if finite else float("inf")
    cos = float(F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item()) if finite else float("nan")
    passed = finite and max_abs <= 0.02 and cos >= 0.9999
    print(f"[{'PASS' if passed else 'FAIL'}] {label:28s}  max_abs={max_abs:.6g}  cos={cos:.8f}")
    return passed


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/windows-release/test_kv_cache.exe")
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1

    torch.manual_seed(2026)
    PREFILL, HQ, HKV, D = 16, 16, 2, 128
    pk = (torch.randn(PREFILL, HKV, D) * 0.5).bfloat16()
    pv = (torch.randn(PREFILL, HKV, D) * 0.5).bfloat16()
    sq = (torch.randn(6, HQ, D) * 0.5).bfloat16()
    sk = (torch.randn(6, HKV, D) * 0.5).bfloat16()
    sv = (torch.randn(6, HKV, D) * 0.5).bfloat16()

    # Build reference timeline matching normal decode + rollback.
    k_ref = pk.clone()
    v_ref = pv.clone()
    refs = []
    for i in range(4):
        k_ref = torch.cat([k_ref, sk[i : i + 1]], dim=0)
        v_ref = torch.cat([v_ref, sv[i : i + 1]], dim=0)
        refs.append(_ref_decode(sq[i : i + 1], k_ref, v_ref))
    # Rollback to length 17, then append steps 4 and 5 at pos=17, 18.
    k_ref = k_ref[:17]
    v_ref = v_ref[:17]
    for i in (4, 5):
        k_ref = torch.cat([k_ref, sk[i : i + 1]], dim=0)
        v_ref = torch.cat([v_ref, sv[i : i + 1]], dim=0)
        refs.append(_ref_decode(sq[i : i + 1], k_ref, v_ref))

    with tempfile.TemporaryDirectory(prefix="loom_kv_parity_") as td:
        d = Path(td)
        _write_bf16(d / "prefill_k.bin", pk)
        _write_bf16(d / "prefill_v.bin", pv)
        _write_bf16(d / "steps_q.bin", sq)
        _write_bf16(d / "steps_k.bin", sk)
        _write_bf16(d / "steps_v.bin", sv)
        subprocess.run([str(exe), "--parity-dir", str(d)], check=True)

        labels = [
            "decode_pos_16",
            "decode_pos_17",
            "decode_pos_18",
            "decode_pos_19",
            "rollback_pos_17",
            "rollback_pos_18",
        ]
        ok = True
        for i, label in enumerate(labels):
            got = _read_bf16(d / f"out_{i}.bin", (1, HQ, D)).float()
            if not _check(label, got, refs[i]):
                ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
