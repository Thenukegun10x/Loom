#!/usr/bin/env python3
"""Parity test for Loom Prefill INT8 (Q/K i8 smooth_k + P u8 + V i8, D=128) vs CPU PyTorch FP32.

Covers:
  - Causal dense prefill (S=64, 100 [ragged], 128, 512, 1024)
  - Non-causal full attention (S=256)
  - Chunked prefill bottom-right causal (M=128, KV=320)
  - Block-straddling causal tiles (G=8 and G=16 where CTA spans 64-tok boundary)
  - Outlier K/V channels (verifies SmoothQuant K folding + per-channel V scale)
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


def _ref_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    # q: [M, HQ, D], k/v: [KV, HKV, D]
    qf = q.float().transpose(0, 1)  # [HQ, M, D]
    kf = k.float().transpose(0, 1)  # [HKV, KV, D]
    vf = v.float().transpose(0, 1)  # [HKV, KV, D]
    M, HQ, D = q.shape
    KV, HKV, _ = k.shape
    g = HQ // HKV
    kr = kf.repeat_interleave(g, dim=0)
    vr = vf.repeat_interleave(g, dim=0)
    scores = torch.matmul(qf, kr.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        kv_start = KV - M if KV > M else 0
        qi = torch.arange(M)[:, None] + kv_start
        ki = torch.arange(KV)[None, :]
        scores = scores.masked_fill((ki > qi).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vr).transpose(0, 1).contiguous()


def _check(label: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
    finite = bool(torch.isfinite(got).all().item())
    diff = (got - ref).abs()
    max_abs = float(diff.max().item()) if finite else float("inf")
    rel_l2 = float((got - ref).norm() / ref.norm().clamp_min(1e-12)) if finite else float("inf")
    cos = float(F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item()) if finite else float("nan")
    passed = finite and rel_l2 <= 0.03 and cos >= 0.9995 and max_abs <= 0.12
    print(f"[{'PASS' if passed else 'FAIL'}] {label:30s}  max_abs={max_abs:.5f}  rel_L2={rel_l2:.5f}  cos={cos:.6f}")
    return passed


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/windows-release/test_loom_prefill.exe")
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1

    torch.manual_seed(2026)
    D = 128
    cases = [
        ("causal_64", 64, 64, 16, 2, 1, False),
        ("causal_100_ragged", 100, 100, 16, 2, 1, False),
        ("causal_128", 128, 128, 16, 2, 1, False),
        ("causal_512", 512, 512, 16, 2, 1, False),
        ("causal_1024", 1024, 1024, 16, 2, 1, False),
        ("full_256", 256, 256, 16, 2, 0, False),
        ("chunk_128_320", 128, 320, 16, 2, 1, False),
        ("straddle_g8_16_65", 16, 65, 16, 2, 1, False),
        ("straddle_g8_128_129", 128, 129, 16, 2, 1, False),
        ("straddle_g16_16_65", 16, 65, 32, 2, 1, False),
        ("straddle_g16_16_70", 16, 70, 32, 2, 1, False),
        ("straddle_g16_16_129", 16, 129, 32, 2, 1, False),
        ("straddle_g16_64_129", 64, 129, 32, 2, 1, False),
        ("outlier_causal_512", 512, 512, 16, 2, 1, True),
        ("outlier_causal_1024", 1024, 1024, 16, 2, 1, True),
    ]

    with tempfile.TemporaryDirectory(prefix="loom_prefill_parity_") as td:
        d = Path(td)
        meta = []
        refs = {}
        for tag, m, kv, hq, hkv, causal, outlier in cases:
            q = torch.randn(m, hq, D) * 0.5
            k = torch.randn(kv, hkv, D) * 0.5
            v = torch.randn(kv, hkv, D) * 0.5
            if outlier:
                k[:, :, [3, 17, 65, 99]] *= 12.0
                v[:, :, [7, 41]] *= 6.0
            qb, kb, vb = q.bfloat16(), k.bfloat16(), v.bfloat16()
            _write_bf16(d / f"{tag}_q.bin", qb)
            _write_bf16(d / f"{tag}_k.bin", kb)
            _write_bf16(d / f"{tag}_v.bin", vb)
            meta.append(f"{tag} {m} {kv} {hq} {hkv} {D} {causal}")
            refs[tag] = _ref_sdpa(qb, kb, vb, bool(causal))

        (d / "meta.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
        subprocess.run([str(exe), "--parity-dir", str(d)], check=True)

        ok = True
        for tag, m, _kv, hq, _hkv, _causal, _outlier in cases:
            got = _read_bf16(d / f"{tag}_out.bin", (m, hq, D)).float()
            if not _check(tag, got, refs[tag]):
                ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
