#!/usr/bin/env python3
"""Parity test for Loom Decode (Split-KV GQA BF16, D=128) vs CPU PyTorch FP32.

Tests:
  - Single-pass path (num_splits=1): KV_CAP = 1, 17, 256
  - Split-KV + shared-LDS combine: KV_CAP = 1024, 4096, 16384, 32768
  - Device-resident INT32 seq_len mutated in-place inside a captured HIP Graph
    (KV_CAP=4096 with seq_len = 1, 17, 1337, 4096)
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


def _ref_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, valid_kv: int) -> torch.Tensor:
    # q: [1, HQ, D], k/v: [KV_CAP, HKV, D]
    qf = q.float()
    kf = k[:valid_kv].float()
    vf = v[:valid_kv].float()
    hq, hkv, d = qf.shape[1], kf.shape[1], qf.shape[2]
    g = hq // hkv
    k_rep = kf.repeat_interleave(g, dim=1)  # [valid_kv, HQ, D]
    v_rep = vf.repeat_interleave(g, dim=1)
    scores = torch.einsum("hd,shd->hs", qf[0], k_rep) / math.sqrt(d)
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hs,shd->hd", probs, v_rep).unsqueeze(0)


def _check(label: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
    finite = bool(torch.isfinite(got).all().item())
    diff = (got - ref).abs()
    max_abs = float(diff.max().item()) if finite else float("inf")
    cos = float(F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item()) if finite else float("nan")
    passed = finite and max_abs <= 0.025 and cos >= 0.9999
    print(f"[{'PASS' if passed else 'FAIL'}] {label:28s}  max_abs={max_abs:.6g}  cos={cos:.8f}")
    return passed


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/windows-release/test_loom_decode.exe")
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1

    torch.manual_seed(2026)
    HQ, HKV, D = 16, 2, 128
    # (tag, kv_cap, has_seq, seq_list)
    cases = [
        ("cap_1", 1, 0, [1]),
        ("cap_17", 17, 0, [17]),
        ("cap_256", 256, 0, [256]),
        ("cap_1024", 1024, 0, [1024]),
        ("cap_4096", 4096, 0, [4096]),
        ("cap_16384", 16384, 0, [16384]),
        ("cap_32768", 32768, 0, [32768]),
        ("cursor_4096", 4096, 1, [1, 17, 1337, 4096]),
    ]

    with tempfile.TemporaryDirectory(prefix="loom_decode_parity_") as td:
        d = Path(td)
        meta = []
        refs = {}
        for tag, kv_cap, has_seq, seq_list in cases:
            q = (torch.randn(1, HQ, D) * 0.5).bfloat16()
            k = (torch.randn(kv_cap, HKV, D) * 0.5).bfloat16()
            v = (torch.randn(kv_cap, HKV, D) * 0.5).bfloat16()
            _write_bf16(d / f"{tag}_q.bin", q)
            _write_bf16(d / f"{tag}_k.bin", k)
            _write_bf16(d / f"{tag}_v.bin", v)
            meta.append(f"{tag} {kv_cap} {HQ} {HKV} {D} {has_seq} {seq_list[0]}")
            if has_seq and len(seq_list) > 1:
                (d / f"{tag}_seq2.txt").write_text("\n".join(str(x) for x in seq_list[1:]) + "\n", encoding="utf-8")
            refs[tag] = [_ref_decode(q, k, v, sv) for sv in seq_list]

        (d / "meta.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
        subprocess.run([str(exe), "--parity-dir", str(d)], check=True)

        ok = True
        for tag, _kv_cap, _has_seq, seq_list in cases:
            for i, sv in enumerate(seq_list):
                fname = f"{tag}_out.bin" if i == 0 else f"{tag}_out{i + 1}.bin"
                got = _read_bf16(d / fname, (1, HQ, D)).float()
                if not _check(f"{tag} (seq={sv})", got, refs[tag][i]):
                    ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
