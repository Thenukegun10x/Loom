#!/usr/bin/env python3
"""M4 parity check: synthetic MiniCPM5-shaped single transformer block.

Compares Loom's compiled static graph (core@v1 + core.reshape@v2 zero-copy views
+ HIP Graph capture/replay with live input/pos_ids mutation) against CPU PyTorch.
Loom itself links zero Python and zero PyTorch.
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


_TORCH_DTYPE = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}

# BF16 has 7 mantissa bits (~7.8e-3 relative precision); a full block chains
# 7 matmuls, 2 RMSNorms, RoPE, causal SDPA, SwiGLU, and 2 residual adds.
_TOL = {
    "fp32": {"atol": 1e-4, "rtol": 1e-4, "min_cos": 0.99999},
    "bf16": {"atol": 5e-2, "rtol": 5e-2, "min_cos": 0.999},
}


def _write_tensor(path: Path, t: torch.Tensor) -> None:
    if t.dtype == torch.bfloat16:
        path.write_bytes(t.contiguous().view(torch.uint16).numpy().tobytes())
    elif t.dtype == torch.int32:
        path.write_bytes(t.contiguous().numpy().astype(np.int32, copy=False).tobytes())
    else:
        path.write_bytes(t.contiguous().numpy().tobytes())


def _read_tensor(path: Path, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    raw = path.read_bytes()
    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).reshape(shape)


def _build_rope_tables(cos_len: int, head_dim: int, theta: float, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    half_d = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    pos = torch.arange(cos_len, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)  # [cos_len, D/2]
    return torch.cos(freqs).float().to(dtype), torch.sin(freqs).float().to(dtype)


def _apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
    # x: [M, H, D], cos/sin: [cos_len, D/2], pos_ids: [M]
    c = cos[pos_ids].unsqueeze(1)  # [M, 1, D/2]
    s = sin[pos_ids].unsqueeze(1)
    x0, x1 = x.chunk(2, dim=-1)
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return torch.cat([y0, y1], dim=-1)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x * inv * w


def _ref_block(
    x: torch.Tensor,
    nw1: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_ids: torch.Tensor,
    nw2: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    hq: int,
    hkv: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    # Compute in FP32 to match Loom kernels' FP32 accumulation.
    xf = x.float()
    M = xf.shape[0]
    norm1 = _rmsnorm(xf, nw1.float(), eps)
    q = F.linear(norm1, wq.float()).view(M, hq, head_dim)
    k = F.linear(norm1, wk.float()).view(M, hkv, head_dim)
    v = F.linear(norm1, wv.float()).view(M, hkv, head_dim)

    qr = _apply_rope_half(q, cos.float(), sin.float(), pos_ids.long())
    kr = _apply_rope_half(k, cos.float(), sin.float(), pos_ids.long())

    group = hq // hkv
    k_rep = kr.repeat_interleave(group, dim=1)  # [M, HQ, D]
    v_rep = v.repeat_interleave(group, dim=1)

    # [HQ, M, D]
    qt = qr.transpose(0, 1)
    kt = k_rep.transpose(0, 1)
    vt = v_rep.transpose(0, 1)
    scores = torch.matmul(qt, kt.transpose(-2, -1)) / math.sqrt(head_dim)
    if M > 1:
        mask = torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    attn = torch.matmul(probs, vt).transpose(0, 1).contiguous().view(M, hq * head_dim)

    o = F.linear(attn, wo.float())
    h = xf + o
    norm2 = _rmsnorm(h, nw2.float(), eps)
    gate = F.linear(norm2, wg.float())
    up = F.linear(norm2, wu.float())
    act = F.silu(gate) * up
    down = F.linear(act, wd.float())
    return h + down


def _report_metric(label: str, got: torch.Tensor, ref: torch.Tensor, tol: dict[str, float]) -> bool:
    finite = torch.isfinite(got).all().item()
    diff = (got - ref).abs()
    max_abs = diff.max().item() if finite else float("inf")
    rel = diff / (ref.abs() + 1e-4)
    max_rel = rel.max().item() if finite else float("inf")
    cos = F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item() if finite else float("nan")
    allclose = bool(finite and torch.allclose(got, ref, atol=tol["atol"], rtol=tol["rtol"]))
    passed = bool(finite and allclose and cos >= tol["min_cos"])
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {label:28s}  finite={int(finite)}  max_abs={max_abs:.6g}  "
        f"max_rel={max_rel:.6g}  cos={cos:.8f}"
    )
    return passed


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/windows-release/test_block_gpu.exe")
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1

    torch.manual_seed(1234)
    rope_theta = 5_000_000.0
    # (tag, dtype, M, H, I, HQ, HKV, D, cos_len, eps, warmup, reps)
    cases = [
        ("fp32_small_m4", "fp32", 4, 64, 128, 4, 2, 16, 64, 1e-6, 5, 20),
        ("bf16_minicpm5_m1", "bf16", 1, 2048, 6144, 16, 2, 128, 256, 1e-6, 5, 20),
        ("bf16_minicpm5_m128", "bf16", 128, 2048, 6144, 16, 2, 128, 256, 1e-6, 2, 5),
    ]

    with tempfile.TemporaryDirectory(prefix="loom_m4_block_") as td:
        d = Path(td)
        meta_lines = []
        refs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for tag, dt_str, M, H, I, HQ, HKV, D, cos_len, eps, warmup, reps in cases:
            tdt = _TORCH_DTYPE[dt_str]
            inv_h = 1.0 / math.sqrt(H)
            inv_i = 1.0 / math.sqrt(I)

            x1 = (torch.randn(M, H, dtype=torch.float32) * 0.5).to(tdt)
            x2 = (torch.randn(M, H, dtype=torch.float32) * 0.5).to(tdt)
            nw1 = (torch.randn(H, dtype=torch.float32) * 0.1 + 1.0).to(tdt)
            nw2 = (torch.randn(H, dtype=torch.float32) * 0.1 + 1.0).to(tdt)
            wq = (torch.randn(HQ * D, H, dtype=torch.float32) * inv_h).to(tdt)
            wk = (torch.randn(HKV * D, H, dtype=torch.float32) * inv_h).to(tdt)
            wv = (torch.randn(HKV * D, H, dtype=torch.float32) * inv_h).to(tdt)
            wo = (torch.randn(H, HQ * D, dtype=torch.float32) * inv_h).to(tdt)
            wg = (torch.randn(I, H, dtype=torch.float32) * inv_h).to(tdt)
            wu = (torch.randn(I, H, dtype=torch.float32) * inv_h).to(tdt)
            wd = (torch.randn(H, I, dtype=torch.float32) * inv_i).to(tdt)

            cos_t, sin_t = _build_rope_tables(cos_len, D, rope_theta, tdt)
            if M == 1:
                pos1 = torch.tensor([7], dtype=torch.int32)
                pos2 = torch.tensor([42], dtype=torch.int32)
            else:
                pos1 = torch.arange(0, M, dtype=torch.int32)
                pos2 = torch.arange(16, 16 + M, dtype=torch.int32)

            prefix = d / tag
            tensors = {
                "x1": x1, "x2": x2, "nw1": nw1, "wq": wq, "wk": wk, "wv": wv, "wo": wo,
                "cos": cos_t, "sin": sin_t, "pos1": pos1, "pos2": pos2,
                "nw2": nw2, "wg": wg, "wu": wu, "wd": wd,
            }
            for name, t in tensors.items():
                _write_tensor(Path(f"{prefix}_{name}.bin"), t)

            meta_lines.append(f"{tag} {dt_str} {M} {H} {I} {HQ} {HKV} {D} {cos_len} {eps} {warmup} {reps}")

            ref1 = _ref_block(x1, nw1, wq, wk, wv, wo, cos_t, sin_t, pos1, nw2, wg, wu, wd, HQ, HKV, D, eps)
            ref2 = _ref_block(x2, nw1, wq, wk, wv, wo, cos_t, sin_t, pos2, nw2, wg, wu, wd, HQ, HKV, D, eps)
            refs[tag] = (ref1, ref2)

        (d / "meta.txt").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

        subprocess.run([str(exe), "--parity-dir", str(d)], check=True)

        ok = True
        for tag, dt_str, M, H, _I, _HQ, _HKV, _D, _cos_len, _eps, _w, _r in cases:
            tdt = _TORCH_DTYPE[dt_str]
            tol = _TOL[dt_str]
            out_lin1 = _read_tensor(d / f"{tag}_out_lin1.bin", tdt, (M, H)).float()
            out_grp1 = _read_tensor(d / f"{tag}_out_grp1.bin", tdt, (M, H)).float()
            out_grp2 = _read_tensor(d / f"{tag}_out_grp2.bin", tdt, (M, H)).float()
            ref1, ref2 = refs[tag]

            if not torch.equal(out_lin1, out_grp1):
                print(f"[FAIL] {tag}: linear != hip_graph replay #1")
                ok = False
            if not _report_metric(f"{tag} (replay1)", out_grp1, ref1, tol):
                ok = False
            if not _report_metric(f"{tag} (replay2)", out_grp2, ref2, tol):
                ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
