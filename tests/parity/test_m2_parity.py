#!/usr/bin/env python3
"""M2 parity check: compares Loom FlyDSL AOT gfx1201 outputs against CPU PyTorch.

Loom itself links zero Python and zero PyTorch; this harness writes binary
inputs, runs the standalone test_flydsl_gpu.exe binary, and checks output error.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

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


def _write_tensor(path: Path, t: torch.Tensor) -> None:
    if t.dtype == torch.bfloat16:
        path.write_bytes(t.contiguous().view(torch.uint16).numpy().tobytes())
    else:
        path.write_bytes(t.contiguous().numpy().tobytes())


def _read_tensor(path: Path, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    raw = path.read_bytes()
    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    np_dt = np.float32 if dtype == torch.float32 else np.float16
    return torch.from_numpy(np.frombuffer(raw, dtype=np_dt).copy()).reshape(shape)


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/windows-release/test_flydsl_gpu.exe")
    if not exe.is_file():
        print(f"ERROR: executable not found: {exe}", file=sys.stderr)
        return 1

    torch.manual_seed(42)
    cases = [
        ("fp32", 7, 300, 1e-6),
        ("fp16", 7, 300, 1e-5),
        ("bf16", 7, 300, 1e-5),
        ("fp32", 4, 2048, 1e-6),
        ("fp16", 4, 2048, 1e-5),
        ("bf16", 4, 2048, 1e-6),
    ]

    with tempfile.TemporaryDirectory(prefix="loom_m2_parity_") as td:
        d = Path(td)
        meta_lines = []
        refs = {}

        for dt_str, rows, cols, eps in cases:
            tdt = _TORCH_DTYPE[dt_str]
            x = torch.randn(rows, cols, dtype=torch.float32).to(tdt)
            w = (torch.randn(cols, dtype=torch.float32) * 0.25 + 1.0).to(tdt)
            b = (torch.randn(rows, cols, dtype=torch.float32) * 0.5).to(tdt)

            prefix = d / f"{dt_str}_{rows}x{cols}"
            _write_tensor(prefix.with_name(prefix.name + "_x.bin"), x)
            _write_tensor(prefix.with_name(prefix.name + "_w.bin"), w)
            _write_tensor(prefix.with_name(prefix.name + "_b.bin"), b)
            meta_lines.append(f"{dt_str} {rows} {cols} {eps}")

            xf, wf, bf = x.double(), w.double(), b.double()
            inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
            refs[(dt_str, rows, cols)] = (xf * inv * wf + bf).float()

        (d / "meta.txt").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

        subprocess.run([str(exe), "--parity-dir", str(d)], check=True)

        ok = True
        for dt_str, rows, cols, _eps in cases:
            tdt = _TORCH_DTYPE[dt_str]
            out_path = d / f"{dt_str}_{rows}x{cols}_out.bin"
            got = _read_tensor(out_path, tdt, (rows, cols)).float()
            ref = refs[(dt_str, rows, cols)]
            diff = (got - ref).abs()
            max_abs = diff.max().item()
            rel = diff / (ref.abs() + 1e-6)
            max_rel = rel.max().item()
            cos = torch.nn.functional.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item()
            atol, rtol = _TOL[dt_str]
            passed = torch.allclose(got, ref, atol=atol, rtol=rtol)
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {dt_str:4s} {rows}x{cols:4d}  max_abs={max_abs:.6g}  max_rel={max_rel:.6g}  cos={cos:.8f}")
            if not passed:
                ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
