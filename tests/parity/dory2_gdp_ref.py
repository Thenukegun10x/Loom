"""CPU-Torch reference and test-vector generator for Dory2's GDP decode step.

Math mirrors NVIDIA NeMo AutoModel's `nemo_automodel.components.models.dory2.gdp`
(`gated_delta_product_step`, `gdp_gates`) and `layers.Dory2GatedDeltaProduct`.

Usage:
    python tests/parity/dory2_gdp_ref.py --out <dir>            # write vectors + expected output
    python tests/parity/dory2_gdp_ref.py --out <dir> --check <gpu_out.bin>
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

import numpy as np
import torch

# Released Dory2.0-4B GDP dimensions.
KEY_HEADS = 8
VALUE_HEADS = 96
KEY_DIM = 64
VALUE_DIM = 32
HOUSEHOLDER = 3
L2_EPS = 1e-6


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + L2_EPS)


def gated_delta_product_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the GDP recurrence by one token.

    Args:
        query:  [key_heads, key_dim] BF16 (not normalized)
        key:    [m, key_heads, key_dim] BF16 (not normalized)
        value:  [m, value_heads, value_dim] BF16
        log_decay: [value_heads] FP32 (<= 0)
        beta:   [m, value_heads] BF16/FP32 in [0, 1]
        state:  [value_heads, key_dim, value_dim] FP32
    """
    groups = value.shape[1] // key.shape[1]
    q = l2_normalize(query.float()).repeat_interleave(groups, dim=0) * (key.shape[-1] ** -0.5)
    k = l2_normalize(key.float()).repeat_interleave(groups, dim=1)
    state = state * log_decay.float().exp()[:, None, None]
    for step in range(key.shape[0]):
        error = value[step].float() - torch.einsum("hk,hkv->hv", k[step], state)
        state = state + k[step][:, :, None] * (beta[step].float()[:, None] * error)[:, None, :]
    output = torch.einsum("hk,hkv->hv", q, state)
    return output.to(value.dtype), state


def gdp_gates(a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor):
    """log_decay = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)."""
    log_decay = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    return log_decay, torch.sigmoid(b)


def write_tensor(path: Path, t: torch.Tensor) -> None:
    t.contiguous().numpy().tofile(path)


def read_tensor(path: Path, dtype: str, shape: tuple[int, ...]) -> torch.Tensor:
    np_dtype = np.float32 if dtype == "fp32" else np.uint16
    arr = np.fromfile(path, dtype=np_dtype)
    if arr.size != int(np.prod(shape)):
        raise ValueError(f"{path}: expected {np.prod(shape)} elements, got {arr.size}")
    if dtype == "bf16":
        return torch.frombuffer(arr.copy(), dtype=torch.bfloat16).reshape(shape)
    return torch.frombuffer(arr.copy(), dtype=torch.float32).reshape(shape)


def make_vectors(seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    q = torch.randn(KEY_HEADS, KEY_DIM, dtype=torch.bfloat16)
    k = torch.randn(HOUSEHOLDER, KEY_HEADS, KEY_DIM, dtype=torch.bfloat16)
    v = torch.randn(HOUSEHOLDER, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16)
    A_log = torch.full((VALUE_HEADS,), -1.5, dtype=torch.float32) + 0.1 * torch.randn(VALUE_HEADS)
    dt_bias = torch.ones(VALUE_HEADS, dtype=torch.float32) + 0.2 * torch.randn(VALUE_HEADS)
    a = torch.randn(VALUE_HEADS, dtype=torch.bfloat16)
    b = torch.randn(HOUSEHOLDER, VALUE_HEADS, dtype=torch.bfloat16)
    log_decay, beta = gdp_gates(a.unsqueeze(0), b.unsqueeze(0), A_log, dt_bias)
    log_decay = log_decay.squeeze(0)
    beta = beta.squeeze(0)
    # Scale state so decays/updates stay in a reasonable numeric range.
    state = 0.05 * torch.randn(VALUE_HEADS, KEY_DIM, VALUE_DIM, dtype=torch.float32)
    out, state_out = gated_delta_product_step(q, k, v, log_decay, beta, state)
    return {
        "q": q, "k": k, "v": v, "log_decay": log_decay, "beta": beta,
        "state_in": state, "out": out, "state_out": state_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory for test vectors")
    ap.add_argument("--check", help="GPU state_out fp32 binary to compare against reference")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    vec = make_vectors(args.seed)
    dtypes = {
        "q": "bf16", "k": "bf16", "v": "bf16", "log_decay": "fp32", "beta": "bf16",
        "state_in": "fp32", "out": "bf16", "state_out": "fp32",
    }
    for name, t in vec.items():
        write_tensor(out_dir / f"{name}.bin", t)
    print("wrote", ", ".join(f"{k}{list(v.shape)}" for k, v in vec.items()))

    if args.check:
        got = read_tensor(Path(args.check), "fp32", (VALUE_HEADS, KEY_DIM, VALUE_DIM))
        ref = vec["state_out"]
        diff = (got - ref).abs()
        rel = (diff.square().sum() / ref.square().sum()).sqrt().item()
        print(f"state_out: max_abs={diff.max().item():.6e} rel_l2={rel:.6e}")
        ok = rel < 2e-3 and diff.max().item() < 2e-3
        print("PARITY", "OK" if ok else "FAIL")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
