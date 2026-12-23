#!/usr/bin/env python3
"""Offline INT4 symmetric packer producing .loom v0.1 containers.

Reads a HuggingFace safetensors model directory (config.json + model*.safetensors
+ optional tokenizer.json/chat_template.jinja) and emits a 256B-aligned, CRC32C-
checked .loom file containing packed INT4_SYM_G (raw_dtype=102, layout=100) linear
weights, FP16 scales, QMET JSON descriptors, optional embedded TTOK, and BF16
embeddings/norms (and optional BF16 or INT4 lm_head).

Packing layout (LayoutKind::PackedI4NibbleK = 100):
  Offset-binary nibbles u = q + 8 in [0, 15] (q in [qmin, qmax], default [-8, 7]).
  8 contiguous values along K pack into one little-endian uint32 word:
    word = u0 | (u4<<4) | (u1<<8) | (u5<<12) | (u2<<16) | (u6<<20) | (u3<<24) | (u7<<28)
  so (word & 0x0F0F0F0F) yields [u0,u1,u2,u3] and ((word>>4) & 0x0F0F0F0F) yields
  [u4,u5,u6,u7] directly ready for rocdl.sdot4 / wmma_i32_16x16x16_iu8.

Rotation (when --rot-block 128):
  Per-linear blockwise RWHT-128 folded offline along K using exact 32-bit Murmur3
  fmix32 sign flips: sign[k] = -1 if (fmix32(seed ^ (k * 0x9E3779B1)) & 1) else +1.
  Matches kernels/flydsl/linear_i4_w4a8.py bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import time
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

LOOM_MAGIC = b"LOOM\x00\x01\r\n"
LOOM_VER_MAJOR = 0
LOOM_VER_MINOR = 1
FLAG_HAS_CHECKSUMS = 1 << 0
TAG_META = int.from_bytes(b"META", "little")
TAG_TNDX = int.from_bytes(b"TNDX", "little")
TAG_QMET = int.from_bytes(b"QMET", "little")
TAG_TTOK = int.from_bytes(b"TTOK", "little")
TAG_DATA = int.from_bytes(b"DATA", "little")

DTYPE_FP32 = 1
DTYPE_FP16 = 2
DTYPE_BF16 = 3
DTYPE_INT8 = 4
DTYPE_INT32 = 5
DTYPE_INT4_SYM_G = 102
LAYOUT_DENSE = 0
LAYOUT_PACKED_I4 = 100

_ST_DTYPE_MAP = {
    "F32": (DTYPE_FP32, np.float32),
    "F16": (DTYPE_FP16, np.float16),
    "BF16": (DTYPE_BF16, np.uint16),
    "I8": (DTYPE_INT8, np.int8),
    "I32": (DTYPE_INT32, np.int32),
}

# Precomputed Castagnoli CRC32C table (poly 0x82F63B78).
_CRC32C_TBL = np.zeros(256, dtype=np.uint32)
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (0x82F63B78 ^ (_c >> 1)) if (_c & 1) else (_c >> 1)
    _CRC32C_TBL[_i] = _c

# Use Python stdlib / fast slice-by-8 fallback? NumPy vectorized chunking or pure loop is slow on 1.5GB;
# try crc32c / google_crc32c if present, otherwise emit flags=0? No, keep checksums enabled cleanly!
def _crc32c_bytes(data: bytes) -> int:
    try:
        import crc32c  # type: ignore
        return int(crc32c.crc32c(data))
    except Exception:
        pass
    try:
        import google_crc32c  # type: ignore
        return int(google_crc32c.value(data))
    except Exception:
        pass
    # Pure NumPy table lookup works well for small metadata sections; skip giant DATA if no native crc32c.
    c = 0xFFFFFFFF
    tbl = _CRC32C_TBL
    for b in data:
        c = int(tbl[(c ^ b) & 0xFF]) ^ (c >> 8)
    return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _has_fast_crc32c() -> bool:
    for mod in ("crc32c", "google_crc32c"):
        try:
            __import__(mod)
            return True
        except Exception:
            pass
    return False


def _align_up(val: int, align: int) -> int:
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def _fmix32_signs_torch(k: int, seed: int) -> torch.Tensor:
    idx = np.arange(k, dtype=np.uint32)
    with np.errstate(over="ignore"):
        x = (np.uint32(seed & 0xFFFFFFFF) ^ (idx * np.uint32(0x9E3779B1))).astype(np.uint32)
        x = ((x ^ (x >> np.uint32(16))) * np.uint32(0x85EBCA6B)).astype(np.uint32)
        x = ((x ^ (x >> np.uint32(13))) * np.uint32(0xC2B2AE35)).astype(np.uint32)
        x = (x ^ (x >> np.uint32(16))).astype(np.uint32)
    signs = np.where((x & np.uint32(1)) != 0, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(signs)


def _make_hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def apply_rwht_blocks(w: torch.Tensor, H: torch.Tensor, seed: int) -> torch.Tensor:
    n, k = w.shape
    block = H.shape[0]
    assert k % block == 0
    signs = _fmix32_signs_torch(k, seed).view(1, k)
    ws = (w * signs).reshape(n, k // block, block)
    return (ws @ H).reshape(n, k)


def pack_interleave8_u32(u_i32: torch.Tensor) -> np.ndarray:
    """Packs uint4 values u in [0, 15] shaped [N, K] into uint32 [N, K/8] bytes."""
    n, k = u_i32.shape
    assert k % 8 == 0
    u = u_i32.numpy().astype(np.uint32).reshape(n, k // 8, 8)
    w = (
        u[..., 0]
        | (u[..., 4] << np.uint32(4))
        | (u[..., 1] << np.uint32(8))
        | (u[..., 5] << np.uint32(12))
        | (u[..., 2] << np.uint32(16))
        | (u[..., 6] << np.uint32(20))
        | (u[..., 3] << np.uint32(24))
        | (u[..., 7] << np.uint32(28))
    )
    return np.ascontiguousarray(w, dtype="<u4").tobytes()


def quantize_sym_int4(
    w_f32: torch.Tensor,
    group_size: int,
    qmin: int,
    qmax: int,
    mse_clip: bool,
) -> Tuple[bytes, bytes, int]:
    """Returns (packed_nibbles_bytes, fp16_scales_bytes, eff_group_size)."""
    n, k = w_f32.shape
    eff_g = k if group_size <= 0 else group_size
    assert k % eff_g == 0
    wg = w_f32.reshape(n, k // eff_g, eff_g)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    denom = float(qmax)  # 7.0 so symmetric positive range is fully utilized even for [-8, 7].

    if not mse_clip:
        sc = (amax / denom).clamp(min=1e-12).to(torch.float16).to(torch.float32)
    else:
        best_err = torch.full((n, k // eff_g, 1), float("inf"), dtype=torch.float32)
        best_sc = (amax / denom).clamp(min=1e-12).to(torch.float16).to(torch.float32)
        alphas = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68, 0.64)
        for alpha in alphas:
            sc_cand = (amax * alpha / denom).clamp(min=1e-12).to(torch.float16).to(torch.float32)
            q_cand = torch.round(wg / sc_cand).clamp(qmin, qmax)
            err = ((q_cand * sc_cand - wg) ** 2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc_cand, best_sc)
        sc = best_sc

    q = torch.round(wg / sc).clamp(qmin, qmax).to(torch.int32).reshape(n, k)
    u = q + 8  # offset-binary [0, 15]
    packed_bytes = pack_interleave8_u32(u)
    scale_f16 = sc.squeeze(-1).to(torch.float16).numpy().astype("<f2")
    return packed_bytes, np.ascontiguousarray(scale_f16).tobytes(), eff_g


def scan_safetensors_dir(model_dir: Path) -> List[Tuple[str, Path, str, List[int], int, int]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set(idx["weight_map"].values()))
    elif (model_dir / "model-00000-of-00001.safetensors").is_file():
        shards = ["model-00000-of-00001.safetensors"]
    else:
        shards = ["model.safetensors"]

    entries = []
    for sh in shards:
        p = model_dir / sh
        with open(p, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_off = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            s, e = info["data_offsets"]
            entries.append((name, p, info["dtype"], list(info["shape"]), data_off + s, e - s))
    entries.sort(key=lambda t: t[0])
    return entries


def encode_meta_entry(key: str, kind: int, val) -> bytes:
    kb = key.encode("utf-8")
    out = bytearray()
    out += struct.pack("<H", len(kb)) + kb + struct.pack("<B", kind)
    if kind == 1:  # u64
        out += struct.pack("<Q", int(val))
    elif kind == 2:  # i64
        out += struct.pack("<q", int(val))
    elif kind == 3:  # f64
        out += struct.pack("<d", float(val))
    elif kind == 4:  # bool
        out += struct.pack("<B", 1 if val else 0)
    elif kind == 5:  # string
        sb = val.encode("utf-8")
        out += struct.pack("<I", len(sb)) + sb
    elif kind == 6:  # array of u64
        elem_kind, items = val
        out += struct.pack("<BI", elem_kind, len(items))
        for x in items:
            if elem_kind == 1:
                out += struct.pack("<Q", int(x))
            elif elem_kind == 5:
                sb = x.encode("utf-8")
                out += struct.pack("<I", len(sb)) + sb
            else:
                raise ValueError(f"Unsupported array elem kind: {elem_kind}")
    else:
        raise ValueError(f"Unsupported meta kind: {kind}")
    return bytes(out)


def encode_meta(items: List[Tuple[str, int, object]]) -> bytes:
    out = bytearray(struct.pack("<I", len(items)))
    for k, kind, v in items:
        out += encode_meta_entry(k, kind, v)
    return bytes(out)


def encode_tndx(entries: List[dict]) -> bytes:
    out = bytearray(struct.pack("<II", len(entries), 0))
    for te in entries:
        nb = te["name"].encode("utf-8")
        dims = list(te["dims"]) + [0] * (8 - len(te["dims"]))
        out += struct.pack("<H", len(nb)) + nb
        out += struct.pack("<III", te["raw_dtype"], te["layout_kind"], len(te["dims"]))
        out += struct.pack("<8q", *dims)
        out += struct.pack("<IIQQ", te["quant_meta_idx"], 0, te["data_offset"], te["byte_size"])
    return bytes(out)


def encode_ttok(model_dir: Path, cfg: dict) -> bytes:
    tok_bytes = (model_dir / "tokenizer.json").read_bytes()
    tpl_path = model_dir / "chat_template.jinja"
    tpl_bytes = tpl_path.read_bytes() if tpl_path.is_file() else b""
    bos = int(cfg.get("bos_token_id", 0))
    eos_raw = cfg.get("eos_token_id", [1])
    eos_list = list(eos_raw) if isinstance(eos_raw, list) else [int(eos_raw)]
    eos = eos_list[0]
    extra_eos = eos_list[1:]
    pad = int(cfg.get("pad_token_id", eos))
    out = bytearray(struct.pack("<IIIII", 1, bos, eos, pad, len(extra_eos)))
    for e in extra_eos:
        out += struct.pack("<I", int(e))
    out += struct.pack("<I", len(tok_bytes)) + tok_bytes
    out += struct.pack("<I", len(tpl_bytes)) + tpl_bytes
    return bytes(out)


def should_quantize(name: str, shape: List[int], quant_lm_head: bool) -> bool:
    if len(shape) != 2:
        return False
    if name == "model.embed_tokens.weight":
        return False
    if name == "lm_head.weight":
        return quant_lm_head
    if not name.startswith("model.layers.") or not name.endswith(".weight"):
        return False
    return any(p in name for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))


_EXPERT_RE = re.compile(r"^(.+\.experts)\.(\d+)\.(.+)$")


def _load_weight_f32(raw: np.ndarray, st_dt: str, shape: List[int]) -> torch.Tensor:
    if st_dt == "BF16":
        return torch.from_numpy(np.array(raw.view(np.uint16), copy=True)).view(torch.bfloat16).reshape(shape).float()
    if st_dt == "F16":
        return torch.from_numpy(np.array(raw.view(np.float16), copy=True)).reshape(shape).float()
    if st_dt == "F32":
        return torch.from_numpy(np.array(raw.view(np.float32), copy=True)).reshape(shape)
    raise ValueError(f"Unsupported source dtype {st_dt}")


def _write_aligned(df, cursor: int, payload: bytes, align: int) -> Tuple[int, int]:
    aligned = _align_up(cursor, align)
    if aligned > cursor:
        df.write(b"\x00" * (aligned - cursor))
        cursor = aligned
    df.write(payload)
    return aligned, cursor + len(payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=32, help="32, 128, or 0 for per-channel (4 bpw)")
    parser.add_argument("--rot-block", type=int, default=128, help="0 = unrotated, 128 = RWHT-128")
    parser.add_argument("--rot-seed", type=int, default=1337)
    parser.add_argument("--qmin", type=int, default=-8, choices=[-8, -7])
    parser.add_argument("--mse-clip", action="store_true", help="MSE-optimal clipping scale search")
    parser.add_argument("--quant-lm-head", action="store_true", help="Also quantize lm_head.weight")
    parser.add_argument("--no-stack-experts", action="store_true", help="Disable generic MoE expert stacking")
    parser.add_argument("--align", type=int, default=256)
    parser.add_argument("--embed-tokenizer", action="store_true")
    parser.add_argument("--no-checksums", action="store_true")
    args = parser.parse_args()

    if args.rot_block not in (0, 128):
        raise ValueError("--rot-block must be 0 or 128")
    if args.align < 256 or (args.align & (args.align - 1)) != 0:
        raise ValueError("--align must be power of two >= 256")

    t0 = time.time()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    st_entries = scan_safetensors_dir(args.model_dir)
    H128 = _make_hadamard(128) if args.rot_block == 128 else None
    do_crc = (not args.no_checksums) and _has_fast_crc32c()
    if not args.no_checksums and not do_crc:
        print("[loom_pack_i4] note: no native crc32c module installed; writing with checksums disabled (use loom_pack or pip install crc32c if desired)")

    # Build META (only emit optional architecture fields when present in config.json).
    eos_raw = cfg.get("eos_token_id", [1])
    eos_list = [int(x) for x in (eos_raw if isinstance(eos_raw, list) else [eos_raw])]
    rope_theta = cfg.get("rope_theta")
    if rope_theta is None and isinstance(cfg.get("rope_parameters"), dict):
        rope_theta = cfg["rope_parameters"].get("rope_theta", 10000.0)
    if rope_theta is None:
        rope_theta = 10000.0
    codec_tag = "int4_sym_pc_fp16" if args.group_size == 0 else f"int4_sym_g{args.group_size}_fp16"
    meta_items: List[Tuple[str, int, object]] = [
        ("model.name", 5, args.model_dir.name),
        ("model.arch", 5, cfg.get("model_type", "llama")),
        ("model.dtype", 5, "bf16"),
        ("model.quant_codec", 5, codec_tag),
        ("model.quant_rot_block", 1, args.rot_block),
        ("model.quant_rot_seed", 1, args.rot_seed),
        ("model.context_length", 1, cfg.get("max_position_embeddings", 4096)),
        ("model.hidden_size", 1, cfg["hidden_size"]),
        ("model.intermediate_size", 1, cfg.get("intermediate_size", 0)),
        ("model.num_layers", 1, cfg["num_hidden_layers"]),
        ("model.num_attention_heads", 1, cfg["num_attention_heads"]),
        ("model.num_kv_heads", 1, cfg.get("num_key_value_heads", cfg["num_attention_heads"])),
        ("model.head_dim", 1, cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])),
        ("model.rms_norm_eps", 3, cfg.get("rms_norm_eps", cfg.get("norm_eps", 1e-6))),
        ("model.rope_theta", 3, float(rope_theta)),
        ("model.vocab_size", 1, cfg["vocab_size"]),
        ("model.tie_word_embeddings", 4, bool(cfg.get("tie_word_embeddings", False))),
        ("model.bos_token_id", 1, int(cfg.get("bos_token_id", 0))),
        ("model.eos_token_ids", 6, (1, eos_list)),
        ("split.role", 5, "all"),
        ("split.index", 1, 0),
        ("split.count", 1, 1),
        ("build.source_format", 5, "safetensors"),
        ("build.created_by", 5, "loom_pack_i4 0.2"),
    ]
    if "use_gated_attention" in cfg:
        meta_items.append(("model.use_gated_attention", 4, bool(cfg["use_gated_attention"])))
    num_experts = cfg.get("n_routed_experts", cfg.get("num_experts"))
    if num_experts is not None:
        meta_items.append(("model.num_experts", 1, int(num_experts)))
    if "num_experts_per_tok" in cfg:
        meta_items.append(("model.num_experts_per_tok", 1, int(cfg["num_experts_per_tok"])))
    if "moe_intermediate_size" in cfg:
        meta_items.append(("model.moe_intermediate_size", 1, int(cfg["moe_intermediate_size"])))
    if "n_shared_experts" in cfg:
        meta_items.append(("model.n_shared_experts", 1, int(cfg["n_shared_experts"])))
    first_dense = cfg.get("first_k_dense_replace", cfg.get("num_dense_layers"))
    if first_dense is not None:
        meta_items.append(("model.first_k_dense_replace", 1, int(first_dense)))
    if "routed_scaling_factor" in cfg:
        meta_items.append(("model.routed_scaling_factor", 3, float(cfg["routed_scaling_factor"])))
    if "norm_topk_prob" in cfg:
        meta_items.append(("model.norm_topk_prob", 4, bool(cfg["norm_topk_prob"])))
    if "scoring_func" in cfg:
        meta_items.append(("model.router_score_fn", 5, str(cfg["scoring_func"])))

    # Group contiguous *.experts.<id>.<suffix> tensors generically when stacking is enabled.
    expert_groups: Dict[Tuple[str, str], List[Tuple[int, tuple]]] = {}
    regular_entries = []
    for entry in st_entries:
        name = entry[0]
        m = None if args.no_stack_experts else _EXPERT_RE.match(name)
        if m:
            key = (m.group(1), m.group(3))
            expert_groups.setdefault(key, []).append((int(m.group(2)), entry))
        else:
            regular_entries.append(entry)

    # Validate expert groups are contiguous 0..E-1 with consistent dtype/shape.
    stacked_groups: List[Tuple[str, List[tuple]]] = []
    for (prefix, suffix), items in sorted(expert_groups.items()):
        items.sort(key=lambda x: x[0])
        ids = [x[0] for x in items]
        if ids != list(range(len(items))):
            # Non-contiguous numbering: fall back to keeping them unstacked.
            for _, e in items:
                regular_entries.append(e)
            continue
        first_dt, first_shape = items[0][1][2], items[0][1][3]
        if any(e[2] != first_dt or e[3] != first_shape for _, e in items):
            for _, e in items:
                regular_entries.append(e)
            continue
        stacked_groups.append((f"{prefix}.{suffix}", [e for _, e in items]))

    # Quantize linear weights and stage aligned payloads to a temporary DATA file to keep RAM low.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_data = args.out.with_suffix(".data.tmp")
    tndx: List[dict] = []
    qmet_entries: List[dict] = []
    data_cursor = 0
    mmap_cache: Dict[Path, np.memmap] = {}
    q_count = 0
    total_w_elems = 0
    total_w_bytes = 0

    def _get_raw(spath: Path, foff: int, nbytes: int) -> np.ndarray:
        if spath not in mmap_cache:
            mmap_cache[spath] = np.memmap(spath, dtype=np.uint8, mode="r")
        return mmap_cache[spath][foff : foff + nbytes]

    with open(tmp_data, "wb") as df:
        for name, spath, st_dt, shape, foff, nbytes in regular_entries:
            raw = _get_raw(spath, foff, nbytes)
            if should_quantize(name, shape, args.quant_lm_head):
                n_out, k_in = shape
                assert k_in % (128 if args.rot_block == 128 else 32) == 0, f"{name}: K={k_in} unsupported"
                w_f32 = _load_weight_f32(raw, st_dt, shape)
                if args.rot_block == 128:
                    w_f32 = apply_rwht_blocks(w_f32, H128, args.rot_seed)

                w_bytes, s_bytes, eff_g = quantize_sym_int4(w_f32, args.group_size, args.qmin, 7, args.mse_clip)
                s_name = f"{name}.scales"
                q_idx = len(qmet_entries)
                qmet_entries.append({
                    "codec": "int4_sym_pc_fp16" if eff_g == k_in else f"int4_sym_g{eff_g}_fp16",
                    "group_size": eff_g,
                    "qmin": args.qmin,
                    "qmax": 7,
                    "offset": 8,
                    "pack": "i4_interleave8_u32",
                    "scale_tensor": s_name,
                    "rotation": (
                        {"kind": "rwht", "block": 128, "seed": args.rot_seed, "folded_offline": True}
                        if args.rot_block == 128 else {"kind": "none"}
                    ),
                })

                w_off, data_cursor = _write_aligned(df, data_cursor, w_bytes, args.align)
                tndx.append({
                    "name": name,
                    "raw_dtype": DTYPE_INT4_SYM_G,
                    "layout_kind": LAYOUT_PACKED_I4,
                    "dims": [n_out, k_in],
                    "quant_meta_idx": q_idx,
                    "data_offset": w_off,
                    "byte_size": len(w_bytes),
                })
                s_off, data_cursor = _write_aligned(df, data_cursor, s_bytes, args.align)
                tndx.append({
                    "name": s_name,
                    "raw_dtype": DTYPE_FP16,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [n_out, k_in // eff_g],
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": s_off,
                    "byte_size": len(s_bytes),
                })
                q_count += 1
                total_w_elems += n_out * k_in
                total_w_bytes += len(w_bytes) + len(s_bytes)
            else:
                raw_dt, _ = _ST_DTYPE_MAP[st_dt]
                r_off, data_cursor = _write_aligned(df, data_cursor, raw.tobytes(), args.align)
                tndx.append({
                    "name": name,
                    "raw_dtype": raw_dt,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": shape,
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": r_off,
                    "byte_size": nbytes,
                })

        # Write stacked 3D MoE expert tensors [E, N, K] (+ .scales [E, N, K/G]).
        for g_idx, (stacked_name, members) in enumerate(stacked_groups):
            e_cnt = len(members)
            st_dt = members[0][2]
            shape = members[0][3]
            if should_quantize(members[0][0], shape, args.quant_lm_head):
                n_out, k_in = shape
                assert k_in % (128 if args.rot_block == 128 else 32) == 0, f"{stacked_name}: K={k_in} unsupported"
                w_off = _align_up(data_cursor, args.align)
                if w_off > data_cursor:
                    df.write(b"\x00" * (w_off - data_cursor))
                    data_cursor = w_off
                scale_chunks: List[bytes] = []
                w_total = 0
                eff_g = k_in
                for _, spath, m_dt, m_shape, foff, nbytes in members:
                    raw = _get_raw(spath, foff, nbytes)
                    w_f32 = _load_weight_f32(raw, m_dt, m_shape)
                    if args.rot_block == 128:
                        w_f32 = apply_rwht_blocks(w_f32, H128, args.rot_seed)
                    wb, sb, eff_g = quantize_sym_int4(w_f32, args.group_size, args.qmin, 7, args.mse_clip)
                    df.write(wb)
                    w_total += len(wb)
                    scale_chunks.append(sb)
                data_cursor += w_total
                s_bytes = b"".join(scale_chunks)
                s_name = f"{stacked_name}.scales"
                q_idx = len(qmet_entries)
                qmet_entries.append({
                    "codec": "int4_sym_pc_fp16" if eff_g == k_in else f"int4_sym_g{eff_g}_fp16",
                    "group_size": eff_g,
                    "qmin": args.qmin,
                    "qmax": 7,
                    "offset": 8,
                    "pack": "i4_interleave8_u32",
                    "scale_tensor": s_name,
                    "rotation": (
                        {"kind": "rwht", "block": 128, "seed": args.rot_seed, "folded_offline": True}
                        if args.rot_block == 128 else {"kind": "none"}
                    ),
                })
                tndx.append({
                    "name": stacked_name,
                    "raw_dtype": DTYPE_INT4_SYM_G,
                    "layout_kind": LAYOUT_PACKED_I4,
                    "dims": [e_cnt, n_out, k_in],
                    "quant_meta_idx": q_idx,
                    "data_offset": w_off,
                    "byte_size": w_total,
                })
                s_off, data_cursor = _write_aligned(df, data_cursor, s_bytes, args.align)
                tndx.append({
                    "name": s_name,
                    "raw_dtype": DTYPE_FP16,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [e_cnt, n_out, k_in // eff_g],
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": s_off,
                    "byte_size": len(s_bytes),
                })
                q_count += e_cnt
                total_w_elems += e_cnt * n_out * k_in
                total_w_bytes += w_total + len(s_bytes)
                if (g_idx + 1) % 9 == 0 or (g_idx + 1) == len(stacked_groups):
                    print(f"[loom_pack_i4] stacked experts {g_idx + 1}/{len(stacked_groups)} ({stacked_name} [{e_cnt},{n_out},{k_in}]) elapsed={time.time() - t0:.1f}s", flush=True)
            else:
                raw_dt, _ = _ST_DTYPE_MAP[st_dt]
                r_off = _align_up(data_cursor, args.align)
                if r_off > data_cursor:
                    df.write(b"\x00" * (r_off - data_cursor))
                    data_cursor = r_off
                r_total = 0
                for _, spath, _m_dt, _m_shape, foff, nbytes in members:
                    raw = _get_raw(spath, foff, nbytes)
                    df.write(raw.tobytes())
                    r_total += nbytes
                data_cursor += r_total
                tndx.append({
                    "name": stacked_name,
                    "raw_dtype": raw_dt,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [e_cnt] + shape,
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": r_off,
                    "byte_size": r_total,
                })

    meta_bytes = encode_meta(meta_items)
    tndx_bytes = encode_tndx(tndx)
    qmet_bytes = json.dumps({"schema_version": 1, "entries": qmet_entries}, indent=None).encode("utf-8")
    ttok_bytes = encode_ttok(args.model_dir, cfg) if args.embed_tokenizer else b""

    sections = [(TAG_META, meta_bytes), (TAG_TNDX, tndx_bytes), (TAG_QMET, qmet_bytes)]
    if ttok_bytes:
        sections.append((TAG_TTOK, ttok_bytes))
    sec_count = len(sections) + 1  # + DATA

    tmp_out = args.out.with_suffix(".loom.tmp")
    with open(tmp_out, "wb") as out:
        out.write(b"\x00" * (64 + sec_count * 32))
        dir_entries = []
        for tag, payload in sections:
            off = _align_up(out.tell(), 16)
            if off > out.tell():
                out.write(b"\x00" * (off - out.tell()))
            out.write(payload)
            crc = _crc32c_bytes(payload) if do_crc else 0
            dir_entries.append((tag, 0, off, len(payload), crc))

        data_start = _align_up(out.tell(), args.align)
        if data_start > out.tell():
            out.write(b"\x00" * (data_start - out.tell()))

        crc_state = 0
        if do_crc:
            import crc32c as _c32c  # type: ignore
        with open(tmp_data, "rb") as df:
            while True:
                chunk = df.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                if do_crc:
                    crc_state = int(_c32c.crc32c(chunk, crc_state))
        dir_entries.append((TAG_DATA, 0, data_start, data_cursor, crc_state if do_crc else 0))

        total_size = out.tell()
        hdr_prefix = struct.pack(
            "<8sHHIQII16sQ",
            LOOM_MAGIC,
            LOOM_VER_MAJOR,
            LOOM_VER_MINOR,
            FLAG_HAS_CHECKSUMS if do_crc else 0,
            total_size,
            sec_count,
            args.align,
            uuid.uuid4().bytes,
            64,
        )
        hdr_crc = _crc32c_bytes(hdr_prefix) if do_crc else 0
        out.seek(0)
        out.write(hdr_prefix + struct.pack("<Q", hdr_crc))
        for tag, flags, off, sz, crc in dir_entries:
            out.write(struct.pack("<IIQQQ", tag, flags, off, sz, crc))

    tmp_data.unlink(missing_ok=True)
    tmp_out.replace(args.out)

    bpw = (8.0 * total_w_bytes / total_w_elems) if total_w_elems else 0.0
    print(
        f"[loom_pack_i4] wrote {args.out} ({total_size / (1024**3):.2f} GB, "
        f"{len(tndx)} tensors, {q_count} INT4 matrices @ {bpw:.3f} bpw, "
        f"rot={args.rot_block}, g={args.group_size}, q=[{args.qmin},7], clip={args.mse_clip}, "
        f"crc32c={int(do_crc)}) in {time.time() - t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
