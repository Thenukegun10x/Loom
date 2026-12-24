#!/usr/bin/env python3
"""Offline INT4 symmetric packer producing .loom v0.1 containers.

DEPRECATED: use the native C++ packer (tools/loom_pack.cpp / build/windows-release/loom_pack.exe),
which reproduces this script's default mixed-precision packing policy and container bytes.
This Python script is retained as a parity reference only.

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

Memory model:
  Source shards are read with explicit seek+read windows (never mmapped), and each
  quantized tensor is processed in bounded row chunks (~kMaxChunkElements floats).
  Unquantized tensors are streamed through a fixed-size copy buffer. Peak memory is
  therefore independent of model/shard size: it is bounded by the chunk size plus
  the (small) scales staged for the current tensor/expert group.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Dict, List, Tuple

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
_ST_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "I32": 4}

# Bounds used to reject malformed/hostile safetensors headers before allocating.
_ST_MAX_HEADER_BYTES = 256 * 1024 * 1024
_ST_MAX_TENSORS = 65536
_ST_MAX_RANK = 8
_ST_MAX_ELEMS = 1 << 62
_MAX_TOKENIZER_BYTES = 128 * 1024 * 1024
_MAX_TEMPLATE_BYTES = 4 * 1024 * 1024

# Memory-bounded streaming limits.
kMaxChunkElements = 4 * 1024 * 1024   # 16 MiB of fp32 working set per chunk
kCopyChunkBytes = 8 * 1024 * 1024     # reused bounce buffer for raw tensors

# Precomputed Castagnoli CRC32C table (poly 0x82F63B78).
_CRC32C_TBL = np.zeros(256, dtype=np.uint32)
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (0x82F63B78 ^ (_c >> 1)) if (_c & 1) else (_c >> 1)
    _CRC32C_TBL[_i] = _c


class PackError(RuntimeError):
    """Input/format/runtime error reported cleanly by the packer CLI."""


def _detect_native_crc32c():
    try:
        import crc32c  # type: ignore

        return lambda state, data: int(crc32c.crc32c(data, state))
    except Exception:
        pass
    try:
        import google_crc32c  # type: ignore

        return lambda state, data: int(google_crc32c.extend(state, data))
    except Exception:
        pass
    return None


_CRC32C_NATIVE = _detect_native_crc32c()


def _crc32c_bytes(data: bytes) -> int:
    if _CRC32C_NATIVE is not None:
        return _CRC32C_NATIVE(0, data)
    c = 0xFFFFFFFF
    tbl = _CRC32C_TBL
    for b in data:
        c = int(tbl[(c ^ b) & 0xFF]) ^ (c >> 8)
    return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _has_fast_crc32c() -> bool:
    return _CRC32C_NATIVE is not None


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


_SIGNS_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def _fmix32_signs_cached(k: int, seed: int) -> torch.Tensor:
    key = (k, seed)
    signs = _SIGNS_CACHE.get(key)
    if signs is None:
        signs = _fmix32_signs_torch(k, seed)
        _SIGNS_CACHE[key] = signs
    return signs


def _make_hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def apply_rwht_blocks(w: torch.Tensor, H: torch.Tensor, seed: int) -> torch.Tensor:
    n, k = w.shape
    block = H.shape[0]
    if k % block != 0:
        raise PackError(f"K={k} not divisible by rotation block {block}")
    signs = _fmix32_signs_cached(k, seed).view(1, k)
    ws = (w * signs).reshape(n, k // block, block)
    return (ws @ H).reshape(n, k)


def _apply_rwht_inplace(w: torch.Tensor, H: torch.Tensor, seed: int) -> torch.Tensor:
    """Deterministic offline RWHT-128 matching C++ apply_rwht_row bit-for-bit:
    fp32 sign multiply, exact fp64 butterfly sums, fp64 scale, fp32 cast."""
    n, k = w.shape
    block = int(H.shape[0])
    signs = _fmix32_signs_cached(k, seed).view(1, k)
    ws = w * signs
    blocks = ws.to(torch.float64).reshape(n * (k // block), block)
    length = 1
    while length < block:
        groups = blocks.reshape(-1, block // (2 * length), 2 * length)
        a = groups[:, :, :length].clone()
        b = groups[:, :, length : 2 * length].clone()
        groups[:, :, :length] = a + b
        groups[:, :, length : 2 * length] = a - b
        length *= 2
    inv = 1.0 / math.sqrt(float(block))
    return (blocks * inv).to(torch.float32).reshape(n, k)


def _pack_words_u32(u_words: np.ndarray) -> np.ndarray:
    """Interleaves u4 values shaped [R, K/8, 8] into little-endian uint32 [R, K/8]."""
    r, kw, _ = u_words.shape
    order = ((0, 0), (4, 4), (1, 8), (5, 12), (2, 16), (6, 20), (3, 24), (7, 28))
    out = np.empty((r, kw), dtype=np.uint32)
    tmp = np.empty_like(out)
    for idx, (j, shift) in enumerate(order):
        if idx == 0:
            np.left_shift(u_words[..., j], np.uint32(shift), out=out)
        else:
            np.left_shift(u_words[..., j], np.uint32(shift), out=tmp)
            np.bitwise_or(out, tmp, out=out)
    return out


def pack_interleave8_u32(u_i32: torch.Tensor) -> np.ndarray:
    """Packs uint4 values u in [0, 15] shaped [N, K] into uint32 [N, K/8] bytes."""
    n, k = u_i32.shape
    if k % 8 != 0:
        raise PackError(f"K={k} not divisible by 8")
    u = u_i32.contiguous().numpy().view(np.uint32).reshape(n, k // 8, 8)
    out = _pack_words_u32(u)
    return out.astype("<u4", copy=False).tobytes()


def _pack_u4_torch(q_i32: torch.Tensor) -> np.ndarray:
    """Packs signed int4 q in [-8,7] (offset-binary +8) into uint32 words [N, K/8]."""
    n, k = q_i32.shape
    if k % 8 != 0:
        raise PackError(f"K={k} not divisible by 8")
    q_i32.add_(8)
    u = q_i32.contiguous().numpy().view(np.uint32).reshape(n, k // 8, 8)
    return _pack_words_u32(u)


def _quantize_chunk(
    w_f32: torch.Tensor,
    group_size: int,
    qmin: int,
    qmax: int,
    mse_clip: bool,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Quantizes fp32 chunk [R, K]; returns (packed words [R, K/8], fp16 scales [R, K/G], eff_g)."""
    n, k = w_f32.shape
    eff_g = k if group_size <= 0 else group_size
    if eff_g <= 0 or k % eff_g != 0:
        raise PackError(f"K={k} not divisible by group size {eff_g}")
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

    # wg is a disposable view of the chunk; mutate in place to avoid another fp32 copy.
    q = wg.div_(sc).round_().clamp_(qmin, qmax).to(torch.int32).reshape(n, k)
    words = _pack_u4_torch(q)
    sc_np = np.array(sc.squeeze(-1).to(torch.float16).numpy(), dtype="<f2", copy=True)
    return words, sc_np, eff_g


def quantize_sym_int4(
    w_f32: torch.Tensor,
    group_size: int,
    qmin: int,
    qmax: int,
    mse_clip: bool,
) -> Tuple[bytes, bytes, int]:
    """Returns (packed_nibbles_bytes, fp16_scales_bytes, eff_group_size)."""
    words, sc_np, eff_g = _quantize_chunk(w_f32, group_size, qmin, qmax, mse_clip)
    packed = words.astype("<u4", copy=False).reshape(-1).view(np.uint8).tobytes()
    return packed, np.ascontiguousarray(sc_np, dtype="<f2").tobytes(), eff_g


def _is_safe_shard_name(name: str) -> bool:
    if not name or len(name) > 255:
        return False
    if name in (".", "..") or name.endswith(".") or name.endswith(" "):
        return False
    if ".." in name:
        return False
    for ch in name:
        if ord(ch) < 0x20 or ch in '/\\:*?"<>|':
            return False
    return True


def scan_safetensors_dir(model_dir: Path) -> List[Tuple[str, Path, str, List[int], int, int]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            idx = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, RecursionError) as e:
            raise PackError(f"failed reading safetensors index: {e}") from e
        wmap = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wmap, dict):
            raise PackError("safetensors index missing weight_map object")
        shard_names = set()
        for fn in wmap.values():
            if not isinstance(fn, str) or not _is_safe_shard_name(fn):
                raise PackError(f"unsafe shard filename in safetensors index: {fn!r}")
            shard_names.add(fn)
        shards = sorted(shard_names)
        if not shards:
            raise PackError("safetensors index lists no shards")
    elif (model_dir / "model-00000-of-00001.safetensors").is_file():
        shards = ["model-00000-of-00001.safetensors"]
    else:
        shards = ["model.safetensors"]

    entries = []
    seen_names = set()
    for sh in shards:
        p = model_dir / sh
        try:
            with open(p, "rb") as f:
                fsz = os.fstat(f.fileno()).st_size
                if fsz < 8:
                    raise PackError(f"safetensors file too small: {sh}")
                head = f.read(8)
                if len(head) != 8:
                    raise PackError(f"failed reading safetensors header length: {sh}")
                hdr_len = struct.unpack("<Q", head)[0]
                if hdr_len == 0 or hdr_len > _ST_MAX_HEADER_BYTES or hdr_len > fsz - 8:
                    raise PackError(f"safetensors header length out of bounds: {sh}")
                hdr_bytes = f.read(hdr_len)
                if len(hdr_bytes) != hdr_len:
                    raise PackError(f"short read on safetensors header: {sh}")
        except OSError as e:
            raise PackError(f"failed reading safetensors shard {p}: {e}") from e
        try:
            hdr = json.loads(hdr_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            raise PackError(f"invalid safetensors header JSON in {sh}: {e}") from e
        if not isinstance(hdr, dict):
            raise PackError(f"safetensors header must be object: {sh}")
        data_off = 8 + hdr_len
        data_len = fsz - data_off
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            if not isinstance(name, str) or not name or len(name.encode("utf-8")) > 65535:
                raise PackError(f"invalid tensor name in {sh}")
            if not isinstance(info, dict):
                raise PackError(f"malformed tensor metadata: {name}")
            st_dt = info.get("dtype")
            shape_raw = info.get("shape")
            offs = info.get("data_offsets")
            if not isinstance(st_dt, str) or st_dt not in _ST_ITEMSIZE:
                raise PackError(f"unsupported safetensors dtype {st_dt!r} for {name}")
            if not isinstance(shape_raw, list) or not (1 <= len(shape_raw) <= _ST_MAX_RANK):
                raise PackError(f"invalid shape rank for {name}")
            shape: List[int] = []
            numel = 1
            for d in shape_raw:
                if isinstance(d, bool) or not isinstance(d, int) or d < 0:
                    raise PackError(f"invalid dim in shape for {name}")
                numel *= d
                if numel > _ST_MAX_ELEMS:
                    raise PackError(f"tensor shape too large for {name}")
                shape.append(d)
            if not isinstance(offs, list) or len(offs) != 2:
                raise PackError(f"invalid data_offsets for {name}")
            s, e = offs
            if isinstance(s, bool) or isinstance(e, bool) or not isinstance(s, int) or not isinstance(e, int):
                raise PackError(f"non-integer data_offsets for {name}")
            if s < 0 or e < s or e > data_len:
                raise PackError(f"safetensors data_offsets out of bounds for {name}")
            expected = numel * _ST_ITEMSIZE[st_dt]
            if e - s != expected:
                raise PackError(f"safetensors byte size mismatch for {name}: offsets={e - s} expected={expected}")
            if name in seen_names:
                raise PackError(f"duplicate tensor in safetensors: {name}")
            seen_names.add(name)
            if len(seen_names) > _ST_MAX_TENSORS:
                raise PackError("safetensors tensor count exceeds cap")
            entries.append((name, p, st_dt, shape, data_off + s, expected))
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
                raise PackError(f"Unsupported array elem kind: {elem_kind}")
    else:
        raise PackError(f"Unsupported meta kind: {kind}")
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


def _read_bounded_file(path: Path, cap: int, label: str) -> bytes:
    try:
        with open(path, "rb") as f:
            fsz = os.fstat(f.fileno()).st_size
            if fsz > cap:
                raise PackError(f"{label} exceeds size cap ({fsz} > {cap} bytes): {path}")
            data = f.read(cap + 1)
    except OSError as e:
        raise PackError(f"failed reading {label} {path}: {e}") from e
    if len(data) > cap:
        raise PackError(f"{label} exceeds size cap: {path}")
    return data


def encode_ttok(model_dir: Path, cfg: dict) -> bytes:
    tok_bytes = _read_bounded_file(model_dir / "tokenizer.json", _MAX_TOKENIZER_BYTES, "tokenizer.json")
    tpl_path = model_dir / "chat_template.jinja"
    tpl_bytes = _read_bounded_file(tpl_path, _MAX_TEMPLATE_BYTES, "chat_template.jinja") if tpl_path.is_file() else b""
    bos = int(cfg.get("bos_token_id", 0))
    eos_raw = cfg.get("eos_token_id", [1])
    eos_list = [int(x) for x in (eos_raw if isinstance(eos_raw, list) else [eos_raw])]
    if not eos_list:
        raise PackError("config.json eos_token_id list is empty")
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
    # Zaya fused router MLP is kept BF16; its gate.down_proj must not be quantized.
    if ".mlp.gate." in name:
        return False
    return any(p in name for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))


_EXPERT_RE = re.compile(r"^(.+\.experts)\.(\d+)\.(.+)$")


class _ShardPool:
    """Lazily opens source shards for explicit seek/read access (no mmap)."""

    def __init__(self) -> None:
        self._files: Dict[Path, BinaryIO] = {}

    def get(self, path: Path) -> BinaryIO:
        fh = self._files.get(path)
        if fh is None:
            try:
                fh = open(path, "rb")
            except OSError as e:
                raise PackError(f"failed opening shard {path}: {e}") from e
            self._files[path] = fh
        return fh

    def close(self) -> None:
        for fh in self._files.values():
            try:
                fh.close()
            except OSError:
                pass
        self._files.clear()


def _read_exact_at(fh: BinaryIO, offset: int, size: int) -> bytes:
    if size == 0:
        return b""
    fh.seek(offset)
    buf = fh.read(size)
    if len(buf) != size:
        raise PackError(f"short read at offset {offset}: wanted {size} bytes, got {len(buf)}")
    return buf


def _rows_to_f32(
    fh: BinaryIO,
    file_offset: int,
    row_start: int,
    row_end: int,
    k: int,
    st_dt: str,
) -> torch.Tensor:
    rows = row_end - row_start
    if rows <= 0:
        raise PackError("empty row chunk")
    itemsize = _ST_ITEMSIZE[st_dt]
    row_bytes = k * itemsize
    buf = _read_exact_at(fh, file_offset + row_start * row_bytes, rows * row_bytes)
    if st_dt == "BF16":
        u16 = np.frombuffer(buf, dtype="<u2")
        f = np.left_shift(u16.astype(np.uint32), np.uint32(16)).view(np.float32).reshape(rows, k)
    elif st_dt == "F16":
        f = np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(rows, k)
    elif st_dt == "F32":
        f = np.frombuffer(buf, dtype="<f4").reshape(rows, k).copy()
    else:
        raise PackError(f"cannot quantize source dtype {st_dt}")
    return torch.from_numpy(f)


def _write_mv(df, mv: memoryview) -> int:
    total = mv.nbytes
    written = 0
    while written < total:
        n = df.write(mv[written:])
        if not n:
            raise PackError("short write to staging file")
        written += n
    return total


def _write_obj(df, obj) -> int:
    mv = memoryview(obj).cast("B")
    return _write_mv(df, mv)


_ZERO_BLOCK = b"\x00" * 65536


def _align_stream(df, cursor: int, align: int) -> int:
    aligned = _align_up(cursor, align)
    rem = aligned - cursor
    while rem > 0:
        n = min(rem, len(_ZERO_BLOCK))
        _write_mv(df, memoryview(_ZERO_BLOCK)[:n])
        rem -= n
    return aligned


def _copy_tensor_streamed(df, fh: BinaryIO, file_offset: int, byte_size: int, bounce: bytearray) -> int:
    fh.seek(file_offset)
    rem = byte_size
    while rem > 0:
        n = min(rem, len(bounce))
        view = memoryview(bounce)[:n]
        got = fh.readinto(view)
        if not got:
            raise PackError(f"short read while copying tensor data at offset {file_offset}")
        _write_mv(df, memoryview(bounce)[:got])
        rem -= got
    return byte_size


def _write_scales(df, scales: List[np.ndarray]) -> int:
    total = 0
    for arr in scales:
        a = np.ascontiguousarray(arr, dtype="<f2")
        total += _write_obj(df, a)
    return total


def _tensor_quant_dtype(name: str, shape: List[int], quant_lm_head: bool, attn_dtype: str, dense_dtype: str,
                        lm_head_dtype: str = "int4") -> str:
    """Returns target dtype ('int4', 'int8', 'bf16') for a linear weight tensor."""
    if len(shape) == 3 and name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
        return "bf16" if dense_dtype == "bf16" else "int8"
    if name == "lm_head.weight":
        return lm_head_dtype if quant_lm_head else "bf16"
    if not should_quantize(name, shape, quant_lm_head):
        return "bf16"
    if ".self_attn." in name and any(p in name for p in ("q_proj", "k_proj", "v_proj", "o_proj")):
        return attn_dtype
    if ".experts." in name:
        return "int4"
    if ".mlp." in name:
        return dense_dtype
    return "int4"


def _quantize_i8_chunk(w_f32: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-channel INT8 quantization [R, K] -> (int8 [R, K], fp16 scales [R])."""
    amax = w_f32.abs().amax(dim=-1, keepdim=True)
    sc = (amax / 127.0).clamp(min=1e-12).to(torch.float16).to(torch.float32)
    q = w_f32.div_(sc).round_().clamp_(-127, 127).to(torch.int8)
    q_np = np.ascontiguousarray(q.numpy(), dtype=np.int8)
    sc_np = np.ascontiguousarray(sc.squeeze(-1).to(torch.float16).numpy(), dtype="<f2")
    return q_np, sc_np


def _quantize_tensor_i8_streamed(
    df,
    fh: BinaryIO,
    file_offset: int,
    shape: List[int],
    st_dt: str,
    args,
    H128: torch.Tensor | None,
) -> Tuple[int, List[np.ndarray]]:
    """Streams one 2D tensor into dense row-major INT8 [N, K] + FP16 [N] scales."""
    n, k = shape
    if k % 128 != 0:
        raise PackError(f"INT8 linear tensor with shape {shape}: K={k} must be divisible by 128")
    rows_per_chunk = max(1, kMaxChunkElements // max(k, 1))
    total_w = 0
    scales: List[np.ndarray] = []
    r = 0
    while r < n:
        r1 = min(n, r + rows_per_chunk)
        w = _rows_to_f32(fh, file_offset, r, r1, k, st_dt)
        if args.rot_block == 128:
            if H128 is None:
                raise PackError("missing Hadamard matrix for rotation")
            w = _apply_rwht_inplace(w, H128, args.rot_seed)
        q_np, sc_np = _quantize_i8_chunk(w)
        total_w += _write_obj(df, q_np)
        scales.append(sc_np)
        r = r1
    if n == 0:
        raise PackError(f"cannot quantize empty tensor with shape {shape}")
    return total_w, scales


def _quantize_transposed_i8_streamed(
    df,
    fh: BinaryIO,
    file_offset: int,
    shape: List[int],
    st_dt: str,
) -> Tuple[int, List[np.ndarray]]:
    """Streams a BF16 [R, V] tensor as dense row-major INT8 [V, R] + FP16 [V] scales.

    Zaya's diffusion Markov head stores w2 as [rank, vocab], while the Loom
    Markov op consumes [vocab, rank] rows with one scale per vocab row.
    """
    r_dim, v_dim = shape
    if st_dt not in ("BF16", "F16"):
        raise PackError(f"transposed INT8 source dtype unsupported: {st_dt}")
    itemsize = _ST_ITEMSIZE[st_dt]
    row_bytes = v_dim * itemsize
    vchunk = max(1, kMaxChunkElements // max(r_dim, 1))
    total_w = 0
    scales: List[np.ndarray] = []
    v0 = 0
    while v0 < v_dim:
        v1 = min(v_dim, v0 + vchunk)
        width = v1 - v0
        parts: List[torch.Tensor] = []
        for r in range(r_dim):
            buf = _read_exact_at(fh, file_offset + r * row_bytes + v0 * itemsize, width * itemsize)
            if st_dt == "BF16":
                u16 = np.frombuffer(buf, dtype="<u2")
                f = np.left_shift(u16.astype(np.uint32), np.uint32(16)).view(np.float32)
            else:
                f = np.frombuffer(buf, dtype="<f2").astype(np.float32)
            parts.append(torch.from_numpy(f.reshape(1, width)))
        mat = torch.cat(parts, dim=0)  # [R, width]
        wt = mat.t().contiguous()      # [width, R]
        q_np, sc_np = _quantize_i8_chunk(wt)
        total_w += _write_obj(df, q_np)
        scales.append(sc_np)
        v0 = v1
    if v_dim == 0:
        raise PackError(f"cannot quantize empty tensor with shape {shape}")
    return total_w, scales


def _quantize_tensor_streamed(
    df,
    fh: BinaryIO,
    file_offset: int,
    shape: List[int],
    st_dt: str,
    args,
    H128: torch.Tensor | None,
) -> Tuple[int, List[np.ndarray], int]:
    """Streams one 2D tensor through bounded row chunks into df; returns (weight bytes, scale chunks, eff_g)."""
    n, k = shape
    k_req = 128 if args.rot_block == 128 else 32
    if k % k_req != 0:
        raise PackError(f"tensor with shape {shape}: K={k} unsupported (must be divisible by {k_req})")
    if args.group_size > 0 and k % args.group_size != 0:
        raise PackError(f"tensor with shape {shape}: K={k} not divisible by group size {args.group_size}")
    rows_per_chunk = max(1, kMaxChunkElements // max(k, 1))
    total_w = 0
    scales: List[np.ndarray] = []
    eff_g = None
    r = 0
    while r < n:
        r1 = min(n, r + rows_per_chunk)
        w = _rows_to_f32(fh, file_offset, r, r1, k, st_dt)
        if args.rot_block == 128:
            if H128 is None:
                raise PackError("missing Hadamard matrix for rotation")
            w = _apply_rwht_inplace(w, H128, args.rot_seed)
        words, sc_np, g_chunk = _quantize_chunk(w, args.group_size, args.qmin, 7, args.mse_clip)
        if eff_g is None:
            eff_g = g_chunk
        elif eff_g != g_chunk:
            raise PackError("inconsistent effective group size across chunks")
        words_le = words.astype("<u4", copy=False)
        total_w += _write_obj(df, words_le)
        scales.append(sc_np)
        r = r1
    if eff_g is None or n == 0:
        raise PackError(f"cannot quantize empty tensor with shape {shape}")
    return total_w, scales, eff_g


def _validate_config(cfg: dict) -> None:
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
        v = cfg.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise PackError(f"config.json missing/invalid {key}")
    for key in ("num_key_value_heads", "head_dim", "intermediate_size"):
        if key in cfg:
            v = cfg[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise PackError(f"config.json invalid {key}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=32, help="32, 128, or 0 for per-channel (4 bpw)")
    parser.add_argument("--rot-block", type=int, default=128, help="0 = unrotated, 128 = RWHT-128")
    parser.add_argument("--rot-seed", type=int, default=1337)
    parser.add_argument("--qmin", type=int, default=-8, choices=[-8, -7])
    parser.add_argument("--mse-clip", action="store_true", help="MSE-optimal clipping scale search")
    parser.add_argument("--attn-dtype", choices=["auto", "int4", "int8", "bf16"], default="auto",
                        help="Precision for self_attn.{q,k,v,o}_proj (auto: int8 for MoE models, int4 otherwise)")
    parser.add_argument("--dense-dtype", choices=["auto", "int4", "int8", "bf16"], default="auto",
                        help="Precision for non-routed MLP & shared_experts linears (auto: int8 for MoE models, int4 otherwise)")
    parser.add_argument("--quant-lm-head", action="store_true", help="Also quantize lm_head.weight")
    parser.add_argument("--lm-head-dtype", choices=["auto", "bf16", "int4", "int8"], default="auto",
                        help="lm_head precision (auto: int8 for Zaya, int4 when --quant-lm-head, else bf16)")
    parser.add_argument("--no-stack-experts", action="store_true", help="Disable generic MoE expert stacking")
    parser.add_argument("--uuid", type=str, default="", help="Optional fixed model UUID for DSpark compatibility")
    parser.add_argument("--align", type=int, default=256)
    parser.add_argument("--embed-tokenizer", action="store_true")
    parser.add_argument("--no-checksums", action="store_true")
    args = parser.parse_args()
    print(
        "[loom_pack_i4] warning: deprecated; use build/windows-release/loom_pack.exe "
        "(native C++ packer with parity-identical output)",
        file=sys.stderr,
    )

    if args.rot_block not in (0, 128):
        print("[loom_pack_i4] error: --rot-block must be 0 or 128", file=sys.stderr)
        return 2
    if args.align < 256 or (args.align & (args.align - 1)) != 0:
        print("[loom_pack_i4] error: --align must be power of two >= 256", file=sys.stderr)
        return 2
    if args.group_size < 0:
        print("[loom_pack_i4] error: --group-size must be 0 or positive", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_data = args.out.with_name(f".{args.out.name}.{os.getpid()}.data.tmp")
    tmp_out = args.out.with_name(f".{args.out.name}.{os.getpid()}.loom.tmp")
    ok = False
    try:
        _pack(args, tmp_data, tmp_out)
        ok = True
    except PackError as e:
        print(f"[loom_pack_i4] error: {e}", file=sys.stderr)
        return 1
    except (OSError, MemoryError, ValueError, RuntimeError) as e:
        print(f"[loom_pack_i4] error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    finally:
        try:
            tmp_data.unlink(missing_ok=True)
        except OSError:
            pass
        if not ok:
            try:
                tmp_out.unlink(missing_ok=True)
            except OSError:
                pass
    return 0


def _pack(args, tmp_data: Path, tmp_out: Path) -> None:
    t0 = time.time()
    cfg_path = args.model_dir / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as e:
        raise PackError(f"failed reading config.json: {e}") from e
    if not isinstance(cfg, dict):
        raise PackError("config.json root must be an object")
    _validate_config(cfg)
    st_entries = scan_safetensors_dir(args.model_dir)
    sf_cfg = cfg.get("single_forward") if isinstance(cfg.get("single_forward"), dict) else None
    if cfg.get("model_type") == "zaya" and sf_cfg is None:
        st_entries = [e for e in st_entries if not str(e[0]).startswith("diffusion_")]
    H128 = _make_hadamard(128) if args.rot_block == 128 else None
    do_crc = (not args.no_checksums) and _has_fast_crc32c()
    if not args.no_checksums and not do_crc:
        print("[loom_pack_i4] note: no native crc32c module installed; writing with checksums disabled (use loom_pack or pip install crc32c if desired)")

    # Build META (only emit optional architecture fields when present in config.json).
    eos_raw = cfg.get("eos_token_id", [1])
    eos_list = [int(x) for x in (eos_raw if isinstance(eos_raw, list) else [eos_raw])]
    if not eos_list:
        raise PackError("config.json eos_token_id list is empty")
    rope_theta = cfg.get("rope_theta")
    if rope_theta is None and isinstance(cfg.get("rope_parameters"), dict):
        rope_theta = cfg["rope_parameters"].get("rope_theta", 10000.0)
    if rope_theta is None:
        rope_theta = 10000.0
    codec_tag = "int4_sym_pc_fp16" if args.group_size == 0 else f"int4_sym_g{args.group_size}_fp16"
    is_moe_model = (cfg.get("n_routed_experts", cfg.get("num_experts")) or 0) > 0
    eff_attn_dtype = ("int8" if is_moe_model else "int4") if args.attn_dtype == "auto" else args.attn_dtype
    eff_dense_dtype = ("int8" if is_moe_model else "int4") if args.dense_dtype == "auto" else args.dense_dtype
    if args.lm_head_dtype == "auto":
        eff_lm_head_dtype = "int8" if cfg.get("model_type") == "zaya" else ("int4" if args.quant_lm_head else "bf16")
    else:
        eff_lm_head_dtype = args.lm_head_dtype
    quant_lm_head = eff_lm_head_dtype != "bf16"
    model_uuid = uuid.UUID(args.uuid).bytes if args.uuid else uuid.uuid4().bytes
    meta_items: List[Tuple[str, int, object]] = [
        ("model.name", 5, args.model_dir.name),
        ("model.arch", 5, cfg.get("model_type", "llama")),
        ("model.dtype", 5, "bf16"),
        ("model.quant_codec", 5, codec_tag),
        ("model.quant_attn_dtype", 5, eff_attn_dtype),
        ("model.quant_dense_dtype", 5, eff_dense_dtype),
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
    if cfg.get("model_type") == "zaya":
        head_dim_v = int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]))
        partial_v = float(cfg.get("partial_rotary_factor", 1.0))
        rot_v = int(head_dim_v * partial_v + 0.5) if 0.0 < partial_v < 1.0 else head_dim_v
        meta_items.extend([
            ("model.cca_time0", 1, int(cfg.get("cca_time0", 2))),
            ("model.cca_time1", 1, int(cfg.get("cca_time1", 2))),
            ("model.router_hidden_size", 1, int(cfg.get("router_hidden_size", 256))),
            ("model.partial_rotary_factor", 3, partial_v),
            ("model.rotary_dim", 1, rot_v),
        ])
        if sf_cfg is not None:
            sf_rank = int(sf_cfg.get("markov_rank", 256))
            sf_block = int(sf_cfg.get("block_size", 16))
            sf_mask = int(sf_cfg.get("mask_token_id", 4))
            sf_steps = int(sf_cfg.get("num_speculative_tokens", 7))
            if sf_rank <= 0 or sf_block <= 0 or sf_steps <= 0:
                raise PackError("single_forward config has non-positive block/rank/steps")
            meta_items.extend([
                ("draft.single_forward", 4, True),
                ("draft.block_size", 1, sf_block),
                ("draft.draft_steps", 1, sf_steps),
                ("draft.markov_rank", 1, sf_rank),
                ("draft.mask_token_id", 1, sf_mask),
                ("draft.vocab_size", 1, int(cfg["vocab_size"])),
                ("draft.temperature_scale", 3, float(sf_cfg.get("draft_temperature_scale", 0.6))),
            ])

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
            for _, e in items:
                regular_entries.append(e)
            continue
        first_dt, first_shape = items[0][1][2], items[0][1][3]
        if any(e[2] != first_dt or e[3] != first_shape for _, e in items):
            for _, e in items:
                regular_entries.append(e)
            continue
        stacked_groups.append((f"{prefix}.{suffix}", [e for _, e in items]))

    if quant_lm_head and cfg.get("tie_word_embeddings", False):
        has_lm_head = any(e[0] == "lm_head.weight" for e in regular_entries)
        if not has_lm_head:
            embed_entry = next((e for e in regular_entries if e[0] == "model.embed_tokens.weight"), None)
            if embed_entry is None:
                raise PackError("tie_word_embeddings=true but model.embed_tokens.weight not found")
            # Keep the BF16 embedding table for fast lookup and emit a separate quantized
            # output projection (lm_head.weight) from the same source tensor.
            regular_entries.append(("lm_head.weight", embed_entry[1], embed_entry[2], embed_entry[3],
                                    embed_entry[4], embed_entry[5]))

    tndx: List[dict] = []
    qmet_entries: List[dict] = []
    data_cursor = 0
    q_count = 0
    q8_count = 0
    total_w_elems = 0
    total_w_bytes = 0

    pool = _ShardPool()
    bounce = bytearray(kCopyChunkBytes)
    df = None
    try:
        df = open(tmp_data, "wb")
        for name, spath, st_dt, shape, foff, nbytes in regular_entries:
            fh = pool.get(spath)
            if name == "diffusion_output_layer.weight":
                if len(shape) != 2:
                    raise PackError(f"diffusion_output_layer.weight must be 2D, got {shape}")
                loc_args = argparse.Namespace(**vars(args))
                loc_args.rot_block = 0
                n_out, k_in = shape
                w_off = _align_stream(df, data_cursor, args.align)
                w_bytes, scales = _quantize_tensor_i8_streamed(df, fh, foff, shape, st_dt, loc_args, None)
                data_cursor = w_off + w_bytes
                s_name = f"{name}.scales"
                q_idx = len(qmet_entries)
                qmet_entries.append({
                    "codec": "int8_sym_pc_fp16",
                    "group_size": k_in,
                    "qmin": -127,
                    "qmax": 127,
                    "offset": 0,
                    "pack": "i8_row",
                    "scale_tensor": s_name,
                    "rotation": {"kind": "none"},
                })
                tndx.append({
                    "name": name,
                    "raw_dtype": DTYPE_INT8,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [n_out, k_in],
                    "quant_meta_idx": q_idx,
                    "data_offset": w_off,
                    "byte_size": w_bytes,
                })
                s_off = _align_stream(df, data_cursor, args.align)
                s_bytes = _write_scales(df, scales)
                data_cursor = s_off + s_bytes
                tndx.append({
                    "name": s_name,
                    "raw_dtype": DTYPE_FP16,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [n_out],
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": s_off,
                    "byte_size": s_bytes,
                })
                q8_count += 1
                total_w_elems += n_out * k_in
                total_w_bytes += w_bytes + s_bytes
                continue
            if name == "diffusion_markov_head.w2":
                if len(shape) != 2:
                    raise PackError(f"diffusion_markov_head.w2 must be 2D, got {shape}")
                r_dim, v_dim = shape
                v_off = _align_stream(df, data_cursor, args.align)
                w_bytes, scales = _quantize_transposed_i8_streamed(df, fh, foff, shape, st_dt)
                data_cursor = v_off + w_bytes
                s_name = f"{name}.scales"
                q_idx = len(qmet_entries)
                qmet_entries.append({
                    "codec": "int8_sym_pc_fp16",
                    "group_size": r_dim,
                    "qmin": -127,
                    "qmax": 127,
                    "offset": 0,
                    "pack": "i8_row",
                    "scale_tensor": s_name,
                    "rotation": {"kind": "none"},
                })
                tndx.append({
                    "name": name,
                    "raw_dtype": DTYPE_INT8,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [v_dim, r_dim],
                    "quant_meta_idx": q_idx,
                    "data_offset": v_off,
                    "byte_size": w_bytes,
                })
                s_off = _align_stream(df, data_cursor, args.align)
                s_bytes = _write_scales(df, scales)
                data_cursor = s_off + s_bytes
                tndx.append({
                    "name": s_name,
                    "raw_dtype": DTYPE_FP16,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [v_dim],
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": s_off,
                    "byte_size": s_bytes,
                })
                q8_count += 1
                total_w_elems += r_dim * v_dim
                total_w_bytes += w_bytes + s_bytes
                continue
            target_dt = _tensor_quant_dtype(name, shape, quant_lm_head, eff_attn_dtype, eff_dense_dtype, eff_lm_head_dtype)
            if target_dt == "int4":
                n_out, k_in = shape
                w_off = _align_stream(df, data_cursor, args.align)
                w_bytes, scales, eff_g = _quantize_tensor_streamed(df, fh, foff, shape, st_dt, args, H128)
                data_cursor = w_off + w_bytes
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
                tndx.append({
                    "name": name,
                    "raw_dtype": DTYPE_INT4_SYM_G,
                    "layout_kind": LAYOUT_PACKED_I4,
                    "dims": [n_out, k_in],
                    "quant_meta_idx": q_idx,
                    "data_offset": w_off,
                    "byte_size": w_bytes,
                })
                s_off = _align_stream(df, data_cursor, args.align)
                s_bytes = _write_scales(df, scales)
                data_cursor = s_off + s_bytes
                tndx.append({
                    "name": s_name,
                    "raw_dtype": DTYPE_FP16,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [n_out, k_in // eff_g],
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": s_off,
                    "byte_size": s_bytes,
                })
                q_count += 1
                total_w_elems += n_out * k_in
                total_w_bytes += w_bytes + s_bytes
            elif target_dt == "int8":
                if len(shape) == 3:
                    e_cnt, n_out, k_in = shape
                    flat_shape = [e_cnt * n_out, k_in]
                    loc_args = argparse.Namespace(**vars(args))
                    loc_args.rot_block = 0
                    w_off = _align_stream(df, data_cursor, args.align)
                    w_bytes, scales = _quantize_tensor_i8_streamed(df, fh, foff, flat_shape, st_dt, loc_args, None)
                    data_cursor = w_off + w_bytes
                    s_name = f"{name}.scales"
                    q_idx = len(qmet_entries)
                    qmet_entries.append({
                        "codec": "int8_sym_pc_fp16",
                        "group_size": k_in,
                        "qmin": -127,
                        "qmax": 127,
                        "offset": 0,
                        "pack": "i8_row",
                        "scale_tensor": s_name,
                        "rotation": {"kind": "none"},
                    })
                    tndx.append({
                        "name": name,
                        "raw_dtype": DTYPE_INT8,
                        "layout_kind": LAYOUT_DENSE,
                        "dims": [e_cnt, n_out, k_in],
                        "quant_meta_idx": q_idx,
                        "data_offset": w_off,
                        "byte_size": w_bytes,
                    })
                    s_off = _align_stream(df, data_cursor, args.align)
                    s_bytes = _write_scales(df, scales)
                    data_cursor = s_off + s_bytes
                    tndx.append({
                        "name": s_name,
                        "raw_dtype": DTYPE_FP16,
                        "layout_kind": LAYOUT_DENSE,
                        "dims": [e_cnt, n_out],
                        "quant_meta_idx": 0xFFFFFFFF,
                        "data_offset": s_off,
                        "byte_size": s_bytes,
                    })
                    q8_count += 1
                    total_w_elems += e_cnt * n_out * k_in
                    total_w_bytes += w_bytes + s_bytes
                else:
                    n_out, k_in = shape
                    w_off = _align_stream(df, data_cursor, args.align)
                    w_bytes, scales = _quantize_tensor_i8_streamed(df, fh, foff, shape, st_dt, args, H128)
                    data_cursor = w_off + w_bytes
                    s_name = f"{name}.scales"
                    q_idx = len(qmet_entries)
                    qmet_entries.append({
                        "codec": "int8_sym_pc_fp16",
                        "group_size": k_in,
                        "qmin": -127,
                        "qmax": 127,
                        "offset": 0,
                        "pack": "i8_row",
                        "scale_tensor": s_name,
                        "rotation": (
                            {"kind": "rwht", "block": 128, "seed": args.rot_seed, "folded_offline": True}
                            if args.rot_block == 128 else {"kind": "none"}
                        ),
                    })
                    tndx.append({
                        "name": name,
                        "raw_dtype": DTYPE_INT8,
                        "layout_kind": LAYOUT_DENSE,
                        "dims": [n_out, k_in],
                        "quant_meta_idx": q_idx,
                        "data_offset": w_off,
                        "byte_size": w_bytes,
                    })
                    s_off = _align_stream(df, data_cursor, args.align)
                    s_bytes = _write_scales(df, scales)
                    data_cursor = s_off + s_bytes
                    tndx.append({
                        "name": s_name,
                        "raw_dtype": DTYPE_FP16,
                        "layout_kind": LAYOUT_DENSE,
                        "dims": [n_out],
                        "quant_meta_idx": 0xFFFFFFFF,
                        "data_offset": s_off,
                        "byte_size": s_bytes,
                    })
                    q8_count += 1
                    total_w_elems += n_out * k_in
                    total_w_bytes += w_bytes + s_bytes
            else:
                raw_dt, _ = _ST_DTYPE_MAP[st_dt]
                r_off = _align_stream(df, data_cursor, args.align)
                _copy_tensor_streamed(df, fh, foff, nbytes, bounce)
                data_cursor = r_off + nbytes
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
            if should_quantize(members[0][0], shape, quant_lm_head):
                n_out, k_in = shape
                w_off = _align_stream(df, data_cursor, args.align)
                scale_chunks: List[np.ndarray] = []
                w_total = 0
                eff_g = k_in
                for _, spath, m_dt, m_shape, foff, _nbytes in members:
                    fh = pool.get(spath)
                    wb, scales, member_eff_g = _quantize_tensor_streamed(df, fh, foff, m_shape, m_dt, args, H128)
                    w_total += wb
                    eff_g = member_eff_g
                    scale_chunks.extend(scales)
                data_cursor = w_off + w_total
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
                s_off = _align_stream(df, data_cursor, args.align)
                s_bytes = _write_scales(df, scale_chunks)
                data_cursor = s_off + s_bytes
                tndx.append({
                    "name": s_name,
                    "raw_dtype": DTYPE_FP16,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [e_cnt, n_out, k_in // eff_g],
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": s_off,
                    "byte_size": s_bytes,
                })
                q_count += e_cnt
                total_w_elems += e_cnt * n_out * k_in
                total_w_bytes += w_total + s_bytes
                if (g_idx + 1) % 9 == 0 or (g_idx + 1) == len(stacked_groups):
                    print(f"[loom_pack_i4] stacked experts {g_idx + 1}/{len(stacked_groups)} ({stacked_name} [{e_cnt},{n_out},{k_in}]) elapsed={time.time() - t0:.1f}s", flush=True)
            else:
                raw_dt, _ = _ST_DTYPE_MAP[st_dt]
                r_off = _align_stream(df, data_cursor, args.align)
                r_total = 0
                for _, spath, _m_dt, _m_shape, foff, nbytes in members:
                    fh = pool.get(spath)
                    _copy_tensor_streamed(df, fh, foff, nbytes, bounce)
                    r_total += nbytes
                data_cursor = r_off + r_total
                tndx.append({
                    "name": stacked_name,
                    "raw_dtype": raw_dt,
                    "layout_kind": LAYOUT_DENSE,
                    "dims": [e_cnt] + shape,
                    "quant_meta_idx": 0xFFFFFFFF,
                    "data_offset": r_off,
                    "byte_size": r_total,
                })
        df.close()
        df = None
    finally:
        if df is not None:
            try:
                df.close()
            except OSError:
                pass
        pool.close()

    meta_bytes = encode_meta(meta_items)
    tndx_bytes = encode_tndx(tndx)
    qmet_bytes = json.dumps({"schema_version": 1, "entries": qmet_entries}, indent=None).encode("utf-8")
    ttok_bytes = encode_ttok(args.model_dir, cfg) if args.embed_tokenizer else b""

    sections = [(TAG_META, meta_bytes), (TAG_TNDX, tndx_bytes), (TAG_QMET, qmet_bytes)]
    if ttok_bytes:
        sections.append((TAG_TTOK, ttok_bytes))
    sec_count = len(sections) + 1  # + DATA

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
            _align_stream(out, out.tell(), args.align)

        crc_state = 0
        with open(tmp_data, "rb") as df:
            while True:
                chunk = df.read(kCopyChunkBytes)
                if not chunk:
                    break
                out.write(chunk)
                if do_crc:
                    crc_state = _CRC32C_NATIVE(crc_state, chunk)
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
            model_uuid,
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
        f"{len(tndx)} tensors, {q_count} INT4 + {q8_count} INT8 matrices @ {bpw:.3f} bpw, "
        f"attn={eff_attn_dtype}, dense={eff_dense_dtype}, "
        f"rot={args.rot_block}, g={args.group_size}, q=[{args.qmin},7], clip={args.mse_clip}, "
        f"crc32c={int(do_crc)}) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    raise SystemExit(main())
