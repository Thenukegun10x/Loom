"""Lossless row-delta bitpacked FP8 E4M3 scale codec helpers for FlyDSL kernels.

Packed layout (LayoutKind::PackedFP8RowDelta, magic 0x31534346 "FCS1"):
  header:  16 x uint32 (64 bytes)
    [0] magic, [1] version=1, [2] rows (=E*N), [3] rowlen (=K/16),
    [4] base_off_words, [5] offs_off_words, [6] data_off_words, [7] total_bytes
  bases:   rows x uint8  (per-row min FP8 byte)
  offsets: rows x uint32 (byte offset from data_off, aligned 4, low 2 bits = width code)
  data:    packed rows, each padded to 4 bytes:
    code 0: 4-bit deltas (rowlen/2 bytes, low nibble = even index)
    code 1: 6-bit deltas (ceil(rowlen*6/8) bytes, little-endian bitstream)
    code 2: raw 8-bit row (rowlen bytes)

Word j (4 consecutive scales, as consumed by the NVFP4 kernels) is decoded back into
an int32 with byte0..3 = reconstructed FP8 E4M3 scale bytes, bit-identical to dense.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf


def _shrui_v(x: fx.Int32, sh: fx.Int32) -> fx.Int32:
    return fx.Int32(arith.shrui(x.ir_value(), sh.ir_value()))


def _shli_v(x: fx.Int32, sh: fx.Int32) -> fx.Int32:
    return fx.Int32(arith.shli(x.ir_value(), sh.ir_value()))


def _shrui_k(x: fx.Int32, sh: int) -> fx.Int32:
    return fx.Int32(arith.shrui(x.ir_value(), fx.Int32(sh).ir_value()))


def _shli_k(x: fx.Int32, sh: int) -> fx.Int32:
    return fx.Int32(arith.shli(x.ir_value(), fx.Int32(sh).ir_value()))


def packed_scale_offsets(WS: fx.Pointer):
    """Returns (base_off_words, offs_off_words, data_off_words) from the packed header."""
    return WS[4], WS[5], WS[6]


def load_packed_scale_meta(
    WS: fx.Pointer,
    base_w: fx.Int32,
    offs_w: fx.Int32,
    row: fx.Int32,
):
    """Loads row-invariant packed scale metadata: (code, off4, base)."""
    offw = WS[offs_w + row]
    code = offw & fx.Int32(3)
    # Clear low 2 bits via shifts (offsets are 4-byte aligned).
    off4 = _shli_k(_shrui_k(offw, 2), 2)
    bword = WS[base_w + _shrui_k(row, 2)]
    shb = _shli_k(row & fx.Int32(3), 3)
    base = _shrui_v(bword, shb) & fx.Int32(0xFF)
    return code, off4, base


def load_packed_scale_word_with_meta(
    WS: fx.Pointer,
    data_w: fx.Int32,
    code: fx.Int32,
    off4: fx.Int32,
    base: fx.Int32,
    j: fx.Int32,
) -> fx.Int32:
    """Loads the 4 reconstructed FP8 scale bytes for word index j using hoisted metadata."""
    z = fx.Int32(0)
    one = fx.Int32(1)

    def _add_pack(d0, d1, d2, d3):
        b0 = base + d0
        b1 = base + d1
        b2 = base + d2
        b3 = base + d3
        return b0 | _shli_k(b1, 8) | _shli_k(b2, 16) | _shli_k(b3, 24)

    def _res4():
        # 4-bit: each word j covers 2 bytes (4 nibbles); two j per int32 word.
        row_w = _shrui_k(off4, 2)
        w = WS[data_w + row_w + _shrui_k(j, 1)]
        sh = _shli_k(j & one, 4)
        n16 = _shrui_v(w, sh) & fx.Int32(0xFFFF)
        d0 = n16 & fx.Int32(15)
        d1 = _shrui_k(n16, 4) & fx.Int32(15)
        d2 = _shrui_k(n16, 8) & fx.Int32(15)
        d3 = _shrui_k(n16, 12) & fx.Int32(15)
        return _add_pack(d0, d1, d2, d3)

    def _res6():
        # 6-bit: each word j covers 3 bytes (4 values * 6 bits) at offset j*3.
        bpos = off4 + j * fx.Int32(3)
        widx = _shrui_k(bpos, 2)
        sh = _shli_k(bpos & fx.Int32(3), 3)
        lo = WS[data_w + widx]
        hi = WS[data_w + widx + one]
        rot = (fx.Int32(32) - sh) & fx.Int32(31)
        comb_rot = _shrui_v(lo, sh) | _shli_v(hi, rot)
        comb = (sh == z).select(lo, comb_rot) & fx.Int32(0xFFFFFF)
        d0 = comb & fx.Int32(63)
        d1 = _shrui_k(comb, 6) & fx.Int32(63)
        d2 = _shrui_k(comb, 12) & fx.Int32(63)
        d3 = _shrui_k(comb, 18) & fx.Int32(63)
        return _add_pack(d0, d1, d2, d3)

    def _res8():
        return WS[data_w + _shrui_k(off4, 2) + j]

    i32_ty = ir.IntegerType.get_signless(32)
    if0 = scf.IfOp((code == z).ir_value(), [i32_ty], has_else=True)
    with ir.InsertionPoint(if0.then_block):
        scf.yield_([_res4().ir_value()])
    with ir.InsertionPoint(if0.else_block):
        if1 = scf.IfOp((code == one).ir_value(), [i32_ty], has_else=True)
        with ir.InsertionPoint(if1.then_block):
            scf.yield_([_res6().ir_value()])
        with ir.InsertionPoint(if1.else_block):
            scf.yield_([_res8().ir_value()])
        scf.yield_([if1.results[0]])
    return fx.Int32(if0.results[0])


def load_packed_scale_word(
    WS: fx.Pointer,
    base_w: fx.Int32,
    offs_w: fx.Int32,
    data_w: fx.Int32,
    row: fx.Int32,
    j: fx.Int32,
) -> fx.Int32:
    """Loads the 4 reconstructed FP8 scale bytes for (global row, word index j)."""
    code, off4, base = load_packed_scale_meta(WS, base_w, offs_w, row)
    return load_packed_scale_word_with_meta(WS, data_w, code, off4, base, j)
