"""Batched 128-bit vectorized multi-plane expert scatter/gather kernel for ExpertTier offloading.

Copies all planes of `num_ops` experts in one launch at full GDDR6 bandwidth,
optionally duplicating each read into a second destination buffer (dual scatter:
blob_stage_ -> stage_base_ + vram_pool_ in a single source read).

All plane offsets, strides, and lengths are expressed in 16-byte (int32x4) units.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx


def _load_u4(copy_atom, div_tensor, idx):
    r = fx.make_rmem_tensor(4, fx.Int32)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_u4(copy_atom, val, div_tensor, idx):
    r = fx.make_rmem_tensor(4, fx.Int32)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def make_expert_copy_batch_launcher(
    dtype_str: str = "int32",
    block_size: int = 256,
    cache_mod: int = 0,
):
    del dtype_str  # Always copies raw 16-byte (int32x4) chunks.

    @flyc.kernel
    def _expert_copy_batch_kernel(
        SRC: fx.Pointer,
        DST1: fx.Pointer,
        DST2: fx.Pointer,
        PLANE_META: fx.Pointer,
        OP_IDX: fx.Pointer,
        src_total_u4: fx.Int32,
        dst1_total_u4: fx.Int32,
        dst2_total_u4: fx.Int32,
        num_ops: fx.Int32,
        num_planes: fx.Int32,
        splits: fx.Int32,
    ):
        bx = fx.block_idx.x
        plane = fx.block_idx.y
        tid = fx.thread_idx.x

        op = bx // splits
        sp = bx - op * splits
        if op < num_ops and plane < num_planes:
            pm = plane * fx.Int32(7)
            src_po = PLANE_META[pm + fx.Int32(0)]
            dst1_po = PLANE_META[pm + fx.Int32(1)]
            dst2_po = PLANE_META[pm + fx.Int32(2)]
            len_u4 = PLANE_META[pm + fx.Int32(3)]
            src_st = PLANE_META[pm + fx.Int32(4)]
            dst1_st = PLANE_META[pm + fx.Int32(5)]
            dst2_st = PLANE_META[pm + fx.Int32(6)]

            ob = op * fx.Int32(3)
            si = OP_IDX[ob + fx.Int32(0)]
            if si >= fx.Int32(0):
                d1i = OP_IDX[ob + fx.Int32(1)]
                d2i = OP_IDX[ob + fx.Int32(2)]

                s_off = src_po + si * src_st
                d1_off = dst1_po + d1i * dst1_st

                src_t = fx.rocdl.make_buffer_tensor(
                    fx.make_view(SRC, fx.make_layout(src_total_u4 * fx.Int32(4), 1))
                )
                dst1_t = fx.rocdl.make_buffer_tensor(
                    fx.make_view(DST1, fx.make_layout(dst1_total_u4 * fx.Int32(4), 1))
                )
                src_div = fx.logical_divide(src_t, fx.make_layout(4, 1))
                dst1_div = fx.logical_divide(dst1_t, fx.make_layout(4, 1))

                copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                start = sp * fx.Int32(block_size) + tid
                step = splits * fx.Int32(block_size)

                if d2i >= fx.Int32(0):
                    d2_off = dst2_po + d2i * dst2_st
                    dst2_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(DST2, fx.make_layout(dst2_total_u4 * fx.Int32(4), 1))
                    )
                    dst2_div = fx.logical_divide(dst2_t, fx.make_layout(4, 1))
                    for idx in fx.range(start, len_u4, step):
                        val = _load_u4(copy_atom, src_div, s_off + idx)
                        _store_u4(copy_atom, val, dst1_div, d1_off + idx)
                        _store_u4(copy_atom, val, dst2_div, d2_off + idx)
                else:
                    for idx in fx.range(start, len_u4, step):
                        val = _load_u4(copy_atom, src_div, s_off + idx)
                        _store_u4(copy_atom, val, dst1_div, d1_off + idx)

    @flyc.jit
    def launch_expert_copy_batch(
        SRC: fx.Pointer,
        DST1: fx.Pointer,
        DST2: fx.Pointer,
        PLANE_META: fx.Pointer,
        OP_IDX: fx.Pointer,
        src_total_u4: fx.Int32,
        dst1_total_u4: fx.Int32,
        dst2_total_u4: fx.Int32,
        num_ops: fx.Int32,
        num_planes: fx.Int32,
        splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _expert_copy_batch_kernel(
            SRC,
            DST1,
            DST2,
            PLANE_META,
            OP_IDX,
            src_total_u4,
            dst1_total_u4,
            dst2_total_u4,
            num_ops,
            num_planes,
            splits,
        ).launch(
            grid=(num_ops * splits, num_planes, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        p = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            p, p, p, p, p,
            fx.Int32(1024), fx.Int32(1024), fx.Int32(1024),
            fx.Int32(1), fx.Int32(6), fx.Int32(4),
            fx.Stream(None),
        )

    return launch_expert_copy_batch, sample_args
