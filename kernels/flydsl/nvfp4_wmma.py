"""Grouped lossless NVFP4 (E2M1 + FP8 E4M3 g16 + per-expert outer) BF16 WMMA MoE prefill kernels for gfx1201.

Uses native RDNA4 `wmma_f32_16x16x16_bf16` with exact lossless `2 * E2M1 * E4M3FN -> BF16`
on-the-fly weight decode via `v_perm_b32` + `rocdl.cvt_f32_fp8` + FP32 scale multiply +
exact top-16-bit BF16 pack:
  - Positive `2 * E2M1` in `{0, 1, 2, 3, 4, 6, 8, 12}` maps directly to normal E4M3FN bytes
    `{0x00, 0x38, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54}` (no subnormals), matching `nvfp4.py`'s
    pre-folded `OUTER[e] = 0.5 * amax[e] / denom` verbatim.
  - Because E2M1 (2 mantissa bits) + E4M3FN (3 mantissa bits) = 5 mantissa bits <= 7 BF16
    mantissa bits and max magnitude `12 * 448 = 5376`, `2 * E2M1 * E4M3FN` fits in BF16 with
    zero rounding error and exact zero low 16 bits in FP32.
  - Activations stay in native BF16 (no quantization kernel, no `xs`/`ws` loads or `cvt_f32_i32`
    in the inner WMMA K-loop).

Two grouped kernels sharing CSR `(sorted_slot, expert_offsets)` from `moe_align_sort`:
  1. `make_nvfp4_moe_w13_silu_bf16_wmma_launcher`:
       interleaved W13 [E, 2*I, K/2] -> raw-gate SoftcappedSwiGLU -> BF16 MID [M*TK, I]
  2. `make_nvfp4_moe_w2_bf16_wmma_launcher`:
       reads BF16 MID[sorted_slot], W2 [E, H, I/2] -> scattered BF16 PART [M*TK, H]
       (reduced via existing `moe_weighted_reduce`).

Measured on RX 9070 XT (Inkling-2-Mini E=128, top_k=8, H=2304, I=1152):
  - M=1024 (`96x128k64_r22_w34`): ~1.07 ms w13 + ~0.54 ms w2 = ~1.61 ms/layer (~81 TFLOPS, 356 GB/s)
  - M=512  (`96x128k64_r22_w34`): ~0.88 ms w13 + ~0.46 ms w2 = ~1.35 ms/layer (~425 GB/s)
  - M=64..256 (`32x64k64_r12_w22`): ~505-519 GB/s (84-86% of 600 GB/s peak)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, rocdl, scf, vector

from linear_i4_w4a8 import _load_vec, _shrui_i32
from nvfp4 import _cvt_fp8_f32, _perm_b32, _softcap_swiglu
from nvfp4_scale import (
    load_packed_scale_meta,
    load_packed_scale_word_with_meta,
    packed_scale_offsets,
)

# Exact normal E4M3FN byte LUT for 2 * E2M1 magnitudes {0, 1, 2, 3, 4, 6, 8, 12}:
# Matches nvfp4.py's pre-folded OUTER[e] = 0.5 * amax[e] / denom without extra * 2.0.
_E2M1_X2_FP8_LO = 0x44403800  # {0, 1, 2, 3}
_E2M1_X2_FP8_HI = 0x54504C48  # {4, 6, 8, 12}


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _sched_barrier():
    llvm.inline_asm(None, [], "", "", has_side_effects=True)


def _scf_if_do(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _scf_for_vecs(start, stop, step, init_vecs, body_fn):
    idx_ty = ir.IndexType.get()
    i32_ty = ir.IntegerType.get_signless(32)
    loop = scf.ForOp(
        arith.index_cast(idx_ty, start.ir_value()),
        arith.index_cast(idx_ty, stop.ir_value()),
        arith.index_cast(idx_ty, step.ir_value()),
        [v.ir_value() for v in init_vecs],
    )
    with ir.InsertionPoint(loop.body):
        iv = fx.Int32(arith.index_cast(i32_ty, loop.induction_variable))
        cur = [fx.Vector(a) for a in loop.inner_iter_args]
        nxt = body_fn(iv, cur)
        scf.yield_([v.ir_value() for v in nxt])
    return [fx.Vector(r) for r in loop.results]


def _decode_e2m1_x2_to_fp8_4(w4: fx.Int32, hi_tbl: fx.Int32, lo_tbl: fx.Int32) -> fx.Int32:
    mag = w4 & fx.Int32(0x07070707)
    sgn = (w4 & fx.Int32(0x08080808)) << fx.Int32(4)
    return _perm_b32(hi_tbl, lo_tbl, mag) | sgn


def _pack_bf16x2_exact(f0: fx.Float32, f1: fx.Float32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    b0 = fx.Int32(arith.bitcast(i32_ty, f0.ir_value()))
    b1 = fx.Int32(arith.bitcast(i32_ty, f1.ir_value()))
    return _shrui_i32(b0, 16) | (b1 & fx.Int32(0xFFFF0000))


def _wmma_bf16(a_i32x4, b_i32x4, acc_f8):
    v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    a_b = vector.bitcast(v8i16, a_i32x4.ir_value())
    b_b = vector.bitcast(v8i16, b_i32x4.ir_value())
    c = acc_f8.ir_value()
    return fx.Vector(rocdl.wmma_f32_16x16x16_bf16_(c.type, a_b, b_b, c))


def _check_cfg(bm: int, bn: int, bk: int, rm: int, rn: int, wm: int, wn: int) -> int:
    assert bk in (64, 128), "NVFP4 BF16 WMMA expects bk in (64, 128)"
    nthr = wm * wn * 32
    assert bm == 16 * rm * wm
    assert bn == 16 * rn * wn
    return nthr


def _bf16_nvfp4_tile_pass(
    X_BF, W_e, WS_SCALE, ws_row_base, ws_base_w, ws_offs_w, ws_data_w, packed,
    IDX_LDS, smem,
    M_x, K,
    BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
    sched_ki: bool, wm_skip: bool, pad: int, swz: bool, t_cnt,
    double_lds: bool = False,
):
    tid = fx.thread_idx.x
    wave = _shrui_i32(tid, 5)
    lane = tid & fx.Int32(31)
    wave_m = wave // fx.Int32(WAVES_N)
    wave_n = wave % fx.Int32(WAVES_N)
    lg = _shrui_i32(lane, 4)
    lw = lane & fx.Int32(15)

    BK_W2 = BK // 2
    A_STRIDE = BK_W2 if swz else (BK_W2 + pad)
    B_STRIDE = BK_W2 if swz else (BK_W2 + pad)
    A_V4 = BK // 8
    B_V4 = BK // 32
    A_TOTAL = BM * A_V4
    B_TOTAL = BN * B_V4
    A_LOADS = (A_TOTAL + NTHR - 1) // NTHR
    B_LOADS = (B_TOTAL + NTHR - 1) // NTHR
    A_ROWS_IT = max(NTHR // A_V4, 1)
    B_ROWS_IT = max(NTHR // B_V4, 1)
    A_V4_SH = 3 if A_V4 == 8 else 4
    B_V4_SH = 1 if B_V4 == 2 else 2
    BK_SH = 6 if BK == 64 else 7

    a_lds_bufs = (smem.a_lds0, smem.a_lds1) if double_lds else (smem.a_lds,)
    b_lds_bufs = (smem.b_lds0, smem.b_lds1) if double_lds else (smem.b_lds,)

    a_c4_idx = tid & fx.Int32(A_V4 - 1)
    a_c4 = a_c4_idx * fx.Int32(4)
    a_r0 = _shrui_i32(tid, A_V4_SH)
    b_c4_idx = tid & fx.Int32(B_V4 - 1)
    b_c4 = b_c4_idx * fx.Int32(16)
    b_r0 = _shrui_i32(tid, B_V4_SH)

    k_w2 = _shrui_i32(K, 1)
    k_v4 = _shrui_i32(K, 3)
    k_bw4 = _shrui_i32(K, 3)
    k_bv4 = _shrui_i32(K, 5)
    k_ws = _shrui_i32(K, 6)
    k_bk = _shrui_i32(K, BK_SH)

    x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X_BF, fx.make_layout(M_x * k_w2, 1)))
    w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W_e, fx.make_layout(k_bw4 * fx.Int32(BN), 1)))
    x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
    a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

    lo_tbl = fx.Int32(_E2M1_X2_FP8_LO)
    hi_tbl = fx.Int32(_E2M1_X2_FP8_HI)
    nib_m = fx.Int32(0x0F0F0F0F)
    z = fx.Int32(0)
    zf = fx.Float32(0.0)
    zero_i4 = fx.Vector.from_elements([z] * 4, fx.Int32)
    zero_f8 = fx.Vector.from_elements([zf] * 8, fx.Float32)
    wm_off = wave_m * fx.Int32(REG_M * 16)
    wn_off = wave_n * fx.Int32(REG_N * 16)

    def _swz_c(row, col4):
        return col4 ^ ((row & fx.Int32(7)) << fx.Int32(2))

    def _dec_store_b_j(bp_row, col_base_i32, bv, j, sc, rw):
        w = bv[j]
        fe = _decode_e2m1_x2_to_fp8_4(w & nib_m, hi_tbl, lo_tbl)
        fo = _decode_e2m1_x2_to_fp8_4(_shrui_i32(w, 4) & nib_m, hi_tbl, lo_tbl)
        out4 = []
        for bi in range_constexpr(2):
            e0 = _cvt_fp8_f32(fe, 2 * bi) * sc
            o0 = _cvt_fp8_f32(fo, 2 * bi) * sc
            e1 = _cvt_fp8_f32(fe, 2 * bi + 1) * sc
            o1 = _cvt_fp8_f32(fo, 2 * bi + 1) * sc
            out4.append(_pack_bf16x2_exact(e0, o0))
            out4.append(_pack_bf16x2_exact(e1, o1))
        c = col_base_i32 + fx.Int32(j * 4)
        cs = _swz_c(rw, c) if swz else c
        (bp_row + cs).store(fx.Vector.from_elements(out4, fx.Int32).ir_value())

    # Hoist row-invariant packed-scale metadata (code, off4, base) out of the K-loop.
    ws_meta_list = []
    if const_expr(packed != 0):
        for it in range_constexpr(B_LOADS):
            row = b_r0 + fx.Int32(it * B_ROWS_IT)
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                ws_meta_list.append(load_packed_scale_meta(WS_SCALE, ws_base_w, ws_offs_w, ws_row_base + row))
            else:
                if_m = scf.IfOp((row < fx.Int32(BN)).ir_value(), [z.ir_value().type] * 3, has_else=True)
                with ir.InsertionPoint(if_m.then_block):
                    mc, mo, mb = load_packed_scale_meta(WS_SCALE, ws_base_w, ws_offs_w, ws_row_base + row)
                    scf.yield_([mc.ir_value(), mo.ir_value(), mb.ir_value()])
                with ir.InsertionPoint(if_m.else_block):
                    scf.yield_([z.ir_value(), z.ir_value(), z.ir_value()])
                ws_meta_list.append((fx.Int32(if_m.results[0]), fx.Int32(if_m.results[1]), fx.Int32(if_m.results[2])))

    def _load_gmem(kt):
        dv_a = kt * fx.Int32(A_V4)
        dv_b = kt * fx.Int32(B_V4)
        ag = []
        for it in range_constexpr(A_LOADS):
            row = a_r0 + fx.Int32(it * A_ROWS_IT)
            if const_expr(A_LOADS * NTHR == A_TOTAL):
                if const_expr(IDX_LDS is not None):
                    idx_m = (IDX_LDS.ptr + row).load(fx.Int32)
                else:
                    idx_m = fx.min(t_cnt[0] + row, t_cnt[1])
                ag.append(_load_vec(a_atom, 4, fx.Int32, x_d, idx_m * k_v4 + a_c4_idx + dv_a))
            else:
                if_al = scf.IfOp((row < fx.Int32(BM)).ir_value(), [zero_i4.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_al.then_block):
                    if const_expr(IDX_LDS is not None):
                        idx_m = (IDX_LDS.ptr + row).load(fx.Int32)
                    else:
                        idx_m = fx.min(t_cnt[0] + row, t_cnt[1])
                    scf.yield_([_load_vec(a_atom, 4, fx.Int32, x_d, idx_m * k_v4 + a_c4_idx + dv_a).ir_value()])
                with ir.InsertionPoint(if_al.else_block):
                    scf.yield_([zero_i4.ir_value()])
                ag.append(fx.Vector(if_al.results[0]))
        bg, wsg = [], []
        ws_half = _shrui_i32(b_c4_idx, 1)
        ws_word_j = kt if BK == 64 else (kt * fx.Int32(2) + ws_half)

        def _ld_scale_word(it, row):
            if const_expr(packed != 0):
                mc, mo, mb = ws_meta_list[it]
                return load_packed_scale_word_with_meta(
                    WS_SCALE, ws_data_w, mc, mo, mb, ws_word_j)
            return WS_SCALE[(ws_row_base + row) * k_ws + ws_word_j]

        for it in range_constexpr(B_LOADS):
            row = b_r0 + fx.Int32(it * B_ROWS_IT)
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                bg.append(_load_vec(w_atom, 4, fx.Int32, w_d, row * k_bv4 + b_c4_idx + dv_b))
                wsg.append(_ld_scale_word(it, row))
            else:
                if_bl = scf.IfOp((row < fx.Int32(BN)).ir_value(), [zero_i4.ir_value().type, z.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_bl.then_block):
                    bv = _load_vec(w_atom, 4, fx.Int32, w_d, row * k_bv4 + b_c4_idx + dv_b)
                    wv = _ld_scale_word(it, row)
                    scf.yield_([bv.ir_value(), wv.ir_value()])
                with ir.InsertionPoint(if_bl.else_block):
                    scf.yield_([zero_i4.ir_value(), z.ir_value()])
                bg.append(fx.Vector(if_bl.results[0]))
                wsg.append(fx.Int32(if_bl.results[1]))
        return ag, bg, wsg

    def _dec_store_lds_to(a_dst, b_dst, ag, bg, wsg):
        for it in range_constexpr(A_LOADS):
            row = a_r0 + fx.Int32(it * A_ROWS_IT)
            av = ag[it]
            def _sa(rw=row, a_v=av):
                cs = _swz_c(rw, a_c4) if swz else a_c4
                (a_dst.ptr + rw * fx.Int32(A_STRIDE) + cs).store(a_v.ir_value())
            if const_expr(A_LOADS * NTHR == A_TOTAL):
                _sa()
            else:
                _scf_if_do(row < fx.Int32(BM), _sa)
        for it in range_constexpr(B_LOADS):
            row = b_r0 + fx.Int32(it * B_ROWS_IT)
            bv, wword = bg[it], wsg[it]
            def _sb(rw=row, b_v=bv, ww=wword):
                bp_row = b_dst.ptr + rw * fx.Int32(B_STRIDE)
                hi_g = (b_c4_idx & fx.Int32(1)) != z
                sc_a = hi_g.select(_cvt_fp8_f32(ww, 2), _cvt_fp8_f32(ww, 0))
                sc_b = hi_g.select(_cvt_fp8_f32(ww, 3), _cvt_fp8_f32(ww, 1))
                for j in range_constexpr(4):
                    _dec_store_b_j(bp_row, b_c4, b_v, j, sc_a if j < 2 else sc_b, rw)
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                _sb()
            else:
                _scf_if_do(row < fx.Int32(BN), _sb)

    def _mma_stage_from(a_src, b_src, state):
        cur = list(state)
        for ki in range_constexpr(BK // 16):
            col = lg * fx.Int32(4) + fx.Int32(ki * 8)
            af = []
            for r in range_constexpr(REG_M):
                rw = wm_off + fx.Int32(r * 16) + lw
                cs = _swz_c(rw, col) if swz else col
                af.append((a_src.ptr + rw * fx.Int32(A_STRIDE) + cs).load(fx.Int32x4))
            bf = []
            for c in range_constexpr(REG_N):
                rw = wn_off + fx.Int32(c * 16) + lw
                cs = _swz_c(rw, col) if swz else col
                bf.append((b_src.ptr + rw * fx.Int32(B_STRIDE) + cs).load(fx.Int32x4))
            for r in range_constexpr(REG_M):
                for c in range_constexpr(REG_N):
                    cur[r * REG_N + c] = _wmma_bf16(af[r], bf[c], cur[r * REG_N + c])
            if const_expr(sched_ki and ki < (BK // 16 - 1)):
                _sched_barrier()
        return cur

    def _mma_or_skip(a_src, b_src, st):
        t_rows = t_cnt if const_expr(IDX_LDS is not None) else t_cnt[2]
        if const_expr(wm_skip):
            if_act = scf.IfOp((wm_off < t_rows).ir_value(), [v.ir_value().type for v in st], has_else=True)
            with ir.InsertionPoint(if_act.then_block):
                out_t = _mma_stage_from(a_src, b_src, st)
                scf.yield_([v.ir_value() for v in out_t])
            with ir.InsertionPoint(if_act.else_block):
                scf.yield_([v.ir_value() for v in st])
            return [fx.Vector(r) for r in if_act.results]
        return _mma_stage_from(a_src, b_src, st)

    init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]

    if const_expr(double_lds):
        a0, a1 = a_lds_bufs
        b0, b1 = b_lds_bufs
        ag0, bg0, wsg0 = _load_gmem(z)
        _dec_store_lds_to(a0, b0, ag0, bg0, wsg0)
        _wg_barrier()

        def _body_db(kt, st):
            k1 = kt + fx.Int32(1)
            k2 = kt + fx.Int32(2)
            has2 = k2 < k_bk
            ag1, bg1, wsg1 = _load_gmem(k1)
            st1 = _mma_or_skip(a0, b0, st)
            _dec_store_lds_to(a1, b1, ag1, bg1, wsg1)
            _wg_barrier()
            ag2, bg2, wsg2 = _load_gmem(has2.select(k2, k1))
            st2 = _mma_or_skip(a1, b1, st1)
            _scf_if_do(has2, lambda: _dec_store_lds_to(a0, b0, ag2, bg2, wsg2))
            _wg_barrier()
            return st2

        return _scf_for_vecs(z, k_bk, fx.Int32(2), init_v, _body_db)

    a0, b0 = a_lds_bufs[0], b_lds_bufs[0]
    # Software-pipeline kt+1 global loads in registers behind _mma_stage(kt).
    ag0, bg0, wsg0 = _load_gmem(z)
    _dec_store_lds_to(a0, b0, ag0, bg0, wsg0)
    _wg_barrier()

    def _body(kt, st):
        k_next = kt + fx.Int32(1)
        has_n = k_next < k_bk
        ag_n, bg_n, wsg_n = _load_gmem(has_n.select(k_next, kt))
        out = _mma_or_skip(a0, b0, st)
        _wg_barrier()
        _scf_if_do(has_n, lambda: _dec_store_lds_to(a0, b0, ag_n, bg_n, wsg_n))
        _wg_barrier()
        return out

    return _scf_for_vecs(z, k_bk, fx.Int32(1), init_v, _body)


def make_moe_build_tiles_launcher(dtype_str: str = "int32"):
    """Builds flat (expert, m_tile) work-list from CSR EXPERT_OFFSETS for load-balanced MoE WMMA."""
    assert dtype_str == "int32"

    @flyc.kernel(known_block_size=[32, 1, 1])
    def _build_tiles_kernel(
        EXPERT_OFFSETS: fx.Pointer,  # INT32 [E+1]
        TILE_E: fx.Pointer,          # INT32 [max_tiles]
        TILE_M: fx.Pointer,          # INT32 [max_tiles]
        TILE_CNT: fx.Pointer,        # INT32 [1]
        E: fx.Int32,
        BM: fx.Int32,
        max_tiles: fx.Int32,
    ):
        lane = fx.thread_idx.x
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        z = fx.Int32(0)
        one = fx.Int32(1)
        bm_m1 = BM - one
        e_m1 = E - one
        lp_eb = scf.ForOp(
            arith.index_cast(idx_ty, z.ir_value()),
            arith.index_cast(idx_ty, E.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(32).ir_value()),
            [z.ir_value()],
        )
        with ir.InsertionPoint(lp_eb.body):
            eb = fx.Int32(arith.index_cast(i32_ty, lp_eb.induction_variable))
            t_tot = fx.Int32(lp_eb.inner_iter_args[0])
            e = eb + lane
            has_e = e < E
            safe_e = fx.min(e, e_m1)
            pb = EXPERT_OFFSETS[safe_e]
            pe = EXPERT_OFFSETS[safe_e + one]
            cnt = has_e.select((pe - pb + bm_m1) // BM, z)
            s = cnt
            for off in (1, 2, 4, 8, 16):
                up = fx.shuffle_up(s, off, width=32)
                s = (lane >= fx.Int32(off)).select(s + up, s)
            base_t = t_tot + s - cnt
            lp_j = scf.ForOp(
                arith.index_cast(idx_ty, z.ir_value()),
                arith.index_cast(idx_ty, cnt.ir_value()),
                arith.index_cast(idx_ty, one.ir_value()),
                [],
            )
            with ir.InsertionPoint(lp_j.body):
                j = fx.Int32(arith.index_cast(i32_ty, lp_j.induction_variable))
                tt = base_t + j
                def _emit(t_i=tt, e_i=e, m_i=pb + j * BM):
                    TILE_E[t_i] = e_i
                    TILE_M[t_i] = m_i
                _scf_if_do(tt < max_tiles, _emit)
                scf.yield_([])
            blk_tot = fx.shuffle_idx(s, 31, width=32)
            scf.yield_([(t_tot + blk_tot).ir_value()])
        t_final = fx.Int32(lp_eb.results[0])
        _scf_if_do(lane == z, lambda: TILE_CNT.__setitem__(z, fx.min(t_final, max_tiles)))

    @flyc.jit
    def launch(
        EXPERT_OFFSETS: fx.Pointer,
        TILE_E: fx.Pointer,
        TILE_M: fx.Pointer,
        TILE_CNT: fx.Pointer,
        E: fx.Int32,
        BM: fx.Int32,
        max_tiles: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _build_tiles_kernel(EXPERT_OFFSETS, TILE_E, TILE_M, TILE_CNT, E, BM, max_tiles).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
        )

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pi, pi, pi, pi, fx.Int32(128), fx.Int32(96), fx.Int32(256), fx.Stream(None))

    return launch, sample_args


def make_nvfp4_moe_w13_silu_bf16_wmma_launcher(
    dtype_str: str = "bf16",
    bm: int = 96,
    bn: int = 128,
    bk: int = 64,
    reg_m: int = 2,
    reg_n: int = 2,
    waves_m: int = 3,
    waves_n: int = 4,
    sched_ki: int = 1,
    wm_skip: int = 1,
    pad: int = 4,
    swz: int = 0,
    double_lds: int = 0,
    packed: int = 0,
):
    assert dtype_str == "bf16"
    assert bn % 2 == 0
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    BK_W2 = BK // 2
    use_swz = bool(swz)
    use_db = bool(double_lds)
    A_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))
    B_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))

    if use_db:
        @fx.struct
        class W13Shared:
            a_lds0: fx.Array[fx.Int32, BM * A_STRIDE, 16]
            b_lds0: fx.Array[fx.Int32, BN * B_STRIDE, 16]
            a_lds1: fx.Array[fx.Int32, BM * A_STRIDE, 16]
            b_lds1: fx.Array[fx.Int32, BN * B_STRIDE, 16]
            tok_lds: fx.Array[fx.Int32, BM, 16]
    else:
        @fx.struct
        class W13Shared:
            a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
            b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
            tok_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w13_kernel(
        X_BF: fx.Pointer,          # BF16 [M, K] viewed as Int32 [M, K/2]
        SORTED_SLOT: fx.Pointer,   # INT32 [M*TK]
        EXPERT_OFFSETS: fx.Pointer,# INT32 [E+1]
        TILE_E: fx.Pointer,        # INT32 [max_tiles]
        TILE_M: fx.Pointer,        # INT32 [max_tiles]
        TILE_CNT: fx.Pointer,      # INT32 [1]
        W13: fx.Pointer,           # NVFP4 [E, 2*I, K/2] viewed as Int32 [E, 2*I, K/8]
        WS13: fx.Pointer,          # FP8 E4M3FN [E, 2*I, K/16] viewed as Int32 [E, 2*I, K/64]
        OUTER: fx.Pointer,         # FP32 [E] (pre-folded 0.5 * amax / denom)
        MID_BF: fx.Pointer,        # BF16 [M*TK, I]
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32,
    ):
        t_idx = fx.block_idx.y
        def _run_tile():
            tid = fx.thread_idx.x
            wave = _shrui_i32(tid, 5)
            lane = tid & fx.Int32(31)
            wave_m = wave // fx.Int32(WAVES_N)
            wave_n = wave % fx.Int32(WAVES_N)
            lg = _shrui_i32(lane, 4)
            lw = lane & fx.Int32(15)
            blk_n = fx.block_idx.x
            e_idx = TILE_E[t_idx]
            base = TILE_M[t_idx]
            smem = fx.SharedAllocator().allocate(W13Shared).peek()
            tok_lds = smem.tok_lds

            N = I_DIM + I_DIM
            col_base = blk_n * fx.Int32(BN)
            p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
            outer_e = OUTER[e_idx]
            k_bw4 = _shrui_i32(K, 3)
            W_e = W13 + (e_idx * N + col_base) * k_bw4
            ws_row0 = e_idx * N + col_base
            if const_expr(packed != 0):
                ws_base_w, ws_offs_w, ws_data_w = packed_scale_offsets(WS13)
            else:
                ws_base_w = fx.Int32(0)
                ws_offs_w = fx.Int32(0)
                ws_data_w = fx.Int32(0)
            wm_off = wave_m * fx.Int32(REG_M * 16)
            wn_off = wave_n * fx.Int32(REG_N * 16)
            t_cnt = fx.min(p_end - base, fx.Int32(BM))

            def _init_ids():
                pos = base + tid
                safe = (pos < p_end).select(pos, p_end - fx.Int32(1))
                sl = SORTED_SLOT[safe]
                (tok_lds.ptr + tid).store((sl // top_k).ir_value())
            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            acc = _bf16_nvfp4_tile_pass(
                X_BF, W_e, WS13, ws_row0, ws_base_w, ws_offs_w, ws_data_w, packed,
                tok_lds, smem,
                M, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), use_swz, t_cnt, use_db,
            )

            is_even = (lw & fx.Int32(1)) == fx.Int32(0)
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    av = acc[rm * REG_N + rn]
                    mr_base = wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    col_even = col_base + wn_off + fx.Int32(rn * 16) + lw
                    pair_col = _shrui_i32(col_even, 1)
                    in_n = pair_col < I_DIM
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        v_self = av[ev] * outer_e
                        v_peer = fx.shuffle_xor(v_self, 1, width=32)
                        def _wr(m_i=mr, vs=v_self, vp=v_peer):
                            mv = _softcap_swiglu(vs, vp, gate_cap, up_cap)
                            MID_BF[(base + m_i) * I_DIM + pair_col] = mv.to(fx.BFloat16)
                        _scf_if_do((mr < t_cnt) & is_even & in_n, _wr)
        _scf_if_do(t_idx < TILE_CNT[fx.Int32(0)], _run_tile)

    @flyc.jit
    def launch(
        X_BF: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        TILE_E: fx.Pointer, TILE_M: fx.Pointer, TILE_CNT: fx.Pointer,
        W13: fx.Pointer, WS13: fx.Pointer, OUTER: fx.Pointer, MID_BF: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        N = I_DIM + I_DIM
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M * top_k + fx.Int32(BM - 1)) // fx.Int32(BM) + E
        _w13_kernel(
            X_BF, SORTED_SLOT, EXPERT_OFFSETS, TILE_E, TILE_M, TILE_CNT,
            W13, WS13, OUTER, MID_BF,
            M, top_k, E, I_DIM, K, gate_cap, up_cap,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pi, pi, pi, pi, pi, pi, pi, pf, pb,
            fx.Int32(1024), fx.Int32(8), fx.Int32(128), fx.Int32(1152), fx.Int32(2304),
            fx.Float32(4.0), fx.Float32(25.0), fx.Stream(None),
        )

    return launch, sample_args


def make_nvfp4_moe_w2_bf16_wmma_launcher(
    dtype_str: str = "bf16",
    bm: int = 96,
    bn: int = 128,
    bk: int = 64,
    reg_m: int = 2,
    reg_n: int = 2,
    waves_m: int = 3,
    waves_n: int = 4,
    sched_ki: int = 1,
    wm_skip: int = 1,
    pad: int = 0,
    swz: int = 1,
    double_lds: int = 0,
    packed: int = 0,
):
    assert dtype_str == "bf16"
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    BK_W2 = BK // 2
    use_swz = bool(swz)
    use_db = bool(double_lds)
    A_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))
    B_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))

    if use_db:
        @fx.struct
        class W2Shared:
            a_lds0: fx.Array[fx.Int32, BM * A_STRIDE, 16]
            b_lds0: fx.Array[fx.Int32, BN * B_STRIDE, 16]
            a_lds1: fx.Array[fx.Int32, BM * A_STRIDE, 16]
            b_lds1: fx.Array[fx.Int32, BN * B_STRIDE, 16]
            slot_lds: fx.Array[fx.Int32, BM, 16]
    else:
        @fx.struct
        class W2Shared:
            a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
            b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
            slot_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w2_kernel(
        MID_BF: fx.Pointer,        # BF16 [M*TK, K] viewed as Int32 [M*TK, K/2]
        SORTED_SLOT: fx.Pointer,   # INT32 [M*TK]
        EXPERT_OFFSETS: fx.Pointer,# INT32 [E+1]
        TILE_E: fx.Pointer,        # INT32 [max_tiles]
        TILE_M: fx.Pointer,        # INT32 [max_tiles]
        TILE_CNT: fx.Pointer,      # INT32 [1]
        W2: fx.Pointer,            # NVFP4 [E, H, K/2] viewed as Int32 [E, H, K/8]
        WS2: fx.Pointer,           # FP8 E4M3FN [E, H, K/16] viewed as Int32 [E, H, K/64]
        OUTER: fx.Pointer,         # FP32 [E] (pre-folded 0.5 * amax / denom)
        PART: fx.Pointer,          # BF16 [M*TK, H]
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
    ):
        t_idx = fx.block_idx.y
        def _run_tile():
            tid = fx.thread_idx.x
            wave = _shrui_i32(tid, 5)
            lane = tid & fx.Int32(31)
            wave_m = wave // fx.Int32(WAVES_N)
            wave_n = wave % fx.Int32(WAVES_N)
            lg = _shrui_i32(lane, 4)
            lw = lane & fx.Int32(15)
            blk_n = fx.block_idx.x
            e_idx = TILE_E[t_idx]
            base = TILE_M[t_idx]
            smem = fx.SharedAllocator().allocate(W2Shared).peek()
            slot_lds = smem.slot_lds

            col_base = blk_n * fx.Int32(BN)
            p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
            outer_e = OUTER[e_idx]
            k_bw4 = _shrui_i32(K, 3)
            W_e = W2 + (e_idx * H_DIM + col_base) * k_bw4
            ws_row0 = e_idx * H_DIM + col_base
            if const_expr(packed != 0):
                ws_base_w, ws_offs_w, ws_data_w = packed_scale_offsets(WS2)
            else:
                ws_base_w = fx.Int32(0)
                ws_offs_w = fx.Int32(0)
                ws_data_w = fx.Int32(0)
            M_pairs = M * top_k
            wm_off = wave_m * fx.Int32(REG_M * 16)
            wn_off = wave_n * fx.Int32(REG_N * 16)
            t_cnt = fx.min(p_end - base, fx.Int32(BM))
            _scf_if_do(tid < fx.Int32(BM), lambda: (slot_lds.ptr + tid).store(
                SORTED_SLOT[fx.min(base + tid, p_end - fx.Int32(1))].ir_value()))
            _wg_barrier()

            # MID_BF is stored in contiguous sorted-position order by w13 (no indirect gather in K-loop).
            acc = _bf16_nvfp4_tile_pass(
                MID_BF, W_e, WS2, ws_row0, ws_base_w, ws_offs_w, ws_data_w, packed,
                None, smem,
                M_pairs, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), use_swz, (base, p_end - fx.Int32(1), t_cnt), use_db,
            )

            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    av = acc[rm * REG_N + rn]
                    mr_base = wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr = col_base + wn_off + fx.Int32(rn * 16) + lw
                    in_n = nr < H_DIM
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        def _wr(m_i=mr, v=av[ev] * outer_e):
                            PART[(slot_lds.ptr + m_i).load(fx.Int32) * H_DIM + nr] = v.to(fx.BFloat16)
                        _scf_if_do((mr < t_cnt) & in_n, _wr)
        _scf_if_do(t_idx < TILE_CNT[fx.Int32(0)], _run_tile)

    @flyc.jit
    def launch(
        MID_BF: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        TILE_E: fx.Pointer, TILE_M: fx.Pointer, TILE_CNT: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, OUTER: fx.Pointer, PART: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M * top_k + fx.Int32(BM - 1)) // fx.Int32(BM) + E
        _w2_kernel(
            MID_BF, SORTED_SLOT, EXPERT_OFFSETS, TILE_E, TILE_M, TILE_CNT,
            W2, WS2, OUTER, PART,
            M, top_k, E, H_DIM, K,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pi, pi, pi, pi, pi, pi, pi, pf, pb,
            fx.Int32(1024), fx.Int32(8), fx.Int32(128), fx.Int32(2304), fx.Int32(1152),
            fx.Stream(None),
        )

    return launch, sample_args
