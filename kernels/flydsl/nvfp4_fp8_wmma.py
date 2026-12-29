"""Grouped NVFP4 (exact 2*E2M1 -> FP8 E4M3FN) FP8 WMMA MoE prefill kernels for gfx1201.

Uses native RDNA4 `wmma_f32_16x16x16_fp8_fp8` (2x BF16 WMMA FLOP rate):
  - NVFP4 group size g16 matches WMMA K=16 EXACTLY.
  - Weights decode 100% losslessly from 2*E2M1 -> FP8 E4M3FN via `v_perm_b32`,
    with zero per-element weight scale multiply in the inner K-loop.
  - Activations BF16 -> FP8 E4M3FN are quantized dynamically per g16 group via
    native `rocdl.cvt_pk_fp8_f32` (1 thread per (row, g16) group for BM=96, BK=64).
  - Accumulator multiplies the 16x16x16 tile result by `sx[row] * sw[col]`.

Shares the exact same signature/ABI as `nvfp4_wmma.py` so the runtime can toggle
via `LOOM_NVFP4_FP8_WMMA=1` without changing graphs or workspaces.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math, rocdl, scf

from linear_i4_w4a8 import _load_vec, _shrui_i32
from nvfp4 import _cvt_fp8_f32, _perm_b32, _softcap_swiglu
from nvfp4_scale import (
    load_packed_scale_meta,
    load_packed_scale_word_with_meta,
    packed_scale_offsets,
)
from nvfp4_wmma import (
    _E2M1_X2_FP8_HI,
    _E2M1_X2_FP8_LO,
    _check_cfg,
    _decode_e2m1_x2_to_fp8_4,
    _scf_for_vecs,
    _scf_if_do,
    _wg_barrier,
)


def _cvt_pk_fp8(a: fx.Float32, b: fx.Float32, old: fx.Int32, word_sel: bool) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    return fx.Int32(rocdl.cvt_pk_fp8_f32(i32_ty, a.ir_value(), b.ir_value(), old.ir_value(), word_sel))


def _pack4_f32_to_fp8(f0: fx.Float32, f1: fx.Float32, f2: fx.Float32, f3: fx.Float32) -> fx.Int32:
    w = _cvt_pk_fp8(f0, f1, fx.Int32(0), False)
    return _cvt_pk_fp8(f2, f3, w, True)


def _wmma_fp8(a_i32x2, b_i32x2, acc_f8):
    c = acc_f8.ir_value()
    return fx.Vector(rocdl.wmma_f32_16x16x16_fp8_fp8_(c.type, a_i32x2.ir_value(), b_i32x2.ir_value(), c))


def _interleave_fp8_8(fe: fx.Int32, fo: fx.Int32):
    """Interleaves 4 even + 4 odd FP8 bytes -> (lo4, hi4) in K order."""
    lo4 = _perm_b32(fo, fe, fx.Int32(0x05010400))
    hi4 = _perm_b32(fo, fe, fx.Int32(0x07030602))
    return lo4, hi4


def _abs_f32(x: fx.Float32) -> fx.Float32:
    return fx.max(x, fx.Float32(0.0) - x)


def _fp8_nvfp4_tile_pass(
    X_BF, W_e, WS_SCALE, ws_row_base, ws_base_w, ws_offs_w, ws_data_w, packed,
    IDX_LDS, smem,
    M_x, K,
    BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
    sched_ki: bool, wm_skip: bool, t_cnt,
):
    """Single-stage FP8 WMMA tile pass (BK=64, 4 g16 groups per tile)."""
    assert BK == 64, "FP8 WMMA prototype expects BK=64"
    tid = fx.thread_idx.x
    wave = _shrui_i32(tid, 5)
    lane = tid & fx.Int32(31)
    wave_m = wave // fx.Int32(WAVES_N)
    wave_n = wave % fx.Int32(WAVES_N)
    lg = _shrui_i32(lane, 4)    # 0 -> k=0..7, 1 -> k=8..15
    lw = lane & fx.Int32(15)    # 0..15 row/col inside 16x16

    G_PER_TILE = BK // 16       # 4
    A_STRIDE_I32 = (BK // 4) + 4  # 20 int32s (80 bytes, 16B aligned; kills 8-way LDS bank conflict)
    B_STRIDE_I32 = (BK // 4) + 4  # 20 int32s (80 bytes, 16B aligned; kills 8-way LDS bank conflict)
    A_GROUPS = BM * G_PER_TILE  # 96 * 4 = 384
    B_GROUPS = BN * G_PER_TILE  # 128 * 4 = 512
    A_LOADS = (A_GROUPS + NTHR - 1) // NTHR
    B_LOADS = (B_GROUPS + NTHR - 1) // NTHR

    k_w2 = _shrui_i32(K, 1)     # BF16 int32 words per row
    k_v4 = _shrui_i32(K, 3)     # BF16 uint4 (8 elems) per row
    k_bw4 = _shrui_i32(K, 3)    # NVFP4 int32 words per row
    k_ws = _shrui_i32(K, 6)     # FP8 scale int32 words (4 scales/word) per row
    k_bk = _shrui_i32(K, 6)     # BK=64 tiles per row

    x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X_BF, fx.make_layout(M_x * k_w2, 1)))
    w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W_e, fx.make_layout(k_bw4 * fx.Int32(BN), 1)))
    x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
    w_d = fx.logical_divide(w_t, fx.make_layout(2, 1))
    a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)

    lo_tbl = fx.Int32(_E2M1_X2_FP8_LO)
    hi_tbl = fx.Int32(_E2M1_X2_FP8_HI)
    nib_m = fx.Int32(0x0F0F0F0F)
    z = fx.Int32(0)
    zf = fx.Float32(0.0)
    zero_f8 = fx.Vector.from_elements([zf] * 8, fx.Float32)
    zero_i2 = fx.Vector.from_elements([z, z], fx.Int32)
    zero_i4 = fx.Vector.from_elements([z, z, z, z], fx.Int32)
    wm_off = wave_m * fx.Int32(REG_M * 16)
    wn_off = wave_n * fx.Int32(REG_N * 16)
    inv_448 = fx.Float32(1.0 / 448.0)
    f32_ty = ir.F32Type.get()

    # Hoist row-invariant packed-scale metadata (each thread maps to fixed rows across kt).
    ws_meta_list = []
    if const_expr(packed != 0):
        for it in range_constexpr(B_LOADS):
            gid = fx.Int32(it * NTHR) + tid
            row = _shrui_i32(gid, 2)
            if_m = scf.IfOp((gid < fx.Int32(B_GROUPS)).ir_value(), [z.ir_value().type] * 3, has_else=True)
            with ir.InsertionPoint(if_m.then_block):
                mc, mo, mb = load_packed_scale_meta(WS_SCALE, ws_base_w, ws_offs_w, ws_row_base + row)
                scf.yield_([mc.ir_value(), mo.ir_value(), mb.ir_value()])
            with ir.InsertionPoint(if_m.else_block):
                scf.yield_([z.ir_value(), z.ir_value(), z.ir_value()])
            ws_meta_list.append((fx.Int32(if_m.results[0]), fx.Int32(if_m.results[1]), fx.Int32(if_m.results[2])))

    def _load_gmem(kt):
        k_v4_base = kt * fx.Int32(8)  # 64 bf16 = 8 x uint4
        k_w2_base = kt * fx.Int32(4)  # 64 nvfp4 = 4 x uint2
        a0g, a1g = [], []
        for it in range_constexpr(A_LOADS):
            gid = fx.Int32(it * NTHR) + tid
            if const_expr(A_LOADS * NTHR == A_GROUPS):
                row = _shrui_i32(gid, 2)
                g = gid & fx.Int32(3)
                idx_m = (IDX_LDS.ptr + row).load(fx.Int32) if const_expr(IDX_LDS is not None) else fx.min(t_cnt[0] + row, t_cnt[1])
                v_base = idx_m * k_v4 + k_v4_base + g * fx.Int32(2)
                a0g.append(_load_vec(a_atom, 4, fx.Int32, x_d, v_base))
                a1g.append(_load_vec(a_atom, 4, fx.Int32, x_d, v_base + fx.Int32(1)))
            else:
                if_al = scf.IfOp((gid < fx.Int32(A_GROUPS)).ir_value(), [zero_i4.ir_value().type] * 2, has_else=True)
                with ir.InsertionPoint(if_al.then_block):
                    row = _shrui_i32(gid, 2)
                    g = gid & fx.Int32(3)
                    idx_m = (IDX_LDS.ptr + row).load(fx.Int32) if const_expr(IDX_LDS is not None) else fx.min(t_cnt[0] + row, t_cnt[1])
                    v_base = idx_m * k_v4 + k_v4_base + g * fx.Int32(2)
                    x0 = _load_vec(a_atom, 4, fx.Int32, x_d, v_base)
                    x1 = _load_vec(a_atom, 4, fx.Int32, x_d, v_base + fx.Int32(1))
                    scf.yield_([x0.ir_value(), x1.ir_value()])
                with ir.InsertionPoint(if_al.else_block):
                    scf.yield_([zero_i4.ir_value(), zero_i4.ir_value()])
                a0g.append(fx.Vector(if_al.results[0]))
                a1g.append(fx.Vector(if_al.results[1]))
        bg, wsg = [], []
        for it in range_constexpr(B_LOADS):
            gid = fx.Int32(it * NTHR) + tid
            if const_expr(B_LOADS * NTHR == B_GROUPS):
                row = _shrui_i32(gid, 2)
                g = gid & fx.Int32(3)
                bg.append(_load_vec(w_atom, 2, fx.Int32, w_d, row * (k_bw4 >> fx.Int32(1)) + k_w2_base + g))
                if const_expr(packed != 0):
                    mc, mo, mb = ws_meta_list[it]
                    wsg.append(load_packed_scale_word_with_meta(WS_SCALE, ws_data_w, mc, mo, mb, kt))
                else:
                    wsg.append(WS_SCALE[(ws_row_base + row) * k_ws + kt])
            else:
                if_bl = scf.IfOp((gid < fx.Int32(B_GROUPS)).ir_value(), [zero_i2.ir_value().type, z.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_bl.then_block):
                    row = _shrui_i32(gid, 2)
                    g = gid & fx.Int32(3)
                    bv = _load_vec(w_atom, 2, fx.Int32, w_d, row * (k_bw4 >> fx.Int32(1)) + k_w2_base + g)
                    if const_expr(packed != 0):
                        mc, mo, mb = ws_meta_list[it]
                        wv = load_packed_scale_word_with_meta(WS_SCALE, ws_data_w, mc, mo, mb, kt)
                    else:
                        wv = WS_SCALE[(ws_row_base + row) * k_ws + kt]
                    scf.yield_([bv.ir_value(), wv.ir_value()])
                with ir.InsertionPoint(if_bl.else_block):
                    scf.yield_([zero_i2.ir_value(), z.ir_value()])
                bg.append(fx.Vector(if_bl.results[0]))
                wsg.append(fx.Int32(if_bl.results[1]))
        return a0g, a1g, bg, wsg

    def _quant_dec_store_lds(a0g, a1g, bg, wsg):
        for it in range_constexpr(A_LOADS):
            gid = fx.Int32(it * NTHR) + tid
            x0, x1 = a0g[it], a1g[it]
            def _do_a(g_idx=gid, xv0=x0, xv1=x1):
                row = _shrui_i32(g_idx, 2)
                g = g_idx & fx.Int32(3)
                fs = []
                for xv in (xv0, xv1):
                    for wi in range_constexpr(4):
                        w = xv[wi]
                        fs.append(fx.Float32(arith.bitcast(f32_ty, (w << fx.Int32(16)).ir_value())))
                        fs.append(fx.Float32(arith.bitcast(f32_ty, (w & fx.Int32(0xFFFF0000)).ir_value())))
                amax = _abs_f32(fs[0])
                for i in range_constexpr(1, 16):
                    amax = fx.max(amax, _abs_f32(fs[i]))
                sx = (amax > zf).select(amax * inv_448, fx.Float32(1.0))
                inv_sx = (amax > zf).select(fx.Float32(rocdl.rcp(f32_ty, sx.ir_value())), zf)
                q0 = _pack4_f32_to_fp8(fs[0] * inv_sx, fs[1] * inv_sx, fs[2] * inv_sx, fs[3] * inv_sx)
                q1 = _pack4_f32_to_fp8(fs[4] * inv_sx, fs[5] * inv_sx, fs[6] * inv_sx, fs[7] * inv_sx)
                q2 = _pack4_f32_to_fp8(fs[8] * inv_sx, fs[9] * inv_sx, fs[10] * inv_sx, fs[11] * inv_sx)
                q3 = _pack4_f32_to_fp8(fs[12] * inv_sx, fs[13] * inv_sx, fs[14] * inv_sx, fs[15] * inv_sx)
                dst_a = smem.a_lds.ptr + row * fx.Int32(A_STRIDE_I32) + g * fx.Int32(4)
                dst_a.store(fx.Vector.from_elements([q0, q1, q2, q3], fx.Int32).ir_value())
                # Transposed [G_PER_TILE, BM] layout so MMA reads 8 consecutive sx via 2x ds_load_b128.
                (smem.as_lds.ptr + g * fx.Int32(BM) + row).store(sx.ir_value())
            if const_expr(A_LOADS * NTHR == A_GROUPS):
                _do_a()
            else:
                _scf_if_do(gid < fx.Int32(A_GROUPS), _do_a)
        for it in range_constexpr(B_LOADS):
            gid = fx.Int32(it * NTHR) + tid
            wv, ws_word = bg[it], wsg[it]
            def _do_b(g_idx=gid, b_v=wv, ww=ws_word):
                row = _shrui_i32(g_idx, 2)
                g = g_idx & fx.Int32(3)
                w0, w1 = b_v[0], b_v[1]
                fe0 = _decode_e2m1_x2_to_fp8_4(w0 & nib_m, hi_tbl, lo_tbl)
                fo0 = _decode_e2m1_x2_to_fp8_4(_shrui_i32(w0, 4) & nib_m, hi_tbl, lo_tbl)
                fe1 = _decode_e2m1_x2_to_fp8_4(w1 & nib_m, hi_tbl, lo_tbl)
                fo1 = _decode_e2m1_x2_to_fp8_4(_shrui_i32(w1, 4) & nib_m, hi_tbl, lo_tbl)
                q0, q1 = _interleave_fp8_8(fe0, fo0)
                q2, q3 = _interleave_fp8_8(fe1, fo1)
                dst_b = smem.b_lds.ptr + row * fx.Int32(B_STRIDE_I32) + g * fx.Int32(4)
                dst_b.store(fx.Vector.from_elements([q0, q1, q2, q3], fx.Int32).ir_value())
                sc_b = fx.Float32(rocdl.cvt_f32_fp8(f32_ty, (_shrui_i32(ww, g * fx.Int32(8))).ir_value(), 0))
                (smem.ws_lds.ptr + g * fx.Int32(BN) + row).store(sc_b.ir_value())
            if const_expr(B_LOADS * NTHR == B_GROUPS):
                _do_b()
            else:
                _scf_if_do(gid < fx.Int32(B_GROUPS), _do_b)

    def _mma_stage(state):
        cur = list(state)
        for ki in range_constexpr(G_PER_TILE):
            col_i32 = fx.Int32(ki * 4) + lg * fx.Int32(2)
            af = []
            asx = []
            as_base = smem.as_lds.ptr + fx.Int32(ki * BM)
            for r in range_constexpr(REG_M):
                rw = wm_off + fx.Int32(r * 16) + lw
                af.append((smem.a_lds.ptr + rw * fx.Int32(A_STRIDE_I32) + col_i32).load(fx.Int32x2))
                row_e0 = wm_off + fx.Int32(r * 16) + lg * fx.Int32(8)
                v0 = (as_base + row_e0).load(fx.Int32x4)
                v1 = (as_base + row_e0 + fx.Int32(4)).load(fx.Int32x4)
                s_ev = [fx.Float32(arith.bitcast(f32_ty, v0[i].ir_value())) for i in range_constexpr(4)]
                s_ev += [fx.Float32(arith.bitcast(f32_ty, v1[i].ir_value())) for i in range_constexpr(4)]
                asx.append(s_ev)
            bf = []
            bsw = []
            ws_base = smem.ws_lds.ptr + fx.Int32(ki * BN)
            for c in range_constexpr(REG_N):
                rw = wn_off + fx.Int32(c * 16) + lw
                bf.append((smem.b_lds.ptr + rw * fx.Int32(B_STRIDE_I32) + col_i32).load(fx.Int32x2))
                bsw.append((ws_base + rw).load(fx.Float32))
            for r in range_constexpr(REG_M):
                s_ev = asx[r]
                for c in range_constexpr(REG_N):
                    tmp = _wmma_fp8(af[r], bf[c], zero_f8)
                    sw = bsw[c]
                    acc_rc = cur[r * REG_N + c]
                    cur[r * REG_N + c] = fx.Vector.from_elements(
                        [fx.Float32(math.fma(tmp[ev].ir_value(), (s_ev[ev] * sw).ir_value(), acc_rc[ev].ir_value()))
                         for ev in range_constexpr(8)],
                        fx.Float32,
                    )
            if const_expr(sched_ki and ki < (G_PER_TILE - 1)):
                fx.rocdl.sched_barrier(0)
        return cur

    def _mma_or_skip(st):
        t_rows = t_cnt if const_expr(IDX_LDS is not None) else t_cnt[2]
        if const_expr(wm_skip):
            if_act = scf.IfOp((wm_off < t_rows).ir_value(), [v.ir_value().type for v in st], has_else=True)
            with ir.InsertionPoint(if_act.then_block):
                out_t = _mma_stage(st)
                scf.yield_([v.ir_value() for v in out_t])
            with ir.InsertionPoint(if_act.else_block):
                scf.yield_([v.ir_value() for v in st])
            return [fx.Vector(r) for r in if_act.results]
        return _mma_stage(st)

    init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]

    def _body(kt, st):
        a0g, a1g, bg, wsg = _load_gmem(kt)
        _quant_dec_store_lds(a0g, a1g, bg, wsg)
        _wg_barrier()
        out = _mma_or_skip(st)
        _wg_barrier()
        return out

    return _scf_for_vecs(z, k_bk, fx.Int32(1), init_v, _body)


def make_nvfp4_moe_w13_silu_fp8_wmma_launcher(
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
    packed: int = 0,
):
    assert dtype_str == "bf16"
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    G_PER_TILE = BK // 16
    A_STRIDE_I32 = (BK // 4) + 4
    B_STRIDE_I32 = (BK // 4) + 4

    @fx.struct
    class W13Fp8Shared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE_I32, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE_I32, 16]
        as_lds: fx.Array[fx.Float32, BM * G_PER_TILE, 16]
        ws_lds: fx.Array[fx.Float32, BN * G_PER_TILE, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w13_fp8_kernel(
        X_BF: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        TILE_E: fx.Pointer, TILE_M: fx.Pointer, TILE_CNT: fx.Pointer,
        W13: fx.Pointer, WS13: fx.Pointer, OUTER: fx.Pointer, MID_BF: fx.Pointer,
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
            smem = fx.SharedAllocator().allocate(W13Fp8Shared).peek()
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

            acc = _fp8_nvfp4_tile_pass(
                X_BF, W_e, WS13, ws_row0, ws_base_w, ws_offs_w, ws_data_w, packed,
                tok_lds, smem,
                M, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), t_cnt,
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
        _w13_fp8_kernel(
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


def make_nvfp4_moe_w2_fp8_wmma_launcher(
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
    packed: int = 0,
):
    assert dtype_str == "bf16"
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    G_PER_TILE = BK // 16
    A_STRIDE_I32 = (BK // 4) + 4
    B_STRIDE_I32 = (BK // 4) + 4

    @fx.struct
    class W2Fp8Shared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE_I32, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE_I32, 16]
        as_lds: fx.Array[fx.Float32, BM * G_PER_TILE, 16]
        ws_lds: fx.Array[fx.Float32, BN * G_PER_TILE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w2_fp8_kernel(
        MID_BF: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        TILE_E: fx.Pointer, TILE_M: fx.Pointer, TILE_CNT: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, OUTER: fx.Pointer, PART: fx.Pointer,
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
            smem = fx.SharedAllocator().allocate(W2Fp8Shared).peek()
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

            acc = _fp8_nvfp4_tile_pass(
                MID_BF, W_e, WS2, ws_row0, ws_base_w, ws_offs_w, ws_data_w, packed,
                None, smem,
                M_pairs, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), (base, p_end - fx.Int32(1), t_cnt),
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
        _w2_fp8_kernel(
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
