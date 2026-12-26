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
    X_BF, W_e, WS_e, IDX_LDS, smem,
    M_x, K,
    BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
    sched_ki: bool, wm_skip: bool, pad: int, swz: bool, t_cnt,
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

    a_lds = smem.a_lds
    b_lds = smem.b_lds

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

    def _load_and_store(kt):
        dv_a = kt * fx.Int32(A_V4)
        dv_b = kt * fx.Int32(B_V4)
        ag = []
        for it in range_constexpr(A_LOADS):
            row = a_r0 + fx.Int32(it * A_ROWS_IT)
            if const_expr(A_LOADS * NTHR == A_TOTAL):
                idx_m = (IDX_LDS.ptr + row).load(fx.Int32)
                ag.append(_load_vec(a_atom, 4, fx.Int32, x_d, idx_m * k_v4 + a_c4_idx + dv_a))
            else:
                if_al = scf.IfOp((row < fx.Int32(BM)).ir_value(), [zero_i4.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_al.then_block):
                    idx_m = (IDX_LDS.ptr + row).load(fx.Int32)
                    scf.yield_([_load_vec(a_atom, 4, fx.Int32, x_d, idx_m * k_v4 + a_c4_idx + dv_a).ir_value()])
                with ir.InsertionPoint(if_al.else_block):
                    scf.yield_([zero_i4.ir_value()])
                ag.append(fx.Vector(if_al.results[0]))
        bg, wsg = [], []
        ws_half = _shrui_i32(b_c4_idx, 1)
        for it in range_constexpr(B_LOADS):
            row = b_r0 + fx.Int32(it * B_ROWS_IT)
            ws_idx = row * k_ws + (kt if BK == 64 else (kt * fx.Int32(2) + ws_half))
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                bg.append(_load_vec(w_atom, 4, fx.Int32, w_d, row * k_bv4 + b_c4_idx + dv_b))
                wsg.append(WS_e[ws_idx])
            else:
                if_bl = scf.IfOp((row < fx.Int32(BN)).ir_value(), [zero_i4.ir_value().type, z.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_bl.then_block):
                    bv = _load_vec(w_atom, 4, fx.Int32, w_d, row * k_bv4 + b_c4_idx + dv_b)
                    wv = WS_e[ws_idx]
                    scf.yield_([bv.ir_value(), wv.ir_value()])
                with ir.InsertionPoint(if_bl.else_block):
                    scf.yield_([zero_i4.ir_value(), z.ir_value()])
                bg.append(fx.Vector(if_bl.results[0]))
                wsg.append(fx.Int32(if_bl.results[1]))
        for it in range_constexpr(A_LOADS):
            row = a_r0 + fx.Int32(it * A_ROWS_IT)
            av = ag[it]
            def _sa(rw=row, a_v=av):
                cs = _swz_c(rw, a_c4) if swz else a_c4
                (a_lds.ptr + rw * fx.Int32(A_STRIDE) + cs).store(a_v.ir_value())
            if const_expr(A_LOADS * NTHR == A_TOTAL):
                _sa()
            else:
                _scf_if_do(row < fx.Int32(BM), _sa)
        for it in range_constexpr(B_LOADS):
            row = b_r0 + fx.Int32(it * B_ROWS_IT)
            bv, wword = bg[it], wsg[it]
            def _sb(rw=row, b_v=bv, ww=wword):
                bp_row = b_lds.ptr + rw * fx.Int32(B_STRIDE)
                hi_g = (b_c4_idx & fx.Int32(1)) != z
                sc_a = hi_g.select(_cvt_fp8_f32(ww, 2), _cvt_fp8_f32(ww, 0))
                sc_b = hi_g.select(_cvt_fp8_f32(ww, 3), _cvt_fp8_f32(ww, 1))
                for j in range_constexpr(4):
                    _dec_store_b_j(bp_row, b_c4, b_v, j, sc_a if j < 2 else sc_b, rw)
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                _sb()
            else:
                _scf_if_do(row < fx.Int32(BN), _sb)

    def _mma_stage(state):
        cur = list(state)
        for ki in range_constexpr(BK // 16):
            col = lg * fx.Int32(4) + fx.Int32(ki * 8)
            af = []
            for r in range_constexpr(REG_M):
                rw = wm_off + fx.Int32(r * 16) + lw
                cs = _swz_c(rw, col) if swz else col
                af.append((a_lds.ptr + rw * fx.Int32(A_STRIDE) + cs).load(fx.Int32x4))
            bf = []
            for c in range_constexpr(REG_N):
                rw = wn_off + fx.Int32(c * 16) + lw
                cs = _swz_c(rw, col) if swz else col
                bf.append((b_lds.ptr + rw * fx.Int32(B_STRIDE) + cs).load(fx.Int32x4))
            for r in range_constexpr(REG_M):
                for c in range_constexpr(REG_N):
                    cur[r * REG_N + c] = _wmma_bf16(af[r], bf[c], cur[r * REG_N + c])
            if const_expr(sched_ki and ki < (BK // 16 - 1)):
                _sched_barrier()
        return cur

    init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]

    def _body(kt, st):
        _load_and_store(kt)
        _wg_barrier()
        if const_expr(wm_skip):
            if_act = scf.IfOp((wm_off < t_cnt).ir_value(), [v.ir_value().type for v in st], has_else=True)
            with ir.InsertionPoint(if_act.then_block):
                out_t = _mma_stage(st)
                scf.yield_([v.ir_value() for v in out_t])
            with ir.InsertionPoint(if_act.else_block):
                scf.yield_([v.ir_value() for v in st])
            out = [fx.Vector(r) for r in if_act.results]
        else:
            out = _mma_stage(st)
        _wg_barrier()
        return out

    return _scf_for_vecs(z, k_bk, fx.Int32(1), init_v, _body)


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
):
    assert dtype_str == "bf16"
    assert bn % 2 == 0
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    BK_W2 = BK // 2
    use_swz = bool(swz)
    A_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))
    B_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))

    @fx.struct
    class W13Shared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w13_kernel(
        X_BF: fx.Pointer,          # BF16 [M, K] viewed as Int32 [M, K/2]
        SORTED_SLOT: fx.Pointer,   # INT32 [M*TK]
        EXPERT_OFFSETS: fx.Pointer,# INT32 [E+1]
        W13: fx.Pointer,           # NVFP4 [E, 2*I, K/2] viewed as Int32 [E, 2*I, K/8]
        WS13: fx.Pointer,          # FP8 E4M3FN [E, 2*I, K/16] viewed as Int32 [E, 2*I, K/64]
        OUTER: fx.Pointer,         # FP32 [E] (pre-folded 0.5 * amax / denom)
        MID_BF: fx.Pointer,        # BF16 [M*TK, I]
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        blk_n = fx.block_idx.x
        e_idx = fx.block_idx.y
        smem = fx.SharedAllocator().allocate(W13Shared).peek()
        slot_lds = smem.slot_lds
        tok_lds = smem.tok_lds

        N = I_DIM + I_DIM
        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        outer_e = OUTER[e_idx]
        k_bw4 = _shrui_i32(K, 3)
        k_ws = _shrui_i32(K, 6)
        W_e = W13 + (e_idx * N + col_base) * k_bw4
        WS_e = WS13 + (e_idx * N + col_base) * k_ws
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        loop_m = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(loop_m.body):
            base = fx.Int32(arith.index_cast(i32_ty, loop_m.induction_variable))
            t_cnt = fx.min(p_end - base, fx.Int32(BM))

            def _init_ids():
                pos = base + tid
                safe = (pos < p_end).select(pos, p_end - fx.Int32(1))
                sl = SORTED_SLOT[safe]
                (slot_lds.ptr + tid).store(sl.ir_value())
                (tok_lds.ptr + tid).store((sl // top_k).ir_value())
            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            acc = _bf16_nvfp4_tile_pass(
                X_BF, W_e, WS_e, tok_lds, smem,
                M, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), use_swz, t_cnt,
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
                        mid_v = _softcap_swiglu(v_self, v_peer, gate_cap, up_cap)
                        def _wr(m_i=mr, mv=mid_v):
                            sl = (slot_lds.ptr + m_i).load(fx.Int32)
                            MID_BF[sl * I_DIM + pair_col] = mv.to(fx.BFloat16)
                        _scf_if_do((mr < t_cnt) & is_even & in_n, _wr)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        X_BF: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W13: fx.Pointer, WS13: fx.Pointer, OUTER: fx.Pointer, MID_BF: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        N = I_DIM + I_DIM
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        _w13_kernel(
            X_BF, SORTED_SLOT, EXPERT_OFFSETS, W13, WS13, OUTER, MID_BF,
            M, top_k, E, I_DIM, K, gate_cap, up_cap,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pi, pi, pi, pi, pf, pb,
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
):
    assert dtype_str == "bf16"
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    BK_W2 = BK // 2
    use_swz = bool(swz)
    A_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))
    B_STRIDE = BK_W2 if use_swz else (BK_W2 + int(pad))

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
        W2: fx.Pointer,            # NVFP4 [E, H, K/2] viewed as Int32 [E, H, K/8]
        WS2: fx.Pointer,           # FP8 E4M3FN [E, H, K/16] viewed as Int32 [E, H, K/64]
        OUTER: fx.Pointer,         # FP32 [E] (pre-folded 0.5 * amax / denom)
        PART: fx.Pointer,          # BF16 [M*TK, H]
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        blk_n = fx.block_idx.x
        e_idx = fx.block_idx.y
        smem = fx.SharedAllocator().allocate(W2Shared).peek()
        slot_lds = smem.slot_lds

        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        outer_e = OUTER[e_idx]
        k_bw4 = _shrui_i32(K, 3)
        k_ws = _shrui_i32(K, 6)
        W_e = W2 + (e_idx * H_DIM + col_base) * k_bw4
        WS_e = WS2 + (e_idx * H_DIM + col_base) * k_ws
        M_pairs = M * top_k
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        loop_m = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(loop_m.body):
            base = fx.Int32(arith.index_cast(i32_ty, loop_m.induction_variable))
            t_cnt = fx.min(p_end - base, fx.Int32(BM))
            _scf_if_do(tid < fx.Int32(BM), lambda: (slot_lds.ptr + tid).store(
                SORTED_SLOT[fx.min(base + tid, p_end - fx.Int32(1))].ir_value()))
            _wg_barrier()

            acc = _bf16_nvfp4_tile_pass(
                MID_BF, W_e, WS_e, slot_lds, smem,
                M_pairs, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), use_swz, t_cnt,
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
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        MID_BF: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, OUTER: fx.Pointer, PART: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(BN - 1)) // fx.Int32(BN)
        _w2_kernel(
            MID_BF, SORTED_SLOT, EXPERT_OFFSETS, W2, WS2, OUTER, PART,
            M, top_k, E, H_DIM, K,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pi, pi, pi, pi, pf, pb,
            fx.Int32(1024), fx.Int32(8), fx.Int32(128), fx.Int32(2304), fx.Int32(1152),
            fx.Stream(None),
        )

    return launch, sample_args
