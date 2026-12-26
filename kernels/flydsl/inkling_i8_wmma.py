"""Grouped per-row INT8 WMMA MoE prefill kernels for Inkling-2-Mini (L20-23) on gfx1201.

Uses native RDNA4 `wmma_i32_16x16x16_iu8` (signed s8 x s8 -> i32) with zero
dequantization inside the inner K-loop (per-token activation scale and per-row
FP16 weight scale are applied once in the epilogue).

Two grouped kernels sharing CSR `(sorted_slot, expert_offsets)` from `moe_align_sort`:
  1. `make_inkling_moe_i8_w13_silu_wmma_launcher`:
       XQ [M, K/4], XS [M], interleaved W13 [E, 2*I, K/4], WS13 [E, 2*I] FP16
       -> raw-gate SoftcappedSwiGLU -> BF16 MID [M*TK, I]
  2. `make_inkling_moe_i8_w2_wmma_launcher`:
       MQ [M*TK, I/4], MS [M*TK], W2 [E, H, I/4], WS2 [E, H] FP16
       -> scattered BF16 PART [M*TK, H] (reduced via existing `moe_weighted_reduce`).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, rocdl, scf

from linear_i4_w4a8 import _i32_to_f32, _load_vec, _shrui_i32
from nvfp4 import _softcap_swiglu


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


def _wmma_s8(a_i32x2, b_i32x2, acc_i8):
    c = acc_i8.ir_value()
    return fx.Vector(
        rocdl.wmma_i32_16x16x16_iu8_(
            c.type, a_i32x2.ir_value(), b_i32x2.ir_value(), c,
            sign_a=True, sign_b=True, clamp=False,
        )
    )


def _extract_i32x2(v4, half: int):
    i32_ty = ir.IntegerType.get_signless(32)
    vec_ty = ir.VectorType.get([2], i32_ty)
    v = v4.ir_value()
    e0 = llvm.extractelement(v, arith.constant(i32_ty, half * 2))
    e1 = llvm.extractelement(v, arith.constant(i32_ty, half * 2 + 1))
    r = llvm.insertelement(llvm.mlir_undef(vec_ty), e0, arith.constant(i32_ty, 0))
    r = llvm.insertelement(r, e1, arith.constant(i32_ty, 1))
    return fx.Vector(r)


def _check_i8_cfg(bm: int, bn: int, bk: int, rm: int, rn: int, wm: int, wn: int) -> int:
    assert bk in (64, 128), "INT8 WMMA expects bk in (64, 128)"
    nthr = wm * wn * 32
    assert bm == 16 * rm * wm
    assert bn == 16 * rn * wn
    return nthr


def _i8_wmma_tile_pass(
    XQ, W_e, IDX_LDS, a_lds, b_lds,
    M_x, K,
    BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
    sched_ki: bool, wm_skip: bool, pad: int, t_cnt,
):
    tid = fx.thread_idx.x
    wave = _shrui_i32(tid, 5)
    lane = tid & fx.Int32(31)
    wave_m = wave // fx.Int32(WAVES_N)
    wave_n = wave % fx.Int32(WAVES_N)
    lg = _shrui_i32(lane, 4)
    lw = lane & fx.Int32(15)

    BK_W4 = BK // 4
    V4_PER_ROW = BK_W4 // 4  # 4 for bk=64, 8 for bk=128
    STRIDE = BK_W4 + pad
    A_TOTAL = BM * V4_PER_ROW
    B_TOTAL = BN * V4_PER_ROW
    A_LOADS = (A_TOTAL + NTHR - 1) // NTHR
    B_LOADS = (B_TOTAL + NTHR - 1) // NTHR
    ROWS_PER_IT = max(NTHR // V4_PER_ROW, 1)
    V4_SH = 2 if V4_PER_ROW == 4 else 3
    BK_SH = 6 if BK == 64 else 7

    c4_idx = tid & fx.Int32(V4_PER_ROW - 1)
    c4 = c4_idx * fx.Int32(4)
    r0 = _shrui_i32(tid, V4_SH)

    k_w4 = _shrui_i32(K, 2)
    k_v4 = _shrui_i32(K, 4)
    k_bk = _shrui_i32(K, BK_SH)

    xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M_x * k_w4, 1)))
    w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W_e, fx.make_layout(k_w4 * fx.Int32(BN), 1)))
    xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

    z = fx.Int32(0)
    zero_i4 = fx.Vector.from_elements([z] * 4, fx.Int32)
    zero_i8 = fx.Vector.from_elements([z] * 8, fx.Int32)
    wm_off = wave_m * fx.Int32(REG_M * 16)
    wn_off = wave_n * fx.Int32(REG_N * 16)

    def _load_and_store(kt):
        dv = kt * fx.Int32(V4_PER_ROW)
        ag = []
        for it in range_constexpr(A_LOADS):
            row = r0 + fx.Int32(it * ROWS_PER_IT)
            if const_expr(A_LOADS * NTHR == A_TOTAL):
                tok = (IDX_LDS.ptr + row).load(fx.Int32)
                ag.append(_load_vec(atom, 4, fx.Int32, xq_d, tok * k_v4 + c4_idx + dv))
            else:
                if_al = scf.IfOp((row < fx.Int32(BM)).ir_value(), [zero_i4.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_al.then_block):
                    tok = (IDX_LDS.ptr + row).load(fx.Int32)
                    scf.yield_([_load_vec(atom, 4, fx.Int32, xq_d, tok * k_v4 + c4_idx + dv).ir_value()])
                with ir.InsertionPoint(if_al.else_block):
                    scf.yield_([zero_i4.ir_value()])
                ag.append(fx.Vector(if_al.results[0]))
        bg = []
        for it in range_constexpr(B_LOADS):
            row = r0 + fx.Int32(it * ROWS_PER_IT)
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                bg.append(_load_vec(atom, 4, fx.Int32, w_d, row * k_v4 + c4_idx + dv))
            else:
                if_bl = scf.IfOp((row < fx.Int32(BN)).ir_value(), [zero_i4.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_bl.then_block):
                    scf.yield_([_load_vec(atom, 4, fx.Int32, w_d, row * k_v4 + c4_idx + dv).ir_value()])
                with ir.InsertionPoint(if_bl.else_block):
                    scf.yield_([zero_i4.ir_value()])
                bg.append(fx.Vector(if_bl.results[0]))

        for it in range_constexpr(A_LOADS):
            row = r0 + fx.Int32(it * ROWS_PER_IT)
            av = ag[it]
            def _sa(rw=row, a_v=av):
                ap = a_lds.ptr + rw * fx.Int32(STRIDE) + c4
                ap.store(a_v.ir_value())
            if const_expr(A_LOADS * NTHR == A_TOTAL):
                _sa()
            else:
                _scf_if_do(row < fx.Int32(BM), _sa)

        for it in range_constexpr(B_LOADS):
            row = r0 + fx.Int32(it * ROWS_PER_IT)
            bv = bg[it]
            def _sb(rw=row, b_v=bv):
                bp = b_lds.ptr + rw * fx.Int32(STRIDE) + c4
                bp.store(b_v.ir_value())
            if const_expr(B_LOADS * NTHR == B_TOTAL):
                _sb()
            else:
                _scf_if_do(row < fx.Int32(BN), _sb)

    def _mma_stage(state):
        cur = list(state)
        ab = a_lds.ptr + (wm_off + lw) * fx.Int32(STRIDE) + lg * fx.Int32(2)
        bb = b_lds.ptr + (wn_off + lw) * fx.Int32(STRIDE) + lg * fx.Int32(2)
        for ki in range_constexpr(BK // 16):
            koff = fx.Int32(ki * 4)
            af = [(ab + fx.Int32(rm * 16 * STRIDE) + koff).load(fx.Int32x2)
                  for rm in range_constexpr(REG_M)]
            bf = [(bb + fx.Int32(rn * 16 * STRIDE) + koff).load(fx.Int32x2)
                  for rn in range_constexpr(REG_N)]
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    idx = rm * REG_N + rn
                    cur[idx] = _wmma_s8(af[rm], bf[rn], cur[idx])
            if const_expr(sched_ki and ki < (BK // 16 - 1)):
                _sched_barrier()
        return cur

    init_v = [zero_i8 for _ in range_constexpr(REG_M * REG_N)]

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


def make_inkling_moe_i8_w13_silu_wmma_launcher(
    dtype_str: str = "bf16",
    bm: int = 96,
    bn: int = 128,
    bk: int = 128,
    reg_m: int = 2,
    reg_n: int = 2,
    waves_m: int = 3,
    waves_n: int = 4,
    sched_ki: int = 1,
    wm_skip: int = 1,
    pad: int = 4,
):
    assert dtype_str == "bf16"
    assert bn % 2 == 0
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_i8_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    STRIDE = (BK // 4) + int(pad)

    @fx.struct
    class W13I8Shared:
        a_lds: fx.Array[fx.Int32, BM * STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * STRIDE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]
        xs_lds: fx.Array[fx.Float32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w13_i8_wmma_kernel(
        XQ: fx.Pointer,            # INT32 [M, K/4]
        XS: fx.Pointer,            # FP32  [M]
        SORTED_SLOT: fx.Pointer,   # INT32 [M*TK]
        EXPERT_OFFSETS: fx.Pointer,# INT32 [E+1]
        W13: fx.Pointer,           # INT32 [E, 2*I, K/4]
        WS13: fx.Pointer,          # FP16  [E, 2*I]
        MID_BF: fx.Pointer,        # BF16  [M*TK, I]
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
        smem = fx.SharedAllocator().allocate(W13I8Shared).peek()
        slot_lds = smem.slot_lds
        tok_lds = smem.tok_lds
        xs_lds = smem.xs_lds

        N = I_DIM + I_DIM
        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        k_w4 = _shrui_i32(K, 2)
        W_e = W13 + (e_idx * N + col_base) * k_w4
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
                tok = sl // top_k
                (slot_lds.ptr + tid).store(sl.ir_value())
                (tok_lds.ptr + tid).store(tok.ir_value())
                (xs_lds.ptr + tid).store(XS[tok].ir_value())
            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            acc = _i8_wmma_tile_pass(
                XQ, W_e, tok_lds, smem.a_lds, smem.b_lds,
                M, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), t_cnt,
            )

            is_even = (lw & fx.Int32(1)) == fx.Int32(0)
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    av = acc[rm * REG_N + rn]
                    mr_base = wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    col = col_base + wn_off + fx.Int32(rn * 16) + lw
                    pair_col = _shrui_i32(col, 1)
                    in_n = pair_col < I_DIM
                    safe_c = fx.min(col, N - fx.Int32(1))
                    ws_v = WS13[e_idx * N + safe_c].to(fx.Float32)
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        safe_m = fx.min(mr, fx.Int32(BM - 1))
                        xs_v = (xs_lds.ptr + safe_m).load(fx.Float32)
                        v_self = _i32_to_f32(av[ev]) * xs_v * ws_v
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
        XQ: fx.Pointer, XS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W13: fx.Pointer, WS13: fx.Pointer, MID_BF: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        N = I_DIM + I_DIM
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        _w13_i8_wmma_kernel(
            XQ, XS, SORTED_SLOT, EXPERT_OFFSETS, W13, WS13, MID_BF,
            M, top_k, E, I_DIM, K, gate_cap, up_cap,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pf, pi, pi, pi, ph, pb,
            fx.Int32(1024), fx.Int32(8), fx.Int32(128), fx.Int32(1152), fx.Int32(2304),
            fx.Float32(4.0), fx.Float32(25.0), fx.Stream(None),
        )

    return launch, sample_args


def make_inkling_moe_i8_w2_wmma_launcher(
    dtype_str: str = "bf16",
    bm: int = 96,
    bn: int = 128,
    bk: int = 128,
    reg_m: int = 2,
    reg_n: int = 2,
    waves_m: int = 3,
    waves_n: int = 4,
    sched_ki: int = 1,
    wm_skip: int = 1,
    pad: int = 4,
):
    assert dtype_str == "bf16"
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_i8_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    STRIDE = (BK // 4) + int(pad)

    @fx.struct
    class W2I8Shared:
        a_lds: fx.Array[fx.Int32, BM * STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * STRIDE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]
        xs_lds: fx.Array[fx.Float32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w2_i8_wmma_kernel(
        MQ: fx.Pointer,            # INT32 [M*TK, K/4]
        MS: fx.Pointer,            # FP32  [M*TK]
        SORTED_SLOT: fx.Pointer,   # INT32 [M*TK]
        EXPERT_OFFSETS: fx.Pointer,# INT32 [E+1]
        W2: fx.Pointer,            # INT32 [E, H, K/4]
        WS2: fx.Pointer,           # FP16  [E, H]
        PART: fx.Pointer,          # BF16  [M*TK, H]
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
        smem = fx.SharedAllocator().allocate(W2I8Shared).peek()
        slot_lds = smem.slot_lds
        xs_lds = smem.xs_lds

        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        k_w4 = _shrui_i32(K, 2)
        W_e = W2 + (e_idx * H_DIM + col_base) * k_w4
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

            def _init_ids():
                pos = base + tid
                safe = (pos < p_end).select(pos, p_end - fx.Int32(1))
                sl = SORTED_SLOT[safe]
                (slot_lds.ptr + tid).store(sl.ir_value())
                (xs_lds.ptr + tid).store(MS[sl].ir_value())
            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            acc = _i8_wmma_tile_pass(
                MQ, W_e, slot_lds, smem.a_lds, smem.b_lds,
                M_pairs, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), t_cnt,
            )

            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    av = acc[rm * REG_N + rn]
                    mr_base = wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr = col_base + wn_off + fx.Int32(rn * 16) + lw
                    in_n = nr < H_DIM
                    safe_n = fx.min(nr, H_DIM - fx.Int32(1))
                    ws_v = WS2[e_idx * H_DIM + safe_n].to(fx.Float32)
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        def _wr(m_i=mr, iv_a=av[ev]):
                            sl = (slot_lds.ptr + m_i).load(fx.Int32)
                            xs_v = (xs_lds.ptr + m_i).load(fx.Float32)
                            PART[sl * H_DIM + nr] = (_i32_to_f32(iv_a) * xs_v * ws_v).to(fx.BFloat16)
                        _scf_if_do((mr < t_cnt) & in_n, _wr)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        MQ: fx.Pointer, MS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, PART: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(BN - 1)) // fx.Int32(BN)
        _w2_i8_wmma_kernel(
            MQ, MS, SORTED_SLOT, EXPERT_OFFSETS, W2, WS2, PART,
            M, top_k, E, H_DIM, K,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pf, pi, pi, pi, ph, pb,
            fx.Int32(1024), fx.Int32(8), fx.Int32(128), fx.Int32(2304), fx.Int32(1152),
            fx.Stream(None),
        )

    return launch, sample_args


def _pack_bf16x2_rne(f0: fx.Float32, f1: fx.Float32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    b0 = fx.Int32(arith.bitcast(i32_ty, f0.ir_value()))
    b1 = fx.Int32(arith.bitcast(i32_ty, f1.ir_value()))
    r0 = b0 + fx.Int32(0x7FFF) + (_shrui_i32(b0, 16) & fx.Int32(1))
    r1 = b1 + fx.Int32(0x7FFF) + (_shrui_i32(b1, 16) & fx.Int32(1))
    return _shrui_i32(r0, 16) | (r1 & fx.Int32(0xFFFF0000))


def make_inkling_moe_i8_w2_acc_wmma_launcher(
    dtype_str: str = "bf16",
    bm: int = 64,
    bn: int = 128,
    bk: int = 128,
    reg_m: int = 1,
    reg_n: int = 2,
    waves_m: int = 4,
    waves_n: int = 4,
    sched_ki: int = 1,
    wm_skip: int = 1,
    pad: int = 4,
):
    """Fused INT8 W2 WMMA + topk_w multiply + native gfx1201 packed BF16x2 atomicAdd into [M, H].

    Replaces the [M*TK, H] BF16 partial buffer + moe_weighted_reduce with an 8x smaller
    zero-initialized [M, H] BF16 accumulator (requires even H_DIM and gfx1201+).
    """
    import flydsl.expr.llvm as fllvm
    from flydsl._mlir.dialects import llvm

    assert dtype_str == "bf16"
    BM, BN, BK = int(bm), int(bn), int(bk)
    REG_M, REG_N, WAVES_M, WAVES_N = int(reg_m), int(reg_n), int(waves_m), int(waves_n)
    NTHR = _check_i8_cfg(BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N)
    STRIDE = (BK // 4) + int(pad)

    @fx.struct
    class W2AccI8Shared:
        a_lds: fx.Array[fx.Int32, BM * STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * STRIDE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]
        xsw_lds: fx.Array[fx.Float32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _w2_acc_i8_wmma_kernel(
        MQ: fx.Pointer,            # INT32 [M*TK, K/4]
        MS: fx.Pointer,            # FP32  [M*TK]
        SORTED_SLOT: fx.Pointer,   # INT32 [M*TK]
        TOPK_W: fx.Pointer,        # FP32  [M*TK]
        EXPERT_OFFSETS: fx.Pointer,# INT32 [E+1]
        W2: fx.Pointer,            # INT32 [E, H, K/4]
        WS2: fx.Pointer,           # FP16  [E, H]
        ACC_BF16: fx.Pointer,      # BF16  [M, H] (pre-zeroed, updated via pk_add_bf16)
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
        smem = fx.SharedAllocator().allocate(W2AccI8Shared).peek()
        slot_lds = smem.slot_lds
        tok_lds = smem.tok_lds
        xsw_lds = smem.xsw_lds

        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        k_w4 = _shrui_i32(K, 2)
        W_e = W2 + (e_idx * H_DIM + col_base) * k_w4
        M_pairs = M * top_k
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        i64_ty = ir.IntegerType.get_signless(64)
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
                (xsw_lds.ptr + tid).store((MS[sl] * TOPK_W[sl]).ir_value())
            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            acc = _i8_wmma_tile_pass(
                MQ, W_e, slot_lds, smem.a_lds, smem.b_lds,
                M_pairs, K, BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
                bool(sched_ki), bool(wm_skip), int(pad), t_cnt,
            )

            is_even = (lw & fx.Int32(1)) == fx.Int32(0)
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    av = acc[rm * REG_N + rn]
                    mr_base = wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr = col_base + wn_off + fx.Int32(rn * 16) + lw
                    in_n = nr < H_DIM
                    safe_n = fx.min(nr, H_DIM - fx.Int32(1))
                    ws_v = WS2[e_idx * H_DIM + safe_n].to(fx.Float32)
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        safe_m = fx.min(mr, fx.Int32(BM - 1))
                        xsw_v = (xsw_lds.ptr + safe_m).load(fx.Float32)
                        v_self = _i32_to_f32(av[ev]) * xsw_v * ws_v
                        v_peer = fx.shuffle_xor(v_self, 1, width=32)
                        def _wr(m_i=mr, vs=v_self, vp=v_peer):
                            tok = (tok_lds.ptr + m_i).load(fx.Int32)
                            pk = _pack_bf16x2_rne(vs, vp)
                            addr = fllvm._normalize_to_llvm_ptr(ACC_BF16 + tok * H_DIM + nr)
                            addr_i64 = llvm.ptrtoint(i64_ty, addr)
                            llvm.inline_asm(
                                None, [addr_i64, pk.ir_value()],
                                "global_atomic_pk_add_bf16 $0, $1, off scope:SCOPE_DEV",
                                "v,v", has_side_effects=True,
                            )
                        _scf_if_do((mr < t_cnt) & is_even & in_n, _wr)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        MQ: fx.Pointer, MS: fx.Pointer, SORTED_SLOT: fx.Pointer, TOPK_W: fx.Pointer,
        EXPERT_OFFSETS: fx.Pointer, W2: fx.Pointer, WS2: fx.Pointer, ACC_BF16: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(BN - 1)) // fx.Int32(BN)
        _w2_acc_i8_wmma_kernel(
            MQ, MS, SORTED_SLOT, TOPK_W, EXPERT_OFFSETS, W2, WS2, ACC_BF16,
            M, top_k, E, H_DIM, K,
        ).launch(grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1), block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi, pf, pi, pf, pi, pi, ph, pb,
            fx.Int32(1024), fx.Int32(8), fx.Int32(128), fx.Int32(2304), fx.Int32(1152),
            fx.Stream(None),
        )

    return launch, sample_args
