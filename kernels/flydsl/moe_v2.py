"""General MoE, split, and sigmoid-gating FlyDSL AOT kernels for AMD gfx1201 (wave32).

All kernels are architecture-agnostic (arbitrary E<=1024, top_k<=32, M, H, I)
and fully HIP-Graph-safe (zero D2H sync, zero dynamic allocation).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, llvm as fllvm, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, scf

from linear_i4_w4a8 import (
    _LOG2E,
    _NIBBLE_MASK,
    _dot_k32,
    _emit_dot_row_ilp2,
    _fmix32_sign_flip,
    _fp16_load_f32,
    _fwht128_wave32,
    _group_max_f32,
    _group_sum_i32,
    _i32_to_f32,
    _load_vec,
    _pack_4_i8,
    _quant_i8_elem,
    _scf_for,
    _shrui_i32,
    _silu,
    _wg_barrier,
    _wmma_iu8,
)


def _dtype_to_fx(dtype_str: str):
    if dtype_str == "fp32":
        return fx.Float32
    if dtype_str == "fp16":
        return fx.Float16
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "int32":
        return fx.Int32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def _sigmoid_f32(x: fx.Float32) -> fx.Float32:
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-x) * fx.Float32(_LOG2E)))


def _wave32_max_f32(val: fx.Float32) -> fx.Float32:
    v = val
    for d in (16, 8, 4, 2, 1):
        v = fx.max(v, fx.shuffle_xor(v, d, width=32))
    return v


def _wave32_sum_f32(val: fx.Float32) -> fx.Float32:
    v = val
    for d in (16, 8, 4, 2, 1):
        v = v + fx.shuffle_xor(v, d, width=32)
    return v


def _wave32_argmax_tie_low(val: fx.Float32, idx: fx.Int32):
    """Returns (best_val, best_idx) across wave32; smaller idx breaks ties."""
    bv = val
    bi = idx
    for d in (16, 8, 4, 2, 1):
        ov = fx.shuffle_xor(bv, d, width=32)
        oi = fx.shuffle_xor(bi, d, width=32)
        take = (ov > bv) | ((ov == bv) & (oi < bi))
        bv = take.select(ov, bv)
        bi = take.select(oi, bi)
    return bv, bi


def _scf_while_loop(start: fx.Int32, stop: fx.Int32, body_fn):
    """Simple dynamic for loop with no loop-carried values."""
    idx_ty = ir.IndexType.get()
    lb = arith.index_cast(idx_ty, start.ir_value())
    ub = arith.index_cast(idx_ty, stop.ir_value())
    st = arith.index_cast(idx_ty, fx.Int32(1).ir_value())
    i32_ty = ir.IntegerType.get_signless(32)
    for_op = scf.ForOp(lb, ub, st, [])
    with ir.InsertionPoint(for_op.body):
        iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
        body_fn(iv)
        scf.yield_([])


def _scf_if(cond, then_fn):
    """Side-effect-only dynamic if avoiding FlyDSL AST-rewriter closure quirks."""
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        then_fn()
        scf.yield_([])


def make_split_axis_pair_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Fused 2-way split of [outer, s0 + s1, inner] -> y0[outer, s0, inner], y1[outer, s1, inner]."""
    elem_ty = _dtype_to_fx(dtype_str)

    @flyc.kernel
    def _split2_kernel(
        X: fx.Pointer, Y0: fx.Pointer, Y1: fx.Pointer,
        outer: fx.Int32, s0: fx.Int32, s1: fx.Int32, inner: fx.Int32,
    ):
        o = fx.block_idx.y
        col = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        n0 = s0 * inner
        n1 = s1 * inner
        row_s = n0 + n1
        if o < outer:
            if col < n0:
                Y0[o * n0 + col] = X[o * row_s + col]
            if col < n1:
                Y1[o * n1 + col] = X[o * row_s + n0 + col]

    @flyc.jit
    def launch(
        X: fx.Pointer, Y0: fx.Pointer, Y1: fx.Pointer,
        outer: fx.Int32, s0: fx.Int32, s1: fx.Int32, inner: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        max_n = (s0 > s1).select(s0, s1) * inner
        gx = (max_n + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _split2_kernel(X, Y0, Y1, outer, s0, s1, inner).launch(
            grid=(gx, outer, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(32), fx.Int32(128), fx.Int32(128), fx.Int32(1), fx.Stream(None),
        )

    return launch, sample_args


def make_split_axis_slice_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Copies one slice [offset, offset + s_out) out of [outer, s_total, inner]."""
    elem_ty = _dtype_to_fx(dtype_str)

    @flyc.kernel
    def _slice_kernel(
        X: fx.Pointer, Y: fx.Pointer,
        outer: fx.Int32, s_total: fx.Int32, s_off: fx.Int32, s_out: fx.Int32, inner: fx.Int32,
    ):
        o = fx.block_idx.y
        col = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        n_out = s_out * inner
        if o < outer and col < n_out:
            Y[o * n_out + col] = X[(o * s_total + s_off) * inner + col]

    @flyc.jit
    def launch(
        X: fx.Pointer, Y: fx.Pointer,
        outer: fx.Int32, s_total: fx.Int32, s_off: fx.Int32, s_out: fx.Int32, inner: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        n_out = s_out * inner
        gx = (n_out + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _slice_kernel(X, Y, outer, s_total, s_off, s_out, inner).launch(
            grid=(gx, outer, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(32), fx.Int32(256), fx.Int32(0), fx.Int32(128), fx.Int32(1), fx.Stream(None),
        )

    return launch, sample_args


def make_sigmoid_mul_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Computes y[i] = a[i] * sigmoid(b[i_b]) with optional trailing-dim-1 broadcast."""
    elem_ty = _dtype_to_fx(dtype_str)

    @flyc.kernel
    def _sig_mul_kernel(
        A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        n_total: fx.Int32, last_dim: fx.Int32, broadcast_last: fx.Int32,
    ):
        idx = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if idx < n_total:
            bi = (broadcast_last != fx.Int32(0)).select(idx // last_dim, idx)
            if const_expr(dtype_str == "fp32"):
                Y[idx] = A[idx] * _sigmoid_f32(B[bi])
            else:
                Y[idx] = (A[idx].to(fx.Float32) * _sigmoid_f32(B[bi].to(fx.Float32))).to(elem_ty)

    @flyc.jit
    def launch(
        A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        n_total: fx.Int32, last_dim: fx.Int32, broadcast_last: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (n_total + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _sig_mul_kernel(A, B, Y, n_total, last_dim, broadcast_last).launch(
            grid=(gx, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(4096), fx.Int32(128), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_topk_route_launcher(dtype_str: str = "bf16"):
    """General wave32/token MoE router (E <= 1024, top_k <= 32, sigmoid/softmax, optional FP32/same bias).

    bias_mode: 0 = none, 1 = FP32 bias, 2 = same dtype as logits.
    score_mode: 0 = softmax, 1 = sigmoid.
    """
    elem_ty = _dtype_to_fx(dtype_str)

    @fx.struct
    class RouteShared:
        raw_s: fx.Array[fx.Float32, 1024]
        sel_s: fx.Array[fx.Float32, 1024]

    @flyc.kernel
    def _route_kernel(
        LOGITS: fx.Pointer, BIAS_F32: fx.Pointer, BIAS_SAME: fx.Pointer,
        IDS: fx.Pointer, WEIGHTS: fx.Pointer,
        M: fx.Int32, E: fx.Int32, top_k: fx.Int32,
        score_mode: fx.Int32, bias_mode: fx.Int32,
        norm_topk: fx.Int32, route_scale: fx.Float32, norm_eps: fx.Float32,
    ):
        m = fx.block_idx.x
        lane = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(RouteShared).peek()
        raw_s = smem.raw_s
        sel_s = smem.sel_s
        row_off = m * E
        neg_inf = fx.Float32(-3.402823466e38)
        zf = fx.Float32(0.0)

        # Register fast-path for E <= 256 (8 experts/lane, zero LDS round-trips!).
        def _fast_256():
            raw_r = []
            rmax = neg_inf
            for s in range_constexpr(8):
                e = lane + fx.Int32(s * 32)
                in_b = e < E
                idx_s = in_b.select(row_off + e, row_off)
                v_raw = LOGITS[idx_s] if const_expr(dtype_str == "fp32") else LOGITS[idx_s].to(fx.Float32)
                lv = in_b.select(v_raw, neg_inf)
                raw_r.append(lv)
                rmax = fx.max(rmax, lv)
            row_max = _wave32_max_f32(rmax)
            scr_r = []
            rsum = zf
            for s in range_constexpr(8):
                e = lane + fx.Int32(s * 32)
                in_b = e < E
                sv_sig = _sigmoid_f32(raw_r[s])
                sv_smx = fmath.exp2((raw_r[s] - row_max) * fx.Float32(_LOG2E))
                sv = in_b.select((score_mode == fx.Int32(1)).select(sv_sig, sv_smx), zf)
                scr_r.append(sv)
                rsum = rsum + sv
            denom = _wave32_sum_f32(rsum)
            inv_denom = (denom > zf).select(fx.Float32(1.0) / denom, zf)
            sel_r = []
            for s in range_constexpr(8):
                e = lane + fx.Int32(s * 32)
                in_b = e < E
                sv = (score_mode == fx.Int32(1)).select(scr_r[s], scr_r[s] * inv_denom)
                scr_r[s] = sv
                e_safe = in_b.select(e, fx.Int32(0))
                bv = zf
                if bias_mode == fx.Int32(1):
                    bv = BIAS_F32[e_safe]
                elif bias_mode == fx.Int32(2):
                    bv = BIAS_SAME[e_safe] if const_expr(dtype_str == "fp32") else BIAS_SAME[e_safe].to(fx.Float32)
                sel_r.append(in_b.select(sv + bv, neg_inf))
            # Store final unbiased scores into LDS only once for picked_w lookup?
            # Wait: lane-broadcast via wave shuffle avoids LDS completely!
            def _pick_reg(k_i, state):
                wsum_a = state[0]
                sv_cur = state[1:9]
                bv = neg_inf
                bi = fx.Int32(1024)
                for s in range_constexpr(8):
                    e = lane + fx.Int32(s * 32)
                    cand = sv_cur[s]
                    take = (cand > bv) | ((cand == bv) & (e < bi))
                    bv = take.select(cand, bv)
                    bi = take.select(e, bi)
                _gv, best_e = _wave32_argmax_tie_low(bv, bi)
                # Find picked_w matching best_e across registers + wave32 sum (only 1 lane matches!).
                pw_loc = zf
                nxt_s = []
                for s in range_constexpr(8):
                    e = lane + fx.Int32(s * 32)
                    hit = e == best_e
                    pw_loc = hit.select(scr_r[s], pw_loc)
                    nxt_s.append(hit.select(neg_inf, sv_cur[s]))
                picked_w = _wave32_sum_f32(pw_loc)
                def _wr():
                    IDS[m * top_k + k_i] = best_e
                    WEIGHTS[m * top_k + k_i] = picked_w
                _scf_if(lane == fx.Int32(0), _wr)
                return [wsum_a + picked_w] + nxt_s

            res_r = _scf_for(fx.Int32(0), top_k, fx.Int32(1), [zf] + sel_r, _pick_reg)
            scale_mul = (norm_topk != fx.Int32(0)).select(
                route_scale / (res_r[0] + norm_eps), route_scale
            )
            def _sc_r():
                def _sc_k(k_i):
                    wi = m * top_k + k_i
                    WEIGHTS[wi] = WEIGHTS[wi] * scale_mul
                _scf_while_loop(fx.Int32(0), top_k, _sc_k)
            _scf_if(lane == fx.Int32(0), _sc_r)

        def _slow_lds():
            # Pass 1: load logits -> raw_s[e] and compute max for softmax if needed.
            def _load_max(eb, max_acc):
                e = eb + lane
                lv = neg_inf
                if e < E:
                    lv = LOGITS[row_off + e] if const_expr(dtype_str == "fp32") else LOGITS[row_off + e].to(fx.Float32)
                    (raw_s.ptr + e).store(lv.ir_value())
                return [fx.max(max_acc[0], lv)]

            max_res = _scf_for(fx.Int32(0), E, fx.Int32(32), [neg_inf], _load_max)
            row_max = _wave32_max_f32(max_res[0])

            # Pass 2: compute unbiased scores (raw_s) and biased selection scores (sel_s).
            def _score_sum(eb, sum_acc):
                e = eb + lane
                sv = zf
                if e < E:
                    lv = (raw_s.ptr + e).load(fx.Float32)
                    if score_mode == fx.Int32(1):
                        sv = _sigmoid_f32(lv)
                    else:
                        sv = fmath.exp2((lv - row_max) * fx.Float32(_LOG2E))
                    (raw_s.ptr + e).store(sv.ir_value())
                return [sum_acc[0] + sv]

            sum_res = _scf_for(fx.Int32(0), E, fx.Int32(32), [zf], _score_sum)
            denom = _wave32_sum_f32(sum_res[0])
            inv_denom = (denom > zf).select(fx.Float32(1.0) / denom, zf)

            def _apply_norm_bias(eb):
                e = eb + lane
                if e < E:
                    sv = (raw_s.ptr + e).load(fx.Float32)
                    if score_mode != fx.Int32(1):
                        sv = sv * inv_denom
                        (raw_s.ptr + e).store(sv.ir_value())
                    bv = zf
                    if bias_mode == fx.Int32(1):
                        bv = BIAS_F32[e]
                    elif bias_mode == fx.Int32(2):
                        bv = BIAS_SAME[e] if const_expr(dtype_str == "fp32") else BIAS_SAME[e].to(fx.Float32)
                    (sel_s.ptr + e).store((sv + bv).ir_value())

            idx_ty = ir.IndexType.get()
            lb = arith.index_cast(idx_ty, fx.Int32(0).ir_value())
            ub = arith.index_cast(idx_ty, E.ir_value())
            st = arith.index_cast(idx_ty, fx.Int32(32).ir_value())
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(lb, ub, st, [])
            with ir.InsertionPoint(for_op.body):
                _apply_norm_bias(fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable)))
                scf.yield_([])

            # Pass 3: deterministic top-k selection with tie-break favoring smaller expert index.
            def _pick_k(k_i, wsum_acc):
                def _find_max(eb, state):
                    e = eb + lane
                    bv, bi = state[0], state[1]
                    if e < E:
                        cand = (sel_s.ptr + e).load(fx.Float32)
                        take = (cand > bv) | ((cand == bv) & (e < bi))
                        bv = take.select(cand, bv)
                        bi = take.select(e, bi)
                    return [bv, bi]

                res = _scf_for(
                    fx.Int32(0), E, fx.Int32(32),
                    [neg_inf, fx.Int32(1024)],
                    _find_max,
                )
                _gv, best_e = _wave32_argmax_tie_low(res[0], res[1])
                picked_w = (raw_s.ptr + best_e).load(fx.Float32)

                def _write_pick():
                    IDS[m * top_k + k_i] = best_e
                    WEIGHTS[m * top_k + k_i] = picked_w
                    (sel_s.ptr + best_e).store(neg_inf.ir_value())

                _scf_if(lane == fx.Int32(0), _write_pick)
                return [wsum_acc[0] + picked_w]

            wsum_res = _scf_for(fx.Int32(0), top_k, fx.Int32(1), [zf], _pick_k)
            scale_mul = (norm_topk != fx.Int32(0)).select(
                route_scale / (wsum_res[0] + norm_eps), route_scale
            )

            def _scale_all():
                def _scale_out(k_i):
                    wi = m * top_k + k_i
                    WEIGHTS[wi] = WEIGHTS[wi] * scale_mul
                _scf_while_loop(fx.Int32(0), top_k, _scale_out)

            _scf_if(lane == fx.Int32(0), _scale_all)

        if_op = scf.IfOp((E <= fx.Int32(256)).ir_value(), [], has_else=True)
        with ir.InsertionPoint(if_op.then_block):
            _fast_256()
            scf.yield_([])
        with ir.InsertionPoint(if_op.else_block):
            _slow_lds()
            scf.yield_([])

    @flyc.jit
    def launch(
        LOGITS: fx.Pointer, BIAS_F32: fx.Pointer, BIAS_SAME: fx.Pointer,
        IDS: fx.Pointer, WEIGHTS: fx.Pointer,
        M: fx.Int32, E: fx.Int32, top_k: fx.Int32,
        score_mode: fx.Int32, bias_mode: fx.Int32,
        norm_topk: fx.Int32, route_scale: fx.Float32, norm_eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _route_kernel(
            LOGITS, BIAS_F32, BIAS_SAME, IDS, WEIGHTS,
            M, E, top_k, score_mode, bias_mode, norm_topk, route_scale, norm_eps,
        ).launch(grid=(M, 1, 1), block=(32, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            fx.Int32(1), fx.Int32(160), fx.Int32(16),
            fx.Int32(1), fx.Int32(1), fx.Int32(1),
            fx.Float32(3.66), fx.Float32(1e-20), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_align_sort_launcher(dtype_str: str = "int32"):
    """Fast parallel LDS-atomic GPU CSR token-expert grouper (E <= 1024)."""
    assert dtype_str == "int32"

    @fx.struct
    class AlignShared:
        counts: fx.Array[fx.Int32, 1024]
        offsets: fx.Array[fx.Int32, 1025]

    @flyc.kernel
    def _align_kernel(
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        total_pairs: fx.Int32, E: fx.Int32,
    ):
        tid = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(AlignShared).peek()
        counts = smem.counts
        offsets = smem.offsets
        z = fx.Int32(0)

        for ri in range_constexpr(4):
            e = tid + fx.Int32(ri * 256)
            _scf_if(e < E, lambda: (counts.ptr + e).store(z.ir_value()))
        _wg_barrier()

        # Pass 1: parallel LDS atomic histogram (2048 pairs / 256 thr = 8 ops/thr!).
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        loop1 = scf.ForOp(
            arith.index_cast(idx_ty, tid.ir_value()),
            arith.index_cast(idx_ty, total_pairs.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(256).ir_value()),
            [],
        )
        with ir.InsertionPoint(loop1.body):
            p = fx.Int32(arith.index_cast(i32_ty, loop1.induction_variable))
            e_val = TOPK_IDS[p]
            _scf_if(e_val < E, lambda: fllvm.atomic_add(counts.ptr + e_val, fx.Int32(1), syncscope="workgroup"))
            scf.yield_([])
        _wg_barrier()

        # Prefix sum on thread 0 (E <= 1024).
        def _pfx_all():
            def _pfx(e, acc):
                (offsets.ptr + e).store(acc[0].ir_value())
                EXPERT_OFFSETS[e] = acc[0]
                return [acc[0] + (counts.ptr + e).load(fx.Int32)]
            tot = _scf_for(z, E, fx.Int32(1), [z], _pfx)
            EXPERT_OFFSETS[E] = tot[0]

        _scf_if(tid == z, _pfx_all)
        _wg_barrier()

        # Pass 2: parallel LDS atomic scatter into sorted_tok_slot.
        loop2 = scf.ForOp(
            arith.index_cast(idx_ty, tid.ir_value()),
            arith.index_cast(idx_ty, total_pairs.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(256).ir_value()),
            [],
        )
        with ir.InsertionPoint(loop2.body):
            p = fx.Int32(arith.index_cast(i32_ty, loop2.induction_variable))
            e_val = TOPK_IDS[p]
            def _scatter():
                pos = fx.Int32(fllvm.atomic_add(offsets.ptr + e_val, fx.Int32(1), syncscope="workgroup"))
                SORTED_SLOT[pos] = p
            _scf_if(e_val < E, _scatter)
            scf.yield_([])

    @flyc.jit
    def launch(
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        total_pairs: fx.Int32, E: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _align_kernel(TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS, total_pairs, E).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(2048), fx.Int32(160), fx.Stream(None),
        )

    return launch, sample_args


def _emit_gu_dot_rows4(
    xq_d, x_atom, wg_d, wu_d, w_atom,
    XS, XSUM, WSG, WSU,
    n_base, k_step, lane,
    wg_per_row, mode: str,
):
    """Fused 4-row Gate+Up dot: loads x_q ONCE per k_step for 8 weight rows in flight!"""
    assert mode in ("pc_a128", "g32_a128", "g32_a32")
    z = fx.Int32(0)
    m8 = fx.Int32(8)
    zf = fx.Float32(0.0)
    fg = (k_step // fx.Int32(64)) * fx.Int32(64)

    def _step_4(g_i, ag_in, au_in):
        x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2))
        x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2) + fx.Int32(1))
        wg_vs = [_load_vec(w_atom, 4, fx.Int32, wg_d, (n_base + fx.Int32(j)) * k_step + g_i) for j in range_constexpr(4)]
        wu_vs = [_load_vec(w_atom, 4, fx.Int32, wu_d, (n_base + fx.Int32(j)) * k_step + g_i) for j in range_constexpr(4)]
        if const_expr(mode == "pc_a128"):
            ia = g_i >> fx.Int32(2)
            xs = XS[ia]
            xm = ((g_i & fx.Int32(3)) == z).select(m8 * XSUM[ia], z)
            ag_o = [ag_in[j] + _i32_to_f32(_dot_k32(x0, x1, wg_vs[j], z) - xm) * xs for j in range_constexpr(4)]
            au_o = [au_in[j] + _i32_to_f32(_dot_k32(x0, x1, wu_vs[j], z) - xm) * xs for j in range_constexpr(4)]
            return ag_o, au_o
        else:
            ia = (g_i >> fx.Int32(2)) if const_expr(mode == "g32_a128") else g_i
            xs = XS[ia]
            xm = m8 * XSUM[g_i]
            ag_o = []
            au_o = []
            for j in range_constexpr(4):
                wsg_v = _fp16_load_f32(WSG, (n_base + fx.Int32(j)) * wg_per_row + g_i)
                wsu_v = _fp16_load_f32(WSU, (n_base + fx.Int32(j)) * wg_per_row + g_i)
                ag_o.append(ag_in[j] + _i32_to_f32(_dot_k32(x0, x1, wg_vs[j], z) - xm) * (wsg_v * xs))
                au_o.append(au_in[j] + _i32_to_f32(_dot_k32(x0, x1, wu_vs[j], z) - xm) * (wsu_v * xs))
            return ag_o, au_o

    def _main(gb, st):
        g0 = gb + lane
        g1 = g0 + fx.Int32(32)
        ag0, au0 = _step_4(g0, st[:4], st[4:])
        ag1, au1 = _step_4(g1, ag0, au0)
        return ag1 + au1

    res = _scf_for(z, fg, fx.Int32(64), [zf for _ in range_constexpr(8)], _main)

    def _tail(g_i, st):
        ag, au = _step_4(g_i, st[:4], st[4:])
        return ag + au

    rt = _scf_for(fg + lane, k_step, fx.Int32(32), res, _tail)
    outs = []
    for j in range_constexpr(4):
        sg_t = rt[j]
        su_t = rt[j + 4]
        for d in (16, 8, 4, 2, 1):
            sg_t = sg_t + fx.shuffle_xor(sg_t, d, width=32)
            su_t = su_t + fx.shuffle_xor(su_t, d, width=32)
        if const_expr(mode == "pc_a128"):
            sg_t = sg_t * _fp16_load_f32(WSG, n_base + fx.Int32(j))
            su_t = su_t * _fp16_load_f32(WSU, n_base + fx.Int32(j))
        outs.append(_silu(sg_t) * su_t)
    return outs


def _emit_gu_dot_row_ilp2(
    xq_d, x_atom, wg_d, wu_d, w_atom,
    XS, XSUM, WSG, WSU,
    n_idx, k_step, lane,
    wg_per_row, mode: str,
):
    """Fused Gate+Up dot reading x_q ONCE with interleaved wg/wu loads in flight."""
    assert mode in ("pc_a128", "g32_a128", "g32_a32")
    z = fx.Int32(0)
    m8 = fx.Int32(8)
    zf = fx.Float32(0.0)
    fg = (k_step // fx.Int32(64)) * fx.Int32(64)

    def _step_pair(g_i, ag_in, au_in):
        x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2))
        x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2) + fx.Int32(1))
        wg_v = _load_vec(w_atom, 4, fx.Int32, wg_d, n_idx * k_step + g_i)
        wu_v = _load_vec(w_atom, 4, fx.Int32, wu_d, n_idx * k_step + g_i)
        dg = _dot_k32(x0, x1, wg_v, z)
        du = _dot_k32(x0, x1, wu_v, z)
        if const_expr(mode == "pc_a128"):
            ia = g_i >> fx.Int32(2)
            xs = XS[ia]
            xm = ((g_i & fx.Int32(3)) == z).select(m8 * XSUM[ia], z)
            return ag_in + _i32_to_f32(dg - xm) * xs, au_in + _i32_to_f32(du - xm) * xs
        elif const_expr(mode == "g32_a128"):
            ia = g_i >> fx.Int32(2)
            xs = XS[ia]
            xm = m8 * XSUM[g_i]
            wsg_v = _fp16_load_f32(WSG, n_idx * wg_per_row + g_i)
            wsu_v = _fp16_load_f32(WSU, n_idx * wg_per_row + g_i)
            return ag_in + _i32_to_f32(dg - xm) * (wsg_v * xs), au_in + _i32_to_f32(du - xm) * (wsu_v * xs)
        else:
            xs = XS[g_i]
            xm = m8 * XSUM[g_i]
            wsg_v = _fp16_load_f32(WSG, n_idx * wg_per_row + g_i)
            wsu_v = _fp16_load_f32(WSU, n_idx * wg_per_row + g_i)
            return ag_in + _i32_to_f32(dg - xm) * (wsg_v * xs), au_in + _i32_to_f32(du - xm) * (wsu_v * xs)

    def _main(gb, st):
        g0 = gb + lane
        g1 = g0 + fx.Int32(32)
        ag0, au0 = _step_pair(g0, st[0], st[1])
        ag1, au1 = _step_pair(g1, st[2], st[3])
        return [ag0, au0, ag1, au1]

    res = _scf_for(z, fg, fx.Int32(64), [zf, zf, zf, zf], _main)

    def _tail(g_i, st):
        ag, au = _step_pair(g_i, st[0], st[1])
        return [ag, au]

    rt = _scf_for(fg + lane, k_step, fx.Int32(32), [res[0] + res[2], res[1] + res[3]], _tail)
    sg_tot = rt[0]
    su_tot = rt[1]
    for d in (16, 8, 4, 2, 1):
        sg_tot = sg_tot + fx.shuffle_xor(sg_tot, d, width=32)
        su_tot = su_tot + fx.shuffle_xor(su_tot, d, width=32)
    if const_expr(mode == "pc_a128"):
        sg_tot = sg_tot * _fp16_load_f32(WSG, n_idx)
        su_tot = su_tot * _fp16_load_f32(WSU, n_idx)
    return sg_tot, su_tot


def _emit_grouped_gu_tile8(
    XQ, XS, XSUM, WG_D, WU_D, W_ATOM, X_ATOM, WSG_E, WSU_E,
    tok_ids, n_idx, k_step, k_w4, ag_per_row, sg_per_row, wg_per_row, lane, mode: str,
):
    """Loads wg/wu ONCE per k_step and dots against 8 tokens simultaneously in registers."""
    assert mode in ("pc_a128", "g32_a128", "g32_a32")
    z = fx.Int32(0)
    m8 = fx.Int32(8)
    zf = fx.Float32(0.0)
    xq_ts = []
    for t in range_constexpr(8):
        xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + tok_ids[t] * k_w4, fx.make_layout(k_w4, 1)))
        xq_ts.append(fx.logical_divide(xt, fx.make_layout(4, 1)))

    def _body(g_i, st):
        wg_v = _load_vec(W_ATOM, 4, fx.Int32, WG_D, n_idx * k_step + g_i)
        wu_v = _load_vec(W_ATOM, 4, fx.Int32, WU_D, n_idx * k_step + g_i)
        if const_expr(mode != "pc_a128"):
            wsg_v = _fp16_load_f32(WSG_E, n_idx * wg_per_row + g_i)
            wsu_v = _fp16_load_f32(WSU_E, n_idx * wg_per_row + g_i)
        if const_expr(mode == "pc_a128"):
            ia = g_i >> fx.Int32(2)
            is_f = (g_i & fx.Int32(3)) == z
        elif const_expr(mode == "g32_a128"):
            ia = g_i >> fx.Int32(2)
        nxt = []
        for t in range_constexpr(8):
            x0 = _load_vec(X_ATOM, 4, fx.Int32, xq_ts[t], g_i * fx.Int32(2))
            x1 = _load_vec(X_ATOM, 4, fx.Int32, xq_ts[t], g_i * fx.Int32(2) + fx.Int32(1))
            dg = _dot_k32(x0, x1, wg_v, z)
            du = _dot_k32(x0, x1, wu_v, z)
            if const_expr(mode == "pc_a128"):
                xs = XS[tok_ids[t] * ag_per_row + ia]
                xm = is_f.select(m8 * XSUM[tok_ids[t] * sg_per_row + ia], z)
                nxt.append(st[t] + _i32_to_f32(dg - xm) * xs)
                nxt.append(st[t + 8] + _i32_to_f32(du - xm) * xs)
            elif const_expr(mode == "g32_a128"):
                xs = XS[tok_ids[t] * ag_per_row + ia]
                xm = m8 * XSUM[tok_ids[t] * sg_per_row + g_i]
                nxt.append(st[t] + _i32_to_f32(dg - xm) * (wsg_v * xs))
                nxt.append(st[t + 8] + _i32_to_f32(du - xm) * (wsu_v * xs))
            else:
                xs = XS[tok_ids[t] * ag_per_row + g_i]
                xm = m8 * XSUM[tok_ids[t] * sg_per_row + g_i]
                nxt.append(st[t] + _i32_to_f32(dg - xm) * (wsg_v * xs))
                nxt.append(st[t + 8] + _i32_to_f32(du - xm) * (wsu_v * xs))
        # Reorder to [g0..g7, u0..u7]
        return [nxt[2 * t] for t in range_constexpr(8)] + [nxt[2 * t + 1] for t in range_constexpr(8)]

    res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(16)], _body)
    outs = []
    if const_expr(mode == "pc_a128"):
        wsg_n = _fp16_load_f32(WSG_E, n_idx)
        wsu_n = _fp16_load_f32(WSU_E, n_idx)
    for t in range_constexpr(8):
        gv = res[t]
        uv = res[t + 8]
        for d in (16, 8, 4, 2, 1):
            gv = gv + fx.shuffle_xor(gv, d, width=32)
            uv = uv + fx.shuffle_xor(uv, d, width=32)
        if const_expr(mode == "pc_a128"):
            gv = gv * wsg_n
            uv = uv * wsu_n
        outs.append(_silu(gv) * uv)
    return outs


def _emit_grouped_down_tile8(
    XQ, XS, XSUM, WD_D, W_ATOM, X_ATOM, WSD_E,
    pair_ids, n_idx, k_step, k_w4, ag_per_row, sg_per_row, wg_per_row, lane, mode: str,
):
    """Loads wd ONCE per k_step and dots against 8 tokens simultaneously in registers."""
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32")
    z = fx.Int32(0)
    m8 = fx.Int32(8)
    zf = fx.Float32(0.0)
    xq_ts = []
    for t in range_constexpr(8):
        xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + pair_ids[t] * k_w4, fx.make_layout(k_w4, 1)))
        xq_ts.append(fx.logical_divide(xt, fx.make_layout(4, 1)))

    def _body(g_i, st):
        w_v = _load_vec(W_ATOM, 4, fx.Int32, WD_D, n_idx * k_step + g_i)
        if const_expr(mode in ("g32_a128", "g32_a32")):
            ws_v = _fp16_load_f32(WSD_E, n_idx * wg_per_row + g_i)
        if const_expr(mode == "pc_a128"):
            ia = g_i >> fx.Int32(2)
            is_f = (g_i & fx.Int32(3)) == z
        elif const_expr(mode == "g32_a128"):
            ia = g_i >> fx.Int32(2)
        nxt = []
        for t in range_constexpr(8):
            x0 = _load_vec(X_ATOM, 4, fx.Int32, xq_ts[t], g_i * fx.Int32(2))
            x1 = _load_vec(X_ATOM, 4, fx.Int32, xq_ts[t], g_i * fx.Int32(2) + fx.Int32(1))
            if const_expr(mode == "pc_pt"):
                nxt.append(_dot_k32(x0, x1, w_v, st[t]))
            else:
                dv = _dot_k32(x0, x1, w_v, z)
                if const_expr(mode == "pc_a128"):
                    xs = XS[pair_ids[t] * ag_per_row + ia]
                    xm = is_f.select(m8 * XSUM[pair_ids[t] * sg_per_row + ia], z)
                    nxt.append(st[t] + _i32_to_f32(dv - xm) * xs)
                elif const_expr(mode == "g32_a128"):
                    xs = XS[pair_ids[t] * ag_per_row + ia]
                    xm = m8 * XSUM[pair_ids[t] * sg_per_row + g_i]
                    nxt.append(st[t] + _i32_to_f32(dv - xm) * (ws_v * xs))
                else:
                    xs = XS[pair_ids[t] * ag_per_row + g_i]
                    xm = m8 * XSUM[pair_ids[t] * sg_per_row + g_i]
                    nxt.append(st[t] + _i32_to_f32(dv - xm) * (ws_v * xs))
        return nxt

    inits = [z if const_expr(mode == "pc_pt") else zf for _ in range_constexpr(8)]
    res = _scf_for(lane, k_step, fx.Int32(32), inits, _body)
    outs = []
    if const_expr(mode in ("pc_pt", "pc_a128")):
        ws_n = _fp16_load_f32(WSD_E, n_idx)
    for t in range_constexpr(8):
        if const_expr(mode == "pc_pt"):
            tot = _group_sum_i32(res[t], 32)
            outs.append(_i32_to_f32(tot - m8 * XSUM[pair_ids[t]]) * XS[pair_ids[t]] * ws_n)
        else:
            acc = res[t]
            for d in (16, 8, 4, 2, 1):
                acc = acc + fx.shuffle_xor(acc, d, width=32)
            outs.append(acc * ws_n if const_expr(mode == "pc_a128") else acc)
    return outs


def _make_moe_i4_gu_q8_grouped_g32_a128_fast_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 8,
    cache_mod: int = 3,
    rot_block: int = 128,
):
    """Fast grouped g32_a128 Gate+Up+SiLU*Mul -> RWHT-128 -> A8 quant for small M.

    Uses contiguous 512 B wave32 streaming bursts (cache_mod=3), zero K-loop barriers,
    2 KB LDS, and dynamic rem==1 / rem==2 / rem<=4 tiles so low-occupancy experts
    do not pay 8-token dot bloat. Every branch uses 8 FP32 accumulators.
    """
    assert dtype_str == "bf16"
    assert rot_block == 128
    assert warps_per_block >= 8
    tile_n = 128
    block_size = warps_per_block * 32
    rows_per_wave = tile_n // warps_per_block
    assert rows_per_wave * warps_per_block == tile_n
    assert (rows_per_wave % 4) == 0

    @fx.struct
    class MoeGuFastGrpShared:
        vals: fx.Array[fx.Float32, 4 * tile_n]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gu_fastgrp_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
    ):
        blk = fx.block_idx.x
        e_idx = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(MoeGuFastGrpShared).peek()
        lds = smem.vals

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        m8 = fx.Int32(8)
        k_step = K // fx.Int32(32)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        wg_per_row = K // w_g
        ag_per_row = K // a_g
        sg_per_row = K // s_g
        o_w4 = I_DIM // fx.Int32(4)
        o_ag = I_DIM // fx.Int32(128)
        o_sg = I_DIM // fx.Int32(32)
        row_base_cta = blk * fx.Int32(tile_n)

        def _quant_row(pair_idx: fx.Int32, lds_off: fx.Int32):
            kb = lane * fx.Int32(4)
            k_glob = row_base_cta + kb
            vv = (lds.ptr + lds_off + kb).load(fx.Float32x4)
            v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
            v0 = _fmix32_sign_flip(v0, k_glob, rot_seed)
            v1 = _fmix32_sign_flip(v1, k_glob + fx.Int32(1), rot_seed)
            v2 = _fmix32_sign_flip(v2, k_glob + fx.Int32(2), rot_seed)
            v3 = _fmix32_sign_flip(v3, k_glob + fx.Int32(3), rot_seed)
            v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
            la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
            amax = _group_max_f32(la, 8)
            amax = fx.max(amax, fx.shuffle_xor(amax, 8, width=32))
            amax = fx.max(amax, fx.shuffle_xor(amax, 16, width=32))
            sc = amax * fx.Float32(1.0 / 127.0)
            inv_sc = (amax > zf).select(fx.Float32(127.0) / amax, zf)
            q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
            q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
            OXQ[pair_idx * o_w4 + blk * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
            _scf_if(lane == z, lambda: OXS.__setitem__(pair_idx * o_ag + blk, sc))
            gs_8 = _group_sum_i32((q0 + q1) + (q2 + q3), 8)
            _scf_if((lane & fx.Int32(7)) == z, lambda: OXSUM.__setitem__(pair_idx * o_sg + blk * fx.Int32(4) + (lane // fx.Int32(8)), gs_8))

        def _do_expert():
            wg_e = WG + e_idx * I_DIM * k_i4w
            wsg_e = WSG + e_idx * I_DIM * wg_per_row
            wu_e = WU + e_idx * I_DIM * k_i4w
            wsu_e = WSU + e_idx * I_DIM * wg_per_row
            wg_d = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(wg_e, fx.make_layout(I_DIM * k_i4w, 1))), fx.make_layout(4, 1))
            wu_d = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(wu_e, fx.make_layout(I_DIM * k_i4w, 1))), fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            p_beg = EXPERT_OFFSETS[e_idx]
            p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, p_beg.ir_value()),
                arith.index_cast(idx_ty, p_end.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(4).ir_value()),
                [],
            )
            with ir.InsertionPoint(for_op.body):
                base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                rem = p_end - base
                t_cnt = (rem < fx.Int32(4)).select(rem, fx.Int32(4))
                safe_p = SORTED_SLOT[base]

                def _wsum_r(v):
                    for d in (16, 8, 4, 2, 1):
                        v = v + fx.shuffle_xor(v, d, width=32)
                    return v

                def _run_t1():
                    tk0 = safe_p // top_k
                    xq_d = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(XQ + tk0 * k_w4, fx.make_layout(k_w4, 1))), fx.make_layout(4, 1))
                    xs_m = XS + tk0 * ag_per_row
                    xsum_m = XSUM + tk0 * sg_per_row
                    for rb in range_constexpr(0, rows_per_wave, 2):
                        lb = warp * fx.Int32(rows_per_wave) + fx.Int32(rb)
                        nb = row_base_cta + lb
                        def _c2(l_b=lb, n_b=nb):
                            def _body(g_i, st):
                                ia = g_i >> fx.Int32(2)
                                x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2))
                                x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2) + fx.Int32(1))
                                xs = xs_m[ia]
                                xm = m8 * xsum_m[g_i]
                                wgv = [_load_vec(w_atom, 4, fx.Int32, wg_d, (n_b + fx.Int32(r)) * k_step + g_i) for r in range_constexpr(2)]
                                wuv = [_load_vec(w_atom, 4, fx.Int32, wu_d, (n_b + fx.Int32(r)) * k_step + g_i) for r in range_constexpr(2)]
                                wsgv = [_fp16_load_f32(wsg_e, (n_b + fx.Int32(r)) * wg_per_row + g_i) for r in range_constexpr(2)]
                                wsuv = [_fp16_load_f32(wsu_e, (n_b + fx.Int32(r)) * wg_per_row + g_i) for r in range_constexpr(2)]
                                na = list(st)
                                for r in range_constexpr(2):
                                    na[r] = na[r] + _i32_to_f32(_dot_k32(x0, x1, wgv[r], z) - xm) * (wsgv[r] * xs)
                                    na[r + 2] = na[r + 2] + _i32_to_f32(_dot_k32(x0, x1, wuv[r], z) - xm) * (wsuv[r] * xs)
                                return na
                            res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(4)], _body)
                            outs = [_silu(_wsum_r(res[r])) * _wsum_r(res[r + 2]) for r in range_constexpr(2)]
                            def _st():
                                for r in range_constexpr(2):
                                    (lds.ptr + l_b + fx.Int32(r)).store(outs[r].ir_value())
                            _scf_if(lane == z, _st)
                        _scf_if((nb + fx.Int32(1)) < I_DIM, _c2)

                def _run_t2():
                    p1 = SORTED_SLOT[base + fx.Int32(1)]
                    tks = [safe_p // top_k, p1 // top_k]
                    xq_ds = [fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(XQ + tks[t] * k_w4, fx.make_layout(k_w4, 1))), fx.make_layout(4, 1)) for t in range_constexpr(2)]
                    for rb in range_constexpr(0, rows_per_wave, 2):
                        lb = warp * fx.Int32(rows_per_wave) + fx.Int32(rb)
                        nb = row_base_cta + lb
                        def _c2(l_b=lb, n_b=nb):
                            def _body(g_i, st):
                                ia = g_i >> fx.Int32(2)
                                wgv = [_load_vec(w_atom, 4, fx.Int32, wg_d, (n_b + fx.Int32(r)) * k_step + g_i) for r in range_constexpr(2)]
                                wuv = [_load_vec(w_atom, 4, fx.Int32, wu_d, (n_b + fx.Int32(r)) * k_step + g_i) for r in range_constexpr(2)]
                                wsgv = [_fp16_load_f32(wsg_e, (n_b + fx.Int32(r)) * wg_per_row + g_i) for r in range_constexpr(2)]
                                wsuv = [_fp16_load_f32(wsu_e, (n_b + fx.Int32(r)) * wg_per_row + g_i) for r in range_constexpr(2)]
                                na = list(st)
                                for t in range_constexpr(2):
                                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2))
                                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2) + fx.Int32(1))
                                    xs = XS[tks[t] * ag_per_row + ia]
                                    xm = m8 * XSUM[tks[t] * sg_per_row + g_i]
                                    for r in range_constexpr(2):
                                        idx = t * 2 + r
                                        na[idx] = na[idx] + _i32_to_f32(_dot_k32(x0, x1, wgv[r], z) - xm) * (wsgv[r] * xs)
                                        na[idx + 4] = na[idx + 4] + _i32_to_f32(_dot_k32(x0, x1, wuv[r], z) - xm) * (wsuv[r] * xs)
                                return na
                            res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(8)], _body)
                            outs = [_silu(_wsum_r(res[i])) * _wsum_r(res[i + 4]) for i in range_constexpr(4)]
                            def _st():
                                for t in range_constexpr(2):
                                    for r in range_constexpr(2):
                                        (lds.ptr + fx.Int32(t * tile_n) + l_b + fx.Int32(r)).store(outs[t * 2 + r].ir_value())
                            _scf_if(lane == z, _st)
                        _scf_if((nb + fx.Int32(1)) < I_DIM, _c2)

                def _run_t4():
                    pids = [(fx.Int32(t) < t_cnt).select(SORTED_SLOT[base + fx.Int32(t)], safe_p) for t in range_constexpr(4)]
                    tks = [pids[t] // top_k for t in range_constexpr(4)]
                    xq_ds = [fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(XQ + tks[t] * k_w4, fx.make_layout(k_w4, 1))), fx.make_layout(4, 1)) for t in range_constexpr(4)]
                    for ri in range_constexpr(rows_per_wave):
                        ln = warp * fx.Int32(rows_per_wave) + fx.Int32(ri)
                        ni = row_base_cta + ln
                        def _c4t(l_n=ln, n_i=ni):
                            def _body(g_i, st):
                                ia = g_i >> fx.Int32(2)
                                wgv = _load_vec(w_atom, 4, fx.Int32, wg_d, n_i * k_step + g_i)
                                wuv = _load_vec(w_atom, 4, fx.Int32, wu_d, n_i * k_step + g_i)
                                wsgv = _fp16_load_f32(wsg_e, n_i * wg_per_row + g_i)
                                wsuv = _fp16_load_f32(wsu_e, n_i * wg_per_row + g_i)
                                na = list(st)
                                for t in range_constexpr(4):
                                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2))
                                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2) + fx.Int32(1))
                                    xs = XS[tks[t] * ag_per_row + ia]
                                    xm = m8 * XSUM[tks[t] * sg_per_row + g_i]
                                    na[t] = na[t] + _i32_to_f32(_dot_k32(x0, x1, wgv, z) - xm) * (wsgv * xs)
                                    na[t + 4] = na[t + 4] + _i32_to_f32(_dot_k32(x0, x1, wuv, z) - xm) * (wsuv * xs)
                                return na
                            res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(8)], _body)
                            outs = [_silu(_wsum_r(res[t])) * _wsum_r(res[t + 4]) for t in range_constexpr(4)]
                            def _st():
                                for t in range_constexpr(4):
                                    (lds.ptr + fx.Int32(t * tile_n) + l_n).store(outs[t].ir_value())
                            _scf_if(lane == z, _st)
                        _scf_if(ni < I_DIM, _c4t)

                if_r1 = scf.IfOp((t_cnt == fx.Int32(1)).ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_r1.then_block):
                    _run_t1()
                    scf.yield_([])
                with ir.InsertionPoint(if_r1.else_block):
                    if_r2 = scf.IfOp((t_cnt == fx.Int32(2)).ir_value(), [], has_else=True)
                    with ir.InsertionPoint(if_r2.then_block):
                        _run_t2()
                        scf.yield_([])
                    with ir.InsertionPoint(if_r2.else_block):
                        _run_t4()
                        scf.yield_([])
                    scf.yield_([])
                _wg_barrier()
                _scf_if(warp < t_cnt, lambda: _quant_row(SORTED_SLOT[base + warp], warp * fx.Int32(tile_n)))
                _wg_barrier()
                scf.yield_([])

        _scf_if(e_idx < E, _do_expert)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        M: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _gu_fastgrp_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WG, WSG, WU, WSU, OXQ, OXS, OXSUM,
            E, I_DIM, K, top_k, w_g, a_g, s_g, rot_seed,
        ).launch(grid=(I_DIM // fx.Int32(tile_n), E, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(9), fx.Int32(32), fx.Int32(1792), fx.Int32(2048), fx.Int32(4),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def _make_moe_i4_down_grouped_g32_a128_fast_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 4,
    cache_mod: int = 3,
):
    """Fast grouped g32_a128 down projection for small M: 0 LDS, 0 barriers, cache_mod=3."""
    assert dtype_str == "bf16"
    assert warps_per_block >= 1 and rows_per_warp >= 1 and (rows_per_warp % 4) == 0
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rows_per_warp

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _down_fastgrp_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        e_idx = fx.block_idx.y
        n_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp)
        if n_base < H_DIM:
            z = fx.Int32(0)
            zf = fx.Float32(0.0)
            m8 = fx.Int32(8)
            k_step = K // fx.Int32(32)
            k_w4 = K // fx.Int32(4)
            k_i4w = K // fx.Int32(8)
            wg_per_row = K // w_g
            ag_per_row = K // a_g
            sg_per_row = K // s_g
            h_max = H_DIM - fx.Int32(1)
            wd_e = WD + e_idx * H_DIM * k_i4w
            wsd_e = WSD + e_idx * H_DIM * wg_per_row
            w_d = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(wd_e, fx.make_layout(H_DIM * k_i4w, 1))), fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            p_beg = EXPERT_OFFSETS[e_idx]
            p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, p_beg.ir_value()),
                arith.index_cast(idx_ty, p_end.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(4).ir_value()),
                [],
            )
            with ir.InsertionPoint(for_op.body):
                base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                rem = p_end - base
                t_cnt = (rem < fx.Int32(4)).select(rem, fx.Int32(4))
                safe_p = SORTED_SLOT[base]

                def _wsum_r(v):
                    for d in (16, 8, 4, 2, 1):
                        v = v + fx.shuffle_xor(v, d, width=32)
                    return v

                def _run_t1():
                    xq_d = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(XQ + safe_p * k_w4, fx.make_layout(k_w4, 1))), fx.make_layout(4, 1))
                    for rb in range_constexpr(0, rows_per_warp, 4):
                        nb = n_base + fx.Int32(rb)
                        nrs = [fx.min(nb + fx.Int32(r), h_max) for r in range_constexpr(4)]
                        def _body(g_i, st):
                            ia = g_i >> fx.Int32(2)
                            x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2))
                            x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g_i * fx.Int32(2) + fx.Int32(1))
                            xs = XS[safe_p * ag_per_row + ia]
                            xm = m8 * XSUM[safe_p * sg_per_row + g_i]
                            wvs = [_load_vec(w_atom, 4, fx.Int32, w_d, nrs[r] * k_step + g_i) for r in range_constexpr(4)]
                            wsvs = [_fp16_load_f32(wsd_e, nrs[r] * wg_per_row + g_i) for r in range_constexpr(4)]
                            return [st[r] + _i32_to_f32(_dot_k32(x0, x1, wvs[r], z) - xm) * (wsvs[r] * xs) for r in range_constexpr(4)]
                        res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(4)], _body)
                        outs = [_wsum_r(res[r]) for r in range_constexpr(4)]
                        def _st():
                            for r in range_constexpr(4):
                                nr = nb + fx.Int32(r)
                                _scf_if(nr < H_DIM, lambda n_v=nr, o_v=outs[r]: Y.__setitem__(safe_p * H_DIM + n_v, o_v.to(fx.BFloat16)))
                        _scf_if(lane == z, _st)

                def _run_t2():
                    pids = [safe_p, SORTED_SLOT[base + fx.Int32(1)]]
                    xq_ds = [fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(XQ + pids[t] * k_w4, fx.make_layout(k_w4, 1))), fx.make_layout(4, 1)) for t in range_constexpr(2)]
                    for rb in range_constexpr(0, rows_per_warp, 2):
                        nb = n_base + fx.Int32(rb)
                        nrs = [fx.min(nb + fx.Int32(r), h_max) for r in range_constexpr(2)]
                        def _body(g_i, st):
                            ia = g_i >> fx.Int32(2)
                            wvs = [_load_vec(w_atom, 4, fx.Int32, w_d, nrs[r] * k_step + g_i) for r in range_constexpr(2)]
                            wsvs = [_fp16_load_f32(wsd_e, nrs[r] * wg_per_row + g_i) for r in range_constexpr(2)]
                            na = list(st)
                            for t in range_constexpr(2):
                                x0 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2))
                                x1 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2) + fx.Int32(1))
                                xs = XS[pids[t] * ag_per_row + ia]
                                xm = m8 * XSUM[pids[t] * sg_per_row + g_i]
                                for r in range_constexpr(2):
                                    idx = t * 2 + r
                                    na[idx] = na[idx] + _i32_to_f32(_dot_k32(x0, x1, wvs[r], z) - xm) * (wsvs[r] * xs)
                            return na
                        res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(4)], _body)
                        outs = [_wsum_r(res[i]) for i in range_constexpr(4)]
                        def _st():
                            for t in range_constexpr(2):
                                for r in range_constexpr(2):
                                    nr = nb + fx.Int32(r)
                                    _scf_if(nr < H_DIM, lambda pt=pids[t], n_v=nr, o_v=outs[t * 2 + r]: Y.__setitem__(pt * H_DIM + n_v, o_v.to(fx.BFloat16)))
                        _scf_if(lane == z, _st)

                def _run_t4():
                    pids = [(fx.Int32(t) < t_cnt).select(SORTED_SLOT[base + fx.Int32(t)], safe_p) for t in range_constexpr(4)]
                    xq_ds = [fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(XQ + pids[t] * k_w4, fx.make_layout(k_w4, 1))), fx.make_layout(4, 1)) for t in range_constexpr(4)]
                    for ri in range_constexpr(rows_per_warp):
                        nr = n_base + fx.Int32(ri)
                        def _do_r(n_v=nr):
                            def _body(g_i, st):
                                ia = g_i >> fx.Int32(2)
                                wv = _load_vec(w_atom, 4, fx.Int32, w_d, n_v * k_step + g_i)
                                wsv = _fp16_load_f32(wsd_e, n_v * wg_per_row + g_i)
                                na = list(st)
                                for t in range_constexpr(4):
                                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2))
                                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2) + fx.Int32(1))
                                    xs = XS[pids[t] * ag_per_row + ia]
                                    xm = m8 * XSUM[pids[t] * sg_per_row + g_i]
                                    na[t] = na[t] + _i32_to_f32(_dot_k32(x0, x1, wv, z) - xm) * (wsv * xs)
                                return na
                            res = _scf_for(lane, k_step, fx.Int32(32), [zf for _ in range_constexpr(4)], _body)
                            outs = [_wsum_r(res[t]) for t in range_constexpr(4)]
                            def _st():
                                for t in range_constexpr(4):
                                    _scf_if(fx.Int32(t) < t_cnt, lambda pt=pids[t], o_v=outs[t]: Y.__setitem__(pt * H_DIM + n_v, o_v.to(fx.BFloat16)))
                            _scf_if(lane == z, _st)
                        _scf_if(nr < H_DIM, _do_r)

                if_r1 = scf.IfOp((t_cnt == fx.Int32(1)).ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_r1.then_block):
                    _run_t1()
                    scf.yield_([])
                with ir.InsertionPoint(if_r1.else_block):
                    if_r2 = scf.IfOp((t_cnt == fx.Int32(2)).ir_value(), [], has_else=True)
                    with ir.InsertionPoint(if_r2.then_block):
                        _run_t2()
                        scf.yield_([])
                    with ir.InsertionPoint(if_r2.else_block):
                        _run_t4()
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _down_fastgrp_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WD, WSD, Y, E, H_DIM, K, w_g, a_g, s_g,
        ).launch(grid=(gx, E, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(9), fx.Int32(32), fx.Int32(2048), fx.Int32(1792), fx.Int32(4),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_i4_w4a8_gu_silu_q8_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 8,
    cache_mod: int = 3,
    mode: str = "g32_a128",
    rot_block: int = 128,
    grouped: bool = False,
):
    """Stacked MoE INT4 W4A8 Gate+Up+SiLU*Mul -> optional RWHT-128 -> A8 quant.

    Direct mode (`grouped=False`): interleaved Gate+Up loads, single x_q load.
    Grouped mode (`grouped=True`): T_TILE=8 register-tiled weight reuse + 8-warp parallel quant.
    """
    assert dtype_str == "bf16"
    assert mode in ("g32_a128", "g32_a32", "pc_a128")
    if grouped and mode == "g32_a128" and rot_block == 128:
        return _make_moe_i4_gu_q8_grouped_g32_a128_fast_launcher(
            dtype_str=dtype_str,
            warps_per_block=warps_per_block,
            cache_mod=cache_mod,
            rot_block=rot_block,
        )
    tile_n = 32 if (mode == "g32_a32" and rot_block == 0) else 128
    act_g = 32 if mode == "g32_a32" else 128
    block_size = warps_per_block * 32
    rows_per_wave = tile_n // warps_per_block
    assert rows_per_wave * warps_per_block == tile_n
    t_cap = 8 if grouped else 1
    assert (not grouped) or (warps_per_block >= 8)

    @fx.struct
    class MoeGuQ8Shared:
        vals: fx.Array[fx.Float32, t_cap * tile_n]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_gu_q8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
    ):
        blk = fx.block_idx.x
        by = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(MoeGuQ8Shared).peek()
        lds = smem.vals

        k_step = K // fx.Int32(32)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        wg_per_row = K // w_g
        ag_per_row = K // a_g
        sg_per_row = K // s_g

        o_w4 = I_DIM // fx.Int32(4)
        o_ag = I_DIM // fx.Int32(act_g)
        o_sg = I_DIM // (fx.Int32(128) if const_expr(mode == "pc_a128") else fx.Int32(32))

        e_idx = by if const_expr(grouped) else TOPK_IDS[by]

        def _quant_row(pair_idx: fx.Int32, lds_off: fx.Int32, row_base_cta: fx.Int32):
            if const_expr(tile_n == 128):
                kb = lane * fx.Int32(4)
                k_glob = row_base_cta + kb
                vv = (lds.ptr + lds_off + kb).load(fx.Float32x4)
                v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                if const_expr(rot_block == 128):
                    v0 = _fmix32_sign_flip(v0, k_glob, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_glob + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_glob + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_glob + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                amax_8 = _group_max_f32(la, 8)
                amax_32 = fx.max(amax_8, fx.shuffle_xor(amax_8, 8, width=32))
                amax_32 = fx.max(amax_32, fx.shuffle_xor(amax_32, 16, width=32))
                amax = amax_8 if const_expr(act_g == 32) else amax_32
                zf = fx.Float32(0.0)
                sc = amax * fx.Float32(1.0 / 127.0)
                inv_sc = (amax > zf).select(fx.Float32(127.0) / amax, zf)
                q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                OXQ[pair_idx * o_w4 + blk * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                if const_expr(act_g == 32):
                    _scf_if((lane & fx.Int32(7)) == fx.Int32(0), lambda: OXS.__setitem__(pair_idx * o_ag + blk * fx.Int32(4) + (lane // fx.Int32(8)), sc))
                else:
                    _scf_if(lane == fx.Int32(0), lambda: OXS.__setitem__(pair_idx * o_ag + blk, sc))
                ls = (q0 + q1) + (q2 + q3)
                gs_8 = _group_sum_i32(ls, 8)
                if const_expr(mode == "pc_a128"):
                    gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                    gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                    _scf_if(lane == fx.Int32(0), lambda: OXSUM.__setitem__(pair_idx * o_sg + blk, gs_32))
                else:
                    _scf_if((lane & fx.Int32(7)) == fx.Int32(0), lambda: OXSUM.__setitem__(pair_idx * o_sg + blk * fx.Int32(4) + (lane // fx.Int32(8)), gs_8))
            else:
                def _q32_lanes():
                    kb = lane * fx.Int32(4)
                    vv = (lds.ptr + lds_off + kb).load(fx.Float32x4)
                    v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                    la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                    amax = _group_max_f32(la, 8)
                    zf = fx.Float32(0.0)
                    sc = amax * fx.Float32(1.0 / 127.0)
                    inv_sc = (amax > zf).select(fx.Float32(127.0) / amax, zf)
                    q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                    q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                    OXQ[pair_idx * o_w4 + blk * fx.Int32(8) + lane] = _pack_4_i8(q0, q1, q2, q3)
                    gs = _group_sum_i32((q0 + q1) + (q2 + q3), 8)
                    def _w32():
                        OXS[pair_idx * o_ag + blk] = sc
                        OXSUM[pair_idx * o_sg + blk] = gs
                    _scf_if(lane == fx.Int32(0), _w32)
                _scf_if(lane < fx.Int32(8), _q32_lanes)

        def _do_gu_expert():
            wg_e = WG + e_idx * I_DIM * k_i4w
            wsg_e = WSG + e_idx * I_DIM * wg_per_row
            wu_e = WU + e_idx * I_DIM * k_i4w
            wsu_e = WSU + e_idx * I_DIM * wg_per_row
            wg_t = fx.rocdl.make_buffer_tensor(fx.make_view(wg_e, fx.make_layout(I_DIM * k_i4w, 1)))
            wg_d = fx.logical_divide(wg_t, fx.make_layout(4, 1))
            wu_t = fx.rocdl.make_buffer_tensor(fx.make_view(wu_e, fx.make_layout(I_DIM * k_i4w, 1)))
            wu_d = fx.logical_divide(wu_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            row_base_cta = blk * fx.Int32(tile_n)

            if const_expr(grouped):
                p_beg = EXPERT_OFFSETS[e_idx]
                p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
                idx_ty = ir.IndexType.get()
                i32_ty = ir.IntegerType.get_signless(32)
                for_op = scf.ForOp(
                    arith.index_cast(idx_ty, p_beg.ir_value()),
                    arith.index_cast(idx_ty, p_end.ir_value()),
                    arith.index_cast(idx_ty, fx.Int32(8).ir_value()),
                    [],
                )
                with ir.InsertionPoint(for_op.body):
                    base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                    rem = p_end - base
                    t_cnt = (rem < fx.Int32(8)).select(rem, fx.Int32(8))
                    safe_base = SORTED_SLOT[base]
                    pair_ids = [
                        (fx.Int32(t) < t_cnt).select(SORTED_SLOT[base + fx.Int32(t)], safe_base)
                        for t in range_constexpr(8)
                    ]
                    tok_ids = [pair_ids[t] // top_k for t in range_constexpr(8)]
                    for ri in range_constexpr(rows_per_wave):
                        local_n = warp * fx.Int32(rows_per_wave) + fx.Int32(ri)
                        n_idx = row_base_cta + local_n
                        def _comp8():
                            vals_t = _emit_grouped_gu_tile8(
                                XQ, XS, XSUM, wg_d, wu_d, w_atom, x_atom, wsg_e, wsu_e,
                                tok_ids, n_idx, k_step, k_w4, ag_per_row, sg_per_row, wg_per_row, lane, mode,
                            )
                            def _st8():
                                for t in range_constexpr(8):
                                    (lds.ptr + fx.Int32(t * tile_n) + local_n).store(vals_t[t].ir_value())
                            _scf_if(lane == fx.Int32(0), _st8)
                        _scf_if(n_idx < I_DIM, _comp8)
                    _wg_barrier()
                    _scf_if(warp < t_cnt, lambda: _quant_row(SORTED_SLOT[base + warp], warp * fx.Int32(tile_n), row_base_cta))
                    _wg_barrier()
                    scf.yield_([])
            else:
                pair_idx = by
                tok_m = pair_idx // top_k
                xq_m = XQ + tok_m * k_w4
                xs_m = XS + tok_m * ag_per_row
                xsum_m = XSUM + tok_m * sg_per_row
                xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(xq_m, fx.make_layout(k_w4, 1)))
                xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
                if const_expr((rows_per_wave % 4) == 0):
                    for rb in range_constexpr(0, rows_per_wave, 4):
                        local_b = warp * fx.Int32(rows_per_wave) + fx.Int32(rb)
                        n_b = row_base_cta + local_b
                        def _comp4(lb=local_b, nb=n_b):
                            vals4 = _emit_gu_dot_rows4(
                                xq_d, x_atom, wg_d, wu_d, w_atom, xs_m, xsum_m, wsg_e, wsu_e,
                                nb, k_step, lane, wg_per_row, mode,
                            )
                            def _st4():
                                for j in range_constexpr(4):
                                    (lds.ptr + lb + fx.Int32(j)).store(vals4[j].ir_value())
                            _scf_if(lane == fx.Int32(0), _st4)
                        _scf_if((n_b + fx.Int32(3)) < I_DIM, _comp4)
                else:
                    for ri in range_constexpr(rows_per_wave):
                        local_n = warp * fx.Int32(rows_per_wave) + fx.Int32(ri)
                        n_idx = row_base_cta + local_n
                        def _comp_row(ln=local_n, ni=n_idx):
                            gv, uv = _emit_gu_dot_row_ilp2(
                                xq_d, x_atom, wg_d, wu_d, w_atom, xs_m, xsum_m, wsg_e, wsu_e,
                                ni, k_step, lane, wg_per_row, mode,
                            )
                            _scf_if(lane == fx.Int32(0), lambda: (lds.ptr + ln).store((_silu(gv) * uv).ir_value()))
                        _scf_if(n_idx < I_DIM, _comp_row)
                _wg_barrier()
                _scf_if(warp == fx.Int32(0), lambda: _quant_row(pair_idx, fx.Int32(0), row_base_cta))

        _scf_if(e_idx < E, _do_gu_expert)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        M: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gy = E if const_expr(grouped) else (M * top_k)
        _moe_gu_q8_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WG, WSG, WU, WSU, OXQ, OXS, OXSUM,
            E, I_DIM, K, top_k, w_g, a_g, s_g, rot_seed,
        ).launch(grid=(I_DIM // fx.Int32(tile_n), gy, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1), fx.Int32(160), fx.Int32(512), fx.Int32(2048), fx.Int32(16),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def _make_moe_i4_down_grouped_pc_a128_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    cache_mod: int = 3,
    pair_tile: int = 2,
):
    """Fast grouped PC-A128 down projection for small expert token counts.

    Two 16-lane subwarps per warp keep all 32 lanes active for K=512. Each
    compile-time pair_tile processes up to pair_tile sorted pairs per weight
    pass, reusing each weight vector across all rows/pairs in registers.
    """
    assert dtype_str == "bf16"
    assert warps_per_block >= 1 and rows_per_warp >= 1
    assert pair_tile in (1, 2, 4, 8)
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * 2 * rows_per_warp

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_down_grp_pc_a128_fast_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        sub = lane // fx.Int32(16)
        sl = lane % fx.Int32(16)
        e_idx = fx.block_idx.y
        row_base = (fx.block_idx.x * fx.Int32(rows_per_cta)
                    + warp * fx.Int32(2 * rows_per_warp)
                    + sub * fx.Int32(rows_per_warp))

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        m8 = fx.Int32(8)
        k_step = K // fx.Int32(32)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        ag_per_row = K // a_g
        sg_per_row = K // s_g
        wg_per_row = K // w_g

        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]

        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(pair_tile).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            pids = []
            has = []
            for t in range_constexpr(pair_tile):
                ht = rem > fx.Int32(t)
                idx_t = ht.select(base + fx.Int32(t), base)
                pids.append(SORTED_SLOT[idx_t])
                has.append(ht)

            wd_e = WD + e_idx * H_DIM * k_i4w
            wsd_e = WSD + e_idx * H_DIM * wg_per_row
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(wd_e, fx.make_layout(H_DIM * k_i4w, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

            xq_ds = []
            xs_ms = []
            xsum_ms = []
            for p in pids:
                xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + p * k_w4, fx.make_layout(k_w4, 1)))
                xq_ds.append(fx.logical_divide(xt, fx.make_layout(4, 1)))
                xs_ms.append(XS + p * ag_per_row)
                xsum_ms.append(XSUM + p * sg_per_row)

            def _g_body(g_i, st):
                ia = g_i >> fx.Int32(2)
                is_f = (g_i & fx.Int32(3)) == z
                x0s = []
                x1s = []
                xss = []
                xms = []
                for t in range_constexpr(pair_tile):
                    x0s.append(_load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2)))
                    x1s.append(_load_vec(x_atom, 4, fx.Int32, xq_ds[t], g_i * fx.Int32(2) + fx.Int32(1)))
                    xss.append(xs_ms[t][ia])
                    xms.append(is_f.select(m8 * xsum_ms[t][ia], z))
                na = list(st)
                for ri in range_constexpr(rows_per_warp):
                    nr = fx.min(row_base + fx.Int32(ri), H_DIM - fx.Int32(1))
                    wv = _load_vec(w_atom, 4, fx.Int32, w_d, nr * k_step + g_i)
                    for t in range_constexpr(pair_tile):
                        dt = _dot_k32(x0s[t], x1s[t], wv, z)
                        idx_s = t * rows_per_warp + ri
                        na[idx_s] = na[idx_s] + _i32_to_f32(dt - xms[t]) * xss[t]
                return na

            res = _scf_for(sl, k_step, fx.Int32(16),
                           [zf for _ in range_constexpr(pair_tile * rows_per_warp)], _g_body)

            def _sub_sum(v):
                for d in (8, 4, 2, 1):
                    v = v + fx.shuffle_xor(v, d, width=32)
                return v

            for ri in range_constexpr(rows_per_warp):
                nr = row_base + fx.Int32(ri)
                ws_v = _fp16_load_f32(wsd_e, fx.min(nr, H_DIM - fx.Int32(1)) * wg_per_row)
                for t in range_constexpr(pair_tile):
                    val = _sub_sum(res[t * rows_per_warp + ri]) * ws_v
                    def _st(pid=pids[t], n_val=nr, v_val=val):
                        Y[pid * H_DIM + n_val] = v_val.to(fx.BFloat16)
                    _scf_if((nr < H_DIM) & (sl == z) & has[t], _st)
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _moe_down_grp_pc_a128_fast_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WD, WSD, Y, E, H_DIM, K, w_g, a_g, s_g,
        ).launch(grid=(gx, E, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(8), fx.Int32(160), fx.Int32(2048), fx.Int32(512), fx.Int32(16),
            fx.Int32(512), fx.Int32(128), fx.Int32(128), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_i4_w4a8_down_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    cache_mod: int = 3,
    mode: str = "g32_a128",
    grouped: bool = False,
    pair_tile: int = 2,
):
    """Stacked MoE INT4 W4A8 Down projection: [M*K, I/4] x [E, H, I] -> [M*K, H] BF16."""
    assert dtype_str == "bf16"
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32")
    if grouped and mode == "pc_a128":
        return _make_moe_i4_down_grouped_pc_a128_launcher(
            dtype_str=dtype_str,
            warps_per_block=warps_per_block,
            rows_per_warp=rows_per_warp,
            cache_mod=cache_mod,
            pair_tile=pair_tile,
        )
    if grouped and mode == "g32_a128":
        return _make_moe_i4_down_grouped_g32_a128_fast_launcher(
            dtype_str=dtype_str,
            warps_per_block=warps_per_block,
            rows_per_warp=rows_per_warp,
            cache_mod=cache_mod,
        )
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_down_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp)
        by = fx.block_idx.y
        if n_base < H_DIM:
            e_idx = by if const_expr(grouped) else TOPK_IDS[by]

            def _do_down_expert():
                k_step = K // fx.Int32(32)
                k_w4 = K // fx.Int32(4)
                k_i4w = K // fx.Int32(8)
                wg_per_row = K // w_g
                ag_per_row = K // a_g
                sg_per_row = K // s_g
                w_div = w_g // fx.Int32(32)
                a_div = a_g // fx.Int32(32)
                s_div = s_g // fx.Int32(32)

                wd_e = WD + e_idx * H_DIM * k_i4w
                wsd_e = WSD + e_idx * H_DIM * wg_per_row
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(wd_e, fx.make_layout(H_DIM * k_i4w, 1)))
                w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

                def _run_pair(pair_idx: fx.Int32):
                    xq_m = XQ + pair_idx * k_w4
                    xs_m = XS + pair_idx * ag_per_row
                    xsum_m = XSUM + pair_idx * sg_per_row
                    xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(xq_m, fx.make_layout(k_w4, 1)))
                    xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
                    vals = _emit_dot_row_ilp2(
                        xq_d, x_atom, w_d, w_atom, xs_m, xsum_m, wsd_e,
                        n_base, rows_per_warp, k_step, lane,
                        w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                    )

                    def _store_y():
                        for ri in range_constexpr(rows_per_warp):
                            ni = n_base + fx.Int32(ri)
                            def _ws():
                                Y[pair_idx * H_DIM + ni] = vals[ri].to(fx.BFloat16)
                            _scf_if(ni < H_DIM, _ws)

                    _scf_if(lane == fx.Int32(0), _store_y)

                if const_expr(grouped):
                    p_beg = EXPERT_OFFSETS[e_idx]
                    p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
                    idx_ty = ir.IndexType.get()
                    i32_ty = ir.IntegerType.get_signless(32)
                    for_op = scf.ForOp(
                        arith.index_cast(idx_ty, p_beg.ir_value()),
                        arith.index_cast(idx_ty, p_end.ir_value()),
                        arith.index_cast(idx_ty, fx.Int32(8).ir_value()),
                        [],
                    )
                    with ir.InsertionPoint(for_op.body):
                        base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                        rem = p_end - base
                        t_cnt = (rem < fx.Int32(8)).select(rem, fx.Int32(8))
                        safe_base = SORTED_SLOT[base]
                        pair_ids = [
                            (fx.Int32(t) < t_cnt).select(SORTED_SLOT[base + fx.Int32(t)], safe_base)
                            for t in range_constexpr(8)
                        ]
                        for ri in range_constexpr(rows_per_warp):
                            ni = n_base + fx.Int32(ri)
                            def _do_row8():
                                outs = _emit_grouped_down_tile8(
                                    XQ, XS, XSUM, w_d, w_atom, x_atom, wsd_e,
                                    pair_ids, ni, k_step, k_w4, ag_per_row, sg_per_row, wg_per_row, lane, mode,
                                )
                                def _st_row8():
                                    for t in range_constexpr(8):
                                        def _st_t(pt=pair_ids[t], ov=outs[t]):
                                            Y[pt * H_DIM + ni] = ov.to(fx.BFloat16)
                                        _scf_if(fx.Int32(t) < t_cnt, _st_t)
                                _scf_if(lane == fx.Int32(0), _st_row8)
                            _scf_if(ni < H_DIM, _do_row8)
                        scf.yield_([])
                else:
                    _run_pair(by)

            _scf_if(e_idx < E, _do_down_expert)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rpb = fx.Int32(warps_per_block * rows_per_warp)
        gx = (H_DIM + rpb - fx.Int32(1)) // rpb
        gy = E if const_expr(grouped) else (M * top_k)
        _moe_down_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WD, WSD, Y, E, H_DIM, K, w_g, a_g, s_g,
        ).launch(grid=(gx, gy, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(160), fx.Int32(2048), fx.Int32(512), fx.Int32(16),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_i4_down_reduce_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    cache_mod: int = 2,
):
    """Fused M=1 g32_a128 MoE down projection + top-k weighted reduction.

    Computes y[0, h] = sum_k w[k] * down(expert(ids[k]), xq[k])[h] directly with
    16-lane subwarps (two output rows per warp keep all 32 lanes active for K=512).
    """
    assert dtype_str == "bf16"
    assert rows_per_warp == 1
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * 2

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_down_reduce_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, TOPK_W: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        sub = lane // fx.Int32(16)
        sl = lane % fx.Int32(16)
        row = fx.block_idx.x * fx.Int32(rows_per_cta) + warp * fx.Int32(2) + sub
        row_safe = fx.min(row, H_DIM - fx.Int32(1))

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        m8 = fx.Int32(8)
        k_step = K // fx.Int32(32)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        ag_per_row = K // a_g
        sg_per_row = K // s_g

        xq_d = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(top_k * k_w4, 1))),
            fx.make_layout(4, 1),
        )
        wd_d = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(fx.make_view(WD, fx.make_layout(E * H_DIM * k_i4w, 1))),
            fx.make_layout(4, 1),
        )
        x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

        def _pair_body(k_i, st):
            a0 = st[0]
            has1 = (k_i + fx.Int32(1)) < top_k
            k1 = has1.select(k_i + fx.Int32(1), k_i)
            e0 = TOPK_IDS[k_i]
            e1 = TOPK_IDS[k1]
            rw0 = TOPK_W[k_i]
            rw1 = has1.select(TOPK_W[k1], zf)
            w_row0 = (e0 * H_DIM + row_safe) * k_step
            w_row1 = (e1 * H_DIM + row_safe) * k_step

            def _chunk_body(g_i, st2):
                a = st2[0]
                xb0 = k_i * (k_step * fx.Int32(2))
                xb1 = k1 * (k_step * fx.Int32(2))
                g2 = g_i * fx.Int32(2)
                x00 = _load_vec(x_atom, 4, fx.Int32, xq_d, xb0 + g2)
                x01 = _load_vec(x_atom, 4, fx.Int32, xq_d, xb0 + g2 + fx.Int32(1))
                x10 = _load_vec(x_atom, 4, fx.Int32, xq_d, xb1 + g2)
                x11 = _load_vec(x_atom, 4, fx.Int32, xq_d, xb1 + g2 + fx.Int32(1))
                w0 = _load_vec(w_atom, 4, fx.Int32, wd_d, w_row0 + g_i)
                w1 = _load_vec(w_atom, 4, fx.Int32, wd_d, w_row1 + g_i)
                d0 = _dot_k32(x00, x01, w0, z)
                d1 = _dot_k32(x10, x11, w1, z)
                ws0 = _fp16_load_f32(WSD, w_row0 + g_i)
                ws1 = _fp16_load_f32(WSD, w_row1 + g_i)
                ia = g_i >> fx.Int32(2)
                xs0 = XS[k_i * ag_per_row + ia]
                xs1 = XS[k1 * ag_per_row + ia]
                xm0 = m8 * XSUM[k_i * sg_per_row + g_i]
                xm1 = m8 * XSUM[k1 * sg_per_row + g_i]
                return [
                    a + _i32_to_f32(d0 - xm0) * (ws0 * xs0) * rw0
                      + _i32_to_f32(d1 - xm1) * (ws1 * xs1) * rw1
                ]

            acc2 = _scf_for(sl, k_step, fx.Int32(16), [a0], _chunk_body)
            return [acc2[0]]

        acc = _scf_for(z, top_k, fx.Int32(2), [zf], _pair_body)[0]
        for d in (8, 4, 2, 1):
            acc = acc + fx.shuffle_xor(acc, d, width=32)

        def _store():
            Y[row] = acc.to(fx.BFloat16)

        _scf_if((row < H_DIM) & (sl == z), _store)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, TOPK_W: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H_DIM + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _moe_down_reduce_kernel(
            XQ, XS, XSUM, TOPK_IDS, TOPK_W, WD, WSD, Y,
            E, H_DIM, K, top_k, w_g, a_g, s_g,
        ).launch(grid=(gx, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(160), fx.Int32(2048), fx.Int32(512), fx.Int32(16),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_i4_w4a8_gu_silu_q8_wmma_launcher(
    dtype_str: str = "bf16",
    mode: str = "pc_a128",
    rot_block: int = 128,
    cache_mod: int = 0,
):
    """Grouped MoE INT4 W4A8 Gate+Up+SiLU*Mul -> RWHT-128 -> A8 quant using gfx1201 WMMA.

    Tile: BM=16, BN=128 (8 waves x 16 cols), BK=128 (4 x k_g32, coalesced 64 B/row weight loads).
    Requires K % 128 == 0 and I_DIM % 128 == 0.
    """
    assert dtype_str == "bf16"
    assert mode in ("pc_a128", "g32_a128")
    assert rot_block == 128
    BM = 16
    BN = 128
    BK_W4 = 32
    BK_I4W = 16
    A_STRIDE = 36
    B_STRIDE = 20
    N_THR = 256

    @fx.struct
    class MoeGuWmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        bg_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        bu_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        vals_lds: fx.Array[fx.Float32, BM * BN, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]
        pair_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel
    def _moe_gu_wmma_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
    ):
        blk = fx.block_idx.x
        e_idx = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        smem = fx.SharedAllocator().allocate(MoeGuWmmaShared).peek()
        a_lds = smem.a_lds
        bg_lds = smem.bg_lds
        bu_lds = smem.bu_lds
        vals_lds = smem.vals_lds
        tok_lds = smem.tok_lds
        pair_lds = smem.pair_lds

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        m8 = fx.Int32(8)
        mask = fx.Int32(_NIBBLE_MASK)
        zero_f32x8 = fx.Vector.from_elements([zf] * 8, fx.Float32)
        zero_i32x8 = fx.Vector.from_elements([z] * 8, fx.Int32)

        k_bk = K // fx.Int32(128)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        wg_per_row = K // w_g
        ag_per_row = K // a_g
        sg_per_row = K // s_g
        o_w4 = I_DIM // fx.Int32(4)
        o_ag = I_DIM // fx.Int32(128)
        o_sg = I_DIM // (fx.Int32(128) if const_expr(mode == "pc_a128") else fx.Int32(32))

        row_base_cta = blk * fx.Int32(BN)
        local_n = wave * fx.Int32(16) + lw
        nr_g = row_base_cta + local_n
        wg_e = WG + e_idx * I_DIM * k_i4w
        wsg_e = WSG + e_idx * I_DIM * wg_per_row
        wu_e = WU + e_idx * I_DIM * k_i4w
        wsu_e = WSU + e_idx * I_DIM * wg_per_row

        wg_t = fx.rocdl.make_buffer_tensor(fx.make_view(wg_e, fx.make_layout(I_DIM * k_i4w, 1)))
        wg_d = fx.logical_divide(wg_t, fx.make_layout(4, 1))
        wu_t = fx.rocdl.make_buffer_tensor(fx.make_view(wu_e, fx.make_layout(I_DIM * k_i4w, 1)))
        wu_d = fx.logical_divide(wu_t, fx.make_layout(4, 1))
        w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        a_row = tid // fx.Int32(8)
        a_col4 = (tid % fx.Int32(8)) * fx.Int32(4)

        def _quant_row(pair_idx: fx.Int32, lds_off: fx.Int32):
            kb = lane * fx.Int32(4)
            k_glob = row_base_cta + kb
            vv = (vals_lds.ptr + lds_off + kb).load(fx.Float32x4)
            v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
            v0 = _fmix32_sign_flip(v0, k_glob, rot_seed)
            v1 = _fmix32_sign_flip(v1, k_glob + fx.Int32(1), rot_seed)
            v2 = _fmix32_sign_flip(v2, k_glob + fx.Int32(2), rot_seed)
            v3 = _fmix32_sign_flip(v3, k_glob + fx.Int32(3), rot_seed)
            v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
            la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
            amax = _group_max_f32(la, 8)
            amax = fx.max(amax, fx.shuffle_xor(amax, 8, width=32))
            amax = fx.max(amax, fx.shuffle_xor(amax, 16, width=32))
            sc = amax * fx.Float32(1.0 / 127.0)
            inv_sc = (amax > zf).select(fx.Float32(127.0) / amax, zf)
            q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
            q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
            OXQ[pair_idx * o_w4 + blk * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
            def _ws():
                OXS[pair_idx * o_ag + blk] = sc
            _scf_if(lane == z, _ws)
            gs_8 = _group_sum_i32((q0 + q1) + (q2 + q3), 8)
            if const_expr(mode == "pc_a128"):
                gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                def _wsum_pc():
                    OXSUM[pair_idx * o_sg + blk] = gs_32
                _scf_if(lane == z, _wsum_pc)
            else:
                def _wsum_g():
                    OXSUM[pair_idx * o_sg + blk * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                _scf_if((lane & fx.Int32(7)) == z, _wsum_g)

        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            t_cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))
            safe_pair = SORTED_SLOT[base]
            def _init_ids():
                idx_s = (tid < t_cnt).select(base + tid, base)
                pid = SORTED_SLOT[idx_s]
                (pair_lds.ptr + tid).store(pid.ir_value())
                (tok_lds.ptr + tid).store((pid // top_k).ir_value())
            _scf_if(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            wsg_pc = _fp16_load_f32(wsg_e, nr_g) if const_expr(mode == "pc_a128") else zf
            wsu_pc = _fp16_load_f32(wsu_e, nr_g) if const_expr(mode == "pc_a128") else zf

            def _store_bk_lds(bk_idx: fx.Int32):
                def _load_a():
                    tk = (tok_lds.ptr + a_row).load(fx.Int32)
                    av = (XQ + tk * k_w4 + bk_idx * fx.Int32(BK_W4) + a_col4).load(fx.Int32x4)
                    (a_lds.ptr + a_row * fx.Int32(A_STRIDE) + a_col4).store(av.ir_value())
                _scf_if(tid < fx.Int32(128), _load_a)
                for li in range_constexpr(2):
                    idx_b = tid + fx.Int32(li * N_THR)
                    b_row = idx_b // fx.Int32(4)
                    b_col4 = (idx_b % fx.Int32(4)) * fx.Int32(4)
                    w_off = (row_base_cta + b_row) * (k_i4w // fx.Int32(4)) + bk_idx * fx.Int32(4) + (idx_b % fx.Int32(4))
                    gv_b = _load_vec(w_atom, 4, fx.Int32, wg_d, w_off)
                    uv_b = _load_vec(w_atom, 4, fx.Int32, wu_d, w_off)
                    (bg_lds.ptr + b_row * fx.Int32(B_STRIDE) + b_col4).store(gv_b.ir_value())
                    (bu_lds.ptr + b_row * fx.Int32(B_STRIDE) + b_col4).store(uv_b.ir_value())

            # Prefetch bk=0 into LDS before the loop.
            _store_bk_lds(z)
            _wg_barrier()

            def _bk_step(bk, st):
                fg_acc = st[:8]
                fu_acc = st[8:]
                has_nxt = (bk + fx.Int32(1)) < k_bk
                bk_n = bk + fx.Int32(1)
                # Issue global prefetch for bk+1 into registers BEFORE WMMA math!
                zero_i4 = fx.Vector.from_elements([z, z, z, z], fx.Int32)
                def _pf_a():
                    tk = (tok_lds.ptr + a_row).load(fx.Int32)
                    return [(XQ + tk * k_w4 + bk_n * fx.Int32(BK_W4) + a_col4).load(fx.Int32x4)]
                if_a = scf.IfOp((has_nxt & (tid < fx.Int32(128))).ir_value(), [zero_i4.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_a.then_block):
                    scf.yield_([_pf_a()[0].ir_value()])
                with ir.InsertionPoint(if_a.else_block):
                    scf.yield_([zero_i4.ir_value()])
                av_nxt = fx.Vector(if_a.results[0])
                gv_nxt = []
                uv_nxt = []
                for li in range_constexpr(2):
                    idx_b = tid + fx.Int32(li * N_THR)
                    b_row = idx_b // fx.Int32(4)
                    w_off_n = (row_base_cta + b_row) * (k_i4w // fx.Int32(4)) + bk_n * fx.Int32(4) + (idx_b % fx.Int32(4))
                    if_g = scf.IfOp(has_nxt.ir_value(), [zero_i4.ir_value().type, zero_i4.ir_value().type], has_else=True)
                    with ir.InsertionPoint(if_g.then_block):
                        gv_p = _load_vec(w_atom, 4, fx.Int32, wg_d, w_off_n)
                        uv_p = _load_vec(w_atom, 4, fx.Int32, wu_d, w_off_n)
                        scf.yield_([gv_p.ir_value(), uv_p.ir_value()])
                    with ir.InsertionPoint(if_g.else_block):
                        scf.yield_([zero_i4.ir_value(), zero_i4.ir_value()])
                    gv_nxt.append(fx.Vector(if_g.results[0]))
                    uv_nxt.append(fx.Vector(if_g.results[1]))

                if const_expr(mode == "pc_a128"):
                    tg = zero_i32x8
                    tu = zero_i32x8
                    for k32 in range_constexpr(4):
                        for k16 in range_constexpr(2):
                            af = (a_lds.ptr + lw * fx.Int32(A_STRIDE) + fx.Int32(k32 * 8 + k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2)
                            wgb = (bg_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            wub = (bu_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            bfg = fx.Vector.from_elements([wgb & mask, _shrui_i32(wgb, 4) & mask], fx.Int32)
                            bfu = fx.Vector.from_elements([wub & mask, _shrui_i32(wub, 4) & mask], fx.Int32)
                            tg = _wmma_iu8(af, bfg, tg)
                            tu = _wmma_iu8(af, bfu, tu)
                    fg_out = []
                    fu_out = []
                    for e in range_constexpr(8):
                        tk_e = (tok_lds.ptr + lg * fx.Int32(8) + fx.Int32(e)).load(fx.Int32)
                        xs_e = XS[tk_e * ag_per_row + bk]
                        xm_e = m8 * XSUM[tk_e * sg_per_row + bk]
                        fg_out.append(fg_acc[e] + _i32_to_f32(tg[e] - xm_e) * (wsg_pc * xs_e))
                        fu_out.append(fu_acc[e] + _i32_to_f32(tu[e] - xm_e) * (wsu_pc * xs_e))
                else:
                    fg_out = list(fg_acc)
                    fu_out = list(fu_acc)
                    xs_list = [
                        XS[(tok_lds.ptr + lg * fx.Int32(8) + fx.Int32(e)).load(fx.Int32) * ag_per_row + bk]
                        for e in range_constexpr(8)
                    ]
                    for k32 in range_constexpr(4):
                        g_ws = bk * fx.Int32(4) + fx.Int32(k32)
                        wsg_v = _fp16_load_f32(wsg_e, nr_g * wg_per_row + g_ws)
                        wsu_v = _fp16_load_f32(wsu_e, nr_g * wg_per_row + g_ws)
                        tg = zero_i32x8
                        tu = zero_i32x8
                        for k16 in range_constexpr(2):
                            af = (a_lds.ptr + lw * fx.Int32(A_STRIDE) + fx.Int32(k32 * 8 + k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2)
                            wgb = (bg_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            wub = (bu_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            bfg = fx.Vector.from_elements([wgb & mask, _shrui_i32(wgb, 4) & mask], fx.Int32)
                            bfu = fx.Vector.from_elements([wub & mask, _shrui_i32(wub, 4) & mask], fx.Int32)
                            tg = _wmma_iu8(af, bfg, tg)
                            tu = _wmma_iu8(af, bfu, tu)
                        for e in range_constexpr(8):
                            tk_e = (tok_lds.ptr + lg * fx.Int32(8) + fx.Int32(e)).load(fx.Int32)
                            xm_e = m8 * XSUM[tk_e * sg_per_row + g_ws]
                            xs_e = xs_list[e]
                            fg_out[e] = fg_out[e] + _i32_to_f32(tg[e] - xm_e) * (wsg_v * xs_e)
                            fu_out[e] = fu_out[e] + _i32_to_f32(tu[e] - xm_e) * (wsu_v * xs_e)

                def _store_nxt():
                    _wg_barrier()
                    _scf_if(tid < fx.Int32(128), lambda: (a_lds.ptr + a_row * fx.Int32(A_STRIDE) + a_col4).store(av_nxt.ir_value()))
                    for li in range_constexpr(2):
                        idx_b = tid + fx.Int32(li * N_THR)
                        b_row = idx_b // fx.Int32(4)
                        b_col4 = (idx_b % fx.Int32(4)) * fx.Int32(4)
                        (bg_lds.ptr + b_row * fx.Int32(B_STRIDE) + b_col4).store(gv_nxt[li].ir_value())
                        (bu_lds.ptr + b_row * fx.Int32(B_STRIDE) + b_col4).store(uv_nxt[li].ir_value())
                    _wg_barrier()
                _scf_if(has_nxt, _store_nxt)
                return fg_out + fu_out

            res = _scf_for(z, k_bk, fx.Int32(1), [zf for _ in range_constexpr(16)], _bk_step)
            fg_f, fu_f = res[:8], res[8:]
            for e in range_constexpr(8):
                mr = lg * fx.Int32(8) + fx.Int32(e)
                (vals_lds.ptr + mr * fx.Int32(BN) + local_n).store((_silu(fg_f[e]) * fu_f[e]).ir_value())
            _wg_barrier()
            for ti in range_constexpr(2):
                t_i = wave + fx.Int32(ti * 8)
                def _do_q(t_v=t_i):
                    _quant_row((pair_lds.ptr + t_v).load(fx.Int32), t_v * fx.Int32(BN))
                _scf_if(t_i < t_cnt, _do_q)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        M: fx.Int32, E: fx.Int32, I_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _moe_gu_wmma_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WG, WSG, WU, WSU, OXQ, OXS, OXSUM,
            E, I_DIM, K, top_k, w_g, a_g, s_g, rot_seed,
        ).launch(grid=(I_DIM // fx.Int32(BN), E, 1), block=(N_THR, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(128), fx.Int32(160), fx.Int32(512), fx.Int32(2048), fx.Int32(16),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_i4_w4a8_down_wmma_launcher(
    dtype_str: str = "bf16",
    mode: str = "pc_a128",
    cache_mod: int = 0,
):
    """Grouped MoE INT4 W4A8 Down projection using gfx1201 wmma_i32_16x16x16_iu8.

    Tile: BM=16, BN=128 (8 waves x 16 cols), BK=128 (4 x k_g32, coalesced 64 B/row weight loads).
    Requires K % 128 == 0 and H_DIM % 128 == 0.
    """
    assert dtype_str == "bf16"
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32")
    BM = 16
    BN = 128
    BK_W4 = 32
    A_STRIDE = 36
    B_STRIDE = 20
    N_THR = 256

    @fx.struct
    class MoeDownWmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        pair_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel
    def _moe_down_wmma_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        blk = fx.block_idx.x
        e_idx = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        smem = fx.SharedAllocator().allocate(MoeDownWmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        pair_lds = smem.pair_lds

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        m8 = fx.Int32(8)
        mask = fx.Int32(_NIBBLE_MASK)
        zero_f32x8 = fx.Vector.from_elements([zf] * 8, fx.Float32)
        zero_i32x8 = fx.Vector.from_elements([z] * 8, fx.Int32)

        k_bk = K // fx.Int32(128)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        wg_per_row = K // w_g
        ag_per_row = K // a_g
        sg_per_row = K // s_g

        row_base_cta = blk * fx.Int32(BN)
        nr_g = row_base_cta + wave * fx.Int32(16) + lw
        local_n = wave * fx.Int32(16) + lw
        wd_e = WD + e_idx * H_DIM * k_i4w
        wsd_e = WSD + e_idx * H_DIM * wg_per_row
        w_t = fx.rocdl.make_buffer_tensor(fx.make_view(wd_e, fx.make_layout(H_DIM * k_i4w, 1)))
        w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
        w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        a_row = tid // fx.Int32(8)
        a_col4 = (tid % fx.Int32(8)) * fx.Int32(4)

        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            t_cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))
            safe_pair = SORTED_SLOT[base]
            def _init_ids():
                idx_s = (tid < t_cnt).select(base + tid, base)
                pid = SORTED_SLOT[idx_s]
                (pair_lds.ptr + tid).store(pid.ir_value())
            _scf_if(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            ws_pc = _fp16_load_f32(wsd_e, nr_g) if const_expr(mode in ("pc_pt", "pc_a128")) else zf

            def _bk_step(bk, st):
                def _load_a():
                    pr = (pair_lds.ptr + a_row).load(fx.Int32)
                    av = (XQ + pr * k_w4 + bk * fx.Int32(BK_W4) + a_col4).load(fx.Int32x4)
                    (a_lds.ptr + a_row * fx.Int32(A_STRIDE) + a_col4).store(av.ir_value())
                _scf_if(tid < fx.Int32(128), _load_a)
                for li in range_constexpr(2):
                    idx_b = tid + fx.Int32(li * N_THR)
                    b_row = idx_b // fx.Int32(4)
                    b_col4 = (idx_b % fx.Int32(4)) * fx.Int32(4)
                    w_off = (row_base_cta + b_row) * (k_i4w // fx.Int32(4)) + bk * fx.Int32(4) + (idx_b % fx.Int32(4))
                    wv_b = _load_vec(w_atom, 4, fx.Int32, w_d, w_off)
                    (b_lds.ptr + b_row * fx.Int32(B_STRIDE) + b_col4).store(wv_b.ir_value())
                _wg_barrier()

                if const_expr(mode == "pc_pt"):
                    td = fx.Vector.from_elements(st, fx.Int32)
                    for k32 in range_constexpr(4):
                        for k16 in range_constexpr(2):
                            af = (a_lds.ptr + lw * fx.Int32(A_STRIDE) + fx.Int32(k32 * 8 + k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2)
                            wb = (b_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            bf = fx.Vector.from_elements([wb & mask, _shrui_i32(wb, 4) & mask], fx.Int32)
                            td = _wmma_iu8(af, bf, td)
                    _wg_barrier()
                    return [td[e] for e in range_constexpr(8)]
                elif const_expr(mode == "pc_a128"):
                    fd_acc = st
                    td = zero_i32x8
                    for k32 in range_constexpr(4):
                        for k16 in range_constexpr(2):
                            af = (a_lds.ptr + lw * fx.Int32(A_STRIDE) + fx.Int32(k32 * 8 + k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2)
                            wb = (b_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            bf = fx.Vector.from_elements([wb & mask, _shrui_i32(wb, 4) & mask], fx.Int32)
                            td = _wmma_iu8(af, bf, td)
                    fd_out = []
                    for e in range_constexpr(8):
                        pr_e = (pair_lds.ptr + lg * fx.Int32(8) + fx.Int32(e)).load(fx.Int32)
                        xs_e = XS[pr_e * ag_per_row + bk]
                        xm_e = m8 * XSUM[pr_e * sg_per_row + bk]
                        fd_out.append(fd_acc[e] + _i32_to_f32(td[e] - xm_e) * (ws_pc * xs_e))
                    _wg_barrier()
                    return fd_out
                else:
                    fd_cur = list(st)
                    xs_list = [
                        XS[(pair_lds.ptr + lg * fx.Int32(8) + fx.Int32(e)).load(fx.Int32) * ag_per_row + bk]
                        for e in range_constexpr(8)
                    ] if const_expr(mode == "g32_a128") else None
                    for k32 in range_constexpr(4):
                        g_ws = bk * fx.Int32(4) + fx.Int32(k32)
                        ws_v = _fp16_load_f32(wsd_e, nr_g * wg_per_row + g_ws)
                        td = zero_i32x8
                        for k16 in range_constexpr(2):
                            af = (a_lds.ptr + lw * fx.Int32(A_STRIDE) + fx.Int32(k32 * 8 + k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2)
                            wb = (b_lds.ptr + local_n * fx.Int32(B_STRIDE) + fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                            bf = fx.Vector.from_elements([wb & mask, _shrui_i32(wb, 4) & mask], fx.Int32)
                            td = _wmma_iu8(af, bf, td)
                        for e in range_constexpr(8):
                            pr_e = (pair_lds.ptr + lg * fx.Int32(8) + fx.Int32(e)).load(fx.Int32)
                            xm_e = m8 * XSUM[pr_e * sg_per_row + g_ws]
                            xs_e = xs_list[e] if const_expr(mode == "g32_a128") else XS[pr_e * ag_per_row + g_ws]
                            fd_cur[e] = fd_cur[e] + _i32_to_f32(td[e] - xm_e) * (ws_v * xs_e)
                    _wg_barrier()
                    return fd_cur

            init_st = [z for _ in range_constexpr(8)] if const_expr(mode == "pc_pt") else [zf for _ in range_constexpr(8)]
            res = _scf_for(z, k_bk, fx.Int32(1), init_st, _bk_step)
            if const_expr(mode == "pc_pt"):
                td_f = res
                for e in range_constexpr(8):
                    mr = lg * fx.Int32(8) + fx.Int32(e)
                    def _st_pt(m_v=mr, td_v=td_f[e]):
                        pr_e = (pair_lds.ptr + m_v).load(fx.Int32)
                        val = _i32_to_f32(td_v - m8 * XSUM[pr_e]) * (ws_pc * XS[pr_e])
                        Y[pr_e * H_DIM + nr_g] = val.to(fx.BFloat16)
                    _scf_if(mr < t_cnt, _st_pt)
            else:
                fd_f = res
                for e in range_constexpr(8):
                    mr = lg * fx.Int32(8) + fx.Int32(e)
                    def _st_f(m_v=mr, out_v=fd_f[e]):
                        pr_e = (pair_lds.ptr + m_v).load(fx.Int32)
                        Y[pr_e * H_DIM + nr_g] = out_v.to(fx.BFloat16)
                    _scf_if(mr < t_cnt, _st_f)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        WD: fx.Pointer, WSD: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H_DIM: fx.Int32, K: fx.Int32, top_k: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _moe_down_wmma_kernel(
            XQ, XS, XSUM, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS,
            WD, WSD, Y, E, H_DIM, K, w_g, a_g, s_g,
        ).launch(grid=(H_DIM // fx.Int32(BN), E, 1), block=(N_THR, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(128), fx.Int32(160), fx.Int32(2048), fx.Int32(512), fx.Int32(16),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_weighted_reduce_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Deterministic FP32 weighted reduction: y[m, h] = sum_{k=0}^{K-1} w[m, k] * x[m, k, h]."""
    elem_ty = _dtype_to_fx(dtype_str)

    @flyc.kernel
    def _reduce_kernel(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, K: fx.Int32, H: fx.Int32,
    ):
        m = fx.block_idx.y
        h = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if m < M and h < H:
            def _step(k_i, acc):
                xv = X[(m * K + k_i) * H + h] if const_expr(dtype_str == "fp32") else X[(m * K + k_i) * H + h].to(fx.Float32)
                return [acc[0] + W[m * K + k_i] * xv]
            res = _scf_for(fx.Int32(0), K, fx.Int32(1), [fx.Float32(0.0)], _step)
            if const_expr(dtype_str == "fp32"):
                Y[m * H + h] = res[0]
            else:
                Y[m * H + h] = res[0].to(elem_ty)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, K: fx.Int32, H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _reduce_kernel(X, W, Y, M, K, H).launch(
            grid=(gx, M, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(1), fx.Int32(16), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_argmax_launcher(dtype_str: str = "bf16", warps_per_block: int = 16):
    """Single-CTA BF16 argmax over N logits -> INT32[1] (lowest index breaks ties).

    Used for on-device greedy sampling so the host only copies 4 bytes back
    instead of the full vocab-sized logits row.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = warps_per_block * 32
    neg_inf = fx.Float32(-3.402823466e38)
    imax = fx.Int32(0x7FFFFFFF)

    @fx.struct
    class ArgmaxShared:
        red_v: fx.Array[fx.Float32, warps_per_block]
        red_i: fx.Array[fx.Int32, warps_per_block]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _argmax_kernel(X: fx.Pointer, Y: fx.Pointer, M: fx.Int32, N: fx.Int32):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(ArgmaxShared).peek()
        rv_lds = smem.red_v
        ri_lds = smem.red_i
        row_off = row * N

        def _scan(iv, acc):
            bv = acc[0]
            bi = acc[1]
            v = X[row_off + iv].to(fx.Float32)
            take = (v > bv) | ((v == bv) & (iv < bi))
            return [take.select(v, bv), take.select(iv, bi)]

        bv, bi = _scf_for(tid, N, fx.Int32(block_size), [neg_inf, imax], _scan)
        wv, wi = _wave32_argmax_tie_low(bv, bi)
        if lane == fx.Int32(0):
            rv_lds.ptr[warp] = wv
            ri_lds.ptr[warp] = wi
        _wg_barrier()
        if warp == fx.Int32(0):
            lv = (lane < fx.Int32(warps_per_block)).select(rv_lds.ptr[lane], neg_inf)
            li = (lane < fx.Int32(warps_per_block)).select(ri_lds.ptr[lane], imax)
            _, ci = _wave32_argmax_tie_low(lv, li)
            if lane == fx.Int32(0):
                Y[row] = ci

    @flyc.jit
    def launch(X: fx.Pointer, Y: fx.Pointer, M: fx.Int32, N: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):
        _argmax_kernel(X, Y, M, N).launch(
            grid=(M, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(8), fx.Int32(130560), fx.Stream(None),
        )

    return launch, sample_args
