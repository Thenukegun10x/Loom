"""General MoE, split, and sigmoid-gating FlyDSL AOT kernels for AMD gfx1201 (wave32).

All kernels are architecture-agnostic (arbitrary E<=1024, top_k<=32, M, H, I)
and fully HIP-Graph-safe (zero D2H sync, zero dynamic allocation).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, scf

from linear_i4_w4a8 import (
    _LOG2E,
    _emit_dot_row_ilp2,
    _fmix32_sign_flip,
    _fwht128_wave32,
    _group_max_f32,
    _group_sum_i32,
    _pack_4_i8,
    _quant_i8_elem,
    _scf_for,
    _silu,
    _wg_barrier,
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

        # Pass 1: load logits -> raw_s[e] and compute max for softmax if needed.
        def _load_max(eb, max_acc):
            e = eb + lane
            lv = fx.Float32(-3.402823466e38)
            if e < E:
                lv = LOGITS[row_off + e] if const_expr(dtype_str == "fp32") else LOGITS[row_off + e].to(fx.Float32)
                (raw_s.ptr + e).store(lv.ir_value())
            return [fx.max(max_acc[0], lv)]

        max_res = _scf_for(fx.Int32(0), E, fx.Int32(32), [fx.Float32(-3.402823466e38)], _load_max)
        row_max = _wave32_max_f32(max_res[0])

        # Pass 2: compute unbiased scores (raw_s) and biased selection scores (sel_s).
        def _score_sum(eb, sum_acc):
            e = eb + lane
            sv = fx.Float32(0.0)
            if e < E:
                lv = (raw_s.ptr + e).load(fx.Float32)
                if score_mode == fx.Int32(1):
                    sv = _sigmoid_f32(lv)
                else:
                    sv = fmath.exp2((lv - row_max) * fx.Float32(_LOG2E))
                (raw_s.ptr + e).store(sv.ir_value())
            return [sum_acc[0] + sv]

        sum_res = _scf_for(fx.Int32(0), E, fx.Int32(32), [fx.Float32(0.0)], _score_sum)
        denom = _wave32_sum_f32(sum_res[0])
        inv_denom = (denom > fx.Float32(0.0)).select(fx.Float32(1.0) / denom, fx.Float32(0.0))

        def _apply_norm_bias(eb):
            e = eb + lane
            if e < E:
                sv = (raw_s.ptr + e).load(fx.Float32)
                if score_mode != fx.Int32(1):
                    sv = sv * inv_denom
                    (raw_s.ptr + e).store(sv.ir_value())
                bv = fx.Float32(0.0)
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
                [fx.Float32(-3.402823466e38), fx.Int32(1024)],
                _find_max,
            )
            _gv, best_e = _wave32_argmax_tie_low(res[0], res[1])
            picked_w = (raw_s.ptr + best_e).load(fx.Float32)

            def _write_pick():
                IDS[m * top_k + k_i] = best_e
                WEIGHTS[m * top_k + k_i] = picked_w
                (sel_s.ptr + best_e).store(fx.Float32(-3.402823466e38).ir_value())

            _scf_if(lane == fx.Int32(0), _write_pick)
            return [wsum_acc[0] + picked_w]

        wsum_res = _scf_for(fx.Int32(0), top_k, fx.Int32(1), [fx.Float32(0.0)], _pick_k)
        scale_mul = (norm_topk != fx.Int32(0)).select(
            route_scale / (wsum_res[0] + norm_eps), route_scale
        )

        def _scale_all():
            def _scale_out(k_i):
                wi = m * top_k + k_i
                WEIGHTS[wi] = WEIGHTS[wi] * scale_mul
            _scf_while_loop(fx.Int32(0), top_k, _scale_out)

        _scf_if(lane == fx.Int32(0), _scale_all)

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
    """Deterministic atomic-free GPU CSR token-expert grouper (E <= 1024)."""
    assert dtype_str == "int32"

    @fx.struct
    class AlignShared:
        counts: fx.Array[fx.Int32, 1024]
        offsets: fx.Array[fx.Int32, 1025]
        ids_tile: fx.Array[fx.Int32, 1024]

    @flyc.kernel
    def _align_kernel(
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        total_pairs: fx.Int32, E: fx.Int32,
    ):
        tid = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(AlignShared).peek()
        counts = smem.counts
        offsets = smem.offsets
        ids_tile = smem.ids_tile
        z = fx.Int32(0)

        for ri in range_constexpr(4):
            e = tid + fx.Int32(ri * 256)
            if e < E:
                (counts.ptr + e).store(z.ir_value())
        _wg_barrier()

        # Pass 1: count occurrences per expert via tiled broadcast LDS reads (atomic-free).
        def _count_tile(base):
            rem = total_pairs - base
            tlen = (rem < fx.Int32(1024)).select(rem, fx.Int32(1024))
            for ri in range_constexpr(4):
                li = tid + fx.Int32(ri * 256)
                if li < tlen:
                    (ids_tile.ptr + li).store(TOPK_IDS[base + li].ir_value())
            _wg_barrier()
            for ri in range_constexpr(4):
                e = tid + fx.Int32(ri * 256)
                if e < E:
                    def _scan_cnt(p, acc):
                        iv = (ids_tile.ptr + p).load(fx.Int32)
                        return [acc[0] + (iv == e).select(fx.Int32(1), z)]
                    res = _scf_for(z, tlen, fx.Int32(1), [z], _scan_cnt)
                    prev = (counts.ptr + e).load(fx.Int32)
                    (counts.ptr + e).store((prev + res[0]).ir_value())
            _wg_barrier()

        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        for_op = scf.ForOp(
            arith.index_cast(idx_ty, z.ir_value()),
            arith.index_cast(idx_ty, total_pairs.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(1024).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            _count_tile(fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable)))
            scf.yield_([])

        # Prefix sum on thread 0 (E <= 1024).
        if tid == z:
            def _pfx(e, acc):
                (offsets.ptr + e).store(acc[0].ir_value())
                EXPERT_OFFSETS[e] = acc[0]
                return [acc[0] + (counts.ptr + e).load(fx.Int32)]
            tot = _scf_for(z, E, fx.Int32(1), [z], _pfx)
            EXPERT_OFFSETS[E] = tot[0]
        _wg_barrier()

        # Pass 2: scatter flat pair index `base + p` into sorted_tok_slot deterministically.
        for_op2 = scf.ForOp(
            arith.index_cast(idx_ty, z.ir_value()),
            arith.index_cast(idx_ty, total_pairs.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(1024).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op2.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op2.induction_variable))
            rem = total_pairs - base
            tlen = (rem < fx.Int32(1024)).select(rem, fx.Int32(1024))
            for ri in range_constexpr(4):
                li = tid + fx.Int32(ri * 256)
                if li < tlen:
                    (ids_tile.ptr + li).store(TOPK_IDS[base + li].ir_value())
            _wg_barrier()
            for ri in range_constexpr(4):
                e = tid + fx.Int32(ri * 256)
                if e < E:
                    cur0 = (offsets.ptr + e).load(fx.Int32)
                    def _scan_sc(p, acc):
                        iv = (ids_tile.ptr + p).load(fx.Int32)
                        pos = acc[0]
                        hit = iv == e

                        def _store_hit():
                            SORTED_SLOT[pos] = base + p

                        _scf_if(hit, _store_hit)
                        return [pos + hit.select(fx.Int32(1), z)]
                    res = _scf_for(z, tlen, fx.Int32(1), [cur0], _scan_sc)
                    (offsets.ptr + e).store(res[0].ir_value())
            _wg_barrier()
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


def make_moe_i4_w4a8_gu_silu_q8_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 16,
    cache_mod: int = 3,
    mode: str = "g32_a128",
    rot_block: int = 128,
    grouped: bool = False,
):
    """Stacked MoE INT4 W4A8 Gate+Up+SiLU*Mul -> optional RWHT-128 -> A8 quant.

    Direct mode (`grouped=False`): grid = (I / tile_n, M * top_k), reads active experts only.
    Grouped mode (`grouped=True`): grid = (I / tile_n, E), iterates CSR expert_offsets[e..e+1]
      keeping each expert's tile hot in L2/MALL (use cache_mod=0!).
    """
    assert dtype_str == "bf16"
    assert mode in ("g32_a128", "g32_a32", "pc_a128")
    tile_n = 32 if (mode == "g32_a32" and rot_block == 0) else 128
    act_g = 32 if mode == "g32_a32" else 128
    block_size = warps_per_block * 32
    rows_per_wave = tile_n // warps_per_block
    assert rows_per_wave * warps_per_block == tile_n

    @fx.struct
    class MoeGuQ8Shared:
        vals: fx.Array[fx.Float32, tile_n]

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
        w_div = w_g // fx.Int32(32)
        a_div = a_g // fx.Int32(32)
        s_div = s_g // fx.Int32(32)

        o_w4 = I_DIM // fx.Int32(4)
        o_ag = I_DIM // fx.Int32(act_g)
        o_sg = I_DIM // (fx.Int32(128) if const_expr(mode == "pc_a128") else fx.Int32(32))

        e_idx = by if const_expr(grouped) else TOPK_IDS[by]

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

            def _run_pair(pair_idx: fx.Int32):
                tok_m = pair_idx // top_k
                xq_m = XQ + tok_m * k_w4
                xs_m = XS + tok_m * ag_per_row
                xsum_m = XSUM + tok_m * sg_per_row
                xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(xq_m, fx.make_layout(k_w4, 1)))
                xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))

                for ri in range_constexpr(rows_per_wave):
                    local_n = warp * fx.Int32(rows_per_wave) + fx.Int32(ri)
                    n_idx = row_base_cta + local_n

                    def _comp_row():
                        gv = _emit_dot_row_ilp2(
                            xq_d, x_atom, wg_d, w_atom, xs_m, xsum_m, wsg_e,
                            n_idx, 1, k_step, lane,
                            w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                        )
                        uv = _emit_dot_row_ilp2(
                            xq_d, x_atom, wu_d, w_atom, xs_m, xsum_m, wsu_e,
                            n_idx, 1, k_step, lane,
                            w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                        )
                        _scf_if(lane == fx.Int32(0), lambda: (lds.ptr + local_n).store((_silu(gv[0]) * uv[0]).ir_value()))

                    _scf_if(n_idx < I_DIM, _comp_row)
                _wg_barrier()

                def _quant_warp0():
                    if const_expr(tile_n == 128):
                        kb = lane * fx.Int32(4)
                        k_glob = row_base_cta + kb
                        vv = (lds.ptr + kb).load(fx.Float32x4)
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
                            def _ws32():
                                OXS[pair_idx * o_ag + blk * fx.Int32(4) + (lane // fx.Int32(8))] = sc
                            _scf_if((lane & fx.Int32(7)) == fx.Int32(0), _ws32)
                        else:
                            def _ws128():
                                OXS[pair_idx * o_ag + blk] = sc
                            _scf_if(lane == fx.Int32(0), _ws128)
                        ls = (q0 + q1) + (q2 + q3)
                        gs_8 = _group_sum_i32(ls, 8)
                        if const_expr(mode == "pc_a128"):
                            gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                            gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                            def _wsum_pc():
                                OXSUM[pair_idx * o_sg + blk] = gs_32
                            _scf_if(lane == fx.Int32(0), _wsum_pc)
                        else:
                            def _wsum_g():
                                OXSUM[pair_idx * o_sg + blk * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                            _scf_if((lane & fx.Int32(7)) == fx.Int32(0), _wsum_g)
                    else:
                        def _q32_lanes():
                            kb = lane * fx.Int32(4)
                            vv = (lds.ptr + kb).load(fx.Float32x4)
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

                _scf_if(warp == fx.Int32(0), _quant_warp0)
                _wg_barrier()

            if const_expr(grouped):
                p_beg = EXPERT_OFFSETS[e_idx]
                p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
                _scf_while_loop(p_beg, p_end, lambda si: _run_pair(SORTED_SLOT[si]))
            else:
                _run_pair(by)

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


def make_moe_i4_w4a8_down_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    cache_mod: int = 3,
    mode: str = "g32_a128",
    grouped: bool = False,
):
    """Stacked MoE INT4 W4A8 Down projection: [M*K, I/4] x [E, H, I] -> [M*K, H] BF16."""
    assert dtype_str == "bf16"
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32")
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
                    _scf_while_loop(p_beg, p_end, lambda si: _run_pair(SORTED_SLOT[si]))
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
