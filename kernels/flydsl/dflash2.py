"""DFlash2 drafter helper kernels (gfx1201, wave32)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, scf


def _wg_barrier():
    gpu.barrier(address_spaces=ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")]))


def _scf_for(start, stop, step, inits, body_fn):
    """Explicit scf.for carrying a list of Int32/Float32 expression values."""
    idx_ty = ir.IndexType.get()
    lb = arith.index_cast(idx_ty, start.ir_value())
    ub = arith.index_cast(idx_ty, stop.ir_value())
    st = arith.index_cast(idx_ty, step.ir_value())
    init_irs = [v.ir_value() for v in inits]
    for_op = scf.ForOp(lb, ub, st, init_irs)
    with ir.InsertionPoint(for_op.body):
        iv = fx.Int32(arith.index_cast(ir.IntegerType.get_signless(32), for_op.induction_variable))
        args = []
        for k, init in enumerate(inits):
            if isinstance(init, fx.Float32):
                args.append(fx.Float32(for_op.inner_iter_args[k]))
            else:
                args.append(fx.Int32(for_op.inner_iter_args[k]))
        nxt = body_fn(iv, args)
        scf.yield_([v.ir_value() for v in nxt])
    out = []
    for k, init in enumerate(inits):
        if isinstance(init, fx.Float32):
            out.append(fx.Float32(for_op.results[k]))
        else:
            out.append(fx.Int32(for_op.results[k]))
    return out


def _argmax_pair(va, ia, vb, ib):
    take_b = (vb > va) | ((vb == va) & (ib < ia))
    return take_b.select(vb, va), take_b.select(ib, ia)


def _wave_argmax_tie_low(val, idx):
    bv, bi = val, idx
    for d in (16, 8, 4, 2, 1):
        ov = fx.shuffle_xor(bv, d, width=32)
        oi = fx.shuffle_xor(bi, d, width=32)
        bv, bi = _argmax_pair(bv, bi, ov, oi)
    return bv, bi


def make_lfm3_shortconv_commit_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Commit the accepted prefix of verify-row gated inputs into LFM3 conv state.

    STATE_OUT[j, c] = last 6 of concat(STATE_BACKUP[0..6), GATED[0..n)) for n = COUNT[0].
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _commit_kernel(
        STATE_BACKUP: fx.Pointer,
        GATED: fx.Pointer,
        COUNT: fx.Pointer,
        STATE_OUT: fx.Pointer,
        H: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < H:
            n = COUNT[0]
            for j in range_constexpr(6):
                idx = n + fx.Int32(j)
                from_bak = idx < fx.Int32(6)
                b_idx = fx.min(idx, fx.Int32(5))
                g_idx = fx.max(idx - fx.Int32(6), fx.Int32(0))
                vb = STATE_BACKUP[b_idx * H + c]
                vg = GATED[g_idx * H + c]
                STATE_OUT[fx.Int32(j) * H + c] = from_bak.select(vb, vg)

    @flyc.jit
    def launch(
        STATE_BACKUP: fx.Pointer,
        GATED: fx.Pointer,
        COUNT: fx.Pointer,
        STATE_OUT: fx.Pointer,
        H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _commit_kernel(STATE_BACKUP, GATED, COUNT, STATE_OUT, H).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pi, pb, fx.Int32(2048), fx.Stream(None))

    return launch, sample_args


def make_dflash2_topk_launcher(dtype_str: str = "bf16", k: int = 16, warps: int = 32):
    """Per-row exact top-k over BF16 logits [rows+start_row, V] (ties: lower id).

    Writes CAND [rows, k] INT32, UNARY [rows, k] FP32 (raw logit values). Uses a
    BF16 workspace copy [rows, V] and masks selected entries between passes.
    """
    assert dtype_str == "bf16"
    assert k == 16 and warps == 32
    block_size = warps * 32
    neg_inf = fx.Float32(-3.402823466e38)
    imax = fx.Int32(0x7FFFFFFF)
    mask_bf = neg_inf.to(fx.BFloat16)

    @fx.struct
    class TopkShared:
        red_v: fx.Array[fx.Float32, warps, 16]
        red_i: fx.Array[fx.Int32, warps, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _topk_kernel(
        LOGITS: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        WS: fx.Pointer,
        ROWS: fx.Int32,
        V: fx.Int32,
        START_ROW: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(TopkShared).peek()
        rv_lds = smem.red_v
        ri_lds = smem.red_i
        if row < ROWS:
            src_base = (row + START_ROW) * V
            dst_base = row * V
            for i in fx.range(tid, V, fx.Int32(block_size)):
                WS[dst_base + i] = LOGITS[src_base + i]
            _wg_barrier()

            def _scan(iv, acc):
                bv = acc[0]
                bi = acc[1]
                v = WS[dst_base + iv].to(fx.Float32)
                take = (v > bv) | ((v == bv) & (iv < bi))
                return [take.select(v, bv), take.select(iv, bi)]

            for p in range_constexpr(k):
                bv, bi = _scf_for(tid, V, fx.Int32(block_size), [neg_inf, imax], _scan)
                wv, wi = _wave_argmax_tie_low(bv, bi)
                if lane == fx.Int32(0):
                    rv_lds.ptr[warp] = wv
                    ri_lds.ptr[warp] = wi
                _wg_barrier()
                if warp == fx.Int32(0):
                    lv = rv_lds.ptr[lane]
                    li = ri_lds.ptr[lane]
                    gv, gi = _wave_argmax_tie_low(lv, li)
                    if lane == fx.Int32(0):
                        CAND[row * fx.Int32(k) + fx.Int32(p)] = gi
                        UNARY[row * fx.Int32(k) + fx.Int32(p)] = gv
                        WS[dst_base + gi] = mask_bf
                _wg_barrier()

    @flyc.jit
    def launch(
        LOGITS: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        WS: fx.Pointer,
        ROWS: fx.Int32,
        V: fx.Int32,
        START_ROW: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _topk_kernel(LOGITS, CAND, UNARY, WS, ROWS, V, START_ROW).launch(
            grid=(fx.max(ROWS, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pi, pf, pb,
            fx.Int32(15), fx.Int32(128000), fx.Int32(1), fx.Stream(None),
        )

    return launch, sample_args


def make_dflash2_lattice_launcher(dtype_str: str = "bf16", rank: int = 256, k: int = 16):
    """Transition scores for one draft row and one predecessor candidate.

    SCORES[t, p, c] = UNARY[t, c] + <P[pred] * HP[t], S[CAND[t, c]]>, rank=256.
    For t == 0, pred is ANCHOR[0] (only p == 0 is used); for t > 0 pred is
    CAND[t - 1, p]. Grid (ROWS, 16), one warp per (row, pred).
    """
    assert dtype_str == "bf16" and rank == 256 and k == 16

    @flyc.kernel
    def _lattice_kernel(
        P: fx.Pointer,
        S: fx.Pointer,
        HP: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        ANCHOR: fx.Pointer,
        SCORES: fx.Pointer,
        ROWS: fx.Int32,
        R: fx.Int32,
        START_ROW: fx.Int32,
    ):
        t = fx.block_idx.x
        p = fx.block_idx.y
        lane = fx.thread_idx.x
        active = (t < ROWS) & ((t > fx.Int32(0)) | (p == fx.Int32(0)))
        if active:
            prev_t = fx.max(t - fx.Int32(1), fx.Int32(0))
            pred = (t == fx.Int32(0)).select(ANCHOR[0], CAND[prev_t * fx.Int32(k) + p])
            hp_base = (t + START_ROW) * R
            p_base = pred * R
            a = []
            for j in range_constexpr(rank // 32):
                rr = lane + fx.Int32(j * 32)
                pv = P[p_base + rr].to(fx.Float32)
                hv = HP[hp_base + rr].to(fx.Float32)
                a.append(pv * hv)
            for c in range_constexpr(k):
                succ = CAND[t * fx.Int32(k) + fx.Int32(c)]
                s_base = succ * R
                acc = fx.Float32(0.0)
                for j in range_constexpr(rank // 32):
                    rr = lane + fx.Int32(j * 32)
                    sv = S[s_base + rr].to(fx.Float32)
                    acc = acc + a[j] * sv
                total = fx.coop.warp_sum(acc, width=32) + UNARY[t * fx.Int32(k) + fx.Int32(c)]
                if lane == fx.Int32(0):
                    SCORES[(t * fx.Int32(k) + p) * fx.Int32(k) + fx.Int32(c)] = total

    @flyc.jit
    def launch(
        P: fx.Pointer,
        S: fx.Pointer,
        HP: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        ANCHOR: fx.Pointer,
        SCORES: fx.Pointer,
        ROWS: fx.Int32,
        R: fx.Int32,
        START_ROW: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _lattice_kernel(P, S, HP, CAND, UNARY, ANCHOR, SCORES, ROWS, R, START_ROW).launch(
            grid=(fx.max(ROWS, fx.Int32(1)), k, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pb, pb, pi, pf, pi, pf,
            fx.Int32(15), fx.Int32(256), fx.Int32(1), fx.Stream(None),
        )

    return launch, sample_args


def make_dflash2_top2_launcher(dtype_str: str = "bf16", warps: int = 16):
    """Per-row BF16 argmax (lowest index tie) and top1-top2 margin.

    Outputs ARG [M] INT32 and MARGIN [M] FP32. The margin is the gap between the
    best logit and the best logit at any other index; ties therefore yield 0.
    Used by LFM3 speculative verify to detect near-tie rows where M=16 WMMA
    numerics can disagree with M=1 greedy decode.
    """
    assert dtype_str == "bf16"
    block_size = warps * 32
    neg_inf = fx.Float32(-3.402823466e38)
    imax = fx.Int32(0x7FFFFFFF)

    @fx.struct
    class Top2Shared:
        red_v: fx.Array[fx.Float32, warps]
        red_i: fx.Array[fx.Int32, warps]
        red_s: fx.Array[fx.Float32, warps]
        win: fx.Array[fx.Int32, 1]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _top2_kernel(
        X: fx.Pointer,
        ARG: fx.Pointer,
        MARGIN: fx.Pointer,
        M: fx.Int32,
        N: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(Top2Shared).peek()
        rv_lds = smem.red_v
        ri_lds = smem.red_i
        rs_lds = smem.red_s
        win_lds = smem.win
        if row < M:
            row_off = row * N

            def _scan(iv, acc):
                bv = acc[0]
                bi = acc[1]
                v = X[row_off + iv].to(fx.Float32)
                take = (v > bv) | ((v == bv) & (iv < bi))
                return [take.select(v, bv), take.select(iv, bi)]

            bv, bi = _scf_for(tid, N, fx.Int32(block_size), [neg_inf, imax], _scan)
            wv, wi = _wave_argmax_tie_low(bv, bi)
            if lane == fx.Int32(0):
                rv_lds.ptr[warp] = wv
                ri_lds.ptr[warp] = wi
            _wg_barrier()
            if warp == fx.Int32(0):
                lv = (lane < fx.Int32(warps)).select(rv_lds.ptr[lane], neg_inf)
                li = (lane < fx.Int32(warps)).select(ri_lds.ptr[lane], imax)
                _, gi = _wave_argmax_tie_low(lv, li)
                if lane == fx.Int32(0):
                    ARG[row] = gi
                    win_lds.ptr[0] = gi
            _wg_barrier()
            win = win_lds.ptr[0]

            def _scan2(iv, acc):
                b = acc[0]
                v = X[row_off + iv].to(fx.Float32)
                v = (iv == win).select(neg_inf, v)
                return [(v > b).select(v, b)]

            b2, = _scf_for(tid, N, fx.Int32(block_size), [neg_inf], _scan2)
            for d in (16, 8, 4, 2, 1):
                o = fx.shuffle_xor(b2, d, width=32)
                b2 = (o > b2).select(o, b2)
            if lane == fx.Int32(0):
                rs_lds.ptr[warp] = b2
            _wg_barrier()
            if warp == fx.Int32(0):
                sec = (lane < fx.Int32(warps)).select(rs_lds.ptr[lane], neg_inf)
                for d in (16, 8, 4, 2, 1):
                    o = fx.shuffle_xor(sec, d, width=32)
                    sec = (o > sec).select(o, sec)
                if lane == fx.Int32(0):
                    top1 = X[row_off + win].to(fx.Float32)
                    MARGIN[row] = top1 - sec

    @flyc.jit
    def launch(
        X: fx.Pointer,
        ARG: fx.Pointer,
        MARGIN: fx.Pointer,
        M: fx.Int32,
        N: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _top2_kernel(X, ARG, MARGIN, M, N).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pi, pf,
            fx.Int32(16), fx.Int32(128000), fx.Stream(None),
        )

    return launch, sample_args


def make_dflash2_dconv_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Two-tap block-local dynamic causal depthwise convolution for DFlash2.

    X    [M, H] BF16 input.
    DYN  [M, 4 * NG] BF16 dynamic coefficients produced by kernel_projection,
         laid out per row as [side][tap][group] with NG = H / group_size.
    BASE [2, 2, H] BF16 base kernel [side][tap][channel].
    Y    [M, H] BF16 output.

    y[m, c] = (base[side, 0, c] + dyn[m, side, 0, c / group_size]) * x[m, c]
            + (base[side, 1, c] + dyn[m, side, 1, c / group_size]) * x[m - 1, c]
    Row 0 has no predecessor (zero contribution from tap 1).
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _dconv_kernel(
        X: fx.Pointer,
        DYN: fx.Pointer,
        BASE: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        H: fx.Int32,
        NG: fx.Int32,
        GS: fx.Int32,
        SIDE: fx.Int32,
    ):
        idx = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        total = M * H
        if idx < total:
            z = fx.Int32(0)
            row = idx // H
            col = idx % H
            grp = col // GS
            two_h = fx.Int32(2) * H
            base_off = SIDE * two_h + col
            b0 = BASE[base_off].to(fx.Float32)
            b1 = BASE[base_off + H].to(fx.Float32)
            dyn_off = row * fx.Int32(4) * NG + SIDE * fx.Int32(2) * NG + grp
            d0 = DYN[dyn_off].to(fx.Float32)
            d1 = DYN[dyn_off + NG].to(fx.Float32)
            xv = X[idx].to(fx.Float32)
            has_prev = row > z
            prev_idx = fx.max(idx - H, z)
            xp_raw = X[prev_idx].to(fx.Float32)
            xp = has_prev.select(xp_raw, fx.Float32(0.0))
            yv = (b0 + d0) * xv + (b1 + d1) * xp
            Y[idx] = yv.to(elem_ty)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        DYN: fx.Pointer,
        BASE: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        H: fx.Int32,
        NG: fx.Int32,
        GS: fx.Int32,
        SIDE: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total = M * H
        gx = (total + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _dconv_kernel(X, DYN, BASE, Y, M, H, NG, GS, SIDE).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pb, pb, pb, pb,
            fx.Int32(16), fx.Int32(2048), fx.Int32(128), fx.Int32(16), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args
