"""DFlash2 drafter helper kernels (gfx1201, wave32)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, scf

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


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


def make_lfm3_shortconv_commit_launcher(dtype_str: str = "bf16", block_size: int = 256, kernel_size: int = 7):
    """Commit the accepted prefix of verify-row gated inputs into LFM shortconv state.

    STATE_OUT[j, c] = last (kernel_size-1) of concat(STATE_BACKUP[0..k_state), GATED[0..n)) for n = COUNT[0].
    """
    assert dtype_str == "bf16"
    assert kernel_size in (3, 7)
    k_state = kernel_size - 1
    elem_ty = fx.BFloat16

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _commit_kernel(
        STATE_BACKUP: fx.Pointer,
        GATED: fx.Pointer,
        COUNT: fx.Pointer,
        PATH: fx.Pointer,
        STATE_OUT: fx.Pointer,
        H: fx.Int32,
        HAS_PATH: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < H:
            n = COUNT[0]
            for j in range_constexpr(k_state):
                idx = n + fx.Int32(j)
                from_bak = idx < fx.Int32(k_state)
                b_idx = fx.min(idx, fx.Int32(k_state - 1))
                raw_g = fx.max(idx - fx.Int32(k_state), fx.Int32(0))
                path_g = PATH[raw_g]
                g_idx = (HAS_PATH != 0).select(path_g, raw_g)
                vb = STATE_BACKUP[b_idx * H + c]
                vg = GATED[g_idx * H + c]
                STATE_OUT[fx.Int32(j) * H + c] = from_bak.select(vb, vg)

    @flyc.jit
    def launch(
        STATE_BACKUP: fx.Pointer,
        GATED: fx.Pointer,
        COUNT: fx.Pointer,
        PATH: fx.Pointer,
        STATE_OUT: fx.Pointer,
        H: fx.Int32,
        HAS_PATH: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _commit_kernel(STATE_BACKUP, GATED, COUNT, PATH, STATE_OUT, H, HAS_PATH).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pi, pi, pb, fx.Int32(2048), fx.Int32(0), fx.Stream(None))

    return launch, sample_args


def make_lfm3_shortconv_commit_k3_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """K=3 specialization of shortconv state commit for LFM2/LFM2.5."""
    return make_lfm3_shortconv_commit_launcher(dtype_str=dtype_str, block_size=block_size, kernel_size=3)


def make_dflash2_topk_launcher(dtype_str: str = "bf16", k: int = 16, warps: int = 16):
    """Single-pass per-row exact top-k over BF16 logits [rows+start_row, V] (ties: lower id).

    Writes CAND [rows, k] INT32, UNARY [rows, k] FP32 (raw logit values), and
    MASS [rows] FP32 (log of top-k softmax mass relative to full vocabulary).
    Uses per-thread sorted top-16 registers + online softmax (zero workspace traffic).
    Uses 128-bit BufferCopy128b loads when row base and V are multiples of 8 BF16.
    """
    assert dtype_str == "bf16"
    assert k == 16 and warps in (16, 32)
    block_size = warps * 32
    neg_inf = fx.Float32(-3.402823466e38)
    imax = fx.Int32(0x7FFFFFFF)

    def _scf_if(cond, inits, then_fn):
        res_tys = [v.ir_value().type for v in inits]
        if_op = scf.IfOp(cond.ir_value(), res_tys, has_else=True)
        with ir.InsertionPoint(if_op.then_block):
            nxt = then_fn(inits)
            scf.yield_([v.ir_value() for v in nxt])
        with ir.InsertionPoint(if_op.else_block):
            scf.yield_([v.ir_value() for v in inits])
        out = []
        for idx, init in enumerate(inits):
            if isinstance(init, fx.Float32):
                out.append(fx.Float32(if_op.results[idx]))
            else:
                out.append(fx.Int32(if_op.results[idx]))
        return out

    def _insert_sorted(tv_ti, v, idx):
        last_v = tv_ti[k - 1]
        last_i = tv_ti[2 * k - 1]
        take = (v > last_v) | ((v == last_v) & (idx < last_i))

        def _do_insert(vals):
            out_v = list(vals[:k])
            out_i = list(vals[k:])
            cv, ci = v, idx
            for s in range_constexpr(k):
                sv, si = out_v[s], out_i[s]
                tk = (cv > sv) | ((cv == sv) & (ci < si))
                out_v[s] = tk.select(cv, sv)
                out_i[s] = tk.select(ci, si)
                cv = tk.select(sv, cv)
                ci = tk.select(si, ci)
            return out_v + out_i

        return _scf_if(take, tv_ti, _do_insert)

    def _update_lse(m, l, v):
        m_new = (v > m).select(v, m)
        alpha = fmath.exp2((m - m_new) * fx.Float32(_LOG2E))
        p = fmath.exp2((v - m_new) * fx.Float32(_LOG2E))
        return m_new, l * alpha + p

    @fx.struct
    class TopkShared:
        red_v: fx.Array[fx.Float32, warps]
        red_i: fx.Array[fx.Int32, warps]
        red_m: fx.Array[fx.Float32, warps]
        red_l: fx.Array[fx.Float32, warps]
        win_i: fx.Array[fx.Int32, 1]
        top1_s: fx.Array[fx.Float32, 1]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _topk_kernel(
        LOGITS: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        MASS: fx.Pointer,
        WS: fx.Pointer,
        ROWS: fx.Int32,
        V: fx.Int32,
        START_ROW: fx.Int32,
    ):
        (void_ws := WS)  # noqa: F841 (ABI compatibility; unused)
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(TopkShared).peek()
        rv_lds = smem.red_v
        ri_lds = smem.red_i
        rm_lds = smem.red_m
        rl_lds = smem.red_l
        wi_lds = smem.win_i
        t1_lds = smem.top1_s
        if row < ROWS:
            src_base = (row + START_ROW) * V
            init_state = (
                [neg_inf for _ in range_constexpr(k)]
                + [imax for _ in range_constexpr(k)]
                + [neg_inf, fx.Float32(0.0)]
            )

            aligned = ((V & fx.Int32(7)) == fx.Int32(0)) & ((src_base & fx.Int32(7)) == fx.Int32(0))

            def _vec_pass(state):
                atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
                v_t = fx.rocdl.make_buffer_tensor(
                    fx.make_view(LOGITS + src_base, fx.make_layout(V, 1))
                )
                v_d = fx.logical_divide(v_t, fx.make_layout(8, 1))
                n_vec = V // fx.Int32(8)

                def _vbody(vi, st):
                    r = fx.make_rmem_tensor(8, fx.BFloat16)
                    fx.copy(atom, fx.slice(v_d, (None, vi)), r)
                    vf = fx.memref_load_vec(r).to(fx.Float32)
                    tv_ti = st[: 2 * k]
                    mc, lc = st[2 * k], st[2 * k + 1]
                    base_idx = vi * fx.Int32(8)
                    for e in range_constexpr(8):
                        val = vf[e]
                        tv_ti = _insert_sorted(tv_ti, val, base_idx + fx.Int32(e))
                        mc, lc = _update_lse(mc, lc, val)
                    return tv_ti + [mc, lc]

                return _scf_for(tid, n_vec, fx.Int32(block_size), state, _vbody)

            def _scalar_pass(state):
                def _sbody(iv, st):
                    val = LOGITS[src_base + iv].to(fx.Float32)
                    tv_ti = _insert_sorted(st[: 2 * k], val, iv)
                    mc, lc = _update_lse(st[2 * k], st[2 * k + 1], val)
                    return tv_ti + [mc, lc]

                return _scf_for(tid, V, fx.Int32(block_size), state, _sbody)

            res_tys = [v.ir_value().type for v in init_state]
            if_al = scf.IfOp(aligned.ir_value(), res_tys, has_else=True)
            with ir.InsertionPoint(if_al.then_block):
                nv = _vec_pass(init_state)
                scf.yield_([v.ir_value() for v in nv])
            with ir.InsertionPoint(if_al.else_block):
                ns = _scalar_pass(init_state)
                scf.yield_([v.ir_value() for v in ns])
            final_st = []
            for idx, init in enumerate(init_state):
                if isinstance(init, fx.Float32):
                    final_st.append(fx.Float32(if_al.results[idx]))
                else:
                    final_st.append(fx.Int32(if_al.results[idx]))

            tv = list(final_st[:k])
            ti = list(final_st[k : 2 * k])
            m_loc = final_st[2 * k]
            l_loc = final_st[2 * k + 1]

            # Reduce global max for online softmax rescaling.
            wm = m_loc
            for d in (16, 8, 4, 2, 1):
                om = fx.shuffle_xor(wm, d, width=32)
                wm = (om > wm).select(om, wm)
            if lane == fx.Int32(0):
                rm_lds.ptr[warp] = wm
            _wg_barrier()
            if warp == fx.Int32(0):
                gm = (lane < fx.Int32(warps)).select(rm_lds.ptr[lane], neg_inf)
                for d in (16, 8, 4, 2, 1):
                    om = fx.shuffle_xor(gm, d, width=32)
                    gm = (om > gm).select(om, gm)
                if lane == fx.Int32(0):
                    t1_lds.ptr[0] = gm
            _wg_barrier()
            top1 = t1_lds.ptr[0]

            # Rescale local online softmax sums to global max and sum across CTA.
            lsum = (l_loc > fx.Float32(0.0)).select(
                l_loc * fmath.exp2((m_loc - top1) * fx.Float32(_LOG2E)), fx.Float32(0.0)
            )
            for d in (16, 8, 4, 2, 1):
                lsum = lsum + fx.shuffle_xor(lsum, d, width=32)
            if lane == fx.Int32(0):
                rl_lds.ptr[warp] = lsum
            _wg_barrier()
            if warp == fx.Int32(0):
                tsum = (lane < fx.Int32(warps)).select(rl_lds.ptr[lane], fx.Float32(0.0))
                for d in (16, 8, 4, 2, 1):
                    tsum = tsum + fx.shuffle_xor(tsum, d, width=32)
                if lane == fx.Int32(0):
                    rl_lds.ptr[0] = tsum
            _wg_barrier()

            # Merge per-thread sorted top-16 lists (exact tie-break: lower index).
            for p in range_constexpr(k):
                wv, wi = _wave_argmax_tie_low(tv[0], ti[0])
                if lane == fx.Int32(0):
                    rv_lds.ptr[warp] = wv
                    ri_lds.ptr[warp] = wi
                _wg_barrier()
                if warp == fx.Int32(0):
                    lv = (lane < fx.Int32(warps)).select(rv_lds.ptr[lane], neg_inf)
                    li = (lane < fx.Int32(warps)).select(ri_lds.ptr[lane], imax)
                    gv, gi = _wave_argmax_tie_low(lv, li)
                    if lane == fx.Int32(0):
                        CAND[row * fx.Int32(k) + fx.Int32(p)] = gi
                        UNARY[row * fx.Int32(k) + fx.Int32(p)] = gv
                        wi_lds.ptr[0] = gi
                _wg_barrier()
                won = ti[0] == wi_lds.ptr[0]
                if p < k - 1:
                    new_tv = []
                    new_ti = []
                    for s in range_constexpr(k - 1):
                        new_tv.append(won.select(tv[s + 1], tv[s]))
                        new_ti.append(won.select(ti[s + 1], ti[s]))
                    new_tv.append(won.select(neg_inf, tv[k - 1]))
                    new_ti.append(won.select(imax, ti[k - 1]))
                    tv = new_tv
                    ti = new_ti

            if warp == fx.Int32(0):
                if lane == fx.Int32(0):
                    tsum = rl_lds.ptr[0]
                    s16 = fx.Float32(0.0)
                    for p in range_constexpr(k):
                        s16 = s16 + fmath.exp2(
                            (UNARY[row * fx.Int32(k) + fx.Int32(p)] - top1) * fx.Float32(_LOG2E)
                        )
                    MASS[row] = (fmath.log2(s16) - fmath.log2(tsum)) * fx.Float32(_LN2)

    @flyc.jit
    def launch(
        LOGITS: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        MASS: fx.Pointer,
        WS: fx.Pointer,
        ROWS: fx.Int32,
        V: fx.Int32,
        START_ROW: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _topk_kernel(LOGITS, CAND, UNARY, MASS, WS, ROWS, V, START_ROW).launch(
            grid=(fx.max(ROWS, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pi, pf, pf, pb,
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
        MASS: fx.Pointer,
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
            totals = []
            for c in range_constexpr(k):
                succ = CAND[t * fx.Int32(k) + fx.Int32(c)]
                s_base = succ * R
                acc = fx.Float32(0.0)
                for j in range_constexpr(rank // 32):
                    rr = lane + fx.Int32(j * 32)
                    sv = S[s_base + rr].to(fx.Float32)
                    acc = acc + a[j] * sv
                total = fx.coop.warp_sum(acc, width=32) + UNARY[t * fx.Int32(k) + fx.Int32(c)]
                totals.append(total)
            mx = totals[0]
            for c in range_constexpr(1, k):
                mx = fx.max(mx, totals[c])
            esum = fx.Float32(0.0)
            for c in range_constexpr(k):
                esum = esum + fmath.exp2((totals[c] - mx) * fx.Float32(_LOG2E))
            lse = mx + fmath.log2(esum) * fx.Float32(_LN2)
            cm = MASS[t]
            if lane == fx.Int32(0):
                for c in range_constexpr(k):
                    SCORES[(t * fx.Int32(k) + p) * fx.Int32(k) + fx.Int32(c)] = totals[c] - lse + cm

    @flyc.jit
    def launch(
        P: fx.Pointer,
        S: fx.Pointer,
        HP: fx.Pointer,
        CAND: fx.Pointer,
        UNARY: fx.Pointer,
        MASS: fx.Pointer,
        ANCHOR: fx.Pointer,
        SCORES: fx.Pointer,
        ROWS: fx.Int32,
        R: fx.Int32,
        START_ROW: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _lattice_kernel(P, S, HP, CAND, UNARY, MASS, ANCHOR, SCORES, ROWS, R, START_ROW).launch(
            grid=(fx.max(ROWS, fx.Int32(1)), k, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pb, pb, pi, pf, pf, pi, pf,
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


def make_dflash2_tree_launcher(dtype_str: str = "bf16"):
    """Best-first draft tree selection over the 16x16 selector lattice.

    LPO [ROWS, 16, 16] FP32 normalized log transition scores; CAND [ROWS, 16] INT32
    draft token ids (already target-vocab ids); ANCHOR [1] INT32. Outputs per row
    (0 = anchor root, 1..nodes selected tree nodes): TREE_TOKENS [B] INT32,
    TREE_PARENT [B] INT32, TREE_DEPTH [B] INT32, TREE_ANC [B] INT32.
    """
    assert dtype_str == "bf16"

    @fx.struct
    class TreeShared:
        f_score: fx.Array[fx.Float32, 256]
        f_parent: fx.Array[fx.Int32, 256]
        f_pc: fx.Array[fx.Int32, 256]
        f_depth: fx.Array[fx.Int32, 256]
        f_count: fx.Array[fx.Int32, 1]
        n_depth: fx.Array[fx.Int32, 16]
        n_anc: fx.Array[fx.Int32, 16]
        n_pc: fx.Array[fx.Int32, 16]

    neg_inf = fx.Float32(-3.402823466e38)

    @flyc.kernel
    def _tree_kernel(
        LPO: fx.Pointer,
        CAND: fx.Pointer,
        ANCHOR: fx.Pointer,
        TREE_TOKENS: fx.Pointer,
        TREE_PARENT: fx.Pointer,
        TREE_DEPTH: fx.Pointer,
        TREE_ANC: fx.Pointer,
        ROWS: fx.Int32,
        NODES: fx.Int32,
        MAX_DEPTH: fx.Int32,
    ):
        tid = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(TreeShared).peek()
        fs = smem.f_score
        fp = smem.f_parent
        fc = smem.f_pc
        fd = smem.f_depth
        fcnt = smem.f_count
        nd = smem.n_depth
        na = smem.n_anc
        npc = smem.n_pc
        if tid == fx.Int32(0):
            anchor = ANCHOR[0]
            maxd = fx.min(fx.max(MAX_DEPTH, fx.Int32(1)), fx.Int32(15))
            n_nodes = fx.min(fx.max(NODES, fx.Int32(0)), fx.Int32(15))
            TREE_TOKENS[0] = anchor
            TREE_PARENT[0] = fx.Int32(-1)
            TREE_DEPTH[0] = fx.Int32(0)
            TREE_ANC[0] = fx.Int32(1)
            for r in fx.range(fx.Int32(1), ROWS + fx.Int32(1), fx.Int32(1)):
                TREE_TOKENS[r] = anchor
                TREE_PARENT[r] = fx.Int32(-1)
                TREE_DEPTH[r] = fx.Int32(0)
                TREE_ANC[r] = fx.Int32(1)
            nd.ptr[0] = fx.Int32(0)
            na.ptr[0] = fx.Int32(1)
            npc.ptr[0] = fx.Int32(0)
            if maxd >= fx.Int32(1):
                for c in range_constexpr(16):
                    fs.ptr[c] = LPO[c]
                    fp.ptr[c] = fx.Int32(0)
                    fc.ptr[c] = fx.Int32(c)
                    fd.ptr[c] = fx.Int32(1)
                fcnt.ptr[0] = fx.Int32(16)
            else:
                fcnt.ptr[0] = fx.Int32(0)

            for n in fx.range(fx.Int32(1), n_nodes + fx.Int32(1), fx.Int32(1)):
                cnt = fcnt.ptr[0]

                def _scan2(idx, acc):
                    sc = fs.ptr[idx]
                    take = sc > acc[0]
                    return [take.select(sc, acc[0]), take.select(idx, acc[1])]

                best_s, best_idx = _scf_for(
                    fx.Int32(0), cnt, fx.Int32(1), [neg_inf, fx.Int32(-1)], _scan2
                )
                if best_idx >= fx.Int32(0):
                    pa = fp.ptr[best_idx]
                    dep = fd.ptr[best_idx]
                    pc = fc.ptr[best_idx]
                    anc = na.ptr[pa] | (fx.Int32(1) << n)
                    nd.ptr[n] = dep
                    na.ptr[n] = anc
                    npc.ptr[n] = pc
                    TREE_TOKENS[n] = CAND[(dep - fx.Int32(1)) * fx.Int32(16) + pc]
                    TREE_PARENT[n] = pa
                    TREE_DEPTH[n] = dep
                    TREE_ANC[n] = anc
                    fs.ptr[best_idx] = neg_inf
                    if (dep < maxd) & (n < n_nodes):
                        base = fcnt.ptr[0]
                        for c2 in range_constexpr(16):
                            idx2 = base + fx.Int32(c2)
                            fs.ptr[idx2] = best_s + LPO[((dep * fx.Int32(16) + pc) * fx.Int32(16)) + fx.Int32(c2)]
                            fp.ptr[idx2] = n
                            fc.ptr[idx2] = fx.Int32(c2)
                            fd.ptr[idx2] = dep + fx.Int32(1)
                        fcnt.ptr[0] = base + fx.Int32(16)

    @flyc.jit
    def launch(
        LPO: fx.Pointer,
        CAND: fx.Pointer,
        ANCHOR: fx.Pointer,
        TREE_TOKENS: fx.Pointer,
        TREE_PARENT: fx.Pointer,
        TREE_DEPTH: fx.Pointer,
        TREE_ANC: fx.Pointer,
        ROWS: fx.Int32,
        NODES: fx.Int32,
        MAX_DEPTH: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _tree_kernel(
            LPO, CAND, ANCHOR, TREE_TOKENS, TREE_PARENT, TREE_DEPTH, TREE_ANC,
            ROWS, NODES, MAX_DEPTH,
        ).launch(grid=(fx.Int32(1), fx.Int32(1), fx.Int32(1)),
                 block=(fx.Int32(32), fx.Int32(1), fx.Int32(1)), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pf, pi, pi, pi, pi, pi, pi,
            fx.Int32(15), fx.Int32(15), fx.Int32(15), fx.Stream(None),
        )

    return launch, sample_args


def make_dflash2_gather_rows_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Gather rows: OUT[m, c] = SRC[ROWS[m], c] for BF16 [M, H]."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _gather_kernel(
        SRC: fx.Pointer,
        ROWS: fx.Pointer,
        OUT: fx.Pointer,
        M: fx.Int32,
        H: fx.Int32,
    ):
        idx = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if idx < M * H:
            m = idx // H
            c = idx % H
            r = ROWS[m]
            OUT[idx] = SRC[r * H + c]

    @flyc.jit
    def launch(
        SRC: fx.Pointer,
        ROWS: fx.Pointer,
        OUT: fx.Pointer,
        M: fx.Int32,
        H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (M * H + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _gather_kernel(SRC, ROWS, OUT, M, H).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pi, pb, fx.Int32(16), fx.Int32(2048), fx.Stream(None))

    return launch, sample_args


def make_kv_tree_compact_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """In-place compaction of tree-verified KV rows along an accepted path.

    Compacts rows at [BASE[0] + PATH[i]] -> [BASE[0] + i] for i in [1, COUNT[0]).
    Requires PATH[i] >= i (guaranteed for strictly increasing root-to-leaf tree ids).
    """
    assert dtype_str == "bf16"

    @flyc.kernel
    def _compact_kernel(
        K: fx.Pointer,
        V: fx.Pointer,
        PATH: fx.Pointer,
        COUNT: fx.Pointer,
        BASE: fx.Pointer,
        STATUS: fx.Pointer,
        ROW_ELEMS: fx.Int32,
        KV_CAP: fx.Int32,
    ):
        e = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if e < ROW_ELEMS:
            n = COUNT[0]
            base = BASE[0]
            for i in fx.range(fx.Int32(1), n, fx.Int32(1)):
                src = PATH[i]
                dst_row = base + i
                src_row = base + src
                if (src != i) & (base >= fx.Int32(0)) & (src >= fx.Int32(0)) & (dst_row < KV_CAP) & (src_row < KV_CAP):
                    K[dst_row * ROW_ELEMS + e] = K[src_row * ROW_ELEMS + e]
                    V[dst_row * ROW_ELEMS + e] = V[src_row * ROW_ELEMS + e]
        if e == fx.Int32(0):
            STATUS[0] = COUNT[0]

    @flyc.jit
    def launch(
        K: fx.Pointer,
        V: fx.Pointer,
        PATH: fx.Pointer,
        COUNT: fx.Pointer,
        BASE: fx.Pointer,
        STATUS: fx.Pointer,
        ROW_ELEMS: fx.Int32,
        KV_CAP: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (ROW_ELEMS + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _compact_kernel(K, V, PATH, COUNT, BASE, STATUS, ROW_ELEMS, KV_CAP).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pi, pi, pi, pi, fx.Int32(512), fx.Int32(4096), fx.Stream(None))

    return launch, sample_args
