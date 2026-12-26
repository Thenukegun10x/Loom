"""Inkling-2-Mini (inkling2_loop) FlyDSL AOT kernels for gfx1201 (wave32).

Kernels in this module are intentionally clean, FP32-accumulated, and
HIP-graph-safe for Phase 2 correctness bring-up:
  - inkling_attn_res:    BlockAttentionResidual (up to 5 FP32 sources, Q in 1..4)
  - inkling_msg_gate:    Fused MessageGate (unw RMSNorm + BF16 down_proj + FP32 tanh gates)
  - inkling_shortconv:   Ring-buffered static & dynamic causal depthwise Conv1d (K=4)
  - inkling_norm_clip:   Scaled/unscaled L2Clip + optional LogScale (Q/K/rel) or unw RMSNorm (V)
  - inkling_kv_append:   Append K/V into linear or sliding-ring BF16 cache
  - inkling_sdpa:        GQA causal/sliding SDPA with dynamic rel bias, sink, and fused gate
  - inkling_moe_i8_w13_silu / inkling_moe_i8_w2_reduce:
                         Interleaved per-row INT8 MoE (L20-23) with raw-gate SoftcappedSwiGLU
  - inkling_softcap:     cap * tanh(x / cap) -> BF16 (final logit softcapping)
  - inkling_cast_bf16:   FP32 -> BF16 helper for normed residual boundaries
  - inkling_rmsnorm_f32: FP32 -> FP32 RMSNorm (or FP32 -> BF16 via out_bf16=1)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf

from linear_i4_w4a8 import _LOG2E, _i32_to_f32, _load_vec, _scf_for, _sdot4_i32, _shrui_i32
from nvfp4 import _group_sum_f32, _softcap_swiglu, _tanh_f32


def _exp_f32(x: fx.Float32) -> fx.Float32:
    cx = fx.max(fx.min(x, fx.Float32(80.0)), fx.Float32(-80.0))
    return fmath.exp2(cx * fx.Float32(_LOG2E))


def _sigmoid_f32(x: fx.Float32) -> fx.Float32:
    cx = fx.max(fx.min(x, fx.Float32(40.0)), fx.Float32(-40.0))
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2(cx * fx.Float32(-_LOG2E)))


def _log_f32(x: fx.Float32) -> fx.Float32:
    # ln(x) = log2(x) / log2(e)
    return fmath.log2(x) * fx.Float32(1.0 / _LOG2E)


def _warp_sum_f32(val: fx.Float32) -> fx.Float32:
    return _group_sum_f32(val, 32)


def _scf_if_void(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _block_sum_f32(val: fx.Float32, tid: fx.Int32, smem_red) -> fx.Float32:
    """Block reduction across 256 threads (8 warps) using smem_red[8]."""
    w = _shrui_i32(tid, 5)
    lane = tid & fx.Int32(31)
    ws = _warp_sum_f32(val)

    def _store_w():
        smem_red[w] = ws

    _scf_if_void(lane == fx.Int32(0), _store_w)
    fx.gpu.barrier()
    t = (tid < fx.Int32(8)).select(smem_red[fx.min(tid, fx.Int32(7))], fx.Float32(0.0))

    def _red0():
        tr = _group_sum_f32(t, 8)

        def _store0():
            smem_red[0] = tr

        _scf_if_void(lane == fx.Int32(0), _store0)

    _scf_if_void(w == fx.Int32(0), _red0)
    fx.gpu.barrier()
    return smem_red[0]


# ---------------------------------------------------------------------------
# 1. BlockAttentionResidual & MessageAttentionResidual (up to 5 FP32 sources)
# ---------------------------------------------------------------------------

def make_inkling_attn_res_launcher(dtype_str: str = "fp32"):
    del dtype_str
    block_size = 256

    @fx.struct
    class AttnResShared:
        red: fx.Array[fx.Float32, 8, 16]
        inv: fx.Array[fx.Float32, 8, 16]
        wts: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel
    def _attn_res_kernel(
        S0: fx.Pointer, S1: fx.Pointer, S2: fx.Pointer, S3: fx.Pointer, S4: fx.Pointer,
        Q: fx.Pointer,
        O0: fx.Pointer, O1: fx.Pointer, O2: fx.Pointer, O3: fx.Pointer,
        M: fx.Int32, H: fx.Int32, num_s: fx.Int32, nq: fx.Int32, eps: fx.Float32,
    ):
        m = fx.block_idx.x
        qi = fx.block_idx.y
        tid = fx.thread_idx.x
        if m < M and qi < nq:
            smem = fx.SharedAllocator().allocate(AttnResShared).peek()
            base = m * H
            q_base = qi * H
            inv_h = fx.Float32(1.0) / H.to(fx.Float32)
            scale = fmath.rsqrt(H.to(fx.Float32))

            ptrs = (S0, S1, S2, S3, S4)
            # Compute inv_rms[s] and logit[s] for each source s in 0..num_s-1.
            for s in range_constexpr(5):
                if fx.Int32(s) < num_s:
                    sp = ptrs[s]
                    p_sq = fx.Float32(0.0)
                    p_dot = fx.Float32(0.0)
                    for c in fx.range(tid, H, block_size):
                        xv = sp[base + c]
                        p_sq = p_sq + xv * xv
                        p_dot = p_dot + xv * Q[q_base + c]
                    tot_sq = _block_sum_f32(p_sq, tid, smem.red)
                    tot_dot = _block_sum_f32(p_dot, tid, smem.red)
                    if tid == fx.Int32(0):
                        inv_r = fmath.rsqrt(tot_sq * inv_h + eps)
                        smem.inv[s] = inv_r
                        smem.wts[s] = tot_dot * inv_r * scale
                    fx.gpu.barrier()

            # Softmax over s in 0..num_s-1 on thread 0.
            if tid == fx.Int32(0):
                mx = fx.Float32(-1e30)
                for s in range_constexpr(5):
                    if fx.Int32(s) < num_s:
                        mx = fx.max(mx, smem.wts[s])
                se = fx.Float32(0.0)
                for s in range_constexpr(5):
                    if fx.Int32(s) < num_s:
                        ev = _exp_f32(smem.wts[s] - mx)
                        smem.wts[s] = ev
                        se = se + ev
                inv_se = fx.Float32(1.0) / se
                for s in range_constexpr(5):
                    if fx.Int32(s) < num_s:
                        smem.wts[s] = smem.wts[s] * inv_se
            fx.gpu.barrier()

            w0 = smem.wts[0] * smem.inv[0]
            w1 = smem.wts[1] * smem.inv[1]
            w2 = smem.wts[2] * smem.inv[2]
            w3 = smem.wts[3] * smem.inv[3]
            w4 = smem.wts[4] * smem.inv[4]
            for c in fx.range(tid, H, block_size):
                acc = w0 * S0[base + c]
                acc = acc + (num_s > fx.Int32(1)).select(w1 * S1[base + c], fx.Float32(0.0))
                acc = acc + (num_s > fx.Int32(2)).select(w2 * S2[base + c], fx.Float32(0.0))
                acc = acc + (num_s > fx.Int32(3)).select(w3 * S3[base + c], fx.Float32(0.0))
                acc = acc + (num_s > fx.Int32(4)).select(w4 * S4[base + c], fx.Float32(0.0))
                if qi == fx.Int32(0):
                    O0[base + c] = acc
                elif qi == fx.Int32(1):
                    O1[base + c] = acc
                elif qi == fx.Int32(2):
                    O2[base + c] = acc
                else:
                    O3[base + c] = acc

    @flyc.jit
    def launch(
        S0: fx.Pointer, S1: fx.Pointer, S2: fx.Pointer, S3: fx.Pointer, S4: fx.Pointer,
        Q: fx.Pointer,
        O0: fx.Pointer, O1: fx.Pointer, O2: fx.Pointer, O3: fx.Pointer,
        M: fx.Int32, H: fx.Int32, num_s: fx.Int32, nq: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _attn_res_kernel(S0, S1, S2, S3, S4, Q, O0, O1, O2, O3, M, H, num_s, nq, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), fx.max(nq, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (pf, pf, pf, pf, pf, pf, pf, pf, pf, pf,
                fx.Int32(1), fx.Int32(2304), fx.Int32(2), fx.Int32(1), fx.Float32(1e-6),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2. Fused MessageGate: (1 - tanh(forget(g))) * hs + tanh(gain(g)) * msg
#    where g = down(bf16(cat(unw_rms(hs), unw_rms(msg)))).float()
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_launcher(dtype_str: str = "fp32"):
    del dtype_str
    block_size = 256
    # Max H supported in LDS = 2304 (cat = 4608 BF16 = 9216 bytes).

    @fx.struct
    class MsgGateShared:
        red: fx.Array[fx.Float32, 8, 16]
        cat_bf16: fx.Array[fx.BFloat16, 4608, 16]
        g: fx.Array[fx.Float32, 64, 16]

    @flyc.kernel
    def _msg_gate_kernel(
        HS: fx.Pointer, MSG: fx.Pointer,
        DOWN_W: fx.Pointer,   # BF16 [R, 2*H]
        FORGET_W: fx.Pointer, # FP32 [H, R]
        GAIN_W: fx.Pointer,   # FP32 [H, R]
        OUT: fx.Pointer,      # FP32 [M, H]
        M: fx.Int32, H: fx.Int32, R: fx.Int32, eps: fx.Float32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        if m < M:
            smem = fx.SharedAllocator().allocate(MsgGateShared).peek()
            base = m * H
            inv_h = fx.Float32(1.0) / H.to(fx.Float32)
            sq_h = fx.Float32(0.0)
            sq_m = fx.Float32(0.0)
            for c in fx.range(tid, H, block_size):
                hv = HS[base + c]
                mv = MSG[base + c]
                sq_h = sq_h + hv * hv
                sq_m = sq_m + mv * mv
            tot_h = _block_sum_f32(sq_h, tid, smem.red)
            tot_m = _block_sum_f32(sq_m, tid, smem.red)
            inv_rh = fmath.rsqrt(tot_h * inv_h + eps)
            inv_rm = fmath.rsqrt(tot_m * inv_h + eps)
            for c in fx.range(tid, H, block_size):
                smem.cat_bf16[c] = (HS[base + c] * inv_rh).to(fx.BFloat16)
                smem.cat_bf16[H + c] = (MSG[base + c] * inv_rm).to(fx.BFloat16)
            fx.gpu.barrier()

            H2 = H + H
            # 8 warps compute rows r = warp, warp+8, ... of DOWN_W @ cat_bf16.
            for r in fx.range(warp, R, 8):
                w_row = r * H2
                acc = fx.Float32(0.0)
                for c in fx.range(lane, H2, 32):
                    cv = smem.cat_bf16[c].to(fx.Float32)
                    wv = DOWN_W[w_row + c].to(fx.Float32)
                    acc = acc + cv * wv
                acc = _warp_sum_f32(acc)
                if lane == fx.Int32(0):
                    # HF casts down_proj output to BF16 (linear dtype) before .float()
                    smem.g[r] = acc.to(fx.BFloat16).to(fx.Float32)
            fx.gpu.barrier()

            # Compute forget & gain gates and mix in FP32.
            for h in fx.range(tid, H, block_size):
                w_row = h * R
                fa = fx.Float32(0.0)
                ga = fx.Float32(0.0)
                for r in fx.range(0, R, 1):
                    gv = smem.g[r]
                    fa = fa + FORGET_W[w_row + r] * gv
                    ga = ga + GAIN_W[w_row + r] * gv
                fg = _tanh_f32(fa)
                mg = _tanh_f32(ga)
                OUT[base + h] = (fx.Float32(1.0) - fg) * HS[base + h] + mg * MSG[base + h]

    @flyc.jit
    def launch(
        HS: fx.Pointer, MSG: fx.Pointer,
        DOWN_W: fx.Pointer, FORGET_W: fx.Pointer, GAIN_W: fx.Pointer,
        OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, R: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _msg_gate_kernel(HS, MSG, DOWN_W, FORGET_W, GAIN_W, OUT, M, H, R, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pf, pf, pb, pf, pf, pf,
                fx.Int32(1), fx.Int32(2304), fx.Int32(64), fx.Float32(1e-6),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3. Ring-buffered ShortConvolution (static K=4 & dynamic K=4)
#    Parallelized along M (TILE_M=8) with a tiny race-free state-commit pass
#    for M > 1 so multi-chunk prompts (e.g. p0=1024, M=1024, state_w=16) never
#    clobber prior lag slots before block_idx.y==0 reads them.
# ---------------------------------------------------------------------------

def make_inkling_shortconv_launcher(dtype_str: str = "bf16", dynamic: int = 0):
    elem_ty = fx.BFloat16 if dtype_str == "bf16" else fx.Float32
    block_size = 256
    TILE_M = 8
    inv_scale = float(1.0 / (9.0 ** 0.5)) if dynamic else float(1.0 / (5.0 ** 0.5))

    @flyc.kernel
    def _shortconv_kernel(
        X: fx.Pointer,        # elem_ty [M, C]
        W_STAT: fx.Pointer,   # FP32 [C, 4] (static, Conv1d order) or [4, C] (dynamic, lag order)
        DYN_W: fx.Pointer,    # BF16 [M, n_heads*4] (unused when dynamic==0)
        STATE: fx.Pointer,    # FP32 [state_w, C] (read-only when commit_inline==0)
        POS: fx.Pointer,      # INT32 [M]
        Y: fx.Pointer,        # elem_ty [M, C]
        M: fx.Int32, C: fx.Int32, head_dim: fx.Int32, n_heads: fx.Int32, state_w: fx.Int32,
        commit_inline: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        m0 = fx.block_idx.y * fx.Int32(TILE_M)
        if c < C and m0 < M:
            mask = state_w - fx.Int32(1)
            m_end = fx.min(m0 + fx.Int32(TILE_M), M)
            p0 = POS[0]

            def _load_lag(lag_i):
                sm = m0 - fx.Int32(lag_i)
                if_x = scf.IfOp((sm >= fx.Int32(0)).ir_value(), [ir.F32Type.get()], has_else=True)
                with ir.InsertionPoint(if_x.then_block):
                    ps = POS[sm]
                    v = (ps >= fx.Int32(0)).select(X[sm * C + c].to(fx.Float32), fx.Float32(0.0))
                    scf.yield_([v.ir_value()])
                with ir.InsertionPoint(if_x.else_block):
                    pl = p0 + sm
                    v = (pl >= fx.Int32(0)).select(
                        STATE[(fx.max(pl, fx.Int32(0)) & mask) * C + c], fx.Float32(0.0))
                    scf.yield_([v.ir_value()])
                return fx.Float32(if_x.results[0])

            s1 = _load_lag(1)
            s2 = _load_lag(2)
            s3 = _load_lag(3)

            if const_expr(dynamic == 0):
                wb = c * fx.Int32(4)
                w3 = W_STAT[wb]
                w2 = W_STAT[wb + fx.Int32(1)]
                w1 = W_STAT[wb + fx.Int32(2)]
                w0 = W_STAT[wb + fx.Int32(3)]
            else:
                sw0 = W_STAT[c]
                sw1 = W_STAT[C + c]
                sw2 = W_STAT[C * fx.Int32(2) + c]
                sw3 = W_STAT[C * fx.Int32(3) + c]
                hh = c // head_dim
                dyn_stride = n_heads * fx.Int32(4)

            def _step(m, st):
                st1, st2, st3 = st[0], st[1], st[2]
                pm = POS[m]
                valid = pm >= fx.Int32(0)
                xv = valid.select(X[m * C + c].to(fx.Float32), fx.Float32(0.0))
                if const_expr(dynamic == 0):
                    conv = xv * w0 + st1 * w1 + st2 * w2 + st3 * w3
                else:
                    db = m * dyn_stride + hh * fx.Int32(4)
                    d0 = sw0 + DYN_W[db].to(fx.Float32)
                    d1 = sw1 + DYN_W[db + fx.Int32(1)].to(fx.Float32)
                    d2 = sw2 + DYN_W[db + fx.Int32(2)].to(fx.Float32)
                    d3 = sw3 + DYN_W[db + fx.Int32(3)].to(fx.Float32)
                    conv = xv * d0 + st1 * d1 + st2 * d2 + st3 * d3
                out_v = valid.select((conv + xv) * fx.Float32(inv_scale), fx.Float32(0.0))
                Y[m * C + c] = out_v.to(elem_ty)
                return [
                    valid.select(xv, st1),
                    valid.select(st1, st2),
                    valid.select(st2, st3),
                ]

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, m0.ir_value()),
                arith.index_cast(idx_ty, m_end.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                [s1.ir_value(), s2.ir_value(), s3.ir_value()],
            )
            with ir.InsertionPoint(for_op.body):
                iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                ia = [fx.Float32(for_op.inner_iter_args[0]), fx.Float32(for_op.inner_iter_args[1]),
                      fx.Float32(for_op.inner_iter_args[2])]
                nxt = _step(iv, ia)
                scf.yield_([v.ir_value() for v in nxt])

            r0 = fx.Float32(for_op.results[0])
            r1 = fx.Float32(for_op.results[1])
            r2 = fx.Float32(for_op.results[2])

            def _commit_inline():
                pm0 = POS[m0]
                def _do_c():
                    for_last = scf.ForOp(
                        arith.index_cast(idx_ty, m0.ir_value()),
                        arith.index_cast(idx_ty, m_end.ir_value()),
                        arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                        [fx.Int32(-1).ir_value()],
                    )
                    with ir.InsertionPoint(for_last.body):
                        iv = fx.Int32(arith.index_cast(i32_ty, for_last.induction_variable))
                        pv = POS[iv]
                        cur_lp = fx.Int32(for_last.inner_iter_args[0])
                        scf.yield_([(pv >= fx.Int32(0)).select(pv, cur_lp).ir_value()])
                    lp = fx.Int32(for_last.results[0])
                    _scf_if_void(lp >= fx.Int32(0), lambda: STATE.__setitem__((lp & mask) * C + c, r0))
                    _scf_if_void(lp >= fx.Int32(1), lambda: STATE.__setitem__(((lp - fx.Int32(1)) & mask) * C + c, r1))
                    _scf_if_void(lp >= fx.Int32(2), lambda: STATE.__setitem__(((lp - fx.Int32(2)) & mask) * C + c, r2))
                _scf_if_void(pm0 >= fx.Int32(0), _do_c)

            _scf_if_void(commit_inline != fx.Int32(0), _commit_inline)

    @flyc.kernel
    def _shortconv_commit_kernel(
        X: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer,
        M: fx.Int32, C: fx.Int32, state_w: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < C and M > fx.Int32(0):
            mask = state_w - fx.Int32(1)
            # Fixed-step binary search for last valid index (covers M <= 65536, branchless).
            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            bs = scf.ForOp(
                arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
                arith.index_cast(idx_ty, fx.Int32(16).ir_value()),
                arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                [fx.Int32(0).ir_value(), M.ir_value()],
            )
            with ir.InsertionPoint(bs.body):
                cl = fx.Int32(bs.inner_iter_args[0])
                ch = fx.Int32(bs.inner_iter_args[1])
                mid = _shrui_i32(cl + ch, 1)
                in_b = (cl < ch) & (mid < M)
                safe_m = fx.min(mid, M - fx.Int32(1))
                pos_ok = in_b & (POS[safe_m] >= fx.Int32(0))
                nl = pos_ok.select(mid + fx.Int32(1), cl)
                nh = (in_b & (POS[safe_m] < fx.Int32(0))).select(mid, ch)
                scf.yield_([nl.ir_value(), nh.ir_value()])
            last_m = fx.Int32(bs.results[0]) - fx.Int32(1)
            for back in range_constexpr(3):
                idx_m = last_m - fx.Int32(back)
                if idx_m >= fx.Int32(0):
                    pm = POS[idx_m]
                    if pm >= fx.Int32(0):
                        STATE[(pm & mask) * C + c] = X[idx_m * C + c].to(fx.Float32)

    @flyc.jit
    def launch(
        X: fx.Pointer, W_STAT: fx.Pointer, DYN_W: fx.Pointer,
        STATE: fx.Pointer, POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32, head_dim: fx.Int32, n_heads: fx.Int32, state_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        gy = (M + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
        inline_c = (gy == fx.Int32(1)).select(fx.Int32(1), fx.Int32(0))
        _shortconv_kernel(X, W_STAT, DYN_W, STATE, POS, Y, M, C, head_dim, n_heads, state_w, inline_c).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )
        _scf_if_void(gy > fx.Int32(1), lambda: _shortconv_commit_kernel(X, STATE, POS, M, C, state_w).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        ))

    def sample_args():
        pe = flyc.from_c_void_p(elem_ty, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pe, pf, pb, pf, pi, pe,
                fx.Int32(1), fx.Int32(2304), fx.Int32(128), fx.Int32(8), fx.Int32(16),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 4. L2Clip / ScaledL2Clip / LogScaledL2Clip / Unweighted RMSNorm
#    mode=0: optional scale + L2Clip(thresh) + optional log_scale (Q / rel)
#    mode=1: L2Clip(thresh) (K)
#    mode=2: Unweighted RMSNorm(eps) (V)
# ---------------------------------------------------------------------------

def make_inkling_norm_clip_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 128  # 4 warps -> 4 (m, h) vectors per CTA

    @flyc.kernel
    def _norm_clip_kernel(
        X: fx.Pointer,      # BF16 [M, NH, D]
        SCALE: fx.Pointer,  # BF16 [NH, D] (unused when use_scale==0)
        POS: fx.Pointer,    # INT32 [M] (unused when use_log==0)
        Y: fx.Pointer,      # BF16 [M, NH, D]
        M: fx.Int32, NH: fx.Int32, D: fx.Int32,
        mode: fx.Int32, use_scale: fx.Int32, use_log: fx.Int32,
        thresh: fx.Float32, alpha: fx.Float32, n_floor: fx.Float32, eps: fx.Float32,
    ):
        warp = _shrui_i32(fx.thread_idx.x, 5)
        lane = fx.thread_idx.x & fx.Int32(31)
        idx = fx.block_idx.x * fx.Int32(4) + warp
        total = M * NH
        if idx < total:
            m = idx // NH
            h = idx % NH
            base = idx * D
            s_base = h * D
            sq = fx.Float32(0.0)
            apply_sc = (mode == fx.Int32(0)) & (use_scale != fx.Int32(0))
            for d in fx.range(lane, D, 32):
                xv = X[base + d].to(fx.Float32)
                sv = apply_sc.select(SCALE[s_base + d].to(fx.Float32), fx.Float32(1.0))
                v = xv * sv
                sq = sq + v * v
            tot = _warp_sum_f32(sq)
            rms_mul = fmath.rsqrt(tot / D.to(fx.Float32) + eps)
            clip_mul = fx.min(fx.Float32(1.0), thresh / (fmath.sqrt(tot) + fx.Float32(1e-6)))
            ratio = fx.max((POS[m].to(fx.Float32) + fx.Float32(1.0)) / n_floor, fx.Float32(1.0))
            tau = fx.Float32(1.0) + alpha * _log_f32(ratio)
            apply_log = (mode == fx.Int32(0)) & (use_log != fx.Int32(0))
            clip_mul = clip_mul * apply_log.select(tau, fx.Float32(1.0))
            mul = (mode == fx.Int32(2)).select(rms_mul, clip_mul)
            for d in fx.range(lane, D, 32):
                xv = X[base + d].to(fx.Float32)
                sv = apply_sc.select(SCALE[s_base + d].to(fx.Float32), fx.Float32(1.0))
                Y[base + d] = (xv * sv * mul).to(fx.BFloat16)

    @flyc.jit
    def launch(
        X: fx.Pointer, SCALE: fx.Pointer, POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, NH: fx.Int32, D: fx.Int32,
        mode: fx.Int32, use_scale: fx.Int32, use_log: fx.Int32,
        thresh: fx.Float32, alpha: fx.Float32, n_floor: fx.Float32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total = M * NH
        gx = (total + fx.Int32(3)) // fx.Int32(4)
        _norm_clip_kernel(X, SCALE, POS, Y, M, NH, D, mode, use_scale, use_log,
                          thresh, alpha, n_floor, eps).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pi, pb,
                fx.Int32(1), fx.Int32(24), fx.Int32(128),
                fx.Int32(0), fx.Int32(1), fx.Int32(0),
                fx.Float32(22.627417), fx.Float32(0.1), fx.Float32(8192.0), fx.Float32(1e-6),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 5. BF16 KV cache append (supports linear full cache or ring sliding cache)
# ---------------------------------------------------------------------------

def make_inkling_kv_append_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 256

    @flyc.kernel
    def _kv_append_kernel(
        K: fx.Pointer, V: fx.Pointer,
        KC: fx.Pointer, VC: fx.Pointer,
        POS: fx.Pointer,
        M: fx.Int32, KVH: fx.Int32, D: fx.Int32, kv_cap: fx.Int32,
    ):
        row = KVH * D
        total = M * row
        tid = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if tid < total:
            m = tid // row
            off = tid % row
            p = POS[m]
            if p >= fx.Int32(0):
                slot = p % kv_cap
                dst = slot * row + off
                KC[dst] = K[tid]
                VC[dst] = V[tid]

    @flyc.jit
    def launch(
        K: fx.Pointer, V: fx.Pointer, KC: fx.Pointer, VC: fx.Pointer, POS: fx.Pointer,
        M: fx.Int32, KVH: fx.Int32, D: fx.Int32, kv_cap: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total = M * KVH * D
        gx = (total + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kv_append_kernel(K, V, KC, VC, POS, M, KVH, D, kv_cap).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pb, pi,
                fx.Int32(1), fx.Int32(8), fx.Int32(128), fx.Int32(1024),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 6. Inkling GQA attention: dynamic relative bias + sink + fused gate_attn
#    1 warp per (m, h); head_dim=128 (4 elems/lane), d_rel=16.
# ---------------------------------------------------------------------------

def make_inkling_sdpa_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 128  # 4 warps = 4 (m, h) heads per CTA

    @flyc.kernel
    def _sdpa_kernel(
        Q: fx.Pointer,        # BF16 [M, NH, 128]
        KC: fx.Pointer,       # BF16 [kv_cap, KVH, 128]
        VC: fx.Pointer,       # BF16 [kv_cap, KVH, 128]
        REL: fx.Pointer,      # BF16 [M, NH, 16]
        REL_PROJ: fx.Pointer, # BF16 [16, rel_extent]
        SINKS: fx.Pointer,    # BF16 [M, NH]
        GATE: fx.Pointer,     # BF16 [M, NH * 128]
        POS: fx.Pointer,      # INT32 [M]
        OUT: fx.Pointer,      # BF16 [M, NH * 128]
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32, D: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32, d_rel: fx.Int32,
        scaling: fx.Float32,
    ):
        warp = _shrui_i32(fx.thread_idx.x, 5)
        lane = fx.thread_idx.x & fx.Int32(31)
        idx = fx.block_idx.x * fx.Int32(4) + warp
        total = M * NH
        if idx < total:
            m = idx // NH
            h = idx % NH
            gqa = NH // KVH
            kvh = h // gqa
            q_pos = POS[m]
            lo = (sliding_w > fx.Int32(0)).select(
                fx.max(fx.Int32(0), q_pos - sliding_w + fx.Int32(1)), fx.Int32(0))

            # Assume D == 128 -> 4 elements per lane in wave32.
            q_base = idx * D
            q0 = Q[q_base + lane].to(fx.Float32) * scaling
            q1 = Q[q_base + lane + fx.Int32(32)].to(fx.Float32) * scaling
            q2 = Q[q_base + lane + fx.Int32(64)].to(fx.Float32) * scaling
            q3 = Q[q_base + lane + fx.Int32(96)].to(fx.Float32) * scaling

            # Preload rel_states[m, h, lane] (lane < d_rel <= 32).
            r_in = lane < d_rel
            r_val = r_in.select(REL[idx * d_rel + fx.min(lane, d_rel - fx.Int32(1))].to(fx.Float32), fx.Float32(0.0))

            # Online softmax initialized with attention sink (value = 0).
            m_init = SINKS[idx].to(fx.Float32)
            l_init = fx.Float32(1.0)
            a0 = fx.Float32(0.0)
            a1 = fx.Float32(0.0)
            a2 = fx.Float32(0.0)
            a3 = fx.Float32(0.0)
            kv_row = KVH * D

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, lo.ir_value()),
                arith.index_cast(idx_ty, (q_pos + fx.Int32(1)).ir_value()),
                arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                [m_init.ir_value(), l_init.ir_value(),
                 a0.ir_value(), a1.ir_value(), a2.ir_value(), a3.ir_value()],
            )
            with ir.InsertionPoint(for_op.body):
                kp = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                cur_m = fx.Float32(for_op.inner_iter_args[0])
                cur_l = fx.Float32(for_op.inner_iter_args[1])
                ca0 = fx.Float32(for_op.inner_iter_args[2])
                ca1 = fx.Float32(for_op.inner_iter_args[3])
                ca2 = fx.Float32(for_op.inner_iter_args[4])
                ca3 = fx.Float32(for_op.inner_iter_args[5])

                slot = kp % kv_cap
                kb = slot * kv_row + kvh * D
                dp = (q0 * KC[kb + lane].to(fx.Float32)
                      + q1 * KC[kb + lane + fx.Int32(32)].to(fx.Float32)
                      + q2 * KC[kb + lane + fx.Int32(64)].to(fx.Float32)
                      + q3 * KC[kb + lane + fx.Int32(96)].to(fx.Float32))
                score = _warp_sum_f32(dp)

                dist = q_pos - kp
                # Compute relative bias dot(rel_states, rel_proj[:, dist]) when 0 <= dist < rel_extent.
                d_in = (dist >= fx.Int32(0)) & (dist < rel_extent) & r_in
                safe_d = fx.min(fx.max(dist, fx.Int32(0)), rel_extent - fx.Int32(1))
                safe_l = fx.min(lane, d_rel - fx.Int32(1))
                rb_part = d_in.select(r_val * REL_PROJ[safe_l * rel_extent + safe_d].to(fx.Float32), fx.Float32(0.0))
                score = score + _warp_sum_f32(rb_part)

                nm = fx.max(cur_m, score)
                alpha = _exp_f32(cur_m - nm)
                p = _exp_f32(score - nm)
                nl = cur_l * alpha + p
                na0 = ca0 * alpha + p * VC[kb + lane].to(fx.Float32)
                na1 = ca1 * alpha + p * VC[kb + lane + fx.Int32(32)].to(fx.Float32)
                na2 = ca2 * alpha + p * VC[kb + lane + fx.Int32(64)].to(fx.Float32)
                na3 = ca3 * alpha + p * VC[kb + lane + fx.Int32(96)].to(fx.Float32)
                scf.yield_([nm.ir_value(), nl.ir_value(),
                            na0.ir_value(), na1.ir_value(), na2.ir_value(), na3.ir_value()])

            fl = fx.Float32(for_op.results[1])
            inv_l = fx.Float32(1.0) / fl
            fa0 = fx.Float32(for_op.results[2]) * inv_l
            fa1 = fx.Float32(for_op.results[3]) * inv_l
            fa2 = fx.Float32(for_op.results[4]) * inv_l
            fa3 = fx.Float32(for_op.results[5]) * inv_l
            # Apply sigmoid gate_attn directly before BF16 output store.
            g0 = _sigmoid_f32(GATE[q_base + lane].to(fx.Float32))
            g1 = _sigmoid_f32(GATE[q_base + lane + fx.Int32(32)].to(fx.Float32))
            g2 = _sigmoid_f32(GATE[q_base + lane + fx.Int32(64)].to(fx.Float32))
            g3 = _sigmoid_f32(GATE[q_base + lane + fx.Int32(96)].to(fx.Float32))
            OUT[q_base + lane] = (fa0 * g0).to(fx.BFloat16)
            OUT[q_base + lane + fx.Int32(32)] = (fa1 * g1).to(fx.BFloat16)
            OUT[q_base + lane + fx.Int32(64)] = (fa2 * g2).to(fx.BFloat16)
            OUT[q_base + lane + fx.Int32(96)] = (fa3 * g3).to(fx.BFloat16)

    @flyc.jit
    def launch(
        Q: fx.Pointer, KC: fx.Pointer, VC: fx.Pointer,
        REL: fx.Pointer, REL_PROJ: fx.Pointer, SINKS: fx.Pointer, GATE: fx.Pointer,
        POS: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32, D: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32, d_rel: fx.Int32,
        scaling: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total = M * NH
        gx = (total + fx.Int32(3)) // fx.Int32(4)
        _sdpa_kernel(Q, KC, VC, REL, REL_PROJ, SINKS, GATE, POS, OUT,
                     M, NH, KVH, D, kv_cap, sliding_w, rel_extent, d_rel, scaling).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pb, pi, pb,
                fx.Int32(1), fx.Int32(24), fx.Int32(8), fx.Int32(128),
                fx.Int32(1024), fx.Int32(1024), fx.Int32(1024), fx.Int32(16),
                fx.Float32(1.0 / (128.0 ** 0.5)),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 7. Interleaved per-row INT8 MoE (L20-23 MXFP8->INT8) with SoftcappedSwiGLU
#    Uses exact same sdot4 streaming pattern as nvfp4.py!
# ---------------------------------------------------------------------------

def make_inkling_moe_i8_w13_silu_launcher(
    dtype_str: str = "bf16",
    lane_group: int = 16,
    rows_per_warp: int = 4,
    warps_per_block: int = 4,
    cache_mod: int = 3,
):
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32
    groups_per_warp = 32 // lane_group
    rows_per_group = rows_per_warp * lane_group // 32
    assert rows_per_group >= 2 and rows_per_group % 2 == 0 and groups_per_warp * rows_per_group == rows_per_warp

    @flyc.kernel
    def _w13_i8_kernel(
        XQ: fx.Pointer,    # INT32 [M, K/4]
        XS: fx.Pointer,    # FP32  [M, 1] (per-token)
        IDS: fx.Pointer,   # INT32 [M, top_k]
        W13: fx.Pointer,   # INT32 [E, 2*I, K/4]
        WS13: fx.Pointer,  # FP16  [E, 2*I]
        MID: fx.Pointer,   # BF16  [M * top_k, I]
        M: fx.Int32, top_k: fx.Int32, I: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32, E: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg_id = lane // fx.Int32(lane_group)
        lg_lane = lane & fx.Int32(lane_group - 1)
        N = I + I
        mk = fx.block_idx.y
        m = mk // top_k
        e = IDS[mk]
        row_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp) + lg_id * fx.Int32(rows_per_group)
        if mk < M * top_k and row_base < N and e >= fx.Int32(0) and e < E:
            k_w4 = _shrui_i32(K, 2)
            k_u4 = _shrui_i32(K, 4)  # 16 int8 = 4 int32 words = 1 uint4 load
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W13, fx.make_layout(E * N * k_w4, 1)))
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_row0 = (e * N + row_base) * k_u4
            x_row0 = m * k_u4

            def _body(g, accs):
                xv = _load_vec(x_atom, 4, fx.Int32, x_d, x_row0 + g)
                nxt = []
                for r in range_constexpr(rows_per_group):
                    wv = _load_vec(w_atom, 4, fx.Int32, w_d, w_row0 + fx.Int32(r) * k_u4 + g)
                    a = accs[r]
                    for j in range_constexpr(4):
                        a = _sdot4_i32(xv[j], wv[j], a)
                    nxt.append(a)
                return nxt

            zeros = [fx.Int32(0) for _ in range_constexpr(rows_per_group)]
            accs = _scf_for(lg_lane, k_u4, fx.Int32(lane_group), zeros, _body)
            xs_v = XS[m]
            out_base = mk * I + _shrui_i32(row_base, 1)
            for p_i in range_constexpr(rows_per_group // 2):
                gi = accs[p_i * 2]
                ui = accs[p_i * 2 + 1]
                d_g = _group_sum_f32(_i32_to_f32(gi), lane_group) * xs_v * WS13[e * N + row_base + fx.Int32(p_i * 2)].to(fx.Float32)
                d_u = _group_sum_f32(_i32_to_f32(ui), lane_group) * xs_v * WS13[e * N + row_base + fx.Int32(p_i * 2 + 1)].to(fx.Float32)
                if lg_lane == fx.Int32(0):
                    MID[out_base + fx.Int32(p_i)] = _softcap_swiglu(d_g, d_u, gate_cap, up_cap).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, IDS: fx.Pointer,
        W13: fx.Pointer, WS13: fx.Pointer, MID: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, I: fx.Int32, K: fx.Int32,
        gate_cap: fx.Float32, up_cap: fx.Float32, E: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        N = I + I
        rpcta = fx.Int32(warps_per_block * rows_per_warp)
        gx = (N + rpcta - fx.Int32(1)) // rpcta
        _w13_i8_kernel(XQ, XS, IDS, W13, WS13, MID, M, top_k, I, K, gate_cap, up_cap, E).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M * top_k, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pi, pf, pi, pi, ph, pb,
                fx.Int32(1), fx.Int32(8), fx.Int32(1152), fx.Int32(2304),
                fx.Float32(4.0), fx.Float32(25.0), fx.Int32(128),
                fx.Stream(None))

    return launch, sample_args


def make_inkling_moe_i8_w2_reduce_launcher(
    dtype_str: str = "bf16",
    lane_group: int = 16,
    rows_per_warp: int = 2,
    warps_per_block: int = 4,
    cache_mod: int = 1,
):
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32
    groups_per_warp = 32 // lane_group
    rows_per_group = rows_per_warp * lane_group // 32
    assert rows_per_group >= 1 and groups_per_warp * rows_per_group == rows_per_warp

    @flyc.kernel
    def _w2_i8_kernel(
        XQ: fx.Pointer,      # INT32 [M * top_k, K/4]
        XS: fx.Pointer,      # FP32  [M * top_k, 1]
        IDS: fx.Pointer,     # INT32 [M, top_k]
        WEIGHTS: fx.Pointer, # FP32  [M, top_k]
        W2: fx.Pointer,      # INT32 [E, H, K/4]
        WS2: fx.Pointer,     # FP16  [E, H]
        OUT: fx.Pointer,     # BF16  [M, H]
        M: fx.Int32, top_k: fx.Int32, H: fx.Int32, K: fx.Int32, E: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg_id = lane // fx.Int32(lane_group)
        lg_lane = lane & fx.Int32(lane_group - 1)
        row_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp) + lg_id * fx.Int32(rows_per_group)
        m = fx.block_idx.y
        if m < M and row_base < H:
            k_w4 = _shrui_i32(K, 2)
            k_u4 = _shrui_i32(K, 4)
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W2, fx.make_layout(E * H * k_w4, 1)))
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * top_k * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

            def _slot(k_i, accs_f):
                mk_i = m * top_k + k_i
                e_raw = IDS[mk_i]
                e_ok = (e_raw >= fx.Int32(0)) & (e_raw < E)
                e = fx.min(fx.max(e_raw, fx.Int32(0)), E - fx.Int32(1))
                rw = e_ok.select(WEIGHTS[mk_i] * XS[mk_i], fx.Float32(0.0))
                w_row0 = (e * H + row_base) * k_u4
                x_row0 = mk_i * k_u4

                def _body(g, accs):
                    xv = _load_vec(x_atom, 4, fx.Int32, x_d, x_row0 + g)
                    nxt = []
                    for r in range_constexpr(rows_per_group):
                        wv = _load_vec(w_atom, 4, fx.Int32, w_d, w_row0 + fx.Int32(r) * k_u4 + g)
                        a = accs[r]
                        for j in range_constexpr(4):
                            a = _sdot4_i32(xv[j], wv[j], a)
                        nxt.append(a)
                    return nxt

                zeros = [fx.Int32(0) for _ in range_constexpr(rows_per_group)]
                loc = _scf_for(lg_lane, k_u4, fx.Int32(lane_group), zeros, _body)
                return [accs_f[r] + _i32_to_f32(loc[r]) * rw * WS2[e * H + row_base + fx.Int32(r)].to(fx.Float32)
                        for r in range_constexpr(rows_per_group)]

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            init_f = [fx.Float32(0.0).ir_value() for _ in range_constexpr(rows_per_group)]
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
                arith.index_cast(idx_ty, top_k.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                init_f,
            )
            with ir.InsertionPoint(for_op.body):
                ki = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                cur = [fx.Float32(a) for a in for_op.inner_iter_args]
                nxt = _slot(ki, cur)
                scf.yield_([v.ir_value() for v in nxt])
            for r in range_constexpr(rows_per_group):
                v = _group_sum_f32(fx.Float32(for_op.results[r]), lane_group)
                if lg_lane == fx.Int32(0):
                    OUT[m * H + row_base + fx.Int32(r)] = v.to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, IDS: fx.Pointer, WEIGHTS: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, H: fx.Int32, K: fx.Int32, E: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rpcta = fx.Int32(warps_per_block * rows_per_warp)
        gx = (H + rpcta - fx.Int32(1)) // rpcta
        _w2_i8_kernel(XQ, XS, IDS, WEIGHTS, W2, WS2, OUT, M, top_k, H, K, E).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pi, pf, pi, pf, pi, ph, pb,
                fx.Int32(1), fx.Int32(8), fx.Int32(2304), fx.Int32(1152), fx.Int32(128),
                fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 8. Softcap + small FP32/BF16 helpers
# ---------------------------------------------------------------------------

def make_inkling_softcap_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 256

    @flyc.kernel
    def _softcap_kernel(X: fx.Pointer, Y: fx.Pointer, N: fx.Int32, cap: fx.Float32):
        i = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if i < N:
            v = X[i].to(fx.Float32)
            Y[i] = (cap * _tanh_f32(v / cap)).to(fx.BFloat16)

    @flyc.jit
    def launch(X: fx.Pointer, Y: fx.Pointer, N: fx.Int32, cap: fx.Float32,
               stream: fx.Stream = fx.Stream(None)):
        gx = (N + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _softcap_kernel(X, Y, N, cap).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, fx.Int32(200058), fx.Float32(30.0), fx.Stream(None))

    return launch, sample_args


def make_inkling_cast_launcher(src_dtype: str = "fp32", dst_dtype: str = "bf16"):
    st = fx.Float32 if src_dtype == "fp32" else fx.BFloat16
    dt = fx.BFloat16 if dst_dtype == "bf16" else fx.Float32
    block_size = 256

    @flyc.kernel
    def _cast_kernel(X: fx.Pointer, Y: fx.Pointer, N: fx.Int32):
        i = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if i < N:
            Y[i] = X[i].to(dt)

    @flyc.jit
    def launch(X: fx.Pointer, Y: fx.Pointer, N: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        gx = (N + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _cast_kernel(X, Y, N).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        ps = flyc.from_c_void_p(st, None, assumed_align=16)
        pd = flyc.from_c_void_p(dt, None, assumed_align=16)
        return (ps, pd, fx.Int32(2304), fx.Stream(None))

    return launch, sample_args


def make_inkling_rmsnorm_f32_launcher(dtype_str: str = "bf16", out_bf16: int = 1):
    """FP32 residual input -> RMSNorm(BF16 weight, FP32 math) -> BF16 (or FP32) output."""
    del dtype_str
    ot = fx.BFloat16 if out_bf16 else fx.Float32
    block_size = 256

    @fx.struct
    class RmsF32Shared:
        red: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel
    def _rms_kernel(X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
                    M: fx.Int32, H: fx.Int32, eps: fx.Float32):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        if m < M:
            smem = fx.SharedAllocator().allocate(RmsF32Shared).peek()
            base = m * H
            sq = fx.Float32(0.0)
            for c in fx.range(tid, H, block_size):
                v = X[base + c]
                sq = sq + v * v
            tot = _block_sum_f32(sq, tid, smem.red)
            inv = fmath.rsqrt(tot / H.to(fx.Float32) + eps)
            for c in fx.range(tid, H, block_size):
                Y[base + c] = (X[base + c] * inv * W[c].to(fx.Float32)).to(ot)

    @flyc.jit
    def launch(X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
               M: fx.Int32, H: fx.Int32, eps: fx.Float32,
               stream: fx.Stream = fx.Stream(None)):
        _rms_kernel(X, W, Y, M, H, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        po = flyc.from_c_void_p(ot, None, assumed_align=16)
        return (pf, pb, po, fx.Int32(1), fx.Int32(2304), fx.Float32(1e-6), fx.Stream(None))

    return launch, sample_args
