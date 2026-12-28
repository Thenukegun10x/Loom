"""LFM3 helper kernels (gfx1201, wave32)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr


def _scf_if_void(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def make_lfm3_shortconv_launcher(dtype_str: str = "bf16"):
    """Gated causal depthwise conv core for LFM3: y[m,c] = sum_{k=0..6} w[c,k] * x[m-(6-k),c].

    X is already the gated value (B*x), [M, C] BF16. W is the depthwise kernel
    [C, 1, 7] BF16 (flattened C*7). STATE is the rolling 6-token history [6, C]
    BF16 (oldest -> newest), updated in place. Y is [M, C] BF16.
    One thread owns one channel and walks M sequentially, so state updates are
    race-free for both chunked prefill and M=1 decode.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel
    def _kernel(
        X: fx.Pointer,
        W: fx.Pointer,
        STATE: fx.Pointer,
        POS: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        C: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < C:
            s0 = STATE[c].to(fx.Float32)
            s1 = STATE[C + c].to(fx.Float32)
            s2 = STATE[C * fx.Int32(2) + c].to(fx.Float32)
            s3 = STATE[C * fx.Int32(3) + c].to(fx.Float32)
            s4 = STATE[C * fx.Int32(4) + c].to(fx.Float32)
            s5 = STATE[C * fx.Int32(5) + c].to(fx.Float32)

            wb = c * fx.Int32(7)
            w0 = W[wb].to(fx.Float32)
            w1 = W[wb + fx.Int32(1)].to(fx.Float32)
            w2 = W[wb + fx.Int32(2)].to(fx.Float32)
            w3 = W[wb + fx.Int32(3)].to(fx.Float32)
            w4 = W[wb + fx.Int32(4)].to(fx.Float32)
            w5 = W[wb + fx.Int32(5)].to(fx.Float32)
            w6 = W[wb + fx.Int32(6)].to(fx.Float32)

            def _step(m, st):
                x0, x1, x2, x3, x4, x5 = st[0], st[1], st[2], st[3], st[4], st[5]
                valid = POS[m] >= fx.Int32(0)
                xv = X[m * C + c].to(fx.Float32)
                conv = (x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 +
                        x4 * w4 + x5 * w5 + xv * w6)
                Y[m * C + c] = valid.select(conv, fx.Float32(0.0)).to(elem_ty)
                # Padded rows (pos < 0) must not advance the depthwise conv history.
                return [valid.select(x1, x0), valid.select(x2, x1), valid.select(x3, x2),
                        valid.select(x4, x3), valid.select(x5, x4), valid.select(xv, x5)]

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
                arith.index_cast(idx_ty, M.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                [s0.ir_value(), s1.ir_value(), s2.ir_value(),
                 s3.ir_value(), s4.ir_value(), s5.ir_value()],
            )
            with ir.InsertionPoint(for_op.body):
                iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                st = [fx.Float32(for_op.inner_iter_args[i]) for i in range(6)]
                nxt = _step(iv, st)
                scf.yield_([v.ir_value() for v in nxt])

            r0 = fx.Float32(for_op.results[0])
            r1 = fx.Float32(for_op.results[1])
            r2 = fx.Float32(for_op.results[2])
            r3 = fx.Float32(for_op.results[3])
            r4 = fx.Float32(for_op.results[4])
            r5 = fx.Float32(for_op.results[5])
            STATE[c] = r0.to(elem_ty)
            STATE[C + c] = r1.to(elem_ty)
            STATE[C * fx.Int32(2) + c] = r2.to(elem_ty)
            STATE[C * fx.Int32(3) + c] = r3.to(elem_ty)
            STATE[C * fx.Int32(4) + c] = r4.to(elem_ty)
            STATE[C * fx.Int32(5) + c] = r5.to(elem_ty)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        STATE: fx.Pointer,
        POS: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        C: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(X, W, STATE, POS, Y, M, C).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pi, pb, fx.Int32(1), fx.Int32(2048), fx.Stream(None))

    return launch, sample_args


def make_lfm3_shortconv_tree_launcher(dtype_str: str = "bf16"):
    """Tree verification short convolution: each row's 7-tap window runs along its
    tree ancestors (parent chain) and then the pre-verify rolling state. The state
    is read-only here; state is committed afterwards from the accepted path."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel
    def _tree_kernel(
        X: fx.Pointer,
        W: fx.Pointer,
        STATE: fx.Pointer,
        PARENT: fx.Pointer,
        DEPTH: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        C: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        m = fx.block_idx.y
        if c < C:
            if m < M:
                dt = DEPTH[m]
                node = m
                vals = []
                for i in range_constexpr(7):
                    from_node = node >= fx.Int32(0)
                    nidx = fx.max(node, fx.Int32(0))
                    xv = X[nidx * C + c].to(fx.Float32)
                    # when the parent chain is exhausted, take state newest -> oldest
                    s_idx = fx.max(fx.min(fx.Int32(6 - i) + dt, fx.Int32(5)), fx.Int32(0))
                    sv = STATE[s_idx * C + c].to(fx.Float32)
                    vals.append(from_node.select(xv, sv))
                    node = from_node.select(PARENT[nidx], fx.Int32(-1))
                acc = fx.Float32(0.0)
                wb = c * fx.Int32(7)
                for j in range_constexpr(7):
                    wj = W[wb + fx.Int32(j)].to(fx.Float32)
                    acc = acc + vals[6 - j] * wj
                Y[m * C + c] = acc.to(elem_ty)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        STATE: fx.Pointer,
        PARENT: fx.Pointer,
        DEPTH: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        C: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _tree_kernel(X, W, STATE, PARENT, DEPTH, Y, M, C).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pi, pi, pb, fx.Int32(16), fx.Int32(2048), fx.Stream(None))

    return launch, sample_args
