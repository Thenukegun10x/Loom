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


def make_lfm3_shortconv_launcher(dtype_str: str = "bf16", kernel_size: int = 7):
    """Gated causal depthwise conv core for LFM2/LFM3:
    y[m,c] = sum_{k=0..K-1} w[c,k] * x[m-(K-1-k),c].

    X is already the gated value (B*x), [M, C] BF16. W is the depthwise kernel
    [C, 1, K] BF16 (flattened C*K). STATE is the rolling (K-1)-token history
    [K-1, C] BF16 (oldest -> newest), updated in place. Y is [M, C] BF16.
    One thread owns one channel and walks M sequentially, so state updates are
    race-free for both chunked prefill and M=1 decode. Supports K=3 and K=7.
    """
    assert dtype_str == "bf16"
    assert kernel_size in (3, 7)
    elem_ty = fx.BFloat16
    block_size = 256
    n_state = kernel_size - 1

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
            s_init = [STATE[fx.Int32(i) * C + c].to(fx.Float32) for i in range_constexpr(n_state)]
            wb = c * fx.Int32(kernel_size)
            wv = [W[wb + fx.Int32(k)].to(fx.Float32) for k in range_constexpr(kernel_size)]

            def _step(m, st):
                valid = POS[m] >= fx.Int32(0)
                xv = X[m * C + c].to(fx.Float32)
                conv = xv * wv[n_state]
                for i in range_constexpr(n_state):
                    conv = conv + st[i] * wv[i]
                Y[m * C + c] = valid.select(conv, fx.Float32(0.0)).to(elem_ty)
                # Padded rows (pos < 0) must not advance the depthwise conv history.
                nxt = []
                for i in range_constexpr(n_state - 1):
                    nxt.append(valid.select(st[i + 1], st[i]))
                nxt.append(valid.select(xv, st[n_state - 1]))
                return nxt

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            for_op = scf.ForOp(
                arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
                arith.index_cast(idx_ty, M.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
                [v.ir_value() for v in s_init],
            )
            with ir.InsertionPoint(for_op.body):
                iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
                st = [fx.Float32(for_op.inner_iter_args[i]) for i in range(n_state)]
                nxt = _step(iv, st)
                scf.yield_([v.ir_value() for v in nxt])

            for i in range_constexpr(n_state):
                STATE[fx.Int32(i) * C + c] = fx.Float32(for_op.results[i]).to(elem_ty)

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


def make_lfm3_shortconv_k3_launcher(dtype_str: str = "bf16"):
    """K=3 specialization for LFM2/LFM2.5 gated causal depthwise short convolution."""
    return make_lfm3_shortconv_launcher(dtype_str=dtype_str, kernel_size=3)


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
