"""DFlare / Inkling-2-Mini MTP drafter helper kernels (gfx1201, wave32)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath

_LOG2E = 1.4426950408889634


def _sigmoid_f32(x: fx.Float32) -> fx.Float32:
    xc = fx.max(fx.min(x, fx.Float32(40.0)), fx.Float32(-40.0))
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2(xc * fx.Float32(-_LOG2E)))


def _tanh_f32(x: fx.Float32) -> fx.Float32:
    # tanh(x) = 2 * sigmoid(2x) - 1
    return fx.Float32(2.0) * _sigmoid_f32(fx.Float32(2.0) * x) - fx.Float32(1.0)


def make_dflare_fuse_norm_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Fused 4-tap linear mix + RMSNorm for DFlare context injection.

    OUT[m, h] = bf16(mix[m, h] * rsqrt(mean(mix[m, :]^2) + eps) * NORM_W[h])
    where mix[m, h] = sum_{j=0..3} FUSE_W[row, j] * TAP_j[m, h].
    """
    assert dtype_str == "bf16"
    assert block_size == 256
    BlockReduce = fx.coop.BlockReduce[fx.Float32, block_size]
    SharedStorage = BlockReduce.SharedStorage

    @flyc.kernel
    def _dflare_fuse_norm_kernel(
        TAP0: fx.Pointer,
        TAP1: fx.Pointer,
        TAP2: fx.Pointer,
        TAP3: fx.Pointer,
        FUSE_W: fx.Pointer,  # BF16 [4, 4]
        NORM_W: fx.Pointer,  # BF16 [H]
        OUT: fx.Pointer,     # BF16 [M, H]
        M: fx.Int32,
        H: fx.Int32,
        row: fx.Int32,
        eps: fx.Float32,
    ):
        tid = fx.thread_idx.x
        m = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        wb = row * fx.Int32(4)
        l0 = FUSE_W[wb + fx.Int32(0)].to(fx.Float32)
        l1 = FUSE_W[wb + fx.Int32(1)].to(fx.Float32)
        l2 = FUSE_W[wb + fx.Int32(2)].to(fx.Float32)
        l3 = FUSE_W[wb + fx.Int32(3)].to(fx.Float32)
        wm = fx.max(fx.max(l0, l1), fx.max(l2, l3))
        e0 = fmath.exp2((l0 - wm) * fx.Float32(_LOG2E))
        e1 = fmath.exp2((l1 - wm) * fx.Float32(_LOG2E))
        e2 = fmath.exp2((l2 - wm) * fx.Float32(_LOG2E))
        e3 = fmath.exp2((l3 - wm) * fx.Float32(_LOG2E))
        inv_ws = fx.Float32(1.0) / (e0 + e1 + e2 + e3)
        w0 = e0 * inv_ws
        w1 = e1 * inv_ws
        w2 = e2 * inv_ws
        w3 = e3 * inv_ws
        base = m * H

        sumsq = fx.Float32(0.0)
        if m < M:
            for h in fx.range(tid, H, block_size):
                idx = base + h
                mv = (w0 * TAP0[idx].to(fx.Float32) +
                      w1 * TAP1[idx].to(fx.Float32) +
                      w2 * TAP2[idx].to(fx.Float32) +
                      w3 * TAP3[idx].to(fx.Float32))
                sumsq = sumsq + mv * mv

        total = BlockReduce(sumsq, fx.ReductionOp.ADD, storage=lds)
        inv_rms = fmath.rsqrt(total / H.to(fx.Float32) + eps)

        if m < M:
            for h in fx.range(tid, H, block_size):
                idx = base + h
                mv = (w0 * TAP0[idx].to(fx.Float32) +
                      w1 * TAP1[idx].to(fx.Float32) +
                      w2 * TAP2[idx].to(fx.Float32) +
                      w3 * TAP3[idx].to(fx.Float32))
                OUT[idx] = (mv * inv_rms * NORM_W[h].to(fx.Float32)).to(fx.BFloat16)

    @flyc.jit
    def launch(
        TAP0: fx.Pointer, TAP1: fx.Pointer, TAP2: fx.Pointer, TAP3: fx.Pointer,
        FUSE_W: fx.Pointer, NORM_W: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, row: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _dflare_fuse_norm_kernel(TAP0, TAP1, TAP2, TAP3, FUSE_W, NORM_W, OUT, M, H, row, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pb,
                fx.Int32(1), fx.Int32(2304), fx.Int32(0), fx.Float32(1e-6),
                fx.Stream(None))

    return launch, sample_args


def make_dflare_rnn_gates_launcher(dtype_str: str = "bf16", block_size: int = 128):
    """One-step GRU gate update for Inkling-2-Mini's rnn_hidden Markov head.

    Input vector x = concat([STATE(R), PREV_EMB(R), HIDDEN(H), CTX(H)]) of length K = 2*R + 2*H.
    RNN_W has shape [3*R, K], RNN_B has shape [3*R], ordered as [r(R), z(R), n(R)]:
      r = sigmoid(w_r @ x + b_r)
      z = sigmoid(w_z @ x + b_z)
      n = tanh(r * (w_n_s @ STATE) + w_n_rest @ [PREV_EMB, HIDDEN, CTX] + b_n)
      NEXT_STATE[j] = (1 - z[j]) * n[j] + z[j] * STATE[j]

    grid = (R, 1, 1), block = (128, 1, 1) -> fills all CUs on gfx1201.
    """
    assert dtype_str == "bf16"
    assert block_size == 128
    BlockReduce = fx.coop.BlockReduce[fx.Float32, block_size]
    SharedStorage = BlockReduce.SharedStorage

    @flyc.kernel
    def _dflare_rnn_gates_kernel(
        STATE: fx.Pointer,      # BF16 [R]
        PREV_EMB: fx.Pointer,   # BF16 [R]
        HIDDEN: fx.Pointer,     # BF16 [H]
        CTX: fx.Pointer,        # BF16 [H]
        RNN_W: fx.Pointer,      # BF16 [3*R, 2*R + 2*H]
        RNN_B: fx.Pointer,      # BF16 [3*R]
        NEXT_STATE: fx.Pointer, # BF16 [R]
        R: fx.Int32,
        H: fx.Int32,
    ):
        tid = fx.thread_idx.x
        j = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        K = R + R + H + H
        wr_base = j * K
        wz_base = (R + j) * K
        wn_base = (R + R + j) * K

        s_r = fx.Float32(0.0)
        s_z = fx.Float32(0.0)
        s_ns = fx.Float32(0.0)
        s_nr = fx.Float32(0.0)
        if j < R:
            for i in fx.range(tid, R, block_size):
                xv = STATE[i].to(fx.Float32)
                s_r = s_r + xv * RNN_W[wr_base + i].to(fx.Float32)
                s_z = s_z + xv * RNN_W[wz_base + i].to(fx.Float32)
                s_ns = s_ns + xv * RNN_W[wn_base + i].to(fx.Float32)
            for i in fx.range(tid, R, block_size):
                xv = PREV_EMB[i].to(fx.Float32)
                k = R + i
                s_r = s_r + xv * RNN_W[wr_base + k].to(fx.Float32)
                s_z = s_z + xv * RNN_W[wz_base + k].to(fx.Float32)
                s_nr = s_nr + xv * RNN_W[wn_base + k].to(fx.Float32)
            for i in fx.range(tid, H, block_size):
                xv = HIDDEN[i].to(fx.Float32)
                k = R + R + i
                s_r = s_r + xv * RNN_W[wr_base + k].to(fx.Float32)
                s_z = s_z + xv * RNN_W[wz_base + k].to(fx.Float32)
                s_nr = s_nr + xv * RNN_W[wn_base + k].to(fx.Float32)
            for i in fx.range(tid, H, block_size):
                xv = CTX[i].to(fx.Float32)
                k = R + R + H + i
                s_r = s_r + xv * RNN_W[wr_base + k].to(fx.Float32)
                s_z = s_z + xv * RNN_W[wz_base + k].to(fx.Float32)
                s_nr = s_nr + xv * RNN_W[wn_base + k].to(fx.Float32)

        tot_r = BlockReduce(s_r, fx.ReductionOp.ADD, storage=lds)
        tot_z = BlockReduce(s_z, fx.ReductionOp.ADD, storage=lds)
        tot_ns = BlockReduce(s_ns, fx.ReductionOp.ADD, storage=lds)
        tot_nr = BlockReduce(s_nr, fx.ReductionOp.ADD, storage=lds)

        if j < R and tid == fx.Int32(0):
            r = _sigmoid_f32(tot_r + RNN_B[j].to(fx.Float32))
            z = _sigmoid_f32(tot_z + RNN_B[R + j].to(fx.Float32))
            n = _tanh_f32(r * tot_ns + tot_nr + RNN_B[R + R + j].to(fx.Float32))
            h_prev = STATE[j].to(fx.Float32)
            NEXT_STATE[j] = ((fx.Float32(1.0) - z) * n + z * h_prev).to(fx.BFloat16)

    @flyc.jit
    def launch(
        STATE: fx.Pointer, PREV_EMB: fx.Pointer, HIDDEN: fx.Pointer, CTX: fx.Pointer,
        RNN_W: fx.Pointer, RNN_B: fx.Pointer, NEXT_STATE: fx.Pointer,
        R: fx.Int32, H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _dflare_rnn_gates_kernel(STATE, PREV_EMB, HIDDEN, CTX, RNN_W, RNN_B, NEXT_STATE, R, H).launch(
            grid=(fx.max(R, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pb, fx.Int32(256), fx.Int32(2304), fx.Stream(None))

    return launch, sample_args


def make_dflare_emb_i8_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Single-row INT8 + FP16-scale embedding lookup -> BF16 [1, R].

    OUT[j] = bf16(float(W1[idx, j]) * float(W1S[idx])) for 0 <= idx < V, else 0.
    """
    assert dtype_str == "bf16"
    assert block_size == 256

    @flyc.kernel
    def _dflare_emb_i8_kernel(
        W1: fx.Pointer,   # INT8 [V, R]
        W1S: fx.Pointer,  # FP16 [V]
        IDX: fx.Pointer,  # INT32 [1]
        OUT: fx.Pointer,  # BF16 [1, R]
        V: fx.Int32,
        R: fx.Int32,
    ):
        tid = fx.thread_idx.x
        tok = IDX[fx.Int32(0)]
        valid = (tok >= fx.Int32(0)) & (tok < V)
        safe_tok = valid.select(tok, fx.Int32(0))
        sc = valid.select(W1S[safe_tok].to(fx.Float32), fx.Float32(0.0))
        row_base = safe_tok * R
        for j in fx.range(tid, R, block_size):
            OUT[j] = (W1[row_base + j].to(fx.Float32) * sc).to(fx.BFloat16)

    @flyc.jit
    def launch(
        W1: fx.Pointer, W1S: fx.Pointer, IDX: fx.Pointer, OUT: fx.Pointer,
        V: fx.Int32, R: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _dflare_emb_i8_kernel(W1, W1S, IDX, OUT, V, R).launch(
            grid=(1, 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pi8, pf16, pi32, pbf, fx.Int32(201024), fx.Int32(256), fx.Stream(None))

    return launch, sample_args

