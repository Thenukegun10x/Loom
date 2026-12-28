"""FlyDSL AOT kernels for LFM3-Omni audio encoder (gfx1201, BF16).

Ops:
  - lfm3_audio_shortconv: fused gated causal depthwise conv (L=3) over BF16
                          BCX [M, 3*C] and W [C, 1, 3] -> Y [M, C]:
                            B, C_g, x = chunk(BCX, 3)
                            gx = B * x
                            y[m, c] = C_g[m, c] * sum_{k=0..2} w[c, k] * gx[m - (2 - k), c]
  - lfm3_audio_sdpa:      causal sliding-window GQA SDPA for arbitrary head_dim <= 128
                          (used for LFM3-Omni audio encoder head_dim=96, sliding_window=32).
"""

import math as pymath

import flydsl.compiler as flyc
import flydsl.expr as fx

_LOG2E = 1.4426950408889634


def make_lfm3_audio_shortconv_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Fused B/C/x split + gated causal depthwise L=3 conv over [M, 3*C] BF16."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _kernel(
        BCX: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < C:
            wb = c * fx.Int32(3)
            w0 = W[wb].to(fx.Float32)
            w1 = W[wb + fx.Int32(1)].to(fx.Float32)
            w2 = W[wb + fx.Int32(2)].to(fx.Float32)
            stride = C * fx.Int32(3)
            gx0 = fx.Float32(0.0)
            gx1 = fx.Float32(0.0)
            for m in fx.range(fx.Int32(0), M, 1):
                base = m * stride
                b_v = BCX[base + c].to(fx.Float32)
                c_v = BCX[base + C + c].to(fx.Float32)
                x_v = BCX[base + C + C + c].to(fx.Float32)
                gx = b_v * x_v
                conv = gx0 * w0 + gx1 * w1 + gx * w2
                Y[m * C + c] = (c_v * conv).to(elem_ty)
                gx0 = gx1
                gx1 = gx

    @flyc.jit
    def launch_lfm3_audio_shortconv(
        BCX: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(BCX, W, Y, M, C).launch(
            grid=(gx, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(elem_ty), p(elem_ty), p(elem_ty),
            fx.Int32(16), fx.Int32(768), fx.Stream(None),
        )

    return launch_lfm3_audio_shortconv, sample_args


def make_lfm3_audio_sdpa_launcher(dtype_str: str = "bf16"):
    """Causal sliding-window GQA SDPA for head_dim <= 128 (e.g. LFM3-Omni audio D=96)."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        scale: fx.Float32, sliding_w: fx.Int32,
    ):
        m = fx.block_idx.x
        hq = fx.block_idx.y
        lane = fx.thread_idx.x
        group = HQ // HKV
        hkv = hq // group

        d0 = lane
        d1 = lane + fx.Int32(32)
        d2 = lane + fx.Int32(64)
        d3 = lane + fx.Int32(96)
        m0 = d0 < D
        m1 = d1 < D
        m2 = d2 < D
        m3 = d3 < D

        zero = fx.Float32(0.0)
        qbase = (m * HQ + hq) * D
        q0 = m0.select(Q[qbase + d0].to(fx.Float32), zero)
        q1 = m1.select(Q[qbase + d1].to(fx.Float32), zero)
        q2 = m2.select(Q[qbase + d2].to(fx.Float32), zero)
        q3 = m3.select(Q[qbase + d3].to(fx.Float32), zero)

        lo = (sliding_w > fx.Int32(0)).select(
            fx.max(fx.Int32(0), m - sliding_w + fx.Int32(1)), fx.Int32(0))
        hi = m + fx.Int32(1)
        scale_l2 = scale * fx.Float32(_LOG2E)

        m_prev = fx.Float32(-1e30)
        l_prev = zero
        o0 = zero
        o1 = zero
        o2 = zero
        o3 = zero

        for j in fx.range(lo, hi, 1):
            kbase = (j * HKV + hkv) * D
            k0 = m0.select(K[kbase + d0].to(fx.Float32), zero)
            k1 = m1.select(K[kbase + d1].to(fx.Float32), zero)
            k2 = m2.select(K[kbase + d2].to(fx.Float32), zero)
            k3 = m3.select(K[kbase + d3].to(fx.Float32), zero)
            dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
            score = fx.coop.warp_sum(dot, width=32) * scale_l2

            v0 = m0.select(V[kbase + d0].to(fx.Float32), zero)
            v1 = m1.select(V[kbase + d1].to(fx.Float32), zero)
            v2 = m2.select(V[kbase + d2].to(fx.Float32), zero)
            v3 = m3.select(V[kbase + d3].to(fx.Float32), zero)

            m_new = (score > m_prev).select(score, m_prev)
            alpha = fx.math.exp2(m_prev - m_new)
            p = fx.math.exp2(score - m_new)
            l_prev = l_prev * alpha + p
            m_prev = m_new
            o0 = o0 * alpha + p * v0
            o1 = o1 * alpha + p * v1
            o2 = o2 * alpha + p * v2
            o3 = o3 * alpha + p * v3

        inv_l = fx.Float32(1.0) / l_prev
        if m0:
            Y[qbase + d0] = (o0 * inv_l).to(elem_ty)
        if m1:
            Y[qbase + d1] = (o1 * inv_l).to(elem_ty)
        if m2:
            Y[qbase + d2] = (o2 * inv_l).to(elem_ty)
        if m3:
            Y[qbase + d3] = (o3 * inv_l).to(elem_ty)

    @flyc.jit
    def launch_lfm3_audio_sdpa(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        scale: fx.Float32, sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _kernel(Q, K, V, Y, M, HQ, HKV, D, scale, sliding_w).launch(
            grid=(M, HQ, 1), block=(32, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(elem_ty), p(elem_ty), p(elem_ty), p(elem_ty),
            fx.Int32(16), fx.Int32(8), fx.Int32(4), fx.Int32(96),
            fx.Float32(1.0 / pymath.sqrt(96.0)), fx.Int32(32), fx.Stream(None),
        )

    return launch_lfm3_audio_sdpa, sample_args
