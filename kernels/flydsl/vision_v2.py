"""FlyDSL AOT kernels for LFM3-VL / LFM3-Omni vision tower (gfx1201, BF16).

Ops:
  - layernorm:           y = (x - mean) * rsqrt(var + eps) * weight + bias
  - bias_gelu:           y = gelu(x + bias)
  - bias_add:            y = x + bias
  - lfm3_vision_conv2d:  fused gated depthwise 3x3 2D conv in merge-block patch order:
                         y[tok, ch] = c[tok, ch] * sum_{ky,kx in -1..1} w[ch, ky, kx] * (b * x)[src, ch]
"""

import math as pymath

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def make_layernorm_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Model-agnostic LayerNorm with weight + bias over last dim C of BF16 [M, C]."""
    assert dtype_str == "bf16"
    assert block_size in (128, 256)
    n_warps = block_size // 32
    elem_ty = fx.BFloat16

    @fx.struct
    class LnShared:
        warp_sum: fx.Array[fx.Float32, n_warps, 16]
        warp_sq: fx.Array[fx.Float32, n_warps, 16]

    @flyc.kernel
    def _layernorm_kernel(
        X: fx.Pointer, W: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32, eps: fx.Float32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        base = row * C

        smem = fx.SharedAllocator().allocate(LnShared).peek()
        s_sum = smem.warp_sum
        s_sq = smem.warp_sq

        zero = fx.Float32(0.0)
        lsum = zero
        lsq = zero
        for c in fx.range(tid, C, block_size):
            xv = X[base + c].to(fx.Float32)
            lsum = lsum + xv
            lsq = lsq + xv * xv

        wsum = fx.coop.warp_sum(lsum, width=32)
        wsq = fx.coop.warp_sum(lsq, width=32)
        if lane == fx.Int32(0):
            s_sum[warp] = wsum
            s_sq[warp] = wsq
        _wg_barrier()

        tot_sum = zero
        tot_sq = zero
        for wi in range_constexpr(n_warps):
            tot_sum = tot_sum + s_sum[wi]
            tot_sq = tot_sq + s_sq[wi]

        inv_c = fx.Float32(1.0) / C.to(fx.Float32)
        mean = tot_sum * inv_c
        var = fx.max(tot_sq * inv_c - mean * mean, zero)
        inv_std = fmath.rsqrt(var + eps)

        for c in fx.range(tid, C, block_size):
            xv = X[base + c].to(fx.Float32)
            wv = W[c].to(fx.Float32)
            bv = B[c].to(fx.Float32)
            yv = (xv - mean) * inv_std * wv + bv
            Y[base + c] = yv.to(elem_ty)

    @flyc.jit
    def launch_layernorm(
        X: fx.Pointer, W: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _layernorm_kernel(X, W, B, Y, M, C, eps).launch(
            grid=(M, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(elem_ty), p(elem_ty), p(elem_ty), p(elem_ty),
            fx.Int32(16), fx.Int32(1024), fx.Float32(1e-6), fx.Stream(None),
        )

    return launch_layernorm, sample_args


def make_bias_gelu_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """y[m, c] = gelu(x[m, c] + bias[c]) on BF16 [M, C]."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    k_sqrt_2_over_pi = pymath.sqrt(2.0 / pymath.pi)

    @flyc.kernel
    def _bias_gelu_kernel(
        X: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
    ):
        idx = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        total = M * C
        if idx < total:
            c = idx % C
            v = X[idx].to(fx.Float32) + B[c].to(fx.Float32)
            inner = fx.Float32(k_sqrt_2_over_pi) * (v + fx.Float32(0.044715) * v * v * v)
            t = fmath.tanh(inner)
            y = fx.Float32(0.5) * v * (fx.Float32(1.0) + t)
            Y[idx] = y.to(elem_ty)

    @flyc.jit
    def launch_bias_gelu(
        X: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total = M * C
        gx = (total + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _bias_gelu_kernel(X, B, Y, M, C).launch(
            grid=(gx, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (p(elem_ty), p(elem_ty), p(elem_ty), fx.Int32(16), fx.Int32(4096), fx.Stream(None))

    return launch_bias_gelu, sample_args


def make_bias_add_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """y[m, c] = x[m, c] + bias[c] on BF16 [M, C]."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _bias_add_kernel(
        X: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
    ):
        idx = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        total = M * C
        if idx < total:
            c = idx % C
            y = X[idx].to(fx.Float32) + B[c].to(fx.Float32)
            Y[idx] = y.to(elem_ty)

    @flyc.jit
    def launch_bias_add(
        X: fx.Pointer, B: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total = M * C
        gx = (total + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _bias_add_kernel(X, B, Y, M, C).launch(
            grid=(gx, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (p(elem_ty), p(elem_ty), p(elem_ty), fx.Int32(16), fx.Int32(2048), fx.Stream(None))

    return launch_bias_add, sample_args


def make_lfm3_vision_conv2d_launcher(dtype_str: str = "bf16", block_size: int = 256):
    """Fused gated depthwise 3x3 2D conv in LFM3-VL merge-block patch order.

    Inputs:
      BG: BF16 [N, C]   (pre-multiplied B * X, or pass B, X separately — here BG = B * X)
      CG: BF16 [N, C]   (outer gate C)
      W:  BF16 [C, 1, 3, 3]
    Output:
      Y:  BF16 [N, C]   Y[tok, ch] = CG[tok, ch] * conv3x3(BG, W)[tok, ch]
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _lfm3_vision_conv2d_kernel(
        BG: fx.Pointer, CG: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        N: fx.Int32, C: fx.Int32, H: fx.Int32, W_img: fx.Int32, merge: fx.Int32,
    ):
        tok = fx.block_idx.x
        tid = fx.thread_idx.x
        zero = fx.Int32(0)
        one = fx.Int32(1)

        mm = merge * merge
        wm = W_img // merge
        mh_w = tok // mm
        rem = tok - mh_w * mm
        sh = rem // merge
        sw = rem - sh * merge
        mh = mh_w // wm
        mw = mh_w - mh * wm
        py = mh * merge + sh
        px = mw * merge + sw

        out_base = tok * C
        for ch in fx.range(tid, C, block_size):
            w_base = ch * fx.Int32(9)
            acc = fx.Float32(0.0)
            for ky in range_constexpr(3):
                sy = py + fx.Int32(ky - 1)
                y_ok = (sy >= zero) & (sy < H)
                for kx in range_constexpr(3):
                    sx = px + fx.Int32(kx - 1)
                    if y_ok & (sx >= zero) & (sx < W_img):
                        smh = sy // merge
                        smw = sx // merge
                        ssh = sy - smh * merge
                        ssw = sx - smw * merge
                        src_tok = (smh * wm + smw) * mm + ssh * merge + ssw
                        bv = BG[src_tok * C + ch].to(fx.Float32)
                        wv = W[w_base + fx.Int32(ky * 3 + kx)].to(fx.Float32)
                        acc = acc + bv * wv
            yv = CG[out_base + ch].to(fx.Float32) * acc
            Y[out_base + ch] = yv.to(elem_ty)

    @flyc.jit
    def launch_lfm3_vision_conv2d(
        BG: fx.Pointer, CG: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        N: fx.Int32, C: fx.Int32, H: fx.Int32, W_img: fx.Int32, merge: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _lfm3_vision_conv2d_kernel(BG, CG, W, Y, N, C, H, W_img, merge).launch(
            grid=(N, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(elem_ty), p(elem_ty), p(elem_ty), p(elem_ty),
            fx.Int32(16), fx.Int32(1024), fx.Int32(4), fx.Int32(4), fx.Int32(2),
            fx.Stream(None),
        )

    return launch_lfm3_vision_conv2d, sample_args
