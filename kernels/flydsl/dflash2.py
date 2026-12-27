"""DFlash2 drafter helper kernels (gfx1201, wave32)."""

import flydsl.compiler as flyc
import flydsl.expr as fx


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
