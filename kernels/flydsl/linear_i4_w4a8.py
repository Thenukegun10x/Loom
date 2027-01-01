"""FlyDSL AOT W4A8 INT4 linear kernels for AMD gfx1201 (RDNA4, wave32).

Supports both unrotated (rot_block=0) and per-linear blockwise RWHT-128
(rot_block=128) symmetric INT4 weights (LayoutKind::PackedI4NibbleK = 100):
  - group_size = 32   (int4_sym_g32_fp16, 4.50 bpw)
  - group_size = 128  (int4_sym_g128_fp16, 4.125 bpw)
  - group_size = K    (int4_sym_pc_fp16, ~4.00 bpw; relies on RWHT-128)

Weight word layout (matches tools/loom_pack_i4.py bit-for-bit):
  Offset-binary nibbles u = q + 8 in [0, 15].
  8 contiguous values along K pack into one little-endian uint32 word:
    lo = word & 0x0F0F0F0F        -> [u0, u1, u2, u3]
    hi = (word >> 4) & 0x0F0F0F0F -> [u4, u5, u6, u7]
  Since u in [0, 15] has MSB 0, sdot4(x_i8x4, u_x4) and wmma_i32_16x16x16_iu8
  (sign_a=True, sign_b=False) compute sum(x * u) with zero sign extension.
  We subtract 8 * x_sum_g once per reduction group.

Online activation prep kernels (write into caller arena/workspace):
  - act_rwht_quant_a8_g:     act_group in {32, 128}, wave32/chunk, zero LDS.
  - act_rwht_quant_a8_pt:    act_group == K, 1-pass LDS-cached for K <= 6144.
  - rmsnorm_rwht_quant_a8:   fused RMSNorm + optional RWHT-128 + A8 quant.

Compute kernels (tuned via cold-MALL 256MB-ring sweeps on gfx1201):
  - linear_i4_w4a8_gemv:     zero-div specialized ILP=2 broken-chain sdot4 GEMV
                             (cm=3 reaches 555-645 GB/s on g32, 472-577 GB/s on pc).
  - linear_i4_w4a8_qkv:      zero-repack fused Q+K+V GEMV (1 launch instead of 3).
  - linear_i4_w4a8_gu_silu:  zero-repack fused Gate+Up+SiLU*Mul GEMV (1 launch instead of 3).
  - linear_i4_w4a8_wmma:     double-buffered BM=64, BN=64, BK=32 iu8 WMMA prefill.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath, rocdl, scf


_INV_SQRT_128 = 0.08838834764831845
_NIBBLE_MASK = 0x0F0F0F0F
_LOG2E = 1.4426950408889634
_LDS_PT_MAX_K = 6144


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _shrui_i32(x: fx.Int32, sh: int) -> fx.Int32:
    return fx.Int32(arith.shrui(x.ir_value(), fx.Int32(sh).ir_value()))


def _i32_to_f32(x: fx.Int32) -> fx.Float32:
    return fx.Float32(arith.sitofp(ir.F32Type.get(), x.ir_value()))


def _roundeven(x: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.roundeven(x.ir_value()))


def _sdot4_i32(a: fx.Int32, b: fx.Int32, acc: fx.Int32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    return fx.Int32(rocdl.sdot4(i32_ty, a.ir_value(), b.ir_value(), acc.ir_value(), clamp=False).result)


def _wmma_iu8(a, b, acc):
    c = acc.ir_value()
    return fx.Vector(
        rocdl.wmma_i32_16x16x16_iu8_(
            c.type, a.ir_value(), b.ir_value(), c, sign_a=True, sign_b=False, clamp=False
        )
    )


def _pack_4_i8(v0: fx.Int32, v1: fx.Int32, v2: fx.Int32, v3: fx.Int32) -> fx.Int32:
    m = fx.Int32(0xFF)
    return (
        (v0 & m)
        | ((v1 & m) << fx.Int32(8))
        | ((v2 & m) << fx.Int32(16))
        | ((v3 & m) << fx.Int32(24))
    )


def _fmix32_sign_flip(v: fx.Float32, k: fx.Int32, seed: fx.Int32) -> fx.Float32:
    x = seed ^ (k * fx.Int32(0x9E3779B1))
    x = (x ^ _shrui_i32(x, 16)) * fx.Int32(0x85EBCA6B)
    x = (x ^ _shrui_i32(x, 13)) * fx.Int32(0xC2B2AE35)
    x = x ^ _shrui_i32(x, 16)
    sign_bit = (x & fx.Int32(1)) << fx.Int32(31)
    return (v.bitcast(fx.Int32) ^ sign_bit).bitcast(fx.Float32)


def _fwht128_wave32(v0: fx.Float32, v1: fx.Float32, v2: fx.Float32, v3: fx.Float32, lane: fx.Int32):
    a0 = v0 + v1
    a1 = v0 - v1
    a2 = v2 + v3
    a3 = v2 - v3
    r0 = a0 + a2
    r1 = a1 + a3
    r2 = a0 - a2
    r3 = a1 - a3
    zero = fx.Int32(0)
    for d in (1, 2, 4, 8, 16):
        flip = (lane & fx.Int32(d)) != zero
        p0 = fx.shuffle_xor(r0, d, width=32)
        p1 = fx.shuffle_xor(r1, d, width=32)
        p2 = fx.shuffle_xor(r2, d, width=32)
        p3 = fx.shuffle_xor(r3, d, width=32)
        r0 = flip.select(p0 - r0, r0 + p0)
        r1 = flip.select(p1 - r1, r1 + p1)
        r2 = flip.select(p2 - r2, r2 + p2)
        r3 = flip.select(p3 - r3, r3 + p3)
    s = fx.Float32(_INV_SQRT_128)
    return r0 * s, r1 * s, r2 * s, r3 * s


def _group_max_f32(val: fx.Float32, width: int) -> fx.Float32:
    v = val
    if width >= 32:
        v = fx.max(v, fx.shuffle_xor(v, 16, width=32))
        v = fx.max(v, fx.shuffle_xor(v, 8, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 4, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 2, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 1, width=32))
    return v


def _group_sum_i32(val: fx.Int32, width: int) -> fx.Int32:
    v = val
    if width >= 32:
        v = v + fx.shuffle_xor(v, 16, width=32)
        v = v + fx.shuffle_xor(v, 8, width=32)
    v = v + fx.shuffle_xor(v, 4, width=32)
    v = v + fx.shuffle_xor(v, 2, width=32)
    v = v + fx.shuffle_xor(v, 1, width=32)
    return v


def _warp_sum_f32(val: fx.Float32) -> fx.Float32:
    v = val
    for d in (16, 8, 4, 2, 1):
        v = v + fx.shuffle_xor(v, d, width=32)
    return v


def _quant_i8_elem(x: fx.Float32, inv_scale: fx.Float32) -> fx.Int32:
    return _roundeven(fx.min(fx.max(x * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0))).to(fx.Int32)


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _fp16_load_f32(ptr: fx.Pointer, idx: fx.Int32) -> fx.Float32:
    return ptr[idx].to(fx.Float32)


def _dot_k32(x0, x1, wv, acc):
    m = fx.Int32(_NIBBLE_MASK)
    a = acc
    for j in range_constexpr(4):
        wj = wv[j]
        xl = x0[j * 2] if const_expr(j < 2) else x1[(j - 2) * 2]
        xh = x0[j * 2 + 1] if const_expr(j < 2) else x1[(j - 2) * 2 + 1]
        a = _sdot4_i32(xl, wj & m, a)
        a = _sdot4_i32(xh, _shrui_i32(wj, 4) & m, a)
    return a


def _silu(x: fx.Float32) -> fx.Float32:
    return x / (fx.Float32(1.0) + fmath.exp2((-x) * fx.Float32(_LOG2E)))


def _scf_for(start: fx.Int32, stop: fx.Int32, step: fx.Int32, inits: list, body_fn):
    idx_ty = ir.IndexType.get()
    lb = arith.index_cast(idx_ty, start.ir_value())
    ub = arith.index_cast(idx_ty, stop.ir_value())
    st = arith.index_cast(idx_ty, step.ir_value())
    i32_ty = ir.IntegerType.get_signless(32)
    init_irs = [v.ir_value() for v in inits]
    for_op = scf.ForOp(lb, ub, st, init_irs)
    with ir.InsertionPoint(for_op.body):
        iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
        iter_args = [
            fx.Float32(arg) if isinstance(init, fx.Float32) else fx.Int32(arg)
            for init, arg in zip(inits, for_op.inner_iter_args)
        ]
        nxt = body_fn(iv, iter_args)
        scf.yield_([v.ir_value() for v in nxt])
    return [
        fx.Float32(res) if isinstance(init, fx.Float32) else fx.Int32(res)
        for init, res in zip(inits, for_op.results)
    ]


def _emit_dot_row_ilp2(
    xq_d, x_atom, w_d, w_atom,
    XS, XSUM, WS,
    n_base, rpw, k_step, lane,
    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row,
    w_div, a_div, s_div,
    mode: str = "any",
):
    """Shared broken-chain ILP=2 dot engine returning list of rpw Float32 warp sums.

    `mode` is a compile-time specialization string in
    {"pc_pt", "pc_a128", "g32_a128", "g32_a32", "any"}
    so FlyDSL emits branch-free, low-VGPR code without dynamic helper ifs.
    """
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32", "any")
    z = fx.Int32(0)
    m8 = fx.Int32(8)
    fg = (k_step // fx.Int32(64)) * fx.Int32(64)
    out_vals = [fx.Float32(0.0) for _ in range_constexpr(rpw)]

    if mode == "pc_pt":
        # Pure int32 inner loop with broken sdot4 dependency chains (a0, a1).
        def _pc_main(gb, state):
            a0 = state[:rpw]
            a1 = state[rpw:]
            g0 = gb + lane
            g1 = g0 + fx.Int32(32)
            x00 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0 * fx.Int32(2))
            x01 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0 * fx.Int32(2) + fx.Int32(1))
            x10 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1 * fx.Int32(2))
            x11 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1 * fx.Int32(2) + fx.Int32(1))
            w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g0) for r in range_constexpr(rpw)]
            w1 = [_load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g1) for r in range_constexpr(rpw)]
            na0 = [_dot_k32(x00, x01, w0[r], a0[r]) for r in range_constexpr(rpw)]
            na1 = [_dot_k32(x10, x11, w1[r], a1[r]) for r in range_constexpr(rpw)]
            return na0 + na1

        res_main = _scf_for(z, fg, fx.Int32(64), [z for _ in range_constexpr(2 * rpw)], _pc_main)

        def _pc_tail(g, a0):
            x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
            x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
            return [
                _dot_k32(x0, x1, _load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g), a0[r])
                for r in range_constexpr(rpw)
            ]

        res_a0 = _scf_for(fg + lane, k_step, fx.Int32(32), res_main[:rpw], _pc_tail)
        res_a1 = res_main[rpw:]
        xsc = XS[0]
        xsm = m8 * XSUM[0]
        for r in range_constexpr(rpw):
            tot = _group_sum_i32(res_a0[r] + res_a1[r], 32)
            out_vals[r] = _i32_to_f32(tot - xsm) * xsc * _fp16_load_f32(WS, n_base + fx.Int32(r))
    elif mode == "pc_a128":
        # Zero-division pc weight + g128 activation path (a_div == s_div == 4 -> >> 2, single WS[n]).
        def _pca_main(gb, accs):
            g0 = gb + lane
            g1 = g0 + fx.Int32(32)
            x00 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0 * fx.Int32(2))
            x01 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0 * fx.Int32(2) + fx.Int32(1))
            x10 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1 * fx.Int32(2))
            x11 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1 * fx.Int32(2) + fx.Int32(1))
            i0 = g0 >> fx.Int32(2)
            i1 = g1 >> fx.Int32(2)
            xs0 = XS[i0]
            xs1 = XS[i1]
            is0 = (g0 & fx.Int32(3)) == z
            is1 = (g1 & fx.Int32(3)) == z
            xm0 = is0.select(m8 * XSUM[i0], z)
            xm1 = is1.select(m8 * XSUM[i1], z)
            w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g0) for r in range_constexpr(rpw)]
            w1 = [_load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g1) for r in range_constexpr(rpw)]
            out_a = []
            for r in range_constexpr(rpw):
                d0 = _dot_k32(x00, x01, w0[r], z)
                d1 = _dot_k32(x10, x11, w1[r], z)
                out_a.append(accs[r] + _i32_to_f32(d0 - xm0) * xs0 + _i32_to_f32(d1 - xm1) * xs1)
            return out_a

        accs_m = _scf_for(z, fg, fx.Int32(64), [fx.Float32(0.0) for _ in range_constexpr(rpw)], _pca_main)

        def _pca_tail(g, accs):
            x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
            x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
            i0 = g >> fx.Int32(2)
            xs0 = XS[i0]
            xm0 = ((g & fx.Int32(3)) == z).select(m8 * XSUM[i0], z)
            out_a = []
            for r in range_constexpr(rpw):
                d0 = _dot_k32(x0, x1, _load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g), z)
                out_a.append(accs[r] + _i32_to_f32(d0 - xm0) * xs0)
            return out_a

        accs_f = _scf_for(fg + lane, k_step, fx.Int32(32), accs_m, _pca_tail)
        for r in range_constexpr(rpw):
            out_vals[r] = _warp_sum_f32(accs_f[r]) * _fp16_load_f32(WS, n_base + fx.Int32(r))
    elif mode in ("g32_a128", "g32_a32"):
        # Zero-division g32 fast path (a_div == 4 -> >> 2 for g32_a128, or 1 for g32_a32).
        is_a128 = mode == "g32_a128"

        def _g32_main(gb, accs):
            g0 = gb + lane
            g1 = g0 + fx.Int32(32)
            x00 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0 * fx.Int32(2))
            x01 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0 * fx.Int32(2) + fx.Int32(1))
            x10 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1 * fx.Int32(2))
            x11 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1 * fx.Int32(2) + fx.Int32(1))
            xs0 = XS[g0 >> fx.Int32(2)] if is_a128 else XS[g0]
            xs1 = XS[g1 >> fx.Int32(2)] if is_a128 else XS[g1]
            xm0 = m8 * XSUM[g0]
            xm1 = m8 * XSUM[g1]
            w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g0) for r in range_constexpr(rpw)]
            w1 = [_load_vec(w_atom, 4, fx.Int32, w_d, (n_base + fx.Int32(r)) * k_step + g1) for r in range_constexpr(rpw)]
            s0 = [_fp16_load_f32(WS, (n_base + fx.Int32(r)) * k_step + g0) for r in range_constexpr(rpw)]
            s1 = [_fp16_load_f32(WS, (n_base + fx.Int32(r)) * k_step + g1) for r in range_constexpr(rpw)]
            out_a = []
            for r in range_constexpr(rpw):
                d0 = _dot_k32(x00, x01, w0[r], z)
                d1 = _dot_k32(x10, x11, w1[r], z)
                out_a.append(accs[r] + _i32_to_f32(d0 - xm0) * (s0[r] * xs0) + _i32_to_f32(d1 - xm1) * (s1[r] * xs1))
            return out_a

        accs_m = _scf_for(z, fg, fx.Int32(64), [fx.Float32(0.0) for _ in range_constexpr(rpw)], _g32_main)

        def _g32_tail(g, accs):
            x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
            x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
            xs0 = XS[g >> fx.Int32(2)] if is_a128 else XS[g]
            xm0 = m8 * XSUM[g]
            out_a = []
            for r in range_constexpr(rpw):
                nr = n_base + fx.Int32(r)
                d0 = _dot_k32(x0, x1, _load_vec(w_atom, 4, fx.Int32, w_d, nr * k_step + g), z)
                out_a.append(accs[r] + _i32_to_f32(d0 - xm0) * (_fp16_load_f32(WS, nr * k_step + g) * xs0))
            return out_a

        accs_f = _scf_for(fg + lane, k_step, fx.Int32(32), accs_m, _g32_tail)
        for r in range_constexpr(rpw):
            out_vals[r] = _warp_sum_f32(accs_f[r])
    else:
        # General grouped fallback for arbitrary valid (w_g, a_g) pairs.
        def _any_body(g, accs):
            x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
            x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
            xs0 = XS[g // a_div]
            is_first_s = (g - (g // s_div) * s_div) == z
            sub_v = is_first_s.select(m8 * XSUM[g // s_div], z)
            out_a = []
            for r in range_constexpr(rpw):
                nr = n_base + fx.Int32(r)
                d0 = _dot_k32(x0, x1, _load_vec(w_atom, 4, fx.Int32, w_d, nr * k_step + g), z)
                ws_v = _fp16_load_f32(WS, nr * wg_per_row + (g // w_div))
                out_a.append(accs[r] + _i32_to_f32(d0 - sub_v) * (ws_v * xs0))
            return out_a

        accs_f = _scf_for(lane, k_step, fx.Int32(32), [fx.Float32(0.0) for _ in range_constexpr(rpw)], _any_body)
        for r in range_constexpr(rpw):
            out_vals[r] = _warp_sum_f32(accs_f[r])

    return out_vals


def make_act_rwht_quant_a8_g_launcher(dtype_str: str = "bf16"):
    """Stage 1 (grouped): BF16 [M, K] -> optional RWHT-128 -> INT8x4 [M, K/4],
    FP32 x_scale [M, K/act_g], INT32 x_sum [M, K/sum_g] for act_g, sum_g in {32, 128}.
    """
    assert dtype_str == "bf16"
    warps_per_cta = 4
    block_size = warps_per_cta * 32

    @flyc.kernel
    def _act_quant_g_kernel(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, act_g: fx.Int32, sum_g: fx.Int32,
        rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        chunks_per_row = K // fx.Int32(128)
        total_chunks = M * chunks_per_row
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        g_chunk = fx.block_idx.x * fx.Int32(warps_per_cta) + warp

        if g_chunk < total_chunks:
            m = g_chunk // chunks_per_row
            c_idx = g_chunk - m * chunks_per_row
            k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)

            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * (K // fx.Int32(4)) + c_idx * fx.Int32(32) + lane)
            v0, v1, v2, v3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)

            if rot_block == fx.Int32(128):
                v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)

            la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
            amax_8 = _group_max_f32(la, 8)
            amax_32 = fx.max(amax_8, fx.shuffle_xor(amax_8, 8, width=32))
            amax_32 = fx.max(amax_32, fx.shuffle_xor(amax_32, 16, width=32))
            amax = (act_g == fx.Int32(32)).select(amax_8, amax_32)

            zero_f = fx.Float32(0.0)
            scale = amax * fx.Float32(1.0 / 127.0)
            inv_scale = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)

            q0 = _quant_i8_elem(v0, inv_scale)
            q1 = _quant_i8_elem(v1, inv_scale)
            q2 = _quant_i8_elem(v2, inv_scale)
            q3 = _quant_i8_elem(v3, inv_scale)
            XQ[m * (K // fx.Int32(4)) + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)

            if act_g == fx.Int32(32):
                if (lane & fx.Int32(7)) == fx.Int32(0):
                    XS[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = scale
            else:
                if lane == fx.Int32(0):
                    XS[m * chunks_per_row + c_idx] = scale

            ls = (q0 + q1) + (q2 + q3)
            gs_8 = _group_sum_i32(ls, 8)
            if sum_g == fx.Int32(32):
                if (lane & fx.Int32(7)) == fx.Int32(0):
                    XSUM[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
            else:
                gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                if lane == fx.Int32(0):
                    XSUM[m * chunks_per_row + c_idx] = gs_32

    @flyc.jit
    def launch(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, act_g: fx.Int32, sum_g: fx.Int32,
        rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_chunks = M * (K // fx.Int32(128))
        grid_x = (total_chunks + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        _act_quant_g_kernel(X, XQ, XS, XSUM, M, K, act_g, sum_g, rot_block, rot_seed).launch(
            grid=(grid_x, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(4), fx.Int32(2048), fx.Int32(32), fx.Int32(32),
            fx.Int32(128), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_act_rwht_quant_a8_pt_launcher(
    dtype_str: str = "bf16",
    warps_per_cta: int = 16,
    write_sum: bool = True,
):
    """Stage 1 (per-token): BF16 [M, K] -> optional RWHT-128 -> INT8x4 [M, K/4],
    FP32 x_scale [M, 1], INT32 x_sum [M, K/sum_g].
    1-pass LDS-cached RWHT for K <= 6144 (24 KB LDS; 16 warps for low K=6144 latency).
    `warps_per_cta` and `write_sum=False` allow lightweight variants for M=1 INT8 linears
    that do not consume XSUM.
    """
    assert dtype_str == "bf16"
    assert warps_per_cta >= 1 and (warps_per_cta & (warps_per_cta - 1)) == 0
    block_size = warps_per_cta * 32
    BlockMax = fx.coop.BlockReduce[fx.Float32, block_size]
    BlockSumI32 = fx.coop.BlockReduce[fx.Int32, block_size]

    @fx.struct
    class PtShared:
        red_f: BlockMax.SharedStorage
        red_i: BlockSumI32.SharedStorage
        x_lds: fx.Array[fx.Float32, _LDS_PT_MAX_K, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _act_quant_pt_kernel(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        chunks_per_row = K // fx.Int32(128)
        row_w4 = K // fx.Int32(4)
        smem = fx.SharedAllocator().allocate(PtShared).peek()
        x_lds = smem.x_lds

        if m < M:
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            use_lds = K <= fx.Int32(_LDS_PT_MAX_K)

            amax_l = fx.Float32(0.0)
            for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                v0, v1, v2, v3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)
                if rot_block == fx.Int32(128):
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                if use_lds:
                    vv = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                    (x_lds.ptr + k_base).store(vv.ir_value())
                la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                amax_l = fx.max(amax_l, la)

            amax = BlockMax(amax_l, fx.ReductionOp.MAX, storage=smem.red_f)
            zero_f = fx.Float32(0.0)
            scale = amax * fx.Float32(1.0 / 127.0)
            inv_scale = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
            if tid == fx.Int32(0):
                XS[m] = scale

            sum_l = fx.Int32(0)
            for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                v0 = zero_f
                v1 = zero_f
                v2 = zero_f
                v3 = zero_f
                if use_lds:
                    vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                    v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                else:
                    xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                    v0, v1, v2, v3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)
                    if rot_block == fx.Int32(128):
                        v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                        v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                        v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                        v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                        v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                q0 = _quant_i8_elem(v0, inv_scale)
                q1 = _quant_i8_elem(v1, inv_scale)
                q2 = _quant_i8_elem(v2, inv_scale)
                q3 = _quant_i8_elem(v3, inv_scale)
                XQ[m * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                if const_expr(write_sum):
                    ls = (q0 + q1) + (q2 + q3)
                    gs_8 = _group_sum_i32(ls, 8)
                    if sum_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XSUM[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                    elif sum_g == fx.Int32(128):
                        gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                        gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                        if lane == fx.Int32(0):
                            XSUM[m * chunks_per_row + c_idx] = gs_32
                    else:
                        sum_l = sum_l + ls

            if const_expr(write_sum):
                if sum_g != fx.Int32(32) and sum_g != fx.Int32(128):
                    tot_s = BlockSumI32(sum_l, fx.ReductionOp.ADD, storage=smem.red_i)
                    if tid == fx.Int32(0):
                        XSUM[m] = tot_s

    @flyc.jit
    def launch(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _act_quant_pt_kernel(X, XQ, XS, XSUM, M, K, sum_g, rot_block, rot_seed).launch(
            grid=(M, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(4), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(128), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_act_rwht_quant_a8_pt_reg_launcher(
    dtype_str: str = "bf16",
    warps_per_cta: int = 16,
):
    """Register-resident per-token RWHT-128 + A8 quant for M=1 decode.

    Each warp handles up to two 128-element chunks entirely in VGPRs (no LDS
    round-trip and no XSUM reduction). Valid when K <= warps_per_cta * 256.
    """
    assert dtype_str == "bf16"
    assert warps_per_cta >= 1 and (warps_per_cta & (warps_per_cta - 1)) == 0
    block_size = warps_per_cta * 32
    BlockMax = fx.coop.BlockReduce[fx.Float32, block_size]

    @fx.struct
    class PtRegShared:
        red_f: BlockMax.SharedStorage

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _act_quant_pt_reg_kernel(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        chunks_per_row = K // fx.Int32(128)
        row_w4 = K // fx.Int32(4)
        smem = fx.SharedAllocator().allocate(PtRegShared).peek()

        if m < M:
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            zero_f = fx.Float32(0.0)

            c0 = warp
            c1 = warp + fx.Int32(warps_per_cta)
            ok0 = c0 < chunks_per_row
            ok1 = c1 < chunks_per_row

            a0 = zero_f
            a1 = zero_f
            a2 = zero_f
            a3 = zero_f
            b0 = zero_f
            b1 = zero_f
            b2 = zero_f
            b3 = zero_f
            if ok0:
                k0 = c0 * fx.Int32(128) + lane * fx.Int32(4)
                xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c0 * fx.Int32(32) + lane)
                a0, a1, a2, a3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)
                if rot_block == fx.Int32(128):
                    a0 = _fmix32_sign_flip(a0, k0, rot_seed)
                    a1 = _fmix32_sign_flip(a1, k0 + fx.Int32(1), rot_seed)
                    a2 = _fmix32_sign_flip(a2, k0 + fx.Int32(2), rot_seed)
                    a3 = _fmix32_sign_flip(a3, k0 + fx.Int32(3), rot_seed)
                    a0, a1, a2, a3 = _fwht128_wave32(a0, a1, a2, a3, lane)
            if ok1:
                k1 = c1 * fx.Int32(128) + lane * fx.Int32(4)
                xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c1 * fx.Int32(32) + lane)
                b0, b1, b2, b3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)
                if rot_block == fx.Int32(128):
                    b0 = _fmix32_sign_flip(b0, k1, rot_seed)
                    b1 = _fmix32_sign_flip(b1, k1 + fx.Int32(1), rot_seed)
                    b2 = _fmix32_sign_flip(b2, k1 + fx.Int32(2), rot_seed)
                    b3 = _fmix32_sign_flip(b3, k1 + fx.Int32(3), rot_seed)
                    b0, b1, b2, b3 = _fwht128_wave32(b0, b1, b2, b3, lane)

            la = fx.max(fx.max(fmath.absf(a0), fmath.absf(a1)), fx.max(fmath.absf(a2), fmath.absf(a3)))
            lb = fx.max(fx.max(fmath.absf(b0), fmath.absf(b1)), fx.max(fmath.absf(b2), fmath.absf(b3)))
            amax = BlockMax(fx.max(la, lb), fx.ReductionOp.MAX, storage=smem.red_f)
            scale = amax * fx.Float32(1.0 / 127.0)
            inv_scale = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
            if tid == fx.Int32(0):
                XS[m] = scale

            if ok0:
                q0 = _quant_i8_elem(a0, inv_scale)
                q1 = _quant_i8_elem(a1, inv_scale)
                q2 = _quant_i8_elem(a2, inv_scale)
                q3 = _quant_i8_elem(a3, inv_scale)
                XQ[m * row_w4 + c0 * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
            if ok1:
                q0 = _quant_i8_elem(b0, inv_scale)
                q1 = _quant_i8_elem(b1, inv_scale)
                q2 = _quant_i8_elem(b2, inv_scale)
                q3 = _quant_i8_elem(b3, inv_scale)
                XQ[m * row_w4 + c1 * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)

    @flyc.jit
    def launch(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _act_quant_pt_reg_kernel(X, XQ, XS, XSUM, M, K, sum_g, rot_block, rot_seed).launch(
            grid=(M, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(128), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_rmsnorm_rwht_quant_a8_launcher(dtype_str: str = "bf16", bf16_round: bool = False):
    """Fused RMSNorm + optional RWHT-128 + A8 quant (single launch, zero n1/n2 round-trip).
    Handles act_g in {32, 128, K} and sum_g in {32, 128, K}; 1-pass LDS-cached for K <= 6144.
    """
    assert dtype_str == "bf16"
    warps_per_cta = 8
    block_size = warps_per_cta * 32
    BlockSumF = fx.coop.BlockReduce[fx.Float32, block_size]
    BlockSumI = fx.coop.BlockReduce[fx.Int32, block_size]

    @fx.struct
    class RmsQShared:
        red_f: BlockSumF.SharedStorage
        red_f2: BlockSumF.SharedStorage
        red_i: BlockSumI.SharedStorage
        x_lds: fx.Array[fx.Float32, _LDS_PT_MAX_K, 16]

    @flyc.kernel
    def _rms_q8_kernel(
        X: fx.Pointer, WN: fx.Pointer,
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, eps: fx.Float32,
        act_g: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        chunks_per_row = K // fx.Int32(128)
        row_w4 = K // fx.Int32(4)
        smem = fx.SharedAllocator().allocate(RmsQShared).peek()
        x_lds = smem.x_lds

        if m < M:
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            wn_t = fx.rocdl.make_buffer_tensor(fx.make_view(WN, fx.make_layout(K, 1)))
            wn_d = fx.logical_divide(wn_t, fx.make_layout(4, 1))
            atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            use_lds = K <= fx.Int32(_LDS_PT_MAX_K)
            is_pt = (act_g != fx.Int32(32)) & (act_g != fx.Int32(128))
            zero_f = fx.Float32(0.0)

            # Pass 1: sumsq (and cache normalized+rotated values when K <= 6144? No, need inv_rms first:
            # cache raw X in LDS so Pass 2 avoids global re-read!).
            sumsq_l = zero_f
            for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                v0, v1, v2, v3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)
                sumsq_l = sumsq_l + (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)
                if use_lds:
                    vv = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                    (x_lds.ptr + k_base).store(vv.ir_value())

            total_ss = BlockSumF(sumsq_l, fx.ReductionOp.ADD, storage=smem.red_f)
            inv_rms = fmath.rsqrt(total_ss / _i32_to_f32(K) + eps)

            # Pass 2: apply norm weight + optional RWHT-128; if grouped quantize immediately, else find amax.
            amax_l = zero_f
            for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                v0 = zero_f
                v1 = zero_f
                v2 = zero_f
                v3 = zero_f
                if use_lds:
                    vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                    v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                else:
                    xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                    v0, v1, v2, v3 = xv[0].to(fx.Float32), xv[1].to(fx.Float32), xv[2].to(fx.Float32), xv[3].to(fx.Float32)
                wv = _load_vec(atom64, 4, fx.BFloat16, wn_d, c_idx * fx.Int32(32) + lane)
                v0 = (v0 * inv_rms) * wv[0].to(fx.Float32)
                v1 = (v1 * inv_rms) * wv[1].to(fx.Float32)
                v2 = (v2 * inv_rms) * wv[2].to(fx.Float32)
                v3 = (v3 * inv_rms) * wv[3].to(fx.Float32)
                if const_expr(bf16_round):
                    v0 = v0.to(fx.BFloat16).to(fx.Float32)
                    v1 = v1.to(fx.BFloat16).to(fx.Float32)
                    v2 = v2.to(fx.BFloat16).to(fx.Float32)
                    v3 = v3.to(fx.BFloat16).to(fx.Float32)
                if rot_block == fx.Int32(128):
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)

                if is_pt:
                    if use_lds:
                        vv2 = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                        (x_lds.ptr + k_base).store(vv2.ir_value())
                    la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                    amax_l = fx.max(amax_l, la)
                else:
                    la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                    amax_8 = _group_max_f32(la, 8)
                    amax_32 = fx.max(amax_8, fx.shuffle_xor(amax_8, 8, width=32))
                    amax_32 = fx.max(amax_32, fx.shuffle_xor(amax_32, 16, width=32))
                    amax_g = (act_g == fx.Int32(32)).select(amax_8, amax_32)
                    sc = amax_g * fx.Float32(1.0 / 127.0)
                    inv_sc = (amax_g > zero_f).select(fx.Float32(127.0) / amax_g, zero_f)
                    q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                    q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                    XQ[m * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                    if act_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XS[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = sc
                    else:
                        if lane == fx.Int32(0):
                            XS[m * chunks_per_row + c_idx] = sc
                    ls = (q0 + q1) + (q2 + q3)
                    gs_8 = _group_sum_i32(ls, 8)
                    if sum_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XSUM[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                    else:
                        gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                        gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                        if lane == fx.Int32(0):
                            XSUM[m * chunks_per_row + c_idx] = gs_32

            if is_pt:
                amax = BlockSumF(amax_l, fx.ReductionOp.MAX, storage=smem.red_f2)
                sc = amax * fx.Float32(1.0 / 127.0)
                inv_sc = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
                if tid == fx.Int32(0):
                    XS[m] = sc
                sum_l = fx.Int32(0)
                for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                    k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                    v0 = zero_f
                    v1 = zero_f
                    v2 = zero_f
                    v3 = zero_f
                    if use_lds:
                        vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                        v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                    else:
                        xv = _load_vec(atom64, 4, fx.BFloat16, x_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                        wv = _load_vec(atom64, 4, fx.BFloat16, wn_d, c_idx * fx.Int32(32) + lane)
                        v0 = (xv[0].to(fx.Float32) * inv_rms) * wv[0].to(fx.Float32)
                        v1 = (xv[1].to(fx.Float32) * inv_rms) * wv[1].to(fx.Float32)
                        v2 = (xv[2].to(fx.Float32) * inv_rms) * wv[2].to(fx.Float32)
                        v3 = (xv[3].to(fx.Float32) * inv_rms) * wv[3].to(fx.Float32)
                        if const_expr(bf16_round):
                            v0 = v0.to(fx.BFloat16).to(fx.Float32)
                            v1 = v1.to(fx.BFloat16).to(fx.Float32)
                            v2 = v2.to(fx.BFloat16).to(fx.Float32)
                            v3 = v3.to(fx.BFloat16).to(fx.Float32)
                        if rot_block == fx.Int32(128):
                            v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                            v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                            v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                            v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                            v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                    q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                    q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                    XQ[m * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                    ls = (q0 + q1) + (q2 + q3)
                    gs_8 = _group_sum_i32(ls, 8)
                    if sum_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XSUM[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                    elif sum_g == fx.Int32(128):
                        gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                        gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                        if lane == fx.Int32(0):
                            XSUM[m * chunks_per_row + c_idx] = gs_32
                    else:
                        sum_l = sum_l + ls
                if sum_g != fx.Int32(32) and sum_g != fx.Int32(128):
                    tot_s = BlockSumI(sum_l, fx.ReductionOp.ADD, storage=smem.red_i)
                    if tid == fx.Int32(0):
                        XSUM[m] = tot_s

    @flyc.jit
    def launch(
        X: fx.Pointer, WN: fx.Pointer,
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, eps: fx.Float32,
        act_g: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rms_q8_kernel(X, WN, XQ, XS, XSUM, M, K, eps, act_g, sum_g, rot_block, rot_seed).launch(
            grid=(M, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1), fx.Int32(2048), fx.Float32(1e-6),
            fx.Int32(128), fx.Int32(32), fx.Int32(128), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_add_rmsnorm_rwht_quant_a8_launcher(dtype_str: str = "bf16", bf16_round: bool = False):
    """Fused residual Add + RMSNorm + optional RWHT-128 + A8 quant (eliminates standalone add launch).
    Computes H_OUT = H + DELTA (BF16), then normalizes H_OUT with WN, rotates, and quantizes.
    """
    assert dtype_str == "bf16"
    warps_per_cta = 8
    block_size = warps_per_cta * 32
    BlockSumF = fx.coop.BlockReduce[fx.Float32, block_size]
    BlockSumI = fx.coop.BlockReduce[fx.Int32, block_size]

    @fx.struct
    class AddRmsQShared:
        red_f: BlockSumF.SharedStorage
        red_f2: BlockSumF.SharedStorage
        red_i: BlockSumI.SharedStorage
        x_lds: fx.Array[fx.Float32, _LDS_PT_MAX_K, 16]

    @flyc.kernel
    def _add_rms_q8_kernel(
        H: fx.Pointer, DELTA: fx.Pointer, WN: fx.Pointer,
        H_OUT: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, eps: fx.Float32,
        act_g: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        chunks_per_row = K // fx.Int32(128)
        row_w4 = K // fx.Int32(4)
        smem = fx.SharedAllocator().allocate(AddRmsQShared).peek()
        x_lds = smem.x_lds

        if m < M:
            h_t = fx.rocdl.make_buffer_tensor(fx.make_view(H, fx.make_layout(M * K, 1)))
            h_d = fx.logical_divide(h_t, fx.make_layout(4, 1))
            d_t = fx.rocdl.make_buffer_tensor(fx.make_view(DELTA, fx.make_layout(M * K, 1)))
            d_d = fx.logical_divide(d_t, fx.make_layout(4, 1))
            wn_t = fx.rocdl.make_buffer_tensor(fx.make_view(WN, fx.make_layout(K, 1)))
            wn_d = fx.logical_divide(wn_t, fx.make_layout(4, 1))
            atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            use_lds = K <= fx.Int32(_LDS_PT_MAX_K)
            is_pt = (act_g != fx.Int32(32)) & (act_g != fx.Int32(128))
            zero_f = fx.Float32(0.0)

            sumsq_l = zero_f
            for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                off4 = m * row_w4 + c_idx * fx.Int32(32) + lane
                hv = _load_vec(atom64, 4, fx.BFloat16, h_d, off4)
                dv = _load_vec(atom64, 4, fx.BFloat16, d_d, off4)
                v0 = hv[0].to(fx.Float32) + dv[0].to(fx.Float32)
                v1 = hv[1].to(fx.Float32) + dv[1].to(fx.Float32)
                v2 = hv[2].to(fx.Float32) + dv[2].to(fx.Float32)
                v3 = hv[3].to(fx.Float32) + dv[3].to(fx.Float32)
                out_v = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32).to(fx.BFloat16)
                (H_OUT + (m * K + k_base)).store(out_v.ir_value())
                if const_expr(bf16_round):
                    v0 = out_v[0].to(fx.Float32)
                    v1 = out_v[1].to(fx.Float32)
                    v2 = out_v[2].to(fx.Float32)
                    v3 = out_v[3].to(fx.Float32)
                sumsq_l = sumsq_l + (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)
                if use_lds:
                    vv = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                    (x_lds.ptr + k_base).store(vv.ir_value())

            total_ss = BlockSumF(sumsq_l, fx.ReductionOp.ADD, storage=smem.red_f)
            inv_rms = fmath.rsqrt(total_ss / _i32_to_f32(K) + eps)

            amax_l = zero_f
            for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                v0 = zero_f
                v1 = zero_f
                v2 = zero_f
                v3 = zero_f
                if use_lds:
                    vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                    v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                else:
                    hv = _load_vec(atom64, 4, fx.BFloat16, h_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                    dv = _load_vec(atom64, 4, fx.BFloat16, d_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                    v0 = hv[0].to(fx.Float32) + dv[0].to(fx.Float32)
                    v1 = hv[1].to(fx.Float32) + dv[1].to(fx.Float32)
                    v2 = hv[2].to(fx.Float32) + dv[2].to(fx.Float32)
                    v3 = hv[3].to(fx.Float32) + dv[3].to(fx.Float32)
                    if const_expr(bf16_round):
                        v0 = v0.to(fx.BFloat16).to(fx.Float32)
                        v1 = v1.to(fx.BFloat16).to(fx.Float32)
                        v2 = v2.to(fx.BFloat16).to(fx.Float32)
                        v3 = v3.to(fx.BFloat16).to(fx.Float32)
                wv = _load_vec(atom64, 4, fx.BFloat16, wn_d, c_idx * fx.Int32(32) + lane)
                v0 = (v0 * inv_rms) * wv[0].to(fx.Float32)
                v1 = (v1 * inv_rms) * wv[1].to(fx.Float32)
                v2 = (v2 * inv_rms) * wv[2].to(fx.Float32)
                v3 = (v3 * inv_rms) * wv[3].to(fx.Float32)
                if const_expr(bf16_round):
                    v0 = v0.to(fx.BFloat16).to(fx.Float32)
                    v1 = v1.to(fx.BFloat16).to(fx.Float32)
                    v2 = v2.to(fx.BFloat16).to(fx.Float32)
                    v3 = v3.to(fx.BFloat16).to(fx.Float32)
                if rot_block == fx.Int32(128):
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)

                if is_pt:
                    if use_lds:
                        vv2 = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                        (x_lds.ptr + k_base).store(vv2.ir_value())
                    la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                    amax_l = fx.max(amax_l, la)
                else:
                    la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                    amax_8 = _group_max_f32(la, 8)
                    amax_32 = fx.max(amax_8, fx.shuffle_xor(amax_8, 8, width=32))
                    amax_32 = fx.max(amax_32, fx.shuffle_xor(amax_32, 16, width=32))
                    amax_g = (act_g == fx.Int32(32)).select(amax_8, amax_32)
                    sc = amax_g * fx.Float32(1.0 / 127.0)
                    inv_sc = (amax_g > zero_f).select(fx.Float32(127.0) / amax_g, zero_f)
                    q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                    q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                    XQ[m * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                    if act_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XS[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = sc
                    else:
                        if lane == fx.Int32(0):
                            XS[m * chunks_per_row + c_idx] = sc
                    ls = (q0 + q1) + (q2 + q3)
                    gs_8 = _group_sum_i32(ls, 8)
                    if sum_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XSUM[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                    else:
                        gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                        gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                        if lane == fx.Int32(0):
                            XSUM[m * chunks_per_row + c_idx] = gs_32

            if is_pt:
                amax = BlockSumF(amax_l, fx.ReductionOp.MAX, storage=smem.red_f2)
                sc = amax * fx.Float32(1.0 / 127.0)
                inv_sc = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
                if tid == fx.Int32(0):
                    XS[m] = sc
                sum_l = fx.Int32(0)
                for c_idx in fx.range(warp, chunks_per_row, warps_per_cta):
                    k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                    v0 = zero_f
                    v1 = zero_f
                    v2 = zero_f
                    v3 = zero_f
                    if use_lds:
                        vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                        v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                    else:
                        hv = _load_vec(atom64, 4, fx.BFloat16, h_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                        dv = _load_vec(atom64, 4, fx.BFloat16, d_d, m * row_w4 + c_idx * fx.Int32(32) + lane)
                        wv = _load_vec(atom64, 4, fx.BFloat16, wn_d, c_idx * fx.Int32(32) + lane)
                        if const_expr(bf16_round):
                            s0 = (hv[0].to(fx.Float32) + dv[0].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            s1 = (hv[1].to(fx.Float32) + dv[1].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            s2 = (hv[2].to(fx.Float32) + dv[2].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            s3 = (hv[3].to(fx.Float32) + dv[3].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            v0 = ((s0 * inv_rms) * wv[0].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            v1 = ((s1 * inv_rms) * wv[1].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            v2 = ((s2 * inv_rms) * wv[2].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                            v3 = ((s3 * inv_rms) * wv[3].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                        else:
                            v0 = ((hv[0].to(fx.Float32) + dv[0].to(fx.Float32)) * inv_rms) * wv[0].to(fx.Float32)
                            v1 = ((hv[1].to(fx.Float32) + dv[1].to(fx.Float32)) * inv_rms) * wv[1].to(fx.Float32)
                            v2 = ((hv[2].to(fx.Float32) + dv[2].to(fx.Float32)) * inv_rms) * wv[2].to(fx.Float32)
                            v3 = ((hv[3].to(fx.Float32) + dv[3].to(fx.Float32)) * inv_rms) * wv[3].to(fx.Float32)
                        if rot_block == fx.Int32(128):
                            v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                            v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                            v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                            v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                            v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                    q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                    q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                    XQ[m * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                    ls = (q0 + q1) + (q2 + q3)
                    gs_8 = _group_sum_i32(ls, 8)
                    if sum_g == fx.Int32(32):
                        if (lane & fx.Int32(7)) == fx.Int32(0):
                            XSUM[m * (K // fx.Int32(32)) + c_idx * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
                    elif sum_g == fx.Int32(128):
                        gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                        gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                        if lane == fx.Int32(0):
                            XSUM[m * chunks_per_row + c_idx] = gs_32
                    else:
                        sum_l = sum_l + ls
                if sum_g != fx.Int32(32) and sum_g != fx.Int32(128):
                    tot_s = BlockSumI(sum_l, fx.ReductionOp.ADD, storage=smem.red_i)
                    if tid == fx.Int32(0):
                        XSUM[m] = tot_s

    @flyc.jit
    def launch(
        H: fx.Pointer, DELTA: fx.Pointer, WN: fx.Pointer,
        H_OUT: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        M: fx.Int32, K: fx.Int32, eps: fx.Float32,
        act_g: fx.Int32, sum_g: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _add_rms_q8_kernel(H, DELTA, WN, H_OUT, XQ, XS, XSUM, M, K, eps, act_g, sum_g, rot_block, rot_seed).launch(
            grid=(M, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1), fx.Int32(2048), fx.Float32(1e-6),
            fx.Int32(128), fx.Int32(32), fx.Int32(128), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i4_w4a8_gu_silu_q8_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 16,
    cache_mod: int = 3,
    mode: str = "g32_a128",
    rot_block: int = 128,
):
    """Fused Gate+Up+SiLU*Mul -> optional RWHT-128 -> A8 quant (zero mlp_mid round-trip!).

    mode in {"g32_a128", "g32_a32", "pc_a128"}:
      - g32_a128 (rot=128): tile_n=128, writes ox_scale[N/128], ox_sum[N/32]
      - g32_a32  (rot=0):   tile_n=32,  writes ox_scale[N/32],  ox_sum[N/32]
      - pc_a128  (rot=128): tile_n=128, writes ox_scale[N/128], ox_sum[N/128]
    """
    assert dtype_str == "bf16"
    assert mode in ("g32_a128", "g32_a32", "pc_a128")
    tile_n = 32 if (mode == "g32_a32" and rot_block == 0) else 128
    act_g = 32 if mode == "g32_a32" else 128
    block_size = warps_per_block * 32
    rows_per_wave = tile_n // warps_per_block
    assert rows_per_wave * warps_per_block == tile_n

    @fx.struct
    class GuQ8Shared:
        vals: fx.Array[fx.Float32, tile_n, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gu_silu_q8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
    ):
        blk = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(GuQ8Shared).peek()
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

        xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(k_w4, 1)))
        xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
        wg_t = fx.rocdl.make_buffer_tensor(fx.make_view(WG, fx.make_layout(N * k_i4w, 1)))
        wg_d = fx.logical_divide(wg_t, fx.make_layout(4, 1))
        wu_t = fx.rocdl.make_buffer_tensor(fx.make_view(WU, fx.make_layout(N * k_i4w, 1)))
        wu_d = fx.logical_divide(wu_t, fx.make_layout(4, 1))
        x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

        row_base_cta = blk * fx.Int32(tile_n)
        for ri in range_constexpr(rows_per_wave):
            local_n = warp * fx.Int32(rows_per_wave) + fx.Int32(ri)
            n_idx = row_base_cta + local_n
            if n_idx < N:
                gv = _emit_dot_row_ilp2(
                    xq_d, x_atom, wg_d, w_atom, XS, XSUM, WSG,
                    n_idx, 1, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                uv = _emit_dot_row_ilp2(
                    xq_d, x_atom, wu_d, w_atom, XS, XSUM, WSU,
                    n_idx, 1, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                if lane == fx.Int32(0):
                    (lds.ptr + local_n).store((_silu(gv[0]) * uv[0]).ir_value())

        _wg_barrier()

        if warp == fx.Int32(0):
            if tile_n == 128:
                kb = lane * fx.Int32(4)
                k_glob = row_base_cta + kb
                vv = (lds.ptr + kb).load(fx.Float32x4)
                v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                if rot_block == 128:
                    v0 = _fmix32_sign_flip(v0, k_glob, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_glob + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_glob + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_glob + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                amax_8 = _group_max_f32(la, 8)
                amax_32 = fx.max(amax_8, fx.shuffle_xor(amax_8, 8, width=32))
                amax_32 = fx.max(amax_32, fx.shuffle_xor(amax_32, 16, width=32))
                amax = amax_8 if act_g == 32 else amax_32
                zf = fx.Float32(0.0)
                sc = amax * fx.Float32(1.0 / 127.0)
                inv_sc = (amax > zf).select(fx.Float32(127.0) / amax, zf)
                q0, q1 = _quant_i8_elem(v0, inv_sc), _quant_i8_elem(v1, inv_sc)
                q2, q3 = _quant_i8_elem(v2, inv_sc), _quant_i8_elem(v3, inv_sc)
                OXQ[blk * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
                if act_g == 32:
                    if (lane & fx.Int32(7)) == fx.Int32(0):
                        OXS[blk * fx.Int32(4) + (lane // fx.Int32(8))] = sc
                else:
                    if lane == fx.Int32(0):
                        OXS[blk] = sc
                ls = (q0 + q1) + (q2 + q3)
                gs_8 = _group_sum_i32(ls, 8)
                if mode == "pc_a128":
                    gs_32 = gs_8 + fx.shuffle_xor(gs_8, 8, width=32)
                    gs_32 = gs_32 + fx.shuffle_xor(gs_32, 16, width=32)
                    if lane == fx.Int32(0):
                        OXSUM[blk] = gs_32
                else:
                    if (lane & fx.Int32(7)) == fx.Int32(0):
                        OXSUM[blk * fx.Int32(4) + (lane // fx.Int32(8))] = gs_8
            else:
                if lane < fx.Int32(8):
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
                    OXQ[blk * fx.Int32(8) + lane] = _pack_4_i8(q0, q1, q2, q3)
                    gs = _group_sum_i32((q0 + q1) + (q2 + q3), 8)
                    if lane == fx.Int32(0):
                        OXS[blk] = sc
                        OXSUM[blk] = gs

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer, WU: fx.Pointer, WSU: fx.Pointer,
        OXQ: fx.Pointer, OXS: fx.Pointer, OXSUM: fx.Pointer,
        N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _gu_silu_q8_kernel(XQ, XS, XSUM, WG, WSG, WU, WSU, OXQ, OXS, OXSUM, N, K, w_g, a_g, s_g, rot_seed).launch(
            grid=(N // fx.Int32(tile_n), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(6144), fx.Int32(2048),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i4_w4a8_gemv_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 2,
    cache_mod: int = 3,
    mode: str = "any",
):
    """Stage 2A: High-BW broken-chain ILP=2 zero-div sdot4 GEMV kernel."""
    assert dtype_str == "bf16"
    assert rows_per_warp in (1, 2, 4)
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gemv_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp)
        m = fx.block_idx.y

        if m < M and n_base < N:
            k_step = K // fx.Int32(32)
            k_w4 = K // fx.Int32(4)
            k_i4w = K // fx.Int32(8)
            wg_per_row = K // w_g
            ag_per_row = K // a_g
            sg_per_row = K // s_g
            w_div = w_g // fx.Int32(32)
            a_div = a_g // fx.Int32(32)
            s_div = s_g // fx.Int32(32)

            xq_m = XQ + m * k_w4
            xs_m = XS + m * ag_per_row
            xsum_m = XSUM + m * sg_per_row
            xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(xq_m, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * k_i4w, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            if (n_base + fx.Int32(rows_per_warp - 1)) < N:
                vals = _emit_dot_row_ilp2(
                    xq_d, x_atom, w_d, w_atom, xs_m, xsum_m, WS,
                    n_base, rows_per_warp, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row,
                    w_div, a_div, s_div, mode,
                )
                if lane == fx.Int32(0):
                    for r in range_constexpr(rows_per_warp):
                        Y[m * N + n_base + fx.Int32(r)] = vals[r].to(fx.BFloat16)
            else:
                # Tail rows when N % rows_per_warp != 0.
                for r in range_constexpr(rows_per_warp):
                    nr = n_base + fx.Int32(r)
                    if nr < N:
                        vals = _emit_dot_row_ilp2(
                            xq_d, x_atom, w_d, w_atom, xs_m, xsum_m, WS,
                            nr, 1, k_step, lane,
                            w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row,
                            w_div, a_div, s_div, mode,
                        )
                        if lane == fx.Int32(0):
                            Y[m * N + nr] = vals[0].to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rpc = fx.Int32(warps_per_block * rows_per_warp)
        _gemv_kernel(XQ, XS, XSUM, W, WS, Y, M, N, K, w_g, a_g, s_g).launch(
            grid=((N + rpc - fx.Int32(1)) // rpc, M, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i4_w4a8_qkv_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    cache_mod: int = 3,
    mode: str = "any",
):
    """Zero-repack fused Q+K+V W4A8 GEMV (1 launch instead of 3; turns tiny K/V into full grid)."""
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _qkv_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_glob = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp)
        n_qk = NQ + NK
        n_tot = n_qk + NV

        if n_glob < n_tot:
            k_step = K // fx.Int32(32)
            k_w4 = K // fx.Int32(4)
            k_i4w = K // fx.Int32(8)
            wg_per_row = K // w_g
            ag_per_row = K // a_g
            sg_per_row = K // s_g
            w_div = w_g // fx.Int32(32)
            a_div = a_g // fx.Int32(32)
            s_div = s_g // fx.Int32(32)

            xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            if n_glob < NQ:
                wt = fx.rocdl.make_buffer_tensor(fx.make_view(WQ, fx.make_layout(NQ * k_i4w, 1)))
                wd = fx.logical_divide(wt, fx.make_layout(4, 1))
                vals = _emit_dot_row_ilp2(
                    xq_d, x_atom, wd, w_atom, XS, XSUM, WSQ,
                    n_glob, rows_per_warp, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                if lane == fx.Int32(0):
                    for r in range_constexpr(rows_per_warp):
                        YQ[n_glob + fx.Int32(r)] = vals[r].to(fx.BFloat16)
            elif n_glob < n_qk:
                nl = n_glob - NQ
                wt = fx.rocdl.make_buffer_tensor(fx.make_view(WK, fx.make_layout(NK * k_i4w, 1)))
                wd = fx.logical_divide(wt, fx.make_layout(4, 1))
                vals = _emit_dot_row_ilp2(
                    xq_d, x_atom, wd, w_atom, XS, XSUM, WSK,
                    nl, rows_per_warp, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                if lane == fx.Int32(0):
                    for r in range_constexpr(rows_per_warp):
                        YK[nl + fx.Int32(r)] = vals[r].to(fx.BFloat16)
            else:
                nl = n_glob - n_qk
                wt = fx.rocdl.make_buffer_tensor(fx.make_view(WV, fx.make_layout(NV * k_i4w, 1)))
                wd = fx.logical_divide(wt, fx.make_layout(4, 1))
                vals = _emit_dot_row_ilp2(
                    xq_d, x_atom, wd, w_atom, XS, XSUM, WSV,
                    nl, rows_per_warp, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                if lane == fx.Int32(0):
                    for r in range_constexpr(rows_per_warp):
                        YV[nl + fx.Int32(r)] = vals[r].to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        n_tot = NQ + NK + NV
        rpc = fx.Int32(warps_per_block * rows_per_warp)
        _qkv_kernel(
            XQ, XS, XSUM, WQ, WSQ, WK, WSK, WV, WSV, YQ, YK, YV,
            NQ, NK, NV, K, w_g, a_g, s_g,
        ).launch(grid=((n_tot + rpc - fx.Int32(1)) // rpc, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(2048), fx.Int32(256), fx.Int32(256), fx.Int32(2048),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i4_w4a8_gu_silu_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    cache_mod: int = 3,
    mode: str = "any",
):
    """Zero-repack fused Gate+Up+SiLU*Mul W4A8 GEMV (1 launch instead of 3; zero gate/up buffers)."""
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gu_silu_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp)

        if n_base < N:
            k_step = K // fx.Int32(32)
            k_w4 = K // fx.Int32(4)
            k_i4w = K // fx.Int32(8)
            wg_per_row = K // w_g
            ag_per_row = K // a_g
            sg_per_row = K // s_g
            w_div = w_g // fx.Int32(32)
            a_div = a_g // fx.Int32(32)
            s_div = s_g // fx.Int32(32)

            xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
            wg_t = fx.rocdl.make_buffer_tensor(fx.make_view(WG, fx.make_layout(N * k_i4w, 1)))
            wg_d = fx.logical_divide(wg_t, fx.make_layout(4, 1))
            wu_t = fx.rocdl.make_buffer_tensor(fx.make_view(WU, fx.make_layout(N * k_i4w, 1)))
            wu_d = fx.logical_divide(wu_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            if (n_base + fx.Int32(rows_per_warp - 1)) < N:
                g_vals = _emit_dot_row_ilp2(
                    xq_d, x_atom, wg_d, w_atom, XS, XSUM, WSG,
                    n_base, rows_per_warp, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                u_vals = _emit_dot_row_ilp2(
                    xq_d, x_atom, wu_d, w_atom, XS, XSUM, WSU,
                    n_base, rows_per_warp, k_step, lane,
                    w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                )
                if lane == fx.Int32(0):
                    for r in range_constexpr(rows_per_warp):
                        Y[n_base + fx.Int32(r)] = (_silu(g_vals[r]) * u_vals[r]).to(fx.BFloat16)
            else:
                for r in range_constexpr(rows_per_warp):
                    nr = n_base + fx.Int32(r)
                    if nr < N:
                        gv = _emit_dot_row_ilp2(
                            xq_d, x_atom, wg_d, w_atom, XS, XSUM, WSG,
                            nr, 1, k_step, lane,
                            w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                        )
                        uv = _emit_dot_row_ilp2(
                            xq_d, x_atom, wu_d, w_atom, XS, XSUM, WSU,
                            nr, 1, k_step, lane,
                            w_g, a_g, s_g, K, wg_per_row, ag_per_row, sg_per_row, w_div, a_div, s_div, mode,
                        )
                        if lane == fx.Int32(0):
                            Y[nr] = (_silu(gv[0]) * uv[0]).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rpc = fx.Int32(warps_per_block * rows_per_warp)
        _gu_silu_kernel(XQ, XS, XSUM, WG, WSG, WU, WSU, Y, N, K, w_g, a_g, s_g).launch(
            grid=((N + rpc - fx.Int32(1)) // rpc, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(6144), fx.Int32(2048),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i4_w4a8_wmma_launcher(dtype_str: str = "bf16", mode: str = "any"):
    """Stage 2B: Prefill WMMA W4A8 kernel using gfx1201 wmma_i32_16x16x16_iu8.

    Tile: BM=64, BN=64, BK=32 (2x2 waves, reg_m=2, reg_n=2, 128 threads/CTA).
    Compile-time `mode` in {"pc_pt", "pc_a128", "g32_a128", "g32_a32", "any"} keeps
    VGPR usage low and eliminates unused branches. Prefetches WS/XS/XSUM before
    WMMA math to hide global scale latency.
    """
    assert dtype_str == "bf16"
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32", "any")
    BM = 64
    BN = 64
    N_THR = 128
    A_STRIDE = 12
    B_STRIDE = 6
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE

    @fx.struct
    class WmmaShared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]

    @flyc.kernel
    def _wmma_i4_w4a8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        bm_idx = fx.block_idx.y
        bn_idx = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        wave_m = wave // fx.Int32(2)
        wave_n = wave % fx.Int32(2)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)

        m0 = bm_idx * fx.Int32(BM)
        n0 = bn_idx * fx.Int32(BN)
        k_g32 = K // fx.Int32(32)
        k_w4 = K // fx.Int32(4)
        k_i4w = K // fx.Int32(8)
        wg_per_row = K // w_g
        ag_per_row = K // a_g
        sg_per_row = K // s_g
        w_div = w_g // fx.Int32(32)
        a_div = a_g // fx.Int32(32)
        s_div = s_g // fx.Int32(32)

        smem = fx.SharedAllocator().allocate(WmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds

        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)
        mask = fx.Int32(_NIBBLE_MASK)
        m8 = fx.Int32(8)
        zero_f32x8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
        zero_i32x8 = fx.Vector.from_elements([zero_i] * 8, fx.Int32)
        zero_i32x4 = fx.Vector.from_elements([zero_i] * 4, fx.Int32)
        zero_i32x2 = fx.Vector.from_elements([zero_i] * 2, fx.Int32)

        a_row = tid // fx.Int32(2)
        a_col4 = (tid % fx.Int32(2)) * fx.Int32(4)
        b_row = tid // fx.Int32(2)
        b_col2 = (tid % fx.Int32(2)) * fx.Int32(2)

        m_max = M - fx.Int32(1)
        xq_row_p = XQ + fx.min(m0 + a_row, m_max) * k_w4 + a_col4
        w_row_p = W + (n0 + b_row) * k_i4w + b_col2

        def _load_ab_global(g_idx):
            return (xq_row_p + g_idx * fx.Int32(8)).load(fx.Int32x4), (w_row_p + g_idx * fx.Int32(4)).load(fx.Int32x2)

        def _store_ab_lds(ag_v, bg_v, buf_idx):
            (a_lds.ptr + buf_idx * fx.Int32(A_BUF) + a_row * fx.Int32(A_STRIDE) + a_col4).store(ag_v.ir_value())
            (b_lds.ptr + buf_idx * fx.Int32(B_BUF) + b_row * fx.Int32(B_STRIDE) + b_col2).store(bg_v.ir_value())

        def _mma_step(buf_idx, acc_in):
            acc_o = [[acc_in[rm][rn] for rn in range_constexpr(2)] for rm in range_constexpr(2)]
            a_base = a_lds.ptr + buf_idx * fx.Int32(A_BUF)
            b_base = b_lds.ptr + buf_idx * fx.Int32(B_BUF)
            for k16 in range_constexpr(2):
                a_frags = []
                for rm in range_constexpr(2):
                    mr = wave_m * fx.Int32(32) + fx.Int32(rm * 16) + lw
                    a_frags.append((a_base + mr * fx.Int32(A_STRIDE) + fx.Int32(k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2))
                for rn in range_constexpr(2):
                    nr = wave_n * fx.Int32(32) + fx.Int32(rn * 16) + lw
                    wb = (b_base + nr * fx.Int32(B_STRIDE) + fx.Int32(k16 * 2) + lg).load(fx.Int32)
                    bf = fx.Vector.from_elements([wb & mask, _shrui_i32(wb, 4) & mask], fx.Int32)
                    for rm in range_constexpr(2):
                        acc_o[rm][rn] = _wmma_iu8(a_frags[rm], bf, acc_o[rm][rn])
            return acc_o

        def _load_ws(g_ws):
            return [
                _fp16_load_f32(WS, (n0 + wave_n * fx.Int32(32) + fx.Int32(rn * 16) + lw) * wg_per_row + g_ws)
                for rn in range_constexpr(2)
            ]

        def _load_xs_sub(g_xs, g_xsum, apply_sub):
            xs_ll = []
            sub_ll = []
            for rm in range_constexpr(2):
                mr_base = m0 + wave_m * fx.Int32(32) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                xs_ll.append([XS[fx.min(mr_base + fx.Int32(e), m_max) * ag_per_row + g_xs] for e in range_constexpr(8)])
                sub_ll.append([
                    apply_sub.select(m8 * XSUM[fx.min(mr_base + fx.Int32(e), m_max) * sg_per_row + g_xsum], zero_i)
                    for e in range_constexpr(8)
                ])
            return xs_ll, sub_ll

        def _apply_flush(f_in, t_in, ws_v, xs_ll, sub_ll):
            f_out = [[f_in[rm][rn] for rn in range_constexpr(2)] for rm in range_constexpr(2)]
            for rm in range_constexpr(2):
                xs_e = xs_ll[rm]
                sub_e = sub_ll[rm]
                for rn in range_constexpr(2):
                    wsv = ws_v[rn]
                    cf = f_out[rm][rn]
                    ci = t_in[rm][rn]
                    vals = [cf[e] + _i32_to_f32(ci[e] - sub_e[e]) * (wsv * xs_e[e]) for e in range_constexpr(8)]
                    f_out[rm][rn] = fx.Vector.from_elements(vals, fx.Float32)
            return f_out

        def _store_y(facc_final):
            for rn in range_constexpr(2):
                nr_g = n0 + wave_n * fx.Int32(32) + fx.Int32(rn * 16) + lw
                for rm in range_constexpr(2):
                    mr_base = m0 + wave_m * fx.Int32(32) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    out_v = facc_final[rm][rn]
                    for e in range_constexpr(8):
                        mr = mr_base + fx.Int32(e)
                        if_op = scf.IfOp(((mr < M) & (nr_g < N)).ir_value(), [], has_else=False)
                        with ir.InsertionPoint(if_op.then_block):
                            Y[mr * N + nr_g] = out_v[e].to(fx.BFloat16)
                            scf.yield_([])

        true_p = fx.Int32(1) != zero_i
        if mode == "pc_pt":
            t00 = zero_i32x8
            t01 = zero_i32x8
            t10 = zero_i32x8
            t11 = zero_i32x8
            ag0, bg0 = _load_ab_global(zero_i)
            _store_ab_lds(ag0, bg0, zero_i)
            _wg_barrier()
            for g in fx.range(0, k_g32, 1):
                cur = g & fx.Int32(1)
                nxt = cur ^ fx.Int32(1)
                has_nxt = (g + fx.Int32(1)) < k_g32
                agn = zero_i32x4
                bgn = zero_i32x2
                if has_nxt:
                    agn, bgn = _load_ab_global(g + fx.Int32(1))
                ta = _mma_step(cur, [[t00, t01], [t10, t11]])
                t00, t01, t10, t11 = ta[0][0], ta[0][1], ta[1][0], ta[1][1]
                if has_nxt:
                    _store_ab_lds(agn, bgn, nxt)
                    _wg_barrier()
            ws_v = _load_ws(zero_i)
            xs_ll, sub_ll = _load_xs_sub(zero_i, zero_i, true_p)
            _store_y(_apply_flush(
                [[zero_f32x8, zero_f32x8], [zero_f32x8, zero_f32x8]],
                [[t00, t01], [t10, t11]], ws_v, xs_ll, sub_ll,
            ))
        elif mode == "pc_a128":
            f00 = zero_f32x8
            f01 = zero_f32x8
            f10 = zero_f32x8
            f11 = zero_f32x8
            t00 = zero_i32x8
            t01 = zero_i32x8
            t10 = zero_i32x8
            t11 = zero_i32x8
            ws_v = _load_ws(zero_i)
            ag0, bg0 = _load_ab_global(zero_i)
            _store_ab_lds(ag0, bg0, zero_i)
            _wg_barrier()
            for g in fx.range(0, k_g32, 1):
                cur = g & fx.Int32(1)
                nxt = cur ^ fx.Int32(1)
                has_nxt = (g + fx.Int32(1)) < k_g32
                agn = zero_i32x4
                bgn = zero_i32x2
                if has_nxt:
                    agn, bgn = _load_ab_global(g + fx.Int32(1))
                ta = _mma_step(cur, [[t00, t01], [t10, t11]])
                t00, t01, t10, t11 = ta[0][0], ta[0][1], ta[1][0], ta[1][1]
                if (g & fx.Int32(3)) == fx.Int32(3):
                    gi = g >> fx.Int32(2)
                    xs_ll, sub_ll = _load_xs_sub(gi, gi, true_p)
                    fo = _apply_flush([[f00, f01], [f10, f11]], [[t00, t01], [t10, t11]], ws_v, xs_ll, sub_ll)
                    f00, f01, f10, f11 = fo[0][0], fo[0][1], fo[1][0], fo[1][1]
                    t00 = zero_i32x8
                    t01 = zero_i32x8
                    t10 = zero_i32x8
                    t11 = zero_i32x8
                if has_nxt:
                    _store_ab_lds(agn, bgn, nxt)
                    _wg_barrier()
            _store_y([[f00, f01], [f10, f11]])
        elif mode in ("g32_a128", "g32_a32"):
            is_a128 = mode == "g32_a128"
            f00 = zero_f32x8
            f01 = zero_f32x8
            f10 = zero_f32x8
            f11 = zero_f32x8
            ag0, bg0 = _load_ab_global(zero_i)
            _store_ab_lds(ag0, bg0, zero_i)
            _wg_barrier()
            for g in fx.range(0, k_g32, 1):
                cur = g & fx.Int32(1)
                nxt = cur ^ fx.Int32(1)
                has_nxt = (g + fx.Int32(1)) < k_g32
                agn = zero_i32x4
                bgn = zero_i32x2
                if has_nxt:
                    agn, bgn = _load_ab_global(g + fx.Int32(1))
                # Issue WS/XS/XSUM loads BEFORE _mma_step to overlap with WMMA compute!
                ws_v = _load_ws(g)
                xs_ll, sub_ll = _load_xs_sub(g >> fx.Int32(2) if is_a128 else g, g, true_p)
                ta = _mma_step(cur, [[zero_i32x8, zero_i32x8], [zero_i32x8, zero_i32x8]])
                fo = _apply_flush([[f00, f01], [f10, f11]], ta, ws_v, xs_ll, sub_ll)
                f00, f01, f10, f11 = fo[0][0], fo[0][1], fo[1][0], fo[1][1]
                if has_nxt:
                    _store_ab_lds(agn, bgn, nxt)
                    _wg_barrier()
            _store_y([[f00, f01], [f10, f11]])
        else:
            f00 = zero_f32x8
            f01 = zero_f32x8
            f10 = zero_f32x8
            f11 = zero_f32x8
            ag0, bg0 = _load_ab_global(zero_i)
            _store_ab_lds(ag0, bg0, zero_i)
            _wg_barrier()
            for g in fx.range(0, k_g32, 1):
                cur = g & fx.Int32(1)
                nxt = cur ^ fx.Int32(1)
                has_nxt = (g + fx.Int32(1)) < k_g32
                agn = zero_i32x4
                bgn = zero_i32x2
                if has_nxt:
                    agn, bgn = _load_ab_global(g + fx.Int32(1))
                ta = _mma_step(cur, [[zero_i32x8, zero_i32x8], [zero_i32x8, zero_i32x8]])
                is_first_s = (g - (g // s_div) * s_div) == zero_i
                ws_v = _load_ws(g // w_div)
                xs_ll, sub_ll = _load_xs_sub(g // a_div, g // s_div, is_first_s)
                fo = _apply_flush([[f00, f01], [f10, f11]], ta, ws_v, xs_ll, sub_ll)
                f00, f01, f10, f11 = fo[0][0], fo[0][1], fo[1][0], fo[1][1]
                if has_nxt:
                    _store_ab_lds(agn, bgn, nxt)
                    _wg_barrier()
            _store_y([[f00, f01], [f10, f11]])

    @flyc.jit
    def launch_wmma_i4_w4a8(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _wmma_i4_w4a8_kernel(XQ, XS, XSUM, W, WS, Y, M, N, K, w_g, a_g, s_g).launch(
            grid=(N // fx.Int32(BN), fx.max((M + fx.Int32(BM - 1)) // fx.Int32(BM), fx.Int32(1)), 1),
            block=(N_THR, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(128), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch_wmma_i4_w4a8, sample_args
