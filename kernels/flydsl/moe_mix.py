"""Routed-expert linear kernels for mixed-precision MoE layers.

These kernels implement a single top-k routed projection where the expert
weight tensor can be BF16, INT8 (per-output-channel FP16 scales), or INT4
(offset-binary nibble-K packing with FP16 group scales), independent of the
other projections in the same MoE layer.  Activations are consumed as BF16
(`moe_lin_bf16`) or as already-quantized A8 buffers produced by the existing
`act_rwht_quant_a8_pt` / `act_rwht_quant_a8` ops (`moe_lin_i8_preq` /
`moe_lin_i4_preq`), so RWHT-128 rotation and activation group quantization
reuse the tuned standalone kernels unchanged.

All three kernels use 128-bit BufferCopy vector loads with non-temporal
weight hints and compute multiple output rows per wave32 so the decode path
(M == 1, no sort metadata) saturates HBM bandwidth.

Grouped prefill mode (optional `sorted_tok_slot` [M*top_k] + `expert_offsets`
[E+1] inputs from `moe_align_sort`, used for M > 1) assigns one grid column
per expert and tiles each expert's routed pairs in chunks of 8, loading every
weight vector once per pair tile instead of once per (token, slot) pair.

Input activation modes:
  - shared (per_slot == 0): x is [M, K]; pair p = m * top_k + t reads token row m.
  - per-slot (per_slot == 1): x is [M * top_k, K]; pair p reads row p.

Output is always BF16 [M, top_k, N] laid out as [p, n].
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import ReductionOp
from flydsl._mlir.dialects import gpu, rocdl, vector
from linear_i4_w4a8 import (
    _dot_k32,
    _group_sum_i32,
    _i32_to_f32,
    _load_vec,
    _scf_for,
    _shrui_i32,
    _warp_sum_f32,
    _wmma_iu8 as _wmma_iu8_i4,
)
from linear_i8_w8a8 import _dot_k16, _extract_i32x2, _scf_for_vecs, _wmma_iu8


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _wmma_bf16(a_i32x4, b_i32x4, acc_f8):
    v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    a_b = vector.bitcast(v8i16, a_i32x4.ir_value())
    b_b = vector.bitcast(v8i16, b_i32x4.ir_value())
    c = acc_f8.ir_value()
    return fx.Vector(rocdl.wmma_f32_16x16x16_bf16_(c.type, a_b, b_b, c))


def _dot_bf16_vec8(av, bv, acc):
    """Native RDNA4 fdot2: 4x v_dot2_f32_bf16 (2 BF16 MACs per instruction)."""
    f32_ir = ir.F32Type.get()
    cur = acc.ir_value() if hasattr(acc, "ir_value") else acc
    for pair in range_constexpr(4):
        a2 = fx.Vector.from_elements([av[pair * 2], av[pair * 2 + 1]], fx.BFloat16)
        b2 = fx.Vector.from_elements([bv[pair * 2], bv[pair * 2 + 1]], fx.BFloat16)
        cur = fx.rocdl.fdot2_f32_bf16(f32_ir, a2.ir_value(), b2.ir_value(), cur, clamp=False).result
    return fx.Float32(cur)


def make_moe_lin_bf16_launcher(dtype_str: str = "bf16", warps_per_block: int = 8,
                               rows_per_warp: int = 2, cache_mod: int = 3):
    assert dtype_str == "bf16"
    assert rows_per_warp == 2
    block_size = warps_per_block * 32
    vec_w = 8
    T = 16
    G_RPW = 2  # grouped prefill: rows per warp

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_lin_bf16_kernel(
        X: fx.Pointer, W: fx.Pointer, TOPK_IDS: fx.Pointer,
        SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32, grouped: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if grouped != fx.Int32(0):
            e = fx.block_idx.x
            n_base = (fx.block_idx.y * fx.Int32(warps_per_block) + warp) * fx.Int32(G_RPW)
            if e < E:
                if n_base < N:
                    p_beg = EXPERT_OFFSETS[e]
                    p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
                    k_vec = K // fx.Int32(vec_w)
                    w_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(W, fx.make_layout(E * N * K, 1)))
                    w_d = fx.logical_divide(w_t, fx.make_layout(vec_w, 1))
                    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
                    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 16)
                    nrs = [fx.min(n_base + fx.Int32(r), N - fx.Int32(1)) for r in range_constexpr(G_RPW)]
                    has_r = [(n_base + fx.Int32(r)) < N for r in range_constexpr(G_RPW)]
                    wbs = [(e * N + nrs[r]) * k_vec for r in range_constexpr(G_RPW)]
                    for pc in fx.range(p_beg, p_end, fx.Int32(T)):
                        slots = []
                        xrows = []
                        for t in range_constexpr(T):
                            pid = SORTED_SLOT[fx.min(pc + fx.Int32(t), p_end - fx.Int32(1))]
                            slots.append(pid)
                            xrows.append((per_slot != fx.Int32(0)).select(pid, pid // top_k))
                        x_ds = []
                        for t in range_constexpr(T):
                            xt = fx.rocdl.make_buffer_tensor(
                                fx.make_view(X + xrows[t] * K, fx.make_layout(K, 1)))
                            x_ds.append(fx.logical_divide(xt, fx.make_layout(vec_w, 1)))

                        def _body(kv, accs):
                            wvs = [_load_vec(w_atom, vec_w, fx.BFloat16, w_d, wbs[r] + kv)
                                   for r in range_constexpr(G_RPW)]
                            na = list(accs)
                            for t in range_constexpr(T):
                                xv = _load_vec(x_atom, vec_w, fx.BFloat16, x_ds[t], kv)
                                for r in range_constexpr(G_RPW):
                                    idx = t * G_RPW + r
                                    na[idx] = _dot_bf16_vec8(xv, wvs[r], na[idx])
                            return na

                        res = _scf_for(lane, k_vec, fx.Int32(32),
                                       [fx.Float32(0.0)] * (T * G_RPW), _body)
                        for t in range_constexpr(T):
                            if fx.Int32(t) < (p_end - pc):
                                for r in range_constexpr(G_RPW):
                                    s = _warp_sum_f32(res[t * G_RPW + r])
                                    if lane == fx.Int32(0):
                                        if has_r[r]:
                                            Y[slots[t] * N + nrs[r]] = s.to(fx.BFloat16)
        else:
            pair = fx.block_idx.x
            n_base = (fx.block_idx.y * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp)
            if pair < M * top_k:
                if n_base < N:
                    x_row = (per_slot != fx.Int32(0)).select(pair, pair // top_k)
                    e = fx.min(fx.max(TOPK_IDS[pair], fx.Int32(0)), E - fx.Int32(1))
                    k_vec = K // fx.Int32(vec_w)
                    x_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(X + x_row * K, fx.make_layout(K, 1)))
                    x_d = fx.logical_divide(x_t, fx.make_layout(vec_w, 1))
                    w_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(W, fx.make_layout(E * N * K, 1)))
                    w_d = fx.logical_divide(w_t, fx.make_layout(vec_w, 1))
                    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
                    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 16)

                    n0 = n_base
                    n1 = fx.min(n_base + fx.Int32(1), N - fx.Int32(1))
                    has1 = (n_base + fx.Int32(1)) < N
                    wb0 = (e * N + n0) * k_vec
                    wb1 = (e * N + n1) * k_vec
                    a0 = fx.Float32(0.0)
                    a1 = fx.Float32(0.0)
                    step = 64
                    fg = (k_vec // fx.Int32(step)) * fx.Int32(step)
                    for kb in fx.range(0, fg, fx.Int32(step)):
                        for u in range_constexpr(2):
                            kv = kb + fx.Int32(u * 32) + lane
                            xv = _load_vec(x_atom, vec_w, fx.BFloat16, x_d, kv)
                            wv0 = _load_vec(w_atom, vec_w, fx.BFloat16, w_d, wb0 + kv)
                            a0 = _dot_bf16_vec8(xv, wv0, a0)
                            if has1:
                                wv1 = _load_vec(w_atom, vec_w, fx.BFloat16, w_d, wb1 + kv)
                                a1 = _dot_bf16_vec8(xv, wv1, a1)
                    for kv in fx.range(fg + lane, k_vec, fx.Int32(32)):
                        xv = _load_vec(x_atom, vec_w, fx.BFloat16, x_d, kv)
                        wv0 = _load_vec(w_atom, vec_w, fx.BFloat16, w_d, wb0 + kv)
                        a0 = _dot_bf16_vec8(xv, wv0, a0)
                        if has1:
                            wv1 = _load_vec(w_atom, vec_w, fx.BFloat16, w_d, wb1 + kv)
                            a1 = _dot_bf16_vec8(xv, wv1, a1)
                    s0 = _warp_sum_f32(a0)
                    s1 = _warp_sum_f32(a1)
                    if lane == fx.Int32(0):
                        Y[pair * N + n0] = s0.to(fx.BFloat16)
                        if has1:
                            Y[pair * N + n1] = s1.to(fx.BFloat16)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, TOPK_IDS: fx.Pointer,
        SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32, grouped: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rows_u = warps_per_block * rows_per_warp
        rows_g = warps_per_block * G_RPW
        gy_u = (N + fx.Int32(rows_u - 1)) // fx.Int32(rows_u)
        gy_g = (N + fx.Int32(rows_g - 1)) // fx.Int32(rows_g)
        gy = (grouped != fx.Int32(0)).select(gy_g, gy_u)
        gx = (grouped != fx.Int32(0)).select(fx.max(E, fx.Int32(1)), fx.max(M * top_k, fx.Int32(1)))
        _moe_lin_bf16_kernel(
            X, W, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS, Y,
            M, E, N, K, top_k, per_slot, grouped,
        ).launch(
            grid=(gx, fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32), p(fx.Int32), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(4), fx.Int32(0), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_lin_i8_preq_launcher(dtype_str: str = "bf16", warps_per_block: int = 4,
                                  rows_per_warp: int = 2, cache_mod: int = 3):
    assert dtype_str == "bf16"
    assert rows_per_warp == 2
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rows_per_warp
    T = 16
    G_RPW = 2  # grouped prefill: rows per warp

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_lin_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32, grouped: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if grouped != fx.Int32(0):
            e = fx.block_idx.x
            n_base = (fx.block_idx.y * fx.Int32(warps_per_block) + warp) * fx.Int32(G_RPW)
            if e < E:
                if n_base < N:
                    p_beg = EXPERT_OFFSETS[e]
                    p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
                    k_w4 = K // fx.Int32(4)
                    groups = K // fx.Int32(16)
                    w_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(W, fx.make_layout(E * N * k_w4, 1)))
                    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                    nrs = [fx.min(n_base + fx.Int32(r), N - fx.Int32(1)) for r in range_constexpr(G_RPW)]
                    has_r = [(n_base + fx.Int32(r)) < N for r in range_constexpr(G_RPW)]
                    wbs = [(e * N + nrs[r]) * groups for r in range_constexpr(G_RPW)]
                    for pc in fx.range(p_beg, p_end, fx.Int32(T)):
                        slots = []
                        xrows = []
                        for t in range_constexpr(T):
                            pid = SORTED_SLOT[fx.min(pc + fx.Int32(t), p_end - fx.Int32(1))]
                            slots.append(pid)
                            xrows.append((per_slot != fx.Int32(0)).select(pid, pid // top_k))
                        x_ds = []
                        for t in range_constexpr(T):
                            xt = fx.rocdl.make_buffer_tensor(
                                fx.make_view(XQ + xrows[t] * k_w4, fx.make_layout(k_w4, 1)))
                            x_ds.append(fx.logical_divide(xt, fx.make_layout(4, 1)))

                        def _body(g, accs):
                            wvs = [_load_vec(w_atom, 4, fx.Int32, w_d, wbs[r] + g)
                                   for r in range_constexpr(G_RPW)]
                            na = list(accs)
                            for t in range_constexpr(T):
                                xv = _load_vec(x_atom, 4, fx.Int32, x_ds[t], g)
                                for r in range_constexpr(G_RPW):
                                    idx = t * G_RPW + r
                                    na[idx] = _dot_k16(xv, wvs[r], na[idx])
                            return na

                        res = _scf_for(lane, groups, fx.Int32(32),
                                       [fx.Int32(0)] * (T * G_RPW), _body)
                        for t in range_constexpr(T):
                            if fx.Int32(t) < (p_end - pc):
                                xs_v = XS[xrows[t]]
                                for r in range_constexpr(G_RPW):
                                    tot = _group_sum_i32(res[t * G_RPW + r], 32)
                                    if lane == fx.Int32(0):
                                        if has_r[r]:
                                            val = _i32_to_f32(tot) * xs_v * WS[e * N + nrs[r]].to(fx.Float32)
                                            Y[slots[t] * N + nrs[r]] = val.to(fx.BFloat16)
        else:
            pair = fx.block_idx.x
            n_base = fx.block_idx.y * fx.Int32(rows_per_cta) + warp * fx.Int32(rows_per_warp)
            if pair < M * top_k:
                if n_base < N:
                    x_row = (per_slot != fx.Int32(0)).select(pair, pair // top_k)
                    e = fx.min(fx.max(TOPK_IDS[pair], fx.Int32(0)), E - fx.Int32(1))
                    k_w4 = K // fx.Int32(4)
                    groups = K // fx.Int32(16)
                    xq_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(XQ + x_row * k_w4, fx.make_layout(k_w4, 1)))
                    xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
                    w_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(W, fx.make_layout(E * N * k_w4, 1)))
                    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

                    n0 = n_base
                    n1 = fx.min(n_base + fx.Int32(1), N - fx.Int32(1))
                    has1 = (n_base + fx.Int32(1)) < N
                    wb0 = (e * N + n0) * groups
                    wb1 = (e * N + n1) * groups
                    acc0 = fx.Int32(0)
                    acc1 = fx.Int32(0)
                    step = 64
                    fg = (groups // fx.Int32(step)) * fx.Int32(step)
                    for gb in fx.range(0, fg, fx.Int32(step)):
                        g0 = gb + lane
                        g1 = g0 + fx.Int32(32)
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g0)
                        x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g1)
                        w00 = _load_vec(w_atom, 4, fx.Int32, w_d, wb0 + g0)
                        w01 = _load_vec(w_atom, 4, fx.Int32, w_d, wb0 + g1)
                        acc0 = _dot_k16(x0, w00, acc0)
                        acc0 = _dot_k16(x1, w01, acc0)
                        if has1:
                            w10 = _load_vec(w_atom, 4, fx.Int32, w_d, wb1 + g0)
                            w11 = _load_vec(w_atom, 4, fx.Int32, w_d, wb1 + g1)
                            acc1 = _dot_k16(x0, w10, acc1)
                            acc1 = _dot_k16(x1, w11, acc1)
                    for g in fx.range(fg + lane, groups, fx.Int32(32)):
                        xv = _load_vec(x_atom, 4, fx.Int32, xq_d, g)
                        wv0 = _load_vec(w_atom, 4, fx.Int32, w_d, wb0 + g)
                        acc0 = _dot_k16(xv, wv0, acc0)
                        if has1:
                            wv1 = _load_vec(w_atom, 4, fx.Int32, w_d, wb1 + g)
                            acc1 = _dot_k16(xv, wv1, acc1)
                    tot0 = _group_sum_i32(acc0, 32)
                    tot1 = _group_sum_i32(acc1, 32)
                    xs_v = XS[x_row]
                    if lane == fx.Int32(0):
                        val0 = _i32_to_f32(tot0) * xs_v * WS[e * N + n0].to(fx.Float32)
                        Y[pair * N + n0] = val0.to(fx.BFloat16)
                        if has1:
                            val1 = _i32_to_f32(tot1) * xs_v * WS[e * N + n1].to(fx.Float32)
                            Y[pair * N + n1] = val1.to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
        TOPK_IDS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32, grouped: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rows_g = warps_per_block * G_RPW
        gy_u = (N + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        gy_g = (N + fx.Int32(rows_g - 1)) // fx.Int32(rows_g)
        gy = (grouped != fx.Int32(0)).select(gy_g, gy_u)
        gx = (grouped != fx.Int32(0)).select(fx.max(E, fx.Int32(1)), fx.max(M * top_k, fx.Int32(1)))
        _moe_lin_i8_kernel(
            XQ, XS, W, WS, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS, Y,
            M, E, N, K, top_k, per_slot, grouped,
        ).launch(
            grid=(gx, fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Float16), p(fx.Int32),
            p(fx.Int32), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(4), fx.Int32(0), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_lin_i4_preq_launcher(dtype_str: str = "bf16", warps_per_block: int = 8,
                                  cache_mod: int = 3):
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32
    T = 16
    G_RPW = 2  # grouped prefill: rows per warp

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_lin_i4_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, TOPK_IDS: fx.Pointer,
        SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32, grouped: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        k_step = K // fx.Int32(32)
        k_w4 = K // fx.Int32(4)
        k_w8 = K // fx.Int32(8)
        wg_per_row = K // w_g
        ag_per_row = K // a_g
        sg_per_row = K // s_g
        ag_div = a_g // fx.Int32(32)
        wg_div = w_g // fx.Int32(32)
        sg_div = s_g // fx.Int32(32)
        if grouped != fx.Int32(0):
            e = fx.block_idx.x
            n_base = (fx.block_idx.y * fx.Int32(warps_per_block) + warp) * fx.Int32(G_RPW)
            if e < E:
                if n_base < N:
                    p_beg = EXPERT_OFFSETS[e]
                    p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
                    w_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(W, fx.make_layout(E * N * k_w8, 1)))
                    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                    nrs = [fx.min(n_base + fx.Int32(r), N - fx.Int32(1)) for r in range_constexpr(G_RPW)]
                    has_r = [(n_base + fx.Int32(r)) < N for r in range_constexpr(G_RPW)]
                    wsbs = [(e * N + nrs[r]) * wg_per_row for r in range_constexpr(G_RPW)]
                    wbs = [(e * N + nrs[r]) * k_step for r in range_constexpr(G_RPW)]
                    for pc in fx.range(p_beg, p_end, fx.Int32(T)):
                        slots = []
                        xrows = []
                        for t in range_constexpr(T):
                            pid = SORTED_SLOT[fx.min(pc + fx.Int32(t), p_end - fx.Int32(1))]
                            slots.append(pid)
                            xrows.append((per_slot != fx.Int32(0)).select(pid, pid // top_k))
                        x_ds = []
                        xsb = []
                        xsum_b = []
                        for t in range_constexpr(T):
                            xt = fx.rocdl.make_buffer_tensor(
                                fx.make_view(XQ + xrows[t] * k_w4, fx.make_layout(k_w4, 1)))
                            x_ds.append(fx.logical_divide(xt, fx.make_layout(4, 1)))
                            xsb.append(xrows[t] * ag_per_row)
                            xsum_b.append(xrows[t] * sg_per_row)

                        def _body(g, accs):
                            wvs = [_load_vec(w_atom, 4, fx.Int32, w_d, wbs[r] + g)
                                   for r in range_constexpr(G_RPW)]
                            wsv = [WS[wsbs[r] + g // wg_div].to(fx.Float32)
                                   for r in range_constexpr(G_RPW)]
                            is_first = (g % sg_div) == fx.Int32(0)
                            na = list(accs)
                            for t in range_constexpr(T):
                                x0 = _load_vec(x_atom, 4, fx.Int32, x_ds[t], g * fx.Int32(2))
                                x1 = _load_vec(x_atom, 4, fx.Int32, x_ds[t], g * fx.Int32(2) + fx.Int32(1))
                                xs_v = XS[xsb[t] + g // ag_div]
                                xm = is_first.select(fx.Int32(8) * XSUM[xsum_b[t] + g // sg_div], fx.Int32(0))
                                for r in range_constexpr(G_RPW):
                                    d = _dot_k32(x0, x1, wvs[r], fx.Int32(0))
                                    idx = t * G_RPW + r
                                    na[idx] = na[idx] + _i32_to_f32(d - xm) * (wsv[r] * xs_v)
                            return na

                        res = _scf_for(lane, k_step, fx.Int32(32),
                                       [fx.Float32(0.0)] * (T * G_RPW), _body)
                        for t in range_constexpr(T):
                            if fx.Int32(t) < (p_end - pc):
                                for r in range_constexpr(G_RPW):
                                    s = _warp_sum_f32(res[t * G_RPW + r])
                                    if lane == fx.Int32(0):
                                        if has_r[r]:
                                            Y[slots[t] * N + nrs[r]] = s.to(fx.BFloat16)
        else:
            pair = fx.block_idx.x
            n = fx.block_idx.y * fx.Int32(warps_per_block) + warp
            if pair < M * top_k:
                if n < N:
                    x_row = (per_slot != fx.Int32(0)).select(pair, pair // top_k)
                    e = fx.min(fx.max(TOPK_IDS[pair], fx.Int32(0)), E - fx.Int32(1))
                    xq_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(XQ + x_row * k_w4, fx.make_layout(k_w4, 1)))
                    xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
                    w_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(W, fx.make_layout(E * N * k_w8, 1)))
                    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                    xb = x_row * ag_per_row
                    xsb = x_row * sg_per_row
                    wsb = (e * N + n) * wg_per_row
                    wb = (e * N + n) * k_step
                    acc = fx.Float32(0.0)
                    for g in fx.range(lane, k_step, fx.Int32(32)):
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
                        x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
                        wv = _load_vec(w_atom, 4, fx.Int32, w_d, wb + g)
                        d = _dot_k32(x0, x1, wv, fx.Int32(0))
                        xs_v = XS[xb + g // ag_div]
                        is_first = (g % sg_div) == fx.Int32(0)
                        xm = is_first.select(fx.Int32(8) * XSUM[xsb + g // sg_div], fx.Int32(0))
                        ws_v = WS[wsb + g // wg_div].to(fx.Float32)
                        acc = acc + _i32_to_f32(d - xm) * (ws_v * xs_v)
                    s = _warp_sum_f32(acc)
                    if lane == fx.Int32(0):
                        Y[pair * N + n] = s.to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, TOPK_IDS: fx.Pointer,
        SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32, grouped: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rows_u = warps_per_block
        rows_g = warps_per_block * G_RPW
        gy_u = (N + fx.Int32(rows_u - 1)) // fx.Int32(rows_u)
        gy_g = (N + fx.Int32(rows_g - 1)) // fx.Int32(rows_g)
        gy = (grouped != fx.Int32(0)).select(gy_g, gy_u)
        gx = (grouped != fx.Int32(0)).select(fx.max(E, fx.Int32(1)), fx.max(M * top_k, fx.Int32(1)))
        _moe_lin_i4_kernel(
            XQ, XS, XSUM, W, WS, TOPK_IDS, SORTED_SLOT, EXPERT_OFFSETS, Y,
            M, E, N, K, top_k, per_slot, grouped, w_g, a_g, s_g,
        ).launch(
            grid=(gx, fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Int32), p(fx.Float16),
            p(fx.Int32), p(fx.Int32), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(4), fx.Int32(0), fx.Int32(0),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


# ---------------------------------------------------------------------------
# Tensor-core grouped prefill kernels (sorted pairs from moe_align_sort).
# ---------------------------------------------------------------------------

def make_moe_lin_bf16_wmma_launcher(dtype_str: str = "bf16", warps_per_block: int = 8,
                                    cache_mod: int = 3):
    """Grouped BF16 expert linear via wmma_f32_16x16x16_bf16 (8 warps / 256 threads).

    Tile: BM=64 pairs (waves_m=2, reg_m=2), BN=64 output rows (waves_n=4), BK=64.
    Requires K % 64 == 0 and N % 64 == 0.
    """
    assert dtype_str == "bf16"
    NTHR = warps_per_block * 32
    assert NTHR == 256, "moe_lin_bf16_wmma expects warps_per_block=8"
    BM, BN, BK = 64, 64, 64
    STRIDE = BK // 2 + 4  # 36 int32 words per row (64 bf16 = 32 words + 4 pad)

    @fx.struct
    class Bf16WmmaShared:
        a_lds: fx.Array[fx.Int32, BM * STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * STRIDE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]
        xrow_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_lin_bf16_wmma_kernel(
        X: fx.Pointer, W: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        e = fx.block_idx.y
        col_base = fx.block_idx.x * fx.Int32(BN)
        smem = fx.SharedAllocator().allocate(Bf16WmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        slot_lds = smem.slot_lds
        xrow_lds = smem.xrow_lds
        if e < E:
            p_beg = EXPERT_OFFSETS[e]
            p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
            k_w2 = K // fx.Int32(2)
            k_v4 = K // fx.Int32(8)
            k_bk = K // fx.Int32(BK)
            x_t = fx.rocdl.make_buffer_tensor(
                fx.make_view(X, fx.make_layout(M * top_k * k_w2, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_t = fx.rocdl.make_buffer_tensor(
                fx.make_view(W, fx.make_layout(E * N * k_w2, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            a_row0 = tid // fx.Int32(8)    # 0..31
            c4_idx = tid % fx.Int32(8)
            c4 = c4_idx * fx.Int32(4)
            wm = wave // fx.Int32(4)       # 0..1 (32 pairs per wave_m)
            wn = wave % fx.Int32(4)        # 0..3 (16 output rows per wave_n)
            zero_f8 = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            for pc in fx.range(p_beg, p_end, fx.Int32(BM)):
                if tid < fx.Int32(BM):
                    pos = fx.min(pc + tid, p_end - fx.Int32(1))
                    pid = SORTED_SLOT[pos]
                    (slot_lds.ptr + tid).store(pid.ir_value())
                    xr = (per_slot != fx.Int32(0)).select(pid, pid // top_k)
                    (xrow_lds.ptr + tid).store(xr.ir_value())
                _wg_barrier()

                def _body(kt, cur):
                    acc0 = cur[0]
                    acc1 = cur[1]
                    dv = kt * fx.Int32(8)
                    for it in range_constexpr(2):
                        ar = a_row0 + fx.Int32(it * 32)
                        xr = (xrow_lds.ptr + ar).load(fx.Int32)
                        av = _load_vec(x_atom, 4, fx.Int32, x_d, xr * k_v4 + dv + c4_idx)
                        (a_lds.ptr + ar * fx.Int32(STRIDE) + c4).store(av.ir_value())
                        bv = _load_vec(w_atom, 4, fx.Int32, w_d,
                                       (e * N + col_base + ar) * k_v4 + dv + c4_idx)
                        (b_lds.ptr + ar * fx.Int32(STRIDE) + c4).store(bv.ir_value())
                    _wg_barrier()
                    for ki in range_constexpr(4):
                        col = lg * fx.Int32(4) + fx.Int32(ki * 8)
                        bf = (b_lds.ptr + (wn * fx.Int32(16) + lw) * fx.Int32(STRIDE) + col).load(fx.Int32x4)
                        af0 = (a_lds.ptr + (wm * fx.Int32(32) + lw) * fx.Int32(STRIDE) + col).load(fx.Int32x4)
                        af1 = (a_lds.ptr + (wm * fx.Int32(32) + fx.Int32(16) + lw) * fx.Int32(STRIDE) + col).load(fx.Int32x4)
                        acc0 = _wmma_bf16(af0, bf, acc0)
                        acc1 = _wmma_bf16(af1, bf, acc1)
                    _wg_barrier()
                    return [acc0, acc1]

                res = _scf_for_vecs(fx.Int32(0), k_bk, fx.Int32(1), [zero_f8, zero_f8], _body)
                nr = col_base + wn * fx.Int32(16) + lw
                t_cnt = fx.min(p_end - pc, fx.Int32(BM))
                mr_base0 = wm * fx.Int32(32) + lg * fx.Int32(8)
                for ev in range_constexpr(8):
                    mr0 = mr_base0 + fx.Int32(ev)
                    if mr0 < t_cnt:
                        if nr < N:
                            pid = (slot_lds.ptr + mr0).load(fx.Int32)
                            Y[pid * N + nr] = res[0][ev].to(fx.BFloat16)
                    mr1 = mr0 + fx.Int32(16)
                    if mr1 < t_cnt:
                        if nr < N:
                            pid = (slot_lds.ptr + mr1).load(fx.Int32)
                            Y[pid * N + nr] = res[1][ev].to(fx.BFloat16)
                _wg_barrier()

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        _moe_lin_bf16_wmma_kernel(
            X, W, SORTED_SLOT, EXPERT_OFFSETS, Y, M, E, N, K, top_k, per_slot,
        ).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
            block=(NTHR, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Int32), p(fx.Int32), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(4), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_lin_i8_wmma_launcher(dtype_str: str = "bf16", warps_per_block: int = 4,
                                  cache_mod: int = 3):
    """Grouped INT8 expert linear via wmma_i32_16x16x16_iu8 (4 warps / 128 threads).

    Tile: BM=64 pairs (reg_m=4), BN=64 output rows (4 waves), BK=128, double-buffered LDS.
    Requires K % 128 == 0 and N % 64 == 0.
    """
    assert dtype_str == "bf16"
    NTHR = warps_per_block * 32
    assert NTHR == 128, "moe_lin_i8_wmma expects warps_per_block=4"
    BM, BN, BK = 64, 64, 128
    REG_M, REG_N = 4, 1
    WAVES_M, WAVES_N = 1, 4
    BK_W4 = BK // 4
    V4_PER_ROW = BK_W4 // 4
    STRIDE = BK_W4 + 2
    A_BUF = BM * STRIDE
    B_BUF = BN * STRIDE
    A_LOADS = (BM * V4_PER_ROW) // NTHR
    B_LOADS = (BN * V4_PER_ROW) // NTHR
    ROWS_PER_IT = NTHR // V4_PER_ROW
    K_STEPS = BK // 16

    @fx.struct
    class I8WmmaShared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]
        xrow_lds: fx.Array[fx.Int32, BM, 16]

    def _tile_pass(XQ, W_e, XROW_LDS, a_lds, b_lds, XQ_rows, K):
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        c4_idx = tid % fx.Int32(V4_PER_ROW)
        c4 = c4_idx * fx.Int32(4)
        r0 = tid // fx.Int32(V4_PER_ROW)
        k_w4 = K // fx.Int32(4)
        k_v4 = k_w4 // fx.Int32(4)
        k_tiles = K // fx.Int32(BK)
        xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(XQ_rows * k_w4, 1)))
        xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
        w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W_e, fx.make_layout(BN * k_w4, 1)))
        w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        wm_off = wave_m * fx.Int32(REG_M * 16) + lw
        wn_off = wave_n * fx.Int32(REG_N * 16) + lw

        def _load_tile(kt):
            dv = kt * fx.Int32(V4_PER_ROW)
            ag = []
            for it in range_constexpr(A_LOADS):
                row = r0 + fx.Int32(it * ROWS_PER_IT)
                tok = (XROW_LDS.ptr + row).load(fx.Int32)
                ag.append(_load_vec(atom, 4, fx.Int32, xq_d, tok * k_v4 + c4_idx + dv))
            bg = []
            for it in range_constexpr(B_LOADS):
                row = r0 + fx.Int32(it * ROWS_PER_IT)
                bg.append(_load_vec(atom, 4, fx.Int32, w_d, row * k_v4 + c4_idx + dv))
            return ag, bg

        def _store_tile(stage, ag, bg):
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF) + c4
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF) + c4
            for it in range_constexpr(A_LOADS):
                ap = a_base + (r0 + fx.Int32(it * ROWS_PER_IT)) * fx.Int32(STRIDE)
                ap.store(_extract_i32x2(ag[it], 0).ir_value())
                (ap + fx.Int32(2)).store(_extract_i32x2(ag[it], 1).ir_value())
            for it in range_constexpr(B_LOADS):
                bp = b_base + (r0 + fx.Int32(it * ROWS_PER_IT)) * fx.Int32(STRIDE)
                bp.store(_extract_i32x2(bg[it], 0).ir_value())
                (bp + fx.Int32(2)).store(_extract_i32x2(bg[it], 1).ir_value())

        def _mma_stage(stage, state):
            out = list(state)
            ab = a_lds.ptr + stage * fx.Int32(A_BUF) + wm_off * fx.Int32(STRIDE) + lg * fx.Int32(2)
            bb = b_lds.ptr + stage * fx.Int32(B_BUF) + wn_off * fx.Int32(STRIDE) + lg * fx.Int32(2)
            for ki in range_constexpr(K_STEPS):
                koff = fx.Int32(ki * 4)
                af = [(ab + fx.Int32(rm * 16 * STRIDE) + koff).load(fx.Int32x2)
                      for rm in range_constexpr(REG_M)]
                bf = [(bb + fx.Int32(rn * 16 * STRIDE) + koff).load(fx.Int32x2)
                      for rn in range_constexpr(REG_N)]
                for rm in range_constexpr(REG_M):
                    for rn in range_constexpr(REG_N):
                        idx = rm * REG_N + rn
                        out[idx] = _wmma_iu8(af[rm], bf[rn], out[idx])
            return out

        ag0, bg0 = _load_tile(fx.Int32(0))
        _store_tile(fx.Int32(0), ag0, bg0)
        _wg_barrier()
        zero_v = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        init_v = [zero_v for _ in range_constexpr(REG_M * REG_N)]

        def _body(kt, state):
            s = kt & fx.Int32(1)
            out = _mma_stage(s, state)
            kt_n = fx.min(kt + fx.Int32(1), k_tiles - fx.Int32(1))
            ag, bg = _load_tile(kt_n)
            _store_tile(s ^ fx.Int32(1), ag, bg)
            _wg_barrier()
            return out

        return _scf_for_vecs(fx.Int32(0), k_tiles, fx.Int32(1), init_v, _body)

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_lin_i8_wmma_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
        SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        e = fx.block_idx.y
        col_base = fx.block_idx.x * fx.Int32(BN)
        smem = fx.SharedAllocator().allocate(I8WmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        xrow_lds = smem.xrow_lds
        if e < E:
            p_beg = EXPERT_OFFSETS[e]
            p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
            rows_x = (per_slot != fx.Int32(0)).select(M * top_k, M)
            k_w4 = K // fx.Int32(4)
            W_e = W + (e * N + col_base) * k_w4
            for pc in fx.range(p_beg, p_end, fx.Int32(BM)):
                t_cnt = fx.min(p_end - pc, fx.Int32(BM))
                if tid < fx.Int32(BM):
                    pos = fx.min(pc + tid, p_end - fx.Int32(1))
                    pid = SORTED_SLOT[pos]
                    xr = (per_slot != fx.Int32(0)).select(pid, pid // top_k)
                    (xrow_lds.ptr + tid).store(xr.ir_value())
                _wg_barrier()
                acc = _tile_pass(XQ, W_e, xrow_lds, a_lds, b_lds, rows_x, K)
                for rm in range_constexpr(REG_M):
                    out_v = acc[rm]
                    mr_base = wave * fx.Int32(0) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr = col_base + wave * fx.Int32(16) + lw
                    if nr < N:
                        ws_v = WS[e * N + nr].to(fx.Float32)
                        for ev in range_constexpr(8):
                            mr = mr_base + fx.Int32(ev)
                            if mr < t_cnt:
                                pid = SORTED_SLOT[pc + mr]
                                xr = (xrow_lds.ptr + mr).load(fx.Int32)
                                val = _i32_to_f32(out_v[ev]) * XS[xr] * ws_v
                                Y[pid * N + nr] = val.to(fx.BFloat16)
                _wg_barrier()

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
        SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        _moe_lin_i8_wmma_kernel(
            XQ, XS, W, WS, SORTED_SLOT, EXPERT_OFFSETS, Y, M, E, N, K, top_k, per_slot,
        ).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
            block=(NTHR, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Float16),
            p(fx.Int32), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(4), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_moe_lin_i4_wmma_launcher(dtype_str: str = "bf16", mode: str = "g32_a128",
                                  warps_per_block: int = 8, cache_mod: int = 3):
    """Grouped INT4 expert linear via wmma_i32_16x16x16_iu8 nibble offset-binary (8 warps).

    Tile: BM=32 pairs (2 x 16-pair M subtiles sharing each weight tile), BN=128 output
    rows (8 waves), BK=128 (4 x 32-K groups). Specialized per mode at compile time:
      pc_pt   : w_g=K,    a_g=K
      pc_a128 : w_g=K,    a_g=128
      g32_a128: w_g=32,   a_g=128
      g32_a32 : w_g=32,   a_g=32
    Requires K % 128 == 0 and N % 128 == 0.
    """
    assert dtype_str == "bf16"
    assert mode in ("pc_pt", "pc_a128", "g32_a128", "g32_a32")
    NTHR = warps_per_block * 32
    assert NTHR == 256, "moe_lin_i4_wmma expects warps_per_block=8"
    BM, BN, BK = 32, 128, 128
    BK_W4 = BK // 4
    BK_I4W = BK // 8
    A_STRIDE = BK_W4 + 4
    B_STRIDE = BK_I4W + 4

    @fx.struct
    class I4WmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        slot_lds: fx.Array[fx.Int32, BM, 16]
        xrow_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_lin_i4_wmma_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        e = fx.block_idx.y
        col_base = fx.block_idx.x * fx.Int32(BN)
        smem = fx.SharedAllocator().allocate(I4WmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        slot_lds = smem.slot_lds
        xrow_lds = smem.xrow_lds
        z = fx.Int32(0)
        m8 = fx.Int32(8)
        mask = fx.Int32(0x0F0F0F0F)
        zero_i8 = fx.Vector.from_elements([z] * 8, fx.Int32)
        if e < E:
            p_beg = EXPERT_OFFSETS[e]
            p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
            k_bk = K // fx.Int32(BK)
            k_w4 = K // fx.Int32(4)
            k_i4w = K // fx.Int32(8)
            k_chunks = k_i4w // fx.Int32(4)  # 16-byte chunks per weight row
            wg_per_row = (K // fx.Int32(32)) if const_expr(mode in ("g32_a128", "g32_a32")) else fx.Int32(1)
            w_t = fx.rocdl.make_buffer_tensor(
                fx.make_view(W, fx.make_layout(E * N * k_i4w, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            a_row = tid // fx.Int32(8)     # 0..31 (all 256 threads)
            a_col4 = (tid % fx.Int32(8)) * fx.Int32(4)
            local_n = wave * fx.Int32(16) + lw
            nr_g = col_base + local_n
            ws_pc = WS[e * N + nr_g].to(fx.Float32) if const_expr(mode in ("pc_pt", "pc_a128")) else fx.Float32(0.0)
            for pc in fx.range(p_beg, p_end, fx.Int32(BM)):
                t_cnt = fx.min(p_end - pc, fx.Int32(BM))
                if tid < fx.Int32(BM):
                    pos = fx.min(pc + tid, p_end - fx.Int32(1))
                    pid = SORTED_SLOT[pos]
                    (slot_lds.ptr + tid).store(pid.ir_value())
                    xr = (per_slot != fx.Int32(0)).select(pid, pid // top_k)
                    (xrow_lds.ptr + tid).store(xr.ir_value())
                _wg_barrier()

                def _load_ab(bk):
                    xr_l = (xrow_lds.ptr + a_row).load(fx.Int32)
                    av = (XQ + xr_l * k_w4 + bk * fx.Int32(BK_W4) + a_col4).load(fx.Int32x4)
                    (a_lds.ptr + a_row * fx.Int32(A_STRIDE) + a_col4).store(av.ir_value())
                    for li in range_constexpr(2):
                        idx_b = tid + fx.Int32(li * NTHR)
                        b_row = idx_b // fx.Int32(4)
                        b_col4 = (idx_b % fx.Int32(4)) * fx.Int32(4)
                        w_off = (e * N + col_base + b_row) * k_chunks + bk * fx.Int32(4) + (idx_b % fx.Int32(4))
                        bv = _load_vec(w_atom, 4, fx.Int32, w_d, w_off)
                        (b_lds.ptr + b_row * fx.Int32(B_STRIDE) + b_col4).store(bv.ir_value())

                def _wmma_group(sub, k32, td_in):
                    td = td_in
                    arow = fx.Int32(sub * 16) + lw
                    for k16 in range_constexpr(2):
                        af = (a_lds.ptr + arow * fx.Int32(A_STRIDE) +
                              fx.Int32(k32 * 8 + k16 * 4) + lg * fx.Int32(2)).load(fx.Int32x2)
                        wb = (b_lds.ptr + local_n * fx.Int32(B_STRIDE) +
                              fx.Int32(k32 * 4 + k16 * 2) + lg).load(fx.Int32)
                        bf = fx.Vector.from_elements([wb & mask, _shrui_i32(wb, 4) & mask], fx.Int32)
                        td = _wmma_iu8_i4(af, bf, td)
                    return td

                if const_expr(mode == "pc_pt"):
                    def _body(bk, accs):
                        _load_ab(bk)
                        _wg_barrier()
                        td0 = fx.Vector.from_elements(accs[:8], fx.Int32)
                        td1 = fx.Vector.from_elements(accs[8:], fx.Int32)
                        for k32 in range_constexpr(4):
                            td0 = _wmma_group(0, k32, td0)
                            td1 = _wmma_group(1, k32, td1)
                        _wg_barrier()
                        return ([td0[ev] for ev in range_constexpr(8)] +
                                [td1[ev] for ev in range_constexpr(8)])
                    res = _scf_for(z, k_bk, fx.Int32(1), [z for _ in range_constexpr(16)], _body)
                    for sub in range_constexpr(2):
                        for ev in range_constexpr(8):
                            mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                            if mr < t_cnt:
                                if nr_g < N:
                                    pid = (slot_lds.ptr + mr).load(fx.Int32)
                                    pr = (xrow_lds.ptr + mr).load(fx.Int32)
                                    val = _i32_to_f32(res[sub * 8 + ev] - m8 * XSUM[pr]) * (ws_pc * XS[pr])
                                    Y[pid * N + nr_g] = val.to(fx.BFloat16)
                elif const_expr(mode == "pc_a128"):
                    def _body(bk, accs):
                        _load_ab(bk)
                        _wg_barrier()
                        td0 = zero_i8
                        td1 = zero_i8
                        for k32 in range_constexpr(4):
                            td0 = _wmma_group(0, k32, td0)
                            td1 = _wmma_group(1, k32, td1)
                        out = list(accs)
                        for sub in range_constexpr(2):
                            for ev in range_constexpr(8):
                                mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                                pr = (xrow_lds.ptr + mr).load(fx.Int32)
                                xs_e = XS[pr * k_bk + bk]
                                xm_e = m8 * XSUM[pr * k_bk + bk]
                                td = td0 if const_expr(sub == 0) else td1
                                idx = sub * 8 + ev
                                out[idx] = out[idx] + _i32_to_f32(td[ev] - xm_e) * (ws_pc * xs_e)
                        _wg_barrier()
                        return out
                    res = _scf_for(z, k_bk, fx.Int32(1), [fx.Float32(0.0)] * 16, _body)
                    for sub in range_constexpr(2):
                        for ev in range_constexpr(8):
                            mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                            if mr < t_cnt:
                                if nr_g < N:
                                    pid = (slot_lds.ptr + mr).load(fx.Int32)
                                    Y[pid * N + nr_g] = res[sub * 8 + ev].to(fx.BFloat16)
                elif const_expr(mode == "g32_a128"):
                    def _body(bk, accs):
                        _load_ab(bk)
                        _wg_barrier()
                        prs = []
                        for sub in range_constexpr(2):
                            for ev in range_constexpr(8):
                                mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                                prs.append((xrow_lds.ptr + mr).load(fx.Int32))
                        xs_list = [XS[prs[i] * k_bk + bk] for i in range_constexpr(16)]
                        out = list(accs)
                        for k32 in range_constexpr(4):
                            td0 = _wmma_group(0, k32, zero_i8)
                            td1 = _wmma_group(1, k32, zero_i8)
                            g_ws = bk * fx.Int32(4) + fx.Int32(k32)
                            ws_v = WS[(e * N + nr_g) * wg_per_row + g_ws].to(fx.Float32)
                            for sub in range_constexpr(2):
                                td = td0 if const_expr(sub == 0) else td1
                                for ev in range_constexpr(8):
                                    i = sub * 8 + ev
                                    xm_e = m8 * XSUM[prs[i] * wg_per_row + g_ws]
                                    out[i] = out[i] + _i32_to_f32(td[ev] - xm_e) * (ws_v * xs_list[i])
                        _wg_barrier()
                        return out
                    res = _scf_for(z, k_bk, fx.Int32(1), [fx.Float32(0.0)] * 16, _body)
                    for sub in range_constexpr(2):
                        for ev in range_constexpr(8):
                            mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                            if mr < t_cnt:
                                if nr_g < N:
                                    pid = (slot_lds.ptr + mr).load(fx.Int32)
                                    Y[pid * N + nr_g] = res[sub * 8 + ev].to(fx.BFloat16)
                else:  # g32_a32
                    def _body(bk, accs):
                        _load_ab(bk)
                        _wg_barrier()
                        prs = []
                        for sub in range_constexpr(2):
                            for ev in range_constexpr(8):
                                mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                                prs.append((xrow_lds.ptr + mr).load(fx.Int32))
                        out = list(accs)
                        for k32 in range_constexpr(4):
                            td0 = _wmma_group(0, k32, zero_i8)
                            td1 = _wmma_group(1, k32, zero_i8)
                            g_ws = bk * fx.Int32(4) + fx.Int32(k32)
                            ws_v = WS[(e * N + nr_g) * wg_per_row + g_ws].to(fx.Float32)
                            for sub in range_constexpr(2):
                                td = td0 if const_expr(sub == 0) else td1
                                for ev in range_constexpr(8):
                                    i = sub * 8 + ev
                                    xs_e = XS[prs[i] * wg_per_row + g_ws]
                                    xm_e = m8 * XSUM[prs[i] * wg_per_row + g_ws]
                                    out[i] = out[i] + _i32_to_f32(td[ev] - xm_e) * (ws_v * xs_e)
                        _wg_barrier()
                        return out
                    res = _scf_for(z, k_bk, fx.Int32(1), [fx.Float32(0.0)] * 16, _body)
                    for sub in range_constexpr(2):
                        for ev in range_constexpr(8):
                            mr = fx.Int32(sub * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                            if mr < t_cnt:
                                if nr_g < N:
                                    pid = (slot_lds.ptr + mr).load(fx.Int32)
                                    Y[pid * N + nr_g] = res[sub * 8 + ev].to(fx.BFloat16)
                _wg_barrier()

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSUM: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, E: fx.Int32, N: fx.Int32, K: fx.Int32,
        top_k: fx.Int32, per_slot: fx.Int32,
        w_g: fx.Int32, a_g: fx.Int32, s_g: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        _moe_lin_i4_wmma_kernel(
            XQ, XS, XSUM, W, WS, SORTED_SLOT, EXPERT_OFFSETS, Y,
            M, E, N, K, top_k, per_slot, w_g, a_g, s_g,
        ).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
            block=(NTHR, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Int32), p(fx.Float16),
            p(fx.Int32), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Int32(4), fx.Int32(0),
            fx.Int32(32), fx.Int32(128), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args
