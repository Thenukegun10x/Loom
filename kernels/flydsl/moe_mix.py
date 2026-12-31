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
from flydsl.expr import range_constexpr
from flydsl.expr.typing import ReductionOp
from linear_i4_w4a8 import (
    _dot_k32,
    _group_sum_i32,
    _i32_to_f32,
    _load_vec,
    _scf_for,
    _warp_sum_f32,
)
from linear_i8_w8a8 import _dot_k16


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
