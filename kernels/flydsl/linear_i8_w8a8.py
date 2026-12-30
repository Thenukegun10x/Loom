"""FlyDSL AOT W8A8 INT8 linear kernels for AMD gfx1201 (RDNA4, wave32).

Per-channel symmetric INT8 weights (dense row-major [N, K] signed int8 bytes,
one FP16 scale per output row) with on-the-fly per-token INT8 activation
quantization (reuses the existing act_rwht_quant_a8_pt kernel).

Kernel math (M rows, N output rows, K input features, K % 128 == 0):
    xq, xs    = per-token dynamic A8 quant of BF16 x (rot_block=0)
    acc[m,n]  = sum_k xq[m,k] * w[n,k]                    (exact int32 via sdot4)
    y[m,n]    = bf16(float(acc[m,n]) * xs[m] * ws[n])

Variants:
  - linear_i8_w8a8_gemv (default M-tiled): reuses each loaded weight row across
    up to m_tile=8 activation rows, keeping exact int32 accumulation and doing
    a single int32->fp32 scale multiply on lane 0 after warp reduction.
    Optional unroll_k=2 doubles memory-level parallelism for small-N shapes.
  - linear_i8_w8a8_smallk: sub-warp (sub_lanes=8, 4 rows/wave32) kernel that
    avoids idle lanes on small K (fast zero-loop path for K == 256).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath, rocdl, scf


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _sdot4_i32(a: fx.Int32, b: fx.Int32, acc: fx.Int32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    return fx.Int32(rocdl.sdot4(i32_ty, a.ir_value(), b.ir_value(), acc.ir_value(), clamp=False).result)


def _dot_k32(x0, x1, w0, w1, acc: fx.Int32) -> fx.Int32:
    a = acc
    for j in range_constexpr(4):
        a = _sdot4_i32(x0[j], w0[j], a)
    for j in range_constexpr(4):
        a = _sdot4_i32(x1[j], w1[j], a)
    return a


def _dot_k16(xv, wv, acc: fx.Int32) -> fx.Int32:
    a = acc
    for j in range_constexpr(4):
        a = _sdot4_i32(xv[j], wv[j], a)
    return a


def _i32_to_f32(x: fx.Int32) -> fx.Float32:
    return fx.Float32(arith.sitofp(ir.F32Type.get(), x.ir_value()))


def _group_sum_i32(val: fx.Int32, width: int) -> fx.Int32:
    v = val
    d = width // 2
    while d >= 1:
        v = v + fx.shuffle_xor(v, d, width=32)
        d //= 2
    return v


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
        iter_args = [fx.Int32(arg) for arg in for_op.inner_iter_args]
        nxt = body_fn(iv, iter_args)
        scf.yield_([v.ir_value() for v in nxt])
    return [fx.Int32(res) for res in for_op.results]


def make_linear_i8_w8a8_gemv_launcher(
    dtype_str: str = "bf16",
    m_tile: int = 8,
    warps_per_block: int = 4,
    rpw: int = 1,
    cache_mod: int = 1,
    ilp: int = 1,
    unroll_k: int = 1,
):
    """M-tiled INT8 W8A8 sdot4 linear kernel (handles arbitrary M >= 1, N >= 1, K % 128 == 0)."""
    assert dtype_str == "bf16"
    assert m_tile >= 1 and rpw >= 1 and ilp in (1, 2) and unroll_k in (1, 2)
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rpw

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gemv_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_base = fx.block_idx.x * fx.Int32(rows_per_cta) + warp * fx.Int32(rpw)
        m_base = fx.block_idx.y * fx.Int32(m_tile)

        if m_base < M and n_base < N:
            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)          # int32 words per row (4 int8 per word)
            w_groups = K // fx.Int32(16)     # 4-word (16-byte) groups per weight row
            m_max = M - fx.Int32(1)
            row_ms = [fx.min(m_base + fx.Int32(mt), m_max) for mt in range_constexpr(m_tile)]
            row_ns = [fx.min(n_base + fx.Int32(r), N - fx.Int32(1)) for r in range_constexpr(rpw)]

            xq_ts = []
            for mt in range_constexpr(m_tile):
                xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + row_ms[mt] * k_w4, fx.make_layout(k_w4, 1)))
                xq_ts.append(fx.logical_divide(xt, fx.make_layout(4, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            n_acc = rpw * m_tile
            if const_expr(ilp == 2):
                # Dual-accumulator ILP=2 path, fully coalesced 16-byte group loads.
                fg = (w_groups // fx.Int32(64)) * fx.Int32(64)

                def _main_ilp2(gb, state):
                    a0 = state[:n_acc]
                    a1 = state[n_acc:]
                    g0 = gb + lane
                    g1 = g0 + fx.Int32(32)
                    w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g0)
                          for r in range_constexpr(rpw)]
                    w1 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g1)
                          for r in range_constexpr(rpw)]
                    na0 = list(a0)
                    na1 = list(a1)
                    for mt in range_constexpr(m_tile):
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g0)
                        x1 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g1)
                        for r in range_constexpr(rpw):
                            idx = r * m_tile + mt
                            na0[idx] = _dot_k16(x0, w0[r], na0[idx])
                            na1[idx] = _dot_k16(x1, w1[r], na1[idx])
                    return na0 + na1

                res_m = _scf_for(z, fg, fx.Int32(64), [z for _ in range_constexpr(2 * n_acc)], _main_ilp2)

                def _tail_ilp2(g, a0):
                    w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g)
                          for r in range_constexpr(rpw)]
                    na = list(a0)
                    for mt in range_constexpr(m_tile):
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g)
                        for r in range_constexpr(rpw):
                            idx = r * m_tile + mt
                            na[idx] = _dot_k16(x0, w0[r], na[idx])
                    return na

                res_a0 = _scf_for(fg + lane, w_groups, fx.Int32(32), res_m[:n_acc], _tail_ilp2)
                accs = [res_a0[i] + res_m[n_acc + i] for i in range_constexpr(n_acc)]
            elif const_expr(unroll_k == 2):
                # 2x K-unrolled single-accumulator path (higher MLP for low-CTA small-N shapes).
                fg = (w_groups // fx.Int32(64)) * fx.Int32(64)

                def _u2_body(gb, accs_in):
                    g0 = gb + lane
                    g1 = g0 + fx.Int32(32)
                    w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g0)
                          for r in range_constexpr(rpw)]
                    w1 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g1)
                          for r in range_constexpr(rpw)]
                    na = list(accs_in)
                    for mt in range_constexpr(m_tile):
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g0)
                        x1 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g1)
                        for r in range_constexpr(rpw):
                            idx = r * m_tile + mt
                            na[idx] = _dot_k16(x0, w0[r], na[idx])
                            na[idx] = _dot_k16(x1, w1[r], na[idx])
                    return na

                accs_m = _scf_for(z, fg, fx.Int32(64), [z for _ in range_constexpr(n_acc)], _u2_body)

                def _tail_u2(g, accs_in):
                    w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g)
                          for r in range_constexpr(rpw)]
                    na = list(accs_in)
                    for mt in range_constexpr(m_tile):
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g)
                        for r in range_constexpr(rpw):
                            na[r * m_tile + mt] = _dot_k16(x0, w0[r], na[r * m_tile + mt])
                    return na

                accs = _scf_for(fg + lane, w_groups, fx.Int32(32), accs_m, _tail_u2)
            else:
                def _group_body(g, accs_in):
                    w0 = [_load_vec(w_atom, 4, fx.Int32, w_d, row_ns[r] * w_groups + g)
                          for r in range_constexpr(rpw)]
                    na = list(accs_in)
                    for mt in range_constexpr(m_tile):
                        x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g)
                        for r in range_constexpr(rpw):
                            idx = r * m_tile + mt
                            na[idx] = _dot_k16(x0, w0[r], na[idx])
                    return na

                accs = _scf_for(lane, w_groups, fx.Int32(32), [z for _ in range_constexpr(n_acc)], _group_body)

            for r in range_constexpr(rpw):
                n_r = n_base + fx.Int32(r)
                if n_r < N:
                    ws_v = WS[n_r].to(fx.Float32)
                    for mt in range_constexpr(m_tile):
                        tot = _group_sum_i32(accs[r * m_tile + mt], 32)
                        m_g = m_base + fx.Int32(mt)
                        if lane == z and m_g < M:
                            Y[m_g * N + n_r] = (_i32_to_f32(tot) * XS[m_g] * ws_v).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        gy = (M + fx.Int32(m_tile - 1)) // fx.Int32(m_tile)
        _gemv_i8_kernel(XQ, XS, W, WS, Y, M, N, K).launch(
            grid=(gx, gy, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(7), fx.Int32(8192), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_gemv_coal_launcher(
    dtype_str: str = "bf16",
    rpw: int = 2,
    warps_per_block: int = 4,
    cache_mod: int = 1,
    unroll_k: int = 2,
):
    """M=1 INT8 W8A8 GEMV with fully coalesced 16-byte weight group loads.

    Each lane loads one contiguous 16-byte weight group (16 int8) so 32 lanes
    span a contiguous 512-byte segment per instruction, instead of the
    interleaved two-group-per-lane pattern of the M-tiled kernel.
    """
    assert dtype_str == "bf16"
    assert rpw >= 1 and unroll_k in (1, 2, 4)
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rpw
    step = 32 * unroll_k

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gemv_coal_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_base = fx.block_idx.x * fx.Int32(rows_per_cta) + warp * fx.Int32(rpw)
        m = fx.block_idx.y

        if m < M and n_base < N:
            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            groups = K // fx.Int32(16)
            xq_row = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + m * k_w4, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_row, fx.make_layout(4, 1))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            n_clamped = [fx.min(n_base + fx.Int32(r), N - fx.Int32(1)) for r in range_constexpr(rpw)]

            if const_expr(unroll_k >= 2):
                fg = (groups // fx.Int32(step)) * fx.Int32(step)

                def _body_u(gb, accs_in):
                    xs_ld = []
                    ws_ld = []
                    for j in range_constexpr(unroll_k):
                        g = gb + lane + fx.Int32(j * 32)
                        xs_ld.append(_load_vec(x_atom, 4, fx.Int32, xq_d, g))
                        ws_ld.append([_load_vec(w_atom, 4, fx.Int32, w_d, n_clamped[r] * groups + g)
                                      for r in range_constexpr(rpw)])
                    na = list(accs_in)
                    for j in range_constexpr(unroll_k):
                        for r in range_constexpr(rpw):
                            na[r] = _dot_k16(xs_ld[j], ws_ld[j][r], na[r])
                    return na

                accs_m = _scf_for(z, fg, fx.Int32(step), [z for _ in range_constexpr(rpw)], _body_u)

                def _tail_u(g, accs_in):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g)
                    na = list(accs_in)
                    for r in range_constexpr(rpw):
                        w0 = _load_vec(w_atom, 4, fx.Int32, w_d, n_clamped[r] * groups + g)
                        na[r] = _dot_k16(x0, w0, na[r])
                    return na

                accs = _scf_for(fg + lane, groups, fx.Int32(32), accs_m, _tail_u)
            else:
                def _body_u1(g, accs_in):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g)
                    na = list(accs_in)
                    for r in range_constexpr(rpw):
                        w0 = _load_vec(w_atom, 4, fx.Int32, w_d, n_clamped[r] * groups + g)
                        na[r] = _dot_k16(x0, w0, na[r])
                    return na

                accs = _scf_for(lane, groups, fx.Int32(32), [z for _ in range_constexpr(rpw)], _body_u1)

            xs_v = XS[m]
            for r in range_constexpr(rpw):
                n_r = n_base + fx.Int32(r)
                if n_r < N:
                    ws_v = WS[n_r].to(fx.Float32)
                    tot = _group_sum_i32(accs[r], 32)
                    if lane == z:
                        Y[m * N + n_r] = (_i32_to_f32(tot) * xs_v * ws_v).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        gy = M
        _gemv_coal_kernel(XQ, XS, W, WS, Y, M, N, K).launch(
            grid=(gx, gy, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(2048), fx.Int32(4096), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_smallk_launcher(
    dtype_str: str = "bf16",
    sub_lanes: int = 8,
    warps_per_block: int = 8,
    rpwg: int = 2,
    cache_mod: int = 3,
):
    """Sub-warp INT8 W8A8 kernel: (32 // sub_lanes) rows per wave32, zero idle lanes at K=256."""
    assert dtype_str == "bf16"
    assert sub_lanes == 8 and rpwg >= 1
    groups_per_warp = 32 // sub_lanes
    rows_per_cta = warps_per_block * groups_per_warp * rpwg
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _smallk_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        grp = lane // fx.Int32(sub_lanes)
        sl = lane % fx.Int32(sub_lanes)
        n_base = fx.block_idx.x * fx.Int32(rows_per_cta) + (warp * fx.Int32(groups_per_warp) + grp) * fx.Int32(rpwg)
        m = fx.block_idx.y

        if m < M and n_base < N:
            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            w_groups = K // fx.Int32(16)
            xq_m = XQ + m * k_w4
            xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(xq_m, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            xs_v = XS[m]

            if K == fx.Int32(256):
                x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, sl * fx.Int32(2))
                x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, sl * fx.Int32(2) + fx.Int32(1))
                for r in range_constexpr(rpwg):
                    n_r = n_base + fx.Int32(r)
                    if n_r < N:
                        w0 = _load_vec(w_atom, 4, fx.Int32, w_d, n_r * w_groups + sl * fx.Int32(2))
                        w1 = _load_vec(w_atom, 4, fx.Int32, w_d, n_r * w_groups + sl * fx.Int32(2) + fx.Int32(1))
                        acc = _dot_k32(x0, x1, w0, w1, z)
                        tot = _group_sum_i32(acc, sub_lanes)
                        if sl == z:
                            Y[m * N + n_r] = (_i32_to_f32(tot) * xs_v * WS[n_r].to(fx.Float32)).to(fx.BFloat16)
            else:
                chunks = K // fx.Int32(32)

                def _b(g, st):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
                    na = list(st)
                    for r in range_constexpr(rpwg):
                        n_r = fx.min(n_base + fx.Int32(r), N - fx.Int32(1))
                        w0 = _load_vec(w_atom, 4, fx.Int32, w_d, n_r * w_groups + g * fx.Int32(2))
                        w1 = _load_vec(w_atom, 4, fx.Int32, w_d, n_r * w_groups + g * fx.Int32(2) + fx.Int32(1))
                        na[r] = _dot_k32(x0, x1, w0, w1, na[r])
                    return na

                res = _scf_for(sl, chunks, fx.Int32(sub_lanes), [z for _ in range_constexpr(rpwg)], _b)
                for r in range_constexpr(rpwg):
                    n_r = n_base + fx.Int32(r)
                    if n_r < N:
                        tot = _group_sum_i32(res[r], sub_lanes)
                        if sl == z:
                            Y[m * N + n_r] = (_i32_to_f32(tot) * xs_v * WS[n_r].to(fx.Float32)).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _smallk_i8_kernel(XQ, XS, W, WS, Y, M, N, K).launch(
            grid=(gx, M, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(130560), fx.Int32(256), fx.Stream(None),
        )

    return launch, sample_args


def _silu(x: fx.Float32) -> fx.Float32:
    return x / (fx.Float32(1.0) + fmath.exp(-x))


def make_linear_i8_w8a8_gu_silu_launcher(
    dtype_str: str = "bf16",
    m_tile: int = 7,
    warps_per_block: int = 4,
    cache_mod: int = 3,
    rpw: int = 1,
    unroll_k: int = 2,
    m1_coal: bool = True,
):
    """Fused M-tiled INT8 W8A8 Gate+Up+SiLU*Up kernel (reuses XQ across gate and up)."""
    assert dtype_str == "bf16"
    assert m_tile >= 1
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rpw
    step = 32 * unroll_k
    if m_tile == 1 and m1_coal:
        assert rpw >= 1 and unroll_k in (1, 2, 4)

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gu_silu_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n = fx.block_idx.x * fx.Int32(warps_per_block) + warp
        m_base = fx.block_idx.y * fx.Int32(m_tile)

        if m_base < M and n < N:
            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            chunks = K // fx.Int32(32)
            w_groups = K // fx.Int32(16)
            m_max = M - fx.Int32(1)
            row_ms = [fx.min(m_base + fx.Int32(mt), m_max) for mt in range_constexpr(m_tile)]
            xq_ts = []
            for mt in range_constexpr(m_tile):
                xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + row_ms[mt] * k_w4, fx.make_layout(k_w4, 1)))
                xq_ts.append(fx.logical_divide(xt, fx.make_layout(4, 1)))
            wg_t = fx.rocdl.make_buffer_tensor(fx.make_view(WG, fx.make_layout(N * k_w4, 1)))
            wg_d = fx.logical_divide(wg_t, fx.make_layout(4, 1))
            wu_t = fx.rocdl.make_buffer_tensor(fx.make_view(WU, fx.make_layout(N * k_w4, 1)))
            wu_d = fx.logical_divide(wu_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            def _body(g, accs_in):
                gi0 = n * w_groups + g * fx.Int32(2)
                wg0 = _load_vec(w_atom, 4, fx.Int32, wg_d, gi0)
                wg1 = _load_vec(w_atom, 4, fx.Int32, wg_d, gi0 + fx.Int32(1))
                wu0 = _load_vec(w_atom, 4, fx.Int32, wu_d, gi0)
                wu1 = _load_vec(w_atom, 4, fx.Int32, wu_d, gi0 + fx.Int32(1))
                na = list(accs_in)
                for mt in range_constexpr(m_tile):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g * fx.Int32(2))
                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g * fx.Int32(2) + fx.Int32(1))
                    na[mt] = _dot_k32(x0, x1, wg0, wg1, na[mt])
                    na[m_tile + mt] = _dot_k32(x0, x1, wu0, wu1, na[m_tile + mt])
                return na

            accs = _scf_for(lane, chunks, fx.Int32(32), [z for _ in range_constexpr(2 * m_tile)], _body)
            wsg_v = WSG[n].to(fx.Float32)
            wsu_v = WSU[n].to(fx.Float32)
            for mt in range_constexpr(m_tile):
                tg = _group_sum_i32(accs[mt], 32)
                tu = _group_sum_i32(accs[m_tile + mt], 32)
                m_g = m_base + fx.Int32(mt)
                if lane == z and m_g < M:
                    xs_v = XS[m_g]
                    gv = _i32_to_f32(tg) * xs_v * wsg_v
                    uv = _i32_to_f32(tu) * xs_v * wsu_v
                    Y[m_g * N + n] = (_silu(gv) * uv).to(fx.BFloat16)

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gu_silu_i8_m1_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_base = fx.block_idx.x * fx.Int32(rows_per_cta) + warp * fx.Int32(rpw)
        m = fx.block_idx.y

        if m < M and n_base < N:
            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            groups = K // fx.Int32(16)
            xq_row = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + m * k_w4, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_row, fx.make_layout(4, 1))
            wg_d = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(WG, fx.make_layout(N * k_w4, 1))),
                fx.make_layout(4, 1))
            wu_d = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(WU, fx.make_layout(N * k_w4, 1))),
                fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            n_clamped = [fx.min(n_base + fx.Int32(r), N - fx.Int32(1)) for r in range_constexpr(rpw)]

            def _body(gb, accs_in):
                xs_ld = []
                g_ld = []
                u_ld = []
                for j in range_constexpr(unroll_k):
                    g = gb + lane + fx.Int32(j * 32)
                    xs_ld.append(_load_vec(x_atom, 4, fx.Int32, xq_d, g))
                    g_ld.append([_load_vec(w_atom, 4, fx.Int32, wg_d, n_clamped[r] * groups + g)
                                 for r in range_constexpr(rpw)])
                    u_ld.append([_load_vec(w_atom, 4, fx.Int32, wu_d, n_clamped[r] * groups + g)
                                 for r in range_constexpr(rpw)])
                na = list(accs_in)
                for j in range_constexpr(unroll_k):
                    for r in range_constexpr(rpw):
                        na[2 * r] = _dot_k16(xs_ld[j], g_ld[j][r], na[2 * r])
                        na[2 * r + 1] = _dot_k16(xs_ld[j], u_ld[j][r], na[2 * r + 1])
                return na

            if const_expr(unroll_k >= 2):
                fg = (groups // fx.Int32(step)) * fx.Int32(step)
                accs_m = _scf_for(z, fg, fx.Int32(step), [z for _ in range_constexpr(2 * rpw)], _body)

                def _tail(g, accs_in):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g)
                    na = list(accs_in)
                    for r in range_constexpr(rpw):
                        wg0 = _load_vec(w_atom, 4, fx.Int32, wg_d, n_clamped[r] * groups + g)
                        wu0 = _load_vec(w_atom, 4, fx.Int32, wu_d, n_clamped[r] * groups + g)
                        na[2 * r] = _dot_k16(x0, wg0, na[2 * r])
                        na[2 * r + 1] = _dot_k16(x0, wu0, na[2 * r + 1])
                    return na

                accs = _scf_for(fg + lane, groups, fx.Int32(32), accs_m, _tail)
            else:
                accs = _scf_for(lane, groups, fx.Int32(32), [z for _ in range_constexpr(2 * rpw)], _body)

            xs_v = XS[m]
            for r in range_constexpr(rpw):
                n_r = n_base + fx.Int32(r)
                if n_r < N:
                    tg = _group_sum_i32(accs[2 * r], 32)
                    tu = _group_sum_i32(accs[2 * r + 1], 32)
                    if lane == z:
                        gv = _i32_to_f32(tg) * xs_v * WSG[n_r].to(fx.Float32)
                        uv = _i32_to_f32(tu) * xs_v * WSU[n_r].to(fx.Float32)
                        Y[m * N + n_r] = (_silu(gv) * uv).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        if fx.const_expr(m_tile == 1 and m1_coal):
            gx = (N + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
            gy = M
            _gu_silu_i8_m1_kernel(XQ, XS, WG, WSG, WU, WSU, Y, M, N, K).launch(
                grid=(gx, gy, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )
        else:
            gx = (N + fx.Int32(warps_per_block - 1)) // fx.Int32(warps_per_block)
            gy = (M + fx.Int32(m_tile - 1)) // fx.Int32(m_tile)
            _gu_silu_i8_kernel(XQ, XS, WG, WSG, WU, WSU, Y, M, N, K).launch(
                grid=(gx, gy, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(7), fx.Int32(8192), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_qkv_launcher(
    dtype_str: str = "bf16",
    m_tile: int = 7,
    warps_per_block: int = 4,
    cache_mod: int = 1,
    rpw: int = 1,
    unroll_k: int = 2,
    m1_coal: bool = True,
):
    """Fused M-tiled INT8 W8A8 Q+K+V projection (single launch across NQ+NK+NV rows)."""
    assert dtype_str == "bf16"
    assert m_tile >= 1
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rpw
    step = 32 * unroll_k
    if m_tile == 1 and m1_coal:
        assert rpw >= 1 and unroll_k in (1, 2, 4)

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _qkv_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        g_row = fx.block_idx.x * fx.Int32(warps_per_block) + warp
        m_base = fx.block_idx.y * fx.Int32(m_tile)
        ntot = NQ + NK + NV

        if m_base < M and g_row < ntot:
            is_q = g_row < NQ
            is_k = (g_row >= NQ) and (g_row < (NQ + NK))
            n_loc = is_q.select(g_row, is_k.select(g_row - NQ, g_row - NQ - NK))
            w_ptr = is_q.select(WQ, is_k.select(WK, WV))
            ws_ptr = is_q.select(WSQ, is_k.select(WSK, WSV))
            y_ptr = is_q.select(YQ, is_k.select(YK, YV))
            n_dim = is_q.select(NQ, is_k.select(NK, NV))

            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            chunks = K // fx.Int32(32)
            w_groups = K // fx.Int32(16)
            m_max = M - fx.Int32(1)
            row_ms = [fx.min(m_base + fx.Int32(mt), m_max) for mt in range_constexpr(m_tile)]
            xq_ts = []
            for mt in range_constexpr(m_tile):
                xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + row_ms[mt] * k_w4, fx.make_layout(k_w4, 1)))
                xq_ts.append(fx.logical_divide(xt, fx.make_layout(4, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(w_ptr, fx.make_layout(n_dim * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            def _body(g, accs_in):
                gi0 = n_loc * w_groups + g * fx.Int32(2)
                w0 = _load_vec(w_atom, 4, fx.Int32, w_d, gi0)
                w1 = _load_vec(w_atom, 4, fx.Int32, w_d, gi0 + fx.Int32(1))
                na = list(accs_in)
                for mt in range_constexpr(m_tile):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g * fx.Int32(2))
                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g * fx.Int32(2) + fx.Int32(1))
                    na[mt] = _dot_k32(x0, x1, w0, w1, na[mt])
                return na

            accs = _scf_for(lane, chunks, fx.Int32(32), [z for _ in range_constexpr(m_tile)], _body)
            ws_v = ws_ptr[n_loc].to(fx.Float32)
            for mt in range_constexpr(m_tile):
                tot = _group_sum_i32(accs[mt], 32)
                m_g = m_base + fx.Int32(mt)
                if lane == z and m_g < M:
                    y_ptr[m_g * n_dim + n_loc] = (_i32_to_f32(tot) * XS[m_g] * ws_v).to(fx.BFloat16)

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _qkv_i8_m1_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        g_base = fx.block_idx.x * fx.Int32(rows_per_cta) + warp * fx.Int32(rpw)
        m = fx.block_idx.y
        ntot = NQ + NK + NV

        if m < M and g_base < ntot:
            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            groups = K // fx.Int32(16)
            xq_row = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + m * k_w4, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_row, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            w_ds = []
            ws_ptrs = []
            y_ptrs = []
            n_dims = []
            n_locs = []
            for r in range_constexpr(rpw):
                g_row = g_base + fx.Int32(r)
                g_cl = fx.min(g_row, ntot - fx.Int32(1))
                is_q = g_cl < NQ
                is_k = (g_cl >= NQ) and (g_cl < (NQ + NK))
                n_loc = is_q.select(g_cl, is_k.select(g_cl - NQ, g_cl - NQ - NK))
                w_ptr = is_q.select(WQ, is_k.select(WK, WV))
                ws_ptr = is_q.select(WSQ, is_k.select(WSK, WSV))
                y_ptr = is_q.select(YQ, is_k.select(YK, YV))
                n_dim = is_q.select(NQ, is_k.select(NK, NV))
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(w_ptr, fx.make_layout(n_dim * k_w4, 1)))
                w_ds.append(fx.logical_divide(w_t, fx.make_layout(4, 1)))
                ws_ptrs.append(ws_ptr)
                y_ptrs.append(y_ptr)
                n_dims.append(n_dim)
                n_locs.append(n_loc)

            def _body(gb, accs_in):
                xs_ld = []
                w_ld = []
                for j in range_constexpr(unroll_k):
                    g = gb + lane + fx.Int32(j * 32)
                    xs_ld.append(_load_vec(x_atom, 4, fx.Int32, xq_d, g))
                    w_ld.append([_load_vec(w_atom, 4, fx.Int32, w_ds[r], n_locs[r] * groups + g)
                                 for r in range_constexpr(rpw)])
                na = list(accs_in)
                for j in range_constexpr(unroll_k):
                    for r in range_constexpr(rpw):
                        na[r] = _dot_k16(xs_ld[j], w_ld[j][r], na[r])
                return na

            if const_expr(unroll_k >= 2):
                fg = (groups // fx.Int32(step)) * fx.Int32(step)
                accs_m = _scf_for(z, fg, fx.Int32(step), [z for _ in range_constexpr(rpw)], _body)

                def _tail(g, accs_in):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g)
                    na = list(accs_in)
                    for r in range_constexpr(rpw):
                        w0 = _load_vec(w_atom, 4, fx.Int32, w_ds[r], n_locs[r] * groups + g)
                        na[r] = _dot_k16(x0, w0, na[r])
                    return na

                accs = _scf_for(fg + lane, groups, fx.Int32(32), accs_m, _tail)
            else:
                accs = _scf_for(lane, groups, fx.Int32(32), [z for _ in range_constexpr(rpw)], _body)

            xs_v = XS[m]
            for rr in range_constexpr(rpw):
                ac = accs[rr]
                ws_p = ws_ptrs[rr]
                y_p = y_ptrs[rr]
                nl = n_locs[rr]
                nd = n_dims[rr]
                g_row = g_base + fx.Int32(rr)
                if g_row < ntot:
                    tot = _group_sum_i32(ac, 32)
                    if lane == z:
                        ws_v = ws_p[nl].to(fx.Float32)
                        y_p[m * nd + nl] = (_i32_to_f32(tot) * xs_v * ws_v).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        ntot = NQ + NK + NV
        if fx.const_expr(m_tile == 1 and m1_coal):
            gx = (ntot + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
            gy = M
            _qkv_i8_m1_kernel(
                XQ, XS, WQ, WSQ, WK, WSK, WV, WSV, YQ, YK, YV, M, NQ, NK, NV, K
            ).launch(grid=(gx, gy, 1), block=(block_size, 1, 1), stream=stream)
        else:
            gx = (ntot + fx.Int32(warps_per_block - 1)) // fx.Int32(warps_per_block)
            gy = (M + fx.Int32(m_tile - 1)) // fx.Int32(m_tile)
            _qkv_i8_kernel(XQ, XS, WQ, WSQ, WK, WSK, WV, WSV, YQ, YK, YV, M, NQ, NK, NV, K).launch(
                grid=(gx, gy, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(7), fx.Int32(4096), fx.Int32(256), fx.Int32(256), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_qkv4_launcher(
    dtype_str: str = "bf16",
    m_tile: int = 1,
    warps_per_block: int = 4,
    cache_mod: int = 1,
):
    """Fused 4-way INT8 W8A8 projection sharing two weight groups (e.g. q/k/v_cur/v_del)."""
    assert dtype_str == "bf16"
    assert m_tile >= 1
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _qkv4_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        W0: fx.Pointer, WS0: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer,
        Y0: fx.Pointer, Y1: fx.Pointer, Y2: fx.Pointer, Y3: fx.Pointer,
        M: fx.Int32, N0: fx.Int32, N1: fx.Int32, N2: fx.Int32, N3: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        g_row = fx.block_idx.x * fx.Int32(warps_per_block) + warp
        m_base = fx.block_idx.y * fx.Int32(m_tile)
        e0 = N0
        e1 = e0 + N1
        e2 = e1 + N2
        ntot = e2 + N3

        if m_base < M and g_row < ntot:
            is0 = g_row < e0
            is1 = (g_row >= e0) and (g_row < e1)
            is2 = (g_row >= e1) and (g_row < e2)
            n_loc = is0.select(g_row,
                     is1.select(g_row - e0,
                     is2.select(g_row - e1, g_row - e2)))
            w_ptr = is0.select(W0, is1.select(W1, is2.select(W2, W3)))
            ws_ptr = is0.select(WS0, is1.select(WS1, is2.select(WS2, WS3)))
            y_ptr = is0.select(Y0, is1.select(Y1, is2.select(Y2, Y3)))
            n_dim = is0.select(N0, is1.select(N1, is2.select(N2, N3)))

            z = fx.Int32(0)
            k_w4 = K // fx.Int32(4)
            chunks = K // fx.Int32(32)
            w_groups = K // fx.Int32(16)
            m_max = M - fx.Int32(1)
            row_ms = [fx.min(m_base + fx.Int32(mt), m_max) for mt in range_constexpr(m_tile)]
            xq_ts = []
            for mt in range_constexpr(m_tile):
                xt = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + row_ms[mt] * k_w4, fx.make_layout(k_w4, 1)))
                xq_ts.append(fx.logical_divide(xt, fx.make_layout(4, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(w_ptr, fx.make_layout(n_dim * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            def _body(g, accs_in):
                gi0 = n_loc * w_groups + g * fx.Int32(2)
                w0 = _load_vec(w_atom, 4, fx.Int32, w_d, gi0)
                w1 = _load_vec(w_atom, 4, fx.Int32, w_d, gi0 + fx.Int32(1))
                na = list(accs_in)
                for mt in range_constexpr(m_tile):
                    x0 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g * fx.Int32(2))
                    x1 = _load_vec(x_atom, 4, fx.Int32, xq_ts[mt], g * fx.Int32(2) + fx.Int32(1))
                    na[mt] = _dot_k32(x0, x1, w0, w1, na[mt])
                return na

            accs = _scf_for(lane, chunks, fx.Int32(32), [z for _ in range_constexpr(m_tile)], _body)
            ws_v = ws_ptr[n_loc].to(fx.Float32)
            for mt in range_constexpr(m_tile):
                tot = _group_sum_i32(accs[mt], 32)
                m_g = m_base + fx.Int32(mt)
                if lane == z and m_g < M:
                    y_ptr[m_g * n_dim + n_loc] = (_i32_to_f32(tot) * XS[m_g] * ws_v).to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        W0: fx.Pointer, WS0: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer,
        Y0: fx.Pointer, Y1: fx.Pointer, Y2: fx.Pointer, Y3: fx.Pointer,
        M: fx.Int32, N0: fx.Int32, N1: fx.Int32, N2: fx.Int32, N3: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        ntot = N0 + N1 + N2 + N3
        gx = (ntot + fx.Int32(warps_per_block - 1)) // fx.Int32(warps_per_block)
        gy = (M + fx.Int32(m_tile - 1)) // fx.Int32(m_tile)
        _qkv4_i8_kernel(
            XQ, XS, W0, WS0, W1, WS1, W2, WS2, W3, WS3, Y0, Y1, Y2, Y3,
            M, N0, N1, N2, N3, K,
        ).launch(grid=(gx, gy, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(1024), fx.Int32(256), fx.Int32(128), fx.Int32(128), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args


def _wg_barrier():
    gpu.barrier(address_spaces=ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")]))


def _pack_4_i8(v0: fx.Int32, v1: fx.Int32, v2: fx.Int32, v3: fx.Int32) -> fx.Int32:
    m = fx.Int32(0xFF)
    return (v0 & m) | ((v1 & m) << fx.Int32(8)) | ((v2 & m) << fx.Int32(16)) | ((v3 & m) << fx.Int32(24))


def _quant_i8(x: fx.Float32, inv_scale: fx.Float32) -> fx.Int32:
    cl = fx.min(fx.max(x * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0))
    return fx.Float32(mmath.roundeven(cl.ir_value())).to(fx.Int32)


def _argmax_pair(va: fx.Float32, ia: fx.Int32, vb: fx.Float32, ib: fx.Int32):
    take_b = (vb > va) | ((vb == va) & (ib < ia))
    return take_b.select(vb, va), take_b.select(ib, ia)


def _warp_argmax_tie_low(val: fx.Float32, idx: fx.Int32):
    bv, bi = val, idx
    for d in (16, 8, 4, 2, 1):
        ov = fx.shuffle_xor(bv, d, width=32)
        oi = fx.shuffle_xor(bi, d, width=32)
        bv, bi = _argmax_pair(bv, bi, ov, oi)
    return bv, bi


def make_markov_i8_w8a8_argmax_part_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 8,
    rpwg: int = 2,
    cache_mod: int = 2,
    persistent_ctas: int = 256,
):
    """Fused Markov step stage 1 (K=256): W1[prev_id] lookup + per-token A8 quant + W2 dot
    + BF16 base_logits add + CTA argmax (lowest index breaks ties).
    cache_mod=2 keeps the 32 MB W2 matrix resident in the 64 MB MALL across the 7 steps.
    """
    assert dtype_str == "bf16"
    assert persistent_ctas > 0
    sub_lanes = 8
    groups_per_warp = 32 // sub_lanes
    rows_per_cta = warps_per_block * groups_per_warp * rpwg
    block_size = warps_per_block * 32

    @fx.struct
    class MkShared:
        xq: fx.Array[fx.Int32, 64, 16]
        xs: fx.Array[fx.Float32, 1, 16]
        red_v: fx.Array[fx.Float32, warps_per_block, 16]
        red_i: fx.Array[fx.Int32, warps_per_block, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _mk_part_kernel(
        PREV_ID: fx.Pointer, BASE: fx.Pointer,
        W1: fx.Pointer, W2: fx.Pointer, WS2: fx.Pointer,
        PART_V: fx.Pointer, PART_I: fx.Pointer,
        V: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        grp = lane // fx.Int32(sub_lanes)
        sl = lane % fx.Int32(sub_lanes)
        z = fx.Int32(0)

        smem = fx.SharedAllocator().allocate(MkShared).peek()
        xq_lds = smem.xq
        xs_lds = smem.xs
        rv_lds = smem.red_v
        ri_lds = smem.red_i

        # Wave 0 fetches W1[prev_id] (256 BF16 = 8 elems/lane) and quantizes to INT8x4.
        if warp == z:
            pid = PREV_ID[z]
            w1_t = fx.rocdl.make_buffer_tensor(fx.make_view(W1 + pid * fx.Int32(256), fx.make_layout(fx.Int32(256), 1)))
            w1_d = fx.logical_divide(w1_t, fx.make_layout(8, 1))
            b128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            xv = _load_vec(b128, 8, fx.BFloat16, w1_d, lane)
            fs = [xv[j].to(fx.Float32) for j in range_constexpr(8)]
            la_f = fx.Float32(mmath.absf(fs[0].ir_value()))
            for j in range_constexpr(1, 8):
                la_f = fx.max(la_f, fx.Float32(mmath.absf(fs[j].ir_value())))
            amax = la_f
            for d in (16, 8, 4, 2, 1):
                amax = fx.max(amax, fx.shuffle_xor(amax, d, width=32))
            zf = fx.Float32(0.0)
            sc = amax * fx.Float32(1.0 / 127.0)
            inv_sc = (amax > zf).select(fx.Float32(127.0) / amax, zf)
            if lane == z:
                xs_lds.ptr[z] = sc
            qs = [_quant_i8(fs[j], inv_sc) for j in range_constexpr(8)]
            xq_lds.ptr[lane * fx.Int32(2)] = _pack_4_i8(qs[0], qs[1], qs[2], qs[3])
            xq_lds.ptr[lane * fx.Int32(2) + fx.Int32(1)] = _pack_4_i8(qs[4], qs[5], qs[6], qs[7])

        _wg_barrier()

        xs_v = xs_lds.ptr[z]
        xp = xq_lds.ptr + sl * fx.Int32(8)
        x0 = xp.load(fx.Int32x4)
        x1 = (xp + fx.Int32(4)).load(fx.Int32x4)

        w2_t = fx.rocdl.make_buffer_tensor(fx.make_view(W2, fx.make_layout(V * fx.Int32(64), 1)))
        w2_d = fx.logical_divide(w2_t, fx.make_layout(4, 1))
        w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
        wg = fx.Int32(16)  # K=256 -> 16 groups of 4 int32 words
        neg_big = fx.Float32(-3.4e38)
        best_v = neg_big
        best_i = fx.Int32(0x7FFFFFFF)

        n_ctas = (V + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        for_op = scf.ForOp(
            arith.index_cast(idx_ty, fx.block_idx.x.ir_value()),
            arith.index_cast(idx_ty, n_ctas.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(persistent_ctas).ir_value()),
            [best_v.ir_value(), best_i.ir_value()],
        )
        with ir.InsertionPoint(for_op.body):
            ci = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            bv = fx.Float32(for_op.inner_iter_args[0])
            bi = fx.Int32(for_op.inner_iter_args[1])
            n_base = ci * fx.Int32(rows_per_cta) + (warp * fx.Int32(groups_per_warp) + grp) * fx.Int32(rpwg)
            for r in range_constexpr(rpwg):
                n_r = n_base + fx.Int32(r)
                if n_r < V:
                    w0 = _load_vec(w_atom, 4, fx.Int32, w2_d, n_r * wg + sl * fx.Int32(2))
                    w1 = _load_vec(w_atom, 4, fx.Int32, w2_d, n_r * wg + sl * fx.Int32(2) + fx.Int32(1))
                    acc = _dot_k32(x0, x1, w0, w1, z)
                    tot = _group_sum_i32(acc, sub_lanes)
                    if sl == z:
                        bias = _i32_to_f32(tot) * xs_v * WS2[n_r].to(fx.Float32)
                        val = (bias.to(fx.BFloat16).to(fx.Float32) + BASE[n_r].to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
                        bv, bi = _argmax_pair(bv, bi, val, n_r)
            scf.yield_([bv.ir_value(), bi.ir_value()])
        best_v = fx.Float32(for_op.results[0])
        best_i = fx.Int32(for_op.results[1])

        wv, wi = _warp_argmax_tie_low(best_v, best_i)
        if lane == z:
            rv_lds.ptr[warp] = wv
            ri_lds.ptr[warp] = wi
        _wg_barrier()
        if warp == z:
            lv = (lane < fx.Int32(warps_per_block)).select(rv_lds.ptr[lane], neg_big)
            li = (lane < fx.Int32(warps_per_block)).select(ri_lds.ptr[lane], fx.Int32(0x7FFFFFFF))
            cv_f, ci_f = _warp_argmax_tie_low(lv, li)
            if lane == z:
                PART_V[fx.block_idx.x] = cv_f
                PART_I[fx.block_idx.x] = ci_f

    @flyc.jit
    def launch(
        PREV_ID: fx.Pointer, BASE: fx.Pointer,
        W1: fx.Pointer, W2: fx.Pointer, WS2: fx.Pointer,
        PART_V: fx.Pointer, PART_I: fx.Pointer,
        V: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        _mk_part_kernel(PREV_ID, BASE, W1, W2, WS2, PART_V, PART_I, V).launch(
            grid=(fx.Int32(persistent_ctas), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(130560), fx.Stream(None),
        )

    return launch, sample_args


def make_markov_i8_w8a8_argmax_final_launcher(dtype_str: str = "bf16", warps_per_block: int = 8):
    """Fused Markov step stage 2: single-CTA argmax reduction writing OUT_TOK[0] and NEXT_PREV[0]."""
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32

    @fx.struct
    class FShared:
        red_v: fx.Array[fx.Float32, warps_per_block, 16]
        red_i: fx.Array[fx.Int32, warps_per_block, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _mk_final_kernel(
        PART_V: fx.Pointer, PART_I: fx.Pointer,
        OUT_TOK: fx.Pointer, NEXT_PREV: fx.Pointer,
        n: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(FShared).peek()
        rv_lds = smem.red_v
        ri_lds = smem.red_i
        neg_big = fx.Float32(-3.4e38)
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        for_op = scf.ForOp(
            arith.index_cast(idx_ty, tid.ir_value()),
            arith.index_cast(idx_ty, n.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(block_size).ir_value()),
            [neg_big.ir_value(), fx.Int32(0x7FFFFFFF).ir_value()],
        )
        with ir.InsertionPoint(for_op.body):
            ii = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            bv, bi = _argmax_pair(fx.Float32(for_op.inner_iter_args[0]), fx.Int32(for_op.inner_iter_args[1]),
                                  PART_V[ii], PART_I[ii])
            scf.yield_([bv.ir_value(), bi.ir_value()])
        wv, wi = _warp_argmax_tie_low(fx.Float32(for_op.results[0]), fx.Int32(for_op.results[1]))
        if lane == fx.Int32(0):
            rv_lds.ptr[warp] = wv
            ri_lds.ptr[warp] = wi
        _wg_barrier()
        if warp == fx.Int32(0):
            lv = (lane < fx.Int32(warps_per_block)).select(rv_lds.ptr[lane], neg_big)
            li = (lane < fx.Int32(warps_per_block)).select(ri_lds.ptr[lane], fx.Int32(0x7FFFFFFF))
            _, ci = _warp_argmax_tie_low(lv, li)
            if lane == fx.Int32(0):
                OUT_TOK[fx.Int32(0)] = ci
                NEXT_PREV[fx.Int32(0)] = ci

    @flyc.jit
    def launch(
        PART_V: fx.Pointer, PART_I: fx.Pointer,
        OUT_TOK: fx.Pointer, NEXT_PREV: fx.Pointer,
        n: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        _mk_final_kernel(PART_V, PART_I, OUT_TOK, NEXT_PREV, n).launch(
            grid=(1, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(256), fx.Stream(None),
        )

    return launch, sample_args


def _wmma_iu8(a, b, acc, sign_a: bool = True, sign_b: bool = True):
    c = acc.ir_value()
    return fx.Vector(
        rocdl.wmma_i32_16x16x16_iu8_(
            c.type, a.ir_value(), b.ir_value(), c, sign_a=sign_a, sign_b=sign_b, clamp=False
        )
    )


def _extract_i32x2(v4, half: int):
    return fx.Vector.from_elements([v4[half * 2], v4[half * 2 + 1]], fx.Int32)


def _scf_for_vecs(start, stop, step, init_vecs, body_fn):
    idx_ty = ir.IndexType.get()
    for_op = scf.ForOp(
        arith.index_cast(idx_ty, start.ir_value()),
        arith.index_cast(idx_ty, stop.ir_value()),
        arith.index_cast(idx_ty, step.ir_value()),
        [v.ir_value() for v in init_vecs],
    )
    i32_ty = ir.IntegerType.get_signless(32)
    with ir.InsertionPoint(for_op.body):
        iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
        cur = [fx.Vector(a) for a in for_op.inner_iter_args]
        nxt = body_fn(iv, cur)
        scf.yield_([v.ir_value() for v in nxt])
    return [fx.Vector(r) for r in for_op.results]


def _scf_if_vecs(cond, template_vecs, then_fn, else_fn):
    res_types = [v.ir_value().type for v in template_vecs]
    if_op = scf.IfOp(cond.ir_value(), res_types, has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        scf.yield_([v.ir_value() for v in then_fn()])
    with ir.InsertionPoint(if_op.else_block):
        scf.yield_([v.ir_value() for v in else_fn()])
    return [fx.Vector(r) for r in if_op.results]


def _emit_wmma_i8_tile(
    XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
    M: fx.Int32, N: fx.Int32, K: fx.Int32,
    bm_idx: fx.Int32, bn_idx: fx.Int32,
    a_lds, b_lds,
    *,
    reg_m: int, reg_n: int, waves_m: int, waves_n: int,
    bk: int, lds_pad_i32: int, ki_pair_lds: bool, n_first: bool,
    a_cache_mod: int, b_cache_mod: int,
):
    """Shared RDNA4 gfx1201 INT8 W8A8 WMMA tile kernel body.

    Key optimizations:
      - lds_pad_i32=2: gcd((bk/4+2)/2, 16)==1 eliminates ds_load_b64 bank conflicts
        and packs both b64 halves into ds_store_2addr_b64.
      - r2s_first 3-stage pipeline: R2S(k+1) -> G2R(k+2) -> MMA(k) -> barrier,
        overlapping both ds_store_2addr_b64 and buffer_load_b128 with WMMA.
      - separate_s1_ptr: keeps stage-1 ds_load offsets within 2addr 8-bit imm range
        and saves VGPRs to stay <=192 (full 8 waves/SIMD32 = 32 waves/WGP).
      - fast_epilogue: branch-free interior-tile epilogue, guarded edge fallback.
    """
    BM = 16 * reg_m * waves_m
    BN = 16 * reg_n * waves_n
    BK_W4 = bk // 4
    K_STEPS = bk // 16
    N_WAVES = waves_m * waves_n
    N_THR = N_WAVES * 32
    A_STRIDE = BK_W4 + lds_pad_i32
    B_STRIDE = BK_W4 + lds_pad_i32
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    V4_PER_ROW = BK_W4 // 4
    A_LOADS = (BM * V4_PER_ROW) // N_THR
    B_LOADS = (BN * V4_PER_ROW) // N_THR
    A_ROWS_PER_IT = N_THR // V4_PER_ROW
    B_ROWS_PER_IT = N_THR // V4_PER_ROW
    split_b64 = ki_pair_lds or ((A_STRIDE % 4) != 0)

    tid = fx.thread_idx.x
    wave = tid // fx.Int32(32)
    lane = tid % fx.Int32(32)
    wave_m = wave // fx.Int32(waves_n)
    wave_n = wave % fx.Int32(waves_n)
    lg = lane // fx.Int32(16)
    lw = lane % fx.Int32(16)

    m0 = bm_idx * fx.Int32(BM)
    n0 = bn_idx * fx.Int32(BN)
    k_tiles = K // fx.Int32(bk)
    k_w4 = K // fx.Int32(4)
    k_v4 = k_w4 // fx.Int32(4)

    zero_i = fx.Int32(0)
    zero_i32x8 = fx.Vector.from_elements([zero_i] * 8, fx.Int32)

    c4_idx = tid % fx.Int32(V4_PER_ROW)
    c4 = c4_idx * fx.Int32(4)
    r0 = tid // fx.Int32(V4_PER_ROW)
    m_max = M - fx.Int32(1)
    n_max = N - fx.Int32(1)

    xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * k_w4, 1)))
    w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * k_w4, 1)))
    xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
    a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(a_cache_mod), 32)
    b_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), 32)
    a_row_v = [fx.min(m0 + r0 + fx.Int32(it * A_ROWS_PER_IT), m_max) * k_v4 + c4_idx for it in range_constexpr(A_LOADS)]
    b_row_v = [fx.min(n0 + r0 + fx.Int32(it * B_ROWS_PER_IT), n_max) * k_v4 + c4_idx for it in range_constexpr(B_LOADS)]

    def load_ab(kt):
        dv = kt * fx.Int32(BK_W4 // 4)
        ag = [_load_vec(a_atom, 4, fx.Int32, xq_d, a_row_v[it] + dv) for it in range_constexpr(A_LOADS)]
        bg = [_load_vec(b_atom, 4, fx.Int32, w_d, b_row_v[it] + dv) for it in range_constexpr(B_LOADS)]
        return ag, bg

    def store_ab(ag, bg, stage):
        if fx.const_expr(ki_pair_lds):
            col0 = c4_idx * fx.Int32(2)
            col1 = (fx.Int32(K_STEPS) + c4_idx) * fx.Int32(2)
            a_base = a_lds.ptr + fx.Int32(stage * A_BUF)
            b_base = b_lds.ptr + fx.Int32(stage * B_BUF)
            for it in range_constexpr(A_LOADS):
                rbase = a_base + (r0 + fx.Int32(it * A_ROWS_PER_IT)) * fx.Int32(A_STRIDE)
                (rbase + col0).store(_extract_i32x2(ag[it], 0).ir_value())
                (rbase + col1).store(_extract_i32x2(ag[it], 1).ir_value())
            for it in range_constexpr(B_LOADS):
                rbase = b_base + (r0 + fx.Int32(it * B_ROWS_PER_IT)) * fx.Int32(B_STRIDE)
                (rbase + col0).store(_extract_i32x2(bg[it], 0).ir_value())
                (rbase + col1).store(_extract_i32x2(bg[it], 1).ir_value())
        elif fx.const_expr(split_b64):
            a_base = a_lds.ptr + fx.Int32(stage * A_BUF) + c4
            b_base = b_lds.ptr + fx.Int32(stage * B_BUF) + c4
            for it in range_constexpr(A_LOADS):
                ap = a_base + (r0 + fx.Int32(it * A_ROWS_PER_IT)) * fx.Int32(A_STRIDE)
                ap.store(_extract_i32x2(ag[it], 0).ir_value())
                (ap + fx.Int32(2)).store(_extract_i32x2(ag[it], 1).ir_value())
            for it in range_constexpr(B_LOADS):
                bp = b_base + (r0 + fx.Int32(it * B_ROWS_PER_IT)) * fx.Int32(B_STRIDE)
                bp.store(_extract_i32x2(bg[it], 0).ir_value())
                (bp + fx.Int32(2)).store(_extract_i32x2(bg[it], 1).ir_value())
        else:
            a_base = a_lds.ptr + fx.Int32(stage * A_BUF) + c4
            b_base = b_lds.ptr + fx.Int32(stage * B_BUF) + c4
            for it in range_constexpr(A_LOADS):
                (a_base + (r0 + fx.Int32(it * A_ROWS_PER_IT)) * fx.Int32(A_STRIDE)).store(ag[it].ir_value())
            for it in range_constexpr(B_LOADS):
                (b_base + (r0 + fx.Int32(it * B_ROWS_PER_IT)) * fx.Int32(B_STRIDE)).store(bg[it].ir_value())

    wm_off = wave_m * fx.Int32(reg_m * 16) + lw
    wn_off = wave_n * fx.Int32(reg_n * 16) + lw
    lg_stride = K_STEPS * 2 if ki_pair_lds else 2
    a_wave_s0 = a_lds.ptr + wm_off * fx.Int32(A_STRIDE) + lg * fx.Int32(lg_stride)
    b_wave_s0 = b_lds.ptr + wn_off * fx.Int32(B_STRIDE) + lg * fx.Int32(lg_stride)
    a_wave_s1 = a_wave_s0 + fx.Int32(A_BUF)
    b_wave_s1 = b_wave_s0 + fx.Int32(B_BUF)

    def mma_step(stage, acc):
        ab = a_wave_s0 if stage == 0 else a_wave_s1
        bb = b_wave_s0 if stage == 0 else b_wave_s1
        out = [[acc[rm][rn] for rn in range_constexpr(reg_n)] for rm in range_constexpr(reg_m)]
        if fx.const_expr(ki_pair_lds):
            for kp in range_constexpr(K_STEPS // 2):
                koff = fx.Int32(kp * 4)
                ap = [(ab + fx.Int32(rm * 16 * A_STRIDE) + koff).load(fx.Int32x4) for rm in range_constexpr(reg_m)]
                bp = [(bb + fx.Int32(rn * 16 * B_STRIDE) + koff).load(fx.Int32x4) for rn in range_constexpr(reg_n)]
                for h in range_constexpr(2):
                    af = [_extract_i32x2(ap[rm], h) for rm in range_constexpr(reg_m)]
                    bf = [_extract_i32x2(bp[rn], h) for rn in range_constexpr(reg_n)]
                    if fx.const_expr(n_first):
                        for rn in range_constexpr(reg_n):
                            for rm in range_constexpr(reg_m):
                                out[rm][rn] = _wmma_iu8(af[rm], bf[rn], out[rm][rn])
                    else:
                        for rm in range_constexpr(reg_m):
                            for rn in range_constexpr(reg_n):
                                out[rm][rn] = _wmma_iu8(af[rm], bf[rn], out[rm][rn])
        else:
            for ki in range_constexpr(K_STEPS):
                koff = fx.Int32(ki * 4)
                af = [(ab + fx.Int32(rm * 16 * A_STRIDE) + koff).load(fx.Int32x2) for rm in range_constexpr(reg_m)]
                bf = [(bb + fx.Int32(rn * 16 * B_STRIDE) + koff).load(fx.Int32x2) for rn in range_constexpr(reg_n)]
                if fx.const_expr(n_first):
                    for rn in range_constexpr(reg_n):
                        for rm in range_constexpr(reg_m):
                            out[rm][rn] = _wmma_iu8(af[rm], bf[rn], out[rm][rn])
                else:
                    for rm in range_constexpr(reg_m):
                        for rn in range_constexpr(reg_n):
                            out[rm][rn] = _wmma_iu8(af[rm], bf[rn], out[rm][rn])
        return out

    def flat(mat):
        return [mat[rm][rn] for rm in range_constexpr(reg_m) for rn in range_constexpr(reg_n)]

    def unflat(vec):
        return [[vec[rm * reg_n + rn] for rn in range_constexpr(reg_n)] for rm in range_constexpr(reg_m)]

    init_f = [zero_i32x8] * (reg_m * reg_n)
    ag0, bg0 = load_ab(zero_i)
    store_ab(ag0, bg0, 0)
    _wg_barrier()

    def _ge2():
        ag1, bg1 = load_ab(fx.Int32(1))
        def _ge4():
            n_p = (k_tiles - fx.Int32(2)) // fx.Int32(2)
            init_all = init_f + ag1 + bg1
            def pbody(iv, state):
                acc = unflat(state[:reg_m * reg_n])
                ag_c = state[reg_m * reg_n : reg_m * reg_n + A_LOADS]
                bg_c = state[reg_m * reg_n + A_LOADS:]
                kb = iv * fx.Int32(2)
                store_ab(ag_c, bg_c, 1)
                ag_n, bg_n = load_ab(kb + fx.Int32(2))
                acc = mma_step(0, acc)
                _wg_barrier()
                store_ab(ag_n, bg_n, 0)
                ag_n2, bg_n2 = load_ab(kb + fx.Int32(3))
                acc = mma_step(1, acc)
                _wg_barrier()
                return flat(acc) + ag_n2 + bg_n2
            st = _scf_for_vecs(zero_i, n_p, fx.Int32(1), init_all, pbody)
            acc_s = st[:reg_m * reg_n]
            ag_t = st[reg_m * reg_n : reg_m * reg_n + A_LOADS]
            bg_t = st[reg_m * reg_n + A_LOADS:]
            tail_k = n_p * fx.Int32(2)
            def _t3():
                store_ab(ag_t, bg_t, 1)
                ag_last, bg_last = load_ab(tail_k + fx.Int32(2))
                s1 = flat(mma_step(0, unflat(acc_s)))
                _wg_barrier()
                store_ab(ag_last, bg_last, 0)
                s2 = flat(mma_step(1, unflat(s1)))
                _wg_barrier()
                return flat(mma_step(0, unflat(s2)))
            def _t2():
                store_ab(ag_t, bg_t, 1)
                s1 = flat(mma_step(0, unflat(acc_s)))
                _wg_barrier()
                return flat(mma_step(1, unflat(s1)))
            return _scf_if_vecs((k_tiles - tail_k) == fx.Int32(3), init_f, _t3, _t2)
        def _lt4():
            store_ab(ag1, bg1, 1)
            s1 = flat(mma_step(0, unflat(init_f)))
            _wg_barrier()
            def _is3():
                ag2, bg2 = load_ab(fx.Int32(2))
                store_ab(ag2, bg2, 0)
                s2 = flat(mma_step(1, unflat(s1)))
                _wg_barrier()
                return flat(mma_step(0, unflat(s2)))
            def _is2():
                return flat(mma_step(1, unflat(s1)))
            return _scf_if_vecs(k_tiles == fx.Int32(3), init_f, _is3, _is2)
        return _scf_if_vecs(k_tiles >= fx.Int32(4), init_f, _ge4, _lt4)
    def _lt2():
        return flat(mma_step(0, unflat(init_f)))
    acc_final = unflat(_scf_if_vecs(k_tiles >= fx.Int32(2), init_f, _ge2, _lt2))

    cond = ((m0 + fx.Int32(BM)) <= M) & ((n0 + fx.Int32(BN)) <= N)
    if_ep = scf.IfOp(cond.ir_value(), [], has_else=True)
    with ir.InsertionPoint(if_ep.then_block):
        # Iterate (rm, e, rn) so XS[mr_g] loads once per row and WS[nr_g] stays in reg_n VGPRs.
        nr_gs = [n0 + wave_n * fx.Int32(reg_n * 16) + fx.Int32(rn * 16) + lw for rn in range_constexpr(reg_n)]
        wsvs = [WS[nr_gs[rn]].to(fx.Float32) for rn in range_constexpr(reg_n)]
        for rm in range_constexpr(reg_m):
            mr_base = m0 + wave_m * fx.Int32(reg_m * 16) + fx.Int32(rm * 16) + lg * fx.Int32(8)
            for e in range_constexpr(8):
                mr_g = mr_base + fx.Int32(e)
                xsv = XS[mr_g]
                row_off = mr_g * N
                for rn in range_constexpr(reg_n):
                    Y[row_off + nr_gs[rn]] = (_i32_to_f32(acc_final[rm][rn][e]) * (xsv * wsvs[rn])).to(fx.BFloat16)
        scf.yield_([])
    with ir.InsertionPoint(if_ep.else_block):
        for rn in range_constexpr(reg_n):
            nr_g = n0 + wave_n * fx.Int32(reg_n * 16) + fx.Int32(rn * 16) + lw
            wsv = WS[fx.min(nr_g, n_max)].to(fx.Float32)
            for rm in range_constexpr(reg_m):
                mr_base = m0 + wave_m * fx.Int32(reg_m * 16) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                out_v = acc_final[rm][rn]
                for e in range_constexpr(8):
                    mr_g = mr_base + fx.Int32(e)
                    guard = (mr_g < M) & (nr_g < N)
                    if_wr = scf.IfOp(guard.ir_value(), [], has_else=False)
                    with ir.InsertionPoint(if_wr.then_block):
                        Y[mr_g * N + nr_g] = (_i32_to_f32(out_v[e]) * XS[mr_g] * wsv).to(fx.BFloat16)
                        scf.yield_([])
        scf.yield_([])


def _make_linear_i8_w8a8_wmma_impl(
    dtype_str: str = "bf16",
    reg_m: int = 2,
    reg_n: int = 4,
    waves_m: int = 4,
    waves_n: int = 4,
    bk: int = 64,
    lds_pad_i32: int = 2,
    group_m: int = 8,
    ki_pair_lds: bool = True,
    n_first: bool = True,
    a_cache_mod: int = 0,
    b_cache_mod: int = 0,
):
    assert dtype_str == "bf16"
    BM = 16 * reg_m * waves_m
    BN = 16 * reg_n * waves_n
    BK_W4 = bk // 4
    N_THR = waves_m * waves_n * 32
    A_STRIDE = BK_W4 + lds_pad_i32
    B_STRIDE = BK_W4 + lds_pad_i32
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    assert (2 * (A_BUF + B_BUF) * 4) <= 65536
    assert (BM * (BK_W4 // 4)) % N_THR == 0 and (BN * (BK_W4 // 4)) % N_THR == 0
    if ki_pair_lds:
        assert (bk // 16) % 2 == 0

    @fx.struct
    class WmmaI8Shared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]

    @flyc.kernel(**({"known_block_size": [N_THR, 1, 1]} if N_THR > 256 else {}))
    def _wmma_i8_w8a8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        grid_m = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        grid_n = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        if fx.const_expr(group_m > 0):
            pid = fx.block_idx.x
            gm_c = fx.Int32(group_m)
            eff_gm = (grid_m < gm_c).select(grid_m, gm_c)
            n_in_g = eff_gm * grid_n
            gid = pid // n_in_g
            first_m = gid * eff_gm
            p_in_g = pid % n_in_g
            bm_idx = first_m + (p_in_g % eff_gm)
            bn_idx = p_in_g // eff_gm
        else:
            bn_idx = fx.block_idx.x
            bm_idx = fx.block_idx.y
        smem = fx.SharedAllocator().allocate(WmmaI8Shared).peek()
        _emit_wmma_i8_tile(
            XQ, XS, W, WS, Y, M, N, K, bm_idx, bn_idx, smem.a_lds, smem.b_lds,
            reg_m=reg_m, reg_n=reg_n, waves_m=waves_m, waves_n=waves_n,
            bk=bk, lds_pad_i32=lds_pad_i32, ki_pair_lds=ki_pair_lds, n_first=n_first,
            a_cache_mod=a_cache_mod, b_cache_mod=b_cache_mod,
        )

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        if fx.const_expr(group_m > 0):
            _wmma_i8_w8a8_kernel(XQ, XS, W, WS, Y, M, N, K).launch(grid=(gx * gy, 1, 1), block=(N_THR, 1, 1), stream=stream)
        else:
            _wmma_i8_w8a8_kernel(XQ, XS, W, WS, Y, M, N, K).launch(grid=(gx, gy, 1), block=(N_THR, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(128), fx.Int32(8192), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_wmma_launcher(dtype_str: str = "bf16", **kw):
    """Large-tile compute-bound INT8 W8A8 WMMA kernel (128x256x64, 4x4 waves, 181 VGPRs)."""
    defaults = dict(
        reg_m=2, reg_n=4, waves_m=4, waves_n=4, bk=64,
        lds_pad_i32=2, group_m=8, ki_pair_lds=True, n_first=True,
    )
    defaults.update(kw)
    return _make_linear_i8_w8a8_wmma_impl(dtype_str, **defaults)


def make_linear_i8_w8a8_wmma_s_launcher(dtype_str: str = "bf16", **kw):
    """Small/medium-tile INT8 W8A8 WMMA kernel (128x64x128, 4x2 waves, 179 VGPRs)."""
    defaults = dict(
        reg_m=2, reg_n=2, waves_m=4, waves_n=2, bk=128,
        lds_pad_i32=2, group_m=8, ki_pair_lds=False, n_first=False,
    )
    defaults.update(kw)
    return _make_linear_i8_w8a8_wmma_impl(dtype_str, **defaults)


def make_linear_i8_w8a8_wmma_m16_launcher(dtype_str: str = "bf16", **kw):
    """M=16 INT8 W8A8 WMMA kernel (16x32x128, 1x2 waves, 13 KB LDS, streaming B).

    Exact same int32 accumulation and FP32 scale order as sdot4/wmma_s kernels,
    with zero wasted M rows at M=16 and 64 CTAs at N=2048.
    """
    defaults = dict(
        reg_m=1, reg_n=1, waves_m=1, waves_n=2, bk=128,
        lds_pad_i32=2, group_m=0, ki_pair_lds=True, n_first=True,
        a_cache_mod=0, b_cache_mod=3,
    )
    defaults.update(kw)
    return _make_linear_i8_w8a8_wmma_impl(dtype_str, **defaults)


def make_linear_i8_w8a8_gu_silu_wmma_m16_launcher(
    dtype_str: str = "bf16",
    reg_n: int = 1,
    waves_n: int = 2,
    bk: int = 128,
    lds_pad_i32: int = 2,
    a_cache_mod: int = 0,
    b_cache_mod: int = 3,
):
    """Fused Gate+Up+SiLU*Mul M=16 INT8 W8A8 WMMA kernel (16x(16*reg_n*waves_n)x128).

    Shares XQ in LDS across both Gate and Up weights (128x XQ reuse per tile)
    with streaming B loads and exact int32 dot products matching M=1 AR.
    """
    assert dtype_str == "bf16"
    BM = 16
    BN = 16 * reg_n * waves_n
    BK_W4 = bk // 4
    K_STEPS = bk // 16
    N_THR = waves_n * 32
    A_STRIDE = BK_W4 + lds_pad_i32
    B_STRIDE = BK_W4 + lds_pad_i32
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    V4_PER_ROW = BK_W4 // 4
    A_LOADS = (BM * V4_PER_ROW) // N_THR
    B_LOADS = (BN * V4_PER_ROW) // N_THR
    A_ROWS_PER_IT = N_THR // V4_PER_ROW
    B_ROWS_PER_IT = N_THR // V4_PER_ROW
    assert (2 * (A_BUF + 2 * B_BUF) * 4) <= 65536
    assert (BM * V4_PER_ROW) % N_THR == 0 and (BN * V4_PER_ROW) % N_THR == 0
    assert K_STEPS % 2 == 0

    @fx.struct
    class WmmaGuI8Shared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        bg_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]
        bu_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]

    @flyc.kernel(**({"known_block_size": [N_THR, 1, 1]} if N_THR > 256 else {}))
    def _wmma_gu_silu_m16_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        bn_idx = fx.block_idx.x
        bm_idx = fx.block_idx.y
        smem = fx.SharedAllocator().allocate(WmmaGuI8Shared).peek()
        a_lds = smem.a_lds
        bg_lds = smem.bg_lds
        bu_lds = smem.bu_lds

        tid = fx.thread_idx.x
        wave_n = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)

        m0 = bm_idx * fx.Int32(BM)
        n0 = bn_idx * fx.Int32(BN)
        k_tiles = K // fx.Int32(bk)
        k_w4 = K // fx.Int32(4)
        k_v4 = k_w4 // fx.Int32(4)
        zero_i = fx.Int32(0)
        zero_i32x8 = fx.Vector.from_elements([zero_i] * 8, fx.Int32)

        c4_idx = tid % fx.Int32(V4_PER_ROW)
        r0 = tid // fx.Int32(V4_PER_ROW)
        m_max = M - fx.Int32(1)
        n_max = N - fx.Int32(1)

        xq_d = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * k_w4, 1))),
            fx.make_layout(4, 1),
        )
        wg_d = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(fx.make_view(WG, fx.make_layout(N * k_w4, 1))),
            fx.make_layout(4, 1),
        )
        wu_d = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(fx.make_view(WU, fx.make_layout(N * k_w4, 1))),
            fx.make_layout(4, 1),
        )
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(a_cache_mod), 32)
        b_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), 32)
        a_row_v = [fx.min(m0 + r0 + fx.Int32(it * A_ROWS_PER_IT), m_max) * k_v4 + c4_idx for it in range_constexpr(A_LOADS)]
        b_row_v = [fx.min(n0 + r0 + fx.Int32(it * B_ROWS_PER_IT), n_max) * k_v4 + c4_idx for it in range_constexpr(B_LOADS)]

        def load_agu(kt):
            dv = kt * fx.Int32(BK_W4 // 4)
            ag = [_load_vec(a_atom, 4, fx.Int32, xq_d, a_row_v[it] + dv) for it in range_constexpr(A_LOADS)]
            gg = [_load_vec(b_atom, 4, fx.Int32, wg_d, b_row_v[it] + dv) for it in range_constexpr(B_LOADS)]
            ug = [_load_vec(b_atom, 4, fx.Int32, wu_d, b_row_v[it] + dv) for it in range_constexpr(B_LOADS)]
            return ag, gg, ug

        def store_agu(ag, gg, ug, stage):
            col0 = c4_idx * fx.Int32(2)
            col1 = (fx.Int32(K_STEPS) + c4_idx) * fx.Int32(2)
            a_base = a_lds.ptr + fx.Int32(stage * A_BUF)
            bg_base = bg_lds.ptr + fx.Int32(stage * B_BUF)
            bu_base = bu_lds.ptr + fx.Int32(stage * B_BUF)
            for it in range_constexpr(A_LOADS):
                rbase = a_base + (r0 + fx.Int32(it * A_ROWS_PER_IT)) * fx.Int32(A_STRIDE)
                (rbase + col0).store(_extract_i32x2(ag[it], 0).ir_value())
                (rbase + col1).store(_extract_i32x2(ag[it], 1).ir_value())
            for it in range_constexpr(B_LOADS):
                off_r = (r0 + fx.Int32(it * B_ROWS_PER_IT)) * fx.Int32(B_STRIDE)
                rg = bg_base + off_r
                (rg + col0).store(_extract_i32x2(gg[it], 0).ir_value())
                (rg + col1).store(_extract_i32x2(gg[it], 1).ir_value())
                ru = bu_base + off_r
                (ru + col0).store(_extract_i32x2(ug[it], 0).ir_value())
                (ru + col1).store(_extract_i32x2(ug[it], 1).ir_value())

        wn_off = wave_n * fx.Int32(reg_n * 16) + lw
        lg_off = lg * fx.Int32(K_STEPS * 2)
        a_wave_s0 = a_lds.ptr + lw * fx.Int32(A_STRIDE) + lg_off
        bg_wave_s0 = bg_lds.ptr + wn_off * fx.Int32(B_STRIDE) + lg_off
        bu_wave_s0 = bu_lds.ptr + wn_off * fx.Int32(B_STRIDE) + lg_off
        a_wave_s1 = a_wave_s0 + fx.Int32(A_BUF)
        bg_wave_s1 = bg_wave_s0 + fx.Int32(B_BUF)
        bu_wave_s1 = bu_wave_s0 + fx.Int32(B_BUF)

        def mma_step(stage, acc_g, acc_u):
            ab = a_wave_s0 if stage == 0 else a_wave_s1
            bgb = bg_wave_s0 if stage == 0 else bg_wave_s1
            bub = bu_wave_s0 if stage == 0 else bu_wave_s1
            og = list(acc_g)
            ou = list(acc_u)
            for kp in range_constexpr(K_STEPS // 2):
                koff = fx.Int32(kp * 4)
                ap = (ab + koff).load(fx.Int32x4)
                gp = [(bgb + fx.Int32(rn * 16 * B_STRIDE) + koff).load(fx.Int32x4) for rn in range_constexpr(reg_n)]
                up = [(bub + fx.Int32(rn * 16 * B_STRIDE) + koff).load(fx.Int32x4) for rn in range_constexpr(reg_n)]
                for h in range_constexpr(2):
                    af = _extract_i32x2(ap, h)
                    for rn in range_constexpr(reg_n):
                        og[rn] = _wmma_iu8(af, _extract_i32x2(gp[rn], h), og[rn])
                        ou[rn] = _wmma_iu8(af, _extract_i32x2(up[rn], h), ou[rn])
            return og, ou

        init_f = [zero_i32x8] * (2 * reg_n)
        ag0, gg0, ug0 = load_agu(zero_i)
        store_agu(ag0, gg0, ug0, 0)
        _wg_barrier()

        def _ge2():
            ag1, gg1, ug1 = load_agu(fx.Int32(1))

            def _ge4():
                n_p = (k_tiles - fx.Int32(2)) // fx.Int32(2)
                init_all = init_f + ag1 + gg1 + ug1

                def pbody(iv, state):
                    acc_g = state[:reg_n]
                    acc_u = state[reg_n : 2 * reg_n]
                    p0 = 2 * reg_n
                    ag_c = state[p0 : p0 + A_LOADS]
                    gg_c = state[p0 + A_LOADS : p0 + A_LOADS + B_LOADS]
                    ug_c = state[p0 + A_LOADS + B_LOADS :]
                    kb = iv * fx.Int32(2)
                    store_agu(ag_c, gg_c, ug_c, 1)
                    ag_n, gg_n, ug_n = load_agu(kb + fx.Int32(2))
                    acc_g, acc_u = mma_step(0, acc_g, acc_u)
                    _wg_barrier()
                    store_agu(ag_n, gg_n, ug_n, 0)
                    ag_n2, gg_n2, ug_n2 = load_agu(kb + fx.Int32(3))
                    acc_g, acc_u = mma_step(1, acc_g, acc_u)
                    _wg_barrier()
                    return acc_g + acc_u + ag_n2 + gg_n2 + ug_n2

                st = _scf_for_vecs(zero_i, n_p, fx.Int32(1), init_all, pbody)
                p0 = 2 * reg_n
                acc_g = st[:reg_n]
                acc_u = st[reg_n:p0]
                ag_t = st[p0 : p0 + A_LOADS]
                gg_t = st[p0 + A_LOADS : p0 + A_LOADS + B_LOADS]
                ug_t = st[p0 + A_LOADS + B_LOADS :]
                tail_k = n_p * fx.Int32(2)

                def _t3():
                    store_agu(ag_t, gg_t, ug_t, 1)
                    ag_l, gg_l, ug_l = load_agu(tail_k + fx.Int32(2))
                    g1, u1 = mma_step(0, acc_g, acc_u)
                    _wg_barrier()
                    store_agu(ag_l, gg_l, ug_l, 0)
                    g2, u2 = mma_step(1, g1, u1)
                    _wg_barrier()
                    g3, u3 = mma_step(0, g2, u2)
                    return g3 + u3

                def _t2():
                    store_agu(ag_t, gg_t, ug_t, 1)
                    g1, u1 = mma_step(0, acc_g, acc_u)
                    _wg_barrier()
                    g2, u2 = mma_step(1, g1, u1)
                    return g2 + u2

                return _scf_if_vecs((k_tiles - tail_k) == fx.Int32(3), init_f, _t3, _t2)

            def _lt4():
                store_agu(ag1, gg1, ug1, 1)
                g1, u1 = mma_step(0, init_f[:reg_n], init_f[reg_n:])
                _wg_barrier()

                def _is3():
                    ag2, gg2, ug2 = load_agu(fx.Int32(2))
                    store_agu(ag2, gg2, ug2, 0)
                    g2, u2 = mma_step(1, g1, u1)
                    _wg_barrier()
                    g3, u3 = mma_step(0, g2, u2)
                    return g3 + u3

                def _is2():
                    g2, u2 = mma_step(1, g1, u1)
                    return g2 + u2

                return _scf_if_vecs(k_tiles == fx.Int32(3), init_f, _is3, _is2)

            return _scf_if_vecs(k_tiles >= fx.Int32(4), init_f, _ge4, _lt4)

        def _lt2():
            g1, u1 = mma_step(0, init_f[:reg_n], init_f[reg_n:])
            return g1 + u1

        res = _scf_if_vecs(k_tiles >= fx.Int32(2), init_f, _ge2, _lt2)
        out_g = res[:reg_n]
        out_u = res[reg_n:]

        cond = ((m0 + fx.Int32(BM)) <= M) & ((n0 + fx.Int32(BN)) <= N)
        if_ep = scf.IfOp(cond.ir_value(), [], has_else=True)
        with ir.InsertionPoint(if_ep.then_block):
            mr_base = m0 + lg * fx.Int32(8)
            for rn in range_constexpr(reg_n):
                nr_g = n0 + wave_n * fx.Int32(reg_n * 16) + fx.Int32(rn * 16) + lw
                wsg_v = WSG[nr_g].to(fx.Float32)
                wsu_v = WSU[nr_g].to(fx.Float32)
                og = out_g[rn]
                ou = out_u[rn]
                for e in range_constexpr(8):
                    mr_g = mr_base + fx.Int32(e)
                    xs_v = XS[mr_g]
                    gv = _i32_to_f32(og[e]) * xs_v * wsg_v
                    uv = _i32_to_f32(ou[e]) * xs_v * wsu_v
                    Y[mr_g * N + nr_g] = (_silu(gv) * uv).to(fx.BFloat16)
            scf.yield_([])
        with ir.InsertionPoint(if_ep.else_block):
            mr_base = m0 + lg * fx.Int32(8)
            for rn in range_constexpr(reg_n):
                nr_g = n0 + wave_n * fx.Int32(reg_n * 16) + fx.Int32(rn * 16) + lw
                nr_cl = fx.min(nr_g, n_max)
                wsg_v = WSG[nr_cl].to(fx.Float32)
                wsu_v = WSU[nr_cl].to(fx.Float32)
                og = out_g[rn]
                ou = out_u[rn]
                for e in range_constexpr(8):
                    mr_g = mr_base + fx.Int32(e)
                    guard = (mr_g < M) & (nr_g < N)
                    if_wr = scf.IfOp(guard.ir_value(), [], has_else=False)
                    with ir.InsertionPoint(if_wr.then_block):
                        xs_v = XS[mr_g]
                        gv = _i32_to_f32(og[e]) * xs_v * wsg_v
                        uv = _i32_to_f32(ou[e]) * xs_v * wsu_v
                        Y[mr_g * N + nr_g] = (_silu(gv) * uv).to(fx.BFloat16)
                        scf.yield_([])
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        WG: fx.Pointer, WSG: fx.Pointer,
        WU: fx.Pointer, WSU: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _wmma_gu_silu_m16_kernel(XQ, XS, WG, WSG, WU, WSU, Y, M, N, K).launch(
            grid=(gx, gy, 1), block=(N_THR, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(16), fx.Int32(7680), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_qkv_wmma_launcher(dtype_str: str = "bf16", **kw):
    """Fused Q+K+V INT8 W8A8 WMMA kernel (128x64x128, single grid across Q/K/V tiles)."""
    assert dtype_str == "bf16"
    reg_m = int(kw.get("reg_m", 2))
    reg_n = int(kw.get("reg_n", 2))
    waves_m = int(kw.get("waves_m", 4))
    waves_n = int(kw.get("waves_n", 2))
    bk = int(kw.get("bk", 128))
    lds_pad_i32 = int(kw.get("lds_pad_i32", 2))
    group_m = int(kw.get("group_m", 8))
    BM = 16 * reg_m * waves_m
    BN = 16 * reg_n * waves_n
    BK_W4 = bk // 4
    N_THR = waves_m * waves_n * 32
    A_STRIDE = BK_W4 + lds_pad_i32
    B_STRIDE = BK_W4 + lds_pad_i32
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE

    @fx.struct
    class WmmaQkvI8Shared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]

    @flyc.kernel(**({"known_block_size": [N_THR, 1, 1]} if N_THR > 256 else {}))
    def _wmma_qkv_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
    ):
        gn_q = (NQ + fx.Int32(BN - 1)) // fx.Int32(BN)
        gn_k = (NK + fx.Int32(BN - 1)) // fx.Int32(BN)
        gn_v = (NV + fx.Int32(BN - 1)) // fx.Int32(BN)
        grid_n = gn_q + gn_k + gn_v
        grid_m = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        if fx.const_expr(group_m > 0):
            pid = fx.block_idx.x
            gm_c = fx.Int32(group_m)
            eff_gm = (grid_m < gm_c).select(grid_m, gm_c)
            n_in_g = eff_gm * grid_n
            gid = pid // n_in_g
            first_m = gid * eff_gm
            p_in_g = pid % n_in_g
            bm_idx = first_m + (p_in_g % eff_gm)
            bn_all = p_in_g // eff_gm
        else:
            bn_all = fx.block_idx.x
            bm_idx = fx.block_idx.y

        is_q = bn_all < gn_q
        is_k = (bn_all >= gn_q) & (bn_all < (gn_q + gn_k))
        bn_k = bn_all - gn_q
        bn_v = bn_all - (gn_q + gn_k)

        w_ptr = is_q.select(WQ, is_k.select(WK, WV))
        ws_ptr = is_q.select(WSQ, is_k.select(WSK, WSV))
        y_ptr = is_q.select(YQ, is_k.select(YK, YV))
        n_sel = is_q.select(NQ, is_k.select(NK, NV))
        bn_sel = is_q.select(bn_all, is_k.select(bn_k, bn_v))

        smem = fx.SharedAllocator().allocate(WmmaQkvI8Shared).peek()
        _emit_wmma_i8_tile(
            XQ, XS, w_ptr, ws_ptr, y_ptr,
            M, n_sel, K, bm_idx, bn_sel, smem.a_lds, smem.b_lds,
            reg_m=reg_m, reg_n=reg_n, waves_m=waves_m, waves_n=waves_n,
            bk=bk, lds_pad_i32=lds_pad_i32, ki_pair_lds=False, n_first=False,
            a_cache_mod=0, b_cache_mod=0,
        )

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gn = (
            (NQ + fx.Int32(BN - 1)) // fx.Int32(BN)
            + (NK + fx.Int32(BN - 1)) // fx.Int32(BN)
            + (NV + fx.Int32(BN - 1)) // fx.Int32(BN)
        )
        gm = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        if fx.const_expr(group_m > 0):
            _wmma_qkv_i8_kernel(
                XQ, XS, WQ, WSQ, WK, WSK, WV, WSV, YQ, YK, YV, M, NQ, NK, NV, K
            ).launch(grid=(gn * gm, 1, 1), block=(N_THR, 1, 1), stream=stream)
        else:
            _wmma_qkv_i8_kernel(
                XQ, XS, WQ, WSQ, WK, WSK, WV, WSV, YQ, YK, YV, M, NQ, NK, NV, K
            ).launch(grid=(gn, gm, 1), block=(N_THR, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(128), fx.Int32(8192), fx.Int32(256), fx.Int32(256), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args


def make_linear_i8_w8a8_qkv4_wmma_launcher(dtype_str: str = "bf16", **kw):
    """4-way fused Q/K/Vcur/Vdel INT8 W8A8 WMMA kernel (same tiles as qkv_wmma)."""
    assert dtype_str == "bf16"
    reg_m = int(kw.get("reg_m", 2))
    reg_n = int(kw.get("reg_n", 2))
    waves_m = int(kw.get("waves_m", 4))
    waves_n = int(kw.get("waves_n", 2))
    bk = int(kw.get("bk", 128))
    lds_pad_i32 = int(kw.get("lds_pad_i32", 2))
    group_m = int(kw.get("group_m", 8))
    BM = 16 * reg_m * waves_m
    BN = 16 * reg_n * waves_n
    BK_W4 = bk // 4
    N_THR = waves_m * waves_n * 32
    A_STRIDE = BK_W4 + lds_pad_i32
    B_STRIDE = BK_W4 + lds_pad_i32
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE

    @fx.struct
    class WmmaQkv4I8Shared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]

    @flyc.kernel(**({"known_block_size": [N_THR, 1, 1]} if N_THR > 256 else {}))
    def _wmma_qkv4_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        W0: fx.Pointer, WS0: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer,
        Y0: fx.Pointer, Y1: fx.Pointer, Y2: fx.Pointer, Y3: fx.Pointer,
        M: fx.Int32, N0: fx.Int32, N1: fx.Int32, N2: fx.Int32, N3: fx.Int32, K: fx.Int32,
    ):
        gn0 = (N0 + fx.Int32(BN - 1)) // fx.Int32(BN)
        gn1 = (N1 + fx.Int32(BN - 1)) // fx.Int32(BN)
        gn2 = (N2 + fx.Int32(BN - 1)) // fx.Int32(BN)
        gn3 = (N3 + fx.Int32(BN - 1)) // fx.Int32(BN)
        grid_n = gn0 + gn1 + gn2 + gn3
        grid_m = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        if fx.const_expr(group_m > 0):
            pid = fx.block_idx.x
            gm_c = fx.Int32(group_m)
            eff_gm = (grid_m < gm_c).select(grid_m, gm_c)
            n_in_g = eff_gm * grid_n
            gid = pid // n_in_g
            first_m = gid * eff_gm
            p_in_g = pid % n_in_g
            bm_idx = first_m + (p_in_g % eff_gm)
            bn_all = p_in_g // eff_gm
        else:
            bn_all = fx.block_idx.x
            bm_idx = fx.block_idx.y

        s0 = bn_all < gn0
        s1 = (bn_all >= gn0) & (bn_all < (gn0 + gn1))
        s2 = (bn_all >= (gn0 + gn1)) & (bn_all < (gn0 + gn1 + gn2))

        w_ptr = s0.select(W0, s1.select(W1, s2.select(W2, W3)))
        ws_ptr = s0.select(WS0, s1.select(WS1, s2.select(WS2, WS3)))
        y_ptr = s0.select(Y0, s1.select(Y1, s2.select(Y2, Y3)))
        n_sel = s0.select(N0, s1.select(N1, s2.select(N2, N3)))
        bn0 = bn_all
        bn1 = bn_all - gn0
        bn2 = bn_all - (gn0 + gn1)
        bn3 = bn_all - (gn0 + gn1 + gn2)
        bn_sel = s0.select(bn0, s1.select(bn1, s2.select(bn2, bn3)))

        smem = fx.SharedAllocator().allocate(WmmaQkv4I8Shared).peek()
        _emit_wmma_i8_tile(
            XQ, XS, w_ptr, ws_ptr, y_ptr,
            M, n_sel, K, bm_idx, bn_sel, smem.a_lds, smem.b_lds,
            reg_m=reg_m, reg_n=reg_n, waves_m=waves_m, waves_n=waves_n,
            bk=bk, lds_pad_i32=lds_pad_i32, ki_pair_lds=False, n_first=False,
            a_cache_mod=0, b_cache_mod=0,
        )

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        W0: fx.Pointer, WS0: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer,
        Y0: fx.Pointer, Y1: fx.Pointer, Y2: fx.Pointer, Y3: fx.Pointer,
        M: fx.Int32, N0: fx.Int32, N1: fx.Int32, N2: fx.Int32, N3: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gn = (
            (N0 + fx.Int32(BN - 1)) // fx.Int32(BN)
            + (N1 + fx.Int32(BN - 1)) // fx.Int32(BN)
            + (N2 + fx.Int32(BN - 1)) // fx.Int32(BN)
            + (N3 + fx.Int32(BN - 1)) // fx.Int32(BN)
        )
        gm = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        if fx.const_expr(group_m > 0):
            _wmma_qkv4_i8_kernel(
                XQ, XS, W0, WS0, W1, WS1, W2, WS2, W3, WS3,
                Y0, Y1, Y2, Y3, M, N0, N1, N2, N3, K,
            ).launch(grid=(gn * gm, 1, 1), block=(N_THR, 1, 1), stream=stream)
        else:
            _wmma_qkv4_i8_kernel(
                XQ, XS, W0, WS0, W1, WS1, W2, WS2, W3, WS3,
                Y0, Y1, Y2, Y3, M, N0, N1, N2, N3, K,
            ).launch(grid=(gn, gm, 1), block=(N_THR, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(24), fx.Int32(1024), fx.Int32(256), fx.Int32(128), fx.Int32(128), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args
