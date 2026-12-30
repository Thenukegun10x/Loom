"""Dory2 mixer & MLP primitive kernels for AMD gfx1201 (wave32, BF16).

1. `core.dory2_conv1d_silu@v2` (K=4 causal depthwise conv1d + SiLU, zero bias):
   - `make_dory2_conv1d_silu_k4_dec_launcher`: M = 1..15, 1 thread/channel sequential.
   - `make_dory2_conv1d_silu_k4_pf_launcher`: M >= 16, 2D parallel across (C, M/32).
   - `make_dory2_conv1d_k4_commit_launcher`: updates rolling STATE[3, C] after pf finishes
     (zero workspace, race-free even with padded pos < 0 rows).

2. `core.dory2_gated_rmsnorm@v2` (grouped RMSNorm + SiLU gate, FP32 accumulation):
   - `make_dory2_gated_rmsnorm_launcher`: 1 wave32 per (m, group), register-cached
     BufferCopy128b loads for group_size <= 512 (covers both G=32 and G=384 in 1 pass),
     dynamic fallback loop for larger groups, supports gate_first in {0, 1}.

3. `core.relu2@v2` (`relu(x)^2`, BF16):
   - `make_relu2_launcher`: vectorized BufferCopy128b (2048 elems/CTA) + scalar tail.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.llvm as fllvm
from flydsl.expr import math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, scf

_LOG2E = 1.4426950408889634


def _fast_sigmoid(x: fx.Float32) -> fx.Float32:
    xc = fx.max(fx.min(x, fx.Float32(40.0)), fx.Float32(-40.0))
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2(xc * fx.Float32(-_LOG2E)))


def _silu(x: fx.Float32) -> fx.Float32:
    return x * _fast_sigmoid(x)


def _shfl_xor_f32(val: fx.Float32, mask: int) -> fx.Float32:
    v_i32 = fx.Int32(arith.bitcast(ir.IntegerType.get_signless(32), val.ir_value()))
    r_i32 = gpu.shuffle(
        v_i32.ir_value(),
        fx.Int32(mask).ir_value(),
        fx.Int32(32).ir_value(),
        gpu.ShuffleMode.XOR,
    )
    return fx.Float32(arith.bitcast(ir.F32Type.get(), r_i32[0]))


def _wave_sum_f32(val: fx.Float32) -> fx.Float32:
    v = val
    v = v + _shfl_xor_f32(v, 16)
    v = v + _shfl_xor_f32(v, 8)
    v = v + _shfl_xor_f32(v, 4)
    v = v + _shfl_xor_f32(v, 2)
    v = v + _shfl_xor_f32(v, 1)
    return v


def _lv8_bf16(copy_atom, div_tensor, idx):
    r = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _sv8_bf16(copy_atom, val, div_tensor, idx):
    r = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _scf_for_iter(lo, hi, step, init_vals, body_fn):
    init_ir = [v.ir_value() for v in init_vals]
    loop = scf.ForOp(
        fx.Int32(lo).ir_value(),
        fx.Int32(hi).ir_value(),
        fx.Int32(step).ir_value(),
        init_ir,
    )
    with ir.InsertionPoint(loop.body):
        nxt = body_fn(fx.Int32(loop.induction_variable), list(loop.inner_iter_args))
        scf.yield_([v.ir_value() for v in nxt])
    return list(loop.results)


def _scf_if_i1(cond, then_fn, else_fn):
    i1_ty = ir.IntegerType.get_signless(1)
    if_op = scf.IfOp(cond.ir_value(), [i1_ty], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        scf.yield_([then_fn().ir_value()])
    with ir.InsertionPoint(if_op.else_block):
        scf.yield_([else_fn().ir_value()])
    return fx.Boolean(if_op.results[0])


def _scf_if_3f32(cond, then_fn, else_fn):
    f32_ty = ir.F32Type.get()
    if_op = scf.IfOp(cond.ir_value(), [f32_ty, f32_ty, f32_ty], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        vals = then_fn()
        scf.yield_([v.ir_value() for v in vals])
    with ir.InsertionPoint(if_op.else_block):
        vals = else_fn()
        scf.yield_([v.ir_value() for v in vals])
    return [fx.Float32(if_op.results[i]) for i in range(3)]


def _scf_if_f32_v8_pair(cond, then_fn, else_fn):
    v8b = ir.VectorType.get([8], ir.BF16Type.get())
    if_op = scf.IfOp(cond.ir_value(), [v8b, v8b], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        a, b = then_fn()
        scf.yield_([a.ir_value(), b.ir_value()])
    with ir.InsertionPoint(if_op.else_block):
        a, b = else_fn()
        scf.yield_([a.ir_value(), b.ir_value()])
    return fx.Vector(if_op.results[0]), fx.Vector(if_op.results[1])


# ---------------------------------------------------------------------------
# 1. K=4 causal depthwise conv1d + SiLU (Dory2 GDP q/k/v mixer preprocessing)
# ---------------------------------------------------------------------------

def make_dory2_conv1d_silu_k4_dec_launcher(dtype_str: str = "bf16"):
    """Single-kernel K=4 conv1d + SiLU for decode / small M (M = 1..15).

    X: [M, C] BF16, W: [C, 1, 4] BF16, STATE: [3, C] BF16 (in-place, oldest->newest),
    POS: [M] INT32 (pos < 0 -> zero output, state frozen), Y: [M, C] BF16.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        X: fx.Pointer, W: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < C:
            s0 = STATE[c].to(fx.Float32)
            s1 = STATE[C + c].to(fx.Float32)
            s2 = STATE[fx.Int32(2) * C + c].to(fx.Float32)
            wb = c * fx.Int32(4)
            w0 = W[wb].to(fx.Float32)
            w1 = W[wb + fx.Int32(1)].to(fx.Float32)
            w2 = W[wb + fx.Int32(2)].to(fx.Float32)
            w3 = W[wb + fx.Int32(3)].to(fx.Float32)

            def _step(m, st):
                st0 = fx.Float32(st[0])
                st1 = fx.Float32(st[1])
                st2 = fx.Float32(st[2])
                valid = POS[m] >= fx.Int32(0)
                xv = X[m * C + c].to(fx.Float32)
                conv = st0 * w0 + st1 * w1 + st2 * w2 + xv * w3
                Y[m * C + c] = valid.select(_silu(conv), fx.Float32(0.0)).to(elem_ty)
                return [
                    valid.select(st1, st0),
                    valid.select(st2, st1),
                    valid.select(xv, st2),
                ]

            so = _scf_for_iter(fx.Int32(0), M, fx.Int32(1), [s0, s1, s2], _step)
            STATE[c] = fx.Float32(so[0]).to(elem_ty)
            STATE[C + c] = fx.Float32(so[1]).to(elem_ty)
            STATE[fx.Int32(2) * C + c] = fx.Float32(so[2]).to(elem_ty)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(X, W, STATE, POS, Y, M, C).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pi, pb, fx.Int32(1), fx.Int32(11264), fx.Stream(None))

    return launch, sample_args


def make_dory2_conv1d_silu_k4_pf_launcher(dtype_str: str = "bf16", tile_m: int = 32):
    """2D-parallel K=4 conv1d + SiLU prefill kernel (STATE is read-only here).

    grid = (ceil(C/256), ceil(M/tile_m)). Each thread owns 1 channel and walks tile_m
    tokens using register-shifted history (s0, s1, s2), correctly skipping any pos < 0
    rows when seeding the tile window.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        X: fx.Pointer, W: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        m0 = fx.block_idx.y * fx.Int32(tile_m)
        if c < C and m0 < M:
            m1 = fx.min(m0 + fx.Int32(tile_m), M)
            wb = c * fx.Int32(4)
            w0 = W[wb].to(fx.Float32)
            w1 = W[wb + fx.Int32(1)].to(fx.Float32)
            w2 = W[wb + fx.Int32(2)].to(fx.Float32)
            w3 = W[wb + fx.Int32(3)].to(fx.Float32)

            # Fast seed for prior 3 valid tokens before m0:
            # Check if the 3 tokens immediately preceding m0 exist and are valid (common case).
            # Always exact even with arbitrary pos < 0 padding by walking back from m0 - 1.
            def _seed_step(ri, st):
                # Walk i = 0..m0-1? No: handle exact fast path for unpadded m0-3..m0-1,
                # falling back to scanning backward from m0-1 only if a pos < 0 is hit.
                st0 = fx.Float32(st[0])
                st1 = fx.Float32(st[1])
                st2 = fx.Float32(st[2])
                idx = fx.Int32(ri)
                valid = POS[idx] >= fx.Int32(0)
                xv = X[idx * C + c].to(fx.Float32)
                return [valid.select(st1, st0), valid.select(st2, st1), valid.select(xv, st2)]

            s0 = STATE[c].to(fx.Float32)
            s1 = STATE[C + c].to(fx.Float32)
            s2 = STATE[fx.Int32(2) * C + c].to(fx.Float32)

            # Exact fast path: if m0 >= 3 and pos[m0-3..m0-1] >= 0, read directly (3 loads!).
            p_ok = _scf_if_i1(
                m0 >= fx.Int32(3),
                lambda: (
                    (POS[m0 - fx.Int32(1)] >= fx.Int32(0))
                    & (POS[m0 - fx.Int32(2)] >= fx.Int32(0))
                    & (POS[m0 - fx.Int32(3)] >= fx.Int32(0))
                ),
                lambda: fx.Boolean(False),
            )
            s0, s1, s2 = _scf_if_3f32(
                p_ok,
                lambda: [
                    X[(m0 - fx.Int32(3)) * C + c].to(fx.Float32),
                    X[(m0 - fx.Int32(2)) * C + c].to(fx.Float32),
                    X[(m0 - fx.Int32(1)) * C + c].to(fx.Float32),
                ],
                lambda: [
                    fx.Float32(v)
                    for v in _scf_for_iter(fx.Int32(0), m0, fx.Int32(1), [s0, s1, s2], _seed_step)
                ],
            )

            def _step(m, st):
                st0 = fx.Float32(st[0])
                st1 = fx.Float32(st[1])
                st2 = fx.Float32(st[2])
                valid = POS[m] >= fx.Int32(0)
                xv = X[m * C + c].to(fx.Float32)
                conv = st0 * w0 + st1 * w1 + st2 * w2 + xv * w3
                Y[m * C + c] = valid.select(_silu(conv), fx.Float32(0.0)).to(elem_ty)
                return [
                    valid.select(st1, st0),
                    valid.select(st2, st1),
                    valid.select(xv, st2),
                ]

            _scf_for_iter(m0, m1, fx.Int32(1), [s0, s1, s2], _step)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        gy = (M + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
        _kernel(X, W, STATE, POS, Y, M, C).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pi, pb, fx.Int32(1024), fx.Int32(11264), fx.Stream(None))

    return launch, sample_args


def make_dory2_conv1d_k4_commit_launcher(dtype_str: str = "bf16"):
    """Updates rolling STATE[3, C] from the last 3 valid (pos >= 0) tokens of X[M, C]."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(X: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer, M: fx.Int32, C: fx.Int32):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < C:
            s0 = STATE[c].to(fx.Float32)
            s1 = STATE[C + c].to(fx.Float32)
            s2 = STATE[fx.Int32(2) * C + c].to(fx.Float32)

            def _scan(m, st):
                st0 = fx.Float32(st[0])
                st1 = fx.Float32(st[1])
                st2 = fx.Float32(st[2])
                valid = POS[m] >= fx.Int32(0)
                xv = X[m * C + c].to(fx.Float32)
                return [valid.select(st1, st0), valid.select(st2, st1), valid.select(xv, st2)]

            p_ok = _scf_if_i1(
                M >= fx.Int32(3),
                lambda: (
                    (POS[M - fx.Int32(1)] >= fx.Int32(0))
                    & (POS[M - fx.Int32(2)] >= fx.Int32(0))
                    & (POS[M - fx.Int32(3)] >= fx.Int32(0))
                ),
                lambda: fx.Boolean(False),
            )
            s0, s1, s2 = _scf_if_3f32(
                p_ok,
                lambda: [
                    X[(M - fx.Int32(3)) * C + c].to(fx.Float32),
                    X[(M - fx.Int32(2)) * C + c].to(fx.Float32),
                    X[(M - fx.Int32(1)) * C + c].to(fx.Float32),
                ],
                lambda: [
                    fx.Float32(v)
                    for v in _scf_for_iter(fx.Int32(0), M, fx.Int32(1), [s0, s1, s2], _scan)
                ],
            )

            STATE[c] = s0.to(elem_ty)
            STATE[C + c] = s1.to(elem_ty)
            STATE[fx.Int32(2) * C + c] = s2.to(elem_ty)

    @flyc.jit
    def launch(
        X: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer,
        M: fx.Int32, C: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(X, STATE, POS, M, C).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pi, fx.Int32(1024), fx.Int32(11264), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2. Grouped Gated RMSNorm (FP32 accum, BufferCopy128b, supports G=32/384/...)
# ---------------------------------------------------------------------------

def make_dory2_gated_rmsnorm_launcher(dtype_str: str = "bf16"):
    """Grouped gated RMSNorm:
      gate_first=1: y = (x * silu(z)) * inv_rms * w
      gate_first=0: y = x * inv_rms * w * silu(z)
    X, Z, Y: [M, D] BF16; W: [D] BF16; G divides D, G % 8 == 0.
    Fast paths (zero re-reads):
      - G == 32: 4 lanes/group, 8 groups/wave32 (100% SIMD utilization, shfl_xor 2 & 1).
      - G <= 512: 1 wave32 per (m, group), register-cached BufferCopy128b (covers G=384).
      - G > 512: dynamic 2-pass fallback loop.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    waves_per_cta = 4
    block_size = waves_per_cta * 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        X: fx.Pointer, Z: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, G: fx.Int32, eps: fx.Float32, gate_first: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n_grp = D // G
        tot_grp = M * n_grp
        zero_f = fx.Float32(0.0)
        gf = gate_first != fx.Int32(0)
        inv_g = fx.Float32(1.0) / G.to(fx.Float32)

        g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
        x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
        z_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Z, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
        w_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(D, 1))), fx.make_layout(8, 1))
        y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))

        if G == fx.Int32(32):
            # 8 groups per wave32, 4 lanes per group (each lane holds 8 BF16 = 128b).
            gid = fx.block_idx.x * fx.Int32(waves_per_cta * 8) + warp * fx.Int32(8) + (lane // fx.Int32(4))
            sub_l = lane & fx.Int32(3)
            if gid < tot_grp:
                m = gid // n_grp
                grp = gid - m * n_grp
                w_vidx = grp * fx.Int32(4) + sub_l
                vidx = (m * D) // fx.Int32(8) + w_vidx
                xf = _lv8_bf16(g_atom, x_g, vidx).to(fx.Float32)
                zf = _lv8_bf16(g_atom, z_g, vidx).to(fx.Float32)
                wf = _lv8_bf16(g_atom, w_g, w_vidx).to(fx.Float32)
                sz = [_silu(zf[e]) for e in range_constexpr(8)]
                val = [gf.select(xf[e] * sz[e], xf[e]) for e in range_constexpr(8)]
                ss = zero_f
                for e in range_constexpr(8):
                    ss = ss + val[e] * val[e]
                ss = ss + _shfl_xor_f32(ss, 2)
                ss = ss + _shfl_xor_f32(ss, 1)
                inv_rms = fmath.rsqrt(ss * fx.Float32(1.0 / 32.0) + eps)
                ov = fx.Vector.from_elements(
                    [xf[e] * sz[e] * inv_rms * wf[e] for e in range_constexpr(8)],
                    fx.Float32,
                ).to(elem_ty)
                _sv8_bf16(g_atom, ov, y_g, vidx)
        else:
            gid = fx.block_idx.x * fx.Int32(waves_per_cta) + warp
            if gid < tot_grp:
                m = gid // n_grp
                grp = gid - m * n_grp
                g_off_d = grp * G
                row_off_d = m * D + g_off_d
                n_v8 = G // fx.Int32(8)
                base_v8 = row_off_d // fx.Int32(8)
                w_base_v8 = g_off_d // fx.Int32(8)

                if n_v8 <= fx.Int32(64):
                    has0 = lane < n_v8
                    has1 = (lane + fx.Int32(32)) < n_v8
                    z_b8 = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, elem_ty)
                    xv0, zv0 = _scf_if_f32_v8_pair(
                        has0,
                        lambda: (_lv8_bf16(g_atom, x_g, base_v8 + lane), _lv8_bf16(g_atom, z_g, base_v8 + lane)),
                        lambda: (z_b8, z_b8),
                    )
                    xv1, zv1 = _scf_if_f32_v8_pair(
                        has1,
                        lambda: (
                            _lv8_bf16(g_atom, x_g, base_v8 + lane + fx.Int32(32)),
                            _lv8_bf16(g_atom, z_g, base_v8 + lane + fx.Int32(32)),
                        ),
                        lambda: (z_b8, z_b8),
                    )

                    x0f = xv0.to(fx.Float32)
                    z0f = zv0.to(fx.Float32)
                    x1f = xv1.to(fx.Float32)
                    z1f = zv1.to(fx.Float32)
                    sz0 = [_silu(z0f[e]) for e in range_constexpr(8)]
                    sz1 = [_silu(z1f[e]) for e in range_constexpr(8)]
                    val0 = [gf.select(x0f[e] * sz0[e], x0f[e]) for e in range_constexpr(8)]
                    val1 = [gf.select(x1f[e] * sz1[e], x1f[e]) for e in range_constexpr(8)]

                    ss = zero_f
                    if has0:
                        for e in range_constexpr(8):
                            ss = ss + val0[e] * val0[e]
                    if has1:
                        for e in range_constexpr(8):
                            ss = ss + val1[e] * val1[e]
                    inv_rms = fmath.rsqrt(_wave_sum_f32(ss) * inv_g + eps)

                    if has0:
                        wv0 = _lv8_bf16(g_atom, w_g, w_base_v8 + lane).to(fx.Float32)
                        o0 = fx.Vector.from_elements(
                            [x0f[e] * sz0[e] * inv_rms * wv0[e] for e in range_constexpr(8)],
                            fx.Float32,
                        ).to(elem_ty)
                        _sv8_bf16(g_atom, o0, y_g, base_v8 + lane)
                    if has1:
                        wv1 = _lv8_bf16(g_atom, w_g, w_base_v8 + lane + fx.Int32(32)).to(fx.Float32)
                        o1 = fx.Vector.from_elements(
                            [x1f[e] * sz1[e] * inv_rms * wv1[e] for e in range_constexpr(8)],
                            fx.Float32,
                        ).to(elem_ty)
                        _sv8_bf16(g_atom, o1, y_g, base_v8 + lane + fx.Int32(32))
                else:
                    def _sum_step(i, acc):
                        xv = _lv8_bf16(g_atom, x_g, base_v8 + i).to(fx.Float32)
                        zv = _lv8_bf16(g_atom, z_g, base_v8 + i).to(fx.Float32)
                        s_cur = fx.Float32(acc[0])
                        for e in range_constexpr(8):
                            ve = gf.select(xv[e] * _silu(zv[e]), xv[e])
                            s_cur = s_cur + ve * ve
                        return [s_cur]

                    ss = fx.Float32(_scf_for_iter(lane, n_v8, fx.Int32(32), [zero_f], _sum_step)[0])
                    inv_rms = fmath.rsqrt(_wave_sum_f32(ss) * inv_g + eps)

                    def _out_step(i, _):
                        xv = _lv8_bf16(g_atom, x_g, base_v8 + i).to(fx.Float32)
                        zv = _lv8_bf16(g_atom, z_g, base_v8 + i).to(fx.Float32)
                        wv = _lv8_bf16(g_atom, w_g, w_base_v8 + i).to(fx.Float32)
                        ov = fx.Vector.from_elements(
                            [xv[e] * _silu(zv[e]) * inv_rms * wv[e] for e in range_constexpr(8)],
                            fx.Float32,
                        ).to(elem_ty)
                        _sv8_bf16(g_atom, ov, y_g, base_v8 + i)
                        return []

                    _scf_for_iter(lane, n_v8, fx.Int32(32), [], _out_step)

    @flyc.jit
    def launch(
        X: fx.Pointer, Z: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, G: fx.Int32, eps: fx.Float32, gate_first: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        tot_grp = M * (D // G)
        grp_per_cta = (G == fx.Int32(32)).select(fx.Int32(waves_per_cta * 8), fx.Int32(waves_per_cta))
        gx = (tot_grp + grp_per_cta - fx.Int32(1)) // grp_per_cta
        _kernel(X, Z, W, Y, M, D, G, eps, gate_first).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, fx.Int32(1), fx.Int32(3072), fx.Int32(384), fx.Float32(1e-5), fx.Int32(1), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3. Squared ReLU: y = relu(x)^2 (BF16, vectorized 128b + scalar tail)
# ---------------------------------------------------------------------------

def make_relu2_launcher(dtype_str: str = "bf16"):
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(X: fx.Pointer, Y: fx.Pointer, N: fx.Int32):
        n_v8 = N // fx.Int32(8)
        idx8 = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if idx8 < n_v8:
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(N, 1))), fx.make_layout(8, 1))
            y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(N, 1))), fx.make_layout(8, 1))
            xf = _lv8_bf16(g_atom, x_g, idx8).to(fx.Float32)
            yf = fx.Vector.from_elements(
                [fx.max(xf[e], fx.Float32(0.0)) * fx.max(xf[e], fx.Float32(0.0)) for e in range_constexpr(8)],
                fx.Float32,
            ).to(elem_ty)
            _sv8_bf16(g_atom, yf, y_g, idx8)
        if fx.block_idx.x == fx.Int32(0):
            tail_i = n_v8 * fx.Int32(8) + fx.thread_idx.x
            if tail_i < N:
                r = fx.max(X[tail_i].to(fx.Float32), fx.Float32(0.0))
                Y[tail_i] = (r * r).to(elem_ty)

    @flyc.jit
    def launch(X: fx.Pointer, Y: fx.Pointer, N: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        n_v8 = (N + fx.Int32(7)) // fx.Int32(8)
        gx = (n_v8 + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(X, Y, N).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, fx.Int32(12288), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 4. Fused loop-conditioning / seam / state-update BF16 ops (Dory2 looped block)
# ---------------------------------------------------------------------------

def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def make_dory2_adaln_launcher(dtype_str: str = "bf16"):
    """Fused Dory2RMSNorm + AdaLN affine:
      normed = (x * rsqrt(mean(x^2) + eps)).to(bf16) * w
      y = normed * scale + beta
    Matches Dory2RMSNorm + Dory2LoopConditioning / Dory2LoopSeam.entry.
    One 128-thread CTA (4 waves) per row; register-cached single pass for D=3072.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    waves = 4
    block_size = waves * 32

    @fx.struct
    class AdaLnShared:
        wsum: fx.Array[fx.Float32, waves, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        X: fx.Pointer, W: fx.Pointer, SCALE: fx.Pointer, BETA: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, eps: fx.Float32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if row < M:
            n_v8 = D // fx.Int32(8)
            row_v8 = row * n_v8
            inv_d = fx.Float32(1.0) / D.to(fx.Float32)
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            w_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            s_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(SCALE, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            b_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(BETA, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            smem = fx.SharedAllocator().allocate(AdaLnShared).peek()
            ws = smem.wsum
            zero_f = fx.Float32(0.0)

            def _reduce(local_ss, ws_p):
                w_tot = _wave_sum_f32(local_ss)
                if lane == fx.Int32(0):
                    ws_p[warp] = w_tot
                _wg_barrier()
                tot = ws_p[0] + ws_p[1] + ws_p[2] + ws_p[3]
                return fmath.rsqrt(tot * inv_d + eps)

            if n_v8 == fx.Int32(384):
                # Dory2 hidden_size=3072: exact 3 vec8/thread single-pass register-cached.
                i0 = tid
                i1 = tid + fx.Int32(128)
                i2 = tid + fx.Int32(256)
                x0 = _lv8_bf16(g_atom, x_g, row_v8 + i0)
                x1 = _lv8_bf16(g_atom, x_g, row_v8 + i1)
                x2 = _lv8_bf16(g_atom, x_g, row_v8 + i2)
                x0f = x0.to(fx.Float32)
                x1f = x1.to(fx.Float32)
                x2f = x2.to(fx.Float32)
                ss = zero_f
                for e in range_constexpr(8):
                    ss = ss + x0f[e] * x0f[e] + x1f[e] * x1f[e] + x2f[e] * x2f[e]
                inv_rms = _reduce(ss, ws)
                for idx, xf in ((i0, x0f), (i1, x1f), (i2, x2f)):
                    wf = _lv8_bf16(g_atom, w_g, idx).to(fx.Float32)
                    sf = _lv8_bf16(g_atom, s_g, idx).to(fx.Float32)
                    bf = _lv8_bf16(g_atom, b_g, idx).to(fx.Float32)
                    ov = fx.Vector.from_elements(
                        [((xf[e] * inv_rms).to(elem_ty).to(fx.Float32) * wf[e]).to(elem_ty).to(fx.Float32) * sf[e] + bf[e]
                         for e in range_constexpr(8)],
                        fx.Float32,
                    ).to(elem_ty)
                    _sv8_bf16(g_atom, ov, y_g, row_v8 + idx)
            else:
                def _sum_step(i, acc):
                    xf = _lv8_bf16(g_atom, x_g, row_v8 + i).to(fx.Float32)
                    sc = fx.Float32(acc[0])
                    for e in range_constexpr(8):
                        sc = sc + xf[e] * xf[e]
                    return [sc]

                ss = fx.Float32(_scf_for_iter(tid, n_v8, fx.Int32(block_size), [zero_f], _sum_step)[0])
                inv_rms = _reduce(ss, ws)

                def _out_step(i, _):
                    xf = _lv8_bf16(g_atom, x_g, row_v8 + i).to(fx.Float32)
                    wf = _lv8_bf16(g_atom, w_g, i).to(fx.Float32)
                    sf = _lv8_bf16(g_atom, s_g, i).to(fx.Float32)
                    bf = _lv8_bf16(g_atom, b_g, i).to(fx.Float32)
                    ov = fx.Vector.from_elements(
                        [((xf[e] * inv_rms).to(elem_ty).to(fx.Float32) * wf[e]).to(elem_ty).to(fx.Float32) * sf[e] + bf[e]
                         for e in range_constexpr(8)],
                        fx.Float32,
                    ).to(elem_ty)
                    _sv8_bf16(g_atom, ov, y_g, row_v8 + i)
                    return []

                _scf_for_iter(tid, n_v8, fx.Int32(block_size), [], _out_step)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, SCALE: fx.Pointer, BETA: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, eps: fx.Float32, stream: fx.Stream = fx.Stream(None),
    ):
        _kernel(X, W, SCALE, BETA, Y, M, D, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, fx.Int32(1), fx.Int32(3072), fx.Float32(1e-5), fx.Stream(None))

    return launch, sample_args


def make_dory2_res_gate_launcher(dtype_str: str = "bf16"):
    """Fused broadcast-gated residual: Y[m, d] = X[m, d] + H[m, d] * G[d]. (D % 8 == 0)."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(X: fx.Pointer, H: fx.Pointer, G: fx.Pointer, Y: fx.Pointer, M: fx.Int32, D: fx.Int32):
        n_v8 = D // fx.Int32(8)
        tot_v8 = M * n_v8
        idx8 = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if idx8 < tot_v8:
            d8 = idx8 % n_v8
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            h_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(H, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            gd_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(G, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            xf = _lv8_bf16(g_atom, x_g, idx8).to(fx.Float32)
            hf = _lv8_bf16(g_atom, h_g, idx8).to(fx.Float32)
            gf = _lv8_bf16(g_atom, gd_g, d8).to(fx.Float32)
            ov = fx.Vector.from_elements([xf[e] + hf[e] * gf[e] for e in range_constexpr(8)], fx.Float32).to(elem_ty)
            _sv8_bf16(g_atom, ov, y_g, idx8)

    @flyc.jit
    def launch(
        X: fx.Pointer, H: fx.Pointer, G: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        tot_v8 = M * (D // fx.Int32(8))
        gx = (tot_v8 + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(X, H, G, Y, M, D).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, fx.Int32(1), fx.Int32(3072), fx.Stream(None))

    return launch, sample_args


def make_dory2_mul_vec_launcher(dtype_str: str = "bf16"):
    """Broadcast row multiply: Y[m, d] = X[m, d] * G[d]. (D % 8 == 0)."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(X: fx.Pointer, G: fx.Pointer, Y: fx.Pointer, M: fx.Int32, D: fx.Int32):
        n_v8 = D // fx.Int32(8)
        tot_v8 = M * n_v8
        idx8 = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if idx8 < tot_v8:
            d8 = idx8 % n_v8
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            gd_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(G, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            xf = _lv8_bf16(g_atom, x_g, idx8).to(fx.Float32)
            gf = _lv8_bf16(g_atom, gd_g, d8).to(fx.Float32)
            ov = fx.Vector.from_elements([xf[e] * gf[e] for e in range_constexpr(8)], fx.Float32).to(elem_ty)
            _sv8_bf16(g_atom, ov, y_g, idx8)

    @flyc.jit
    def launch(
        X: fx.Pointer, G: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        tot_v8 = M * (D // fx.Int32(8))
        gx = (tot_v8 + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(X, G, Y, M, D).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, fx.Int32(1), fx.Int32(256), fx.Stream(None))

    return launch, sample_args


def make_dory2_state_exit_launcher(dtype_str: str = "bf16"):
    """Fused Dory2StateUpdate + Dory2LoopSeam.exit:
      step = exit_gate[d] * sigmoid(proj_out[m, d] + proj_bias[d]) * base_alpha[d]
      Y[m, d] = state[m, d] + step * (x[m, d] - state[m, d])
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        STATE: fx.Pointer, X: fx.Pointer, PROJ: fx.Pointer,
        BIAS: fx.Pointer, ALPHA: fx.Pointer, EXIT_G: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32,
    ):
        n_v8 = D // fx.Int32(8)
        tot_v8 = M * n_v8
        idx8 = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if idx8 < tot_v8:
            d8 = idx8 % n_v8
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            s_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(STATE, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            p_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(PROJ, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            b_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(BIAS, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            a_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(ALPHA, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            eg_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(EXIT_G, fx.make_layout(D, 1))), fx.make_layout(8, 1))
            y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * D, 1))), fx.make_layout(8, 1))
            sf = _lv8_bf16(g_atom, s_g, idx8).to(fx.Float32)
            xf = _lv8_bf16(g_atom, x_g, idx8).to(fx.Float32)
            pf = _lv8_bf16(g_atom, p_g, idx8).to(fx.Float32)
            bf = _lv8_bf16(g_atom, b_g, d8).to(fx.Float32)
            af = _lv8_bf16(g_atom, a_g, d8).to(fx.Float32)
            ef = _lv8_bf16(g_atom, eg_g, d8).to(fx.Float32)
            ov = fx.Vector.from_elements(
                [sf[e] + (ef[e] * _fast_sigmoid(pf[e] + bf[e]) * af[e]) * (xf[e] - sf[e])
                 for e in range_constexpr(8)],
                fx.Float32,
            ).to(elem_ty)
            _sv8_bf16(g_atom, ov, y_g, idx8)

    @flyc.jit
    def launch(
        STATE: fx.Pointer, X: fx.Pointer, PROJ: fx.Pointer,
        BIAS: fx.Pointer, ALPHA: fx.Pointer, EXIT_G: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, D: fx.Int32, stream: fx.Stream = fx.Stream(None),
    ):
        tot_v8 = M * (D // fx.Int32(8))
        gx = (tot_v8 + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(STATE, X, PROJ, BIAS, ALPHA, EXIT_G, Y, M, D).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pb, fx.Int32(1), fx.Int32(3072), fx.Stream(None))

    return launch, sample_args


def make_dory2_adaln_adapter_launcher(dtype_str: str = "bf16", cache_mod: int = 2):
    """Single-launch fused Dory2RMSNorm + AdaLN + gated low-rank adapter + residual (M=1, D=3072, R=256):
      ao = ((x * rsqrt(mean(x^2)+eps)).to(bf16) * w_norm).to(bf16) * scale + beta
      mg = (ao @ w_down^T).to(bf16) * ad_gate
      y  = ao + (mg.to(bf16) @ w_up^T)
    1 CTA/CU (grid_ctas <= min(num_cu, 64)), block=512 (16 wave32s/CU):
      - Phase 0: tid < 384 loads 1 vec8 each (384 * 8 = 3072 exact) into LDS ao_s[3072] (6 KB).
      - Phase 1: 4 waves (128 threads) per row x 4 rows/CTA; 3 vec8s/thread (ILP=3) -> MG_BUF[256].
      - Agent-scope race-free generation barrier across grid_ctas.
      - Phase 2: 1 wave32 per output row (1024 waves total on 64 CUs -> 3 exact rows/wave, ILP=3).
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    waves = 16
    block_size = waves * 32
    D = 3072
    R = 256
    d_v8 = D // 8   # 384
    r_v8 = R // 8   # 32
    inv_d = 1.0 / float(D)

    @fx.struct
    class AdapterShared:
        ao: fx.Array[fx.BFloat16, D, 16]
        mg: fx.Array[fx.BFloat16, R, 16]
        wsum: fx.Array[fx.Float32, waves, 16]
        gen: fx.Array[fx.Int32, 1, 16]

    def _scf_if_void(cond, fn):
        if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
        with ir.InsertionPoint(if_op.then_block):
            fn()
            scf.yield_([])

    def _scf_if_else_void(cond, then_fn, else_fn):
        if_op = scf.IfOp(cond.ir_value(), [], has_else=True)
        with ir.InsertionPoint(if_op.then_block):
            then_fn()
            scf.yield_([])
        with ir.InsertionPoint(if_op.else_block):
            else_fn()
            scf.yield_([])

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        X: fx.Pointer, W_NORM: fx.Pointer, SCALE: fx.Pointer, BETA: fx.Pointer,
        W_DOWN: fx.Pointer, AD_GATE: fx.Pointer, W_UP: fx.Pointer, Y: fx.Pointer,
        BAR_CNT: fx.Pointer, BAR_GEN: fx.Pointer, MG_BUF: fx.Pointer,
        eps: fx.Float32, grid_ctas: fx.Int32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        zero = fx.Int32(0)
        one = fx.Int32(1)
        zero_f = fx.Float32(0.0)

        smem = fx.SharedAllocator().allocate(AdapterShared).peek()
        ao_s = smem.ao
        mg_s = smem.mg
        ws_s = smem.wsum
        gen_s = smem.gen

        g0 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
        gw = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 16)
        x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(D, 1))), fx.make_layout(8, 1))
        wn_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W_NORM, fx.make_layout(D, 1))), fx.make_layout(8, 1))
        sc_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(SCALE, fx.make_layout(D, 1))), fx.make_layout(8, 1))
        be_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(BETA, fx.make_layout(D, 1))), fx.make_layout(8, 1))
        wd_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W_DOWN, fx.make_layout(R * D, 1))), fx.make_layout(8, 1))
        wu_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W_UP, fx.make_layout(D * R, 1))), fx.make_layout(8, 1))

        # Phase 0: Dory2RMSNorm + AdaLN into LDS ao_s[3072] (384 threads x 1 vec8 exact)
        def _ld_gen():
            g = fx.Int32(fllvm.generic_load(
                BAR_GEN, dtype=fx.Int32,
                memory_order=fllvm.AtomicOrdering.Acquire,
                syncscope="agent",
            ))
            gen_s[zero] = g

        _scf_if_void(tid == zero, _ld_gen)

        active0 = tid < fx.Int32(d_v8)
        x0_init = fx.Vector.from_elements([zero_f for _ in range_constexpr(8)], fx.Float32)
        if_a0 = scf.IfOp(
            active0.ir_value(),
            [ir.VectorType.get([8], ir.F32Type.get()), ir.F32Type.get()],
            has_else=True,
        )
        with ir.InsertionPoint(if_a0.then_block):
            xf = _lv8_bf16(g0, x_g, tid).to(fx.Float32)
            s = zero_f
            for e in range_constexpr(8):
                s = s + xf[e] * xf[e]
            scf.yield_([xf.ir_value(), s.ir_value()])
        with ir.InsertionPoint(if_a0.else_block):
            scf.yield_([x0_init.ir_value(), zero_f.ir_value()])
        x0f = fx.Vector(if_a0.results[0])
        w_tot = _wave_sum_f32(fx.Float32(if_a0.results[1]))
        _scf_if_void(lane == zero, lambda: ws_s.__setitem__(warp, w_tot))
        _wg_barrier()
        tot_ss = zero_f
        for ww in range_constexpr(12):  # 384 / 32 = 12 active waves; waves 12..15 are 0
            tot_ss = tot_ss + ws_s[fx.Int32(ww)]
        inv_rms = fmath.rsqrt(tot_ss * fx.Float32(inv_d) + eps)

        def _store_ao0():
            wn0 = _lv8_bf16(g0, wn_g, tid).to(fx.Float32)
            sc0 = _lv8_bf16(g0, sc_g, tid).to(fx.Float32)
            be0 = _lv8_bf16(g0, be_g, tid).to(fx.Float32)
            base0 = tid * fx.Int32(8)
            for e in range_constexpr(8):
                v = ((x0f[e] * inv_rms).to(elem_ty).to(fx.Float32) * wn0[e]).to(elem_ty).to(fx.Float32) * sc0[e] + be0[e]
                ao_s[base0 + fx.Int32(e)] = v.to(elem_ty)

        _scf_if_void(active0, _store_ao0)
        _wg_barrier()

        # Phase 1: down_proj [256, 3072] @ ao + mul_vec(ad_gate) -> MG_BUF
        # 4 waves (128 threads) per row x 4 rows simultaneously per CTA; 3 vec8s/thread (ILP=3).
        sub_id = tid // fx.Int32(128)       # 0..3
        sub_tid = tid % fx.Int32(128)       # 0..127
        sub_wave = sub_tid // fx.Int32(32)  # 0..3
        step_r = grid_ctas * fx.Int32(4)
        r_start = bid * fx.Int32(4)

        ao_reg = [
            ao_s[(fx.Int32(c * 128) + sub_tid) * fx.Int32(8) + fx.Int32(e)].to(fx.Float32)
            for c in range_constexpr(3)
            for e in range_constexpr(8)
        ]

        loop_r = scf.ForOp(r_start.ir_value(), fx.Int32(R).ir_value(), step_r.ir_value(), [])
        with ir.InsertionPoint(loop_r.body):
            r_blk = fx.Int32(loop_r.induction_variable)
            r = r_blk + sub_id

            def _do_row():
                w_row_v8 = r * fx.Int32(d_v8)
                # Issue all 3 128-bit loads back-to-back before FMAs (ILP=3).
                w0 = _lv8_bf16(gw, wd_g, w_row_v8 + sub_tid)
                w1 = _lv8_bf16(gw, wd_g, w_row_v8 + sub_tid + fx.Int32(128))
                w2 = _lv8_bf16(gw, wd_g, w_row_v8 + sub_tid + fx.Int32(256))
                w0f = w0.to(fx.Float32)
                w1f = w1.to(fx.Float32)
                w2f = w2.to(fx.Float32)
                a = zero_f
                for e in range_constexpr(8):
                    a = a + w0f[e] * ao_reg[e] + w1f[e] * ao_reg[8 + e] + w2f[e] * ao_reg[16 + e]
                return a

            if_r = scf.IfOp((r < fx.Int32(R)).ir_value(), [ir.F32Type.get()], has_else=True)
            with ir.InsertionPoint(if_r.then_block):
                scf.yield_([_do_row().ir_value()])
            with ir.InsertionPoint(if_r.else_block):
                scf.yield_([zero_f.ir_value()])
            wsum_r = _wave_sum_f32(fx.Float32(if_r.results[0]))
            _scf_if_void(lane == zero, lambda: ws_s.__setitem__(sub_id * fx.Int32(4) + sub_wave, wsum_r))
            _wg_barrier()

            def _store_mg():
                sb = sub_id * fx.Int32(4)
                s_tot = (ws_s[sb] + ws_s[sb + one] + ws_s[sb + fx.Int32(2)] + ws_s[sb + fx.Int32(3)]).to(elem_ty).to(fx.Float32)
                MG_BUF[r] = (s_tot * AD_GATE[r].to(fx.Float32)).to(elem_ty)

            _scf_if_void((sub_tid == zero) & (r < fx.Int32(R)), _store_mg)
            _wg_barrier()
            scf.yield_([])

        # Agent-scope race-free generation barrier across all grid_ctas CTAs.
        def _grid_barrier():
            my_gen = gen_s[zero]
            fllvm.memory_fence(syncscope="agent", ordering=fllvm.AtomicOrdering.Release)
            old = fx.Int32(fllvm.atomic_add(
                BAR_CNT, one, syncscope="agent", ordering=fllvm.AtomicOrdering.AcqRel,
            ))

            def _last_cta():
                fllvm.generic_store(
                    BAR_CNT, zero,
                    memory_order=fllvm.AtomicOrdering.Monotonic, syncscope="agent",
                )
                fllvm.generic_store(
                    BAR_GEN, my_gen + one,
                    memory_order=fllvm.AtomicOrdering.Release, syncscope="agent",
                )

            def _wait_cta():
                while_op = scf.WhileOp([], [])
                before = while_op.before.blocks.append()
                after = while_op.after.blocks.append()
                with ir.InsertionPoint(before):
                    cur = fx.Int32(fllvm.generic_load(
                        BAR_GEN, dtype=fx.Int32,
                        memory_order=fllvm.AtomicOrdering.Acquire,
                        syncscope="agent",
                    ))
                    scf.condition((cur == my_gen).ir_value(), [])
                with ir.InsertionPoint(after):
                    scf.yield_([])

            _scf_if_else_void(old == (grid_ctas - one), _last_cta, _wait_cta)

        _scf_if_void(tid == zero, _grid_barrier)
        _wg_barrier()

        # Phase 2: load MG_BUF[256] (bypass L1 via agent Monotonic load)
        #          up_proj [3072, 256] @ mg + ao_s -> Y[3072]
        # 1 wave32 per output row; on 64 CUs (1024 waves) unroll all 3 rows with ILP=3.
        def _ld_mg():
            mg_s[tid] = fllvm.generic_load(
                MG_BUF + tid, dtype=elem_ty,
                memory_order=fllvm.AtomicOrdering.Monotonic,
                syncscope="agent",
            )

        _scf_if_void(tid < fx.Int32(R), _ld_mg)
        _wg_barrier()

        mg_base = lane * fx.Int32(8)
        mg_reg = [mg_s[mg_base + fx.Int32(e)].to(fx.Float32) for e in range_constexpr(8)]
        wave_id = bid * fx.Int32(waves) + warp
        total_waves = grid_ctas * fx.Int32(waves)

        def _up_fast64():
            r0 = wave_id
            r1 = wave_id + fx.Int32(1024)
            r2 = wave_id + fx.Int32(2048)
            wu0 = _lv8_bf16(gw, wu_g, r0 * fx.Int32(r_v8) + lane)
            wu1 = _lv8_bf16(gw, wu_g, r1 * fx.Int32(r_v8) + lane)
            wu2 = _lv8_bf16(gw, wu_g, r2 * fx.Int32(r_v8) + lane)
            for rr, wuv in ((r0, wu0), (r1, wu1), (r2, wu2)):
                wf = wuv.to(fx.Float32)
                acc = zero_f
                for e in range_constexpr(8):
                    acc = acc + wf[e] * mg_reg[e]
                tot = _wave_sum_f32(acc)
                _scf_if_void(lane == zero, lambda r_cur=rr, t_cur=tot: Y.__setitem__(r_cur, (t_cur + ao_s[r_cur].to(fx.Float32)).to(elem_ty)))

        def _up_generic():
            loop_o = scf.ForOp(wave_id.ir_value(), fx.Int32(D).ir_value(), total_waves.ir_value(), [])
            with ir.InsertionPoint(loop_o.body):
                out_r = fx.Int32(loop_o.induction_variable)
                wu = _lv8_bf16(gw, wu_g, out_r * fx.Int32(r_v8) + lane).to(fx.Float32)
                acc = zero_f
                for e in range_constexpr(8):
                    acc = acc + wu[e] * mg_reg[e]
                tot = _wave_sum_f32(acc)
                _scf_if_void(lane == zero, lambda: Y.__setitem__(out_r, (tot + ao_s[out_r].to(fx.Float32)).to(elem_ty)))
                scf.yield_([])

        _scf_if_else_void(grid_ctas == fx.Int32(64), _up_fast64, _up_generic)

    @flyc.jit
    def launch(
        X: fx.Pointer, W_NORM: fx.Pointer, SCALE: fx.Pointer, BETA: fx.Pointer,
        W_DOWN: fx.Pointer, AD_GATE: fx.Pointer, W_UP: fx.Pointer, Y: fx.Pointer,
        BAR_CNT: fx.Pointer, BAR_GEN: fx.Pointer, MG_BUF: fx.Pointer,
        eps: fx.Float32, grid_ctas: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _kernel(
            X, W_NORM, SCALE, BETA, W_DOWN, AD_GATE, W_UP, Y,
            BAR_CNT, BAR_GEN, MG_BUF, eps, grid_ctas,
        ).launch(
            grid=(fx.max(grid_ctas, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pb, pb, pb, pb, pb, pb, pb,
            pi, pi, pb, fx.Float32(1e-5), fx.Int32(64), fx.Stream(None),
        )

    return launch, sample_args


def make_relu2_rwht_quant_a8_launcher(dtype_str: str = "bf16"):
    """Fused 1-pass register-resident relu(x)^2 -> optional RWHT-128 -> INT8x4 + FP32 scale.
    Specialized for K=12288 (Dory2 MLP intermediate_size), 16 warps (512 threads), 6 chunks/warp:
      - Eliminates separate relu2 HBM read+write AND the 2nd global pass of act_rwht_quant_a8_pt
        (since K=12288 > _LDS_PT_MAX_K=6144 previously forced 2 global reads + 2 FWHTs!).
      - Drops total HBM traffic for relu2+quant at M=2048 from 226.4 MB/layer -> 75.5 MB/layer (3.0x less).
    """
    assert dtype_str == "bf16"
    from linear_i4_w4a8 import _fmix32_sign_flip, _fwht128_wave32, _quant_i8_elem, _pack_4_i8

    warps_per_cta = 16
    block_size = warps_per_cta * 32
    K = 12288
    chunks_per_warp = (K // 128) // warps_per_cta  # 96 / 16 = 6 exact
    row_w4 = K // 4  # 3072
    BlockMax = fx.coop.BlockReduce[fx.Float32, block_size]

    @fx.struct
    class Relu2QShared:
        red_f: BlockMax.SharedStorage

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        M: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(Relu2QShared).peek()
        if m < M:
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            # Streaming cache_mod=3 on X avoids polluting L2 with up_proj's 50 MB buffer.
            atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(3), 16)
            zero_f = fx.Float32(0.0)
            do_rot = rot_block == fx.Int32(128)
            regs = []
            amax_l = zero_f
            for ci in range_constexpr(chunks_per_warp):
                c_idx = warp + fx.Int32(ci * warps_per_cta)
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                r = fx.make_rmem_tensor(4, fx.BFloat16)
                fx.copy(atom64, fx.slice(x_d, (None, m * fx.Int32(row_w4) + c_idx * fx.Int32(32) + lane)), r)
                xv = fx.memref_load_vec(r)
                vals = []
                for e in range_constexpr(4):
                    vf = fx.max(xv[e].to(fx.Float32), zero_f)
                    vals.append((vf * vf).to(fx.BFloat16).to(fx.Float32))
                v0, v1, v2, v3 = vals[0], vals[1], vals[2], vals[3]
                if_rot = scf.IfOp(
                    do_rot.ir_value(),
                    [ir.F32Type.get()] * 4,
                    has_else=True,
                )
                with ir.InsertionPoint(if_rot.then_block):
                    rv0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    rv1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    rv2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    rv3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    rv0, rv1, rv2, rv3 = _fwht128_wave32(rv0, rv1, rv2, rv3, lane)
                    scf.yield_([rv0.ir_value(), rv1.ir_value(), rv2.ir_value(), rv3.ir_value()])
                with ir.InsertionPoint(if_rot.else_block):
                    scf.yield_([v0.ir_value(), v1.ir_value(), v2.ir_value(), v3.ir_value()])
                r0 = fx.Float32(if_rot.results[0])
                r1 = fx.Float32(if_rot.results[1])
                r2 = fx.Float32(if_rot.results[2])
                r3 = fx.Float32(if_rot.results[3])
                regs.append((r0, r1, r2, r3))
                la = fx.max(fx.max(fmath.absf(r0), fmath.absf(r1)), fx.max(fmath.absf(r2), fmath.absf(r3)))
                amax_l = fx.max(amax_l, la)

            amax = BlockMax(amax_l, fx.ReductionOp.MAX, storage=smem.red_f)
            scale = amax * fx.Float32(1.0 / 127.0)
            inv_scale = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
            if tid == fx.Int32(0):
                XS[m] = scale

            for ci in range_constexpr(chunks_per_warp):
                c_idx = warp + fx.Int32(ci * warps_per_cta)
                r0, r1, r2, r3 = regs[ci]
                q0 = _quant_i8_elem(r0, inv_scale)
                q1 = _quant_i8_elem(r1, inv_scale)
                q2 = _quant_i8_elem(r2, inv_scale)
                q3 = _quant_i8_elem(r3, inv_scale)
                XQ[m * fx.Int32(row_w4) + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)

    @flyc.jit
    def launch(
        X: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        M: fx.Int32, rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _kernel(X, XQ, XS, M, rot_block, rot_seed).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (pb, pi, pf, fx.Int32(1), fx.Int32(128), fx.Int32(1337), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 10. Fused [v, k, q] K=4 causal depthwise conv1d + SiLU (128-bit vectorized)
# ---------------------------------------------------------------------------

def _scf_if_3v8(cond, then_fn, else_fn):
    v8b = ir.VectorType.get([8], ir.BF16Type.get())
    if_op = scf.IfOp(cond.ir_value(), [v8b, v8b, v8b], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        vals = then_fn()
        scf.yield_([v.ir_value() for v in vals])
    with ir.InsertionPoint(if_op.else_block):
        vals = else_fn()
        scf.yield_([v.ir_value() for v in vals])
    return [fx.Vector(if_op.results[i]) for i in range(3)]


def _scf_if_void_op(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value())
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _load_w_k4_v8(g_atom, w_g, g_idx):
    # W[C, 1, 4] BF16 -> 4 contiguous 128-bit loads for 8 channels (32 BF16).
    wvs = [_lv8_bf16(g_atom, w_g, g_idx * fx.Int32(4) + fx.Int32(k)) for k in range_constexpr(4)]
    w0, w1, w2, w3 = [], [], [], []
    for k in range_constexpr(4):
        wf = wvs[k].to(fx.Float32)
        w0.append(wf[0]); w1.append(wf[1]); w2.append(wf[2]); w3.append(wf[3])
        w0.append(wf[4]); w1.append(wf[5]); w2.append(wf[6]); w3.append(wf[7])
    return w0, w1, w2, w3


def _dispatch_vkq_seg(g, cv_g, ck_g, cq_g, v_fn, k_fn, q_fn):
    if_v = scf.IfOp((g < cv_g).ir_value(), [], has_else=True)
    with ir.InsertionPoint(if_v.then_block):
        v_fn(g)
        scf.yield_([])
    with ir.InsertionPoint(if_v.else_block):
        g_k = g - cv_g
        if_k = scf.IfOp((g_k < ck_g).ir_value(), [], has_else=True)
        with ir.InsertionPoint(if_k.then_block):
            k_fn(g_k)
            scf.yield_([])
        with ir.InsertionPoint(if_k.else_block):
            g_q = g_k - ck_g
            _scf_if_void_op(g_q < cq_g, lambda: q_fn(g_q))
            scf.yield_([])
        scf.yield_([])


def make_dory2_conv1d_silu_k4_vkq_dec_launcher(dtype_str: str = "bf16"):
    """Fused [v, k, q] K=4 conv1d + SiLU decode kernel (M = 1..15).

    block=32 (1 wave/CTA -> 44 CTAs for Dory2 11264 ch / 8). Each lane owns 8 contiguous
    channels; all lanes in a wave belong uniformly to V, K, or Q (zero divergence).
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer, W: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        YV: fx.Pointer, YK: fx.Pointer, YQ: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
    ):
        g = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        cv_g = CV // fx.Int32(8)
        ck_g = CK // fx.Int32(8)
        cq_g = CQ // fx.Int32(8)
        tot_g = cv_g + ck_g + cq_g
        if g < tot_g:
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            w_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout((CV + CK + CQ) * fx.Int32(4), 1))), fx.make_layout(8, 1))
            w0, w1, w2, w3 = _load_w_k4_v8(g_atom, w_g, g)
            zero_f = fx.Float32(0.0)

            def _do_seg(X, ST, Y, g_loc, C_LOC):
                g_dim = C_LOC // fx.Int32(8)
                x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))
                st_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(ST, fx.make_layout(fx.Int32(3) * C_LOC, 1))), fx.make_layout(8, 1))
                y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))
                s0 = _lv8_bf16(g_atom, st_g, g_loc)
                s1 = _lv8_bf16(g_atom, st_g, g_dim + g_loc)
                s2 = _lv8_bf16(g_atom, st_g, fx.Int32(2) * g_dim + g_loc)

                def _step(m, st):
                    st0, st1, st2 = fx.Vector(st[0]), fx.Vector(st[1]), fx.Vector(st[2])
                    valid = POS[m] >= fx.Int32(0)
                    xv = _lv8_bf16(g_atom, x_g, m * g_dim + g_loc)
                    f0, f1, f2, fx_ = st0.to(fx.Float32), st1.to(fx.Float32), st2.to(fx.Float32), xv.to(fx.Float32)
                    yv = fx.Vector.from_elements(
                        [valid.select(_silu(f0[e] * w0[e] + f1[e] * w1[e] + f2[e] * w2[e] + fx_[e] * w3[e]), zero_f) for e in range_constexpr(8)],
                        fx.Float32,
                    ).to(elem_ty)
                    _sv8_bf16(g_atom, yv, y_g, m * g_dim + g_loc)
                    return [
                        fx.Vector.from_elements([valid.select(st1[e], st0[e]) for e in range_constexpr(8)], elem_ty),
                        fx.Vector.from_elements([valid.select(st2[e], st1[e]) for e in range_constexpr(8)], elem_ty),
                        fx.Vector.from_elements([valid.select(xv[e], st2[e]) for e in range_constexpr(8)], elem_ty),
                    ]

                so = _scf_for_iter(fx.Int32(0), M, fx.Int32(1), [s0, s1, s2], _step)
                _sv8_bf16(g_atom, fx.Vector(so[0]), st_g, g_loc)
                _sv8_bf16(g_atom, fx.Vector(so[1]), st_g, g_dim + g_loc)
                _sv8_bf16(g_atom, fx.Vector(so[2]), st_g, fx.Int32(2) * g_dim + g_loc)

            _dispatch_vkq_seg(
                g, cv_g, ck_g, cq_g,
                lambda gl: _do_seg(V, SV, YV, gl, CV),
                lambda gl: _do_seg(K, SK, YK, gl, CK),
                lambda gl: _do_seg(Q, SQ, YQ, gl, CQ),
            )

    @flyc.jit
    def launch(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer, W: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        YV: fx.Pointer, YK: fx.Pointer, YQ: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        tot_g = (CV + CK + CQ) // fx.Int32(8)
        gx = (tot_g + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(V, K, Q, W, SV, SK, SQ, POS, YV, YK, YQ, M, CV, CK, CQ).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pb, pi, pb, pb, pb,
                fx.Int32(1), fx.Int32(9216), fx.Int32(1536), fx.Int32(512), fx.Stream(None))

    return launch, sample_args


def make_dory2_conv1d_silu_k4_vkq_pf_launcher(dtype_str: str = "bf16", tile_m: int = 32):
    """Fused [v, k, q] 2D-parallel K=4 conv1d + SiLU prefill kernel (STATE read-only).

    block=128 (4 waves/CTA -> 11 CTAs x ceil(M/tile_m) = 704 CTAs at M=2048, 11.0 waves).
    100% 128-bit BufferCopy128b on X, Y, ST, and W; wave-uniform V/K/Q dispatch.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 128

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer, W: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        YV: fx.Pointer, YK: fx.Pointer, YQ: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
    ):
        g = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        m0 = fx.block_idx.y * fx.Int32(tile_m)
        cv_g = CV // fx.Int32(8)
        ck_g = CK // fx.Int32(8)
        cq_g = CQ // fx.Int32(8)
        tot_g = cv_g + ck_g + cq_g
        if g < tot_g and m0 < M:
            m1 = fx.min(m0 + fx.Int32(tile_m), M)
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            w_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout((CV + CK + CQ) * fx.Int32(4), 1))), fx.make_layout(8, 1))
            w0, w1, w2, w3 = _load_w_k4_v8(g_atom, w_g, g)
            zero_f = fx.Float32(0.0)

            p_ok = _scf_if_i1(
                m0 >= fx.Int32(3),
                lambda: (
                    (POS[m0 - fx.Int32(1)] >= fx.Int32(0))
                    & (POS[m0 - fx.Int32(2)] >= fx.Int32(0))
                    & (POS[m0 - fx.Int32(3)] >= fx.Int32(0))
                ),
                lambda: fx.Boolean(False),
            )

            def _do_seg(X, ST, Y, g_loc, C_LOC):
                g_dim = C_LOC // fx.Int32(8)
                x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))
                st_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(ST, fx.make_layout(fx.Int32(3) * C_LOC, 1))), fx.make_layout(8, 1))
                y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))

                def _seed_slow():
                    st0_i = _lv8_bf16(g_atom, st_g, g_loc)
                    st1_i = _lv8_bf16(g_atom, st_g, g_dim + g_loc)
                    st2_i = _lv8_bf16(g_atom, st_g, fx.Int32(2) * g_dim + g_loc)
                    def _scan(ri, st):
                        a, b, c = fx.Vector(st[0]), fx.Vector(st[1]), fx.Vector(st[2])
                        valid = POS[ri] >= fx.Int32(0)
                        xv = _lv8_bf16(g_atom, x_g, ri * g_dim + g_loc)
                        return [
                            fx.Vector.from_elements([valid.select(b[e], a[e]) for e in range_constexpr(8)], elem_ty),
                            fx.Vector.from_elements([valid.select(c[e], b[e]) for e in range_constexpr(8)], elem_ty),
                            fx.Vector.from_elements([valid.select(xv[e], c[e]) for e in range_constexpr(8)], elem_ty),
                        ]
                    return [fx.Vector(v) for v in _scf_for_iter(fx.Int32(0), m0, fx.Int32(1), [st0_i, st1_i, st2_i], _scan)]

                s0, s1, s2 = _scf_if_3v8(
                    p_ok,
                    lambda: [
                        _lv8_bf16(g_atom, x_g, (m0 - fx.Int32(3)) * g_dim + g_loc),
                        _lv8_bf16(g_atom, x_g, (m0 - fx.Int32(2)) * g_dim + g_loc),
                        _lv8_bf16(g_atom, x_g, (m0 - fx.Int32(1)) * g_dim + g_loc),
                    ],
                    _seed_slow,
                )

                def _step(m, st):
                    st0, st1, st2 = fx.Vector(st[0]), fx.Vector(st[1]), fx.Vector(st[2])
                    valid = POS[m] >= fx.Int32(0)
                    xv = _lv8_bf16(g_atom, x_g, m * g_dim + g_loc)
                    f0, f1, f2, fx_ = st0.to(fx.Float32), st1.to(fx.Float32), st2.to(fx.Float32), xv.to(fx.Float32)
                    yv = fx.Vector.from_elements(
                        [valid.select(_silu(f0[e] * w0[e] + f1[e] * w1[e] + f2[e] * w2[e] + fx_[e] * w3[e]), zero_f) for e in range_constexpr(8)],
                        fx.Float32,
                    ).to(elem_ty)
                    _sv8_bf16(g_atom, yv, y_g, m * g_dim + g_loc)
                    return [
                        fx.Vector.from_elements([valid.select(st1[e], st0[e]) for e in range_constexpr(8)], elem_ty),
                        fx.Vector.from_elements([valid.select(st2[e], st1[e]) for e in range_constexpr(8)], elem_ty),
                        fx.Vector.from_elements([valid.select(xv[e], st2[e]) for e in range_constexpr(8)], elem_ty),
                    ]

                _scf_for_iter(m0, m1, fx.Int32(1), [s0, s1, s2], _step)

            _dispatch_vkq_seg(
                g, cv_g, ck_g, cq_g,
                lambda gl: _do_seg(V, SV, YV, gl, CV),
                lambda gl: _do_seg(K, SK, YK, gl, CK),
                lambda gl: _do_seg(Q, SQ, YQ, gl, CQ),
            )

    @flyc.jit
    def launch(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer, W: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        YV: fx.Pointer, YK: fx.Pointer, YQ: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        tot_g = (CV + CK + CQ) // fx.Int32(8)
        gx = (tot_g + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        gy = (M + fx.Int32(tile_m - 1)) // fx.Int32(tile_m)
        _kernel(V, K, Q, W, SV, SK, SQ, POS, YV, YK, YQ, M, CV, CK, CQ).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pb, pi, pb, pb, pb,
                fx.Int32(2048), fx.Int32(9216), fx.Int32(1536), fx.Int32(512), fx.Stream(None))

    return launch, sample_args


def make_dory2_conv1d_k4_vkq_commit_launcher(dtype_str: str = "bf16"):
    """Fused [v, k, q] K=4 conv1d rolling STATE commit (block=32, 44 CTAs, 128-bit)."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
    ):
        g = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        cv_g = CV // fx.Int32(8)
        ck_g = CK // fx.Int32(8)
        cq_g = CQ // fx.Int32(8)
        tot_g = cv_g + ck_g + cq_g
        if g < tot_g:
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            p_ok = _scf_if_i1(
                M >= fx.Int32(3),
                lambda: (
                    (POS[M - fx.Int32(1)] >= fx.Int32(0))
                    & (POS[M - fx.Int32(2)] >= fx.Int32(0))
                    & (POS[M - fx.Int32(3)] >= fx.Int32(0))
                ),
                lambda: fx.Boolean(False),
            )

            def _do_seg(X, ST, g_loc, C_LOC):
                g_dim = C_LOC // fx.Int32(8)
                x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))
                st_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(ST, fx.make_layout(fx.Int32(3) * C_LOC, 1))), fx.make_layout(8, 1))

                def _scan_slow():
                    s0_i = _lv8_bf16(g_atom, st_g, g_loc)
                    s1_i = _lv8_bf16(g_atom, st_g, g_dim + g_loc)
                    s2_i = _lv8_bf16(g_atom, st_g, fx.Int32(2) * g_dim + g_loc)
                    def _scan(m, st):
                        a, b, c = fx.Vector(st[0]), fx.Vector(st[1]), fx.Vector(st[2])
                        valid = POS[m] >= fx.Int32(0)
                        xv = _lv8_bf16(g_atom, x_g, m * g_dim + g_loc)
                        return [
                            fx.Vector.from_elements([valid.select(b[e], a[e]) for e in range_constexpr(8)], elem_ty),
                            fx.Vector.from_elements([valid.select(c[e], b[e]) for e in range_constexpr(8)], elem_ty),
                            fx.Vector.from_elements([valid.select(xv[e], c[e]) for e in range_constexpr(8)], elem_ty),
                        ]
                    return [fx.Vector(v) for v in _scf_for_iter(fx.Int32(0), M, fx.Int32(1), [s0_i, s1_i, s2_i], _scan)]

                s0, s1, s2 = _scf_if_3v8(
                    p_ok,
                    lambda: [
                        _lv8_bf16(g_atom, x_g, (M - fx.Int32(3)) * g_dim + g_loc),
                        _lv8_bf16(g_atom, x_g, (M - fx.Int32(2)) * g_dim + g_loc),
                        _lv8_bf16(g_atom, x_g, (M - fx.Int32(1)) * g_dim + g_loc),
                    ],
                    _scan_slow,
                )
                _sv8_bf16(g_atom, s0, st_g, g_loc)
                _sv8_bf16(g_atom, s1, st_g, g_dim + g_loc)
                _sv8_bf16(g_atom, s2, st_g, fx.Int32(2) * g_dim + g_loc)

            _dispatch_vkq_seg(
                g, cv_g, ck_g, cq_g,
                lambda gl: _do_seg(V, SV, gl, CV),
                lambda gl: _do_seg(K, SK, gl, CK),
                lambda gl: _do_seg(Q, SQ, gl, CQ),
            )

    @flyc.jit
    def launch(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        tot_g = (CV + CK + CQ) // fx.Int32(8)
        gx = (tot_g + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(V, K, Q, SV, SK, SQ, POS, M, CV, CK, CQ).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, pi,
                fx.Int32(2048), fx.Int32(9216), fx.Int32(1536), fx.Int32(512), fx.Stream(None))

    return launch, sample_args


def make_dory2_conv1d_silu_k4_vkq_snap_launcher(dtype_str: str = "bf16"):
    """Fused [v, k, q] K=4 conv1d + SiLU decode kernel with per-token BF16 state snapshots.

    Writes post-token rolling state [3, C] for every token m < SNAP_TOKS into:
      CONV_SNAP[(m * N_SLOTS + SLOT) * SLOT_ELEMS + seg_off + row * C + ch]
    so speculative rejection rollback is a single contiguous D2D memcpy across all layers.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _kernel(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer, W: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        CONV_SNAP: fx.Pointer,
        YV: fx.Pointer, YK: fx.Pointer, YQ: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
        N_SLOTS: fx.Int32, SLOT: fx.Int32, SNAP_TOKS: fx.Int32,
        CK_OFF: fx.Int32, CQ_OFF: fx.Int32, SLOT_ELEMS: fx.Int32,
    ):
        g = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        cv_g = CV // fx.Int32(8)
        ck_g = CK // fx.Int32(8)
        cq_g = CQ // fx.Int32(8)
        tot_g = cv_g + ck_g + cq_g
        if g < tot_g:
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            w_g = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout((CV + CK + CQ) * fx.Int32(4), 1))),
                fx.make_layout(8, 1),
            )
            snap_g = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(CONV_SNAP, fx.make_layout(SNAP_TOKS * N_SLOTS * SLOT_ELEMS, 1))),
                fx.make_layout(8, 1),
            )
            slot_e8 = SLOT_ELEMS // fx.Int32(8)
            w0, w1, w2, w3 = _load_w_k4_v8(g_atom, w_g, g)
            zero_f = fx.Float32(0.0)

            def _do_seg(X, ST, Y, g_loc, C_LOC, seg_off8):
                g_dim = C_LOC // fx.Int32(8)
                x_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))
                st_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(ST, fx.make_layout(fx.Int32(3) * C_LOC, 1))), fx.make_layout(8, 1))
                y_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * C_LOC, 1))), fx.make_layout(8, 1))
                s0 = _lv8_bf16(g_atom, st_g, g_loc)
                s1 = _lv8_bf16(g_atom, st_g, g_dim + g_loc)
                s2 = _lv8_bf16(g_atom, st_g, fx.Int32(2) * g_dim + g_loc)

                def _step(m, st):
                    st0, st1, st2 = fx.Vector(st[0]), fx.Vector(st[1]), fx.Vector(st[2])
                    valid = POS[m] >= fx.Int32(0)
                    xv = _lv8_bf16(g_atom, x_g, m * g_dim + g_loc)
                    f0, f1, f2, fx_ = st0.to(fx.Float32), st1.to(fx.Float32), st2.to(fx.Float32), xv.to(fx.Float32)
                    yv = fx.Vector.from_elements(
                        [valid.select(_silu(f0[e] * w0[e] + f1[e] * w1[e] + f2[e] * w2[e] + fx_[e] * w3[e]), zero_f) for e in range_constexpr(8)],
                        fx.Float32,
                    ).to(elem_ty)
                    _sv8_bf16(g_atom, yv, y_g, m * g_dim + g_loc)
                    n0 = fx.Vector.from_elements([valid.select(st1[e], st0[e]) for e in range_constexpr(8)], elem_ty)
                    n1 = fx.Vector.from_elements([valid.select(st2[e], st1[e]) for e in range_constexpr(8)], elem_ty)
                    n2 = fx.Vector.from_elements([valid.select(xv[e], st2[e]) for e in range_constexpr(8)], elem_ty)

                    def _wr_snap():
                        sb = (m * N_SLOTS + SLOT) * slot_e8 + seg_off8
                        _sv8_bf16(g_atom, n0, snap_g, sb + g_loc)
                        _sv8_bf16(g_atom, n1, snap_g, sb + g_dim + g_loc)
                        _sv8_bf16(g_atom, n2, snap_g, sb + fx.Int32(2) * g_dim + g_loc)

                    _scf_if_void_op(m < SNAP_TOKS, _wr_snap)
                    return [n0, n1, n2]

                so = _scf_for_iter(fx.Int32(0), M, fx.Int32(1), [s0, s1, s2], _step)
                _sv8_bf16(g_atom, fx.Vector(so[0]), st_g, g_loc)
                _sv8_bf16(g_atom, fx.Vector(so[1]), st_g, g_dim + g_loc)
                _sv8_bf16(g_atom, fx.Vector(so[2]), st_g, fx.Int32(2) * g_dim + g_loc)

            _dispatch_vkq_seg(
                g, cv_g, ck_g, cq_g,
                lambda gl: _do_seg(V, SV, YV, gl, CV, fx.Int32(0)),
                lambda gl: _do_seg(K, SK, YK, gl, CK, CK_OFF // fx.Int32(8)),
                lambda gl: _do_seg(Q, SQ, YQ, gl, CQ, CQ_OFF // fx.Int32(8)),
            )

    @flyc.jit
    def launch(
        V: fx.Pointer, K: fx.Pointer, Q: fx.Pointer, W: fx.Pointer,
        SV: fx.Pointer, SK: fx.Pointer, SQ: fx.Pointer, POS: fx.Pointer,
        CONV_SNAP: fx.Pointer,
        YV: fx.Pointer, YK: fx.Pointer, YQ: fx.Pointer,
        M: fx.Int32, CV: fx.Int32, CK: fx.Int32, CQ: fx.Int32,
        N_SLOTS: fx.Int32, SLOT: fx.Int32, SNAP_TOKS: fx.Int32,
        CK_OFF: fx.Int32, CQ_OFF: fx.Int32, SLOT_ELEMS: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        tot_g = (CV + CK + CQ) // fx.Int32(8)
        gx = (tot_g + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _kernel(
            V, K, Q, W, SV, SK, SQ, POS, CONV_SNAP, YV, YK, YQ,
            M, CV, CK, CQ, N_SLOTS, SLOT, SNAP_TOKS, CK_OFF, CQ_OFF, SLOT_ELEMS,
        ).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pb, pb, pb, pb, pb, pb, pi, pb, pb, pb, pb,
            fx.Int32(4), fx.Int32(9216), fx.Int32(1536), fx.Int32(512),
            fx.Int32(56), fx.Int32(0), fx.Int32(3),
            fx.Int32(27648), fx.Int32(32256), fx.Int32(33792),
            fx.Stream(None),
        )

    return launch, sample_args


def make_dory2_adapter_linear_wmma_launcher(
    dtype_str: str,
    epilogue: str,
    reg_m: int = 2,
    reg_n: int = 2,
    reg_k: int = 2,
    waves_m: int = 2,
    waves_n: int = 2,
    group_m: int = 8,
    a_k_pad: int = 8,
    b_k_pad: int = 8,
):
    """BF16 WMMA GEMM with a fused Dory2 loop-conditioning adapter epilogue.

    `epilogue == "mul_gate"`: C[m, n] = bf16(bf16(A @ B^T)[m, n] * G[n])
      (fuses `linear` + `dory2_mul_vec` for the down projection).
    `epilogue == "add_res"`:  C[m, n] = bf16(R[m, n] + bf16(A @ B^T)[m, n])
      (fuses `linear` + `add` for the up projection).

    Same tiling/LDS requirements as `linear_wmma`: M % BLOCK_M == 0,
    N % BLOCK_N == 0, K % (2 * BLOCK_K) == 0, K >= 2 * BLOCK_K.
    """
    from flydsl.expr.typing import Vector as Vec

    assert dtype_str == "bf16"
    assert epilogue in ("mul_gate", "add_res")
    WMMA_M, WMMA_N, WMMA_K, WAVE_SIZE = 16, 16, 16, 32
    BLOCK_M = WMMA_M * reg_m * waves_m
    BLOCK_N = WMMA_N * reg_n * waves_n
    BLOCK_K = WMMA_K * reg_k
    NUM_WAVES = waves_m * waves_n
    THREADS_PER_BLOCK = NUM_WAVES * WAVE_SIZE
    elem_cls = fx.BFloat16
    load_vec = 128 // elem_cls.width
    thrs_k = BLOCK_K // load_vec
    thrs_m = THREADS_PER_BLOCK // thrs_k
    assert thrs_k * thrs_m == THREADS_PER_BLOCK
    assert BLOCK_M % thrs_m == 0 and BLOCK_N % thrs_m == 0
    assert reg_k >= 2 and reg_k % 2 == 0

    BLOCK_K_PAD_A = BLOCK_K + a_k_pad
    BLOCK_K_PAD_B = BLOCK_K + b_k_pad
    LDS_A_ELEMS = BLOCK_M * BLOCK_K_PAD_A
    LDS_B_ELEMS = BLOCK_N * BLOCK_K_PAD_B
    k_iters = BLOCK_K // WMMA_K
    acc_size = (BLOCK_M * BLOCK_N) // THREADS_PER_BLOCK

    @fx.struct
    class WmmaShared:
        a0: fx.Array[elem_cls, LDS_A_ELEMS, 16]
        b0: fx.Array[elem_cls, LDS_B_ELEMS, 16]
        a1: fx.Array[elem_cls, LDS_A_ELEMS, 16]
        b1: fx.Array[elem_cls, LDS_B_ELEMS, 16]

    @flyc.kernel(**({"known_block_size": [THREADS_PER_BLOCK, 1, 1]} if THREADS_PER_BLOCK > 256 else {}))
    def _wmma_gemm_kernel(
        arg_c: fx.Tensor,
        arg_a: fx.Tensor,
        arg_bt: fx.Tensor,
        arg_e: fx.Pointer,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        num_k_tiles: fx.Int32,
        tiled_mma: fx.TiledMma,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        pid = fx.block_idx.x

        gm_c = fx.Int32(group_m)
        effective_group_m = (grid_m < gm_c).select(grid_m, gm_c)
        num_pid_in_group = effective_group_m * grid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * effective_group_m
        pid_in_group = pid % num_pid_in_group
        bid_m = first_pid_m + (pid_in_group % effective_group_m)
        bid_n = pid_in_group // effective_group_m

        gA = fx.rocdl.make_buffer_tensor(arg_a)
        gB = fx.rocdl.make_buffer_tensor(arg_bt)
        gC = fx.rocdl.make_buffer_tensor(arg_c)
        M = grid_m * fx.Int32(BLOCK_M)
        N = grid_n * fx.Int32(BLOCK_N)
        # `mul_gate` broadcasts G[n] along M via a stride-0 2D view so the C copy layout applies directly.
        e_stride = (0, 1) if epilogue == "mul_gate" else (N, 1)
        gE = fx.rocdl.make_buffer_tensor(fx.make_view(arg_e, fx.make_layout((M, N), e_stride)))

        tA = fx.flat_divide(gA, fx.make_tile(BLOCK_M, BLOCK_K))[None, None, bid_m, None]
        tB = fx.flat_divide(gB, fx.make_tile(BLOCK_N, BLOCK_K))[None, None, bid_n, None]
        tC = fx.flat_divide(gC, fx.make_tile(BLOCK_M, BLOCK_N))[None, None, bid_m, bid_n]
        tE = fx.flat_divide(gE, fx.make_tile(BLOCK_M, BLOCK_N))[None, None, bid_m, bid_n]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_cls)
        uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), elem_cls)

        thr_mma = tiled_mma.thr_slice(tid)
        thr_g2s = tiled_copy_g2s.get_slice(tid)
        thr_s2r_A = fx.make_tiled_copy_A(uni_copy, tiled_mma).get_slice(tid)
        thr_s2r_B = fx.make_tiled_copy_B(uni_copy, tiled_mma).get_slice(tid)

        lds = fx.SharedAllocator().allocate(WmmaShared).peek()
        sA_stages = [
            fx.make_view(arr.ptr, fx.make_layout((BLOCK_M, BLOCK_K), (BLOCK_K_PAD_A, 1))) for arr in (lds.a0, lds.a1)
        ]
        sB_stages = [
            fx.make_view(arr.ptr, fx.make_layout((BLOCK_N, BLOCK_K), (BLOCK_K_PAD_B, 1))) for arr in (lds.b0, lds.b1)
        ]

        pA_g = thr_g2s.partition_S(tA)
        pB_g = thr_g2s.partition_S(tB)
        pA_s = [thr_g2s.partition_D(s) for s in sA_stages]
        pB_s = [thr_g2s.partition_D(s) for s in sB_stages]
        pA_s2r = [thr_s2r_A.partition_S(s) for s in sA_stages]
        pB_s2r = [thr_s2r_B.partition_S(s) for s in sB_stages]

        frag_copy_A = fx.make_fragment_like(pA_s[0][None, None, None])
        frag_copy_B = fx.make_fragment_like(pB_s[0][None, None, None])
        frag_A = thr_mma.make_fragment_A(sA_stages[0])
        frag_B = thr_mma.make_fragment_B(sB_stages[0])
        frag_C = thr_mma.make_fragment_C(tC)
        frag_A_retile = thr_s2r_A.retile(frag_A)
        frag_B_retile = thr_s2r_B.retile(frag_B)

        copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy(elem_cls.width), elem_cls)
        copy_epi = fx.make_copy_atom(fx.rocdl.BufferCopy(elem_cls.width, 2), elem_cls)
        thr_r2g_C = fx.make_tiled_copy_C(copy_out, tiled_mma).get_slice(tid)
        thr_r2g_E = fx.make_tiled_copy_C(copy_epi, tiled_mma).get_slice(tid)
        pC_g = thr_r2g_C.partition_S(tC)
        pE_g = thr_r2g_E.partition_S(tE)
        frag_C_out = fx.make_fragment_like(frag_C, elem_cls.ir_type)
        frag_E_out = fx.make_fragment_like(frag_C, elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)
        frag_E_retile = thr_r2g_E.retile(frag_E_out)

        def gmem_to_reg(k_tile):
            fx.copy(buf_copy, pA_g[None, None, None, k_tile], frag_copy_A)
            fx.copy(buf_copy, pB_g[None, None, None, k_tile], frag_copy_B)

        def reg_to_lds(stage):
            fx.copy(uni_copy, frag_copy_A, pA_s[stage][None, None, None])
            fx.copy(uni_copy, frag_copy_B, pB_s[stage][None, None, None])

        def mma_kloop(stage):
            for ki in fx.range_constexpr(k_iters):
                fx.copy(uni_copy, pB_s2r[stage][None, None, ki], frag_B_retile[None, None, ki])
                fx.copy(uni_copy, pA_s2r[stage][None, None, ki], frag_A_retile[None, None, ki])
                fx.gemm(tiled_mma, frag_C, frag_A[None, None, ki], frag_B[None, None, ki], frag_C)

        def compute_tile(stage, next_k_tile):
            if fx.const_expr(next_k_tile is not None):
                gmem_to_reg(next_k_tile)
            mma_kloop(stage)
            if fx.const_expr(next_k_tile is not None):
                reg_to_lds(stage ^ 1)
                fx.gpu.barrier()

        loop_end = (num_k_tiles - fx.Int32(2)) // fx.Int32(2)
        prefetch_epi = epilogue == "mul_gate"
        if fx.const_expr(prefetch_epi):
            # Long K-loop (down): overlap gate loads with MMA compute.
            fx.copy(copy_epi, pE_g, frag_E_retile)
        frag_C.fill(0)
        gmem_to_reg(fx.Int32(0))
        reg_to_lds(0)
        fx.gpu.barrier()

        for iv, state in fx.range(0, loop_end, 1, init=[frag_C.load()]):
            frag_C.store(state[0])
            k_base = iv * 2
            compute_tile(0, k_base + 1)
            compute_tile(1, k_base + 2)
            results = yield [frag_C.load()]
        frag_C.store(results)

        compute_tile(0, num_k_tiles - fx.Int32(1))
        compute_tile(1, None)
        if fx.const_expr(not prefetch_epi):
            # Short K-loop (up): load residual after MMA to avoid register pressure/spills.
            fx.copy(copy_epi, pE_g, frag_E_retile)

        acc_vec = Vec(frag_C.load())
        e_vec = Vec(frag_E_out.load())
        out_elems = (
            [(acc_vec[p].to(elem_cls).to(fx.Float32) * e_vec[p].to(fx.Float32)).to(elem_cls)
             for p in fx.range_constexpr(acc_size)]
            if epilogue == "mul_gate" else
            [(e_vec[p].to(fx.Float32) + acc_vec[p].to(elem_cls).to(fx.Float32)).to(elem_cls)
             for p in fx.range_constexpr(acc_size)]
        )
        frag_C_out.store(fx.Vector.from_elements(out_elems, elem_cls))
        fx.copy(copy_out, frag_C_retile, pC_g)

    @flyc.jit
    def launch_linear_wmma(
        X: fx.Pointer, W: fx.Pointer, E: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_cls, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((waves_m, waves_n, 1), (waves_n, 1, 0)))
        tiled_copy_g2s = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy128b(), elem_cls),
            fx.make_layout(
                ((thrs_k, thrs_m), (1, load_vec)),
                ((thrs_m * load_vec, 1), (1, thrs_m)),
            ),
            fx.make_tile(thrs_m, BLOCK_K),
        )
        arg_a_2d = fx.make_view(X, fx.make_layout((M, K), (K, 1)))
        arg_bt_2d = fx.make_view(W, fx.make_layout((N, K), (K, 1)))
        arg_c_2d = fx.make_view(Y, fx.make_layout((M, N), (N, 1)))
        grid_m = M // fx.Int32(BLOCK_M)
        grid_n = N // fx.Int32(BLOCK_N)
        num_k_tiles = K // fx.Int32(BLOCK_K)
        _wmma_gemm_kernel(
            arg_c_2d, arg_a_2d, arg_bt_2d, E, grid_m, grid_n, num_k_tiles, tiled_mma, tiled_copy_g2s
        ).launch(
            grid=(grid_m * grid_n, 1, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(elem_cls, None, assumed_align=16)
        pe = flyc.from_c_void_p(elem_cls, None, assumed_align=16)
        return (
            pb, pb, pe, pb,
            fx.Int32(128), fx.Int32(256), fx.Int32(256),
            fx.Stream(None),
        )

    return launch_linear_wmma, sample_args
