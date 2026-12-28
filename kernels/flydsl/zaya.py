"""AR-first support kernels for Zaya-style models.

Everything here is exposed through generic core ops:
  - affine_scale / residual_merge / rmsnorm_mixed (mixed-precision stream ops)
  - sdpa_kv (GQA attention over paged KV with device seq_len + chunk alignment)
  - cca_mix / cca_state (fused causal-conv + QK residual + L2 norm + partial RoPE)
  - zaya_router (fused small MLP router with optional cross-layer EDA state)
  - moe_gu / moe_down (top-1 expert MLP, BF16 and INT8 row-scaled weight variants)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath, rocdl, scf

_FMF_FAST = (
    arith.FastMathFlags.afn
    | arith.FastMathFlags.nnan
    | arith.FastMathFlags.ninf
    | arith.FastMathFlags.nsz
    | arith.FastMathFlags.contract
    | arith.FastMathFlags.reassoc
)


def _wg_barrier():
    """Workgroup-only LDS barrier (avoids global_inv scope:SCOPE_SE on gfx1201)."""
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _fast_exp2(x: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.exp2(x.ir_value(), fastmath=_FMF_FAST))


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))

from linear_i4_w4a8 import (
    _fmix32_sign_flip,
    _fwht128_wave32,
    _load_vec,
    _pack_4_i8,
    _quant_i8_elem,
)
from linear_i8_w8a8 import (
    _extract_i32x2,
    _scf_for_vecs,
    _wmma_iu8,
)

_LOG2E = 1.4426950408889634
_BF16_EPS = 0.0078125


def _silu(x):
    return x / (fx.Float32(1.0) + fmath.exp2((-x) * fx.Float32(_LOG2E)))

def _sdot4_i32(a: fx.Int32, b: fx.Int32, acc: fx.Int32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    return fx.Int32(rocdl.sdot4(i32_ty, a.ir_value(), b.ir_value(), acc.ir_value(), clamp=False).result)


def _dot_k32_i8(x0, x1, w0, w1, acc: fx.Int32) -> fx.Int32:
    a = acc
    for j in range_constexpr(4):
        a = _sdot4_i32(x0[j], w0[j], a)
    for j in range_constexpr(4):
        a = _sdot4_i32(x1[j], w1[j], a)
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


def _scf_for_f32(start: fx.Int32, stop: fx.Int32, step: fx.Int32, inits: list, body_fn):
    idx_ty = ir.IndexType.get()
    lb = arith.index_cast(idx_ty, start.ir_value())
    ub = arith.index_cast(idx_ty, stop.ir_value())
    st = arith.index_cast(idx_ty, step.ir_value())
    for_op = scf.ForOp(lb, ub, st, [v.ir_value() for v in inits])
    with ir.InsertionPoint(for_op.body):
        iv = fx.Int32(arith.index_cast(ir.IntegerType.get_signless(32), for_op.induction_variable))
        iter_args = [fx.Float32(arg) for arg in for_op.inner_iter_args]
        nxt = body_fn(iv, iter_args)
        scf.yield_([v.ir_value() for v in nxt])
    return [fx.Float32(res) for res in for_op.results]


def _load_i32_vec(copy_atom, div_tensor, idx):
    r = fx.make_rmem_tensor(4, fx.Int32)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)




def _gelu(x):
    inv_sqrt2 = fx.Float32(0.7071067811865476)
    half = fx.Float32(0.5)
    one = fx.Float32(1.0)
    return half * x * (one + fmath.erf(x * inv_sqrt2))


def _warp_sum(v):
    for d in (16, 8, 4, 2, 1):
        v = v + fx.shuffle_xor(v, d, width=32)
    return v


# ---------------------------------------------------------------------------
# Generic mixed-precision stream ops
# ---------------------------------------------------------------------------

def make_rmsnorm_mixed_launcher(dtype_str: str = "bf16"):
    """x: FP32 [rows, cols], w: BF16 [cols] -> y: BF16 [rows, cols].

    Matches the HF pattern ``norm(stream.to(weight.dtype))``: the FP32 input is
    rounded to BF16 before the RMS reduction/scale.
    """
    assert dtype_str == "bf16"
    block_size = 256

    @fx.struct
    class RmsMixedShared:
        red: fx.Array[fx.Float32, 256, 16]
        aux: fx.Array[fx.Float32, 2, 16]

    @flyc.kernel
    def _rmsnorm_mixed_kernel(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32, eps: fx.Float32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        if row < rows:
            smem = fx.SharedAllocator().allocate(RmsMixedShared).peek()
            base = row * cols
            partial = fx.Float32(0.0)
            for c in fx.range(tid, cols, block_size):
                xb = X[base + c].to(fx.BFloat16)
                xf = xb.to(fx.Float32)
                partial = partial + xf * xf
            smem.red[tid] = partial
            fx.gpu.barrier()
            if tid == 0:
                total = fx.Float32(0.0)
                for i in fx.range(0, block_size, 1):
                    total = total + smem.red[i]
                inv = fmath.rsqrt(total / cols.to(fx.Float32) + eps)
                smem.aux[0] = inv
            fx.gpu.barrier()
            inv = smem.aux[0]
            for c in fx.range(tid, cols, block_size):
                xb = X[base + c].to(fx.BFloat16)
                xf = xb.to(fx.Float32)
                normed = (xf * inv).to(fx.BFloat16).to(fx.Float32)
                wf = W[c].to(fx.Float32)
                Y[base + c] = (normed * wf).to(fx.BFloat16)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rmsnorm_mixed_kernel(X, W, Y, rows, cols, eps).launch(
            grid=(fx.max(rows, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(4), fx.Int32(2048), fx.Float32(1e-5),
            fx.Stream(None),
        )

    return launch, sample_args



def make_rmsnorm_mixed_quant_a8_launcher(dtype_str: str = "bf16", write_bf16: bool = False):
    """Fused FP32-stream RMSNorm-mixed + optional RWHT-128 + per-token INT8 quant.

    Matches `rmsnorm_mixed` bit-for-bit on the normalized BF16 values before feeding them
    into the existing activation-quant pipeline, avoiding the BF16 round-trip kernel.
    Outputs x_q [rows, cols/4] INT32 and x_scale [rows, 1] FP32; optionally also writes
    the normalized BF16 stream to Y [rows, cols].
    """
    assert dtype_str == "bf16"
    warps_per_cta = 8
    block_size = 256

    @fx.struct
    class RmsMixedQ8Shared:
        red: fx.Array[fx.Float32, 256, 16]
        aux: fx.Array[fx.Float32, 4, 16]
        x_lds: fx.Array[fx.Float32, 6144, 16]

    @flyc.kernel
    def _rmsnorm_mixed_q8_kernel(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32, eps: fx.Float32,
        rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if row < rows:
            smem = fx.SharedAllocator().allocate(RmsMixedQ8Shared).peek()
            x_lds = smem.x_lds
            base = row * cols
            partial = fx.Float32(0.0)
            for c in fx.range(tid, cols, block_size):
                xb = X[base + c].to(fx.BFloat16)
                xf = xb.to(fx.Float32)
                partial = partial + xf * xf
            smem.red[tid] = partial
            fx.gpu.barrier()
            if tid == 0:
                total = fx.Float32(0.0)
                for i in fx.range(0, block_size, 1):
                    total = total + smem.red[i]
                smem.aux[0] = fmath.rsqrt(total / cols.to(fx.Float32) + eps)
            fx.gpu.barrier()
            inv = smem.aux[0]

            chunks = cols // fx.Int32(128)
            row_w4 = cols // fx.Int32(4)
            amax_l = fx.Float32(0.0)
            for c_idx in fx.range(warp, chunks, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                x0 = (X[base + k_base].to(fx.BFloat16).to(fx.Float32) * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base].to(fx.Float32)
                x1 = (X[base + k_base + fx.Int32(1)].to(fx.BFloat16).to(fx.Float32) * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base + fx.Int32(1)].to(fx.Float32)
                x2 = (X[base + k_base + fx.Int32(2)].to(fx.BFloat16).to(fx.Float32) * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base + fx.Int32(2)].to(fx.Float32)
                x3 = (X[base + k_base + fx.Int32(3)].to(fx.BFloat16).to(fx.Float32) * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base + fx.Int32(3)].to(fx.Float32)
                v0 = x0.to(fx.BFloat16).to(fx.Float32)
                v1 = x1.to(fx.BFloat16).to(fx.Float32)
                v2 = x2.to(fx.BFloat16).to(fx.Float32)
                v3 = x3.to(fx.BFloat16).to(fx.Float32)
                if const_expr(write_bf16):
                    Y[base + k_base] = v0.to(fx.BFloat16)
                    Y[base + k_base + fx.Int32(1)] = v1.to(fx.BFloat16)
                    Y[base + k_base + fx.Int32(2)] = v2.to(fx.BFloat16)
                    Y[base + k_base + fx.Int32(3)] = v3.to(fx.BFloat16)
                if rot_block == fx.Int32(128):
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                vv = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                (x_lds.ptr + k_base).store(vv.ir_value())
                la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                amax_l = fx.max(amax_l, la)

            smem.red[tid] = amax_l
            fx.gpu.barrier()
            if tid == 0:
                amax = fx.Float32(0.0)
                for i in fx.range(0, block_size, 1):
                    amax = fx.max(amax, smem.red[i])
                scale = amax * fx.Float32(1.0 / 127.0)
                inv_scale = (amax > fx.Float32(0.0)).select(fx.Float32(127.0) / amax, fx.Float32(0.0))
                smem.aux[1] = inv_scale
                XS[row] = scale
            fx.gpu.barrier()
            inv_scale = smem.aux[1]

            for c_idx in fx.range(warp, chunks, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                q0 = _quant_i8_elem(vv[0], inv_scale)
                q1 = _quant_i8_elem(vv[1], inv_scale)
                q2 = _quant_i8_elem(vv[2], inv_scale)
                q3 = _quant_i8_elem(vv[3], inv_scale)
                XQ[row * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32, eps: fx.Float32,
        rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rmsnorm_mixed_q8_kernel(
            X, W, Y, XQ, XS, rows, cols, eps, rot_block, rot_seed,
        ).launch(grid=(fx.max(rows, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Float32), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32), p(fx.Float32),
            fx.Int32(1), fx.Int32(2048), fx.Float32(1e-5),
            fx.Int32(128), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args



def make_residual_rmsnorm_quant_a8_launcher(dtype_str: str = "bf16", write_bf16: bool = False):
    """Fused residual_merge -> FP32 residual + RMSNorm-mixed (+ optional BF16 stream) + A8 quant.

    Bit-exact with residual_merge followed by rmsnorm_mixed_quant_a8[_out]: the merged
    residual is written to RES_OUT and the BF16-rounded residual is staged in LDS for
    the normalization/quantization pass.
    """
    assert dtype_str == "bf16"
    warps_per_cta = 8
    block_size = 256

    def _merge_val(H, HS, HB, R, RS, RB, idx, c):
        hf = H[idx].to(fx.Float32)
        hb = HB[c].to(fx.Float32)
        hs = HS[c].to(fx.Float32)
        rf = R[idx]
        rb = RB[c].to(fx.Float32)
        rs = RS[c].to(fx.Float32)
        return (hf + hb) * hs + (rf + rb) * rs

    @fx.struct
    class ResRmsMixedQ8Shared:
        red: fx.Array[fx.Float32, 256, 16]
        aux: fx.Array[fx.Float32, 4, 16]
        x_lds: fx.Array[fx.Float32, 6144, 16]

    @flyc.kernel
    def _residual_rmsnorm_mixed_q8_kernel(
        H: fx.Pointer, HS: fx.Pointer, HB: fx.Pointer,
        R: fx.Pointer, RS: fx.Pointer, RB: fx.Pointer, W: fx.Pointer,
        RES_OUT: fx.Pointer, Y: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32, eps: fx.Float32,
        rot_block: fx.Int32, rot_seed: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if row < rows:
            smem = fx.SharedAllocator().allocate(ResRmsMixedQ8Shared).peek()
            x_lds = smem.x_lds
            base = row * cols
            partial = fx.Float32(0.0)
            for c in fx.range(tid, cols, block_size):
                idx = base + c
                val = _merge_val(H, HS, HB, R, RS, RB, idx, c)
                RES_OUT[idx] = val
                xb_f = val.to(fx.BFloat16).to(fx.Float32)
                x_lds.ptr[c] = xb_f
                partial = partial + xb_f * xb_f
            smem.red[tid] = partial
            fx.gpu.barrier()
            if tid == 0:
                total = fx.Float32(0.0)
                for i in fx.range(0, block_size, 1):
                    total = total + smem.red[i]
                smem.aux[0] = fmath.rsqrt(total / cols.to(fx.Float32) + eps)
            fx.gpu.barrier()
            inv = smem.aux[0]

            chunks = cols // fx.Int32(128)
            row_w4 = cols // fx.Int32(4)
            amax_l = fx.Float32(0.0)
            for c_idx in fx.range(warp, chunks, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                m0 = x_lds.ptr[k_base]
                m1 = x_lds.ptr[k_base + fx.Int32(1)]
                m2 = x_lds.ptr[k_base + fx.Int32(2)]
                m3 = x_lds.ptr[k_base + fx.Int32(3)]
                x0 = (m0 * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base].to(fx.Float32)
                x1 = (m1 * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base + fx.Int32(1)].to(fx.Float32)
                x2 = (m2 * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base + fx.Int32(2)].to(fx.Float32)
                x3 = (m3 * inv).to(fx.BFloat16).to(fx.Float32) * W[k_base + fx.Int32(3)].to(fx.Float32)
                v0 = x0.to(fx.BFloat16).to(fx.Float32)
                v1 = x1.to(fx.BFloat16).to(fx.Float32)
                v2 = x2.to(fx.BFloat16).to(fx.Float32)
                v3 = x3.to(fx.BFloat16).to(fx.Float32)
                if const_expr(write_bf16):
                    Y[base + k_base] = v0.to(fx.BFloat16)
                    Y[base + k_base + fx.Int32(1)] = v1.to(fx.BFloat16)
                    Y[base + k_base + fx.Int32(2)] = v2.to(fx.BFloat16)
                    Y[base + k_base + fx.Int32(3)] = v3.to(fx.BFloat16)
                if rot_block == fx.Int32(128):
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                vv = fx.Vector.from_elements([v0, v1, v2, v3], fx.Float32)
                (x_lds.ptr + k_base).store(vv.ir_value())
                la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)), fx.max(fmath.absf(v2), fmath.absf(v3)))
                amax_l = fx.max(amax_l, la)

            smem.red[tid] = amax_l
            fx.gpu.barrier()
            if tid == 0:
                amax = fx.Float32(0.0)
                for i in fx.range(0, block_size, 1):
                    amax = fx.max(amax, smem.red[i])
                scale = amax * fx.Float32(1.0 / 127.0)
                inv_scale = (amax > fx.Float32(0.0)).select(fx.Float32(127.0) / amax, fx.Float32(0.0))
                smem.aux[1] = inv_scale
                XS[row] = scale
            fx.gpu.barrier()
            inv_scale = smem.aux[1]

            for c_idx in fx.range(warp, chunks, warps_per_cta):
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                vv = (x_lds.ptr + k_base).load(fx.Float32x4)
                q0 = _quant_i8_elem(vv[0], inv_scale)
                q1 = _quant_i8_elem(vv[1], inv_scale)
                q2 = _quant_i8_elem(vv[2], inv_scale)
                q3 = _quant_i8_elem(vv[3], inv_scale)
                XQ[row * row_w4 + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)

    @flyc.jit
    def launch(
        H: fx.Pointer, HS: fx.Pointer, HB: fx.Pointer,
        R: fx.Pointer, RS: fx.Pointer, RB: fx.Pointer, W: fx.Pointer,
        RES_OUT: fx.Pointer, Y: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32, eps: fx.Float32,
        rot_block: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _residual_rmsnorm_mixed_q8_kernel(
            H, HS, HB, R, RS, RB, W, RES_OUT, Y, XQ, XS,
            rows, cols, eps, rot_block, rot_seed,
        ).launch(grid=(fx.max(rows, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.Float32), p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.Float32), p(fx.BFloat16), p(fx.Int32), p(fx.Float32),
            fx.Int32(1), fx.Int32(2048), fx.Float32(1e-5),
            fx.Int32(0), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args



def make_affine_scale_launcher(dtype_str: str = "bf16"):
    """y = (x + bias) * scale with BF16 input/params and FP32 output."""
    assert dtype_str == "bf16"
    block_size = 256

    @flyc.kernel
    def _affine_kernel(
        X: fx.Pointer, SCALE: fx.Pointer, BIAS: fx.Pointer, Y: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        if row < rows:
            for c in fx.range(tid, cols, block_size):
                idx = row * cols + c
                xf = X[idx].to(fx.Float32)
                bf = BIAS[c].to(fx.Float32)
                sf = SCALE[c].to(fx.Float32)
                Y[idx] = (xf + bf) * sf

    @flyc.jit
    def launch(
        X: fx.Pointer, SCALE: fx.Pointer, BIAS: fx.Pointer, Y: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _affine_kernel(X, SCALE, BIAS, Y, rows, cols).launch(
            grid=(fx.max(rows, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            fx.Int32(4), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args



def make_residual_merge_launcher(dtype_str: str = "bf16", out_bf16: bool = False):
    """out = (hidden + hbias)*hscale + (residual + rbias)*rscale in FP32."""
    assert dtype_str == "bf16"
    block_size = 256

    @flyc.kernel
    def _residual_merge_kernel(
        H: fx.Pointer, HS: fx.Pointer, HB: fx.Pointer,
        R: fx.Pointer, RS: fx.Pointer, RB: fx.Pointer, Y: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        if row < rows:
            for c in fx.range(tid, cols, block_size):
                idx = row * cols + c
                hf = H[idx].to(fx.Float32)
                hb = HB[c].to(fx.Float32)
                hs = HS[c].to(fx.Float32)
                rf = R[idx]
                rb = RB[c].to(fx.Float32)
                rs = RS[c].to(fx.Float32)
                val = (hf + hb) * hs + (rf + rb) * rs
                if out_bf16:
                    Y[idx] = val.to(fx.BFloat16)
                else:
                    Y[idx] = val

    @flyc.jit
    def launch(
        H: fx.Pointer, HS: fx.Pointer, HB: fx.Pointer,
        R: fx.Pointer, RS: fx.Pointer, RB: fx.Pointer, Y: fx.Pointer,
        rows: fx.Int32, cols: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _residual_merge_kernel(H, HS, HB, R, RS, RB, Y, rows, cols).launch(
            grid=(fx.max(rows, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        yty = fx.BFloat16 if out_bf16 else fx.Float32
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(yty, None, assumed_align=16),
            fx.Int32(4), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args



# ---------------------------------------------------------------------------
# GQA attention over paged BF16 KV with device seq_len and chunk alignment
# ---------------------------------------------------------------------------

def make_sdpa_kv_launcher(dtype_str: str = "bf16"):
    assert dtype_str == "bf16"

    @flyc.kernel
    def _sdpa_kv_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
    ):
        m = fx.block_idx.x
        hq = fx.block_idx.y
        lane = fx.thread_idx.x
        group = HQ // HKV
        hkv = hq // group
        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, fx.Int32(0)), KV_CAP)
        kv_start = fx.max(s_clamped - M, fx.Int32(0)) if causal != 0 else fx.Int32(0)
        q_abs = kv_start + m
        valid_kv = fx.min(q_abs + fx.Int32(1), s_clamped) if causal != 0 else s_clamped
        lo_kv = fx.Int32(0)
        if causal != 0:
            lo_kv = (sliding_w > fx.Int32(0)).select(
                fx.max(fx.Int32(0), q_abs - sliding_w + fx.Int32(1)), fx.Int32(0))

        ebits = 16
        atom_q = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        atom_kv = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        k_div = fx.logical_divide(k_t, fx.make_layout(4, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(4, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))
        q_vidx = (m * HQ + hq) * 32 + lane
        qv = fx.make_rmem_tensor(4, fx.BFloat16)
        fx.copy(atom_q, fx.slice(q_div, (None, q_vidx)), qv)
        qfv = fx.memref_load_vec(qv).to(fx.Float32)

        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)
        scale_l2 = scale * fx.Float32(_LOG2E)

        for j in fx.range(lo_kv, valid_kv, 1):
            kv_vidx = (j * HKV + hkv) * 32 + lane
            kv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom_kv, fx.slice(k_div, (None, kv_vidx)), kv)
            kfv = fx.memref_load_vec(kv).to(fx.Float32)
            dot = (qfv * kfv).reduce(ReductionOp.ADD)
            score = fx.coop.warp_sum(dot, width=32) * scale_l2
            vv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom_kv, fx.slice(v_div, (None, kv_vidx)), vv)
            vfv = fx.memref_load_vec(vv).to(fx.Float32)

            m_new = (score > m_prev).select(score, m_prev)
            alpha = fmath.exp2(m_prev - m_new)
            p = fmath.exp2(score - m_new)
            l_prev = l_prev * alpha + p
            m_prev = m_new
            o0 = o0 * alpha + p * vfv[0]
            o1 = o1 * alpha + p * vfv[1]
            o2 = o2 * alpha + p * vfv[2]
            o3 = o3 * alpha + p * vfv[3]

        inv_l = fx.Float32(1.0) / l_prev
        out_f = fx.Vector.from_elements([o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
        out_e = fx.make_rmem_tensor(4, fx.BFloat16)
        fx.memref_store_vec(out_f.to(fx.BFloat16), out_e)
        fx.copy(atom_q, out_e, fx.slice(y_div, (None, q_vidx)))

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _sdpa_kv_kernel(
            Q, K, V, SEQ_LEN, Y, M, KV_CAP, HQ, HKV, scale, causal, sliding_w
        ).launch(grid=(fx.max(M, fx.Int32(1)), HQ, 1), block=(32, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(1), fx.Int32(4096), fx.Int32(8), fx.Int32(2),
            fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args



def make_sdpa_kv_tree_launcher(dtype_str: str = "bf16"):
    """Tree-verify GQA attention over paged BF16 KV.

    Row m (a tree node) queries at absolute position qpos = prefix + TREE_DEPTH[m],
    where prefix = seq_len - M (block rows live in cache slots prefix .. prefix+M-1).
    Prefix keys attend causally (with optional sliding window at qpos); block keys j
    attend iff bit (j - prefix) is set in TREE_ANC[m] (ancestor mask incl. root/self).
    """
    assert dtype_str == "bf16"

    @flyc.kernel
    def _sdpa_kv_tree_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        TREE_DEPTH: fx.Pointer, TREE_ANC: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        sliding_w: fx.Int32,
    ):
        m = fx.block_idx.x
        hq = fx.block_idx.y
        lane = fx.thread_idx.x
        group = HQ // HKV
        hkv = hq // group
        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, fx.Int32(0)), KV_CAP)
        prefix = fx.max(s_clamped - M, fx.Int32(0))
        qpos = prefix + TREE_DEPTH[m]
        anc = TREE_ANC[m]
        lo_win = (sliding_w > fx.Int32(0)).select(
            fx.max(fx.Int32(0), qpos - sliding_w + fx.Int32(1)), fx.Int32(0))
        lo_kv = (sliding_w > fx.Int32(0)).select(fx.min(lo_win, prefix), fx.Int32(0))

        ebits = 16
        atom_q = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        atom_kv = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        k_div = fx.logical_divide(k_t, fx.make_layout(4, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(4, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))
        q_vidx = (m * HQ + hq) * 32 + lane
        qv = fx.make_rmem_tensor(4, fx.BFloat16)
        fx.copy(atom_q, fx.slice(q_div, (None, q_vidx)), qv)
        qfv = fx.memref_load_vec(qv).to(fx.Float32)

        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)
        scale_l2 = scale * fx.Float32(_LOG2E)

        for j in fx.range(lo_kv, s_clamped, 1):
            kv_vidx = (j * HKV + hkv) * 32 + lane
            kv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom_kv, fx.slice(k_div, (None, kv_vidx)), kv)
            kfv = fx.memref_load_vec(kv).to(fx.Float32)
            dot = (qfv * kfv).reduce(ReductionOp.ADD)
            score_raw = fx.coop.warp_sum(dot, width=32) * scale_l2
            is_prefix = j < prefix
            prefix_ok = (sliding_w == fx.Int32(0)) | ((j + sliding_w) > qpos)
            row = j - prefix
            row_safe = fx.max(row, fx.Int32(0))
            anc_ok = (((anc >> row_safe) & fx.Int32(1)) != fx.Int32(0)) & (row >= fx.Int32(0)) & (row < M)
            allowed = is_prefix.select(prefix_ok, anc_ok)
            score = allowed.select(score_raw, fx.Float32(-1e30))
            vv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom_kv, fx.slice(v_div, (None, kv_vidx)), vv)
            vfv = fx.memref_load_vec(vv).to(fx.Float32)

            m_new = (score > m_prev).select(score, m_prev)
            alpha = fmath.exp2(m_prev - m_new)
            p = fmath.exp2(score - m_new)
            l_prev = l_prev * alpha + p
            m_prev = m_new
            o0 = o0 * alpha + p * vfv[0]
            o1 = o1 * alpha + p * vfv[1]
            o2 = o2 * alpha + p * vfv[2]
            o3 = o3 * alpha + p * vfv[3]

        inv_l = fx.Float32(1.0) / l_prev
        out_f = fx.Vector.from_elements([o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
        out_e = fx.make_rmem_tensor(4, fx.BFloat16)
        fx.memref_store_vec(out_f.to(fx.BFloat16), out_e)
        fx.copy(atom_q, out_e, fx.slice(y_div, (None, q_vidx)))

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        TREE_DEPTH: fx.Pointer, TREE_ANC: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _sdpa_kv_tree_kernel(
            Q, K, V, SEQ_LEN, TREE_DEPTH, TREE_ANC, Y, M, KV_CAP, HQ, HKV, scale, sliding_w
        ).launch(grid=(fx.max(M, fx.Int32(1)), HQ, 1), block=(32, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(16), fx.Int32(4096), fx.Int32(16), fx.Int32(4),
            fx.Float32(0.0883883476), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_tree_g4_launcher(dtype_str: str = "bf16", tile_k: int = 16):
    """4-warp LDS-tiled exact-order tree-verify GQA attention over paged BF16 KV.

    Stages tile_k rows of K/V once per 4 query heads sharing 1 KV head (HQ/HKV % 4 == 0)
    with 128-bit coalesced loads, then runs the exact sequential online-softmax recurrence
    over j = lo_kv .. s_clamped-1 so outputs are bit-identical to sdpa_kv and sdpa_kv_tree.
    """
    assert dtype_str == "bf16"
    assert tile_k >= 8 and (tile_k % 8) == 0
    elem_ty = fx.BFloat16
    ebits = 16
    lds_elems = tile_k * 128

    @fx.struct
    class TreeG4Shared:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_tree_g4_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        TREE_DEPTH: fx.Pointer, TREE_ANC: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        sliding_w: fx.Int32,
    ):
        m = fx.block_idx.x
        kv_grp_blk = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        group = HQ // HKV
        blocks_per_kv = group // fx.Int32(4)
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * fx.Int32(4)
        hq = hkv * group + g_off + warp

        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, fx.Int32(0)), KV_CAP)
        prefix = fx.max(s_clamped - M, fx.Int32(0))
        qpos = prefix + TREE_DEPTH[m]
        anc = TREE_ANC[m]
        lo_win = (sliding_w > fx.Int32(0)).select(
            fx.max(fx.Int32(0), qpos - sliding_w + fx.Int32(1)), fx.Int32(0))
        lo_kv = (sliding_w > fx.Int32(0)).select(fx.min(lo_win, prefix), fx.Int32(0))

        smem = fx.SharedAllocator().allocate(TreeG4Shared).peek()
        sk_v = fx.make_view(smem.s_k.ptr, fx.make_layout(lds_elems, 1))
        sv_v = fx.make_view(smem.s_v.ptr, fx.make_layout(lds_elems, 1))
        sk_div = fx.logical_divide(sk_v, fx.make_layout(8, 1))
        sv_div = fx.logical_divide(sv_v, fx.make_layout(8, 1))
        sk_div4 = fx.logical_divide(sk_v, fx.make_layout(4, 1))
        sv_div4 = fx.logical_divide(sv_v, fx.make_layout(4, 1))

        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))

        g_atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
        q_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

        q_vidx = (m * HQ + hq) * fx.Int32(32) + lane
        qfv = _load_vec(q_atom64, 4, elem_ty, q_div, q_vidx).to(fx.Float32)

        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)
        scale_l2 = scale * fx.Float32(_LOG2E)

        load_row = tid // fx.Int32(16)
        load_c8 = tid % fx.Int32(16)

        for t_base in fx.range(lo_kv, s_clamped, tile_k):
            for st in range_constexpr(tile_k // 8):
                tk_idx = fx.Int32(st * 8) + load_row
                row = t_base + tk_idx
                dst_vidx = tk_idx * fx.Int32(16) + load_c8
                if row < s_clamped:
                    src_vidx = (row * HKV + hkv) * fx.Int32(16) + load_c8
                    kv_vec = _load_vec(g_atom128, 8, elem_ty, k_div, src_vidx)
                    vv_vec = _load_vec(g_atom128, 8, elem_ty, v_div, src_vidx)
                    _store_vec(uni128, 8, elem_ty, kv_vec, sk_div, dst_vidx)
                    _store_vec(uni128, 8, elem_ty, vv_vec, sv_div, dst_vidx)
            _wg_barrier()

            rem = s_clamped - t_base
            k_count = (rem < fx.Int32(tile_k)).select(rem, fx.Int32(tile_k))
            for tk in fx.range(0, k_count, 1):
                j = t_base + tk
                kfv = _load_vec(uni128, 4, elem_ty, sk_div4, tk * fx.Int32(32) + lane).to(fx.Float32)
                dot = (qfv * kfv).reduce(ReductionOp.ADD)
                score_raw = fx.coop.warp_sum(dot, width=32) * scale_l2
                is_prefix = j < prefix
                prefix_ok = (sliding_w == fx.Int32(0)) | ((j + sliding_w) > qpos)
                row_b = j - prefix
                row_safe = fx.max(row_b, fx.Int32(0))
                anc_ok = (((anc >> row_safe) & fx.Int32(1)) != fx.Int32(0)) & (row_b >= fx.Int32(0)) & (row_b < M)
                allowed = is_prefix.select(prefix_ok, anc_ok)
                score = allowed.select(score_raw, fx.Float32(-1e30))
                vfv = _load_vec(uni128, 4, elem_ty, sv_div4, tk * fx.Int32(32) + lane).to(fx.Float32)

                m_new = (score > m_prev).select(score, m_prev)
                alpha = fmath.exp2(m_prev - m_new)
                p = fmath.exp2(score - m_new)
                l_prev = l_prev * alpha + p
                m_prev = m_new
                o0 = o0 * alpha + p * vfv[0]
                o1 = o1 * alpha + p * vfv[1]
                o2 = o2 * alpha + p * vfv[2]
                o3 = o3 * alpha + p * vfv[3]
            _wg_barrier()

        inv_l = fx.Float32(1.0) / l_prev
        out_f = fx.Vector.from_elements([o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
        _store_vec(q_atom64, 4, elem_ty, out_f.to(elem_ty), y_div, q_vidx)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        TREE_DEPTH: fx.Pointer, TREE_ANC: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        g_y = HKV * ((HQ // HKV) // fx.Int32(4))
        _sdpa_kv_tree_g4_kernel(
            Q, K, V, SEQ_LEN, TREE_DEPTH, TREE_ANC, Y, M, KV_CAP, HQ, HKV, scale, sliding_w
        ).launch(grid=(fx.max(M, fx.Int32(1)), g_y, 1), block=(128, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            fx.Int32(16), fx.Int32(4096), fx.Int32(16), fx.Int32(4),
            fx.Float32(0.0883883476), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_tree_splitk_g4_launcher(
    dtype_str: str = "bf16",
    tile_k: int = 32,
    m_per_cta: int = 8,
):
    """Split-K multi-row LDS-tiled tree-verify GQA attention over paged BF16 KV.

    Each CTA owns (m_tile, kv_grp_blk, split_id): 4 warps share 1 KV head and
    process m_per_cta tree rows, loading each K/V tile into LDS once with 128-bit
    coalesced loads (cache_mod=2) and reusing it across all 4*m_per_cta queries.
    Writes [num_splits, M*HQ, 128] FP32 partials for flydsl_loom_decode_combine_bf16.
    """
    assert dtype_str == "bf16"
    assert tile_k >= 8 and (tile_k % 8) == 0
    assert m_per_cta in (4, 8)
    elem_ty = fx.BFloat16
    ebits = 16
    lds_elems = tile_k * 128

    @fx.struct
    class TreeSplitKG4Shared:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_tree_splitk_g4_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        TREE_DEPTH: fx.Pointer, TREE_ANC: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        sliding_w: fx.Int32, num_splits: fx.Int32,
    ):
        m_tile = fx.block_idx.x
        kv_grp_blk = fx.block_idx.y
        split_id = fx.block_idx.z
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        group = HQ // HKV
        blocks_per_kv = group // fx.Int32(4)
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * fx.Int32(4)
        hq = hkv * group + g_off + warp
        m_base = m_tile * fx.Int32(m_per_cta)
        num_rows = M * HQ

        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, fx.Int32(0)), KV_CAP)
        prefix = fx.max(s_clamped - M, fx.Int32(0))

        zero_i = fx.Int32(0)
        zero_f = fx.Float32(0.0)
        neg_inf = fx.Float32(-1e30)

        m_valids = []
        qpos_arr = []
        anc_arr = []
        lo_kv_cta = s_clamped
        for mi in range_constexpr(m_per_cta):
            m_i = m_base + fx.Int32(mi)
            mv = m_i < M
            m_safe = mv.select(m_i, zero_i)
            qp = prefix + TREE_DEPTH[m_safe]
            an = TREE_ANC[m_safe]
            lw = (sliding_w > zero_i).select(fx.max(zero_i, qp - sliding_w + fx.Int32(1)), zero_i)
            lk = (sliding_w > zero_i).select(fx.min(lw, prefix), zero_i)
            lo_kv_cta = mv.select(fx.min(lo_kv_cta, lk), lo_kv_cta)
            m_valids.append(mv)
            qpos_arr.append(qp)
            anc_arr.append(an)

        lo_kv_cta = fx.min(lo_kv_cta, s_clamped)
        span = fx.max(zero_i, s_clamped - lo_kv_cta)
        total_tiles = (span + fx.Int32(tile_k - 1)) // fx.Int32(tile_k)
        tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
        t_begin = lo_kv_cta + split_id * tiles_per_split * fx.Int32(tile_k)
        cand_end = lo_kv_cta + (split_id + fx.Int32(1)) * tiles_per_split * fx.Int32(tile_k)
        t_end = fx.min(cand_end, s_clamped)

        if t_begin >= t_end:
            if lane == zero_i:
                for mi in range_constexpr(m_per_cta):
                    if m_valids[mi]:
                        pidx = split_id * num_rows + (m_base + fx.Int32(mi)) * HQ + hq
                        PARTIAL_M[pidx] = neg_inf
                        PARTIAL_L[pidx] = zero_f
        else:
            smem = fx.SharedAllocator().allocate(TreeSplitKG4Shared).peek()
            sk_v = fx.make_view(smem.s_k.ptr, fx.make_layout(lds_elems, 1))
            sv_v = fx.make_view(smem.s_v.ptr, fx.make_layout(lds_elems, 1))
            sk_div = fx.logical_divide(sk_v, fx.make_layout(8, 1))
            sv_div = fx.logical_divide(sv_v, fx.make_layout(8, 1))
            sk_div4 = fx.logical_divide(sk_v, fx.make_layout(4, 1))
            sv_div4 = fx.logical_divide(sv_v, fx.make_layout(4, 1))

            q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
            k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
            v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
            q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
            k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
            v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))

            g_atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), ebits)
            q_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z4 = fx.Vector.from_elements([zero_f, zero_f, zero_f, zero_f], fx.Float32)
            qfv = []
            for mi in range_constexpr(m_per_cta):
                m_safe = m_valids[mi].select(m_base + fx.Int32(mi), zero_i)
                qv = z4
                if m_valids[mi]:
                    qv = _load_vec(q_atom64, 4, elem_ty, q_div, (m_safe * HQ + hq) * fx.Int32(32) + lane).to(fx.Float32)
                qfv.append(qv)

            o0 = [zero_f for _ in range_constexpr(m_per_cta)]
            o1 = [zero_f for _ in range_constexpr(m_per_cta)]
            o2 = [zero_f for _ in range_constexpr(m_per_cta)]
            o3 = [zero_f for _ in range_constexpr(m_per_cta)]
            m_prev = [neg_inf for _ in range_constexpr(m_per_cta)]
            l_prev = [zero_f for _ in range_constexpr(m_per_cta)]
            scale_l2 = scale * fx.Float32(_LOG2E)

            load_row = tid // fx.Int32(16)
            load_c8 = tid % fx.Int32(16)
            one_f = fx.Float32(1.0)

            for t_base in fx.range(t_begin, t_end, tile_k):
                for st in range_constexpr(tile_k // 8):
                    tk_idx = fx.Int32(st * 8) + load_row
                    row = t_base + tk_idx
                    dst_vidx = tk_idx * fx.Int32(16) + load_c8
                    if row < t_end:
                        src_vidx = (row * HKV + hkv) * fx.Int32(16) + load_c8
                        kv_vec = _load_vec(g_atom128, 8, elem_ty, k_div, src_vidx)
                        vv_vec = _load_vec(g_atom128, 8, elem_ty, v_div, src_vidx)
                        _store_vec(uni128, 8, elem_ty, kv_vec, sk_div, dst_vidx)
                        _store_vec(uni128, 8, elem_ty, vv_vec, sv_div, dst_vidx)
                _wg_barrier()

                rem = t_end - t_base
                k_count = (rem < fx.Int32(tile_k)).select(rem, fx.Int32(tile_k))
                for tk in fx.range(0, k_count, 1):
                    j = t_base + tk
                    kfv = _load_vec(uni128, 4, elem_ty, sk_div4, tk * fx.Int32(32) + lane).to(fx.Float32)
                    vfv = _load_vec(uni128, 4, elem_ty, sv_div4, tk * fx.Int32(32) + lane).to(fx.Float32)
                    is_prefix = j < prefix
                    row_b = j - prefix
                    row_safe = fx.max(row_b, zero_i)
                    in_tree = (row_b >= zero_i) & (row_b < M)

                    for mi in range_constexpr(m_per_cta):
                        dot = (qfv[mi] * kfv).reduce(ReductionOp.ADD)
                        score_raw = fx.coop.warp_sum(dot, width=32) * scale_l2
                        prefix_ok = (sliding_w == zero_i) | ((j + sliding_w) > qpos_arr[mi])
                        anc_ok = (((anc_arr[mi] >> row_safe) & fx.Int32(1)) != zero_i) & in_tree
                        allowed = m_valids[mi] & is_prefix.select(prefix_ok, anc_ok)
                        m_new = allowed.select(fx.max(score_raw, m_prev[mi]), m_prev[mi])
                        alpha = (allowed & (l_prev[mi] > zero_f)).select(
                            fmath.exp2(m_prev[mi] - m_new),
                            allowed.select(zero_f, one_f),
                        )
                        p = allowed.select(fmath.exp2(score_raw - m_new), zero_f)
                        l_prev[mi] = l_prev[mi] * alpha + p
                        m_prev[mi] = m_new
                        o0[mi] = o0[mi] * alpha + p * vfv[0]
                        o1[mi] = o1[mi] * alpha + p * vfv[1]
                        o2[mi] = o2[mi] * alpha + p * vfv[2]
                        o3[mi] = o3[mi] * alpha + p * vfv[3]
                _wg_barrier()

            acc_t = fx.rocdl.make_buffer_tensor(
                fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * num_rows * 128, 1))
            )
            acc_div = fx.logical_divide(acc_t, fx.make_layout(4, 1))
            acc_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            for mi in range_constexpr(m_per_cta):
                if m_valids[mi]:
                    pidx = split_id * num_rows + (m_base + fx.Int32(mi)) * HQ + hq
                    if lane == zero_i:
                        PARTIAL_M[pidx] = m_prev[mi]
                        PARTIAL_L[pidx] = l_prev[mi]
                    out_f = fx.Vector.from_elements(
                        [o0[mi], o1[mi], o2[mi], o3[mi]], fx.Float32
                    )
                    _store_vec(acc_atom, 4, fx.Float32, out_f, acc_div, pidx * fx.Int32(32) + lane)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        TREE_DEPTH: fx.Pointer, TREE_ANC: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        sliding_w: fx.Int32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        g_x = (fx.max(M, fx.Int32(1)) + fx.Int32(m_per_cta - 1)) // fx.Int32(m_per_cta)
        g_y = HKV * ((HQ // HKV) // fx.Int32(4))
        _sdpa_kv_tree_splitk_g4_kernel(
            Q, K, V, SEQ_LEN, TREE_DEPTH, TREE_ANC, PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            M, KV_CAP, HQ, HKV, scale, sliding_w, num_splits,
        ).launch(grid=(g_x, g_y, num_splits), block=(128, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            fx.Int32(16), fx.Int32(131584), fx.Int32(16), fx.Int32(4),
            fx.Float32(0.0883883476), fx.Int32(0), fx.Int32(64), fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_splitk_g4_launcher(
    dtype_str: str = "bf16",
    tile_k: int = 32,
    m_per_cta: int = 8,
):
    """Split-K multi-row LDS-tiled GQA attention for small-M long-context (16 <= M < 64).

    Primary target: DFlash2 draft block (M=16, causal=0, HQ=16, HKV=4, D=128) at
    128k/256k context, where sdpa_kv_tiled (no split-K) takes ~60 ms/round.
    Reuses flydsl_loom_decode_combine_bf16 with num_rows = M * HQ.
    """
    assert dtype_str == "bf16"
    assert tile_k >= 8 and (tile_k % 8) == 0
    assert m_per_cta in (4, 8)
    elem_ty = fx.BFloat16
    ebits = 16
    lds_elems = tile_k * 128

    @fx.struct
    class KvSplitKG4Shared:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_splitk_g4_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        causal: fx.Int32, sliding_w: fx.Int32, num_splits: fx.Int32,
    ):
        m_tile = fx.block_idx.x
        kv_grp_blk = fx.block_idx.y
        split_id = fx.block_idx.z
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        group = HQ // HKV
        blocks_per_kv = group // fx.Int32(4)
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * fx.Int32(4)
        hq = hkv * group + g_off + warp
        m_base = m_tile * fx.Int32(m_per_cta)
        num_rows = M * HQ

        zero_i = fx.Int32(0)
        zero_f = fx.Float32(0.0)
        neg_inf = fx.Float32(-1e30)
        one_f = fx.Float32(1.0)

        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, zero_i), KV_CAP)
        kv_start = (causal != zero_i).select(fx.max(s_clamped - M, zero_i), zero_i)

        first_m = m_base
        last_m = fx.min(m_base + fx.Int32(m_per_cta - 1), M - fx.Int32(1))
        use_sw = (causal != zero_i) & (sliding_w > zero_i)
        lo_kv_cta = use_sw.select(fx.max(zero_i, kv_start + first_m - sliding_w + fx.Int32(1)), zero_i)
        hi_kv_cta = (causal != zero_i).select(fx.min(kv_start + last_m + fx.Int32(1), s_clamped), s_clamped)

        span = fx.max(zero_i, hi_kv_cta - lo_kv_cta)
        total_tiles = (span + fx.Int32(tile_k - 1)) // fx.Int32(tile_k)
        tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
        t_begin = lo_kv_cta + split_id * tiles_per_split * fx.Int32(tile_k)
        cand_end = lo_kv_cta + (split_id + fx.Int32(1)) * tiles_per_split * fx.Int32(tile_k)
        t_end = fx.min(cand_end, hi_kv_cta)

        if t_begin >= t_end:
            if lane == zero_i:
                for mi in range_constexpr(m_per_cta):
                    m_i = m_base + fx.Int32(mi)
                    if m_i < M:
                        pidx = split_id * num_rows + m_i * HQ + hq
                        PARTIAL_M[pidx] = neg_inf
                        PARTIAL_L[pidx] = zero_f
        else:
            smem = fx.SharedAllocator().allocate(KvSplitKG4Shared).peek()
            sk_v = fx.make_view(smem.s_k.ptr, fx.make_layout(lds_elems, 1))
            sv_v = fx.make_view(smem.s_v.ptr, fx.make_layout(lds_elems, 1))
            sk_div = fx.logical_divide(sk_v, fx.make_layout(8, 1))
            sv_div = fx.logical_divide(sv_v, fx.make_layout(8, 1))
            sk_div4 = fx.logical_divide(sk_v, fx.make_layout(4, 1))
            sv_div4 = fx.logical_divide(sv_v, fx.make_layout(4, 1))

            q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
            k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
            v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
            q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
            k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
            v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))

            g_atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), ebits)
            q_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z4 = fx.Vector.from_elements([zero_f, zero_f, zero_f, zero_f], fx.Float32)
            qfv = []
            m_valids = []
            q_his = []
            q_los = []
            for mi in range_constexpr(m_per_cta):
                m_i = m_base + fx.Int32(mi)
                mv = m_i < M
                m_safe = mv.select(m_i, zero_i)
                qv = z4
                if mv:
                    qv = _load_vec(q_atom64, 4, elem_ty, q_div, (m_safe * HQ + hq) * fx.Int32(32) + lane).to(fx.Float32)
                qa = kv_start + m_safe
                qhi = (causal != zero_i).select(fx.min(qa + fx.Int32(1), s_clamped), s_clamped)
                qlo = use_sw.select(fx.max(zero_i, qa - sliding_w + fx.Int32(1)), zero_i)
                qfv.append(qv)
                m_valids.append(mv)
                q_his.append(qhi)
                q_los.append(qlo)

            o0 = [zero_f for _ in range_constexpr(m_per_cta)]
            o1 = [zero_f for _ in range_constexpr(m_per_cta)]
            o2 = [zero_f for _ in range_constexpr(m_per_cta)]
            o3 = [zero_f for _ in range_constexpr(m_per_cta)]
            m_prev = [neg_inf for _ in range_constexpr(m_per_cta)]
            l_prev = [zero_f for _ in range_constexpr(m_per_cta)]
            scale_l2 = scale * fx.Float32(_LOG2E)

            load_row = tid // fx.Int32(16)
            load_c8 = tid % fx.Int32(16)

            for t_base in fx.range(t_begin, t_end, tile_k):
                for st in range_constexpr(tile_k // 8):
                    tk_idx = fx.Int32(st * 8) + load_row
                    row = t_base + tk_idx
                    dst_vidx = tk_idx * fx.Int32(16) + load_c8
                    if row < t_end:
                        src_vidx = (row * HKV + hkv) * fx.Int32(16) + load_c8
                        kv_vec = _load_vec(g_atom128, 8, elem_ty, k_div, src_vidx)
                        vv_vec = _load_vec(g_atom128, 8, elem_ty, v_div, src_vidx)
                        _store_vec(uni128, 8, elem_ty, kv_vec, sk_div, dst_vidx)
                        _store_vec(uni128, 8, elem_ty, vv_vec, sv_div, dst_vidx)
                _wg_barrier()

                rem = t_end - t_base
                k_count = (rem < fx.Int32(tile_k)).select(rem, fx.Int32(tile_k))
                for tk in fx.range(0, k_count, 1):
                    j = t_base + tk
                    kfv = _load_vec(uni128, 4, elem_ty, sk_div4, tk * fx.Int32(32) + lane).to(fx.Float32)
                    vfv = _load_vec(uni128, 4, elem_ty, sv_div4, tk * fx.Int32(32) + lane).to(fx.Float32)
                    for mi in range_constexpr(m_per_cta):
                        dot = (qfv[mi] * kfv).reduce(ReductionOp.ADD)
                        score_raw = fx.coop.warp_sum(dot, width=32) * scale_l2
                        allowed = m_valids[mi] & (j >= q_los[mi]) & (j < q_his[mi])
                        m_new = allowed.select(fx.max(score_raw, m_prev[mi]), m_prev[mi])
                        alpha = (allowed & (l_prev[mi] > zero_f)).select(
                            _fast_exp2(m_prev[mi] - m_new),
                            allowed.select(zero_f, one_f),
                        )
                        p = allowed.select(_fast_exp2(score_raw - m_new), zero_f)
                        l_prev[mi] = l_prev[mi] * alpha + p
                        m_prev[mi] = m_new
                        o0[mi] = o0[mi] * alpha + p * vfv[0]
                        o1[mi] = o1[mi] * alpha + p * vfv[1]
                        o2[mi] = o2[mi] * alpha + p * vfv[2]
                        o3[mi] = o3[mi] * alpha + p * vfv[3]
                _wg_barrier()

            acc_t = fx.rocdl.make_buffer_tensor(
                fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * num_rows * 128, 1))
            )
            acc_div = fx.logical_divide(acc_t, fx.make_layout(4, 1))
            acc_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            for mi in range_constexpr(m_per_cta):
                if m_valids[mi]:
                    pidx = split_id * num_rows + (m_base + fx.Int32(mi)) * HQ + hq
                    if lane == zero_i:
                        PARTIAL_M[pidx] = m_prev[mi]
                        PARTIAL_L[pidx] = l_prev[mi]
                    out_f = fx.Vector.from_elements([o0[mi], o1[mi], o2[mi], o3[mi]], fx.Float32)
                    _store_vec(acc_atom, 4, fx.Float32, out_f, acc_div, pidx * fx.Int32(32) + lane)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        causal: fx.Int32, sliding_w: fx.Int32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        g_x = (fx.max(M, fx.Int32(1)) + fx.Int32(m_per_cta - 1)) // fx.Int32(m_per_cta)
        g_y = HKV * ((HQ // HKV) // fx.Int32(4))
        _sdpa_kv_splitk_g4_kernel(
            Q, K, V, SEQ_LEN, PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            M, KV_CAP, HQ, HKV, scale, causal, sliding_w, num_splits,
        ).launch(grid=(g_x, g_y, num_splits), block=(128, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            fx.Int32(16), fx.Int32(131584), fx.Int32(16), fx.Int32(4),
            fx.Float32(0.0883883476), fx.Int32(0), fx.Int32(0), fx.Int32(64), fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_wmma_launcher(
    dtype_str: str = "bf16",
    blk: int = 32,
    warps_per_cta: int = 8,
    block_size: int = 256,
    cache_mod: int = 1,
    prefetch: int = 1,
    double_lds: int = 1,
):
    """RDNA4 gfx1201 BF16 WMMA FlashAttention-2 prefill over paged KV (D=128).

    Adapts make_sdpa_kv_sf_wmma_launcher for causal + sliding-window prefill:
    each CTA covers q_per_cta = warps_per_cta * 16 query vectors (M x GQA) sharing
    one KV head (32x KV reuse at G=4, blk=32), with double-buffered LDS overlapping
    next-tile DRAM reads with current WMMA compute (S^T = K @ Q^T, O^T += V^T @ P).
    """
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert block_size == 256
    assert warps_per_cta in (4, 8)
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    D = 128
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    v_buf = (n_k16 * 2) * D * 8
    n_stages = 2 if (double_lds and prefetch) else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    v_buf_v8 = v_buf // 8
    n_vecs = blk * 16
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16

    def _lv(copy_atom, div_tensor, idx):
        r = fx.make_rmem_tensor(8, elem_ty)
        fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
        return fx.memref_load_vec(r)

    def _sv(copy_atom, val, div_tensor, idx):
        r = fx.make_rmem_tensor(8, elem_ty)
        fx.memref_store_vec(val, r)
        fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))

    def _wmma_bf16(a, b, acc):
        c = acc.ir_value()
        v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        return fx.Vector(
            rocdl.wmma_f32_16x16x16_bf16_(
                c.type,
                arith.bitcast(v8i16, a.ir_value()),
                arith.bitcast(v8i16, b.ir_value()),
                c,
            )
        )

    @fx.struct
    class PrefillWmmaShared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_wmma_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
    ):
        blk_x = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)

        G = HQ // HKV
        total_qg = M * G
        q_blks = (total_qg + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        q_blk = blk_x % q_blks
        hkv = blk_x // q_blks

        w_active = warp < fx.Int32(warps_per_cta)
        w_safe = w_active.select(warp, fx.Int32(0))
        row_base = q_blk * fx.Int32(q_per_cta)
        row_idx = row_base + w_safe * fx.Int32(16) + lw
        q_valid = w_active & (row_idx < total_qg)
        row_safe = q_valid.select(row_idx, fx.Int32(0))
        q_m = row_safe // G
        q_h = hkv * G + (row_safe - q_m * G)

        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, fx.Int32(0)), KV_CAP)
        kv_start = (causal != fx.Int32(0)).select(fx.max(s_clamped - M, fx.Int32(0)), fx.Int32(0))
        q_abs = kv_start + q_m
        q_hi = (causal != fx.Int32(0)).select(fx.min(q_abs + fx.Int32(1), s_clamped), s_clamped)
        q_lo = ((causal != fx.Int32(0)) & (sliding_w > fx.Int32(0))).select(
            fx.max(fx.Int32(0), q_abs - sliding_w + fx.Int32(1)), fx.Int32(0)
        )

        last_row_idx = fx.min(row_base + fx.Int32(q_per_cta - 1), total_qg - fx.Int32(1))
        first_m = row_base // G
        last_m = last_row_idx // G
        t_begin = ((causal != fx.Int32(0)) & (sliding_w > fx.Int32(0))).select(
            fx.max(fx.Int32(0), kv_start + first_m - sliding_w + fx.Int32(1)), fx.Int32(0)
        )
        t_end = (causal != fx.Int32(0)).select(
            fx.min(kv_start + last_m + fx.Int32(1), s_clamped), s_clamped
        )

        neg = fx.Float32(-1e30)
        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)

        if t_begin >= t_end:
            if q_valid:
                z8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32).to(elem_ty)
                y_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * D, 1))),
                    fx.make_layout(8, 1),
                )
                oa = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                for d16 in range_constexpr(8):
                    _sv(oa, z8, y_div, (q_m * HQ + q_h) * fx.Int32(16) + fx.Int32(d16 * 2) + lg)
        else:
            smem = fx.SharedAllocator().allocate(PrefillWmmaShared).peek()
            sk_div = fx.logical_divide(fx.make_view(smem.k_lds.ptr, fx.make_layout(k_lds_elems, 1)), fx.make_layout(8, 1))
            sv_div = fx.logical_divide(fx.make_view(smem.v_lds.ptr, fx.make_layout(v_lds_elems, 1)), fx.make_layout(8, 1))
            q_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * D, 1))), fx.make_layout(8, 1))
            kc_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * D, 1))), fx.make_layout(8, 1))
            vc_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * D, 1))), fx.make_layout(8, 1))
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z_bf = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
            q_regs = []
            q_vbase = (q_m * HQ + q_h) * fx.Int32(16) + lg
            for d16 in range_constexpr(8):
                qv = z_bf
                if q_valid:
                    qv = _lv(q_atom, q_div, q_vbase + fx.Int32(d16 * 2))
                q_regs.append(qv)

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            o_cur = [z_f for _ in range_constexpr(8)]
            m_old = neg
            l_old = zero_f
            scale_l2 = scale * fx.Float32(_LOG2E)
            last_vc = fx.max(t_end - fx.Int32(1), zero_i)

            k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
            v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]

            def _issue_kv(base_row, kr, vr):
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        raw = base_row + tk
                        kv_r = (raw < t_end).select(raw, last_vc)
                        src = (kv_r * HKV + hkv) * fx.Int32(16) + c8
                        fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                        fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])

            def _store_kv(kr, vr, stage):
                k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        fx.copy(uni128, kr[st], fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                        tk_grp = tk // fx.Int32(8)
                        k_in_8 = tk % fx.Int32(8)
                        vv = fx.memref_load_vec(vr[st])
                        bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                        for e in range_constexpr(8):
                            bp[fx.Int32(e * 8)] = vv[e]

            def _run_blk(blk_base, m_in, l_in, o_in, stage):
                oc = [o_in[i] for i in range_constexpr(8)]
                m_out = m_in
                l_out = l_in
                if w_active:
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off_v8 = stage * fx.Int32(v_buf_v8) if const_expr(n_stages == 2) else zero_i
                    fx.rocdl.sched_barrier(0)
                    sacc = [z_f for _ in range_constexpr(n_k16)]
                    for d16 in range_constexpr(8):
                        qv = q_regs[d16]
                        c_off = fx.Int32(d16 * 2) + lg
                        for t in range_constexpr(n_k16):
                            kv = _lv(uni128, sk_div, k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
                            sacc[t] = _wmma_bf16(kv, qv, sacc[t])
                    fx.rocdl.sched_barrier(0)

                    lmax = neg
                    for t in range_constexpr(n_k16):
                        vs = []
                        for e in range_constexpr(8):
                            kp = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8) + fx.Int32(e)
                            v = (q_valid & (kp >= q_lo) & (kp < q_hi)).select(sacc[t][e] * scale_l2, neg)
                            vs.append(v)
                            lmax = fx.max(lmax, v)
                        sacc[t] = fx.Vector.from_elements(vs, fx.Float32)

                    m_blk = fx.max(lmax, fx.shuffle_xor(lmax, 16, width=32))
                    blk_valid = m_blk > fx.Float32(-1e20)
                    m_eff = blk_valid.select(fx.max(m_in, m_blk), m_in)
                    alpha = (l_in > zero_f).select(_fast_exp2(m_in - m_eff), zero_f)
                    alpha = blk_valid.select(alpha, fx.Float32(1.0))
                    alpha_v = [fx.shuffle_idx(alpha, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                    for d16 in range_constexpr(8):
                        oc[d16] = fx.Vector.from_elements([oc[d16][e] * alpha_v[e] for e in range_constexpr(8)], fx.Float32)

                    p_arr = []
                    p_sum = zero_f
                    for t in range_constexpr(n_k16):
                        pvs = [blk_valid.select(_fast_exp2(sacc[t][e] - m_eff), zero_f) for e in range_constexpr(8)]
                        p_sum = p_sum + ((pvs[0] + pvs[1]) + (pvs[2] + pvs[3])) + ((pvs[4] + pvs[5]) + (pvs[6] + pvs[7]))
                        p_arr.append(fx.Vector.from_elements(pvs, fx.Float32).to(elem_ty))

                    fx.rocdl.sched_barrier(0)
                    for d16 in range_constexpr(8):
                        d_ch = fx.Int32(d16 * 16) + lw
                        acc_d = oc[d16]
                        for t in range_constexpr(n_k16):
                            v_grp = fx.Int32(t * 2) + lg
                            vv = _lv(uni128, sv_div, v_off_v8 + v_grp * fx.Int32(D) + d_ch)
                            acc_d = _wmma_bf16(p_arr[t], vv, acc_d)
                        oc[d16] = acc_d
                    fx.rocdl.sched_barrier(0)

                    p_sum_tot = p_sum + fx.shuffle_xor(p_sum, 16, width=32)
                    l_out = blk_valid.select(l_in * alpha + p_sum_tot, l_in)
                    m_out = m_eff
                return m_out, l_out, oc

            tk_c = fx.Int32(blk)
            _issue_kv(t_begin, k_regs, v_regs)
            _store_kv(k_regs, v_regs, zero_i)
            _wg_barrier()
            st_idx = zero_i
            for t_base in fx.range(t_begin, t_end, blk):
                t_next = t_base + tk_c
                has_next = t_next < t_end
                if const_expr(prefetch != 0):
                    if has_next:
                        _issue_kv(t_next, k_regs, v_regs)
                cur_s = (st_idx & fx.Int32(1)) if const_expr(n_stages == 2) else zero_i
                m_old, l_old, o_cur = _run_blk(t_base, m_old, l_old, o_cur, cur_s)
                if has_next:
                    if const_expr(n_stages == 2):
                        _store_kv(k_regs, v_regs, (st_idx + fx.Int32(1)) & fx.Int32(1))
                        _wg_barrier()
                    else:
                        _wg_barrier()
                        if const_expr(prefetch == 0):
                            _issue_kv(t_next, k_regs, v_regs)
                        _store_kv(k_regs, v_regs, zero_i)
                        _wg_barrier()
                st_idx = st_idx + fx.Int32(1)

            if w_active:
                inv_l = (l_old > zero_f).select(fx.Float32(1.0) / l_old, zero_f)
                ilv = [fx.shuffle_idx(inv_l, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                for e in range_constexpr(8):
                    r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                    if r_e < total_qg:
                        m_e = r_e // G
                        h_e = hkv * G + (r_e - m_e * G)
                        by = Y + (m_e * HQ + h_e) * fx.Int32(D) + lw
                        il = ilv[e]
                        for d16 in range_constexpr(8):
                            by[fx.Int32(d16 * 16)] = (o_cur[d16][e] * il).to(elem_ty)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        G = HQ // HKV
        q_blks = (M * G + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        _sdpa_kv_wmma_kernel(
            Q, K, V, SEQ_LEN, Y, M, KV_CAP, HQ, HKV, scale, causal, sliding_w
        ).launch(grid=(q_blks * HKV, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16), fx.Int32(768), fx.Int32(4096),
            fx.Int32(16), fx.Int32(4), fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_tiled_launcher(dtype_str: str = "bf16", tile_k: int = 16):
    """4-wave LDS-tiled GQA SDPA over paged KV for prefill (M >= 16).

    Each CTA covers 4 query heads sharing one KV head (requires GQA group % 4 == 0),
    stages K/V tiles into LDS once, and applies causal + optional sliding-window masks
    against device SEQ_LEN. D is fixed at 128.
    """
    assert dtype_str == "bf16"
    assert tile_k >= 8 and (tile_k % 8) == 0
    elem_ty = fx.BFloat16
    ebits = 16
    lds_elems = tile_k * 128

    @fx.struct
    class TiledKvShared:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    @flyc.kernel
    def _kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
    ):
        m = fx.block_idx.x
        kv_grp_blk = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // 32
        lane = tid % 32

        group = HQ // HKV
        blocks_per_kv = group // 4
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * 4
        hq = hkv * group + g_off + warp

        S_k = SEQ_LEN[0]
        s_clamped = fx.min(fx.max(S_k, fx.Int32(0)), KV_CAP)
        kv_start = fx.max(s_clamped - M, fx.Int32(0)) if causal != 0 else fx.Int32(0)
        q_abs = kv_start + m
        valid_kv = fx.min(q_abs + fx.Int32(1), s_clamped) if causal != 0 else s_clamped
        lo_kv = fx.Int32(0)
        if causal != 0:
            lo_kv = (sliding_w > fx.Int32(0)).select(
                fx.max(fx.Int32(0), q_abs - sliding_w + fx.Int32(1)), fx.Int32(0))

        smem = fx.SharedAllocator().allocate(TiledKvShared).peek()
        sk_v = fx.make_view(smem.s_k.ptr, fx.make_layout(lds_elems, 1))
        sv_v = fx.make_view(smem.s_v.ptr, fx.make_layout(lds_elems, 1))
        sk_div = fx.logical_divide(sk_v, fx.make_layout(8, 1))
        sv_div = fx.logical_divide(sv_v, fx.make_layout(8, 1))
        sk_div4 = fx.logical_divide(sk_v, fx.make_layout(4, 1))
        sv_div4 = fx.logical_divide(sv_v, fx.make_layout(4, 1))

        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))

        g_atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
        q_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

        q_vidx = (m * HQ + hq) * 32 + lane
        qf = _load_vec(q_atom64, 4, elem_ty, q_div, q_vidx).to(fx.Float32)

        scale_l2 = scale * fx.Float32(_LOG2E)
        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)

        load_row = tid // 16
        load_c8 = tid % 16
        t0 = (lo_kv // fx.Int32(tile_k)) * fx.Int32(tile_k)

        for t_base in fx.range(t0, valid_kv, tile_k):
            for st in range_constexpr(tile_k // 8):
                tk_idx = st * 8 + load_row
                row = t_base + tk_idx
                dst_vidx = tk_idx * 16 + load_c8
                if row < valid_kv:
                    src_vidx = (row * HKV + hkv) * 16 + load_c8
                    kv_vec = _load_vec(g_atom128, 8, elem_ty, k_div, src_vidx)
                    vv_vec = _load_vec(g_atom128, 8, elem_ty, v_div, src_vidx)
                    _store_vec(uni128, 8, elem_ty, kv_vec, sk_div, dst_vidx)
                    _store_vec(uni128, 8, elem_ty, vv_vec, sv_div, dst_vidx)
                else:
                    z8 = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32).to(elem_ty)
                    _store_vec(uni128, 8, elem_ty, z8, sk_div, dst_vidx)
                    _store_vec(uni128, 8, elem_ty, z8, sv_div, dst_vidx)
            _wg_barrier()
            rem = valid_kv - t_base
            k_count = (rem < fx.Int32(tile_k)).select(rem, fx.Int32(tile_k))
            for tk2 in fx.range(0, k_count, 2):
                j0 = t_base + tk2
                j1 = j0 + fx.Int32(1)
                has1 = (tk2 + fx.Int32(1)) < k_count
                kf0 = _load_vec(uni128, 4, elem_ty, sk_div4, tk2 * 32 + lane).to(fx.Float32)
                kf1 = _load_vec(uni128, 4, elem_ty, sk_div4, (tk2 + fx.Int32(1)) * 32 + lane).to(fx.Float32)
                d0 = (qf * kf0).reduce(ReductionOp.ADD)
                d1 = (qf * kf1).reduce(ReductionOp.ADD)
                s0 = fx.coop.warp_sum(d0, width=32) * scale_l2
                s1 = fx.coop.warp_sum(d1, width=32) * scale_l2
                in0 = j0 >= lo_kv
                in1 = has1 & (j1 >= lo_kv)
                s0 = in0.select(s0, fx.Float32(-1e30))
                s1 = in1.select(s1, fx.Float32(-1e30))
                mc = (s0 > s1).select(s0, s1)
                m_new = (mc > m_prev).select(mc, m_prev)
                alpha = fmath.exp2(m_prev - m_new)
                p0 = in0.select(fmath.exp2(s0 - m_new), fx.Float32(0.0))
                p1 = in1.select(fmath.exp2(s1 - m_new), fx.Float32(0.0))
                l_prev = l_prev * alpha + (p0 + p1)
                m_prev = m_new
                vf0 = _load_vec(uni128, 4, elem_ty, sv_div4, tk2 * 32 + lane).to(fx.Float32)
                vf1 = _load_vec(uni128, 4, elem_ty, sv_div4, (tk2 + fx.Int32(1)) * 32 + lane).to(fx.Float32)
                o0 = o0 * alpha + p0 * vf0[0] + p1 * vf1[0]
                o1 = o1 * alpha + p0 * vf0[1] + p1 * vf1[1]
                o2 = o2 * alpha + p0 * vf0[2] + p1 * vf1[2]
                o3 = o3 * alpha + p0 * vf0[3] + p1 * vf1[3]
            _wg_barrier()

        inv_l = fx.Float32(1.0) / l_prev
        out_f = fx.Vector.from_elements([o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
        _store_vec(q_atom64, 4, elem_ty, out_f.to(elem_ty), y_div, q_vidx)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_y = HQ // 4
        _kernel(Q, K, V, SEQ_LEN, Y, M, KV_CAP, HQ, HKV, scale, causal, sliding_w).launch(
            grid=(fx.max(M, fx.Int32(1)), grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pb, pb, pi, pb,
            fx.Int32(64), fx.Int32(4096), fx.Int32(16), fx.Int32(4),
            fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(0), fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_sf_launcher(dtype_str: str = "bf16"):
    """Single-forward mixed attention: verify rows causal over paged KV, canvas
    rows bidirectional over the canvas and causal through the anchor."""
    assert dtype_str == "bf16"

    @flyc.kernel
    def _sdpa_kv_sf_kernel(
        Q: fx.Pointer, K_CUR: fx.Pointer, V_CUR: fx.Pointer,
        K_CACHE: fx.Pointer, V_CACHE: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, KV_CAP: fx.Int32,
        scale: fx.Float32, VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
    ):
        m = fx.block_idx.x
        hq = fx.block_idx.y
        lane = fx.thread_idx.x
        group = HQ // HKV
        hkv = hq // group
        M = VERIFY_ROWS + CANVAS_ROWS
        is_canvas = m >= VERIFY_ROWS

        ebits = 16
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        kc_t = fx.rocdl.make_buffer_tensor(fx.make_view(K_CUR, fx.make_layout(M * HKV * 128, 1)))
        vc_t = fx.rocdl.make_buffer_tensor(fx.make_view(V_CUR, fx.make_layout(M * HKV * 128, 1)))
        kcache_t = fx.rocdl.make_buffer_tensor(fx.make_view(K_CACHE, fx.make_layout(KV_CAP * HKV * 128, 1)))
        vcache_t = fx.rocdl.make_buffer_tensor(fx.make_view(V_CACHE, fx.make_layout(KV_CAP * HKV * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        kc_div = fx.logical_divide(kc_t, fx.make_layout(4, 1))
        vc_div = fx.logical_divide(vc_t, fx.make_layout(4, 1))
        kcache_div = fx.logical_divide(kcache_t, fx.make_layout(4, 1))
        vcache_div = fx.logical_divide(vcache_t, fx.make_layout(4, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))

        q_vidx = (m * HQ + hq) * 32 + lane
        qv = fx.make_rmem_tensor(4, fx.BFloat16)
        fx.copy(atom, fx.slice(q_div, (None, q_vidx)), qv)
        qfv = fx.memref_load_vec(qv).to(fx.Float32)

        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)
        scale_l2 = scale * fx.Float32(_LOG2E)

        seq_len = SEQ_LEN[0]
        anchor = seq_len - VERIFY_ROWS
        verify_len = fx.min(fx.max(anchor + m + fx.Int32(1), fx.Int32(0)), KV_CAP)
        canvas_len = fx.min(fx.max(anchor + fx.Int32(1), fx.Int32(0)), KV_CAP)
        n_cache = is_canvas.select(canvas_len, verify_len)
        n_self = is_canvas.select(CANVAS_ROWS, fx.Int32(0))

        for j in fx.range(0, n_cache, 1):
            kv_vidx = (j * HKV + hkv) * 32 + lane
            kv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom, fx.slice(kcache_div, (None, kv_vidx)), kv)
            kfv = fx.memref_load_vec(kv).to(fx.Float32)
            dot = (qfv * kfv).reduce(ReductionOp.ADD)
            score = fx.coop.warp_sum(dot, width=32) * scale_l2
            vv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom, fx.slice(vcache_div, (None, kv_vidx)), vv)
            vfv = fx.memref_load_vec(vv).to(fx.Float32)
            m_new = (score > m_prev).select(score, m_prev)
            alpha = fmath.exp2(m_prev - m_new)
            p = fmath.exp2(score - m_new)
            l_prev = l_prev * alpha + p
            m_prev = m_new
            o0 = o0 * alpha + p * vfv[0]
            o1 = o1 * alpha + p * vfv[1]
            o2 = o2 * alpha + p * vfv[2]
            o3 = o3 * alpha + p * vfv[3]

        for j in fx.range(0, n_self, 1):
            row = VERIFY_ROWS + j
            kv_vidx = (row * HKV + hkv) * 32 + lane
            kv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom, fx.slice(kc_div, (None, kv_vidx)), kv)
            kfv = fx.memref_load_vec(kv).to(fx.Float32)
            dot = (qfv * kfv).reduce(ReductionOp.ADD)
            score = fx.coop.warp_sum(dot, width=32) * scale_l2
            vv = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(atom, fx.slice(vc_div, (None, kv_vidx)), vv)
            vfv = fx.memref_load_vec(vv).to(fx.Float32)
            m_new = (score > m_prev).select(score, m_prev)
            alpha = fmath.exp2(m_prev - m_new)
            p = fmath.exp2(score - m_new)
            l_prev = l_prev * alpha + p
            m_prev = m_new
            o0 = o0 * alpha + p * vfv[0]
            o1 = o1 * alpha + p * vfv[1]
            o2 = o2 * alpha + p * vfv[2]
            o3 = o3 * alpha + p * vfv[3]

        inv_l = fx.Float32(1.0) / l_prev
        out_f = fx.Vector.from_elements(
            [o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32
        )
        out_e = fx.make_rmem_tensor(4, fx.BFloat16)
        fx.memref_store_vec(out_f.to(fx.BFloat16), out_e)
        fx.copy(atom, out_e, fx.slice(y_div, (None, q_vidx)))

    @flyc.jit
    def launch(
        Q: fx.Pointer, K_CUR: fx.Pointer, V_CUR: fx.Pointer,
        K_CACHE: fx.Pointer, V_CACHE: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, KV_CAP: fx.Int32,
        scale: fx.Float32, VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _sdpa_kv_sf_kernel(
            Q, K_CUR, V_CUR, K_CACHE, V_CACHE, SEQ_LEN, Y,
            HQ, HKV, KV_CAP, scale, VERIFY_ROWS, CANVAS_ROWS,
        ).launch(
            grid=(fx.max(VERIFY_ROWS + CANVAS_ROWS, fx.Int32(1)), HQ, 1),
            block=(32, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(8), fx.Int32(2), fx.Int32(4096),
            fx.Float32(0.0883883476), fx.Int32(8), fx.Int32(16),
            fx.Stream(None),
        )

    return launch, sample_args



def _make_sdpa_kv_sf_wmma_i8_launcher(
    dtype_str: str = "bf16",
    blk: int = 16,
    warps_per_cta: int = 6,
    block_size: int = 256,
    cache_mod: int = 1,
    prefetch: int = 1,
    double_lds: int = 1,
    kv_int8: bool = False,
):
    """RDNA4 gfx1201 BF16 WMMA Split-K mixed attention for Zaya single-forward (D=128).

    Uses S^T = K @ Q^T and O^T += V^T @ P so P stays in registers with zero LDS transpose
    and a single shuffle_xor(16) per block for online softmax. With warps_per_cta=6 (96
    query vectors = M=24 x GQA=4), each CTA handles all 24 rows for 1 KV head (1.0x HBM
    read). Double-buffered LDS overlaps next tile DRAM reads with current WMMA compute.
    When num_splits > 1, FP32 partials use layout [num_splits, M * HQ, 128] so
    loom_decode_combine_bf16 is reused directly.
    """
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert block_size == 256
    assert warps_per_cta in (6, 8)
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    D = 128
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    v_buf = (n_k16 * 2) * D * 8
    n_stages = 2 if (double_lds and prefetch) else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    v_buf_v8 = v_buf // 8
    n_vecs = blk * 16
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16

    def _lv(copy_atom, div_tensor, idx):
        r = fx.make_rmem_tensor(8, elem_ty)
        fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
        return fx.memref_load_vec(r)

    def _sv(copy_atom, val, div_tensor, idx):
        r = fx.make_rmem_tensor(8, elem_ty)
        fx.memref_store_vec(val, r)
        fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))

    def _wmma_bf16(a, b, acc):
        c = acc.ir_value()
        v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        return fx.Vector(
            rocdl.wmma_f32_16x16x16_bf16_(
                c.type,
                arith.bitcast(v8i16, a.ir_value()),
                arith.bitcast(v8i16, b.ir_value()),
                c,
            )
        )

    def _dequant_i8x8_to_bf16(words, scale_h):
        i8_ty = ir.IntegerType.get_signless(8)
        f32_ty = ir.F32Type.get()
        sf = scale_h.to(fx.Float32)
        elems = []
        for wi in range_constexpr(2):
            w_ir = words[wi].ir_value()
            for bi in range_constexpr(4):
                sh = arith.shrui(w_ir, fx.Int32(bi * 8).ir_value()) if const_expr(bi > 0) else w_ir
                f = fx.Float32(arith.sitofp(f32_ty, arith.trunci(i8_ty, sh))) * sf
                elems.append(f.to(elem_ty))
        return fx.Vector.from_elements(elems, elem_ty)

    @fx.struct
    class SfWmmaShared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_sf_wmma_i8_kernel(
        Q: fx.Pointer, K_CUR: fx.Pointer, V_CUR: fx.Pointer,
        K_CACHE: fx.Pointer, V_CACHE: fx.Pointer,
        K_SCALE: fx.Pointer, V_SCALE: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, KV_CAP: fx.Int32,
        scale: fx.Float32, VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
        num_splits: fx.Int32,
    ):
        blk_x = fx.block_idx.x
        split_id = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)

        M = VERIFY_ROWS + CANVAS_ROWS
        G = HQ // HKV
        total_qg = M * G
        q_blks = (total_qg + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        q_blk = blk_x % q_blks
        hkv = blk_x // q_blks

        w_active = warp < fx.Int32(warps_per_cta)
        w_safe = w_active.select(warp, fx.Int32(0))
        row_base = q_blk * fx.Int32(q_per_cta)
        row_idx = row_base + w_safe * fx.Int32(16) + lw
        q_valid = w_active & (row_idx < total_qg)
        row_safe = q_valid.select(row_idx, fx.Int32(0))
        q_m = row_safe // G
        q_h = hkv * G + (row_safe - q_m * G)

        seq_len = SEQ_LEN[0]
        anchor = seq_len - VERIFY_ROWS
        canvas_len = fx.min(fx.max(anchor + fx.Int32(1), fx.Int32(0)), KV_CAP)
        verify_len_q = fx.min(fx.max(anchor + q_m + fx.Int32(1), fx.Int32(0)), KV_CAP)
        is_canvas_q = q_m >= VERIFY_ROWS
        q_n_cache = is_canvas_q.select(canvas_len, verify_len_q)

        last_row_idx = fx.min(row_base + fx.Int32(q_per_cta - 1), total_qg - fx.Int32(1))
        first_m = row_base // G
        last_m = last_row_idx // G
        has_v = first_m < VERIFY_ROWS
        max_vm = fx.min(last_m, VERIFY_ROWS - fx.Int32(1))
        max_v_len = fx.min(fx.max(anchor + max_vm + fx.Int32(1), fx.Int32(0)), KV_CAP)
        cta_has_canvas = last_m >= VERIFY_ROWS
        cta_n_cache = has_v.select(
            fx.max(max_v_len, cta_has_canvas.select(canvas_len, fx.Int32(0))), canvas_len
        )

        total_tiles = (cta_n_cache + fx.Int32(blk - 1)) // fx.Int32(blk)
        tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
        t_begin = split_id * tiles_per_split * fx.Int32(blk)
        t_end = fx.min((split_id + fx.Int32(1)) * tiles_per_split * fx.Int32(blk), cta_n_cache)

        neg = fx.Float32(-1e30)
        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)
        HQ_TOTAL = M * HQ
        do_cache = t_begin < t_end
        do_self = cta_has_canvas & (split_id == zero_i) & (CANVAS_ROWS > zero_i)

        if (~do_cache) & (~do_self):
            if w_active:
                if num_splits > fx.Int32(1):
                    if (lane < fx.Int32(16)) & (row_idx < total_qg):
                        pidx = split_id * HQ_TOTAL + q_m * HQ + q_h
                        PARTIAL_M[pidx] = neg
                        PARTIAL_L[pidx] = zero_f
                elif q_valid:
                    z8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32).to(elem_ty)
                    y_div = fx.logical_divide(
                        fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * D, 1))),
                        fx.make_layout(8, 1),
                    )
                    oa = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                    for d16 in range_constexpr(8):
                        _sv(oa, z8, y_div, (q_m * HQ + q_h) * fx.Int32(16) + d16 * 2 + lg)
        else:
            smem = fx.SharedAllocator().allocate(SfWmmaShared).peek()
            sk_div = fx.logical_divide(fx.make_view(smem.k_lds.ptr, fx.make_layout(k_lds_elems, 1)), fx.make_layout(8, 1))
            sv_div = fx.logical_divide(fx.make_view(smem.v_lds.ptr, fx.make_layout(v_lds_elems, 1)), fx.make_layout(8, 1))
            q_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * D, 1))), fx.make_layout(8, 1))
            kc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.make_view(K_CACHE, fx.make_layout(KV_CAP * HKV * (32 if const_expr(kv_int8) else D), 1))
                ),
                fx.make_layout(2 if const_expr(kv_int8) else 8, 1),
            )
            vc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.make_view(V_CACHE, fx.make_layout(KV_CAP * HKV * (32 if const_expr(kv_int8) else D), 1))
                ),
                fx.make_layout(2 if const_expr(kv_int8) else 8, 1),
            )
            kcur_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(K_CUR, fx.make_layout(M * HKV * D, 1))), fx.make_layout(8, 1))
            vcur_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(V_CUR, fx.make_layout(M * HKV * D, 1))), fx.make_layout(8, 1))
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = (
                fx.make_copy_atom(fx.rocdl.BufferCopy64b(cache_mod), 32)
                if const_expr(kv_int8)
                else fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            )
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z_bf = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
            q_regs = []
            q_vbase = (q_m * HQ + q_h) * fx.Int32(16) + lg
            for d16 in range_constexpr(8):
                qv = z_bf
                if q_valid:
                    qv = _lv(q_atom, q_div, q_vbase + fx.Int32(d16 * 2))
                q_regs.append(qv)

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            o_cur = [z_f for _ in range_constexpr(8)]
            m_old = neg
            l_old = zero_f
            scale_l2 = scale * fx.Float32(_LOG2E)
            last_vc = fx.max(t_end - fx.Int32(1), zero_i)
            last_vs = fx.max(VERIFY_ROWS + CANVAS_ROWS - fx.Int32(1), zero_i)

            k_regs = [fx.make_rmem_tensor(2 if const_expr(kv_int8) else 8, fx.Int32 if const_expr(kv_int8) else elem_ty) for _ in range(load_steps)]
            v_regs = [fx.make_rmem_tensor(2 if const_expr(kv_int8) else 8, fx.Int32 if const_expr(kv_int8) else elem_ty) for _ in range(load_steps)]
            k_self_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)] if const_expr(kv_int8) else k_regs
            v_self_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)] if const_expr(kv_int8) else v_regs
            kvs_regs = [fx.make_rmem_tensor(2, fx.Float16) for _ in range(load_steps)]

            def _issue_kv(base_row, kr, vr, kvsr):
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        raw = base_row + tk
                        kv_r = (raw < t_end).select(raw, last_vc)
                        src = (kv_r * HKV + hkv) * fx.Int32(16) + c8
                        fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                        fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])
                        if const_expr(kv_int8):
                            s_idx = (kv_r * HKV + hkv) * fx.Int32(4) + (c8 // fx.Int32(4))
                            sv2 = fx.Vector.from_elements([K_SCALE[s_idx], V_SCALE[s_idx]], fx.Float16)
                            fx.memref_store_vec(sv2, kvsr[st])

            def _store_kv(kr, vr, stage):
                k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        fx.copy(uni128, kr[st], fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                        tk_grp = tk // fx.Int32(8)
                        k_in_8 = tk % fx.Int32(8)
                        vv = fx.memref_load_vec(vr[st])
                        bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                        for e in range_constexpr(8):
                            bp[fx.Int32(e * 8)] = vv[e]

            def _store_kv_cache(kr, vr, kvsr, stage):
                if const_expr(not kv_int8):
                    _store_kv(kr, vr, stage)
                else:
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                    for st in range_constexpr(load_steps):
                        vid = fx.Int32(st * block_size) + tid
                        if vid < fx.Int32(n_vecs):
                            tk = vid // fx.Int32(16)
                            c8 = vid % fx.Int32(16)
                            sv2 = fx.memref_load_vec(kvsr[st])
                            kv_bf = _dequant_i8x8_to_bf16(fx.memref_load_vec(kr[st]), sv2[0])
                            vv_bf = _dequant_i8x8_to_bf16(fx.memref_load_vec(vr[st]), sv2[1])
                            _sv(uni128, kv_bf, sk_div, k_off + tk * fx.Int32(k_stride_v8) + c8)
                            tk_grp = tk // fx.Int32(8)
                            k_in_8 = tk % fx.Int32(8)
                            bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                            for e in range_constexpr(8):
                                bp[fx.Int32(e * 8)] = vv_bf[e]

            def _run_blk(blk_base, blk_lim, m_in, l_in, o_in, stage):
                oc = [o_in[i] for i in range_constexpr(8)]
                m_out = m_in
                l_out = l_in
                if w_active:
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off_v8 = stage * fx.Int32(v_buf_v8) if const_expr(n_stages == 2) else zero_i
                    fx.rocdl.sched_barrier(0)
                    sacc = [z_f for _ in range_constexpr(n_k16)]
                    for d16 in range_constexpr(8):
                        qv = q_regs[d16]
                        c_off = fx.Int32(d16 * 2) + lg
                        for t in range_constexpr(n_k16):
                            kv = _lv(uni128, sk_div, k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
                            sacc[t] = _wmma_bf16(kv, qv, sacc[t])
                    fx.rocdl.sched_barrier(0)

                    lmax = neg
                    for t in range_constexpr(n_k16):
                        vs = []
                        for e in range_constexpr(8):
                            kp = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8) + fx.Int32(e)
                            v = (q_valid & (kp < blk_lim)).select(sacc[t][e] * scale_l2, neg)
                            vs.append(v)
                            lmax = fx.max(lmax, v)
                        sacc[t] = fx.Vector.from_elements(vs, fx.Float32)

                    m_blk = fx.max(lmax, fx.shuffle_xor(lmax, 16, width=32))
                    blk_valid = m_blk > fx.Float32(-1e20)
                    m_eff = blk_valid.select(fx.max(m_in, m_blk), m_in)
                    alpha = (l_in > zero_f).select(_fast_exp2(m_in - m_eff), zero_f)
                    alpha = blk_valid.select(alpha, fx.Float32(1.0))
                    alpha_v = [fx.shuffle_idx(alpha, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                    for d16 in range_constexpr(8):
                        oc[d16] = fx.Vector.from_elements([oc[d16][e] * alpha_v[e] for e in range_constexpr(8)], fx.Float32)

                    p_arr = []
                    p_sum = zero_f
                    for t in range_constexpr(n_k16):
                        pvs = [blk_valid.select(_fast_exp2(sacc[t][e] - m_eff), zero_f) for e in range_constexpr(8)]
                        p_sum = p_sum + ((pvs[0] + pvs[1]) + (pvs[2] + pvs[3])) + ((pvs[4] + pvs[5]) + (pvs[6] + pvs[7]))
                        p_arr.append(fx.Vector.from_elements(pvs, fx.Float32).to(elem_ty))

                    fx.rocdl.sched_barrier(0)
                    for d16 in range_constexpr(8):
                        d_ch = fx.Int32(d16 * 16) + lw
                        acc_d = oc[d16]
                        for t in range_constexpr(n_k16):
                            v_grp = fx.Int32(t * 2) + lg
                            vv = _lv(uni128, sv_div, v_off_v8 + v_grp * fx.Int32(D) + d_ch)
                            acc_d = _wmma_bf16(p_arr[t], vv, acc_d)
                        oc[d16] = acc_d
                    fx.rocdl.sched_barrier(0)

                    p_sum_tot = p_sum + fx.shuffle_xor(p_sum, 16, width=32)
                    l_out = blk_valid.select(l_in * alpha + p_sum_tot, l_in)
                    m_out = m_eff
                return m_out, l_out, oc

            if do_cache:
                tk_c = fx.Int32(blk)
                _issue_kv(t_begin, k_regs, v_regs, kvs_regs)
                _store_kv_cache(k_regs, v_regs, kvs_regs, zero_i)
                _wg_barrier()
                st_idx = zero_i
                for t_base in fx.range(t_begin, t_end, blk):
                    t_next = t_base + tk_c
                    has_next = t_next < t_end
                    if const_expr(prefetch != 0):
                        if has_next:
                            _issue_kv(t_next, k_regs, v_regs, kvs_regs)
                    cur_s = (st_idx & fx.Int32(1)) if const_expr(n_stages == 2) else zero_i
                    m_old, l_old, o_cur = _run_blk(t_base, fx.min(t_end, q_n_cache), m_old, l_old, o_cur, cur_s)
                    if has_next:
                        if const_expr(n_stages == 2):
                            _store_kv_cache(k_regs, v_regs, kvs_regs, (st_idx + fx.Int32(1)) & fx.Int32(1))
                            _wg_barrier()
                        else:
                            _wg_barrier()
                            if const_expr(prefetch == 0):
                                _issue_kv(t_next, k_regs, v_regs, kvs_regs)
                            _store_kv_cache(k_regs, v_regs, kvs_regs, zero_i)
                            _wg_barrier()
                    st_idx = st_idx + fx.Int32(1)

            if do_self:
                if do_cache:
                    _wg_barrier()
                for s_base in fx.range(0, CANVAS_ROWS, blk):
                    for st in range_constexpr(load_steps):
                        vid = fx.Int32(st * block_size) + tid
                        if vid < fx.Int32(n_vecs):
                            tk = vid // fx.Int32(16)
                            c8 = vid % fx.Int32(16)
                            raw_r = VERIFY_ROWS + s_base + tk
                            cur_r = (raw_r < (VERIFY_ROWS + CANVAS_ROWS)).select(raw_r, last_vs)
                            src = (cur_r * HKV + hkv) * fx.Int32(16) + c8
                            fx.copy(q_atom, fx.slice(kcur_div, (None, src)), k_self_regs[st])
                            fx.copy(q_atom, fx.slice(vcur_div, (None, src)), v_self_regs[st])
                    _store_kv(k_self_regs, v_self_regs, zero_i)
                    _wg_barrier()
                    self_lim = is_canvas_q.select(CANVAS_ROWS, zero_i)
                    m_old, l_old, o_cur = _run_blk(s_base, self_lim, m_old, l_old, o_cur, zero_i)
                    _wg_barrier()

            if w_active:
                inv_l = (l_old > zero_f).select(fx.Float32(1.0) / l_old, zero_f)
                if num_splits > fx.Int32(1):
                    if (lane < fx.Int32(16)) & (row_idx < total_qg):
                        pidx = split_id * HQ_TOTAL + q_m * HQ + q_h
                        PARTIAL_M[pidx] = m_old
                        PARTIAL_L[pidx] = l_old
                    for e in range_constexpr(8):
                        r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                        if r_e < total_qg:
                            m_e = r_e // G
                            h_e = hkv * G + (r_e - m_e * G)
                            bp = PARTIAL_ACC + (split_id * HQ_TOTAL + m_e * HQ + h_e) * fx.Int32(D) + lw
                            for d16 in range_constexpr(8):
                                bp[fx.Int32(d16 * 16)] = o_cur[d16][e]
                else:
                    ilv = [fx.shuffle_idx(inv_l, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                    for e in range_constexpr(8):
                        r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                        if r_e < total_qg:
                            m_e = r_e // G
                            h_e = hkv * G + (r_e - m_e * G)
                            by = Y + (m_e * HQ + h_e) * fx.Int32(D) + lw
                            il = ilv[e]
                            for d16 in range_constexpr(8):
                                by[fx.Int32(d16 * 16)] = (o_cur[d16][e] * il).to(elem_ty)

    @flyc.jit
    def launch_i8(
        Q: fx.Pointer, K_CUR: fx.Pointer, V_CUR: fx.Pointer,
        K_CACHE: fx.Pointer, V_CACHE: fx.Pointer,
        K_SCALE: fx.Pointer, V_SCALE: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, KV_CAP: fx.Int32,
        scale: fx.Float32, VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
        num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        M = VERIFY_ROWS + CANVAS_ROWS
        G = HQ // HKV
        q_blks = (M * G + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        _sdpa_kv_sf_wmma_i8_kernel(
            Q, K_CUR, V_CUR, K_CACHE, V_CACHE, K_SCALE, V_SCALE, SEQ_LEN, Y,
            PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            HQ, HKV, KV_CAP, scale, VERIFY_ROWS, CANVAS_ROWS, num_splits,
        ).launch(grid=(q_blks * HKV, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args_i8():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.Int32), p(fx.Int32), p(fx.Float16), p(fx.Float16), p(fx.Int32),
            p(fx.BFloat16), p(fx.Float32), p(fx.Float32), p(fx.Float32),
            fx.Int32(8), fx.Int32(2), fx.Int32(4096),
            fx.Float32(0.0883883476), fx.Int32(8), fx.Int32(16), fx.Int32(16),
            fx.Stream(None),
        )

    return launch_i8, sample_args_i8



def make_sdpa_kv_sf_wmma_launcher(
    dtype_str: str = "bf16",
    blk: int = 16,
    warps_per_cta: int = 6,
    block_size: int = 256,
    cache_mod: int = 1,
    prefetch: int = 1,
    double_lds: int = 1,
    kv_int8: bool = False,
):
    """RDNA4 gfx1201 BF16 WMMA Split-K mixed attention for Zaya single-forward (D=128).

    Uses S^T = K @ Q^T and O^T += V^T @ P so P stays in registers with zero LDS transpose
    and a single shuffle_xor(16) per block for online softmax. With warps_per_cta=6 (96
    query vectors = M=24 x GQA=4), each CTA handles all 24 rows for 1 KV head (1.0x HBM
    read). Double-buffered LDS overlaps next tile DRAM reads with current WMMA compute.
    When num_splits > 1, FP32 partials use layout [num_splits, M * HQ, 128] so
    loom_decode_combine_bf16 is reused directly.
    """
    if kv_int8:
        return _make_sdpa_kv_sf_wmma_i8_launcher(dtype_str, blk, warps_per_cta, block_size, cache_mod, prefetch, double_lds, True)
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert block_size == 256
    assert warps_per_cta in (6, 8)
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    D = 128
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    v_buf = (n_k16 * 2) * D * 8
    n_stages = 2 if (double_lds and prefetch) else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    v_buf_v8 = v_buf // 8
    n_vecs = blk * 16
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16

    def _lv(copy_atom, div_tensor, idx):
        r = fx.make_rmem_tensor(8, elem_ty)
        fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
        return fx.memref_load_vec(r)

    def _sv(copy_atom, val, div_tensor, idx):
        r = fx.make_rmem_tensor(8, elem_ty)
        fx.memref_store_vec(val, r)
        fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))

    def _wmma_bf16(a, b, acc):
        c = acc.ir_value()
        v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        return fx.Vector(
            rocdl.wmma_f32_16x16x16_bf16_(
                c.type,
                arith.bitcast(v8i16, a.ir_value()),
                arith.bitcast(v8i16, b.ir_value()),
                c,
            )
        )

    @fx.struct
    class SfWmmaShared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_sf_wmma_kernel(
        Q: fx.Pointer, K_CUR: fx.Pointer, V_CUR: fx.Pointer,
        K_CACHE: fx.Pointer, V_CACHE: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, KV_CAP: fx.Int32,
        scale: fx.Float32, VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
        num_splits: fx.Int32,
    ):
        blk_x = fx.block_idx.x
        split_id = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)

        M = VERIFY_ROWS + CANVAS_ROWS
        G = HQ // HKV
        total_qg = M * G
        q_blks = (total_qg + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        q_blk = blk_x % q_blks
        hkv = blk_x // q_blks

        w_active = warp < fx.Int32(warps_per_cta)
        w_safe = w_active.select(warp, fx.Int32(0))
        row_base = q_blk * fx.Int32(q_per_cta)
        row_idx = row_base + w_safe * fx.Int32(16) + lw
        q_valid = w_active & (row_idx < total_qg)
        row_safe = q_valid.select(row_idx, fx.Int32(0))
        q_m = row_safe // G
        q_h = hkv * G + (row_safe - q_m * G)

        seq_len = SEQ_LEN[0]
        anchor = seq_len - VERIFY_ROWS
        canvas_len = fx.min(fx.max(anchor + fx.Int32(1), fx.Int32(0)), KV_CAP)
        verify_len_q = fx.min(fx.max(anchor + q_m + fx.Int32(1), fx.Int32(0)), KV_CAP)
        is_canvas_q = q_m >= VERIFY_ROWS
        q_n_cache = is_canvas_q.select(canvas_len, verify_len_q)

        last_row_idx = fx.min(row_base + fx.Int32(q_per_cta - 1), total_qg - fx.Int32(1))
        first_m = row_base // G
        last_m = last_row_idx // G
        has_v = first_m < VERIFY_ROWS
        max_vm = fx.min(last_m, VERIFY_ROWS - fx.Int32(1))
        max_v_len = fx.min(fx.max(anchor + max_vm + fx.Int32(1), fx.Int32(0)), KV_CAP)
        cta_has_canvas = last_m >= VERIFY_ROWS
        cta_n_cache = has_v.select(
            fx.max(max_v_len, cta_has_canvas.select(canvas_len, fx.Int32(0))), canvas_len
        )

        total_tiles = (cta_n_cache + fx.Int32(blk - 1)) // fx.Int32(blk)
        tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
        t_begin = split_id * tiles_per_split * fx.Int32(blk)
        t_end = fx.min((split_id + fx.Int32(1)) * tiles_per_split * fx.Int32(blk), cta_n_cache)

        neg = fx.Float32(-1e30)
        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)
        HQ_TOTAL = M * HQ
        do_cache = t_begin < t_end
        do_self = cta_has_canvas & (split_id == zero_i) & (CANVAS_ROWS > zero_i)

        if (~do_cache) & (~do_self):
            if w_active:
                if num_splits > fx.Int32(1):
                    if (lane < fx.Int32(16)) & (row_idx < total_qg):
                        pidx = split_id * HQ_TOTAL + q_m * HQ + q_h
                        PARTIAL_M[pidx] = neg
                        PARTIAL_L[pidx] = zero_f
                elif q_valid:
                    z8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32).to(elem_ty)
                    y_div = fx.logical_divide(
                        fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * D, 1))),
                        fx.make_layout(8, 1),
                    )
                    oa = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                    for d16 in range_constexpr(8):
                        _sv(oa, z8, y_div, (q_m * HQ + q_h) * fx.Int32(16) + d16 * 2 + lg)
        else:
            smem = fx.SharedAllocator().allocate(SfWmmaShared).peek()
            sk_div = fx.logical_divide(fx.make_view(smem.k_lds.ptr, fx.make_layout(k_lds_elems, 1)), fx.make_layout(8, 1))
            sv_div = fx.logical_divide(fx.make_view(smem.v_lds.ptr, fx.make_layout(v_lds_elems, 1)), fx.make_layout(8, 1))
            q_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * D, 1))), fx.make_layout(8, 1))
            kc_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(K_CACHE, fx.make_layout(KV_CAP * HKV * D, 1))), fx.make_layout(8, 1))
            vc_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(V_CACHE, fx.make_layout(KV_CAP * HKV * D, 1))), fx.make_layout(8, 1))
            kcur_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(K_CUR, fx.make_layout(M * HKV * D, 1))), fx.make_layout(8, 1))
            vcur_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(V_CUR, fx.make_layout(M * HKV * D, 1))), fx.make_layout(8, 1))
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z_bf = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
            q_regs = []
            q_vbase = (q_m * HQ + q_h) * fx.Int32(16) + lg
            for d16 in range_constexpr(8):
                qv = z_bf
                if q_valid:
                    qv = _lv(q_atom, q_div, q_vbase + fx.Int32(d16 * 2))
                q_regs.append(qv)

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            o_cur = [z_f for _ in range_constexpr(8)]
            m_old = neg
            l_old = zero_f
            scale_l2 = scale * fx.Float32(_LOG2E)
            last_vc = fx.max(t_end - fx.Int32(1), zero_i)
            last_vs = fx.max(VERIFY_ROWS + CANVAS_ROWS - fx.Int32(1), zero_i)

            k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
            v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]

            def _issue_kv(base_row, kr, vr):
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        raw = base_row + tk
                        kv_r = (raw < t_end).select(raw, last_vc)
                        src = (kv_r * HKV + hkv) * fx.Int32(16) + c8
                        fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                        fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])

            def _store_kv(kr, vr, stage):
                k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        fx.copy(uni128, kr[st], fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                        tk_grp = tk // fx.Int32(8)
                        k_in_8 = tk % fx.Int32(8)
                        vv = fx.memref_load_vec(vr[st])
                        bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                        for e in range_constexpr(8):
                            bp[fx.Int32(e * 8)] = vv[e]

            def _run_blk(blk_base, blk_lim, m_in, l_in, o_in, stage):
                oc = [o_in[i] for i in range_constexpr(8)]
                m_out = m_in
                l_out = l_in
                if w_active:
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off_v8 = stage * fx.Int32(v_buf_v8) if const_expr(n_stages == 2) else zero_i
                    fx.rocdl.sched_barrier(0)
                    sacc = [z_f for _ in range_constexpr(n_k16)]
                    for d16 in range_constexpr(8):
                        qv = q_regs[d16]
                        c_off = fx.Int32(d16 * 2) + lg
                        for t in range_constexpr(n_k16):
                            kv = _lv(uni128, sk_div, k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
                            sacc[t] = _wmma_bf16(kv, qv, sacc[t])
                    fx.rocdl.sched_barrier(0)

                    lmax = neg
                    for t in range_constexpr(n_k16):
                        vs = []
                        for e in range_constexpr(8):
                            kp = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8) + fx.Int32(e)
                            v = (q_valid & (kp < blk_lim)).select(sacc[t][e] * scale_l2, neg)
                            vs.append(v)
                            lmax = fx.max(lmax, v)
                        sacc[t] = fx.Vector.from_elements(vs, fx.Float32)

                    m_blk = fx.max(lmax, fx.shuffle_xor(lmax, 16, width=32))
                    blk_valid = m_blk > fx.Float32(-1e20)
                    m_eff = blk_valid.select(fx.max(m_in, m_blk), m_in)
                    alpha = (l_in > zero_f).select(_fast_exp2(m_in - m_eff), zero_f)
                    alpha = blk_valid.select(alpha, fx.Float32(1.0))
                    alpha_v = [fx.shuffle_idx(alpha, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                    for d16 in range_constexpr(8):
                        oc[d16] = fx.Vector.from_elements([oc[d16][e] * alpha_v[e] for e in range_constexpr(8)], fx.Float32)

                    p_arr = []
                    p_sum = zero_f
                    for t in range_constexpr(n_k16):
                        pvs = [blk_valid.select(_fast_exp2(sacc[t][e] - m_eff), zero_f) for e in range_constexpr(8)]
                        p_sum = p_sum + ((pvs[0] + pvs[1]) + (pvs[2] + pvs[3])) + ((pvs[4] + pvs[5]) + (pvs[6] + pvs[7]))
                        p_arr.append(fx.Vector.from_elements(pvs, fx.Float32).to(elem_ty))

                    fx.rocdl.sched_barrier(0)
                    for d16 in range_constexpr(8):
                        d_ch = fx.Int32(d16 * 16) + lw
                        acc_d = oc[d16]
                        for t in range_constexpr(n_k16):
                            v_grp = fx.Int32(t * 2) + lg
                            vv = _lv(uni128, sv_div, v_off_v8 + v_grp * fx.Int32(D) + d_ch)
                            acc_d = _wmma_bf16(p_arr[t], vv, acc_d)
                        oc[d16] = acc_d
                    fx.rocdl.sched_barrier(0)

                    p_sum_tot = p_sum + fx.shuffle_xor(p_sum, 16, width=32)
                    l_out = blk_valid.select(l_in * alpha + p_sum_tot, l_in)
                    m_out = m_eff
                return m_out, l_out, oc

            if do_cache:
                tk_c = fx.Int32(blk)
                _issue_kv(t_begin, k_regs, v_regs)
                _store_kv(k_regs, v_regs, zero_i)
                _wg_barrier()
                st_idx = zero_i
                for t_base in fx.range(t_begin, t_end, blk):
                    t_next = t_base + tk_c
                    has_next = t_next < t_end
                    if const_expr(prefetch != 0):
                        if has_next:
                            _issue_kv(t_next, k_regs, v_regs)
                    cur_s = (st_idx & fx.Int32(1)) if const_expr(n_stages == 2) else zero_i
                    m_old, l_old, o_cur = _run_blk(t_base, fx.min(t_end, q_n_cache), m_old, l_old, o_cur, cur_s)
                    if has_next:
                        if const_expr(n_stages == 2):
                            _store_kv(k_regs, v_regs, (st_idx + fx.Int32(1)) & fx.Int32(1))
                            _wg_barrier()
                        else:
                            _wg_barrier()
                            if const_expr(prefetch == 0):
                                _issue_kv(t_next, k_regs, v_regs)
                            _store_kv(k_regs, v_regs, zero_i)
                            _wg_barrier()
                    st_idx = st_idx + fx.Int32(1)

            if do_self:
                if do_cache:
                    _wg_barrier()
                for s_base in fx.range(0, CANVAS_ROWS, blk):
                    for st in range_constexpr(load_steps):
                        vid = fx.Int32(st * block_size) + tid
                        if vid < fx.Int32(n_vecs):
                            tk = vid // fx.Int32(16)
                            c8 = vid % fx.Int32(16)
                            raw_r = VERIFY_ROWS + s_base + tk
                            cur_r = (raw_r < (VERIFY_ROWS + CANVAS_ROWS)).select(raw_r, last_vs)
                            src = (cur_r * HKV + hkv) * fx.Int32(16) + c8
                            fx.copy(q_atom, fx.slice(kcur_div, (None, src)), k_regs[st])
                            fx.copy(q_atom, fx.slice(vcur_div, (None, src)), v_regs[st])
                    _store_kv(k_regs, v_regs, zero_i)
                    _wg_barrier()
                    self_lim = is_canvas_q.select(CANVAS_ROWS, zero_i)
                    m_old, l_old, o_cur = _run_blk(s_base, self_lim, m_old, l_old, o_cur, zero_i)
                    _wg_barrier()

            if w_active:
                inv_l = (l_old > zero_f).select(fx.Float32(1.0) / l_old, zero_f)
                if num_splits > fx.Int32(1):
                    if (lane < fx.Int32(16)) & (row_idx < total_qg):
                        pidx = split_id * HQ_TOTAL + q_m * HQ + q_h
                        PARTIAL_M[pidx] = m_old
                        PARTIAL_L[pidx] = l_old
                    for e in range_constexpr(8):
                        r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                        if r_e < total_qg:
                            m_e = r_e // G
                            h_e = hkv * G + (r_e - m_e * G)
                            bp = PARTIAL_ACC + (split_id * HQ_TOTAL + m_e * HQ + h_e) * fx.Int32(D) + lw
                            for d16 in range_constexpr(8):
                                bp[fx.Int32(d16 * 16)] = o_cur[d16][e]
                else:
                    ilv = [fx.shuffle_idx(inv_l, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                    for e in range_constexpr(8):
                        r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                        if r_e < total_qg:
                            m_e = r_e // G
                            h_e = hkv * G + (r_e - m_e * G)
                            by = Y + (m_e * HQ + h_e) * fx.Int32(D) + lw
                            il = ilv[e]
                            for d16 in range_constexpr(8):
                                by[fx.Int32(d16 * 16)] = (o_cur[d16][e] * il).to(elem_ty)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K_CUR: fx.Pointer, V_CUR: fx.Pointer,
        K_CACHE: fx.Pointer, V_CACHE: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, KV_CAP: fx.Int32,
        scale: fx.Float32, VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
        num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        M = VERIFY_ROWS + CANVAS_ROWS
        G = HQ // HKV
        q_blks = (M * G + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        _sdpa_kv_sf_wmma_kernel(
            Q, K_CUR, V_CUR, K_CACHE, V_CACHE, SEQ_LEN, Y,
            PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            HQ, HKV, KV_CAP, scale, VERIFY_ROWS, CANVAS_ROWS, num_splits,
        ).launch(grid=(q_blks * HKV, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16), p(fx.Float32), p(fx.Float32), p(fx.Float32),
            fx.Int32(8), fx.Int32(2), fx.Int32(4096),
            fx.Float32(0.0883883476), fx.Int32(8), fx.Int32(16), fx.Int32(16),
            fx.Stream(None),
        )

    return launch, sample_args

# ---------------------------------------------------------------------------
# Fused CCA mix + state update
# ---------------------------------------------------------------------------

def make_cca_launcher(dtype_str: str = "bf16"):
    assert dtype_str == "bf16"
    block_size = 128

    @fx.struct
    class CcaShared:
        z0: fx.Array[fx.Float32, 128, 16]
        z1: fx.Array[fx.Float32, 128, 16]
        vals: fx.Array[fx.Float32, 128, 16]
        aux: fx.Array[fx.Float32, 2, 16]

    @flyc.kernel
    def _cca_kernel(
        QRAW: fx.Pointer, KRAW: fx.Pointer, VCUR: fx.Pointer, VDEL: fx.Pointer,
        DEPTH_W: fx.Pointer, DEPTH_B: fx.Pointer, GROUP_W: fx.Pointer, GROUP_B: fx.Pointer,
        TEMP: fx.Pointer, COS: fx.Pointer, SIN: fx.Pointer, POS: fx.Pointer,
        STATE_CONV: fx.Pointer, STATE_V: fx.Pointer,
        QOUT: fx.Pointer, KOUT: fx.Pointer, VOUT: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, ROT: fx.Int32,
        STATE_W: fx.Int32, STATE_W_V: fx.Int32,
        VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
    ):
        tid = fx.thread_idx.x
        m = fx.block_idx.x
        g = fx.block_idx.y
        D = fx.Int32(128)
        q_dim = HQ * D
        kv_dim = HKV * D
        gqa = HQ // HKV
        kv_half = kv_dim // fx.Int32(2)
        total_heads = HQ + HKV
        C = total_heads * D
        is_q = g < HQ
        is_k = g >= HQ
        kvh_k = fx.max(g - HQ, fx.Int32(0))
        qh_clamped = fx.min(g, HQ - fx.Int32(1))
        kvh_q = qh_clamped // gqa

        pos = POS[m]
        pos_use = fx.max(pos, fx.Int32(0))
        is_canvas = (CANVAS_ROWS > fx.Int32(0)) & (m >= VERIFY_ROWS)
        c_idx = m - VERIFY_ROWS
        pm1 = fx.max(m - fx.Int32(1), fx.Int32(0))
        pm2 = fx.max(m - fx.Int32(2), fx.Int32(0))
        pos_m1 = POS[pm1]
        pos_m2 = POS[pm2]
        adj1 = (pos >= fx.Int32(0)) & (m >= fx.Int32(1)) & (pos_m1 == pos - fx.Int32(1))
        adj2 = (pos >= fx.Int32(0)) & (m >= fx.Int32(2)) & (pos_m1 == pos - fx.Int32(1)) & (pos_m2 == pos - fx.Int32(2))
        row1_canvas = (c_idx == fx.Int32(0)).select(fx.Int32(0), pm1)
        row2_canvas = (c_idx == fx.Int32(1)).select(fx.Int32(0), pm2)
        row1_idx = is_canvas.select(row1_canvas, pm1)
        row2_idx = is_canvas.select(row2_canvas, pm2)
        use_row1 = is_canvas | adj1
        use_row2 = (is_canvas & (c_idx >= fx.Int32(1))) | adj2
        slot1 = (pos_use + STATE_W - fx.Int32(1)) % STATE_W
        slot2 = (pos_use + STATE_W - fx.Int32(2)) % STATE_W
        slot_v = (pos_use + STATE_W_V - fx.Int32(1)) % STATE_W_V

        if g < total_heads:
            smem = fx.SharedAllocator().allocate(CcaShared).peek()
            ch = g * D + tid
            raw0 = is_q.select(QRAW[m * q_dim + qh_clamped * D + tid],
                               KRAW[m * kv_dim + kvh_k * D + tid]).to(fx.Float32)
            raw1 = is_q.select(QRAW[row1_idx * q_dim + qh_clamped * D + tid],
                               KRAW[row1_idx * kv_dim + kvh_k * D + tid]).to(fx.Float32)
            raw2 = is_q.select(QRAW[row2_idx * q_dim + qh_clamped * D + tid],
                               KRAW[row2_idx * kv_dim + kvh_k * D + tid]).to(fx.Float32)
            st1 = STATE_CONV[slot1 * C + g * D + tid].to(fx.Float32)
            st2 = STATE_CONV[slot2 * C + g * D + tid].to(fx.Float32)
            r0v = raw0
            r1v = use_row1.select(raw1, st1)
            r2v = use_row2.select(raw2, st2)
            wd0v = DEPTH_W[ch * fx.Int32(2)].to(fx.Float32)
            wd1v = DEPTH_W[ch * fx.Int32(2) + fx.Int32(1)].to(fx.Float32)
            bdv = DEPTH_B[ch].to(fx.Float32)
            # Depthwise conv intermediates z0/z1 are shared across all output channels:
            # compute each tap once per thread before the group-conv matrix-vector pass.
            z0v = wd0v * r2v + wd1v * r1v + bdv
            z1v = wd0v * r1v + wd1v * r0v + bdv
            smem.z0[tid] = z0v
            smem.z1[tid] = z1v
            fx.gpu.barrier()

            c_out = g * D + tid
            acc = GROUP_B[c_out].to(fx.Float32)
            for i in fx.range(0, fx.Int32(128), 1):
                z0 = smem.z0[i]
                z1 = smem.z1[i]
                wbase = (c_out * fx.Int32(128) + i) * fx.Int32(2)
                gw0 = GROUP_W[wbase].to(fx.Float32)
                gw1 = GROUP_W[wbase + fx.Int32(1)].to(fx.Float32)
                acc = acc + gw0 * z0 + gw1 * z1

            q_res = (QRAW[m * q_dim + qh_clamped * D + tid].to(fx.Float32) +
                     KRAW[m * kv_dim + kvh_q * D + tid].to(fx.Float32)) * fx.Float32(0.5)
            mean_q = fx.Float32(0.0)
            for hh in fx.range(0, gqa, 1):
                mean_q = mean_q + QRAW[m * q_dim + (kvh_k * gqa + hh) * D + tid].to(fx.Float32)
            mean_q = mean_q / gqa.to(fx.Float32)
            k_res = (mean_q + KRAW[m * kv_dim + kvh_k * D + tid].to(fx.Float32)) * fx.Float32(0.5)
            pre = acc + is_q.select(q_res, k_res)
            smem.vals[tid] = pre
            fx.gpu.barrier()
            if tid == 0:
                sumsq = fx.Float32(0.0)
                for i in fx.range(0, fx.Int32(128), 1):
                    v = smem.vals[i]
                    sumsq = sumsq + v * v
                norm = fmath.sqrt(sumsq)
                denom = fx.max(norm, fx.Float32(_BF16_EPS))
                smem.aux[0] = fx.Float32(11.313708498984761) / denom
            fx.gpu.barrier()
            inv_norm = smem.aux[0]
            val = pre * inv_norm
            temp_f = is_k.select(TEMP[kvh_k].to(fx.Float32), fx.Float32(1.0))
            val = val * temp_f
            smem.vals[tid] = val
            fx.gpu.barrier()

            valid_pos = pos >= fx.Int32(0)
            pos_safe = valid_pos.select(pos, fx.Int32(0))
            half_rot = ROT // fx.Int32(2)
            in_rot = tid < ROT
            first_half = tid < half_rot
            partner = first_half.select(tid + half_rot, tid - half_rot)
            partner_safe = fx.min(fx.max(partner, fx.Int32(0)), fx.Int32(127))
            pval = smem.vals[partner_safe]
            cidx = pos_safe * ROT + tid
            cv = COS[cidx].to(fx.Float32)
            sv = SIN[cidx].to(fx.Float32)
            rot = first_half.select(val * cv - pval * sv, val * cv + pval * sv)
            out_val = fx.BFloat16((valid_pos & in_rot).select(rot, val))
            if is_q:
                QOUT[(m * HQ + g) * D + tid] = out_val
            else:
                KOUT[(m * HKV + kvh_k) * D + tid] = out_val
            if M == fx.Int32(1):
                if pos >= fx.Int32(0):
                    # AR decode: fold cca_state's ring write into this head CTA.
                    state_slot = pos % STATE_W
                    STATE_CONV[state_slot * C + g * D + tid] = raw0.to(fx.BFloat16)
        else:
            total_v = kv_dim
            for idx in fx.range(tid, total_v, fx.Int32(128)):
                use_cur = idx < kv_half
                j = fx.max(idx - kv_half, fx.Int32(0))
                j_safe = fx.min(j, fx.max(kv_half - fx.Int32(1), fx.Int32(0)))
                cur_safe = fx.min(idx, fx.max(kv_half - fx.Int32(1), fx.Int32(0)))
                cur_val = VCUR[m * kv_half + cur_safe].to(fx.Float32)
                del_prev = VDEL[row1_idx * kv_half + j_safe].to(fx.Float32)
                del_state = STATE_V[slot_v * kv_half + j_safe].to(fx.Float32)
                del_val = use_row1.select(del_prev, del_state)
                vout = use_cur.select(cur_val, del_val)
                VOUT[m * total_v + idx] = fx.BFloat16(vout)
                if M == fx.Int32(1):
                    if (pos >= fx.Int32(0)) & (idx < kv_half):
                        state_slot_v = pos % STATE_W_V
                        STATE_V[state_slot_v * kv_half + idx] = VDEL[m * kv_half + idx]

    @flyc.jit
    def launch(
        QRAW: fx.Pointer, KRAW: fx.Pointer, VCUR: fx.Pointer, VDEL: fx.Pointer,
        DEPTH_W: fx.Pointer, DEPTH_B: fx.Pointer, GROUP_W: fx.Pointer, GROUP_B: fx.Pointer,
        TEMP: fx.Pointer, COS: fx.Pointer, SIN: fx.Pointer, POS: fx.Pointer,
        STATE_CONV: fx.Pointer, STATE_V: fx.Pointer,
        QOUT: fx.Pointer, KOUT: fx.Pointer, VOUT: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, ROT: fx.Int32,
        STATE_W: fx.Int32, STATE_W_V: fx.Int32,
        VERIFY_ROWS: fx.Int32, CANVAS_ROWS: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _cca_kernel(
            QRAW, KRAW, VCUR, VDEL, DEPTH_W, DEPTH_B, GROUP_W, GROUP_B,
            TEMP, COS, SIN, POS, STATE_CONV, STATE_V, QOUT, KOUT, VOUT,
            M, HQ, HKV, ROT, STATE_W, STATE_W_V, VERIFY_ROWS, CANVAS_ROWS,
        ).launch(grid=(fx.max(M, fx.Int32(1)), HQ + HKV + fx.Int32(1), 1),
                 block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(8), fx.Int32(2), fx.Int32(64),
            fx.Int32(16), fx.Int32(16), fx.Int32(0), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args



def make_cca_state_launcher(dtype_str: str = "bf16"):
    assert dtype_str == "bf16"
    block_size = 128

    @fx.struct
    class StateShared:
        idx: fx.Array[fx.Int32, 2, 16]

    @flyc.kernel
    def _cca_state_kernel(
        QRAW: fx.Pointer, KRAW: fx.Pointer, VDEL: fx.Pointer, POS: fx.Pointer,
        STATE_CONV: fx.Pointer, STATE_V: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32,
        STATE_W: fx.Int32, STATE_W_V: fx.Int32, WRITE_ROWS: fx.Int32,
    ):
        tid = fx.thread_idx.x
        D = fx.Int32(128)
        q_dim = HQ * D
        kv_dim = HKV * D
        C = (HQ + HKV) * D
        kv_half = kv_dim // fx.Int32(2)

        if WRITE_ROWS > fx.Int32(0):
            for r in fx.range(0, WRITE_ROWS, 1):
                pos = POS[r]
                slot = pos % STATE_W
                slot_v = pos % STATE_W_V
                for c in fx.range(tid, C, fx.Int32(128)):
                    in_q = c < q_dim
                    q_c = fx.min(c, q_dim - fx.Int32(1))
                    k_c = fx.max(c - q_dim, fx.Int32(0))
                    raw = in_q.select(QRAW[r * q_dim + q_c], KRAW[r * kv_dim + k_c])
                    STATE_CONV[slot * C + c] = raw
                for j in fx.range(tid, kv_half, fx.Int32(128)):
                    STATE_V[slot_v * kv_half + j] = VDEL[r * kv_half + j]
        else:
            smem = fx.SharedAllocator().allocate(StateShared).peek()
            if tid == 0:
                last = fx.Int32(-1)
                prev = fx.Int32(-1)
                for mi in fx.range(0, M, 1):
                    ok = POS[mi] >= fx.Int32(0)
                    prev = ok.select(last, prev)
                    last = ok.select(mi, last)
                smem.idx[0] = last
                smem.idx[1] = prev
            fx.gpu.barrier()
            L = smem.idx[0]
            L2 = smem.idx[1]
            L_safe = fx.max(L, fx.Int32(0))
            L2_safe = fx.max(L2, fx.Int32(0))
            posL = POS[L_safe]
            posL2 = POS[L2_safe]
            slotL = fx.max(posL, fx.Int32(0)) % STATE_W
            slotL2 = fx.max(posL2, fx.Int32(0)) % STATE_W
            slotLv = fx.max(posL, fx.Int32(0)) % STATE_W_V
            for c in fx.range(tid, C, fx.Int32(128)):
                in_q = c < q_dim
                q_c = fx.min(c, q_dim - fx.Int32(1))
                k_c = fx.max(c - q_dim, fx.Int32(0))
                raw1 = fx.Float32(in_q.select(
                    QRAW[L_safe * q_dim + q_c], KRAW[L_safe * kv_dim + k_c]))
                raw2 = fx.Float32(in_q.select(
                    QRAW[L2_safe * q_dim + q_c], KRAW[L2_safe * kv_dim + k_c]))
                if L >= fx.Int32(0):
                    STATE_CONV[slotL * C + c] = raw1.to(fx.BFloat16)
                if L2 >= fx.Int32(0):
                    STATE_CONV[slotL2 * C + c] = raw2.to(fx.BFloat16)
            for j in fx.range(tid, kv_half, fx.Int32(128)):
                if L >= fx.Int32(0):
                    STATE_V[slotLv * kv_half + j] = VDEL[L_safe * kv_half + j].to(fx.BFloat16)

    @flyc.jit
    def launch(
        QRAW: fx.Pointer, KRAW: fx.Pointer, VDEL: fx.Pointer, POS: fx.Pointer,
        STATE_CONV: fx.Pointer, STATE_V: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32,
        STATE_W: fx.Int32, STATE_W_V: fx.Int32, WRITE_ROWS: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _cca_state_kernel(
            QRAW, KRAW, VDEL, POS, STATE_CONV, STATE_V,
            M, HQ, HKV, STATE_W, STATE_W_V, WRITE_ROWS,
        ).launch(grid=(1, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(8), fx.Int32(2),
            fx.Int32(16), fx.Int32(16), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args



# ---------------------------------------------------------------------------
# Fused router MLP
# ---------------------------------------------------------------------------

def make_router_down_launcher(dtype_str: str = "bf16", warps_per_block: int = 4,
                              rows_per_warp: int = 4, tile_m: int = 1,
                              cache_mod: int = 0, k_unroll: int = 1):
    """Down projection [M,K] x [256,K]^T + bias (+ EDA carry) -> RH_OUT [M,256].

    Splits the 256 output rows across CTAs so M=1 decode uses many SMs instead of
    one 16-warp CTA. `tile_m > 1` reuses each weight load across a small token tile
    (used for MTP/prefill where many tokens route through the same layer).
    Per-row fdot2 accumulation order matches the old fused router.
    """
    assert dtype_str == "bf16"
    assert tile_m >= 1 and rows_per_warp >= 1 and k_unroll in (1, 2)
    R = 256
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rows_per_warp
    assert R % rows_per_cta == 0
    vec_w = 8

    from flydsl._mlir import ir as _ir

    def _load_vec(copy_atom, div_tensor, idx):
        r = fx.make_rmem_tensor(vec_w, fx.BFloat16)
        fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
        return fx.memref_load_vec(r)

    def _dot8(av, bv, acc):
        f32_ir = _ir.F32Type.get()
        cur = acc.ir_value() if hasattr(acc, "ir_value") else acc
        for pair in fx.range_constexpr(4):
            a2 = fx.Vector.from_elements([av[pair * 2], av[pair * 2 + 1]], fx.BFloat16)
            b2 = fx.Vector.from_elements([bv[pair * 2], bv[pair * 2 + 1]], fx.BFloat16)
            cur = fx.rocdl.fdot2_f32_bf16(f32_ir, a2.ir_value(), b2.ir_value(), cur, clamp=False).result
        return fx.Float32(cur)

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _router_down_kernel(
        HIDDEN: fx.Pointer, DW: fx.Pointer, DB: fx.Pointer,
        PREV: fx.Pointer, RSCALE: fx.Pointer, RH_OUT: fx.Pointer,
        M: fx.Int32, K: fx.Int32, use_eda: fx.Int32,
    ):
        m_base = fx.block_idx.x * fx.Int32(tile_m)
        row0 = fx.block_idx.y * fx.Int32(rows_per_cta)
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if m_base < M:
            k_vec = K // fx.Int32(vec_w)
            hidden_t = fx.rocdl.make_buffer_tensor(fx.make_view(HIDDEN, fx.make_layout(M * K, 1)))
            dw_t = fx.rocdl.make_buffer_tensor(fx.make_view(DW, fx.make_layout(R * K, 1)))
            hidden_div = fx.logical_divide(hidden_t, fx.make_layout(vec_w, 1))
            dw_div = fx.logical_divide(dw_t, fx.make_layout(vec_w, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 16)

            r0 = row0 + warp * fx.Int32(rows_per_warp)
            z = fx.Float32(0.0)
            n_acc = rows_per_warp * tile_m

            if fx.const_expr(k_unroll == 2):
                def _body2(kv, state):
                    na = list(state)
                    kv2 = kv + fx.Int32(32)
                    has2 = kv2 < k_vec
                    wv0 = [_load_vec(w_atom, dw_div, (r0 + fx.Int32(r)) * k_vec + kv)
                           for r in range_constexpr(rows_per_warp)]
                    wv1 = [_load_vec(w_atom, dw_div, (r0 + fx.Int32(r)) * k_vec + has2.select(kv2, kv))
                           for r in range_constexpr(rows_per_warp)]
                    for t in range_constexpr(tile_m):
                        mt = m_base + fx.Int32(t)
                        xv0 = _load_vec(x_atom, hidden_div, mt * k_vec + kv)
                        xv1 = _load_vec(x_atom, hidden_div, mt * k_vec + has2.select(kv2, kv))
                        bi = t * rows_per_warp
                        for r in range_constexpr(rows_per_warp):
                            v = _dot8(xv0, wv0[r], na[bi + r])
                            v2 = _dot8(xv1, wv1[r], v)
                            na[bi + r] = has2.select(v2, v)
                    return na

                accs = _scf_for_f32(lane, k_vec, fx.Int32(64),
                                    [z for _ in range_constexpr(n_acc)], _body2)
            else:
                def _body(kv, state):
                    na = list(state)
                    wv = [_load_vec(w_atom, dw_div, (r0 + fx.Int32(r)) * k_vec + kv)
                          for r in range_constexpr(rows_per_warp)]
                    for t in range_constexpr(tile_m):
                        mt = m_base + fx.Int32(t)
                        xv = _load_vec(x_atom, hidden_div, mt * k_vec + kv)
                        bi = t * rows_per_warp
                        for r in range_constexpr(rows_per_warp):
                            na[bi + r] = _dot8(xv, wv[r], na[bi + r])
                    return na

                accs = _scf_for_f32(lane, k_vec, fx.Int32(32),
                                    [z for _ in range_constexpr(n_acc)], _body)

            for t in range_constexpr(tile_m):
                mt = m_base + fx.Int32(t)
                for r in range_constexpr(rows_per_warp):
                    row = r0 + fx.Int32(r)
                    sval = fx.coop.warp_sum(accs[t * rows_per_warp + r], width=32)
                    if lane == 0:
                        val = sval + DB[row].to(fx.Float32)
                        if use_eda != 0:
                            val = val + PREV[mt * fx.Int32(256) + row].to(fx.Float32) * RSCALE[row].to(fx.Float32)
                        RH_OUT[mt * fx.Int32(256) + row] = val.to(fx.BFloat16)

    @flyc.jit
    def launch(
        HIDDEN: fx.Pointer, DW: fx.Pointer, DB: fx.Pointer,
        PREV: fx.Pointer, RSCALE: fx.Pointer, RH_OUT: fx.Pointer,
        M: fx.Int32, K: fx.Int32, use_eda: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gy = fx.Int32(R // rows_per_cta)
        gx = fx.max((M + fx.Int32(tile_m - 1)) // fx.Int32(tile_m), fx.Int32(1))
        _router_down_kernel(
            HIDDEN, DW, DB, PREV, RSCALE, RH_OUT, M, K, use_eda,
        ).launch(grid=(gx, gy, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            fx.Int32(1), fx.Int32(2048), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args



def make_router_launcher(dtype_str: str = "bf16", num_warps: int = 16,
                         cache_mod: int = 0, par_gelu: int = 0):
    assert dtype_str == "bf16"
    R = 256
    NUM_WARPS = num_warps
    block_size = NUM_WARPS * 32
    rows_per_warp = 4
    rows_per_pass = NUM_WARPS * rows_per_warp
    assert R % rows_per_pass == 0
    g_passes = R // rows_per_pass
    ebits = 16
    vec_w = 8

    from flydsl._mlir import ir as _ir

    def _load_vec(copy_atom, div_tensor, idx):
        r = fx.make_rmem_tensor(vec_w, fx.BFloat16)
        fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
        return fx.memref_load_vec(r)

    def _dot8(av, bv, acc):
        f32_ir = _ir.F32Type.get()
        cur = acc.ir_value() if hasattr(acc, "ir_value") else acc
        for pair in fx.range_constexpr(4):
            a2 = fx.Vector.from_elements([av[pair * 2], av[pair * 2 + 1]], fx.BFloat16)
            b2 = fx.Vector.from_elements([bv[pair * 2], bv[pair * 2 + 1]], fx.BFloat16)
            cur = fx.rocdl.fdot2_f32_bf16(f32_ir, a2.ir_value(), b2.ir_value(), cur, clamp=False).result
        return fx.Float32(cur)

    def _load_shared8(uni128, arr, vidx):
        s_v = fx.make_view(arr.ptr, fx.make_layout(256, 1))
        s_div = fx.logical_divide(s_v, fx.make_layout(8, 1))
        r = fx.make_rmem_tensor(8, fx.BFloat16)
        fx.copy(uni128, fx.slice(s_div, (None, vidx)), r)
        return fx.memref_load_vec(r)

    def _store_shared8(uni128, val, arr, vidx):
        s_v = fx.make_view(arr.ptr, fx.make_layout(256, 1))
        s_div = fx.logical_divide(s_v, fx.make_layout(8, 1))
        r = fx.make_rmem_tensor(8, fx.BFloat16)
        fx.memref_store_vec(val, r)
        fx.copy(uni128, r, fx.slice(s_div, (None, vidx)))

    @fx.struct
    class RouterShared:
        rh: fx.Array[fx.BFloat16, 256, 16]
        x: fx.Array[fx.BFloat16, 256, 16]
        tmp: fx.Array[fx.BFloat16, 256, 16]
        aux: fx.Array[fx.Float32, 2, 16]
        logits: fx.Array[fx.Float32, 32, 16]

    @flyc.kernel(
        **({"known_block_size": [block_size, 1, 1]})
    )
    def _router_kernel(
        RH_IN: fx.Pointer, NW: fx.Pointer,
        FC1W: fx.Pointer, FC1B: fx.Pointer, FC2W: fx.Pointer, FC2B: fx.Pointer,
        OUTW: fx.Pointer, BAL: fx.Pointer,
        IDX_OUT: fx.Pointer, WEIGHT_OUT: fx.Pointer,
        M: fx.Int32, skip_id: fx.Int32, eps: fx.Float32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        if m < M:
            smem = fx.SharedAllocator().allocate(RouterShared).peek()
            rh_t = fx.rocdl.make_buffer_tensor(fx.make_view(RH_IN, fx.make_layout(M * R, 1)))
            nw_t = fx.rocdl.make_buffer_tensor(fx.make_view(NW, fx.make_layout(R, 1)))
            rh_div = fx.logical_divide(rh_t, fx.make_layout(vec_w, 1))
            nw_div = fx.logical_divide(nw_t, fx.make_layout(vec_w, 1))
            fc1_t = fx.rocdl.make_buffer_tensor(fx.make_view(FC1W, fx.make_layout(R * R, 1)))
            fc2_t = fx.rocdl.make_buffer_tensor(fx.make_view(FC2W, fx.make_layout(R * R, 1)))
            out_t = fx.rocdl.make_buffer_tensor(fx.make_view(OUTW, fx.make_layout(17 * R, 1)))
            fc1_div = fx.logical_divide(fc1_t, fx.make_layout(vec_w, 1))
            fc2_div = fx.logical_divide(fc2_t, fx.make_layout(vec_w, 1))
            out_div = fx.logical_divide(out_t, fx.make_layout(vec_w, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

            # ---- Fused parallel RMSNorm(256) in warp 0 (128b load/store, 1 barrier total) ----
            if warp == 0:
                rh8 = _load_vec(x_atom, rh_div, m * fx.Int32(32) + lane)
                nw8 = _load_vec(x_atom, nw_div, lane)
                rf = rh8.to(fx.Float32)
                ss = fx.Float32(0.0)
                for j in fx.range_constexpr(8):
                    ss = ss + rf[j] * rf[j]
                total = fx.coop.warp_sum(ss, width=32)
                inv = fmath.rsqrt(total / fx.Float32(256.0) + eps)
                nwf = nw8.to(fx.Float32)
                normed = fx.Vector.from_elements(
                    [(rf[j] * inv).to(fx.BFloat16).to(fx.Float32) * nwf[j] for j in range(8)],
                    fx.Float32,
                ).to(fx.BFloat16)
                _store_shared8(uni128, normed, smem.x, lane)
            _wg_barrier()

            # ---- fc1 + GELU (K=256, one 128b LDS load per lane) ----
            xv1 = _load_shared8(uni128, smem.x, lane)
            for g in fx.range(0, g_passes, 1):
                row0 = g * fx.Int32(rows_per_pass) + warp * fx.Int32(4)
                w0 = _load_vec(w_atom, fc1_div, (row0 + fx.Int32(0)) * fx.Int32(32) + lane)
                w1 = _load_vec(w_atom, fc1_div, (row0 + fx.Int32(1)) * fx.Int32(32) + lane)
                w2 = _load_vec(w_atom, fc1_div, (row0 + fx.Int32(2)) * fx.Int32(32) + lane)
                w3 = _load_vec(w_atom, fc1_div, (row0 + fx.Int32(3)) * fx.Int32(32) + lane)
                a0 = _dot8(xv1, w0, fx.Float32(0.0))
                a1 = _dot8(xv1, w1, fx.Float32(0.0))
                a2 = _dot8(xv1, w2, fx.Float32(0.0))
                a3 = _dot8(xv1, w3, fx.Float32(0.0))
                for off in (16, 8, 4, 2, 1):
                    s0_o = fx.gpu.shuffle_xor(a0, off, 32)
                    s1_o = fx.gpu.shuffle_xor(a1, off, 32)
                    s2_o = fx.gpu.shuffle_xor(a2, off, 32)
                    s3_o = fx.gpu.shuffle_xor(a3, off, 32)
                    a0 = a0 + s0_o
                    a1 = a1 + s1_o
                    a2 = a2 + s2_o
                    a3 = a3 + s3_o
                if fx.const_expr(par_gelu != 0):
                    svp1 = (lane == 0).select(a0, (lane == 1).select(a1, (lane == 2).select(a2, a3)))
                    if lane < 4:
                        row = row0 + lane
                        val = svp1 + FC1B[row].to(fx.Float32)
                        smem.tmp[row] = _gelu(val.to(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
                else:
                    if lane == 0:
                        for r in fx.range_constexpr(4):
                            row = row0 + fx.Int32(r)
                            sval = (a0 if r == 0 else (a1 if r == 1 else (a2 if r == 2 else a3)))
                            val = sval + FC1B[row].to(fx.Float32)
                            vb = val.to(fx.BFloat16).to(fx.Float32)
                            smem.tmp[row] = _gelu(vb).to(fx.BFloat16)
            _wg_barrier()

            # ---- fc2 + GELU ----
            xv2 = _load_shared8(uni128, smem.tmp, lane)
            for g in fx.range(0, g_passes, 1):
                row0 = g * fx.Int32(rows_per_pass) + warp * fx.Int32(4)
                w0 = _load_vec(w_atom, fc2_div, (row0 + fx.Int32(0)) * fx.Int32(32) + lane)
                w1 = _load_vec(w_atom, fc2_div, (row0 + fx.Int32(1)) * fx.Int32(32) + lane)
                w2 = _load_vec(w_atom, fc2_div, (row0 + fx.Int32(2)) * fx.Int32(32) + lane)
                w3 = _load_vec(w_atom, fc2_div, (row0 + fx.Int32(3)) * fx.Int32(32) + lane)
                a0 = _dot8(xv2, w0, fx.Float32(0.0))
                a1 = _dot8(xv2, w1, fx.Float32(0.0))
                a2 = _dot8(xv2, w2, fx.Float32(0.0))
                a3 = _dot8(xv2, w3, fx.Float32(0.0))
                for off in (16, 8, 4, 2, 1):
                    s0_o = fx.gpu.shuffle_xor(a0, off, 32)
                    s1_o = fx.gpu.shuffle_xor(a1, off, 32)
                    s2_o = fx.gpu.shuffle_xor(a2, off, 32)
                    s3_o = fx.gpu.shuffle_xor(a3, off, 32)
                    a0 = a0 + s0_o
                    a1 = a1 + s1_o
                    a2 = a2 + s2_o
                    a3 = a3 + s3_o
                if fx.const_expr(par_gelu != 0):
                    svp2 = (lane == 0).select(a0, (lane == 1).select(a1, (lane == 2).select(a2, a3)))
                    if lane < 4:
                        row = row0 + lane
                        val = svp2 + FC2B[row].to(fx.Float32)
                        smem.rh[row] = _gelu(val.to(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
                else:
                    if lane == 0:
                        for r in fx.range_constexpr(4):
                            row = row0 + fx.Int32(r)
                            sval = (a0 if r == 0 else (a1 if r == 1 else (a2 if r == 2 else a3)))
                            val = sval + FC2B[row].to(fx.Float32)
                            smem.rh[row] = _gelu(val.to(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
            _wg_barrier()

            # ---- out_proj -> 17 BF16 logits ----
            xv3 = _load_shared8(uni128, smem.rh, lane)
            for row in fx.range(warp, fx.Int32(17), fx.Int32(NUM_WARPS)):
                wv = _load_vec(w_atom, out_div, row * fx.Int32(32) + lane)
                acc = _dot8(xv3, wv, fx.Float32(0.0))
                sval = fx.coop.warp_sum(acc, width=32)
                if lane == 0:
                    smem.logits[row] = sval.to(fx.BFloat16).to(fx.Float32)
            _wg_barrier()

            # ---- Parallel single-pass softmax(17) + exact lowest-index argmax in warp 0 ----
            if warp == 0:
                is_valid = lane < fx.Int32(17)
                neg_inf = fx.Float32(-1e30)
                zero = fx.Float32(0.0)
                lc = is_valid.select(smem.logits[lane], neg_inf)
                mx = lc
                for off in (16, 8, 4, 2, 1):
                    om = fx.gpu.shuffle_xor(mx, off, 32)
                    mx = (om > mx).select(om, mx)
                ev = is_valid.select(_fast_exp2((lc - mx) * fx.Float32(_LOG2E)), zero)
                denom = fx.coop.warp_sum(ev, width=32)
                p_bf = (ev / denom).to(fx.BFloat16).to(fx.Float32)
                bal_c = is_valid.select(BAL[is_valid.select(lane, fx.Int32(0))], zero)
                sc = is_valid.select(p_bf + bal_c, neg_inf)
                bi = lane
                bs = sc
                bw = is_valid.select(p_bf, zero)
                for off in (16, 8, 4, 2, 1):
                    os_v = fx.gpu.shuffle_xor(bs, off, 32)
                    oi_v = fx.gpu.shuffle_xor(bi, off, 32)
                    ow_v = fx.gpu.shuffle_xor(bw, off, 32)
                    take = (os_v > bs) | ((os_v == bs) & (oi_v < bi))
                    bs = take.select(os_v, bs)
                    bi = take.select(oi_v, bi)
                    bw = take.select(ow_v, bw)
                if lane == 0:
                    is_skip = bi == skip_id
                    IDX_OUT[m] = is_skip.select(fx.Int32(0), bi)
                    WEIGHT_OUT[m] = is_skip.select(zero, bw)

    @flyc.jit
    def launch(
        RH_IN: fx.Pointer, NW: fx.Pointer,
        FC1W: fx.Pointer, FC1B: fx.Pointer, FC2W: fx.Pointer, FC2B: fx.Pointer,
        OUTW: fx.Pointer, BAL: fx.Pointer,
        IDX_OUT: fx.Pointer, WEIGHT_OUT: fx.Pointer,
        M: fx.Int32, skip_id: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _router_kernel(
            RH_IN, NW, FC1W, FC1B, FC2W, FC2B, OUTW, BAL,
            IDX_OUT, WEIGHT_OUT, M, skip_id, eps,
        ).launch(grid=(fx.max(M, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.BFloat16), p(fx.Float32),
            p(fx.Int32), p(fx.Float32),
            fx.Int32(4), fx.Int32(16), fx.Float32(1e-5),
            fx.Stream(None),
        )

    return launch, sample_args



# ---------------------------------------------------------------------------
# Top-1 expert MLP: BF16 and INT8 (per-output-row FP16 scales)
# ---------------------------------------------------------------------------

def make_moe_gu_launcher(dtype_str: str = "bf16", weight_dtype: str = "bf16",
                         warps_per_block: int = 8, rows_per_warp: int = 4,
                         cache_mod: int = 3):
    assert dtype_str == "bf16"
    assert weight_dtype in ("bf16", "int8")
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rows_per_warp
    if weight_dtype == "int8":
        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _moe_gu_i8_a8_kernel(
            XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
            IDX: fx.Pointer, ACT: fx.Pointer,
            M: fx.Int32, E: fx.Int32, I: fx.Int32, H: fx.Int32,
        ):
            tid = fx.thread_idx.x
            warp = tid // fx.Int32(32)
            lane = tid % fx.Int32(32)
            m = fx.block_idx.x
            row_base = fx.block_idx.y * fx.Int32(rows_per_cta) + warp * fx.Int32(rows_per_warp)
            if m < M and row_base < I:
                z = fx.Int32(0)
                e = fx.min(fx.max(IDX[m], fx.Int32(0)), E - fx.Int32(1))
                k_w4 = H // fx.Int32(4)
                chunks = H // fx.Int32(32)
                w_groups = H // fx.Int32(16)
                xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + m * k_w4, fx.make_layout(k_w4, 1)))
                xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(
                    W, fx.make_layout(E * (fx.Int32(2) * I) * k_w4, 1)))
                w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                rows = [fx.min(row_base + fx.Int32(r), I - fx.Int32(1)) for r in range_constexpr(rows_per_warp)]

                def _body(g, state):
                    x0 = _load_i32_vec(x_atom, xq_d, g * fx.Int32(2))
                    x1 = _load_i32_vec(x_atom, xq_d, g * fx.Int32(2) + fx.Int32(1))
                    ns = list(state)
                    for r in range_constexpr(rows_per_warp):
                        rw = rows[r]
                        bg = (e * (fx.Int32(2) * I) + rw) * w_groups + g * fx.Int32(2)
                        bu = (e * (fx.Int32(2) * I) + I + rw) * w_groups + g * fx.Int32(2)
                        wg0 = _load_i32_vec(w_atom, w_d, bg)
                        wg1 = _load_i32_vec(w_atom, w_d, bg + fx.Int32(1))
                        wu0 = _load_i32_vec(w_atom, w_d, bu)
                        wu1 = _load_i32_vec(w_atom, w_d, bu + fx.Int32(1))
                        ns[r] = _dot_k32_i8(x0, x1, wg0, wg1, ns[r])
                        ns[rows_per_warp + r] = _dot_k32_i8(x0, x1, wu0, wu1, ns[rows_per_warp + r])
                    return ns

                accs = _scf_for(lane, chunks, fx.Int32(32),
                                [z for _ in range_constexpr(2 * rows_per_warp)], _body)
                xs_v = XS[m]
                for r in range_constexpr(rows_per_warp):
                    row = row_base + fx.Int32(r)
                    if row < I:
                        sg_i = _group_sum_i32(accs[r], 32)
                        su_i = _group_sum_i32(accs[rows_per_warp + r], 32)
                        if lane == 0:
                            sg = _i32_to_f32(sg_i) * xs_v * WS[e * (fx.Int32(2) * I) + row].to(fx.Float32)
                            su = _i32_to_f32(su_i) * xs_v * WS[e * (fx.Int32(2) * I) + I + row].to(fx.Float32)
                            gb = sg.to(fx.BFloat16).to(fx.Float32)
                            ub = su.to(fx.BFloat16).to(fx.Float32)
                            ACT[m * I + row] = (_silu(gb) * ub).to(fx.BFloat16)

        @flyc.jit
        def launch_i8(XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
                      IDX: fx.Pointer, ACT: fx.Pointer,
                      M: fx.Int32, E: fx.Int32, I: fx.Int32, H: fx.Int32,
                      stream: fx.Stream = fx.Stream(None)):
            gx = (I + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
            _moe_gu_i8_a8_kernel(XQ, XS, W, WS, IDX, ACT, M, E, I, H).launch(
                grid=(fx.max(M, fx.Int32(1)), fx.max(gx, fx.Int32(1)), 1),
                block=(block_size, 1, 1), stream=stream,
            )

        def sample_args_i8():
            p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
            return (
                p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Float16),
                p(fx.Int32), p(fx.BFloat16),
                fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048), fx.Stream(None),
            )

        return launch_i8, sample_args_i8

    @flyc.kernel(
        **({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {})
    )
    def _moe_gu_kernel(
        HIDDEN: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, IDX: fx.Pointer,
        ACT: fx.Pointer, M: fx.Int32, E: fx.Int32, I: fx.Int32, H: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        m = fx.block_idx.x
        row = fx.block_idx.y * fx.Int32(warps_per_block) + warp
        if m < M and row < I:
            base_g = (IDX[m] * (fx.Int32(2) * I) + row) * H
            base_u = (IDX[m] * (fx.Int32(2) * I) + I + row) * H
            acc_g = fx.Float32(0.0)
            acc_u = fx.Float32(0.0)
            for k in fx.range(lane, H, fx.Int32(32)):
                xf = HIDDEN[m * H + k].to(fx.Float32)
                acc_g = acc_g + xf * W[base_g + k].to(fx.Float32)
                acc_u = acc_u + xf * W[base_u + k].to(fx.Float32)
            sg = fx.coop.warp_sum(acc_g, width=32)
            su = fx.coop.warp_sum(acc_u, width=32)
            if lane == 0:
                gb = sg.to(fx.BFloat16).to(fx.Float32)
                ub = su.to(fx.BFloat16).to(fx.Float32)
                ACT[m * I + row] = (_silu(gb) * ub).to(fx.BFloat16)

    @flyc.jit
    def launch(
        HIDDEN: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, IDX: fx.Pointer,
        ACT: fx.Pointer, M: fx.Int32, E: fx.Int32, I: fx.Int32, H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gy = (I + fx.Int32(warps_per_block - 1)) // fx.Int32(warps_per_block)
        _moe_gu_kernel(HIDDEN, W, WS, IDX, ACT, M, E, I, H).launch(
            grid=(fx.max(M, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.Float16), p(fx.Int32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args



def make_moe_down_launcher(dtype_str: str = "bf16", weight_dtype: str = "bf16",
                           warps_per_block: int = 8, rows_per_warp: int = 4,
                           cache_mod: int = 3):
    assert dtype_str == "bf16"
    assert weight_dtype in ("bf16", "int8")
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rows_per_warp
    if weight_dtype == "int8":
        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _moe_down_i8_a8_kernel(
            XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
            IDX: fx.Pointer, WEIGHT: fx.Pointer, Y: fx.Pointer,
            M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
        ):
            tid = fx.thread_idx.x
            warp = tid // fx.Int32(32)
            lane = tid % fx.Int32(32)
            m = fx.block_idx.x
            row_base = fx.block_idx.y * fx.Int32(rows_per_cta) + warp * fx.Int32(rows_per_warp)
            if m < M and row_base < H:
                z = fx.Int32(0)
                e = fx.min(fx.max(IDX[m], fx.Int32(0)), E - fx.Int32(1))
                k_w4 = I // fx.Int32(4)
                chunks = I // fx.Int32(32)
                w_groups = I // fx.Int32(16)
                xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ + m * k_w4, fx.make_layout(k_w4, 1)))
                xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(E * H * k_w4, 1)))
                w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                rows = [fx.min(row_base + fx.Int32(r), H - fx.Int32(1)) for r in range_constexpr(rows_per_warp)]

                def _body(g, state):
                    x0 = _load_i32_vec(x_atom, xq_d, g * fx.Int32(2))
                    x1 = _load_i32_vec(x_atom, xq_d, g * fx.Int32(2) + fx.Int32(1))
                    ns = list(state)
                    for r in range_constexpr(rows_per_warp):
                        rw = rows[r]
                        bw = (e * H + rw) * w_groups + g * fx.Int32(2)
                        w0 = _load_i32_vec(w_atom, w_d, bw)
                        w1 = _load_i32_vec(w_atom, w_d, bw + fx.Int32(1))
                        ns[r] = _dot_k32_i8(x0, x1, w0, w1, ns[r])
                    return ns

                accs = _scf_for(lane, chunks, fx.Int32(32),
                                [z for _ in range_constexpr(rows_per_warp)], _body)
                xs_v = XS[m]
                wm = WEIGHT[m]
                for r in range_constexpr(rows_per_warp):
                    row = row_base + fx.Int32(r)
                    if row < H:
                        tot = _group_sum_i32(accs[r], 32)
                        if lane == 0:
                            val = (_i32_to_f32(tot) * xs_v *
                                   WS[e * H + row].to(fx.Float32) * wm)
                            Y[m * H + row] = val.to(fx.BFloat16)

        @flyc.jit
        def launch_i8(XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
                      IDX: fx.Pointer, WEIGHT: fx.Pointer, Y: fx.Pointer,
                      M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
                      stream: fx.Stream = fx.Stream(None)):
            gx = (H + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
            _moe_down_i8_a8_kernel(XQ, XS, W, WS, IDX, WEIGHT, Y, M, E, H, I).launch(
                grid=(fx.max(M, fx.Int32(1)), fx.max(gx, fx.Int32(1)), 1),
                block=(block_size, 1, 1), stream=stream,
            )

        def sample_args_i8():
            p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
            return (
                p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Float16),
                p(fx.Int32), p(fx.Float32), p(fx.BFloat16),
                fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048), fx.Stream(None),
            )

        return launch_i8, sample_args_i8

    @flyc.kernel(
        **({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {})
    )
    def _moe_down_kernel(
        ACT: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, IDX: fx.Pointer,
        WEIGHT: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        m = fx.block_idx.x
        row = fx.block_idx.y * fx.Int32(warps_per_block) + warp
        if m < M and row < H:
            base = (IDX[m] * H + row) * I
            acc = fx.Float32(0.0)
            for k in fx.range(lane, I, fx.Int32(32)):
                xf = ACT[m * I + k].to(fx.Float32)
                acc = acc + xf * W[base + k].to(fx.Float32)
            sval = fx.coop.warp_sum(acc, width=32)
            if lane == 0:
                Y[m * H + row] = (sval * WEIGHT[m]).to(fx.BFloat16)

    @flyc.jit
    def launch(
        ACT: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, IDX: fx.Pointer,
        WEIGHT: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gy = (H + fx.Int32(warps_per_block - 1)) // fx.Int32(warps_per_block)
        _moe_down_kernel(ACT, W, WS, IDX, WEIGHT, Y, M, E, H, I).launch(
            grid=(fx.max(M, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.Float16), p(fx.Int32), p(fx.Float32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args



def make_moe_down_i8_fused_launcher(dtype_str: str = "bf16", warps_per_block: int = 8,
                                    rows_per_warp: int = 4, cache_mod: int = 3):
    """Fused BF16 activation -> in-CTA A8 quant -> INT8 top-1 expert down projection.

    Replaces the separate act_rwht_quant_a8_pt kernel + prequantized down kernel for
    Zaya-style top-1 INT8 experts. Supports I <= 4096.
    """
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32
    rows_per_cta = warps_per_block * rows_per_warp
    BlockMax = fx.coop.BlockReduce[fx.Float32, block_size]

    @fx.struct
    class DownFusedShared:
        red_f: BlockMax.SharedStorage
        act_lds: fx.Array[fx.Float32, 4096, 16]
        xq: fx.Array[fx.Int32, 1024, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _moe_down_i8_fused_kernel(
        ACT: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
        IDX: fx.Pointer, WEIGHT: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        m = fx.block_idx.x
        row_base = fx.block_idx.y * fx.Int32(rows_per_cta) + warp * fx.Int32(rows_per_warp)
        if m < M:
            smem = fx.SharedAllocator().allocate(DownFusedShared).peek()
            e = fx.min(fx.max(IDX[m], fx.Int32(0)), E - fx.Int32(1))
            zero_f = fx.Float32(0.0)
            amax_l = zero_f
            for c in fx.range(tid, I, block_size):
                xv = ACT[m * I + c].to(fx.Float32)
                smem.act_lds.ptr[c] = xv
                amax_l = fx.max(amax_l, fmath.absf(xv))
            amax = BlockMax(amax_l, fx.ReductionOp.MAX, storage=smem.red_f)
            scale = amax * fx.Float32(1.0 / 127.0)
            inv_sc = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
            iw4 = I // fx.Int32(4)
            for wi in fx.range(tid, iw4, block_size):
                kb = wi * fx.Int32(4)
                q0 = _quant_i8_elem(smem.act_lds.ptr[kb], inv_sc)
                q1 = _quant_i8_elem(smem.act_lds.ptr[kb + fx.Int32(1)], inv_sc)
                q2 = _quant_i8_elem(smem.act_lds.ptr[kb + fx.Int32(2)], inv_sc)
                q3 = _quant_i8_elem(smem.act_lds.ptr[kb + fx.Int32(3)], inv_sc)
                smem.xq.ptr[wi] = _pack_4_i8(q0, q1, q2, q3)
            fx.gpu.barrier()

            if row_base < H:
                z = fx.Int32(0)
                chunks = I // fx.Int32(32)
                w_groups = I // fx.Int32(16)
                k_w4 = I // fx.Int32(4)
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(E * H * k_w4, 1)))
                w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
                w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
                rows = [fx.min(row_base + fx.Int32(r), H - fx.Int32(1)) for r in range_constexpr(rows_per_warp)]

                def _body(g, state):
                    x0 = (smem.xq.ptr + g * fx.Int32(8)).load(fx.Int32x4)
                    x1 = (smem.xq.ptr + g * fx.Int32(8) + fx.Int32(4)).load(fx.Int32x4)
                    ns = list(state)
                    for r in range_constexpr(rows_per_warp):
                        rw = rows[r]
                        bw = (e * H + rw) * w_groups + g * fx.Int32(2)
                        w0 = _load_i32_vec(w_atom, w_d, bw)
                        w1 = _load_i32_vec(w_atom, w_d, bw + fx.Int32(1))
                        ns[r] = _dot_k32_i8(x0, x1, w0, w1, ns[r])
                    return ns

                accs = _scf_for(lane, chunks, fx.Int32(32),
                                [z for _ in range_constexpr(rows_per_warp)], _body)
                wm = WEIGHT[m]
                for r in range_constexpr(rows_per_warp):
                    row = row_base + fx.Int32(r)
                    if row < H:
                        tot = _group_sum_i32(accs[r], 32)
                        if lane == 0:
                            val = (_i32_to_f32(tot) * scale *
                                   WS[e * H + row].to(fx.Float32) * wm)
                            Y[m * H + row] = val.to(fx.BFloat16)

    @flyc.jit
    def launch(
        ACT: fx.Pointer, W: fx.Pointer, WS: fx.Pointer,
        IDX: fx.Pointer, WEIGHT: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _moe_down_i8_fused_kernel(ACT, W, WS, IDX, WEIGHT, Y, M, E, H, I).launch(
            grid=(fx.max(M, fx.Int32(1)), fx.max(gx, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.Int32), p(fx.Float16), p(fx.Int32),
            p(fx.Float32), p(fx.BFloat16),
            fx.Int32(4), fx.Int32(16), fx.Int32(2048), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args

# ---------------------------------------------------------------------------
# Prefill / small-batch grouped INT8 top-1 expert WMMA kernels (Zaya stacked
# [E, N, K] weights).  The small variant uses BM=16 to avoid 64-row padding
# waste when decoding with ~16-32 target+canvas rows.
# ---------------------------------------------------------------------------


def _scf_if_do(cond, fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        fn()
        scf.yield_([])


def _grouped_wmma_cfg(small: bool = False, **overrides):
    if small:
        cfg = dict(BM=16, BN=128, BK=128, REG_M=1, REG_N=2, WAVES_M=1, WAVES_N=4)
    else:
        # M=1024 top-1 routing gives ~64 tokens/expert; 96 rows covers
        # almost every expert group in one weight pass, and BN=64/8 warps
        # keeps occupancy/register pressure low (vs BN=128).
        cfg = dict(BM=96, BN=64, BK=128, REG_M=3, REG_N=1, WAVES_M=2, WAVES_N=4)
    aliases = {
        "bm": "BM", "bn": "BN", "bk": "BK",
        "reg_m": "REG_M", "reg_n": "REG_N",
        "waves_m": "WAVES_M", "waves_n": "WAVES_N",
    }
    for key, val in overrides.items():
        if key == "small" or val is None:
            continue
        ck = aliases.get(key.lower())
        if ck is None:
            raise ValueError(f"unknown grouped WMMA cfg override: {key}")
        cfg[ck] = int(val)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    REG_M, REG_N = cfg["REG_M"], cfg["REG_N"]
    WAVES_M, WAVES_N = cfg["WAVES_M"], cfg["WAVES_N"]
    NTHR = WAVES_M * WAVES_N * 32
    V4_PER_ROW = (BK // 4) // 4
    if (BM != 16 * REG_M * WAVES_M or BN != 16 * REG_N * WAVES_N or
            BK % 16 != 0 or V4_PER_ROW <= 0 or
            (BM * V4_PER_ROW) % NTHR != 0 or (BN * V4_PER_ROW) % NTHR != 0):
        raise ValueError(f"invalid grouped WMMA cfg: {cfg}")
    return cfg


def _grouped_i8_wmma_pass(
    XQ, W_off, TOK_LDS, a_lds, b_lds, M, K,
    BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR,
):
    """Compute one BMxBN int32 GEMM tile pass for the current sorted token group."""
    tid = fx.thread_idx.x
    wave = tid // fx.Int32(32)
    lane = tid % fx.Int32(32)
    wave_m = wave // fx.Int32(WAVES_N)
    wave_n = wave % fx.Int32(WAVES_N)
    lg = lane // fx.Int32(16)
    lw = lane % fx.Int32(16)
    BK_W4 = BK // 4
    V4_PER_ROW = BK_W4 // 4
    A_STRIDE = BK_W4 + 2
    B_STRIDE = BK_W4 + 2
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    A_LOADS = (BM * V4_PER_ROW) // NTHR
    B_LOADS = (BN * V4_PER_ROW) // NTHR
    ROWS_PER_IT = NTHR // V4_PER_ROW
    K_STEPS = BK // 16
    c4_idx = tid % fx.Int32(V4_PER_ROW)
    c4 = c4_idx * fx.Int32(4)
    r0 = tid // fx.Int32(V4_PER_ROW)

    k_w4 = K // fx.Int32(4)
    k_v4 = k_w4 // fx.Int32(4)
    k_tiles = K // fx.Int32(BK)

    xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * k_w4, 1)))
    w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W_off, fx.make_layout(k_w4 * fx.Int32(BN), 1)))
    xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
    w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

    wm_off = wave_m * fx.Int32(REG_M * 16) + lw
    wn_off = wave_n * fx.Int32(REG_N * 16) + lw

    def _load_tile(kt):
        dv = kt * fx.Int32(V4_PER_ROW)
        ag = []
        for it in range_constexpr(A_LOADS):
            row = r0 + fx.Int32(it * ROWS_PER_IT)
            tok = (TOK_LDS.ptr + row).load(fx.Int32)
            idx = tok * k_v4 + c4_idx + dv
            ag.append(_load_vec(atom, 4, fx.Int32, xq_d, idx))
        bg = []
        for it in range_constexpr(B_LOADS):
            row = r0 + fx.Int32(it * ROWS_PER_IT)
            idx = row * k_v4 + c4_idx + dv
            bg.append(_load_vec(atom, 4, fx.Int32, w_d, idx))
        return ag, bg

    def _store_tile(stage, ag, bg):
        a_base = a_lds.ptr + stage * fx.Int32(A_BUF) + c4
        b_base = b_lds.ptr + stage * fx.Int32(B_BUF) + c4
        for it in range_constexpr(A_LOADS):
            ap = a_base + (r0 + fx.Int32(it * ROWS_PER_IT)) * fx.Int32(A_STRIDE)
            ap.store(_extract_i32x2(ag[it], 0).ir_value())
            (ap + fx.Int32(2)).store(_extract_i32x2(ag[it], 1).ir_value())
        for it in range_constexpr(B_LOADS):
            bp = b_base + (r0 + fx.Int32(it * ROWS_PER_IT)) * fx.Int32(B_STRIDE)
            bp.store(_extract_i32x2(bg[it], 0).ir_value())
            (bp + fx.Int32(2)).store(_extract_i32x2(bg[it], 1).ir_value())

    def _mma_stage(stage, state):
        out = list(state)
        ab = a_lds.ptr + stage * fx.Int32(A_BUF) + wm_off * fx.Int32(A_STRIDE) + lg * fx.Int32(2)
        bb = b_lds.ptr + stage * fx.Int32(B_BUF) + wn_off * fx.Int32(B_STRIDE) + lg * fx.Int32(2)
        for ki in range_constexpr(K_STEPS):
            koff = fx.Int32(ki * 4)
            af = [(ab + fx.Int32(rm * 16 * A_STRIDE) + koff).load(fx.Int32x2)
                  for rm in range_constexpr(REG_M)]
            bf = [(bb + fx.Int32(rn * 16 * B_STRIDE) + koff).load(fx.Int32x2)
                  for rn in range_constexpr(REG_N)]
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    idx = rm * REG_N + rn
                    out[idx] = _wmma_iu8(af[rm], bf[rn], out[idx])
        return out

    ag0, bg0 = _load_tile(fx.Int32(0))
    _store_tile(fx.Int32(0), ag0, bg0)
    fx.gpu.barrier()

    zero_v = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
    init_v = [zero_v for _ in range_constexpr(REG_M * REG_N)]

    def _body(kt, state):
        s = kt & fx.Int32(1)
        out = _mma_stage(s, state)
        kt_n = fx.min(kt + fx.Int32(1), k_tiles - fx.Int32(1))
        ag, bg = _load_tile(kt_n)
        _store_tile(s ^ fx.Int32(1), ag, bg)
        fx.gpu.barrier()
        return out

    return _scf_for_vecs(fx.Int32(0), k_tiles, fx.Int32(1), init_v, _body)


def _make_grouped_wmma_shared(BM, A_BUF, B_BUF):
    @fx.struct
    class GroupedWmmaShared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]
    return GroupedWmmaShared


def make_moe_gu_i8_wmma_launcher(dtype_str: str = "bf16", small: bool = False,
                                 **cfg_overrides):
    """Grouped top-1 INT8 gate+up WMMA kernel."""
    assert dtype_str == "bf16"
    cfg = _grouped_wmma_cfg(small, **cfg_overrides)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    REG_M, REG_N = cfg["REG_M"], cfg["REG_N"]
    WAVES_M, WAVES_N = cfg["WAVES_M"], cfg["WAVES_N"]
    NTHR = WAVES_M * WAVES_N * 32
    BK_W4 = BK // 4
    A_BUF = BM * (BK_W4 + 2)
    B_BUF = BN * (BK_W4 + 2)
    GroupedWmmaShared = _make_grouped_wmma_shared(BM, A_BUF, B_BUF)

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_gu_i8_wmma_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, ACT: fx.Pointer,
        M: fx.Int32, E: fx.Int32, I: fx.Int32, H: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        blk_n = fx.block_idx.x
        e_idx = fx.block_idx.y
        smem = fx.SharedAllocator().allocate(GroupedWmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        tok_lds = smem.tok_lds

        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)

        def _init_tok(base):
            def _do():
                pos = base + tid
                safe = (pos < p_end).select(pos, p_end - fx.Int32(1))
                sl = SORTED_SLOT[safe]
                (tok_lds.ptr + tid).store(sl.ir_value())
            _scf_if_do(tid < fx.Int32(BM), _do)

        def _epilogue_gate(acc_flat, t_cnt):
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    out_v = acc_flat[rm * REG_N + rn]
                    mr_base = wave_m * fx.Int32(REG_M * 16) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr = col_base + wave_n * fx.Int32(REG_N * 16) + fx.Int32(rn * 16) + lw
                    ws_v = WS[e_idx * (fx.Int32(2) * I) + col_base + wave_n * fx.Int32(REG_N * 16) + fx.Int32(rn * 16) + lw].to(fx.Float32)
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        def _wr():
                            tok = (tok_lds.ptr + mr).load(fx.Int32)
                            xs_v = XS[tok]
                            val = (_i32_to_f32(out_v[ev]) * xs_v) * ws_v
                            ACT[tok * I + nr] = val.to(fx.BFloat16)
                        _scf_if_do(mr < t_cnt, _wr)

        def _epilogue_up(acc_flat, t_cnt):
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    out_v = acc_flat[rm * REG_N + rn]
                    mr_base = wave_m * fx.Int32(REG_M * 16) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr_col = col_base + wave_n * fx.Int32(REG_N * 16) + fx.Int32(rn * 16) + lw
                    ws_v = WS[e_idx * (fx.Int32(2) * I) + I + col_base + wave_n * fx.Int32(REG_N * 16) + fx.Int32(rn * 16) + lw].to(fx.Float32)
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        def _wr():
                            tok = (tok_lds.ptr + mr).load(fx.Int32)
                            xs_v = XS[tok]
                            su = (_i32_to_f32(out_v[ev]) * xs_v) * ws_v
                            ub = su.to(fx.BFloat16).to(fx.Float32)
                            out_pos = tok * I + nr_col
                            gb = ACT[out_pos].to(fx.Float32)
                            ACT[out_pos] = (_silu(gb) * ub).to(fx.BFloat16)
                        _scf_if_do(mr < t_cnt, _wr)

        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            t_cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))
            _init_tok(base)
            fx.gpu.barrier()

            k_w4 = H // fx.Int32(4)
            wb_gate = e_idx * (fx.Int32(2) * I) + col_base
            wb_up = wb_gate + I
            W_gate = W + wb_gate * k_w4
            W_up = W + wb_up * k_w4

            gate_acc = _grouped_i8_wmma_pass(
                XQ, W_gate, tok_lds, a_lds, b_lds, M, H,
                BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR)
            _epilogue_gate(gate_acc, t_cnt)
            up_acc = _grouped_i8_wmma_pass(
                XQ, W_up, tok_lds, a_lds, b_lds, M, H,
                BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR)
            _epilogue_up(up_acc, t_cnt)
            fx.gpu.barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, ACT: fx.Pointer,
        M: fx.Int32, E: fx.Int32, I: fx.Int32, H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _moe_gu_i8_wmma_kernel(
            XQ, XS, SORTED_SLOT, EXPERT_OFFSETS, W, WS, ACT, M, E, I, H,
        ).launch(grid=(fx.max(I // fx.Int32(BN), fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
                 block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Int32),
            p(fx.Int32), p(fx.Float16), p(fx.BFloat16),
            fx.Int32(128), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args



def make_moe_down_i8_wmma_launcher(dtype_str: str = "bf16", small: bool = False,
                                   **cfg_overrides):
    """Grouped top-1 INT8 down-projection WMMA kernel."""
    assert dtype_str == "bf16"
    cfg = _grouped_wmma_cfg(small, **cfg_overrides)
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    REG_M, REG_N = cfg["REG_M"], cfg["REG_N"]
    WAVES_M, WAVES_N = cfg["WAVES_M"], cfg["WAVES_N"]
    NTHR = WAVES_M * WAVES_N * 32
    BK_W4 = BK // 4
    A_BUF = BM * (BK_W4 + 2)
    B_BUF = BN * (BK_W4 + 2)
    GroupedWmmaShared = _make_grouped_wmma_shared(BM, A_BUF, B_BUF)

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_down_i8_wmma_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, WEIGHT: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        blk_n = fx.block_idx.x
        e_idx = fx.block_idx.y
        smem = fx.SharedAllocator().allocate(GroupedWmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        tok_lds = smem.tok_lds

        col_base = blk_n * fx.Int32(BN)
        p_beg = EXPERT_OFFSETS[e_idx]
        p_end = EXPERT_OFFSETS[e_idx + fx.Int32(1)]
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)

        def _init_tok(base):
            def _do():
                pos = base + tid
                safe = (pos < p_end).select(pos, p_end - fx.Int32(1))
                sl = SORTED_SLOT[safe]
                (tok_lds.ptr + tid).store(sl.ir_value())
            _scf_if_do(tid < fx.Int32(BM), _do)

        def _epilogue(acc_flat, t_cnt):
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    out_v = acc_flat[rm * REG_N + rn]
                    mr_base = wave_m * fx.Int32(REG_M * 16) + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr_base = col_base + wave_n * fx.Int32(REG_N * 16) + fx.Int32(rn * 16) + lw
                    ws_v = WS[e_idx * H + col_base + wave_n * fx.Int32(REG_N * 16) + fx.Int32(rn * 16) + lw].to(fx.Float32)
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        def _wr():
                            tok = (tok_lds.ptr + mr).load(fx.Int32)
                            xs_v = XS[tok]
                            wm_v = WEIGHT[tok]
                            val = ((_i32_to_f32(out_v[ev]) * xs_v) * ws_v) * wm_v
                            Y[tok * H + nr_base] = val.to(fx.BFloat16)
                        _scf_if_do(mr < t_cnt, _wr)

        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            t_cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))
            _init_tok(base)
            fx.gpu.barrier()

            k_w4 = I // fx.Int32(4)
            wb = e_idx * H + col_base
            W_e = W + wb * k_w4
            acc = _grouped_i8_wmma_pass(
                XQ, W_e, tok_lds, a_lds, b_lds, M, I,
                BM, BN, BK, REG_M, REG_N, WAVES_M, WAVES_N, NTHR)
            _epilogue(acc, t_cnt)
            fx.gpu.barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, WEIGHT: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _moe_down_i8_wmma_kernel(
            XQ, XS, SORTED_SLOT, EXPERT_OFFSETS, W, WS, WEIGHT, Y, M, E, H, I,
        ).launch(grid=(fx.max(H // fx.Int32(BN), fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
                 block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Int32), p(fx.Float32), p(fx.Int32), p(fx.Int32),
            p(fx.Int32), p(fx.Float16), p(fx.Float32), p(fx.BFloat16),
            fx.Int32(128), fx.Int32(16), fx.Int32(2048), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args


