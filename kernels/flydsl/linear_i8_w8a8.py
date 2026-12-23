"""FlyDSL AOT W8A8 INT8 linear GEMV kernel for AMD gfx1201 (RDNA4, wave32).

Per-channel symmetric INT8 weights (dense row-major [N, K] signed int8 bytes,
one FP16 scale per output row) with on-the-fly per-token INT8 activation
quantization (reuses the existing act_rwht_quant_a8_pt kernel).

Kernel math (M rows, N output rows, K input features, K % 128 == 0):
    xq, xs    = per-token dynamic A8 quant of BF16 x (rot_block=0)
    acc[m,n]  = sum_k xq[m,k] * w[n,k]                    (exact int32 via sdot4)
    y[m,n]    = bf16(float(acc[m,n]) * xs[m] * ws[n])

Each warp computes one output row for one token (grid = (N/warps, M)).
LANE WORK: 32-element K chunks are striped across lanes (lane, lane+32, ...);
each lane loads 8 packed int32 words (32 int8) of x and w per chunk and issues
8 sdot4 instructions, then the warp reduces the partial sums at the end.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, rocdl, scf


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _sdot4_i32(a: fx.Int32, b: fx.Int32, acc: fx.Int32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    return fx.Int32(rocdl.sdot4(i32_ty, a.ir_value(), b.ir_value(), acc.ir_value(), clamp=False).result)


def _i32_to_f32(x: fx.Int32) -> fx.Float32:
    return fx.Float32(arith.sitofp(ir.F32Type.get(), x.ir_value()))


def _fp16_load_f32(ptr: fx.Pointer, idx: fx.Int32) -> fx.Float32:
    return ptr[idx].to(fx.Float32)


def _warp_sum_f32(val: fx.Float32) -> fx.Float32:
    v = val
    for d in (16, 8, 4, 2, 1):
        v = v + fx.shuffle_xor(v, d, width=32)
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


def make_linear_i8_w8a8_gemv_launcher(
    dtype_str: str = "bf16",
    warps_per_block: int = 4,
    cache_mod: int = 3,
):
    assert dtype_str == "bf16"
    block_size = warps_per_block * 32

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _gemv_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        n = fx.block_idx.x * fx.Int32(warps_per_block) + warp
        m = fx.block_idx.y

        if m < M and n < N:
            k_w4 = K // fx.Int32(4)          # int32 words per row (4 int8 per word)
            chunks = K // fx.Int32(32)       # 32-element chunks per row
            w_groups = K // fx.Int32(16)     # 4-word (16-byte) groups per weight row

            xq_m = XQ + m * k_w4
            xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(xq_m, fx.make_layout(k_w4, 1)))
            xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * k_w4, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)

            def _chunk_body(g, state):
                acc = state[0]
                x0 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2))
                x1 = _load_vec(x_atom, 4, fx.Int32, xq_d, g * fx.Int32(2) + fx.Int32(1))
                w0 = _load_vec(w_atom, 4, fx.Int32, w_d, n * w_groups + g * fx.Int32(2))
                w1 = _load_vec(w_atom, 4, fx.Int32, w_d, n * w_groups + g * fx.Int32(2) + fx.Int32(1))
                a = acc
                for j in range_constexpr(4):
                    a = _sdot4_i32(x0[j], w0[j], a)
                for j in range_constexpr(4):
                    a = _sdot4_i32(x1[j], w1[j], a)
                return [a]

            res = _scf_for(lane, chunks, fx.Int32(32), [fx.Int32(0)], _chunk_body)
            partial = _i32_to_f32(res[0]) * XS[m] * _fp16_load_f32(WS, n)
            total = _warp_sum_f32(partial)
            if lane == fx.Int32(0):
                Y[m * N + n] = total.to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _gemv_i8_kernel(XQ, XS, W, WS, Y, M, N, K).launch(
            grid=((N + fx.Int32(warps_per_block - 1)) // fx.Int32(warps_per_block), M, 1),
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
            fx.Int32(1), fx.Int32(2048), fx.Int32(2048), fx.Stream(None),
        )

    return launch, sample_args
