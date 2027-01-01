"""Loom core@v1 FlyDSL kernels (AOT-exported via flyc.compile + export_to_c).

Pointer-based launchers accept arbitrary runtime lengths/shapes.
Tunable parameters (block_size, ilp/vec_pass, vec_bits, cache_mod) feed the
M3 day-0 autotuner; defaults stay tail-safe for arbitrary shapes.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp

_DTYPE_MAP = {
    "fp32": fx.Float32,
    "fp16": fx.Float16,
    "bf16": fx.BFloat16,
}

_ELEM_BITS = {
    "fp32": 32,
    "fp16": 16,
    "bf16": 16,
}


def _to_vec_elem(dtype_str: str, elem_ty, y_f32):
    if fx.const_expr(dtype_str == "fp32"):
        return y_f32
    if fx.const_expr(dtype_str == "bf16"):
        # Round-to-nearest-even f32x8 -> bf16x8 packed as uint32x4 (matches FlyDSL rmsnorm_common).
        u = y_f32.bitcast(fx.Uint32)
        upper = u >> 16
        lsb = upper & 1
        bias = lsb + 0x7FFF
        bf16_bits = (y_f32.bitcast(fx.Uint32) + bias) >> 16
        even = bf16_bits.shuffle(bf16_bits, [0, 2, 4, 6])
        odd = bf16_bits.shuffle(bf16_bits, [1, 3, 5, 7])
        packed = even | (odd << 16)
        return packed.bitcast(elem_ty)
    return y_f32.to(elem_ty)


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def make_copy_launcher(
    dtype_str: str,
    block_size: int = 256,
    ilp: int = 1,
    vec_bits: int = 0,
    cache_mod: int = 0,
):
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    vec_w = (vec_bits // ebits) if vec_bits in (64, 128) else 1

    if vec_w > 1:
        copy_cls = fx.rocdl.BufferCopy128b if vec_bits == 128 else fx.rocdl.BufferCopy64b

        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _copy_vec_kernel(X: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
            n_vec = n // vec_w
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(n, 1)))
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(n, 1)))
            x_div = fx.logical_divide(x_t, fx.make_layout(vec_w, 1))
            y_div = fx.logical_divide(y_t, fx.make_layout(vec_w, 1))
            in_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)
            out_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)

            base = (fx.block_idx.x * fx.block_dim.x) * ilp + fx.thread_idx.x
            for u in fx.range_constexpr(ilp):
                vidx = base + u * block_size
                if vidx < n_vec:
                    val = _load_vec(in_atom, vec_w, elem_ty, x_div, vidx)
                    _store_vec(out_atom, vec_w, elem_ty, val, y_div, vidx)

            # Scalar tail on block 0 if n % vec_w != 0.
            if fx.block_idx.x == 0:
                tail_start = n_vec * vec_w
                tidx = tail_start + fx.thread_idx.x
                if tidx < n:
                    Y[tidx] = X[tidx]

        @flyc.jit
        def launch_copy_vec(
            X: fx.Pointer,
            Y: fx.Pointer,
            n: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            n_vec = (n + (vec_w - 1)) // vec_w
            span = block_size * ilp
            grid_x = (n_vec + (span - 1)) // span
            _copy_vec_kernel(X, Y, n).launch(
                grid=(grid_x, 1, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_vec():
            return (
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                fx.Int32(block_size * ilp * vec_w),
                fx.Stream(None),
            )

        return launch_copy_vec, sample_args_vec

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _copy_kernel(X: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
        base = (fx.block_idx.x * fx.block_dim.x) * ilp + fx.thread_idx.x
        for u in fx.range_constexpr(ilp):
            idx = base + u * block_size
            if idx < n:
                Y[idx] = X[idx]

    @flyc.jit
    def launch_copy(
        X: fx.Pointer,
        Y: fx.Pointer,
        n: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        span = block_size * ilp
        grid_x = (n + (span - 1)) // span
        _copy_kernel(X, Y, n).launch(
            grid=(grid_x, 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(block_size * ilp),
            fx.Stream(None),
        )

    return launch_copy, sample_args


def make_add_launcher(
    dtype_str: str,
    block_size: int = 256,
    ilp: int = 1,
    vec_bits: int = 0,
    cache_mod: int = 0,
):
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    vec_w = (vec_bits // ebits) if vec_bits in (64, 128) else 1

    if vec_w > 1:
        copy_cls = fx.rocdl.BufferCopy128b if vec_bits == 128 else fx.rocdl.BufferCopy64b

        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _add_vec_kernel(A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
            n_vec = n // vec_w
            a_t = fx.rocdl.make_buffer_tensor(fx.make_view(A, fx.make_layout(n, 1)))
            b_t = fx.rocdl.make_buffer_tensor(fx.make_view(B, fx.make_layout(n, 1)))
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(n, 1)))
            a_div = fx.logical_divide(a_t, fx.make_layout(vec_w, 1))
            b_div = fx.logical_divide(b_t, fx.make_layout(vec_w, 1))
            y_div = fx.logical_divide(y_t, fx.make_layout(vec_w, 1))
            in_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)
            out_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)

            base = (fx.block_idx.x * fx.block_dim.x) * ilp + fx.thread_idx.x
            for u in fx.range_constexpr(ilp):
                vidx = base + u * block_size
                if vidx < n_vec:
                    av = _load_vec(in_atom, vec_w, elem_ty, a_div, vidx)
                    bv = _load_vec(in_atom, vec_w, elem_ty, b_div, vidx)
                    if fx.const_expr(dtype_str == "fp32"):
                        yv = av + bv
                    else:
                        yv = _to_vec_elem(dtype_str, elem_ty, av.to(fx.Float32) + bv.to(fx.Float32))
                    _store_vec(out_atom, vec_w, elem_ty, yv, y_div, vidx)

            if fx.block_idx.x == 0:
                tail_start = n_vec * vec_w
                tidx = tail_start + fx.thread_idx.x
                if tidx < n:
                    if fx.const_expr(dtype_str == "fp32"):
                        Y[tidx] = A[tidx] + B[tidx]
                    else:
                        Y[tidx] = (A[tidx].to(fx.Float32) + B[tidx].to(fx.Float32)).to(elem_ty)

        @flyc.jit
        def launch_add_vec(
            A: fx.Pointer,
            B: fx.Pointer,
            Y: fx.Pointer,
            n: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            n_vec = (n + (vec_w - 1)) // vec_w
            span = block_size * ilp
            grid_x = (n_vec + (span - 1)) // span
            _add_vec_kernel(A, B, Y, n).launch(
                grid=(grid_x, 1, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_vec():
            return (
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                fx.Int32(block_size * ilp * vec_w),
                fx.Stream(None),
            )

        return launch_add_vec, sample_args_vec

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _add_kernel(A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
        base = (fx.block_idx.x * fx.block_dim.x) * ilp + fx.thread_idx.x
        for u in fx.range_constexpr(ilp):
            idx = base + u * block_size
            if idx < n:
                if fx.const_expr(dtype_str == "fp32"):
                    Y[idx] = A[idx] + B[idx]
                else:
                    a_f = A[idx].to(fx.Float32)
                    b_f = B[idx].to(fx.Float32)
                    Y[idx] = (a_f + b_f).to(elem_ty)

    @flyc.jit
    def launch_add(
        A: fx.Pointer,
        B: fx.Pointer,
        Y: fx.Pointer,
        n: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        span = block_size * ilp
        grid_x = (n + (span - 1)) // span
        _add_kernel(A, B, Y, n).launch(
            grid=(grid_x, 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(block_size * ilp),
            fx.Stream(None),
        )

    return launch_add, sample_args


def make_rmsnorm_launcher(
    dtype_str: str,
    block_size: int = 256,
    vec_pass: int = 1,
    vec_bits: int = 0,
    cache_mod: int = 0,
):
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    BlockReduce = fx.coop.BlockReduce[fx.Float32, block_size]
    SharedStorage = BlockReduce.SharedStorage
    is_f32 = dtype_str == "fp32"
    vec_w = (vec_bits // ebits) if vec_bits == 128 else 1

    if vec_w > 1:
        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _rmsnorm_vec_kernel(
            X: fx.Pointer,
            W: fx.Pointer,
            Y: fx.Pointer,
            cols: fx.Int32,
            eps: fx.Float32,
            centered: fx.Int32,
        ):
            row = fx.block_idx.x
            tid = fx.thread_idx.x
            row_base = row * cols
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()

            # Check row alignment at runtime: cols % vec_w == 0 takes fast 128b BufferCopy path.
            vec_tiles = cols // vec_w
            sumsq = fx.Float32(0.0)
            if vec_tiles * vec_w == cols:
                x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(row_base + cols, 1)))
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(cols, 1)))
                y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(row_base + cols, 1)))
                x_div = fx.logical_divide(x_t, fx.make_layout(vec_w, 1))
                w_div = fx.logical_divide(w_t, fx.make_layout(vec_w, 1))
                y_div = fx.logical_divide(y_t, fx.make_layout(vec_w, 1))
                in_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
                w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                row_vbase = row * vec_tiles

                for vi in fx.range(tid, vec_tiles, block_size):
                    xv = _load_vec(in_atom, vec_w, elem_ty, x_div, row_vbase + vi)
                    xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                    x2 = xf * xf
                    sumsq = sumsq + x2.reduce(ReductionOp.ADD)

                total_sumsq = BlockReduce(sumsq, fx.ReductionOp.ADD, storage=lds)
                inv_rms = fmath.rsqrt(total_sumsq / fx.Float32(cols) + eps)

                for vi in fx.range(tid, vec_tiles, block_size):
                    xv = _load_vec(in_atom, vec_w, elem_ty, x_div, row_vbase + vi)
                    wv = _load_vec(w_atom, vec_w, elem_ty, w_div, vi)
                    xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                    wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                    wf = (centered != 0).select(wf + fx.Float32(1.0), wf)
                    yf = (xf * inv_rms) * wf
                    _store_vec(out_atom, vec_w, elem_ty, _to_vec_elem(dtype_str, elem_ty, yf), y_div, row_vbase + vi)
            else:
                for col in fx.range(tid, cols, block_size):
                    xv = X[row_base + col]
                    xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                    sumsq = sumsq + xf * xf
                total_sumsq = BlockReduce(sumsq, fx.ReductionOp.ADD, storage=lds)
                inv_rms = fmath.rsqrt(total_sumsq / fx.Float32(cols) + eps)
                for col in fx.range(tid, cols, block_size):
                    xv = X[row_base + col]
                    wv = W[col]
                    xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                    wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                    wf = (centered != 0).select(wf + fx.Float32(1.0), wf)
                    yf = (xf * inv_rms) * wf
                    Y[row_base + col] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)

        @flyc.jit
        def launch_rmsnorm_vec(
            X: fx.Pointer,
            W: fx.Pointer,
            Y: fx.Pointer,
            rows: fx.Int32,
            cols: fx.Int32,
            eps: fx.Float32,
            centered: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            _rmsnorm_vec_kernel(X, W, Y, cols, eps, centered).launch(
                grid=(rows, 1, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_vec():
            return (
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                fx.Int32(4),
                fx.Int32(256),
                fx.Float32(1e-6),
                fx.Int32(0),
                fx.Stream(None),
            )

        return launch_rmsnorm_vec, sample_args_vec

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _rmsnorm_kernel(
        X: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        cols: fx.Int32,
        eps: fx.Float32,
        centered: fx.Int32,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        row_base = row * cols
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        sumsq = fx.Float32(0.0)
        if fx.const_expr(vec_pass == 1):
            for col in fx.range(tid, cols, block_size):
                xv = X[row_base + col]
                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                sumsq = sumsq + xf * xf
        else:
            stride = block_size * vec_pass
            full_end = (cols // stride) * stride
            for base_col in fx.range(0, full_end, stride):
                for u in fx.range_constexpr(vec_pass):
                    c = base_col + u * block_size + tid
                    xv = X[row_base + c]
                    xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                    sumsq = sumsq + xf * xf
            for col in fx.range(full_end + tid, cols, block_size):
                xv = X[row_base + col]
                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                sumsq = sumsq + xf * xf

        total_sumsq = BlockReduce(sumsq, fx.ReductionOp.ADD, storage=lds)
        inv_rms = fmath.rsqrt(total_sumsq / fx.Float32(cols) + eps)

        if fx.const_expr(vec_pass == 1):
            for col in fx.range(tid, cols, block_size):
                xv = X[row_base + col]
                wv = W[col]
                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                wf = (centered != 0).select(wf + fx.Float32(1.0), wf)
                yf = (xf * inv_rms) * wf
                Y[row_base + col] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)
        else:
            stride = block_size * vec_pass
            full_end = (cols // stride) * stride
            for base_col in fx.range(0, full_end, stride):
                for u in fx.range_constexpr(vec_pass):
                    c = base_col + u * block_size + tid
                    xv = X[row_base + c]
                    wv = W[c]
                    xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                    wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                    wf = (centered != 0).select(wf + fx.Float32(1.0), wf)
                    yf = (xf * inv_rms) * wf
                    Y[row_base + c] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)
            for col in fx.range(full_end + tid, cols, block_size):
                xv = X[row_base + col]
                wv = W[col]
                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                wf = (centered != 0).select(wf + fx.Float32(1.0), wf)
                yf = (xf * inv_rms) * wf
                Y[row_base + col] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)

    @flyc.jit
    def launch_rmsnorm(
        X: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        rows: fx.Int32,
        cols: fx.Int32,
        eps: fx.Float32,
        centered: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rmsnorm_kernel(X, W, Y, cols, eps, centered).launch(
            grid=(rows, 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(4),
            fx.Int32(256),
            fx.Float32(1e-6),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_rmsnorm, sample_args


def make_mul_launcher(
    dtype_str: str,
    block_size: int = 256,
    ilp: int = 1,
    vec_bits: int = 128,
    cache_mod: int = 0,
):
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    vec_w = (vec_bits // ebits) if vec_bits in (64, 128) else 1

    if vec_w > 1:
        copy_cls = fx.rocdl.BufferCopy128b if vec_bits == 128 else fx.rocdl.BufferCopy64b

        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _mul_vec_kernel(A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
            n_vec = n // vec_w
            a_t = fx.rocdl.make_buffer_tensor(fx.make_view(A, fx.make_layout(n, 1)))
            b_t = fx.rocdl.make_buffer_tensor(fx.make_view(B, fx.make_layout(n, 1)))
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(n, 1)))
            a_div = fx.logical_divide(a_t, fx.make_layout(vec_w, 1))
            b_div = fx.logical_divide(b_t, fx.make_layout(vec_w, 1))
            y_div = fx.logical_divide(y_t, fx.make_layout(vec_w, 1))
            in_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)
            out_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)

            base = (fx.block_idx.x * fx.block_dim.x) * ilp + fx.thread_idx.x
            for u in fx.range_constexpr(ilp):
                vidx = base + u * block_size
                if vidx < n_vec:
                    av = _load_vec(in_atom, vec_w, elem_ty, a_div, vidx)
                    bv = _load_vec(in_atom, vec_w, elem_ty, b_div, vidx)
                    if fx.const_expr(dtype_str == "fp32"):
                        yv = av * bv
                    else:
                        yv = _to_vec_elem(dtype_str, elem_ty, av.to(fx.Float32) * bv.to(fx.Float32))
                    _store_vec(out_atom, vec_w, elem_ty, yv, y_div, vidx)

            if fx.block_idx.x == 0:
                tail_start = n_vec * vec_w
                tidx = tail_start + fx.thread_idx.x
                if tidx < n:
                    if fx.const_expr(dtype_str == "fp32"):
                        Y[tidx] = A[tidx] * B[tidx]
                    else:
                        Y[tidx] = (A[tidx].to(fx.Float32) * B[tidx].to(fx.Float32)).to(elem_ty)

        @flyc.jit
        def launch_mul_vec(
            A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer, n: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            n_vec = (n + (vec_w - 1)) // vec_w
            span = block_size * ilp
            grid_x = (n_vec + (span - 1)) // span
            _mul_vec_kernel(A, B, Y, n).launch(grid=(grid_x, 1, 1), block=(block_size, 1, 1), stream=stream)

        def sample_args_vec():
            return (
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                fx.Int32(block_size * ilp * vec_w),
                fx.Stream(None),
            )

        return launch_mul_vec, sample_args_vec

    @flyc.kernel
    def _mul_kernel(A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
        idx = fx.block_idx.x * fx.block_dim.x + fx.thread_idx.x
        if idx < n:
            if fx.const_expr(dtype_str == "fp32"):
                Y[idx] = A[idx] * B[idx]
            else:
                Y[idx] = (A[idx].to(fx.Float32) * B[idx].to(fx.Float32)).to(elem_ty)

    @flyc.jit
    def launch_mul(
        A: fx.Pointer, B: fx.Pointer, Y: fx.Pointer, n: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = (n + (block_size - 1)) // block_size
        _mul_kernel(A, B, Y, n).launch(grid=(grid_x, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(block_size),
            fx.Stream(None),
        )

    return launch_mul, sample_args


def _cvt_f32_to_bf16_vec(dtype_str: str, elem_ty, y_f32):
    return _to_vec_elem(dtype_str, elem_ty, y_f32)


def _dot_vec_f32(dtype_str: str, av, bv, vec_w: int, acc):
    if fx.const_expr(dtype_str == "fp32"):
        p = av * bv
        return acc + p.reduce(ReductionOp.ADD)
    if fx.const_expr(dtype_str == "bf16" and vec_w == 8):
        # 4x native RDNA4 v_dot2_f32_bf16 (2 BF16 MACs per instruction).
        from flydsl._mlir import ir as _ir
        bf16_ir = _ir.BF16Type.get()
        v2_ty = _ir.VectorType.get([2], bf16_ir)
        f32_ir = _ir.F32Type.get()
        cur = acc.ir_value() if hasattr(acc, "ir_value") else acc
        for pair in fx.range_constexpr(4):
            a2 = fx.Vector.from_elements([av[pair * 2], av[pair * 2 + 1]], fx.BFloat16)
            b2 = fx.Vector.from_elements([bv[pair * 2], bv[pair * 2 + 1]], fx.BFloat16)
            a2_ir = a2.ir_value() if hasattr(a2, "ir_value") else a2
            b2_ir = b2.ir_value() if hasattr(b2, "ir_value") else b2
            cur = fx.rocdl.fdot2_f32_bf16(f32_ir, a2_ir, b2_ir, cur, clamp=False).result
        return fx.Float32(cur)
    af = av.to(fx.Float32)
    bf = bv.to(fx.Float32)
    return acc + (af * bf).reduce(ReductionOp.ADD)


def make_silu_mul_launcher(
    dtype_str: str,
    block_size: int = 256,
    ilp: int = 1,
    vec_bits: int = 0,
    cache_mod: int = 0,
):
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    is_f32 = dtype_str == "fp32"
    vec_w = (vec_bits // ebits) if vec_bits in (64, 128) else 1
    log2e = fx.Float32(1.4426950408889634)

    if vec_w > 1:
        copy_cls = fx.rocdl.BufferCopy128b if vec_bits == 128 else fx.rocdl.BufferCopy64b

        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _silu_mul_vec_kernel(G: fx.Pointer, U: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
            n_vec = n // vec_w
            g_t = fx.rocdl.make_buffer_tensor(fx.make_view(G, fx.make_layout(n, 1)))
            u_t = fx.rocdl.make_buffer_tensor(fx.make_view(U, fx.make_layout(n, 1)))
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(n, 1)))
            g_div = fx.logical_divide(g_t, fx.make_layout(vec_w, 1))
            u_div = fx.logical_divide(u_t, fx.make_layout(vec_w, 1))
            y_div = fx.logical_divide(y_t, fx.make_layout(vec_w, 1))
            in_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)
            out_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)

            base = (fx.block_idx.x * fx.block_dim.x) * ilp + fx.thread_idx.x
            for u in fx.range_constexpr(ilp):
                vidx = base + u * block_size
                if vidx < n_vec:
                    gv = _load_vec(in_atom, vec_w, elem_ty, g_div, vidx)
                    uv = _load_vec(in_atom, vec_w, elem_ty, u_div, vidx)
                    gf = gv if fx.const_expr(is_f32) else gv.to(fx.Float32)
                    uf = uv if fx.const_expr(is_f32) else uv.to(fx.Float32)
                    sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-gf) * log2e))
                    yf = (gf * sig) * uf
                    _store_vec(out_atom, vec_w, elem_ty, _to_vec_elem(dtype_str, elem_ty, yf), y_div, vidx)

            if fx.block_idx.x == 0:
                tidx = n_vec * vec_w + fx.thread_idx.x
                if tidx < n:
                    gf = G[tidx] if fx.const_expr(is_f32) else G[tidx].to(fx.Float32)
                    uf = U[tidx] if fx.const_expr(is_f32) else U[tidx].to(fx.Float32)
                    sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-gf) * log2e))
                    yf = (gf * sig) * uf
                    Y[tidx] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)

        @flyc.jit
        def launch_silu_mul_vec(
            G: fx.Pointer, U: fx.Pointer, Y: fx.Pointer, n: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            n_vec = (n + (vec_w - 1)) // vec_w
            span = block_size * ilp
            grid_x = (n_vec + (span - 1)) // span
            _silu_mul_vec_kernel(G, U, Y, n).launch(grid=(grid_x, 1, 1), block=(block_size, 1, 1), stream=stream)

        def sample_args_vec():
            return (
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                fx.Int32(block_size * ilp * vec_w),
                fx.Stream(None),
            )

        return launch_silu_mul_vec, sample_args_vec

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _silu_mul_kernel(G: fx.Pointer, U: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
        idx = fx.block_idx.x * fx.block_dim.x + fx.thread_idx.x
        if idx < n:
            gv = G[idx]
            uv = U[idx]
            gf = gv if fx.const_expr(is_f32) else gv.to(fx.Float32)
            uf = uv if fx.const_expr(is_f32) else uv.to(fx.Float32)
            sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-gf) * log2e))
            yf = (gf * sig) * uf
            Y[idx] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)

    @flyc.jit
    def launch_silu_mul(
        G: fx.Pointer, U: fx.Pointer, Y: fx.Pointer, n: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = (n + (block_size - 1)) // block_size
        _silu_mul_kernel(G, U, Y, n).launch(grid=(grid_x, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(block_size),
            fx.Stream(None),
        )

    return launch_silu_mul, sample_args


def make_linear_launcher(
    dtype_str: str,
    warps_per_block: int = 4,
    rows_per_warp: int = 1,
    vec_bits: int = 128,
    cache_mod: int = 2,
    use_fdot2: int = 0,
    ilp: int = 1,
):
    """Vectorized wave32 GEMV/GEMM: Y[M, N] = X[M, K] @ W[N, K]^T.

    Fast path (K % vec_w == 0): 128b BufferCopy along K with optional ILP
    (`ilp` vectors in flight per lane), X reused across `rows_per_warp` output
    rows per wave32, non-temporal cache hints on W, and optional native RDNA4
    fdot2_f32_bf16. Tail-safe scalar fallback otherwise.
    """
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    is_f32 = dtype_str == "fp32"
    vec_w = (vec_bits // ebits) if vec_bits in (64, 128) else 1
    block_size = warps_per_block * 32
    do_fdot2 = bool(use_fdot2) and dtype_str == "bf16" and vec_w == 8
    ilp_k = max(1, int(ilp))

    if vec_w > 1:
        copy_cls = fx.rocdl.BufferCopy128b if vec_bits == 128 else fx.rocdl.BufferCopy64b

        @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
        def _linear_vec_kernel(
            X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
            M: fx.Int32, N: fx.Int32, K: fx.Int32,
        ):
            tid = fx.thread_idx.x
            warp = tid // 32
            lane = tid % 32
            n_base = (fx.block_idx.x * warps_per_block + warp) * rows_per_warp
            m_idx = fx.block_idx.y
            k_vec = K // vec_w

            if n_base < N and m_idx < M:
                if k_vec * vec_w == K:
                    x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
                    w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * K, 1)))
                    x_div = fx.logical_divide(x_t, fx.make_layout(vec_w, 1))
                    w_div = fx.logical_divide(w_t, fx.make_layout(vec_w, 1))
                    x_atom = fx.make_copy_atom(copy_cls(0), ebits)
                    w_atom = fx.make_copy_atom(copy_cls(cache_mod), ebits)
                    xv_base = m_idx * k_vec

                    # Explicit scalar accumulators ensure FlyDSL promotes them to SSA loop iter_args.
                    def _step(xf, wv, acc):
                        if fx.const_expr(do_fdot2):
                            return _dot_vec_f32(dtype_str, xf, wv, vec_w, acc)
                        if fx.const_expr(is_f32):
                            return acc + (xf * wv).reduce(ReductionOp.ADD)
                        return acc + (xf * wv.to(fx.Float32)).reduce(ReductionOp.ADD)

                    if fx.const_expr(rows_per_warp == 1):
                        a0 = fx.Float32(0.0)
                        if fx.const_expr(ilp_k > 1):
                            stride_kv = 32 * ilp_k
                            full_kv = (k_vec // stride_kv) * stride_kv
                            w_vbase0 = n_base * k_vec
                            for kb in fx.range(0, full_kv, stride_kv):
                                for u in fx.range_constexpr(ilp_k):
                                    kvi = kb + u * 32 + lane
                                    xv = _load_vec(x_atom, vec_w, elem_ty, x_div, xv_base + kvi)
                                    xf = xv if fx.const_expr(is_f32 or do_fdot2) else xv.to(fx.Float32)
                                    wv0 = _load_vec(w_atom, vec_w, elem_ty, w_div, w_vbase0 + kvi)
                                    a0 = _step(xf, wv0, a0)
                            for kv in fx.range(full_kv + lane, k_vec, 32):
                                xv = _load_vec(x_atom, vec_w, elem_ty, x_div, xv_base + kv)
                                xf = xv if fx.const_expr(is_f32 or do_fdot2) else xv.to(fx.Float32)
                                wv0 = _load_vec(w_atom, vec_w, elem_ty, w_div, w_vbase0 + kv)
                                a0 = _step(xf, wv0, a0)
                        else:
                            for kv in fx.range(lane, k_vec, 32):
                                xv = _load_vec(x_atom, vec_w, elem_ty, x_div, xv_base + kv)
                                xf = xv if fx.const_expr(is_f32 or do_fdot2) else xv.to(fx.Float32)
                                wv0 = _load_vec(w_atom, vec_w, elem_ty, w_div, n_base * k_vec + kv)
                                a0 = _step(xf, wv0, a0)
                        t0 = fx.coop.warp_sum(a0, width=32)
                        if lane == 0:
                            Y[m_idx * N + n_base] = t0 if fx.const_expr(is_f32) else t0.to(elem_ty)
                    elif fx.const_expr(rows_per_warp == 2):
                        a0 = fx.Float32(0.0)
                        a1 = fx.Float32(0.0)
                        n1 = n_base + 1
                        has1 = n1 < N
                        for kv in fx.range(lane, k_vec, 32):
                            xv = _load_vec(x_atom, vec_w, elem_ty, x_div, xv_base + kv)
                            xf = xv if fx.const_expr(is_f32 or do_fdot2) else xv.to(fx.Float32)
                            wv0 = _load_vec(w_atom, vec_w, elem_ty, w_div, n_base * k_vec + kv)
                            a0 = _step(xf, wv0, a0)
                            if has1:
                                wv1 = _load_vec(w_atom, vec_w, elem_ty, w_div, n1 * k_vec + kv)
                                a1 = _step(xf, wv1, a1)
                        t0 = fx.coop.warp_sum(a0, width=32)
                        if lane == 0:
                            Y[m_idx * N + n_base] = t0 if fx.const_expr(is_f32) else t0.to(elem_ty)
                        if has1:
                            t1 = fx.coop.warp_sum(a1, width=32)
                            if lane == 0:
                                Y[m_idx * N + n1] = t1 if fx.const_expr(is_f32) else t1.to(elem_ty)
                    else:
                        # rows_per_warp == 4 (fast un-predicated path when n_base + 3 < N).
                        a0 = fx.Float32(0.0)
                        a1 = fx.Float32(0.0)
                        a2 = fx.Float32(0.0)
                        a3 = fx.Float32(0.0)
                        if n_base + 3 < N:
                            for kv in fx.range(lane, k_vec, 32):
                                xv = _load_vec(x_atom, vec_w, elem_ty, x_div, xv_base + kv)
                                xf = xv if fx.const_expr(is_f32 or do_fdot2) else xv.to(fx.Float32)
                                wv0 = _load_vec(w_atom, vec_w, elem_ty, w_div, n_base * k_vec + kv)
                                wv1 = _load_vec(w_atom, vec_w, elem_ty, w_div, (n_base + 1) * k_vec + kv)
                                wv2 = _load_vec(w_atom, vec_w, elem_ty, w_div, (n_base + 2) * k_vec + kv)
                                wv3 = _load_vec(w_atom, vec_w, elem_ty, w_div, (n_base + 3) * k_vec + kv)
                                a0 = _step(xf, wv0, a0)
                                a1 = _step(xf, wv1, a1)
                                a2 = _step(xf, wv2, a2)
                                a3 = _step(xf, wv3, a3)
                            s0 = fx.coop.warp_sum(a0, width=32)
                            s1 = fx.coop.warp_sum(a1, width=32)
                            s2 = fx.coop.warp_sum(a2, width=32)
                            s3 = fx.coop.warp_sum(a3, width=32)
                            if lane == 0:
                                Y[m_idx * N + n_base] = s0 if fx.const_expr(is_f32) else s0.to(elem_ty)
                                Y[m_idx * N + n_base + 1] = s1 if fx.const_expr(is_f32) else s1.to(elem_ty)
                                Y[m_idx * N + n_base + 2] = s2 if fx.const_expr(is_f32) else s2.to(elem_ty)
                                Y[m_idx * N + n_base + 3] = s3 if fx.const_expr(is_f32) else s3.to(elem_ty)
                        else:
                            for r in fx.range_constexpr(rows_per_warp):
                                n_r = n_base + r
                                if n_r < N:
                                    acc_t = fx.Float32(0.0)
                                    for kv in fx.range(lane, k_vec, 32):
                                        xv = _load_vec(x_atom, vec_w, elem_ty, x_div, xv_base + kv)
                                        xf = xv if fx.const_expr(is_f32 or do_fdot2) else xv.to(fx.Float32)
                                        wv = _load_vec(w_atom, vec_w, elem_ty, w_div, n_r * k_vec + kv)
                                        acc_t = _step(xf, wv, acc_t)
                                    tt = fx.coop.warp_sum(acc_t, width=32)
                                    if lane == 0:
                                        Y[m_idx * N + n_r] = tt if fx.const_expr(is_f32) else tt.to(elem_ty)
                else:
                    x_base = m_idx * K
                    for r in fx.range_constexpr(rows_per_warp):
                        n_r = n_base + r
                        if n_r < N:
                            w_base = n_r * K
                            acc = fx.Float32(0.0)
                            for k in fx.range(lane, K, 32):
                                xv = X[x_base + k]
                                wv = W[w_base + k]
                                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                                wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                                acc = acc + xf * wf
                            total = fx.coop.warp_sum(acc, width=32)
                            if lane == 0:
                                Y[m_idx * N + n_r] = total if fx.const_expr(is_f32) else total.to(elem_ty)

        @flyc.jit
        def launch_linear_vec(
            X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
            M: fx.Int32, N: fx.Int32, K: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            rows_per_block = warps_per_block * rows_per_warp
            grid_x = (N + (rows_per_block - 1)) // rows_per_block
            _linear_vec_kernel(X, W, Y, M, N, K).launch(
                grid=(grid_x, M, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_vec():
            return (
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                flyc.from_c_void_p(elem_ty, None, assumed_align=16),
                fx.Int32(4),
                fx.Int32(256),
                fx.Int32(256),
                fx.Stream(None),
            )

        return launch_linear_vec, sample_args_vec

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _linear_kernel(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = tid // 32
        lane = tid % 32
        n_idx = fx.block_idx.x * warps_per_block + warp
        m_idx = fx.block_idx.y
        if n_idx < N and m_idx < M:
            x_base = m_idx * K
            w_base = n_idx * K
            acc = fx.Float32(0.0)
            for k in fx.range(lane, K, 32):
                xv = X[x_base + k]
                wv = W[w_base + k]
                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
                acc = acc + xf * wf
            total = fx.coop.warp_sum(acc, width=32)
            if lane == 0:
                Y[m_idx * N + n_idx] = total if fx.const_expr(is_f32) else total.to(elem_ty)

    @flyc.jit
    def launch_linear(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = (N + (warps_per_block - 1)) // warps_per_block
        _linear_kernel(X, W, Y, M, N, K).launch(
            grid=(grid_x, M, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(4),
            fx.Int32(256),
            fx.Int32(256),
            fx.Stream(None),
        )

    return launch_linear, sample_args


def make_linear_wmma_launcher(
    dtype_str: str,
    reg_m: int = 2,
    reg_n: int = 2,
    reg_k: int = 2,
    waves_m: int = 2,
    waves_n: int = 2,
    group_m: int = 8,
    a_k_pad: int = 8,
    b_k_pad: int = 8,
):
    """RDNA4 gfx120x.wmma 16x16x16 BF16/FP16 -> FP32 GEMM (dynamic M, N, K).

    Adapted from FlyDSL's rdna_f16_gemm.py: double-buffered K-padded LDS,
    128-bit BufferCopy G2S, L2-swizzled block IDs, FP32 accumulation.
    Requires M % BLOCK_M == 0, N % BLOCK_N == 0, K % (2 * BLOCK_K) == 0, K >= 2 * BLOCK_K.
    """
    from flydsl.expr.typing import Vector as Vec

    WMMA_M, WMMA_N, WMMA_K, WAVE_SIZE = 16, 16, 16, 32
    BLOCK_M = WMMA_M * reg_m * waves_m
    BLOCK_N = WMMA_N * reg_n * waves_n
    BLOCK_K = WMMA_K * reg_k
    NUM_WAVES = waves_m * waves_n
    THREADS_PER_BLOCK = NUM_WAVES * WAVE_SIZE

    elem_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16
    out_elem_cls = elem_cls
    elem_bits = elem_cls.width
    load_vec = 128 // elem_bits  # 8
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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        num_k_tiles: fx.Int32,
        tiled_mma: fx.TiledMma,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        pid = fx.block_idx.x

        # Swizzle workgroup mapping for L2/MALL locality (clamp final partial M group).
        gm_c = fx.Int32(group_m)
        num_pid_in_group = gm_c * grid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * gm_c
        rem_m = grid_m - first_pid_m
        group_size_m = (rem_m < gm_c).select(rem_m, gm_c)
        pid_in_group = pid % num_pid_in_group
        bid_m = first_pid_m + (pid_in_group % group_size_m)
        bid_n = pid_in_group // group_size_m

        gA = fx.rocdl.make_buffer_tensor(arg_a)
        gB = fx.rocdl.make_buffer_tensor(arg_bt)
        gC = fx.rocdl.make_buffer_tensor(arg_c)

        tA = fx.flat_divide(gA, fx.make_tile(BLOCK_M, BLOCK_K))[None, None, bid_m, None]
        tB = fx.flat_divide(gB, fx.make_tile(BLOCK_N, BLOCK_K))[None, None, bid_n, None]
        tC = fx.flat_divide(gC, fx.make_tile(BLOCK_M, BLOCK_N))[None, None, bid_m, bid_n]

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

        copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy(out_elem_cls.width), out_elem_cls)
        thr_r2g_C = fx.make_tiled_copy_C(copy_out, tiled_mma).get_slice(tid)
        pC_g = thr_r2g_C.partition_S(tC)
        frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)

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

        # K guaranteed even >= 2 * BLOCK_K, so tail is always 2 K-tiles.
        loop_end = (num_k_tiles - fx.Int32(2)) // fx.Int32(2)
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

        acc_vec = Vec(frag_C.load())
        out_elems = [acc_vec[p].to(out_elem_cls) for p in fx.range_constexpr(acc_size)]
        frag_C_out.store(fx.Vector.from_elements(out_elems, out_elem_cls))
        fx.copy(copy_out, frag_C_retile, pC_g)

    @flyc.jit
    def launch_linear_wmma(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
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
            arg_c_2d, arg_a_2d, arg_bt_2d, grid_m, grid_n, num_k_tiles, tiled_mma, tiled_copy_g2s
        ).launch(
            grid=(grid_m * grid_n, 1, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_cls, None, assumed_align=16),
            flyc.from_c_void_p(elem_cls, None, assumed_align=16),
            flyc.from_c_void_p(elem_cls, None, assumed_align=16),
            fx.Int32(128),
            fx.Int32(256),
            fx.Int32(256),
            fx.Stream(None),
        )

    return launch_linear_wmma, sample_args


def make_linear_fp32_tiled_launcher(
    dtype_str: str = "fp32",
    bm: int = 4,
    bn: int = 8,
    wp: int = 4,
    ilp: int = 2,
):
    """Exact FP32 warp-register-tiled GEMM: Y[M, N] = X[M, K] @ W[N, K]^T.

    Zero LDS, zero barriers: each wave32 owns a [bm x bn] output tile,
    cooperates along K with 128b float4 loads + ILP register prefetch + fmath.fma,
    and finishes with a 32-wide warp_sum tree reduction matching flydsl_linear_fp32.
    Tail-safe for arbitrary M, N; requires K % 4 == 0 (enforced by manifest predicate).
    """
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, scf

    del dtype_str
    block_size = wp * 32
    n_acc = bm * bn
    ilp_k = max(1, int(ilp))

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _linear_fp32_tiled_kernel(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wid = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        m0 = fx.block_idx.y * fx.Int32(bm)
        n0 = (fx.block_idx.x * fx.Int32(wp) + wid) * fx.Int32(bn)

        if m0 < M and n0 < N:
            k_vec = K // fx.Int32(4)
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * K, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * K, 1)))
            x_div = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_div = fx.logical_divide(w_t, fx.make_layout(4, 1))
            vec_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

            x_bases = [fx.min(m0 + fx.Int32(r), M - fx.Int32(1)) * k_vec for r in range(bm)]
            w_bases = [fx.min(n0 + fx.Int32(c), N - fx.Int32(1)) * k_vec for c in range(bn)]

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            zero_f = fx.Float32(0.0).ir_value()
            stride_k = 32 * ilp_k
            full_kv = (k_vec // fx.Int32(stride_k)) * fx.Int32(stride_k)

            def _accum_step(kvi, accs):
                xv = [_load_vec(vec_atom, 4, fx.Float32, x_div, x_bases[r] + kvi) for r in range(bm)]
                wv = [_load_vec(vec_atom, 4, fx.Float32, w_div, w_bases[c] + kvi) for c in range(bn)]
                for r in fx.range_constexpr(bm):
                    for c in fx.range_constexpr(bn):
                        a = accs[r * bn + c]
                        for u in fx.range_constexpr(4):
                            a = fmath.fma(xv[r][u], wv[c][u], a)
                        accs[r * bn + c] = a

            lp = scf.ForOp(
                arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
                arith.index_cast(idx_ty, full_kv.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(stride_k).ir_value()),
                [zero_f for _ in range(n_acc)],
            )
            with ir.InsertionPoint(lp.body):
                kb = fx.Int32(arith.index_cast(i32_ty, lp.induction_variable))
                accs = [fx.Float32(lp.inner_iter_args[i]) for i in range(n_acc)]
                for s in fx.range_constexpr(ilp_k):
                    _accum_step(kb + fx.Int32(s * 32) + lane, accs)
                scf.YieldOp([a.ir_value() for a in accs])

            lp_t = scf.ForOp(
                arith.index_cast(idx_ty, (full_kv + lane).ir_value()),
                arith.index_cast(idx_ty, k_vec.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(32).ir_value()),
                [lp.results[i] for i in range(n_acc)],
            )
            with ir.InsertionPoint(lp_t.body):
                kv = fx.Int32(arith.index_cast(i32_ty, lp_t.induction_variable))
                accs = [fx.Float32(lp_t.inner_iter_args[i]) for i in range(n_acc)]
                _accum_step(kv, accs)
                scf.YieldOp([a.ir_value() for a in accs])

            # Keep warp_sum unconditional across the wave (m0/n0 are wave-uniform).
            for r in fx.range_constexpr(bm):
                mg = m0 + fx.Int32(r)
                for c in fx.range_constexpr(bn):
                    ng = n0 + fx.Int32(c)
                    tot = fx.coop.warp_sum(fx.Float32(lp_t.results[r * bn + c]), width=32)
                    if lane == fx.Int32(0) and mg < M and ng < N:
                        Y[mg * N + ng] = tot

    @flyc.jit
    def launch_linear_fp32_tiled(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_n = (N + fx.Int32(bn * wp - 1)) // fx.Int32(bn * wp)
        grid_m = (M + fx.Int32(bm - 1)) // fx.Int32(bm)
        _linear_fp32_tiled_kernel(X, W, Y, M, N, K).launch(
            grid=(grid_n, grid_m, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            fx.Int32(1024),
            fx.Int32(128),
            fx.Int32(2304),
            fx.Stream(None),
        )

    return launch_linear_fp32_tiled, sample_args


def make_rope_launcher(dtype_str: str):
    """RoPE for q[M, HQ, D], k[M, HKV, D] using device INT32 pos_ids[M].

    Supports both HF Llama half-split (interleaved=0) and paired (interleaved=1).
    cos/sin have shape [cos_len, D/2].
    """
    elem_ty = _DTYPE_MAP[dtype_str]
    is_f32 = dtype_str == "fp32"
    block_size = 64

    @flyc.kernel
    def _rope_kernel(
        Q: fx.Pointer, K: fx.Pointer,
        COS: fx.Pointer, SIN: fx.Pointer,
        POS: fx.Pointer,
        QO: fx.Pointer, KO: fx.Pointer,
        HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        interleaved: fx.Int32,
    ):
        m = fx.block_idx.x
        h = fx.block_idx.y
        tid = fx.thread_idx.x
        half_d = D // 2
        pos = POS[m]
        cs_base = pos * half_d

        if interleaved == 0 and half_d == 64:
            # Vectorized 128-bit BufferCopy fast path for D=128 non-interleaved RoPE.
            ebits = _ELEM_BITS[dtype_str]
            vec_w = 128 // ebits
            vecs_per_half = 64 // vec_w
            if tid < vecs_per_half:
                atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                cos_t = fx.rocdl.make_buffer_tensor(fx.make_view(COS, fx.make_layout((pos + 1) * 64, 1)))
                sin_t = fx.rocdl.make_buffer_tensor(fx.make_view(SIN, fx.make_layout((pos + 1) * 64, 1)))
                cos_d = fx.logical_divide(cos_t, fx.make_layout(vec_w, 1))
                sin_d = fx.logical_divide(sin_t, fx.make_layout(vec_w, 1))
                c = _load_vec(atom, vec_w, elem_ty, cos_d, pos * vecs_per_half + tid)
                s = _load_vec(atom, vec_w, elem_ty, sin_d, pos * vecs_per_half + tid)
                cf = c if fx.const_expr(is_f32) else c.to(fx.Float32)
                sf = s if fx.const_expr(is_f32) else s.to(fx.Float32)
                if h < HQ:
                    q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout((m + 1) * HQ * 128, 1)))
                    qo_t = fx.rocdl.make_buffer_tensor(fx.make_view(QO, fx.make_layout((m + 1) * HQ * 128, 1)))
                    q_d = fx.logical_divide(q_t, fx.make_layout(vec_w, 1))
                    qo_d = fx.logical_divide(qo_t, fx.make_layout(vec_w, 1))
                    bv = (m * HQ + h) * (2 * vecs_per_half) + tid
                    x0 = _load_vec(atom, vec_w, elem_ty, q_d, bv)
                    x1 = _load_vec(atom, vec_w, elem_ty, q_d, bv + vecs_per_half)
                    x0f = x0 if fx.const_expr(is_f32) else x0.to(fx.Float32)
                    x1f = x1 if fx.const_expr(is_f32) else x1.to(fx.Float32)
                    y0 = x0f * cf - x1f * sf
                    y1 = x1f * cf + x0f * sf
                    _store_vec(atom, vec_w, elem_ty, y0 if fx.const_expr(is_f32) else y0.to(elem_ty), qo_d, bv)
                    _store_vec(atom, vec_w, elem_ty, y1 if fx.const_expr(is_f32) else y1.to(elem_ty), qo_d, bv + vecs_per_half)
                else:
                    hk = h - HQ
                    k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout((m + 1) * HKV * 128, 1)))
                    ko_t = fx.rocdl.make_buffer_tensor(fx.make_view(KO, fx.make_layout((m + 1) * HKV * 128, 1)))
                    k_d = fx.logical_divide(k_t, fx.make_layout(vec_w, 1))
                    ko_d = fx.logical_divide(ko_t, fx.make_layout(vec_w, 1))
                    bv = (m * HKV + hk) * (2 * vecs_per_half) + tid
                    x0 = _load_vec(atom, vec_w, elem_ty, k_d, bv)
                    x1 = _load_vec(atom, vec_w, elem_ty, k_d, bv + vecs_per_half)
                    x0f = x0 if fx.const_expr(is_f32) else x0.to(fx.Float32)
                    x1f = x1 if fx.const_expr(is_f32) else x1.to(fx.Float32)
                    y0 = x0f * cf - x1f * sf
                    y1 = x1f * cf + x0f * sf
                    _store_vec(atom, vec_w, elem_ty, y0 if fx.const_expr(is_f32) else y0.to(elem_ty), ko_d, bv)
                    _store_vec(atom, vec_w, elem_ty, y1 if fx.const_expr(is_f32) else y1.to(elem_ty), ko_d, bv + vecs_per_half)
        elif h < HQ:
            base = (m * HQ + h) * D
            for d in fx.range(tid, half_d, block_size):
                c = COS[cs_base + d]
                s = SIN[cs_base + d]
                cf = c if fx.const_expr(is_f32) else c.to(fx.Float32)
                sf = s if fx.const_expr(is_f32) else s.to(fx.Float32)
                i0 = base + d
                i1 = base + d + half_d
                if interleaved != 0:
                    i0 = base + d * 2
                    i1 = base + d * 2 + 1
                x0 = Q[i0]
                x1 = Q[i1]
                x0f = x0 if fx.const_expr(is_f32) else x0.to(fx.Float32)
                x1f = x1 if fx.const_expr(is_f32) else x1.to(fx.Float32)
                y0 = x0f * cf - x1f * sf
                y1 = x1f * cf + x0f * sf
                QO[i0] = y0 if fx.const_expr(is_f32) else y0.to(elem_ty)
                QO[i1] = y1 if fx.const_expr(is_f32) else y1.to(elem_ty)
        else:
            hk = h - HQ
            base = (m * HKV + hk) * D
            for d in fx.range(tid, half_d, block_size):
                c = COS[cs_base + d]
                s = SIN[cs_base + d]
                cf = c if fx.const_expr(is_f32) else c.to(fx.Float32)
                sf = s if fx.const_expr(is_f32) else s.to(fx.Float32)
                i0 = base + d
                i1 = base + d + half_d
                if interleaved != 0:
                    i0 = base + d * 2
                    i1 = base + d * 2 + 1
                x0 = K[i0]
                x1 = K[i1]
                x0f = x0 if fx.const_expr(is_f32) else x0.to(fx.Float32)
                x1f = x1 if fx.const_expr(is_f32) else x1.to(fx.Float32)
                y0 = x0f * cf - x1f * sf
                y1 = x1f * cf + x0f * sf
                KO[i0] = y0 if fx.const_expr(is_f32) else y0.to(elem_ty)
                KO[i1] = y1 if fx.const_expr(is_f32) else y1.to(elem_ty)

    @flyc.jit
    def launch_rope(
        Q: fx.Pointer, K: fx.Pointer,
        COS: fx.Pointer, SIN: fx.Pointer,
        POS: fx.Pointer,
        QO: fx.Pointer, KO: fx.Pointer,
        M: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        interleaved: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rope_kernel(Q, K, COS, SIN, POS, QO, KO, HQ, HKV, D, interleaved).launch(
            grid=(M, HQ + HKV, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(4),
            fx.Int32(16),
            fx.Int32(2),
            fx.Int32(128),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_rope, sample_args


def make_sdpa_launcher(dtype_str: str, max_head_dim: int = 256):
    """Wave32 online-softmax GQA SDPA (supports arbitrary D <= max_head_dim).

    One wave32 per (query_token m, query_head hq); caches Q and output
    accumulator in LDS (only 2 KB for max_head_dim=256).
    """
    elem_ty = _DTYPE_MAP[dtype_str]
    is_f32 = dtype_str == "fp32"

    @fx.struct
    class SdpaStorage:
        s_q: fx.Array[fx.Float32, max_head_dim, 16]
        s_o: fx.Array[fx.Float32, max_head_dim, 16]

    @flyc.kernel
    def _sdpa_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, KV: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        scale: fx.Float32, causal: fx.Int32,
    ):
        m = fx.block_idx.x
        hq = fx.block_idx.y
        lane = fx.thread_idx.x
        group = HQ // HKV
        hkv = hq // group
        q_base = (m * HQ + hq) * D

        smem = fx.SharedAllocator().allocate(SdpaStorage).peek()
        s_q = smem.s_q
        s_o = smem.s_o

        # Causal window: prefill (M==KV) attends [0..m]; decode (M==1) attends [0..KV-1].
        valid_kv = KV
        if causal != 0:
            cand = (KV - M) + m + 1
            valid_kv = (cand < KV).select(cand, KV)

        log2e = fx.Float32(1.4426950408889634)
        if D == 128:
            # Fast register-resident D==128 path: 32 lanes x 4 elems/lane (zero LDS, zero barrier, exp2).
            # Uses 64b BufferCopy for bf16/fp16 (4x16b) and 128b BufferCopy for fp32 (4x32b).
            ebits = _ELEM_BITS[dtype_str]
            copy_cls = fx.rocdl.BufferCopy128b if is_f32 else fx.rocdl.BufferCopy64b
            atom_q = fx.make_copy_atom(copy_cls(0), ebits)
            atom_kv = fx.make_copy_atom(copy_cls(0), ebits)
            q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
            k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV * HKV * 128, 1)))
            v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV * HKV * 128, 1)))
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
            q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
            k_div = fx.logical_divide(k_t, fx.make_layout(4, 1))
            v_div = fx.logical_divide(v_t, fx.make_layout(4, 1))
            y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))

            q_vidx = (m * HQ + hq) * 32 + lane
            qv = _load_vec(atom_q, 4, elem_ty, q_div, q_vidx)
            qf = qv if fx.const_expr(is_f32) else qv.to(fx.Float32)
            scale_l2 = scale * log2e

            o0 = fx.Float32(0.0)
            o1 = fx.Float32(0.0)
            o2 = fx.Float32(0.0)
            o3 = fx.Float32(0.0)
            m_prev = fx.Float32(-1e30)
            l_prev = fx.Float32(0.0)

            for j in fx.range(0, valid_kv, 1):
                kv_vidx = (j * HKV + hkv) * 32 + lane
                kv = _load_vec(atom_kv, 4, elem_ty, k_div, kv_vidx)
                kf = kv if fx.const_expr(is_f32) else kv.to(fx.Float32)
                dot = (qf * kf).reduce(ReductionOp.ADD)
                score = fx.coop.warp_sum(dot, width=32) * scale_l2

                vv = _load_vec(atom_kv, 4, elem_ty, v_div, kv_vidx)
                vf = vv if fx.const_expr(is_f32) else vv.to(fx.Float32)

                m_new = (score > m_prev).select(score, m_prev)
                alpha = fmath.exp2(m_prev - m_new)
                p = fmath.exp2(score - m_new)
                l_prev = l_prev * alpha + p
                m_prev = m_new

                o0 = o0 * alpha + p * vf[0]
                o1 = o1 * alpha + p * vf[1]
                o2 = o2 * alpha + p * vf[2]
                o3 = o3 * alpha + p * vf[3]

            inv_l = fx.Float32(1.0) / l_prev
            out_f = fx.Vector.from_elements([o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
            out_e = out_f if fx.const_expr(is_f32) else out_f.to(elem_ty)
            _store_vec(atom_q, 4, elem_ty, out_e, y_div, q_vidx)
        else:
            for d in fx.range(lane, D, 32):
                qv = Q[q_base + d]
                s_q[d] = qv if fx.const_expr(is_f32) else qv.to(fx.Float32)
                s_o[d] = fx.Float32(0.0)
            fx.gpu.barrier()

            scale_l2 = scale * log2e
            m_prev = fx.Float32(-1e30)
            l_prev = fx.Float32(0.0)

            for j in fx.range(0, valid_kv, 1):
                kv_base = (j * HKV + hkv) * D
                dot = fx.Float32(0.0)
                for d in fx.range(lane, D, 32):
                    kv = K[kv_base + d]
                    kf = kv if fx.const_expr(is_f32) else kv.to(fx.Float32)
                    dot = dot + s_q[d] * kf
                score = fx.coop.warp_sum(dot, width=32) * scale_l2

                m_new = (score > m_prev).select(score, m_prev)
                alpha = fmath.exp2(m_prev - m_new)
                p = fmath.exp2(score - m_new)
                l_new = l_prev * alpha + p

                for d in fx.range(lane, D, 32):
                    vv = V[kv_base + d]
                    vf = vv if fx.const_expr(is_f32) else vv.to(fx.Float32)
                    s_o[d] = s_o[d] * alpha + p * vf

                m_prev = m_new
                l_prev = l_new

            inv_l = fx.Float32(1.0) / l_prev
            for d in fx.range(lane, D, 32):
                yv = s_o[d] * inv_l
                Y[q_base + d] = yv if fx.const_expr(is_f32) else yv.to(elem_ty)

    @flyc.jit
    def launch_sdpa(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, KV: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        scale: fx.Float32, causal: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _sdpa_kernel(Q, K, V, Y, M, KV, HQ, HKV, D, scale, causal).launch(
            grid=(M, HQ, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(4),
            fx.Int32(4),
            fx.Int32(16),
            fx.Int32(2),
            fx.Int32(128),
            fx.Float32(0.0883883476),
            fx.Int32(1),
            fx.Stream(None),
        )

    return launch_sdpa, sample_args


def make_sdpa_tiled_launcher(dtype_str: str, tile_k: int = 8):
    """Multi-wave LDS-tiled GQA SDPA for D=128 and (HQ/HKV) % 4 == 0.

    4 waves/block (128 threads) process 4 query heads sharing the exact same
    (token m, KV head hkv) so causal length is identical across all 4 waves.
    Collaboratively loads K[tile_k, 128] and V[tile_k, 128] via 128b BufferCopy
    (1 instruction/thread for tile_k=8), cutting global K/V reads 4x and raising
    WGP occupancy to 64 waves/WGP (100% on gfx1201).
    """
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    is_f32 = dtype_str == "fp32"
    # For bf16/fp16, 128 threads x 8 elems = 1024 elems = 8 x 128.
    # For tile_k > 8, threads loop tile_k // 8 times.
    assert tile_k >= 8 and (tile_k % 8) == 0 and not is_f32
    lds_elems = tile_k * 128

    @fx.struct
    class TiledSdpaStorage:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    @flyc.kernel
    def _sdpa_tiled_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, KV: fx.Int32, HQ: fx.Int32, HKV: fx.Int32,
        scale: fx.Float32, causal: fx.Int32,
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

        smem = fx.SharedAllocator().allocate(TiledSdpaStorage).peek()
        s_k = smem.s_k
        s_v = smem.s_v

        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV * HKV * 128, 1)))
        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))

        g_atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
        q_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), ebits)
        sk_v = fx.make_view(s_k.ptr, fx.make_layout(lds_elems, 1))
        sv_v = fx.make_view(s_v.ptr, fx.make_layout(lds_elems, 1))
        sk_div = fx.logical_divide(sk_v, fx.make_layout(8, 1))
        sv_div = fx.logical_divide(sv_v, fx.make_layout(8, 1))
        sk_div4 = fx.logical_divide(sk_v, fx.make_layout(4, 1))
        sv_div4 = fx.logical_divide(sv_v, fx.make_layout(4, 1))
        uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)
        uni64 = fx.make_copy_atom(fx.UniversalCopy64b(), elem_ty)

        q_vidx = (m * HQ + hq) * 32 + lane
        qf = _load_vec(q_atom64, 4, elem_ty, q_div, q_vidx).to(fx.Float32)

        valid_kv = KV
        if causal != 0:
            cand = (KV - M) + m + 1
            valid_kv = (cand < KV).select(cand, KV)

        scale_l2 = scale * fx.Float32(1.4426950408889634)
        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)

        load_row = tid // 16
        load_c8 = tid % 16

        for t_base in fx.range(0, valid_kv, tile_k):
            # Collaborative 128b global -> LDS load.
            for st in fx.range_constexpr(tile_k // 8):
                tk_idx = st * 8 + load_row
                kv_row = t_base + tk_idx
                if kv_row < valid_kv:
                    src_vidx = (kv_row * HKV + hkv) * 16 + load_c8
                    dst_vidx = tk_idx * 16 + load_c8
                    kv_vec = _load_vec(g_atom128, 8, elem_ty, k_div, src_vidx)
                    vv_vec = _load_vec(g_atom128, 8, elem_ty, v_div, src_vidx)
                    _store_vec(uni128, 8, elem_ty, kv_vec, sk_div, dst_vidx)
                    _store_vec(uni128, 8, elem_ty, vv_vec, sv_div, dst_vidx)
            fx.gpu.barrier()

            rem = valid_kv - t_base
            tk_c = fx.Int32(tile_k)
            k_count = (rem < tk_c).select(rem, tk_c)
            for tk in fx.range(0, k_count, 1):
                sv_idx = tk * 32 + lane
                kf = _load_vec(uni64, 4, elem_ty, sk_div4, sv_idx).to(fx.Float32)
                dot = (qf * kf).reduce(ReductionOp.ADD)
                score = fx.coop.warp_sum(dot, width=32) * scale_l2
                vf = _load_vec(uni64, 4, elem_ty, sv_div4, sv_idx).to(fx.Float32)

                m_new = (score > m_prev).select(score, m_prev)
                alpha = fmath.exp2(m_prev - m_new)
                p = fmath.exp2(score - m_new)
                l_prev = l_prev * alpha + p
                m_prev = m_new
                o0 = o0 * alpha + p * vf[0]
                o1 = o1 * alpha + p * vf[1]
                o2 = o2 * alpha + p * vf[2]
                o3 = o3 * alpha + p * vf[3]
            fx.gpu.barrier()

        inv_l = fx.Float32(1.0) / l_prev
        out_f = fx.Vector.from_elements([o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
        _store_vec(q_atom64, 4, elem_ty, out_f.to(elem_ty), y_div, q_vidx)

    @flyc.jit
    def launch_sdpa_tiled(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, KV: fx.Int32, HQ: fx.Int32, HKV: fx.Int32, D: fx.Int32,
        scale: fx.Float32, causal: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_y = HQ // 4
        _sdpa_tiled_kernel(Q, K, V, Y, M, KV, HQ, HKV, scale, causal).launch(
            grid=(M, grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(128),
            fx.Int32(128),
            fx.Int32(16),
            fx.Int32(2),
            fx.Int32(128),
            fx.Float32(0.0883883476),
            fx.Int32(1),
            fx.Stream(None),
        )

    return launch_sdpa_tiled, sample_args


from loom_decode import (
    make_loom_decode_combine_launcher,
    make_loom_decode_splitk_launcher,
)
from loom_prefill_i8 import (
    make_loom_prefill_i8_launcher,
    make_loom_prefill_kv_pack_launcher,
    make_loom_prefill_kv_stats_launcher,
)
from kv_cache import make_kv_append_launcher
from embedding import make_embedding_launcher
from rope_kv import make_rope_kv_append_launcher
from kv_i8 import (
    make_kv_append_i8_launcher,
    make_loom_decode_i8_splitk_launcher,
    make_loom_prefill_kv_pack_i8_launcher,
    make_loom_prefill_kv_stats_i8_launcher,
    make_rope_kv_append_i8_launcher,
    make_sdpa_kv_i8_tiled_launcher,
    make_sdpa_kv_i8_wmma_launcher,
)
from linear_i4_w4a8 import (
    make_act_rwht_quant_a8_g_launcher,
    make_act_rwht_quant_a8_pt_launcher,
    make_act_rwht_quant_a8_pt_reg_launcher,
    make_add_rmsnorm_rwht_quant_a8_launcher,
    make_linear_i4_w4a8_gemv_launcher,
    make_linear_i4_w4a8_gu_silu_launcher,
    make_linear_i4_w4a8_gu_silu_q8_launcher,
    make_linear_i4_w4a8_qkv_launcher,
    make_linear_i4_w4a8_wmma_launcher,
    make_rmsnorm_rwht_quant_a8_launcher,
)
from linear_i8_w8a8 import (
    make_linear_i8_w8a8_gemv_coal_launcher,
    make_linear_i8_w8a8_gemv_launcher,
    make_linear_i8_w8a8_gu_silu_launcher,
    make_linear_i8_w8a8_gu_silu_wmma_m16_launcher,
    make_linear_i8_w8a8_qkv_launcher,
    make_linear_i8_w8a8_qkv4_launcher,
    make_linear_i8_w8a8_qkv_wmma_launcher,
    make_linear_i8_w8a8_qkv4_wmma_launcher,
    make_linear_i8_w8a8_smallk_launcher,
    make_linear_i8_w8a8_wmma_launcher,
    make_linear_i8_w8a8_wmma_m16_launcher,
    make_linear_i8_w8a8_wmma_s_launcher,
    make_markov_i8_w8a8_argmax_final_launcher,
    make_markov_i8_w8a8_argmax_part_launcher,
)
from moe_mix import (
    make_moe_lin_bf16_launcher,
    make_moe_lin_bf16_wmma_launcher,
    make_moe_lin_i4_preq_launcher,
    make_moe_lin_i4_wmma_launcher,
    make_moe_lin_i8_preq_launcher,
    make_moe_lin_i8_wmma_launcher,
    make_rmsnorm_quant_out_launcher,
    make_silu_mul_quant_out_launcher,
)
from zaya import (
    make_affine_scale_launcher,
    make_cca_launcher,
    make_cca_state_launcher,
    make_moe_down_launcher,
    make_moe_down_i8_fused_launcher,
    make_moe_down_i8_wmma_launcher,
    make_moe_gu_i8_wmma_launcher,
    make_moe_gu_launcher,
    make_residual_merge_launcher,
    make_residual_rmsnorm_quant_a8_launcher,
    make_rmsnorm_mixed_launcher,
    make_rmsnorm_mixed_quant_a8_launcher,
    make_router_down_launcher,
    make_router_launcher,
    make_sdpa_kv_launcher,
    make_sdpa_kv_tree_launcher,
    make_sdpa_kv_tree_g4_launcher,
    make_sdpa_kv_tree_splitk_g4_launcher,
    make_sdpa_kv_splitk_g4_launcher,
    make_sdpa_kv_tiled_launcher,
    make_sdpa_kv_wmma_launcher,
    make_sdpa_kv_sf_launcher,
    make_sdpa_kv_sf_wmma_launcher,
)
from vision_v2 import (
    make_bias_add_launcher,
    make_bias_gelu_launcher,
    make_layernorm_launcher,
    make_lfm3_vision_conv2d_launcher,
)
from audio_v2 import (
    make_lfm3_audio_sdpa_launcher,
    make_lfm3_audio_shortconv_launcher,
)
from expert_copy import make_expert_copy_batch_launcher
from expert_page import make_expert_page_plan_launcher
from expert_les import make_expert_page_plan_les_launcher, make_les_tap_launcher
from nvfp4 import make_nvfp4_moe_w13_silu_launcher, make_nvfp4_moe_w2_launcher
from nvfp4_wmma import (
    make_moe_build_tiles_launcher,
    make_nvfp4_moe_w13_silu_bf16_wmma_launcher,
    make_nvfp4_moe_w2_bf16_wmma_launcher,
)
from nvfp4_fp8_wmma import (
    make_nvfp4_moe_w13_silu_fp8_wmma_launcher,
    make_nvfp4_moe_w2_fp8_wmma_launcher,
)
from inkling_i8_wmma import (
    make_inkling_moe_i8_w13_silu_wmma_launcher,
    make_inkling_moe_i8_w2_acc_wmma_launcher,
    make_inkling_moe_i8_w2_wmma_launcher,
)
from inkling_sdpa import (
    make_inkling_sdpa_combine_launcher,
    make_inkling_sdpa_decode_splitk_launcher,
    make_inkling_sdpa_wmma_launcher,
)
from inkling_kv_i8 import (
    make_inkling_kv_append_i8_launcher,
    make_inkling_sdpa_decode_splitk_i8_launcher,
    make_inkling_sdpa_wmma_i8_launcher,
)
from inkling_decode_opt import (
    make_inkling_msg_gate_m1_apply_v4_launcher,
    make_inkling_msg_gate_m1_norm_down_launcher,
    make_inkling_rmsnorm_f32_v4_launcher,
    make_inkling_router_m1_bf16_launcher,
    make_inkling_shortconv_m1_norm_clip_launcher,
    make_inkling_shortconv_m1_res_launcher,
)
from inkling_msg_gate import (
    make_inkling_msg_gate_apply_gemv_launcher,
    make_inkling_msg_gate_apply_tiled_launcher,
    make_inkling_msg_gate_down_gemv_launcher,
    make_inkling_msg_gate_down_wmma_launcher,
    make_inkling_msg_gate_norm_cat_launcher,
)
from inkling import (
    make_inkling_attn_res_launcher,
    make_inkling_cast_launcher,
    make_inkling_kv_append_launcher,
    make_inkling_moe_i8_w13_silu_launcher,
    make_inkling_moe_i8_w2_reduce_launcher,
    make_inkling_msg_gate_launcher,
    make_inkling_norm_clip_launcher,
    make_inkling_rmsnorm_f32_launcher,
    make_inkling_sdpa_launcher,
    make_inkling_shortconv_launcher,
    make_inkling_softcap_launcher,
)
from lfm3 import make_lfm3_shortconv_k3_launcher, make_lfm3_shortconv_launcher, make_lfm3_shortconv_tree_launcher
from sdpa_d64 import (
    make_loom_decode_d64_combine_launcher,
    make_loom_decode_d64_splitk_launcher,
    make_sdpa_kv_d64_launcher,
    make_sdpa_kv_wmma_d64_launcher,
    make_sdpa_kv_wmma_d64_splitk_launcher,
)
from dory2_gdp import (
    make_dory2_gdp_decode_launcher,
    make_dory2_gdp_decode_snap_launcher,
    make_dory2_gdp_wy_s0_launcher,
    make_dory2_gdp_wy_s1_launcher,
    make_dory2_gdp_wy_s2_launcher,
)
from dory2_ops import (
    make_dory2_conv1d_silu_k4_dec_launcher,
    make_dory2_conv1d_silu_k4_pf_launcher,
    make_dory2_conv1d_k4_commit_launcher,
    make_dory2_conv1d_silu_k4_vkq_dec_launcher,
    make_dory2_conv1d_silu_k4_vkq_snap_launcher,
    make_dory2_conv1d_silu_k4_vkq_pf_launcher,
    make_dory2_conv1d_k4_vkq_commit_launcher,
    make_dory2_gated_rmsnorm_launcher,
    make_relu2_launcher,
    make_dory2_adaln_launcher,
    make_dory2_res_gate_launcher,
    make_dory2_mul_vec_launcher,
    make_dory2_state_exit_launcher,
    make_dory2_adaln_adapter_launcher,
    make_dory2_adapter_linear_wmma_launcher,
    make_relu2_rwht_quant_a8_launcher,
)
from dflash2 import (
    make_dflash2_dconv_launcher,
    make_dflash2_topk_launcher,
    make_dflash2_top2_launcher,
    make_dflash2_lattice_launcher,
    make_dflash2_tree_launcher,
    make_dflash2_gather_rows_launcher,
    make_kv_tree_compact_launcher,
    make_lfm3_shortconv_commit_launcher,
    make_lfm3_shortconv_commit_k3_launcher,
)
from dflare import (
    make_dflare_fuse_norm_launcher,
    make_dflare_rnn_gates_launcher,
    make_dflare_emb_i8_launcher,
)
from lloyd3nz import (
    make_lloyd3nz_act_prep_launcher,
    make_lloyd3nz_act_quant_launcher,
    make_lloyd3nz_xs_row_max_launcher,
    make_lloyd3nz_act_rescale_row_launcher,
    make_lloyd3nz_linear_wmma_i8_row_launcher,
    make_lloyd3nz_linear_gemv_launcher,
    make_lloyd3nz_linear_wmma_launcher,
    make_lloyd3nz_linear_wmma_db_launcher,
    make_lloyd3nz_linear_wmma_i8_launcher,
    make_lloyd3nz_moe_act_prep_launcher,
    make_lloyd3nz_moe_w13_silu_launcher,
    make_lloyd3nz_moe_w13_silu_prep_launcher,
    make_lloyd3nz_moe_w13_silu_prep_wmma_launcher,
    make_lloyd3nz_moe_w2_launcher,
    make_lloyd3nz_moe_w2_wmma_launcher,
    make_lloyd3nz_qkv_launcher,
    make_lloyd3nz_qkv_wmma_launcher,
    make_lloyd3nz_rmsnorm_act_prep_launcher,
)
from moe_v2 import (
    make_argmax_launcher,
    make_moe_align_sort_launcher,
    make_moe_i4_down_reduce_launcher,
    make_moe_i4_w4a8_down_launcher,
    make_moe_i4_w4a8_down_wmma_launcher,
    make_moe_i4_w4a8_gu_silu_q8_launcher,
    make_moe_i4_w4a8_gu_silu_q8_wmma_launcher,
    make_moe_topk_route_launcher,
    make_moe_weighted_reduce_launcher,
    make_sigmoid_mul_launcher,
    make_split_axis_pair_launcher,
    make_split_axis_slice_launcher,
)

FACTORIES = {
    "copy": make_copy_launcher,
    "add": make_add_launcher,
    "mul": make_mul_launcher,
    "silu_mul": make_silu_mul_launcher,
    "rmsnorm": make_rmsnorm_launcher,
    "linear": make_linear_launcher,
    "linear_fp32_tiled": make_linear_fp32_tiled_launcher,
    "linear_wmma": make_linear_wmma_launcher,
    "rope": make_rope_launcher,
    "sdpa": make_sdpa_launcher,
    "sdpa_tiled": make_sdpa_tiled_launcher,
    "loom_decode_splitk": make_loom_decode_splitk_launcher,
    "loom_decode_combine": make_loom_decode_combine_launcher,
    "loom_prefill_kv_stats": make_loom_prefill_kv_stats_launcher,
    "loom_prefill_kv_pack": make_loom_prefill_kv_pack_launcher,
    "loom_prefill_i8": make_loom_prefill_i8_launcher,
    "kv_append": make_kv_append_launcher,
    "kv_append_i8": make_kv_append_i8_launcher,
    "embedding": make_embedding_launcher,
    "rope_kv_append": make_rope_kv_append_launcher,
    "rope_kv_append_i8": make_rope_kv_append_i8_launcher,
    "loom_decode_i8_splitk": make_loom_decode_i8_splitk_launcher,
    "loom_prefill_kv_stats_i8": make_loom_prefill_kv_stats_i8_launcher,
    "loom_prefill_kv_pack_i8": make_loom_prefill_kv_pack_i8_launcher,
    "act_rwht_quant_a8_g": make_act_rwht_quant_a8_g_launcher,
    "act_rwht_quant_a8_pt": make_act_rwht_quant_a8_pt_launcher,
    "act_rwht_quant_a8_pt_reg": make_act_rwht_quant_a8_pt_reg_launcher,
    "rmsnorm_rwht_quant_a8": make_rmsnorm_rwht_quant_a8_launcher,
    "add_rmsnorm_rwht_quant_a8": make_add_rmsnorm_rwht_quant_a8_launcher,
    "linear_i4_w4a8_gemv": make_linear_i4_w4a8_gemv_launcher,
    "linear_i4_w4a8_qkv": make_linear_i4_w4a8_qkv_launcher,
    "linear_i4_w4a8_gu_silu": make_linear_i4_w4a8_gu_silu_launcher,
    "linear_i4_w4a8_gu_silu_q8": make_linear_i4_w4a8_gu_silu_q8_launcher,
    "linear_i4_w4a8_wmma": make_linear_i4_w4a8_wmma_launcher,
    "linear_i8_w8a8_gemv": make_linear_i8_w8a8_gemv_launcher,
    "linear_i8_w8a8_gemv_coal": make_linear_i8_w8a8_gemv_coal_launcher,
    "linear_i8_w8a8_smallk": make_linear_i8_w8a8_smallk_launcher,
    "linear_i8_w8a8_wmma": make_linear_i8_w8a8_wmma_launcher,
    "linear_i8_w8a8_wmma_m16": make_linear_i8_w8a8_wmma_m16_launcher,
    "linear_i8_w8a8_wmma_s": make_linear_i8_w8a8_wmma_s_launcher,
    "linear_i8_w8a8_qkv": make_linear_i8_w8a8_qkv_launcher,
    "linear_i8_w8a8_qkv4": make_linear_i8_w8a8_qkv4_launcher,
    "linear_i8_w8a8_qkv_wmma": make_linear_i8_w8a8_qkv_wmma_launcher,
    "linear_i8_w8a8_qkv4_wmma": make_linear_i8_w8a8_qkv4_wmma_launcher,
    "linear_i8_w8a8_gu_silu": make_linear_i8_w8a8_gu_silu_launcher,
    "linear_i8_w8a8_gu_silu_wmma_m16": make_linear_i8_w8a8_gu_silu_wmma_m16_launcher,
    "markov_i8_w8a8_argmax_part": make_markov_i8_w8a8_argmax_part_launcher,
    "markov_i8_w8a8_argmax_final": make_markov_i8_w8a8_argmax_final_launcher,
    "split_axis_pair": make_split_axis_pair_launcher,
    "split_axis_slice": make_split_axis_slice_launcher,
    "rmsnorm_mixed": make_rmsnorm_mixed_launcher,
    "rmsnorm_mixed_quant_a8": make_rmsnorm_mixed_quant_a8_launcher,
    "affine_scale": make_affine_scale_launcher,
    "residual_merge": make_residual_merge_launcher,
    "residual_rmsnorm_quant_a8": make_residual_rmsnorm_quant_a8_launcher,
    "sdpa_kv": make_sdpa_kv_launcher,
    "sdpa_kv_tree": make_sdpa_kv_tree_launcher,
    "sdpa_kv_tree_g4": make_sdpa_kv_tree_g4_launcher,
    "sdpa_kv_tree_splitk_g4": make_sdpa_kv_tree_splitk_g4_launcher,
    "sdpa_kv_splitk_g4": make_sdpa_kv_splitk_g4_launcher,
    "layernorm": make_layernorm_launcher,
    "bias_gelu": make_bias_gelu_launcher,
    "bias_add": make_bias_add_launcher,
    "lfm3_vision_conv2d": make_lfm3_vision_conv2d_launcher,
    "lfm3_audio_shortconv": make_lfm3_audio_shortconv_launcher,
    "lfm3_audio_sdpa": make_lfm3_audio_sdpa_launcher,
    "sdpa_kv_tiled": make_sdpa_kv_tiled_launcher,
    "sdpa_kv_i8_tiled": make_sdpa_kv_i8_tiled_launcher,
    "sdpa_kv_i8_wmma": make_sdpa_kv_i8_wmma_launcher,
    "sdpa_kv_wmma": make_sdpa_kv_wmma_launcher,
    "sdpa_kv_sf": make_sdpa_kv_sf_launcher,
    "sdpa_kv_sf_wmma": make_sdpa_kv_sf_wmma_launcher,
    "lfm3_shortconv": make_lfm3_shortconv_launcher,
    "lfm3_shortconv_k3": make_lfm3_shortconv_k3_launcher,
    "sdpa_kv_d64": make_sdpa_kv_d64_launcher,
    "loom_decode_d64_splitk": make_loom_decode_d64_splitk_launcher,
    "loom_decode_d64_combine": make_loom_decode_d64_combine_launcher,
    "sdpa_kv_wmma_d64": make_sdpa_kv_wmma_d64_launcher,
    "sdpa_kv_wmma_d64_splitk": make_sdpa_kv_wmma_d64_splitk_launcher,
    "lfm3_shortconv_tree": make_lfm3_shortconv_tree_launcher,
    "lfm3_shortconv_commit": make_lfm3_shortconv_commit_launcher,
    "lfm3_shortconv_commit_k3": make_lfm3_shortconv_commit_k3_launcher,
    "dory2_gdp_decode": make_dory2_gdp_decode_launcher,
    "dory2_gdp_decode_snap": make_dory2_gdp_decode_snap_launcher,
    "dory2_gdp_wy_s0": make_dory2_gdp_wy_s0_launcher,
    "dory2_gdp_wy_s1": make_dory2_gdp_wy_s1_launcher,
    "dory2_gdp_wy_s2": make_dory2_gdp_wy_s2_launcher,
    "dory2_conv1d_silu_k4_dec": make_dory2_conv1d_silu_k4_dec_launcher,
    "dory2_conv1d_silu_k4_pf": make_dory2_conv1d_silu_k4_pf_launcher,
    "dory2_conv1d_k4_commit": make_dory2_conv1d_k4_commit_launcher,
    "dory2_conv1d_silu_k4_vkq_dec": make_dory2_conv1d_silu_k4_vkq_dec_launcher,
    "dory2_conv1d_silu_k4_vkq_snap": make_dory2_conv1d_silu_k4_vkq_snap_launcher,
    "dory2_conv1d_silu_k4_vkq_pf": make_dory2_conv1d_silu_k4_vkq_pf_launcher,
    "dory2_conv1d_k4_vkq_commit": make_dory2_conv1d_k4_vkq_commit_launcher,
    "dory2_gated_rmsnorm": make_dory2_gated_rmsnorm_launcher,
    "relu2": make_relu2_launcher,
    "dory2_adaln": make_dory2_adaln_launcher,
    "dory2_res_gate": make_dory2_res_gate_launcher,
    "dory2_mul_vec": make_dory2_mul_vec_launcher,
    "dory2_state_exit": make_dory2_state_exit_launcher,
    "dory2_adaln_adapter": make_dory2_adaln_adapter_launcher,
    "dory2_adapter_linear_wmma": make_dory2_adapter_linear_wmma_launcher,
    "relu2_rwht_quant_a8": make_relu2_rwht_quant_a8_launcher,
    "dflash2_dconv": make_dflash2_dconv_launcher,
    "dflash2_topk": make_dflash2_topk_launcher,
    "dflash2_top2": make_dflash2_top2_launcher,
    "dflash2_lattice": make_dflash2_lattice_launcher,
    "dflash2_tree": make_dflash2_tree_launcher,
    "dflash2_gather_rows": make_dflash2_gather_rows_launcher,
    "dflare_fuse_norm": make_dflare_fuse_norm_launcher,
    "dflare_rnn_gates": make_dflare_rnn_gates_launcher,
    "dflare_emb_i8": make_dflare_emb_i8_launcher,
    "kv_tree_compact": make_kv_tree_compact_launcher,
    "cca": make_cca_launcher,
    "cca_state": make_cca_state_launcher,
    "zaya_router": make_router_launcher,
    "zaya_router_down": make_router_down_launcher,
    "moe_gu": make_moe_gu_launcher,
    "moe_down": make_moe_down_launcher,
    "moe_down_i8_fused": make_moe_down_i8_fused_launcher,
    "moe_gu_i8_wmma": make_moe_gu_i8_wmma_launcher,
    "moe_down_i8_wmma": make_moe_down_i8_wmma_launcher,
    "sigmoid_mul": make_sigmoid_mul_launcher,
    "moe_topk_route": make_moe_topk_route_launcher,
    "moe_align_sort": make_moe_align_sort_launcher,
    "moe_i4_w4a8_gu_silu_q8": make_moe_i4_w4a8_gu_silu_q8_launcher,
    "moe_i4_w4a8_gu_silu_q8_wmma": make_moe_i4_w4a8_gu_silu_q8_wmma_launcher,
    "moe_i4_w4a8_down": make_moe_i4_w4a8_down_launcher,
    "moe_i4_w4a8_down_wmma": make_moe_i4_w4a8_down_wmma_launcher,
    "moe_i4_w4a8_down_reduce": make_moe_i4_down_reduce_launcher,
    "moe_weighted_reduce": make_moe_weighted_reduce_launcher,
    "moe_lin_bf16": make_moe_lin_bf16_launcher,
    "moe_lin_i8_preq": make_moe_lin_i8_preq_launcher,
    "moe_lin_i4_preq": make_moe_lin_i4_preq_launcher,
    "moe_lin_bf16_wmma": make_moe_lin_bf16_wmma_launcher,
    "moe_lin_i8_wmma": make_moe_lin_i8_wmma_launcher,
    "moe_lin_i4_wmma": make_moe_lin_i4_wmma_launcher,
    "rmsnorm_quant_out": make_rmsnorm_quant_out_launcher,
    "silu_mul_quant_out": make_silu_mul_quant_out_launcher,
    "argmax": make_argmax_launcher,
    "expert_copy_batch": make_expert_copy_batch_launcher,
    "expert_page_plan": make_expert_page_plan_launcher,
    "les_tap": make_les_tap_launcher,
    "expert_page_plan_les": make_expert_page_plan_les_launcher,
    "nvfp4_moe_w13_silu": make_nvfp4_moe_w13_silu_launcher,
    "nvfp4_moe_w2": make_nvfp4_moe_w2_launcher,
    "moe_build_tiles": make_moe_build_tiles_launcher,
    "nvfp4_moe_w13_silu_bf16_wmma": make_nvfp4_moe_w13_silu_bf16_wmma_launcher,
    "nvfp4_moe_w2_bf16_wmma": make_nvfp4_moe_w2_bf16_wmma_launcher,
    "nvfp4_moe_w13_silu_fp8_wmma": make_nvfp4_moe_w13_silu_fp8_wmma_launcher,
    "nvfp4_moe_w2_fp8_wmma": make_nvfp4_moe_w2_fp8_wmma_launcher,
    "inkling_attn_res": make_inkling_attn_res_launcher,
    "inkling_msg_gate": make_inkling_msg_gate_launcher,
    "inkling_shortconv": make_inkling_shortconv_launcher,
    "inkling_norm_clip": make_inkling_norm_clip_launcher,
    "inkling_kv_append": make_inkling_kv_append_launcher,
    "inkling_kv_append_i8": make_inkling_kv_append_i8_launcher,
    "inkling_sdpa": make_inkling_sdpa_launcher,
    "inkling_sdpa_decode_splitk": make_inkling_sdpa_decode_splitk_launcher,
    "inkling_sdpa_decode_splitk_i8": make_inkling_sdpa_decode_splitk_i8_launcher,
    "inkling_sdpa_wmma": make_inkling_sdpa_wmma_launcher,
    "inkling_sdpa_wmma_i8": make_inkling_sdpa_wmma_i8_launcher,
    "inkling_sdpa_combine": make_inkling_sdpa_combine_launcher,
    "inkling_moe_i8_w13_silu": make_inkling_moe_i8_w13_silu_launcher,
    "inkling_moe_i8_w2_reduce": make_inkling_moe_i8_w2_reduce_launcher,
    "inkling_moe_i8_w13_silu_wmma": make_inkling_moe_i8_w13_silu_wmma_launcher,
    "inkling_moe_i8_w2_wmma": make_inkling_moe_i8_w2_wmma_launcher,
    "inkling_moe_i8_w2_acc_wmma": make_inkling_moe_i8_w2_acc_wmma_launcher,
    "inkling_msg_gate_norm_cat": make_inkling_msg_gate_norm_cat_launcher,
    "inkling_msg_gate_down_gemv": make_inkling_msg_gate_down_gemv_launcher,
    "inkling_msg_gate_down_wmma": make_inkling_msg_gate_down_wmma_launcher,
    "inkling_msg_gate_apply_gemv": make_inkling_msg_gate_apply_gemv_launcher,
    "inkling_msg_gate_apply_tiled": make_inkling_msg_gate_apply_tiled_launcher,
    "inkling_msg_gate_m1_norm_down": make_inkling_msg_gate_m1_norm_down_launcher,
    "inkling_msg_gate_m1_apply_v4": make_inkling_msg_gate_m1_apply_v4_launcher,
    "inkling_softcap": make_inkling_softcap_launcher,
    "inkling_cast": make_inkling_cast_launcher,
    "inkling_rmsnorm_f32": make_inkling_rmsnorm_f32_launcher,
    "inkling_rmsnorm_f32_v4": make_inkling_rmsnorm_f32_v4_launcher,
    "inkling_shortconv_m1_res": make_inkling_shortconv_m1_res_launcher,
    "inkling_shortconv_m1_norm_clip": make_inkling_shortconv_m1_norm_clip_launcher,
    "inkling_router_m1_bf16": make_inkling_router_m1_bf16_launcher,
    "lloyd3nz_act_prep": make_lloyd3nz_act_prep_launcher,
    "lloyd3nz_act_quant": make_lloyd3nz_act_quant_launcher,
    "lloyd3nz_xs_row_max": make_lloyd3nz_xs_row_max_launcher,
    "lloyd3nz_act_rescale_row": make_lloyd3nz_act_rescale_row_launcher,
    "lloyd3nz_linear_wmma_i8_row": make_lloyd3nz_linear_wmma_i8_row_launcher,
    "lloyd3nz_linear_gemv": make_lloyd3nz_linear_gemv_launcher,
    "lloyd3nz_linear_wmma": make_lloyd3nz_linear_wmma_launcher,
    "lloyd3nz_linear_wmma_db": make_lloyd3nz_linear_wmma_db_launcher,
    "lloyd3nz_linear_wmma_i8": make_lloyd3nz_linear_wmma_i8_launcher,
    "lloyd3nz_rmsnorm_act_prep": make_lloyd3nz_rmsnorm_act_prep_launcher,
    "lloyd3nz_qkv": make_lloyd3nz_qkv_launcher,
    "lloyd3nz_qkv_wmma": make_lloyd3nz_qkv_wmma_launcher,
    "lloyd3nz_moe_act_prep": make_lloyd3nz_moe_act_prep_launcher,
    "lloyd3nz_moe_w13_silu": make_lloyd3nz_moe_w13_silu_launcher,
    "lloyd3nz_moe_w13_silu_prep": make_lloyd3nz_moe_w13_silu_prep_launcher,
    "lloyd3nz_moe_w13_silu_prep_wmma": make_lloyd3nz_moe_w13_silu_prep_wmma_launcher,
    "lloyd3nz_moe_w2": make_lloyd3nz_moe_w2_launcher,
    "lloyd3nz_moe_w2_wmma": make_lloyd3nz_moe_w2_wmma_launcher,
}
