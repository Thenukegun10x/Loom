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
            stream: fx.Stream = fx.Stream(None),
        ):
            _rmsnorm_vec_kernel(X, W, Y, cols, eps).launch(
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
                    yf = (xf * inv_rms) * wf
                    Y[row_base + c] = yf if fx.const_expr(is_f32) else yf.to(elem_ty)
            for col in fx.range(full_end + tid, cols, block_size):
                xv = X[row_base + col]
                wv = W[col]
                xf = xv if fx.const_expr(is_f32) else xv.to(fx.Float32)
                wf = wv if fx.const_expr(is_f32) else wv.to(fx.Float32)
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
        stream: fx.Stream = fx.Stream(None),
    ):
        _rmsnorm_kernel(X, W, Y, cols, eps).launch(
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


def make_silu_mul_launcher(dtype_str: str, block_size: int = 256):
    elem_ty = _DTYPE_MAP[dtype_str]
    is_f32 = dtype_str == "fp32"

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _silu_mul_kernel(G: fx.Pointer, U: fx.Pointer, Y: fx.Pointer, n: fx.Int32):
        idx = fx.block_idx.x * fx.block_dim.x + fx.thread_idx.x
        if idx < n:
            gv = G[idx]
            uv = U[idx]
            gf = gv if fx.const_expr(is_f32) else gv.to(fx.Float32)
            uf = uv if fx.const_expr(is_f32) else uv.to(fx.Float32)
            sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-gf))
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


def make_linear_launcher(dtype_str: str, warps_per_block: int = 4):
    """Wave32-per-output-element GEMV/GEMM: Y[M, N] = X[M, K] @ W[N, K]^T.

    Coalesced along K with FP32 accumulation and wave32 butterfly reduction.
    Serves both M=1 decode and arbitrary prefill M cleanly before WMMA tuning.
    """
    elem_ty = _DTYPE_MAP[dtype_str]
    is_f32 = dtype_str == "fp32"
    block_size = warps_per_block * 32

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

        if h < HQ:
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

        for d in fx.range(lane, D, 32):
            qv = Q[q_base + d]
            s_q[d] = qv if fx.const_expr(is_f32) else qv.to(fx.Float32)
            s_o[d] = fx.Float32(0.0)
        fx.gpu.barrier()

        # Causal window: prefill (M==KV) attends [0..m]; decode (M==1) attends [0..KV-1].
        valid_kv = KV
        if causal != 0:
            cand = (KV - M) + m + 1
            valid_kv = (cand < KV).select(cand, KV)

        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)

        for j in fx.range(0, valid_kv, 1):
            kv_base = (j * HKV + hkv) * D
            dot = fx.Float32(0.0)
            for d in fx.range(lane, D, 32):
                kv = K[kv_base + d]
                kf = kv if fx.const_expr(is_f32) else kv.to(fx.Float32)
                dot = dot + s_q[d] * kf
            score = fx.coop.warp_sum(dot, width=32) * scale

            m_new = (score > m_prev).select(score, m_prev)
            alpha = fmath.exp(m_prev - m_new)
            p = fmath.exp(score - m_new)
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


FACTORIES = {
    "copy": make_copy_launcher,
    "add": make_add_launcher,
    "mul": make_mul_launcher,
    "silu_mul": make_silu_mul_launcher,
    "rmsnorm": make_rmsnorm_launcher,
    "linear": make_linear_launcher,
    "rope": make_rope_launcher,
    "sdpa": make_sdpa_launcher,
}
