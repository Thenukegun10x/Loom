"""FlyDSL AOT embedding lookup kernels for Loom (core.embedding@v2).

Gathers rows from weight[V, H] using device-resident INT32 token_ids[M] into y[M, H].
Out-of-range token IDs emit zeros safely (no VRAM corruption).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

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


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def make_embedding_launcher(dtype_str: str = "bf16", block_size: int = 256):
    assert dtype_str in _DTYPE_MAP, f"Unsupported embedding dtype: {dtype_str}"
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    vec_w = 128 // ebits  # 8 for bf16/fp16, 4 for fp32

    @flyc.kernel
    def _embedding_kernel(
        W: fx.Pointer,
        IDS: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        V: fx.Int32,
        H: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        if m < M:
            tok = IDS[m]
            valid = (tok >= 0) & (tok < V)
            h_vec = H // vec_w
            if h_vec * vec_w == H:
                w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(V * H, 1)))
                y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * H, 1)))
                w_d = fx.logical_divide(w_t, fx.make_layout(vec_w, 1))
                y_d = fx.logical_divide(y_t, fx.make_layout(vec_w, 1))
                atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                zero_v = fx.Vector.from_elements([fx.Float32(0.0)] * vec_w, fx.Float32).to(elem_ty)
                y_base = m * h_vec
                if valid:
                    w_base = tok * h_vec
                    for c in fx.range(tid, h_vec, block_size):
                        v = _load_vec(atom, vec_w, elem_ty, w_d, w_base + c)
                        _store_vec(atom, vec_w, elem_ty, v, y_d, y_base + c)
                else:
                    for c in fx.range(tid, h_vec, block_size):
                        _store_vec(atom, vec_w, elem_ty, zero_v, y_d, y_base + c)
            else:
                y_base = m * H
                zero_s = fx.Float32(0.0).to(elem_ty)
                if valid:
                    w_base = tok * H
                    for c in fx.range(tid, H, block_size):
                        Y[y_base + c] = W[w_base + c]
                else:
                    for c in fx.range(tid, H, block_size):
                        Y[y_base + c] = zero_s

    @flyc.jit
    def launch_embedding(
        W: fx.Pointer,
        IDS: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        V: fx.Int32,
        H: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _embedding_kernel(W, IDS, Y, M, V, H).launch(
            grid=(M, 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(1),
            fx.Int32(130560),
            fx.Int32(2048),
            fx.Stream(None),
        )

    return launch_embedding, sample_args
