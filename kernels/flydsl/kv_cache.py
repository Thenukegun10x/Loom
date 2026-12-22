"""FlyDSL AOT KV-cache append kernels for Loom (core.kv_append@v2).

Scatters k_new/v_new [M, HKV, D] into contiguous caller-owned k_cache/v_cache
[KV_CAP, HKV, D] at device-resident INT32 row indices pos_ids[M].
Slots with pos_id < 0 or pos_id >= KV_CAP are masked no-ops so static padded
prefill buckets can safely bind pos_id = -1 on padding tokens.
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


def make_kv_append_launcher(dtype_str: str = "bf16", block_size: int = 128):
    """Scatter-append K/V [M, HKV, D] into K_CACHE/V_CACHE [KV_CAP, HKV, D].

    Vectorized 128-bit BufferCopy path when D % vec_w == 0 (e.g. D=64/128/256),
    with a scalar tail-safe fallback otherwise.
    """
    assert dtype_str in _DTYPE_MAP, f"Unsupported kv_append dtype: {dtype_str}"
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    vec_w = 128 // ebits  # 8 for bf16/fp16, 4 for fp32

    @flyc.kernel
    def _kv_append_kernel(
        K_NEW: fx.Pointer,
        V_NEW: fx.Pointer,
        K_CACHE: fx.Pointer,
        V_CACHE: fx.Pointer,
        POS_IDS: fx.Pointer,
        M: fx.Int32,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        D: fx.Int32,
    ):
        m = fx.block_idx.x
        hkv = fx.block_idx.y
        tid = fx.thread_idx.x

        if m < M and hkv < HKV:
            dst_pos = POS_IDS[m]
            if dst_pos >= 0 and dst_pos < KV_CAP:
                d_vec = D // vec_w
                if d_vec * vec_w == D:
                    kn_t = fx.rocdl.make_buffer_tensor(fx.make_view(K_NEW, fx.make_layout(M * HKV * D, 1)))
                    vn_t = fx.rocdl.make_buffer_tensor(fx.make_view(V_NEW, fx.make_layout(M * HKV * D, 1)))
                    kc_t = fx.rocdl.make_buffer_tensor(fx.make_view(K_CACHE, fx.make_layout(KV_CAP * HKV * D, 1)))
                    vc_t = fx.rocdl.make_buffer_tensor(fx.make_view(V_CACHE, fx.make_layout(KV_CAP * HKV * D, 1)))
                    kn_d = fx.logical_divide(kn_t, fx.make_layout(vec_w, 1))
                    vn_d = fx.logical_divide(vn_t, fx.make_layout(vec_w, 1))
                    kc_d = fx.logical_divide(kc_t, fx.make_layout(vec_w, 1))
                    vc_d = fx.logical_divide(vc_t, fx.make_layout(vec_w, 1))
                    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)

                    src_base = (m * HKV + hkv) * d_vec
                    dst_base = (dst_pos * HKV + hkv) * d_vec
                    for c in fx.range(tid, d_vec, block_size):
                        kv = _load_vec(atom, vec_w, elem_ty, kn_d, src_base + c)
                        vv = _load_vec(atom, vec_w, elem_ty, vn_d, src_base + c)
                        _store_vec(atom, vec_w, elem_ty, kv, kc_d, dst_base + c)
                        _store_vec(atom, vec_w, elem_ty, vv, vc_d, dst_base + c)
                else:
                    src_base = (m * HKV + hkv) * D
                    dst_base = (dst_pos * HKV + hkv) * D
                    for d in fx.range(tid, D, block_size):
                        K_CACHE[dst_base + d] = K_NEW[src_base + d]
                        V_CACHE[dst_base + d] = V_NEW[src_base + d]

    @flyc.jit
    def launch_kv_append(
        K_NEW: fx.Pointer,
        V_NEW: fx.Pointer,
        K_CACHE: fx.Pointer,
        V_CACHE: fx.Pointer,
        POS_IDS: fx.Pointer,
        M: fx.Int32,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        D: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _kv_append_kernel(K_NEW, V_NEW, K_CACHE, V_CACHE, POS_IDS, M, KV_CAP, HKV, D).launch(
            grid=(M, HKV, 1),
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
            fx.Int32(1),
            fx.Int32(4096),
            fx.Int32(2),
            fx.Int32(128),
            fx.Stream(None),
        )

    return launch_kv_append, sample_args
