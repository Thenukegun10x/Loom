"""FlyDSL AOT vectorized RoPE and fused RoPE + KV-append kernels (gfx1201, wave32).

Fast path (interleaved == 0 and half_d % vec_w == 0, e.g. Llama/MiniCPM5 D=128 BF16):
  - Pure 128-bit BufferCopy128b loads/stores on Q, K, V, cos, sin, Q_OUT, K_CACHE, V_CACHE.
  - Packs multiple heads per wave32 (4 heads/wave for BF16/FP16 D=128, 2 heads/wave for FP32 D=128).
  - Eliminates the intermediate k_out tensor and merges rope + kv_append into ONE launch.
  - Out-of-range pos_ids (< 0 or >= KV_CAP) are masked no-ops for K/V cache writes.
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


def _rope_vec_math(dtype_str: str, elem_ty, x0, x1, c, s):
    if dtype_str == "fp32":
        return x0 * c - x1 * s, x1 * c + x0 * s
    x0f = x0.to(fx.Float32)
    x1f = x1.to(fx.Float32)
    cf = c.to(fx.Float32)
    sf = s.to(fx.Float32)
    return (x0f * cf - x1f * sf).to(elem_ty), (x1f * cf + x0f * sf).to(elem_ty)


def make_rope_kv_append_launcher(dtype_str: str = "bf16"):
    """Fused core.rope_kv_append@v2: rotates Q->Q_OUT, K->K_CACHE[pos], copies V->V_CACHE[pos]."""
    assert dtype_str in _DTYPE_MAP, f"Unsupported rope_kv_append dtype: {dtype_str}"
    elem_ty = _DTYPE_MAP[dtype_str]
    ebits = _ELEM_BITS[dtype_str]
    is_f32 = dtype_str == "fp32"
    vec_w = 128 // ebits  # 8 for bf16/fp16, 4 for fp32

    @flyc.kernel
    def _rope_kv_append_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        POS: fx.Pointer,
        TREE_DEPTH: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        QO: fx.Pointer,
        M: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        D: fx.Int32,
        KV_CAP: fx.Int32,
        ROPE_CAP: fx.Int32,
        interleaved: fx.Int32,
        tree_mode: fx.Int32,
        ring: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        half_d = D // 2
        total_h = HQ + HKV
        pos = POS[m]
        rot_pos = (tree_mode != 0).select(pos - m + TREE_DEPTH[m], pos)
        slot = (ring != 0).select(pos % KV_CAP, pos)
        valid_pos = (pos >= 0) & ((ring != 0) | (pos < KV_CAP))
        valid_rot = (rot_pos >= 0) & (rot_pos < ROPE_CAP)

        if interleaved == 0 and half_d == 64:
            # Fast D=128 non-interleaved wave32 path (100% 128-bit BufferCopy128b, zero LDS, zero barriers).
            vecs_per_half = 64 // vec_w         # 8 (bf16/fp16) or 16 (fp32)
            heads_per_wave = 32 // vecs_per_half # 4 (bf16/fp16) or 2 (fp32)
            h_idx = fx.block_idx.y * heads_per_wave + (tid // vecs_per_half)
            vd = tid % vecs_per_half

            if m < M and h_idx < total_h:
                atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                cos_t = fx.rocdl.make_buffer_tensor(fx.make_view(COS, fx.make_layout(ROPE_CAP * 64, 1)))
                sin_t = fx.rocdl.make_buffer_tensor(fx.make_view(SIN, fx.make_layout(ROPE_CAP * 64, 1)))
                cos_d = fx.logical_divide(cos_t, fx.make_layout(vec_w, 1))
                sin_d = fx.logical_divide(sin_t, fx.make_layout(vec_w, 1))
                cs_vidx = rot_pos * vecs_per_half + vd

                if h_idx < HQ:
                    q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
                    qo_t = fx.rocdl.make_buffer_tensor(fx.make_view(QO, fx.make_layout(M * HQ * 128, 1)))
                    q_d = fx.logical_divide(q_t, fx.make_layout(vec_w, 1))
                    qo_d = fx.logical_divide(qo_t, fx.make_layout(vec_w, 1))
                    base_v = (m * HQ + h_idx) * (2 * vecs_per_half) + vd
                    x0 = _load_vec(atom, vec_w, elem_ty, q_d, base_v)
                    x1 = _load_vec(atom, vec_w, elem_ty, q_d, base_v + vecs_per_half)
                    if valid_rot:
                        c = _load_vec(atom, vec_w, elem_ty, cos_d, cs_vidx)
                        s = _load_vec(atom, vec_w, elem_ty, sin_d, cs_vidx)
                        y0, y1 = _rope_vec_math(dtype_str, elem_ty, x0, x1, c, s)
                        _store_vec(atom, vec_w, elem_ty, y0, qo_d, base_v)
                        _store_vec(atom, vec_w, elem_ty, y1, qo_d, base_v + vecs_per_half)
                    else:
                        _store_vec(atom, vec_w, elem_ty, x0, qo_d, base_v)
                        _store_vec(atom, vec_w, elem_ty, x1, qo_d, base_v + vecs_per_half)
                elif valid_pos:
                    hk = h_idx - HQ
                    k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(M * HKV * 128, 1)))
                    v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(M * HKV * 128, 1)))
                    kc_t = fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(KV_CAP * HKV * 128, 1)))
                    vc_t = fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(KV_CAP * HKV * 128, 1)))
                    k_d = fx.logical_divide(k_t, fx.make_layout(vec_w, 1))
                    v_d = fx.logical_divide(v_t, fx.make_layout(vec_w, 1))
                    kc_d = fx.logical_divide(kc_t, fx.make_layout(vec_w, 1))
                    vc_d = fx.logical_divide(vc_t, fx.make_layout(vec_w, 1))
                    src_v = (m * HKV + hk) * (2 * vecs_per_half) + vd
                    dst_v = (slot * HKV + hk) * (2 * vecs_per_half) + vd

                    kx0 = _load_vec(atom, vec_w, elem_ty, k_d, src_v)
                    kx1 = _load_vec(atom, vec_w, elem_ty, k_d, src_v + vecs_per_half)
                    vx0 = _load_vec(atom, vec_w, elem_ty, v_d, src_v)
                    vx1 = _load_vec(atom, vec_w, elem_ty, v_d, src_v + vecs_per_half)
                    c = _load_vec(atom, vec_w, elem_ty, cos_d, cs_vidx)
                    s = _load_vec(atom, vec_w, elem_ty, sin_d, cs_vidx)
                    ky0, ky1 = _rope_vec_math(dtype_str, elem_ty, kx0, kx1, c, s)
                    _store_vec(atom, vec_w, elem_ty, ky0, kc_d, dst_v)
                    _store_vec(atom, vec_w, elem_ty, ky1, kc_d, dst_v + vecs_per_half)
                    _store_vec(atom, vec_w, elem_ty, vx0, vc_d, dst_v)
                    _store_vec(atom, vec_w, elem_ty, vx1, vc_d, dst_v + vecs_per_half)
        elif interleaved == 0 and half_d == 32:
            # Fast D=64 non-interleaved wave32 path (100% 128-bit BufferCopy128b, zero LDS, zero barriers).
            vecs_per_half = 32 // vec_w          # 4 (bf16/fp16) or 8 (fp32)
            heads_per_wave = 32 // vecs_per_half # 8 (bf16/fp16) or 4 (fp32)
            h_idx = fx.block_idx.y * heads_per_wave + (tid // vecs_per_half)
            vd = tid % vecs_per_half

            if m < M and h_idx < total_h:
                atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                cos_t = fx.rocdl.make_buffer_tensor(fx.make_view(COS, fx.make_layout(ROPE_CAP * 32, 1)))
                sin_t = fx.rocdl.make_buffer_tensor(fx.make_view(SIN, fx.make_layout(ROPE_CAP * 32, 1)))
                cos_d = fx.logical_divide(cos_t, fx.make_layout(vec_w, 1))
                sin_d = fx.logical_divide(sin_t, fx.make_layout(vec_w, 1))
                cs_vidx = rot_pos * vecs_per_half + vd

                if h_idx < HQ:
                    q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 64, 1)))
                    qo_t = fx.rocdl.make_buffer_tensor(fx.make_view(QO, fx.make_layout(M * HQ * 64, 1)))
                    q_d = fx.logical_divide(q_t, fx.make_layout(vec_w, 1))
                    qo_d = fx.logical_divide(qo_t, fx.make_layout(vec_w, 1))
                    base_v = (m * HQ + h_idx) * (2 * vecs_per_half) + vd
                    x0 = _load_vec(atom, vec_w, elem_ty, q_d, base_v)
                    x1 = _load_vec(atom, vec_w, elem_ty, q_d, base_v + vecs_per_half)
                    if valid_rot:
                        c = _load_vec(atom, vec_w, elem_ty, cos_d, cs_vidx)
                        s = _load_vec(atom, vec_w, elem_ty, sin_d, cs_vidx)
                        y0, y1 = _rope_vec_math(dtype_str, elem_ty, x0, x1, c, s)
                        _store_vec(atom, vec_w, elem_ty, y0, qo_d, base_v)
                        _store_vec(atom, vec_w, elem_ty, y1, qo_d, base_v + vecs_per_half)
                    else:
                        _store_vec(atom, vec_w, elem_ty, x0, qo_d, base_v)
                        _store_vec(atom, vec_w, elem_ty, x1, qo_d, base_v + vecs_per_half)
                elif valid_pos:
                    hk = h_idx - HQ
                    k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(M * HKV * 64, 1)))
                    v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(M * HKV * 64, 1)))
                    kc_t = fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(KV_CAP * HKV * 64, 1)))
                    vc_t = fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(KV_CAP * HKV * 64, 1)))
                    k_d = fx.logical_divide(k_t, fx.make_layout(vec_w, 1))
                    v_d = fx.logical_divide(v_t, fx.make_layout(vec_w, 1))
                    kc_d = fx.logical_divide(kc_t, fx.make_layout(vec_w, 1))
                    vc_d = fx.logical_divide(vc_t, fx.make_layout(vec_w, 1))
                    src_v = (m * HKV + hk) * (2 * vecs_per_half) + vd
                    dst_v = (slot * HKV + hk) * (2 * vecs_per_half) + vd

                    kx0 = _load_vec(atom, vec_w, elem_ty, k_d, src_v)
                    kx1 = _load_vec(atom, vec_w, elem_ty, k_d, src_v + vecs_per_half)
                    vx0 = _load_vec(atom, vec_w, elem_ty, v_d, src_v)
                    vx1 = _load_vec(atom, vec_w, elem_ty, v_d, src_v + vecs_per_half)
                    c = _load_vec(atom, vec_w, elem_ty, cos_d, cs_vidx)
                    s = _load_vec(atom, vec_w, elem_ty, sin_d, cs_vidx)
                    ky0, ky1 = _rope_vec_math(dtype_str, elem_ty, kx0, kx1, c, s)
                    _store_vec(atom, vec_w, elem_ty, ky0, kc_d, dst_v)
                    _store_vec(atom, vec_w, elem_ty, ky1, kc_d, dst_v + vecs_per_half)
                    _store_vec(atom, vec_w, elem_ty, vx0, vc_d, dst_v)
                    _store_vec(atom, vec_w, elem_ty, vx1, vc_d, dst_v + vecs_per_half)
        else:
            # Generic scalar fallback (one head per CTA).
            h_idx = fx.block_idx.y
            if m < M and h_idx < total_h:
                cs_base = rot_pos * half_d
                if h_idx < HQ:
                    base = (m * HQ + h_idx) * D
                    for d in fx.range(tid, half_d, 32):
                        i0 = base + d
                        i1 = base + d + half_d
                        if interleaved != 0:
                            i0 = base + d * 2
                            i1 = base + d * 2 + 1
                        x0 = Q[i0]
                        x1 = Q[i1]
                        if valid_rot:
                            cf = COS[cs_base + d] if fx.const_expr(is_f32) else COS[cs_base + d].to(fx.Float32)
                            sf = SIN[cs_base + d] if fx.const_expr(is_f32) else SIN[cs_base + d].to(fx.Float32)
                            x0f = x0 if fx.const_expr(is_f32) else x0.to(fx.Float32)
                            x1f = x1 if fx.const_expr(is_f32) else x1.to(fx.Float32)
                            y0 = x0f * cf - x1f * sf
                            y1 = x1f * cf + x0f * sf
                            QO[i0] = y0 if fx.const_expr(is_f32) else y0.to(elem_ty)
                            QO[i1] = y1 if fx.const_expr(is_f32) else y1.to(elem_ty)
                        else:
                            QO[i0] = x0
                            QO[i1] = x1
                elif valid_pos:
                    hk = h_idx - HQ
                    src_base = (m * HKV + hk) * D
                    dst_base = (slot * HKV + hk) * D
                    for d in fx.range(tid, half_d, 32):
                        o0 = d
                        o1 = d + half_d
                        if interleaved != 0:
                            o0 = d * 2
                            o1 = d * 2 + 1
                        cf = COS[cs_base + d] if fx.const_expr(is_f32) else COS[cs_base + d].to(fx.Float32)
                        sf = SIN[cs_base + d] if fx.const_expr(is_f32) else SIN[cs_base + d].to(fx.Float32)
                        x0f = K[src_base + o0] if fx.const_expr(is_f32) else K[src_base + o0].to(fx.Float32)
                        x1f = K[src_base + o1] if fx.const_expr(is_f32) else K[src_base + o1].to(fx.Float32)
                        y0 = x0f * cf - x1f * sf
                        y1 = x1f * cf + x0f * sf
                        KC[dst_base + o0] = y0 if fx.const_expr(is_f32) else y0.to(elem_ty)
                        KC[dst_base + o1] = y1 if fx.const_expr(is_f32) else y1.to(elem_ty)
                        VC[dst_base + o0] = V[src_base + o0]
                        VC[dst_base + o1] = V[src_base + o1]

    @flyc.jit
    def launch_rope_kv_append(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        POS: fx.Pointer,
        TREE_DEPTH: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        QO: fx.Pointer,
        M: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        D: fx.Int32,
        KV_CAP: fx.Int32,
        ROPE_CAP: fx.Int32,
        interleaved: fx.Int32,
        tree_mode: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_h = HQ + HKV
        vecs_per_half_128 = 64 // vec_w
        heads_per_wave_128 = 32 // vecs_per_half_128
        fast_grid_y_128 = (total_h + (heads_per_wave_128 - 1)) // heads_per_wave_128
        vecs_per_half_64 = 32 // vec_w
        heads_per_wave_64 = 32 // vecs_per_half_64
        fast_grid_y_64 = (total_h + (heads_per_wave_64 - 1)) // heads_per_wave_64
        grid_y = ((interleaved == 0) & (D == 128)).select(
            fast_grid_y_128,
            ((interleaved == 0) & (D == 64)).select(fast_grid_y_64, total_h),
        )
        _rope_kv_append_kernel(
            Q, K, V, COS, SIN, POS, TREE_DEPTH, KC, VC, QO, M, HQ, HKV, D,
            KV_CAP, ROPE_CAP, interleaved, tree_mode, ring
        ).launch(
            grid=(M, grid_y, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(1),
            fx.Int32(16),
            fx.Int32(2),
            fx.Int32(128),
            fx.Int32(4096),
            fx.Int32(4096),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_rope_kv_append, sample_args
