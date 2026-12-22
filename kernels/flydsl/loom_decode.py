"""Loom Decode: FlyDSL GQA Split-KV attention kernel for AMD gfx1201 (wave32).

Key design choices (informed by hip_quant's wave_attn_decode.hip and RDNA4 ISA):
  1. GQA head-group packing (heads_per_cta=8): one CTA loads K[tile_k, 128] and
     V[tile_k, 128] collaboratively into LDS once via 128-bit non-temporal
     BufferCopy128b(cache_mod=2) and reuses them across all 8 query heads (8x
     less KV traffic for MiniCPM5's 16Q/2KV ratio).
  2. Dual-key half-wave execution: sub_k = lane // 16 handles even/odd keys in
     parallel with 16 lanes x 8 BF16 (128-bit LDS loads), native RDNA4
     v_dot2_f32_bf16 (fdot2_f32_bf16), width=16 warp_sum (4 shuffles), and
     zero cross-half-wave sync inside the loop. Merged once via shuffle_xor(16).
  3. FP32 online softmax (m, l, exp2) and FP32 split-K partials; single-pass
     direct BF16 output when num_splits == 1 (no combine launch).
  4. Device-resident INT32 seq_len cursor (optional) keeps KV capacity, grid,
     and HIP Graph capture completely static across growing sequence lengths.
  5. Shared-LDS combine kernel computes global max and split weights once per
     head and shares them across all D=128 channels.

Structured so quantized KV formats (i8 / i4 / k8v4) only swap the KV fetch +
dequant helper in the global->LDS loader.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _dot8_bf16_fdot2(a_vec8, b_vec8, acc_f32):
    """4x native RDNA4 v_dot2_f32_bf16 -> FP32 accumulator."""
    from flydsl._mlir import ir as _ir

    f32_ir = _ir.F32Type.get()
    cur = acc_f32.ir_value() if hasattr(acc_f32, "ir_value") else acc_f32
    for pair in fx.range_constexpr(4):
        a2 = fx.Vector.from_elements([a_vec8[pair * 2], a_vec8[pair * 2 + 1]], fx.BFloat16)
        b2 = fx.Vector.from_elements([b_vec8[pair * 2], b_vec8[pair * 2 + 1]], fx.BFloat16)
        a2_ir = a2.ir_value() if hasattr(a2, "ir_value") else a2
        b2_ir = b2.ir_value() if hasattr(b2, "ir_value") else b2
        cur = fx.rocdl.fdot2_f32_bf16(f32_ir, a2_ir, b2_ir, cur, clamp=False).result
    return fx.Float32(cur)


def _dot8_bf16_f32(a_f32, b_vec8):
    from flydsl.expr.typing import ReductionOp

    return (a_f32 * b_vec8.to(fx.Float32)).reduce(ReductionOp.ADD)


def make_loom_decode_splitk_launcher(
    dtype_str: str = "bf16",
    tile_k: int = 16,
    heads_per_cta: int = 8,
    cache_mod: int = 2,
    use_fdot2: int = 1,
    lds_pad: int = 8,
):
    """Stage 1: GQA head-group packed Split-KV online softmax (D=128).

    When num_splits == 1, writes BF16 directly to Y (skipping Stage 2 combine).
    When num_splits > 1, writes FP32 partials to (PARTIAL_ACC, PARTIAL_M, PARTIAL_L).
    """
    assert dtype_str == "bf16", "Loom Decode currently targets bf16 (i8/i4 plug into KV loader)"
    assert heads_per_cta in (4, 8)
    assert tile_k >= heads_per_cta and (tile_k % heads_per_cta) == 0
    assert (lds_pad % 8) == 0

    elem_ty = fx.BFloat16
    ebits = 16
    block_size = heads_per_cta * 32
    chunks_per_row = 128 // 8  # 16 chunks of 128b (8 BF16) per D=128 row
    ld_elems = 128 + lds_pad
    ld_chunks = ld_elems // 8
    lds_elems = tile_k * ld_elems
    rows_per_load = block_size // chunks_per_row  # 16 for 256T, 8 for 128T
    load_steps = tile_k // rows_per_load
    do_fdot2 = bool(use_fdot2)

    @fx.struct
    class DecodeShared:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _loom_decode_splitk_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Y: fx.Pointer,
        PARTIAL_ACC: fx.Pointer,
        PARTIAL_M: fx.Pointer,
        PARTIAL_L: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        scale: fx.Float32,
        num_splits: fx.Int32,
        has_seq_len: fx.Int32,
    ):
        kv_grp_blk = fx.block_idx.x
        split_id = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // 32
        lane = tid % 32
        sub_k = lane // 16   # 0 or 1: two keys computed simultaneously per wave32
        lane_k = lane % 16   # 0..15: each lane holds 8 contiguous BF16 (128b)

        group = HQ // HKV
        blocks_per_kv = group // heads_per_cta
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * heads_per_cta
        hq = hkv * group + g_off + warp

        # Device-resident cursor keeps KV buffer capacity & split grid static for HIP Graph capture.
        valid_kv = KV_CAP
        if has_seq_len != 0:
            cur = SEQ_LEN[0]
            cur_pos = (cur > 0).select(cur, fx.Int32(0))
            valid_kv = (cur_pos < KV_CAP).select(cur_pos, KV_CAP)

        total_tiles = (valid_kv + (tile_k - 1)) // tile_k
        tiles_per_split = (total_tiles + num_splits - 1) // num_splits
        t_begin = split_id * tiles_per_split * tile_k
        cand_end = (split_id + 1) * tiles_per_split * tile_k
        t_end = (cand_end < valid_kv).select(cand_end, valid_kv)

        pidx = split_id * HQ + hq
        neg_inf = fx.Float32(-1e30)
        zero = fx.Float32(0.0)

        if t_begin >= t_end:
            if num_splits > 1 and lane == 0:
                PARTIAL_M[pidx] = neg_inf
                PARTIAL_L[pidx] = zero
            elif num_splits == 1:
                y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(HQ * 128, 1)))
                y_div = fx.logical_divide(y_t, fx.make_layout(8, 1))
                out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                if sub_k == 0:
                    z8 = fx.Vector.from_elements([zero] * 8, fx.Float32).to(elem_ty)
                    _store_vec(out_atom, 8, elem_ty, z8, y_div, hq * 16 + lane_k)
        else:
            smem = fx.SharedAllocator().allocate(DecodeShared).peek()
            s_k = smem.s_k
            s_v = smem.s_v

            q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(HQ * 128, 1)))
            k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
            v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
            q_div = fx.logical_divide(q_t, fx.make_layout(8, 1))
            k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
            v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))

            sk_v = fx.make_view(s_k.ptr, fx.make_layout(lds_elems, 1))
            sv_v = fx.make_view(s_v.ptr, fx.make_layout(lds_elems, 1))
            sk_div = fx.logical_divide(sk_v, fx.make_layout(8, 1))
            sv_div = fx.logical_divide(sv_v, fx.make_layout(8, 1))

            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            # Load Q[hq, lane_k*8 : +8] once into VGPRs (1x 128-bit load).
            q_vec = _load_vec(q_atom, 8, elem_ty, q_div, hq * 16 + lane_k)
            q_f32 = q_vec if fx.const_expr(do_fdot2) else q_vec.to(fx.Float32)

            scale_l2 = scale * fx.Float32(1.4426950408889634)
            m_prev = neg_inf
            l_prev = zero
            o0 = zero
            o1 = zero
            o2 = zero
            o3 = zero
            o4 = zero
            o5 = zero
            o6 = zero
            o7 = zero

            load_row = tid // chunks_per_row
            load_c8 = tid % chunks_per_row

            for t_base in fx.range(t_begin, t_end, tile_k):
                # Collaborative 128b GMEM -> LDS: issue both K and V loads for higher MLP.
                for st in fx.range_constexpr(load_steps):
                    tk_idx = st * rows_per_load + load_row
                    kv_row = t_base + tk_idx
                    if kv_row < t_end:
                        src_vidx = (kv_row * HKV + hkv) * chunks_per_row + load_c8
                        dst_vidx = tk_idx * ld_chunks + load_c8
                        kv_g = _load_vec(kv_atom, 8, elem_ty, k_div, src_vidx)
                        vv_g = _load_vec(kv_atom, 8, elem_ty, v_div, src_vidx)
                        _store_vec(uni128, 8, elem_ty, kv_g, sk_div, dst_vidx)
                        _store_vec(uni128, 8, elem_ty, vv_g, sv_div, dst_vidx)
                fx.gpu.barrier()

                rem = t_end - t_base
                tk_c = fx.Int32(tile_k)
                k_count = (rem < tk_c).select(rem, tk_c)

                for tk in fx.range(sub_k, k_count, 2):
                    kv_lds_idx = tk * ld_chunks + lane_k
                    kv_vec = _load_vec(uni128, 8, elem_ty, sk_div, kv_lds_idx)
                    vv_vec = _load_vec(uni128, 8, elem_ty, sv_div, kv_lds_idx)
                    if fx.const_expr(do_fdot2):
                        dot = _dot8_bf16_fdot2(q_f32, kv_vec, zero)
                    else:
                        dot = _dot8_bf16_f32(q_f32, kv_vec)
                    score = fx.coop.warp_sum(dot, width=16) * scale_l2
                    vf = vv_vec.to(fx.Float32)

                    m_new = (score > m_prev).select(score, m_prev)
                    alpha = (l_prev > zero).select(fmath.exp2(m_prev - m_new), zero)
                    p = fmath.exp2(score - m_new)
                    l_prev = l_prev * alpha + p
                    m_prev = m_new

                    o0 = o0 * alpha + p * vf[0]
                    o1 = o1 * alpha + p * vf[1]
                    o2 = o2 * alpha + p * vf[2]
                    o3 = o3 * alpha + p * vf[3]
                    o4 = o4 * alpha + p * vf[4]
                    o5 = o5 * alpha + p * vf[5]
                    o6 = o6 * alpha + p * vf[6]
                    o7 = o7 * alpha + p * vf[7]
                fx.gpu.barrier()

            # Single end-of-split merge between even half-wave (sub_k=0) and odd half-wave (sub_k=1).
            m_other = fx.gpu.shuffle_xor(m_prev, 16, 32)
            l_other = fx.gpu.shuffle_xor(l_prev, 16, 32)
            m_merged = (m_prev > m_other).select(m_prev, m_other)
            w_self = (l_prev > zero).select(fmath.exp2(m_prev - m_merged), zero)
            w_other = (l_other > zero).select(fmath.exp2(m_other - m_merged), zero)
            l_merged = l_prev * w_self + l_other * w_other

            m0 = o0 * w_self + fx.gpu.shuffle_xor(o0, 16, 32) * w_other
            m1 = o1 * w_self + fx.gpu.shuffle_xor(o1, 16, 32) * w_other
            m2 = o2 * w_self + fx.gpu.shuffle_xor(o2, 16, 32) * w_other
            m3 = o3 * w_self + fx.gpu.shuffle_xor(o3, 16, 32) * w_other
            m4 = o4 * w_self + fx.gpu.shuffle_xor(o4, 16, 32) * w_other
            m5 = o5 * w_self + fx.gpu.shuffle_xor(o5, 16, 32) * w_other
            m6 = o6 * w_self + fx.gpu.shuffle_xor(o6, 16, 32) * w_other
            m7 = o7 * w_self + fx.gpu.shuffle_xor(o7, 16, 32) * w_other

            if sub_k == 0:
                if num_splits == 1:
                    inv_l = (l_merged > zero).select(fx.Float32(1.0) / l_merged, zero)
                    y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(HQ * 128, 1)))
                    y_div = fx.logical_divide(y_t, fx.make_layout(8, 1))
                    out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                    out_f = fx.Vector.from_elements(
                        [m0 * inv_l, m1 * inv_l, m2 * inv_l, m3 * inv_l,
                         m4 * inv_l, m5 * inv_l, m6 * inv_l, m7 * inv_l],
                        fx.Float32,
                    )
                    _store_vec(out_atom, 8, elem_ty, out_f.to(elem_ty), y_div, hq * 16 + lane_k)
                else:
                    pa_t = fx.rocdl.make_buffer_tensor(
                        fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * HQ * 128, 1))
                    )
                    pa_div = fx.logical_divide(pa_t, fx.make_layout(4, 1))
                    pa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                    p_vbase = pidx * 32 + lane_k * 2
                    _store_vec(pa_atom, 4, fx.Float32, fx.Vector.from_elements([m0, m1, m2, m3], fx.Float32), pa_div, p_vbase)
                    _store_vec(pa_atom, 4, fx.Float32, fx.Vector.from_elements([m4, m5, m6, m7], fx.Float32), pa_div, p_vbase + 1)
                    if lane_k == 0:
                        PARTIAL_M[pidx] = m_merged
                        PARTIAL_L[pidx] = l_merged

    @flyc.jit
    def launch_loom_decode_splitk(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Y: fx.Pointer,
        PARTIAL_ACC: fx.Pointer,
        PARTIAL_M: fx.Pointer,
        PARTIAL_L: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        scale: fx.Float32,
        num_splits: fx.Int32,
        has_seq_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = HQ // fx.Int32(heads_per_cta)
        _loom_decode_splitk_kernel(
            Q, K, V, Y, PARTIAL_ACC, PARTIAL_M, PARTIAL_L, SEQ_LEN,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len,
        ).launch(
            grid=(grid_x, num_splits, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(4096),
            fx.Int32(16),
            fx.Int32(2),
            fx.Float32(0.0883883476),
            fx.Int32(32),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_loom_decode_splitk, sample_args


def make_loom_decode_combine_launcher(dtype_str: str = "bf16", max_splits: int = 128):
    """Stage 2: shared-LDS Split-KV reduction (one 128-thread CTA per query head).

    Computes global_max and exp2(m[s] - global_max) weights ONCE per head in LDS
    and reuses them across all D=128 output channels.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 128
    BlockReduce = fx.coop.BlockReduce[fx.Float32, block_size]
    RedStorage = BlockReduce.SharedStorage

    @fx.struct
    class CombineShared:
        red: RedStorage
        weights: fx.Array[fx.Float32, max_splits, 16]

    @flyc.kernel
    def _loom_decode_combine_kernel(
        PARTIAL_ACC: fx.Pointer,
        PARTIAL_M: fx.Pointer,
        PARTIAL_L: fx.Pointer,
        Y: fx.Pointer,
        HQ: fx.Int32,
        num_splits: fx.Int32,
    ):
        hq = fx.block_idx.x
        tid = fx.thread_idx.x
        smem = fx.SharedAllocator().allocate(CombineShared).peek()
        red = smem.red
        s_w = smem.weights
        neg_inf = fx.Float32(-1e30)
        zero = fx.Float32(0.0)

        local_m = neg_inf
        for s in fx.range(tid, num_splits, block_size):
            idx = s * HQ + hq
            ls = PARTIAL_L[idx]
            ms = PARTIAL_M[idx]
            cand = (ls > zero).select(ms, neg_inf)
            local_m = (cand > local_m).select(cand, local_m)
        global_m = BlockReduce(local_m, fx.ReductionOp.MAX, storage=red)

        local_l = zero
        for s in fx.range(tid, num_splits, block_size):
            idx = s * HQ + hq
            ls = PARTIAL_L[idx]
            ms = PARTIAL_M[idx]
            w = (ls > zero).select(fmath.exp2(ms - global_m), zero)
            s_w[s] = w
            local_l = local_l + ls * w
        fx.gpu.barrier()
        total_l = BlockReduce(local_l, fx.ReductionOp.ADD, storage=red)

        inv_l = (total_l > zero).select(fx.Float32(1.0) / total_l, zero)
        acc = zero
        for s in fx.range(0, num_splits, 1):
            w = s_w[s]
            if w > zero:
                acc = acc + PARTIAL_ACC[(s * HQ + hq) * 128 + tid] * w
        Y[hq * 128 + tid] = (acc * inv_l).to(elem_ty)

    @flyc.jit
    def launch_loom_decode_combine(
        PARTIAL_ACC: fx.Pointer,
        PARTIAL_M: fx.Pointer,
        PARTIAL_L: fx.Pointer,
        Y: fx.Pointer,
        HQ: fx.Int32,
        num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _loom_decode_combine_kernel(PARTIAL_ACC, PARTIAL_M, PARTIAL_L, Y, HQ, num_splits).launch(
            grid=(HQ, 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(16),
            fx.Int32(32),
            fx.Stream(None),
        )

    return launch_loom_decode_combine, sample_args
