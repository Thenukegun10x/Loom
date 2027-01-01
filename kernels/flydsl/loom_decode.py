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
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath

_FMF_FAST = (
    arith.FastMathFlags.afn
    | arith.FastMathFlags.nnan
    | arith.FastMathFlags.ninf
    | arith.FastMathFlags.nsz
    | arith.FastMathFlags.contract
    | arith.FastMathFlags.reassoc
)


def _fast_exp2(x: fx.Float32) -> fx.Float32:
    """Single-instruction v_exp_f32 on gfx1201 (avoids ~15-insn fmath.exp2 guard)."""
    return fx.Float32(mmath.exp2(x.ir_value(), fastmath=_FMF_FAST))


def _wg_barrier():
    """Workgroup-only LDS barrier (avoids global_inv scope:SCOPE_SE on gfx1201)."""
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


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
    prefetch: int = 1,
    lazy_k: int = 4,
    double_lds: int = 0,
):
    """Stage 1: GQA head-group packed Split-KV online softmax (D=128).

    When num_splits == 1, writes BF16 directly to Y (skipping Stage 2 combine).
    When num_splits > 1, writes FP32 partials to (PARTIAL_ACC, PARTIAL_M, PARTIAL_L).
    """
    assert dtype_str == "bf16", "Loom Decode currently targets bf16 (i8/i4 plug into KV loader)"
    assert heads_per_cta in (3, 4, 8)
    assert tile_k >= heads_per_cta and (tile_k % heads_per_cta) == 0
    assert (lds_pad % 8) == 0
    assert lazy_k in (1, 4)

    elem_ty = fx.BFloat16
    ebits = 16
    block_size = heads_per_cta * 32
    chunks_per_row = 128 // 8  # 16 chunks of 128b (8 BF16) per D=128 row
    ld_elems = 128 + lds_pad
    ld_chunks = ld_elems // 8
    buf_elems = tile_k * ld_elems
    buf_chunks = tile_k * ld_chunks
    use_dbl = bool(double_lds) and bool(prefetch)
    lds_elems = buf_elems * (2 if use_dbl else 1)
    rows_per_load = block_size // chunks_per_row  # 16 for 256T, 8 for 128T, 6 for 96T
    assert (tile_k % rows_per_load) == 0
    load_steps = tile_k // rows_per_load
    do_fdot2 = bool(use_fdot2)
    do_prefetch = bool(prefetch)
    use_lazy4 = (lazy_k == 4) and ((tile_k % 8) == 0)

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
        sliding_w: fx.Int32,
        ring: fx.Int32,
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
            valid_kv = (ring != 0).select(cur_pos, (cur_pos < KV_CAP).select(cur_pos, KV_CAP))
        valid_lo = (sliding_w > 0).select(fx.max(fx.Int32(0), valid_kv - sliding_w), fx.Int32(0))
        span = fx.max(fx.Int32(0), valid_kv - valid_lo)

        total_tiles = (span + (tile_k - 1)) // tile_k
        tiles_per_split = (total_tiles + num_splits - 1) // num_splits
        t_begin = valid_lo + split_id * tiles_per_split * tile_k
        cand_end = valid_lo + (split_id + 1) * tiles_per_split * tile_k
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
            last_valid_row = t_end - fx.Int32(1)

            def _issue_loads(base_row, kr_list, vr_list):
                """Issue all load_steps K+V global reads into distinct rmem slots (high MLP)."""
                for st in fx.range_constexpr(load_steps):
                    tk_idx = st * rows_per_load + load_row
                    raw_row = base_row + tk_idx
                    # Clamp OOB tail reads to last_valid_row so loads are branch-free and safe.
                    kv_row = (raw_row < t_end).select(raw_row, last_valid_row)
                    slot = (ring != 0).select(kv_row % KV_CAP, kv_row)
                    src_vidx = (slot * HKV + hkv) * chunks_per_row + load_c8
                    fx.copy(kv_atom, fx.slice(k_div, (None, src_vidx)), kr_list[st])
                    fx.copy(kv_atom, fx.slice(v_div, (None, src_vidx)), vr_list[st])

            def _commit_stores(dst_buf_off, kr_list, vr_list):
                for st in fx.range_constexpr(load_steps):
                    tk_idx = st * rows_per_load + load_row
                    dst_vidx = dst_buf_off + tk_idx * ld_chunks + load_c8
                    fx.copy(uni128, kr_list[st], fx.slice(sk_div, (None, dst_vidx)))
                    fx.copy(uni128, vr_list[st], fx.slice(sv_div, (None, dst_vidx)))

            def _dot_local(k_lds_idx):
                kv_vec = _load_vec(uni128, 8, elem_ty, sk_div, k_lds_idx)
                if fx.const_expr(do_fdot2):
                    return _dot8_bf16_fdot2(q_f32, kv_vec, zero)
                return _dot8_bf16_f32(q_f32, kv_vec)

            def _dot_score(k_lds_idx):
                return fx.coop.warp_sum(_dot_local(k_lds_idx), width=16) * scale_l2

            def _compute_tile(src_buf_off, k_count, m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7):
                if fx.const_expr(use_lazy4):
                    if k_count == fx.Int32(tile_k):
                        for grp_k in fx.range(0, tile_k, 8):
                            b0 = src_buf_off + (grp_k + sub_k) * ld_chunks + lane_k
                            # Issue all 4 K LDS loads before waiting on any ds_bpermute.
                            k0 = _load_vec(uni128, 8, elem_ty, sk_div, b0)
                            k1 = _load_vec(uni128, 8, elem_ty, sk_div, b0 + 2 * ld_chunks)
                            k2 = _load_vec(uni128, 8, elem_ty, sk_div, b0 + 4 * ld_chunks)
                            k3 = _load_vec(uni128, 8, elem_ty, sk_div, b0 + 6 * ld_chunks)
                            if fx.const_expr(do_fdot2):
                                d0 = _dot8_bf16_fdot2(q_f32, k0, zero)
                                d1 = _dot8_bf16_fdot2(q_f32, k1, zero)
                                d2 = _dot8_bf16_fdot2(q_f32, k2, zero)
                                d3 = _dot8_bf16_fdot2(q_f32, k3, zero)
                            else:
                                d0 = _dot8_bf16_f32(q_f32, k0)
                                d1 = _dot8_bf16_f32(q_f32, k1)
                                d2 = _dot8_bf16_f32(q_f32, k2)
                                d3 = _dot8_bf16_f32(q_f32, k3)
                            # Interleave width-16 butterfly reductions across all 4 scores.
                            for off in (8, 4, 2, 1):
                                o0_s = fx.gpu.shuffle_xor(d0, off, 32)
                                o1_s = fx.gpu.shuffle_xor(d1, off, 32)
                                o2_s = fx.gpu.shuffle_xor(d2, off, 32)
                                o3_s = fx.gpu.shuffle_xor(d3, off, 32)
                                d0 = d0 + o0_s
                                d1 = d1 + o1_s
                                d2 = d2 + o2_s
                                d3 = d3 + o3_s
                            s0 = d0 * scale_l2
                            s1 = d1 * scale_l2
                            s2 = d2 * scale_l2
                            s3 = d3 * scale_l2

                            m01 = (s0 > s1).select(s0, s1)
                            m23 = (s2 > s3).select(s2, s3)
                            mc = (m01 > m23).select(m01, m23)
                            m_new = (mc > m_prev).select(mc, m_prev)
                            alpha = (l_prev > zero).select(_fast_exp2(m_prev - m_new), zero)
                            p0 = _fast_exp2(s0 - m_new)
                            p1 = _fast_exp2(s1 - m_new)
                            p2 = _fast_exp2(s2 - m_new)
                            p3 = _fast_exp2(s3 - m_new)
                            l_prev = l_prev * alpha + (p0 + p1 + p2 + p3)
                            m_prev = m_new

                            # Issue V loads sequentially (BF16 in flight, 1 FP32 vector live at a time).
                            vf = _load_vec(uni128, 8, elem_ty, sv_div, b0).to(fx.Float32)
                            o0 = o0 * alpha + p0 * vf[0]
                            o1 = o1 * alpha + p0 * vf[1]
                            o2 = o2 * alpha + p0 * vf[2]
                            o3 = o3 * alpha + p0 * vf[3]
                            o4 = o4 * alpha + p0 * vf[4]
                            o5 = o5 * alpha + p0 * vf[5]
                            o6 = o6 * alpha + p0 * vf[6]
                            o7 = o7 * alpha + p0 * vf[7]

                            vf = _load_vec(uni128, 8, elem_ty, sv_div, b0 + 2 * ld_chunks).to(fx.Float32)
                            o0 = o0 + p1 * vf[0]
                            o1 = o1 + p1 * vf[1]
                            o2 = o2 + p1 * vf[2]
                            o3 = o3 + p1 * vf[3]
                            o4 = o4 + p1 * vf[4]
                            o5 = o5 + p1 * vf[5]
                            o6 = o6 + p1 * vf[6]
                            o7 = o7 + p1 * vf[7]

                            vf = _load_vec(uni128, 8, elem_ty, sv_div, b0 + 4 * ld_chunks).to(fx.Float32)
                            o0 = o0 + p2 * vf[0]
                            o1 = o1 + p2 * vf[1]
                            o2 = o2 + p2 * vf[2]
                            o3 = o3 + p2 * vf[3]
                            o4 = o4 + p2 * vf[4]
                            o5 = o5 + p2 * vf[5]
                            o6 = o6 + p2 * vf[6]
                            o7 = o7 + p2 * vf[7]

                            vf = _load_vec(uni128, 8, elem_ty, sv_div, b0 + 6 * ld_chunks).to(fx.Float32)
                            o0 = o0 + p3 * vf[0]
                            o1 = o1 + p3 * vf[1]
                            o2 = o2 + p3 * vf[2]
                            o3 = o3 + p3 * vf[3]
                            o4 = o4 + p3 * vf[4]
                            o5 = o5 + p3 * vf[5]
                            o6 = o6 + p3 * vf[6]
                            o7 = o7 + p3 * vf[7]
                    else:
                        for tk in fx.range(sub_k, k_count, 2):
                            kv_lds_idx = src_buf_off + tk * ld_chunks + lane_k
                            score = _dot_score(kv_lds_idx)
                            vf = _load_vec(uni128, 8, elem_ty, sv_div, kv_lds_idx).to(fx.Float32)
                            m_new = (score > m_prev).select(score, m_prev)
                            alpha = (l_prev > zero).select(_fast_exp2(m_prev - m_new), zero)
                            p = _fast_exp2(score - m_new)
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
                else:
                    for tk in fx.range(sub_k, k_count, 2):
                        kv_lds_idx = src_buf_off + tk * ld_chunks + lane_k
                        score = _dot_score(kv_lds_idx)
                        vf = _load_vec(uni128, 8, elem_ty, sv_div, kv_lds_idx).to(fx.Float32)
                        m_new = (score > m_prev).select(score, m_prev)
                        alpha = (l_prev > zero).select(_fast_exp2(m_prev - m_new), zero)
                        p = _fast_exp2(score - m_new)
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
                return m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7

            if fx.const_expr(do_prefetch):
                # Prologue: load first tile into LDS buffer 0.
                k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
                v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
                _issue_loads(t_begin, k_regs, v_regs)
                _commit_stores(fx.Int32(0), k_regs, v_regs)
                _wg_barrier()

                tk_c = fx.Int32(tile_k)
                tile_idx = fx.Int32(0)
                for t_base in fx.range(t_begin, t_end, tile_k):
                    t_next = t_base + tk_c
                    has_next = t_next < t_end
                    # Overlap next tile global reads (into VGPRs) with current tile LDS compute.
                    if has_next:
                        _issue_loads(t_next, k_regs, v_regs)

                    cur_off = (tile_idx & fx.Int32(1)) * fx.Int32(buf_chunks) if fx.const_expr(use_dbl) else fx.Int32(0)
                    rem = t_end - t_base
                    k_count = (rem < tk_c).select(rem, tk_c)
                    m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7 = _compute_tile(
                        cur_off, k_count, m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7
                    )

                    if has_next:
                        if fx.const_expr(use_dbl):
                            nxt_off = ((tile_idx + fx.Int32(1)) & fx.Int32(1)) * fx.Int32(buf_chunks)
                            _commit_stores(nxt_off, k_regs, v_regs)
                            _wg_barrier()
                        else:
                            _wg_barrier()
                            _commit_stores(fx.Int32(0), k_regs, v_regs)
                            _wg_barrier()
                    tile_idx = tile_idx + fx.Int32(1)
            else:
                k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
                v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
                tk_c = fx.Int32(tile_k)
                for t_base in fx.range(t_begin, t_end, tile_k):
                    _issue_loads(t_base, k_regs, v_regs)
                    _commit_stores(fx.Int32(0), k_regs, v_regs)
                    _wg_barrier()
                    rem = t_end - t_base
                    k_count = (rem < tk_c).select(rem, tk_c)
                    m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7 = _compute_tile(
                        fx.Int32(0), k_count, m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7
                    )
                    _wg_barrier()

            # Single end-of-split merge between even half-wave (sub_k=0) and odd half-wave (sub_k=1).
            m_other = fx.gpu.shuffle_xor(m_prev, 16, 32)
            l_other = fx.gpu.shuffle_xor(l_prev, 16, 32)
            m_merged = (m_prev > m_other).select(m_prev, m_other)
            w_self = (l_prev > zero).select(_fast_exp2(m_prev - m_merged), zero)
            w_other = (l_other > zero).select(_fast_exp2(m_other - m_merged), zero)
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
        sliding_w: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = HQ // fx.Int32(heads_per_cta)
        _loom_decode_splitk_kernel(
            Q, K, V, Y, PARTIAL_ACC, PARTIAL_M, PARTIAL_L, SEQ_LEN,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_w, ring,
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
            fx.Int32(0),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_loom_decode_splitk, sample_args


def make_loom_decode_combine_launcher(dtype_str: str = "bf16", max_splits: int = 128):
    """Stage 2: 8-warp vectorized Split-KV reduction (one 256-thread CTA per query head).

    Each warp processes a disjoint stride of splits with 128-bit BufferCopy128b loads
    from PARTIAL_ACC (up to 8x more MLP and CU occupancy than 1 wave32, avoiding the
    serial loop latency stall at 32-128 splits).
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    num_warps = 8
    block_size = num_warps * 32

    @fx.struct
    class CombineShared:
        weights: fx.Array[fx.Float32, max_splits, 16]
        warp_m: fx.Array[fx.Float32, num_warps, 16]
        warp_l: fx.Array[fx.Float32, num_warps, 16]
        warp_acc: fx.Array[fx.Float32, num_warps * 128, 16]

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
        warp = tid // 32
        lane = tid % 32
        smem = fx.SharedAllocator().allocate(CombineShared).peek()
        s_w = smem.weights
        s_wm = smem.warp_m
        s_wl = smem.warp_l
        s_acc = smem.warp_acc
        neg_inf = fx.Float32(-1e30)
        zero = fx.Float32(0.0)

        # Stage 2a: global max across splits (single wave0 if num_splits <= 32, else all warps).
        local_m = neg_inf
        for s in fx.range(tid, num_splits, block_size):
            idx = s * HQ + hq
            ls = PARTIAL_L[idx]
            ms = PARTIAL_M[idx]
            cand = (ls > zero).select(ms, neg_inf)
            local_m = (cand > local_m).select(cand, local_m)
        wm = local_m
        for off in (16, 8, 4, 2, 1):
            other = fx.gpu.shuffle_xor(wm, off, 32)
            wm = (other > wm).select(other, wm)
        if lane == 0:
            s_wm[warp] = wm
        _wg_barrier()
        global_m = s_wm[0]
        for w_i in fx.range_constexpr(1, num_warps):
            cand_m = s_wm[w_i]
            global_m = (cand_m > global_m).select(cand_m, global_m)

        # Stage 2b: weights & total_l.
        local_l = zero
        for s in fx.range(tid, num_splits, block_size):
            idx = s * HQ + hq
            ls = PARTIAL_L[idx]
            ms = PARTIAL_M[idx]
            w = (ls > zero).select(_fast_exp2(ms - global_m), zero)
            s_w[s] = w
            local_l = local_l + ls * w
        wl = fx.coop.warp_sum(local_l, width=32)
        if lane == 0:
            s_wl[warp] = wl
        _wg_barrier()
        total_l = zero
        for w_i in fx.range_constexpr(0, num_warps):
            total_l = total_l + s_wl[w_i]
        inv_l = (total_l > zero).select(fx.Float32(1.0) / total_l, zero)

        # Stage 2c: parallel warp-strided 128-bit partial accumulation.
        pa_t = fx.rocdl.make_buffer_tensor(
            fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * HQ * 128, 1))
        )
        pa_div = fx.logical_divide(pa_t, fx.make_layout(4, 1))
        pa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        a0 = zero
        a1 = zero
        a2 = zero
        a3 = zero
        for s in fx.range(warp, num_splits, num_warps):
            w = s_w[s]
            if w > zero:
                v4 = _load_vec(pa_atom, 4, fx.Float32, pa_div, (s * HQ + hq) * 32 + lane)
                a0 = a0 + v4[0] * w
                a1 = a1 + v4[1] * w
                a2 = a2 + v4[2] * w
                a3 = a3 + v4[3] * w

        base_c = lane * 4
        s_acc[warp * 128 + base_c + 0] = a0
        s_acc[warp * 128 + base_c + 1] = a1
        s_acc[warp * 128 + base_c + 2] = a2
        s_acc[warp * 128 + base_c + 3] = a3
        _wg_barrier()

        if warp == 0:
            r0 = zero
            r1 = zero
            r2 = zero
            r3 = zero
            for w_i in fx.range_constexpr(0, num_warps):
                off_c = w_i * 128 + base_c
                r0 = r0 + s_acc[off_c + 0]
                r1 = r1 + s_acc[off_c + 1]
                r2 = r2 + s_acc[off_c + 2]
                r3 = r3 + s_acc[off_c + 3]
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(HQ * 128, 1)))
            y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))
            y_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            out_f = fx.Vector.from_elements([r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l], fx.Float32)
            _store_vec(y_atom, 4, elem_ty, out_f.to(elem_ty), y_div, hq * 32 + lane)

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
