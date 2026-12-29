"""Head-dim 64 BF16 GQA attention kernels (gfx1201, wave32).

Model-agnostic kernels covering LFM2/LFM2.5 MoE and any other D=64 causal/sliding-window
transformer over BF16 KV cache:
  - sdpa_kv_d64: general wave32/query-head fallback (M >= 1, arbitrary GQA, sliding window).
  - loom_decode_d64_splitk / combine: 4-key-parallel Split-KV online-softmax decode (M=1, GQA%4==0).
  - sdpa_kv_wmma_d64: double-buffered BF16 WMMA FlashAttention-2 prefill (M >= 16, arbitrary GQA).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, rocdl
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import ReductionOp

_LOG2E = 1.4426950408889634


def _fast_exp2(x):
    return fmath.exp2(x)


def _wg_barrier():
    fx.gpu.barrier()


def _lv8(copy_atom, div_tensor, idx):
    r = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _sv8(copy_atom, val, div_tensor, idx):
    r = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _lv4_f32(copy_atom, div_tensor, idx):
    r = fx.make_rmem_tensor(4, fx.Float32)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _sv4_f32(copy_atom, val, div_tensor, idx):
    r = fx.make_rmem_tensor(4, fx.Float32)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def make_sdpa_kv_d64_launcher(dtype_str: str = "bf16"):
    """General wave32/(m, hq) BF16 KV SDPA for D=64 (arbitrary M>=1, GQA, sliding window)."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    D = 64

    @flyc.kernel
    def _sdpa_kv_d64_kernel(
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
        kv_start = (causal != fx.Int32(0)).select(fx.max(s_clamped - M, fx.Int32(0)), fx.Int32(0))
        q_abs = kv_start + m
        valid_kv = (causal != fx.Int32(0)).select(fx.min(q_abs + fx.Int32(1), s_clamped), s_clamped)
        lo_kv = ((causal != fx.Int32(0)) & (sliding_w > fx.Int32(0))).select(
            fx.max(fx.Int32(0), q_abs - sliding_w + fx.Int32(1)), fx.Int32(0)
        )

        # 32 lanes x 2 elements/lane covers D=64 cleanly.
        d0 = lane
        d1 = lane + fx.Int32(32)
        qb = (m * HQ + hq) * fx.Int32(D)
        q0 = Q[qb + d0].to(fx.Float32)
        q1 = Q[qb + d1].to(fx.Float32)

        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)
        scale_l2 = scale * fx.Float32(_LOG2E)

        for j in fx.range(lo_kv, valid_kv, fx.Int32(1)):
            kb = (j * HKV + hkv) * fx.Int32(D)
            dot = q0 * K[kb + d0].to(fx.Float32) + q1 * K[kb + d1].to(fx.Float32)
            score = fx.coop.warp_sum(dot, width=32) * scale_l2
            v0 = V[kb + d0].to(fx.Float32)
            v1 = V[kb + d1].to(fx.Float32)
            m_new = (score > m_prev).select(score, m_prev)
            alpha = (l_prev > fx.Float32(0.0)).select(_fast_exp2(m_prev - m_new), fx.Float32(0.0))
            p = _fast_exp2(score - m_new)
            l_prev = l_prev * alpha + p
            m_prev = m_new
            o0 = o0 * alpha + p * v0
            o1 = o1 * alpha + p * v1

        inv_l = (l_prev > fx.Float32(0.0)).select(fx.Float32(1.0) / l_prev, fx.Float32(0.0))
        Y[qb + d0] = (o0 * inv_l).to(elem_ty)
        Y[qb + d1] = (o1 * inv_l).to(elem_ty)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _sdpa_kv_d64_kernel(Q, K, V, SEQ_LEN, Y, M, KV_CAP, HQ, HKV, scale, causal, sliding_w).launch(
            grid=(fx.max(M, fx.Int32(1)), fx.max(HQ, fx.Int32(1)), 1),
            block=(32, 1, 1),
            stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16), fx.Int32(1), fx.Int32(4096),
            fx.Int32(32), fx.Int32(8), fx.Float32(0.125), fx.Int32(1), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args


def make_loom_decode_d64_splitk_launcher(
    dtype_str: str = "bf16",
    tile_k: int = 32,
    heads_per_cta: int = 4,
    cache_mod: int = 2,
    lds_pad: int = 8,
    prefetch: int = 1,
    double_lds: int = 1,
):
    """Stage 1: 4-key-parallel Split-KV online-softmax decode for D=64 (M=1, GQA % heads_per_cta == 0).

    Each wave32 holds 4 keys simultaneously (sub_k = lane // 8, lane_k = lane % 8,
    8 contiguous BF16 per lane via BufferCopy128b). Each (sub_k, lane_k) keeps an
    independent online-softmax state across the entire split and merges the 4 sub-key
    streams once at split exit (zero cross-subkey shuffles in the inner loop).
    """
    assert dtype_str == "bf16"
    assert heads_per_cta in (4, 8)
    assert tile_k >= 16 and (tile_k % 16) == 0
    assert (lds_pad % 8) == 0

    D = 64
    elem_ty = fx.BFloat16
    ebits = 16
    block_size = heads_per_cta * 32
    chunks_per_row = D // 8       # 8 x 128b chunks per row
    ld_elems = D + lds_pad        # 72 (odd v8 stride -> zero LDS bank conflicts)
    ld_chunks = ld_elems // 8     # 9
    buf_elems = tile_k * ld_elems
    buf_chunks = tile_k * ld_chunks
    use_dbl = bool(double_lds) and bool(prefetch)
    lds_elems = buf_elems * (2 if use_dbl else 1)
    rows_per_load = block_size // chunks_per_row
    load_steps = tile_k // rows_per_load
    do_prefetch = bool(prefetch)
    iters_per_tile = tile_k // 4  # 4 keys processed simultaneously per wave32

    @fx.struct
    class DecodeD64Shared:
        s_k: fx.Array[elem_ty, lds_elems, 16]
        s_v: fx.Array[elem_ty, lds_elems, 16]

    def _merge_stream(m_a, l_a, o_a, m_b, l_b, o_b):
        has_a = l_a > fx.Float32(0.0)
        has_b = l_b > fx.Float32(0.0)
        m_hi = fx.max(m_a, m_b)
        alpha_a = has_a.select(_fast_exp2(m_a - m_hi), fx.Float32(0.0))
        alpha_b = has_b.select(_fast_exp2(m_b - m_hi), fx.Float32(0.0))
        l_out = l_a * alpha_a + l_b * alpha_b
        m_out = (has_a | has_b).select(m_hi, fx.Float32(-1e30))
        o_out = [o_a[i] * alpha_a + o_b[i] * alpha_b for i in range_constexpr(8)]
        return m_out, l_out, o_out

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _loom_decode_d64_splitk_kernel(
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
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        sub_k = lane // fx.Int32(8)   # 0..3: 4 keys/step/wave32
        lane_k = lane % fx.Int32(8)   # 0..7: 8 contiguous BF16 (128b)

        group = HQ // HKV
        blocks_per_kv = group // fx.Int32(heads_per_cta)
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * fx.Int32(heads_per_cta)
        hq = hkv * group + g_off + warp

        valid_kv = KV_CAP
        if has_seq_len != fx.Int32(0):
            cur = SEQ_LEN[0]
            cur_pos = (cur > fx.Int32(0)).select(cur, fx.Int32(0))
            valid_kv = (cur_pos < KV_CAP).select(cur_pos, KV_CAP)

        total_tiles = (valid_kv + fx.Int32(tile_k - 1)) // fx.Int32(tile_k)
        tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
        t_begin = split_id * tiles_per_split * fx.Int32(tile_k)
        cand_end = (split_id + fx.Int32(1)) * tiles_per_split * fx.Int32(tile_k)
        t_end = (cand_end < valid_kv).select(cand_end, valid_kv)

        zero_f = fx.Float32(0.0)
        neg_inf = fx.Float32(-1e30)
        scale_l2 = scale * fx.Float32(_LOG2E)

        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(HQ * D, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(8, 1))
        q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
        q_f32 = _lv8(q_atom, q_div, hq * fx.Int32(8) + lane_k).to(fx.Float32)

        m_loc = neg_inf
        l_loc = zero_f
        o_loc = [zero_f for _ in range_constexpr(8)]

        if t_begin < t_end:
            smem = fx.SharedAllocator().allocate(DecodeD64Shared).peek()
            sk_div = fx.logical_divide(fx.make_view(smem.s_k.ptr, fx.make_layout(lds_elems, 1)), fx.make_layout(8, 1))
            sv_div = fx.logical_divide(fx.make_view(smem.s_v.ptr, fx.make_layout(lds_elems, 1)), fx.make_layout(8, 1))
            kc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * D, 1))),
                fx.make_layout(8, 1),
            )
            vc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * D, 1))),
                fx.make_layout(8, 1),
            )
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            r_off = tid // fx.Int32(chunks_per_row)
            c_off = tid % fx.Int32(chunks_per_row)
            last_vc = fx.max(t_end - fx.Int32(1), fx.Int32(0))
            k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
            v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]

            def _issue_kv(base_row, kr, vr):
                for st in range_constexpr(load_steps):
                    row = base_row + fx.Int32(st * rows_per_load) + r_off
                    rc = (row < t_end).select(row, last_vc)
                    src = (rc * HKV + hkv) * fx.Int32(chunks_per_row) + c_off
                    fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                    fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])

            def _store_kv(kr, vr, stage):
                s_off = stage * fx.Int32(buf_chunks) if const_expr(use_dbl) else fx.Int32(0)
                for st in range_constexpr(load_steps):
                    dst = s_off + (fx.Int32(st * rows_per_load) + r_off) * fx.Int32(ld_chunks) + c_off
                    fx.copy(uni128, kr[st], fx.slice(sk_div, (None, dst)))
                    fx.copy(uni128, vr[st], fx.slice(sv_div, (None, dst)))

            def _dot_sub8(val):
                s = val + fx.shuffle_xor(val, 4, width=32)
                s = s + fx.shuffle_xor(s, 2, width=32)
                s = s + fx.shuffle_xor(s, 1, width=32)
                return s

            _issue_kv(t_begin, k_regs, v_regs)
            _store_kv(k_regs, v_regs, fx.Int32(0))
            _wg_barrier()

            st_idx = fx.Int32(0)
            for t_base in fx.range(t_begin, t_end, fx.Int32(tile_k)):
                t_next = t_base + fx.Int32(tile_k)
                has_next = t_next < t_end
                if const_expr(do_prefetch):
                    if has_next:
                        _issue_kv(t_next, k_regs, v_regs)
                cur_s = (st_idx & fx.Int32(1)) if const_expr(use_dbl) else fx.Int32(0)
                s_off = cur_s * fx.Int32(buf_chunks) if const_expr(use_dbl) else fx.Int32(0)

                for it in range_constexpr(iters_per_tile):
                    k_rel = fx.Int32(it * 4) + sub_k
                    kp = t_base + k_rel
                    k_ok = kp < t_end
                    l_idx = s_off + k_rel * fx.Int32(ld_chunks) + lane_k
                    kv_f = _lv8(uni128, sk_div, l_idx).to(fx.Float32)
                    vv_f = _lv8(uni128, sv_div, l_idx).to(fx.Float32)
                    part_dot = (q_f32 * kv_f).reduce(ReductionOp.ADD)
                    score = _dot_sub8(part_dot) * scale_l2
                    score_eff = k_ok.select(score, neg_inf)
                    m_new = fx.max(m_loc, score_eff)
                    alpha = (l_loc > zero_f).select(_fast_exp2(m_loc - m_new), zero_f)
                    p = k_ok.select(_fast_exp2(score_eff - m_new), zero_f)
                    l_loc = k_ok.select(l_loc * alpha + p, l_loc)
                    m_loc = k_ok.select(m_new, m_loc)
                    for e in range_constexpr(8):
                        o_loc[e] = k_ok.select(o_loc[e] * alpha + p * vv_f[e], o_loc[e])

                if has_next:
                    if const_expr(use_dbl):
                        _store_kv(k_regs, v_regs, (st_idx + fx.Int32(1)) & fx.Int32(1))
                        _wg_barrier()
                    else:
                        _wg_barrier()
                        if const_expr(not do_prefetch):
                            _issue_kv(t_next, k_regs, v_regs)
                        _store_kv(k_regs, v_regs, fx.Int32(0))
                        _wg_barrier()
                st_idx = st_idx + fx.Int32(1)

        # Single final merge across the 4 sub_k streams (xor 16, then xor 8).
        m_b = fx.shuffle_xor(m_loc, 16, width=32)
        l_b = fx.shuffle_xor(l_loc, 16, width=32)
        o_b = [fx.shuffle_xor(o_loc[e], 16, width=32) for e in range_constexpr(8)]
        m_loc, l_loc, o_loc = _merge_stream(m_loc, l_loc, o_loc, m_b, l_b, o_b)

        m_b = fx.shuffle_xor(m_loc, 8, width=32)
        l_b = fx.shuffle_xor(l_loc, 8, width=32)
        o_b = [fx.shuffle_xor(o_loc[e], 8, width=32) for e in range_constexpr(8)]
        m_loc, l_loc, o_loc = _merge_stream(m_loc, l_loc, o_loc, m_b, l_b, o_b)

        if sub_k == fx.Int32(0):
            if num_splits == fx.Int32(1):
                inv_l = (l_loc > zero_f).select(fx.Float32(1.0) / l_loc, zero_f)
                y_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(HQ * D, 1))),
                    fx.make_layout(8, 1),
                )
                y_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                ov = fx.Vector.from_elements([o_loc[e] * inv_l for e in range_constexpr(8)], fx.Float32).to(elem_ty)
                _sv8(y_atom, ov, y_div, hq * fx.Int32(8) + lane_k)
            else:
                pidx = split_id * HQ + hq
                if lane_k == fx.Int32(0):
                    PARTIAL_M[pidx] = m_loc
                    PARTIAL_L[pidx] = l_loc
                pa_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * HQ * D, 1))),
                    fx.make_layout(4, 1),
                )
                pa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
                base_v = pidx * fx.Int32(16) + lane_k * fx.Int32(2)
                _sv4_f32(pa_atom, fx.Vector.from_elements(o_loc[0:4], fx.Float32), pa_div, base_v)
                _sv4_f32(pa_atom, fx.Vector.from_elements(o_loc[4:8], fx.Float32), pa_div, base_v + fx.Int32(1))

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, Y: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32, HQ: fx.Int32, HKV: fx.Int32,
        scale: fx.Float32, num_splits: fx.Int32, has_seq_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        group = HQ // HKV
        blocks_per_kv = group // fx.Int32(heads_per_cta)
        _loom_decode_d64_splitk_kernel(
            Q, K, V, Y, PARTIAL_ACC, PARTIAL_M, PARTIAL_L, SEQ_LEN,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len,
        ).launch(
            grid=(HKV * blocks_per_kv, num_splits, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16),
            p(fx.Float32), p(fx.Float32), p(fx.Float32), p(fx.Int32),
            fx.Int32(4096), fx.Int32(32), fx.Int32(8),
            fx.Float32(0.125), fx.Int32(16), fx.Int32(1),
            fx.Stream(None),
        )

    return launch, sample_args


def make_loom_decode_d64_combine_launcher(dtype_str: str = "bf16", max_splits: int = 128):
    """Stage 2: 8-warp vectorized Split-KV reduction for D=64 (one 256-thread CTA per query head)."""
    assert dtype_str == "bf16"
    D = 64
    elem_ty = fx.BFloat16
    num_warps = 8
    block_size = num_warps * 32

    @fx.struct
    class CombineD64Shared:
        weights: fx.Array[fx.Float32, max_splits, 16]
        warp_m: fx.Array[fx.Float32, num_warps, 16]
        warp_l: fx.Array[fx.Float32, num_warps, 16]
        warp_acc: fx.Array[fx.Float32, num_warps * D, 16]

    @flyc.kernel
    def _combine_d64_kernel(
        PARTIAL_ACC: fx.Pointer,
        PARTIAL_M: fx.Pointer,
        PARTIAL_L: fx.Pointer,
        Y: fx.Pointer,
        HQ: fx.Int32,
        num_splits: fx.Int32,
    ):
        hq = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        smem = fx.SharedAllocator().allocate(CombineD64Shared).peek()
        s_w = smem.weights
        s_wm = smem.warp_m
        s_wl = smem.warp_l
        s_acc = smem.warp_acc
        neg_inf = fx.Float32(-1e30)
        zero = fx.Float32(0.0)

        local_m = neg_inf
        for s in fx.range(tid, num_splits, fx.Int32(block_size)):
            idx = s * HQ + hq
            ls = PARTIAL_L[idx]
            ms = PARTIAL_M[idx]
            cand = (ls > zero).select(ms, neg_inf)
            local_m = (cand > local_m).select(cand, local_m)
        wm = local_m
        for off in (16, 8, 4, 2, 1):
            other = fx.gpu.shuffle_xor(wm, off, 32)
            wm = (other > wm).select(other, wm)
        if lane == fx.Int32(0):
            s_wm[warp] = wm
        _wg_barrier()
        global_m = s_wm[0]
        for w_i in fx.range_constexpr(1, num_warps):
            cand_m = s_wm[w_i]
            global_m = (cand_m > global_m).select(cand_m, global_m)

        local_l = zero
        for s in fx.range(tid, num_splits, fx.Int32(block_size)):
            idx = s * HQ + hq
            ls = PARTIAL_L[idx]
            ms = PARTIAL_M[idx]
            w = (ls > zero).select(_fast_exp2(ms - global_m), zero)
            s_w[s] = w
            local_l = local_l + ls * w
        wl = fx.coop.warp_sum(local_l, width=32)
        if lane == fx.Int32(0):
            s_wl[warp] = wl
        _wg_barrier()
        total_l = zero
        for w_i in fx.range_constexpr(0, num_warps):
            total_l = total_l + s_wl[w_i]
        inv_l = (total_l > zero).select(fx.Float32(1.0) / total_l, zero)

        # 16 active lanes x 4 FP32 = 64 floats per warp via BufferCopy128b.
        pa_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * HQ * D, 1))),
            fx.make_layout(4, 1),
        )
        pa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        a0 = zero
        a1 = zero
        a2 = zero
        a3 = zero
        if lane < fx.Int32(16):
            for s in fx.range(warp, num_splits, fx.Int32(num_warps)):
                w = s_w[s]
                if w > zero:
                    v4 = _lv4_f32(pa_atom, pa_div, (s * HQ + hq) * fx.Int32(16) + lane)
                    a0 = a0 + v4[0] * w
                    a1 = a1 + v4[1] * w
                    a2 = a2 + v4[2] * w
                    a3 = a3 + v4[3] * w
            bc = lane * fx.Int32(4)
            s_acc[warp * fx.Int32(D) + bc + fx.Int32(0)] = a0
            s_acc[warp * fx.Int32(D) + bc + fx.Int32(1)] = a1
            s_acc[warp * fx.Int32(D) + bc + fx.Int32(2)] = a2
            s_acc[warp * fx.Int32(D) + bc + fx.Int32(3)] = a3
        _wg_barrier()

        if warp == fx.Int32(0) and lane < fx.Int32(16):
            bc = lane * fx.Int32(4)
            r0 = zero
            r1 = zero
            r2 = zero
            r3 = zero
            for w_i in fx.range_constexpr(0, num_warps):
                off_c = fx.Int32(w_i * D) + bc
                r0 = r0 + s_acc[off_c + fx.Int32(0)]
                r1 = r1 + s_acc[off_c + fx.Int32(1)]
                r2 = r2 + s_acc[off_c + fx.Int32(2)]
                r3 = r3 + s_acc[off_c + fx.Int32(3)]
            y_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(HQ * D, 1))),
                fx.make_layout(4, 1),
            )
            y_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            out_v = fx.Vector.from_elements([r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l], fx.Float32).to(elem_ty)
            r = fx.make_rmem_tensor(4, elem_ty)
            fx.memref_store_vec(out_v, r)
            fx.copy(y_atom, r, fx.slice(y_div, (None, hq * fx.Int32(16) + lane)))

    @flyc.jit
    def launch(
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        Y: fx.Pointer, HQ: fx.Int32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _combine_d64_kernel(PARTIAL_ACC, PARTIAL_M, PARTIAL_L, Y, HQ, num_splits).launch(
            grid=(HQ, 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.Float32), p(fx.Float32), p(fx.Float32), p(fx.BFloat16),
            fx.Int32(32), fx.Int32(32), fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_wmma_d64_launcher(
    dtype_str: str = "bf16",
    blk: int = 32,
    warps_per_cta: int = 8,
    block_size: int = 256,
    cache_mod: int = 2,
    prefetch: int = 1,
    double_lds: int = 1,
):
    """RDNA4 gfx1201 BF16 WMMA FlashAttention-2 prefill over BF16 KV cache (D=64).

    Mirrors make_sdpa_kv_wmma_launcher (D=128) with half the Q/O registers and LDS per row:
    4 d16 iterations for QK and PV, 1 load step per thread (32x64 K/V tile = 256 v8bf16s).
    """
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert block_size == 256
    assert warps_per_cta in (4, 8)
    D = 64
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    d_v8 = D // 8              # 8
    d16_iters = D // 16        # 4
    k_stride = D + 8           # 72 (odd v8 stride -> bank-conflict-free)
    k_stride_v8 = k_stride // 8  # 9
    k_buf = blk * k_stride
    v_buf = (n_k16 * 2) * D * 8
    n_stages = 2 if (double_lds and prefetch) else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    v_buf_v8 = v_buf // 8
    n_vecs = blk * d_v8        # 256 at blk=32 -> exactly 1 load step per thread
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16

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
    class PrefillWmmaD64Shared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_wmma_d64_kernel(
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
                for d16 in range_constexpr(d16_iters):
                    _sv8(oa, z8, y_div, (q_m * HQ + q_h) * fx.Int32(d_v8) + fx.Int32(d16 * 2) + lg)
        else:
            smem = fx.SharedAllocator().allocate(PrefillWmmaD64Shared).peek()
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
            q_vbase = (q_m * HQ + q_h) * fx.Int32(d_v8) + lg
            for d16 in range_constexpr(d16_iters):
                qv = z_bf
                if q_valid:
                    qv = _lv8(q_atom, q_div, q_vbase + fx.Int32(d16 * 2))
                q_regs.append(qv)

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            o_cur = [z_f for _ in range_constexpr(d16_iters)]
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
                        tk = vid // fx.Int32(d_v8)
                        c8 = vid % fx.Int32(d_v8)
                        raw = base_row + tk
                        kv_r = (raw < t_end).select(raw, last_vc)
                        src = (kv_r * HKV + hkv) * fx.Int32(d_v8) + c8
                        fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                        fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])

            def _store_kv(kr, vr, stage):
                k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(d_v8)
                        c8 = vid % fx.Int32(d_v8)
                        fx.copy(uni128, kr[st], fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                        tk_grp = tk // fx.Int32(8)
                        k_in_8 = tk % fx.Int32(8)
                        vv = fx.memref_load_vec(vr[st])
                        bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                        for e in range_constexpr(8):
                            bp[fx.Int32(e * 8)] = vv[e]

            def _run_blk(blk_base, m_in, l_in, o_in, stage):
                oc = [o_in[i] for i in range_constexpr(d16_iters)]
                m_out = m_in
                l_out = l_in
                if w_active:
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off_v8 = stage * fx.Int32(v_buf_v8) if const_expr(n_stages == 2) else zero_i
                    fx.rocdl.sched_barrier(0)
                    sacc = [z_f for _ in range_constexpr(n_k16)]
                    for d16 in range_constexpr(d16_iters):
                        qv = q_regs[d16]
                        c_off = fx.Int32(d16 * 2) + lg
                        for t in range_constexpr(n_k16):
                            kv = _lv8(uni128, sk_div, k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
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
                    for d16 in range_constexpr(d16_iters):
                        oc[d16] = fx.Vector.from_elements([oc[d16][e] * alpha_v[e] for e in range_constexpr(8)], fx.Float32)

                    p_arr = []
                    p_sum = zero_f
                    for t in range_constexpr(n_k16):
                        pvs = [blk_valid.select(_fast_exp2(sacc[t][e] - m_eff), zero_f) for e in range_constexpr(8)]
                        p_sum = p_sum + ((pvs[0] + pvs[1]) + (pvs[2] + pvs[3])) + ((pvs[4] + pvs[5]) + (pvs[6] + pvs[7]))
                        p_arr.append(fx.Vector.from_elements(pvs, fx.Float32).to(elem_ty))

                    fx.rocdl.sched_barrier(0)
                    for d16 in range_constexpr(d16_iters):
                        d_ch = fx.Int32(d16 * 16) + lw
                        acc_d = oc[d16]
                        for t in range_constexpr(n_k16):
                            v_grp = fx.Int32(t * 2) + lg
                            vv = _lv8(uni128, sv_div, v_off_v8 + v_grp * fx.Int32(D) + d_ch)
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
            for t_base in fx.range(t_begin, t_end, tk_c):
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
                        for d16 in range_constexpr(d16_iters):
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
        _sdpa_kv_wmma_d64_kernel(
            Q, K, V, SEQ_LEN, Y, M, KV_CAP, HQ, HKV, scale, causal, sliding_w
        ).launch(grid=(q_blks * HKV, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16), fx.Int32(512), fx.Int32(4096),
            fx.Int32(32), fx.Int32(8), fx.Float32(0.125), fx.Int32(1), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args


def make_sdpa_kv_wmma_d64_splitk_launcher(
    dtype_str: str = "bf16",
    blk: int = 32,
    warps_per_cta: int = 4,
    block_size: int = 128,
    cache_mod: int = 2,
    prefetch: int = 1,
    double_lds: int = 1,
):
    """Split-KV RDNA4 BF16 WMMA FlashAttention-2 over BF16 KV cache for small M (D=64).

    Designed for speculative verification and block drafting (M=2..15) where M*G < 128
    would under-utilize CUs without Split-KV. Writes partial (acc, m, l) in the exact
    [split, M*HQ, 64] / [split, M*HQ] layout consumed by loom_decode_d64_combine.
    Supports causal and non-causal attention, arbitrary GQA, and sliding_w >= 0.
    """
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert warps_per_cta in (2, 4, 8)
    assert block_size == warps_per_cta * 32
    D = 64
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    d_v8 = D // 8
    d16_iters = D // 16
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    v_buf = (n_k16 * 2) * D * 8
    n_stages = 2 if (double_lds and prefetch) else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    v_buf_v8 = v_buf // 8
    n_vecs = blk * d_v8
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16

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
    class SplitkWmmaD64Shared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _sdpa_kv_wmma_d64_splitk_kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32, num_splits: fx.Int32,
    ):
        blk_x = fx.block_idx.x
        split_id = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)

        G = HQ // HKV
        total_qg = M * G
        total_r = M * HQ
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
        t_begin_all = ((causal != fx.Int32(0)) & (sliding_w > fx.Int32(0))).select(
            fx.max(fx.Int32(0), kv_start + first_m - sliding_w + fx.Int32(1)), fx.Int32(0)
        )
        t_end_all = (causal != fx.Int32(0)).select(
            fx.min(kv_start + last_m + fx.Int32(1), s_clamped), s_clamped
        )

        total_len = fx.max(t_end_all - t_begin_all, fx.Int32(0))
        total_tiles = (total_len + fx.Int32(blk - 1)) // fx.Int32(blk)
        tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
        t_begin = t_begin_all + split_id * tiles_per_split * fx.Int32(blk)
        cand_end = t_begin + tiles_per_split * fx.Int32(blk)
        t_end = (cand_end < t_end_all).select(cand_end, t_end_all)

        neg = fx.Float32(-1e30)
        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)

        if t_begin >= t_end:
            if num_splits == fx.Int32(1):
                if q_valid:
                    z8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32).to(elem_ty)
                    y_div = fx.logical_divide(
                        fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(total_r * D, 1))),
                        fx.make_layout(8, 1),
                    )
                    oa = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                    for d16 in range_constexpr(d16_iters):
                        _sv8(oa, z8, y_div, (q_m * HQ + q_h) * fx.Int32(d_v8) + fx.Int32(d16 * 2) + lg)
            else:
                if q_valid and lg == zero_i:
                    p_row = split_id * total_r + q_m * HQ + q_h
                    PARTIAL_M[p_row] = neg
                    PARTIAL_L[p_row] = zero_f
        else:
            smem = fx.SharedAllocator().allocate(SplitkWmmaD64Shared).peek()
            sk_div = fx.logical_divide(fx.make_view(smem.k_lds.ptr, fx.make_layout(k_lds_elems, 1)), fx.make_layout(8, 1))
            sv_div = fx.logical_divide(fx.make_view(smem.v_lds.ptr, fx.make_layout(v_lds_elems, 1)), fx.make_layout(8, 1))
            q_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(total_r * D, 1))), fx.make_layout(8, 1))
            kc_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * D, 1))), fx.make_layout(8, 1))
            vc_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * D, 1))), fx.make_layout(8, 1))
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z_bf = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
            q_regs = []
            q_vbase = (q_m * HQ + q_h) * fx.Int32(d_v8) + lg
            for d16 in range_constexpr(d16_iters):
                qv = z_bf
                if q_valid:
                    qv = _lv8(q_atom, q_div, q_vbase + fx.Int32(d16 * 2))
                q_regs.append(qv)

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            o_cur = [z_f for _ in range_constexpr(d16_iters)]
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
                        tk = vid // fx.Int32(d_v8)
                        c8 = vid % fx.Int32(d_v8)
                        raw = base_row + tk
                        kv_r = (raw < t_end).select(raw, last_vc)
                        src = (kv_r * HKV + hkv) * fx.Int32(d_v8) + c8
                        fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                        fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])

            def _store_kv(kr, vr, stage):
                k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(d_v8)
                        c8 = vid % fx.Int32(d_v8)
                        fx.copy(uni128, kr[st], fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                        tk_grp = tk // fx.Int32(8)
                        k_in_8 = tk % fx.Int32(8)
                        vv = fx.memref_load_vec(vr[st])
                        bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                        for e in range_constexpr(8):
                            bp[fx.Int32(e * 8)] = vv[e]

            def _run_blk(blk_base, m_in, l_in, o_in, stage):
                oc = [o_in[i] for i in range_constexpr(d16_iters)]
                m_out = m_in
                l_out = l_in
                if w_active:
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off_v8 = stage * fx.Int32(v_buf_v8) if const_expr(n_stages == 2) else zero_i
                    fx.rocdl.sched_barrier(0)
                    sacc = [z_f for _ in range_constexpr(n_k16)]
                    for d16 in range_constexpr(d16_iters):
                        qv = q_regs[d16]
                        c_off = fx.Int32(d16 * 2) + lg
                        for t in range_constexpr(n_k16):
                            kv = _lv8(uni128, sk_div, k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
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
                    for d16 in range_constexpr(d16_iters):
                        oc[d16] = fx.Vector.from_elements([oc[d16][e] * alpha_v[e] for e in range_constexpr(8)], fx.Float32)

                    p_arr = []
                    p_sum = zero_f
                    for t in range_constexpr(n_k16):
                        pvs = [blk_valid.select(_fast_exp2(sacc[t][e] - m_eff), zero_f) for e in range_constexpr(8)]
                        p_sum = p_sum + ((pvs[0] + pvs[1]) + (pvs[2] + pvs[3])) + ((pvs[4] + pvs[5]) + (pvs[6] + pvs[7]))
                        p_arr.append(fx.Vector.from_elements(pvs, fx.Float32).to(elem_ty))

                    fx.rocdl.sched_barrier(0)
                    for d16 in range_constexpr(d16_iters):
                        d_ch = fx.Int32(d16 * 16) + lw
                        acc_d = oc[d16]
                        for t in range_constexpr(n_k16):
                            v_grp = fx.Int32(t * 2) + lg
                            vv = _lv8(uni128, sv_div, v_off_v8 + v_grp * fx.Int32(D) + d_ch)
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
            for t_base in fx.range(t_begin, t_end, tk_c):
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
                if num_splits == fx.Int32(1):
                    inv_l = (l_old > zero_f).select(fx.Float32(1.0) / l_old, zero_f)
                    ilv = [fx.shuffle_idx(inv_l, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                    for e in range_constexpr(8):
                        r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                        if r_e < total_qg:
                            m_e = r_e // G
                            h_e = hkv * G + (r_e - m_e * G)
                            by = Y + (m_e * HQ + h_e) * fx.Int32(D) + lw
                            il = ilv[e]
                            for d16 in range_constexpr(d16_iters):
                                by[fx.Int32(d16 * 16)] = (o_cur[d16][e] * il).to(elem_ty)
                else:
                    if q_valid and lg == zero_i:
                        p_row = split_id * total_r + q_m * HQ + q_h
                        PARTIAL_M[p_row] = m_old
                        PARTIAL_L[p_row] = l_old
                    for e in range_constexpr(8):
                        r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                        if r_e < total_qg:
                            m_e = r_e // G
                            h_e = hkv * G + (r_e - m_e * G)
                            pa_base = PARTIAL_ACC + (split_id * total_r + m_e * HQ + h_e) * fx.Int32(D) + lw
                            for d16 in range_constexpr(d16_iters):
                                pa_base[fx.Int32(d16 * 16)] = o_cur[d16][e]

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        G = HQ // HKV
        q_blks = (M * G + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        _sdpa_kv_wmma_d64_splitk_kernel(
            Q, K, V, SEQ_LEN, Y, PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            M, KV_CAP, HQ, HKV, scale, causal, sliding_w, num_splits,
        ).launch(grid=(q_blks * HKV, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        p = lambda t: flyc.from_c_void_p(t, None, assumed_align=16)
        return (
            p(fx.BFloat16), p(fx.BFloat16), p(fx.BFloat16), p(fx.Int32),
            p(fx.BFloat16),
            p(fx.Float32), p(fx.Float32), p(fx.Float32),
            fx.Int32(9), fx.Int32(4096),
            fx.Int32(32), fx.Int32(8), fx.Float32(0.125), fx.Int32(1), fx.Int32(0), fx.Int32(16),
            fx.Stream(None),
        )

    return launch, sample_args
