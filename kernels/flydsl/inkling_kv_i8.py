"""Persistent INT8 (g32, FP16 scale) KV-cache kernels for Inkling-2-Mini (gfx1201).

Format per [pos, KVH, 128] row (136 B vs 256 B BF16 -> 1.88x KV VRAM savings):
  - Data:  INT8[kv_cap, KVH, 128] (viewed as INT32[kv_cap, KVH, 32] for 64b copies)
  - Scale: FP16[kv_cap, KVH, 4]   (one symmetric scale per 32-element group)

Matches kernels/flydsl/kv_i8.py quantization semantics while keeping
inkling_sdpa.py and inkling.py completely untouched (zero BF16 KV impact).

Kernels:
  1. `make_inkling_kv_append_i8_launcher`:
     Quantizes K/V BF16 [M, KVH, 128] -> INT8 g32_fp16 and writes ring/linear
     slot `pos % kv_cap`. 4 warps/CTA, 2 heads/warp (16 lanes/head, 8 elems/lane,
     4 contiguous lanes == exact g=32 group). Safe for POS[m] < 0 padding rows.
  2. `make_inkling_sdpa_decode_splitk_i8_launcher` (M < 16):
     GQA=3 packed Split-K decode reading INT8 g32_fp16 KV directly (0.53x KV
     traffic vs BF16), keeping Q in exact FP32 (no double quantization), and
     emitting identical FP32 partials [num_splits, M*NH, 128] for reuse with
     `flydsl_inkling_sdpa_combine_bf16`.
  3. `make_inkling_sdpa_wmma_i8_launcher` (M >= 16):
     FlashAttention-2 BF16 WMMA with Option B in-chunk BF16 K_IN/V_IN fast path
     (100% exact BF16 for all in-chunk tiles) and on-the-fly INT8 g32_fp16 ->
     BF16 dequant for cached tiles `< chunk_p0`.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf

from inkling_sdpa import (
    _dot16_bf16_fdot2,
    _fast_exp2,
    _half_warp_sum_f32,
    _load_vec,
    _scf_if_void,
    _sigmoid_f32,
    _store_vec,
    _warp_max_i32,
    _warp_min_i32,
    _wg_barrier,
    _wmma_bf16,
)
from kv_i8 import _g32_max_f32, _quant_pack_8_f32, _unpack_i8_f32
from linear_i4_w4a8 import _LOG2E, _shrui_i32


def _dequant_8_i8_to_bf16(w0: fx.Int32, w1: fx.Int32, s: fx.Float32) -> fx.Vector:
    return fx.Vector.from_elements(
        [
            _unpack_i8_f32(w0, 0) * s,
            _unpack_i8_f32(w0, 1) * s,
            _unpack_i8_f32(w0, 2) * s,
            _unpack_i8_f32(w0, 3) * s,
            _unpack_i8_f32(w1, 0) * s,
            _unpack_i8_f32(w1, 1) * s,
            _unpack_i8_f32(w1, 2) * s,
            _unpack_i8_f32(w1, 3) * s,
        ],
        fx.Float32,
    ).to(fx.BFloat16)


# ---------------------------------------------------------------------------
# 1. Inkling INT8 (g32_fp16) KV append (D=128)
# ---------------------------------------------------------------------------

def make_inkling_kv_append_i8_launcher(dtype_str: str = "bf16"):
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    ebits = 16
    vec_w = 8
    warps_per_cta = 4
    heads_per_warp = 2  # 16 lanes/head x 8 elems/lane == 128
    heads_per_cta = warps_per_cta * heads_per_warp  # 8
    block_size = warps_per_cta * 32  # 128

    @flyc.kernel
    def _kv_append_i8_kernel(
        K: fx.Pointer,   # BF16 [M, KVH, 128]
        V: fx.Pointer,   # BF16 [M, KVH, 128]
        KC: fx.Pointer,  # INT8 [kv_cap, KVH, 128] (viewed as INT32 [kv_cap, KVH, 32])
        VC: fx.Pointer,  # INT8 [kv_cap, KVH, 128] (viewed as INT32 [kv_cap, KVH, 32])
        KS: fx.Pointer,  # FP16 [kv_cap, KVH, 4]
        VS: fx.Pointer,  # FP16 [kv_cap, KVH, 4]
        POS: fx.Pointer, # INT32 [M]
        M: fx.Int32,
        KVH: fx.Int32,
        kv_cap: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        sub_h = _shrui_i32(lane, 4)  # 0 or 1
        lw = lane & fx.Int32(15)     # 0..15 (8 elems/lane)
        g_id = _shrui_i32(lw, 2)     # 0..3 (4 lanes/group -> g=32)

        kvh = fx.block_idx.y * fx.Int32(heads_per_cta) + warp * fx.Int32(heads_per_warp) + sub_h
        pos = POS[m]
        active = (m < M) & (kvh < KVH) & (pos >= fx.Int32(0))

        zero = fx.Float32(0.0)
        kf = [zero] * 8
        vf = [zero] * 8
        if active:
            k_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(M * KVH * 128, 1))),
                fx.make_layout(vec_w, 1),
            )
            v_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(M * KVH * 128, 1))),
                fx.make_layout(vec_w, 1),
            )
            atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            src_v = (m * KVH + kvh) * fx.Int32(16) + lw
            kv_f = _load_vec(atom128, vec_w, elem_ty, k_div, src_v).to(fx.Float32)
            vv_f = _load_vec(atom128, vec_w, elem_ty, v_div, src_v).to(fx.Float32)
            kf = [kv_f[i] for i in range(8)]
            vf = [vv_f[i] for i in range(8)]

        # All lanes stay converged across shuffle_xor in _g32_max_f32.
        km = zero
        vm = zero
        for i in range_constexpr(8):
            km = fx.max(km, fmath.absf(kf[i]))
            vm = fx.max(vm, fmath.absf(vf[i]))

        inv127 = fx.Float32(1.0 / 127.0)
        eps = fx.Float32(1e-7)
        one = fx.Float32(1.0)
        ks_h = fx.max(_g32_max_f32(km) * inv127, eps).to(fx.Float16)
        vs_h = fx.max(_g32_max_f32(vm) * inv127, eps).to(fx.Float16)

        if active:
            ks_f = ks_h.to(fx.Float32)
            vs_f = vs_h.to(fx.Float32)
            iks = (ks_f > zero).select(one / ks_f, zero)
            ivs = (vs_f > zero).select(one / vs_f, zero)

            kc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(kv_cap * KVH * 32, 1))),
                fx.make_layout(2, 1),
            )
            vc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(kv_cap * KVH * 32, 1))),
                fx.make_layout(2, 1),
            )
            atom64_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)
            slot = pos % kv_cap
            dst_row = slot * KVH + kvh
            dst_v = dst_row * fx.Int32(16) + lw
            _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(kf, iks), kc_div, dst_v)
            _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(vf, ivs), vc_div, dst_v)
            if (lw & fx.Int32(3)) == fx.Int32(0):
                s_idx = dst_row * fx.Int32(4) + g_id
                KS[s_idx] = ks_h
                VS[s_idx] = vs_h

    @flyc.jit
    def launch(
        K: fx.Pointer,
        V: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        POS: fx.Pointer,
        M: fx.Int32,
        KVH: fx.Int32,
        kv_cap: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_y = (KVH + fx.Int32(heads_per_cta - 1)) // fx.Int32(heads_per_cta)
        _kv_append_i8_kernel(K, V, KC, VC, KS, VS, POS, M, KVH, kv_cap).launch(
            grid=(M, grid_y, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(elem_ty, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        return (
            pb, pb, pi, pi, ph, ph, pi,
            fx.Int32(1), fx.Int32(8), fx.Int32(1024),
            fx.Stream(None),
        )

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2. Decode Split-K reading INT8 (g32_fp16) KV directly (exact FP32 Q)
# ---------------------------------------------------------------------------

def make_inkling_sdpa_decode_splitk_i8_launcher(
    dtype_str: str = "bf16",
    num_warps: int = 4,
    chunk_k: int = 32,
    cache_mod: int = 2,
):
    assert dtype_str == "bf16"
    assert num_warps in (2, 4)
    keys_per_iter = num_warps * 2
    assert chunk_k >= keys_per_iter and (chunk_k % keys_per_iter) == 0
    iters_per_chunk = chunk_k // keys_per_iter
    rp_cols = chunk_k + 8
    assert (rp_cols % 8) == 0
    rp_chunks = rp_cols // 8
    rp_vecs = 16 * rp_cols // 8
    block_size = num_warps * 32
    rp_load_steps = (rp_vecs + block_size - 1) // block_size
    n_halves = num_warps * 2
    D = 128
    elem_ty = fx.BFloat16
    ebits = 16

    @fx.struct
    class DecodeSdpaI8Shared:
        s_rp: fx.Array[elem_ty, 16 * rp_cols, 16]
        s_m: fx.Array[fx.Float32, n_halves, 16]
        s_l: fx.Array[fx.Float32, n_halves, 16]
        s_o: fx.Array[fx.Float32, n_halves * D, 16]

    @flyc.kernel
    def _decode_splitk_i8_kernel(
        Q: fx.Pointer,            # BF16 [M, NH, 128]
        KC: fx.Pointer,           # INT8 [kv_cap, KVH, 128] (INT32 view)
        VC: fx.Pointer,           # INT8 [kv_cap, KVH, 128] (INT32 view)
        KS: fx.Pointer,           # FP16 [kv_cap, KVH, 4]
        VS: fx.Pointer,           # FP16 [kv_cap, KVH, 4]
        REL: fx.Pointer,          # BF16 [M, NH, 16]
        REL_PROJ: fx.Pointer,     # BF16 [16, rel_extent]
        POS: fx.Pointer,          # INT32 [M]
        PARTIAL_ACC: fx.Pointer,  # FP32 [num_splits, M*NH, 128]
        PARTIAL_M: fx.Pointer,    # FP32 [num_splits, M*NH]
        PARTIAL_L: fx.Pointer,    # FP32 [num_splits, M*NH]
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32,
        scaling: fx.Float32, num_splits: fx.Int32,
    ):
        bx = fx.block_idx.x
        split_id = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        sub_k = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        g_id = _shrui_i32(lw, 2)
        half_id = (warp << fx.Int32(1)) | sub_k

        m = bx // KVH
        kvh = bx - m * KVH
        h0 = kvh * fx.Int32(3)
        HQ_TOTAL = M * NH
        neg = fx.Float32(-1e30)
        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)

        q_pos = POS[m]
        lo = (sliding_w > zero_i).select(fx.max(zero_i, q_pos - sliding_w + fx.Int32(1)), zero_i)
        hi = fx.max(q_pos + fx.Int32(1), zero_i)
        total_keys = fx.max(hi - lo, zero_i)
        total_chunks = (total_keys + fx.Int32(chunk_k - 1)) // fx.Int32(chunk_k)
        chunks_per_split = (total_chunks + num_splits - fx.Int32(1)) // num_splits
        s_begin = lo + split_id * chunks_per_split * fx.Int32(chunk_k)
        s_end = fx.min(lo + (split_id + fx.Int32(1)) * chunks_per_split * fx.Int32(chunk_k), hi)

        if (q_pos < zero_i) | (s_begin >= s_end):
            def _write_empty():
                pidx_e = split_id * HQ_TOTAL + m * NH + h0 + tid
                PARTIAL_M[pidx_e] = neg
                PARTIAL_L[pidx_e] = zero_f
            _scf_if_void(tid < fx.Int32(3), _write_empty)
        else:
            smem = fx.SharedAllocator().allocate(DecodeSdpaI8Shared).peek()
            srp_div = fx.logical_divide(
                fx.make_view(smem.s_rp.ptr, fx.make_layout(16 * rp_cols, 1)), fx.make_layout(8, 1)
            )
            q_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(HQ_TOTAL * D, 1))),
                fx.make_layout(8, 1),
            )
            kc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(kv_cap * KVH * 32, 1))),
                fx.make_layout(2, 1),
            )
            vc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(kv_cap * KVH * 32, 1))),
                fx.make_layout(2, 1),
            )
            rp_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(REL_PROJ, fx.make_layout(16 * rel_extent, 1))),
                fx.make_layout(8, 1),
            )
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(cache_mod), 32)
            rp_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(1), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            log2e = fx.Float32(_LOG2E)
            scale_l2 = scaling * log2e
            mh0 = m * NH + h0
            # Keep Q pre-scaled in FP32 so K is dequantized once per key across all 3 GQA heads
            # without double-quantizing Q.
            q_r0 = _load_vec(q_atom, 8, elem_ty, q_div, mh0 * fx.Int32(16) + lw).to(fx.Float32) * scale_l2
            q_r1 = _load_vec(q_atom, 8, elem_ty, q_div, (mh0 + fx.Int32(1)) * fx.Int32(16) + lw).to(fx.Float32) * scale_l2
            q_r2 = _load_vec(q_atom, 8, elem_ty, q_div, (mh0 + fx.Int32(2)) * fx.Int32(16) + lw).to(fx.Float32) * scale_l2

            r_b0 = REL[mh0 * fx.Int32(16) + lw].to(fx.Float32) * log2e
            r_b1 = REL[(mh0 + fx.Int32(1)) * fx.Int32(16) + lw].to(fx.Float32) * log2e
            r_b2 = REL[(mh0 + fx.Int32(2)) * fx.Int32(16) + lw].to(fx.Float32) * log2e

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            m0 = neg; m1 = neg; m2 = neg
            l0 = zero_f; l1 = zero_f; l2 = zero_f
            o0 = z_f; o1 = z_f; o2 = z_f

            rel_al8 = (rel_extent & fx.Int32(7)) == zero_i

            idx_ty = ir.IndexType.get()
            i32_ty = ir.IntegerType.get_signless(32)
            loop_op = scf.ForOp(
                arith.index_cast(idx_ty, s_begin.ir_value()),
                arith.index_cast(idx_ty, s_end.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(chunk_k).ir_value()),
                [
                    m0.ir_value(), m1.ir_value(), m2.ir_value(),
                    l0.ir_value(), l1.ir_value(), l2.ir_value(),
                    o0.ir_value(), o1.ir_value(), o2.ir_value(),
                ],
            )
            with ir.InsertionPoint(loop_op.body):
                c_base = fx.Int32(arith.index_cast(i32_ty, loop_op.induction_variable))
                cm0 = fx.Float32(loop_op.inner_iter_args[0])
                cm1 = fx.Float32(loop_op.inner_iter_args[1])
                cm2 = fx.Float32(loop_op.inner_iter_args[2])
                cl0 = fx.Float32(loop_op.inner_iter_args[3])
                cl1 = fx.Float32(loop_op.inner_iter_args[4])
                cl2 = fx.Float32(loop_op.inner_iter_args[5])
                co0 = fx.Vector(loop_op.inner_iter_args[6])
                co1 = fx.Vector(loop_op.inner_iter_args[7])
                co2 = fx.Vector(loop_op.inner_iter_args[8])

                c_end = fx.min(c_base + fx.Int32(chunk_k), s_end)
                d_hi = q_pos - c_base
                d_lo = q_pos - (c_end - fx.Int32(1))
                d_lo_al = d_lo & fx.Int32(-8)
                rp_active = (d_hi >= zero_i) & (d_lo < rel_extent)
                rp_fast = rel_al8 & (d_lo_al >= zero_i) & ((d_lo_al + fx.Int32(rp_cols)) <= rel_extent)

                def _load_rp():
                    for st in range_constexpr(rp_load_steps):
                        vid = fx.Int32(st * block_size) + tid
                        if vid < fx.Int32(rp_vecs):
                            r = vid // fx.Int32(rp_chunks)
                            c8 = vid - r * fx.Int32(rp_chunks)
                            gd = d_lo_al + c8 * fx.Int32(8)
                            if rp_fast:
                                rv = _load_vec(rp_atom, 8, elem_ty, rp_div, (r * rel_extent + gd) >> fx.Int32(3))
                                _store_vec(uni128, 8, elem_ty, rv, srp_div, vid)
                            else:
                                bp = smem.s_rp.ptr + vid * fx.Int32(8)
                                r_off = r * rel_extent
                                for e in range_constexpr(8):
                                    gde = gd + fx.Int32(e)
                                    ok = (gde >= zero_i) & (gde < rel_extent)
                                    sd = fx.min(fx.max(gde, zero_i), rel_extent - fx.Int32(1))
                                    bp[fx.Int32(e)] = ok.select(REL_PROJ[r_off + sd], fx.BFloat16(0.0))

                def _load_rp_sync():
                    # Guard overwrite of smem.s_rp from previous active chunk, load, then publish.
                    _wg_barrier()
                    _load_rp()
                    _wg_barrier()

                _scf_if_void(rp_active, _load_rp_sync)

                c_slot = c_base % kv_cap
                for it in range_constexpr(iters_per_chunk):
                    kp_off = fx.Int32(it * keys_per_iter) + half_id
                    kp = c_base + kp_off
                    if kp < c_end:
                        s_raw = c_slot + kp_off
                        slot = (s_raw < kv_cap).select(s_raw, s_raw - kv_cap)
                        kv_row = slot * KVH + kvh
                        kv_v = kv_row * fx.Int32(16) + lw
                        s_idx = kv_row * fx.Int32(4) + g_id
                        kv2 = _load_vec(kv_atom, 2, fx.Int32, kc_div, kv_v)
                        vv2 = _load_vec(kv_atom, 2, fx.Int32, vc_div, kv_v)
                        ks_f = KS[s_idx].to(fx.Float32)
                        vs_f = VS[s_idx].to(fx.Float32)

                        kw0 = kv2[0]; kw1 = kv2[1]
                        d0 = zero_f; d1 = zero_f; d2 = zero_f
                        for b in range_constexpr(4):
                            kf0 = _unpack_i8_f32(kw0, b)
                            d0 = d0 + q_r0[b] * kf0
                            d1 = d1 + q_r1[b] * kf0
                            d2 = d2 + q_r2[b] * kf0
                        for b in range_constexpr(4):
                            kf1 = _unpack_i8_f32(kw1, b)
                            d0 = d0 + q_r0[4 + b] * kf1
                            d1 = d1 + q_r1[4 + b] * kf1
                            d2 = d2 + q_r2[4 + b] * kf1

                        s0 = _half_warp_sum_f32(d0 * ks_f)
                        s1 = _half_warp_sum_f32(d1 * ks_f)
                        s2 = _half_warp_sum_f32(d2 * ks_f)

                        dist = q_pos - kp
                        d_ok = (dist >= zero_i) & (dist < rel_extent)
                        if rp_active & d_ok:
                            rc = dist - d_lo_al
                            rp_v = smem.s_rp.ptr[lw * fx.Int32(rp_cols) + rc].to(fx.Float32)
                            s0 = s0 + _half_warp_sum_f32(r_b0 * rp_v)
                            s1 = s1 + _half_warp_sum_f32(r_b1 * rp_v)
                            s2 = s2 + _half_warp_sum_f32(r_b2 * rp_v)

                        vw0 = vv2[0]; vw1 = vv2[1]
                        vf = fx.Vector.from_elements(
                            [
                                _unpack_i8_f32(vw0, 0), _unpack_i8_f32(vw0, 1),
                                _unpack_i8_f32(vw0, 2), _unpack_i8_f32(vw0, 3),
                                _unpack_i8_f32(vw1, 0), _unpack_i8_f32(vw1, 1),
                                _unpack_i8_f32(vw1, 2), _unpack_i8_f32(vw1, 3),
                            ],
                            fx.Float32,
                        )
                        nm0 = fx.max(cm0, s0)
                        a0 = (cl0 > zero_f).select(_fast_exp2(cm0 - nm0), zero_f)
                        p0 = _fast_exp2(s0 - nm0)
                        cl0 = cl0 * a0 + p0
                        co0 = co0 * a0 + vf * (p0 * vs_f)
                        cm0 = nm0

                        nm1 = fx.max(cm1, s1)
                        a1 = (cl1 > zero_f).select(_fast_exp2(cm1 - nm1), zero_f)
                        p1 = _fast_exp2(s1 - nm1)
                        cl1 = cl1 * a1 + p1
                        co1 = co1 * a1 + vf * (p1 * vs_f)
                        cm1 = nm1

                        nm2 = fx.max(cm2, s2)
                        a2 = (cl2 > zero_f).select(_fast_exp2(cm2 - nm2), zero_f)
                        p2 = _fast_exp2(s2 - nm2)
                        cl2 = cl2 * a2 + p2
                        co2 = co2 * a2 + vf * (p2 * vs_f)
                        cm2 = nm2

                scf.yield_([
                    cm0.ir_value(), cm1.ir_value(), cm2.ir_value(),
                    cl0.ir_value(), cl1.ir_value(), cl2.ir_value(),
                    co0.ir_value(), co1.ir_value(), co2.ir_value(),
                ])

            fm = (fx.Float32(loop_op.results[0]), fx.Float32(loop_op.results[1]), fx.Float32(loop_op.results[2]))
            fl = (fx.Float32(loop_op.results[3]), fx.Float32(loop_op.results[4]), fx.Float32(loop_op.results[5]))
            fo = (fx.Vector(loop_op.results[6]), fx.Vector(loop_op.results[7]), fx.Vector(loop_op.results[8]))

            pa_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * HQ_TOTAL * D, 1))
                ),
                fx.make_layout(4, 1),
            )
            pa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

            for h_i in range_constexpr(3):
                def _st_ml():
                    smem.s_m[half_id] = fm[h_i]
                    smem.s_l[half_id] = fl[h_i]
                _scf_if_void(lw == zero_i, _st_ml)
                ob = smem.s_o.ptr + half_id * fx.Int32(D) + lw * fx.Int32(8)
                oh = fo[h_i]
                for e in range_constexpr(8):
                    ob[fx.Int32(e)] = oh[e]
                _wg_barrier()

                def _merge_h():
                    gm = neg
                    for hi_w in range_constexpr(n_halves):
                        ls = smem.s_l[hi_w]
                        ms = smem.s_m[hi_w]
                        gm = fx.max(gm, (ls > zero_f).select(ms, neg))
                    gl = zero_f
                    c_base = lane * fx.Int32(4)
                    r0 = zero_f; r1 = zero_f; r2 = zero_f; r3 = zero_f
                    for hi_w in range_constexpr(n_halves):
                        ls = smem.s_l[hi_w]
                        ms = smem.s_m[hi_w]
                        w = (ls > zero_f).select(_fast_exp2(ms - gm), zero_f)
                        gl = gl + ls * w
                        ob_r = smem.s_o.ptr + fx.Int32(hi_w * D) + c_base
                        r0 = r0 + ob_r[0] * w
                        r1 = r1 + ob_r[1] * w
                        r2 = r2 + ob_r[2] * w
                        r3 = r3 + ob_r[3] * w
                    pidx_o = split_id * HQ_TOTAL + mh0 + fx.Int32(h_i)

                    def _write_ml():
                        PARTIAL_M[pidx_o] = gm
                        PARTIAL_L[pidx_o] = gl

                    _scf_if_void(lane == zero_i, _write_ml)
                    out_v = fx.Vector.from_elements([r0, r1, r2, r3], fx.Float32)
                    _store_vec(pa_atom, 4, fx.Float32, out_v, pa_div, pidx_o * fx.Int32(32) + lane)

                _scf_if_void(warp == zero_i, _merge_h)
                _wg_barrier()

    @flyc.jit
    def launch(
        Q: fx.Pointer, KC: fx.Pointer, VC: fx.Pointer,
        KS: fx.Pointer, VS: fx.Pointer,
        REL: fx.Pointer, REL_PROJ: fx.Pointer, POS: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32,
        scaling: fx.Float32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _decode_splitk_i8_kernel(
            Q, KC, VC, KS, VS, REL, REL_PROJ, POS, PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            M, NH, KVH, kv_cap, sliding_w, rel_extent, scaling, num_splits,
        ).launch(grid=(M * KVH, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        return (
            pb, pi, pi, ph, ph, pb, pb, pi, pf, pf, pf,
            fx.Int32(1), fx.Int32(24), fx.Int32(8),
            fx.Int32(1024), fx.Int32(1024), fx.Int32(1024),
            fx.Float32(0.0883883476), fx.Int32(16),
            fx.Stream(None),
        )

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3. Prefill BF16 WMMA SDPA reading INT8 (g32_fp16) ring cache + BF16 K_IN/V_IN
# ---------------------------------------------------------------------------

def make_inkling_sdpa_wmma_i8_launcher(
    dtype_str: str = "bf16",
    blk: int = 32,
    warps_per_cta: int = 6,
    block_size: int = 256,
    cache_mod: int = 1,
    double_lds: int = 1,
    fast_rp_only: bool = True,
):
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert warps_per_cta in (3, 6)
    assert block_size >= warps_per_cta * 32 and (block_size % 32) == 0 and block_size <= 256
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    D = 128
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    v_d_blk_v8 = 16 * 9
    v_buf_v8 = (n_k16 * 2) * v_d_blk_v8
    v_buf = v_buf_v8 * 8
    n_stages = 2 if double_lds else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    rp_span = 32 + blk
    rp_cols = rp_span + 8
    rp_chunks = rp_cols // 8
    rp_vecs = 16 * rp_chunks
    rp_c8_stride = 8 * 16 + 8
    rp_c8_stride_v8 = rp_c8_stride // 8
    rp_buf = rp_chunks * rp_c8_stride
    rp_buf_v8 = rp_buf // 8
    rp_lds_elems = rp_buf * n_stages
    rp_load_steps = (rp_vecs + block_size - 1) // block_size
    n_vecs = blk * 16
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16

    @fx.struct
    class InklingSdpaWmmaI8Shared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]
        rp_lds: fx.Array[elem_ty, rp_lds_elems, 16]
        meta: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel
    def _sdpa_wmma_i8_kernel(
        Q: fx.Pointer,            # BF16 [M, NH, 128]
        KC: fx.Pointer,           # INT8 [kv_cap, KVH, 128] (INT32 view)
        VC: fx.Pointer,           # INT8 [kv_cap, KVH, 128] (INT32 view)
        KS: fx.Pointer,           # FP16 [kv_cap, KVH, 4]
        VS: fx.Pointer,           # FP16 [kv_cap, KVH, 4]
        REL: fx.Pointer,          # BF16 [M, NH, 16]
        REL_PROJ: fx.Pointer,     # BF16 [16, rel_extent]
        SINKS: fx.Pointer,        # BF16 [M, NH]
        GATE: fx.Pointer,         # BF16 [M, NH*128]
        POS: fx.Pointer,          # INT32 [M]
        OUT: fx.Pointer,          # BF16 [M, NH*128]
        PARTIAL_ACC: fx.Pointer,  # FP32 [num_splits, M*NH, 128]
        PARTIAL_M: fx.Pointer,    # FP32 [num_splits, M*NH]
        PARTIAL_L: fx.Pointer,    # FP32 [num_splits, M*NH]
        K_IN: fx.Pointer,         # BF16 [M, KVH, 128]
        V_IN: fx.Pointer,         # BF16 [M, KVH, 128]
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32,
        scaling: fx.Float32, num_splits: fx.Int32, use_kv_in: fx.Int32,
    ):
        blk_x = fx.block_idx.x
        split_id = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)

        G = NH // KVH
        total_qg = M * G
        q_blks = (total_qg + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        hkv = blk_x % KVH
        q_blk = (q_blks - fx.Int32(1)) - (blk_x // KVH)
        HQ_TOTAL = M * NH

        w_active = warp < fx.Int32(warps_per_cta)
        w_safe = w_active.select(warp, fx.Int32(0))
        row_base = q_blk * fx.Int32(q_per_cta)
        row_idx = row_base + w_safe * fx.Int32(16) + lw
        q_in_bounds = w_active & (row_idx < total_qg)
        row_safe = q_in_bounds.select(row_idx, fx.Int32(0))
        q_m = row_safe // G
        q_h = hkv * G + (row_safe - q_m * G)
        q_pos = q_in_bounds.select(POS[q_m], fx.Int32(-1))
        q_valid = q_in_bounds & (q_pos >= fx.Int32(0))

        neg = fx.Float32(-1e30)
        zero_f = fx.Float32(0.0)
        zero_i = fx.Int32(0)

        smem = fx.SharedAllocator().allocate(InklingSdpaWmmaI8Shared).peek()

        def _calc_meta():
            m0 = row_base // G
            m_last = fx.min((row_base + fx.Int32(q_per_cta - 1)) // G, M - fx.Int32(1))
            lmin = fx.Int32(0x7FFFFFFF)
            lmax = fx.Int32(-1)
            for step in range_constexpr(2):
                mc = m0 + fx.Int32(step * 32) + lane
                if mc <= m_last:
                    pv = POS[mc]
                    if pv >= zero_i:
                        lmin = fx.min(lmin, pv)
                        lmax = fx.max(lmax, pv)
            gmin = _warp_min_i32(lmin)
            gmax = _warp_max_i32(lmax)
            def _store_meta():
                smem.meta[0] = gmin
                smem.meta[1] = gmax
                smem.meta[2] = (gmax >= zero_i).select(fx.Int32(1), zero_i)
            _scf_if_void(lane == zero_i, _store_meta)

        _scf_if_void(warp == zero_i, _calc_meta)
        _wg_barrier()

        q_min = smem.meta[0]
        q_max = smem.meta[1]
        any_valid = smem.meta[2] != zero_i

        if ~any_valid:
            if w_active:
                if num_splits > fx.Int32(1):
                    def _we0():
                        pidx_e = split_id * HQ_TOTAL + q_m * NH + q_h
                        PARTIAL_M[pidx_e] = neg
                        PARTIAL_L[pidx_e] = zero_f
                    _scf_if_void((lane < fx.Int32(16)) & q_in_bounds, _we0)
                elif q_in_bounds:
                    z8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32).to(elem_ty)
                    o_div = fx.logical_divide(
                        fx.rocdl.make_buffer_tensor(fx.make_view(OUT, fx.make_layout(HQ_TOTAL * D, 1))),
                        fx.make_layout(8, 1),
                    )
                    oa = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                    ob = (q_m * NH + q_h) * fx.Int32(16) + lg
                    for d16 in range_constexpr(8):
                        _store_vec(oa, 8, elem_ty, z8, o_div, ob + fx.Int32(d16 * 2))
        else:
            cta_lo = (sliding_w > zero_i).select(fx.max(zero_i, q_min - sliding_w + fx.Int32(1)), zero_i)
            cta_hi = q_max + fx.Int32(1)
            total_keys = fx.max(cta_hi - cta_lo, zero_i)
            total_tiles = (total_keys + fx.Int32(blk - 1)) // fx.Int32(blk)
            tiles_per_split = (total_tiles + num_splits - fx.Int32(1)) // num_splits
            t_begin = cta_lo + split_id * tiles_per_split * fx.Int32(blk)
            t_end = fx.min(cta_lo + (split_id + fx.Int32(1)) * tiles_per_split * fx.Int32(blk), cta_hi)

            if t_begin >= t_end:
                def _we1():
                    pidx_t = split_id * HQ_TOTAL + q_m * NH + q_h
                    PARTIAL_M[pidx_t] = neg
                    PARTIAL_L[pidx_t] = zero_f
                _scf_if_void(w_active & (num_splits > fx.Int32(1)) & (lane < fx.Int32(16)) & q_in_bounds, _we1)
            else:
                sk_div = fx.logical_divide(
                    fx.make_view(smem.k_lds.ptr, fx.make_layout(k_lds_elems, 1)), fx.make_layout(8, 1)
                )
                sv_div = fx.logical_divide(
                    fx.make_view(smem.v_lds.ptr, fx.make_layout(v_lds_elems, 1)), fx.make_layout(8, 1)
                )
                srp_div = fx.logical_divide(
                    fx.make_view(smem.rp_lds.ptr, fx.make_layout(rp_lds_elems, 1)), fx.make_layout(8, 1)
                )
                q_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(HQ_TOTAL * D, 1))),
                    fx.make_layout(8, 1),
                )
                kc_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(kv_cap * KVH * 32, 1))),
                    fx.make_layout(2, 1),
                )
                vc_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(kv_cap * KVH * 32, 1))),
                    fx.make_layout(2, 1),
                )
                kin_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(K_IN, fx.make_layout(M * KVH * D, 1))),
                    fx.make_layout(8, 1),
                )
                vin_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(V_IN, fx.make_layout(M * KVH * D, 1))),
                    fx.make_layout(8, 1),
                )
                rel_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(REL, fx.make_layout(HQ_TOTAL * 16, 1))),
                    fx.make_layout(8, 1),
                )
                rp_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(REL_PROJ, fx.make_layout(16 * rel_extent, 1))),
                    fx.make_layout(8, 1),
                )
                q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
                kv_bf16_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
                kv_i8_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(cache_mod), 32)
                rp_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(1), ebits)
                uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

                z_bf = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, elem_ty)
                q_regs = []
                q_vbase = (q_m * NH + q_h) * fx.Int32(16) + lg
                for d16 in range_constexpr(8):
                    qv = z_bf
                    if q_valid:
                        qv = _load_vec(q_atom, 8, elem_ty, q_div, q_vbase + fx.Int32(d16 * 2))
                    q_regs.append(qv)

                rel_lo = z_bf
                rel_hi = z_bf
                if q_valid:
                    r_vb = (q_m * NH + q_h) * fx.Int32(2)
                    rel_lo = _load_vec(q_atom, 8, elem_ty, rel_div, r_vb)
                    rel_hi = _load_vec(q_atom, 8, elem_ty, rel_div, r_vb + fx.Int32(1))

                log2e = fx.Float32(_LOG2E)
                scale_l2 = scaling * log2e
                rel_al8 = (rel_extent & fx.Int32(7)) == zero_i
                cta_rp_fits = (q_max - q_min + fx.Int32(blk - 1)) < fx.Int32(rp_span)

                z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
                o_cur = [z_f for _ in range_constexpr(8)]
                is_split = num_splits > fx.Int32(1)
                s_val = q_valid.select(SINKS[q_m * NH + q_h].to(fx.Float32) * log2e, neg)
                m_old = is_split.select(neg, s_val)
                l_old = is_split.select(zero_f, q_valid.select(fx.Float32(1.0), zero_f))

                q_lo = (sliding_w > zero_i).select(fx.max(zero_i, q_pos - sliding_w + fx.Int32(1)), zero_i)
                q_hi = q_pos + fx.Int32(1)
                last_vc = fx.max(t_end - fx.Int32(1), zero_i)

                k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
                v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
                rp_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(rp_load_steps)]

                use_kin = use_kv_in != zero_i
                chunk_p0 = use_kin.select(POS[zero_i], zero_i)

                def _issue_kv(base_row, kr, vr):
                    all_cache = (~use_kin) | ((base_row + fx.Int32(blk)) <= chunk_p0)
                    all_in = use_kin & (base_row >= chunk_p0)
                    if all_in:
                        for st in range_constexpr(load_steps):
                            vid = fx.Int32(st * block_size) + tid
                            if vid < fx.Int32(n_vecs):
                                tk = _shrui_i32(vid, 4)
                                c8 = vid & fx.Int32(15)
                                raw = base_row + tk
                                kv_r = (raw < t_end).select(raw, last_vc)
                                in_r = kv_r - chunk_p0
                                src = (in_r * KVH + hkv) * fx.Int32(16) + c8
                                fx.copy(kv_bf16_atom, fx.slice(kin_div, (None, src)), kr[st])
                                fx.copy(kv_bf16_atom, fx.slice(vin_div, (None, src)), vr[st])
                    elif all_cache:
                        base_slot = base_row % kv_cap
                        for st in range_constexpr(load_steps):
                            vid = fx.Int32(st * block_size) + tid
                            if vid < fx.Int32(n_vecs):
                                tk = _shrui_i32(vid, 4)
                                c8 = vid & fx.Int32(15)
                                raw = base_row + tk
                                tk_c = (raw < t_end).select(tk, last_vc - base_row)
                                s_raw = base_slot + tk_c
                                slot = (s_raw < kv_cap).select(s_raw, s_raw - kv_cap)
                                kv_row = slot * KVH + hkv
                                src = kv_row * fx.Int32(16) + c8
                                s_idx = kv_row * fx.Int32(4) + _shrui_i32(c8, 2)
                                kw = _load_vec(kv_i8_atom, 2, fx.Int32, kc_div, src)
                                vw = _load_vec(kv_i8_atom, 2, fx.Int32, vc_div, src)
                                ks_f = KS[s_idx].to(fx.Float32)
                                vs_f = VS[s_idx].to(fx.Float32)
                                fx.memref_store_vec(_dequant_8_i8_to_bf16(kw[0], kw[1], ks_f), kr[st])
                                fx.memref_store_vec(_dequant_8_i8_to_bf16(vw[0], vw[1], vs_f), vr[st])
                    else:
                        base_slot = base_row % kv_cap
                        for st in range_constexpr(load_steps):
                            vid = fx.Int32(st * block_size) + tid
                            if vid < fx.Int32(n_vecs):
                                tk = _shrui_i32(vid, 4)
                                c8 = vid & fx.Int32(15)
                                raw = base_row + tk
                                kv_r = (raw < t_end).select(raw, last_vc)
                                if kv_r >= chunk_p0:
                                    in_r = kv_r - chunk_p0
                                    src = (in_r * KVH + hkv) * fx.Int32(16) + c8
                                    fx.copy(kv_bf16_atom, fx.slice(kin_div, (None, src)), kr[st])
                                    fx.copy(kv_bf16_atom, fx.slice(vin_div, (None, src)), vr[st])
                                else:
                                    s_raw = base_slot + (kv_r - base_row)
                                    slot = (s_raw < kv_cap).select(s_raw, s_raw - kv_cap)
                                    kv_row = slot * KVH + hkv
                                    src = kv_row * fx.Int32(16) + c8
                                    s_idx = kv_row * fx.Int32(4) + _shrui_i32(c8, 2)
                                    kw = _load_vec(kv_i8_atom, 2, fx.Int32, kc_div, src)
                                    vw = _load_vec(kv_i8_atom, 2, fx.Int32, vc_div, src)
                                    ks_f = KS[s_idx].to(fx.Float32)
                                    vs_f = VS[s_idx].to(fx.Float32)
                                    fx.memref_store_vec(_dequant_8_i8_to_bf16(kw[0], kw[1], ks_f), kr[st])
                                    fx.memref_store_vec(_dequant_8_i8_to_bf16(vw[0], vw[1], vs_f), vr[st])

                def _store_kv(kr, vr, stage):
                    k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                    v_off = stage * fx.Int32(v_buf) if const_expr(n_stages == 2) else zero_i
                    for st in range_constexpr(load_steps):
                        vid = fx.Int32(st * block_size) + tid
                        if vid < fx.Int32(n_vecs):
                            tk = _shrui_i32(vid, 4)
                            c8 = vid & fx.Int32(15)
                            fx.copy(uni128, kr[st], fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                            tk_grp = _shrui_i32(tk, 3)
                            k_in_8 = tk & fx.Int32(7)
                            vv = fx.memref_load_vec(vr[st])
                            bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(v_d_blk_v8) + c8 * fx.Int32(9)) * fx.Int32(8) + k_in_8
                            for e in range_constexpr(8):
                                bp[fx.Int32(e * 8)] = vv[e]

                def _load_store_rp(base_row, stage):
                    d_min = q_min - (fx.min(base_row + fx.Int32(blk), t_end) - fx.Int32(1))
                    d_max = q_max - base_row
                    rp_active = cta_rp_fits & (d_max >= zero_i) & (d_min < rel_extent)

                    def _do():
                        d_lo_al = d_min & fx.Int32(-8)
                        rp_fast = rel_al8 & (d_lo_al >= zero_i) & ((d_lo_al + fx.Int32(rp_cols)) <= rel_extent)
                        rp_off = stage * fx.Int32(rp_buf) if const_expr(n_stages == 2) else zero_i
                        for st in range_constexpr(rp_load_steps):
                            vid = fx.Int32(st * block_size) + tid
                            if vid < fx.Int32(rp_vecs):
                                r = vid // fx.Int32(rp_chunks)
                                c8 = vid - r * fx.Int32(rp_chunks)
                                gd = d_lo_al + c8 * fx.Int32(8)
                                if rp_fast:
                                    fx.copy(rp_atom, fx.slice(rp_div, (None, (r * rel_extent + gd) >> fx.Int32(3))), rp_regs[st])
                                    rv = fx.memref_load_vec(rp_regs[st])
                                    dst_b = smem.rp_lds.ptr + rp_off + c8 * fx.Int32(rp_c8_stride) + r
                                    for e in range_constexpr(8):
                                        dst_b[fx.Int32(e * 16)] = rv[e]
                                else:
                                    dst_b = smem.rp_lds.ptr + rp_off + c8 * fx.Int32(rp_c8_stride) + r
                                    r_off = r * rel_extent
                                    for e in range_constexpr(8):
                                        gde = gd + fx.Int32(e)
                                        ok = (gde >= zero_i) & (gde < rel_extent)
                                        sd = fx.min(fx.max(gde, zero_i), rel_extent - fx.Int32(1))
                                        dst_b[fx.Int32(e * 16)] = ok.select(REL_PROJ[r_off + sd], fx.BFloat16(0.0))

                    _scf_if_void(rp_active, _do)

                def _run_blk(blk_base, m_in, l_in, o_in, stage, rp_fits_arg):
                    oc = [o_in[i] for i in range_constexpr(8)]
                    m_out = m_in
                    l_out = l_in
                    if w_active:
                        k_off = stage * fx.Int32(k_buf_v8) if const_expr(n_stages == 2) else zero_i
                        v_off_v8 = stage * fx.Int32(v_buf_v8) if const_expr(n_stages == 2) else zero_i
                        rp_off_v8 = stage * fx.Int32(rp_buf_v8) if const_expr(n_stages == 2) else zero_i
                        fx.rocdl.sched_barrier(0)
                        sacc = [z_f for _ in range_constexpr(n_k16)]
                        for d16 in range_constexpr(8):
                            qv = q_regs[d16]
                            c_off = fx.Int32(d16 * 2) + lg
                            for t in range_constexpr(n_k16):
                                kv = _load_vec(uni128, 8, elem_ty, sk_div, k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
                                sacc[t] = _wmma_bf16(kv, qv, sacc[t])
                        fx.rocdl.sched_barrier(0)

                        d_min_t = q_min - (fx.min(blk_base + fx.Int32(blk), t_end) - fx.Int32(1))
                        d_max_t = q_max - blk_base
                        d_lo_al = d_min_t & fx.Int32(-8)
                        rp_has = (d_max_t >= zero_i) & (d_min_t < rel_extent)
                        res_types = [sacc[t].ir_value().type for t in range_constexpr(n_k16)]
                        rp_if = scf.IfOp(rp_has.ir_value(), res_types, has_else=True)
                        with ir.InsertionPoint(rp_if.then_block):
                            if const_expr(fast_rp_only):
                                y_fast = []
                                for t in range_constexpr(n_k16):
                                    vs_f = []
                                    kp_t = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8)
                                    for e in range_constexpr(8):
                                        dist = q_pos - (kp_t + fx.Int32(e))
                                        doff = fx.min(fx.max(dist - d_lo_al, zero_i), fx.Int32(rp_cols - 1))
                                        rc_v8 = rp_off_v8 + _shrui_i32(doff, 3) * fx.Int32(rp_c8_stride_v8) + (doff & fx.Int32(7)) * fx.Int32(2)
                                        rpl = _load_vec(uni128, 8, elem_ty, srp_div, rc_v8)
                                        rph = _load_vec(uni128, 8, elem_ty, srp_div, rc_v8 + fx.Int32(1))
                                        bias = _dot16_bf16_fdot2(rel_lo, rel_hi, rpl, rph) * log2e
                                        vs_f.append(sacc[t][e] * scale_l2 + bias)
                                    y_fast.append(fx.Vector.from_elements(vs_f, fx.Float32).ir_value())
                                scf.yield_(y_fast)
                            else:
                                fit_if = scf.IfOp(rp_fits_arg.ir_value(), res_types, has_else=True)
                                with ir.InsertionPoint(fit_if.then_block):
                                    y_fast = []
                                    for t in range_constexpr(n_k16):
                                        vs_f = []
                                        kp_t = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8)
                                        for e in range_constexpr(8):
                                            dist = q_pos - (kp_t + fx.Int32(e))
                                            doff = fx.min(fx.max(dist - d_lo_al, zero_i), fx.Int32(rp_cols - 1))
                                            rc_v8 = rp_off_v8 + _shrui_i32(doff, 3) * fx.Int32(rp_c8_stride_v8) + (doff & fx.Int32(7)) * fx.Int32(2)
                                            rpl = _load_vec(uni128, 8, elem_ty, srp_div, rc_v8)
                                            rph = _load_vec(uni128, 8, elem_ty, srp_div, rc_v8 + fx.Int32(1))
                                            bias = _dot16_bf16_fdot2(rel_lo, rel_hi, rpl, rph) * log2e
                                            vs_f.append(sacc[t][e] * scale_l2 + bias)
                                        y_fast.append(fx.Vector.from_elements(vs_f, fx.Float32).ir_value())
                                    scf.yield_(y_fast)
                                with ir.InsertionPoint(fit_if.else_block):
                                    rel_base_s = (q_m * NH + q_h) * fx.Int32(16)
                                    idx_ty_s = ir.IndexType.get()
                                    i32_ty_s = ir.IntegerType.get_signless(32)
                                    z_i_s = fx.Int32(0)
                                    z_f_s = fx.Float32(0.0)
                                    y_slow = []
                                    for t in range_constexpr(n_k16):
                                        vs_s = []
                                        kp_t = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8)
                                        for e in range_constexpr(8):
                                            dist = q_pos - (kp_t + fx.Int32(e))
                                            d_in = q_valid & (dist >= z_i_s) & (dist < rel_extent)
                                            sd = fx.min(fx.max(dist, z_i_s), rel_extent - fx.Int32(1))
                                            rloop = scf.ForOp(
                                                arith.index_cast(idx_ty_s, z_i_s.ir_value()),
                                                arith.index_cast(idx_ty_s, fx.Int32(16).ir_value()),
                                                arith.index_cast(idx_ty_s, fx.Int32(1).ir_value()),
                                                [z_f_s.ir_value()],
                                            )
                                            with ir.InsertionPoint(rloop.body):
                                                ri = fx.Int32(arith.index_cast(i32_ty_s, rloop.induction_variable))
                                                ba = fx.Float32(rloop.inner_iter_args[0])
                                                rv_s = REL[rel_base_s + ri].to(fx.Float32)
                                                pv_s = REL_PROJ[ri * rel_extent + sd].to(fx.Float32)
                                                scf.yield_([(ba + rv_s * pv_s).ir_value()])
                                            b_acc = fx.Float32(rloop.results[0])
                                            vs_s.append(sacc[t][e] * scale_l2 + d_in.select(b_acc * log2e, z_f_s))
                                        y_slow.append(fx.Vector.from_elements(vs_s, fx.Float32).ir_value())
                                    scf.yield_(y_slow)
                                scf.yield_([fit_if.results[t] for t in range_constexpr(n_k16)])
                        with ir.InsertionPoint(rp_if.else_block):
                            y_none = [
                                fx.Vector.from_elements([sacc[t][e] * scale_l2 for e in range_constexpr(8)], fx.Float32).ir_value()
                                for t in range_constexpr(n_k16)
                            ]
                            scf.yield_(y_none)
                        sacc_b = [fx.Vector(rp_if.results[t]) for t in range_constexpr(n_k16)]

                        is_interior = (
                            q_valid
                            & (blk_base >= q_lo)
                            & ((blk_base + fx.Int32(blk)) <= q_hi)
                            & ((blk_base + fx.Int32(blk)) <= t_end)
                        )
                        lmax = neg
                        if is_interior:
                            for t in range_constexpr(n_k16):
                                vs = []
                                for e in range_constexpr(8):
                                    v = sacc_b[t][e]
                                    vs.append(v)
                                    lmax = fx.max(lmax, v)
                                sacc[t] = fx.Vector.from_elements(vs, fx.Float32)
                        else:
                            for t in range_constexpr(n_k16):
                                vs = []
                                kp_t = blk_base + fx.Int32(t * 16) + lg * fx.Int32(8)
                                for e in range_constexpr(8):
                                    kp = kp_t + fx.Int32(e)
                                    ok = q_valid & (kp >= q_lo) & (kp < q_hi) & (kp < t_end)
                                    v = ok.select(sacc_b[t][e], neg)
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
                            d_ld = d_ch + _shrui_i32(d_ch, 3)
                            acc_d = oc[d16]
                            for t in range_constexpr(n_k16):
                                v_grp = fx.Int32(t * 2) + lg
                                vv = _load_vec(uni128, 8, elem_ty, sv_div, v_off_v8 + v_grp * fx.Int32(v_d_blk_v8) + d_ld)
                                acc_d = _wmma_bf16(p_arr[t], vv, acc_d)
                            oc[d16] = acc_d
                        fx.rocdl.sched_barrier(0)

                        p_sum_tot = p_sum + fx.shuffle_xor(p_sum, 16, width=32)
                        l_out = blk_valid.select(l_in * alpha + p_sum_tot, l_in)
                        m_out = m_eff
                    return m_out, l_out, oc

                _issue_kv(t_begin, k_regs, v_regs)
                _store_kv(k_regs, v_regs, zero_i)
                _load_store_rp(t_begin, zero_i)
                _wg_barrier()

                tk_c = fx.Int32(blk)
                idx_ty = ir.IndexType.get()
                i32_ty = ir.IntegerType.get_signless(32)
                iter_args = [m_old.ir_value(), l_old.ir_value(), zero_i.ir_value()] + [o_cur[i].ir_value() for i in range_constexpr(8)]
                loop_op = scf.ForOp(
                    arith.index_cast(idx_ty, t_begin.ir_value()),
                    arith.index_cast(idx_ty, t_end.ir_value()),
                    arith.index_cast(idx_ty, tk_c.ir_value()),
                    iter_args,
                )
                with ir.InsertionPoint(loop_op.body):
                    t_base = fx.Int32(arith.index_cast(i32_ty, loop_op.induction_variable))
                    cm = fx.Float32(loop_op.inner_iter_args[0])
                    cl = fx.Float32(loop_op.inner_iter_args[1])
                    st_idx = fx.Int32(loop_op.inner_iter_args[2])
                    co = [fx.Vector(loop_op.inner_iter_args[3 + i]) for i in range_constexpr(8)]

                    t_next = t_base + tk_c
                    has_next = t_next < t_end
                    if const_expr(n_stages == 2):
                        if has_next:
                            _issue_kv(t_next, k_regs, v_regs)
                        cur_s = st_idx & fx.Int32(1)
                        nxt_s = (st_idx + fx.Int32(1)) & fx.Int32(1)
                        cm, cl, co = _run_blk(t_base, cm, cl, co, cur_s, cta_rp_fits)
                        if has_next:
                            _store_kv(k_regs, v_regs, nxt_s)
                            _load_store_rp(t_next, nxt_s)
                            _wg_barrier()
                    else:
                        cm, cl, co = _run_blk(t_base, cm, cl, co, zero_i, cta_rp_fits)
                        if has_next:
                            _wg_barrier()
                            _issue_kv(t_next, k_regs, v_regs)
                            _store_kv(k_regs, v_regs, zero_i)
                            _load_store_rp(t_next, zero_i)
                            _wg_barrier()
                    scf.yield_([cm.ir_value(), cl.ir_value(), (st_idx + fx.Int32(1)).ir_value()] + [co[i].ir_value() for i in range_constexpr(8)])

                m_fin = fx.Float32(loop_op.results[0])
                l_fin = fx.Float32(loop_op.results[1])
                o_fin = [fx.Vector(loop_op.results[3 + i]) for i in range_constexpr(8)]

                if w_active:
                    if num_splits > fx.Int32(1):
                        def _wo_ml():
                            pidx_o = split_id * HQ_TOTAL + q_m * NH + q_h
                            PARTIAL_M[pidx_o] = q_valid.select(m_fin, neg)
                            PARTIAL_L[pidx_o] = q_valid.select(l_fin, zero_f)
                        _scf_if_void((lane < fx.Int32(16)) & q_in_bounds, _wo_ml)
                        for e in range_constexpr(8):
                            r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                            if r_e < total_qg:
                                m_e = r_e // G
                                h_e = hkv * G + (r_e - m_e * G)
                                bp = PARTIAL_ACC + (split_id * HQ_TOTAL + m_e * NH + h_e) * fx.Int32(D) + lw
                                for d16 in range_constexpr(8):
                                    bp[fx.Int32(d16 * 16)] = o_fin[d16][e]
                    else:
                        inv_l = (l_fin > zero_f).select(fx.Float32(1.0) / l_fin, zero_f)
                        ilv = [fx.shuffle_idx(inv_l, lg * fx.Int32(8) + fx.Int32(e), width=32) for e in range_constexpr(8)]
                        for e in range_constexpr(8):
                            r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                            if r_e < total_qg:
                                m_e = r_e // G
                                h_e = hkv * G + (r_e - m_e * G)
                                row_off = (m_e * NH + h_e) * fx.Int32(D) + lw
                                ok_e = POS[m_e] >= zero_i
                                il = ok_e.select(ilv[e], zero_f)
                                bo = OUT + row_off
                                bg = GATE + row_off
                                for d16 in range_constexpr(8):
                                    gv = _sigmoid_f32(bg[fx.Int32(d16 * 16)].to(fx.Float32))
                                    bo[fx.Int32(d16 * 16)] = (o_fin[d16][e] * il * gv).to(elem_ty)

    @flyc.jit
    def launch(
        Q: fx.Pointer, KC: fx.Pointer, VC: fx.Pointer,
        KS: fx.Pointer, VS: fx.Pointer,
        REL: fx.Pointer, REL_PROJ: fx.Pointer, SINKS: fx.Pointer, GATE: fx.Pointer,
        POS: fx.Pointer, OUT: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        K_IN: fx.Pointer, V_IN: fx.Pointer,
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32,
        scaling: fx.Float32, num_splits: fx.Int32, use_kv_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        G = NH // KVH
        q_blks = (M * G + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        _sdpa_wmma_i8_kernel(
            Q, KC, VC, KS, VS, REL, REL_PROJ, SINKS, GATE, POS, OUT,
            PARTIAL_ACC, PARTIAL_M, PARTIAL_L, K_IN, V_IN,
            M, NH, KVH, kv_cap, sliding_w, rel_extent, scaling, num_splits, use_kv_in,
        ).launch(grid=(q_blks * KVH, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        return (
            pb, pi, pi, ph, ph, pb, pb, pb, pb, pi, pb, pf, pf, pf, pb, pb,
            fx.Int32(1024), fx.Int32(24), fx.Int32(8),
            fx.Int32(1024), fx.Int32(1024), fx.Int32(1024),
            fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(1),
            fx.Stream(None),
        )

    return launch, sample_args
