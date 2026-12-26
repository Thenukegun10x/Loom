"""Fast Inkling-2-Mini GQA SDPA kernels for AMD gfx1201 (wave32).

Replaces the 1-warp-per-(m,h) scalar `flydsl_inkling_sdpa_bf16` fallback with:
  1. `make_inkling_sdpa_decode_splitk_launcher` (M < 16):
     GQA=3 head-group packed Split-K decode using dual-key half-waves,
     128-bit non-temporal KV loads (1.0x KV traffic instead of 3.0x),
     native RDNA4 v_dot2_f32_bf16, and 16B-aligned coalesced REL_PROJ tiles
     in LDS. Writes FP32 partials [num_splits, M*NH, 128] (log2 max units).
  2. `make_inkling_sdpa_wmma_launcher` (M >= 16):
     FlashAttention-2 style BF16 WMMA (S^T = K @ Q^T, O^T += V^T @ P) adapted
     from Zaya's verified gfx1201 layout, with dynamic REL_PROJ bias via
     transposed LDS tile + v_dot2_f32_bf16, causal/sliding tile skipping,
     safe POS[m] < 0 tail handling, direct sink+gate fused BF16 output when
     num_splits == 1, and FP32 partials when num_splits > 1.
  3. `make_inkling_sdpa_combine_launcher`:
     8-warp vectorized Split-K combine that initializes online softmax with
     SINKS * log2(e), l = 1.0, merges partials, fuses sigmoid(GATE), and
     writes BF16 OUT (also zeroes rows with POS[m] < 0).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath, rocdl, scf

from linear_i4_w4a8 import _LOG2E, _shrui_i32

_FMF_FAST = (
    arith.FastMathFlags.afn
    | arith.FastMathFlags.nnan
    | arith.FastMathFlags.ninf
    | arith.FastMathFlags.nsz
    | arith.FastMathFlags.contract
    | arith.FastMathFlags.reassoc
)


def _fast_exp2(x: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.exp2(x.ir_value(), fastmath=_FMF_FAST))


def _sigmoid_f32(x: fx.Float32) -> fx.Float32:
    cx = fx.max(fx.min(x, fx.Float32(40.0)), fx.Float32(-40.0))
    return fx.Float32(1.0) / (fx.Float32(1.0) + _fast_exp2(cx * fx.Float32(-_LOG2E)))


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _scf_if_void(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _dot8_bf16_fdot2(a_vec8, b_vec8, acc_f32):
    f32_ir = ir.F32Type.get()
    cur = acc_f32.ir_value() if hasattr(acc_f32, "ir_value") else acc_f32
    for pair in range_constexpr(4):
        a2 = fx.Vector.from_elements([a_vec8[pair * 2], a_vec8[pair * 2 + 1]], fx.BFloat16)
        b2 = fx.Vector.from_elements([b_vec8[pair * 2], b_vec8[pair * 2 + 1]], fx.BFloat16)
        cur = rocdl.fdot2_f32_bf16(f32_ir, a2.ir_value(), b2.ir_value(), cur, clamp=False).result
    return fx.Float32(cur)


def _dot16_bf16_fdot2(a_lo, a_hi, b_lo, b_hi):
    acc = _dot8_bf16_fdot2(a_lo, b_lo, fx.Float32(0.0))
    return _dot8_bf16_fdot2(a_hi, b_hi, acc)


def _half_warp_sum_f32(val: fx.Float32) -> fx.Float32:
    x = val
    for off in (8, 4, 2, 1):
        x = x + fx.shuffle_xor(x, off, width=32)
    return x


def _warp_min_i32(val: fx.Int32) -> fx.Int32:
    x = val
    for off in (16, 8, 4, 2, 1):
        x = fx.min(x, fx.shuffle_xor(x, off, width=32))
    return x


def _warp_max_i32(val: fx.Int32) -> fx.Int32:
    x = val
    for off in (16, 8, 4, 2, 1):
        x = fx.max(x, fx.shuffle_xor(x, off, width=32))
    return x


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


# ---------------------------------------------------------------------------
# 1. Decode Split-K (GQA=3 packed, dual-key half-wave, D=128, d_rel=16)
#    Outputs FP32 partials [num_splits, M*NH, 128] (log2 max units).
# ---------------------------------------------------------------------------

def make_inkling_sdpa_decode_splitk_launcher(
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
    rp_cols = chunk_k + 8  # 16B-aligned global window covers arbitrary d_lo % 8
    assert (rp_cols % 8) == 0
    rp_chunks = rp_cols // 8
    rp_vecs = 16 * rp_cols // 8  # 80 for chunk_k=32
    block_size = num_warps * 32
    rp_load_steps = (rp_vecs + block_size - 1) // block_size
    n_halves = num_warps * 2
    D = 128
    elem_ty = fx.BFloat16
    ebits = 16

    @fx.struct
    class DecodeSdpaShared:
        s_rp: fx.Array[elem_ty, 16 * rp_cols, 16]
        s_m: fx.Array[fx.Float32, n_halves, 16]
        s_l: fx.Array[fx.Float32, n_halves, 16]
        s_o: fx.Array[fx.Float32, n_halves * D, 16]

    @flyc.kernel
    def _decode_splitk_kernel(
        Q: fx.Pointer,            # BF16 [M, NH, 128]
        KC: fx.Pointer,           # BF16 [kv_cap, KVH, 128]
        VC: fx.Pointer,           # BF16 [kv_cap, KVH, 128]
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
        sub_k = _shrui_i32(lane, 4)   # 0 or 1
        lw = lane & fx.Int32(15)      # 0..15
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
            smem = fx.SharedAllocator().allocate(DecodeSdpaShared).peek()
            srp_div = fx.logical_divide(
                fx.make_view(smem.s_rp.ptr, fx.make_layout(16 * rp_cols, 1)), fx.make_layout(8, 1)
            )
            q_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(HQ_TOTAL * D, 1))),
                fx.make_layout(8, 1),
            )
            kc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(kv_cap * KVH * D, 1))),
                fx.make_layout(8, 1),
            )
            vc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(kv_cap * KVH * D, 1))),
                fx.make_layout(8, 1),
            )
            rp_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(REL_PROJ, fx.make_layout(16 * rel_extent, 1))),
                fx.make_layout(8, 1),
            )
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
            rp_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(1), ebits)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            mh0 = m * NH + h0
            q_r0 = _load_vec(q_atom, 8, elem_ty, q_div, mh0 * fx.Int32(16) + lw)
            q_r1 = _load_vec(q_atom, 8, elem_ty, q_div, (mh0 + fx.Int32(1)) * fx.Int32(16) + lw)
            q_r2 = _load_vec(q_atom, 8, elem_ty, q_div, (mh0 + fx.Int32(2)) * fx.Int32(16) + lw)

            r_b0 = REL[mh0 * fx.Int32(16) + lw].to(fx.Float32)
            r_b1 = REL[(mh0 + fx.Int32(1)) * fx.Int32(16) + lw].to(fx.Float32)
            r_b2 = REL[(mh0 + fx.Int32(2)) * fx.Int32(16) + lw].to(fx.Float32)

            log2e = fx.Float32(_LOG2E)
            scale_l2 = scaling * log2e
            r_b0 = r_b0 * log2e
            r_b1 = r_b1 * log2e
            r_b2 = r_b2 * log2e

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

                _scf_if_void(rp_active, _load_rp)
                _wg_barrier()

                for it in range_constexpr(iters_per_chunk):
                    kp = c_base + fx.Int32(it * keys_per_iter) + half_id
                    if kp < c_end:
                        slot = kp % kv_cap
                        kv_v8 = (slot * KVH + kvh) * fx.Int32(16) + lw
                        kv = _load_vec(kv_atom, 8, elem_ty, kc_div, kv_v8)
                        vv = _load_vec(kv_atom, 8, elem_ty, vc_div, kv_v8)
                        s0 = _half_warp_sum_f32(_dot8_bf16_fdot2(q_r0, kv, zero_f)) * scale_l2
                        s1 = _half_warp_sum_f32(_dot8_bf16_fdot2(q_r1, kv, zero_f)) * scale_l2
                        s2 = _half_warp_sum_f32(_dot8_bf16_fdot2(q_r2, kv, zero_f)) * scale_l2

                        dist = q_pos - kp
                        d_ok = (dist >= zero_i) & (dist < rel_extent)
                        if rp_active & d_ok:
                            rc = dist - d_lo_al
                            rp_v = smem.s_rp.ptr[lw * fx.Int32(rp_cols) + rc].to(fx.Float32)
                            s0 = s0 + _half_warp_sum_f32(r_b0 * rp_v)
                            s1 = s1 + _half_warp_sum_f32(r_b1 * rp_v)
                            s2 = s2 + _half_warp_sum_f32(r_b2 * rp_v)

                        vf = vv.to(fx.Float32)
                        nm0 = fx.max(cm0, s0)
                        a0 = (cl0 > zero_f).select(_fast_exp2(cm0 - nm0), zero_f)
                        p0 = _fast_exp2(s0 - nm0)
                        cl0 = cl0 * a0 + p0
                        co0 = co0 * a0 + vf * p0
                        cm0 = nm0

                        nm1 = fx.max(cm1, s1)
                        a1 = (cl1 > zero_f).select(_fast_exp2(cm1 - nm1), zero_f)
                        p1 = _fast_exp2(s1 - nm1)
                        cl1 = cl1 * a1 + p1
                        co1 = co1 * a1 + vf * p1
                        cm1 = nm1

                        nm2 = fx.max(cm2, s2)
                        a2 = (cl2 > zero_f).select(_fast_exp2(cm2 - nm2), zero_f)
                        p2 = _fast_exp2(s2 - nm2)
                        cl2 = cl2 * a2 + p2
                        co2 = co2 * a2 + vf * p2
                        cm2 = nm2

                _wg_barrier()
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

            # Merge the n_halves half-waves per head h in 0..2 using 4 KB shared buffer.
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
        REL: fx.Pointer, REL_PROJ: fx.Pointer, POS: fx.Pointer,
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        M: fx.Int32, NH: fx.Int32, KVH: fx.Int32,
        kv_cap: fx.Int32, sliding_w: fx.Int32, rel_extent: fx.Int32,
        scaling: fx.Float32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _decode_splitk_kernel(
            Q, KC, VC, REL, REL_PROJ, POS, PARTIAL_ACC, PARTIAL_M, PARTIAL_L,
            M, NH, KVH, kv_cap, sliding_w, rel_extent, scaling, num_splits,
        ).launch(grid=(M * KVH, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pb, pb, pb, pb, pi, pf, pf, pf,
            fx.Int32(1), fx.Int32(24), fx.Int32(8),
            fx.Int32(1024), fx.Int32(1024), fx.Int32(1024),
            fx.Float32(0.0883883476), fx.Int32(16),
            fx.Stream(None),
        )

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2. Prefill BF16 WMMA SDPA (S^T = K @ Q^T, O^T += V^T @ P, D=128, d_rel=16)
#    Supports GQA=3 packing, sliding/causal masking, dynamic REL_PROJ bias
#    via transposed LDS tile + v_dot2_f32_bf16, direct sink+gate output when
#    num_splits == 1, and FP32 partials when num_splits > 1.
# ---------------------------------------------------------------------------

def make_inkling_sdpa_wmma_launcher(
    dtype_str: str = "bf16",
    blk: int = 32,
    warps_per_cta: int = 6,
    block_size: int = 256,
    cache_mod: int = 1,
    double_lds: int = 1,
    fast_rp_only: bool = False,
):
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert warps_per_cta in (3, 6)
    assert block_size >= warps_per_cta * 32 and (block_size % 32) == 0 and block_size <= 256
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16  # 48 (16 tok * 3) or 96 (32 tok * 3)
    D = 128
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    # Pad each 8-row d-group in v_lds by +8 BF16 (16 B = 4 banks) so c8=0..15 scalar
    # transpose stores drop from 16-way to 2-way LDS bank conflicts while staying 16B-aligned.
    v_d_blk_v8 = 16 * 9  # 16 groups of (8 data + 1 pad) v8 = 144 v8 per tk_grp
    v_buf_v8 = (n_k16 * 2) * v_d_blk_v8
    v_buf = v_buf_v8 * 8
    n_stages = 2 if double_lds else 1
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    # Max dist span in CTA: (q_toks - 1) + (blk - 1) + 1 <= 32 + blk; round d_lo to 8 -> +8
    rp_span = 32 + blk  # 48 for blk=16, 64 for blk=32
    rp_cols = rp_span + 8  # 56 for blk=16, 72 for blk=32
    rp_chunks = rp_cols // 8  # 7 for blk=16, 9 for blk=32
    rp_vecs = 16 * rp_chunks  # 112 for blk=16, 144 for blk=32
    # Pad each c8 group by +8 BF16 (16 B = 4 banks) so c8=0..8 scalar transpose stores
    # rotate across banks instead of hitting a 9-way conflict on 0 mod 32 banks.
    rp_c8_stride = 8 * 16 + 8  # 136 BF16 = 17 v8 per c8 group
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
    class InklingSdpaWmmaShared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]
        rp_lds: fx.Array[elem_ty, rp_lds_elems, 16]
        meta: fx.Array[fx.Int32, 4, 16]  # [q_min, q_max, any_valid, 0]

    @flyc.kernel
    def _sdpa_wmma_kernel(
        Q: fx.Pointer,            # BF16 [M, NH, 128]
        KC: fx.Pointer,           # BF16 [kv_cap, KVH, 128]
        VC: fx.Pointer,           # BF16 [kv_cap, KVH, 128]
        REL: fx.Pointer,          # BF16 [M, NH, 16]
        REL_PROJ: fx.Pointer,     # BF16 [16, rel_extent]
        SINKS: fx.Pointer,        # BF16 [M, NH]
        GATE: fx.Pointer,         # BF16 [M, NH*128]
        POS: fx.Pointer,          # INT32 [M]
        OUT: fx.Pointer,          # BF16 [M, NH*128]
        PARTIAL_ACC: fx.Pointer,  # FP32 [num_splits, M*NH, 128]
        PARTIAL_M: fx.Pointer,    # FP32 [num_splits, M*NH]
        PARTIAL_L: fx.Pointer,    # FP32 [num_splits, M*NH]
        K_IN: fx.Pointer,         # BF16 [M, KVH, 128] (in-chunk K when use_kv_in != 0)
        V_IN: fx.Pointer,         # BF16 [M, KVH, 128] (in-chunk V when use_kv_in != 0)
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
        # Launch longest causal q_blks first (LPT) so tail waves do not bottleneck on the longest rows.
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

        smem = fx.SharedAllocator().allocate(InklingSdpaWmmaShared).peek()

        # Compute CTA min/max valid POS (at most q_per_cta//G + 1 <= 33 tokens).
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
                    fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(kv_cap * KVH * D, 1))),
                    fx.make_layout(8, 1),
                )
                vc_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(kv_cap * KVH * D, 1))),
                    fx.make_layout(8, 1),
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
                kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), ebits)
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
                    if all_cache:
                        for st in range_constexpr(load_steps):
                            vid = fx.Int32(st * block_size) + tid
                            if vid < fx.Int32(n_vecs):
                                tk = _shrui_i32(vid, 4)
                                c8 = vid & fx.Int32(15)
                                raw = base_row + tk
                                kv_r = (raw < t_end).select(raw, last_vc)
                                slot = kv_r % kv_cap
                                src = (slot * KVH + hkv) * fx.Int32(16) + c8
                                fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                                fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])
                    elif all_in:
                        for st in range_constexpr(load_steps):
                            vid = fx.Int32(st * block_size) + tid
                            if vid < fx.Int32(n_vecs):
                                tk = _shrui_i32(vid, 4)
                                c8 = vid & fx.Int32(15)
                                raw = base_row + tk
                                kv_r = (raw < t_end).select(raw, last_vc)
                                in_r = kv_r - chunk_p0
                                src = (in_r * KVH + hkv) * fx.Int32(16) + c8
                                fx.copy(kv_atom, fx.slice(kin_div, (None, src)), kr[st])
                                fx.copy(kv_atom, fx.slice(vin_div, (None, src)), vr[st])
                    else:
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
                                    fx.copy(kv_atom, fx.slice(kin_div, (None, src)), kr[st])
                                    fx.copy(kv_atom, fx.slice(vin_div, (None, src)), vr[st])
                                else:
                                    slot = kv_r % kv_cap
                                    src = (slot * KVH + hkv) * fx.Int32(16) + c8
                                    fx.copy(kv_atom, fx.slice(kc_div, (None, src)), kr[st])
                                    fx.copy(kv_atom, fx.slice(vc_div, (None, src)), vr[st])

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
                                    # Cold fallback for non-contiguous POS (q_max - q_min + blk - 1 >= rp_span).
                                    # Use runtime loops to keep VGPR pressure minimal for the hot path.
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

                        lmax = neg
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

                # Prologue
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
        _sdpa_wmma_kernel(
            Q, KC, VC, REL, REL_PROJ, SINKS, GATE, POS, OUT,
            PARTIAL_ACC, PARTIAL_M, PARTIAL_L, K_IN, V_IN,
            M, NH, KVH, kv_cap, sliding_w, rel_extent, scaling, num_splits, use_kv_in,
        ).launch(grid=(q_blks * KVH, num_splits, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pb, pb, pb, pb, pb, pb, pi, pb, pf, pf, pf, pb, pb,
            fx.Int32(1024), fx.Int32(24), fx.Int32(8),
            fx.Int32(1024), fx.Int32(1024), fx.Int32(1024),
            fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(1),
            fx.Stream(None),
        )

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3. Vectorized Split-K combine with sink + fused sigmoid(GATE)
# ---------------------------------------------------------------------------

def make_inkling_sdpa_combine_launcher(dtype_str: str = "bf16", max_splits: int = 64):
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    num_warps = 8
    block_size = num_warps * 32

    @fx.struct
    class InklingCombineShared:
        weights: fx.Array[fx.Float32, max_splits, 16]
        warp_m: fx.Array[fx.Float32, num_warps, 16]
        warp_l: fx.Array[fx.Float32, num_warps, 16]
        warp_acc: fx.Array[fx.Float32, num_warps * 128, 16]

    @flyc.kernel
    def _combine_kernel(
        PARTIAL_ACC: fx.Pointer,  # FP32 [num_splits, M*NH, 128]
        PARTIAL_M: fx.Pointer,    # FP32 [num_splits, M*NH]
        PARTIAL_L: fx.Pointer,    # FP32 [num_splits, M*NH]
        SINKS: fx.Pointer,        # BF16 [M*NH]
        GATE: fx.Pointer,         # BF16 [M*NH*128]
        POS: fx.Pointer,          # INT32 [M]
        OUT: fx.Pointer,          # BF16 [M*NH*128]
        M: fx.Int32, NH: fx.Int32, num_splits: fx.Int32,
    ):
        hq = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        HQ_TOTAL = M * NH
        m = hq // NH
        neg_inf = fx.Float32(-1e30)
        zero = fx.Float32(0.0)

        if POS[m] < fx.Int32(0):
            if warp == fx.Int32(0):
                y_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(OUT, fx.make_layout(HQ_TOTAL * 128, 1))),
                    fx.make_layout(4, 1),
                )
                y_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
                zf4 = fx.Vector.from_elements([zero] * 4, fx.Float32).to(elem_ty)
                _store_vec(y_atom, 4, elem_ty, zf4, y_div, hq * fx.Int32(32) + lane)
        else:
            smem = fx.SharedAllocator().allocate(InklingCombineShared).peek()
            sink_l2 = SINKS[hq].to(fx.Float32) * fx.Float32(_LOG2E)

            local_m = sink_l2
            for s in fx.range(tid, num_splits, block_size):
                idx = s * HQ_TOTAL + hq
                ls = PARTIAL_L[idx]
                ms = PARTIAL_M[idx]
                cand = (ls > zero).select(ms, neg_inf)
                local_m = fx.max(local_m, cand)
            wm = local_m
            for off in (16, 8, 4, 2, 1):
                wm = fx.max(wm, fx.shuffle_xor(wm, off, width=32))
            if lane == fx.Int32(0):
                smem.warp_m[warp] = wm
            _wg_barrier()
            global_m = smem.warp_m[0]
            for w_i in range_constexpr(1, num_warps):
                global_m = fx.max(global_m, smem.warp_m[w_i])

            local_l = zero
            for s in fx.range(tid, num_splits, block_size):
                idx = s * HQ_TOTAL + hq
                ls = PARTIAL_L[idx]
                ms = PARTIAL_M[idx]
                w = (ls > zero).select(_fast_exp2(ms - global_m), zero)
                smem.weights[s] = w
                local_l = local_l + ls * w
            wl = local_l
            for off in (16, 8, 4, 2, 1):
                wl = wl + fx.shuffle_xor(wl, off, width=32)
            if lane == fx.Int32(0):
                smem.warp_l[warp] = wl
            _wg_barrier()
            total_l = _fast_exp2(sink_l2 - global_m)
            for w_i in range_constexpr(0, num_warps):
                total_l = total_l + smem.warp_l[w_i]
            inv_l = (total_l > zero).select(fx.Float32(1.0) / total_l, zero)

            pa_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(PARTIAL_ACC, fx.make_layout(num_splits * HQ_TOTAL * 128, 1))),
                fx.make_layout(4, 1),
            )
            pa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            a0 = zero; a1 = zero; a2 = zero; a3 = zero
            for s in fx.range(warp, num_splits, num_warps):
                w = smem.weights[s]
                if w > zero:
                    v4 = _load_vec(pa_atom, 4, fx.Float32, pa_div, (s * HQ_TOTAL + hq) * fx.Int32(32) + lane)
                    a0 = a0 + v4[0] * w
                    a1 = a1 + v4[1] * w
                    a2 = a2 + v4[2] * w
                    a3 = a3 + v4[3] * w

            base_c = lane * fx.Int32(4)
            smem.warp_acc[warp * fx.Int32(128) + base_c + fx.Int32(0)] = a0
            smem.warp_acc[warp * fx.Int32(128) + base_c + fx.Int32(1)] = a1
            smem.warp_acc[warp * fx.Int32(128) + base_c + fx.Int32(2)] = a2
            smem.warp_acc[warp * fx.Int32(128) + base_c + fx.Int32(3)] = a3
            _wg_barrier()

            if warp == fx.Int32(0):
                r0 = zero; r1 = zero; r2 = zero; r3 = zero
                for w_i in range_constexpr(0, num_warps):
                    off_c = fx.Int32(w_i * 128) + base_c
                    r0 = r0 + smem.warp_acc[off_c + fx.Int32(0)]
                    r1 = r1 + smem.warp_acc[off_c + fx.Int32(1)]
                    r2 = r2 + smem.warp_acc[off_c + fx.Int32(2)]
                    r3 = r3 + smem.warp_acc[off_c + fx.Int32(3)]
                g_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(GATE, fx.make_layout(HQ_TOTAL * 128, 1))),
                    fx.make_layout(4, 1),
                )
                y_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(fx.make_view(OUT, fx.make_layout(HQ_TOTAL * 128, 1))),
                    fx.make_layout(4, 1),
                )
                io_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
                gv4 = _load_vec(io_atom, 4, elem_ty, g_div, hq * fx.Int32(32) + lane).to(fx.Float32)
                out_f = fx.Vector.from_elements([
                    r0 * inv_l * _sigmoid_f32(gv4[0]),
                    r1 * inv_l * _sigmoid_f32(gv4[1]),
                    r2 * inv_l * _sigmoid_f32(gv4[2]),
                    r3 * inv_l * _sigmoid_f32(gv4[3]),
                ], fx.Float32)
                _store_vec(io_atom, 4, elem_ty, out_f.to(elem_ty), y_div, hq * fx.Int32(32) + lane)

    @flyc.jit
    def launch(
        PARTIAL_ACC: fx.Pointer, PARTIAL_M: fx.Pointer, PARTIAL_L: fx.Pointer,
        SINKS: fx.Pointer, GATE: fx.Pointer, POS: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, NH: fx.Int32, num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _combine_kernel(
            PARTIAL_ACC, PARTIAL_M, PARTIAL_L, SINKS, GATE, POS, OUT, M, NH, num_splits
        ).launch(grid=(M * NH, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pf, pf, pf, pb, pb, pi, pb, fx.Int32(1), fx.Int32(24), fx.Int32(16), fx.Stream(None))

    return launch, sample_args
