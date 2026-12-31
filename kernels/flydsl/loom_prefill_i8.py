"""Loom Prefill: pure FlyDSL INT8 Q/K + unsigned INT8 P + signed INT8 V attention (gfx1201, wave32).

Precision mixture chosen from live gfx1201 accuracy/speed ablation (D=128):
  - Q/K: symmetric signed INT8 with SmoothQuant per-(kv_head, channel) sqrt-amax folding
         into Q and per-16-token K block scales.
  - P:   asymmetric unsigned INT8 [0..255] (zero_point = 0; each 64-token KV block accumulates
         P @ V in int32 with >1000x headroom, then rescales/accumulates into FP32 O so
         sequence length has no 64K int32 overflow limit).
  - V:   symmetric signed INT8 [-127..127] with per-(kv_head, channel) scales folded once
         into the epilogue (5-10x lower rel_L2 than int4 V and faster than int4 V on gfx1201).

Three AOT FlyDSL kernels (zero PyTorch, zero atomics, zero hipMemset, HIP-Graph-safe):
  1. flydsl_loom_prefill_kv_stats_bf16: coalesced 128-bit split-KV channel amax stats.
  2. flydsl_loom_prefill_kv_pack_bf16:  smooth+quantize K[KV,HKV,128] & V[KV,HKV,128] BF16
     into WMMA-ready int32 packed tiles inside the caller's static arena workspace.
  3. flydsl_loom_prefill_i8_bf16:       GQA-packed (G=8, n_waves=8, BR=128) forward-order
     wmma_i32_16x16x16_iu8 prefill kernel with workgroup-only LDS barriers, double-buffered K,
     staggered V prefetch, L3 head swizzle, and reverse-Q LPT scheduling for causal mode.

Constraints: D == 128, HQ % HKV == 0, G = HQ // HKV == 8 (arbitrary S_k bounded only by VRAM
and int32 element indexing). Input/output layout matches Loom core.sdpa: [tokens, heads, 128] BF16.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath, rocdl

_LOG2E = 1.4426950408889634
_NEG_BIG = -1e30
_I8_P_SHIFT = 8.0
_I8_P_MAX = 255.0
_I8_V_MAX = 127.0
_KV_SPLITS = 16
_BLK = 64

_FMF_FAST = (
    arith.FastMathFlags.afn
    | arith.FastMathFlags.nnan
    | arith.FastMathFlags.ninf
    | arith.FastMathFlags.nsz
    | arith.FastMathFlags.contract
    | arith.FastMathFlags.reassoc
)


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _sched_barrier():
    fx.rocdl.sched_barrier(0)


def _fast_exp2(x: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.exp2(x.ir_value(), fastmath=_FMF_FAST))


def _fma(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.fma(a.ir_value(), b.ir_value(), c.ir_value(), fastmath=_FMF_FAST))


def _roundeven(x: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.roundeven(x.ir_value()))


def _pack_8_i8(vals) -> fx.Int32x2:
    m = fx.Int32(0xFF)
    w0 = (
        (vals[0] & m)
        | ((vals[1] & m) << fx.Int32(8))
        | ((vals[2] & m) << fx.Int32(16))
        | ((vals[3] & m) << fx.Int32(24))
    )
    w1 = (
        (vals[4] & m)
        | ((vals[5] & m) << fx.Int32(8))
        | ((vals[6] & m) << fx.Int32(16))
        | ((vals[7] & m) << fx.Int32(24))
    )
    return fx.Vector.from_elements([w0, w1], fx.Int32)


def _pack_4_i8(v0, v1, v2, v3) -> fx.Int32:
    m = fx.Int32(0xFF)
    return (
        (v0 & m)
        | ((v1 & m) << fx.Int32(8))
        | ((v2 & m) << fx.Int32(16))
        | ((v3 & m) << fx.Int32(24))
    )


def _pack_8_p8(vals) -> fx.Int32x2:
    p255 = fx.Float32(_I8_P_MAX)
    half = fx.Float32(0.5)
    ints = [fx.min(v + half, p255).to(fx.Int32) for v in vals]
    return _pack_8_i8(ints)


def _wmma_iu8(a, b, acc, sign_a: bool = True, sign_b: bool = True):
    c = acc.ir_value()
    return fx.Vector(
        rocdl.wmma_i32_16x16x16_iu8_(
            c.type, a.ir_value(), b.ir_value(), c, sign_a=sign_a, sign_b=sign_b, clamp=False
        )
    )


def _load_vec(copy_atom, vec_w: int, elem_ty, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _warp_max_f32(val: fx.Float32) -> fx.Float32:
    v = fx.max(val, fx.shuffle_xor(val, 16, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 8, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 4, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 2, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 1, width=32))
    return v


def make_loom_prefill_kv_stats_launcher(dtype_str: str = "bf16", kv_splits: int = _KV_SPLITS):
    """Stage 1: compute per-(split, kv_head, channel) absmax for K and V [KV, HKV, 128] BF16."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 128  # 8 rows x 16 lanes x 8 BF16 (128-bit coalesced loads)

    @fx.struct
    class StatsShared:
        sk: fx.Array[fx.Float32, 8 * 128, 16]
        sv: fx.Array[fx.Float32, 8 * 128, 16]

    @flyc.kernel
    def _loom_prefill_kv_stats_kernel(
        K: fx.Pointer,
        V: fx.Pointer,
        K_AMAX_PART: fx.Pointer,
        V_AMAX_PART: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        has_seq_len: fx.Int32,
    ):
        hkv = fx.block_idx.x
        sp = fx.block_idx.y
        tid = fx.thread_idx.x
        row_in = tid // 16  # 0..7
        c8 = tid % 16       # 0..15 (8 contiguous channels)

        KV = KV_CAP
        if has_seq_len != 0:
            cur = SEQ_LEN[0]
            cur_pos = (cur > 0).select(cur, fx.Int32(0))
            KV = (cur_pos < KV_CAP).select(cur_pos, KV_CAP)

        smem = fx.SharedAllocator().allocate(StatsShared).peek()
        sk = smem.sk
        sv = smem.sv

        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 128, 1)))
        k_div = fx.logical_divide(k_t, fx.make_layout(8, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(8, 1))
        kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), 16)

        rows_raw = (KV + (kv_splits - 1)) // kv_splits
        rows_per_sp = ((rows_raw + 7) // 8) * 8
        r_start = sp * rows_per_sp
        r_end_cand = r_start + rows_per_sp
        r_end = (r_end_cand < KV).select(r_end_cand, KV)

        zero = fx.Float32(0.0)
        km0 = zero; km1 = zero; km2 = zero; km3 = zero
        km4 = zero; km5 = zero; km6 = zero; km7 = zero
        vm0 = zero; vm1 = zero; vm2 = zero; vm3 = zero
        vm4 = zero; vm5 = zero; vm6 = zero; vm7 = zero

        for r_base in fx.range(r_start, r_end, 8):
            row = r_base + row_in
            if row < r_end:
                vidx = (row * HKV + hkv) * 16 + c8
                kf = _load_vec(kv_atom, 8, elem_ty, k_div, vidx).to(fx.Float32)
                vf = _load_vec(kv_atom, 8, elem_ty, v_div, vidx).to(fx.Float32)
                km0 = fx.max(km0, fmath.absf(kf[0]))
                km1 = fx.max(km1, fmath.absf(kf[1]))
                km2 = fx.max(km2, fmath.absf(kf[2]))
                km3 = fx.max(km3, fmath.absf(kf[3]))
                km4 = fx.max(km4, fmath.absf(kf[4]))
                km5 = fx.max(km5, fmath.absf(kf[5]))
                km6 = fx.max(km6, fmath.absf(kf[6]))
                km7 = fx.max(km7, fmath.absf(kf[7]))
                vm0 = fx.max(vm0, fmath.absf(vf[0]))
                vm1 = fx.max(vm1, fmath.absf(vf[1]))
                vm2 = fx.max(vm2, fmath.absf(vf[2]))
                vm3 = fx.max(vm3, fmath.absf(vf[3]))
                vm4 = fx.max(vm4, fmath.absf(vf[4]))
                vm5 = fx.max(vm5, fmath.absf(vf[5]))
                vm6 = fx.max(vm6, fmath.absf(vf[6]))
                vm7 = fx.max(vm7, fmath.absf(vf[7]))

        s_base = row_in * 128 + c8 * 8
        sk_v = fx.make_view(sk.ptr, fx.make_layout(8 * 128, 1))
        sv_v = fx.make_view(sv.ptr, fx.make_layout(8 * 128, 1))
        sk_d = fx.logical_divide(sk_v, fx.make_layout(4, 1))
        sv_d = fx.logical_divide(sv_v, fx.make_layout(4, 1))
        uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

        _store_vec(uni128, 4, fx.Float32, fx.Vector.from_elements([km0, km1, km2, km3], fx.Float32), sk_d, s_base // 4)
        _store_vec(uni128, 4, fx.Float32, fx.Vector.from_elements([km4, km5, km6, km7], fx.Float32), sk_d, (s_base + 4) // 4)
        _store_vec(uni128, 4, fx.Float32, fx.Vector.from_elements([vm0, vm1, vm2, vm3], fx.Float32), sv_d, s_base // 4)
        _store_vec(uni128, 4, fx.Float32, fx.Vector.from_elements([vm4, vm5, vm6, vm7], fx.Float32), sv_d, (s_base + 4) // 4)
        _wg_barrier()

        gk = sk[tid]
        gv = sv[tid]
        for r in range_constexpr(1, 8):
            off = r * 128 + tid
            gk = fx.max(gk, sk[off])
            gv = fx.max(gv, sv[off])
        out_idx = (sp * HKV + hkv) * 128 + tid
        K_AMAX_PART[out_idx] = gk
        V_AMAX_PART[out_idx] = gv

    @flyc.jit
    def launch_kv_stats(
        K: fx.Pointer,
        V: fx.Pointer,
        K_AMAX_PART: fx.Pointer,
        V_AMAX_PART: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        has_seq_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _loom_prefill_kv_stats_kernel(K, V, K_AMAX_PART, V_AMAX_PART, SEQ_LEN, KV_CAP, HKV, has_seq_len).launch(
            grid=(HKV, kv_splits, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1024),
            fx.Int32(2),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_kv_stats, sample_args


def make_loom_prefill_kv_pack_launcher(dtype_str: str = "bf16", kv_splits: int = _KV_SPLITS):
    """Stage 2: reduce stats, apply smooth_k, and pack K/V into WMMA-ready INT8 tiles."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    block_size = 128  # 4 warps = 4x 16-token sub-blocks per 64-token KV block

    @fx.struct
    class PackShared:
        k_inv: fx.Array[fx.Float32, 128, 16]
        v_inv: fx.Array[fx.Float32, 128, 16]
        s_kn: fx.Array[fx.Float32, 64 * 128, 16]

    @flyc.kernel
    def _loom_prefill_kv_pack_kernel(
        K: fx.Pointer,
        V: fx.Pointer,
        K_AMAX_PART: fx.Pointer,
        V_AMAX_PART: fx.Pointer,
        K_CH_SCALE: fx.Pointer,
        V_SCALE: fx.Pointer,
        K_SCALE: fx.Pointer,
        K_PACKED: fx.Pointer,
        V_PACKED: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        S_pad: fx.Int32,
        has_seq_len: fx.Int32,
    ):
        blk = fx.block_idx.x
        hkv = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // 32  # 0..3 -> 16-token sub-block t
        lane = tid % 32   # 0..31 -> 4 contiguous channels

        KV = KV_CAP
        if has_seq_len != 0:
            cur = SEQ_LEN[0]
            cur_pos = (cur > 0).select(cur, fx.Int32(0))
            KV = (cur_pos < KV_CAP).select(cur_pos, KV_CAP)

        nb = S_pad // _BLK
        if blk == 0 or blk * _BLK < KV:
            smem = fx.SharedAllocator().allocate(PackShared).peek()
            k_inv = smem.k_inv
            v_inv = smem.v_inv
            s_kn = smem.s_kn

            # Reduce split-KV absmax stats (16 tiny floats per channel, hot in L1/L2).
            ka = K_AMAX_PART[hkv * 128 + tid]
            va = V_AMAX_PART[hkv * 128 + tid]
            for sp in range_constexpr(1, kv_splits):
                off = (sp * HKV + hkv) * 128 + tid
                ka = fx.max(ka, K_AMAX_PART[off])
                va = fx.max(va, V_AMAX_PART[off])

            eps = fx.Float32(1e-7)
            one = fx.Float32(1.0)
            inv127 = fx.Float32(1.0 / 127.0)
            kch = fmath.sqrt(fx.max(ka, eps))
            vs = fx.max(va * inv127, eps)
            inv_kch = one / kch
            inv_vs = one / vs

            if blk == 0:
                K_CH_SCALE[hkv * 128 + tid] = kch
                V_SCALE[hkv * 128 + tid] = vs
            k_inv[tid] = inv_kch
            v_inv[tid] = inv_vs
            _wg_barrier()

            if blk * _BLK < KV:
                # ---- K smoothing & per-16-token-block signed INT8 quantization ----
                k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 128, 1)))
                k_div4 = fx.logical_divide(k_t, fx.make_layout(4, 1))
                k_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(2), 16)
                skn_v = fx.make_view(s_kn.ptr, fx.make_layout(64 * 128, 1))
                skn_d4 = fx.logical_divide(skn_v, fx.make_layout(4, 1))
                uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

                ik0 = k_inv[lane * 4 + 0]
                ik1 = k_inv[lane * 4 + 1]
                ik2 = k_inv[lane * 4 + 2]
                ik3 = k_inv[lane * 4 + 3]

                sub_tok0 = blk * _BLK + warp * 16
                k_amax = fx.Float32(0.0)
                zero = fx.Float32(0.0)
                z4_f = fx.Vector.from_elements([zero, zero, zero, zero], fx.Float32)
                for r in fx.range(0, 16, 1):
                    tok = sub_tok0 + r
                    kn_v = z4_f
                    if tok < KV:
                        kv4 = _load_vec(k_atom64, 4, elem_ty, k_div4, (tok * HKV + hkv) * 32 + lane).to(fx.Float32)
                        n0 = kv4[0] * ik0
                        n1 = kv4[1] * ik1
                        n2 = kv4[2] * ik2
                        n3 = kv4[3] * ik3
                        k_amax = fx.max(k_amax, fx.max(fx.max(fmath.absf(n0), fmath.absf(n1)), fx.max(fmath.absf(n2), fmath.absf(n3))))
                        kn_v = fx.Vector.from_elements([n0, n1, n2, n3], fx.Float32)
                    _store_vec(uni128, 4, fx.Float32, kn_v, skn_d4, (warp * 16 + r) * 32 + lane)

                sub_amax = _warp_max_f32(k_amax)
                ks = fx.max(sub_amax * inv127, eps)
                inv_ks = one / ks
                if lane == 0:
                    K_SCALE[(hkv * nb + blk) * 4 + warp] = ks

                c_min = fx.Float32(-127.0)
                c_max = fx.Float32(127.0)
                kp_head_base = hkv * S_pad * 32
                for r in fx.range(0, 16, 1):
                    kn_v = _load_vec(uni128, 4, fx.Float32, skn_d4, (warp * 16 + r) * 32 + lane)
                    q0 = _roundeven(fx.min(fx.max(kn_v[0] * inv_ks, c_min), c_max)).to(fx.Int32)
                    q1 = _roundeven(fx.min(fx.max(kn_v[1] * inv_ks, c_min), c_max)).to(fx.Int32)
                    q2 = _roundeven(fx.min(fx.max(kn_v[2] * inv_ks, c_min), c_max)).to(fx.Int32)
                    q3 = _roundeven(fx.min(fx.max(kn_v[3] * inv_ks, c_min), c_max)).to(fx.Int32)
                    K_PACKED[kp_head_base + (sub_tok0 + r) * 32 + lane] = _pack_4_i8(q0, q1, q2, q3)

                # ---- V per-channel signed INT8 quantization & WMMA permute [HKV, nb, 4, 2, 128, 2] ----
                vp_t = fx.rocdl.make_buffer_tensor(fx.make_view(V_PACKED, fx.make_layout(HKV * nb * 2048, 1)))
                vp_div2 = fx.logical_divide(vp_t, fx.make_layout(2, 1))
                vp_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)
                v_blk_base = (hkv * nb + blk) * 1024
                v_ch_inv = inv_vs
                zero_i = fx.Int32(0)

                for tl in range_constexpr(8):
                    tok_base = blk * _BLK + tl * 8
                    qb0 = zero_i; qb1 = zero_i; qb2 = zero_i; qb3 = zero_i
                    qb4 = zero_i; qb5 = zero_i; qb6 = zero_i; qb7 = zero_i
                    for e in range_constexpr(8):
                        tok_e = tok_base + e
                        qe = zero_i
                        if tok_e < KV:
                            vf = V[(tok_e * HKV + hkv) * 128 + tid].to(fx.Float32)
                            qe = _roundeven(fx.min(fx.max(vf * v_ch_inv, c_min), c_max)).to(fx.Int32)
                        if const_expr(e == 0): qb0 = qe
                        elif const_expr(e == 1): qb1 = qe
                        elif const_expr(e == 2): qb2 = qe
                        elif const_expr(e == 3): qb3 = qe
                        elif const_expr(e == 4): qb4 = qe
                        elif const_expr(e == 5): qb5 = qe
                        elif const_expr(e == 6): qb6 = qe
                        else: qb7 = qe
                    w0 = _pack_4_i8(qb0, qb1, qb2, qb3)
                    w1 = _pack_4_i8(qb4, qb5, qb6, qb7)
                    _store_vec(vp_atom, 2, fx.Int32, fx.Vector.from_elements([w0, w1], fx.Int32), vp_div2, v_blk_base + tl * 128 + tid)

    @flyc.jit
    def launch_kv_pack(
        K: fx.Pointer,
        V: fx.Pointer,
        K_AMAX_PART: fx.Pointer,
        V_AMAX_PART: fx.Pointer,
        K_CH_SCALE: fx.Pointer,
        V_SCALE: fx.Pointer,
        K_SCALE: fx.Pointer,
        K_PACKED: fx.Pointer,
        V_PACKED: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        S_pad: fx.Int32,
        has_seq_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        nb = S_pad // _BLK
        _loom_prefill_kv_pack_kernel(
            K, V, K_AMAX_PART, V_AMAX_PART,
            K_CH_SCALE, V_SCALE, K_SCALE, K_PACKED, V_PACKED,
            SEQ_LEN, KV_CAP, HKV, S_pad, has_seq_len,
        ).launch(
            grid=(nb, HKV, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1024),
            fx.Int32(2),
            fx.Int32(1024),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_kv_pack, sample_args


def make_loom_prefill_i8_launcher(dtype_str: str = "bf16", gqa_ratio: int = 8, n_waves: int = 8):
    """Stage 3: INT8 Q/K (smooth_k) + unsigned u8 P + signed i8 V prefill kernel (D=128).

    Layout: Q and Out are [M, HQ, 128] BF16 (token-major, matching Loom core.sdpa).
    """
    assert dtype_str == "bf16"
    assert gqa_ratio >= 1 and n_waves in (4, 8)

    D = 128
    BR = n_waves * 16
    N_THR = n_waves * 32
    BLK = _BLK

    K_WORDS_PER_ROW = 32
    K_LDS_STRIDE = K_WORDS_PER_ROW + 2
    K_LDS_ELEMS = BLK * K_LDS_STRIDE
    V_LDS_ELEMS = 2048

    K_V4_PER_ROW = K_WORDS_PER_ROW // 4
    K_ITERS = (BLK * K_V4_PER_ROW) // N_THR
    K_ROWS_PER_IT = N_THR // K_V4_PER_ROW
    V_ITERS = (V_LDS_ELEMS // 4) // N_THR

    @fx.struct
    class PrefillShared:
        k_lds: fx.Array[fx.Int32, 2 * K_LDS_ELEMS, 16]
        v_lds: fx.Array[fx.Int32, V_LDS_ELEMS, 16]

    @flyc.kernel(**({"known_block_size": [N_THR, 1, 1]} if N_THR > 256 else {}))
    def _loom_prefill_i8_kernel(
        Q: fx.Pointer,
        K_PACKED: fx.Pointer,
        K_SCALE: fx.Pointer,
        K_CH_SCALE: fx.Pointer,
        V_PACKED: fx.Pointer,
        V_SCALE: fx.Pointer,
        OUT: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        S_q: fx.Int32,
        S_k_cap: fx.Int32,
        S_k_pad: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        causal: fx.Int32,
        n_q_tiles: fx.Int32,
        swizzle: fx.Int32,
        sm_scale_log2: fx.Float32,
        has_seq_len: fx.Int32,
        sliding_w: fx.Int32,
        ring: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave_id = tid // 32
        lane = tid % 32
        lg = lane // 16
        lw = lane % 16

        S_k = S_k_cap
        if has_seq_len != 0:
            cur = SEQ_LEN[0]
            cur_pos = (cur > 0).select(cur, fx.Int32(0))
            ring_win = (sliding_w > 0).select(S_q + sliding_w - fx.Int32(1), S_k_cap)
            ring_k = fx.min(fx.min(cur_pos, ring_win), S_k_cap)
            S_k = (ring != 0).select(ring_k, (cur_pos < S_k_cap).select(cur_pos, S_k_cap))
        kv_start = (causal != 0).select(fx.max(S_k - S_q, fx.Int32(0)), fx.Int32(0))

        # L3 head-swizzle + reverse-Q LPT scheduling when causal != 0.
        lin_bid = fx.block_idx.x
        sec_size = swizzle * n_q_tiles
        num_full_secs = HKV // swizzle
        full_tiles = num_full_secs * sec_size
        in_full = lin_bid < full_tiles
        rem_heads = HKV - num_full_secs * swizzle
        sec = in_full.select(lin_bid // sec_size, num_full_secs)
        rem = lin_bid - sec * sec_size
        cur_w = in_full.select(swizzle, fx.max(rem_heads, fx.Int32(1)))
        q_tile_raw = rem // cur_w
        h_off = rem - q_tile_raw * cur_w
        kvh = sec * swizzle + h_off
        q_tile = (causal != 0).select(n_q_tiles - fx.Int32(1) - q_tile_raw, q_tile_raw)

        packed_row = q_tile * fx.Int32(BR) + wave_id * fx.Int32(16) + lw
        G = HQ // HKV
        q_pos = packed_row // G
        qh = kvh * G + (packed_row - q_pos * G)
        q_valid = q_pos < S_q
        q_abs_pos = q_pos + kv_start

        nb_cap = S_k_pad // fx.Int32(BLK)
        nb_valid = (S_k + fx.Int32(BLK - 1)) // fx.Int32(BLK)
        cta_first_pos = (q_tile * fx.Int32(BR)) // G + kv_start
        cta_last_pos = fx.min(((q_tile * fx.Int32(BR) + fx.Int32(BR - 1)) // G) + kv_start, S_k - fx.Int32(1))
        nb_causal = fx.min((cta_last_pos // fx.Int32(BLK)) + fx.Int32(1), nb_valid)
        nb_active = (causal != 0).select(nb_causal, nb_valid)
        zero_sw = fx.Int32(0)
        use_sw = (causal != 0) & (sliding_w > zero_sw)
        q_lo = use_sw.select(fx.max(zero_sw, q_abs_pos - sliding_w + fx.Int32(1)), zero_sw)
        sw_lo_cta = fx.max(zero_sw, cta_first_pos - sliding_w + fx.Int32(1))
        sw_lo_last = fx.max(zero_sw, cta_last_pos - sliding_w + fx.Int32(1))
        n_begin = use_sw.select(sw_lo_cta // fx.Int32(BLK), zero_sw)
        first_full_sw = (sw_lo_last + fx.Int32(BLK - 1)) // fx.Int32(BLK)
        n_int_start = use_sw.select(fx.max(n_begin, first_full_sw), zero_sw)
        n_full_kv = S_k // fx.Int32(BLK)
        n_full_causal = fx.min((cta_first_pos + fx.Int32(1)) // fx.Int32(BLK), n_full_kv)
        n_unmasked = (causal != 0).select(n_full_causal, n_full_kv)

        k_g = K_PACKED + kvh * (S_k_pad * fx.Int32(K_WORDS_PER_ROW))
        k_ch_g = K_CH_SCALE + kvh * fx.Int32(D)
        ks_g = K_SCALE + kvh * (nb_cap * fx.Int32(4))
        v_g = V_PACKED + kvh * (nb_cap * fx.Int32(V_LDS_ELEMS))
        v_ch_g = V_SCALE + kvh * fx.Int32(D)

        # Load Q[q_pos, qh, col] BF16 (token-major), fold SmoothQuant k_ch_scale, quantize to signed i8.
        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(S_q * HQ * D, 1)))
        q_div8 = fx.logical_divide(q_t, fx.make_layout(8, 1))
        q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
        q_vrow = (q_pos * HQ + qh) * 16

        zero_bf16x8 = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
        zero_f = fx.Float32(0.0)
        q_f32_chunks = []
        q_amax = zero_f
        for d16 in range_constexpr(8):
            col = d16 * 16 + lg * 8
            qv = zero_bf16x8
            if q_valid:
                qv = _load_vec(q_atom, 8, fx.BFloat16, q_div8, q_vrow + d16 * 2 + lg)
            kc0 = (k_ch_g + col).load(fx.Float32x4)
            kc1 = (k_ch_g + col + 4).load(fx.Float32x4)
            vals = []
            for e in range_constexpr(8):
                kc = kc0[e] if const_expr(e < 4) else kc1[e - 4]
                vf = qv[e].to(fx.Float32) * kc
                vals.append(vf)
                q_amax = fx.max(q_amax, fmath.absf(vf))
            q_f32_chunks.append(vals)

        q_amax = fx.max(q_amax, fx.shuffle_xor(q_amax, 16, width=32))
        q_scale = fx.max(q_amax * fx.Float32(1.0 / 127.0), fx.Float32(1e-7))
        inv_q_scale = fx.Float32(1.0) / q_scale
        q_scale_log2 = q_scale * sm_scale_log2

        c_min = fx.Float32(-127.0)
        c_max = fx.Float32(127.0)
        q_regs = []
        for d16 in range_constexpr(8):
            qs = [
                _roundeven(fx.min(fx.max(q_f32_chunks[d16][e] * inv_q_scale, c_min), c_max)).to(fx.Int32)
                for e in range_constexpr(8)
            ]
            q_regs.append(_pack_8_i8(qs))

        smem = fx.SharedAllocator().allocate(PrefillShared).peek()
        k_lds = smem.k_lds
        v_lds = smem.v_lds

        k_c4 = tid % K_V4_PER_ROW
        k_r0 = tid // K_V4_PER_ROW

        zero_i32x8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        zero_f32x8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
        oacc = [zero_f32x8 for _ in range_constexpr(8)]
        neg = fx.Float32(_NEG_BIG)
        m_old = neg
        l_old = zero_f
        i8_shift_f = fx.Float32(_I8_P_SHIFT)
        stage_stride = fx.Int32(K_LDS_ELEMS)
        zero_i = fx.Int32(0)

        def load_k_global(blk: fx.Int32):
            k_blk_base = blk * fx.Int32(BLK * K_WORDS_PER_ROW)
            kt = []
            for it in range_constexpr(K_ITERS):
                r = k_r0 + fx.Int32(it * K_ROWS_PER_IT)
                kt.append((k_g + k_blk_base + r * fx.Int32(K_WORDS_PER_ROW) + k_c4 * 4).load(fx.Int32x4))
            return kt

        def store_k_lds(kt, stage_off: fx.Int32):
            for it in range_constexpr(K_ITERS):
                r = k_r0 + fx.Int32(it * K_ROWS_PER_IT)
                dst = k_lds.ptr + stage_off + r * fx.Int32(K_LDS_STRIDE) + k_c4 * 4
                lo = fx.Vector.from_elements([kt[it][0], kt[it][1]], fx.Int32)
                hi = fx.Vector.from_elements([kt[it][2], kt[it][3]], fx.Int32)
                dst.store(lo.ir_value())
                (dst + 2).store(hi.ir_value())

        def run_block(
            blk: fx.Int32,
            blk_next: fx.Int32,
            cur_off: fx.Int32,
            nxt_off: fx.Int32,
            m_old_in: fx.Float32,
            l_old_in: fx.Float32,
            oacc_in,
            masked_mode: bool,
            prefetch_next_k: bool,
        ):
            o_cur = [oacc_in[i] for i in range_constexpr(8)]
            blk_tok0 = blk * fx.Int32(BLK)

            v_blk_base = blk * fx.Int32(V_LDS_ELEMS)
            vt = []
            for vit in range_constexpr(V_ITERS):
                vt.append((v_g + v_blk_base + (tid + vit * N_THR) * 4).load(fx.Int32x4))
            ks_v = (ks_g + blk * fx.Int32(4)).load(fx.Float32x4)

            _sched_barrier()

            k_cur_base = k_lds.ptr + cur_off
            sacc = [zero_i32x8, zero_i32x8, zero_i32x8, zero_i32x8]
            for d16 in range_constexpr(8):
                qv = q_regs[d16]
                c_off = d16 * 4 + lg * 2
                for t in range_constexpr(4):
                    kv = (k_cur_base + (t * 16 + lw) * K_LDS_STRIDE + c_off).load(fx.Int32x2)
                    sacc[t] = _wmma_iu8(kv, qv, sacc[t], sign_a=True, sign_b=True)

            _sched_barrier()

            for vit in range_constexpr(V_ITERS):
                (v_lds.ptr + (tid + vit * N_THR) * 4).store(vt[vit].ir_value())

            if const_expr(prefetch_next_k):
                _sched_barrier()
                kt_next = load_k_global(blk_next)
                _sched_barrier()

            sc_t = [q_scale_log2 * ks_v[t] for t in range_constexpr(4)]

            if const_expr(masked_mode):
                sf = [[zero_f] * 8 for _ in range_constexpr(4)]
                m_ch = [neg, neg, neg, neg]
                for t in range_constexpr(4):
                    sc = sc_t[t]
                    for e in range_constexpr(8):
                        raw_f = sacc[t][e].to(fx.Float32)
                        val = raw_f * sc
                        kp_idx = blk_tok0 + fx.Int32(t * 16) + lg * fx.Int32(8) + fx.Int32(e)
                        ok_causal = q_valid & (kp_idx <= q_abs_pos) & (kp_idx < S_k) & (kp_idx >= q_lo)
                        ok_full = q_valid & (kp_idx < S_k)
                        ok = (causal != 0).select(ok_causal, ok_full)
                        val = ok.select(val, neg)
                        sf[t][e] = val
                        m_ch[t] = fx.max(m_ch[t], val)
                lmax = fx.max(fx.max(m_ch[0], m_ch[1]), fx.max(m_ch[2], m_ch[3]))
            else:
                m_t_f = []
                for t in range_constexpr(4):
                    mt_i = fx.max(
                        fx.max(fx.max(sacc[t][0], sacc[t][1]), fx.max(sacc[t][2], sacc[t][3])),
                        fx.max(fx.max(sacc[t][4], sacc[t][5]), fx.max(sacc[t][6], sacc[t][7])),
                    )
                    m_t_f.append(mt_i.to(fx.Float32) * sc_t[t])
                lmax = fx.max(fx.max(m_t_f[0], m_t_f[1]), fx.max(m_t_f[2], m_t_f[3]))

            m_blk = fx.max(lmax, fx.shuffle_xor(lmax, 16, width=32))
            _wg_barrier()

            m_out = m_old_in
            l_out = l_old_in

            if const_expr(masked_mode):
                blk_valid = m_blk > fx.Float32(-1e20)
                m_eff = blk_valid.select(fx.max(m_old_in, m_blk), m_old_in)
                need_rescale = blk_valid & (m_old_in > fx.Float32(-1e20)) & (m_eff > m_old_in)
            else:
                m_eff = fx.max(m_old_in, m_blk)
                need_rescale = (m_old_in > fx.Float32(-1e20)) & (m_eff > m_old_in)

            alpha = need_rescale.select(_fast_exp2(m_old_in - m_eff), fx.Float32(1.0))

            any_res = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, need_rescale))
            if any_res != zero_i:
                alpha_v = [fx.shuffle_idx(alpha, lg * 8 + e, width=32) for e in range_constexpr(8)]
                for d16 in range_constexpr(8):
                    o_cur[d16] = fx.Vector.from_elements(
                        [o_cur[d16][e] * alpha_v[e] for e in range_constexpr(8)],
                        fx.Float32,
                    )

            def shifted_logit(t_idx: int, e_idx: int, bias_val: fx.Float32) -> fx.Float32:
                if const_expr(masked_mode):
                    return sf[t_idx][e_idx] + bias_val
                return _fma(sacc[t_idx][e_idx].to(fx.Float32), sc_t[t_idx], bias_val)

            if const_expr(masked_mode):
                bias = i8_shift_f - blk_valid.select(m_eff, zero_f)
            else:
                bias = i8_shift_f - m_eff

            p_t_arr = []
            p_sum_t = []
            for t in range_constexpr(4):
                p_vals = []
                for e in range_constexpr(8):
                    r = _fast_exp2(shifted_logit(t, e, bias))
                    if const_expr(masked_mode):
                        r = blk_valid.select(r, zero_f)
                    p_vals.append(r)
                s01 = (p_vals[0] + p_vals[1]) + (p_vals[2] + p_vals[3])
                s23 = (p_vals[4] + p_vals[5]) + (p_vals[6] + p_vals[7])
                p_sum_t.append(s01 + s23)
                p_t_arr.append(_pack_8_p8(p_vals))

            # Per-block int32 P @ V (max |tile| <= 255 * 127 * 64 = 2.07M << INT32_MAX),
            # flushed straight into FP32 O to avoid any cross-block int32 overflow.
            for d16 in range_constexpr(8):
                pv_i32 = zero_i32x8
                for t in range_constexpr(4):
                    v_t_base = (fx.Int32(t * 2) + lg) * fx.Int32(256)
                    vv = (v_lds.ptr + v_t_base + (d16 * 16 + lw) * 2).load(fx.Int32x2)
                    pv_i32 = _wmma_iu8(p_t_arr[t], vv, pv_i32, sign_a=False, sign_b=True)
                o_cur[d16] = fx.Vector.from_elements(
                    [o_cur[d16][e] + pv_i32[e].to(fx.Float32) for e in range_constexpr(8)],
                    fx.Float32,
                )
                if const_expr(not masked_mode):
                    _sched_barrier()

            p_sum_f = (p_sum_t[0] + p_sum_t[1]) + (p_sum_t[2] + p_sum_t[3])
            p_sum_row = p_sum_f + fx.shuffle_xor(p_sum_f, 16, width=32)
            l_out = _fma(l_old_in, alpha, p_sum_row)
            m_out = m_eff

            if const_expr(prefetch_next_k):
                _sched_barrier()
                store_k_lds(kt_next, nxt_off)

            _wg_barrier()
            return m_out, l_out, o_cur

        # Forward block order: left sliding-window edge (masked), then strictly
        # interior unmasked blocks, then causal diagonal / S_k tail (masked).
        # Preserves small tail probabilities against early max-pinning in unsigned u8 P!
        n_int_end = fx.min(fx.max(nb_active - fx.Int32(1), zero_i), n_unmasked)
        n_left_end = fx.min(n_int_start, nb_active)
        for step in fx.range(n_begin, n_left_end, 1):
            kt_l = load_k_global(step)
            store_k_lds(kt_l, zero_i)
            _wg_barrier()
            m_old, l_old, o_n = run_block(
                step, zero_i, zero_i, zero_i, m_old, l_old, oacc,
                masked_mode=True, prefetch_next_k=False,
            )
            for d16 in range_constexpr(8):
                oacc[d16] = o_n[d16]

        if n_int_end > n_int_start:
            kt_0 = load_k_global(n_int_start)
            store_k_lds(kt_0, zero_i)
            _wg_barrier()
            for step in fx.range(n_int_start, n_int_end, 1):
                cur_s = (step - n_int_start) & fx.Int32(1)
                cur_off = cur_s * stage_stride
                nxt_off = (cur_s ^ fx.Int32(1)) * stage_stride
                blk_n = fx.min(step + fx.Int32(1), n_int_end - fx.Int32(1))
                m_old, l_old, o_n = run_block(
                    step, blk_n, cur_off, nxt_off, m_old, l_old, oacc,
                    masked_mode=False, prefetch_next_k=True,
                )
                for d16 in range_constexpr(8):
                    oacc[d16] = o_n[d16]

        n_right_start = fx.max(n_left_end, n_int_end)
        for step in fx.range(n_right_start, nb_active, 1):
            kt_m = load_k_global(step)
            store_k_lds(kt_m, zero_i)
            _wg_barrier()
            m_old, l_old, o_n = run_block(
                step, zero_i, zero_i, zero_i, m_old, l_old, oacc,
                masked_mode=True, prefetch_next_k=False,
            )
            for d16 in range_constexpr(8):
                oacc[d16] = o_n[d16]

        # Epilogue: fold per-channel V_scale once per query head and write [M, HQ, 128] BF16.
        inv_l = (l_old > zero_f).select(fx.Float32(1.0) / l_old, zero_f)
        v_ch_s = [(v_ch_g + d16 * 16 + lw).load(fx.Float32) for d16 in range_constexpr(8)]
        for e in range_constexpr(8):
            inv_e = fx.shuffle_idx(inv_l, lg * 8 + e, width=32)
            pr_out = q_tile * fx.Int32(BR) + wave_id * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
            pos_out = pr_out // G
            qh_out = kvh * G + (pr_out - pos_out * G)
            if pos_out < S_q:
                out_row = (pos_out * HQ + qh_out) * fx.Int32(D) + lw
                for d16 in range_constexpr(8):
                    val = (oacc[d16][e] * inv_e) * v_ch_s[d16]
                    OUT[out_row + d16 * 16] = val.to(fx.BFloat16)

    @flyc.jit
    def launch_loom_prefill_i8(
        Q: fx.Pointer,
        K_PACKED: fx.Pointer,
        K_SCALE: fx.Pointer,
        K_CH_SCALE: fx.Pointer,
        V_PACKED: fx.Pointer,
        V_SCALE: fx.Pointer,
        OUT: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        S_q: fx.Int32,
        S_k_cap: fx.Int32,
        S_k_pad: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        causal: fx.Int32,
        n_q_tiles: fx.Int32,
        swizzle: fx.Int32,
        sm_scale_log2: fx.Float32,
        has_seq_len: fx.Int32,
        sliding_w: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _loom_prefill_i8_kernel(
            Q, K_PACKED, K_SCALE, K_CH_SCALE, V_PACKED, V_SCALE, OUT, SEQ_LEN,
            S_q, S_k_cap, S_k_pad, HQ, HKV, causal, n_q_tiles, swizzle, sm_scale_log2,
            has_seq_len, sliding_w, ring,
        ).launch(
            grid=(HKV * n_q_tiles, 1, 1),
            block=(N_THR, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1024),
            fx.Int32(1024),
            fx.Int32(1024),
            fx.Int32(16),
            fx.Int32(2),
            fx.Int32(1),
            fx.Int32(64),
            fx.Int32(2),
            fx.Float32(0.0883883476 * _LOG2E),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_loom_prefill_i8, sample_args
