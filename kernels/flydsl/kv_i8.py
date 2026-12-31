"""FlyDSL AOT persistent INT8 (g32, FP16 scale) KV-cache kernels for AMD gfx1201.

Format per [pos, hkv, 128] row (136 B vs 256 B BF16 -> 1.88x VRAM savings):
  - Data:  INT8[KV_CAP, HKV, 128] (viewed as INT32[KV_CAP, HKV, 32] for 32b/64b copies)
  - Scale: FP16[KV_CAP, HKV, 4]   (one symmetric scale per 32-element group)

On real MiniCPM5-2B K/V activations (layers 0..41), g32_fp16 achieves:
  rel_L2 = 0.00379..0.00791, cos = 0.9999722..0.9999974.

Kernels:
  1. rope_kv_append_i8:  fused RoPE (Q->Q_OUT, K->K_I8+K_SCALE) + V->V_I8+V_SCALE, 4 heads/wave32.
  2. loom_decode_i8:     Split-KV GQA decode reading INT8 KV directly (reuses BF16 combine stage).
  3. kv_stats_i8 / kv_pack_i8: feed existing loom_prefill_i8_bf16 WMMA attention directly from
     persistent INT8 KV without allocating a shadow BF16 KV cache.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl.expr.typing import ReductionOp
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, math as mmath, rocdl

_BLK = 64
_KV_SPLITS = 16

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


def _roundeven(x: fx.Float32) -> fx.Float32:
    return fx.Float32(mmath.roundeven(x.ir_value()))


def _pack_4_i8(v0, v1, v2, v3) -> fx.Int32:
    m = fx.Int32(0xFF)
    return (
        (v0 & m)
        | ((v1 & m) << fx.Int32(8))
        | ((v2 & m) << fx.Int32(16))
        | ((v3 & m) << fx.Int32(24))
    )


def _unpack_i8_f32(word: fx.Int32, byte_idx: int) -> fx.Float32:
    i8_ty = ir.IntegerType.get_signless(8)
    f32_ty = ir.F32Type.get()
    w = word.ir_value()
    if byte_idx > 0:
        w = arith.shrui(w, fx.Int32(byte_idx * 8).ir_value())
    return fx.Float32(arith.sitofp(f32_ty, arith.trunci(i8_ty, w)))


def _unpack_i8_f32_dyn(word: fx.Int32, byte_idx: fx.Int32) -> fx.Float32:
    i8_ty = ir.IntegerType.get_signless(8)
    f32_ty = ir.F32Type.get()
    sh = (byte_idx * fx.Int32(8)).ir_value()
    w = arith.shrui(word.ir_value(), sh)
    return fx.Float32(arith.sitofp(f32_ty, arith.trunci(i8_ty, w)))


def _quant_i8(x: fx.Float32, inv_scale: fx.Float32) -> fx.Int32:
    c_min = fx.Float32(-127.0)
    c_max = fx.Float32(127.0)
    return _roundeven(fx.min(fx.max(x * inv_scale, c_min), c_max)).to(fx.Int32)


def _g32_max_f32(val: fx.Float32) -> fx.Float32:
    # 4 contiguous lanes (8 elems/lane) form one exact g=32 group -> 2 XOR shuffles.
    v = fx.max(val, fx.shuffle_xor(val, 1, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 2, width=32))
    return v


def _warp_max_f32(val: fx.Float32) -> fx.Float32:
    v = fx.max(val, fx.shuffle_xor(val, 16, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 8, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 4, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 2, width=32))
    v = fx.max(v, fx.shuffle_xor(v, 1, width=32))
    return v


def _quant_pack_8_f32(elems, inv_scale: fx.Float32) -> fx.Vector:
    qs = [_quant_i8(elems[i], inv_scale) for i in range(8)]
    w0 = _pack_4_i8(qs[0], qs[1], qs[2], qs[3])
    w1 = _pack_4_i8(qs[4], qs[5], qs[6], qs[7])
    return fx.Vector.from_elements([w0, w1], fx.Int32)


def _sdot4_i32(a: fx.Int32, b: fx.Int32, acc: fx.Int32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    return fx.Int32(rocdl.sdot4(i32_ty, a.ir_value(), b.ir_value(), acc.ir_value(), clamp=False).result)


def _i32_to_f32(x: fx.Int32) -> fx.Float32:
    return fx.Float32(arith.sitofp(ir.F32Type.get(), x.ir_value()))


def make_rope_kv_append_i8_launcher(dtype_str: str = "bf16"):
    """Fused core.rope_kv_append_i8@v2 for D=128 non-interleaved BF16 -> INT8 g32_fp16 KV."""
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    ebits = 16
    vec_w = 8
    vecs_per_half = 8  # 64 / 8
    heads_per_wave = 4  # 32 / 8

    @flyc.kernel
    def _rope_kv_append_i8_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        POS: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        QO: fx.Pointer,
        M: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        KV_CAP: fx.Int32,
        ROPE_CAP: fx.Int32,
        ring: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        total_h = HQ + HKV
        h_idx = fx.block_idx.y * heads_per_wave + (tid // vecs_per_half)
        vd = tid % vecs_per_half
        pos = POS[m]
        slot = (ring != 0).select(pos % KV_CAP, pos)
        valid_pos = (pos >= 0) & ((ring != 0) | (pos < KV_CAP))
        valid_rot = (pos >= 0) & (pos < ROPE_CAP)

        if m < M and h_idx < total_h:
            atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            atom64_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)
            cos_t = fx.rocdl.make_buffer_tensor(fx.make_view(COS, fx.make_layout(ROPE_CAP * 64, 1)))
            sin_t = fx.rocdl.make_buffer_tensor(fx.make_view(SIN, fx.make_layout(ROPE_CAP * 64, 1)))
            cos_d = fx.logical_divide(cos_t, fx.make_layout(vec_w, 1))
            sin_d = fx.logical_divide(sin_t, fx.make_layout(vec_w, 1))
            cs_vidx = pos * vecs_per_half + vd

            if h_idx < HQ:
                q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
                qo_t = fx.rocdl.make_buffer_tensor(fx.make_view(QO, fx.make_layout(M * HQ * 128, 1)))
                q_d = fx.logical_divide(q_t, fx.make_layout(vec_w, 1))
                qo_d = fx.logical_divide(qo_t, fx.make_layout(vec_w, 1))
                base_v = (m * HQ + h_idx) * 16 + vd
                x0 = _load_vec(atom128, vec_w, elem_ty, q_d, base_v)
                x1 = _load_vec(atom128, vec_w, elem_ty, q_d, base_v + 8)
                if valid_rot:
                    cf = _load_vec(atom128, vec_w, elem_ty, cos_d, cs_vidx).to(fx.Float32)
                    sf = _load_vec(atom128, vec_w, elem_ty, sin_d, cs_vidx).to(fx.Float32)
                    x0f = x0.to(fx.Float32)
                    x1f = x1.to(fx.Float32)
                    y0 = (x0f * cf - x1f * sf).to(elem_ty)
                    y1 = (x1f * cf + x0f * sf).to(elem_ty)
                    _store_vec(atom128, vec_w, elem_ty, y0, qo_d, base_v)
                    _store_vec(atom128, vec_w, elem_ty, y1, qo_d, base_v + 8)
                else:
                    _store_vec(atom128, vec_w, elem_ty, x0, qo_d, base_v)
                    _store_vec(atom128, vec_w, elem_ty, x1, qo_d, base_v + 8)
            else:
                hk = h_idx - HQ
                k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(M * HKV * 128, 1)))
                v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(M * HKV * 128, 1)))
                k_d = fx.logical_divide(k_t, fx.make_layout(vec_w, 1))
                v_d = fx.logical_divide(v_t, fx.make_layout(vec_w, 1))
                src_v = (m * HKV + hk) * 16 + vd
                # All lanes in the wave must participate in shuffle_xor; mask loads/stores by valid_pos.
                zero = fx.Float32(0.0)
                kx0f = [zero] * 8
                kx1f = [zero] * 8
                vx0f = [zero] * 8
                vx1f = [zero] * 8
                ky0 = [zero] * 8
                ky1 = [zero] * 8
                if valid_pos:
                    kx0 = _load_vec(atom128, vec_w, elem_ty, k_d, src_v).to(fx.Float32)
                    kx1 = _load_vec(atom128, vec_w, elem_ty, k_d, src_v + 8).to(fx.Float32)
                    vx0 = _load_vec(atom128, vec_w, elem_ty, v_d, src_v).to(fx.Float32)
                    vx1 = _load_vec(atom128, vec_w, elem_ty, v_d, src_v + 8).to(fx.Float32)
                    cf = _load_vec(atom128, vec_w, elem_ty, cos_d, cs_vidx).to(fx.Float32)
                    sf = _load_vec(atom128, vec_w, elem_ty, sin_d, cs_vidx).to(fx.Float32)
                    ky0_v = kx0 * cf - kx1 * sf
                    ky1_v = kx1 * cf + kx0 * sf
                    ky0 = [ky0_v[i] for i in range(8)]
                    ky1 = [ky1_v[i] for i in range(8)]
                    vx0f = [vx0[i] for i in range(8)]
                    vx1f = [vx1[i] for i in range(8)]

                km0 = zero; km1 = zero; vm0 = zero; vm1 = zero
                for i in range_constexpr(8):
                    km0 = fx.max(km0, fmath.absf(ky0[i]))
                    km1 = fx.max(km1, fmath.absf(ky1[i]))
                    vm0 = fx.max(vm0, fmath.absf(vx0f[i]))
                    vm1 = fx.max(vm1, fmath.absf(vx1f[i]))

                inv127 = fx.Float32(1.0 / 127.0)
                eps = fx.Float32(1e-7)
                one = fx.Float32(1.0)
                ks0_h = fx.max(_g32_max_f32(km0) * inv127, eps).to(fx.Float16)
                ks1_h = fx.max(_g32_max_f32(km1) * inv127, eps).to(fx.Float16)
                vs0_h = fx.max(_g32_max_f32(vm0) * inv127, eps).to(fx.Float16)
                vs1_h = fx.max(_g32_max_f32(vm1) * inv127, eps).to(fx.Float16)

                if valid_pos:
                    ks0_f = ks0_h.to(fx.Float32)
                    ks1_f = ks1_h.to(fx.Float32)
                    vs0_f = vs0_h.to(fx.Float32)
                    vs1_f = vs1_h.to(fx.Float32)
                    iks0 = (ks0_f > zero).select(one / ks0_f, zero)
                    iks1 = (ks1_f > zero).select(one / ks1_f, zero)
                    ivs0 = (vs0_f > zero).select(one / vs0_f, zero)
                    ivs1 = (vs1_f > zero).select(one / vs1_f, zero)

                    kc_t = fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(KV_CAP * HKV * 32, 1)))
                    vc_t = fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(KV_CAP * HKV * 32, 1)))
                    kc_d = fx.logical_divide(kc_t, fx.make_layout(2, 1))
                    vc_d = fx.logical_divide(vc_t, fx.make_layout(2, 1))
                    dst_v = (slot * HKV + hk) * 16 + vd
                    _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(ky0, iks0), kc_d, dst_v)
                    _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(ky1, iks1), kc_d, dst_v + 8)
                    _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(vx0f, ivs0), vc_d, dst_v)
                    _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(vx1f, ivs1), vc_d, dst_v + 8)

                    if (vd & 3) == 0:
                        g_lo = vd // 4  # 0 or 1
                        s_base = (slot * HKV + hk) * 4
                        KS[s_base + g_lo] = ks0_h
                        KS[s_base + g_lo + 2] = ks1_h
                        VS[s_base + g_lo] = vs0_h
                        VS[s_base + g_lo + 2] = vs1_h

    @flyc.jit
    def launch_rope_kv_append_i8(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        POS: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        QO: fx.Pointer,
        M: fx.Int32,
        HQ: fx.Int32,
        HKV: fx.Int32,
        KV_CAP: fx.Int32,
        ROPE_CAP: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_h = HQ + HKV
        grid_y = (total_h + (heads_per_wave - 1)) // heads_per_wave
        _rope_kv_append_i8_kernel(
            Q, K, V, COS, SIN, POS, KC, VC, KS, VS, QO, M, HQ, HKV, KV_CAP, ROPE_CAP, ring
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
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            fx.Int32(1),
            fx.Int32(16),
            fx.Int32(2),
            fx.Int32(4096),
            fx.Int32(4096),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_rope_kv_append_i8, sample_args


def make_loom_decode_i8_splitk_launcher(
    dtype_str: str = "bf16",
    tile_k: int = 32,
    heads_per_cta: int = 8,
    cache_mod: int = 2,
    lds_pad_i32: int = 4,
):
    """Stage 1 Split-KV GQA decode reading persistent INT8 g32_fp16 KV cache directly."""
    assert dtype_str == "bf16"
    assert heads_per_cta in (3, 4, 8)
    assert (lds_pad_i32 % 2) == 0

    elem_ty = fx.BFloat16
    block_size = heads_per_cta * 32
    chunks_per_row = 16  # 128 i8 = 32 i32 = 16 x (2 x i32 = 64b)
    ld_i32 = 32 + lds_pad_i32
    ld_chunks = ld_i32 // 2
    lds_i32_elems = tile_k * ld_i32
    rows_per_load = block_size // chunks_per_row
    assert tile_k >= 16 and (tile_k % 8) == 0 and (tile_k % rows_per_load) == 0
    load_steps = tile_k // rows_per_load

    @fx.struct
    class DecodeI8Shared:
        s_k0: fx.Array[fx.Int32, lds_i32_elems, 16]
        s_k1: fx.Array[fx.Int32, lds_i32_elems, 16]
        s_v0: fx.Array[fx.Int32, lds_i32_elems, 16]
        s_v1: fx.Array[fx.Int32, lds_i32_elems, 16]
        s_ks0: fx.Array[fx.Float16, tile_k * 4, 16]
        s_ks1: fx.Array[fx.Float16, tile_k * 4, 16]
        s_vs0: fx.Array[fx.Float16, tile_k * 4, 16]
        s_vs1: fx.Array[fx.Float16, tile_k * 4, 16]

    @flyc.kernel(**({"known_block_size": [block_size, 1, 1]} if block_size > 256 else {}))
    def _loom_decode_i8_splitk_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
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
        sub_k = lane // 16
        lane_k = lane % 16
        g_id = lane_k // 4  # 0..3 selects g=32 FP16 scale

        group = HQ // HKV
        blocks_per_kv = group // heads_per_cta
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * heads_per_cta
        hq = hkv * group + g_off + warp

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
                out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
                if sub_k == 0:
                    z8 = fx.Vector.from_elements([zero] * 8, fx.Float32).to(elem_ty)
                    _store_vec(out_atom, 8, elem_ty, z8, y_div, hq * 16 + lane_k)
        else:
            smem = fx.SharedAllocator().allocate(DecodeI8Shared).peek()
            sk_bufs = (smem.s_k0, smem.s_k1)
            sv_bufs = (smem.s_v0, smem.s_v1)
            sks_bufs = (smem.s_ks0, smem.s_ks1)
            svs_bufs = (smem.s_vs0, smem.s_vs1)

            q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(HQ * 128, 1)))
            k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 32, 1)))
            v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 32, 1)))
            q_div = fx.logical_divide(q_t, fx.make_layout(8, 1))
            k_div = fx.logical_divide(k_t, fx.make_layout(2, 1))
            v_div = fx.logical_divide(v_t, fx.make_layout(2, 1))

            sk_divs = (
                fx.logical_divide(fx.make_view(sk_bufs[0].ptr, fx.make_layout(lds_i32_elems, 1)), fx.make_layout(2, 1)),
                fx.logical_divide(fx.make_view(sk_bufs[1].ptr, fx.make_layout(lds_i32_elems, 1)), fx.make_layout(2, 1)),
            )
            sv_divs = (
                fx.logical_divide(fx.make_view(sv_bufs[0].ptr, fx.make_layout(lds_i32_elems, 1)), fx.make_layout(2, 1)),
                fx.logical_divide(fx.make_view(sv_bufs[1].ptr, fx.make_layout(lds_i32_elems, 1)), fx.make_layout(2, 1)),
            )

            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(cache_mod), 32)
            uni64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

            q_vec = _load_vec(q_atom, 8, elem_ty, q_div, hq * 16 + lane_k).to(fx.Float32)
            # Quantize Q per-group-32 once (matches K g=32 layout) -> native RDNA4 v_dot4_i32_iu8.
            q_elems = [q_vec[i] for i in range(8)]
            q_amax_l = zero
            for i in range_constexpr(8):
                q_amax_l = fx.max(q_amax_l, fmath.absf(q_elems[i]))
            q_amax_g = _g32_max_f32(q_amax_l)
            q_scale = fx.max(q_amax_g * fx.Float32(1.0 / 127.0), fx.Float32(1e-8))
            q_inv = fx.Float32(1.0) / q_scale
            qw = _quant_pack_8_f32(q_elems, q_inv)
            qw0 = qw[0]
            qw1 = qw[1]
            q_s_l2 = q_scale * scale * fx.Float32(1.4426950408889634)

            zero_i = fx.Int32(0)
            m_prev = neg_inf
            l_prev = zero
            o0 = zero; o1 = zero; o2 = zero; o3 = zero
            o4 = zero; o5 = zero; o6 = zero; o7 = zero

            load_row = tid // chunks_per_row
            load_c8 = tid % chunks_per_row
            last_row = fx.max(t_end - fx.Int32(1), zero_i)
            tk_c = fx.Int32(tile_k)

            def _issue_loads(base_row):
                kg = []
                vg = []
                ksg = []
                vsg = []
                s_c = fx.min(load_c8, fx.Int32(3))
                for st in range_constexpr(load_steps):
                    tk_idx = fx.Int32(st * rows_per_load) + load_row
                    kv_row = fx.min(base_row + tk_idx, last_row)
                    slot_row = kv_row % KV_CAP
                    src_vidx = (slot_row * HKV + hkv) * chunks_per_row + load_c8
                    kg.append(_load_vec(kv_atom, 2, fx.Int32, k_div, src_vidx))
                    vg.append(_load_vec(kv_atom, 2, fx.Int32, v_div, src_vidx))
                    s_src = (slot_row * HKV + hkv) * 4 + s_c
                    ksg.append(KS[s_src])
                    vsg.append(VS[s_src])
                return kg, vg, ksg, vsg

            def _store_lds(kg, vg, ksg, vsg, sk_d, sv_d, sks_p, svs_p):
                for st in range_constexpr(load_steps):
                    tk_idx = fx.Int32(st * rows_per_load) + load_row
                    dst_vidx = tk_idx * ld_chunks + load_c8
                    _store_vec(uni64, 2, fx.Int32, kg[st], sk_d, dst_vidx)
                    _store_vec(uni64, 2, fx.Int32, vg[st], sv_d, dst_vidx)
                    if load_c8 < 4:
                        s_dst = tk_idx * 4 + load_c8
                        sks_p[s_dst] = ksg[st]
                        svs_p[s_dst] = vsg[st]

            def _compute_tile(base_row, sk_d, sv_d, sks_p, svs_p, m_in, l_in, a0, a1, a2, a3, a4, a5, a6, a7):
                rem = t_end - base_row
                k_count = (rem < tk_c).select(rem, tk_c)
                mp = m_in
                lp = l_in
                c0, c1, c2, c3, c4, c5, c6, c7 = a0, a1, a2, a3, a4, a5, a6, a7
                if k_count == tk_c:
                    for grp_k in fx.range(0, tile_k, 8):
                        tk0 = grp_k + sub_k
                        b0 = tk0 * ld_chunks + lane_k
                        # Issue all 4 K LDS loads and scales back-to-back.
                        kv0 = _load_vec(uni64, 2, fx.Int32, sk_d, b0)
                        kv1 = _load_vec(uni64, 2, fx.Int32, sk_d, b0 + 2 * ld_chunks)
                        kv2 = _load_vec(uni64, 2, fx.Int32, sk_d, b0 + 4 * ld_chunks)
                        kv3 = _load_vec(uni64, 2, fx.Int32, sk_d, b0 + 6 * ld_chunks)
                        ks_base = tk0 * 4 + g_id
                        ks0 = sks_p[ks_base].to(fx.Float32)
                        ks1 = sks_p[ks_base + 8].to(fx.Float32)
                        ks2 = sks_p[ks_base + 16].to(fx.Float32)
                        ks3 = sks_p[ks_base + 24].to(fx.Float32)

                        i0 = _sdot4_i32(qw1, kv0[1], _sdot4_i32(qw0, kv0[0], zero_i))
                        i1 = _sdot4_i32(qw1, kv1[1], _sdot4_i32(qw0, kv1[0], zero_i))
                        i2 = _sdot4_i32(qw1, kv2[1], _sdot4_i32(qw0, kv2[0], zero_i))
                        i3 = _sdot4_i32(qw1, kv3[1], _sdot4_i32(qw0, kv3[0], zero_i))

                        d0 = _i32_to_f32(i0) * (ks0 * q_s_l2)
                        d1 = _i32_to_f32(i1) * (ks1 * q_s_l2)
                        d2 = _i32_to_f32(i2) * (ks2 * q_s_l2)
                        d3 = _i32_to_f32(i3) * (ks3 * q_s_l2)

                        # Interleave width-16 butterfly reductions across all 4 scores.
                        for off in (8, 4, 2, 1):
                            d0 = d0 + fx.gpu.shuffle_xor(d0, off, 32)
                            d1 = d1 + fx.gpu.shuffle_xor(d1, off, 32)
                            d2 = d2 + fx.gpu.shuffle_xor(d2, off, 32)
                            d3 = d3 + fx.gpu.shuffle_xor(d3, off, 32)

                        s0 = d0
                        s1 = d1
                        s2 = d2
                        s3 = d3

                        m01 = (s0 > s1).select(s0, s1)
                        m23 = (s2 > s3).select(s2, s3)
                        mc = (m01 > m23).select(m01, m23)
                        m_new = (mc > mp).select(mc, mp)
                        alpha = (lp > zero).select(_fast_exp2(mp - m_new), zero)
                        p0 = _fast_exp2(s0 - m_new)
                        p1 = _fast_exp2(s1 - m_new)
                        p2 = _fast_exp2(s2 - m_new)
                        p3 = _fast_exp2(s3 - m_new)
                        lp = lp * alpha + (p0 + p1 + p2 + p3)
                        mp = m_new

                        # Sequential V loads (keep register pressure low).
                        vv = _load_vec(uni64, 2, fx.Int32, sv_d, b0)
                        pv = p0 * svs_p[ks_base].to(fx.Float32)
                        vw0 = vv[0]; vw1 = vv[1]
                        c0 = c0 * alpha + pv * _unpack_i8_f32(vw0, 0)
                        c1 = c1 * alpha + pv * _unpack_i8_f32(vw0, 1)
                        c2 = c2 * alpha + pv * _unpack_i8_f32(vw0, 2)
                        c3 = c3 * alpha + pv * _unpack_i8_f32(vw0, 3)
                        c4 = c4 * alpha + pv * _unpack_i8_f32(vw1, 0)
                        c5 = c5 * alpha + pv * _unpack_i8_f32(vw1, 1)
                        c6 = c6 * alpha + pv * _unpack_i8_f32(vw1, 2)
                        c7 = c7 * alpha + pv * _unpack_i8_f32(vw1, 3)

                        vv = _load_vec(uni64, 2, fx.Int32, sv_d, b0 + 2 * ld_chunks)
                        pv = p1 * svs_p[ks_base + 8].to(fx.Float32)
                        vw0 = vv[0]; vw1 = vv[1]
                        c0 = c0 + pv * _unpack_i8_f32(vw0, 0)
                        c1 = c1 + pv * _unpack_i8_f32(vw0, 1)
                        c2 = c2 + pv * _unpack_i8_f32(vw0, 2)
                        c3 = c3 + pv * _unpack_i8_f32(vw0, 3)
                        c4 = c4 + pv * _unpack_i8_f32(vw1, 0)
                        c5 = c5 + pv * _unpack_i8_f32(vw1, 1)
                        c6 = c6 + pv * _unpack_i8_f32(vw1, 2)
                        c7 = c7 + pv * _unpack_i8_f32(vw1, 3)

                        vv = _load_vec(uni64, 2, fx.Int32, sv_d, b0 + 4 * ld_chunks)
                        pv = p2 * svs_p[ks_base + 16].to(fx.Float32)
                        vw0 = vv[0]; vw1 = vv[1]
                        c0 = c0 + pv * _unpack_i8_f32(vw0, 0)
                        c1 = c1 + pv * _unpack_i8_f32(vw0, 1)
                        c2 = c2 + pv * _unpack_i8_f32(vw0, 2)
                        c3 = c3 + pv * _unpack_i8_f32(vw0, 3)
                        c4 = c4 + pv * _unpack_i8_f32(vw1, 0)
                        c5 = c5 + pv * _unpack_i8_f32(vw1, 1)
                        c6 = c6 + pv * _unpack_i8_f32(vw1, 2)
                        c7 = c7 + pv * _unpack_i8_f32(vw1, 3)

                        vv = _load_vec(uni64, 2, fx.Int32, sv_d, b0 + 6 * ld_chunks)
                        pv = p3 * svs_p[ks_base + 24].to(fx.Float32)
                        vw0 = vv[0]; vw1 = vv[1]
                        c0 = c0 + pv * _unpack_i8_f32(vw0, 0)
                        c1 = c1 + pv * _unpack_i8_f32(vw0, 1)
                        c2 = c2 + pv * _unpack_i8_f32(vw0, 2)
                        c3 = c3 + pv * _unpack_i8_f32(vw0, 3)
                        c4 = c4 + pv * _unpack_i8_f32(vw1, 0)
                        c5 = c5 + pv * _unpack_i8_f32(vw1, 1)
                        c6 = c6 + pv * _unpack_i8_f32(vw1, 2)
                        c7 = c7 + pv * _unpack_i8_f32(vw1, 3)
                else:
                    for tk in fx.range(sub_k, k_count, 2):
                        kv_lds_idx = tk * ld_chunks + lane_k
                        kv2 = _load_vec(uni64, 2, fx.Int32, sk_d, kv_lds_idx)
                        vv2 = _load_vec(uni64, 2, fx.Int32, sv_d, kv_lds_idx)
                        ks_f = sks_p[tk * 4 + g_id].to(fx.Float32)
                        vs_f = svs_p[tk * 4 + g_id].to(fx.Float32)

                        acc_i = _sdot4_i32(qw0, kv2[0], zero_i)
                        acc_i = _sdot4_i32(qw1, kv2[1], acc_i)
                        dot = _i32_to_f32(acc_i) * (ks_f * q_s_l2)
                        score = fx.coop.warp_sum(dot, width=16)

                        m_new = (score > mp).select(score, mp)
                        alpha = (lp > zero).select(_fast_exp2(mp - m_new), zero)
                        p = _fast_exp2(score - m_new)
                        lp = lp * alpha + p
                        mp = m_new

                        p_vs = p * vs_f
                        vw0 = vv2[0]; vw1 = vv2[1]
                        c0 = c0 * alpha + p_vs * _unpack_i8_f32(vw0, 0)
                        c1 = c1 * alpha + p_vs * _unpack_i8_f32(vw0, 1)
                        c2 = c2 * alpha + p_vs * _unpack_i8_f32(vw0, 2)
                        c3 = c3 * alpha + p_vs * _unpack_i8_f32(vw0, 3)
                        c4 = c4 * alpha + p_vs * _unpack_i8_f32(vw1, 0)
                        c5 = c5 * alpha + p_vs * _unpack_i8_f32(vw1, 1)
                        c6 = c6 * alpha + p_vs * _unpack_i8_f32(vw1, 2)
                        c7 = c7 * alpha + p_vs * _unpack_i8_f32(vw1, 3)
                return mp, lp, c0, c1, c2, c3, c4, c5, c6, c7

            # Software-pipelined double-buffered K-loop (1 barrier per tile_k=32 chunk).
            k0, v0, ks0, vs0 = _issue_loads(t_begin)
            _store_lds(k0, v0, ks0, vs0, sk_divs[0], sv_divs[0], sks_bufs[0], svs_bufs[0])
            _wg_barrier()

            st_idx = zero_i
            for t_base in fx.range(t_begin, t_end, tile_k):
                t_next = t_base + tk_c
                has_next = t_next < t_end
                cur_s = st_idx & fx.Int32(1)
                kn, vn, ksn, vsn = _issue_loads(fx.min(t_next, last_row))
                if cur_s == zero_i:
                    m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7 = _compute_tile(
                        t_base, sk_divs[0], sv_divs[0], sks_bufs[0], svs_bufs[0],
                        m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7)
                else:
                    m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7 = _compute_tile(
                        t_base, sk_divs[1], sv_divs[1], sks_bufs[1], svs_bufs[1],
                        m_prev, l_prev, o0, o1, o2, o3, o4, o5, o6, o7)
                if has_next:
                    if cur_s == zero_i:
                        _store_lds(kn, vn, ksn, vsn, sk_divs[1], sv_divs[1], sks_bufs[1], svs_bufs[1])
                    else:
                        _store_lds(kn, vn, ksn, vsn, sk_divs[0], sv_divs[0], sks_bufs[0], svs_bufs[0])
                    _wg_barrier()
                st_idx = st_idx + fx.Int32(1)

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
                    out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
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
    def launch_loom_decode_i8_splitk(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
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
        _loom_decode_i8_splitk_kernel(
            Q, K, V, KS, VS, Y, PARTIAL_ACC, PARTIAL_M, PARTIAL_L, SEQ_LEN,
            KV_CAP, HQ, HKV, scale, num_splits, has_seq_len, sliding_w, ring,
        ).launch(
            grid=(grid_x, num_splits, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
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

    return launch_loom_decode_i8_splitk, sample_args


def make_loom_prefill_kv_stats_i8_launcher(dtype_str: str = "bf16", kv_splits: int = _KV_SPLITS):
    """Stage 1 prefill stats reading persistent INT8 g32_fp16 KV cache directly."""
    assert dtype_str == "bf16"
    block_size = 128

    @fx.struct
    class StatsI8Shared:
        sk: fx.Array[fx.Float32, 8 * 128, 16]
        sv: fx.Array[fx.Float32, 8 * 128, 16]

    @flyc.kernel
    def _kv_stats_i8_kernel(
        K: fx.Pointer,
        V: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        K_AMAX_PART: fx.Pointer,
        V_AMAX_PART: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        M_q: fx.Int32,
        sliding_w: fx.Int32,
        has_seq_len: fx.Int32,
        ring: fx.Int32,
    ):
        hkv = fx.block_idx.x
        sp = fx.block_idx.y
        tid = fx.thread_idx.x
        row_in = tid // 16
        c8 = tid % 16
        g_id = c8 // 4

        S_total = KV_CAP
        if has_seq_len != 0:
            cur = SEQ_LEN[0]
            S_total = (cur > 0).select(cur, fx.Int32(0))
        win = (sliding_w > 0).select(M_q + sliding_w - fx.Int32(1), S_total)
        ring_active = fx.min(fx.min(S_total, win), KV_CAP)
        S_active = (ring != 0).select(ring_active, fx.min(S_total, KV_CAP))
        kv_base = (ring != 0).select(S_total - S_active, fx.Int32(0))

        smem = fx.SharedAllocator().allocate(StatsI8Shared).peek()
        sk = smem.sk
        sv = smem.sv

        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 32, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 32, 1)))
        k_div = fx.logical_divide(k_t, fx.make_layout(2, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(2, 1))
        kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(2), 32)

        rows_raw = (S_active + (kv_splits - 1)) // kv_splits
        rows_per_sp = ((rows_raw + 7) // 8) * 8
        r_start = sp * rows_per_sp
        r_end_cand = r_start + rows_per_sp
        r_end = (r_end_cand < S_active).select(r_end_cand, S_active)

        zero = fx.Float32(0.0)
        km0 = zero; km1 = zero; km2 = zero; km3 = zero
        km4 = zero; km5 = zero; km6 = zero; km7 = zero
        vm0 = zero; vm1 = zero; vm2 = zero; vm3 = zero
        vm4 = zero; vm5 = zero; vm6 = zero; vm7 = zero

        for r_base in fx.range(r_start, r_end, 8):
            row = r_base + row_in
            if row < r_end:
                slot = (kv_base + row) % KV_CAP
                vidx = (slot * HKV + hkv) * 16 + c8
                sidx = (slot * HKV + hkv) * 4 + g_id
                kw = _load_vec(kv_atom, 2, fx.Int32, k_div, vidx)
                vw = _load_vec(kv_atom, 2, fx.Int32, v_div, vidx)
                ks_f = KS[sidx].to(fx.Float32)
                vs_f = VS[sidx].to(fx.Float32)
                km0 = fx.max(km0, fmath.absf(_unpack_i8_f32(kw[0], 0) * ks_f))
                km1 = fx.max(km1, fmath.absf(_unpack_i8_f32(kw[0], 1) * ks_f))
                km2 = fx.max(km2, fmath.absf(_unpack_i8_f32(kw[0], 2) * ks_f))
                km3 = fx.max(km3, fmath.absf(_unpack_i8_f32(kw[0], 3) * ks_f))
                km4 = fx.max(km4, fmath.absf(_unpack_i8_f32(kw[1], 0) * ks_f))
                km5 = fx.max(km5, fmath.absf(_unpack_i8_f32(kw[1], 1) * ks_f))
                km6 = fx.max(km6, fmath.absf(_unpack_i8_f32(kw[1], 2) * ks_f))
                km7 = fx.max(km7, fmath.absf(_unpack_i8_f32(kw[1], 3) * ks_f))
                vm0 = fx.max(vm0, fmath.absf(_unpack_i8_f32(vw[0], 0) * vs_f))
                vm1 = fx.max(vm1, fmath.absf(_unpack_i8_f32(vw[0], 1) * vs_f))
                vm2 = fx.max(vm2, fmath.absf(_unpack_i8_f32(vw[0], 2) * vs_f))
                vm3 = fx.max(vm3, fmath.absf(_unpack_i8_f32(vw[0], 3) * vs_f))
                vm4 = fx.max(vm4, fmath.absf(_unpack_i8_f32(vw[1], 0) * vs_f))
                vm5 = fx.max(vm5, fmath.absf(_unpack_i8_f32(vw[1], 1) * vs_f))
                vm6 = fx.max(vm6, fmath.absf(_unpack_i8_f32(vw[1], 2) * vs_f))
                vm7 = fx.max(vm7, fmath.absf(_unpack_i8_f32(vw[1], 3) * vs_f))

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
    def launch_kv_stats_i8(
        K: fx.Pointer,
        V: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        K_AMAX_PART: fx.Pointer,
        V_AMAX_PART: fx.Pointer,
        SEQ_LEN: fx.Pointer,
        KV_CAP: fx.Int32,
        HKV: fx.Int32,
        M_q: fx.Int32,
        sliding_w: fx.Int32,
        has_seq_len: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _kv_stats_i8_kernel(
            K, V, KS, VS, K_AMAX_PART, V_AMAX_PART, SEQ_LEN,
            KV_CAP, HKV, M_q, sliding_w, has_seq_len, ring,
        ).launch(
            grid=(HKV, kv_splits, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(1024),
            fx.Int32(2),
            fx.Int32(16),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_kv_stats_i8, sample_args


def make_loom_prefill_kv_pack_i8_launcher(dtype_str: str = "bf16", kv_splits: int = _KV_SPLITS):
    """Stage 2 prefill pack reading persistent INT8 g32_fp16 KV into WMMA-ready INT8 tiles."""
    assert dtype_str == "bf16"
    block_size = 128

    @fx.struct
    class PackI8Shared:
        k_inv: fx.Array[fx.Float32, 128, 16]
        v_inv: fx.Array[fx.Float32, 128, 16]
        s_kn: fx.Array[fx.Float32, 64 * 128, 16]

    @flyc.kernel
    def _kv_pack_i8_kernel(
        K: fx.Pointer,
        V: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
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
        M_q: fx.Int32,
        sliding_w: fx.Int32,
        has_seq_len: fx.Int32,
        ring: fx.Int32,
    ):
        blk = fx.block_idx.x
        hkv = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // 32
        lane = tid % 32

        S_total = KV_CAP
        if has_seq_len != 0:
            cur = SEQ_LEN[0]
            S_total = (cur > 0).select(cur, fx.Int32(0))
        win = (sliding_w > 0).select(M_q + sliding_w - fx.Int32(1), S_total)
        ring_active = fx.min(fx.min(S_total, win), KV_CAP)
        S_active = (ring != 0).select(ring_active, fx.min(S_total, KV_CAP))
        kv_base = (ring != 0).select(S_total - S_active, fx.Int32(0))

        nb = S_pad // _BLK
        if blk == 0 or blk * _BLK < S_active:
            smem = fx.SharedAllocator().allocate(PackI8Shared).peek()
            k_inv = smem.k_inv
            v_inv = smem.v_inv
            s_kn = smem.s_kn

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

            if blk * _BLK < S_active:
                # ---- K smoothing & per-16-token-block signed INT8 quantization ----
                skn_v = fx.make_view(s_kn.ptr, fx.make_layout(64 * 128, 1))
                skn_d4 = fx.logical_divide(skn_v, fx.make_layout(4, 1))
                uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

                ik0 = k_inv[lane * 4 + 0]
                ik1 = k_inv[lane * 4 + 1]
                ik2 = k_inv[lane * 4 + 2]
                ik3 = k_inv[lane * 4 + 3]
                k_gid = lane // 8  # 0..3 -> 32-elem group

                sub_tok0 = blk * _BLK + warp * 16
                k_amax = fx.Float32(0.0)
                zero = fx.Float32(0.0)
                z4_f = fx.Vector.from_elements([zero, zero, zero, zero], fx.Float32)
                for r in fx.range(0, 16, 1):
                    tok = sub_tok0 + r
                    kn_v = z4_f
                    if tok < S_active:
                        slot = (kv_base + tok) % KV_CAP
                        kw = K[(slot * HKV + hkv) * 32 + lane]
                        ks_f = KS[(slot * HKV + hkv) * 4 + k_gid].to(fx.Float32)
                        n0 = _unpack_i8_f32(kw, 0) * ks_f * ik0
                        n1 = _unpack_i8_f32(kw, 1) * ks_f * ik1
                        n2 = _unpack_i8_f32(kw, 2) * ks_f * ik2
                        n3 = _unpack_i8_f32(kw, 3) * ks_f * ik3
                        k_amax = fx.max(
                            k_amax,
                            fx.max(fx.max(fmath.absf(n0), fmath.absf(n1)), fx.max(fmath.absf(n2), fmath.absf(n3))),
                        )
                        kn_v = fx.Vector.from_elements([n0, n1, n2, n3], fx.Float32)
                    _store_vec(uni128, 4, fx.Float32, kn_v, skn_d4, (warp * 16 + r) * 32 + lane)

                sub_amax = _warp_max_f32(k_amax)
                ks = fx.max(sub_amax * inv127, eps)
                inv_ks = one / ks
                if lane == 0:
                    K_SCALE[(hkv * nb + blk) * 4 + warp] = ks

                kp_head_base = hkv * S_pad * 32
                for r in fx.range(0, 16, 1):
                    kn_v = _load_vec(uni128, 4, fx.Float32, skn_d4, (warp * 16 + r) * 32 + lane)
                    q0 = _quant_i8(kn_v[0], inv_ks)
                    q1 = _quant_i8(kn_v[1], inv_ks)
                    q2 = _quant_i8(kn_v[2], inv_ks)
                    q3 = _quant_i8(kn_v[3], inv_ks)
                    K_PACKED[kp_head_base + (sub_tok0 + r) * 32 + lane] = _pack_4_i8(q0, q1, q2, q3)

                # ---- V per-channel signed INT8 quantization & WMMA permute [HKV, nb, 4, 2, 128, 2] ----
                vp_t = fx.rocdl.make_buffer_tensor(fx.make_view(V_PACKED, fx.make_layout(HKV * nb * 2048, 1)))
                vp_div2 = fx.logical_divide(vp_t, fx.make_layout(2, 1))
                vp_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)
                v_blk_base = (hkv * nb + blk) * 1024
                v_ch_inv = inv_vs
                v_word = tid // 4
                v_byte = tid % 4
                v_gid = tid // 32
                zero_i = fx.Int32(0)

                for tl in range_constexpr(8):
                    tok_base = blk * _BLK + tl * 8
                    qb0 = zero_i; qb1 = zero_i; qb2 = zero_i; qb3 = zero_i
                    qb4 = zero_i; qb5 = zero_i; qb6 = zero_i; qb7 = zero_i
                    for e in range_constexpr(8):
                        tok_e = tok_base + e
                        qe = zero_i
                        if tok_e < S_active:
                            slot = (kv_base + tok_e) % KV_CAP
                            vw = V[(slot * HKV + hkv) * 32 + v_word]
                            vs_f = VS[(slot * HKV + hkv) * 4 + v_gid].to(fx.Float32)
                            vf = _unpack_i8_f32_dyn(vw, v_byte) * vs_f
                            qe = _quant_i8(vf, v_ch_inv)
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
    def launch_kv_pack_i8(
        K: fx.Pointer,
        V: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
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
        M_q: fx.Int32,
        sliding_w: fx.Int32,
        has_seq_len: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        nb = S_pad // _BLK
        _kv_pack_i8_kernel(
            K, V, KS, VS, K_AMAX_PART, V_AMAX_PART,
            K_CH_SCALE, V_SCALE, K_SCALE, K_PACKED, V_PACKED,
            SEQ_LEN, KV_CAP, HKV, S_pad, M_q, sliding_w, has_seq_len, ring,
        ).launch(
            grid=(nb, HKV, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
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
            fx.Int32(16),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_kv_pack_i8, sample_args


def make_kv_append_i8_launcher(dtype_str: str = "bf16"):
    """core.kv_append_i8@v2 for D=128 BF16 K/V -> persistent INT8 g32_fp16 KV.

    Packs 4 (m, hkv) items per wave32 (8 lanes per head) so lane utilization stays
    100% even when HKV=2. All lanes participate in _g32_max_f32 to avoid divergence.
    """
    assert dtype_str == "bf16"
    elem_ty = fx.BFloat16
    ebits = 16
    vec_w = 8
    vecs_per_half = 8  # 64 / 8
    items_per_wave = 4  # 32 / 8
    warps_per_cta = 4
    items_per_cta = items_per_wave * warps_per_cta

    @flyc.kernel
    def _kv_append_i8_kernel(
        K: fx.Pointer,
        V: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        POS: fx.Pointer,
        M: fx.Int32,
        HKV: fx.Int32,
        KV_CAP: fx.Int32,
        ring: fx.Int32,
    ):
        tid = fx.thread_idx.x
        item = fx.block_idx.x * fx.Int32(items_per_cta) + (tid // fx.Int32(vecs_per_half))
        vd = tid % fx.Int32(vecs_per_half)
        total_items = M * HKV
        item_valid = item < total_items
        item_safe = item_valid.select(item, fx.Int32(0))
        m = item_safe // HKV
        hk = item_safe - m * HKV
        pos = item_valid.select(POS[m], fx.Int32(-1))
        slot = (ring != 0).select(pos % KV_CAP, pos)
        valid_pos = item_valid & (pos >= fx.Int32(0)) & ((ring != 0) | (pos < KV_CAP))

        atom128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
        atom64_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)
        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(M * HKV * 128, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(M * HKV * 128, 1)))
        k_d = fx.logical_divide(k_t, fx.make_layout(vec_w, 1))
        v_d = fx.logical_divide(v_t, fx.make_layout(vec_w, 1))
        src_v = (m * HKV + hk) * fx.Int32(16) + vd

        zero = fx.Float32(0.0)
        kx0f = [zero] * 8
        kx1f = [zero] * 8
        vx0f = [zero] * 8
        vx1f = [zero] * 8
        if valid_pos:
            kx0 = _load_vec(atom128, vec_w, elem_ty, k_d, src_v).to(fx.Float32)
            kx1 = _load_vec(atom128, vec_w, elem_ty, k_d, src_v + fx.Int32(8)).to(fx.Float32)
            vx0 = _load_vec(atom128, vec_w, elem_ty, v_d, src_v).to(fx.Float32)
            vx1 = _load_vec(atom128, vec_w, elem_ty, v_d, src_v + fx.Int32(8)).to(fx.Float32)
            kx0f = [kx0[i] for i in range(8)]
            kx1f = [kx1[i] for i in range(8)]
            vx0f = [vx0[i] for i in range(8)]
            vx1f = [vx1[i] for i in range(8)]

        km0 = zero; km1 = zero; vm0 = zero; vm1 = zero
        for i in range_constexpr(8):
            km0 = fx.max(km0, fmath.absf(kx0f[i]))
            km1 = fx.max(km1, fmath.absf(kx1f[i]))
            vm0 = fx.max(vm0, fmath.absf(vx0f[i]))
            vm1 = fx.max(vm1, fmath.absf(vx1f[i]))

        inv127 = fx.Float32(1.0 / 127.0)
        eps = fx.Float32(1e-7)
        one = fx.Float32(1.0)
        ks0_h = fx.max(_g32_max_f32(km0) * inv127, eps).to(fx.Float16)
        ks1_h = fx.max(_g32_max_f32(km1) * inv127, eps).to(fx.Float16)
        vs0_h = fx.max(_g32_max_f32(vm0) * inv127, eps).to(fx.Float16)
        vs1_h = fx.max(_g32_max_f32(vm1) * inv127, eps).to(fx.Float16)

        if valid_pos:
            ks0_f = ks0_h.to(fx.Float32)
            ks1_f = ks1_h.to(fx.Float32)
            vs0_f = vs0_h.to(fx.Float32)
            vs1_f = vs1_h.to(fx.Float32)
            iks0 = (ks0_f > zero).select(one / ks0_f, zero)
            iks1 = (ks1_f > zero).select(one / ks1_f, zero)
            ivs0 = (vs0_f > zero).select(one / vs0_f, zero)
            ivs1 = (vs1_f > zero).select(one / vs1_f, zero)

            kc_t = fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(KV_CAP * HKV * 32, 1)))
            vc_t = fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(KV_CAP * HKV * 32, 1)))
            kc_d = fx.logical_divide(kc_t, fx.make_layout(2, 1))
            vc_d = fx.logical_divide(vc_t, fx.make_layout(2, 1))
            dst_v = (slot * HKV + hk) * fx.Int32(16) + vd
            _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(kx0f, iks0), kc_d, dst_v)
            _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(kx1f, iks1), kc_d, dst_v + fx.Int32(8))
            _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(vx0f, ivs0), vc_d, dst_v)
            _store_vec(atom64_i32, 2, fx.Int32, _quant_pack_8_f32(vx1f, ivs1), vc_d, dst_v + fx.Int32(8))

            if (vd & fx.Int32(3)) == fx.Int32(0):
                g_lo = vd // fx.Int32(4)  # 0 or 1
                s_base = (slot * HKV + hk) * fx.Int32(4)
                KS[s_base + g_lo] = ks0_h
                KS[s_base + g_lo + fx.Int32(2)] = ks1_h
                VS[s_base + g_lo] = vs0_h
                VS[s_base + g_lo + fx.Int32(2)] = vs1_h

    @flyc.jit
    def launch_kv_append_i8(
        K: fx.Pointer,
        V: fx.Pointer,
        KC: fx.Pointer,
        VC: fx.Pointer,
        KS: fx.Pointer,
        VS: fx.Pointer,
        POS: fx.Pointer,
        M: fx.Int32,
        HKV: fx.Int32,
        KV_CAP: fx.Int32,
        ring: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_items = M * HKV
        grid_x = (total_items + fx.Int32(items_per_cta - 1)) // fx.Int32(items_per_cta)
        _kv_append_i8_kernel(K, V, KC, VC, KS, VS, POS, M, HKV, KV_CAP, ring).launch(
            grid=(fx.max(grid_x, fx.Int32(1)), 1, 1),
            block=(warps_per_cta * 32, 1, 1),
            stream=stream,
        )

    def sample_args():
        return (
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(elem_ty, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Float16, None, assumed_align=16),
            flyc.from_c_void_p(fx.Int32, None, assumed_align=16),
            fx.Int32(24),
            fx.Int32(2),
            fx.Int32(4096),
            fx.Int32(0),
            fx.Stream(None),
        )

    return launch_kv_append_i8, sample_args

def make_sdpa_kv_i8_tiled_launcher(dtype_str: str = "bf16", tile_k: int = 16):
    """LDS-tiled GQA SDPA over persistent INT8 g32_fp16 KV (ring-capable, any M >= 1).

    Each CTA covers 4 query heads sharing one KV head. K/V are dequantized from
    the persistent INT8 cache into FP32 LDS tiles; causal + sliding-window masks
    are applied against logical sequence positions while ring layers read slots
    modulo KV_CAP.
    """
    assert dtype_str == "bf16"
    assert tile_k >= 8 and (tile_k % 8) == 0
    elem_ty = fx.BFloat16
    lds_elems = tile_k * 128
    log2e = 1.4426950408889634

    @fx.struct
    class TiledI8KvShared:
        s_k: fx.Array[fx.Float32, lds_elems, 16]
        s_v: fx.Array[fx.Float32, lds_elems, 16]

    @flyc.kernel
    def _kernel(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer,
        KS: fx.Pointer, VS: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        causal: fx.Int32, sliding_w: fx.Int32, ring: fx.Int32, has_seq_len: fx.Int32,
    ):
        m = fx.block_idx.x
        kv_grp_blk = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // 32
        lane = tid % 32

        group = HQ // HKV
        blocks_per_kv = group // 4
        hkv = kv_grp_blk // blocks_per_kv
        g_off = (kv_grp_blk % blocks_per_kv) * 4
        hq = hkv * group + g_off + warp

        S_k = KV_CAP
        if has_seq_len != 0:
            S_k = SEQ_LEN[0]
        s_raw = fx.max(S_k, fx.Int32(0))
        s_clamped = (ring != 0).select(s_raw, fx.min(s_raw, KV_CAP))
        kv_start = fx.max(s_clamped - M, fx.Int32(0)) if causal != 0 else fx.Int32(0)
        q_abs = kv_start + m
        valid_kv = fx.min(q_abs + fx.Int32(1), s_clamped) if causal != 0 else s_clamped
        lo_kv = fx.Int32(0)
        if causal != 0:
            lo_kv = (sliding_w > fx.Int32(0)).select(
                fx.max(fx.Int32(0), q_abs - sliding_w + fx.Int32(1)), fx.Int32(0))

        smem = fx.SharedAllocator().allocate(TiledI8KvShared).peek()
        sk_v = fx.make_view(smem.s_k.ptr, fx.make_layout(lds_elems, 1))
        sv_v = fx.make_view(smem.s_v.ptr, fx.make_layout(lds_elems, 1))
        sk_div4 = fx.logical_divide(sk_v, fx.make_layout(4, 1))
        sv_div4 = fx.logical_divide(sv_v, fx.make_layout(4, 1))

        q_t = fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * 128, 1)))
        y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * HQ * 128, 1)))
        q_div = fx.logical_divide(q_t, fx.make_layout(4, 1))
        y_div = fx.logical_divide(y_t, fx.make_layout(4, 1))
        q_vidx = (m * HQ + hq) * 32 + lane

        k_t = fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(KV_CAP * HKV * 32, 1)))
        v_t = fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(KV_CAP * HKV * 32, 1)))
        k_div = fx.logical_divide(k_t, fx.make_layout(2, 1))
        v_div = fx.logical_divide(v_t, fx.make_layout(2, 1))
        kv_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 32)
        q_atom64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
        uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

        qf = _load_vec(q_atom64, 4, elem_ty, q_div, q_vidx).to(fx.Float32)
        scale_l2 = scale * fx.Float32(log2e)
        o0 = fx.Float32(0.0)
        o1 = fx.Float32(0.0)
        o2 = fx.Float32(0.0)
        o3 = fx.Float32(0.0)
        m_prev = fx.Float32(-1e30)
        l_prev = fx.Float32(0.0)
        zero = fx.Float32(0.0)
        neg_big = fx.Float32(-1e30)

        load_row = tid // 16
        load_c8 = tid % 16
        load_g = load_c8 // fx.Int32(4)
        t0 = (lo_kv // fx.Int32(tile_k)) * fx.Int32(tile_k)

        for t_base in fx.range(t0, valid_kv, tile_k):
            for st in range_constexpr(tile_k // 8):
                tk_idx = fx.Int32(st * 8) + load_row
                row = t_base + tk_idx
                kf = [zero] * 8
                vf = [zero] * 8
                if row < valid_kv:
                    slot = (ring != 0).select(row % KV_CAP, row)
                    src_v = (slot * HKV + hkv) * 16 + load_c8
                    kw = _load_vec(kv_atom, 2, fx.Int32, k_div, src_v)
                    vw = _load_vec(kv_atom, 2, fx.Int32, v_div, src_v)
                    s_idx = (slot * HKV + hkv) * 4 + load_g
                    ks_f = KS[s_idx].to(fx.Float32)
                    vs_f = VS[s_idx].to(fx.Float32)
                    kf = [
                        _unpack_i8_f32(kw[0], 0) * ks_f,
                        _unpack_i8_f32(kw[0], 1) * ks_f,
                        _unpack_i8_f32(kw[0], 2) * ks_f,
                        _unpack_i8_f32(kw[0], 3) * ks_f,
                        _unpack_i8_f32(kw[1], 0) * ks_f,
                        _unpack_i8_f32(kw[1], 1) * ks_f,
                        _unpack_i8_f32(kw[1], 2) * ks_f,
                        _unpack_i8_f32(kw[1], 3) * ks_f,
                    ]
                    vf = [
                        _unpack_i8_f32(vw[0], 0) * vs_f,
                        _unpack_i8_f32(vw[0], 1) * vs_f,
                        _unpack_i8_f32(vw[0], 2) * vs_f,
                        _unpack_i8_f32(vw[0], 3) * vs_f,
                        _unpack_i8_f32(vw[1], 0) * vs_f,
                        _unpack_i8_f32(vw[1], 1) * vs_f,
                        _unpack_i8_f32(vw[1], 2) * vs_f,
                        _unpack_i8_f32(vw[1], 3) * vs_f,
                    ]
                dst4 = tk_idx * 32 + load_c8 * 2
                _store_vec(uni128, 4, fx.Float32,
                           fx.Vector.from_elements([kf[0], kf[1], kf[2], kf[3]], fx.Float32),
                           sk_div4, dst4)
                _store_vec(uni128, 4, fx.Float32,
                           fx.Vector.from_elements([kf[4], kf[5], kf[6], kf[7]], fx.Float32),
                           sk_div4, dst4 + 1)
                _store_vec(uni128, 4, fx.Float32,
                           fx.Vector.from_elements([vf[0], vf[1], vf[2], vf[3]], fx.Float32),
                           sv_div4, dst4)
                _store_vec(uni128, 4, fx.Float32,
                           fx.Vector.from_elements([vf[4], vf[5], vf[6], vf[7]], fx.Float32),
                           sv_div4, dst4 + 1)
            _wg_barrier()

            rem = valid_kv - t_base
            k_count = (rem < fx.Int32(tile_k)).select(rem, fx.Int32(tile_k))
            for tk2 in fx.range(0, k_count, 2):
                j0 = t_base + tk2
                j1 = j0 + fx.Int32(1)
                has1 = (tk2 + fx.Int32(1)) < k_count
                kf0 = _load_vec(uni128, 4, fx.Float32, sk_div4, tk2 * 32 + lane).to(fx.Float32)
                kf1 = _load_vec(uni128, 4, fx.Float32, sk_div4, (tk2 + fx.Int32(1)) * 32 + lane).to(fx.Float32)
                d0 = (qf * kf0).reduce(ReductionOp.ADD)
                d1 = (qf * kf1).reduce(ReductionOp.ADD)
                s0 = fx.coop.warp_sum(d0, width=32) * scale_l2
                s1 = fx.coop.warp_sum(d1, width=32) * scale_l2
                in0 = j0 >= lo_kv
                in1 = has1 & (j1 >= lo_kv)
                s0 = in0.select(s0, neg_big)
                s1 = in1.select(s1, neg_big)
                mc = (s0 > s1).select(s0, s1)
                m_new = (mc > m_prev).select(mc, m_prev)
                alpha = fmath.exp2(m_prev - m_new)
                p0 = in0.select(fmath.exp2(s0 - m_new), zero)
                p1 = in1.select(fmath.exp2(s1 - m_new), zero)
                l_prev = l_prev * alpha + (p0 + p1)
                m_prev = m_new
                vf0 = _load_vec(uni128, 4, fx.Float32, sv_div4, tk2 * 32 + lane).to(fx.Float32)
                vf1 = _load_vec(uni128, 4, fx.Float32, sv_div4, (tk2 + fx.Int32(1)) * 32 + lane).to(fx.Float32)
                o0 = o0 * alpha + p0 * vf0[0] + p1 * vf1[0]
                o1 = o1 * alpha + p0 * vf0[1] + p1 * vf1[1]
                o2 = o2 * alpha + p0 * vf0[2] + p1 * vf1[2]
                o3 = o3 * alpha + p0 * vf0[3] + p1 * vf1[3]
            _wg_barrier()

        inv_l = (l_prev > zero).select(fx.Float32(1.0) / l_prev, zero)
        out_f = fx.Vector.from_elements(
            [o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l], fx.Float32)
        _store_vec(q_atom64, 4, elem_ty, out_f.to(elem_ty), y_div, q_vidx)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer,
        KS: fx.Pointer, VS: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32,
        causal: fx.Int32, sliding_w: fx.Int32, ring: fx.Int32, has_seq_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_y = HQ // 4
        _kernel(
            Q, K, V, KS, VS, SEQ_LEN, Y, M, KV_CAP, HQ, HKV, scale,
            causal, sliding_w, ring, has_seq_len,
        ).launch(
            grid=(fx.max(M, fx.Int32(1)), grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(elem_ty, None, assumed_align=16)
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        p16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pi32, pi32, p16, p16, pi, pb,
            fx.Int32(16), fx.Int32(4096), fx.Int32(16), fx.Int32(2),
            fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(0), fx.Int32(0), fx.Int32(1),
            fx.Stream(None),
        )

    return launch, sample_args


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


def make_sdpa_kv_i8_wmma_launcher(
    dtype_str: str = "bf16",
    blk: int = 32,
    warps_per_cta: int = 8,
    block_size: int = 256,
    cache_mod: int = 1,
):
    """Direct BF16 WMMA FlashAttention-2 over persistent INT8 g32_fp16 KV (ring-capable).

    Reads INT8 K/V + FP16 per-group scales on the fly, dequantizes to BF16 in
    registers, and stages BF16 tiles in LDS for the existing FlashAttention-2
    WMMA pipeline. Causal + sliding-window masks operate on logical positions;
    ring layers wrap cache reads modulo KV_CAP.
    """
    assert dtype_str == "bf16"
    assert blk in (16, 32)
    assert block_size == 256
    assert warps_per_cta in (4, 8)
    n_k16 = blk // 16
    q_per_cta = warps_per_cta * 16
    D = 128
    k_stride = D + 8
    k_stride_v8 = k_stride // 8
    k_buf = blk * k_stride
    v_buf = (n_k16 * 2) * D * 8
    n_stages = 2
    k_lds_elems = k_buf * n_stages
    v_lds_elems = v_buf * n_stages
    k_buf_v8 = k_buf // 8
    v_buf_v8 = v_buf // 8
    n_vecs = blk * 16
    load_steps = (n_vecs + block_size - 1) // block_size
    elem_ty = fx.BFloat16
    ebits = 16
    log2e = 1.4426950408889634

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
    class PrefillI8WmmaShared:
        k_lds: fx.Array[elem_ty, k_lds_elems, 16]
        v_lds: fx.Array[elem_ty, v_lds_elems, 16]

    @flyc.kernel
    def _sdpa_kv_i8_wmma_kernel(
        Q: fx.Pointer, KC: fx.Pointer, VC: fx.Pointer,
        KS: fx.Pointer, VS: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32, ring: fx.Int32, has_seq_len: fx.Int32,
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

        S_k = KV_CAP
        if has_seq_len != 0:
            S_k = SEQ_LEN[0]
        s_raw = fx.max(S_k, fx.Int32(0))
        s_clamped = (ring != 0).select(s_raw, fx.min(s_raw, KV_CAP))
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
                for d16 in range_constexpr(8):
                    _store_vec(oa, 8, elem_ty, z8, y_div,
                               (q_m * HQ + q_h) * fx.Int32(16) + fx.Int32(d16 * 2) + lg)
        else:
            smem = fx.SharedAllocator().allocate(PrefillI8WmmaShared).peek()
            sk_div = fx.logical_divide(
                fx.make_view(smem.k_lds.ptr, fx.make_layout(k_lds_elems, 1)), fx.make_layout(8, 1))
            sv_div = fx.logical_divide(
                fx.make_view(smem.v_lds.ptr, fx.make_layout(v_lds_elems, 1)), fx.make_layout(8, 1))
            q_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M * HQ * D, 1))),
                fx.make_layout(8, 1))
            kc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(KC, fx.make_layout(KV_CAP * HKV * 32, 1))),
                fx.make_layout(2, 1))
            vc_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(fx.make_view(VC, fx.make_layout(KV_CAP * HKV * 32, 1))),
                fx.make_layout(2, 1))
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), ebits)
            kv_i8_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(cache_mod), 32)
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)

            z_bf = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
            q_regs = []
            q_vbase = (q_m * HQ + q_h) * fx.Int32(16) + lg
            for d16 in range_constexpr(8):
                qv = z_bf
                if q_valid:
                    qv = _load_vec(q_atom, 8, elem_ty, q_div, q_vbase + fx.Int32(d16 * 2))
                q_regs.append(qv)

            z_f = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            o_cur = [z_f for _ in range_constexpr(8)]
            m_old = neg
            l_old = zero_f
            scale_l2 = scale * fx.Float32(log2e)
            last_vc = fx.max(t_end - fx.Int32(1), zero_i)

            k_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]
            v_regs = [fx.make_rmem_tensor(8, elem_ty) for _ in range(load_steps)]

            def _issue_kv(base_row, kr, vr):
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        raw = base_row + tk
                        kv_r = (raw < t_end).select(raw, last_vc)
                        slot = (ring != 0).select(kv_r % KV_CAP, kv_r)
                        row = slot * HKV + hkv
                        src = row * fx.Int32(16) + c8
                        s_idx = row * fx.Int32(4) + (c8 // fx.Int32(4))
                        kw = _load_vec(kv_i8_atom, 2, fx.Int32, kc_div, src)
                        vw = _load_vec(kv_i8_atom, 2, fx.Int32, vc_div, src)
                        ks_f = KS[s_idx].to(fx.Float32)
                        vs_f = VS[s_idx].to(fx.Float32)
                        fx.memref_store_vec(_dequant_8_i8_to_bf16(kw[0], kw[1], ks_f), kr[st])
                        fx.memref_store_vec(_dequant_8_i8_to_bf16(vw[0], vw[1], vs_f), vr[st])

            def _store_kv(kr, vr, stage):
                k_off = stage * fx.Int32(k_buf_v8)
                v_off = stage * fx.Int32(v_buf)
                for st in range_constexpr(load_steps):
                    vid = fx.Int32(st * block_size) + tid
                    if vid < fx.Int32(n_vecs):
                        tk = vid // fx.Int32(16)
                        c8 = vid % fx.Int32(16)
                        fx.copy(uni128, kr[st],
                                fx.slice(sk_div, (None, k_off + tk * fx.Int32(k_stride_v8) + c8)))
                        tk_grp = tk // fx.Int32(8)
                        k_in_8 = tk % fx.Int32(8)
                        vv = fx.memref_load_vec(vr[st])
                        bp = smem.v_lds.ptr + v_off + (tk_grp * fx.Int32(D) + c8 * fx.Int32(8)) * fx.Int32(8) + k_in_8
                        for e in range_constexpr(8):
                            bp[fx.Int32(e * 8)] = vv[e]

            def _run_blk(blk_base, m_in, l_in, o_in, stage):
                oc = [o_in[i] for i in range_constexpr(8)]
                m_out = m_in
                l_out = l_in
                if w_active:
                    k_off = stage * fx.Int32(k_buf_v8)
                    v_off_v8 = stage * fx.Int32(v_buf_v8)
                    fx.rocdl.sched_barrier(0)
                    sacc = [z_f for _ in range_constexpr(n_k16)]
                    for d16 in range_constexpr(8):
                        qv = q_regs[d16]
                        c_off = fx.Int32(d16 * 2) + lg
                        for t in range_constexpr(n_k16):
                            kv = _load_vec(uni128, 8, elem_ty, sk_div,
                                           k_off + (fx.Int32(t * 16) + lw) * fx.Int32(k_stride_v8) + c_off)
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
                    alpha_v = [fx.shuffle_idx(alpha, lg * fx.Int32(8) + fx.Int32(e), width=32)
                               for e in range_constexpr(8)]
                    for d16 in range_constexpr(8):
                        oc[d16] = fx.Vector.from_elements(
                            [oc[d16][e] * alpha_v[e] for e in range_constexpr(8)], fx.Float32)

                    p_arr = []
                    p_sum = zero_f
                    for t in range_constexpr(n_k16):
                        pvs = [blk_valid.select(_fast_exp2(sacc[t][e] - m_eff), zero_f)
                               for e in range_constexpr(8)]
                        p_sum = p_sum + ((pvs[0] + pvs[1]) + (pvs[2] + pvs[3])) + (
                            (pvs[4] + pvs[5]) + (pvs[6] + pvs[7]))
                        p_arr.append(fx.Vector.from_elements(pvs, fx.Float32).to(elem_ty))

                    fx.rocdl.sched_barrier(0)
                    for d16 in range_constexpr(8):
                        d_ch = fx.Int32(d16 * 16) + lw
                        acc_d = oc[d16]
                        for t in range_constexpr(n_k16):
                            v_grp = fx.Int32(t * 2) + lg
                            vv = _load_vec(uni128, 8, elem_ty, sv_div,
                                           v_off_v8 + v_grp * fx.Int32(D) + d_ch)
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
            for t_base in fx.range(t_begin, t_end, blk):
                t_next = t_base + tk_c
                has_next = t_next < t_end
                if has_next:
                    _issue_kv(t_next, k_regs, v_regs)
                cur_s = st_idx & fx.Int32(1)
                m_old, l_old, o_cur = _run_blk(t_base, m_old, l_old, o_cur, cur_s)
                if has_next:
                    _store_kv(k_regs, v_regs, (st_idx + fx.Int32(1)) & fx.Int32(1))
                    _wg_barrier()
                st_idx = st_idx + fx.Int32(1)

            if w_active:
                inv_l = (l_old > zero_f).select(fx.Float32(1.0) / l_old, zero_f)
                ilv = [fx.shuffle_idx(inv_l, lg * fx.Int32(8) + fx.Int32(e), width=32)
                       for e in range_constexpr(8)]
                for e in range_constexpr(8):
                    r_e = row_base + w_safe * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)
                    if r_e < total_qg:
                        m_e = r_e // G
                        h_e = hkv * G + (r_e - m_e * G)
                        by = Y + (m_e * HQ + h_e) * fx.Int32(D) + lw
                        il = ilv[e]
                        for d16 in range_constexpr(8):
                            by[fx.Int32(d16 * 16)] = (o_cur[d16][e] * il).to(elem_ty)

    @flyc.jit
    def launch(
        Q: fx.Pointer, KC: fx.Pointer, VC: fx.Pointer,
        KS: fx.Pointer, VS: fx.Pointer, SEQ_LEN: fx.Pointer,
        Y: fx.Pointer, M: fx.Int32, KV_CAP: fx.Int32,
        HQ: fx.Int32, HKV: fx.Int32, scale: fx.Float32, causal: fx.Int32,
        sliding_w: fx.Int32, ring: fx.Int32, has_seq_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        G = HQ // HKV
        q_blks = (M * G + fx.Int32(q_per_cta - 1)) // fx.Int32(q_per_cta)
        _sdpa_kv_i8_wmma_kernel(
            Q, KC, VC, KS, VS, SEQ_LEN, Y, M, KV_CAP, HQ, HKV,
            scale, causal, sliding_w, ring, has_seq_len,
        ).launch(grid=(q_blks * HKV, 1, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        ph = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            pb, pi32, pi32, ph, ph, pi, pb,
            fx.Int32(768), fx.Int32(4096), fx.Int32(16), fx.Int32(4),
            fx.Float32(0.0883883476), fx.Int32(1), fx.Int32(0), fx.Int32(0), fx.Int32(1),
            fx.Stream(None),
        )

    return launch, sample_args
