"""Native lossless NVFP4 (E2M1 + FP8 E4M3 g16 + per-expert outer scale) W4A8 kernels for gfx1201.

Exact zero-requantization-error decode via register byte-LUT (`v_perm_b32` + sign select):
  2 * E2M1(n) in {0, +/-1, +/-2, +/-3, +/-4, +/-6, +/-8, +/-12} -> exact signed int8!
  dot(x_i8[g16], e2m1[g16]) = 0.5 * sdot4_4x(x_i8[g16], e2m1_x2_i8[g16])

The factor 0.5 is folded into `outer[e] = amax[e] / (2.0 * 2688.0)` at pack time.
Scale bytes use native RDNA4 `rocdl.cvt_f32_fp8` (E4M3FN -> FP32).
Zero LDS lookup tables, zero __syncthreads(), zero x_sum subtraction!

Wire layout (matches Inkling-2-Mini / ModelOpt safetensors directly):
  W:     [E, N, K/2]  uint8 (viewed as int32 [E, N, K/8]), low nibble = even k
  WS:    [E, N, K/16] uint8 (E4M3FN, plain row-major; 2 bytes = 1 uint16 per 32 weights)
  OUTER: [E]          fp32  (pre-folded 0.5 * amax[e] / denom)
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf

from linear_i4_w4a8 import _LOG2E, _i32_to_f32, _load_vec, _scf_for, _sdot4_i32, _shrui_i32, _silu
from nvfp4_scale import (
    load_packed_scale_meta,
    load_packed_scale_word,
    load_packed_scale_word_with_meta,
    packed_scale_offsets,
)


_LO_HI = 0x0C080604  # {4, 6, 8, 12}
_LO_LO = 0x03020100  # {0, 1, 2, 3}
_HI_HI = 0xF4F8FAFC  # {-4, -6, -8, -12}
_HI_LO = 0xFDFEFF00  # {0, -1, -2, -3}  (code 8 = -0.0 -> 0)


def _perm_b32(src0: fx.Int32, src1: fx.Int32, sel: fx.Int32) -> fx.Int32:
    i32 = ir.IntegerType.get_signless(32)
    res = llvm.inline_asm(
        i32,
        [src0.ir_value(), src1.ir_value(), sel.ir_value()],
        "v_perm_b32 $0, $1, $2, $3",
        "=v,v,v,v",
        has_side_effects=False,
    )
    return fx.Int32(res)


def _cvt_fp8_f32(word: fx.Int32, byte_sel: int) -> fx.Float32:
    return fx.Float32(rocdl.cvt_f32_fp8(ir.F32Type.get(), word.ir_value(), byte_sel))


def _bfi_b32(mask: fx.Int32, a: fx.Int32, b: fx.Int32) -> fx.Int32:
    """Bitfield insert: (mask & a) | (~mask & b)."""
    i32 = ir.IntegerType.get_signless(32)
    res = llvm.inline_asm(
        i32,
        [mask.ir_value(), a.ir_value(), b.ir_value()],
        "v_bfi_b32 $0, $1, $2, $3",
        "=v,v,v,v",
        has_side_effects=False,
    )
    return fx.Int32(res)


def _decode_nvfp4_4(n4: fx.Int32, lo_hi: fx.Int32, lo_lo: fx.Int32,
                    hi_hi: fx.Int32, hi_lo: fx.Int32) -> fx.Int32:
    """Decodes 4 packed 4-bit E2M1 codes in low nibbles of bytes into 4 signed int8 (= 2*E2M1)."""
    m = n4 & fx.Int32(0x07070707)
    sm = _perm_b32(fx.Int32(-1), fx.Int32(0), _shrui_i32(n4 & fx.Int32(0x08080808), 1))
    ul = _perm_b32(lo_hi, lo_lo, m)
    uh = _perm_b32(hi_hi, hi_lo, m)
    return _bfi_b32(sm, uh, ul)


def _deinterleave_x2(x0: fx.Int32, x1: fx.Int32):
    """Packs [x0,x1,x2,x3], [x4,x5,x6,x7] -> even=[x0,x2,x4,x6], odd=[x1,x3,x5,x7]."""
    xe = _perm_b32(x1, x0, fx.Int32(0x06040200))
    xo = _perm_b32(x1, x0, fx.Int32(0x07050301))
    return xe, xo


def _dot_g16_nvfp4(
    w0: fx.Int32,
    w1: fx.Int32,
    xe0: fx.Int32,
    xo0: fx.Int32,
    xe1: fx.Int32,
    xo1: fx.Int32,
    lo_hi: fx.Int32,
    lo_lo: fx.Int32,
    hi_hi: fx.Int32,
    hi_lo: fx.Int32,
) -> fx.Int32:
    """Exact int32 dot product of 16 packed E2M1 weights (w0, w1 = 8 B) with 16 int8 activations."""
    nib_m = fx.Int32(0x0F0F0F0F)
    we0 = _decode_nvfp4_4(w0 & nib_m, lo_hi, lo_lo, hi_hi, hi_lo)
    wo0 = _decode_nvfp4_4(_shrui_i32(w0, 4) & nib_m, lo_hi, lo_lo, hi_hi, hi_lo)
    we1 = _decode_nvfp4_4(w1 & nib_m, lo_hi, lo_lo, hi_hi, hi_lo)
    wo1 = _decode_nvfp4_4(_shrui_i32(w1, 4) & nib_m, lo_hi, lo_lo, hi_hi, hi_lo)
    acc = _sdot4_i32(xe0, we0, fx.Int32(0))
    acc = _sdot4_i32(xo0, wo0, acc)
    acc = _sdot4_i32(xe1, we1, acc)
    acc = _sdot4_i32(xo1, wo1, acc)
    return acc


def _tanh_f32(x: fx.Float32) -> fx.Float32:
    # tanh(x) = (exp2(2*log2e*x) - 1) / (exp2(2*log2e*x) + 1), clamped to avoid Inf/Inf.
    cx = fx.max(fx.min(x, fx.Float32(10.0)), fx.Float32(-10.0))
    e = fmath.exp2(cx * fx.Float32(2.0 * _LOG2E))
    return (e - fx.Float32(1.0)) / (e + fx.Float32(1.0))


def _softcap_swiglu(g: fx.Float32, u: fx.Float32, gcap: fx.Float32, ucap: fx.Float32) -> fx.Float32:
    # Inkling2LoopSoftcappedSwiGLU: sigmoid sees the RAW gate; softcaps bound only linear gate & up.
    gc = (gcap > fx.Float32(0.0)).select(gcap * _tanh_f32(g / gcap), g)
    uc = (ucap > fx.Float32(0.0)).select(ucap * _tanh_f32(u / ucap), u)
    sig_g = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2(fx.max(fx.min(g, fx.Float32(40.0)), fx.Float32(-40.0)) * fx.Float32(-_LOG2E)))
    return gc * sig_g * uc


def _group_sum_f32(val: fx.Float32, lane_group: int) -> fx.Float32:
    v = val
    d = lane_group // 2
    while d >= 1:
        v = v + fx.shuffle_xor(v, d, width=32)
        d //= 2
    return v


def _emit_u16_scale_pair(ws_ptr: fx.Pointer, byte_idx_even: fx.Int32):
    """Loads 2 consecutive E4M3 bytes at even byte offset `byte_idx_even` and converts to (f32, f32)."""
    # View ws_ptr as uint32 pointer: 4 bytes per word.
    word_idx = _shrui_i32(byte_idx_even, 2)
    word = ws_ptr[word_idx]
    hi_half = (byte_idx_even & fx.Int32(2)) != fx.Int32(0)
    s0_lo = _cvt_fp8_f32(word, 0)
    s1_lo = _cvt_fp8_f32(word, 1)
    s0_hi = _cvt_fp8_f32(word, 2)
    s1_hi = _cvt_fp8_f32(word, 3)
    return hi_half.select(s0_hi, s0_lo), hi_half.select(s1_hi, s1_lo)


def make_nvfp4_moe_w13_silu_launcher(
    dtype_str: str = "bf16",
    lane_group: int = 8,
    rows_per_warp: int = 4,
    warps_per_block: int = 4,
    cache_mod: int = 3,
    ilp: int = 2,
    use_act_g: int = 0,  # 0 = per-token (1 xs/token), 32/128 = per-group
    packed: int = 0,
):
    """Fused MoE NVFP4 W4A8 w13 (interleaved gate/up) + SoftcappedSwiGLU -> BF16 [M, top_k, I].

    Requirements:
      - K % (lane_group * 32) == 0 (for K=2304: lane_group=8 gives 9 exact uint4 chunks/row!)
      - rows_per_warp % 2 == 0 (adjacent interleaved gate/up rows handled together in registers)
      - N = 2*I divisible by (warps_per_block * rows_per_warp) or guarded by bounds check.
    """
    assert dtype_str == "bf16"
    assert lane_group in (4, 8, 16, 32)
    assert rows_per_warp % 2 == 0
    assert ilp in (1, 2)
    warps_per_block = int(warps_per_block)
    block_size = warps_per_block * 32
    sub_rows = 32 // lane_group  # rows processed simultaneously per warp pass
    assert rows_per_warp % sub_rows == 0 or sub_rows >= 1
    assert 32 % lane_group == 0
    rows_per_pass = min(rows_per_warp, sub_rows)
    passes = rows_per_warp // rows_per_pass
    # Actually simplest fast mapping: each sub-lane group `lg_id` owns `rows_per_group` rows!
    rows_per_group = rows_per_warp * lane_group // 32
    assert rows_per_group >= 1 and rows_per_group % 2 == 0
    groups_per_warp = 32 // lane_group
    # Check: groups_per_warp * rows_per_group == rows_per_warp
    assert groups_per_warp * rows_per_group == rows_per_warp
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _w13_kernel(
        XQ: fx.Pointer,         # int32 [M, K/4]
        XS: fx.Pointer,         # fp32  [M, K/act_g] (or [M] when use_act_g == 0)
        IDS: fx.Pointer,        # int32 [M, top_k]
        W13: fx.Pointer,        # int32 [E, 2*I, K/8]
        WS13: fx.Pointer,       # int32 [E, 2*I, K/64] (E4M3 bytes packed 4/word)
        OUTER: fx.Pointer,      # fp32  [E] (pre-folded 0.5 * amax[e] / denom)
        MID: fx.Pointer,        # bf16  [M * top_k, I]
        M: fx.Int32,
        top_k: fx.Int32,
        I: fx.Int32,
        K: fx.Int32,
        act_g: fx.Int32,
        gate_cap: fx.Float32,
        up_cap: fx.Float32,
        E: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg_id = lane // fx.Int32(lane_group)
        lg_lane = lane & fx.Int32(lane_group - 1)

        N = I + I
        mk = fx.block_idx.y
        m = mk // top_k
        e = IDS[mk]
        # Base row in [0, 2*I) for this lane group
        row_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp) + lg_id * fx.Int32(rows_per_group)

        if mk < M * top_k and row_base < N and e >= fx.Int32(0) and e < E:
            k_u4 = _shrui_i32(K, 3)         # int32 words per row in W13 (32 weights = 4 int32 words)
            k_x = _shrui_i32(K, 2)          # int32 words per row in XQ (4 int8 = 1 int32 word)
            k_s_u32 = _shrui_i32(K, 6)      # int32 words per row in WS13 (64 weights = 4 scale bytes = 1 int32)
            # Total elements for buffer descriptors (signed i32 safe for Inkling E=128).
            w_tot = E * N * k_u4
            x_tot = M * k_x
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W13, fx.make_layout(w_tot, 1)))
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(x_tot, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

            lo_hi = fx.Int32(_LO_HI)
            lo_lo = fx.Int32(_LO_LO)
            hi_hi = fx.Int32(_HI_HI)
            hi_lo = fx.Int32(_HI_LO)

            # Row bases in u4 (32-weight) units and scale uint16 units.
            k_chunks = _shrui_i32(K, 5)     # K / 32 (72 for K=2304)
            w_e_row0 = (e * N + row_base) * k_chunks
            ws_e_row0 = (e * N + row_base) * k_s_u32
            ws_row_e0 = e * N + row_base
            if const_expr(packed != 0):
                ws_base_w, ws_offs_w, ws_data_w = packed_scale_offsets(WS13)
                ws_meta = [
                    load_packed_scale_meta(WS13, ws_base_w, ws_offs_w, ws_row_e0 + fx.Int32(r))
                    for r in range_constexpr(rows_per_group)
                ]
            x_row_u4 = m * (k_chunks * fx.Int32(2))
            step = fx.Int32(lane_group)
            xs_row = m * (K // act_g) if const_expr(use_act_g != 0) else m

            def _body_step(g, accs):
                # Load 32 int8 activations = 2 x uint4 -> deinterleave to 4 pairs (xe, xo).
                xg0 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2))
                xg1 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2) + fx.Int32(1))
                xe0, xo0 = _deinterleave_x2(xg0[0], xg0[1])
                xe1, xo1 = _deinterleave_x2(xg0[2], xg0[3])
                xe2, xo2 = _deinterleave_x2(xg1[0], xg1[1])
                xe3, xo3 = _deinterleave_x2(xg1[2], xg1[3])

                # Issue ALL weight uint4 loads upfront for memory-level parallelism (MLP)!
                wv_list = []
                ws_list = []
                for r in range_constexpr(rows_per_group):
                    wv_list.append(_load_vec(w_atom, 4, fx.Int32, w_d, w_e_row0 + fx.Int32(r) * k_chunks + g))
                    if const_expr(packed != 0):
                        mc, mo, mb = ws_meta[r]
                        ws_word = load_packed_scale_word_with_meta(
                            WS13, ws_data_w, mc, mo, mb, _shrui_i32(g, 1))
                    else:
                        ws_word = WS13[ws_e_row0 + fx.Int32(r) * k_s_u32 + _shrui_i32(g, 1)]
                    ws_list.append(ws_word)

                is_hi = (g & fx.Int32(1)) != fx.Int32(0)
                if const_expr(use_act_g != 0):
                    xs_v = XS[xs_row + _shrui_i32(g * fx.Int32(32), 5 if use_act_g == 32 else 7)]
                nxt = []
                for r in range_constexpr(rows_per_group):
                    wv = wv_list[r]
                    sw = ws_list[r]
                    s0 = is_hi.select(_cvt_fp8_f32(sw, 2), _cvt_fp8_f32(sw, 0))
                    s1 = is_hi.select(_cvt_fp8_f32(sw, 3), _cvt_fp8_f32(sw, 1))
                    d0 = _dot_g16_nvfp4(wv[0], wv[1], xe0, xo0, xe1, xo1, lo_hi, lo_lo, hi_hi, hi_lo)
                    d1 = _dot_g16_nvfp4(wv[2], wv[3], xe2, xo2, xe3, xo3, lo_hi, lo_lo, hi_hi, hi_lo)
                    term = _i32_to_f32(d0) * s0 + _i32_to_f32(d1) * s1
                    if const_expr(use_act_g != 0):
                        term = term * xs_v
                    nxt.append(accs[r] + term)
                return nxt

            def _body_ilp2(g, accs):
                # 2 x 32-weight chunks in flight per iteration.
                g2 = g + step
                xa0 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2))
                xa1 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2) + fx.Int32(1))
                xb0 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g2 * fx.Int32(2))
                xb1 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g2 * fx.Int32(2) + fx.Int32(1))
                wa_list, wb_list, wsa_list, wsb_list = [], [], [], []
                for r in range_constexpr(rows_per_group):
                    rb = w_e_row0 + fx.Int32(r) * k_chunks
                    wsb = ws_e_row0 + fx.Int32(r) * k_s_u32
                    wa_list.append(_load_vec(w_atom, 4, fx.Int32, w_d, rb + g))
                    wb_list.append(_load_vec(w_atom, 4, fx.Int32, w_d, rb + g2))
                    if const_expr(packed != 0):
                        mc, mo, mb = ws_meta[r]
                        wsa_list.append(load_packed_scale_word_with_meta(
                            WS13, ws_data_w, mc, mo, mb, _shrui_i32(g, 1)))
                        wsb_list.append(load_packed_scale_word_with_meta(
                            WS13, ws_data_w, mc, mo, mb, _shrui_i32(g2, 1)))
                    else:
                        wsa_list.append(WS13[wsb + _shrui_i32(g, 1)])
                        wsb_list.append(WS13[wsb + _shrui_i32(g2, 1)])

                ae0, ao0 = _deinterleave_x2(xa0[0], xa0[1])
                ae1, ao1 = _deinterleave_x2(xa0[2], xa0[3])
                ae2, ao2 = _deinterleave_x2(xa1[0], xa1[1])
                ae3, ao3 = _deinterleave_x2(xa1[2], xa1[3])
                be0, bo0 = _deinterleave_x2(xb0[0], xb0[1])
                be1, bo1 = _deinterleave_x2(xb0[2], xb0[3])
                be2, bo2 = _deinterleave_x2(xb1[0], xb1[1])
                be3, bo3 = _deinterleave_x2(xb1[2], xb1[3])

                hia = (g & fx.Int32(1)) != fx.Int32(0)
                hib = (g2 & fx.Int32(1)) != fx.Int32(0)
                if const_expr(use_act_g != 0):
                    sh = 5 if use_act_g == 32 else 7
                    xsa = XS[xs_row + _shrui_i32(g * fx.Int32(32), sh)]
                    xsb = XS[xs_row + _shrui_i32(g2 * fx.Int32(32), sh)]
                nxt = []
                for r in range_constexpr(rows_per_group):
                    wa, wb = wa_list[r], wb_list[r]
                    swa, swb = wsa_list[r], wsb_list[r]
                    sa0 = hia.select(_cvt_fp8_f32(swa, 2), _cvt_fp8_f32(swa, 0))
                    sa1 = hia.select(_cvt_fp8_f32(swa, 3), _cvt_fp8_f32(swa, 1))
                    sb0 = hib.select(_cvt_fp8_f32(swb, 2), _cvt_fp8_f32(swb, 0))
                    sb1 = hib.select(_cvt_fp8_f32(swb, 3), _cvt_fp8_f32(swb, 1))
                    da0 = _dot_g16_nvfp4(wa[0], wa[1], ae0, ao0, ae1, ao1, lo_hi, lo_lo, hi_hi, hi_lo)
                    da1 = _dot_g16_nvfp4(wa[2], wa[3], ae2, ao2, ae3, ao3, lo_hi, lo_lo, hi_hi, hi_lo)
                    db0 = _dot_g16_nvfp4(wb[0], wb[1], be0, bo0, be1, bo1, lo_hi, lo_lo, hi_hi, hi_lo)
                    db1 = _dot_g16_nvfp4(wb[2], wb[3], be2, bo2, be3, bo3, lo_hi, lo_lo, hi_hi, hi_lo)
                    ta = _i32_to_f32(da0) * sa0 + _i32_to_f32(da1) * sa1
                    tb = _i32_to_f32(db0) * sb0 + _i32_to_f32(db1) * sb1
                    if const_expr(use_act_g != 0):
                        ta = ta * xsa
                        tb = tb * xsb
                    nxt.append(accs[r] + ta + tb)
                return nxt

            zeros = [fx.Float32(0.0) for _ in range_constexpr(rows_per_group)]
            if const_expr(ilp == 2):
                step2 = step + step
                pair_count = (k_chunks // step2) * step2
                accs = _scf_for(lg_lane, pair_count, step2, zeros, _body_ilp2)
                tail_start = lg_lane + pair_count
                accs = _scf_for(tail_start, k_chunks, step, accs, _body_step)
            else:
                accs = _scf_for(lg_lane, k_chunks, step, zeros, _body_step)

            outer_v = OUTER[e]
            if const_expr(use_act_g == 0):
                outer_v = outer_v * XS[m]

            out_base = mk * I + _shrui_i32(row_base, 1)
            for p_i in range_constexpr(rows_per_group // 2):
                g_val = _group_sum_f32(accs[p_i * 2], lane_group) * outer_v
                u_val = _group_sum_f32(accs[p_i * 2 + 1], lane_group) * outer_v
                if lg_lane == fx.Int32(0):
                    MID[out_base + fx.Int32(p_i)] = _softcap_swiglu(g_val, u_val, gate_cap, up_cap).to(elem_ty)

    @flyc.jit
    def launch(
        XQ: fx.Pointer,
        XS: fx.Pointer,
        IDS: fx.Pointer,
        W13: fx.Pointer,
        WS13: fx.Pointer,
        OUTER: fx.Pointer,
        MID: fx.Pointer,
        M: fx.Int32,
        top_k: fx.Int32,
        I: fx.Int32,
        K: fx.Int32,
        act_g: fx.Int32,
        gate_cap: fx.Float32,
        up_cap: fx.Float32,
        E: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        N = I + I
        rpcta = fx.Int32(warps_per_block * rows_per_warp)
        gx = (N + rpcta - fx.Int32(1)) // rpcta
        _w13_kernel(
            XQ, XS, IDS, W13, WS13, OUTER, MID,
            M, top_k, I, K, act_g, gate_cap, up_cap, E,
        ).launch(grid=(gx, M * top_k, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(elem_ty, None, assumed_align=16)
        return (
            pi, pf, pi, pi, pi, pf, pb,
            fx.Int32(1), fx.Int32(8), fx.Int32(1152), fx.Int32(2304),
            fx.Int32(2304), fx.Float32(4.0), fx.Float32(25.0), fx.Int32(128),
            fx.Stream(None),
        )

    return launch, sample_args


def make_nvfp4_moe_w2_launcher(
    dtype_str: str = "bf16",
    lane_group: int = 4,
    rows_per_warp: int = 8,
    warps_per_block: int = 4,
    cache_mod: int = 3,
    ilp: int = 2,
    use_act_g: int = 0,
    fused_reduce: int = 0,
    packed: int = 0,
):
    """NVFP4 W4A8 w2 projection:
      - fused_reduce=0: writes [M*top_k, H] BF16 (grid.y = M*top_k; max occupancy!)
      - fused_reduce=1: loops top_k experts and writes weighted sum [M, H] BF16 (1 launch!)
    """
    assert dtype_str == "bf16"
    assert lane_group in (4, 8, 16, 32)
    assert ilp in (1, 2)
    block_size = warps_per_block * 32
    groups_per_warp = 32 // lane_group
    rows_per_group = rows_per_warp * lane_group // 32
    assert rows_per_group >= 1 and groups_per_warp * rows_per_group == rows_per_warp
    elem_ty = fx.BFloat16

    @flyc.kernel
    def _w2_kernel(
        XQ: fx.Pointer,         # int32 [M * top_k, K/4]
        XS: fx.Pointer,         # fp32  [M * top_k, K/act_g] (or [M*top_k])
        IDS: fx.Pointer,        # int32 [M, top_k]
        WEIGHTS: fx.Pointer,    # fp32  [M, top_k]
        W2: fx.Pointer,         # int32 [E, H, K/8]
        WS2: fx.Pointer,        # int32 [E, H, K/64]
        OUTER: fx.Pointer,      # fp32  [E]
        OUT: fx.Pointer,        # bf16  [M*top_k, H] (fused=0) or [M, H] (fused=1)
        M: fx.Int32,
        top_k: fx.Int32,
        H: fx.Int32,
        K: fx.Int32,
        act_g: fx.Int32,
        E: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg_id = lane // fx.Int32(lane_group)
        lg_lane = lane & fx.Int32(lane_group - 1)

        row_base = (fx.block_idx.x * fx.Int32(warps_per_block) + warp) * fx.Int32(rows_per_warp) + lg_id * fx.Int32(rows_per_group)
        y_idx = fx.block_idx.y

        if row_base < H:
            k_u4 = _shrui_i32(K, 3)
            k_x = _shrui_i32(K, 2)
            k_s_u32 = _shrui_i32(K, 6)
            k_chunks = _shrui_i32(K, 5)
            w_tot = E * H * k_u4
            x_tot = M * top_k * k_x
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W2, fx.make_layout(w_tot, 1)))
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(x_tot, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_mod), 32)
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            lo_hi = fx.Int32(_LO_HI)
            lo_lo = fx.Int32(_LO_LO)
            hi_hi = fx.Int32(_HI_HI)
            hi_lo = fx.Int32(_HI_LO)
            step = fx.Int32(lane_group)
            if const_expr(packed != 0):
                ws_base_w, ws_offs_w, ws_data_w = packed_scale_offsets(WS2)

            def _run_one_slot(mk_i, accs_in):
                e = IDS[mk_i]
                rw = WEIGHTS[mk_i]
                outer_v = OUTER[e]
                if const_expr(use_act_g == 0):
                    outer_v = outer_v * XS[mk_i]
                if const_expr(fused_reduce != 0):
                    outer_v = outer_v * rw
                w_e_row0 = (e * H + row_base) * k_chunks
                ws_e_row0 = (e * H + row_base) * k_s_u32
                ws_row_e0 = e * H + row_base
                if const_expr(packed != 0):
                    ws_meta = [
                        load_packed_scale_meta(WS2, ws_base_w, ws_offs_w, ws_row_e0 + fx.Int32(r))
                        for r in range_constexpr(rows_per_group)
                    ]
                x_row_u4 = mk_i * (k_chunks * fx.Int32(2))
                xs_row = mk_i * (K // act_g) if const_expr(use_act_g != 0) else mk_i

                def _b1(g, accs):
                    xg0 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2))
                    xg1 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2) + fx.Int32(1))
                    wv_list, ws_list = [], []
                    for r in range_constexpr(rows_per_group):
                        wv_list.append(_load_vec(w_atom, 4, fx.Int32, w_d, w_e_row0 + fx.Int32(r) * k_chunks + g))
                        if const_expr(packed != 0):
                            mc, mo, mb = ws_meta[r]
                            ws_list.append(load_packed_scale_word_with_meta(
                                WS2, ws_data_w, mc, mo, mb, _shrui_i32(g, 1)))
                        else:
                            ws_list.append(WS2[ws_e_row0 + fx.Int32(r) * k_s_u32 + _shrui_i32(g, 1)])
                    xe0, xo0 = _deinterleave_x2(xg0[0], xg0[1])
                    xe1, xo1 = _deinterleave_x2(xg0[2], xg0[3])
                    xe2, xo2 = _deinterleave_x2(xg1[0], xg1[1])
                    xe3, xo3 = _deinterleave_x2(xg1[2], xg1[3])
                    is_hi = (g & fx.Int32(1)) != fx.Int32(0)
                    if const_expr(use_act_g != 0):
                        sh = 5 if use_act_g == 32 else 7
                        xs_v = XS[xs_row + _shrui_i32(g * fx.Int32(32), sh)]
                    nxt = []
                    for r in range_constexpr(rows_per_group):
                        wv, sw = wv_list[r], ws_list[r]
                        s0 = is_hi.select(_cvt_fp8_f32(sw, 2), _cvt_fp8_f32(sw, 0))
                        s1 = is_hi.select(_cvt_fp8_f32(sw, 3), _cvt_fp8_f32(sw, 1))
                        d0 = _dot_g16_nvfp4(wv[0], wv[1], xe0, xo0, xe1, xo1, lo_hi, lo_lo, hi_hi, hi_lo)
                        d1 = _dot_g16_nvfp4(wv[2], wv[3], xe2, xo2, xe3, xo3, lo_hi, lo_lo, hi_hi, hi_lo)
                        term = _i32_to_f32(d0) * s0 + _i32_to_f32(d1) * s1
                        if const_expr(use_act_g != 0):
                            term = term * xs_v
                        nxt.append(accs[r] + term)
                    return nxt

                def _b2(g, accs):
                    g2 = g + step
                    xa0 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2))
                    xa1 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g * fx.Int32(2) + fx.Int32(1))
                    xb0 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g2 * fx.Int32(2))
                    xb1 = _load_vec(x_atom, 4, fx.Int32, x_d, x_row_u4 + g2 * fx.Int32(2) + fx.Int32(1))
                    wa_list, wb_list, wsa_list, wsb_list = [], [], [], []
                    for r in range_constexpr(rows_per_group):
                        rb = w_e_row0 + fx.Int32(r) * k_chunks
                        wsb = ws_e_row0 + fx.Int32(r) * k_s_u32
                        wa_list.append(_load_vec(w_atom, 4, fx.Int32, w_d, rb + g))
                        wb_list.append(_load_vec(w_atom, 4, fx.Int32, w_d, rb + g2))
                        if const_expr(packed != 0):
                            mc, mo, mb = ws_meta[r]
                            wsa_list.append(load_packed_scale_word_with_meta(
                                WS2, ws_data_w, mc, mo, mb, _shrui_i32(g, 1)))
                            wsb_list.append(load_packed_scale_word_with_meta(
                                WS2, ws_data_w, mc, mo, mb, _shrui_i32(g2, 1)))
                        else:
                            wsa_list.append(WS2[wsb + _shrui_i32(g, 1)])
                            wsb_list.append(WS2[wsb + _shrui_i32(g2, 1)])
                    ae0, ao0 = _deinterleave_x2(xa0[0], xa0[1])
                    ae1, ao1 = _deinterleave_x2(xa0[2], xa0[3])
                    ae2, ao2 = _deinterleave_x2(xa1[0], xa1[1])
                    ae3, ao3 = _deinterleave_x2(xa1[2], xa1[3])
                    be0, bo0 = _deinterleave_x2(xb0[0], xb0[1])
                    be1, bo1 = _deinterleave_x2(xb0[2], xb0[3])
                    be2, bo2 = _deinterleave_x2(xb1[0], xb1[1])
                    be3, bo3 = _deinterleave_x2(xb1[2], xb1[3])
                    hia = (g & fx.Int32(1)) != fx.Int32(0)
                    hib = (g2 & fx.Int32(1)) != fx.Int32(0)
                    if const_expr(use_act_g != 0):
                        sh = 5 if use_act_g == 32 else 7
                        xsa = XS[xs_row + _shrui_i32(g * fx.Int32(32), sh)]
                        xsb = XS[xs_row + _shrui_i32(g2 * fx.Int32(32), sh)]
                    nxt = []
                    for r in range_constexpr(rows_per_group):
                        wa, wb = wa_list[r], wb_list[r]
                        swa, swb = wsa_list[r], wsb_list[r]
                        sa0 = hia.select(_cvt_fp8_f32(swa, 2), _cvt_fp8_f32(swa, 0))
                        sa1 = hia.select(_cvt_fp8_f32(swa, 3), _cvt_fp8_f32(swa, 1))
                        sb0 = hib.select(_cvt_fp8_f32(swb, 2), _cvt_fp8_f32(swb, 0))
                        sb1 = hib.select(_cvt_fp8_f32(swb, 3), _cvt_fp8_f32(swb, 1))
                        da0 = _dot_g16_nvfp4(wa[0], wa[1], ae0, ao0, ae1, ao1, lo_hi, lo_lo, hi_hi, hi_lo)
                        da1 = _dot_g16_nvfp4(wa[2], wa[3], ae2, ao2, ae3, ao3, lo_hi, lo_lo, hi_hi, hi_lo)
                        db0 = _dot_g16_nvfp4(wb[0], wb[1], be0, bo0, be1, bo1, lo_hi, lo_lo, hi_hi, hi_lo)
                        db1 = _dot_g16_nvfp4(wb[2], wb[3], be2, bo2, be3, bo3, lo_hi, lo_lo, hi_hi, hi_lo)
                        ta = _i32_to_f32(da0) * sa0 + _i32_to_f32(da1) * sa1
                        tb = _i32_to_f32(db0) * sb0 + _i32_to_f32(db1) * sb1
                        if const_expr(use_act_g != 0):
                            ta = ta * xsa
                            tb = tb * xsb
                        nxt.append(accs[r] + ta + tb)
                    return nxt

                zeros = [fx.Float32(0.0) for _ in range_constexpr(rows_per_group)]
                if const_expr(ilp == 2):
                    step2 = step + step
                    pair_count = (k_chunks // step2) * step2
                    loc = _scf_for(lg_lane, pair_count, step2, zeros, _b2)
                    loc = _scf_for(lg_lane + pair_count, k_chunks, step, loc, _b1)
                else:
                    loc = _scf_for(lg_lane, k_chunks, step, zeros, _b1)
                return [accs_in[r] + loc[r] * outer_v for r in range_constexpr(rows_per_group)]

            zeros0 = [fx.Float32(0.0) for _ in range_constexpr(rows_per_group)]
            if const_expr(fused_reduce != 0):
                # y_idx is m
                tot = _scf_for(fx.Int32(0), top_k, fx.Int32(1), zeros0,
                               lambda k_i, ac: _run_one_slot(y_idx * top_k + k_i, ac))
                out_base = y_idx * H + row_base
            else:
                tot = _run_one_slot(y_idx, zeros0)
                out_base = y_idx * H + row_base

            for r in range_constexpr(rows_per_group):
                v = _group_sum_f32(tot[r], lane_group)
                if lg_lane == fx.Int32(0):
                    OUT[out_base + fx.Int32(r)] = v.to(elem_ty)

    @flyc.jit
    def launch(
        XQ: fx.Pointer,
        XS: fx.Pointer,
        IDS: fx.Pointer,
        WEIGHTS: fx.Pointer,
        W2: fx.Pointer,
        WS2: fx.Pointer,
        OUTER: fx.Pointer,
        OUT: fx.Pointer,
        M: fx.Int32,
        top_k: fx.Int32,
        H: fx.Int32,
        K: fx.Int32,
        act_g: fx.Int32,
        E: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        rpcta = fx.Int32(warps_per_block * rows_per_warp)
        gx = (H + rpcta - fx.Int32(1)) // rpcta
        gy = M if const_expr(fused_reduce != 0) else (M * top_k)
        _w2_kernel(
            XQ, XS, IDS, WEIGHTS, W2, WS2, OUTER, OUT,
            M, top_k, H, K, act_g, E,
        ).launch(grid=(gx, gy, 1), block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(elem_ty, None, assumed_align=16)
        return (
            pi, pf, pi, pf, pi, pi, pf, pb,
            fx.Int32(1), fx.Int32(8), fx.Int32(2304), fx.Int32(1152),
            fx.Int32(1152), fx.Int32(128),
            fx.Stream(None),
        )

    return launch, sample_args
