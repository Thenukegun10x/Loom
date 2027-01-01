"""FlyDSL AOT kernels for LLOYD3NZ (3-bit sign-magnitude Lloyd-Max, g32/g64, optional smooth + RWHT-128).

Weight wire layout (LayoutKind::PackedLloyd3NZK = 103):
  W:  [N, (K/32)*3] uint32 (viewed as int32). Each 32-elem K chunk = 3 words (12 B):
        w0: 2-bit mag index m[0..15]  at bit (i&3)*8 + (i>>2)*2
        w1: 2-bit mag index m[16..31] at bit (i&3)*8 + ((i-16)>>2)*2
        w2: 1-bit sign      s[0..31]  at bit (i&3)*8 + (i>>2)  (1 = negative)
  WS: [N, K/G] uint8 (non-negative FP8 E4M3FN, decoded via rocdl.cvt_f32_fp8)
  CB: [4] fp32 (sorted positive Lloyd-Max magnitudes, no forced zero)
  D:  [K] fp16 (optional channel_smooth diagonal; when has_smooth!=0, act_prep divides x / d)

Kernels:
  - lloyd3nz_act_prep:     BF16 [M, K] -> optional x/d -> optional RWHT-128 -> BF16 [M, K]
  - lloyd3nz_linear_gemv:  wave32 decode/small-M GEMV (g32 or g64, arbitrary M >= 1)
  - lloyd3nz_linear_wmma:  RDNA4 BF16 WMMA (BM=64, BN=64, BK=32, g32 or g64, arbitrary M, N)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, rocdl, scf, vector

from linear_i4_w4a8 import (
    _fmix32_sign_flip,
    _fwht128_wave32,
    _i32_to_f32,
    _load_vec,
    _pack_4_i8,
    _quant_i8_elem,
    _roundeven,
    _scf_for,
    _shrui_i32,
    _warp_sum_f32,
    _wg_barrier,
)
from nvfp4 import _cvt_fp8_f32, _perm_b32


def _scf_if_do(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _f32_to_bf16_bits_rne(f: fx.Float32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    u = fx.Int32(arith.bitcast(i32_ty, f.ir_value()))
    lsb = _shrui_i32(u, 16) & fx.Int32(1)
    return _shrui_i32(u + fx.Int32(0x7FFF) + lsb, 16)


def _pack_bf16x2_rne(f0: fx.Float32, f1: fx.Float32) -> fx.Int32:
    return _f32_to_bf16_bits_rne(f0) | (_f32_to_bf16_bits_rne(f1) << fx.Int32(16))


def _lut4_signed_f32(
    mag_idx: fx.Int32,
    sgn_bit: fx.Int32,
    c0: fx.Float32,
    c1: fx.Float32,
    c2: fx.Float32,
    c3: fx.Float32,
) -> fx.Float32:
    z = fx.Int32(0)
    odd = (mag_idx & fx.Int32(1)) != z
    hi = (mag_idx & fx.Int32(2)) != z
    v_lo = odd.select(c1, c0)
    v_hi = odd.select(c3, c2)
    mag = hi.select(v_hi, v_lo)
    i32_ty = ir.IntegerType.get_signless(32)
    bits = fx.Int32(arith.bitcast(i32_ty, mag.ir_value()))
    signed_bits = bits ^ (sgn_bit << fx.Int32(31))
    return fx.Float32(arith.bitcast(ir.F32Type.get(), signed_bits.ir_value()))


def _wmma_bf16(a_i32x4, b_i32x4, acc_f8):
    v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    a_b = vector.bitcast(v8i16, a_i32x4.ir_value())
    b_b = vector.bitcast(v8i16, b_i32x4.ir_value())
    c = acc_f8.ir_value()
    return fx.Vector(rocdl.wmma_f32_16x16x16_bf16_(c.type, a_b, b_b, c))


def _wmma_i8(a_i32x2, b_i32x2, acc_i8):
    c = acc_i8.ir_value()
    return fx.Vector(
        rocdl.wmma_i32_16x16x16_iu8_(
            c.type, a_i32x2.ir_value(), b_i32x2.ir_value(), c,
            sign_a=True, sign_b=True, clamp=False,
        )
    )


def _scf_for_vecs(start, stop, step, init_vecs, body_fn):
    idx_ty = ir.IndexType.get()
    i32_ty = ir.IntegerType.get_signless(32)
    loop = scf.ForOp(
        arith.index_cast(idx_ty, start.ir_value()),
        arith.index_cast(idx_ty, stop.ir_value()),
        arith.index_cast(idx_ty, step.ir_value()),
        [v.ir_value() for v in init_vecs],
    )
    with ir.InsertionPoint(loop.body):
        iv = fx.Int32(arith.index_cast(i32_ty, loop.induction_variable))
        cur = [fx.Vector(a) for a in loop.inner_iter_args]
        nxt = body_fn(iv, cur)
        scf.yield_([v.ir_value() for v in nxt])
    return [fx.Vector(r) for r in loop.results]


def _load_e4m3_f32(WS: fx.Pointer, idx: fx.Int32) -> fx.Float32:
    b = WS[idx].to(fx.Int32) & fx.Int32(0xFF)
    return _cvt_fp8_f32(b, 0)


def _decode_bf16x2_to_f32x2(word: fx.Int32):
    f0 = fx.Float32(arith.bitcast(ir.F32Type.get(), (word << fx.Int32(16)).ir_value()))
    f1 = fx.Float32(arith.bitcast(ir.F32Type.get(), (word & fx.Int32(0xFFFF0000)).ir_value()))
    return f0, f1


def make_lloyd3nz_act_prep_launcher(dtype_str: str = "bf16", rot_block: int = 128):
    """BF16 [M, K] -> optional x / fp16(D[k]) -> optional RWHT-128 -> BF16 [M, K]."""
    assert dtype_str == "bf16"
    assert rot_block in (0, 128)
    warps_per_cta = 4
    block_size = warps_per_cta * 32

    if rot_block == 128:

        @flyc.kernel(known_block_size=[block_size, 1, 1])
        def _act_prep_r128_kernel(
            X: fx.Pointer,      # BF16 [M, K]
            D: fx.Pointer,      # FP16 [K] (unread when has_smooth == 0)
            X_OUT: fx.Pointer,  # BF16 [M, K]
            M: fx.Int32,
            K: fx.Int32,
            has_smooth: fx.Int32,
            rot_seed: fx.Int32,
        ):
            chunks_per_row = _shrui_i32(K, 7)
            total_chunks = M * chunks_per_row
            tid = fx.thread_idx.x
            warp = _shrui_i32(tid, 5)
            lane = tid & fx.Int32(31)
            g_chunk = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
            z = fx.Int32(0)

            if g_chunk < total_chunks:
                m = g_chunk // chunks_per_row
                c_idx = g_chunk - m * chunks_per_row
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)

                x_w2_row = _shrui_i32(K, 1)
                idx_w2 = m * x_w2_row + c_idx * fx.Int32(64) + lane * fx.Int32(2)
                xv0 = X[idx_w2]
                xv1 = X[idx_w2 + fx.Int32(1)]
                v0, v1 = _decode_bf16x2_to_f32x2(xv0)
                v2, v3 = _decode_bf16x2_to_f32x2(xv1)

                if has_smooth != z:
                    d0 = D[k_base].to(fx.Float32)
                    d1 = D[k_base + fx.Int32(1)].to(fx.Float32)
                    d2 = D[k_base + fx.Int32(2)].to(fx.Float32)
                    d3 = D[k_base + fx.Int32(3)].to(fx.Float32)
                    v0 = v0 / d0
                    v1 = v1 / d1
                    v2 = v2 / d2
                    v3 = v3 / d3

                v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)

                X_OUT[idx_w2] = _pack_bf16x2_rne(v0, v1)
                X_OUT[idx_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)

        @flyc.jit
        def launch_r128(
            X: fx.Pointer,
            D: fx.Pointer,
            X_OUT: fx.Pointer,
            M: fx.Int32,
            K: fx.Int32,
            has_smooth: fx.Int32,
            rot_seed: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            total_chunks = M * (K // fx.Int32(128))
            grid_x = (total_chunks + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
            _act_prep_r128_kernel(X, D, X_OUT, M, K, has_smooth, rot_seed).launch(
                grid=(fx.max(grid_x, fx.Int32(1)), 1, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_r128():
            pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
            pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
            return (
                pi32, pf16, pi32,
                fx.Int32(1), fx.Int32(2048), fx.Int32(1), fx.Int32(1337),
                fx.Stream(None),
            )

        return launch_r128, sample_args_r128

    # rot_block == 0: optional x / fp16(D[k]) for any K % 4 == 0.
    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _act_prep_r0_kernel(
        X: fx.Pointer,      # BF16 [M, K] (viewed as int32 [M, K/2])
        D: fx.Pointer,      # FP16 [K] (unread when has_smooth == 0)
        X_OUT: fx.Pointer,  # BF16 [M, K] (viewed as int32 [M, K/2])
        M: fx.Int32,
        K: fx.Int32,
        has_smooth: fx.Int32,
        rot_seed: fx.Int32,
    ):
        g_q = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        q_per_row = _shrui_i32(K, 2)
        total_q = M * q_per_row
        z = fx.Int32(0)

        if g_q < total_q:
            m = g_q // q_per_row
            qi = g_q - m * q_per_row
            k_base = qi * fx.Int32(4)
            idx_w2 = g_q * fx.Int32(2)
            xv0 = X[idx_w2]
            xv1 = X[idx_w2 + fx.Int32(1)]
            if has_smooth != z:
                v0, v1 = _decode_bf16x2_to_f32x2(xv0)
                v2, v3 = _decode_bf16x2_to_f32x2(xv1)
                v0 = v0 / D[k_base].to(fx.Float32)
                v1 = v1 / D[k_base + fx.Int32(1)].to(fx.Float32)
                v2 = v2 / D[k_base + fx.Int32(2)].to(fx.Float32)
                v3 = v3 / D[k_base + fx.Int32(3)].to(fx.Float32)
                X_OUT[idx_w2] = _pack_bf16x2_rne(v0, v1)
                X_OUT[idx_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)
            else:
                X_OUT[idx_w2] = xv0
                X_OUT[idx_w2 + fx.Int32(1)] = xv1

    @flyc.jit
    def launch_r0(
        X: fx.Pointer,
        D: fx.Pointer,
        X_OUT: fx.Pointer,
        M: fx.Int32,
        K: fx.Int32,
        has_smooth: fx.Int32,
        rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_q = M * (K // fx.Int32(4))
        grid_x = (total_q + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _act_prep_r0_kernel(X, D, X_OUT, M, K, has_smooth, rot_seed).launch(
            grid=(fx.max(grid_x, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args_r0():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        return (
            pi32, pf16, pi32,
            fx.Int32(1), fx.Int32(2048), fx.Int32(1), fx.Int32(0),
            fx.Stream(None),
        )

    return launch_r0, sample_args_r0


def _gemv_row_offsets(row_n0: fx.Int32, N: fx.Int32, count: int, stride: fx.Int32):
    out = []
    for r in range(count):
        rn = row_n0 + fx.Int32(r)
        rn_safe = (rn < N).select(rn, row_n0)
        out.append(rn_safe * stride)
    return out


def _gemv_store_rows(Y: fx.Pointer, row_m: fx.Int32, N: fx.Int32,
                     row_n0: fx.Int32, count: int, tots):
    base = row_m * N
    for r in range(count):
        rn = row_n0 + fx.Int32(r)
        _scf_if_do(rn < N, lambda rn=rn, r=r: Y.__setitem__(base + rn, tots[r].to(fx.BFloat16)))


def make_lloyd3nz_linear_gemv_launcher(dtype_str: str = "bf16", group_size: int = 32):
    """Wave32 GEMV for LLOYD3NZ (g32 or g64): X_prep[M, K] @ W[N, K]^T -> Y[M, N] BF16."""
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    warps_per_cta = 4
    rows_per_warp = 2
    rows_per_cta = warps_per_cta * rows_per_warp
    block_size = warps_per_cta * 32
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class GemvShared:
        lut: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _gemv_kernel(
        X: fx.Pointer,   # BF16 [M, K] (viewed as int32 [M, K/2])
        W: fx.Pointer,   # uint32 [N, (K/32)*3]
        WS: fx.Pointer,  # uint8  [N, K/G] (E4M3FN)
        CB: fx.Pointer,  # fp32   [4]
        Y: fx.Pointer,   # BF16   [M, N]
        M: fx.Int32,
        N: fx.Int32,
        K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        row_n0 = (fx.block_idx.x * fx.Int32(warps_per_cta) + warp) * fx.Int32(rows_per_warp)
        row_m = fx.block_idx.y
        z = fx.Int32(0)
        smem = fx.SharedAllocator().allocate(GemvShared).peek()
        lut_lds = smem.lut
        if tid < fx.Int32(8):
            mi4 = tid & fx.Int32(3)
            sgn = (tid >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
            (lut_lds.ptr + tid).store((CB[mi4] * sgn).ir_value())
        _wg_barrier()
        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * _shrui_i32(K, 1), 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        if (row_n0 < N) & (row_m < M):
            n_chunks = _shrui_i32(K, 5)
            w_row_words = n_chunks * fx.Int32(3)
            ws_row_bytes = _shrui_i32(K, shift_k_g)
            w_row_bases = _gemv_row_offsets(row_n0, N, rows_per_warp, w_row_words)
            ws_row_bases = _gemv_row_offsets(row_n0, N, rows_per_warp, ws_row_bytes)
            x_vec_base = row_m * _shrui_i32(K, 3)

            tots = _dot_rows_lloyd3nz_lut_v_f32(
                rows_per_warp,
                x_d, a_atom, x_vec_base, lut_lds.ptr,
                W, WS, w_row_bases, ws_row_bases,
                n_chunks, lane, shift_g,
            )
            _scf_if_do(lane == z, lambda: _gemv_store_rows(Y, row_m, N, row_n0, rows_per_warp, tots))

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        WS: fx.Pointer,
        CB: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        N: fx.Int32,
        K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _gemv_kernel(X, W, WS, CB, Y, M, N, K).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi8, pf32, pbf,
            fx.Int32(1), fx.Int32(2048), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_linear_wmma_launcher(dtype_str: str = "bf16", group_size: int = 32,
                                       bm: int = 64, bn: int = 64,
                                       reg_m: int = 2, reg_n: int = 2,
                                       bk: int = 32):
    """RDNA4 BF16 WMMA prefill/batched kernel for LLOYD3NZ (g32 or g64)."""
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert bm in (16, 32, 64, 128) and bn in (32, 64, 128)
    assert bm % (reg_m * 16) == 0 and bn % (reg_n * 16) == 0
    assert reg_m >= 1 and reg_n >= 1 and bm * bn <= 128 * 128
    assert bk in (32, 64, 128, 256) and (bk % 32) == 0
    BM = bm
    BN = bn
    BK = bk
    CHUNKS_PER_TILE = BK // 32
    REG_M = reg_m
    REG_N = reg_n
    WAVES_M = BM // (REG_M * 16)
    WAVES_N = BN // (REG_N * 16)
    NTHR = WAVES_M * WAVES_N * 32  # 64 (16x32), 128 (64x64/32x64), 256 (64x128/128x64) or 512 (128x128)
    assert NTHR <= 512 and NTHR >= 64
    B_THREADS = NTHR // BN          # threads decoding one B row
    assert B_THREADS in (2, 4)
    Q_SPLIT = B_THREADS // 2        # q_loc groups split per row half
    Q_LOCS = 4 // Q_SPLIT           # q_loc iterations per thread
    B_WORDS = Q_LOCS * 2            # int32 (BF16x2) outputs per thread
    A_ROW_STEP = NTHR // 4          # rows per A staging iteration (4 x int32x4 per row)
    A_ITERS = BM // A_ROW_STEP
    assert A_ITERS >= 1
    BK_W2 = BK // 2                # 16 int32 (BF16x2)
    PAD = 4                        # 16B-aligned stride (20 int32 = 80 B)
    A_STRIDE = BK_W2 + PAD         # 20
    B_STRIDE = BK_W2 + PAD         # 20
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class WmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _wmma_kernel(
        X: fx.Pointer,   # BF16   [M, K] (viewed as int32 [M, K/2])
        W: fx.Pointer,   # uint32 [N, (K/32)*3]
        WS: fx.Pointer,  # uint8  [N, K/G] (E4M3FN)
        CB: fx.Pointer,  # fp32   [4]
        Y: fx.Pointer,   # BF16   [M, N]
        M: fx.Int32,
        N: fx.Int32,
        K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)

        m_base = fx.block_idx.y * fx.Int32(BM)
        n_base = fx.block_idx.x * fx.Int32(BN)
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        smem = fx.SharedAllocator().allocate(WmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds

        c0 = CB[0]
        c1 = CB[1]
        c2 = CB[2]
        c3 = CB[3]

        k_chunks = _shrui_i32(K, 5)
        k_tiles = K // fx.Int32(BK)
        k_w2 = _shrui_i32(K, 1)
        k_v4 = _shrui_i32(K, 3)
        w_row_words = k_chunks * fx.Int32(3)
        ws_row_bytes = _shrui_i32(K, shift_k_g)

        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * k_w2, 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        zero_i4 = fx.Vector.from_elements([z, z, z, z], fx.Int32)
        zero_f8 = fx.Vector.from_elements([zf] * 8, fx.Float32)

        # A load mapping: NTHR threads x A_ITERS -> BM rows x 4 int32x4 cols (16 int32 = 32 BF16)
        a_r0 = _shrui_i32(tid, 2)
        a_c_v4 = tid & fx.Int32(3)
        a_c_i32 = a_c_v4 * fx.Int32(4)

        # B load mapping: NTHR threads -> BN rows x B_THREADS parts/row.
        b_r = tid // fx.Int32(B_THREADS)
        b_part = tid % fx.Int32(B_THREADS)
        b_half = b_part // fx.Int32(Q_SPLIT)
        q_off = (b_part % fx.Int32(Q_SPLIT)) * fx.Int32(Q_LOCS)
        b_col_i32 = b_part * fx.Int32(B_WORDS)
        m3 = fx.Int32(0x03030303)
        m1 = fx.Int32(0x01010101)
        mask_lo2 = fx.Int32(3)
        mask_lo1 = fx.Int32(1)

        def _tile_body(kt, st):
            # Stage A tile [BM, BK] -> a_lds
            for it in range_constexpr(A_ITERS):
                r_loc = a_r0 + fx.Int32(it * A_ROW_STEP)
                r_glob = m_base + r_loc
                for av_it in range_constexpr(BK // 32):
                    if_a = scf.IfOp((r_glob < M).ir_value(), [zero_i4.ir_value().type], has_else=True)
                    with ir.InsertionPoint(if_a.then_block):
                        av = _load_vec(a_atom, 4, fx.Int32, x_d,
                                       r_glob * k_v4 + kt * fx.Int32(BK // 8) + a_c_v4 + fx.Int32(av_it * 4))
                        scf.yield_([av.ir_value()])
                    with ir.InsertionPoint(if_a.else_block):
                        scf.yield_([zero_i4.ir_value()])
                    (a_lds.ptr + r_loc * fx.Int32(A_STRIDE) + a_c_i32 + fx.Int32(av_it * 16)).store(if_a.results[0])

            # Stage B tile [BN, BK] -> dequant to BF16 -> b_lds
            nr_glob = n_base + b_r
            in_n = nr_glob < N
            bp_base = b_lds.ptr + b_r * fx.Int32(B_STRIDE) + b_col_i32

            def _dec_b():
                for ci in range_constexpr(CHUNKS_PER_TILE):
                    gc = kt * fx.Int32(CHUNKS_PER_TILE) + fx.Int32(ci)
                    wb = nr_glob * w_row_words + gc * fx.Int32(3)
                    mw = W[wb + b_half]
                    w2 = W[wb + fx.Int32(2)]
                    sc = _load_e4m3_f32(WS, nr_glob * ws_row_bytes + _shrui_i32(gc, shift_g))
                    # Build scaled BF16 codebook byte tables once per row/group, then
                    # decode 4 weights per v_perm_b32 pair (bit-exact with f32 LUT*mul).
                    p01 = _pack_bf16x2_rne(c0 * sc, c1 * sc)
                    p23 = _pack_bf16x2_rne(c2 * sc, c3 * sc)
                    pos_lo = _perm_b32(p23, p01, fx.Int32(0x06040200))
                    pos_hi = _perm_b32(p23, p01, fx.Int32(0x07050301))
                    neg_hi = pos_hi ^ fx.Int32(0x80808080)
                    out_words = []
                    for ql in range_constexpr(Q_LOCS):
                        q_loc = q_off + fx.Int32(ql)
                        q_sh = q_loc * fx.Int32(2)
                        m4 = _shrui_i32(mw, q_sh) & m3
                        q_s = b_half * fx.Int32(4) + q_loc
                        s4 = _shrui_i32(w2, q_s) & m1
                        sel = m4 | (s4 << fx.Int32(2))
                        lo4 = _perm_b32(pos_lo, pos_lo, sel)
                        hi4 = _perm_b32(neg_hi, pos_hi, sel)
                        out_words.append(_perm_b32(hi4, lo4, fx.Int32(0x05010400)))
                        out_words.append(_perm_b32(hi4, lo4, fx.Int32(0x07030602)))
                    bp_chunk = bp_base + fx.Int32(ci * 16)
                    for vi in range_constexpr(B_WORDS // 4):
                        (bp_chunk + fx.Int32(vi * 4)).store(
                            fx.Vector.from_elements(out_words[vi * 4:(vi + 1) * 4], fx.Int32).ir_value())

            if_b = scf.IfOp(in_n.ir_value(), [], has_else=True)
            with ir.InsertionPoint(if_b.then_block):
                _dec_b()
                scf.yield_([])
            with ir.InsertionPoint(if_b.else_block):
                for ci in range_constexpr(CHUNKS_PER_TILE):
                    bp_chunk = bp_base + fx.Int32(ci * 16)
                    for vi in range_constexpr(B_WORDS // 4):
                        (bp_chunk + fx.Int32(vi * 4)).store(zero_i4.ir_value())
                scf.yield_([])

            _wg_barrier()

            cur = list(st)
            for ki in range_constexpr(BK // 16):
                col = lg * fx.Int32(4) + fx.Int32(ki * 8)
                af = [
                    (a_lds.ptr + (wm_off + fx.Int32(r * 16) + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x4)
                    for r in range_constexpr(REG_M)
                ]
                bf = [
                    (b_lds.ptr + (wn_off + fx.Int32(c * 16) + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x4)
                    for c in range_constexpr(REG_N)
                ]
                for r in range_constexpr(REG_M):
                    for c in range_constexpr(REG_N):
                        cur[r * REG_N + c] = _wmma_bf16(af[r], bf[c], cur[r * REG_N + c])

            _wg_barrier()
            return cur

        init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]
        acc = _scf_for_vecs(z, k_tiles, fx.Int32(1), init_v, _tile_body)

        for rm in range_constexpr(REG_M):
            for rn in range_constexpr(REG_N):
                av = acc[rm * REG_N + rn]
                mr_base = m_base + wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                nr = n_base + wn_off + fx.Int32(rn * 16) + lw
                in_n = nr < N
                for ev in range_constexpr(8):
                    mr = mr_base + fx.Int32(ev)
                    _scf_if_do((mr < M) & in_n, lambda m_i=mr, v=av[ev]: Y.__setitem__(m_i * N + nr, v.to(fx.BFloat16)))

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        WS: fx.Pointer,
        CB: fx.Pointer,
        Y: fx.Pointer,
        M: fx.Int32,
        N: fx.Int32,
        K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _wmma_kernel(X, W, WS, CB, Y, M, N, K).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(NTHR, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi8, pf32, pbf,
            fx.Int32(64), fx.Int32(2048), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args


def _dot_row_lloyd3nz_f32(
    X: fx.Pointer,
    W: fx.Pointer,
    WS: fx.Pointer,
    x_row_base: fx.Int32,
    w_row_base: fx.Int32,
    ws_row_base: fx.Int32,
    n_chunks: fx.Int32,
    lane: fx.Int32,
    shift_g: int,
    c0: fx.Float32,
    c1: fx.Float32,
    c2: fx.Float32,
    c3: fx.Float32,
) -> fx.Float32:
    """Shared wave32 dot product over one packed LLOYD3NZ row."""
    m3 = fx.Int32(0x03030303)
    m1 = fx.Int32(0x01010101)
    mask_lo2 = fx.Int32(3)
    mask_lo1 = fx.Int32(1)

    def _chunk_body(c, accs):
        acc = accs[0]
        wb = w_row_base + c * fx.Int32(3)
        w0 = W[wb]
        w1 = W[wb + fx.Int32(1)]
        w2 = W[wb + fx.Int32(2)]
        sc = _load_e4m3_f32(WS, ws_row_base + _shrui_i32(c, shift_g))
        xb = x_row_base + c * fx.Int32(16)
        dot32 = fx.Float32(0.0)
        for q in range_constexpr(8):
            mw = w0 if q < 4 else w1
            q_sh = (q & 3) * 2
            m4 = (_shrui_i32(mw, q_sh) if q_sh > 0 else mw) & m3
            s4 = (_shrui_i32(w2, q) if q > 0 else w2) & m1
            xv0 = X[xb + fx.Int32(q * 2)]
            xv1 = X[xb + fx.Int32(q * 2 + 1)]
            x0, x1 = _decode_bf16x2_to_f32x2(xv0)
            x2, x3 = _decode_bf16x2_to_f32x2(xv1)
            x_tup = (x0, x1, x2, x3)
            for bi in range_constexpr(4):
                mi = (_shrui_i32(m4, bi * 8) if bi > 0 else m4) & mask_lo2
                si = (_shrui_i32(s4, bi * 8) if bi > 0 else s4) & mask_lo1
                wv = _lut4_signed_f32(mi, si, c0, c1, c2, c3)
                dot32 = dot32 + wv * x_tup[bi]
        return [acc + dot32 * sc]

    res = _scf_for(lane, n_chunks, fx.Int32(32), [fx.Float32(0.0)], _chunk_body)
    return _warp_sum_f32(res[0])


def _dot_row_lloyd3nz_v_f32(
    x_d, a_atom, x_vec_base: fx.Int32,
    W: fx.Pointer, WS: fx.Pointer, w_row_base: fx.Int32, ws_row_base: fx.Int32,
    n_chunks: fx.Int32, lane: fx.Int32, shift_g: int,
    c0: fx.Float32, c1: fx.Float32, c2: fx.Float32, c3: fx.Float32,
):
    """Wave32 LLOYD3NZ row dot with vectorized Int32x4 X loads."""
    m3 = fx.Int32(0x03030303)
    m1 = fx.Int32(0x01010101)
    mask_lo2 = fx.Int32(3)
    mask_lo1 = fx.Int32(1)

    def _chunk_body(c, accs):
        acc = accs[0]
        wb = w_row_base + c * fx.Int32(3)
        w0 = W[wb]
        w1 = W[wb + fx.Int32(1)]
        w2 = W[wb + fx.Int32(2)]
        sc = _load_e4m3_f32(WS, ws_row_base + _shrui_i32(c, shift_g))
        xv_base = x_vec_base + c * fx.Int32(4)
        xvecs = [
            _load_vec(a_atom, 4, fx.Int32, x_d, xv_base + fx.Int32(v))
            for v in range_constexpr(4)
        ]
        dot32 = fx.Float32(0.0)
        for q in range_constexpr(8):
            mw = w0 if q < 4 else w1
            q_sh = (q & 3) * 2
            m4 = (_shrui_i32(mw, q_sh) if q_sh > 0 else mw) & m3
            s4 = _shrui_i32(w2, q) & m1
            xvw = xvecs[q >> 1]
            xv0 = xvw[(q & 1) * 2]
            xv1 = xvw[(q & 1) * 2 + 1]
            x0, x1 = _decode_bf16x2_to_f32x2(xv0)
            x2, x3 = _decode_bf16x2_to_f32x2(xv1)
            x_tup = (x0, x1, x2, x3)
            for bi in range_constexpr(4):
                mi = (_shrui_i32(m4, bi * 8) if bi > 0 else m4) & mask_lo2
                si = (_shrui_i32(s4, bi * 8) if bi > 0 else s4) & mask_lo1
                wv = _lut4_signed_f32(mi, si, c0, c1, c2, c3)
                dot32 = dot32 + wv * x_tup[bi]
        return [acc + dot32 * sc]

    res = _scf_for(lane, n_chunks, fx.Int32(32), [fx.Float32(0.0)], _chunk_body)
    return _warp_sum_f32(res[0])


def _dot_row_lloyd3nz_lut_v_f32(
    x_d, a_atom, x_vec_base: fx.Int32, lut_ptr,
    W: fx.Pointer, WS: fx.Pointer, w_row_base: fx.Int32, ws_row_base: fx.Int32,
    n_chunks: fx.Int32, lane: fx.Int32, shift_g: int,
):
    """Wave32 LLOYD3NZ row dot using an 8-entry signed codebook LUT in shared memory."""
    m3 = fx.Int32(0x03030303)
    m1 = fx.Int32(0x01010101)

    def _chunk_body(c, accs):
        acc = accs[0]
        wb = w_row_base + c * fx.Int32(3)
        w0 = W[wb]
        w1 = W[wb + fx.Int32(1)]
        w2 = W[wb + fx.Int32(2)]
        sc = _load_e4m3_f32(WS, ws_row_base + _shrui_i32(c, shift_g))
        xv_base = x_vec_base + c * fx.Int32(4)
        xvecs = [
            _load_vec(a_atom, 4, fx.Int32, x_d, xv_base + fx.Int32(v))
            for v in range_constexpr(4)
        ]
        dot32 = fx.Float32(0.0)
        for q in range_constexpr(8):
            mw = w0 if q < 4 else w1
            q_sh = (q & 3) * 2
            m4 = (_shrui_i32(mw, q_sh) if q_sh > 0 else mw) & m3
            s4 = _shrui_i32(w2, q) & m1
            # SWAR: pack the four 3-bit LUT indices for this q into byte lanes
            # (byte b = mag[0..3] | sign[0..1] << 2) before byte extraction.
            idx4 = m4 | (s4 << fx.Int32(2))
            xvw = xvecs[q >> 1]
            xv0 = xvw[(q & 1) * 2]
            xv1 = xvw[(q & 1) * 2 + 1]
            x0, x1 = _decode_bf16x2_to_f32x2(xv0)
            x2, x3 = _decode_bf16x2_to_f32x2(xv1)
            x_tup = (x0, x1, x2, x3)
            for bi in range_constexpr(4):
                idx = (_shrui_i32(idx4, bi * 8) if bi > 0 else idx4) & fx.Int32(0xFF)
                wv = (lut_ptr + idx).load(fx.Float32)
                dot32 = dot32 + wv * x_tup[bi]
        return [acc + dot32 * sc]

    res = _scf_for(lane, n_chunks, fx.Int32(32), [fx.Float32(0.0)], _chunk_body)
    return _warp_sum_f32(res[0])


def _dot_rows_lloyd3nz_lut_v_f32(
    rows: int,
    x_d, a_atom, x_vec_base: fx.Int32, lut_ptr,
    W: fx.Pointer, WS: fx.Pointer,
    w_row_bases, ws_row_bases,
    n_chunks: fx.Int32, lane: fx.Int32, shift_g: int,
):
    """Wave32 LLOYD3NZ multi-row dot: share X loads/decode across `rows` weight rows."""
    m3 = fx.Int32(0x03030303)
    m1 = fx.Int32(0x01010101)

    def _chunk_body(c, accs):
        w0s, w1s, w2s, scs = [], [], [], []
        for r in range(rows):
            wb = w_row_bases[r] + c * fx.Int32(3)
            w0s.append(W[wb])
            w1s.append(W[wb + fx.Int32(1)])
            w2s.append(W[wb + fx.Int32(2)])
            scs.append(_load_e4m3_f32(WS, ws_row_bases[r] + _shrui_i32(c, shift_g)))
        xv_base = x_vec_base + c * fx.Int32(4)
        xvecs = [
            _load_vec(a_atom, 4, fx.Int32, x_d, xv_base + fx.Int32(v))
            for v in range_constexpr(4)
        ]
        dots = [fx.Float32(0.0) for _ in range(rows)]
        for q in range_constexpr(8):
            q_sh = (q & 3) * 2
            idx4s = []
            for r in range(rows):
                mw = w0s[r] if q < 4 else w1s[r]
                m4 = (_shrui_i32(mw, q_sh) if q_sh > 0 else mw) & m3
                s4 = _shrui_i32(w2s[r], q) & m1
                idx4s.append(m4 | (s4 << fx.Int32(2)))
            xvw = xvecs[q >> 1]
            xv0 = xvw[(q & 1) * 2]
            xv1 = xvw[(q & 1) * 2 + 1]
            x0, x1 = _decode_bf16x2_to_f32x2(xv0)
            x2, x3 = _decode_bf16x2_to_f32x2(xv1)
            x_tup = (x0, x1, x2, x3)
            for bi in range_constexpr(4):
                xv = x_tup[bi]
                for r in range(rows):
                    idx4 = idx4s[r]
                    ir = (_shrui_i32(idx4, bi * 8) if bi > 0 else idx4) & fx.Int32(0xFF)
                    wv = (lut_ptr + ir).load(fx.Float32)
                    dots[r] = dots[r] + wv * xv
        return [accs[r] + dots[r] * scs[r] for r in range(rows)]

    inits = [fx.Float32(0.0) for _ in range(rows)]
    res = _scf_for(lane, n_chunks, fx.Int32(32), inits, _chunk_body)
    return tuple(_warp_sum_f32(r) for r in res)


def _dot_row_lloyd3nz_pair_lut_v_f32(
    x_d, a_atom, x_vec_base: fx.Int32, lut_ptr,
    W1: fx.Pointer, WS1: fx.Pointer, w1_row_base: fx.Int32, ws1_row_base: fx.Int32,
    W3: fx.Pointer, WS3: fx.Pointer, w3_row_base: fx.Int32, ws3_row_base: fx.Int32,
    n_chunks: fx.Int32, lane: fx.Int32, shift_g: int,
):
    """Pair (gate + up) wave32 dot using a 16-entry signed codebook LUT in shared memory."""
    m3 = fx.Int32(0x03030303)
    m1 = fx.Int32(0x01010101)

    def _chunk_body(c, accs):
        ag = accs[0]
        au = accs[1]
        wb1 = w1_row_base + c * fx.Int32(3)
        wb3 = w3_row_base + c * fx.Int32(3)
        w10 = W1[wb1]
        w11 = W1[wb1 + fx.Int32(1)]
        w12 = W1[wb1 + fx.Int32(2)]
        w30 = W3[wb3]
        w31 = W3[wb3 + fx.Int32(1)]
        w32 = W3[wb3 + fx.Int32(2)]
        ws_i = _shrui_i32(c, shift_g)
        sc1 = _load_e4m3_f32(WS1, ws1_row_base + ws_i)
        sc3 = _load_e4m3_f32(WS3, ws3_row_base + ws_i)
        xv_base = x_vec_base + c * fx.Int32(4)
        xvecs = [
            _load_vec(a_atom, 4, fx.Int32, x_d, xv_base + fx.Int32(v))
            for v in range_constexpr(4)
        ]
        dg = fx.Float32(0.0)
        du = fx.Float32(0.0)
        for q in range_constexpr(8):
            mw1 = w10 if q < 4 else w11
            mw3 = w30 if q < 4 else w31
            q_sh = (q & 3) * 2
            m41 = (_shrui_i32(mw1, q_sh) if q_sh > 0 else mw1) & m3
            m43 = (_shrui_i32(mw3, q_sh) if q_sh > 0 else mw3) & m3
            s41 = _shrui_i32(w12, q) & m1
            s43 = _shrui_i32(w32, q) & m1
            idx41 = m41 | (s41 << fx.Int32(2))
            idx43 = m43 | (s43 << fx.Int32(2))
            xvw = xvecs[q >> 1]
            xv0 = xvw[(q & 1) * 2]
            xv1 = xvw[(q & 1) * 2 + 1]
            x0, x1 = _decode_bf16x2_to_f32x2(xv0)
            x2, x3 = _decode_bf16x2_to_f32x2(xv1)
            x_tup = (x0, x1, x2, x3)
            for bi in range_constexpr(4):
                i1 = (_shrui_i32(idx41, bi * 8) if bi > 0 else idx41) & fx.Int32(0xFF)
                i3 = (_shrui_i32(idx43, bi * 8) if bi > 0 else idx43) & fx.Int32(0xFF)
                wv1 = (lut_ptr + i1).load(fx.Float32)
                wv3 = (lut_ptr + fx.Int32(8) + i3).load(fx.Float32)
                xv = x_tup[bi]
                dg = dg + wv1 * xv
                du = du + wv3 * xv
        return [ag + dg * sc1, au + du * sc3]

    res = _scf_for(lane, n_chunks, fx.Int32(32), [fx.Float32(0.0), fx.Float32(0.0)], _chunk_body)
    return _warp_sum_f32(res[0]), _warp_sum_f32(res[1])


def make_lloyd3nz_rmsnorm_act_prep_launcher(dtype_str: str = "bf16", rot_block: int = 128):
    """Fused RMSNorm(x, w_norm, eps) -> optional / fp16(D[k]) -> optional RWHT-128 -> BF16 [M, K]."""
    assert dtype_str == "bf16"
    assert rot_block in (0, 128)
    warps_per_cta = 8
    block_size = warps_per_cta * 32  # 256

    @fx.struct
    class NormShared:
        red: fx.Array[fx.Float32, warps_per_cta, 16]

    if rot_block == 128:

        @flyc.kernel(known_block_size=[block_size, 1, 1])
        def _rmsnorm_prep_r128_kernel(
            X: fx.Pointer,       # BF16 [M, K] (viewed as int32 [M, K/2])
            W_NORM: fx.Pointer,  # BF16 [K] (viewed as int32 [K/2])
            D: fx.Pointer,       # FP16 [K] (unread when has_smooth == 0)
            X_OUT: fx.Pointer,   # BF16 [M, K] (viewed as int32 [M, K/2])
            M: fx.Int32,
            K: fx.Int32,
            eps: fx.Float32,
            has_smooth: fx.Int32,
            rot_seed: fx.Int32,
        ):
            m = fx.block_idx.x
            tid = fx.thread_idx.x
            warp = _shrui_i32(tid, 5)
            lane = tid & fx.Int32(31)
            z = fx.Int32(0)
            smem = fx.SharedAllocator().allocate(NormShared).peek()
            red_lds = smem.red

            if m < M:
                k_w2 = _shrui_i32(K, 1)
                x_row = m * k_w2

                def _sq_body(i, accs):
                    x0, x1 = _decode_bf16x2_to_f32x2(X[x_row + i])
                    return [accs[0] + x0 * x0 + x1 * x1]

                sq_part = _scf_for(tid, k_w2, fx.Int32(block_size), [fx.Float32(0.0)], _sq_body)[0]
                ws = _warp_sum_f32(sq_part)
                if lane == z:
                    (red_lds.ptr + warp).store(ws.ir_value())
                _wg_barrier()

                tot = fx.Float32(0.0)
                for wi in range_constexpr(warps_per_cta):
                    tot = tot + (red_lds.ptr + fx.Int32(wi)).load(fx.Float32)
                inv_rms = fx.Float32(1.0) / fmath.sqrt(tot / K.to(fx.Float32) + eps)

                chunks_per_row = _shrui_i32(K, 7)

                def _chunk_body(c_idx, st):
                    k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                    c_w2 = c_idx * fx.Int32(64) + lane * fx.Int32(2)
                    x0, x1 = _decode_bf16x2_to_f32x2(X[x_row + c_w2])
                    x2, x3 = _decode_bf16x2_to_f32x2(X[x_row + c_w2 + fx.Int32(1)])
                    g0, g1 = _decode_bf16x2_to_f32x2(W_NORM[c_w2])
                    g2, g3 = _decode_bf16x2_to_f32x2(W_NORM[c_w2 + fx.Int32(1)])
                    v0 = x0 * inv_rms * g0
                    v1 = x1 * inv_rms * g1
                    v2 = x2 * inv_rms * g2
                    v3 = x3 * inv_rms * g3
                    if has_smooth != z:
                        v0 = v0 / D[k_base].to(fx.Float32)
                        v1 = v1 / D[k_base + fx.Int32(1)].to(fx.Float32)
                        v2 = v2 / D[k_base + fx.Int32(2)].to(fx.Float32)
                        v3 = v3 / D[k_base + fx.Int32(3)].to(fx.Float32)
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                    X_OUT[x_row + c_w2] = _pack_bf16x2_rne(v0, v1)
                    X_OUT[x_row + c_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)
                    return st

                _scf_for(warp, chunks_per_row, fx.Int32(warps_per_cta), [z], _chunk_body)

        @flyc.jit
        def launch_r128(
            X: fx.Pointer,
            W_NORM: fx.Pointer,
            D: fx.Pointer,
            X_OUT: fx.Pointer,
            M: fx.Int32,
            K: fx.Int32,
            eps: fx.Float32,
            has_smooth: fx.Int32,
            rot_seed: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            _rmsnorm_prep_r128_kernel(X, W_NORM, D, X_OUT, M, K, eps, has_smooth, rot_seed).launch(
                grid=(fx.max(M, fx.Int32(1)), 1, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_r128():
            pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
            pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
            return (
                pi32, pi32, pf16, pi32,
                fx.Int32(1), fx.Int32(2048), fx.Float32(1e-6), fx.Int32(1), fx.Int32(1337),
                fx.Stream(None),
            )

        return launch_r128, sample_args_r128

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _rmsnorm_prep_r0_kernel(
        X: fx.Pointer,       # BF16 [M, K] (viewed as int32 [M, K/2])
        W_NORM: fx.Pointer,  # BF16 [K] (viewed as int32 [K/2])
        D: fx.Pointer,       # FP16 [K] (unread when has_smooth == 0)
        X_OUT: fx.Pointer,   # BF16 [M, K] (viewed as int32 [M, K/2])
        M: fx.Int32,
        K: fx.Int32,
        eps: fx.Float32,
        has_smooth: fx.Int32,
        rot_seed: fx.Int32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        z = fx.Int32(0)
        smem = fx.SharedAllocator().allocate(NormShared).peek()
        red_lds = smem.red

        if m < M:
            k_w2 = _shrui_i32(K, 1)
            x_row = m * k_w2

            def _sq_body(i, accs):
                x0, x1 = _decode_bf16x2_to_f32x2(X[x_row + i])
                return [accs[0] + x0 * x0 + x1 * x1]

            sq_part = _scf_for(tid, k_w2, fx.Int32(block_size), [fx.Float32(0.0)], _sq_body)[0]
            ws = _warp_sum_f32(sq_part)
            if lane == z:
                (red_lds.ptr + warp).store(ws.ir_value())
            _wg_barrier()

            tot = fx.Float32(0.0)
            for wi in range_constexpr(warps_per_cta):
                tot = tot + (red_lds.ptr + fx.Int32(wi)).load(fx.Float32)
            inv_rms = fx.Float32(1.0) / fmath.sqrt(tot / K.to(fx.Float32) + eps)

            def _out_body(i, st):
                x0, x1 = _decode_bf16x2_to_f32x2(X[x_row + i])
                g0, g1 = _decode_bf16x2_to_f32x2(W_NORM[i])
                v0 = x0 * inv_rms * g0
                v1 = x1 * inv_rms * g1
                if has_smooth != z:
                    k0 = i * fx.Int32(2)
                    v0 = v0 / D[k0].to(fx.Float32)
                    v1 = v1 / D[k0 + fx.Int32(1)].to(fx.Float32)
                X_OUT[x_row + i] = _pack_bf16x2_rne(v0, v1)
                return st

            _scf_for(tid, k_w2, fx.Int32(block_size), [z], _out_body)

    @flyc.jit
    def launch_r0(
        X: fx.Pointer,
        W_NORM: fx.Pointer,
        D: fx.Pointer,
        X_OUT: fx.Pointer,
        M: fx.Int32,
        K: fx.Int32,
        eps: fx.Float32,
        has_smooth: fx.Int32,
        rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rmsnorm_prep_r0_kernel(X, W_NORM, D, X_OUT, M, K, eps, has_smooth, rot_seed).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args_r0():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        return (
            pi32, pi32, pf16, pi32,
            fx.Int32(1), fx.Int32(2048), fx.Float32(1e-6), fx.Int32(1), fx.Int32(0),
            fx.Stream(None),
        )

    return launch_r0, sample_args_r0


def make_lloyd3nz_qkv_launcher(dtype_str: str = "bf16", group_size: int = 32):
    """Fused Q+K+V wave32 GEMV with shared or per-projection x_prep[M, K] (1 launch instead of 3)."""
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    warps_per_cta = 4
    block_size = warps_per_cta * 32
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class QkvShared:
        lut: fx.Array[fx.Float32, 24, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _qkv_kernel(
        XQ: fx.Pointer, XK: fx.Pointer, XV: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer, CBQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer, CBK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer, CBV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        g_row = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
        row_m = fx.block_idx.y
        z = fx.Int32(0)
        n_tot = NQ + NK + NV
        smem = fx.SharedAllocator().allocate(QkvShared).peek()
        lut_lds = smem.lut
        if tid < fx.Int32(8):
            mi4 = tid & fx.Int32(3)
            sgn = (tid >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
            (lut_lds.ptr + tid).store((CBQ[mi4] * sgn).ir_value())
        if (tid >= fx.Int32(8)) & (tid < fx.Int32(16)):
            t2 = tid - fx.Int32(8)
            mi4 = t2 & fx.Int32(3)
            sgn = (t2 >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
            (lut_lds.ptr + tid).store((CBK[mi4] * sgn).ir_value())
        if (tid >= fx.Int32(16)) & (tid < fx.Int32(24)):
            t2 = tid - fx.Int32(16)
            mi4 = t2 & fx.Int32(3)
            sgn = (t2 >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
            (lut_lds.ptr + tid).store((CBV[mi4] * sgn).ir_value())
        _wg_barrier()
        x_words = M * _shrui_i32(K, 1)
        x_tq = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(x_words, 1)))
        x_dq = fx.logical_divide(x_tq, fx.make_layout(4, 1))
        x_tk = fx.rocdl.make_buffer_tensor(fx.make_view(XK, fx.make_layout(x_words, 1)))
        x_dk = fx.logical_divide(x_tk, fx.make_layout(4, 1))
        x_tv = fx.rocdl.make_buffer_tensor(fx.make_view(XV, fx.make_layout(x_words, 1)))
        x_dv = fx.logical_divide(x_tv, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        if (g_row < n_tot) & (row_m < M):
            n_chunks = _shrui_i32(K, 5)
            w_row_words = n_chunks * fx.Int32(3)
            ws_row_bytes = _shrui_i32(K, shift_k_g)
            x_vec_base = row_m * _shrui_i32(K, 3)

            if g_row < NQ:
                tot = _dot_row_lloyd3nz_lut_v_f32(
                    x_dq, a_atom, x_vec_base, lut_lds.ptr,
                    WQ, WSQ, g_row * w_row_words, g_row * ws_row_bytes,
                    n_chunks, lane, shift_g,
                )
                if lane == z:
                    YQ[row_m * NQ + g_row] = tot.to(fx.BFloat16)
            elif g_row < (NQ + NK):
                rn = g_row - NQ
                tot = _dot_row_lloyd3nz_lut_v_f32(
                    x_dk, a_atom, x_vec_base, lut_lds.ptr + fx.Int32(8),
                    WK, WSK, rn * w_row_words, rn * ws_row_bytes,
                    n_chunks, lane, shift_g,
                )
                if lane == z:
                    YK[row_m * NK + rn] = tot.to(fx.BFloat16)
            else:
                rn = g_row - (NQ + NK)
                tot = _dot_row_lloyd3nz_lut_v_f32(
                    x_dv, a_atom, x_vec_base, lut_lds.ptr + fx.Int32(16),
                    WV, WSV, rn * w_row_words, rn * ws_row_bytes,
                    n_chunks, lane, shift_g,
                )
                if lane == z:
                    YV[row_m * NV + rn] = tot.to(fx.BFloat16)

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XK: fx.Pointer, XV: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer, CBQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer, CBK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer, CBV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        n_tot = NQ + NK + NV
        gx = (n_tot + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        _qkv_kernel(XQ, XK, XV, WQ, WSQ, CBQ, WK, WSK, CBK, WV, WSV, CBV, YQ, YK, YV, M, NQ, NK, NV, K).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32,
            pi32, pi8, pf32, pi32, pi8, pf32, pi32, pi8, pf32,
            pbf, pbf, pbf,
            fx.Int32(1), fx.Int32(2048), fx.Int32(512), fx.Int32(512), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_qkv_wmma_launcher(dtype_str: str = "bf16", group_size: int = 32):
    """Fused Q+K+V BF16 WMMA prefill kernel (BM=64, BN=64, BK=32), 1 launch for all 3 projections."""
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    BM = 64
    BN = 64
    BK = 32
    REG_M = 2
    REG_N = 2
    WAVES_M = 2
    WAVES_N = 2
    NTHR = WAVES_M * WAVES_N * 32  # 128
    BK_W2 = BK // 2
    PAD = 4
    A_STRIDE = BK_W2 + PAD
    B_STRIDE = BK_W2 + PAD
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class QkvWmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _qkv_wmma_kernel(
        XQ: fx.Pointer, XK: fx.Pointer, XV: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer, CBQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer, CBK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer, CBV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        blk = fx.block_idx.x
        m_base = fx.block_idx.y * fx.Int32(BM)
        n_base_q = blk * fx.Int32(BN)
        tq = (NQ + fx.Int32(BN - 1)) // fx.Int32(BN)
        tk = (NK + fx.Int32(BN - 1)) // fx.Int32(BN)
        tv = (NV + fx.Int32(BN - 1)) // fx.Int32(BN)
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)
        smem = fx.SharedAllocator().allocate(QkvWmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        zero_i4 = fx.Vector.from_elements([z, z, z, z], fx.Int32)
        zero_f8 = fx.Vector.from_elements([zf] * 8, fx.Float32)
        n_chunks = _shrui_i32(K, 5)
        k_w2 = _shrui_i32(K, 1)
        k_v4 = _shrui_i32(K, 3)
        w_row_words = n_chunks * fx.Int32(3)
        ws_row_bytes = _shrui_i32(K, shift_k_g)
        x_words = M * k_w2
        x_tq = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(x_words, 1)))
        x_dq = fx.logical_divide(x_tq, fx.make_layout(4, 1))
        x_tk = fx.rocdl.make_buffer_tensor(fx.make_view(XK, fx.make_layout(x_words, 1)))
        x_dk = fx.logical_divide(x_tk, fx.make_layout(4, 1))
        x_tv = fx.rocdl.make_buffer_tensor(fx.make_view(XV, fx.make_layout(x_words, 1)))
        x_dv = fx.logical_divide(x_tv, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        a_r0 = _shrui_i32(tid, 2)
        a_c_v4 = tid & fx.Int32(3)
        a_c_i32 = a_c_v4 * fx.Int32(4)
        b_r = _shrui_i32(tid, 1)
        b_half = tid & fx.Int32(1)
        b_col_i32 = b_half * fx.Int32(8)
        m3 = fx.Int32(0x03030303)
        m1 = fx.Int32(0x01010101)
        mask_lo2 = fx.Int32(3)
        mask_lo1 = fx.Int32(1)

        def _do_tile(x_d, W, WS, CB, Y, N, n_base):
            c0 = CB[0]
            c1 = CB[1]
            c2 = CB[2]
            c3 = CB[3]

            def _tile_body(kt, st):
                for it in range_constexpr(2):
                    r_loc = a_r0 + fx.Int32(it * 32)
                    r_glob = m_base + r_loc
                    if_a = scf.IfOp((r_glob < M).ir_value(), [zero_i4.ir_value().type], has_else=True)
                    with ir.InsertionPoint(if_a.then_block):
                        av = _load_vec(a_atom, 4, fx.Int32, x_d, r_glob * k_v4 + kt * fx.Int32(4) + a_c_v4)
                        scf.yield_([av.ir_value()])
                    with ir.InsertionPoint(if_a.else_block):
                        scf.yield_([zero_i4.ir_value()])
                    (a_lds.ptr + r_loc * fx.Int32(A_STRIDE) + a_c_i32).store(if_a.results[0])

                nr_glob = n_base + b_r
                in_n = nr_glob < N
                bp_base = b_lds.ptr + b_r * fx.Int32(B_STRIDE) + b_col_i32

                def _dec_b():
                    wb = nr_glob * w_row_words + kt * fx.Int32(3)
                    mw = W[wb + b_half]
                    w2 = W[wb + fx.Int32(2)]
                    sc = _load_e4m3_f32(WS, nr_glob * ws_row_bytes + _shrui_i32(kt, shift_g))
                    out_words = []
                    for q_loc in range_constexpr(4):
                        q_sh = q_loc * 2
                        m4 = (_shrui_i32(mw, q_sh) if q_sh > 0 else mw) & m3
                        q_s = b_half * fx.Int32(4) + fx.Int32(q_loc)
                        s4 = _shrui_i32(w2, q_s) & m1
                        f_vals = []
                        for bi in range_constexpr(4):
                            mi = (_shrui_i32(m4, bi * 8) if bi > 0 else m4) & mask_lo2
                            si = (_shrui_i32(s4, bi * 8) if bi > 0 else s4) & mask_lo1
                            f_vals.append(_lut4_signed_f32(mi, si, c0, c1, c2, c3) * sc)
                        out_words.append(_pack_bf16x2_rne(f_vals[0], f_vals[1]))
                        out_words.append(_pack_bf16x2_rne(f_vals[2], f_vals[3]))
                    bp_base.store(fx.Vector.from_elements(out_words[:4], fx.Int32).ir_value())
                    (bp_base + fx.Int32(4)).store(fx.Vector.from_elements(out_words[4:], fx.Int32).ir_value())

                if_b = scf.IfOp(in_n.ir_value(), [], has_else=True)
                with ir.InsertionPoint(if_b.then_block):
                    _dec_b()
                    scf.yield_([])
                with ir.InsertionPoint(if_b.else_block):
                    bp_base.store(zero_i4.ir_value())
                    (bp_base + fx.Int32(4)).store(zero_i4.ir_value())
                    scf.yield_([])

                _wg_barrier()
                cur = list(st)
                for ki in range_constexpr(2):
                    col = lg * fx.Int32(4) + fx.Int32(ki * 8)
                    af = [
                        (a_lds.ptr + (wm_off + fx.Int32(r * 16) + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x4)
                        for r in range_constexpr(REG_M)
                    ]
                    bf = [
                        (b_lds.ptr + (wn_off + fx.Int32(c * 16) + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x4)
                        for c in range_constexpr(REG_N)
                    ]
                    for r in range_constexpr(REG_M):
                        for c in range_constexpr(REG_N):
                            cur[r * REG_N + c] = _wmma_bf16(af[r], bf[c], cur[r * REG_N + c])
                _wg_barrier()
                return cur

            init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]
            acc = _scf_for_vecs(z, n_chunks, fx.Int32(1), init_v, _tile_body)
            for rm in range_constexpr(REG_M):
                for rn in range_constexpr(REG_N):
                    av = acc[rm * REG_N + rn]
                    mr_base = m_base + wm_off + fx.Int32(rm * 16) + lg * fx.Int32(8)
                    nr = n_base + wn_off + fx.Int32(rn * 16) + lw
                    in_n = nr < N
                    for ev in range_constexpr(8):
                        mr = mr_base + fx.Int32(ev)
                        _scf_if_do((mr < M) & in_n, lambda m_i=mr, v=av[ev]: Y.__setitem__(m_i * N + nr, v.to(fx.BFloat16)))

        if_q = scf.IfOp((blk < tq).ir_value(), [], has_else=True)
        with ir.InsertionPoint(if_q.then_block):
            _do_tile(x_dq, WQ, WSQ, CBQ, YQ, NQ, n_base_q)
            scf.yield_([])
        with ir.InsertionPoint(if_q.else_block):
            if_k = scf.IfOp((blk < (tq + tk)).ir_value(), [], has_else=True)
            with ir.InsertionPoint(if_k.then_block):
                _do_tile(x_dk, WK, WSK, CBK, YK, NK, (blk - tq) * fx.Int32(BN))
                scf.yield_([])
            with ir.InsertionPoint(if_k.else_block):
                _do_tile(x_dv, WV, WSV, CBV, YV, NV, (blk - tq - tk) * fx.Int32(BN))
                scf.yield_([])
            scf.yield_([])

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XK: fx.Pointer, XV: fx.Pointer,
        WQ: fx.Pointer, WSQ: fx.Pointer, CBQ: fx.Pointer,
        WK: fx.Pointer, WSK: fx.Pointer, CBK: fx.Pointer,
        WV: fx.Pointer, WSV: fx.Pointer, CBV: fx.Pointer,
        YQ: fx.Pointer, YK: fx.Pointer, YV: fx.Pointer,
        M: fx.Int32, NQ: fx.Int32, NK: fx.Int32, NV: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        tq = (NQ + fx.Int32(BN - 1)) // fx.Int32(BN)
        tk = (NK + fx.Int32(BN - 1)) // fx.Int32(BN)
        tv = (NV + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _qkv_wmma_kernel(XQ, XK, XV, WQ, WSQ, CBQ, WK, WSK, CBK, WV, WSV, CBV, YQ, YK, YV, M, NQ, NK, NV, K).launch(
            grid=(fx.max(tq + tk + tv, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(NTHR, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32,
            pi32, pi8, pf32, pi32, pi8, pf32, pi32, pi8, pf32,
            pbf, pbf, pbf,
            fx.Int32(64), fx.Int32(2048), fx.Int32(512), fx.Int32(512), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_moe_act_prep_launcher(dtype_str: str = "bf16", rot_block: int = 128):
    """MoE per-slot activation prep: BF16 [M*TK, K] -> optional / fp16(D) -> optional RWHT-128 -> BF16.
    smooth_mode: 0 = none, 1 = shared D[K], 2 = per-expert D[topk_ids[slot], K].
    """
    assert dtype_str == "bf16"
    assert rot_block in (0, 128)
    warps_per_cta = 4
    block_size = warps_per_cta * 32

    if rot_block == 128:

        @flyc.kernel(known_block_size=[block_size, 1, 1])
        def _moe_prep_r128_kernel(
            X: fx.Pointer,         # BF16 [SLOTS, K] (int32 [SLOTS, K/2])
            D: fx.Pointer,         # FP16 [K] or [E, K] (unread if smooth_mode == 0)
            TOPK_IDS: fx.Pointer,  # INT32 [SLOTS] (unread if smooth_mode != 2)
            X_OUT: fx.Pointer,     # BF16 [SLOTS, K] (int32 [SLOTS, K/2])
            SLOTS: fx.Int32,
            K: fx.Int32,
            smooth_mode: fx.Int32,
            rot_seed: fx.Int32,
        ):
            chunks_per_row = _shrui_i32(K, 7)
            total_chunks = SLOTS * chunks_per_row
            tid = fx.thread_idx.x
            warp = _shrui_i32(tid, 5)
            lane = tid & fx.Int32(31)
            g_chunk = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
            z = fx.Int32(0)

            if g_chunk < total_chunks:
                slot = g_chunk // chunks_per_row
                c_idx = g_chunk - slot * chunks_per_row
                k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)
                x_w2_row = _shrui_i32(K, 1)
                idx_w2 = slot * x_w2_row + c_idx * fx.Int32(64) + lane * fx.Int32(2)
                v0, v1 = _decode_bf16x2_to_f32x2(X[idx_w2])
                v2, v3 = _decode_bf16x2_to_f32x2(X[idx_w2 + fx.Int32(1)])

                if smooth_mode != z:
                    d_off = (smooth_mode == fx.Int32(2)).select(TOPK_IDS[slot] * K, z) + k_base
                    v0 = v0 / D[d_off].to(fx.Float32)
                    v1 = v1 / D[d_off + fx.Int32(1)].to(fx.Float32)
                    v2 = v2 / D[d_off + fx.Int32(2)].to(fx.Float32)
                    v3 = v3 / D[d_off + fx.Int32(3)].to(fx.Float32)

                v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)

                X_OUT[idx_w2] = _pack_bf16x2_rne(v0, v1)
                X_OUT[idx_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)

        @flyc.jit
        def launch_r128(
            X: fx.Pointer,
            D: fx.Pointer,
            TOPK_IDS: fx.Pointer,
            X_OUT: fx.Pointer,
            SLOTS: fx.Int32,
            K: fx.Int32,
            smooth_mode: fx.Int32,
            rot_seed: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            total_chunks = SLOTS * (K // fx.Int32(128))
            gx = (total_chunks + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
            _moe_prep_r128_kernel(X, D, TOPK_IDS, X_OUT, SLOTS, K, smooth_mode, rot_seed).launch(
                grid=(fx.max(gx, fx.Int32(1)), 1, 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_r128():
            pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
            pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
            return (pi32, pf16, pi32, pi32, fx.Int32(4), fx.Int32(2048), fx.Int32(2), fx.Int32(1337), fx.Stream(None))

        return launch_r128, sample_args_r128

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _moe_prep_r0_kernel(
        X: fx.Pointer,
        D: fx.Pointer,
        TOPK_IDS: fx.Pointer,
        X_OUT: fx.Pointer,
        SLOTS: fx.Int32,
        K: fx.Int32,
        smooth_mode: fx.Int32,
        rot_seed: fx.Int32,
    ):
        g_q = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        q_per_row = _shrui_i32(K, 2)
        total_q = SLOTS * q_per_row
        z = fx.Int32(0)

        if g_q < total_q:
            slot = g_q // q_per_row
            qi = g_q - slot * q_per_row
            k_base = qi * fx.Int32(4)
            idx_w2 = g_q * fx.Int32(2)
            xv0 = X[idx_w2]
            xv1 = X[idx_w2 + fx.Int32(1)]
            if smooth_mode != z:
                d_off = (smooth_mode == fx.Int32(2)).select(TOPK_IDS[slot] * K, z) + k_base
                v0, v1 = _decode_bf16x2_to_f32x2(xv0)
                v2, v3 = _decode_bf16x2_to_f32x2(xv1)
                v0 = v0 / D[d_off].to(fx.Float32)
                v1 = v1 / D[d_off + fx.Int32(1)].to(fx.Float32)
                v2 = v2 / D[d_off + fx.Int32(2)].to(fx.Float32)
                v3 = v3 / D[d_off + fx.Int32(3)].to(fx.Float32)
                X_OUT[idx_w2] = _pack_bf16x2_rne(v0, v1)
                X_OUT[idx_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)
            else:
                X_OUT[idx_w2] = xv0
                X_OUT[idx_w2 + fx.Int32(1)] = xv1

    @flyc.jit
    def launch_r0(
        X: fx.Pointer,
        D: fx.Pointer,
        TOPK_IDS: fx.Pointer,
        X_OUT: fx.Pointer,
        SLOTS: fx.Int32,
        K: fx.Int32,
        smooth_mode: fx.Int32,
        rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_q = SLOTS * (K // fx.Int32(4))
        gx = (total_q + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _moe_prep_r0_kernel(X, D, TOPK_IDS, X_OUT, SLOTS, K, smooth_mode, rot_seed).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args_r0():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        return (pi32, pf16, pi32, pi32, fx.Int32(4), fx.Int32(2048), fx.Int32(2), fx.Int32(0), fx.Stream(None))

    return launch_r0, sample_args_r0


def make_lloyd3nz_moe_w13_silu_launcher(dtype_str: str = "bf16", group_size: int = 32):
    """Stacked 3D MoE LLOYD3NZ Gate+Up+SiLU*Mul: writes MID [M*top_k, I] BF16.
    x_per_slot=0 reads X_PREP[m, H]; x_per_slot=1 reads X_PREP[m*top_k+s, H].
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    warps_per_cta = 4
    block_size = warps_per_cta * 32
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _moe_w13_kernel(
        X: fx.Pointer,        # BF16 [M, H] or [M*TK, H] (int32)
        TOPK_IDS: fx.Pointer, # INT32 [M*TK]
        W1: fx.Pointer,       # uint32 [E, I, (H/32)*3]
        WS1: fx.Pointer,      # uint8  [E, I, H/G]
        CB1: fx.Pointer,      # fp32   [E, 4]
        W3: fx.Pointer,       # uint32 [E, I, (H/32)*3]
        WS3: fx.Pointer,      # uint8  [E, I, H/G]
        CB3: fx.Pointer,      # fp32   [E, 4]
        MID: fx.Pointer,      # BF16   [M*TK, I]
        M: fx.Int32,
        top_k: fx.Int32,
        H: fx.Int32,
        I: fx.Int32,
        x_per_slot: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        row_i = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
        slot = fx.block_idx.y
        slots = M * top_k
        z = fx.Int32(0)

        if (row_i < I) & (slot < slots):
            e = TOPK_IDS[slot]
            n_chunks = _shrui_i32(H, 5)
            w_row_words = n_chunks * fx.Int32(3)
            ws_row_bytes = _shrui_i32(H, shift_k_g)
            x_row_idx = (x_per_slot != z).select(slot, slot // top_k)
            x_row_base = x_row_idx * _shrui_i32(H, 1)
            w_base = (e * I + row_i) * w_row_words
            ws_base = (e * I + row_i) * ws_row_bytes
            cb_base = e * fx.Int32(4)

            g_val = _dot_row_lloyd3nz_f32(
                X, W1, WS1, x_row_base, w_base, ws_base, n_chunks, lane, shift_g,
                CB1[cb_base], CB1[cb_base + fx.Int32(1)], CB1[cb_base + fx.Int32(2)], CB1[cb_base + fx.Int32(3)],
            )
            u_val = _dot_row_lloyd3nz_f32(
                X, W3, WS3, x_row_base, w_base, ws_base, n_chunks, lane, shift_g,
                CB3[cb_base], CB3[cb_base + fx.Int32(1)], CB3[cb_base + fx.Int32(2)], CB3[cb_base + fx.Int32(3)],
            )
            if lane == z:
                log2e = fx.Float32(1.4426950408889634)
                sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-g_val) * log2e))
                MID[slot * I + row_i] = (g_val * sig * u_val).to(fx.BFloat16)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        TOPK_IDS: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer, CB1: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer, CB3: fx.Pointer,
        MID: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, H: fx.Int32, I: fx.Int32, x_per_slot: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (I + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        gy = M * top_k
        _moe_w13_kernel(X, TOPK_IDS, W1, WS1, CB1, W3, WS3, CB3, MID, M, top_k, H, I, x_per_slot).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32, pi8, pf32, pi32, pi8, pf32, pbf,
            fx.Int32(1), fx.Int32(4), fx.Int32(2048), fx.Int32(1024), fx.Int32(0),
            fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_moe_w13_silu_prep_launcher(
    dtype_str: str = "bf16", group_size: int = 32, rot_block: int = 128
):
    """Fused MoE W1+W3+SiLU*Mul -> optional / fp16(D2) -> optional RWHT-128 -> BF16 [M*TK, I].

    Eliminates the intermediate MID[M*TK, I] BF16 roundtrip and separate lloyd3nz_moe_act_prep
    launch. smooth_mode: 0 = none, 1 = shared D2[I], 2 = per-expert D2[topk_ids[slot], I].
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert rot_block in (0, 128)
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    if rot_block == 128:
        warps_per_cta = 32
        block_size = warps_per_cta * 32  # 1024

        @fx.struct
        class MidShared:
            mid: fx.Array[fx.Float32, 128, 16]
            lut: fx.Array[fx.Float32, 16, 16]

        @flyc.kernel(known_block_size=[block_size, 1, 1])
        def _moe_w13_prep_r128_kernel(
            X: fx.Pointer,         # BF16 [M, H] or [M*TK, H] (int32)
            TOPK_IDS: fx.Pointer,  # INT32 [M*TK]
            W1: fx.Pointer,        # uint32 [E, I, (H/32)*3]
            WS1: fx.Pointer,       # uint8  [E, I, H/G]
            CB1: fx.Pointer,       # fp32   [E, 4]
            W3: fx.Pointer,        # uint32 [E, I, (H/32)*3]
            WS3: fx.Pointer,       # uint8  [E, I, H/G]
            CB3: fx.Pointer,       # fp32   [E, 4]
            D2: fx.Pointer,        # fp16   [I] or [E, I] (unread when smooth_mode == 0)
            OUT: fx.Pointer,       # BF16   [M*TK, I] (int32 [M*TK, I/2])
            M: fx.Int32,
            top_k: fx.Int32,
            H: fx.Int32,
            I: fx.Int32,
            x_per_slot: fx.Int32,
            smooth_mode: fx.Int32,
            rot_seed: fx.Int32,
        ):
            tid = fx.thread_idx.x
            warp = _shrui_i32(tid, 5)
            lane = tid & fx.Int32(31)
            c_idx = fx.block_idx.x
            slot = fx.block_idx.y
            slots = M * top_k
            c_per_row = _shrui_i32(I, 7)
            z = fx.Int32(0)
            smem = fx.SharedAllocator().allocate(MidShared).peek()
            mid_lds = smem.mid
            lut_lds = smem.lut
            x_rows = (x_per_slot != z).select(M * top_k, M)
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(x_rows * _shrui_i32(H, 1), 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

            if (c_idx < c_per_row) & (slot < slots):
                e = TOPK_IDS[slot]
                c_base = c_idx * fx.Int32(128)
                n_chunks = _shrui_i32(H, 5)
                w_row_words = n_chunks * fx.Int32(3)
                ws_row_bytes = _shrui_i32(H, shift_k_g)
                x_row_idx = (x_per_slot != z).select(slot, slot // top_k)
                x_vec_base = x_row_idx * _shrui_i32(H, 3)
                cb_base = e * fx.Int32(4)
                if tid < fx.Int32(8):
                    mi4 = tid & fx.Int32(3)
                    sgn = (tid >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
                    (lut_lds.ptr + tid).store((CB1[cb_base + mi4] * sgn).ir_value())
                    (lut_lds.ptr + fx.Int32(8) + tid).store((CB3[cb_base + mi4] * sgn).ir_value())
                _wg_barrier()
                log2e = fx.Float32(1.4426950408889634)

                def _row_body(ri, st):
                    row_i = c_base + ri
                    w_base = (e * I + row_i) * w_row_words
                    ws_base = (e * I + row_i) * ws_row_bytes
                    g_val, u_val = _dot_row_lloyd3nz_pair_lut_v_f32(
                        x_d, a_atom, x_vec_base, lut_lds.ptr,
                        W1, WS1, w_base, ws_base,
                        W3, WS3, w_base, ws_base,
                        n_chunks, lane, shift_g,
                    )
                    if lane == z:
                        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-g_val) * log2e))
                        (mid_lds.ptr + ri).store((g_val * sig * u_val).ir_value())
                    return st

                _scf_for(warp, fx.Int32(128), fx.Int32(warps_per_cta), [z], _row_body)
                _wg_barrier()

                if warp == z:
                    l4 = lane * fx.Int32(4)
                    k_base = c_base + l4
                    v0 = (mid_lds.ptr + l4).load(fx.Float32)
                    v1 = (mid_lds.ptr + l4 + fx.Int32(1)).load(fx.Float32)
                    v2 = (mid_lds.ptr + l4 + fx.Int32(2)).load(fx.Float32)
                    v3 = (mid_lds.ptr + l4 + fx.Int32(3)).load(fx.Float32)
                    if smooth_mode != z:
                        d_off = (smooth_mode == fx.Int32(2)).select(e * I, z) + k_base
                        v0 = v0 / D2[d_off].to(fx.Float32)
                        v1 = v1 / D2[d_off + fx.Int32(1)].to(fx.Float32)
                        v2 = v2 / D2[d_off + fx.Int32(2)].to(fx.Float32)
                        v3 = v3 / D2[d_off + fx.Int32(3)].to(fx.Float32)
                    v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                    v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                    v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                    v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                    v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                    out_w2 = slot * _shrui_i32(I, 1) + _shrui_i32(c_base, 1) + lane * fx.Int32(2)
                    OUT[out_w2] = _pack_bf16x2_rne(v0, v1)
                    OUT[out_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)

        @flyc.jit
        def launch_r128(
            X: fx.Pointer,
            TOPK_IDS: fx.Pointer,
            W1: fx.Pointer, WS1: fx.Pointer, CB1: fx.Pointer,
            W3: fx.Pointer, WS3: fx.Pointer, CB3: fx.Pointer,
            D2: fx.Pointer,
            OUT: fx.Pointer,
            M: fx.Int32, top_k: fx.Int32, H: fx.Int32, I: fx.Int32,
            x_per_slot: fx.Int32, smooth_mode: fx.Int32, rot_seed: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            gx = I // fx.Int32(128)
            gy = M * top_k
            _moe_w13_prep_r128_kernel(
                X, TOPK_IDS, W1, WS1, CB1, W3, WS3, CB3, D2, OUT,
                M, top_k, H, I, x_per_slot, smooth_mode, rot_seed,
            ).launch(
                grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
                block=(block_size, 1, 1),
                stream=stream,
            )

        def sample_args_r128():
            pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
            pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
            pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
            pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
            return (
                pi32, pi32, pi32, pi8, pf32, pi32, pi8, pf32, pf16, pi32,
                fx.Int32(1), fx.Int32(4), fx.Int32(2048), fx.Int32(1024),
                fx.Int32(0), fx.Int32(2), fx.Int32(1337),
                fx.Stream(None),
            )

        return launch_r128, sample_args_r128

    warps_per_cta = 4
    block_size = warps_per_cta * 32

    @fx.struct
    class W13R0DecodeShared:
        lut: fx.Array[fx.Float32, 16, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _moe_w13_prep_r0_kernel(
        X: fx.Pointer,         # BF16 [M, H] or [M*TK, H] (int32)
        TOPK_IDS: fx.Pointer,  # INT32 [M*TK]
        W1: fx.Pointer,        # uint32 [E, I, (H/32)*3]
        WS1: fx.Pointer,       # uint8  [E, I, H/G]
        CB1: fx.Pointer,       # fp32   [E, 4]
        W3: fx.Pointer,        # uint32 [E, I, (H/32)*3]
        WS3: fx.Pointer,       # uint8  [E, I, H/G]
        CB3: fx.Pointer,       # fp32   [E, 4]
        D2: fx.Pointer,        # fp16   [I] or [E, I] (unread when smooth_mode == 0)
        OUT: fx.Pointer,       # BF16   [M*TK, I]
        M: fx.Int32,
        top_k: fx.Int32,
        H: fx.Int32,
        I: fx.Int32,
        x_per_slot: fx.Int32,
        smooth_mode: fx.Int32,
        rot_seed: fx.Int32,
    ):
        del rot_seed
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        row_i = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
        slot = fx.block_idx.y
        slots = M * top_k
        z = fx.Int32(0)
        x_rows = (x_per_slot != z).select(M * top_k, M)
        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(x_rows * _shrui_i32(H, 1), 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        smem = fx.SharedAllocator().allocate(W13R0DecodeShared).peek()
        lut_lds = smem.lut
        e = TOPK_IDS[slot]
        cb_base = e * fx.Int32(4)
        if tid < fx.Int32(8):
            mi4 = tid & fx.Int32(3)
            sgn = (tid >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
            (lut_lds.ptr + tid).store((CB1[cb_base + mi4] * sgn).ir_value())
            (lut_lds.ptr + fx.Int32(8) + tid).store((CB3[cb_base + mi4] * sgn).ir_value())
        _wg_barrier()

        if (row_i < I) & (slot < slots):
            n_chunks = _shrui_i32(H, 5)
            w_row_words = n_chunks * fx.Int32(3)
            ws_row_bytes = _shrui_i32(H, shift_k_g)
            x_row_idx = (x_per_slot != z).select(slot, slot // top_k)
            x_vec_base = x_row_idx * _shrui_i32(H, 3)
            w_base = (e * I + row_i) * w_row_words
            ws_base = (e * I + row_i) * ws_row_bytes

            g_val, u_val = _dot_row_lloyd3nz_pair_lut_v_f32(
                x_d, a_atom, x_vec_base, lut_lds.ptr,
                W1, WS1, w_base, ws_base,
                W3, WS3, w_base, ws_base,
                n_chunks, lane, shift_g,
            )
            if lane == z:
                log2e = fx.Float32(1.4426950408889634)
                sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-g_val) * log2e))
                val = g_val * sig * u_val
                if smooth_mode != z:
                    d_off = (smooth_mode == fx.Int32(2)).select(e * I, z) + row_i
                    val = val / D2[d_off].to(fx.Float32)
                OUT[slot * I + row_i] = val.to(fx.BFloat16)

    @flyc.jit
    def launch_r0(
        X: fx.Pointer,
        TOPK_IDS: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer, CB1: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer, CB3: fx.Pointer,
        D2: fx.Pointer,
        OUT: fx.Pointer,
        M: fx.Int32, top_k: fx.Int32, H: fx.Int32, I: fx.Int32,
        x_per_slot: fx.Int32, smooth_mode: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (I + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        gy = M * top_k
        _moe_w13_prep_r0_kernel(
            X, TOPK_IDS, W1, WS1, CB1, W3, WS3, CB3, D2, OUT,
            M, top_k, H, I, x_per_slot, smooth_mode, rot_seed,
        ).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args_r0():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32, pi8, pf32, pi32, pi8, pf32, pf16, pbf,
            fx.Int32(1), fx.Int32(4), fx.Int32(2048), fx.Int32(1024),
            fx.Int32(0), fx.Int32(2), fx.Int32(0),
            fx.Stream(None),
        )

    return launch_r0, sample_args_r0


def make_lloyd3nz_moe_w2_launcher(dtype_str: str = "bf16", group_size: int = 32):
    """Stacked 3D MoE LLOYD3NZ routed projection: X[M, I] or X[M*TK, I] @ W[e, H, I]^T -> PART[M*TK, H] BF16.
    x_per_slot=0 reads X[slot // TK, I]; x_per_slot=1 reads X[slot, I].
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    warps_per_cta = 4
    block_size = warps_per_cta * 32
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class W2DecodeShared:
        lut: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _moe_w2_kernel(
        X: fx.Pointer,        # BF16 [M, I] or [M*TK, I] (int32)
        TOPK_IDS: fx.Pointer, # INT32 [M*TK]
        W2: fx.Pointer,       # uint32 [E, H, (I/32)*3]
        WS2: fx.Pointer,      # uint8  [E, H, I/G]
        CB2: fx.Pointer,      # fp32   [E, 4]
        PART: fx.Pointer,     # BF16   [M*TK, H]
        SLOTS: fx.Int32,
        TK: fx.Int32,
        H: fx.Int32,
        I: fx.Int32,
        x_per_slot: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        row_h = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
        slot = fx.block_idx.y
        z = fx.Int32(0)
        smem = fx.SharedAllocator().allocate(W2DecodeShared).peek()
        lut_lds = smem.lut
        e = TOPK_IDS[slot]
        cb_base = e * fx.Int32(4)
        if tid < fx.Int32(8):
            mi4 = tid & fx.Int32(3)
            sgn = (tid >= fx.Int32(4)).select(fx.Float32(-1.0), fx.Float32(1.0))
            (lut_lds.ptr + tid).store((CB2[cb_base + mi4] * sgn).ir_value())
        _wg_barrier()
        x_rows = (x_per_slot != z).select(SLOTS, SLOTS // TK)
        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(x_rows * _shrui_i32(I, 1), 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        if (row_h < H) & (slot < SLOTS):
            n_chunks = _shrui_i32(I, 5)
            w_row_words = n_chunks * fx.Int32(3)
            ws_row_bytes = _shrui_i32(I, shift_k_g)
            x_row_idx = (x_per_slot != z).select(slot, slot // TK)
            x_vec_base = x_row_idx * _shrui_i32(I, 3)
            w_base = (e * H + row_h) * w_row_words
            ws_base = (e * H + row_h) * ws_row_bytes

            tot = _dot_row_lloyd3nz_lut_v_f32(
                x_d, a_atom, x_vec_base, lut_lds.ptr, W2, WS2, w_base, ws_base, n_chunks, lane, shift_g,
            )
            if lane == z:
                PART[slot * H + row_h] = tot.to(fx.BFloat16)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        TOPK_IDS: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, CB2: fx.Pointer,
        PART: fx.Pointer,
        SLOTS: fx.Int32, TK: fx.Int32, H: fx.Int32, I: fx.Int32, x_per_slot: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        _moe_w2_kernel(X, TOPK_IDS, W2, WS2, CB2, PART, SLOTS, TK, H, I, x_per_slot).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(SLOTS, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32, pi8, pf32, pbf,
            fx.Int32(4), fx.Int32(2), fx.Int32(2048), fx.Int32(1024), fx.Int32(1),
            fx.Stream(None),
        )

    return launch, sample_args


def _decode_lloyd3nz_half_words(W, WS, wb, ws_idx, b_half, c0, c1, c2, c3):
    """Decode one 16-weight half of a 32-elem chunk -> 8 packed BF16x2 int32 words."""
    m3 = fx.Int32(0x03030303)
    m1 = fx.Int32(0x01010101)
    mask_lo2 = fx.Int32(3)
    mask_lo1 = fx.Int32(1)
    mw = W[wb + b_half]
    w2 = W[wb + fx.Int32(2)]
    sc = _load_e4m3_f32(WS, ws_idx)
    out_words = []
    for q_loc in range_constexpr(4):
        q_sh = q_loc * 2
        m4 = (_shrui_i32(mw, q_sh) if q_sh > 0 else mw) & m3
        q_s = b_half * fx.Int32(4) + fx.Int32(q_loc)
        s4 = _shrui_i32(w2, q_s) & m1
        f_vals = []
        for bi in range_constexpr(4):
            mi = (_shrui_i32(m4, bi * 8) if bi > 0 else m4) & mask_lo2
            si = (_shrui_i32(s4, bi * 8) if bi > 0 else s4) & mask_lo1
            f_vals.append(_lut4_signed_f32(mi, si, c0, c1, c2, c3) * sc)
        out_words.append(_pack_bf16x2_rne(f_vals[0], f_vals[1]))
        out_words.append(_pack_bf16x2_rne(f_vals[2], f_vals[3]))
    return out_words


def make_lloyd3nz_moe_w13_silu_prep_wmma_launcher(
    dtype_str: str = "bf16", group_size: int = 32, rot_block: int = 128, bm: int = 16
):
    """Grouped BF16 WMMA MoE LLOYD3NZ Gate+Up+SiLU*Mul -> prep (optional D2 + RWHT-128).

    Uses CSR (sorted_slot, expert_offsets) from moe_align_sort. Tile BM=16/32, BN=128,
    BK=32; 8 waves (256 threads), one 16x16 WMMA tile per wave along N.
    Requires N % 128 == 0 and K % 32 == 0.
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert rot_block in (0, 128)
    assert bm in (16, 32)
    BM = bm
    REG_M = BM // 16
    BN = 128
    BK = 32
    BK_W2 = BK // 2
    PAD = 4
    A_STRIDE = BK_W2 + PAD   # 20 int32
    B_STRIDE = BK_W2 + PAD   # 20 int32
    NTHR = 256
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class MoeW13WmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        bg_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        bu_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        vals_lds: fx.Array[fx.Float32, BM * BN, 16]
        pair_lds: fx.Array[fx.Int32, BM, 16]
        tok_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_w13_prep_wmma_kernel(
        X: fx.Pointer,
        SORTED_SLOT: fx.Pointer,
        EXPERT_OFFSETS: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer, CB1: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer, CB3: fx.Pointer,
        D2: fx.Pointer,
        OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, I: fx.Int32, TK: fx.Int32,
        per_slot: fx.Int32, smooth_mode: fx.Int32, rot_seed: fx.Int32,
    ):
        blk = fx.block_idx.x
        e = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        local_n = wave * fx.Int32(16) + lw
        row_base = blk * fx.Int32(BN)
        smem = fx.SharedAllocator().allocate(MoeW13WmmaShared).peek()
        a_lds = smem.a_lds
        bg_lds = smem.bg_lds
        bu_lds = smem.bu_lds
        vals_lds = smem.vals_lds
        pair_lds = smem.pair_lds
        tok_lds = smem.tok_lds

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        zero_i4 = fx.Vector.from_elements([z, z, z, z], fx.Int32)
        zero_f8 = fx.Vector.from_elements([zf] * 8, fx.Float32)

        n_chunks = _shrui_i32(H, 5)
        w_row_words = n_chunks * fx.Int32(3)
        ws_row_bytes = _shrui_i32(H, shift_k_g)
        k_w2 = _shrui_i32(H, 1)
        k_v4 = _shrui_i32(H, 3)
        x_rows = (per_slot != z).select(M * TK, M)
        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(x_rows * k_w2, 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        cb_base = e * fx.Int32(4)
        c10 = CB1[cb_base]
        c11 = CB1[cb_base + fx.Int32(1)]
        c12 = CB1[cb_base + fx.Int32(2)]
        c13 = CB1[cb_base + fx.Int32(3)]
        c30 = CB3[cb_base]
        c31 = CB3[cb_base + fx.Int32(1)]
        c32 = CB3[cb_base + fx.Int32(2)]
        c33 = CB3[cb_base + fx.Int32(3)]
        w1_e = e * I * w_row_words
        ws1_e = e * I * ws_row_bytes
        w3_e = e * I * w_row_words
        ws3_e = e * I * ws_row_bytes

        b_r = _shrui_i32(tid, 1)
        b_half = tid & fx.Int32(1)
        b_col_i32 = b_half * fx.Int32(8)
        nr_b = row_base + b_r
        is_a_load = tid < fx.Int32(64 * REG_M)
        is_a_row = _shrui_i32(tid, 2)
        a_cv = tid & fx.Int32(3)
        log2e = fx.Float32(1.4426950408889634)

        p_beg = EXPERT_OFFSETS[e]
        p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            t_cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))

            def _init_ids():
                idx_s = (tid < t_cnt).select(base + tid, base)
                pid = SORTED_SLOT[idx_s]
                (pair_lds.ptr + tid).store(pid.ir_value())
                tokv = (per_slot != z).select(pid, pid // TK)
                (tok_lds.ptr + tid).store(tokv.ir_value())

            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            def _tile_body(kt, st):
                cur = list(st)
                if_a = scf.IfOp(is_a_load.ir_value(), [], has_else=False)
                with ir.InsertionPoint(if_a.then_block):
                    tk = (tok_lds.ptr + is_a_row).load(fx.Int32)
                    av = _load_vec(a_atom, 4, fx.Int32, x_d, tk * k_v4 + kt * fx.Int32(4) + a_cv)
                    (a_lds.ptr + is_a_row * fx.Int32(A_STRIDE) + a_cv * fx.Int32(4)).store(av.ir_value())
                    scf.yield_([])

                wb1 = w1_e + nr_b * w_row_words + kt * fx.Int32(3)
                ws_i1 = ws1_e + nr_b * ws_row_bytes + _shrui_i32(kt, shift_g)
                words1 = _decode_lloyd3nz_half_words(W1, WS1, wb1, ws_i1, b_half, c10, c11, c12, c13)
                bp1 = bg_lds.ptr + b_r * fx.Int32(B_STRIDE) + b_col_i32
                bp1.store(fx.Vector.from_elements(words1[:4], fx.Int32).ir_value())
                (bp1 + fx.Int32(4)).store(fx.Vector.from_elements(words1[4:], fx.Int32).ir_value())
                wb3 = w3_e + nr_b * w_row_words + kt * fx.Int32(3)
                ws_i3 = ws3_e + nr_b * ws_row_bytes + _shrui_i32(kt, shift_g)
                words3 = _decode_lloyd3nz_half_words(W3, WS3, wb3, ws_i3, b_half, c30, c31, c32, c33)
                bp3 = bu_lds.ptr + b_r * fx.Int32(B_STRIDE) + b_col_i32
                bp3.store(fx.Vector.from_elements(words3[:4], fx.Int32).ir_value())
                (bp3 + fx.Int32(4)).store(fx.Vector.from_elements(words3[4:], fx.Int32).ir_value())

                _wg_barrier()
                for ki in range_constexpr(2):
                    col = lg * fx.Int32(4) + fx.Int32(ki * 8)
                    bfg = (bg_lds.ptr + local_n * fx.Int32(B_STRIDE) + col).load(fx.Int32x4)
                    bfu = (bu_lds.ptr + local_n * fx.Int32(B_STRIDE) + col).load(fx.Int32x4)
                    for rm in range_constexpr(REG_M):
                        af = (a_lds.ptr + (lw + fx.Int32(rm * 16)) * fx.Int32(A_STRIDE) + col).load(fx.Int32x4)
                        cur[rm] = _wmma_bf16(af, bfg, cur[rm])
                        cur[REG_M + rm] = _wmma_bf16(af, bfu, cur[REG_M + rm])
                _wg_barrier()
                return cur

            acc = _scf_for_vecs(z, n_chunks, fx.Int32(1), [zero_f8 for _ in range_constexpr(2 * REG_M)], _tile_body)
            for rm in range_constexpr(REG_M):
                acc_g = acc[rm]
                acc_u = acc[REG_M + rm]
                for ev in range_constexpr(8):
                    mr = fx.Int32(rm * 16) + lg * fx.Int32(8) + fx.Int32(ev)
                    gv = acc_g[ev]
                    uv = acc_u[ev]
                    sig = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2((-gv) * log2e))
                    (vals_lds.ptr + mr * fx.Int32(BN) + local_n).store((gv * sig * uv).ir_value())
            _wg_barrier()

            for ti in range_constexpr(BM // 8):
                t_i = wave + fx.Int32(ti * 8)

                def _epi(t_v=t_i):
                    slot = (pair_lds.ptr + t_v).load(fx.Int32)
                    k_base = row_base + lane * fx.Int32(4)
                    vv = (vals_lds.ptr + t_v * fx.Int32(BN) + lane * fx.Int32(4)).load(fx.Float32x4)
                    v0, v1, v2, v3 = vv[0], vv[1], vv[2], vv[3]
                    if smooth_mode != z:
                        d_off = (smooth_mode == fx.Int32(2)).select(e * I, z) + k_base
                        v0 = v0 / D2[d_off].to(fx.Float32)
                        v1 = v1 / D2[d_off + fx.Int32(1)].to(fx.Float32)
                        v2 = v2 / D2[d_off + fx.Int32(2)].to(fx.Float32)
                        v3 = v3 / D2[d_off + fx.Int32(3)].to(fx.Float32)
                    if const_expr(rot_block == 128):
                        v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                        v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                        v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                        v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                        v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)
                    out_w2 = slot * _shrui_i32(I, 1) + _shrui_i32(row_base, 1) + lane * fx.Int32(2)
                    OUT[out_w2] = _pack_bf16x2_rne(v0, v1)
                    OUT[out_w2 + fx.Int32(1)] = _pack_bf16x2_rne(v2, v3)

                _scf_if_do(t_i < t_cnt, _epi)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        X: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W1: fx.Pointer, WS1: fx.Pointer, CB1: fx.Pointer,
        W3: fx.Pointer, WS3: fx.Pointer, CB3: fx.Pointer,
        D2: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32, TK: fx.Int32,
        per_slot: fx.Int32, smooth_mode: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _moe_w13_prep_wmma_kernel(
            X, SORTED_SLOT, EXPERT_OFFSETS,
            W1, WS1, CB1, W3, WS3, CB3, D2, OUT,
            M, H, I, TK, per_slot, smooth_mode, rot_seed,
        ).launch(
            grid=(fx.max(I // fx.Int32(BN), fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
            block=(NTHR, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32, pi32, pi8, pf32, pi32, pi8, pf32, pf16, pi32,
            fx.Int32(128), fx.Int32(64), fx.Int32(2048), fx.Int32(1536), fx.Int32(4),
            fx.Int32(0), fx.Int32(1), fx.Int32(1337), fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_moe_w2_wmma_launcher(dtype_str: str = "bf16", group_size: int = 32, bm: int = 16):
    """Grouped BF16 WMMA MoE LLOYD3NZ routed down projection.

    Reads X_slot (per_slot=1: [M*TK, I], per_slot=0: [M, I]) by sorted slot id;
    W2 [E, H, I] -> PART [M*TK, H] scattered to original slot rows.
    Tile BM=16/32, BN=128, BK=32; requires H % 128 == 0 and I % 32 == 0.
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert bm in (16, 32)
    BM = bm
    REG_M = BM // 16
    BN = 128
    BK = 32
    BK_W2 = BK // 2
    PAD = 4
    A_STRIDE = BK_W2 + PAD
    B_STRIDE = BK_W2 + PAD
    NTHR = 256
    shift_g = 0 if group_size == 32 else 1
    shift_k_g = 5 if group_size == 32 else 6

    @fx.struct
    class MoeW2WmmaShared:
        a_lds: fx.Array[fx.Int32, BM * A_STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * B_STRIDE, 16]
        pair_lds: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _moe_w2_wmma_kernel(
        X: fx.Pointer,
        SORTED_SLOT: fx.Pointer,
        EXPERT_OFFSETS: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, CB2: fx.Pointer,
        PART: fx.Pointer,
        M: fx.Int32, H: fx.Int32, I: fx.Int32, TK: fx.Int32, per_slot: fx.Int32,
    ):
        blk = fx.block_idx.x
        e = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        local_n = wave * fx.Int32(16) + lw
        col_base = blk * fx.Int32(BN)
        smem = fx.SharedAllocator().allocate(MoeW2WmmaShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        pair_lds = smem.pair_lds

        z = fx.Int32(0)
        zf = fx.Float32(0.0)
        zero_f8 = fx.Vector.from_elements([zf] * 8, fx.Float32)

        n_chunks = _shrui_i32(I, 5)
        w_row_words = n_chunks * fx.Int32(3)
        ws_row_bytes = _shrui_i32(I, shift_k_g)
        k_w2 = _shrui_i32(I, 1)
        k_v4 = _shrui_i32(I, 3)
        x_rows = (per_slot != z).select(M * TK, M)
        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(x_rows * k_w2, 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        cb_base = e * fx.Int32(4)
        c0 = CB2[cb_base]
        c1 = CB2[cb_base + fx.Int32(1)]
        c2 = CB2[cb_base + fx.Int32(2)]
        c3 = CB2[cb_base + fx.Int32(3)]
        w2_e = e * H * w_row_words
        ws2_e = e * H * ws_row_bytes

        b_r = _shrui_i32(tid, 1)
        b_half = tid & fx.Int32(1)
        b_col_i32 = b_half * fx.Int32(8)
        nr_b = col_base + b_r
        is_a_load = tid < fx.Int32(64 * REG_M)
        is_a_row = _shrui_i32(tid, 2)
        a_cv = tid & fx.Int32(3)

        p_beg = EXPERT_OFFSETS[e]
        p_end = EXPERT_OFFSETS[e + fx.Int32(1)]
        idx_ty = ir.IndexType.get()
        i32_ty = ir.IntegerType.get_signless(32)
        for_op = scf.ForOp(
            arith.index_cast(idx_ty, p_beg.ir_value()),
            arith.index_cast(idx_ty, p_end.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(BM).ir_value()),
            [],
        )
        with ir.InsertionPoint(for_op.body):
            base = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
            rem = p_end - base
            t_cnt = (rem < fx.Int32(BM)).select(rem, fx.Int32(BM))

            def _init_ids():
                idx_s = (tid < t_cnt).select(base + tid, base)
                (pair_lds.ptr + tid).store(SORTED_SLOT[idx_s].ir_value())

            _scf_if_do(tid < fx.Int32(BM), _init_ids)
            _wg_barrier()

            def _tile_body(kt, st):
                cur = list(st)
                if_a = scf.IfOp(is_a_load.ir_value(), [], has_else=False)
                with ir.InsertionPoint(if_a.then_block):
                    pid = (pair_lds.ptr + is_a_row).load(fx.Int32)
                    tok = (per_slot != z).select(pid, pid // TK)
                    av = _load_vec(a_atom, 4, fx.Int32, x_d, tok * k_v4 + kt * fx.Int32(4) + a_cv)
                    (a_lds.ptr + is_a_row * fx.Int32(A_STRIDE) + a_cv * fx.Int32(4)).store(av.ir_value())
                    scf.yield_([])

                wb = w2_e + nr_b * w_row_words + kt * fx.Int32(3)
                ws_i = ws2_e + nr_b * ws_row_bytes + _shrui_i32(kt, shift_g)
                words = _decode_lloyd3nz_half_words(W2, WS2, wb, ws_i, b_half, c0, c1, c2, c3)
                bp = b_lds.ptr + b_r * fx.Int32(B_STRIDE) + b_col_i32
                bp.store(fx.Vector.from_elements(words[:4], fx.Int32).ir_value())
                (bp + fx.Int32(4)).store(fx.Vector.from_elements(words[4:], fx.Int32).ir_value())

                _wg_barrier()
                for ki in range_constexpr(2):
                    col = lg * fx.Int32(4) + fx.Int32(ki * 8)
                    bf = (b_lds.ptr + local_n * fx.Int32(B_STRIDE) + col).load(fx.Int32x4)
                    for rm in range_constexpr(REG_M):
                        af = (a_lds.ptr + (lw + fx.Int32(rm * 16)) * fx.Int32(A_STRIDE) + col).load(fx.Int32x4)
                        cur[rm] = _wmma_bf16(af, bf, cur[rm])
                _wg_barrier()
                return cur

            acc = _scf_for_vecs(z, n_chunks, fx.Int32(1), [zero_f8 for _ in range_constexpr(REG_M)], _tile_body)
            out_col = col_base + local_n
            for rm in range_constexpr(REG_M):
                for ev in range_constexpr(8):
                    mr = fx.Int32(rm * 16) + lg * fx.Int32(8) + fx.Int32(ev)

                    def _st(m_v=mr, v_v=acc[rm][ev]):
                        slot = (pair_lds.ptr + m_v).load(fx.Int32)
                        PART[slot * H + out_col] = v_v.to(fx.BFloat16)

                    _scf_if_do(mr < t_cnt, _st)
            _wg_barrier()
            scf.yield_([])

    @flyc.jit
    def launch(
        X: fx.Pointer, SORTED_SLOT: fx.Pointer, EXPERT_OFFSETS: fx.Pointer,
        W2: fx.Pointer, WS2: fx.Pointer, CB2: fx.Pointer, PART: fx.Pointer,
        M: fx.Int32, E: fx.Int32, H: fx.Int32, I: fx.Int32, TK: fx.Int32, per_slot: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _moe_w2_wmma_kernel(
            X, SORTED_SLOT, EXPERT_OFFSETS, W2, WS2, CB2, PART,
            M, H, I, TK, per_slot,
        ).launch(
            grid=(fx.max(H // fx.Int32(BN), fx.Int32(1)), fx.max(E, fx.Int32(1)), 1),
            block=(NTHR, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi32, pi32, pi8, pf32, pbf,
            fx.Int32(128), fx.Int32(64), fx.Int32(2048), fx.Int32(1536),
            fx.Int32(4), fx.Int32(1), fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_act_quant_launcher(dtype_str: str = "bf16", rot_block: int = 128,
                                     group_size: int = 32):
    """BF16 [M, K] -> optional x/D -> optional RWHT-128 -> per-group INT8 quant.

    Outputs:
      XQ INT8 [M, K]                  (viewed as int32 [M, K/4], 4 int8 per word)
      XS FP32 [K/group_size, XS_STRIDE]  (group-major; XS_STRIDE = padded M)
    Requires K % 128 == 0 and group_size in {32, 64}.
    """
    assert dtype_str == "bf16"
    assert rot_block in (0, 128)
    assert group_size in (32, 64)
    warps_per_cta = 4
    block_size = warps_per_cta * 32
    lanes_per_group = group_size // 4
    groups_per_chunk = 128 // group_size
    lane_mask_g = lanes_per_group - 1

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _act_quant_kernel(
        X: fx.Pointer,      # BF16 [M, K] viewed as int32 [M, K/2]
        D: fx.Pointer,      # FP16 [K] (unread when has_smooth == 0)
        XQ: fx.Pointer,     # INT8 [M, K] viewed as int32 [M, K/4]
        XS: fx.Pointer,     # FP32 [G, XS_STRIDE]
        M: fx.Int32,
        K: fx.Int32,
        XS_STRIDE: fx.Int32,
        has_smooth: fx.Int32,
        rot_seed: fx.Int32,
    ):
        chunks_per_row = _shrui_i32(K, 7)
        total_chunks = M * chunks_per_row
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        g_chunk = fx.block_idx.x * fx.Int32(warps_per_cta) + warp
        z = fx.Int32(0)

        if g_chunk < total_chunks:
            m = g_chunk // chunks_per_row
            c_idx = g_chunk - m * chunks_per_row
            k_base = c_idx * fx.Int32(128) + lane * fx.Int32(4)

            x_w2_row = _shrui_i32(K, 1)
            idx_w2 = m * x_w2_row + c_idx * fx.Int32(64) + lane * fx.Int32(2)
            xv0 = X[idx_w2]
            xv1 = X[idx_w2 + fx.Int32(1)]
            v0, v1 = _decode_bf16x2_to_f32x2(xv0)
            v2, v3 = _decode_bf16x2_to_f32x2(xv1)

            if has_smooth != z:
                v0 = v0 / D[k_base].to(fx.Float32)
                v1 = v1 / D[k_base + fx.Int32(1)].to(fx.Float32)
                v2 = v2 / D[k_base + fx.Int32(2)].to(fx.Float32)
                v3 = v3 / D[k_base + fx.Int32(3)].to(fx.Float32)

            if rot_block == 128:
                v0 = _fmix32_sign_flip(v0, k_base, rot_seed)
                v1 = _fmix32_sign_flip(v1, k_base + fx.Int32(1), rot_seed)
                v2 = _fmix32_sign_flip(v2, k_base + fx.Int32(2), rot_seed)
                v3 = _fmix32_sign_flip(v3, k_base + fx.Int32(3), rot_seed)
                v0, v1, v2, v3 = _fwht128_wave32(v0, v1, v2, v3, lane)

            la = fx.max(fx.max(fmath.absf(v0), fmath.absf(v1)),
                        fx.max(fmath.absf(v2), fmath.absf(v3)))
            amax = la
            if lanes_per_group >= 2:
                amax = fx.max(amax, fx.shuffle_xor(amax, 1, width=32))
            if lanes_per_group >= 4:
                amax = fx.max(amax, fx.shuffle_xor(amax, 2, width=32))
            if lanes_per_group >= 8:
                amax = fx.max(amax, fx.shuffle_xor(amax, 4, width=32))
            if lanes_per_group >= 16:
                amax = fx.max(amax, fx.shuffle_xor(amax, 8, width=32))

            zero_f = fx.Float32(0.0)
            scale = amax * fx.Float32(1.0 / 127.0)
            inv_scale = (amax > zero_f).select(fx.Float32(127.0) / amax, zero_f)
            q0 = _quant_i8_elem(v0, inv_scale)
            q1 = _quant_i8_elem(v1, inv_scale)
            q2 = _quant_i8_elem(v2, inv_scale)
            q3 = _quant_i8_elem(v3, inv_scale)
            XQ[m * _shrui_i32(K, 2) + c_idx * fx.Int32(32) + lane] = _pack_4_i8(q0, q1, q2, q3)
            if (lane & fx.Int32(lane_mask_g)) == z:
                g = c_idx * fx.Int32(groups_per_chunk) + (lane // fx.Int32(lanes_per_group))
                XS[g * XS_STRIDE + m] = scale

    @flyc.jit
    def launch(
        X: fx.Pointer, D: fx.Pointer, XQ: fx.Pointer, XS: fx.Pointer,
        M: fx.Int32, K: fx.Int32, XS_STRIDE: fx.Int32,
        has_smooth: fx.Int32, rot_seed: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        total_chunks = M * (K // fx.Int32(128))
        grid_x = (total_chunks + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        _act_quant_kernel(X, D, XQ, XS, M, K, XS_STRIDE, has_smooth, rot_seed).launch(
            grid=(fx.max(grid_x, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf16 = flyc.from_c_void_p(fx.Float16, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pi32, pf16, pi32, pf32,
            fx.Int32(128), fx.Int32(2048), fx.Int32(128),
            fx.Int32(1), fx.Int32(1337),
            fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_xs_row_max_launcher(dtype_str: str = "bf16"):
    """Reduce per-g32 activation scales XS [G, XS_STRIDE] -> per-row max XS_ROW [1, XS_STRIDE]."""
    assert dtype_str == "bf16"
    warps_per_cta = 8
    block_size = warps_per_cta * 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _row_max_kernel(XS: fx.Pointer, XSR: fx.Pointer, G: fx.Int32, M: fx.Int32,
                        XS_STRIDE: fx.Int32):
        lane = fx.thread_idx.x & fx.Int32(31)
        m = fx.block_idx.x * fx.Int32(warps_per_cta) + (fx.thread_idx.x // fx.Int32(32))
        amax = fx.Float32(0.0)
        for g in fx.range(fx.Int32(0), G, fx.Int32(1)):
            amax = fx.max(amax, XS[g * XS_STRIDE + m])
        amax = fx.max(amax, fx.shuffle_xor(amax, 16, width=32))
        amax = fx.max(amax, fx.shuffle_xor(amax, 8, width=32))
        amax = fx.max(amax, fx.shuffle_xor(amax, 4, width=32))
        amax = fx.max(amax, fx.shuffle_xor(amax, 2, width=32))
        amax = fx.max(amax, fx.shuffle_xor(amax, 1, width=32))
        if (m < M) & (lane == fx.Int32(0)):
            XSR[m] = amax

    @flyc.jit
    def launch(XS: fx.Pointer, XSR: fx.Pointer, G: fx.Int32, M: fx.Int32,
               XS_STRIDE: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        grid_x = (M + fx.Int32(warps_per_cta - 1)) // fx.Int32(warps_per_cta)
        _row_max_kernel(XS, XSR, G, M, XS_STRIDE).launch(
            grid=(fx.max(grid_x, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (pf32, pf32, fx.Int32(208), fx.Int32(128), fx.Int32(128), fx.Stream(None))

    return launch, sample_args


def make_lloyd3nz_act_rescale_row_launcher(dtype_str: str = "bf16", group_size: int = 32):
    """Rescale per-g32 INT8 activations XQ+XS to per-row INT8 XQR using XSR."""
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    shift_g = 0 if group_size == 32 else 1
    block_size = 256
    ElemsPerIter = block_size * 4              # 1024 int8 (256 int32 words) per CTA iteration

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _rescale_kernel(XQ: fx.Pointer, XS: fx.Pointer, XSR: fx.Pointer, XQR: fx.Pointer,
                        K: fx.Int32, XS_STRIDE: fx.Int32):
        m = fx.block_idx.y
        tid = fx.thread_idx.x
        k_w4 = _shrui_i32(K, 2)
        xs_row = XSR[m]
        inv_r = (xs_row > fx.Float32(0.0)).select(fx.Float32(1.0) / xs_row, fx.Float32(0.0))
        n_iters = (K + fx.Int32(ElemsPerIter - 1)) // fx.Int32(ElemsPerIter)
        for it in fx.range(fx.Int32(0), n_iters, fx.Int32(1)):
            k_byte = it * fx.Int32(ElemsPerIter) + tid * fx.Int32(4)
            if k_byte < K:
                w_idx = k_byte >> fx.Int32(2)
                g = k_byte >> fx.Int32(shift_g + 5)
                ratio = XS[g * XS_STRIDE + m] * inv_r
                w = XQ[m * k_w4 + w_idx]
                q0 = _quant_i8_elem(fx.Float32((w & fx.Int32(0xFF)) ^ fx.Int32(0x80)) - fx.Float32(128.0), ratio)
                q1 = _quant_i8_elem(fx.Float32(((w >> fx.Int32(8)) & fx.Int32(0xFF)) ^ fx.Int32(0x80)) - fx.Float32(128.0), ratio)
                q2 = _quant_i8_elem(fx.Float32(((w >> fx.Int32(16)) & fx.Int32(0xFF)) ^ fx.Int32(0x80)) - fx.Float32(128.0), ratio)
                q3 = _quant_i8_elem(fx.Float32(((w >> fx.Int32(24)) & fx.Int32(0xFF)) ^ fx.Int32(0x80)) - fx.Float32(128.0), ratio)
                XQR[m * k_w4 + w_idx] = _pack_4_i8(q0, q1, q2, q3)

    @flyc.jit
    def launch(XQ: fx.Pointer, XS: fx.Pointer, XSR: fx.Pointer, XQR: fx.Pointer,
               M: fx.Int32, K: fx.Int32, XS_STRIDE: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):
        _rescale_kernel(XQ, XS, XSR, XQR, K, XS_STRIDE).launch(
            grid=(fx.Int32(1), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream)

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (pi32, pf32, pf32, pi32, fx.Int32(128), fx.Int32(2048), fx.Int32(128), fx.Stream(None))

    return launch, sample_args


def make_lloyd3nz_linear_wmma_i8_launcher(dtype_str: str = "bf16", group_size: int = 32,
                                          bm: int = 128, bn: int = 64, bk: int = 64):
    """RDNA4 INT8 WMMA (wmma_i32_16x16x16_iu8) prefill kernel for LLOYD3NZ.

    Weight 3-bit symbols are decoded to signed int8 via a register byte-LUT
    (v_perm_b32) using int8-quantized codebook entries; activations are
    per-group int8 quantized. Accumulators are flushed from int32 to FP32 once
    per weight-scale group and multiplied by (xs * ws * codebook_scale).

    Inputs:
      XQ INT8 [M,K] (viewed as int32 [M,K/4])   XS FP32 [K/G, XS_STRIDE]
      W uint32 [N,(K/32)*3]                     WS uint8 [N,K/G]
      CB fp32 [4]                               Y BF16 [M,N]
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert bm == 128 and bn in (64, 128)
    assert bk == 64
    BM = bm
    BN = bn
    BK = bk
    REG_M = 2
    REG_N = 2
    WAVES_M = BM // (REG_M * 16)
    WAVES_N = BN // (REG_N * 16)
    NTHR = WAVES_M * WAVES_N * 32
    assert NTHR <= 512
    A_TPR = NTHR // BM               # threads per A row (2 for 256, 4 for 512)
    assert A_TPR in (2, 4)
    A_V4_PER_ROW = BK // 16          # int32x4 units per BK row (4)
    A_VECS = A_V4_PER_ROW // A_TPR   # int32x4 loads per thread
    assert A_VECS >= 1
    B_THREADS = NTHR // BN
    assert B_THREADS == 4
    A_STRIDE = BK // 4 + 2           # 18 int32 (128b aligned + conflict-free)
    B_STRIDE = BK // 4 + 2
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    K16_PER_TILE = BK // 16          # 4
    GROUPS_PER_TILE = BK // group_size
    K16_PER_GROUP = group_size // 16
    XS_BUF = GROUPS_PER_TILE * BM
    WS_BUF = GROUPS_PER_TILE * BN
    assert BM == 128

    @fx.struct
    class WmmaI8Shared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]
        xs_lds: fx.Array[fx.Float32, 2 * XS_BUF, 16]
        ws_lds: fx.Array[fx.Float32, 2 * WS_BUF, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _wmma_i8_kernel(
        XQ: fx.Pointer, XS: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, CB: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32, XS_STRIDE: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)

        m_base = fx.block_idx.y * fx.Int32(BM)
        n_base = fx.block_idx.x * fx.Int32(BN)
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        smem = fx.SharedAllocator().allocate(WmmaI8Shared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds
        xs_lds = smem.xs_lds
        ws_lds = smem.ws_lds

        c0 = CB[0]
        c1 = CB[1]
        c2 = CB[2]
        c3 = CB[3]
        cmax = fx.max(fx.max(c0, c1), fx.max(c2, c3))
        zf = fx.Float32(0.0)
        cb_scale = (cmax > zf).select(cmax * fx.Float32(1.0 / 127.0), fx.Float32(1.0))
        inv_cb = (cmax > zf).select(fx.Float32(127.0) / cmax, zf)
        q0 = _roundeven(fx.min(fx.max(c0 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        q1 = _roundeven(fx.min(fx.max(c1 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        q2 = _roundeven(fx.min(fx.max(c2 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        q3 = _roundeven(fx.min(fx.max(c3 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        qpos = q0 | (q1 << fx.Int32(8)) | (q2 << fx.Int32(16)) | (q3 << fx.Int32(24))
        n0 = (fx.Int32(0) - q0) & fx.Int32(0xFF)
        n1 = (fx.Int32(0) - q1) & fx.Int32(0xFF)
        n2 = (fx.Int32(0) - q2) & fx.Int32(0xFF)
        n3 = (fx.Int32(0) - q3) & fx.Int32(0xFF)
        qneg = n0 | (n1 << fx.Int32(8)) | (n2 << fx.Int32(16)) | (n3 << fx.Int32(24))

        k_w4 = _shrui_i32(K, 2)
        k_v4 = _shrui_i32(K, 4)
        G_total = K // fx.Int32(group_size)
        w_row_words = (K // fx.Int32(32)) * fx.Int32(3)
        ws_row_bytes = G_total
        k_tiles = K // fx.Int32(BK)
        # Runtime-equal to GROUPS_PER_TILE; keeps LLVM from unrolling the group loop
        # (avoids holding two full int32 accumulator sets live: cuts VGPR pressure).
        g_per_tile_rt = G_total // k_tiles

        xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * k_w4, 1)))
        xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        # Cooperative scale staging mapping (one XS float / <=1 WS byte per thread).
        g_loc_x = _shrui_i32(tid, 7)     # tid // 128
        m_loc_x = tid & fx.Int32(127)
        ws_idx = tid
        g_loc_w = ws_idx // fx.Int32(BN)
        row_w = ws_idx % fx.Int32(BN)
        n_max_w = N - fx.Int32(1)
        nr_w = fx.min(n_base + row_w, n_max_w)

        # A tile load mapping (row clamped to M-1; out-of-range outputs dropped).
        r_a = tid // fx.Int32(A_TPR)
        a_c_v4 = (tid % fx.Int32(A_TPR)) * fx.Int32(A_VECS)
        m_max = M - fx.Int32(1)
        r_a_glob = fx.min(m_base + r_a, m_max)
        a_v4_row = r_a_glob * k_v4 + a_c_v4

        # B decode mapping: 4 threads/row, each decodes 16 int8 (4 int32 words).
        b_r = tid // fx.Int32(B_THREADS)
        b_part = tid % fx.Int32(B_THREADS)
        b_chunk = _shrui_i32(b_part, 1)
        b_half = b_part & fx.Int32(1)
        n_max = N - fx.Int32(1)
        nr_glob = fx.min(n_base + b_r, n_max)
        w_tile_base = nr_glob * w_row_words + b_chunk * fx.Int32(3)

        m3 = fx.Int32(0x03030303)
        m1 = fx.Int32(0x01010101)
        z = fx.Int32(0)
        zero_i8 = fx.Vector.from_elements([z] * 8, fx.Int32)
        zero_f8 = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)

        def _decode_b_words(mw, w2):
            words = []
            for ql in range_constexpr(4):
                m4 = (_shrui_i32(mw, ql * 2) & m3) if ql > 0 else (mw & m3)
                s4 = _shrui_i32(w2, b_half * fx.Int32(4) + fx.Int32(ql)) & m1
                sel = m4 | (s4 << fx.Int32(2))
                # v_perm_b32 indexes 0..3 into its second arg, 4..7 into its first.
                words.append(_perm_b32(qneg, qpos, sel))
            return words

        def _load_a(kt_l):
            return [
                _load_vec(a_atom, 4, fx.Int32, xq_d,
                          a_v4_row + kt_l * fx.Int32(A_V4_PER_ROW) + fx.Int32(vi))
                for vi in range_constexpr(A_VECS)
            ]

        def _store_a(stage, av):
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF) + r_a * fx.Int32(A_STRIDE) + a_c_v4 * fx.Int32(4)
            for vi in range_constexpr(A_VECS):
                (a_base + fx.Int32(vi * 4)).store(av[vi].ir_value())

        def _store_b(stage, mw, w2):
            words = _decode_b_words(mw, w2)
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF) + b_r * fx.Int32(B_STRIDE) + b_part * fx.Int32(4)
            b_base.store(fx.Vector.from_elements(words, fx.Int32).ir_value())

        def _load_xs_ws_global(kt_l):
            xs_val = zf
            if g_loc_x < fx.Int32(GROUPS_PER_TILE):
                g_x = kt_l * fx.Int32(GROUPS_PER_TILE) + g_loc_x
                xs_val = XS[g_x * XS_STRIDE + m_base + m_loc_x]
            ws_val = zf
            if ws_idx < fx.Int32(GROUPS_PER_TILE * BN):
                g_w = kt_l * fx.Int32(GROUPS_PER_TILE) + g_loc_w
                ws_val = _load_e4m3_f32(WS, nr_w * ws_row_bytes + g_w) * cb_scale
            return xs_val, ws_val

        def _store_xs_ws(stage, xs_val, ws_val):
            if g_loc_x < fx.Int32(GROUPS_PER_TILE):
                (xs_lds.ptr + stage * fx.Int32(XS_BUF) + g_loc_x * fx.Int32(BM) + m_loc_x).store(xs_val.ir_value())
            if ws_idx < fx.Int32(GROUPS_PER_TILE * BN):
                (ws_lds.ptr + stage * fx.Int32(WS_BUF) + g_loc_w * fx.Int32(BN) + row_w).store(ws_val.ir_value())

        assert REG_M == 2 and REG_N == 2

        def _flush_pair(tv, fv, xs_vals, wsv):
            return fx.Vector.from_elements(
                [fmath.fma(_i32_to_f32(tv[e]) * wsv, xs_vals[e], fv[e]) for e in range_constexpr(8)],
                fx.Float32,
            )

        def _run_mma(stage, kt, f00, f01, f10, f11):
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF)
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF)
            xs_base = xs_lds.ptr + stage * fx.Int32(XS_BUF)
            ws_base = ws_lds.ptr + stage * fx.Int32(WS_BUF)
            for gi in fx.range(fx.Int32(0), g_per_tile_rt, 1):
                t00 = zero_i8
                t01 = zero_i8
                t10 = zero_i8
                t11 = zero_i8
                for ki in range_constexpr(K16_PER_GROUP):
                    k16 = gi * fx.Int32(K16_PER_GROUP) + fx.Int32(ki)
                    col = k16 * fx.Int32(4) + lg * fx.Int32(2)
                    af0 = (a_base + (wm_off + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x2)
                    af1 = (a_base + (wm_off + fx.Int32(16) + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x2)
                    bf0 = (b_base + (wn_off + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x2)
                    bf1 = (b_base + (wn_off + fx.Int32(16) + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x2)
                    t00 = _wmma_i8(af0, bf0, t00)
                    t01 = _wmma_i8(af0, bf1, t01)
                    t10 = _wmma_i8(af1, bf0, t10)
                    t11 = _wmma_i8(af1, bf1, t11)
                ws0 = (ws_base + gi * fx.Int32(BN) + wn_off + lw).load(fx.Float32)
                ws1 = (ws_base + gi * fx.Int32(BN) + wn_off + fx.Int32(16) + lw).load(fx.Float32)
                m0_loc = wm_off + lg * fx.Int32(8)
                xp0 = xs_base + gi * fx.Int32(BM) + m0_loc
                x0a = xp0.load(fx.Float32x4)
                x0b = (xp0 + fx.Int32(4)).load(fx.Float32x4)
                xs0 = [x0a[0], x0a[1], x0a[2], x0a[3], x0b[0], x0b[1], x0b[2], x0b[3]]
                f00 = _flush_pair(t00, f00, xs0, ws0)
                f01 = _flush_pair(t01, f01, xs0, ws1)
                fx.rocdl.sched_barrier(0)
                m1_loc = wm_off + fx.Int32(16) + lg * fx.Int32(8)
                xp1 = xs_base + gi * fx.Int32(BM) + m1_loc
                x1a = xp1.load(fx.Float32x4)
                x1b = (xp1 + fx.Int32(4)).load(fx.Float32x4)
                xs1 = [x1a[0], x1a[1], x1a[2], x1a[3], x1b[0], x1b[1], x1b[2], x1b[3]]
                f10 = _flush_pair(t10, f10, xs1, ws0)
                f11 = _flush_pair(t11, f11, xs1, ws1)
            return f00, f01, f10, f11

        def _tile_body(kt, st):
            stage = kt & fx.Int32(1)
            kt_load = fx.min(kt + fx.Int32(1), k_tiles - fx.Int32(1))
            av = _load_a(kt_load)
            mw = W[w_tile_base + kt_load * fx.Int32(6) + b_half]
            w2 = W[w_tile_base + kt_load * fx.Int32(6) + fx.Int32(2)]
            xs_val, ws_val = _load_xs_ws_global(kt_load)
            nxt = stage ^ fx.Int32(1)
            f00, f01, f10, f11 = _run_mma(stage, kt, st[0], st[1], st[2], st[3])
            _store_a(nxt, av)
            _store_b(nxt, mw, w2)
            _store_xs_ws(nxt, xs_val, ws_val)
            _wg_barrier()
            return [f00, f01, f10, f11]

        # Prologue: load/store tile 0 into stage 0.
        av0 = _load_a(z)
        mw0 = W[w_tile_base + b_half]
        w20 = W[w_tile_base + fx.Int32(2)]
        xs0, ws0 = _load_xs_ws_global(z)
        _store_a(z, av0)
        _store_b(z, mw0, w20)
        _store_xs_ws(z, xs0, ws0)
        _wg_barrier()

        init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]
        acc = _scf_for_vecs(z, k_tiles, fx.Int32(1), init_v, _tile_body)

        for r in range_constexpr(REG_M):
            mr_base = m_base + wm_off + fx.Int32(r * 16) + lg * fx.Int32(8)
            for c in range_constexpr(REG_N):
                nr = n_base + wn_off + fx.Int32(c * 16) + lw
                av = acc[r * REG_N + c]
                in_n = nr < N
                for ev in range_constexpr(8):
                    mr = mr_base + fx.Int32(ev)
                    _scf_if_do((mr < M) & in_n,
                               lambda m_i=mr, v=av[ev], n_i=nr: Y.__setitem__(m_i * N + n_i, v.to(fx.BFloat16)))

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, CB: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32, XS_STRIDE: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _wmma_i8_kernel(XQ, XS, W, WS, CB, Y, M, N, K, XS_STRIDE).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(NTHR, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pf32, pi32, pf8, pf32, pbf,
            fx.Int32(128), fx.Int32(64), fx.Int32(2048), fx.Int32(128),
            fx.Stream(None),
        )

    return launch, sample_args


def make_lloyd3nz_linear_wmma_i8_row_launcher(dtype_str: str = "bf16", group_size: int = 32,
                                              bm: int = 128, bn: int = 128, bk: int = 64):
    """Row-scaled INT8 WMMA prefill for LLOYD3NZ: no per-g32 accumulator flush.

    Folds per-g32 activation scales into per-row XSR[m] = max_g XS[g,m] and
    per-g32 weight scales into per-row WSR[n] = cb_scale * max_g |WS[n,g]| by
    requantizing XQ and the LUT-decoded weights on the fly. One i32 WMMA
    accumulator runs over the entire K; epilogue multiplies by XSR[m]*WSR[n].
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert bm == 128 and bn in (64, 128) and bk == 64
    BM, BN, BK = bm, bn, bk
    REG_M = 2
    REG_N = 2
    WAVES_M = BM // (REG_M * 16)
    WAVES_N = BN // (REG_N * 16)
    NTHR = WAVES_M * WAVES_N * 32
    assert NTHR <= 512
    A_TPR = NTHR // BM
    assert A_TPR in (2, 4)
    A_V4_PER_ROW = BK // 16
    A_VECS = A_V4_PER_ROW // A_TPR
    assert A_VECS >= 1
    B_THREADS = NTHR // BN
    assert B_THREADS == 4
    A_STRIDE = BK // 4 + 2
    B_STRIDE = BK // 4 + 2
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    GROUPS_PER_TILE = BK // group_size
    K16_PER_TILE = BK // 16
    shift_g = 0 if group_size == 32 else 1

    @fx.struct
    class RowShared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]
        wsmax_lds: fx.Array[fx.Float32, BN, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _row_kernel(
        XQ: fx.Pointer, XS: fx.Pointer, XSR: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, CB: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32, XS_STRIDE: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        m_base = fx.block_idx.y * fx.Int32(BM)
        n_base = fx.block_idx.x * fx.Int32(BN)
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        smem = fx.SharedAllocator().allocate(RowShared).peek()
        a_lds, b_lds, wsmax_lds = smem.a_lds, smem.b_lds, smem.wsmax_lds

        c0, c1, c2, c3 = CB[0], CB[1], CB[2], CB[3]
        cmax = fx.max(fx.max(c0, c1), fx.max(c2, c3))
        zf = fx.Float32(0.0)
        z = fx.Int32(0)
        cb_scale = (cmax > zf).select(cmax * fx.Float32(1.0 / 127.0), fx.Float32(1.0))
        inv_cb = (cmax > zf).select(fx.Float32(127.0) / cmax, zf)
        q0 = _roundeven(fx.min(fx.max(c0 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        q1 = _roundeven(fx.min(fx.max(c1 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        q2 = _roundeven(fx.min(fx.max(c2 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)
        q3 = _roundeven(fx.min(fx.max(c3 * inv_cb, zf), fx.Float32(127.0))).to(fx.Int32)

        k_w4 = _shrui_i32(K, 2)
        k_v4 = _shrui_i32(K, 4)
        G_total = K // fx.Int32(group_size)
        w_row_words = (K // fx.Int32(32)) * fx.Int32(3)
        k_tiles = K // fx.Int32(BK)

        # Per-row weight scale max_g |WS[n,g]|
        ws_row = tid // fx.Int32(4)
        ws_part = tid % fx.Int32(4)
        nr_ws = fx.min(n_base + ws_row, N - fx.Int32(1))
        ws_peak = zf
        for g in fx.range(ws_part, G_total, fx.Int32(4)):
            ws_peak = fx.max(ws_peak, fmath.absf(_load_e4m3_f32(WS, nr_ws * G_total + g)))
        ws_peak = fx.max(ws_peak, fx.shuffle_xor(ws_peak, 1, width=4))
        ws_peak = fx.max(ws_peak, fx.shuffle_xor(ws_peak, 2, width=4))
        wsmax_lds[ws_row] = ws_peak
        _wg_barrier()

        xq_t = fx.rocdl.make_buffer_tensor(fx.make_view(XQ, fx.make_layout(M * k_w4, 1)))
        xq_d = fx.logical_divide(xq_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        r_a = tid // fx.Int32(A_TPR)
        a_c_v4 = (tid % fx.Int32(A_TPR)) * fx.Int32(A_VECS)
        m_max = M - fx.Int32(1)
        r_a_glob = fx.min(m_base + r_a, m_max)
        a_v4_row = r_a_glob * k_v4 + a_c_v4

        b_r = tid // fx.Int32(B_THREADS)
        b_part = tid % fx.Int32(B_THREADS)
        b_chunk = _shrui_i32(b_part, 1)
        b_half = b_part & fx.Int32(1)
        n_max = N - fx.Int32(1)
        nr_glob = fx.min(n_base + b_r, n_max)
        w_tile_base = nr_glob * w_row_words + b_chunk * fx.Int32(3)

        m3 = fx.Int32(0x03030303)
        m1 = fx.Int32(0x01010101)
        z = fx.Int32(0)
        zero_i8 = fx.Vector.from_elements([z] * 8, fx.Int32)

        def _load_store_a(kt_load, stage):
            av = _load_vec(a_atom, 4, fx.Int32, xq_d, a_v4_row + kt_load * fx.Int32(A_V4_PER_ROW))
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF) + r_a * fx.Int32(A_STRIDE) + a_c_v4 * fx.Int32(4)
            for vi in range_constexpr(4):
                (a_base + fx.Int32(vi)).store(av[vi].ir_value())

        def _load_store_b(kt_load, stage):
            mw = W[w_tile_base + kt_load * fx.Int32(6) + b_half]
            w2 = W[w_tile_base + kt_load * fx.Int32(6) + fx.Int32(2)]
            g_w = kt_load * fx.Int32(GROUPS_PER_TILE) + b_chunk
            wsmax = wsmax_lds[b_r]
            inv_ws = (wsmax > zf).select(fx.Float32(1.0) / wsmax, zf)
            fac = _load_e4m3_f32(WS, nr_glob * G_total + g_w) * inv_ws
            p0 = _quant_i8_elem(fx.Float32(q0), fac)
            p1 = _quant_i8_elem(fx.Float32(q1), fac)
            p2 = _quant_i8_elem(fx.Float32(q2), fac)
            p3 = _quant_i8_elem(fx.Float32(q3), fac)
            qpos = p0 | (p1 << fx.Int32(8)) | (p2 << fx.Int32(16)) | (p3 << fx.Int32(24))
            qneg = ((fx.Int32(0) - p0) & fx.Int32(0xFF)) | \
                   (((fx.Int32(0) - p1) & fx.Int32(0xFF)) << fx.Int32(8)) | \
                   (((fx.Int32(0) - p2) & fx.Int32(0xFF)) << fx.Int32(16)) | \
                   (((fx.Int32(0) - p3) & fx.Int32(0xFF)) << fx.Int32(24))
            words = []
            for ql in range_constexpr(4):
                m4 = (_shrui_i32(mw, ql * 2) & m3) if ql > 0 else (mw & m3)
                s4 = _shrui_i32(w2, b_half * fx.Int32(4) + fx.Int32(ql)) & m1
                words.append(_perm_b32(qneg, qpos, m4 | (s4 << fx.Int32(2))))
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF) + b_r * fx.Int32(B_STRIDE) + b_part * fx.Int32(4)
            b_base.store(fx.Vector.from_elements(words, fx.Int32).ir_value())

        def _run_mma(stage, st):
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF)
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF)
            t00, t01, t10, t11 = st
            for ki in range_constexpr(K16_PER_TILE):
                col = fx.Int32(ki * 4) + lg * fx.Int32(2)
                af0 = (a_base + (wm_off + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x2)
                af1 = (a_base + (wm_off + fx.Int32(16) + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x2)
                bf0 = (b_base + (wn_off + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x2)
                bf1 = (b_base + (wn_off + fx.Int32(16) + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x2)
                t00 = _wmma_i8(af0, bf0, t00)
                t01 = _wmma_i8(af0, bf1, t01)
                t10 = _wmma_i8(af1, bf0, t10)
                t11 = _wmma_i8(af1, bf1, t11)
            return [t00, t01, t10, t11]

        def _tile_body(kt, st):
            stage = kt & fx.Int32(1)
            kt_load = fx.min(kt + fx.Int32(1), k_tiles - fx.Int32(1))
            _load_store_a(kt_load, stage ^ fx.Int32(1))
            _load_store_b(kt_load, stage ^ fx.Int32(1))
            out = _run_mma(stage, st)
            _wg_barrier()
            return out

        _load_store_a(z, z)
        _load_store_b(z, z)
        _wg_barrier()

        init_v = [zero_i8 for _ in range_constexpr(REG_M * REG_N)]
        acc = _scf_for_vecs(z, k_tiles, fx.Int32(1), init_v, _tile_body)

        for r in range_constexpr(REG_M):
            mr_base = m_base + wm_off + fx.Int32(r * 16) + lg * fx.Int32(8)
            for c in range_constexpr(REG_N):
                nr = n_base + wn_off + fx.Int32(c * 16) + lw
                in_n = nr < N
                wsr = wsmax_lds[wn_off + fx.Int32(c * 16) + lw] * cb_scale
                av = acc[r * REG_N + c]
                for ev in range_constexpr(8):
                    mr = mr_base + fx.Int32(ev)
                    xs_e = XSR[fx.min(mr, m_max)]
                    scale = xs_e * wsr * in_n.select(fx.Float32(1.0), zf)
                    _scf_if_do(mr < M, lambda m_i=mr, v=av[ev], s=scale, n_i=nr:
                               Y.__setitem__(m_i * N + n_i, (_i32_to_f32(v) * s).to(fx.BFloat16)))

    @flyc.jit
    def launch(
        XQ: fx.Pointer, XS: fx.Pointer, XSR: fx.Pointer,
        W: fx.Pointer, WS: fx.Pointer, CB: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32, XS_STRIDE: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _row_kernel(XQ, XS, XSR, W, WS, CB, Y, M, N, K, XS_STRIDE).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(NTHR, 1, 1), stream=stream)

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pi32, pf32, pf32, pi32, pi8, pf32, pbf,
                fx.Int32(128), fx.Int32(128), fx.Int32(2048), fx.Int32(128),
                fx.Stream(None))

    return launch, sample_args


def make_lloyd3nz_linear_wmma_db_launcher(dtype_str: str = "bf16", group_size: int = 32,
                                          bm: int = 128, bn: int = 64,
                                          reg_m: int = 2, reg_n: int = 2):
    """Double-buffered BF16 WMMA prefill kernel for LLOYD3NZ (BK=32, BM=128).

    Weight 3-bit symbols are decoded to scaled BF16 via a per-row/group
    v_perm_b32 byte LUT (bit-identical to f32 LUT * scale -> bf16), so WMMA
    accumulates in FP32 over the whole K with no per-group flush.
    """
    assert dtype_str == "bf16"
    assert group_size in (32, 64)
    assert bm == 128 and bn in (64, 128)
    BM = bm
    BN = bn
    BK = 32
    REG_M = int(reg_m)
    REG_N = int(reg_n)
    assert (BM % (REG_M * 16)) == 0 and (BN % (REG_N * 16)) == 0
    WAVES_M = BM // (REG_M * 16)
    WAVES_N = BN // (REG_N * 16)
    NTHR = WAVES_M * WAVES_N * 32
    assert NTHR <= 512
    A_TPR = NTHR // BM
    assert A_TPR in (2, 4)
    A_V4_PER_ROW = BK // 8          # int32x4 units per BK row (4 = 32 bf16)
    A_VECS = A_V4_PER_ROW // A_TPR
    assert A_VECS >= 1
    B_TPR = NTHR // BN
    assert B_TPR in (2, 4)
    B_Q_LOCS = 8 // B_TPR           # 2 or 4 q_locs (8 or 16 bf16) per thread
    B_WORDS = B_Q_LOCS * 2          # int32 words stored per thread per row
    B_SUBS = B_TPR // 2             # sub-halves per 16-elem half
    BK_W2 = BK // 2                 # 16 int32 words per row
    PAD = 4                         # 16B-aligned stride, gcd(5,16)=1
    A_STRIDE = BK_W2 + PAD          # 20
    B_STRIDE = BK_W2 + PAD          # 20
    A_BUF = BM * A_STRIDE
    B_BUF = BN * B_STRIDE
    shift_g = 0 if group_size == 32 else 1

    @fx.struct
    class WmmaDbShared:
        a_lds: fx.Array[fx.Int32, 2 * A_BUF, 16]
        b_lds: fx.Array[fx.Int32, 2 * B_BUF, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _wmma_db_kernel(
        X: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, CB: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        wave_m = wave // fx.Int32(WAVES_N)
        wave_n = wave % fx.Int32(WAVES_N)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)

        m_base = fx.block_idx.y * fx.Int32(BM)
        n_base = fx.block_idx.x * fx.Int32(BN)
        wm_off = wave_m * fx.Int32(REG_M * 16)
        wn_off = wave_n * fx.Int32(REG_N * 16)

        smem = fx.SharedAllocator().allocate(WmmaDbShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds

        c0 = CB[0]
        c1 = CB[1]
        c2 = CB[2]
        c3 = CB[3]

        k_w2 = _shrui_i32(K, 1)
        k_v4 = _shrui_i32(K, 3)
        n_chunks = _shrui_i32(K, 5)
        w_row_words = n_chunks * fx.Int32(3)
        ws_row_bytes = K // fx.Int32(group_size)
        k_tiles = _shrui_i32(K, 5)   # BK=32

        x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * k_w2, 1)))
        x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        # A tile load mapping.
        r_a = tid // fx.Int32(A_TPR)
        a_c_v4 = (tid % fx.Int32(A_TPR)) * fx.Int32(A_VECS)
        m_max = M - fx.Int32(1)
        r_a_glob = fx.min(m_base + r_a, m_max)
        a_v4_row = r_a_glob * k_v4 + a_c_v4

        # B decode mapping: B_TPR threads/row, each decodes 32/B_TPR bf16.
        b_r = tid // fx.Int32(B_TPR)
        b_part = tid % fx.Int32(B_TPR)
        b_half = b_part // fx.Int32(B_SUBS)
        b_sub = b_part % fx.Int32(B_SUBS)
        q_off = b_sub * fx.Int32(B_Q_LOCS)
        b_word_off = b_part * fx.Int32(BK_W2 // B_TPR)
        n_max = N - fx.Int32(1)
        nr_glob = fx.min(n_base + b_r, n_max)
        w_row_base = nr_glob * w_row_words
        ws_row_base = nr_glob * ws_row_bytes

        m3 = fx.Int32(0x03030303)
        m1 = fx.Int32(0x01010101)
        z = fx.Int32(0)
        zero_i4 = fx.Vector.from_elements([z, z, z, z], fx.Int32)
        zero_f8 = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)

        def _load_a(kt_l, av_cur):
            return [
                _load_vec(a_atom, 4, fx.Int32, x_d,
                          a_v4_row + kt_l * fx.Int32(A_V4_PER_ROW) + fx.Int32(vi))
                for vi in range_constexpr(A_VECS)
            ]

        def _store_a(stage, av):
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF) + r_a * fx.Int32(A_STRIDE) + a_c_v4 * fx.Int32(4)
            for vi in range_constexpr(A_VECS):
                (a_base + fx.Int32(vi * 4)).store(av[vi].ir_value())

        def _decode_store_b(stage, kt_l, mw, w2, sc):
            p01 = _pack_bf16x2_rne(c0 * sc, c1 * sc)
            p23 = _pack_bf16x2_rne(c2 * sc, c3 * sc)
            pos_lo = _perm_b32(p23, p01, fx.Int32(0x06040200))
            pos_hi = _perm_b32(p23, p01, fx.Int32(0x07050301))
            neg_hi = pos_hi ^ fx.Int32(0x80808080)
            out_words = []
            for ql in range_constexpr(B_Q_LOCS):
                q_loc = q_off + fx.Int32(ql)
                q_sh = q_loc * fx.Int32(2)
                m4 = _shrui_i32(mw, q_sh) & m3
                q_s = b_half * fx.Int32(4) + q_loc
                s4 = _shrui_i32(w2, q_s) & m1
                sel = m4 | (s4 << fx.Int32(2))
                lo4 = _perm_b32(pos_lo, pos_lo, sel)
                hi4 = _perm_b32(neg_hi, pos_hi, sel)
                out_words.append(_perm_b32(hi4, lo4, fx.Int32(0x05010400)))
                out_words.append(_perm_b32(hi4, lo4, fx.Int32(0x07030602)))
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF) + b_r * fx.Int32(B_STRIDE) + b_word_off
            for vi in range_constexpr(B_WORDS // 4):
                (b_base + fx.Int32(vi * 4)).store(
                    fx.Vector.from_elements(out_words[vi * 4:(vi + 1) * 4], fx.Int32).ir_value())

        def _run_mma(stage, st):
            acc = list(st)
            a_base = a_lds.ptr + stage * fx.Int32(A_BUF)
            b_base = b_lds.ptr + stage * fx.Int32(B_BUF)
            for ki in range_constexpr(2):
                col = fx.Int32(ki * 8) + lg * fx.Int32(4)
                af = [
                    (a_base + (wm_off + fx.Int32(r * 16) + lw) * fx.Int32(A_STRIDE) + col).load(fx.Int32x4)
                    for r in range_constexpr(REG_M)
                ]
                bf = [
                    (b_base + (wn_off + fx.Int32(c * 16) + lw) * fx.Int32(B_STRIDE) + col).load(fx.Int32x4)
                    for c in range_constexpr(REG_N)
                ]
                for r in range_constexpr(REG_M):
                    for c in range_constexpr(REG_N):
                        idx = r * REG_N + c
                        acc[idx] = _wmma_bf16(af[r], bf[c], acc[idx])
            return acc

        def _tile_body(kt, st):
            stage = kt & fx.Int32(1)
            kt_load = fx.min(kt + fx.Int32(1), k_tiles - fx.Int32(1))
            av = _load_a(kt_load, st)
            mw = W[w_row_base + kt_load * fx.Int32(3) + b_half]
            w2 = W[w_row_base + kt_load * fx.Int32(3) + fx.Int32(2)]
            sc = _load_e4m3_f32(WS, ws_row_base + _shrui_i32(kt_load, shift_g))
            acc = _run_mma(stage, st)
            nxt = stage ^ fx.Int32(1)
            _store_a(nxt, av)
            _decode_store_b(nxt, kt_load, mw, w2, sc)
            _wg_barrier()
            return acc

        # Prologue: load/store tile 0 into stage 0.
        av0 = _load_a(z, [])
        mw0 = W[w_row_base + b_half]
        w20 = W[w_row_base + fx.Int32(2)]
        sc0 = _load_e4m3_f32(WS, ws_row_base)
        _store_a(z, av0)
        _decode_store_b(z, z, mw0, w20, sc0)
        _wg_barrier()

        init_v = [zero_f8 for _ in range_constexpr(REG_M * REG_N)]
        acc = _scf_for_vecs(z, k_tiles, fx.Int32(1), init_v, _tile_body)

        for r in range_constexpr(REG_M):
            mr_base = m_base + wm_off + fx.Int32(r * 16) + lg * fx.Int32(8)
            for c in range_constexpr(REG_N):
                nr = n_base + wn_off + fx.Int32(c * 16) + lw
                av = acc[r * REG_N + c]
                in_n = nr < N
                for ev in range_constexpr(8):
                    mr = mr_base + fx.Int32(ev)
                    _scf_if_do((mr < M) & in_n,
                               lambda m_i=mr, v=av[ev], n_i=nr: Y.__setitem__(m_i * N + n_i, v.to(fx.BFloat16)))

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, WS: fx.Pointer, CB: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(BN - 1)) // fx.Int32(BN)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _wmma_db_kernel(X, W, WS, CB, Y, M, N, K).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(NTHR, 1, 1),
            stream=stream,
        )

    def sample_args():
        pi32 = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pi8 = flyc.from_c_void_p(fx.Int8, None, assumed_align=16)
        pf32 = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pbf = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (
            pi32, pi32, pi8, pf32, pbf,
            fx.Int32(128), fx.Int32(64), fx.Int32(2048),
            fx.Stream(None),
        )

    return launch, sample_args
