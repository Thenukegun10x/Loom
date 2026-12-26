"""Fast vectorized/WMMA Inkling-2-Mini MessageGate kernels for gfx1201 (wave32).

Splits `core.inkling_msg_gate@v2` into 3 workspace-backed steps that keep exact
BF16/FP32 rounding boundaries while eliminating the 1-CTA-per-token scalar loop:
  1. `norm_cat`:   unweighted RMSNorm(HS), RMSNorm(MSG) -> BF16 cat [M, 2*H]
  2. `down`:       cat [M, 2*H] @ DOWN_W^T [2*H, R] -> BF16 g [M, R]
                   (WMMA for M >= 16; 1-warp/row vectorized GEMV for M < 16)
  3. `apply`:      (1 - tanh(FORGET_W @ g)) * HS + tanh(GAIN_W @ g) * MSG -> FP32 [M, H]
                   (LDS-tiled BH=32, BM=64 for M >= 16; 1-warp/row for M < 16)

Handles arbitrary H divisible by 4 and R == 64 (caller falls back to legacy
`flydsl_inkling_msg_gate_fp32` if H % 8 != 0 or R != 64).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, rocdl, scf, vector

from linear_i4_w4a8 import _load_vec, _shrui_i32
from nvfp4 import _group_sum_f32, _tanh_f32


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _scf_if_do(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _block_sum_f32(val: fx.Float32, tid: fx.Int32, smem_red) -> fx.Float32:
    w = _shrui_i32(tid, 5)
    lane = tid & fx.Int32(31)
    ws = _group_sum_f32(val, 32)
    _scf_if_do(lane == fx.Int32(0), lambda: smem_red.__setitem__(w, ws))
    _wg_barrier()
    t = (tid < fx.Int32(8)).select(smem_red[fx.min(tid, fx.Int32(7))], fx.Float32(0.0))

    def _red0():
        tr = _group_sum_f32(t, 8)
        _scf_if_do(lane == fx.Int32(0), lambda: smem_red.__setitem__(0, tr))

    _scf_if_do(w == fx.Int32(0), _red0)
    _wg_barrier()
    return smem_red[0]


def _unpack_bf16x2_f32(word: fx.Int32):
    f32_ty = ir.F32Type.get()
    lo = fx.Float32(arith.bitcast(f32_ty, (word << fx.Int32(16)).ir_value()))
    hi = fx.Float32(arith.bitcast(f32_ty, (word & fx.Int32(0xFFFF0000)).ir_value()))
    return lo, hi


def _pack_bf16x2_rne(f0: fx.Float32, f1: fx.Float32) -> fx.Int32:
    i32_ty = ir.IntegerType.get_signless(32)
    b0 = fx.Int32(arith.bitcast(i32_ty, f0.ir_value()))
    b1 = fx.Int32(arith.bitcast(i32_ty, f1.ir_value()))
    r0 = b0 + fx.Int32(0x7FFF) + (_shrui_i32(b0, 16) & fx.Int32(1))
    r1 = b1 + fx.Int32(0x7FFF) + (_shrui_i32(b1, 16) & fx.Int32(1))
    return _shrui_i32(r0, 16) | (r1 & fx.Int32(0xFFFF0000))


def _wmma_bf16(a_i32x4, b_i32x4, acc_f8):
    v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    a_b = vector.bitcast(v8i16, a_i32x4.ir_value())
    b_b = vector.bitcast(v8i16, b_i32x4.ir_value())
    c = acc_f8.ir_value()
    return fx.Vector(rocdl.wmma_f32_16x16x16_bf16_(c.type, a_b, b_b, c))


# ---------------------------------------------------------------------------
# 1. norm_cat: grid=(M, 2), block=256 (float4 loads, BF16x4 stores)
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_norm_cat_launcher(dtype_str: str = "fp32"):
    del dtype_str
    block_size = 256

    @fx.struct
    class NcShared:
        red: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _norm_cat_kernel(
        HS: fx.Pointer,      # FP32 [M, H]
        MSG: fx.Pointer,     # FP32 [M, H]
        CAT: fx.Pointer,     # BF16 [M, 2*H] viewed as Int32 [M, H]
        M: fx.Int32, H: fx.Int32, eps: fx.Float32,
    ):
        m = fx.block_idx.x
        which = fx.block_idx.y  # 0 = HS -> [0..H), 1 = MSG -> [H..2H)
        tid = fx.thread_idx.x
        if m < M:
            smem = fx.SharedAllocator().allocate(NcShared).peek()
            src = (which == fx.Int32(0)).select(HS, MSG)
            h_v4 = _shrui_i32(H, 2)
            base_v4 = m * h_v4
            sq = fx.Float32(0.0)
            src_t = fx.rocdl.make_buffer_tensor(fx.make_view(src, fx.make_layout(M * H, 1)))
            src_d = fx.logical_divide(src_t, fx.make_layout(4, 1))
            atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            for c4 in fx.range(tid, h_v4, block_size):
                v = _load_vec(atom, 4, fx.Float32, src_d, base_v4 + c4)
                sq = sq + v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
            tot = _block_sum_f32(sq, tid, smem.red)
            inv_r = fmath.rsqrt(tot / H.to(fx.Float32) + eps)
            dst_base = (m * (H + H) + which * H) >> fx.Int32(1)  # in Int32 (bf16x2)
            for c4 in fx.range(tid, h_v4, block_size):
                v = _load_vec(atom, 4, fx.Float32, src_d, base_v4 + c4)
                p0 = _pack_bf16x2_rne(v[0] * inv_r, v[1] * inv_r)
                p1 = _pack_bf16x2_rne(v[2] * inv_r, v[3] * inv_r)
                di = dst_base + (c4 << fx.Int32(1))
                (CAT + di).store(p0.ir_value())
                (CAT + di + fx.Int32(1)).store(p1.ir_value())

    @flyc.jit
    def launch(
        HS: fx.Pointer, MSG: fx.Pointer, CAT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _norm_cat_kernel(HS, MSG, CAT, M, H, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), 2, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pf, pf, pi, fx.Int32(1), fx.Int32(2304), fx.Float32(1e-6), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2a. down_gemv (M < 16): grid=(R, M), block=32 (1 warp/row, all 64 CUs busy!)
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_down_gemv_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _down_gemv_kernel(
        CAT: fx.Pointer,     # BF16 [M, K] viewed as Int32 [M, K/2]
        DOWN_W: fx.Pointer,  # BF16 [R, K] viewed as Int32 [R, K/2]
        G_OUT: fx.Pointer,   # BF16 [M, R]
        M: fx.Int32, K: fx.Int32, R: fx.Int32,
    ):
        r = fx.block_idx.x
        m = fx.block_idx.y
        lane = fx.thread_idx.x
        if r < R and m < M:
            k_w2 = _shrui_i32(K, 1)
            k_v4 = _shrui_i32(K, 3)  # 8 BF16 = 4 Int32 = 128b
            c_t = fx.rocdl.make_buffer_tensor(fx.make_view(CAT, fx.make_layout(M * k_w2, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(DOWN_W, fx.make_layout(R * k_w2, 1)))
            c_d = fx.logical_divide(c_t, fx.make_layout(4, 1))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            cb = m * k_v4
            wb = r * k_v4
            acc = fx.Float32(0.0)
            idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
            loop = scf.ForOp(
                arith.index_cast(idx_ty, lane.ir_value()),
                arith.index_cast(idx_ty, k_v4.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(32).ir_value()),
                [acc.ir_value()],
            )
            with ir.InsertionPoint(loop.body):
                kv = fx.Int32(arith.index_cast(i32_ty, loop.induction_variable))
                cur = fx.Float32(loop.inner_iter_args[0])
                cv = _load_vec(atom, 4, fx.Int32, c_d, cb + kv)
                wv = _load_vec(atom, 4, fx.Int32, w_d, wb + kv)
                s = cur
                for j in range_constexpr(4):
                    c0, c1 = _unpack_bf16x2_f32(cv[j])
                    w0, w1 = _unpack_bf16x2_f32(wv[j])
                    s = s + c0 * w0 + c1 * w1
                scf.yield_([s.ir_value()])
            tot = _group_sum_f32(fx.Float32(loop.results[0]), 32)
            _scf_if_do(lane == fx.Int32(0), lambda: G_OUT.__setitem__(m * R + r, tot.to(fx.BFloat16)))

    @flyc.jit
    def launch(
        CAT: fx.Pointer, DOWN_W: fx.Pointer, G_OUT: fx.Pointer,
        M: fx.Int32, K: fx.Int32, R: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _down_gemv_kernel(CAT, DOWN_W, G_OUT, M, K, R).launch(
            grid=(fx.max(R, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pi, pi, pb, fx.Int32(1), fx.Int32(4608), fx.Int32(64), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2b. down_wmma (M >= 16, R == 64, K % 64 == 0): BM=16, BN=64, BK=64, 4 warps
#     At M=1024 -> 64 CTAs filling all 64 CUs on RX 9070 XT!
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_down_wmma_launcher(dtype_str: str = "bf16"):
    del dtype_str
    BM, BN, BK = 16, 64, 64
    WAVES_M, WAVES_N = 1, 4
    NTHR = WAVES_M * WAVES_N * 32  # 128
    BK_W2 = BK // 2  # 32 Int32
    STRIDE = BK_W2 + 4  # 36 Int32

    @fx.struct
    class DownShared:
        a_lds: fx.Array[fx.Int32, BM * STRIDE, 16]
        b_lds: fx.Array[fx.Int32, BN * STRIDE, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _down_wmma_kernel(
        CAT: fx.Pointer,     # BF16 [M, K] viewed as Int32 [M, K/2]
        DOWN_W: fx.Pointer,  # BF16 [R, K] viewed as Int32 [R, K/2]
        G_OUT: fx.Pointer,   # BF16 [M, R]
        M: fx.Int32, K: fx.Int32, R: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        lg = _shrui_i32(lane, 4)
        lw = lane & fx.Int32(15)
        m_base = fx.block_idx.x * fx.Int32(BM)
        smem = fx.SharedAllocator().allocate(DownShared).peek()
        a_lds = smem.a_lds
        b_lds = smem.b_lds

        A_V4 = BK // 8  # 8
        c4_idx = tid & fx.Int32(A_V4 - 1)
        c4 = c4_idx * fx.Int32(4)
        r0 = _shrui_i32(tid, 3)  # 0..15

        k_w2 = _shrui_i32(K, 1)
        k_v4 = _shrui_i32(K, 3)
        k_bk = _shrui_i32(K, 6)
        c_t = fx.rocdl.make_buffer_tensor(fx.make_view(CAT, fx.make_layout(M * k_w2, 1)))
        w_t = fx.rocdl.make_buffer_tensor(fx.make_view(DOWN_W, fx.make_layout(R * k_w2, 1)))
        c_d = fx.logical_divide(c_t, fx.make_layout(4, 1))
        w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)

        zero_i4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
        zero_f8 = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)

        idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        loop = scf.ForOp(
            arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
            arith.index_cast(idx_ty, k_bk.ir_value()),
            arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
            [zero_f8.ir_value()],
        )
        with ir.InsertionPoint(loop.body):
            kt = fx.Int32(arith.index_cast(i32_ty, loop.induction_variable))
            acc = fx.Vector(loop.inner_iter_args[0])
            dv = kt * fx.Int32(A_V4)
            # Load A (16x64): 1 load per thread
            mg = m_base + r0
            if_a = scf.IfOp((mg < M).ir_value(), [zero_i4.ir_value().type], has_else=True)
            with ir.InsertionPoint(if_a.then_block):
                scf.yield_([_load_vec(atom, 4, fx.Int32, c_d, mg * k_v4 + c4_idx + dv).ir_value()])
            with ir.InsertionPoint(if_a.else_block):
                scf.yield_([zero_i4.ir_value()])
            (a_lds.ptr + r0 * fx.Int32(STRIDE) + c4).store(if_a.results[0])
            # Load B (64x64): 4 loads per thread
            for it in range_constexpr(4):
                br = r0 + fx.Int32(it * 16)
                bv = _load_vec(atom, 4, fx.Int32, w_d, br * k_v4 + c4_idx + dv)
                (b_lds.ptr + br * fx.Int32(STRIDE) + c4).store(bv.ir_value())
            _wg_barrier()
            for ki in range_constexpr(4):
                col = lg * fx.Int32(4) + fx.Int32(ki * 8)
                af = (a_lds.ptr + lw * fx.Int32(STRIDE) + col).load(fx.Int32x4)
                bf = (b_lds.ptr + (wave * fx.Int32(16) + lw) * fx.Int32(STRIDE) + col).load(fx.Int32x4)
                acc = _wmma_bf16(af, bf, acc)
            _wg_barrier()
            scf.yield_([acc.ir_value()])

        out_v = fx.Vector(loop.results[0])
        nr = wave * fx.Int32(16) + lw
        mr_base = m_base + lg * fx.Int32(8)
        for ev in range_constexpr(8):
            mr = mr_base + fx.Int32(ev)
            _scf_if_do((mr < M) & (nr < R), lambda m_i=mr, v=out_v[ev]: G_OUT.__setitem__(m_i * R + nr, v.to(fx.BFloat16)))

    @flyc.jit
    def launch(
        CAT: fx.Pointer, DOWN_W: fx.Pointer, G_OUT: fx.Pointer,
        M: fx.Int32, K: fx.Int32, R: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _down_wmma_kernel(CAT, DOWN_W, G_OUT, M, K, R).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(NTHR, 1, 1), stream=stream,
        )

    def sample_args():
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pi, pi, pb, fx.Int32(1024), fx.Int32(4608), fx.Int32(64), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3a. apply_gemv (M < 16, R == 64): grid=(ceil(H/4), M), block=128 (4 warps)
#     72*8 = 576 warps filling all 64 CUs on M=1 decode!
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_apply_gemv_launcher(dtype_str: str = "fp32"):
    del dtype_str
    WPB = 4
    block_size = WPB * 32

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _apply_gemv_kernel(
        HS: fx.Pointer,       # FP32 [M, H]
        MSG: fx.Pointer,      # FP32 [M, H]
        G_BF16: fx.Pointer,   # BF16 [M, 64]
        FORGET_W: fx.Pointer, # FP32 [H, 64]
        GAIN_W: fx.Pointer,   # FP32 [H, 64]
        OUT: fx.Pointer,      # FP32 [M, H]
        M: fx.Int32, H: fx.Int32, R: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        h = fx.block_idx.x * fx.Int32(WPB) + warp
        m = fx.block_idx.y
        if h < H and m < M:
            r0 = lane << fx.Int32(1)
            r1 = r0 + fx.Int32(1)
            gv0 = G_BF16[m * R + r0].to(fx.Float32)
            gv1 = G_BF16[m * R + r1].to(fx.Float32)
            wr = h * R
            fw0 = FORGET_W[wr + r0]
            fw1 = FORGET_W[wr + r1]
            gw0 = GAIN_W[wr + r0]
            gw1 = GAIN_W[wr + r1]
            fa = _group_sum_f32(fw0 * gv0 + fw1 * gv1, 32)
            ga = _group_sum_f32(gw0 * gv0 + gw1 * gv1, 32)
            def _wr():
                fg = _tanh_f32(fa)
                mg = _tanh_f32(ga)
                idx = m * H + h
                OUT[idx] = (fx.Float32(1.0) - fg) * HS[idx] + mg * MSG[idx]
            _scf_if_do(lane == fx.Int32(0), _wr)

    @flyc.jit
    def launch(
        HS: fx.Pointer, MSG: fx.Pointer, G_BF16: fx.Pointer,
        FORGET_W: fx.Pointer, GAIN_W: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, R: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(WPB - 1)) // fx.Int32(WPB)
        _apply_gemv_kernel(HS, MSG, G_BF16, FORGET_W, GAIN_W, OUT, M, H, R).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pf, pf, pb, pf, pf, pf, fx.Int32(1), fx.Int32(2304), fx.Int32(64), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3b. apply_tiled (M >= 16, R == 64): BH=32, BM=64, block=256
#     Transposed f_lds/ga_lds [64, 32] FP32 (8KB each) + packed g_lds [64, 32]
#     BF16x2 (8KB) -> 24 KB total LDS (< 32 KB cliff -> 2 CTAs/CU!).
#     Vectorized float4/int4 loads; r-outer loop reads f/ga once per r and
#     broadcasts g across all 32 h-lanes for 8 tokens (4x fewer LDS loads).
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_apply_tiled_launcher(dtype_str: str = "fp32"):
    del dtype_str
    BH, BM, R_C = 32, 64, 64
    R_W2 = R_C // 2  # 32 Int32 (bf16x2)
    NTHR = 256  # 8 rows of m x 32 cols of h

    @fx.struct
    class ApplyShared:
        f_lds: fx.Array[fx.Float32, R_C * BH, 16]
        ga_lds: fx.Array[fx.Float32, R_C * BH, 16]
        g_lds: fx.Array[fx.Int32, BM * R_W2, 16]

    @flyc.kernel(known_block_size=[NTHR, 1, 1])
    def _apply_tiled_kernel(
        HS: fx.Pointer,       # FP32 [M, H]
        MSG: fx.Pointer,      # FP32 [M, H]
        G_BF16: fx.Pointer,   # BF16 [M, 64] viewed as Int32 [M, 32]
        FORGET_W: fx.Pointer, # FP32 [H, 64]
        GAIN_W: fx.Pointer,   # FP32 [H, 64]
        OUT: fx.Pointer,      # FP32 [M, H]
        M: fx.Int32, H: fx.Int32, R: fx.Int32,
    ):
        tid = fx.thread_idx.x
        h_loc = tid & fx.Int32(31)
        m_grp = _shrui_i32(tid, 5)  # 0..7
        h_base = fx.block_idx.x * fx.Int32(BH)
        m_base = fx.block_idx.y * fx.Int32(BM)
        smem = fx.SharedAllocator().allocate(ApplyShared).peek()
        f_lds = smem.f_lds
        ga_lds = smem.ga_lds
        g_lds = smem.g_lds

        r_v4 = _shrui_i32(R, 2)
        fw_t = fx.rocdl.make_buffer_tensor(fx.make_view(FORGET_W, fx.make_layout(H * R, 1)))
        gw_t = fx.rocdl.make_buffer_tensor(fx.make_view(GAIN_W, fx.make_layout(H * R, 1)))
        fw_d = fx.logical_divide(fw_t, fx.make_layout(4, 1))
        gw_d = fx.logical_divide(gw_t, fx.make_layout(4, 1))
        g_t = fx.rocdl.make_buffer_tensor(fx.make_view(G_BF16, fx.make_layout(M * fx.Int32(R_W2), 1)))
        g_d = fx.logical_divide(g_t, fx.make_layout(4, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
        zero_f4 = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)
        zero_i4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)

        # Coalesced float4 load FORGET_W[32, 64] & GAIN_W[32, 64] -> transposed [64, 32] LDS.
        # 512 float4s / 256 threads = 2 iterations.
        for it in range_constexpr(2):
            idx4 = tid + fx.Int32(it * NTHR)
            hr = _shrui_i32(idx4, 4)          # 0..31
            rr = (idx4 & fx.Int32(15)) << fx.Int32(2)  # 0,4,...,60
            hg_l = h_base + hr
            if_w = scf.IfOp((hg_l < H).ir_value(), [zero_f4.ir_value().type, zero_f4.ir_value().type], has_else=True)
            with ir.InsertionPoint(if_w.then_block):
                v_idx = hg_l * r_v4 + (idx4 & fx.Int32(15))
                fv = _load_vec(atom, 4, fx.Float32, fw_d, v_idx)
                gv = _load_vec(atom, 4, fx.Float32, gw_d, v_idx)
                scf.yield_([fv.ir_value(), gv.ir_value()])
            with ir.InsertionPoint(if_w.else_block):
                scf.yield_([zero_f4.ir_value(), zero_f4.ir_value()])
            fv_r = fx.Vector(if_w.results[0])
            gv_r = fx.Vector(if_w.results[1])
            for k in range_constexpr(4):
                off = (rr + fx.Int32(k)) * fx.Int32(BH) + hr
                (f_lds.ptr + off).store(fv_r[k].ir_value())
                (ga_lds.ptr + off).store(gv_r[k].ir_value())

        # Coalesced int4 load G_BF16[64, 32] (bf16x2) -> [64, 32] LDS.
        # 512 int4s / 256 threads = 2 iterations.
        for it in range_constexpr(2):
            idx4 = tid + fx.Int32(it * NTHR)
            mr = _shrui_i32(idx4, 3)          # 0..63
            r2 = (idx4 & fx.Int32(7)) << fx.Int32(2)   # 0,4,...,28
            mg_l = m_base + mr
            if_g = scf.IfOp((mg_l < M).ir_value(), [zero_i4.ir_value().type], has_else=True)
            with ir.InsertionPoint(if_g.then_block):
                g_idx = mg_l * fx.Int32(R_W2 // 4) + (idx4 & fx.Int32(7))
                scf.yield_([_load_vec(atom, 4, fx.Int32, g_d, g_idx).ir_value()])
            with ir.InsertionPoint(if_g.else_block):
                scf.yield_([zero_i4.ir_value()])
            (g_lds.ptr + mr * fx.Int32(R_W2) + r2).store(if_g.results[0])

        _wg_barrier()

        # r-outer loop: load f/ga [r, h_loc] once (conflict-free across 32 h-lanes),
        # broadcast g_bf16x2 [mr, r//2] across all 32 lanes for 8 tokens.
        zf = fx.Float32(0.0)
        init_args = [zf.ir_value()] * 16  # fa[0..7], ga[0..7]
        idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        lp = scf.ForOp(
            arith.index_cast(idx_ty, fx.Int32(0).ir_value()),
            arith.index_cast(idx_ty, fx.Int32(R_W2).ir_value()),
            arith.index_cast(idx_ty, fx.Int32(1).ir_value()),
            init_args,
        )
        with ir.InsertionPoint(lp.body):
            r2 = fx.Int32(arith.index_cast(i32_ty, lp.induction_variable))
            r0 = r2 << fx.Int32(1)
            off0 = r0 * fx.Int32(BH) + h_loc
            off1 = off0 + fx.Int32(BH)
            f0 = (f_lds.ptr + off0).load(fx.Float32)
            f1 = (f_lds.ptr + off1).load(fx.Float32)
            ga0 = (ga_lds.ptr + off0).load(fx.Float32)
            ga1 = (ga_lds.ptr + off1).load(fx.Float32)
            fa_out = []
            ga_out = []
            for mi in range_constexpr(8):
                mr = m_grp + fx.Int32(mi * 8)
                gw = (g_lds.ptr + mr * fx.Int32(R_W2) + r2).load(fx.Int32)
                g0, g1 = _unpack_bf16x2_f32(gw)
                cf = fx.Float32(lp.inner_iter_args[mi])
                cg = fx.Float32(lp.inner_iter_args[8 + mi])
                fa_out.append((cf + f0 * g0 + f1 * g1).ir_value())
                ga_out.append((cg + ga0 * g0 + ga1 * g1).ir_value())
            scf.yield_(fa_out + ga_out)

        hg = h_base + h_loc
        in_h = hg < H
        for mi in range_constexpr(8):
            mr = m_grp + fx.Int32(mi * 8)
            mg = m_base + mr
            fa_v = fx.Float32(lp.results[mi])
            ga_v = fx.Float32(lp.results[8 + mi])
            def _do_tok(m_g=mg, fv=fa_v, gv=ga_v):
                fg = _tanh_f32(fv)
                tg = _tanh_f32(gv)
                o_idx = m_g * H + hg
                OUT[o_idx] = (fx.Float32(1.0) - fg) * HS[o_idx] + tg * MSG[o_idx]
            _scf_if_do((mg < M) & in_h, _do_tok)

    @flyc.jit
    def launch(
        HS: fx.Pointer, MSG: fx.Pointer, G_BF16: fx.Pointer,
        FORGET_W: fx.Pointer, GAIN_W: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, R: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(BH - 1)) // fx.Int32(BH)
        gy = (M + fx.Int32(BM - 1)) // fx.Int32(BM)
        _apply_tiled_kernel(HS, MSG, G_BF16, FORGET_W, GAIN_W, OUT, M, H, R).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(gy, fx.Int32(1)), 1),
            block=(NTHR, 1, 1), stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pf, pf, pi, pf, pf, pf, fx.Int32(1024), fx.Int32(2304), fx.Int32(64), fx.Stream(None))

    return launch, sample_args
