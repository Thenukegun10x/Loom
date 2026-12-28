"""Fast Inkling-2-Mini M=1 decode kernels for AMD gfx1201 (wave32).

Leaves inkling.py, inkling_msg_gate.py, inkling_sdpa.py, and inkling_kv_i8.py
untouched. All kernels preserve exact FP32/BF16 rounding boundaries:

  1. `make_inkling_msg_gate_m1_norm_down_launcher` (M < 16, R == 64, H <= 4096, H % 8 == 0):
     Fuses `norm_cat` + `down_gemv` into a single launch with 100% CU fill
     (grid=(R, M), block=256), caching HS/MSG in registers (zero p_cat global
     round-trip), streaming DOWN_W via BufferCopy128b(2), and accumulating with
     native RDNA4 v_dot2_f32_bf16.
  2. `make_inkling_msg_gate_m1_apply_v4_launcher` (M < 16, R == 64, H % 16 == 0):
     Vectorized float4 BufferCopy128b(2) loads on FORGET_W and GAIN_W (16 lanes
     x 4 floats == exact R=64; 2 rows/warp, 8 warps/CTA -> 256B coalesced lines).
  3. `make_inkling_rmsnorm_f32_v4_launcher` (H <= 4096, H % 4 == 0, out_bf16=1):
     Single-pass register-cached float4 BufferCopy128b RMSNorm with 64b BF16
     weight loads and 64b BF16 stores.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, rocdl, scf, vector

from inkling_msg_gate import _pack_bf16x2_rne, _scf_if_do, _wg_barrier
from linear_i4_w4a8 import _load_vec, _shrui_i32
from nvfp4 import _group_sum_f32, _tanh_f32


def _block_sum_f32_pair(a: fx.Float32, b: fx.Float32, tid: fx.Int32, s_a, s_b):
    w = _shrui_i32(tid, 5)
    lane = tid & fx.Int32(31)
    wa = _group_sum_f32(a, 32)
    wb = _group_sum_f32(b, 32)

    def _st():
        s_a[w] = wa
        s_b[w] = wb

    _scf_if_do(lane == fx.Int32(0), _st)
    _wg_barrier()
    ta = (tid < fx.Int32(8)).select(s_a[fx.min(tid, fx.Int32(7))], fx.Float32(0.0))
    tb = (tid < fx.Int32(8)).select(s_b[fx.min(tid, fx.Int32(7))], fx.Float32(0.0))

    def _red0():
        ra = _group_sum_f32(ta, 8)
        rb = _group_sum_f32(tb, 8)

        def _st0():
            s_a[0] = ra
            s_b[0] = rb

        _scf_if_do(lane == fx.Int32(0), _st0)

    _scf_if_do(w == fx.Int32(0), _red0)
    _wg_barrier()
    return s_a[0], s_b[0]


def _block_sum_f32_one(val: fx.Float32, tid: fx.Int32, smem_red) -> fx.Float32:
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


def _fdot2_i32_bf16(a_w: fx.Int32, b_w: fx.Int32, acc: fx.Float32) -> fx.Float32:
    v2bf = ir.VectorType.get([2], ir.BF16Type.get())
    f32_ty = ir.F32Type.get()
    ab = vector.bitcast(v2bf, fx.Vector.from_elements([a_w], fx.Int32).ir_value())
    bb = vector.bitcast(v2bf, fx.Vector.from_elements([b_w], fx.Int32).ir_value())
    return fx.Float32(rocdl.fdot2_f32_bf16(f32_ty, ab, bb, acc.ir_value(), clamp=False).result)


def _dot8_packed_fdot2(c0, c1, c2, c3, wv: fx.Vector, acc: fx.Float32) -> fx.Float32:
    s = _fdot2_i32_bf16(c0, wv[0], acc)
    s = _fdot2_i32_bf16(c1, wv[1], s)
    s = _fdot2_i32_bf16(c2, wv[2], s)
    return _fdot2_i32_bf16(c3, wv[3], s)


def _store_vec(copy_atom, vec_w: int, elem_ty, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_w, elem_ty)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


# ---------------------------------------------------------------------------
# 1. Fused norm_cat + down_gemv (M < 16, R == 64, H <= 4096, H % 8 == 0)
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_m1_norm_down_launcher(dtype_str: str = "fp32"):
    del dtype_str
    block_size = 256
    max_iters = 2  # 2 * 256 * 8 = 4096 max H

    @fx.struct
    class MgNdShared:
        red_a: fx.Array[fx.Float32, 8, 16]
        red_b: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _mg_norm_down_kernel(
        HS: fx.Pointer,      # FP32 [M, H]
        MSG: fx.Pointer,     # FP32 [M, H]
        DOWN_W: fx.Pointer,  # BF16 [R, 2*H] viewed as Int32 [R, H]
        G_OUT: fx.Pointer,   # BF16 [M, R]
        M: fx.Int32, H: fx.Int32, R: fx.Int32, eps: fx.Float32,
    ):
        r = fx.block_idx.x
        m = fx.block_idx.y
        tid = fx.thread_idx.x
        if r < R and m < M:
            smem = fx.SharedAllocator().allocate(MgNdShared).peek()
            h_v8 = _shrui_i32(H, 3)
            h_v4 = _shrui_i32(H, 2)
            base_v4 = m * h_v4
            hs_t = fx.rocdl.make_buffer_tensor(fx.make_view(HS, fx.make_layout(M * H, 1)))
            ms_t = fx.rocdl.make_buffer_tensor(fx.make_view(MSG, fx.make_layout(M * H, 1)))
            hs_d = fx.logical_divide(hs_t, fx.make_layout(4, 1))
            ms_d = fx.logical_divide(ms_t, fx.make_layout(4, 1))
            f4_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(1), 32)
            zf4 = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)

            hs_lo = []
            hs_hi = []
            ms_lo = []
            ms_hi = []
            sq_hs = fx.Float32(0.0)
            sq_ms = fx.Float32(0.0)
            for it in range_constexpr(max_iters):
                c8 = tid + fx.Int32(it * block_size)
                ok = c8 < h_v8
                ft = zf4.ir_value().type
                if_h = scf.IfOp(ok.ir_value(), [ft, ft, ft, ft], has_else=True)
                with ir.InsertionPoint(if_h.then_block):
                    v4i = base_v4 + (c8 << fx.Int32(1))
                    h0 = _load_vec(f4_atom, 4, fx.Float32, hs_d, v4i)
                    h1 = _load_vec(f4_atom, 4, fx.Float32, hs_d, v4i + fx.Int32(1))
                    m0 = _load_vec(f4_atom, 4, fx.Float32, ms_d, v4i)
                    m1 = _load_vec(f4_atom, 4, fx.Float32, ms_d, v4i + fx.Int32(1))
                    scf.yield_([h0.ir_value(), h1.ir_value(), m0.ir_value(), m1.ir_value()])
                with ir.InsertionPoint(if_h.else_block):
                    z_ir = zf4.ir_value()
                    scf.yield_([z_ir, z_ir, z_ir, z_ir])
                h0r = fx.Vector(if_h.results[0])
                h1r = fx.Vector(if_h.results[1])
                m0r = fx.Vector(if_h.results[2])
                m1r = fx.Vector(if_h.results[3])
                hs_lo.append(h0r); hs_hi.append(h1r)
                ms_lo.append(m0r); ms_hi.append(m1r)
                for e in range_constexpr(4):
                    sq_hs = sq_hs + h0r[e] * h0r[e] + h1r[e] * h1r[e]
                    sq_ms = sq_ms + m0r[e] * m0r[e] + m1r[e] * m1r[e]

            tot_hs, tot_ms = _block_sum_f32_pair(sq_hs, sq_ms, tid, smem.red_a, smem.red_b)
            h_f = H.to(fx.Float32)
            inv_hs = fmath.rsqrt(tot_hs / h_f + eps)
            inv_ms = fmath.rsqrt(tot_ms / h_f + eps)

            w_row_w2 = H  # 2*H BF16 == H Int32
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(DOWN_W, fx.make_layout(R * w_row_w2, 1)))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), 32)
            w_base_v4 = r * (h_v8 << fx.Int32(1))

            acc = fx.Float32(0.0)
            for it in range_constexpr(max_iters):
                c8 = tid + fx.Int32(it * block_size)
                if_d = scf.IfOp((c8 < h_v8).ir_value(), [ir.F32Type.get()], has_else=True)
                with ir.InsertionPoint(if_d.then_block):
                    h0r = hs_lo[it]; h1r = hs_hi[it]
                    m0r = ms_lo[it]; m1r = ms_hi[it]
                    hp0 = _pack_bf16x2_rne(h0r[0] * inv_hs, h0r[1] * inv_hs)
                    hp1 = _pack_bf16x2_rne(h0r[2] * inv_hs, h0r[3] * inv_hs)
                    hp2 = _pack_bf16x2_rne(h1r[0] * inv_hs, h1r[1] * inv_hs)
                    hp3 = _pack_bf16x2_rne(h1r[2] * inv_hs, h1r[3] * inv_hs)
                    mp0 = _pack_bf16x2_rne(m0r[0] * inv_ms, m0r[1] * inv_ms)
                    mp1 = _pack_bf16x2_rne(m0r[2] * inv_ms, m0r[3] * inv_ms)
                    mp2 = _pack_bf16x2_rne(m1r[0] * inv_ms, m1r[1] * inv_ms)
                    mp3 = _pack_bf16x2_rne(m1r[2] * inv_ms, m1r[3] * inv_ms)
                    wh = _load_vec(w_atom, 4, fx.Int32, w_d, w_base_v4 + c8)
                    wm = _load_vec(w_atom, 4, fx.Int32, w_d, w_base_v4 + h_v8 + c8)
                    s = _dot8_packed_fdot2(hp0, hp1, hp2, hp3, wh, acc)
                    s = _dot8_packed_fdot2(mp0, mp1, mp2, mp3, wm, s)
                    scf.yield_([s.ir_value()])
                with ir.InsertionPoint(if_d.else_block):
                    scf.yield_([acc.ir_value()])
                acc = fx.Float32(if_d.results[0])

            tot = _block_sum_f32_one(acc, tid, smem.red_a)
            _scf_if_do(tid == fx.Int32(0), lambda: G_OUT.__setitem__(m * R + r, tot.to(fx.BFloat16)))

    @flyc.jit
    def launch(
        HS: fx.Pointer, MSG: fx.Pointer, DOWN_W: fx.Pointer, G_OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, R: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _mg_norm_down_kernel(HS, MSG, DOWN_W, G_OUT, M, H, R, eps).launch(
            grid=(fx.max(R, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pf, pf, pi, pb, fx.Int32(1), fx.Int32(2304), fx.Int32(64), fx.Float32(1e-6), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2. Vectorized float4 apply_gemv (M < 16, R == 64, H % 16 == 0)
#    16 lanes x 4 floats == exact R=64; 2 rows/warp, 8 warps/CTA = 16 rows/CTA.
# ---------------------------------------------------------------------------

def make_inkling_msg_gate_m1_apply_v4_launcher(dtype_str: str = "fp32"):
    del dtype_str
    WPB = 8
    rows_per_cta = WPB * 2  # 16
    block_size = WPB * 32   # 256

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _mg_apply_v4_kernel(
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
        sub_r = _shrui_i32(lane, 4)  # 0 or 1
        lw = lane & fx.Int32(15)     # 0..15 -> 16 x float4 == 64
        h = fx.block_idx.x * fx.Int32(rows_per_cta) + (warp << fx.Int32(1)) + sub_r
        m = fx.block_idx.y
        if h < H and m < M:
            g_t = fx.rocdl.make_buffer_tensor(fx.make_view(G_BF16, fx.make_layout(M * R, 1)))
            g_d = fx.logical_divide(g_t, fx.make_layout(4, 1))
            fw_t = fx.rocdl.make_buffer_tensor(fx.make_view(FORGET_W, fx.make_layout(H * R, 1)))
            gw_t = fx.rocdl.make_buffer_tensor(fx.make_view(GAIN_W, fx.make_layout(H * R, 1)))
            fw_d = fx.logical_divide(fw_t, fx.make_layout(4, 1))
            gw_d = fx.logical_divide(gw_t, fx.make_layout(4, 1))
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), 32)

            gv = _load_vec(g_atom, 4, fx.BFloat16, g_d, m * fx.Int32(16) + lw).to(fx.Float32)
            wv_idx = h * fx.Int32(16) + lw
            fw = _load_vec(w_atom, 4, fx.Float32, fw_d, wv_idx)
            gw = _load_vec(w_atom, 4, fx.Float32, gw_d, wv_idx)
            fa_l = fw[0] * gv[0] + fw[1] * gv[1] + fw[2] * gv[2] + fw[3] * gv[3]
            ga_l = gw[0] * gv[0] + gw[1] * gv[1] + gw[2] * gv[2] + gw[3] * gv[3]
            fa = _group_sum_f32(fa_l, 16)
            ga = _group_sum_f32(ga_l, 16)

            def _wr():
                fg = _tanh_f32(fa)
                mg = _tanh_f32(ga)
                idx = m * H + h
                OUT[idx] = (fx.Float32(1.0) - fg) * HS[idx] + mg * MSG[idx]

            _scf_if_do(lw == fx.Int32(0), _wr)

    @flyc.jit
    def launch(
        HS: fx.Pointer, MSG: fx.Pointer, G_BF16: fx.Pointer,
        FORGET_W: fx.Pointer, GAIN_W: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, H: fx.Int32, R: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (H + fx.Int32(rows_per_cta - 1)) // fx.Int32(rows_per_cta)
        _mg_apply_v4_kernel(HS, MSG, G_BF16, FORGET_W, GAIN_W, OUT, M, H, R).launch(
            grid=(fx.max(gx, fx.Int32(1)), fx.max(M, fx.Int32(1)), 1),
            block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pf, pf, pb, pf, pf, pf, fx.Int32(1), fx.Int32(2304), fx.Int32(64), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 3. Single-pass vectorized float4 RMSNorm (FP32 -> BF16, H <= 4096, H % 4 == 0)
# ---------------------------------------------------------------------------

def make_inkling_rmsnorm_f32_v4_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 256
    max_iters = 4  # 4 * 256 * 4 = 4096 max H

    @fx.struct
    class RmsV4Shared:
        red: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _rms_v4_kernel(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, H: fx.Int32, eps: fx.Float32,
    ):
        m = fx.block_idx.x
        tid = fx.thread_idx.x
        if m < M:
            smem = fx.SharedAllocator().allocate(RmsV4Shared).peek()
            h_v4 = _shrui_i32(H, 2)
            base_v4 = m * h_v4
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(M * H, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(H, 1)))
            y_t = fx.rocdl.make_buffer_tensor(fx.make_view(Y, fx.make_layout(M * H, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            y_d = fx.logical_divide(y_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 32)
            b_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            zf4 = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)

            xs = []
            sq = fx.Float32(0.0)
            for it in range_constexpr(max_iters):
                c4 = tid + fx.Int32(it * block_size)
                if_x = scf.IfOp((c4 < h_v4).ir_value(), [zf4.ir_value().type], has_else=True)
                with ir.InsertionPoint(if_x.then_block):
                    scf.yield_([_load_vec(x_atom, 4, fx.Float32, x_d, base_v4 + c4).ir_value()])
                with ir.InsertionPoint(if_x.else_block):
                    scf.yield_([zf4.ir_value()])
                xr = fx.Vector(if_x.results[0])
                xs.append(xr)
                sq = sq + xr[0] * xr[0] + xr[1] * xr[1] + xr[2] * xr[2] + xr[3] * xr[3]

            tot = _block_sum_f32_one(sq, tid, smem.red)
            inv = fmath.rsqrt(tot / H.to(fx.Float32) + eps)

            for it in range_constexpr(max_iters):
                c4 = tid + fx.Int32(it * block_size)
                def _st(c_i=c4, xv=xs[it]):
                    wv = _load_vec(b_atom, 4, fx.BFloat16, w_d, c_i).to(fx.Float32)
                    yv = fx.Vector.from_elements(
                        [xv[0] * inv * wv[0], xv[1] * inv * wv[1], xv[2] * inv * wv[2], xv[3] * inv * wv[3]],
                        fx.Float32,
                    ).to(fx.BFloat16)
                    _store_vec(b_atom, 4, fx.BFloat16, yv, y_d, base_v4 + c_i)
                _scf_if_do(c4 < h_v4, _st)

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, H: fx.Int32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _rms_v4_kernel(X, W, Y, M, H, eps).launch(
            grid=(fx.max(M, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pf, pb, pb, fx.Int32(1), fx.Int32(2304), fx.Float32(1e-6), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 4. Fused M=1 static shortconv + BF16->FP32 + optional residual add (+ round BF16)
# ---------------------------------------------------------------------------

def make_inkling_shortconv_m1_res_launcher(dtype_str: str = "bf16"):
    del dtype_str
    block_size = 256
    inv_scale = float(1.0 / (5.0 ** 0.5))

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _sc_m1_res_kernel(
        X: fx.Pointer,      # BF16 [M, C]
        W_STAT: fx.Pointer, # FP32 [C, 4]
        STATE: fx.Pointer,  # FP32 [state_w, C]
        POS: fx.Pointer,    # INT32 [M]
        RES: fx.Pointer,    # FP32 [M, C] (ignored when has_res==0)
        Y: fx.Pointer,      # FP32 [M, C]
        M: fx.Int32,
        C: fx.Int32,
        state_w: fx.Int32,
        has_res: fx.Int32,
        round_bf16: fx.Int32,
    ):
        c = fx.block_idx.x * fx.Int32(block_size) + fx.thread_idx.x
        if c < C:
            mask = state_w - fx.Int32(1)
            wb = c * fx.Int32(4)
            w3 = W_STAT[wb]
            w2 = W_STAT[wb + fx.Int32(1)]
            w1 = W_STAT[wb + fx.Int32(2)]
            w0 = W_STAT[wb + fx.Int32(3)]
            for m in fx.range(fx.Int32(0), M, fx.Int32(1)):
                pm = POS[m]
                valid = pm >= fx.Int32(0)
                p1 = pm - fx.Int32(1)
                p2 = pm - fx.Int32(2)
                p3 = pm - fx.Int32(3)
                s1 = (p1 >= fx.Int32(0)).select(STATE[(fx.max(p1, fx.Int32(0)) & mask) * C + c], fx.Float32(0.0))
                s2 = (p2 >= fx.Int32(0)).select(STATE[(fx.max(p2, fx.Int32(0)) & mask) * C + c], fx.Float32(0.0))
                s3 = (p3 >= fx.Int32(0)).select(STATE[(fx.max(p3, fx.Int32(0)) & mask) * C + c], fx.Float32(0.0))
                mc = m * C + c
                xv = valid.select(X[mc].to(fx.Float32), fx.Float32(0.0))
                conv = xv * w0 + s1 * w1 + s2 * w2 + s3 * w3
                sc_f = valid.select((conv + xv) * fx.Float32(inv_scale), fx.Float32(0.0))
                # Match original shortconv BF16 output rounding bit-exactly.
                sc_bf = sc_f.to(fx.BFloat16).to(fx.Float32)
                out_v = (has_res != fx.Int32(0)).select(RES[mc] + sc_bf, sc_bf)
                out_v = (round_bf16 != fx.Int32(0)).select(out_v.to(fx.BFloat16).to(fx.Float32), out_v)
                Y[mc] = out_v
                _scf_if_do(valid, lambda idx_s=(pm & mask) * C + c, x_v=xv: STATE.__setitem__(idx_s, x_v))

    @flyc.jit
    def launch(
        X: fx.Pointer, W_STAT: fx.Pointer, STATE: fx.Pointer, POS: fx.Pointer,
        RES: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, C: fx.Int32, state_w: fx.Int32, has_res: fx.Int32, round_bf16: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (C + fx.Int32(block_size - 1)) // fx.Int32(block_size)
        _sc_m1_res_kernel(X, W_STAT, STATE, POS, RES, Y, M, C, state_w, has_res, round_bf16).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pf, pf, pi, pf, pf,
                fx.Int32(1), fx.Int32(2304), fx.Int32(16), fx.Int32(1), fx.Int32(0), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 5. Fused M=1 shortconv (static or dynamic K=4) + norm_clip (mode 1 or 2)
#    1 wave32 per KV head (D=128 -> 4 elems/lane, zero LDS, exact BF16 boundary).
# ---------------------------------------------------------------------------

def make_inkling_shortconv_m1_norm_clip_launcher(dtype_str: str = "bf16", dynamic: int = 0):
    del dtype_str
    inv_scale = float(1.0 / (9.0 ** 0.5)) if dynamic else float(1.0 / (5.0 ** 0.5))

    @flyc.kernel
    def _sc_m1_nc_kernel(
        X: fx.Pointer,      # BF16 [M, KVH*128]
        W_STAT: fx.Pointer, # FP32 [C, 4] (static) or [4, C] (dynamic)
        DYN_W: fx.Pointer,  # BF16 [M, KVH*4] (unused when dynamic==0)
        STATE: fx.Pointer,  # FP32 [state_w, C]
        POS: fx.Pointer,    # INT32 [M]
        Y: fx.Pointer,      # BF16 [M, KVH, 128]
        M: fx.Int32,
        KVH: fx.Int32,
        state_w: fx.Int32,
        mode: fx.Int32,
        thresh: fx.Float32,
        eps: fx.Float32,
    ):
        h = fx.block_idx.x
        lane = fx.thread_idx.x
        if h < KVH:
            C = KVH * fx.Int32(128)
            mask = state_w - fx.Int32(1)
            db = h * fx.Int32(4)
            for m in fx.range(fx.Int32(0), M, fx.Int32(1)):
                pm = POS[m]
                valid = pm >= fx.Int32(0)
                p1 = pm - fx.Int32(1)
                p2 = pm - fx.Int32(2)
                p3 = pm - fx.Int32(3)
                ok1 = p1 >= fx.Int32(0)
                ok2 = p2 >= fx.Int32(0)
                ok3 = p3 >= fx.Int32(0)
                off1 = (fx.max(p1, fx.Int32(0)) & mask) * C
                off2 = (fx.max(p2, fx.Int32(0)) & mask) * C
                off3 = (fx.max(p3, fx.Int32(0)) & mask) * C
                off_cur = (fx.max(pm, fx.Int32(0)) & mask) * C
                mC = m * C
                mD = m * KVH * fx.Int32(4) + db

                sc_vals = []
                sq = fx.Float32(0.0)
                for k in range_constexpr(4):
                    c = h * fx.Int32(128) + lane + fx.Int32(k * 32)
                    s1 = ok1.select(STATE[off1 + c], fx.Float32(0.0))
                    s2 = ok2.select(STATE[off2 + c], fx.Float32(0.0))
                    s3 = ok3.select(STATE[off3 + c], fx.Float32(0.0))
                    xv = valid.select(X[mC + c].to(fx.Float32), fx.Float32(0.0))
                    if const_expr(dynamic == 0):
                        wb = c * fx.Int32(4)
                        w3 = W_STAT[wb]
                        w2 = W_STAT[wb + fx.Int32(1)]
                        w1 = W_STAT[wb + fx.Int32(2)]
                        w0 = W_STAT[wb + fx.Int32(3)]
                    else:
                        w0 = W_STAT[c] + DYN_W[mD].to(fx.Float32)
                        w1 = W_STAT[C + c] + DYN_W[mD + fx.Int32(1)].to(fx.Float32)
                        w2 = W_STAT[C * fx.Int32(2) + c] + DYN_W[mD + fx.Int32(2)].to(fx.Float32)
                        w3 = W_STAT[C * fx.Int32(3) + c] + DYN_W[mD + fx.Int32(3)].to(fx.Float32)
                    conv = xv * w0 + s1 * w1 + s2 * w2 + s3 * w3
                    sc_f = valid.select((conv + xv) * fx.Float32(inv_scale), fx.Float32(0.0))
                    sc_bf = sc_f.to(fx.BFloat16).to(fx.Float32)
                    sc_vals.append(sc_bf)
                    sq = sq + sc_bf * sc_bf
                    _scf_if_do(valid, lambda idx_s=off_cur + c, x_v=xv: STATE.__setitem__(idx_s, x_v))

                tot = _group_sum_f32(sq, 32)
                rms_mul = fmath.rsqrt(tot / fx.Float32(128.0) + eps)
                clip_mul = fx.min(fx.Float32(1.0), thresh / (fmath.sqrt(tot) + fx.Float32(1e-6)))
                mul = (mode == fx.Int32(2)).select(rms_mul, clip_mul)
                for k in range_constexpr(4):
                    c = h * fx.Int32(128) + lane + fx.Int32(k * 32)
                    Y[mC + c] = (sc_vals[k] * mul).to(fx.BFloat16)

    @flyc.jit
    def launch(
        X: fx.Pointer, W_STAT: fx.Pointer, DYN_W: fx.Pointer, STATE: fx.Pointer,
        POS: fx.Pointer, Y: fx.Pointer,
        M: fx.Int32, KVH: fx.Int32, state_w: fx.Int32, mode: fx.Int32,
        thresh: fx.Float32, eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _sc_m1_nc_kernel(X, W_STAT, DYN_W, STATE, POS, Y, M, KVH, state_w, mode, thresh, eps).launch(
            grid=(fx.max(KVH, fx.Int32(1)), 1, 1), block=(32, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        pi = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (pb, pf, pb, pf, pi, pb,
                fx.Int32(1), fx.Int32(8), fx.Int32(16), fx.Int32(1),
                fx.Float32(22.627417), fx.Float32(1e-6), fx.Stream(None))

    return launch, sample_args


# ---------------------------------------------------------------------------
# 6. Vectorized M=1 router linear (BF16 X [1, K] @ FP32 W^T [N, K] -> FP32 [1, N])
#    2 warps/CTA = 64 CTAs on N=128 (100% CU fill), BufferCopy64b X + BufferCopy128b(2) W.
# ---------------------------------------------------------------------------

def make_inkling_router_m1_bf16_launcher(dtype_str: str = "fp32"):
    del dtype_str
    WPB = 2
    block_size = WPB * 32

    @flyc.kernel
    def _router_m1_kernel(
        X: fx.Pointer,  # BF16 [1, K]
        W: fx.Pointer,  # FP32 [N, K]
        Y: fx.Pointer,  # FP32 [1, N]
        N: fx.Int32,
        K: fx.Int32,
    ):
        tid = fx.thread_idx.x
        warp = _shrui_i32(tid, 5)
        lane = tid & fx.Int32(31)
        row = fx.block_idx.x * fx.Int32(WPB) + warp
        if row < N:
            k_v4 = _shrui_i32(K, 2)
            x_t = fx.rocdl.make_buffer_tensor(fx.make_view(X, fx.make_layout(K, 1)))
            w_t = fx.rocdl.make_buffer_tensor(fx.make_view(W, fx.make_layout(N * K, 1)))
            x_d = fx.logical_divide(x_t, fx.make_layout(4, 1))
            w_d = fx.logical_divide(w_t, fx.make_layout(4, 1))
            x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), 16)
            w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), 32)
            wb = row * k_v4
            acc = fx.Float32(0.0)
            idx_ty, i32_ty = ir.IndexType.get(), ir.IntegerType.get_signless(32)
            lp = scf.ForOp(
                arith.index_cast(idx_ty, lane.ir_value()),
                arith.index_cast(idx_ty, k_v4.ir_value()),
                arith.index_cast(idx_ty, fx.Int32(32).ir_value()),
                [acc.ir_value()],
            )
            with ir.InsertionPoint(lp.body):
                kv = fx.Int32(arith.index_cast(i32_ty, lp.induction_variable))
                cur = fx.Float32(lp.inner_iter_args[0])
                xv = _load_vec(x_atom, 4, fx.BFloat16, x_d, kv).to(fx.Float32)
                wv = _load_vec(w_atom, 4, fx.Float32, w_d, wb + kv)
                s = cur + xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3]
                scf.yield_([s.ir_value()])
            tot = _group_sum_f32(fx.Float32(lp.results[0]), 32)
            _scf_if_do(lane == fx.Int32(0), lambda: Y.__setitem__(row, tot))

    @flyc.jit
    def launch(
        X: fx.Pointer, W: fx.Pointer, Y: fx.Pointer,
        N: fx.Int32, K: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        gx = (N + fx.Int32(WPB - 1)) // fx.Int32(WPB)
        _router_m1_kernel(X, W, Y, N, K).launch(
            grid=(fx.max(gx, fx.Int32(1)), 1, 1), block=(block_size, 1, 1), stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (pb, pf, pf, fx.Int32(128), fx.Int32(2304), fx.Stream(None))

    return launch, sample_args
