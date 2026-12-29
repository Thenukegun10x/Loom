"""Dory2 Gated DeltaProduct (GDP) kernels for AMD gfx1201 (RDNA4, wave32).

Implements the exact recurrence from NVIDIA NeMo AutoModel's
`nemo_automodel.components.models.dory2.gdp` (`gated_delta_product_step`, `gdp_gates`)
matching `tests/parity/dory2_gdp_ref.py`:

  log_decay[t, vh] = -exp(A_log[vh]) * softplus(a[t, vh] + dt_bias[vh])
  beta[t, s, vh]   = sigmoid(b[t, s, vh])
  q_hat[t, kh]     = l2_norm(Q[t, kh]) * DK^-0.5
  k_hat[t, s, kh]  = l2_norm(K[t, s, kh])

  For each token t = 0..M-1:
      S[vh] *= exp(log_decay[t, vh])
      For s = 0..H_STEPS-1 (specialized H_STEPS=3):
          err = V[t, s, vh] - k_hat[t, s, kh]^T @ S[vh]
          S[vh] += k_hat[t, s, kh] * (beta[t, s, vh] * err)^T
      OUT[t, vh] = bf16(q_hat[t, kh]^T @ S[vh])

Kernels (all 0 B register spills on gfx1201):
  1. `make_dory2_gdp_decode_launcher` (`num_waves=4`, M = 1..15):
     Coalesced 128B-cacheline decode kernel (grid=(VH, 1), block=128, 62 VGPRs, 528 B LDS).
     All 32 lanes read contiguous dv=0..31 of STATE[vh, dk, dv]; K/Q are broadcast per wave.
     ~2.1-2.5 us warm / 2.8 us cold at M=1 (vs 14.86 us initial strided wave32 baseline).
  2. 3-stage L3-windowed parallel Chunkwise WY + RDNA4 BF16 WMMA prefill (BC=16, BT=48, M>=16):
     Outer window M_WIN=512 (32 chunks, ~34.8 MB workspace -> L3-resident on RX 9070 XT):
     - `make_dory2_gdp_wy_s0_launcher`: grid=(n_chunks, KH), block=128 (85 VGPRs, 8 KB LDS).
       Computes QN_WS, pre-transposed KN_WS, KK_WS (6 tiles), QK_WS (3 tiles) once per KH head.
     - `make_dory2_gdp_wy_s1_launcher`: grid=(n_chunks, VH), block=128 (85 VGPRs, 19.5 KB LDS).
       Warp-shuffle parallel G_tok scan, preloaded KK_WS/V, fused Barrier 2, exact FP32 diagonal
       16x16 forward-substitution inversion, BF16 T & V^T 128b LDS loads, 128b fragment-order
       stores of W_WS, U_WS, A_WS.
     - `make_dory2_gdp_wy_s2_launcher`: grid=(VH, 1), block=128 (175 VGPRs, 9.1 KB LDS).
       Single-CTA-per-head (dv_split=1) reading W_WS, A_WS, QN_WS, KN_WS, G_WS exactly once per
       head, direct BufferCopy128b fragment loads (no w_s/kt_p/q_s/a_s LDS), prefetched KN_WS,
       wave 3 runs Q@S in parallel with waves 0..2 running W@S, FP32 register-resident S[64, 32].

Tensor layouts (contiguous row-major):
  Q       : [M, KH, 64]       BF16 (unnormalized)
  K       : [M, 3, KH, 64]    BF16 (unnormalized)
  V       : [M, 3, VH, 32]    BF16
  A       : [M, VH]           BF16
  B       : [M, 3, VH]        BF16
  A_LOG   : [VH]              BF16
  DT_BIAS : [VH]              BF16
  STATE   : [VH, 64, 32]      FP32 (read/write in-place)
  OUT     : [M, VH, 32]       BF16
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, math as fmath, range_constexpr
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, rocdl, scf, vector

_DK = 64
_DV = 32
_M_STEPS = 3
_BC = 16
_BT = _BC * _M_STEPS  # 48
_L2_EPS = 1e-6
_INV_SQRT_DK = 0.125  # 64^-0.5
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _wg_barrier():
    attr = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    gpu.barrier(address_spaces=attr)


def _fast_exp(x: fx.Float32) -> fx.Float32:
    xc = fx.max(x, fx.Float32(-88.0))
    return fmath.exp2(xc * fx.Float32(_LOG2E))


def _fast_softplus(x: fx.Float32) -> fx.Float32:
    hi = x > fx.Float32(20.0)
    lo = x < fx.Float32(-20.0)
    ex = fmath.exp2(x * fx.Float32(_LOG2E))
    mid = fmath.log2(fx.Float32(1.0) + ex) * fx.Float32(_LN2)
    return hi.select(x, lo.select(fx.Float32(0.0), mid))


def _fast_sigmoid(x: fx.Float32) -> fx.Float32:
    xc = fx.max(fx.min(x, fx.Float32(40.0)), fx.Float32(-40.0))
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp2(xc * fx.Float32(-_LOG2E)))


def _wmma_bf16(a_v8bf16, b_v8bf16, acc_v8f32):
    """RDNA4 wave32 16x16x16 BF16->FP32 WMMA: A[lw, lg*8+e], B[lw, lg*8+e] -> C[lg*8+e, lw]."""
    v8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    c = acc_v8f32.ir_value()
    return fx.Vector(
        rocdl.wmma_f32_16x16x16_bf16_(
            c.type,
            arith.bitcast(v8i16, a_v8bf16.ir_value()),
            arith.bitcast(v8i16, b_v8bf16.ir_value()),
            c,
        )
    )


def _lv8_bf16(copy_atom, div_tensor, idx):
    r = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _sv8_bf16(copy_atom, val, div_tensor, idx):
    r = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _scf_for_iter(lo, hi, step, init_vals, body_fn):
    init_ir = [v.ir_value() for v in init_vals]
    loop = scf.ForOp(
        fx.Int32(lo).ir_value(),
        fx.Int32(hi).ir_value(),
        fx.Int32(step).ir_value(),
        init_ir,
    )
    with ir.InsertionPoint(loop.body):
        nxt = body_fn(fx.Int32(loop.induction_variable), list(loop.inner_iter_args))
        scf.yield_([v.ir_value() for v in nxt])
    return list(loop.results)


def _scf_if_void(cond, body_fn):
    if_op = scf.IfOp(cond.ir_value())
    with ir.InsertionPoint(if_op.then_block):
        body_fn()
        scf.yield_([])


def _shfl_xor_f32(val: fx.Float32, mask: int) -> fx.Float32:
    v_i32 = fx.Int32(arith.bitcast(ir.IntegerType.get_signless(32), val.ir_value()))
    r_i32 = gpu.shuffle(
        v_i32.ir_value(),
        fx.Int32(mask).ir_value(),
        fx.Int32(32).ir_value(),
        gpu.ShuffleMode.XOR,
    )
    return fx.Float32(arith.bitcast(ir.F32Type.get(), r_i32[0]))


def _shfl_up_f32(val: fx.Float32, delta: int) -> fx.Float32:
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    lane = fx.thread_idx.x % fx.Int32(32)
    src = fx.max(lane - fx.Int32(delta), fx.Int32(0)) * fx.Int32(4)
    bits = rocdl.ds_bpermute(i32, src.ir_value(), arith.bitcast(i32, fx.Float32(val).ir_value()))
    return (lane >= fx.Int32(delta)).select(fx.Float32(arith.bitcast(f32, bits)), fx.Float32(0.0))


def _inclusive_scan16_f32(x: fx.Float32) -> fx.Float32:
    x = x + _shfl_up_f32(x, 1)
    x = x + _shfl_up_f32(x, 2)
    x = x + _shfl_up_f32(x, 4)
    x = x + _shfl_up_f32(x, 8)
    return x


def _reduce_row8_f32(val: fx.Float32) -> fx.Float32:
    v = val
    v = v + _shfl_xor_f32(v, 4)
    v = v + _shfl_xor_f32(v, 2)
    v = v + _shfl_xor_f32(v, 1)
    return v


# ---------------------------------------------------------------------------
# 1. Coalesced 128B-cacheline decode / small-M kernel (M = 1..15)
# ---------------------------------------------------------------------------

def make_dory2_gdp_decode_launcher(dtype_str: str = "bf16", num_waves: int = 4):
    """Multi-wave coalesced GDP recurrence for DK=64, DV=32, m=3 (grid=(VH, 1)).

    All 32 lanes in each wave read/write contiguous dv=0..31 of STATE[vh, dk, dv]
    (100% coalesced 128B cachelines). K and Q slices are uniform per wave (L1 broadcast).
    With num_waves=4 (default): block=128, 16 dk rows/wave, 62 VGPRs, 528 B LDS, 0 spills.
    """
    assert dtype_str == "bf16"
    assert num_waves in (2, 4, 8)
    k_iters = _DK // num_waves
    block_size = num_waves * 32
    elem_ty = fx.BFloat16

    @fx.struct
    class CoalShared:
        red: fx.Array[fx.Float32, num_waves * _DV, 16]
        kss: fx.Array[fx.Float32, num_waves, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _gdp_decode_kernel(
        Q: fx.Pointer,        # BF16 [M, KH, 64]
        K: fx.Pointer,        # BF16 [M, 3, KH, 64]
        V: fx.Pointer,        # BF16 [M, 3, VH, 32]
        A: fx.Pointer,        # BF16 [M, VH]
        B: fx.Pointer,        # BF16 [M, 3, VH]
        A_LOG: fx.Pointer,    # BF16 [VH]
        DT_BIAS: fx.Pointer,  # BF16 [VH]
        STATE: fx.Pointer,    # FP32 [VH, 64, 32] (in-place)
        OUT: fx.Pointer,      # BF16 [M, VH, 32]
        M: fx.Int32,
        KH: fx.Int32,
        VH: fx.Int32,
    ):
        vh = fx.block_idx.x
        tid = fx.thread_idx.x
        w = tid // fx.Int32(32)
        dv = tid % fx.Int32(32)

        if vh < VH:
            smem = fx.SharedAllocator().allocate(CoalShared).peek()
            red_p = smem.red.ptr
            kss_p = smem.kss.ptr
            groups = VH // KH
            kh = vh // groups
            neg_exp_a = fx.Float32(-1.0) * _fast_exp(A_LOG[vh].to(fx.Float32))
            dt_b = DT_BIAS[vh].to(fx.Float32)

            st_buf = fx.rocdl.make_buffer_tensor(fx.make_view(STATE, fx.make_layout(VH * _DK * _DV, 1)))
            st_base = vh * fx.Int32(_DK * _DV) + w * fx.Int32(k_iters * _DV) + dv
            s_init = [st_buf[st_base + fx.Int32(i * _DV)] for i in range_constexpr(k_iters)]

            def _token_step(t, st_raw):
                a_v = A[t * VH + vh].to(fx.Float32)
                decay = _fast_exp(neg_exp_a * _fast_softplus(a_v + dt_b))
                st_d = [fx.Float32(st_raw[i]) * decay for i in range_constexpr(k_iters)]

                for hs in range_constexpr(_M_STEPS):
                    k_base = ((t * fx.Int32(_M_STEPS) + fx.Int32(hs)) * KH + kh) * fx.Int32(_DK) + w * fx.Int32(k_iters)
                    k_raw = [K[k_base + fx.Int32(i)].to(fx.Float32) for i in range_constexpr(k_iters)]
                    kss = fx.Float32(0.0)
                    dot = fx.Float32(0.0)
                    for i in range_constexpr(k_iters):
                        kr = k_raw[i]
                        kss = kss + kr * kr
                        dot = dot + kr * st_d[i]
                    _scf_if_void(dv == fx.Int32(0), lambda: kss_p.__setitem__(w, kss))
                    red_p[w * fx.Int32(_DV) + dv] = dot
                    _wg_barrier()

                    kss_tot = fx.Float32(0.0)
                    dot_tot = fx.Float32(0.0)
                    for ww in range_constexpr(num_waves):
                        kss_tot = kss_tot + kss_p[fx.Int32(ww)]
                        dot_tot = dot_tot + red_p[fx.Int32(ww * _DV) + dv]
                    k_inv = fmath.rsqrt(kss_tot + fx.Float32(_L2_EPS))
                    v_val = V[((t * fx.Int32(_M_STEPS) + fx.Int32(hs)) * VH + vh) * fx.Int32(_DV) + dv].to(fx.Float32)
                    beta = _fast_sigmoid(B[(t * fx.Int32(_M_STEPS) + fx.Int32(hs)) * VH + vh].to(fx.Float32))
                    delta = beta * (v_val - dot_tot * k_inv) * k_inv
                    st_d = [st_d[i] + k_raw[i] * delta for i in range_constexpr(k_iters)]
                    _wg_barrier()

                q_base = (t * KH + kh) * fx.Int32(_DK) + w * fx.Int32(k_iters)
                qss = fx.Float32(0.0)
                ov = fx.Float32(0.0)
                for i in range_constexpr(k_iters):
                    qr = Q[q_base + fx.Int32(i)].to(fx.Float32)
                    qss = qss + qr * qr
                    ov = ov + qr * st_d[i]
                _scf_if_void(dv == fx.Int32(0), lambda: kss_p.__setitem__(w, qss))
                red_p[w * fx.Int32(_DV) + dv] = ov
                _wg_barrier()

                def _write_o():
                    qss_tot = fx.Float32(0.0)
                    o_tot = fx.Float32(0.0)
                    for ww in range_constexpr(num_waves):
                        qss_tot = qss_tot + kss_p[fx.Int32(ww)]
                        o_tot = o_tot + red_p[fx.Int32(ww * _DV) + dv]
                    q_inv = fmath.rsqrt(qss_tot + fx.Float32(_L2_EPS)) * fx.Float32(_INV_SQRT_DK)
                    OUT[(t * VH + vh) * fx.Int32(_DV) + dv] = (o_tot * q_inv).to(elem_ty)

                _scf_if_void(w == fx.Int32(0), _write_o)
                # Guard kss_p/red_p before warps 1..N-1 advance to token t+1.
                _wg_barrier()
                return st_d

            st_out = _scf_for_iter(fx.Int32(0), M, fx.Int32(1), s_init, _token_step)
            for i in range_constexpr(k_iters):
                st_buf[st_base + fx.Int32(i * _DV)] = fx.Float32(st_out[i])

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer,
        A: fx.Pointer, B: fx.Pointer, A_LOG: fx.Pointer, DT_BIAS: fx.Pointer,
        STATE: fx.Pointer, OUT: fx.Pointer,
        M: fx.Int32, KH: fx.Int32, VH: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _gdp_decode_kernel(Q, K, V, A, B, A_LOG, DT_BIAS, STATE, OUT, M, KH, VH).launch(
            grid=(fx.max(VH, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pb, pb, pb, pb, pb, pb, pf, pb,
            fx.Int32(1), fx.Int32(8), fx.Int32(96), fx.Stream(None),
        )

    return launch, sample_args


# ---------------------------------------------------------------------------
# 2. 3-stage L3-windowed parallel Chunkwise WY + BF16 WMMA prefill (M >= 16)
# ---------------------------------------------------------------------------

def make_dory2_gdp_wy_s0_launcher(dtype_str: str = "bf16", kk_bf16: int = 1):
    """Stage 0: grid=(n_chunks, KH), block=128 (85 VGPRs, 8 KB LDS, 0 spills).

    Computes L2-normed QN_WS (Stage 2 qa order), pre-transposed KN_WS (Stage 2 ka order),
    raw KK_WS (6 lower-tri 16x16 tiles), and raw QK_WS (3 tiles) once per KH head.
    """
    assert dtype_str == "bf16"
    assert kk_bf16 == 1
    block_size = 128
    elem_ty = fx.BFloat16

    @fx.struct
    class S0Shared:
        k_s: fx.Array[elem_ty, _BT * _DK, 16]   # 6144 B
        q_s: fx.Array[elem_ty, _BC * _DK, 16]   # 2048 B

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _k0(
        Q: fx.Pointer, K: fx.Pointer,
        QN_WS: fx.Pointer, KN_WS: fx.Pointer, KK_WS: fx.Pointer, QK_WS: fx.Pointer,
        M_OFF: fx.Int32, M_WIN: fx.Int32, M_TOT: fx.Int32, KH: fx.Int32,
    ):
        c_idx = fx.block_idx.x
        kh = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        n_chunks = (M_WIN + fx.Int32(_BC - 1)) // fx.Int32(_BC)
        t0 = M_OFF + c_idx * fx.Int32(_BC)

        if c_idx < n_chunks and kh < KH and t0 < M_TOT:
            smem = fx.SharedAllocator().allocate(S0Shared).peek()
            k_p = smem.k_s.ptr
            q_p = smem.q_s.ptr
            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            q_lds = fx.logical_divide(fx.make_view(q_p, fx.make_layout(_BC * _DK, 1)), fx.make_layout(8, 1))
            k_lds = fx.logical_divide(fx.make_view(k_p, fx.make_layout(_BT * _DK, 1)), fx.make_layout(8, 1))

            q_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(Q, fx.make_layout(M_TOT * KH * _DK, 1))), fx.make_layout(8, 1))
            k_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(K, fx.make_layout(M_TOT * _M_STEPS * KH * _DK, 1))), fx.make_layout(8, 1))
            qn_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(QN_WS, fx.make_layout(n_chunks * KH * _BC * _DK, 1))), fx.make_layout(8, 1))
            kn_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(KN_WS, fx.make_layout(n_chunks * KH * _BT * _DK, 1))), fx.make_layout(8, 1))
            kk_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(KK_WS, fx.make_layout(n_chunks * KH * 6 * 256, 1))), fx.make_layout(8, 1))
            qk_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(QK_WS, fx.make_layout(n_chunks * KH * 3 * 256, 1))), fx.make_layout(8, 1))

            valid_t = fx.min(M_TOT - t0, fx.Int32(_BC))
            valid_p = valid_t * fx.Int32(_M_STEPS)
            ckh = c_idx * KH + kh
            zero_f = fx.Float32(0.0)
            z_f8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            z_b8 = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)

            q_row = tid // fx.Int32(8)
            q_c8 = tid % fx.Int32(8)
            qv_ok = q_row < valid_t
            qv = z_b8
            if qv_ok:
                qv = _lv8_bf16(g_atom, q_g, ((t0 + q_row) * KH + kh) * fx.Int32(8) + q_c8)
            qf = qv.to(fx.Float32)
            qss = zero_f
            for e in range_constexpr(8):
                qss = qss + qf[e] * qf[e]
            qinv = fmath.rsqrt(_reduce_row8_f32(qss) + fx.Float32(_L2_EPS)) * fx.Float32(_INV_SQRT_DK)
            _sv8_bf16(
                uni128,
                fx.Vector.from_elements([qv_ok.select(qf[e] * qinv, zero_f) for e in range_constexpr(8)], fx.Float32).to(elem_ty),
                q_lds,
                tid,
            )

            for ps in range_constexpr(3):
                p_row = fx.Int32(ps * 16) + q_row
                kv_ok = p_row < valid_p
                kv = z_b8
                if kv_ok:
                    ti = p_row // fx.Int32(_M_STEPS)
                    si = p_row - ti * fx.Int32(_M_STEPS)
                    kv = _lv8_bf16(g_atom, k_g, (((t0 + ti) * fx.Int32(_M_STEPS) + si) * KH + kh) * fx.Int32(8) + q_c8)
                kf = kv.to(fx.Float32)
                kss = zero_f
                for e in range_constexpr(8):
                    kss = kss + kf[e] * kf[e]
                kinv = fmath.rsqrt(_reduce_row8_f32(kss) + fx.Float32(_L2_EPS))
                _sv8_bf16(
                    uni128,
                    fx.Vector.from_elements([kv_ok.select(kf[e] * kinv, zero_f) for e in range_constexpr(8)], fx.Float32).to(elem_ty),
                    k_lds,
                    fx.Int32(ps * 128) + tid,
                )
            _wg_barrier()

            def _sqn():
                for kk in range_constexpr(4):
                    _sv8_bf16(
                        g_atom,
                        _lv8_bf16(uni128, q_lds, lw * fx.Int32(8) + fx.Int32(kk * 2) + lg),
                        qn_g,
                        ckh * fx.Int32(128) + fx.Int32(kk * 32) + lane,
                    )
            _scf_if_void(warp == fx.Int32(0), _sqn)

            dk_b = warp * fx.Int32(16) + lw
            for bj in range_constexpr(3):
                kv_t = fx.Vector.from_elements(
                    [k_p[(fx.Int32(bj * 16) + lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_DK) + dk_b] for e in range_constexpr(8)],
                    elem_ty,
                )
                _sv8_bf16(g_atom, kv_t, kn_g, ((ckh * fx.Int32(4) + warp) * fx.Int32(3) + fx.Int32(bj)) * fx.Int32(32) + lane)

            def _skk(bi: int, bj: int, sl: int):
                acc = z_f8
                for kk in range_constexpr(4):
                    ka = _lv8_bf16(uni128, k_lds, (fx.Int32(bi * 16) + lw) * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                    kb = _lv8_bf16(uni128, k_lds, (fx.Int32(bj * 16) + lw) * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                    acc = _wmma_bf16(ka, kb, acc)
                _sv8_bf16(g_atom, acc.to(elem_ty), kk_g, (ckh * fx.Int32(6) + fx.Int32(sl)) * fx.Int32(32) + lane)

            def _sqk():
                for bj in range_constexpr(3):
                    acc = z_f8
                    for kk in range_constexpr(4):
                        qa = _lv8_bf16(uni128, q_lds, lw * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                        kb = _lv8_bf16(uni128, k_lds, (fx.Int32(bj * 16) + lw) * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                        acc = _wmma_bf16(qa, kb, acc)
                    _sv8_bf16(g_atom, acc.to(elem_ty), qk_g, (ckh * fx.Int32(3) + fx.Int32(bj)) * fx.Int32(32) + lane)

            def _w3():
                _skk(1, 0, 3)
                _skk(2, 0, 4)
                _skk(2, 1, 5)
                _sqk()

            _scf_if_void(warp == fx.Int32(0), lambda: _skk(0, 0, 0))
            _scf_if_void(warp == fx.Int32(1), lambda: _skk(1, 1, 1))
            _scf_if_void(warp == fx.Int32(2), lambda: _skk(2, 2, 2))
            _scf_if_void(warp == fx.Int32(3), _w3)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer,
        QN_WS: fx.Pointer, KN_WS: fx.Pointer, KK_WS: fx.Pointer, QK_WS: fx.Pointer,
        M_OFF: fx.Int32, M_WIN: fx.Int32, M_TOT: fx.Int32, KH: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        n_c = (M_WIN + fx.Int32(_BC - 1)) // fx.Int32(_BC)
        _k0(Q, K, QN_WS, KN_WS, KK_WS, QK_WS, M_OFF, M_WIN, M_TOT, KH).launch(
            grid=(fx.max(n_c, fx.Int32(1)), fx.max(KH, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        return (pb, pb, pb, pb, pb, pb, fx.Int32(0), fx.Int32(512), fx.Int32(1024), fx.Int32(8), fx.Stream(None))

    return launch, sample_args


def make_dory2_gdp_wy_s1_launcher(dtype_str: str = "bf16", st_cm: int = 0, pre_qk: int = 1, fuse_b2: int = 1):
    """Stage 1: grid=(n_chunks, VH), block=128 (85 VGPRs, 19.5 KB LDS, 0 spills).

    Builds per-(chunk, vh) Chunkwise WY factors W_WS, U_WS, A_WS, G_WS in Stage 2's exact
    128-bit WMMA fragment order. Uses exact FP32 forward-substitution inversion on diagonal
    16x16 blocks of T=(I+L)^-1 and BF16 WMMA on off-diagonal blocks.
    """
    assert dtype_str == "bf16"
    block_size = 128
    elem_ty = fx.BFloat16

    @fx.struct
    class S1Shared:
        t_s: fx.Array[fx.Float32, _BT * _BT, 16]    # 9216 B (L -> T FP32, reused as w_tmp!)
        tb_s: fx.Array[elem_ty, _BT * _BT, 16]      # 4608 B (T BF16 row-major [48, 48])
        vt_s: fx.Array[elem_ty, _DV * _BT, 16]      # 3072 B ((beta*V)^T [32, 48])
        m_s: fx.Array[elem_ty, 3 * 256, 16]         # 1536 B (A_s / M10, M21, M20)
        g_tok: fx.Array[fx.Float32, _BC, 16]        #   64 B
        eg_pos: fx.Array[fx.Float32, _BC, 16]       #   64 B
        beta_s: fx.Array[fx.Float32, _BT, 16]       #  192 B
        b_eg: fx.Array[fx.Float32, _BT, 16]         #  192 B
        edec: fx.Array[fx.Float32, _BC * _BC, 16]   # 1024 B
        # Total = 19,968 B

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _k1(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer,
        A: fx.Pointer, B: fx.Pointer, A_LOG: fx.Pointer, DT_BIAS: fx.Pointer,
        W_WS: fx.Pointer, U_WS: fx.Pointer, A_WS: fx.Pointer, G_WS: fx.Pointer,
        QN_WS: fx.Pointer, KN_WS: fx.Pointer, KK_WS: fx.Pointer, QK_WS: fx.Pointer,
        M_OFF: fx.Int32, M_WIN: fx.Int32, M_TOT: fx.Int32,
        KH: fx.Int32, VH: fx.Int32,
    ):
        del Q, K, QN_WS
        c_idx = fx.block_idx.x
        vh = fx.block_idx.y
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        n_chunks = (M_WIN + fx.Int32(_BC - 1)) // fx.Int32(_BC)
        t0 = M_OFF + c_idx * fx.Int32(_BC)

        if c_idx < n_chunks and vh < VH and t0 < M_TOT:
            smem = fx.SharedAllocator().allocate(S1Shared).peek()
            t_p = smem.t_s.ptr
            tb_p = smem.tb_s.ptr
            vt_p = smem.vt_s.ptr
            m_p = smem.m_s.ptr
            g_p = smem.g_tok.ptr
            eg_p = smem.eg_pos.ptr
            b_p = smem.beta_s.ptr
            beg_p = smem.b_eg.ptr
            ed_p = smem.edec.ptr

            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), 16)
            g_st_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(st_cm), 16)
            tb_lds = fx.logical_divide(fx.make_view(tb_p, fx.make_layout(_BT * _BT, 1)), fx.make_layout(8, 1))
            vt_lds = fx.logical_divide(fx.make_view(vt_p, fx.make_layout(_DV * _BT, 1)), fx.make_layout(8, 1))
            m_lds = fx.logical_divide(fx.make_view(m_p, fx.make_layout(3 * 256, 1)), fx.make_layout(8, 1))

            v_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(V, fx.make_layout(M_TOT * _M_STEPS * VH * _DV, 1))), fx.make_layout(8, 1))
            w_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W_WS, fx.make_layout(n_chunks * VH * _BT * _DK, 1))), fx.make_layout(8, 1))
            u_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(U_WS, fx.make_layout(n_chunks * VH * _BT * _DV, 1))), fx.make_layout(8, 1))
            a_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(A_WS, fx.make_layout(n_chunks * VH * _BC * _BT, 1))), fx.make_layout(8, 1))
            kn_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(KN_WS, fx.make_layout(n_chunks * KH * _BT * _DK, 1))), fx.make_layout(8, 1))
            kk_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(KK_WS, fx.make_layout(n_chunks * KH * 6 * 256, 1))), fx.make_layout(8, 1))
            qk_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(QK_WS, fx.make_layout(n_chunks * KH * 3 * 256, 1))), fx.make_layout(8, 1))

            valid_t = fx.min(M_TOT - t0, fx.Int32(_BC))
            valid_p = valid_t * fx.Int32(_M_STEPS)
            groups = VH // KH
            kh = vh // groups
            cvh = c_idx * VH + vh
            ckh = c_idx * KH + kh
            zero_f = fx.Float32(0.0)
            z_f8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32)
            z_b8 = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
            neg_exp_a = fx.Float32(-1.0) * _fast_exp(A_LOG[vh].to(fx.Float32))
            dt_b = DT_BIAS[vh].to(fx.Float32)

            # Warp 0: parallel G_tok inclusive scan across lanes 0..15.
            g_ws_off = cvh * fx.Int32(_BC)
            def _cg_par():
                tv = lane < valid_t
                av = tv.select(A[(t0 + fx.min(lane, valid_t - fx.Int32(1))) * VH + vh].to(fx.Float32), zero_f)
                gs = _inclusive_scan16_f32(tv.select(neg_exp_a * _fast_softplus(av + dt_b), zero_f))
                def _st():
                    g_p[lane] = gs
                    eg_p[lane] = _fast_exp(gs)
                    G_WS[g_ws_off + lane] = gs
                _scf_if_void(lane < fx.Int32(_BC), _st)
            _scf_if_void(warp == fx.Int32(0), _cg_par)

            # Warps 1..2: beta[0..47].
            def _cb():
                pi = tid - fx.Int32(32)
                ti = pi // fx.Int32(_M_STEPS)
                si = pi - ti * fx.Int32(_M_STEPS)
                pv = pi < valid_p
                br = pv.select(B[((t0 + ti) * fx.Int32(_M_STEPS) + si) * VH + vh].to(fx.Float32), zero_f)
                b_p[pi] = pv.select(_fast_sigmoid(br), zero_f)
            _scf_if_void((tid >= fx.Int32(32)) & (tid < fx.Int32(32 + _BT)), _cb)

            # Preload V and KK_WS before Barrier 1 for full memory-level parallelism.
            vr = tid // fx.Int32(4)
            vc8 = tid % fx.Int32(4)
            ti0 = vr // fx.Int32(_M_STEPS)
            si0 = vr - ti0 * fx.Int32(_M_STEPS)
            vv0 = z_b8
            if vr < valid_p:
                vv0 = _lv8_bf16(g_atom, v_g, (((t0 + ti0) * fx.Int32(_M_STEPS) + si0) * VH + vh) * fx.Int32(4) + vc8)
            pr1 = fx.Int32(32) + vr
            vv1 = z_b8
            if pr1 < valid_p:
                ti1 = pr1 // fx.Int32(_M_STEPS)
                si1 = pr1 - ti1 * fx.Int32(_M_STEPS)
                vv1 = _lv8_bf16(g_atom, v_g, (((t0 + ti1) * fx.Int32(_M_STEPS) + si1) * VH + vh) * fx.Int32(4) + vc8)
            kk_pre0 = _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.min(warp, fx.Int32(3))) * fx.Int32(32) + lane)
            kk_pre1 = _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.Int32(4)) * fx.Int32(32) + lane) if pre_qk else z_b8
            kk_pre2 = _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.Int32(5)) * fx.Int32(32) + lane) if pre_qk else z_b8

            _wg_barrier()

            # Overlap edec + b_eg + vt_s writes (+ L when fuse_b2=1) before Barrier 2.
            for ep in range_constexpr(2):
                ti_p = fx.Int32(ep * 8) + (tid // fx.Int32(16))
                tj_p = tid % fx.Int32(16)
                gd = (ti_p >= tj_p).select(g_p[ti_p] - g_p[tj_p], zero_f)
                ed_p[ti_p * fx.Int32(_BC) + tj_p] = (ti_p >= tj_p).select(_fast_exp(gd), zero_f)
            _scf_if_void(tid < fx.Int32(_BT), lambda: beg_p.__setitem__(tid, b_p[tid] * eg_p[tid // fx.Int32(_M_STEPS)]))

            bv0 = b_p[vr]
            v0f = vv0.to(fx.Float32)
            for e in range_constexpr(8):
                vt_p[(vc8 * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_BT) + vr] = (v0f[e] * bv0).to(elem_ty)
            def _vp1s():
                bv1 = b_p[pr1]
                v1f = vv1.to(fx.Float32)
                for e in range_constexpr(8):
                    vt_p[(vc8 * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_BT) + pr1] = (v1f[e] * bv1).to(elem_ty)
            _scf_if_void(tid < fx.Int32(64), _vp1s)

            if fuse_b2:
                def _kk_reg(bi: int, bj: int, acc_v, strict: bool):
                    acc = acc_v.to(fx.Float32)
                    cj = fx.Int32(bj * 16) + lw
                    gj = g_p[cj // fx.Int32(_M_STEPS)]
                    for e in range_constexpr(8):
                        rp = fx.Int32(bi * 16) + lg * fx.Int32(8) + fx.Int32(e)
                        gp = g_p[rp // fx.Int32(_M_STEPS)]
                        raw = acc[e] * b_p[rp] * _fast_exp((rp >= cj).select(gp - gj, zero_f))
                        t_p[rp * fx.Int32(_BT) + cj] = ((rp > cj).select(raw, zero_f) if strict else raw)
                def _kk3_reg():
                    _kk_reg(1, 0, kk_pre0, False)
                    _kk_reg(2, 0, kk_pre1 if pre_qk else _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.Int32(4)) * fx.Int32(32) + lane), False)
                    _kk_reg(2, 1, kk_pre2 if pre_qk else _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.Int32(5)) * fx.Int32(32) + lane), False)
                _scf_if_void(warp == fx.Int32(0), lambda: _kk_reg(0, 0, kk_pre0, True))
                _scf_if_void(warp == fx.Int32(1), lambda: _kk_reg(1, 1, kk_pre0, True))
                _scf_if_void(warp == fx.Int32(2), lambda: _kk_reg(2, 2, kk_pre0, True))
                _scf_if_void(warp == fx.Int32(3), _kk3_reg)
            else:
                _wg_barrier()
                def _kk_s0(bi: int, bj: int, acc_v, strict: bool):
                    acc = acc_v.to(fx.Float32)
                    cj = fx.Int32(bj * 16) + lw
                    tj = cj // fx.Int32(_M_STEPS)
                    for e in range_constexpr(8):
                        rp = fx.Int32(bi * 16) + lg * fx.Int32(8) + fx.Int32(e)
                        raw = acc[e] * b_p[rp] * ed_p[(rp // fx.Int32(_M_STEPS)) * fx.Int32(_BC) + tj]
                        t_p[rp * fx.Int32(_BT) + cj] = ((rp > cj).select(raw, zero_f) if strict else raw)
                def _kk3():
                    _kk_s0(1, 0, kk_pre0, False)
                    _kk_s0(2, 0, kk_pre1 if pre_qk else _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.Int32(4)) * fx.Int32(32) + lane), False)
                    _kk_s0(2, 1, kk_pre2 if pre_qk else _lv8_bf16(g_atom, kk_g, (ckh * fx.Int32(6) + fx.Int32(5)) * fx.Int32(32) + lane), False)
                _scf_if_void(warp == fx.Int32(0), lambda: _kk_s0(0, 0, kk_pre0, True))
                _scf_if_void(warp == fx.Int32(1), lambda: _kk_s0(1, 1, kk_pre0, True))
                _scf_if_void(warp == fx.Int32(2), lambda: _kk_s0(2, 2, kk_pre0, True))
                _scf_if_void(warp == fx.Int32(3), _kk3)
            _wg_barrier()

            # Exact FP32 diagonal 16x16 forward-substitution inversion + A_WS from QK_WS.
            def _inv_diag(bi: int):
                def _b():
                    j = lw
                    bo = fx.Int32(bi * 16)
                    t_col = [(fx.Int32(r) == j).select(fx.Float32(1.0), zero_f) for r in range_constexpr(16)]
                    for r in range_constexpr(1, 16):
                        rp = t_p + (bo + fx.Int32(r)) * fx.Int32(_BT) + bo
                        acc = zero_f
                        for mi in range_constexpr(r):
                            acc = acc - rp[fx.Int32(mi)] * t_col[mi]
                        t_col[r] = (j < fx.Int32(r)).select(acc, t_col[r])
                    for r in range_constexpr(16):
                        t_p[(bo + fx.Int32(r)) * fx.Int32(_BT) + bo + j] = t_col[r]
                _scf_if_void(lg == fx.Int32(0), _b)

            def _attn_s0():
                for bj in range_constexpr(3):
                    acc = _lv8_bf16(g_atom, qk_g, (ckh * fx.Int32(3) + fx.Int32(bj)) * fx.Int32(32) + lane).to(fx.Float32)
                    cj = fx.Int32(bj * 16) + lw
                    tj = cj // fx.Int32(_M_STEPS)
                    m_bo = fx.Int32(bj * 256)
                    for e in range_constexpr(8):
                        rt = lg * fx.Int32(8) + fx.Int32(e)
                        mxj = rt * fx.Int32(_M_STEPS) + fx.Int32(_M_STEPS - 1)
                        m_p[m_bo + rt * fx.Int32(16) + lw] = (cj <= mxj).select(acc[e] * ed_p[rt * fx.Int32(_BC) + tj], zero_f).to(elem_ty)

            _scf_if_void(warp == fx.Int32(0), lambda: _inv_diag(0))
            _scf_if_void(warp == fx.Int32(1), lambda: _inv_diag(1))
            _scf_if_void(warp == fx.Int32(2), lambda: _inv_diag(2))
            _scf_if_void(warp == fx.Int32(3), _attn_s0)
            _wg_barrier()

            _scf_if_void(
                warp < fx.Int32(3),
                lambda: _sv8_bf16(
                    g_st_atom,
                    _lv8_bf16(uni128, m_lds, warp * fx.Int32(32) + lw * fx.Int32(2) + lg),
                    a_g,
                    (cvh * fx.Int32(3) + warp) * fx.Int32(32) + lane,
                ),
            )
            _wg_barrier()

            # Off-diagonal blocks of T = (I + L)^-1 (strict ordering prevents T_21/A_21 race).
            def _tr(bi: int, bj: int):
                ro = (fx.Int32(bi * 16) + lw) * fx.Int32(_BT) + fx.Int32(bj * 16) + lg * fx.Int32(8)
                return fx.Vector.from_elements([t_p[ro + fx.Int32(e)] for e in range_constexpr(8)], fx.Float32).to(elem_ty)
            def _tc(bi: int, bj: int):
                co = fx.Int32(bj * 16) + lw
                return fx.Vector.from_elements([t_p[(fx.Int32(bi * 16) + lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_BT) + co] for e in range_constexpr(8)], fx.Float32).to(elem_ty)
            def _sm(acc, sl: int):
                bo = fx.Int32(sl * 256)
                for e in range_constexpr(8):
                    m_p[bo + (lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw] = acc[e].to(elem_ty)
            def _lm(sl: int):
                bo = fx.Int32(sl * 256)
                return fx.Vector.from_elements([m_p[bo + (lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw] for e in range_constexpr(8)], elem_ty)

            _scf_if_void(warp == fx.Int32(0), lambda: _sm(_wmma_bf16(_tr(1, 0), _tc(0, 0), z_f8), 0))
            _scf_if_void(warp == fx.Int32(1), lambda: _sm(_wmma_bf16(_tr(2, 1), _tc(1, 1), z_f8), 1))
            _scf_if_void(warp == fx.Int32(2), lambda: _sm(_wmma_bf16(_tr(2, 0), _tc(0, 0), z_f8), 2))
            _wg_barrier()
            def _t10():
                r = _wmma_bf16(_tr(1, 1), _lm(0), z_f8)
                for e in range_constexpr(8):
                    t_p[(fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_BT) + lw] = zero_f - r[e]
            _scf_if_void(warp == fx.Int32(0), _t10)
            _wg_barrier()
            def _s20():
                mf = fx.Vector.from_elements(
                    [m_p[fx.Int32(512) + (lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw].to(fx.Float32) for e in range_constexpr(8)],
                    fx.Float32,
                )
                _sm(_wmma_bf16(_tr(2, 1), _tc(1, 0), mf), 0)
            _scf_if_void(warp == fx.Int32(0), _s20)
            _wg_barrier()
            def _t21():
                r = _wmma_bf16(_tr(2, 2), _lm(1), z_f8)
                for e in range_constexpr(8):
                    t_p[(fx.Int32(32) + lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_BT) + fx.Int32(16) + lw] = zero_f - r[e]
            def _t20():
                r = _wmma_bf16(_tr(2, 2), _lm(0), z_f8)
                for e in range_constexpr(8):
                    t_p[(fx.Int32(32) + lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_BT) + lw] = zero_f - r[e]
            _scf_if_void(warp == fx.Int32(1), _t21)
            _scf_if_void(warp == fx.Int32(0), _t20)
            _wg_barrier()

            # One-shot FP32 -> BF16 conversion of T into tb_s for 128-bit LDS reads in U and W.
            for ps in range_constexpr(2):
                idx8 = fx.Int32(ps * 128) + tid
                tv = fx.Vector.from_elements([t_p[idx8 * fx.Int32(8) + fx.Int32(e)] for e in range_constexpr(8)], fx.Float32).to(elem_ty)
                _sv8_bf16(uni128, tv, tb_lds, idx8)
            def _tb_tail():
                idx8 = fx.Int32(256) + tid
                tv = fx.Vector.from_elements([t_p[idx8 * fx.Int32(8) + fx.Int32(e)] for e in range_constexpr(8)], fx.Float32).to(elem_ty)
                _sv8_bf16(uni128, tv, tb_lds, idx8)
            _scf_if_void(tid < fx.Int32(32), _tb_tail)
            _wg_barrier()

            # Write U_WS directly in Stage 2's 128b fragment order (100% ds_load_b128).
            def _write_u():
                bi_u = warp
                for nv in range_constexpr(2):
                    acc = z_f8
                    for bj in range_constexpr(3):
                        if fx.Int32(bj) <= bi_u:
                            ta = _lv8_bf16(uni128, tb_lds, (bi_u * fx.Int32(16) + lw) * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                            vb = _lv8_bf16(uni128, vt_lds, (fx.Int32(nv * 16) + lw) * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                            acc = _wmma_bf16(ta, vb, acc)
                    _sv8_bf16(g_st_atom, acc.to(elem_ty), u_g, ((cvh * fx.Int32(3) + bi_u) * fx.Int32(2) + fx.Int32(nv)) * fx.Int32(32) + lane)
            _scf_if_void(warp < fx.Int32(3), _write_u)

            # Write W_WS via t_s (reused as FP32 transpose buffer) in Stage 2's exact wa order.
            col_dk = warp * fx.Int32(16) + lw
            beg_v = [
                fx.Vector.from_elements([beg_p[fx.Int32(bj * 16) + lg * fx.Int32(8) + fx.Int32(e)] for e in range_constexpr(8)], fx.Float32)
                for bj in range_constexpr(3)
            ]
            kb_s = [
                fx.Vector.from_elements(
                    [_lv8_bf16(g_atom, kn_g, ((ckh * fx.Int32(4) + warp) * fx.Int32(3) + fx.Int32(bj)) * fx.Int32(32) + lane).to(fx.Float32)[e] * beg_v[bj][e]
                     for e in range_constexpr(8)],
                    fx.Float32,
                ).to(elem_ty)
                for bj in range_constexpr(3)
            ]
            for bi in range_constexpr(2):
                acc = z_f8
                for bj in range_constexpr(bi + 1):
                    ta = _lv8_bf16(uni128, tb_lds, (fx.Int32(bi * 16) + lw) * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                    acc = _wmma_bf16(ta, kb_s[bj], acc)
                bo = fx.Int32(bi * 1024)
                for e in range_constexpr(8):
                    t_p[bo + (lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_DK) + col_dk] = acc[e]
            _wg_barrier()
            for bi in range_constexpr(2):
                bo = fx.Int32(bi * 1024)
                wv = fx.Vector.from_elements(
                    [t_p[bo + lw * fx.Int32(_DK) + warp * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)] for e in range_constexpr(8)],
                    fx.Float32,
                ).to(elem_ty)
                _sv8_bf16(g_st_atom, wv, w_g, ((cvh * fx.Int32(3) + fx.Int32(bi)) * fx.Int32(4) + warp) * fx.Int32(32) + lane)
            _wg_barrier()

            acc2 = z_f8
            for bj in range_constexpr(3):
                ta = _lv8_bf16(uni128, tb_lds, (fx.Int32(32) + lw) * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                acc2 = _wmma_bf16(ta, kb_s[bj], acc2)
            for e in range_constexpr(8):
                t_p[(lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(_DK) + col_dk] = acc2[e]
            _wg_barrier()
            wv2 = fx.Vector.from_elements(
                [t_p[lw * fx.Int32(_DK) + warp * fx.Int32(16) + lg * fx.Int32(8) + fx.Int32(e)] for e in range_constexpr(8)],
                fx.Float32,
            ).to(elem_ty)
            _sv8_bf16(g_st_atom, wv2, w_g, ((cvh * fx.Int32(3) + fx.Int32(2)) * fx.Int32(4) + warp) * fx.Int32(32) + lane)

    @flyc.jit
    def launch(
        Q: fx.Pointer, K: fx.Pointer, V: fx.Pointer, A: fx.Pointer, B: fx.Pointer,
        A_LOG: fx.Pointer, DT_BIAS: fx.Pointer,
        W_WS: fx.Pointer, U_WS: fx.Pointer, A_WS: fx.Pointer, G_WS: fx.Pointer,
        QN_WS: fx.Pointer, KN_WS: fx.Pointer, KK_WS: fx.Pointer, QK_WS: fx.Pointer,
        M_OFF: fx.Int32, M_WIN: fx.Int32, M_TOT: fx.Int32, KH: fx.Int32, VH: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        n_c = (M_WIN + fx.Int32(_BC - 1)) // fx.Int32(_BC)
        _k1(Q, K, V, A, B, A_LOG, DT_BIAS, W_WS, U_WS, A_WS, G_WS, QN_WS, KN_WS, KK_WS, QK_WS,
            M_OFF, M_WIN, M_TOT, KH, VH).launch(
            grid=(fx.max(n_c, fx.Int32(1)), fx.max(VH, fx.Int32(1)), 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pb, pb, pb, pb, pb, pb, pb, pb, pb, pf, pb, pb, pb, pb,
            fx.Int32(0), fx.Int32(512), fx.Int32(1024), fx.Int32(8), fx.Int32(96), fx.Stream(None),
        )

    return launch, sample_args


def make_dory2_gdp_wy_s2_launcher(dtype_str: str = "bf16", ld_cm: int = 0):
    """Stage 2: grid=(VH, 1), block=128 (175 VGPRs, 9.1 KB LDS, 0 spills).

    Single-CTA-per-head (dv_split=1) pure WMMA chunk scan across the window.
    Reads W_WS, A_WS, QN_WS, KN_WS, G_WS exactly once per head directly into registers
    via BufferCopy128b; prefetches KN_WS before Barrier 1; keeps S[64, 32] in FP32 VGPRs.
    """
    assert dtype_str == "bf16"
    block_size = 128
    elem_ty = fx.BFloat16

    @fx.struct
    class S2Shared:
        ut0: fx.Array[elem_ty, 16 * _BT, 16]      # 1536 B
        ut1: fx.Array[elem_ty, 16 * _BT, 16]      # 1536 B
        st0: fx.Array[elem_ty, 16 * _DK, 16]      # 2048 B
        st1: fx.Array[elem_ty, 16 * _DK, 16]      # 2048 B
        qt0: fx.Array[fx.Float32, 16 * 16, 16]    # 1024 B
        qt1: fx.Array[fx.Float32, 16 * 16, 16]    # 1024 B
        eg_p: fx.Array[fx.Float32, _BC, 16]       #   64 B
        ek_p: fx.Array[fx.Float32, _BC, 16]       #   64 B
        # Total = 9,344 B

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def _k2(
        W_WS: fx.Pointer, U_WS: fx.Pointer, A_WS: fx.Pointer, G_WS: fx.Pointer,
        QN_WS: fx.Pointer, KN_WS: fx.Pointer, STATE: fx.Pointer, OUT: fx.Pointer,
        M_OFF: fx.Int32, M_WIN: fx.Int32, M_TOT: fx.Int32, KH: fx.Int32, VH: fx.Int32,
    ):
        vh = fx.block_idx.x
        tid = fx.thread_idx.x
        warp = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        lg = lane // fx.Int32(16)
        lw = lane % fx.Int32(16)
        n_chunks = (M_WIN + fx.Int32(_BC - 1)) // fx.Int32(_BC)

        if vh < VH:
            smem = fx.SharedAllocator().allocate(S2Shared).peek()
            ut0_p = smem.ut0.ptr
            ut1_p = smem.ut1.ptr
            st0_p = smem.st0.ptr
            st1_p = smem.st1.ptr
            qt0_p = smem.qt0.ptr
            qt1_p = smem.qt1.ptr
            eg_p = smem.eg_p.ptr
            ek_p = smem.ek_p.ptr

            uni128 = fx.make_copy_atom(fx.UniversalCopy128b(), elem_ty)
            g_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(ld_cm), 16)
            ut0_l = fx.logical_divide(fx.make_view(ut0_p, fx.make_layout(16 * _BT, 1)), fx.make_layout(8, 1))
            ut1_l = fx.logical_divide(fx.make_view(ut1_p, fx.make_layout(16 * _BT, 1)), fx.make_layout(8, 1))
            st0_l = fx.logical_divide(fx.make_view(st0_p, fx.make_layout(16 * _DK, 1)), fx.make_layout(8, 1))
            st1_l = fx.logical_divide(fx.make_view(st1_p, fx.make_layout(16 * _DK, 1)), fx.make_layout(8, 1))

            w_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(W_WS, fx.make_layout(n_chunks * VH * _BT * _DK, 1))), fx.make_layout(8, 1))
            u_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(U_WS, fx.make_layout(n_chunks * VH * _BT * _DV, 1))), fx.make_layout(8, 1))
            a_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(A_WS, fx.make_layout(n_chunks * VH * _BC * _BT, 1))), fx.make_layout(8, 1))
            qn_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(QN_WS, fx.make_layout(n_chunks * KH * _BC * _DK, 1))), fx.make_layout(8, 1))
            kn_g = fx.logical_divide(fx.rocdl.make_buffer_tensor(fx.make_view(KN_WS, fx.make_layout(n_chunks * KH * _BT * _DK, 1))), fx.make_layout(8, 1))

            groups = VH // KH
            kh = vh // groups
            st_base = vh * fx.Int32(_DK * _DV)
            dk_w_base = warp * fx.Int32(16) + lg * fx.Int32(8)
            s0_i = fx.Vector.from_elements([STATE[st_base + (dk_w_base + fx.Int32(e)) * fx.Int32(_DV) + lw] for e in range_constexpr(8)], fx.Float32)
            s1_i = fx.Vector.from_elements([STATE[st_base + (dk_w_base + fx.Int32(e)) * fx.Int32(_DV) + fx.Int32(16) + lw] for e in range_constexpr(8)], fx.Float32)
            _sv8_bf16(uni128, s0_i.to(elem_ty), st0_l, lw * fx.Int32(8) + warp * fx.Int32(2) + lg)
            _sv8_bf16(uni128, s1_i.to(elem_ty), st1_l, lw * fx.Int32(8) + warp * fx.Int32(2) + lg)
            _wg_barrier()

            zero_f = fx.Float32(0.0)
            z_f8 = fx.Vector.from_elements([zero_f] * 8, fx.Float32)

            def _chunk(ci, s_raw):
                s0 = fx.Vector(s_raw[0])
                s1 = fx.Vector(s_raw[1])
                t0 = M_OFF + ci * fx.Int32(_BC)
                valid_t = fx.min(M_TOT - t0, fx.Int32(_BC))
                cvh = ci * VH + vh
                ckh = ci * KH + kh

                def _lg():
                    ge = G_WS[cvh * fx.Int32(_BC) + fx.Int32(15)]
                    gv = G_WS[cvh * fx.Int32(_BC) + tid]
                    eg_p[tid] = _fast_exp(gv)
                    ek_p[tid] = _fast_exp(ge - gv)
                _scf_if_void(tid < fx.Int32(_BC), _lg)

                kn_pre = [
                    _lv8_bf16(g_atom, kn_g, ((ckh * fx.Int32(4) + warp) * fx.Int32(3) + fx.Int32(bj)) * fx.Int32(32) + lane)
                    for bj in range_constexpr(3)
                ]

                def _unew_fn():
                    bi = warp
                    uv0 = _lv8_bf16(g_atom, u_g, ((cvh * fx.Int32(3) + bi) * fx.Int32(2)) * fx.Int32(32) + lane).to(fx.Float32)
                    uv1 = _lv8_bf16(g_atom, u_g, ((cvh * fx.Int32(3) + bi) * fx.Int32(2) + fx.Int32(1)) * fx.Int32(32) + lane).to(fx.Float32)
                    ws0 = z_f8
                    ws1 = z_f8
                    for kk in range_constexpr(4):
                        wa = _lv8_bf16(g_atom, w_g, ((cvh * fx.Int32(3) + bi) * fx.Int32(4) + fx.Int32(kk)) * fx.Int32(32) + lane)
                        sb0 = _lv8_bf16(uni128, st0_l, lw * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                        sb1 = _lv8_bf16(uni128, st1_l, lw * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                        ws0 = _wmma_bf16(wa, sb0, ws0)
                        ws1 = _wmma_bf16(wa, sb1, ws1)
                    _sv8_bf16(uni128, fx.Vector.from_elements([uv0[e] - ws0[e] for e in range_constexpr(8)], fx.Float32).to(elem_ty), ut0_l, lw * fx.Int32(6) + bi * fx.Int32(2) + lg)
                    _sv8_bf16(uni128, fx.Vector.from_elements([uv1[e] - ws1[e] for e in range_constexpr(8)], fx.Float32).to(elem_ty), ut1_l, lw * fx.Int32(6) + bi * fx.Int32(2) + lg)

                def _qs_fn():
                    o0 = z_f8
                    o1 = z_f8
                    for kk in range_constexpr(4):
                        qa = _lv8_bf16(g_atom, qn_g, ckh * fx.Int32(128) + fx.Int32(kk * 32) + lane)
                        sb0 = _lv8_bf16(uni128, st0_l, lw * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                        sb1 = _lv8_bf16(uni128, st1_l, lw * fx.Int32(8) + fx.Int32(kk * 2) + lg)
                        o0 = _wmma_bf16(qa, sb0, o0)
                        o1 = _wmma_bf16(qa, sb1, o1)
                    for e in range_constexpr(8):
                        qt0_p[(lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw] = o0[e]
                        qt1_p[(lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw] = o1[e]

                _scf_if_void(warp < fx.Int32(3), _unew_fn)
                _scf_if_void(warp == fx.Int32(3), _qs_fn)
                _wg_barrier()

                def _out_fn():
                    eg_r = fx.Vector.from_elements([eg_p[lg * fx.Int32(8) + fx.Int32(e)] for e in range_constexpr(8)], fx.Float32)
                    o0 = fx.Vector.from_elements([qt0_p[(lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw] * eg_r[e] for e in range_constexpr(8)], fx.Float32)
                    o1 = fx.Vector.from_elements([qt1_p[(lg * fx.Int32(8) + fx.Int32(e)) * fx.Int32(16) + lw] * eg_r[e] for e in range_constexpr(8)], fx.Float32)
                    for bj in range_constexpr(3):
                        aa = _lv8_bf16(g_atom, a_g, (cvh * fx.Int32(3) + fx.Int32(bj)) * fx.Int32(32) + lane)
                        ub0 = _lv8_bf16(uni128, ut0_l, lw * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                        ub1 = _lv8_bf16(uni128, ut1_l, lw * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                        o0 = _wmma_bf16(aa, ub0, o0)
                        o1 = _wmma_bf16(aa, ub1, o1)
                    for e in range_constexpr(8):
                        rt = lg * fx.Int32(8) + fx.Int32(e)
                        ov0 = o0[e].to(elem_ty)
                        ov1 = o1[e].to(elem_ty)
                        def _wo(rv=rt, v0=ov0, v1=ov1):
                            bo = ((t0 + rv) * VH + vh) * fx.Int32(_DV) + lw
                            OUT[bo] = v0
                            OUT[bo + fx.Int32(16)] = v1
                        _scf_if_void(rt < valid_t, _wo)
                _scf_if_void(warp == fx.Int32(0), _out_fn)

                dec_end = eg_p[fx.Int32(15)]
                ns0 = fx.Vector.from_elements([s0[e] * dec_end for e in range_constexpr(8)], fx.Float32)
                ns1 = fx.Vector.from_elements([s1[e] * dec_end for e in range_constexpr(8)], fx.Float32)
                for bj in range_constexpr(3):
                    kv_t = kn_pre[bj].to(fx.Float32)
                    ka = fx.Vector.from_elements(
                        [kv_t[e] * ek_p[(fx.Int32(bj * 16) + lg * fx.Int32(8) + fx.Int32(e)) // fx.Int32(_M_STEPS)] for e in range_constexpr(8)],
                        fx.Float32,
                    ).to(elem_ty)
                    ub0 = _lv8_bf16(uni128, ut0_l, lw * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                    ub1 = _lv8_bf16(uni128, ut1_l, lw * fx.Int32(6) + fx.Int32(bj * 2) + lg)
                    ns0 = _wmma_bf16(ka, ub0, ns0)
                    ns1 = _wmma_bf16(ka, ub1, ns1)
                _sv8_bf16(uni128, ns0.to(elem_ty), st0_l, lw * fx.Int32(8) + warp * fx.Int32(2) + lg)
                _sv8_bf16(uni128, ns1.to(elem_ty), st1_l, lw * fx.Int32(8) + warp * fx.Int32(2) + lg)
                _wg_barrier()
                return [ns0, ns1]

            s_fin = _scf_for_iter(fx.Int32(0), n_chunks, fx.Int32(1), [s0_i, s1_i], _chunk)
            f0 = fx.Vector(s_fin[0])
            f1 = fx.Vector(s_fin[1])
            for e in range_constexpr(8):
                STATE[st_base + (dk_w_base + fx.Int32(e)) * fx.Int32(_DV) + lw] = f0[e]
                STATE[st_base + (dk_w_base + fx.Int32(e)) * fx.Int32(_DV) + fx.Int32(16) + lw] = f1[e]

    @flyc.jit
    def launch(
        W_WS: fx.Pointer, U_WS: fx.Pointer, A_WS: fx.Pointer, G_WS: fx.Pointer,
        QN_WS: fx.Pointer, KN_WS: fx.Pointer, STATE: fx.Pointer, OUT: fx.Pointer,
        M_OFF: fx.Int32, M_WIN: fx.Int32, M_TOT: fx.Int32, KH: fx.Int32, VH: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _k2(W_WS, U_WS, A_WS, G_WS, QN_WS, KN_WS, STATE, OUT, M_OFF, M_WIN, M_TOT, KH, VH).launch(
            grid=(fx.max(VH, fx.Int32(1)), 1, 1),
            block=(block_size, 1, 1),
            stream=stream,
        )

    def sample_args():
        pb = flyc.from_c_void_p(fx.BFloat16, None, assumed_align=16)
        pf = flyc.from_c_void_p(fx.Float32, None, assumed_align=16)
        return (
            pb, pb, pb, pf, pb, pb, pf, pb,
            fx.Int32(0), fx.Int32(512), fx.Int32(1024), fx.Int32(8), fx.Int32(96), fx.Stream(None),
        )

    return launch, sample_args
