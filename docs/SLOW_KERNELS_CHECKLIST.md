# Slow Kernel Checklist

Measurement note: cold checks must rotate >=4 weight buffers (or otherwise pollute MALL > 64 MB) with `batch=1`; single-buffer or write-flush runs are skewed by Infinity Cache / dirty writeback. Short kernels also need `batch` large enough to amortize HIP event timing (`batch=1` can produce bogus ~0.5 us samples).

## Done
- [x] Fused FP32-stream norm + A8 quant path (`core.rmsnorm_mixed_quant_a8@v2` / `flydsl_rmsnorm_mixed_quant_a8_bf16`) plus pre-quantized 4-way projection op `core.linear_i8_w8a8_qkv4_preq@v2` (reuses qkv4 GEMV without its quant kernel). Zaya M=1 routes input norm + q/k/v_cur/v_delayed through it; bit-exact vs unfused norm+quant+qkv4 unit test (`relL2=0`), decode **5.37 -> 5.19 ms/tok** (~192 tok/s), ~207 ctx **5.50 -> 5.31 ms/tok**, coherent output preserved.
- [x] Generic 4-way shared-quant INT8 projection fusion (`core.linear_i8_w8a8_qkv4@v2`, `flydsl_linear_i8_w8a8_qkv4_bf16`): quantizes input once, runs all four projections in one kernel; Zaya M=1 decode routes q/k/v_current/v_delayed through it (3 fewer quant + 3 fewer GEMV launches per layer). Unit check `test_linear_i8_w8a8` relL2≈0.0018; Zaya decode graph nodes 764→644, short **5.58 -> 5.37 ms/tok** (~186 tok/s), ~207 context **5.70 -> 5.50 ms/tok**, coherent two-paragraph output.
- [x] Zaya-style GQA4 decode attention: added `flydsl_loom_decode_splitk_g4_bf16` (`heads_per_cta=4`, split-KV + GQA KV sharing) and registered the Loom Decode pair for `core.sdpa_kv` (`M=1`, causal, BF16 contiguous KV, dynamic device seq_len) with auto dispatch for GQA groups divisible by 4 or 8. Parity test (`test_loom_decode`): `relL2=0.0018`. Zaya decode: short context **6.23 -> 5.60 ms/tok** (~179 tok/s), ~207 context **~8.5-8.8 -> 5.70 ms/tok** (~175 tok/s); two-paragraph generation coherent.
- [x] Routed-MoE M=1 g32_a128 down + weighted-reduce fusion (`core.moe_i4_w4a8_down_reduce@v2`, `flydsl_moe_i4_down_reduce_bf16`): 16-lane subwarps process two output rows per warp, loop top-k pairs in register pairs (ILP2) and write the weighted sum directly to BF16. Removes the intermediate `[M*top_k, H]` BF16 write/read and the `moe_weighted_reduce` launch on every layer. Clean A/B greedy decode: **4.69 -> 4.63 ms/tok** (~1.2%), all MoE unit checks pass; new fused-vs-unfused unit check `relL2=0.0026 cos=0.999997` (FP32 expert accumulation vs prior per-expert BF16 rounding).
- [x] MiniCPM5 DSpark verify overhead: on-device per-row argmax (`core.argmax@v2` generalized to `[M,N]`), fused into padded LM-head graph; greedy verify copies only `verify_n` INT32 tokens (was 2.1 MB logits D2H + CPU argmax). Pinned host staging for all DSpark per-round H2D/D2H (draft block params, prev id, verify tokens, draft-context slots, proposed tokens); async verify chain (`Executable::run_async`) removes host waits between target graph, hidden pad copy, LM head, and final sync. Padded LM-head `pad_lm_m` 16 -> 8 for block=7.
  - Adaptive draft cap (block=7 auto uses caps 5/6: raises to 6 after two consecutive fully-accepted rounds, drops to 5 on any mismatch; fixed via `--draft-cap`). Target verify M=8 graph is bandwidth-bound on active routed experts (M=8 top16 activates ~112/160 experts; WMMA GU ~650 GB/s, tuned grouped GEMV ~520 GB/s); verify time scales ~0.5 ms per extra verify row.
- [x] MiniCPM5 decode host overhead: pinned host staging for per-step token H2D and logits D2H, plus in-graph BF16 greedy argmax (`core.argmax@v2` / `flydsl_argmax_bf16`, lowest index breaks ties). Greedy decode now copies 4 bytes D2H instead of the 261 KB vocab row + CPU argmax; sampling still uses the full logits copy via pinned staging. Target `lmhead-i8.loom`, greedy decode: **4.81 -> 4.61-4.64 ms/tok** (~0.18-0.20 ms/tok saved, 208 -> 216 tok/s), generated IDs unchanged. Remaining per-step host cost is `prepare_step` bookkeeping + graph wait/sync.
- [x] `flydsl_moe_i4_down_grp_pc_a128_bf16` - fast grouped PC-A128 down path (`w2r4c3`, 16-lane subwarps, pair/row register reuse). Clean cold ring4: **288 us -> 110 us**, **193 -> 536 GB/s**. Routed for grouped PC-A128 `M <= 8`; WMMA kept for prefill.
- [x] BF16 `linear_wmma` selection regression:
  - `flydsl_linear_bf16_wmma_m16` now only claims small-M (`M <= 64`) or non-64-multiple M shapes, so `M=128` selects `wmma_128` (`rm4rn4`) and `M=192` selects base `rm2rn2`.
  - Cache-resident `128x2048->8192`: m16 **96.0 us** -> rm4rn4 **57.7 us** (**+40%**). Cold ring4 is bandwidth-bound (~112-116 us) with m16 roughly tied at M=128; `M=192` cold improves **156 -> 107 us (+31%)**.
  - Regression test in `test_flydsl_gpu` asserts selection for M=128/192/144/64/16 and small-N/linear fallback.
- [x] Wired `dispatch_v1` winners into the active `dispatch_v2` AOT compile path: v2 overrides still win by kernel id, otherwise sibling `dispatch_v1.json` factory/dtype winners are used (skipping `linear_wmma`, whose per-tile params live in manifest).
  - `linear_bf16` now gets v1 tuned params (`w4, ilp4, use_fdot2=1, cache_mod=2`): clean cold ring **1x2048->160 4.0->3.0 us (+25%)**, **->256 4.7->4.0 us (+15%)**, **->512 5.8->5.5 us (+5%)**, **->6144 47.2->44.4 us (+6%)**.
  - `copy_bf16`, `add_bf16`, `silu_mul_bf16`, and `rmsnorm_fp32` also pick up their v1 winners (verify compile log shows `copy_bf16`/`silu_mul_bf16` vectorized + tuned params).
  - Remaining `dispatch_v2.json` file_hashes for `core_v1_kernels.py` / `linear_i8_w8a8.py` are stale from recent commits and emit AOT drift warnings; re-run autotune or refresh hashes separately.

## Priority 1 — Dispatch / untuned defaults
- [x] BF16 `linear_wmma` selection regression (fixed; see Done).
- [x] `copy_bf16` v1 tuned params now applied via fallback.
- [x] `silu_mul_bf16` v1 tuned params now applied via fallback.
- [x] `linear_bf16` v1 tuned params now applied via fallback.

## Priority 2 — Small-N / low-utilization kernels
- [ ] Small-N BF16 `linear_bf16`:
  - Tuned defaults help, but **1x2048->160 is still ~3.0 us / ~220 GB/s** and **->256 ~4.0 us / ~265 GB/s** (cold ring, batched timing).
  - Needs split-K / wider grid or better small-N GEMV path.
- [ ] Tiny-N `linear_i4_w4a8_gemv`:
  - `1x2048->512`: **3.83 us / 137 GB/s**; `1x2048->256`: **3.85 us / 68 GB/s**.
  - Fixed ~3.8 us latency floor; high-weight shapes in profile.

## Priority 3 — Fallback / edge paths
- [ ] `flydsl_sdpa_bf16_gqa128`: **6.8-9.7 GB/s** decode, **1.26-3.17 TF** prefill; up to ~50-100x behind specialized paths.
- [ ] Long-context cold BF16 decode: `loom_decode` KV=65536 **~200 GB/s cold** (vs **468 GB/s warm**).

## Tuning hygiene
- [ ] Fix MoE autotune benchmark config to use ring rotation + `batch=1` (current `batch=2` + 128 MB write-flush hides cold weights in MALL and adds writeback noise).
- [ ] RMSNorm v2 winner chosen via noisy ~2 us ABBA: selected **3.38 us** vs cached best **1.996 us** on `1x2048`.
- [ ] Guard tiny i4 timings against bogus sub-0.2 us cache samples (high CV), and prefer batched timing for sub-10 us kernels.
