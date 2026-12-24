# Slow Kernel Checklist

Measurement note: cold checks must rotate >=4 weight buffers (or otherwise pollute MALL > 64 MB) with `batch=1`; single-buffer or write-flush runs are skewed by Infinity Cache / dirty writeback. Short kernels also need `batch` large enough to amortize HIP event timing (`batch=1` can produce bogus ~0.5 us samples).

## Done
- [x] Profiler accuracy fixes:
  - Prefill profiling now writes `d_chunk_tok` from the last request prompt (padded like the real tail layout) or a seeded fallback, and profiles captured tail tiers M=64/256/512 too; decode M=1 token and single-forward verify rows are seeded/current rather than stale buffer contents.
  - Zero-GPU view nodes (`OpFlags::ViewAlias`, e.g. `core.reshape@v2` / `hip_reshape_view`) are excluded from HIP event timing and reported as `(host view, not timed)` with counts.
  - `profile_nodes` now measures event-free graph wall time alongside event-sum and prints `wall=... | event-sum=... (overhead=...) | host-views=...`. Verified: decode M=1 wall ~4.05 ms vs real AR ~4.16 ms/tok; short tail M=64 wall ~15.4 ms vs actual prefill26 ~19.0 ms (LM head/host/cold); long M=1024 wall ~77.3 ms vs actual prefill1005 ~80.1 ms; repeat profiles stable within ~0.1 ms.
- [x] Zaya MTP verify micro-optimizations (o_proj activation quant + router down token tiling):
  - Added a no-XSUM `act_rwht_quant_a8_pt_nosum` variant for `linear_i8_w8a8` (the op never consumes XSUM), removing dead sum reduction for M>1 linear projections such as M=24 o_proj; kept M=1 register-quant paths unchanged.
  - Added a token-tiled (`tile_m=4`) router down-projection kernel selected for M divisible by 4 (MTP M=24, prefill buckets), reusing each weight load across 4 tokens.
  - Real MTP generated IDs/text unchanged; AR decode unchanged at ~4.14 ms/tok. Synthetic M24 profile: o_proj event 1.59 -> 1.41 ms, router event 1.28 -> 1.15 ms; prefill router also lower. Real MTP verify phase remained ~12.9 ms/round: the mixed M=24 graph is dominated by active-expert union bandwidth (~MoE), so these two small per-op wins are largely masked in verify wall time.
- [x] Zaya prefill M=1024 MoE grouped WMMA tile tuning:
  - Parameterized `moe_gu_i8_wmma` / `moe_down_i8_wmma` configs in manifest (`bm/bn/bk/reg_m/reg_n/waves_m/waves_n`) and switched the large path from `BM=64,BN=128` (2x4 waves) to `BM=96,BN=64` (2x4 waves, 8 warps, 3x1 reg tiles). Zaya MoE activation quant now uses the existing no-XSUM variant where available.
  - Why: M=1024 top-1 over 16 experts averages ~64 tokens/expert, so `BM=64` triggers a second weight pass for roughly half the experts (~1.47x weight reads/compute). `BM=96` covers almost every group in one pass while reducing per-warp accumulators (3 vs 4) and keeping LDS at ~44 KB; `BN=64` doubles CTAs (512) and reduces register pressure.
  - Representative 1005-token prefill profile (real diverse prompt, sum events): MoE **23.95 -> 22.91 ms** (~4.3% faster: GU 15.22 -> 14.69 ms, down 8.73 -> 8.23 ms); total prefill event sum ~80.98 -> ~80.81 ms (other ops dominate; 5-run wall mean ~80.3 -> ~79.8 ms, ~0.6% within noise). Short `prefill=26` unchanged (~19.1 ms); AR/MTP generated IDs and text unchanged.
  - Note: `--profile` at M=chunk previously reused stale `d_chunk_tok` contents (short-prompt leftovers gave a misleading 87.3 -> 79.0 ms); profiler now fills prefill/tail inputs from the last prompt deterministically and reports event-free wall time.
  - Tried and reverted: BM128/BN64 (81.8 ms total), prefetch reordering, predicated 16-row WMMA blocks, and a hybrid BM64/BM96 two-kernel split (83.5 ms; extra graph launches outweighed compute savings).
- [x] Zaya residual_merge + RMSNorm/quant fusion:
  - Added `residual_rmsnorm_quant_a8` and `residual_rmsnorm_quant_a8_out` ops/kernels that fuse `residual_merge` into the adjacent RMSNorm(+A8 quant/BF16 out) pass; merged residual is written to the FP32 stream output and staged in LDS for the norm pass. Bit-exact with the unfused pair.
  - Zaya decode graph fuses the post-attention residual+norm_out and 39 post-MLP residual+next-layer input norms (layer 0 input norm and final BF16 residual remain unfused): decode graph **605 -> 526 nodes**. Fused op cost ~4.7 us/node; AR wall **4.26 -> 4.14 ms/tok (~235 -> ~242 tok/s)**, generated IDs/text unchanged; MTP coherent at ~3.01 ms/tok (graph 642 -> 563 nodes).
- [x] Zaya AR in-graph greedy argmax:
  - `build_zaya_decoder_graph` now appends `core.argmax@v2` after the LM-head logits when a greedy buffer is supplied; Zaya AR decode enables `greedy_out`, so `step_token_greedy` copies 4 bytes D2H instead of the full 262272-vocab BF16 logits row plus host argmax/memcpy.
  - Same 31-token real Zaya prompt: generated IDs/text unchanged, decode **4.61 -> 4.26 ms/tok** (~217 -> 235 tok/s; ~0.20 ms/tok saved, graph 4.13 ms + ~0.13 ms host). Sampling path unchanged (full logits still copied when temperature > 0); MTP path unaffected.
- [x] Zaya CCA conv mix optimization + AR state-write fusion:
  - Precompute depthwise conv intermediates `z0/z1` once per input tap instead of once per output channel (exact same fp32 operation order), compute them directly in registers, and run the 128-channel RMS reduction on thread 0 instead of redundantly in all 128 threads.
  - For AR `M=1`, fold the conv/V ring-state writes into `cca_mix` and omit the per-layer `cca_state` graph node (decode graph 644 -> 604 nodes); prefill/MTP keep the separate state kernel.
  - AR decode short context: combined CCA budget **0.778 -> 0.396 ms/token**, full M=1 graph **4.263 -> 4.132 ms**, wall **~4.61 -> 4.46 ms/tok (~224 tok/s)**; generated IDs/text unchanged. Single-forward M=24 `cca_mix` iso **0.835 -> 0.482 ms/token**; prefill M=1024 `cca_mix` event time **18.5 -> 10.3 ms** (~44% faster).
- [x] Zaya fused router split into multi-CTA down projection + 32-warp MLP/top-1 kernel:
  - `flydsl_zaya_router_down_bf16` launches per-row-block CTAs (`256/(4*warps)` blocks per token) and preserves the original per-row fdot2 accumulation order; `flydsl_zaya_router_bf16` now performs RMSNorm + fc1 + fc2 + out_proj + softmax/top-1 from `router_hidden` using a 1024-thread block (2 row passes, same math).
  - Real Zaya AR greedy decode (short context): router iso **0.683 -> 0.367 ms/token** (17.1 -> 9.2 us/layer, ~1.86x), full M=1 graph **4.649 -> 4.263 ms** (event-free ablate), wall **~5.2 -> 4.61 ms/tok (~192 -> 217 tok/s)**; generated IDs/output unchanged. Single-forward path also improved (M=24 router iso 0.698 -> 0.457 ms/token; MTP still ~3.1 ms/tok, 4.20 accepted/round).
- [x] Zaya prefill INT8 MoE grouped WMMA kernels + chunk 1024 + adaptive tail buckets:
  - Added `core` internal `flydsl_moe_gu_i8_wmma_bf16` / `flydsl_moe_down_i8_wmma_bf16` (grouped token order from `moe_align_sort`, `wmma_i32_16x16x16_iu8` tiles BM=64/BN=128/BK=128, gate+up+SiLU in one kernel for GU, fused quant + down + weight in one wrapper for down). Dispatched for `M >= 64` in `moe_gu_i8_preq` / `moe_down_i8`; scalar decode kernels unchanged (`M=1` still uses fused scalar down). Unit tests `test_linear_i8_w8a8` cover M=128/130: GU fused path bit-exact vs scalar (`act_diff=0`), down WMMA path CPU-ref `relL2=0`.
  - Zaya `--chunk-size` bumped to 1024 (AGENTS/README/serve/docs); engine builds padded tail prefill buckets 64/256/512 for Zaya so short/medium prompts do not pad to 1024 (or run per-token M=1 tail). Prefill measurements: 62 tok **19.8 ms** (~3.1k tok/s), 202 tok **30.1 ms** (~6.7k tok/s), 1002 tok **88.2 ms** (~11.4k tok/s) vs **369 ms** (~2.7k tok/s) before at chunk 64 scalar MoE (~4.2x). Profile at M=1024: MoE GU+down 24.0 ms of 91.3 ms sum events; next bottleneck is `sdpa_kv` 29.2 ms + `cca_mix` 18.8 ms.
- [x] Fused Zaya post-attention norm + `moe_gu_i8` and `moe_down_i8` quantization:
  - `core.rmsnorm_mixed_quant_a8_out@v2` / `flydsl_rmsnorm_mixed_quant_a8_out_bf16` writes the BF16 normalized stream (for the router) and pre-quantized A8 `(x_q, x_scale)` in one kernel; `core.moe_gu_i8_preq@v2` / `flydsl_moe_gu_i8_preq_bf16` reuses the compiled `moe_gu_i8` kernel without its activation-quant launch.
  - `core.moe_down_i8@v2` wrapper now dispatches `flydsl_moe_down_i8_fused_bf16` for `I <= 4096`: BF16 activation -> in-CTA A8 quant -> INT8 down projection in one kernel (fallback keeps quant+down path for larger `I`). Optimized with `BlockReduce` max and LDS-cached activation (no duplicate global read/serial reduction).
  - Unit tests in `test_linear_i8_w8a8`: fused norm-out + `moe_gu_i8_preq` vs unfused `rmsnorm_mixed` + `moe_gu_i8` is bit-exact (`y_diff=0`, `act_diff=0`); `moe_down_i8` fused (I=256) and fallback (I=4224) match CPU reference `relL2=0`. Zaya A/B greedy decode: **5.20 -> 5.10 ms/tok** (~196 tok/s) short, **5.31 -> 5.19 ms/tok** (~193 tok/s) at ~207 context; generated IDs unchanged and coherent output preserved.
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
