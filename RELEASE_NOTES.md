# Loom 0.0.8-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This release adds **INT3 (`INT3-G32`/`INT3-G64`, LLOYD3NZ) quantization** end-to-end (container, quantizer/calibrator, packer, AOT kernels, dispatch, ExpertTier offloading), **mixed per-projection expert dtypes** with grouped WMMA prefill/decode acceleration, the **Muse Glimmer 1.5 text runtime** (hybrid sliding-window KV rings, INT8 KV, INT3 weights, resident DFlash2 draft, chat template/streaming router/tool calls, in-VRAM prefix reuse), **adaptive Dory2 self-speculative MTP** with per-`M` verify graphs, and a **FlyDSL 0.6.1** upgrade. The **perf dashboard is deprecated and removed** in this release (see below).

---

## Highlights

### Muse Glimmer 1.5 text runtime

- **Hybrid SWA KV ring cache** (`cc91e73`): per-layer KV capacities/ring flags with ring-aware `rope_kv_append`, `sdpa_kv`, and `sdpa_kv_tiled` kernels; Muse Glimmer decoder builder (centered RMSNorm, weightless Q/K norm, gated attention, sliding RoPE/NoPE layers, softcap/output multiplier).
- **INT8 KV & prefill acceleration** (`098adcf`, `b64e427`, `4be6ace`): ring-aware INT8 KV append/attention, ring-window WMMA prefill pair, and direct ring-aware BF16-WMMA FlashAttention-2 prefill over INT8 KV (`flydsl_sdpa_kv_i8_wmma_bf16`, no workspace / `kv_pack` pass). Muse 1024-token prefill improved ~2.8x; INT8 ring parity exact, INT8 prefill matches BF16 speed.
- **Resident DFlash2 draft companion** (`ba35920`): chain verify with host-pinned embeddings.
- **In-VRAM prefix reuse** (`fd2a959`): live LCP prefix reuse for hybrid SWA KV. Global rows persist across turns; SWA ring layers resume live when the window is still resident, otherwise restore a host-RAM ring snapshot saved at prompt/hinted boundaries (INT8 + BF16 raw ring K/V transforms, LRU caps, `LOOM_PREFIX_DEBUG` tracing). Disabled when a draft companion is loaded.
- **Serving** (`b54153a`): `ChatTemplateKind::Muse` Harmony-style rendering (`<|start|>`/`<|message|>`/`<|eot|>`, `to=self` reasoning, commentary/user recipients, reasoning strength, `<atem:function_calls>` tool defs/calls), Muse `atem` tool-call parsing, streaming/non-streaming routing in `loom_serve`, `reasoning.effort` mapping, Muse sampling preset, and `generation_config` EOS merge (`<|eot|>`) for existing packs. Covered by template/parser unit tests.
- **Packing / calibration** (`e67e24e`, `84cc0d6`, `2a3aa51`): nested `text_config` fallback, Muse `language_model` weight policy + metadata, `--skip-vision` text-only packing, streaming smooth calibration in native C++ `loom_calibrate` (also supports LFM3 gated attention and multimodal config parsing).
- **Performance** (`67d4b3e`): opt-in `LOOM_MUSE_ROW_SCALE=1` row-scaled INT3 WMMA prefill folds per-g32 scales into per-row scales (one i32 accumulator over all K); main GEMM `101.6 -> 160.1 TOPS`, Muse 1024-token prefill `634.4 -> 389.9 ms` (`1,614 -> 2,626 tok/s`), logit cosine `0.99994` with identical greedy tokens. Default remains the exact per-g32 path.

### INT3 (`INT3-G32` / `INT3-G64`, LLOYD3NZ) quantization

- **Codec, container, packer** (`f707526`, `d3f3933`, `63015ea`, `e67e24e`): new `LLOYD3NZ` 3-bit dtype (`PackedLloyd3NZK`), INT3 quantization with smooth/rotation prep, user-facing `INT3-G32`/`INT3-G64` names (accepts `int3`, `int3_g32`, `int3_g64`, legacy `lloyd3nz`), easy packer modes `--quant int3_g32` / `--quant int3_g64` (embeddings/norms/routers stay dense; `lm_head` defaults to BF16 or INT8 for MoE), and `loom_inspect` display.
- **Kernels & dispatch** (`46b8d7c`, `a96a487`, `1ab4ebd`, `615f0db`, `bace5dd`, `3b57dac`): AOT dense/MoE linear kernels, shared-memory signed codebook LUT decode, vectorized X loads, fused `lloyd3nz_qkv` (optional split preps, WMMA prefill), INT8 WMMA prefill path, small-M WMMA tiles (`M=16`, `M=17..32`), and tail-safe W4A8 WMMA launches.
- **MoE acceleration** (`2d3a178`, `fe1d8f0`, `4a2fc1a`, `963e3b1`, `2059729`, `92b75a2`): LUT-based MoE decode kernels, grouped WMMA `w13_silu_prep`/`w2` prefill kernels (generic/mixed and full-stage tier paths), fused act-prep epilogue, and `lfm2_moe` ExpertTier offloading support (also fixes WMMA `group_m` tail swizzle).
- **Measured (LFM2.5-24B):** decode step `5.89 -> ~4.24 ms` (`~247 tok/s` with dense GEMV `4.24 -> 3.80 ms`); 512-token prefill `~1,256 -> ~115 ms`.

### Mixed Per-Projection Expert Dtypes

- **Runtime & kernels** (`83b5257`, `cfc1587`, `f71f4d1`, `1847212`): BF16/INT8/INT4 routed-expert linear ops (`moe_lin_*`), 128-bit vectorized ungrouped decode, `moe_align_sort` grouped prefill, and grouped WMMA kernels (`moe_lin_bf16_wmma`, `moe_lin_i8_wmma`, `moe_lin_i4_wmma` with specialized `pc_pt`/`pc_a128`/`g32_a128`/`g32_a32` variants and wider `BM=32`/`BM=64` tiles). Added fused `rmsnorm_quant_out` and `silu_mul_quant_out` kernels/ops.
- **Measured (mixed-pack MoE):** 600-token prefill `807 -> 174 -> 110 -> 79.3 ms` (`6,292 -> 7,569 tok/s`); all-INT8 gate/up + INT4 down decode `3.49 ms/tok` (`286 tok/s`, `9,753 tok/s` prefill). Greedy output matches baseline exactly.

### Dory2 Adaptive Self-Speculative MTP

- **Per-row-count verify graphs** (`M=2..verify_n`) avoid paying for unused verify rows on short/early-stopped drafts.
- **Adaptive default** (`8fa08bd`): optional top1-top2 logit-margin early stop (`LOOM_DORY2_SPEC_MARGIN`, default off) and a 3-round rolling-acceptance gate (`LOOM_DORY2_SPEC_MIN_ACCEPT=0.55`, `..._WINDOW=3`) that switches to AR fallback for `32` tokens and probes speculation again by replaying those tokens through the draft in batch (`LOOM_DORY2_SPEC_ADAPT=0` restores the legacy fixed-draft loop, `LOOM_DORY2_SPEC_TRACE=1` logs round diagnostics).

### Infrastructure, IO & Fixes

- **FlyDSL 0.6.1** (`fd185d5`), manifest now at `346` kernel entries.
- **Pipelined filtered weight loads** (`2be39dd`): triple-buffered pinned DMA that coalesces kept tensor ranges and seeks over skipped gaps; Muse `--offload-embeddings` load `~7.45 s -> ~2.2 s`.
- **Windows single-HIP-GPU isolation** (`673b7af`): auto-isolate on single-HIP GPU for MoE offloading and guard the 7 GiB dual-adapter cap.
- **DFlash2 acceptance fix** (`490579c`): preserve epilogue multiply association in `linear_i8_w8a8`.
- **Perf dashboard deprecated and removed:** deleted `.github/workflows/pages.yml` (GitHub Pages deploy), `tools/run_perf_dashboard.ps1`, and `docs/perf/` (`history.json`, `index.html`), plus README badge and AGENTS references. Historical dashboard data remains in git history; use `bench_attn --json`, `loom_bench`, and `--profile` directly.

---

## Measured Performance (RX 9070 XT `gfx1201`, `v0.0.8-alpha`)

- **Muse Glimmer 1024-token prefill:** `~634 ms -> ~588 ms` with the INT8 WMMA prefill path and `389.9 ms` (`2,626 tok/s`) with opt-in `LOOM_MUSE_ROW_SCALE=1`; INT8 ring parity is exact and INT8 KV prefill matches BF16 speed.
- **LFM2.5-24B (INT3):** 512-token prefill `~115 ms`; decode `~4.05 ms/tok` (`~247 tok/s`); dense GEMV projections near memory-bandwidth limit.
- **Mixed-expert MoE pack:** 600-token prefill `79.3 ms` (`7,569 tok/s`); all-INT8 gate/up + INT4 down decode `3.49 ms/tok` (`286 tok/s`), `600`-token prefill `61.5 ms` (`9,753 tok/s`).
- **Inherited baselines:** Dory2 AR `K=4` `64.64 tok/s`; LFM2.5-8B-A1B + DSpark `349.79 tok/s` (`8.72 ms/round`); LFM3-VL-2B BF16 DFlash2 `1,064.43 tok/s`; Inkling-2-Mini `128k` INT8 KV decode `50.6 tok/s`. See `README.md` for full tables.

---

## Known Limitations

- **Perf dashboard removed:** no automated cross-session regression gating or published throughput dashboard in this release. `docs/perf/` and `tools/run_perf_dashboard.ps1` are gone; retrieve older data from git history if needed.
- **Muse Glimmer limits:** in-VRAM prefix reuse is disabled while a draft companion is loaded; `LOOM_MUSE_ROW_SCALE=1` is opt-in (default path is exact per-g32). Muse is validated on the Glimmer 1.5 text path; vision packing is skipped via `--skip-vision` (text-only).
- **INT3 limits:** `INT3-G32`/`INT3-G64` retain embeddings/norms/routers dense; shape-ineligible weights fall back to dense. Calibrated smooth vectors come from `loom_calibrate`.
- **Dory2 `loop_draft` (MTP):** optional and adaptive by default; high-acceptance spans can speed up, while low-acceptance spans fall back to AR. Verification is lossless relative to the batched verifier, but batched `M=draft_cap+1` rows can diverge from AR `M=1` greedy output on near ties. Benchmarked with greedy `--temperature 0`.
- **Dory2 prefix cache:** host-RAM LRU entries keyed by loop count, draft-loop count, and `--last-loop`; `LOOMKV02` files are not readable by older builds.
- **Dory2 validation:** covered by kernel/op unit tests and coherent generation on the packed INT8 checkpoint; full Hugging Face logit/eval parity is not automated.
- **Inherited limits:** LFM2.5-8B-A1B BF16 KV only; Inkling DFlare MTP caps `draft_cap 8 -> 0` with `--expert-cache-gb 0.42` (use AR); `LOOM_NVFP4_FP8_WMMA=1` remains experimental; LES disabled on Inkling and bypassed under `gpu_paging=1`; LFM3-Omni remote image URLs, compressed non-WAV audio, interleaved text+speech, and quantized `.vloom`/`.aloom` execution are not wired yet.
- **Tested on:** Windows x64 + ROCm 7.2 + `gfx1201` (RX 9070 XT) only.
