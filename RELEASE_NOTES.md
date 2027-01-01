# Loom 0.0.8-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This is a large release spanning quantization, kernels, model runtimes, serving, and tooling:

- **New INT3 (`INT3-G32` / `INT3-G64`, LLOYD3NZ) precision** end-to-end: 3-bit sign-magnitude codec in the container, quantizer/packer support, native C++ streaming smooth calibrator, AOT dense + MoE kernels, GEMV/WMMA prefill paths, fused QKV, ExpertTier offloading, and `loom_inspect` support.
- **Mixed per-projection expert dtypes** (BF16 / INT8 / INT4 / INT3 chosen independently per projection) with tensor-core grouped prefill kernels, vectorized decode, fused norm/quant and activation/quant epilogues.
- **Muse Glimmer 1.5 text runtime**: hybrid sliding-window KV rings, INT8 KV, INT3/INT8 accelerated prefill, resident DFlash2 draft companion, Harmony-style chat template + streaming tool-call router, sampling preset, calibrated smooth packing, and in-VRAM prefix reuse with ring checkpoints.
- **Dory2 adaptive self-speculative MTP** with per-row-count verify graphs, optional logit-margin early stop, and rolling-acceptance AR fallback with batched draft replay.
- **Faster model IO**, **FlyDSL 0.6.1** (manifest now `346` AOT kernel entries, `35` tests), and several platform/engine fixes.
- **Perf dashboard deprecated and removed** (GitHub Pages workflow, dashboard generator/history, and benchmarker script).

---

## Highlights

### Muse Glimmer 1.5 Text Runtime (`muse_glimmer`)

- **Model runtime** (`cc91e73`, `e67e24e`, `84cc0d6`): Muse Glimmer config fields and decoder graph with centered RMSNorm, weightless Q/K norm, elementwise attention gating, per-layer RoPE/NoPE and sliding/full attention, logit softcap/output multiplier, and hybrid SWA KV ring cache. Packing supports nested `text_config` fallback, Muse `language_model` weight policy and metadata, `--skip-vision` text-only packing, and `vision_adapter`/`vision_projection` split detection.
- **INT8 KV & prefill acceleration** (`098adcf`, `b64e427`, `4be6ace`):
  - Ring-aware INT8 KV append/attention kernels plus a tiled INT8 ring prefill path wired into the decoder.
  - Ring-window support in `kv_stats_i8` / `kv_pack_i8` / `loom_prefill_i8` routes sliding-window INT8 KV layers to the WMMA prefill pair.
  - New direct ring-aware BF16-WMMA FlashAttention-2 prefill kernel over persistent INT8 KV (`flydsl_sdpa_kv_i8_wmma_bf16`) with on-the-fly dequantization, causal/sliding/ring addressing, and no workspace/`kv_pack` pass.
  - Result: INT8 ring parity is exact, and INT8 KV prefill matches BF16 speed.
- **INT3/INT8 matrix paths** (`a96a487`, `bace5dd`, `3b57dac`, `67d4b3e`):
  - Per-group INT8 activation quantization + native INT8 WMMA linear with `v_perm_b32` codebook LUT, double-buffered LDS, cooperative scale staging, and `bn128` tiles; BF16 WMMA weight decode switched to a bit-identical byte LUT.
  - Fused `lloyd3nz_qkv` projections (with optional per-projection Q/K/V preps and a fused WMMA prefill kernel).
  - Small-M WMMA tile variants (`M=16` `16x32` `BK=256`, `M=17..32` `32x64`), tail-safe row loads/stores, and tail-safe INT4 W4A8 WMMA launches for `M>=16`.
  - Opt-in `LOOM_MUSE_ROW_SCALE=1` row-scaled INT3 WMMA prefill folds per-g32 activation/weight scales into per-row scales (single i32 accumulator over all K), with exact per-g32 as the default.
- **BF16 hybrid SWA split-K decode:** extended the BF16 D=128 decode split-K kernel (`loom_decode_splitk`) with `ring` and `sliding_window` addressing, and routed Muse sliding-window layers to `flydsl_loom_decode_kv_bf16` alongside full-attention layers. BF16 KV decode improves from `23.78 -> 43.32 tok/s` on the 1.8k-token raw prompt (vs `44.65 tok/s` INT8) and `41.98 -> 44.01 tok/s` on the short chat prompt, with ring/sliding parity covered by `test_loom_decode`.
- **DFlash2 draft companion** (`ba35920`): resident Muse draft with chain verify and host-pinned embeddings.
- **In-VRAM prefix reuse** (`fd2a959`): live LCP prefix reuse for Muse hybrid SWA KV. Global rows persist across turns; SWA ring layers resume live when the sliding window is still resident, otherwise restore a host-RAM ring snapshot saved at prompt/hinted boundaries. Supports INT8 and BF16 raw ring K/V transforms, LRU caps, and `LOOM_PREFIX_DEBUG` tracing. Disabled while a draft companion is loaded.
- **Serving & chat** (`b54153a`): `ChatTemplateKind::Muse` Harmony-style rendering (`<|start|>`/`<|message|>`/`<|eot|>`, `to=self` reasoning, commentary/user recipients, reasoning strength, `current_date`/`cutoff_date`, `<atem:function_calls>` tool definitions/calls, deferred tools), `parse_muse_tool_calls`, streaming and non-streaming Muse segment routing in `loom_serve` (reasoning to self, text to commentary/user, tool calls as function_call items), `reasoning.effort` mapping, Muse sampling preset, and `generation_config` EOS merge (`<|eot|>`) in the packer/runtime for existing `.loom` packs.
- **Packing & calibration** (`e67e24e`, `84cc0d6`, `2a3aa51`): Muse Glimmer packing CLI coverage, `--skip-vision`, and calibrator support for nested `model.language_model` names, weightless normed embeddings, centered RMSNorm with `post_norm_eps`, weightless Q/K norm + `qk_scale_factor`, elementwise attention gating, per-layer RoPE/NoPE and sliding/full attention, plus LFM3 gated attention and multimodal config parsing.
- **Measured (Muse Glimmer 1024-token prefill):** `~634 ms -> ~588 ms` with the INT8 WMMA prefill path and **`389.9 ms` (`2,626 tok/s`)** with opt-in `LOOM_MUSE_ROW_SCALE=1` (main GEMM `101.6 -> 160.1 TOPS`, logit cosine `0.99994`, identical top-1/top-5/greedy tokens). Earlier INT8 KV / prefill work improved 1024-token prefill `~2.8x`; `--offload-embeddings` model load dropped `~7.45 s -> ~2.2 s` with pipelined weight loads.

### INT3 (`INT3-G32` / `INT3-G64`, LLOYD3NZ) Quantization

- **Codec, container & packer** (`f707526`, `d3f3933`, `63015ea`, `46b8d7c`):
  - New `LLOYD3NZ` 3-bit sign-magnitude Lloyd-Max dtype (4 positive FP32 magnitudes + E4M3FN g32/g64 scale + optional FP16 `channel_smooth`), stored as `lloyd3nz_g32_*` / `lloyd3nz_g64_*` QMET entries, with `packed lloyd3nz_bp21_u32x3` packing.
  - User-facing names **`INT3-G32` / `INT3-G64`** (accepts `int3`, `int3_g32`, `int3_g64`, legacy `lloyd3nz` in quant rules/dtype parsing); `loom_inspect` shows `INT3-Gxx` with raw codec, rotation, scale, codebook, and optional smooth tensor.
  - Easy packer modes: `--quant int3_g32` / `--quant int3_g64` (also `--quant int3 --group-size 32|64`) quantize attention, dense/shared MLP, and stacked routed experts, keeping embeddings/norms/routers dense and defaulting `lm_head` to BF16 (or INT8 for MoE / `--quant-lm-head`). Shape-ineligible weights fall back to dense; `--quant-rules` overrides remain first-match.
  - `--quant-rules` / `--tensor-types` support `dtype=int3|int3_g32|int3_g64`, `group_size` (32/64), `rot_block`, `rot_seed`, `qmin`, `mse_clip`, `smooth`, `smooth_file`; smooth vectors are deduplicated across identical tensors.
  - Container spec updated (`docs/LOOM_CONTAINER_SPEC.md`), including `INT3` dtype `106` and `channel_smooth` metadata.
- **Native C++ streaming smooth calibrator** (`92b75a2`, `84cc0d6`, `2a3aa51`):
  - Integrated into `loom_pack` via `--calibrate <text-file>` (or `--calib-ids <csv|file>`), `--calib-tokens`, `--calib-seq-len`, `--calib-alpha`, `--calib-min-hits`, `--calib-device cpu|gpu`, and `--calib-out <dir>`.
  - Streams calibration tokens through the model layer-by-layer to emit smooth vectors for all projections plus `rules_calibrated.json`; supports Llama/Qwen/Mixtral-style dense/MoE, LFM2 shortconv, LFM3 gated attention, and Muse Glimmer layouts.
  - GPU calibration uses the FlyDSL BF16 linear kernels; CPU path is available without HIP.
- **AOT kernels & engine** (`46b8d7c`, `a96a487`, `1ab4ebd`, `615f0db`, `bace5dd`, `2d3a178`, `fe1d8f0`, `4a2fc1a`, `963e3b1`, `2059729`, `92b75a2`, `3b57dac`, `67d4b3e`):
  - Dense GEMV decode and fused QKV with shared-memory signed codebook LUTs and vectorized `Int32x4` X loads; dense projections run near memory-bandwidth limit.
  - Grouped BF16 WMMA MoE prefill (`w13_silu_prep` / `w2`, BM16/BM32 variants), shared-input grouped `w2`, full-stage tier prefill support, fused activation-prep epilogue, and fixed WMMA `group_m` tail swizzle.
  - Engine dispatch for generic/mixed MoE, LFM2 MoE, and ExpertTier offloading; `loom_pack` integrates INT3 pack paths and `loom_inspect` reports codec metadata.
- **Measured (LFM2.5-24B INT3):** 512-token prefill **`~1,256 -> ~115 ms`**; decode step **`5.89 -> ~4.24 ms`** (`~4.05 ms/tok`, `~247 tok/s`), with dense GEMV projections dropping `4.24 -> 3.80 ms`.

### Mixed Per-Projection Expert Dtypes

- **Runtime** (`83b5257`): BF16/INT8/INT4/INT3 routed-expert linear ops (`moe_lin_bf16`, `moe_lin_i8_preq`, `moe_lin_i4_preq`) with 128-bit vectorized ungrouped decode (2 rows/warp, K-unroll, `fdot2` BF16), plus grouped sorted prefill (`moe_align_sort`, 16-pair tiles x 2 rows/warp) for `M >= 64`. Mixed-expert fallback wired into `lfm2_moe` and generic decoder MoE builders when experts are not matching stacked INT4; shared/per-slot configs covered by `test_moe_v2`.
- **Tensor-core grouped prefill** (`cfc1587`, `f71f4d1`): `moe_lin_bf16_wmma` (BM32xBN64xBK64), `moe_lin_i8_wmma` (double-buffered BM64xBN64xBK128), `moe_lin_i4_wmma` (offset-binary nibble BM16xBN128xBK128), later widened to INT4 BM=32 and BF16 BM=64 pair tiles and specialized `pc_pt` / `pc_a128` / `g32_a128` / `g32_a32` variants.
- **Fused epilogues** (`1847212`): new `rmsnorm_quant_out` (RMSNorm + optional RWHT + A8 quant) and `silu_mul_quant_out` (SiLU*up + optional RWHT + A8 quant) kernels/ops; LFM2 MoE mixed path reuses prequantized gate activation when up config matches. Greedy output matches baseline exactly.
- **Measured (mixed-expert MoE pack):** 600-token prefill **`807 -> 174 -> 110 -> 79.3 ms`** (`6,292 -> 7,569 tok/s`); all-INT8 gate/up + INT4 down decode **`3.49 ms/tok` (`286 tok/s`, `9,753 tok/s` prefill)**.

### Dory2 Adaptive Self-Speculative MTP

- **Per-row-count verify graphs** (`8fa08bd`): verify graphs for every `M=2..verify_n` so short or early-stopped drafts no longer pay for unused verify rows.
- **Adaptive policy by default:** optional top1-top2 logit-margin early stop (`LOOM_DORY2_SPEC_MARGIN`, default off) and a `3`-round rolling-acceptance gate (`LOOM_DORY2_SPEC_MIN_ACCEPT=0.55`, `LOOM_DORY2_SPEC_WINDOW=3`) that switches to AR fallback for `32` tokens, then probes speculation again by replaying the fallback tokens through the draft in batched prefill tiers.
- **Escape hatches:** `LOOM_DORY2_SPEC_ADAPT=0` restores the legacy fixed-draft loop; `LOOM_DORY2_SPEC_FALLBACK_WINDOW`, `LOOM_DORY2_SPEC_WINDOW`, `LOOM_DORY2_SPEC_MIN_ACCEPT`, `LOOM_DORY2_SPEC_MARGIN`, and `LOOM_DORY2_SPEC_TRACE=1` diagnostics.
- **Loom phase summary** updated to count replays across all per-`M` verify graphs. `loop_draft` remains optional and off by default; greedy `--temperature 0` is the benchmarked path.

### Expert Offloading, IO & Platform

- **LFM2 MoE expert offloading in ExpertTier** (`77c3c44`): routed experts can offload through ExpertTier with zero-byte planes skipped; engine wiring covers LFM2 MoE paths.
- **Windows single-HIP-GPU auto-isolation** (`673b7af`): automatically isolates a single HIP GPU for MoE offloading on Windows (prevents cross-adapter issues with iGPU + discrete GPU), plus a guard for the 7 GiB dual-adapter cap. Opt-out envs `LOOM_DISABLE_GPU_ISOLATE=1` / `LOOM_GPU_REEXEC`.
- **Pipelined filtered `.loom` weight loads** (`2be39dd`): triple-buffered pinned DMA pipeline coalesces kept tensor ranges and seeks over skipped gaps, with `SeqFileReader` support for `read_tensor_bytes`; byte-parity covered by `test_loom_container`.
- **FlyDSL 0.6.1** (`fd185d5`): updated wheel/requirements and recording of tuned runs; AOT manifest grows to **346 kernel entries**.
- **DFlash2 acceptance fix** (`490579c`): preserve epilogue multiply association in `linear_i8_w8a8` so DFlash2 acceptance matches reference numerics.
- **Tests:** added `test_lloyd3nz`, `test_lloyd3nz_quant`, expanded `test_moe_v2`, `test_kv_cache`, `test_chat_template`, `test_loom_container`, `test_loom_pack_cli`; CTest now registers **35 tests**.

### Serving UX & Logging

- **Muse serving** (`b54153a`): `ChatTemplateKind::Muse`, Harmony-style rendering, `atem` tool-call parsing, stream router, `reasoning.effort`, Muse sampling preset, and `generation_config` extra EOS merge.
- **Draft stats logging** (`adedc93`): when no drafter is active, `loom_serve` request logs and `loom_run` output now always show **`draft=0/0 (0.0%, 0.00 acc/rnd, 0 rnd)`**; serve stats JSON and aggregate counters are normalized to zero as well.
- **`loom_inspect`**: reports `INT3-G32`/`INT3-G64` codec details (`rot`, `scale`, `codebook`, optional `smooth`).

### Perf Dashboard Deprecated & Removed (`dede9a4`)

- Deleted `.github/workflows/pages.yml` (GitHub Pages deploy), `tools/run_perf_dashboard.ps1`, and `docs/perf/` (`history.json`, `index.html`).
- Removed the README dashboard badge and AGENTS documentation; historical dashboard data remains in git history.
- Use `bench_attn --json`, `loom_bench`, and `--profile` directly for performance measurements.

---

## Measured Performance Summary (RX 9070 XT `gfx1201`, `v0.0.8-alpha`)

| Workload | Metric | Result |
|---|---|---:|
| Muse Glimmer 1024-token prefill | INT8 WMMA prefill path | `~588 ms` (from `~798 ms`) |
| Muse Glimmer 1024-token prefill | `LOOM_MUSE_ROW_SCALE=1` | **`389.9 ms` (`2,626 tok/s`)**, GEMM `160.1 TOPS` |
| Muse Glimmer `--offload-embeddings` load | Pipelined filtered load | `~7.45 s -> ~2.2 s` |
| Muse Glimmer 1.8k-token raw prompt | BF16 KV split-K decode | `23.78 -> 43.32 tok/s` (INT8 `44.65`) |
| LFM2.5-24B INT3 | 512-token prefill | `~1,256 -> ~115 ms` |
| LFM2.5-24B INT3 | Decode step | `5.89 -> ~4.24 ms` (`~4.05 ms/tok`, `~247 tok/s`) |
| Mixed-expert MoE pack | 600-token prefill | `807 -> 79.3 ms` (`7,569 tok/s`) |
| Mixed-expert MoE pack | All-INT8 gate/up + INT4 down | `3.49 ms/tok` (`286 tok/s`), `9,753 tok/s` prefill |
| Inherited baselines (unchanged from `v0.0.7-alpha`) | Dory2 AR `K=4` / LFM2.5-8B+DSpark / LFM3-VL DFlash2 / Inkling `128k` | `64.64 tok/s` / `349.79 tok/s` / `1,064.43 tok/s` / `50.6 tok/s` |

See `README.md` for full per-model tables and commands.

---

## Known Limitations

- **Perf dashboard removed:** no automated cross-session regression gating or published throughput dashboard in this release. `docs/perf/` and `tools/run_perf_dashboard.ps1` are gone; retrieve older data from git history if needed.
- **Muse Glimmer limits:** in-VRAM prefix reuse is disabled while a draft companion is loaded; `LOOM_MUSE_ROW_SCALE=1` is opt-in (default path is exact per-g32). Muse is validated on the Glimmer 1.5 text path; vision packing is skipped via `--skip-vision` (text-only). `head_dim=128` and `model.layer_types` metadata are required.
- **INT3 limits:** `INT3-G32`/`INT3-G64` retain embeddings/norms/routers dense; shape-ineligible weights fall back to dense. Calibrated smooth vectors require `loom_pack --calibrate` (or explicit `smooth_file` rules); the calibrator natively supports Llama/Qwen/Mixtral, LFM2/LFM3, and Muse layouts (other architectures are rejected).
- **Dory2 `loop_draft` (MTP):** optional and adaptive by default; high-acceptance spans can speed up, while low-acceptance spans fall back to AR. Verification is lossless relative to the batched verifier, but batched `M=draft_cap+1` rows can diverge from AR `M=1` greedy output on near ties. Benchmarked with greedy `--temperature 0`.
- **Dory2 prefix cache:** host-RAM LRU entries keyed by loop count, draft-loop count, and `--last-loop`; `LOOMKV02` files are not readable by older builds.
- **Dory2 validation:** covered by kernel/op unit tests and coherent generation on the packed INT8 checkpoint; full Hugging Face logit/eval parity is not automated.
- **Inherited limits:** LFM2.5-8B-A1B BF16 KV only; Inkling DFlare MTP caps `draft_cap 8 -> 0` with `--expert-cache-gb 0.42` (use AR); `LOOM_NVFP4_FP8_WMMA=1` remains experimental; LES disabled on Inkling and bypassed under `gpu_paging=1`; LFM3-Omni remote image URLs, compressed non-WAV audio, interleaved text+speech, and quantized `.vloom`/`.aloom` execution are not wired yet.
- **Tested on:** Windows x64 + ROCm 7.2 + `gfx1201` (RX 9070 XT) only.

---

**Full Changelog:** [`v0.0.7-alpha...v0.0.8-alpha`](https://github.com/Thenukegun10x/Loom/compare/v0.0.7-alpha...v0.0.8-alpha)
