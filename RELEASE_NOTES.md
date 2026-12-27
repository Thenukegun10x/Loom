# Loom 0.0.3-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This release adds **Inkling-2-Mini**, MoE expert offloading with GPU-managed paging and LES, lossless NVFP4 support, DFlash/FP8 packing improvements, and AVX-512 CPU kernels.

---

## Highlights

### New model: Inkling-2-Mini (looped MoE transformer)

- New `inkling2_loop` model path, FlyDSL kernels, runtime graphs, and `loom_pack_inkling` packer.
- Looped transformer with Attention Residuals, MessageGate, shortconv, GQA-3 Split-K SDPA, and chunked prefill with padded-tail buckets.
- Lossless **NVFP4** experts for `L0-19` kept resident in VRAM; **INT8** `L20-23` epilogue experts offloaded to pinned host RAM.
- Packed `inkling-2-mini-nvfp4-rwht.loom` is ~16.5 GiB and runs on 16 GB cards with offloading (`--expert-cache-gb 0.42 --offload-embeddings --kv-dtype int8`), with ~11.8 GB resident weight footprint.
- Same file can run fully resident on 32 GB cards (e.g. Radeon AI PRO R9700) by omitting both offload flags; resident mode binds the `L20-23` INT8 experts directly from VRAM.
- Optional **`g32_fp16` INT8 KV cache** for Inkling (`--kv-dtype int8`), 136 B vs 256 B BF16 per head/token (1.88x smaller).
- Layer-major group-staged prefill for offloaded epilogue layers, with double-buffered expert-group DMA and shared arena/workspace.
- Added Inkling chat template (`Inkling2`) and tokenizer/chat-template support.

### MoE expert offloading and paging

- `--expert-cache-gb <GB>` enables routed-expert offloading to pinned host RAM with a VRAM cache; `--gpu-paging auto|on|off` selects paging mode.
- **GPU-managed single-graph paging** (`gpu_paging=1`, default for Inkling): FlyDSL `moe_page_remap@v2` planner resolves routed IDs on-GPU with no host sync and copies misses from mapped pinned RAM, keeping decode in one HIP graph launch.
- **Halving-LFU eviction (`hl=32`, LRU tie-break)**: per-expert saturating counters `[0..15]` are halved every 32 calls. On Inkling-2-Mini (`13` slots), this cuts H2D bytes by **8.5-12.7%** and raises hit rate by **+3.5-5.8 pp** vs pure LRU.
- Mapped pinned host slabs for zero-bounce H2D DMA; filtered `.loom` loading keeps offloaded tensors out of the VRAM weight slab.
- Batched 128-bit D2D gather/scatter kernel for direct-pool sparse verification, plus hit self-eviction fix and automatic direct-pool verify selection.
- **`--offload-embeddings`** pins the untied BF16 input embedding table in RAM for all supported models (even when fully resident); on Inkling it is auto-enabled when `--expert-cache-gb > 0`.
- **Host-hooked decode paging (`--gpu-paging off`)** uses CPU-side `ExpertTier` slot resolution with 2-hit promotion and optional scratch slots. It now works on Inkling too (hooks attach only to offloaded INT8 `L20-23` routes); it is slower than GPU-managed paging but useful for debugging/comparison and for LES on generic MoE models.

### LES (Look-ahead Expert Prefetch)

- Auto-tuned speculative next-layer expert prefetch for generic MoE CPU-hook decode (e.g. MiniCPM5-15B-A2.5B with `--gpu-paging off`), controlled by `--les-k` and `--les-max-copy`.
- Uses layer `L`'s already-normalized MLP input to predict layer `L+1`'s router IDs, overlaps D2H with layer `L`'s router, and queues predicted expert H2D behind layer `L`'s compute on a dedicated copy stream.
- Self-calibrates against measured PCIe H2D bandwidth, compute shadow, and observed prefetch precision.
- LES is disabled on Inkling (`les_k=0`) and bypassed under `gpu_paging=1`; an experimental single-graph `online_sgd` LES prototype is available via env-gated `LOOM_LES_PROTO` for ablation.
- `LOOM_TRACE_EXPERTS=<path>` dumps per-layer router logits/IDs and hidden taps for offline cache/LES analysis.

### Lossless NVFP4 and quantization kernels

- Lossless NVFP4 codec: E2M1 weights + FP8 E4M3 group-16 scales + per-expert outer scale folded at pack time.
- Grouped lossless BF16 WMMA NVFP4 MoE prefill kernels and tuned W4A8/NVFP4 decode kernels.
- **Lossless row-delta packing for NVFP4 FP8 scales** (`PackedFP8RowDelta`, 4/6/8-bit delta bitpacking with per-row offsets); reduces Inkling `L0-19` scales from **1.19 GiB to ~0.70 GiB** (~0.47 GiB saved) with bit-exact decode/WMMA parity.
- Autotuned Inkling NVFP4/INT8 MoE GEMV decode path wired into `dispatch_v2.json`.
- Optional offline RWHT-128 rotation for dense INT8 linears.
- AVX-512 CPU kernels for validation/CPU-only builds: **W8A8 (VNNI)** and **W4A8** linear kernels with tests and benchmarks.

### DFlash and FP8 packing

- Qwen3 DFlash draft support, including per-head `q_norm`/`k_norm` and the pure DFlash (`markov_rank=0`) verify path.
- Device-side argmax for pure DFlash draft tokens; `loom_run` logs the actual drafter type (DFlash/DSpark).
- `loom_pack` supports FP8 E4M3 source weights with 128x128 `scale_inv` for INT8/INT4/BF16 outputs, plus BF16 FP8 `scale_inv` tensor handling.
- Single-file safetensors scanning and nested `dflash_config` draft parsing.

### CLI, runtime, and container

- Added `--prompt-file <path>` to `loom_run` for long UTF-8 prompts without Windows CLI length limits.
- Added `--expert-cache-gb`, `--gpu-paging`, `--offload-embeddings`, `--les-k`, and `--les-max-copy` to `loom_run` / `loom_serve`.
- `.loom` container additions are additive: NVFP4 (`dtype=105`, `PackedNVFP4K`) and `PackedFP8RowDelta` scale layout, plus filtered loading helpers. Existing dense/INT4/INT8 containers continue to load.
- Per-node event profiling for hooked graphs; executor node-hook move/copy fixes.

---

## Measured performance

RX 9070 XT (`gfx1201`, 16 GB), greedy (`--temperature 0`), sequential runs with no competing GPU processes, `inkling-2-mini-nvfp4-rwht.loom`, INT8 KV, `--offload-embeddings`.

| Workload | Cache | Prefill | Decode | Hit rate / KV |
|---|---|---:|---:|---:|
| `APACHE-2.0.txt` (`2,631` tok, `ms=4096`, `c768`, 255 dec) | `0.42 GB` (13 slots, `hLFU32`, `gpu_paging=1`) | 3,639.0 tok/s (723.0 ms) | **71.25 tok/s** (14.04 ms/tok) | **60.1%** / 174.5 MB |
| C++20 SPSC prompt (`49` tok, `ms=4096`, `c768`, 255 dec) | `0.42 GB` (13 slots, `hLFU32`, `gpu_paging=1`) | 272.5 tok/s (179.8 ms) | **73.02 tok/s** (13.69 ms/tok) | **61.4%** / 174.5 MB |
| `APACHE-2.0.txt` (`2,631` tok, `--gpu-paging off`) | `0.42 GB` (13 slots, host-hooked) | 3,661.7 tok/s (718.5 ms) | 64.51 tok/s (15.50 ms/tok) | 55.1% / 174.5 MB |
| C++20 SPSC prompt (`56` tok, `--gpu-paging off`) | `0.42 GB` (13 slots, host-hooked) | 306.6 tok/s (182.6 ms) | 67.46 tok/s (14.82 ms/tok) | 59.8% / 174.5 MB |
| Long context (`14,978` tok, `ms=16384`, `c768`, 23 dec) | `0.26 GB` (8 slots, LRU, `gpu_paging=1`) | 4,228.5 tok/s (3,542.2 ms) | 56.06 tok/s (17.84 ms/tok) | 41.4% / 384.5 MB |
| Ultra-long (`29,954` tok, `ms=32768`, `c512`, 23 dec) | `0.26 GB` (8 slots, LRU, `gpu_paging=1`) | 1,009.5 tok/s (WDDM spill) | 51.62 tok/s (19.37 ms/tok) | 41.4% / 664.5 MB |

- Host-hooked `--gpu-paging off` decode is ~9% slower than GPU-managed `hLFU32`, with unchanged prefill.
- At 14,978 tokens, switching KV from BF16 to `g32_fp16` INT8 saved ~315 MB VRAM and eliminated WDDM prefill spilling (`859.5 -> 4,228.5 tok/s`, 4.92x faster prefill).
- On `APACHE-2.0.txt`, 24/24 greedy tokens matched between INT8 KV and BF16 KV.

---

## Known limitations

- **Inkling-2-Mini:** AR only (no companion draft/MTP head); LES disabled; host-hooked `--gpu-paging off` works but is slower and does not capture a HIP graph; 30k-token prompts on 16 GB cards sit at the WDDM prefill spill boundary; full HF eval suite is not automated.
- **Resident Inkling mode:** requires ~17 GiB VRAM; Radeon AI PRO R9700 32 GB is binary-compatible (`gfx1201`) but untested on hardware.
- **LES:** generic MoE CPU-hook decode only; disabled on Inkling and bypassed under `gpu_paging=1`; `LOOM_LES_PROTO` is experimental and off by default.
- **Zaya alpha:** single-forward diffusion supports 16 mask canvas rows + 8 verify rows + 8 draft steps; sampled draft verification is host-side; `/v1/chat/completions` is not implemented (Responses API only); Zaya tool parsing is incomplete.
- **Platform and validation:** tested on Windows x64 + ROCm 7.2 + `gfx1201` only; validation is focused kernel parity plus coherent real-checkpoint outputs, not a complete logit-parity/eval suite.
