# Loom 0.0.7-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This release adds **Dory2.0-4B support** (`dory2`: NVIDIA Nemotron Labs looped hybrid Gated DeltaProduct + attention, `K = 1..8` loops, `--last-loop` shared recurrent KV, optional self-speculative `loop_draft` MTP which is typically slower than AR), **hybrid prefix caching** (in-memory checkpoints, host-RAM multi-slot LRU, and `LOOMKV02` disk cache), a **shared workspace buffer across serialized executables**, and a **Dory2 vendor sampling preset**, plus packer upgrades (`--quant-rules` overrides and FP8 `.weight_scale` support) and compact LFM KV allocation.

---

## Highlights

### Dory2.0-4B Support (`009cc3d`–`d0a4e2b`)

- **Architecture (`4ea5d08`, `f647aee`):** NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 is a 4B looped hybrid model: `14` input layers → `24` shared recurrent layers looped `K` times (default `4`) → `14` output layers, no RoPE (`NoPE`), `relu2` MLP, Gated DeltaProduct linear attention (`DK=64`, `DV=32`, `m=3` Householder steps, `KH=8`, `VH=96`) alternating with GQA-3 full attention (`D=128`, `KVH=8`).
- **Packer / config / tokenizer (`4ea5d08`, `009cc3d`):** Dory2 fields in `config.json` and `.loom` `META`, INT8 auto policy (BF16 loop-conditioning/adapters/norms/embeddings, `.mixer.` routing, GDP `z/a/b_proj` quantization), `generation_config.json` extra-EOS merge, and `SplitKind::Dory2Regex` tokenizer (exact HF tokenizer ID parity on 8 test strings). Packs to a verified **4.38 GiB INT8 `.loom`** (1,006 tensors).
- **Looped decoder graph & fused ops (`2f7a939`, `7372439`, `13601c7`, `f332241`, `601ae8b`, `d0a4e2b`):**
  - Added `core.dory2_gdp@v2` / `core.dory2_gdp_snap@v2`, `core.dory2_conv1d_silu[_vkq][_snap]@v2`, `core.dory2_gated_rmsnorm@v2`, `core.relu2@v2`, `core.dory2_adapter_down@v2`, and `core.dory2_adapter_up@v2`.
  - Single-launch fused `adaln+adapter` kernel for `M=1` decode; shared RWHT INT8 activation quant and fused `qkv_preq` projections; fused `relu2_rwht_quant_a8`.
  - Added GQA-3 `D=128` decode kernels and fixed `kv_i8` per-group `q_scale`.
  - Fused adapter prefill (`core.dory2_adapter_down/up`, `M>=128`) reduced the adapter path `~10.3 ms → ~7.9 ms` at `M=1024` (`~1.0%` wall, `~1.8%` event-sum).
- **GDP kernels & dispatch (`c1eed48`, `7fcb9ce`, `e4baf9d`, `c4b0cd7`, `0786ae1`):**
  - Coalesced GDP decode and 3-stage `T_WS` WY prefill kernels replace `W_WS`/`U_WS` prefill; `M>=2` routes to `T_WS`; fused `conv1d_vkq`.
  - Tuned INT8 WMMA thresholds, reordered epilogue loop, and `qkv_wmma` dispatch.
- **Runtime flags (`29cbfeb`, `2c557a0`, `d008f5b`, `68a3b9c`, `29cbfeb`):**
  - `--loops <1..8>` / `LOOM_DORY2_LOOPS` for per-request recurrent loop count.
  - `--last-loop` / `LOOM_DORY2_KV_MODE=last_loop|per_loop` shares one KV slot across loops (`2.5×` smaller KV at `K=4`: `6` vs `15` slots, `96` vs `240 MB`).
  - Optional self-speculative `loop_draft` (MTP; typically slower than AR) via `--draft-loops <1..loops-1>` / `--draft-cap <1..8>`: drafts at `1` loop, verifies at `loops` with GDP/conv snapshots and `M=2` RecAndOut catch-up after a fully accepted round; reuses `input_layers 0..13` across draft/verify/catch-up.
- **Profiling (`src/runtime/engine.cpp`):** added per-node Dory2 profile sections `dory2 draft M=1`, `dory2 draft M=2`, and `dory2 verify M=<draft_cap+1>` (usable via `--profile` and `LOOM_PROFILE_SECTIONS`).
- **Chat template (`2f7a939`):** `ChatTemplateKind::Dory2` — `# Tools` / `<tools><function=...><parameter=...>` rendering, `<|im_start|>` turns, thinking enabled by default, strips history thinking before the last user message, and accepts the `developer` role as system.
- **Sampling preset (`7ebafd0`):** registered `dory2` (`NVIDIA Nemotron Labs`, `temp 1.0`, `top_p 0.95`).

### Hybrid Prefix Caching & Developer Role (`ddaca39`, `7ccf1aa`)

- **In-memory hybrid checkpoints (`ddaca39`):** `GenerateRequest::prefix_checkpoints` / `LoomEngine` save KV checkpoints at hybrid boundaries (system+tools and pre-generation history) and reuse the longest matching prefix even when chat history thinking is truncated (Dory2 / LFM3 / Zaya). `loom_serve` emits those boundaries automatically and reports `cached_tokens` / `prefix_cache_hit_rate` in `/v1/responses`.
- **`LOOMKV02` disk cache (`ddaca39`):** extends disk prefix caching to hybrid models (Dory2 per-loop/last-loop KV, Dory2 draft KV, DFlash2, DFlare, companion draft context, Inkling INT8 KV) with integrity checks; still reads legacy `LOOMKV01` files.
- **Host-RAM multi-slot LRU cache (`7ccf1aa`):** parked conversation KV slots in pinned host RAM (`LOOM_PREFIX_CACHE_RAM_MB`, default `2048`, `0` disables, max `8` slots) restore the closest multi-turn prefix across conversations; Dory2 entries are keyed by loop count, draft-loop count, and last-loop mode.
- **Developer role (`7ccf1aa`):** `developer` is treated like `system` for `instructions` overrides and prefix checkpoint boundaries.
- **Measured (`dory2.0-4b-int8.loom`, K=4 AR, 4,045-token prompt, `--prefix-cache`):** cold prefill `584.0 ms` (`6,926.5 tok/s`); exact cache hit `170.6 ms` (`23,706.9 tok/s`, **3.4×** faster end-to-end); extended prompt with `8` new tokens `199.3 ms` (`20,337.4 tok/s`) after reusing `4,045` cached tokens. Cache file: `~283 MiB` for `4,045` tokens (`240 MB` per-loop KV at `K=4`).

### VRAM Fix: Shared Workspace Across Serialized Executables (`80640a2`)

- Graph `Executable`s that run serially can share one workspace buffer (`graph.hpp`, `executor.cpp`, `engine.cpp`) instead of each reserving its own; reduces peak workspace/VRAM overhead on models with multiple serialized graphs (e.g. Dory2 draft/verify/catch-up, prefix restore paths).

### Packer: `--quant-rules` Overrides & FP8 Scale Support (`009cc3d`)

- **`--quant-rules <file.json>` / `--tensor-types`:** first-match-wins ECMAScript regex overrides with per-tensor `dtype`, `group_size`, `rot_block`, `rot_seed`, `qmin`, and `mse_clip`, with validation and match logging; supports stacked 3D MoE experts as INT4, INT8, or dense BF16 and honors `lm_head` rules when synthesizing tied embeddings.
- **FP8 source packing:** added `compressed-tensors` `<prefix>.weight_scale` fallback and per-member FP8 block scales for stacked MoE tensors.

### Compact LFM KV Allocation (`aa41506`)

- Allocates KV cache slots only for attention layers on `lfm2_moe` and `lfm3` (`4×` smaller KV on LFM2.5-8B/24B, `2.18×` smaller on LFM3-VL/Omni), remapping attention layers sequentially to compact slots in the LFM2/LFM3 and DFlash2 `kv_tree_compact` graph builders, with prefix-cache save/load guarded against compact hybrid KV caches.

---

## Measured Performance (RX 9070 XT `gfx1201`, `v0.0.7-alpha`)

### Dory2.0-4B (`dory2.0-4b-int8.loom`, BF16 KV, greedy, `--max-seq 4096 --chunk-size 1024`, 321-token raw prompt, 64 new tokens with `--ignore-eos`)

| Workload | Prefill (`321` tok) | Decode | KV / Notes |
|---|---:|---:|---:|
| AR `K=1` (`--loops 1`) | `35.8 ms` (`8,977.8 tok/s`) | **`142.13 tok/s`** (`7.04 ms/tok`) | `6` KV slots (`96 MB`), state `18.7 MB` |
| AR `K=2` (`--loops 2`) | `52.0 ms` (`6,171.5 tok/s`) | `101.71 tok/s` (`9.83 ms/tok`) | `9` KV slots (`144 MB`), state `27.7 MB` |
| AR `K=4` (`--loops 4`, default) | `82.9 ms` (`3,871.1 tok/s`) | `64.64 tok/s` (`15.47 ms/tok`) | `15` KV slots (`240 MB`), state `45.6 MB` |
| AR `K=4` + `--last-loop` | `82.8 ms` (`3,875.7 tok/s`) | `64.60 tok/s` (`15.48 ms/tok`) | **`6` KV slots (`96 MB`, `2.5×` smaller)** |
| `K=4` + `loop_draft` (`--draft-loops 1 --draft-cap 3`) | `115.8 ms` (`2,772.5 tok/s`) | **`99.32 tok/s`** (`10.07 ms/tok`, **1.54×** vs AR) | `100.0%` accept (`48/48`), `3.00 tok/round`, `16` rounds on this repeated-text prompt; **optional MTP — typically slower than AR** |

- Short-prompt prefill has a fixed graph/setup floor: a 34-token chat prompt measures `~53 ms` (`~640 tok/s`), dominated by that floor rather than batch throughput; 321-token prefill is `3.9–9.0k tok/s` depending on loop count, and ~6.5k tokens reaches `~8.1k tok/s`.
- Model load: `922.3 ms` for `1,006` tensors (`4.37 GB`), decode graph `1,236` nodes, HIP graph enabled (`replays=63/63`).
- Prefix cache (`K=4`, 4,045-token prompt): `584.0 ms` cold → `170.6 ms` exact hit (`23,706.9 tok/s`, **3.4×** faster); `8`-token extension `199.3 ms` (`20,337.4 tok/s`) with `4,045` cached tokens.
- Sampling both `--kv-dtype bf16` and `--kv-dtype int8` works; measurements above use BF16 KV.

### Inherited baseline highlights (unchanged from `v0.0.6-alpha`, see `README.md`)

- LFM2.5-8B-A1B + DSpark: `capital` `349.79 tok/s` (`8.72 ms/round`), `6k` `427.35 tok/s` (`9.00 ms/round`, `9,908.5 tok/s` prefill).
- LFM3-VL-2B BF16 DFlash2: `1,064.43 tok/s` short code; INT8 KV `128k` decode `169.0 tok/s` (`3,264 MB` KV).
- Inkling-2-Mini: `128k` INT8 KV prefill `2,988 tok/s`; decode `50.6 tok/s` (no spill).

---

## Known Limitations

- **Dory2 loop count:** `--loops` is fixed per engine/process (restart `loom_serve` or pass `--loops` to change compute budget); no per-request loop switching yet.
- **Dory2 `loop_draft` (MTP):** optional but **typically slower than AR** — omit `--draft-loops`/`--draft-cap` for normal use. Requires `--loops >= 2`; verification is lossless relative to the batched verifier, but because verify runs `M = draft_cap + 1` rows, greedy sequences can diverge from AR `M=1` on near ties (on the prime-function prompt, AR and `loop_draft` diverged at generated token 21 with coherent output for both). Benchmarked with greedy `--temperature 0`.
- **Dory2 prefix cache:** host-RAM LRU entries are keyed by loop count, draft-loop count, and `--last-loop`; changing those invalidates cached entries. `LOOMKV02` files are not readable by older builds (new builds still read `LOOMKV01`).
- **Dory2 validation:** covered by kernel/op unit tests (`test_dory2_gdp`, `test_dory2_ops`, `test_dory2_sdpa_g3`) and coherent generation on the packed INT8 checkpoint; full Hugging Face logit/eval parity is not automated.
- **Inherited limits:** LFM2.5-8B-A1B BF16 KV only; Inkling DFlare MTP caps `draft_cap 8 → 0` with `--expert-cache-gb 0.42` (use AR); `LOOM_NVFP4_FP8_WMMA=1` remains experimental (slower and higher error than BF16 WMMA on `gfx1201`); LES disabled on Inkling and bypassed under `gpu_paging=1`; LFM3-Omni remote image URLs, compressed non-WAV audio, interleaved text+speech, and quantized `.vloom`/`.aloom` execution are not wired yet.
- **Tested on:** Windows x64 + ROCm 7.2 + `gfx1201` (RX 9070 XT) only.
