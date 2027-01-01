# Loom Inference Engine

[![Latest Release](https://img.shields.io/github/v/release/Thenukegun10x/Loom?include_prereleases&style=flat-square)](https://github.com/Thenukegun10x/Loom/releases)

**Loom** is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Model weights are packed into a single `.loom` container with quantization metadata, tokenizer, and chat template embedded. Production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

> **Status: 0.0.8-alpha.** Current focus is **Dory2.0-4B** (`dory2` looped hybrid GDP+attention with `--loops`, `--last-loop` shared recurrent KV, and adaptive self-speculative `loop_draft` MTP), **INT3 (`INT3-G32`/`INT3-G64`)** quantized weights with mixed per-projection expert dtypes, and **Muse Glimmer 1.5** text runtime, **LFM2.5-8B-A1B** (`lfm2_moe` + DSpark, flat `8.5–9.0 ms/round` across `14–6.8k` ctx), **Inkling-2-Mini** (looped MoE transformer with NVFP4/INT8 offloading, AVX-512 `--cpu-miss`, DFlare MTP, and 128k INT8 KV), **LFM3-Omni-2B** (end-to-end text, vision, audio input, and 24 kHz speech output), **LFM3-VL-2B** (AR + DFlash2 speculative decoding, BF16 & INT8 KV up to 128k+), Zaya-1.5-8B (AR + single-forward diffusion), MiniCPM5-15B-A2.5B (AR + DSpark), and MiniCPM5-2B (Llama-style dense transformer) on AMD RDNA 4 (`gfx1201`, RX 9070 XT). See [Known limitations](#known-limitations) before using in production.
>
> *Note: Loom is an independent project and is not affiliated with AMD's HRX ("Loom") compiler/IR stack.*

---

## Highlights

- **AOT FlyDSL kernels:** `@flyc.kernel` / `@flyc.jit` kernels are compiled ahead of time via `tools/compile_aot.py` into native `.obj` files with embedded HSACO (`346` manifest kernel entries).
- **Zero-runtime-Python execution:** `loom_run` and `loom_serve` are standalone statically-linked (`/MT`) binaries (~4.4–4.6 MB). No Python, FlyDSL, or VC++ Redistributable required at runtime — only `amdhip64_7.dll` (bundled in the release ZIP or from ROCm 7.2) and the AMD GPU driver.
- **Single-file `.loom` models:** Metadata, tensor index, quant descriptors, tokenizer, chat template, and aligned tensor data in one file.
- **Quantized weights:** Symmetric INT8 (per-row scales, optional offline RWHT-128 rotation), grouped INT4 W4A8 kernels, **INT3 (`INT3-G32`/`INT3-G64`, LLOYD3NZ)** with optional streaming smooth calibration (`loom_pack --quant int3_g32 --calibrate <corpus>`), mixed per-projection expert dtypes, and lossless NVFP4 MoE kernels (BF16 WMMA prefill + decode), plus vectorized INT8 MoE and quantized LM head paths.
- **MoE expert offloading & GPU-managed paging:** Offload routed experts to pinned host RAM with a configurable VRAM cache (`--expert-cache-gb`), optional pinned input embeddings (`--offload-embeddings`), mapped zero-bounce H2D DMA, and single-graph **halving-LFU (`hl=32`, LRU tie-break)** GPU-side paging (`gpu_paging=1`).
- **LES (Look-ahead Expert Prefetch):** Speculative next-layer expert prefetching overlapped behind layer compute and auto-tuned against PCIe H2D bandwidth, compute shadow, and online hit precision (see [Expert offloading & LES](#expert-offloading--les-look-ahead-expert-prefetch)).
- **HIP Graph decode:** Static graph capture/replay for decode; chunked prefill with padded-tail graph reuse.
- **Built-in serving:** OpenAI Responses-compatible HTTP/SSE server with native tool-call rendering, parsing, streaming hold-back, and reasoning/answer splitting for **Dory2.0-4B**, **LFM2/LFM2.5**, **LFM3-VL/Omni**, **Inkling-2-Mini**, **Muse Glimmer 1.5** (`to=self` reasoning, commentary, `<atem:function_calls>`, reasoning effort), and MiniCPM5/ChatML models, plus hybrid prefix caching (in-memory checkpoints + host-RAM multi-slot LRU + `LOOMKV02` disk cache).
- **Muse Glimmer 1.5 support (30B INT3):** 52-layer hybrid decoder (`39` sliding-window-2048 layers + `13` full-attention layers, GQA `32` query / `2` KV heads, `D=128`, centered RMSNorm, weightless Q/K norm, gated attention, per-layer RoPE/NoPE, final logit softcap `20`). Packed to a calibrated `INT3-G32` `.loom` (`~12.76 GiB`, INT4 `lm_head`), with hybrid SWA KV rings (`BF16` or `INT8`), in-VRAM prefix reuse, optional resident DFlash2 draft, Muse chat template (`to=self` reasoning/commentary, `<atem:function_calls>` tool calls, reasoning effort), and `--offload-embeddings` to pin the 2.5 GiB embedding table to RAM on 16 GB cards.
- **Dory2.0-4B support:** NVIDIA Nemotron Labs looped hybrid Gated DeltaProduct (GDP) + attention model (`14` input / `24` shared recurrent loops / `14` output layers, default `K=4` loops, NoPE, `relu2`, GQA-3 `D=128` + GDP `DK=64`/`DV=32`/`m=3`). Packed to an INT8 `.loom` (`~4.38 GiB`), with `--loops`, `--last-loop` shared recurrent KV, fused loop-conditioning/adapter and GDP kernels, and optional self-speculative `loop_draft` MTP (`--draft-loops`/`--draft-cap`; typically slower than AR).
- **LFM2.5-8B-A1B + DSpark:** Hybrid shortconv (`K=3`) + attention (`D=64`) MoE (`lfm2_moe`), INT8 attn/dense/conv/`lm_head`, INT4 `g32/r128` experts, companion DSpark draft (`rope_interleaved=true`), `D=64` split-KV WMMA attention (`M=2..15`), and dynamic `rem=1/2/4` streaming grouped MoE kernels (`fastgrp`, `cache_mod=3`) reaching `97.4%` of `hipMemcpy` peak (`489.8 GB/s` GU, `548.5 GB/s` DN) while keeping `M>=16` prefill at `~10k tok/s`.
- **Inkling-2-Mini support:** Looped transformer with resident NVFP4 `L0–19` experts (`96×128` BF16 WMMA prefill, packed-scale metadata hoisting, `v_bfi_b32` decode, optional opt-in `LOOM_NVFP4_FP8_WMMA=1`), offloaded INT8 `L20–23` epilogue with double-buffered layer-major group-staged prefill, **zero-copy AVX-512 `--cpu-miss`** expert compute, **DFlare MTP (`inkling2_loop_mtp`)** speculative decoding, Attention Residuals, MessageGate, fused shortconv (`M=1..16`), GQA-3 Split-K SDPA, and `g32_fp16` INT8 KV cache validated cleanly up to **128k (`131,072` max-seq)**.
- **Zaya support (AR + single-forward diffusion):** CCA projection/ring state, fused router with cross-layer EDA state, top-1 MoE experts, partial RoPE, custom chat template, INT8 experts/attention/LM head, plus Zaya single-forward self-speculative decoding (16-row mask canvas, 8 causal verify rows, INT8 diffusion head + rank-256 Markov chain).
- **LFM3-Omni-2B / LFM3-VL-2B (multimodal + DFlash2 + 128k+ KV):** Full end-to-end **vision** (`.vloom`: WIC decode, 14-layer hybrid conv/attn tower with axial 2D RoPE), **audio input** (`.aloom`: WAV decode, Slaney 128-bin log-mel, 17-layer LFM2 encoder), and **audio output** (`.aloom`: 3-layer bidirectional depth decoder with MaskGIT `[4,4,4]` + 8-layer `LiquidCodec` 24 kHz WAV). Supports both BF16 and sliding-window INT8 KV (`1.88×` smaller), BF16 WMMA FlashAttention prefill, and DFlash2 tree speculative decoding with BF16 WMMA Split-K draft/verify.

---

## Supported models

| Model | Architecture | Typical `.loom` file(s) | Speculative decoding | Status (`0.0.8-alpha`) |
|---|---|---|---|---|
| **Dory2.0-4B** | Looped hybrid GDP + attention (`14` input / `24` shared recurrent / `14` output layers, `K=1..8` loops, NoPE, GQA-3 `D=128`) | `dory2.0-4b-int8.loom` (~4.38 GiB) | Optional self-speculative `loop_draft` MTP (`--draft-loops`/`--draft-cap`, drafts at 1 loop, verifies at `K`; typically slower than AR) | Tested (AR `K=1..4`, `--last-loop`, `loop_draft`, tool calls) |
| **LFM2.5-8B-A1B** | LFM2 MoE hybrid (`18` shortconv `K=3` / `6` attn `D=64`, `E=32` top-4) | `lfm2.5-8b-a1b-i4-lmh8.loom` (~5.22 GiB) + `lfm2.5-8b-a1b-dspark-i8.loom` (~344 MiB) | Companion DSpark draft (`--draft`, `rope_interleaved=true`) | Tested (AR + DSpark, BF16 KV, tool calls) |
| **Muse Glimmer 1.5 (30B)** | Muse Glimmer hybrid text decoder (`52` layers: `39` sliding-window-2048 + `13` full attention, GQA 32/2 `D=128`, centered RMSNorm, weightless Q/K norm, gated attention, per-layer RoPE/NoPE) | `muse-glimmer-1.5-30b-int3-g32-calibrated.loom` (~12.76 GiB) + optional `muse-glimmer-1.5-30b-dflash2-i4.loom` (~1.6 GiB) | Optional resident DFlash2 draft (`--draft`, chain verify; disabled prefix reuse) | Tested (INT3-G32, BF16/INT8 hybrid SWA KV, prefix reuse, DFlash2, tool calls) |
| **Zaya-1.5-8B** | Zaya decoder (CCA + router EDA + top-1 MoE) | `zaya-1.5-8b-mtp-i8.loom` (~10.0 GiB) or `zaya-1.5-8b-ar-i8.loom` (~9.3 GiB) | Built-in single-forward diffusion (16-row canvas, 8 verify rows) | Tested (AR + MTP) |
| **Inkling-2-Mini** | Looped MoE transformer (NVFP4 `L0–19`, INT8 `L20–23`, AttnRes, MessageGate, shortconv) | `inkling-2-mini-nvfp4-rwht-packed.loom` (~16.0–16.5 GiB; experts/embed offloaded) | Built-in DFlare MTP (`inkling2_loop_mtp`, GPU `dflare_emb_i8` + Markov step) | Tested (16 GB VRAM w/ offload, `--cpu-miss`, 128k INT8 KV, tool calls) |
| **MiniCPM5-15B-A2.5B** | Generic Llama-style MoE decoder (RMSNorm, RoPE, GQA, SwiGLU) | `minicpm5-15b-a2.5b-i4.loom` (~8.7 GiB) + `minicpm5-15b-a2.5b-dspark-i8.loom` (~441 MiB) | Optional companion DSpark draft (`--draft`) | Tested (AR + DSpark) |
| **MiniCPM5-2B** | Generic Llama-style dense transformer (RMSNorm, RoPE, GQA, SwiGLU) | `minicpm5-2b-i8.loom` (~2.6 GiB) + `minicpm5-2b-dspark-i8.loom` (~341 MiB) | Optional companion DSpark draft (`--draft`) | Tested (AR + DSpark) |
| **LFM3-VL-2B** | LFM3 tri-hybrid text backbone (13 conv / 6 full / 5 sliding attention, sandwich norms, tied 128k embeddings) | `lfm3-vl-2b-i8.loom` (~2.1 GiB) + `lfm3-vl-2b-dflash2-vl-i8.loom` (~386 MiB) | Companion DFlash2 draft (`--draft`, tree verify + BF16 WMMA Split-K) | Tested (AR + INT8 KV + DFlash2 up to 128k+, tool calls) |
| **LFM3-Omni-2B** | LFM3 tri-hybrid text + hybrid vision tower + LFM2 audio encoder + depth decoder + LiquidCodec 24 kHz | `lfm3-omni-2b.loom` + `.vloom` (~361 MiB) + `.aloom` (~615 MiB) (BF16 trio) | AR (text/vision/audio in/out) | Tested (E2E vision, STT, closed-loop TTS→STT, tool calls) |

Other Llama/Qwen-style dense or MoE checkpoints matching the generic decoder's metadata and tensor layout can also run, though only the nine models above are validated.

---

## Expert offloading & LES (Look-ahead Expert Prefetch)

Models whose experts exceed VRAM can keep routed experts in pinned host RAM with a fixed VRAM cache (`--expert-cache-gb <GB>`). Loom supports two decode paging modes:

- **GPU-managed single-graph paging (`--gpu-paging auto|on`, default for Inkling):** A single-WG FlyDSL planner (`core.moe_page_remap@v2` in `kernels/flydsl/expert_page.py`) resolves routed IDs entirely on the GPU with zero host synchronization, copying misses straight from mapped pinned RAM so decode stays one `hipGraphLaunch`. Eviction uses **halving-LFU (`hl=32`, LRU tie-break)**: per-expert saturating counts `[0..15]` are halved every 32 calls to adapt across topic shifts, cutting H2D bytes by **8.5–12.7%** and boosting hit rate by **+3.5–5.8 pp** vs pure LRU on Inkling-2-Mini (`13` slots).
- **Host-hooked decode paging (`--gpu-paging off`):** Uses CPU-side `ExpertTier` with 2-hit promotion + optional scratch slots and **LES**.

### What is LES?

**LES (Look-ahead Expert Prefetch)** is Loom's speculative MoE prefetching mechanism (`--les-k <auto|0|n>`, `--les-max-copy <n>`), adapted from MiniCPM-style look-ahead routing. In naive expert offloading, each MoE layer stalls sequentially: run router → sync IDs to CPU → check cache → DMA missing experts over PCIe → run experts.

LES eliminates part of that stall by **predicting layer `L+1`'s experts inside layer `L`**, with zero extra RMSNorm:

1. **Zero-extra-norm look-ahead:** Layer `L`'s already-normalized MLP input (`n2_L`) is fed directly into layer `L+1`'s router (`mlp.gate.weight`) *before* layer `L`'s own router runs.
2. **Overlapped D2H:** The tiny predicted top-`K` IDs copy back asynchronously behind layer `L`'s router and drain in the same sync already required for layer `L`'s slot lookup.
3. **Shadow-overlapped H2D:** Predicted non-resident experts are queued on a dedicated `copy_stream_` *after* layer `L`'s demand copies, overlapping layer `L+1`'s PCIe transfer behind layer `L`'s GPU compute.
4. **Self-calibrating auto-tune (RAM/PCIe aware):** Rather than hardcoding a fixed prefetch count, Loom measures real PCIe H2D bandwidth and adjacent-layer compute shadow during the first ~20 intervals (`raw_cap = 0.35 * est_shadow_ms * bw_h2d_gbps / expert_mb`, clamped `[0, 4]`), then adjusts the cap live over 128-prefetch windows based on observed precision (`< 0.42` / `< 0.55` / `>= 0.70`).

**Current status:** LES runs on generic MoE CPU-hook decode (e.g., MiniCPM5-15B-A2.5B with `--gpu-paging off`). Host-hooked decode (`--gpu-paging off`) also works on Inkling-2-Mini now, but LES is disabled on Inkling and bypassed under `gpu_paging=1` — see [Known limitations](#known-limitations). Offline causal ablations via `LOOM_TRACE_EXPERTS=<path>` showed that for Inkling's final four offloaded layers (`L20–23`), adjacent-layer shadow (`~0.185 ms`) is shorter than one `7.97 MB` INT8 expert DMA (`~0.295 ms` @ `27 GB/s`), whereas a causal `online_sgd` predictor over `L0–15` router logits feeding non-polluting prefetch slots during the `~5.4 ms` idle-PCIe window before `L20` can hide `~0.9–1.8 ms/tok` — planned as a future single-graph LES upgrade.

---

## Repository layout

```text
include/loom/          Public headers: engine, containers, tokenizer, chat template
src/                   C++ runtime, opset, graph executor, KV cache, IO, tokenizer
kernels/flydsl/        FlyDSL kernel definitions + AOT manifest (zaya.py, moe_v2.py, ...)
tools/                 CLI tools + packer + AOT compiler + autotuner
tuning/                Arch-specific dispatch tables
tests/unit/            C++ unit + GPU tests (CTest)
tests/parity/          CPU-Torch parity scripts
docs/                  Design/container/checklist documentation
CMakeLists.txt         Build and AOT kernel codegen
```

---

## Requirements

### Prebuilt binaries (`0.0.8-alpha`)

- Windows x64, AMD RDNA 4 (`gfx1201`, tested on RX 9070 XT; Radeon AI PRO R9700 32 GB uses the same `gfx1201` silicon and should be binary-compatible, no VRAM hard caps, untested on hardware)
- AMD GPU driver installed; `amdhip64_7.dll` (from ROCm 7.2) bundled next to the `.exe`s or available on `PATH`
- No Python, PyTorch, FlyDSL, or VC++ Redistributable required

To package a release ZIP locally:

```powershell
# Self-contained ZIP including amdhip64_7.dll + SHA256SUMS.txt
.\tools\package_release.ps1 -IncludeHipRuntime

# Optional: also emit MODEL_SHA256SUMS.txt for .loom files uploaded to Hugging Face
.\tools\package_release.ps1 -IncludeHipRuntime -HashFiles @(
  "zaya-1.5-8b-mtp-i8.loom",
  "minicpm5-15b-a2.5b-i4.loom",
  "minicpm5-15b-a2.5b-dspark-i8.loom"
)
```

Verify AMD ROCm redistribution terms before publicly redistributing `amdhip64_7.dll`.

### Building from source

- **Windows x64**, CMake >= 3.20, Ninja, Visual Studio/clang-cl
- **ROCm 7.2** at `C:/Program Files/AMD/ROCm/7.2`
- Python 3.12 venv with the local FlyDSL wheel (see below)
- CPU-only PyTorch (build/test only; FlyDSL imports `torch` in its compiler package)

```powershell
python -m venv .venv
# Place flydsl-*-cp312-cp312-win_amd64.whl in C:/flyb/wheels, or edit requirements.txt.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

cmake --preset windows-release
cmake --build --preset windows-release --parallel
ctest --preset windows-release --output-on-failure
```

CPU-only configuration (no HIP/FlyDSL AOT):

```powershell
cmake --preset windows-cpu
cmake --build --preset windows-cpu --parallel
ctest --preset windows-cpu --output-on-failure
```

> `requirements.txt` currently points at a local Windows FlyDSL wheel (`C:/flyb/wheels`). FlyDSL publishes compiled Linux wheels on PyPI, but Windows wheels must be built locally or attached to a release.

---

## Quick start: Dory2.0-4B (looped hybrid GDP + attention, INT8)

`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (OpenMDW-1.1) runs a 14-layer input block, a 24-layer shared recurrent block looped `K` times (`K=1..8`, default `4`), and a 14-layer output block, alternating Gated DeltaProduct (GDP) linear attention with GQA-3 full attention (`D=128`, no RoPE / NoPE).

### 1. Pack the Hugging Face checkpoint

```powershell
.\build\windows-release\loom_pack.exe `
  --model-dir "G:\Models Hip Inference\Dory2.0-4B-BF16" `
  --out "G:\Models Hip Inference\Dory2.0-4B-BF16\dory2.0-4b-int8.loom" `
  --quant auto --embed-tokenizer --no-checksums --name "Dory2.0-4B"
```

`--quant auto` selects INT8 for Dory2 (attention/GDP/MLP/`lm_head`, keeping norms, convolutions, embeddings, loop-conditioning and adapter modules BF16), merges the extra EOS from `generation_config.json`, and embeds the tokenizer (`SplitKind::Dory2Regex`) and chat template. Output is ~4.38 GiB.

### 2. Generate text

```powershell
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\Dory2.0-4B-BF16\dory2.0-4b-int8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --loops 4 `
  --prompt "Write a Python function to check if a number is prime. Return only the code." `
  --no-thinking --max-new 128 --temperature 0
```

Dory2-specific CLI flags (accepted by both `loom_run` and `loom_serve`):

| Flag | Env / values | Explanation |
|---|---|---|
| `--loops <1..8>` | `LOOM_DORY2_LOOPS` | How many times the shared 24-layer recurrent block runs per token (`1` = fastest, `4` = model default, up to `8`). Adds inference compute only, no extra weights. |
| `--last-loop` | `LOOM_DORY2_KV_MODE=last_loop` or `per_loop` | Keep one shared KV slot for the recurrent attention layers instead of one per loop (`240 → 96 MB` at `K=4`, same speed). Default is `per_loop`. |
| `--draft-loops <1..loops-1>` | default `1` when speculative enabled | **Self-speculative MTP** (optional): loops used by the internal draft (must be `< --loops`; requires `--loops >= 2`). Typically slower than AR; leave off unless benchmarking. |
| `--draft-cap <1..8>` | default `3` when speculative enabled | **Self-speculative MTP** (optional): max draft tokens proposed per round (verify runs up to `draft_cap + 1` rows; per-row-count verify graphs avoid unused rows). Passing either `--draft-loops` or `--draft-cap` enables MTP. Adaptive by default: a 3-round rolling acceptance below `0.55` switches to AR fallback for `32` tokens, then probes speculation again by replaying the fallback tokens through the draft in batch. Tune with `LOOM_DORY2_SPEC_ADAPT=0` (legacy fixed rounds), `LOOM_DORY2_SPEC_MIN_ACCEPT`, `LOOM_DORY2_SPEC_WINDOW`, `LOOM_DORY2_SPEC_FALLBACK_WINDOW`, and optional `LOOM_DORY2_SPEC_MARGIN` (top1-top2 logit-margin early stop; default off) / `LOOM_DORY2_SPEC_TRACE=1`. |

`--prefix-cache <path>` and `--profile` are generic options: prefix cache uses the `LOOMKV02` disk cache (in-memory hybrid checkpoints + host-RAM multi-slot LRU cache via `LOOM_PREFIX_CACHE_RAM_MB`, default `2048`, `0` disables); profile prints per-node GPU timings including `dory2 draft M=1`, `dory2 draft M=2`, and `dory2 verify M=vn` sections.

### 3. Serve over HTTP

```powershell
.\build\windows-release\loom_serve.exe `
  --model "G:\Models Hip Inference\Dory2.0-4B-BF16\dory2.0-4b-int8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --loops 4 --port 8000
```

Serving includes the native Dory2 chat template (`# Tools` / `<tools><function=...><parameter=...>`, `<|im_start|>` turns, thinking enabled by default, strips history thinking before the last user message, accepts `developer` as a system role), the `dory2` sampling preset (`temp 1.0`, `top_p 0.95`), and multi-turn prefix caching (system+tools and pre-generation history checkpoints).

---

## Quick start: Muse Glimmer 1.5-30B (INT3-G32, hybrid SWA, 16 GB friendly)

Muse Glimmer 1.5 is a 30B hybrid text decoder: `52` layers with `39` sliding-window-2048 layers and `13` full-attention layers, GQA `32` query / `2` KV heads, `D=128`, centered RMSNorm, weightless Q/K norm, elementwise gated attention, per-layer RoPE theta `500000`/NoPE on full layers, final logit softcap `20`, and 202k untied embeddings. Loom packs it to calibrated `INT3-G32` weights (`~12.76 GiB`) with a hybrid SWA KV ring cache; the untied embedding table is `~2.5 GiB`, so on a 16 GB card use `--offload-embeddings` to pin it in RAM and avoid WDDM spilling.

### 1. Pack the Hugging Face checkpoint (text-only)

```powershell
.\build\windows-release\loom_pack.exe `
  --model-dir "G:\Models Hip Inference\Muse-Flimmer-1-5-30B" `
  --out "G:\Models Hip Inference\Muse-Flimmer-1-5-30B\muse-glimmer-1.5-30b-int3-g32-calibrated.loom" `
  --quant int3_g32 --lm-head-dtype int4 --skip-vision `
  --calibrate "G:\Models Hip Inference\Muse-Flimmer-1-5-30B\README.md" `
  --calib-tokens 1024 --calib-seq-len 512 `
  --embed-tokenizer --no-checksums --name "Muse Glimmer 1.5-30B"
```

- `--quant int3_g32` selects INT3-G32 (LLOYD3NZ) for attention and dense MLP projections, keeping norms/embeddings dense; `--lm-head-dtype int4` keeps the 202k `lm_head` small. Use `--calib-out <dir>` to also dump `.smooth.bin` files and `rules_calibrated.json`; omit `--calibrate` for an uncalibrated pack.
- `--skip-vision` excludes vision/projector tensors (text-only runtime; the vision tower is not wired yet). The tokenizer/chat template (`generate_config` extra EOS, Muse `<|eot|>`) are embedded via `--embed-tokenizer`.

### 2. Generate text

```powershell
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\Muse-Flimmer-1-5-30B\muse-glimmer-1.5-30b-int3-g32-calibrated.loom" `
  --offload-embeddings --kv-dtype int8 --max-seq 4096 --chunk-size 1024 `
  --prompt "The capital of France is" --max-new 32 --temperature 0
```

Muse-specific options and behavior:
- `--offload-embeddings` pins `model.language_model.embed_tokens.weight` (`2,565 MiB`) in pinned host RAM; on 16 GB cards this is required for long prompts (without it, BF16-KV decode spilled on a 1.8k-token prompt).
- `--kv-dtype int8` uses the hybrid SWA INT8 ring cache (`89.8 MiB` vs `169.0 MiB` BF16 at `max-seq 4096`). Both BF16 and INT8 KV now use split-K decode kernels on Muse (`flydsl_loom_decode_kv_bf16` / `flydsl_loom_decode_i8_bf16`), giving `44.01` (BF16) vs `45.29` (INT8) tok/s at short context and `43.32` vs `44.65` tok/s at 1.8k context; `--max-seq 262144` is supported for long context.
- `--draft "G:\Models Hip Inference\Muse-Flimmer-1-5-30B\muse-glimmer-1.5-30b-dflash2-i4.loom"` enables the resident DFlash2 draft companion (5-layer, block-16, taps `1,13,25,37,49`); it disables Muse in-VRAM prefix reuse while loaded.
- Multi-turn prefix reuse is automatic in-process (`muse_ckpts` live SWA ring + host RAM ring snapshots at prompt/hinted boundaries); `--prefix-cache <path>` disk cache is not supported for Muse. Set `LOOM_PREFIX_DEBUG=1` to trace reuse.
- `LOOM_MUSE_ROW_SCALE=1` opts into row-scaled INT3 WMMA prefill without per-g32 flushes (default is exact per-g32); `LOOM_LLOYD3NZ_I8=0` disables the native INT8 WMMA LLOYD3NZ prefill path and falls back to BF16 WMMA LUT (exact BF16 parity).

### 3. Serve over HTTP

```powershell
.\build\windows-release\loom_serve.exe `
  --model "G:\Models Hip Inference\Muse-Flimmer-1-5-30B\muse-glimmer-1.5-30b-int3-g32-calibrated.loom" `
  --offload-embeddings --kv-dtype int8 --max-seq 262144 --chunk-size 1024 --port 8000
```

Serving includes the native Muse chat template (`<|start|>` / `role[ to=recipient]` / `<|message|>` / `<|eot|>`, `to=self` reasoning, commentary/user recipients, reasoning strength from `reasoning.effort`, `<atem:function_calls>` tool definitions/calls), the `muse-glimmer` sampling preset, Muse segment routing for streaming and non-streaming responses (reasoning to self, text to commentary/user, tool calls as `function_call` items), and extra EOS (`<|eot|>`) merging on existing packs.

---

## Quick start: Zaya-1.5-8B (INT8, fits 16 GB VRAM)

### 1. Pack the Hugging Face checkpoint

```powershell
.\build\windows-release\loom_pack.exe `
  --model-dir "G:\Models Hip Inference\Zaya-1.5-8b" `
  --out "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-mtp-i8.loom" `
  --embed-tokenizer --no-checksums
```

`loom_pack` defaults to `--quant auto`, which applies the same mixed-precision policy as the deprecated `tools/loom_pack_i4.py` (kept only as a parity reference). The packer is standalone (no Python/PyTorch at runtime).

Default Zaya pack:
- Attention and top-1 experts: INT8 (experts unrotated, attention RWHT-128)
- LM head: INT8 (separate from the BF16 tied embedding table)
- Diffusion draft heads (when `config.json` has `single_forward`): `diffusion_output_layer.weight` INT8, `diffusion_markov_head.w1` BF16, `diffusion_markov_head.w2` transposed `[vocab, 256]` INT8 with FP16 row scales
- Router, CCA convs, norms, embeddings: BF16
- Output: ~10.0 GB, 1570 tensors, fits RX 9070 XT without spilling (older ~9.31 GB `.loom` files without draft heads still load as AR-only)

Useful packer flags: `--lm-head-dtype bf16|int8|int4|auto`, `--attn-dtype`, `--dense-dtype`, `--rot-block`, `--no-checksums`, `--embed-tokenizer`.

### 2. Generate text

```powershell
.\build\windows-release\loom_run.exe `
  --model "zaya-1.5-8b-mtp-i8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 `
  --prompt "What is 2+2? Answer briefly." `
  --no-thinking --max-new 16 --temperature 0
```

Diffusion single-forward drafting is enabled automatically when the `.loom` contains draft-head metadata (`--no-draft` forces plain AR for comparison; `--draft-cap N` overrides drafts/step in `[1,7]`).

Output:

```text
GENERATED_TEXT:4
```

`loom_run --prompt` automatically applies the embedded chat template. Useful flags:
- `--no-thinking` / `--enable-thinking` — Zaya prompt mode (default is hybrid)
- `--raw-prompt` — bypass chat templating
- `--prompt-ids 2,105,...` — supply token IDs directly
- `--profile` — per-node GPU event profile
- `--ignore-eos`, `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`

### 3. Serve over HTTP

```powershell
.\build\windows-release\loom_serve.exe `
  --model "zaya-1.5-8b-mtp-i8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --port 8000
```

Endpoints: `POST http://127.0.0.1:8000/v1/responses`, `GET /v1/responses/<id>`, `GET /v1/models`, `GET /v1/stats`, `GET /health` (`/v1/chat/completions` is not implemented yet).

```powershell
curl.exe http://127.0.0.1:8000/v1/responses `
  -H "Content-Type: application/json" `
  -d '{"model":"zaya","input":"The capital of France is","max_output_tokens":96,"temperature":0}'
```

Set `"reasoning":{"effort":"none"}` to skip reasoning, or start the server with `--enable-thinking` / `--no-thinking`.

---

## Quick start: Inkling-2-Mini (looped MoE, 16 GB VRAM with offloading)

With a packed `inkling-2-mini-nvfp4-rwht.loom` (~16.5 GiB: lossless NVFP4 `L0–19` experts kept in VRAM, INT8 RWHT-128 dense layers, INT8 `L20–23` epilogue experts pinned to RAM at ~3.89 GiB, and BF16 input embeddings pinned to RAM at ~883 MiB via `--offload-embeddings`):

```powershell
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\Inkling-2-Mini\inkling-2-mini-nvfp4-rwht.loom" `
  --expert-cache-gb 0.42 --offload-embeddings --kv-dtype int8 `
  --max-seq 4096 --chunk-size 768 `
  --prompt-file "prompt.txt" --no-thinking --max-new 256 --temperature 0
```

On a 32 GB card (e.g. Radeon AI PRO R9700) the same file can run fully resident: omit both `--expert-cache-gb` and `--offload-embeddings`, which loads all ~16.5 GiB of weights into VRAM and binds the L20–23 INT8 experts directly. Note that on Inkling any positive `--expert-cache-gb` enables expert offloading and also auto-pins the embedding table in RAM.

```powershell
# Fully resident on a 32 GB card (no offload flags)
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\Inkling-2-Mini\inkling-2-mini-nvfp4-rwht.loom" `
  --kv-dtype int8 --max-seq 4096 --chunk-size 768 `
  --prompt-file "prompt.txt" --no-thinking --max-new 256 --temperature 0
```

Useful flags for long-context / offloaded runs:
- `--prompt-file <path>` — read a UTF-8 prompt directly from disk (avoids Windows CLI length limits)
- `--kv-dtype int8` — `g32_fp16` INT8 KV cache (`136 B` vs `256 B` BF16 per head/token = `1.88×` smaller KV; `2.29 GiB` vs `4.24 GiB` at `max-seq=131072`)
- `--expert-cache-gb 0.42` — `13` VRAM slots per offloaded `L20–23` layer (~395 MiB); automatically clamped by the `hipMemGetInfo` VRAM headroom guard (`LOOM_VRAM_HEADROOM_MB`, default `1920`) to prevent WDDM spilling at long context (`1.15 → 0.33 GB` at `131k`)
- `--cpu-miss` / `--cpu-miss-threads <N>` — zero-copy row-major AVX-512 CPU compute for missed `L20–23` INT8 experts during decode (fused `parallel_for`, masked `w2` skip, repeat-miss promotion)
- `--offload-embeddings` — pins the untied BF16 embedding table in RAM (works on all models, even resident ones)
- `LOOM_LM_MAX_SLAB_MB=<MiB>` (env var, default `1024`) — caps `lm_prefill` pinned host slab into outer windows to prevent `64k`/`128k` `rc=719` crashes
- `LOOM_NVFP4_FP8_WMMA=1` (env var, experimental, default `0`) - opt-in native FP8 WMMA (`wmma_f32_16x16x16_fp8_fp8`) path for `M>=384` NVFP4 prefill (currently slower and higher error than default BF16 WMMA; kept for benchmarking)
- `LOOM_LLOYD3NZ_I8=0` (env var, default `1`) - disables the native INT8 WMMA LLOYD3NZ prefill path (`M>=128`, `K % 128 == 0`) and falls back to the BF16 WMMA LUT path (exact BF16 parity, slightly slower)
- `LOOM_TRACE_EXPERTS=<file>` (env var) — dumps per-layer router logits/IDs and hidden taps during Inkling decode for offline cache/LES ablation (zero overhead when unset)

---

## Quick start: MiniCPM5-15B-A2.5B (+ DSpark)

With pre-packed `.loom` files (`minicpm5-15b-a2.5b-i4.loom` = INT4-g32 experts + INT8 RWHT-128 attn/dense/LM head; optional draft `minicpm5-15b-a2.5b-dspark-i8.loom` = INT8 DSpark):

```powershell
# Run with DSpark speculative decoding
.\loom_run.exe `
  --model minicpm5-15b-a2.5b-i4.loom `
  --draft minicpm5-15b-a2.5b-dspark-i8.loom `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 `
  --prompt "Write a Python function to check if a number is prime. Return only the code." `
  --max-new 80 --temperature 0

# Serve over HTTP
.\loom_serve.exe `
  --model minicpm5-15b-a2.5b-i4.loom `
  --draft minicpm5-15b-a2.5b-dspark-i8.loom `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --port 8000
```

---

## Quick start: MiniCPM5-2B (Llama-style dense)

MiniCPM5-2B runs on Loom's generic Llama-style dense decoder (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`). Full INT8 with RWHT-128 and an INT8 `lm_head` (`minicpm5-2b-i8.loom`, ~2.6 GiB) unlocks fast DSpark decoding:

```powershell
# Pack base model to INT8 (with INT8 lm_head)
.\loom_pack.exe `
  --model-dir "MiniCPM5-Raw" `
  --out "minicpm5-2b-i8.loom" `
  --quant int8 --attn-dtype int8 --dense-dtype int8 --lm-head-dtype int8 --quant-lm-head `
  --rot-block 128 --embed-tokenizer --no-checksums --name "MiniCPM5-2B"

# Pack companion DSpark draft (UUID-bound to minicpm5-2b-i8.loom)
.\loom_pack.exe `
  --model-dir "MiniCPM5-2B-DSpark" `
  --out "minicpm5-2b-dspark-i8.loom" `
  --role draft --companion-of "minicpm5-2b-i8.loom" --quant int8 --name "MiniCPM5-2B-DSpark"

# Run with DSpark speculative decoding
.\loom_run.exe `
  --model minicpm5-2b-i8.loom `
  --draft minicpm5-2b-dspark-i8.loom `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 `
  --prompt "Write a Python function to check if a number is prime. Return only the code." `
  --max-new 200 --temperature 0
```

---

## Quick start: LFM2.5-8B-A1B (+ DSpark)

With `lfm2.5-8b-a1b-i4-lmh8.loom` (5.22 GiB: INT8 attn/dense/conv/`lm_head`, INT4 `g32/r128` experts) and companion INT8 DSpark draft `lfm2.5-8b-a1b-dspark-i8.loom` (344 MiB):

```powershell
# Run with DSpark speculative decoding (BF16 KV)
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\LFM2.5-8B-A1B\lfm2.5-8b-a1b-i4-lmh8.loom" `
  --draft "G:\Models Hip Inference\LFM2.5-8B-A1B-DSpark\lfm2.5-8b-a1b-dspark-i8.loom" `
  --kv-dtype bf16 --max-seq 65536 --chunk-size 1024 `
  --prompt "The capital of France is" --no-thinking --max-new 32 --temperature 0

# Serve over HTTP (with native LFM2 tool-call parsing)
.\build\windows-release\loom_serve.exe `
  --model "G:\Models Hip Inference\LFM2.5-8B-A1B\lfm2.5-8b-a1b-i4-lmh8.loom" `
  --draft "G:\Models Hip Inference\LFM2.5-8B-A1B-DSpark\lfm2.5-8b-a1b-dspark-i8.loom" `
  --kv-dtype bf16 --max-seq 65536 --chunk-size 1024 --port 8000
```

---

## Quick start: LFM3-Omni-2B / LFM3-VL-2B (multimodal + DFlash2)

Serve the full multimodal BF16 trio (`text + vision + audio input/output`) via `/v1/responses`:

```powershell
.\build\windows-release\loom_serve.exe `
  --model  "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.loom" `
  --vision "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.vloom" `
  --audio  "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.aloom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 768 --port 8000
```

- `GET /v1/models` reports `capabilities: {"vision": true, "audio": true}`.
- **Image input:** send `{"type":"input_image","image_url":"data:image/png;base64,..."}` inside `input[].content`.
- **Audio input (STT / audio QA):** send `{"type":"input_audio","input_audio":{"data":"<raw-base64>","format":"wav"}}`.
- **Speech output (TTS):** set `"modalities": ["audio"]` and `"instructions": "Perform TTS in American English using a female voice."` (returns `output[0]` with `type: "output_audio"`, `format: "wav"`, `sample_rate: 24000`, base64 PCM16 WAV).
- **Direct text + DFlash2 (`LFM3-VL-2B` INT8):**

```powershell
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\LFM3-VL-2B\lfm3-vl-2b-i8.loom" `
  --draft "G:\Models Hip Inference\LFM3-VL-2B-DFlash2\lfm3-vl-2b-dflash2-vl-i8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 768 `
  --prompt "Write a Python function to check if a number is prime. Return only the code." `
  --no-thinking --max-new 128 --temperature 0
```

Use `--kv-dtype int8` with `--no-draft` for `1.88×` smaller KV cache at 128k–256k context.

---

## Packing split multimodal companions (`.loom` / `.vloom` / `.aloom`)

One multimodal Hugging Face checkpoint can be split into a text backbone plus UUID-linked companion files in one dense BF16 pass:

```powershell
.\build\windows-release\loom_pack.exe `
  --model-dir "G:\Models Hip Inference\LFM3-Omni-2B" `
  --model  "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.loom" `
  --vision "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.vloom" `
  --audio  "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.aloom" `
  --name "LFM3-Omni-2B" --embed-tokenizer --no-checksums
```

- `--model` writes the text backbone (`model.language_model.*` normalized to `model.*`) and records companion basenames in `split.companions`; the text backbone is dense BF16 for now.
- `--vision` writes `vision_tower` + multimodal projector tensors to `.vloom` (`role=vision`, `VISION_TOWER`); `--vision-quant <none|int8|int4|auto>` optionally quantizes eligible 2-D `.weight` tensors (norms, biases, embeddings, convs, and odd-K projections stay BF16).
- `--audio` writes audio encoder/projector/depth/codebook tensors plus `audio_tokenizer/model.safetensors` codec weights to `.aloom` (`role=audio`, `AUDIO_TOWER`); `--audio-quant <none|int8|int4|auto>` optionally quantizes eligible 2-D `.weight` tensors (embeddings/codebooks, norms, convs, and odd-K codec projections stay BF16).
- Quantized companions embed `QMET` descriptors and FP16 `.scales` tensors just like other `.loom` packs; `auto` maps to INT8. Both companions carry `split.companion_uuid` matching the text `.loom`; validate with `loom_inspect <text.loom> --verify --check-companion <companion>`.
- Packer quantization tuning flags (`--group-size`, `--rot-block`, `--rot-seed`, `--qmin`, `--mse-clip`) apply to the selected companion quantizer. The legacy single-output `--out` path is unchanged (`.aloom` is also inferred as role `audio`).

---

## Measured performance

RX 9070 XT (`gfx1201`), greedy (`--temperature 0`), sequential runs with no competing GPU processes.

### Muse Glimmer 1.5-30B (`muse-glimmer-1.5-30b-int3-g32-calibrated.loom`, `--offload-embeddings`, greedy)

Measured with `--max-seq 4096 --chunk-size 1024`; **short chat** = 157-token Muse chat prompt (`The capital of France is`, 32 new tokens), **1.8k raw** = 1,780-token raw prompt (32 new tokens, `--ignore-eos`).

| Workload | Prefill | Decode | KV / Notes |
|---|---:|---:|---:|
| Short chat, AR BF16 KV | `157` tok `194.7 ms` (`806.4 tok/s`) | **`44.01 tok/s`** (`22.72 ms/tok`) | `169.0 MiB` KV, load `10.23 GB` (embed pinned `2,565 MiB`) |
| Short chat, AR INT8 KV | `157` tok `198.0 ms` (`793.0 tok/s`) | **`45.29 tok/s`** (`22.08 ms/tok`) | `89.8 MiB` KV |
| Short chat, DFlash2 draft + BF16 KV | `157` tok `163.6 ms` (`959.5 tok/s`) | **`52.98 tok/s`** (`18.87 ms/tok`) | `3.00 tok/round`, `20.0%` accept (`48/240`), draft `14.53 ms` / verify `59.79 ms` per round (`16` rounds) |
| 1.8k raw, AR INT8 KV | `1,780` tok `1,228.7 ms` (`1,448.7 tok/s`) | **`44.65 tok/s`** (`22.40 ms/tok`) | `89.8 MiB` KV |
| 1.8k raw, AR BF16 KV | `1,780` tok `1,285.1 ms` (`1,385.1 tok/s`) | **`43.32 tok/s`** (`23.08 ms/tok`) | `169.0 MiB` KV; split-K BF16 decode now matches INT8 within ~3% |
| Long-context `loom_serve` prefix-cache hits (~`239k` ctx) | `34-290` new tok `581-1,258 ms` (`56.9-230.5 tok/s`) | **`31.7-32.2 tok/s`** (`74-257` out tok) | `4` observed serve requests, `~239k` cached input tokens; hybrid SWA prefix reuse |

- Model load with `--offload-embeddings` is `~2.1-2.5 s` for `1,668` tensors (`10.23 GB`); embedding table pinned to RAM saves `2,565 MiB` VRAM. Without `--offload-embeddings`, weights load `12.74 GB` and long-prompt BF16-KV decode spilled (`12.27` vs `23.78 tok/s` before the split-K ring/sliding fix; current BF16 with offload is `43.32 tok/s` at 1.8k).
- Hybrid SWA KV at `max-seq 4096` is `169.0 MiB` (BF16) or `89.8 MiB` (INT8); the `39` sliding-window layers use fixed rings (`ring_cap=3072`) while the `13` full-attention layers scale with context. Both BF16 and INT8 sliding/ring layers route to their split-K decode kernels (`flydsl_loom_decode_kv_bf16` / `flydsl_loom_decode_i8_bf16`); BF16 decode improved from `23.78` to `43.32 tok/s` at 1.8k context.
- DFlash2 draft acceptance varies by prompt (`20%` on the short freeform chat prompt above); the draft still runs ~`1.2x` faster than AR there, but verify dominates (`58 ms/round`). Compare against AR BF16/INT8 (`44.0`/`45.3 tok/s`) before enabling `--draft`, and remember the draft disables Muse in-VRAM prefix reuse.

### Dory2.0-4B (`dory2.0-4b-int8.loom`, BF16 KV, greedy, `--max-seq 4096 --chunk-size 1024`)

Measured with a **321-token raw prompt** and 64 new tokens (`--ignore-eos`):

| Workload | Prefill (`321` tok) | Decode | KV / Notes |
|---|---:|---:|---:|
| AR `K=1` (`--loops 1`) | `35.8 ms` (`8,977.8 tok/s`) | **`142.13 tok/s`** (`7.04 ms/tok`) | `6` KV slots (`96 MB`) |
| AR `K=2` (`--loops 2`) | `52.0 ms` (`6,171.5 tok/s`) | `101.71 tok/s` (`9.83 ms/tok`) | `9` KV slots (`144 MB`) |
| AR `K=4` (`--loops 4`, default) | `82.9 ms` (`3,871.1 tok/s`) | `64.64 tok/s` (`15.47 ms/tok`) | `15` KV slots (`240 MB`) |
| AR `K=4` + `--last-loop` | `82.8 ms` (`3,875.7 tok/s`) | `64.60 tok/s` (`15.48 ms/tok`) | **`6` KV slots (`96 MB`, `2.5×` smaller)** |
| `K=4` + `loop_draft` (`--draft-loops 1 --draft-cap 3`) | `115.8 ms` (`2,772.5 tok/s`) | `99.32 tok/s` (`10.07 ms/tok`) | `100.0%` accept (`48/48`), `3.00 tok/round`, `16` rounds on this repeated-text prompt; **optional MTP — typically slower than AR** |

- **Recommendation:** run **AR** (`--loops 4`, omit `--draft-loops`/`--draft-cap`) for normal use. Self-speculative `loop_draft` (MTP) is optional but **typically slower than AR** (acceptance-dependent; the row above is an optimistic repeated-text case). Batched verification can also diverge from AR `M=1` greedy output on near ties (on the prime-function prompt AR and `loop_draft` diverged at generated token 21 with coherent output for both).
- Short-prompt prefill has a fixed graph/setup floor: a 34-token chat prompt measures `~53 ms` (`~640 tok/s`), dominated by that floor rather than batch throughput; the 321-token numbers above are the representative short-length prefill figures. At `6.5k` tokens, prefill reaches `~8,100 tok/s`.
- Model load is `~922 ms` for `1,006` tensors (`4.37 GB`), decode graph `1,236` nodes, `240 MB` per-loop KV at `K=4`.
- Prefix cache (`K=4`, `4,045`-token prompt): cold prefill `584.0 ms` (`6,926.5 tok/s`) → exact cache hit `170.6 ms` (`23,706.9 tok/s`, **3.4×** faster); `8`-token extension `199.3 ms` (`20,337.4 tok/s`) after reusing `4,045` cached tokens (`LOOMKV02` cache file `~283 MiB`).

### LFM2.5-8B-A1B + DSpark (`lfm2.5-8b-a1b-i4-lmh8.loom`, BF16 KV, `0.0.6-alpha`)

| Workload | Prefill | Decode | Round Latency (`draft / markov / verify / ctx`) |
|---|---:|---:|---:|
| `capital` (`in=14`, AR `M=1`) | `298.7 tok/s` | `302.81 tok/s` (`3.30 ms/tok`) | — |
| `capital` (`in=14`, DSpark, `2.30 acc`) | `256.0 tok/s` | **`349.79 tok/s`** (`2.86 ms/tok`) | `1.38 / 0.40 / 6.47 / 0.47 = 8.72 ms` |
| `python` (`in=23`, DSpark, `1.92 acc`) | `275.2 tok/s` | `327.45 tok/s` (`3.05 ms/tok`) | `1.38 / 0.43 / 6.58 / 0.45 = 8.84 ms` *(was `10.45 ms`)* |
| `1k` (`in=1453`, DSpark, `2.53 acc`) | `7,607.1 tok/s` | **`412.09 tok/s`** (`2.43 ms/tok`) | `1.38 / 0.40 / 6.34 / 0.43 = 8.55 ms` *(was `14.53 ms` at `1.2k`)* |
| `6k` (`in=6848`, DSpark, `2.85 acc`) | **`9,908.5 tok/s`** | **`427.35 tok/s`** (`2.34 ms/tok`) | `1.44 / 0.43 / 6.49 / 0.64 = 9.00 ms` |

Cold `M=9` MoE microbenchmark (`I=1792, K=2048`, 128 MB L3 flush): `GU` `528.9 → 185.5 µs` (`489.8 GB/s`, `2.85×`, `97.4%` of `hipMemcpy` peak), `DN` `290.3 → 82.8 µs` (`548.5 GB/s`, `3.51×`).

### Inkling-2-Mini (`inkling-2-mini-nvfp4-rwht.loom`, INT8 KV, `--offload-embeddings`)

Measured on `main` (`55c2c83` for `2.6k`/short; `fc59b93` before decode fusions & `hLFU32` for `15k`/`30k`; host-hooked `--gpu-paging off` rows measured on `6634214` + hook-filter fix, median of 3 runs):

| Workload | Cache (`slots`) | Prefill | Decode | Hit rate / KV |
|---|---|---:|---:|---:|
| `APACHE-2.0.txt` (`2,631` tok, `ms=4096`, `c768`, 255 dec) | `0.42 GB` (`13`, `hLFU32`) | **3,639.0 tok/s** (723.0 ms) | **71.25 tok/s** (14.04 ms/tok) | **60.1%** (+5.8 pp vs LRU) / 174.5 MB |
| C++20 SPSC prompt (`49` tok, `ms=4096`, `c768`, 255 dec) | `0.42 GB` (`13`, `hLFU32`) | 272.5 tok/s (179.8 ms) | **73.02 tok/s** (13.69 ms/tok) | **61.4%** (+3.5 pp vs LRU) / 174.5 MB |
| C++20 SPSC prompt (`49` tok, LRU baseline, 255 dec) | `0.42 GB` (`13`, LRU) | 269.3 tok/s (181.9 ms) | 71.31 tok/s (14.02 ms/tok) | 57.9% / 174.5 MB |
| `APACHE-2.0.txt` (`2,631` tok, `ms=4096`, `c768`, 255 dec, `--gpu-paging off`) | `0.42 GB` (`13`, host-hooked) | 3,661.7 tok/s (718.5 ms) | 64.51 tok/s (15.50 ms/tok) | 55.1% / 174.5 MB |
| C++20 SPSC prompt (`56` tok, `ms=4096`, `c768`, 255 dec, `--gpu-paging off`) | `0.42 GB` (`13`, host-hooked) | 306.6 tok/s (182.6 ms) | 67.46 tok/s (14.82 ms/tok) | 59.8% / 174.5 MB |
| Long ctx (`14,978` tok, `ms=16384`, `c768`, `fc59b93`, 23 dec) | `0.26 GB` (`8`, LRU) | **4,228.5 tok/s** (3,542.2 ms) | 56.06 tok/s (17.84 ms/tok) | 41.4% / 384.5 MB *(vs 699.5 MB BF16)* |
| Ultra-long (`29,954` tok, `ms=32768`, `c512`, `fc59b93`, 23 dec) | `0.26 GB` (`8`, LRU) | 1,009.5 tok/s *(WDDM prefill spill)* | 51.62 tok/s (19.37 ms/tok) | 41.4% / 664.5 MB |
| `20.7k` ctx (`--max-seq 131072`, `--kv-dtype i8`, `e10d051`, `1920 MiB` guard) | `0.33 GB` (`10`) | **4,130.5 tok/s** (5.02 s) | **63.34 tok/s** (15.79 ms/tok) | No spill (`1.15 → 0.33 GB` clamp) |
| `64k` ctx (`--max-seq 131072`, `--kv-dtype i8`, `--expert-cache-gb 0.26`) | `0.26 GB` (`8`) | **3,665 tok/s** (17.36 s) | **56.0 tok/s** (17.87 ms/tok) | Clean no-spill (1 GiB `lm_prefill` slab cap) |
| `128k` ctx (`125,802` tok, `--max-seq 131072`, `--kv-dtype i8`, `--expert-cache-gb 0.26`) | `0.26 GB` (`8`) | **2,988 tok/s** (42.11 s) | **50.6 tok/s** (19.77 ms/tok) | `+0.031 ms/tok` per 1k ctx / 2.29 GiB KV |
| DFlare MTP (`cap=1`, `M=3`, `e56efc4` / `4cfd15f`) | `1.15 GB` | — | **83.16–86.26 tok/s** | Code workloads (vs `~80.6–85.3 tok/s` AR) |

Recent Inkling & NVFP4 kernel highlights:
- **Zero-copy AVX-512 `--cpu-miss` (`1cc91f9`, `147a3ed`):** computes missed `L20–23` INT8 experts directly on CPU from row-major weights with a fused `parallel_for`, masked `w2` skip, and repeat-miss promotion.
- **DFlare MTP (`486433d`–`b98a887`):** wired `inkling2_loop_mtp` speculative decoding with group-staged `lm_prefill` (freeing `973 MiB` `pf_stage`), GPU `dflare_emb_i8` + fused Markov step, tuned `M=3` verify block (`cap=1`), and fused shortconv generalized to `M=1..16`.
- **Long-context 128k fixes (`d9315d4`–`e10d051`):** skipped `s_rp` barriers when `rp_active=false` (`+9.6%` decode at 20.7k), hoisted `kv_cap` modulo + 64 splits for `i8` decode SDPA, added interior fast-path for `i8` prefill WMMA SDPA, capped `lm_prefill` pinned host slab to `1 GiB` windows (fixing `64k`/`128k` `rc=719`), and added a `hipMemGetInfo` VRAM headroom guard (`1920 MiB` default, turning `20.7k` at `max-seq=131k` from `968 → 4,130.5 tok/s`, **4.26×**).
- **NVFP4 WMMA (`0352899`, `0e6d451`):** hoisted packed-scale metadata + switched `M>=384` tile to `96×128` (`102.31 → 99.1–99.8 ms` for `M=1024` across 44 layers, `relL2=0.00233`). An opt-in native FP8 WMMA kernel (`LOOM_NVFP4_FP8_WMMA=1`) was also prototyped (`234.48 → 125.70 ms`, `116/115` VGPRs, 0 spills, `relL2=0.03782`) and kept off by default because RDNA4 lacks hardware microscaling for NVFP4's `g16` block scales.

On the `14,978`-token prompt, switching KV from BF16 to `g32_fp16` INT8 saved `315 MB` of VRAM and eliminated WDDM prefill spilling (`859.5 → 4,228.5 tok/s`, **4.92×** faster prefill). On `APACHE-2.0.txt`, `24/24` greedy tokens matched BF16 KV. Across both 255-token decode workloads, switching `gpu_paging=1` from pure LRU to `hLFU32` dropped H2D transfers by `3.77 GB` (`-12.7%`) on `APACHE-2.0.txt` and `2.34 GB` (`-8.5%`) on the C++20 prompt (`-0.33 ms/tok`).

Host-hooked decode (`--gpu-paging off`, CPU slot resolution, `gpu_page=0`) uses the same layer-major group-staged prefill and is about **9% slower in decode** than GPU-managed `hLFU32` (`64.51` vs `71.25` tok/s on `APACHE-2.0.txt`; on the same 56-token SPSC prompt, fresh runs of default `hLFU32` measured `73.85–74.48` tok/s / `13.43–13.54 ms/tok`). Host-hooked H2D was `29.1 GB` (`APACHE-2.0.txt`) and `26.1 GB` (SPSC). Resident mode (omitting both offload flags) needs ~17 GiB VRAM and is not benchmarked on this 16 GB RX 9070 XT.

### Zaya-1.5-8B (`zaya-1.5-8b-mtp-i8.loom` / optional `zaya-1.5-8b-ar-i8.loom`, `0.0.1-alpha`, BF16 KV)

| Workload | Result |
|---|---:|
| Prefill `M=1024` chunk (ABBA graph median) | 48.6 ms |
| Prefill 3,126 tok (`--max-seq 8192`) | 519–528 ms (~5,920–6,023 tok/s) |
| AR decode, short context (`prime_py` / `list_primes` / `fib_raw` / `prose`) | ~221–226 tok/s (4.42–4.52 ms/tok) |
| AR decode, 3,126 ctx (`--max-seq 8192`, 255 tok) | 239.3 tok/s (4.18 ms/tok) |
| Single-forward MTP (`prime_py`, natural EOS, 58 tok, 89.3% accept) | **379.7 tok/s** (2.63 ms/tok, 5.56 tok/round) |
| Single-forward MTP (`list_primes`, 80 tok, 71.4% accept) | **337.5 tok/s** (2.96 ms/tok, 4.67 tok/round) |
| Single-forward MTP (3,126 ctx, `--max-seq 8192`, verify phase) | 14.45 ms/round (flat vs 14.72 ms short ctx) |

### MiniCPM5-15B-A2.5B (INT4-g32 experts, INT8 attn/dense/LM head)

| Workload | Result |
|---|---:|
| AR decode, short context (31 tok) | 197.4 tok/s (5.07 ms/tok) |
| DSpark (`prime_py`, 79 tok, 61.9% accept, verify 11.21 ms) | **310.6 tok/s** (3.22 ms/tok, 3.16 tok/round) |

### MiniCPM5-2B (Llama-style dense, 42 layers)

| Workload | Result |
|---|---:|
| INT8 RWHT-128 + INT8 `lm_head` (2.59 GiB), prefill `M=1024` chunk | **31.4 ms** (~32,660 tok/s) |
| INT8 AR, `2+2` (31 tok, cold) | 190.7 tok/s (5.24 ms/tok) |
| INT8 AR, `prime_py` (199 tok) | 202.4 tok/s (4.94 ms/tok) |
| INT8 + DSpark (`2+2`, 31 tok, 72.2% accept, draft 1.39 / verify 6.31 ms) | **532.2 tok/s** (1.88 ms/tok, 3.71 tok/round) |
| INT8 + DSpark (`prime_py`, 199 tok, 61.3% accept, draft 1.36 / verify 6.14 ms) | **514.9 tok/s** (1.94 ms/tok, 3.17 tok/round) |
| INT4-g32 RWHT-128, BF16 `lm_head` (2.03 GiB), AR `prime_py` (79 tok) | 244.0 tok/s (4.10 ms/tok) |
| INT4-g32 RWHT-128, BF16 `lm_head` + DSpark (`prime_py`, 149 tok, 76.4% accept) | 202.7 tok/s (4.93 ms/tok, 4.14 tok/round) |
| BF16 (4.69 GiB), AR `prime_py` (79 tok) | 117.3 tok/s (8.52 ms/tok) |

Quantizing `lm_head.weight` and layers to INT8 cut DSpark round latency from `~25.3 ms` (legacy `loom_pack_i4` pack with BF16 `lm_head`: `draft=7.62 ms`, `verify=17.09 ms`) down to `~8.0–8.3 ms` (`draft=1.36–1.39 ms`, `markov=0.27–0.30 ms`, `verify=6.14–6.31 ms`, `ctx=0.27–0.28 ms`) — over **2.5× faster than INT8 AR**. (On `prime_py`, INT8 AR and INT8+DSpark diverged slightly inside `<think>` on a near tie while remaining coherent; `2+2` matched token-for-token.)

Zaya single-forward is bandwidth-bound on pushing 16 mask canvas rows + 8 verify rows through all 40 layers (~14–15 ms/round verify vs ~4.4 ms AR), so high-entropy prose with low acceptance can be slower than AR while code/list/structured outputs see strong speedups. On `sdpa_kv_sf`, the BF16 WMMA Split-K kernel keeps long-context verify flat (~12.5 us/layer at `anchor=3072`, ~14.7 us at `4096`, ~73.4 us at `32700` / 456 GB/s).

### LFM3-VL-2B (`lfm3-vl-2b-i8.loom`, `3d3a89e`; `0.0.6-alpha` code rows re-verified)

| Workload | Prefill | Decode | KV / Notes |
|---|---:|---:|---:|
| Short code, BF16 AR (`56` tok, `ms=4096`, `c768`) | 4,359.4 tok/s (6.9 ms) | 262.4 tok/s (3.81 ms/tok) | 192.00 MB KV |
| Short code, INT8 AR (`84` tok, `ms=4096`, `c768`) | 4,379.8 tok/s (6.8 ms) | 265.7 tok/s (3.76 ms/tok) | 102.00 MB KV (`1.88×`) |
| Short code, BF16 DFlash2 (`56` tok, `ms=4096`) | 3,878.9 tok/s (7.7 ms) | **1,037.8 tok/s** (0.96 ms/tok) | `6.25 tok/round`, 41.7% accept (**3.96×** vs AR) |
| Short JSON, BF16 DFlash2 (`105` tok, `ms=4096`) | 4,790.6 tok/s (7.1 ms) | **1,298.9 tok/s** (0.77 ms/tok) | `7.92 tok/round`, 52.8% accept |
| 128k ctx (`128,713` tok, BF16 AR, `ms=131072`, `c768`) | 12,635.6 tok/s (10,186.5 ms) | 149.3 tok/s (6.70 ms/tok) | 6,144.00 MB KV |
| 128k ctx (`128,713` tok, INT8 AR, `ms=131072`, `c768`) | **16,722.3 tok/s** (7,697.1 ms) | **169.0 tok/s** (5.92 ms/tok) | 3,264.00 MB KV (`1.32×` pf, `1.13×` dec) |
| 128k ctx (`128,713` tok, BF16 DFlash2, `ms=131072`) | 12,462.4 tok/s (10,328.1 ms) | 129.2 tok/s (7.74 ms/tok) | 6,144.85 MB KV (`5.5%` accept on repeated filler) |

### LFM3-Omni-2B multimodal (`lfm3-omni-2b.{loom,vloom,aloom}` BF16 trio, `/v1/responses`)

Full trio loads in `~715–760 ms` on RX 9070 XT.

| Modality | Measured timing | PyTorch FP32 parity |
|---|---|---|
| Vision (`input_image`, 256×256 PNG → 64 tok) | pf `153.7 ms` (incl. decode/resize/tower), dec `152.7 tok/s` | preprocess `0/393216` diffs; tower+E2E `cos=0.99965835` (`rel_l2=0.0261`) |
| Audio input (`input_audio`, WAV STT) | pf `340.9 ms` (`75` tok), dec `159.4 tok/s` | mel `mean_abs=0.000069`; E2E `cos=0.99998331` (`rel_l2=0.0073`) |
| Audio output (`modalities:["audio"]`, 24 kHz WAV) | `28–46` frames (`2.24–3.68 s` audio): `~68 ms` pf, `1.62–2.66 s` decode, `0.23–0.38 s` codec (**faster than real time**) | depth logits `cos=0.99992758`; codec interior PCM `cos=0.99974441` |

Closed-loop TTS → STT round-trip matches verbatim on tested prompts (e.g., `"The quick brown fox jumps over the lazy dog."`, `"Hello world, how are you today?"`) and stops cleanly on audio EOS.

---

## Known limitations

### Dory2.0-4B alpha
- **Loop count:** `--loops` is fixed per engine/request (no per-request loop-count switching inside one `loom_serve` process); restart the server or set `--loops` to change compute budget.
- **Self-speculation (MTP):** `loop_draft` (`--draft-loops` / `--draft-cap`) is optional and adaptive by default: high-acceptance spans (code/repetitive text) speed up, while a low rolling acceptance window drops to AR fallback and periodically probes again, avoiding persistent net-negative rounds. Verification is lossless relative to the batched verifier, but batched `M=draft_cap+1` rows can diverge from AR `M=1` greedy output on near ties; greedy `--temperature 0` is the benchmarked path.
- **Prefix cache:** hybrid checkpoints are keyed by loop count, draft-loop count, and `--last-loop` mode; changing those invalidates cached entries.
- **Validation:** parity is covered by kernel/op unit tests and coherent generation on the packed INT8 checkpoint; a full Hugging Face logit/eval suite is not automated.

### LFM2.5-8B-A1B alpha
- **KV cache:** BF16 KV only.
- **DSpark throughput vs acceptance:** single-prompt `tok/s` varies with greedy acceptance near FP accumulation ties while per-round latency stays nearly flat across `14–6,848` tokens (`8.55–9.00 ms/round`).
- **Tool calling:** native LFM2 Pythonic `<|tool_call_start|>[...]<|tool_call_end|>` rendering, parsing, and streaming suppression are wired in `loom_serve`.

### Inkling-2-Mini alpha
- **Decoding mode:** AR + built-in DFlare MTP (`inkling2_loop_mtp`, default `M=3` for `cap=1`); prose with low acceptance can match or slightly trail AR while structured/code outputs see `+7%` speedups.
- **LES status:** LES is currently disabled on Inkling (`tcfg.les_k = 0`) and bypassed under `gpu_paging=1`; the active decode cache optimization is GPU-side `hLFU32` eviction without speculative prefetching. Single-graph idle-bus prefetch (`online_sgd` over `L0–15` router logits into non-polluting prefetch slots) is not wired yet.
- **Host-hooked paging (`--gpu-paging off`) & `--cpu-miss`:** works on Inkling (hooks attach only to the offloaded INT8 `L20–23` routes, not the resident NVFP4 `L0–19` routes). `--cpu-miss` accelerates missed `L20–23` INT8 experts on AVX-512 CPUs during decode; host-hooked mode still synchronizes per offloaded layer on the host.
- **Long-context VRAM guard:** With `--kv-dtype int8`, `--max-seq 131072` runs cleanly without WDDM spilling up to `125,802` tokens when using the default `1920 MiB` `LOOM_VRAM_HEADROOM_MB` guard and `1 GiB` `LOOM_LM_MAX_SLAB_MB` window cap.
- **Experimental FP8 WMMA (`LOOM_NVFP4_FP8_WMMA=1`):** kept opt-in behind an env var. On `gfx1201`, lack of hardware microscaling for NVFP4's `g16` block scales makes FP8 WMMA slower (`125.70 ms` vs `99.11 ms` BF16 WMMA) with higher quantization error (`relL2=0.0378` vs `0.0023`).
- **Validation:** Parity verified against standalone kernel references (INT8 KV, `qkv_m1`, `msg_gate`, `shortconv`, `router_bf16`) and `24/24` greedy match vs BF16 KV on `APACHE-2.0.txt`; full end-to-end eval suite vs Hugging Face is not automated.

### Zaya alpha
- **Diffusion scope:** single-forward self-speculative decoding (8 verify rows + 16 mask canvas rows + INT8 draft output layer + rank-256 Markov chain) is supported; double-forward / AR-seeded 15-draft mode and confidence truncation are not.
- **Draft precision / sampling:** draft heads are INT8 (BF16 w1); sampled requests verify one-hot greedy drafts through host rejection sampling, which is correct but slower than greedy decode (host vocab scan per draft).
- **Numerical parity:** the 22–24-row mixed forward uses different WMMA accumulation/activation-quant kernels than AR `M=1`, so greedy sequences can diverge from AR on near ties; both remain coherent.
- **Long context:** `sdpa_kv_sf` now uses a BF16 WMMA Split-K kernel (1.0× HBM KV read across all 24 rows, reusing `loom_decode_combine_bf16`); verify latency stays flat through ~3k+ context (~73 us/layer at 32k ctx).
- **Serving API:** OpenAI Responses-compatible (`POST /v1/responses`) only; `/v1/chat/completions` is not implemented yet.
- **KV cache:** both `--kv-dtype bf16` and `--kv-dtype int8` (`g32_fp16`) are supported for Zaya.
- **Short prompts:** prompt tails use padded Zaya tail buckets (64/256/512 tokens) rather than variable-M prefill, so very short prompts still pay some padding.
- **Validation:** matches Hugging Face on a synthetic Zaya reference model; the real checkpoint has coherent-output checks, not a full logit-parity/eval suite yet.
- **Tool calling:** Zaya-specific tool output parsing is not fully wired; generic chat/tool rendering exists.
- **Platform:** tested on Windows x64 + ROCm 7.2 + `gfx1201` only.

### LFM3-Omni-2B / LFM3-VL-2B alpha
- **Text decoding:** tri-hybrid LFM3 text backbone with INT8 projections/lm_head, BF16 WMMA FlashAttention prefill, padded tail buckets, and both `--kv-dtype bf16` and sliding-window `--kv-dtype int8` (`g32_fp16`). On repeated-filler extreme-context prompts (128k+), INT8 KV can suffer quantization collapse in NIAH retrieval; diverse text prompts match BF16.
- **DFlash2 companion:** tree verification, sampling, base-offset KV compaction, and BF16 WMMA Split-K draft/verify are implemented for `LFM3-VL-2B`. Use a drafter trained for the matching target checkpoint for acceptance speedups (`LiquidAI/LFM3-VL-2B-DFlash2` targets `LFM3-VL-2B`, not `LFM3-Omni-2B`). See [docs/DFLASH2.md](docs/DFLASH2.md).
- **Vision (`.vloom`):** end-to-end WIC image decoding (PNG/JPEG/BMP/GIF/TIFF/WebP) and 14-layer hybrid vision tower run on BF16 `.vloom` via `/v1/responses` (`input_image` base64 data URIs). Remote `http(s)` image URLs are not fetched yet.
- **Audio input (`.aloom`):** end-to-end RIFF/WAVE decoding (PCM 8/16/24/32 & float32, resampled to 16 kHz mono), Slaney 128-bin log-mel frontend, and 17-layer LFM2 encoder run on BF16 `.aloom` via `/v1/responses` (`input_audio`). Non-WAV compressed formats (mp3/flac/ogg) are not decoded yet.
- **Audio output (`.aloom`):** `modalities: ["audio"]` runs the 3-layer bidirectional depth decoder (`MaskGIT [4,4,4]`, `temp=0.4`, `top_k=64`, `rep_penalty=1.2`) and 8-layer `LiquidCodec` 24 kHz WAV decoder. Interleaved text+speech (`<|mixed_start|>`) and streaming audio chunks are not wired yet.
- **Quantized companions:** `loom_pack` supports `--vision-quant` / `--audio-quant` for `.vloom`/`.aloom`, while runtime execution currently validates the matching BF16 trio.

### Muse Glimmer 1.5 alpha
- **Text-only packing:** vision/video tower and projector tensors are excluded with `--skip-vision`; multimodal Muse execution is not wired yet (`muse-glimmer-1.5-30b-int3-g32-calibrated.loom` is text-only even though `vision.*` metadata is recorded).
- **Embedding table size:** untied `embed_tokens` is `2,565 MiB` (202k x 6656 BF16). On 16 GB cards pass `--offload-embeddings` to pin it in RAM; filtered loading skips DATA CRC32C verification.
- **KV cache / context:** `39` sliding-window-2048 layers use fixed ring slots (`ring_cap=sliding_window + max_step`); the `13` full-attention layers allocate `max_seq` capacity. `--kv-dtype bf16` and `--kv-dtype int8` are both supported and use split-K decode kernels (`flydsl_loom_decode_kv_bf16` / `flydsl_loom_decode_i8_bf16`), with INT8 using `89.8 MiB` vs `169.0 MiB` at `max-seq 4096`; decode speed is within ~3% (`43.32` vs `44.65 tok/s` at 1.8k context).
- **Prefix reuse:** in-process hybrid SWA prefix reuse (live ring resume or host-RAM ring snapshots) is automatic; disk `--prefix-cache` is not supported for Muse yet. Reuse is disabled while a draft companion is loaded.
- **DFlash2 draft:** optional resident draft (`muse-glimmer-1.5-30b-dflash2-i4.loom`) with chain verify and host-pinned embeddings; acceptance is workload-dependent (`20%` on the short chat prompt measured here) and it adds `~1.6 GiB` VRAM plus a prefix-reuse tradeoff.
- **Packing/INT3:** `INT3-G32` requires calibrated smooth vectors for best quality; `loom_pack --quant int3_g32 --calibrate <corpus.txt>` runs native C++ streaming calibration (supports Muse nested `model.language_model.*` names, centered RMSNorm, weightless Q/K norm, gated attention, per-layer RoPE/NoPE). `LOOM_MUSE_ROW_SCALE=1` is opt-in row-scaled INT3 WMMA prefill; default is exact per-g32.
- **Validation:** unit coverage in `test_chat_template` (Muse template/tool parsing), `test_loom_pack_cli` (Muse INT3 calibrated pack), `test_kv_cache` (ring/INT8 KV), `test_loom_decode` (BF16 ring/sliding split-K parity), and `test_lloyd3nz`; plus coherent generation on the packed 30B checkpoint. A full Hugging Face logit/eval suite is not automated.

### General
- `.loom` packing uses streaming CPU quantization; large INT8 packs take tens of seconds.
- Some non-Zaya/legacy paths still rely on BF16 or INT4 W4A8 kernels and have separate tuning gaps (see `docs/SLOW_KERNELS_CHECKLIST.md`).

---

## Testing

```powershell
# Full CTest suite (requires built GPU targets)
ctest --preset windows-release --output-on-failure

# Targeted unit/GPU tests
ctest --test-dir build\windows-release --output-on-failure `
  -R "test_tokenizer|test_chat_template|test_sampler|test_loom_pack_cli|test_loom_container|test_lloyd3nz|test_lloyd3nz_quant|test_flydsl_gpu|test_linear_i8_w8a8|test_moe_v2|test_dory2_gdp|test_dory2_ops|test_dory2_sdpa_g3|test_dflash2_gpu|test_lfm3_vision|test_lfm3_audio|test_lfm3_audio_out"
```

Parity scripts live in `tests/parity/`.

---

## Documentation

- [RELEASE_NOTES.md](RELEASE_NOTES.md) - current release notes (`0.0.8-alpha`)
- [docs/DESIGN.md](docs/DESIGN.md) - original architecture/design document (historical v0 draft; some sections predate current model/runtime work)
- [docs/LOOM_CONTAINER_SPEC.md](docs/LOOM_CONTAINER_SPEC.md) — `.loom` binary container specification
- [docs/SLOW_KERNELS_CHECKLIST.md](docs/SLOW_KERNELS_CHECKLIST.md) — performance notes and remaining kernel gaps

## License

MIT — see [LICENSE](LICENSE).
