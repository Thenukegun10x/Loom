# AGENTS.md — Working in the Loom repository

This file tells coding agents what Loom is, how the repository is organized, and how to build, test, benchmark, release, and extend it safely.

## What Loom is

**Loom Inference Engine** (`v0.0.7-alpha`) is a standalone C++20 + HIP inference engine for AMD GPUs (`gfx1201`, RX 9070 XT). GPU kernels are written in FlyDSL (`@flyc.kernel` / `@flyc.jit`) and compiled **ahead of time (AOT)** into native `.obj` files with embedded HSACO (`276` manifest kernel entries in `kernels/flydsl/manifest.json` and `LOOM_AOT_KERNEL_IDS`). Production binaries (`loom_run`, `loom_serve`, `loom_pack`, `loom_inspect`, `loom_tokenize`, `loom_bench`) are statically linked (`/MT`) with **no Python, PyTorch, FlyDSL, or VC++ Redistributable dependency at runtime** (only `amdhip64_7.dll` and the AMD GPU driver).

Validated models (all 8):
- **Dory2.0-4B** (`dory2` looped hybrid GDP+attention: 14 input / 24 shared recurrent loops / 14 output layers, default `K=4` loops, `--loops`, `--last-loop` shared recurrent KV, INT8 `.loom`, optional self-speculative `loop_draft` MTP via `--draft-loops`/`--draft-cap` which is typically slower than AR).
- **LFM2.5-8B-A1B** (`lfm2_moe` hybrid: 18 shortconv `K=3` / 6 attn `D=64`, `E=32` top-4) + companion **DSpark** draft (`rope_interleaved=true`, BF16 KV, INT8 `lm_head`).
- **Inkling-2-Mini** (looped MoE: resident NVFP4 `L0–19`, offloaded INT8 `L20–23`, AttnRes, MessageGate, shortconv, GPU `hLFU32` paging, AVX-512 `--cpu-miss`, built-in DFlare MTP `inkling2_loop_mtp`, 128k INT8 KV).
- **LFM3-VL-2B** (tri-hybrid: 13 conv / 6 full / 5 sliding attn, sandwich norms, tied 128k embeddings, BF16 & INT8 KV up to 128k+) + companion **DFlash2** draft (`DFlash2DraftLfm3`).
- **LFM3-Omni-2B** (LFM3 text + `.vloom` vision tower + `.aloom` audio encoder / depth decoder / 24 kHz LiquidCodec BF16 trio, AR).
- **Zaya-1.5-8B** (CCA + router EDA + top-1 MoE, AR + single-forward self-speculative diffusion).
- **MiniCPM5-15B-A2.5B** (Llama-style MoE + optional DSpark draft; generic CPU-hook offloading + LES).
- **MiniCPM5-2B** (Llama-style dense + optional DSpark draft).

In progress / upcoming: `LFM2.5-24B-A2B-FP8` (`lfm2_moe`, 40 layers, `E=64` top-4, `moe_intermediate=1536`, `compressed-tensors` block-FP8 source; `--quant-rules` and `.weight_scale` fallback are implemented in the packer — see FP8 packer note below).

Read `README.md` for user-facing usage and alpha limitations, `RELEASE_NOTES.md` for `v0.0.7-alpha` notes, `docs/LOOM_CONTAINER_SPEC.md` for `.loom`/`.vloom`/`.aloom`, `docs/DFLASH2.md` for DFlash2, `docs/SLOW_KERNELS_CHECKLIST.md` for open kernel performance gaps, and `docs/DESIGN.md` (historical v0 draft).

## Environment (Windows dev box)

- OS / SDK: Windows x64, ROCm 7.2 at `C:/Program Files/AMD/ROCm/7.2`, VS 2022 Build Tools (`vcvars64.bat`).
- Multi-GPU box note: **device `0` is an integrated `gfx1036` iGPU; device `1` is the RX 9070 XT (`gfx1201`).** Any standalone microbenchmark or new runtime entry point must explicitly pick/set the `gfx1201` device (never assume device `0`!).
- Primary build directory: `build/windows-release` (Ninja + `clang-cl`, configured by `CMakePresets.json`).
- Repo Python venv: `.venv/Scripts/python.exe` (Python 3.12) with FlyDSL, CPU PyTorch, NumPy. **Use `.venv` for anything importing `flydsl` or running build/pack scripts.**
- FlyDSL wheel is a local Windows wheel (`flydsl 0.6.1`, `C:/flyb/wheels/flydsl-0.6.1-cp312-cp312-win_amd64.whl`, built locally from `ROCm/FlyDSL` tag `v0.6.1` against patched LLVM/MLIR under `flydsl-build/`), not PyPI (PyPI has Linux wheels only). Do not blindly upgrade FlyDSL/LLVM without rebuilding/testing the AOT pipeline (full AOT rebuild, CTest, perf dashboard).
- System Python has CPU Torch + Transformers (useful for HF reference/tokenizer comparisons; `.venv` does not have Transformers).
- Model checkpoints and packed `.loom`/`.vloom`/`.aloom` files live outside the repo under `G:\Models Hip Inference\`. Never commit models, `.loom`/`.vloom`/`.aloom`, `*.safetensors`, `build/`, `dist/`, `.venv/`, or generated AOT artifacts.

## Build and test

When invoking CMake/Ninja from PowerShell without an already-initialized VS developer shell, wrap with `vcvars64.bat`:

```powershell
# Build release targets (-j 8 on Windows, not unbounded parallelism)
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cmake --build build\windows-release -j 8'

# Build specific targets
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cmake --build build\windows-release --target loom_run loom_serve -j 8'

# Fast targeted CTest suite
ctest --test-dir build\windows-release --output-on-failure `
  -R "test_opset|test_tokenizer|test_sampler|test_stream_parser|test_chat_template|test_flydsl_gpu|test_loom_decode|test_linear_i8_w8a8|test_moe_v2|test_engine_session|test_cpu_w4a8|test_cpu_w8a8"

# Full CTest suite
ctest --preset windows-release --output-on-failure

# CPU-only build preset (matches GitHub Actions CI)
cmake --preset windows-cpu
cmake --build --preset windows-cpu --parallel
ctest --preset windows-cpu --output-on-failure
```

CI & AVX-512 rules:
- GitHub Actions CI (`.github/workflows/ci.yml`) runs a **CPU-only build on `windows-latest`, whose runners do NOT have AVX-512**.
- In `CMakeLists.txt`, AVX-512 compiler flags (`/arch:AVX512` / `-mavx512*`) are scoped via `set_source_files_properties` strictly to `src/cpu/linear_i4_w4a8_avx512.cpp` and `src/cpu/linear_i8_w8a8_avx512.cpp` — keep `src/cpu/cpu_thread_pool.cpp` portable.
- Keep the runtime CPUID + XGETBV `cpu_has_avx512_vnni()` guard at the very top of `main()` in `tests/unit/test_cpu_w4a8.cpp` and `tests/unit/test_cpu_w8a8.cpp` (before constructing `CpuThreadPool`), so non-AVX-512 runners print `[SKIP]` and exit `0` instead of crashing with `Illegal`.

GPU execution rule:
- **Never run two GPU jobs in parallel** (concurrent model loads, benchmarks, or server + CLI runs cause VRAM spill/contention and invalid timings).
- Always run benchmarks sequentially with no competing GPU processes, and report whether runs are cold or warmed.

## Quick model commands (`G:\Models Hip Inference`)

- **Dory2.0-4B (`dory2.0-4b-int8.loom`, looped hybrid GDP+attention):**
  ```powershell
  .\build\windows-release\loom_run.exe `
    --model "G:\Models Hip Inference\Dory2.0-4B-BF16\dory2.0-4b-int8.loom" `
    --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --loops 4 `
    --prompt "Write a Python function to check if a number is prime. Return only the code." `
    --no-thinking --max-new 128 --temperature 0
  ```
  *(`--last-loop` shares 1 KV slot across loops. Optional self-speculative `loop_draft` MTP via `--draft-loops 1 --draft-cap 3` is **typically slower than AR** — omit both flags for normal use. Sampling preset id `dory2` (`temp 1.0`, `top_p 0.95`).)*
- **LFM2.5-8B-A1B + DSpark (`BF16` KV only, INT8 `lm_head`):**
  ```powershell
  .\build\windows-release\loom_serve.exe `
    --model "G:\Models Hip Inference\LFM2.5-8B-A1B\lfm2.5-8b-a1b-i4-lmh8.loom" `
    --draft "G:\Models Hip Inference\LFM2.5-8B-A1B-DSpark\lfm2.5-8b-a1b-dspark-i8.loom" `
    --kv-dtype bf16 --max-seq 65536 --chunk-size 1024 --host 0.0.0.0 --port 12345
  ```
- **LFM3-VL-2B INT8 + DFlash2:**
  ```powershell
  .\build\windows-release\loom_serve.exe `
    --model "G:\Models Hip Inference\LFM3-VL-2B\lfm3-vl-2b-i8.loom" `
    --draft "G:\Models Hip Inference\LFM3-VL-2B-DFlash2\lfm3-vl-2b-dflash2-vl-i8.loom" `
    --kv-dtype bf16 --max-seq 65536 --chunk-size 768 --host 0.0.0.0 --port 12345
  ```
  *(Use `--kv-dtype int8 --no-draft` for 128k–256k context.)*
- **LFM3-Omni-2B BF16 multimodal trio (text + vision + audio in/out):**
  ```powershell
  .\build\windows-release\loom_serve.exe `
    --model  "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.loom" `
    --vision "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.vloom" `
    --audio  "G:\Models Hip Inference\LFM3-Omni-2B\lfm3-omni-2b.aloom" `
    --kv-dtype bf16 --max-seq 4096 --chunk-size 768 --port 8000
  ```
- **Inkling-2-Mini (16 GB VRAM offloaded AR; omit `--draft` at `0.42 GB` cache):**
  ```powershell
  .\build\windows-release\loom_serve.exe `
    --model "G:\Models Hip Inference\Inkling-2-Mini\inkling-2-mini-nvfp4-rwht-packed.loom" `
    --expert-cache-gb 0.42 --offload-embeddings --kv-dtype int8 `
    --max-seq 65536 --chunk-size 768 --host 0.0.0.0 --port 12345
  ```
  *(With `--expert-cache-gb 0.42` / `13` slots, DFlare MTP caps `draft_cap 8 -> 0`; passing `--draft` in that config wastes a zero-proposal draft forward and halves decode speed!)*
- **Zaya-1.5-8B (`BF16` or `INT8` KV; single-forward diffusion built into `.loom`):**
  ```powershell
  .\build\windows-release\loom_run.exe `
    --model "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-ar-int8.loom" `
    --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 `
    --prompt "The capital of France is" --no-thinking --max-new 24 --temperature 0
  ```
- **Useful debugging tools:**
  - `.\build\windows-release\loom_inspect.exe <model.loom> --verify --tensors` (add `--check-companion <path>` for `.vloom`/`.aloom`/draft UUID checks)
  - `.\build\windows-release\loom_tokenize.exe --tokenizer <tokenizer.json> encode --text "hello"`
  - `.\build\windows-release\bench_attn.exe --json` (deterministic fixed-shape attention microbenchmark, auto-selects discrete `gfx1201`)
  - Per-node GPU profiling: `loom_run.exe ... --profile` (optional `LOOM_PROFILE_SECTIONS="draft,verify"`, `LOOM_PROFILE_VERIFY_M=9`, `LOOM_PROFILE_ABLATE=1`)

## Code map

- `include/loom/`: public headers (`engine.hpp`, `weight_store.hpp`, `loom_container.hpp`, `tokenizer.hpp`, `chat_template.hpp`, `stream_parser.hpp`, `sampler.hpp`, `cpu_w4a8.hpp`, `cpu_w8a8.hpp`, `graph`, `opset`, `registry`).
- `src/runtime/`:
  - `engine.cpp`: engine lifecycle, weight/KV/state allocation, model graph builders (`decoder`, `lfm2_moe`, `lfm3`, `inkling`, `zaya`, `dspark`, `dflash2`, `dflare`), prefill/decode/speculative loops, profiling.
  - `expert_tier.cpp`: offloaded expert pinning, VRAM cache, layer-major group-staged prefill, GPU paging / CPU-hook paging, LES.
  - `lfm3_vision.cpp`, `lfm3_audio.cpp`, `lfm3_audio_out.cpp`: LFM3-Omni vision tower (WIC + 14-layer hybrid), audio STT (WAV + Slaney log-mel + 17-layer LFM2 encoder), audio TTS (3-layer MaskGIT depth decoder + 8-layer LiquidCodec 24 kHz WAV).
- `src/cpu/`: `cpu_thread_pool.cpp`, `linear_i4_w4a8_avx512.cpp`, `linear_i8_w8a8_avx512.cpp` (zero-copy `--cpu-miss` + CPU W4A8/W8A8).
- `src/core/`, `src/exec/`, `src/kv/`, `src/registry/`, `src/capi/`: arena planner, types, graph/executor/`hip_runtime.hpp`/IR dump, `kv_cache.cpp`, kernel registry, C API.
- `src/opset/`: `core_v1.cpp`, `core_v2.cpp`, `opset.cpp` (ops are additive: add v2 ops/attrs without breaking v1).
- `src/io/`: `loom_container.cpp`, `loom_quant.cpp`, `loom_json.hpp`, `safetensors.cpp`.
- `src/text/`: `tokenizer.cpp`, `chat_template.cpp` (`ChatML`, `Plain`, `Zaya`, `Inkling2`, `Lfm2`, `Lfm3`, `Dory2`), `stream_parser.cpp`, `sampler.cpp`, `sampler_presets.cpp`, `unicode_tables.{cpp,hpp}`.
- `kernels/flydsl/`:
  - Registry & dispatch: `core_v1_kernels.py`, `manifest.json`.
  - Linear / MoE: `linear_i8_w8a8.py`, `linear_i4_w4a8.py`, `moe_v2.py`, `nvfp4.py`, `nvfp4_wmma.py`, `nvfp4_fp8_wmma.py`, `nvfp4_scale.py`.
  - Attention / KV / RoPE: `sdpa_d64.py`, `kv_cache.py`, `kv_i8.py`, `rope_kv.py`, `loom_decode.py`, `loom_prefill_i8.py`.
  - Offloading / Paging / Speculative: `expert_copy.py`, `expert_les.py`, `expert_page.py`, `dflare.py`, `dflash2.py`.
  - Model-specific: `dory2_gdp.py`, `dory2_ops.py`, `lfm3.py`, `vision_v2.py`, `audio_v2.py`, `inkling.py`, `inkling_decode_opt.py`, `inkling_i8_wmma.py`, `inkling_kv_i8.py`, `inkling_msg_gate.py`, `inkling_sdpa.py`, `zaya.py`, `embedding.py`.
- `tools/`:
  - Runtime CLIs: `loom_run.cpp`, `loom_serve.cpp`, `loom_inspect.cpp`, `loom_tokenize.cpp`, `loom_pack.cpp` (native C++ packer; `loom_pack_i4.py` is deprecated).
  - AOT / tuning: `compile_aot.py`, `autotune.py`, `autotune_specs.py`, `tuning/gfx1201/dispatch_v2.json`.
  - Benchmarks / release: `bench_attn.cpp`, `loom_bench.cpp`, `bench_i4_w4a8.cpp`, `bench_cpu_w4a8.cpp`, `bench_cpu_w8a8.cpp`, `run_perf_dashboard.ps1`, `package_release.ps1`.
- `docs/perf/`: `history.json` (schema 2), `index.html` (GitHub Pages dashboard with live regression banner).
- `tests/unit/` (`33` tests across CPU, IO, text, GPU kernels, speculative, multimodal) and `tests/parity/` (CPU Torch parity scripts).

## AOT kernel workflow

When adding or changing a kernel:
1. Define the kernel/factory in `kernels/flydsl/<file>.py`.
2. Import and expose it in `FACTORIES` in `kernels/flydsl/core_v1_kernels.py`.
3. Add the manifest entry in `kernels/flydsl/manifest.json` (`id`, `domain`, `op_name`, `since_version`, `factory`, `dtype`, `abi_kind`, `in_dtypes`, `out_dtypes`, `params`).
4. Add the kernel ID to `LOOM_AOT_KERNEL_IDS` in `CMakeLists.txt`.
5. Add any new `.py` source file to **both** the CMake custom-command `DEPENDS` list in `CMakeLists.txt` and `dep_files` / `extra_deps` in `tools/compile_aot.py` (otherwise AOT cache misses edits).
6. Implement/update the op schema in `src/opset/core_v2.cpp` and engine wiring in `src/runtime/engine.cpp`.
7. Update custom wrappers/workspace/registration (`_emit_*` functions in `tools/compile_aot.py`), setting `workspace_fn` on `KernelEntry` whenever a wrapper uses `ctx.workspace`.
8. **Always pass `--dispatch tuning/gfx1201/dispatch_v2.json`** if invoking `tools/compile_aot.py` manually (omitting `--dispatch` silently recompiles tuned entries with defaults!).
9. Rebuild via CMake, verify numerical parity (`tests/unit/` or standalone check), and benchmark sequentially.

AOT notes:
- Do not hand-edit `build/windows-release/aot/gfx1201/*`; fix the generator or kernel source instead.
- Do not silently rewrite `tuning/gfx1201/dispatch_v2.json`.
- AOT compile failures on `ocml.bc` or `C:\Users\armor\.flydsl` inside a restricted sandbox indicate filesystem access limits — re-run only the `compile_aot.py` step outside the sandbox if needed.

## Model, runtime & kernel conventions

- C++20, exceptions disabled in runtime paths; return and propagate `Status::error(StatusCode::..., "message")`.
- **Multi-threading & HIP device safety (critical):** `loom_serve` spawns a fresh `std::thread` per HTTP connection. On Windows with `gfx1036` (`dev 0`) + `gfx1201` (`dev 1`), each new thread defaults to `dev 0`, causing eager AOT launches to fail with `FLYDSL_AOT_ERR_NOT_LOADED (rc=-2)`. Every `LoomEngine` entry point that runs GPU work (`generate()`, `generate_audio()`, etc.) **must call `hipSetDevice(s.dev_idx)`** under the engine mutex.
- **Dory2 (`dory2`) conventions:**
  - `14` input layers + `24` shared recurrent layers looped `K` times (default `4`) + `14` output layers; `NoPE` (no RoPE), `hidden_act=relu2`, hybrid `linear_attention` (GDP, `DK=64`, `DV=32`, `m=3` Householder steps) and full attention (`GQA=3`, `D=128`, `KVH=8`).
  - `--loops <1..8>` (`LOOM_DORY2_LOOPS`), `--last-loop` (`LOOM_DORY2_KV_MODE=last_loop|per_loop`) share one recurrent-attention KV slot (`2.5×` smaller KV at `K=4`).
  - Optional self-speculative `loop_draft` (MTP, off unless `--draft-loops > 0` or `--draft-cap > 0`) requires `--loops >= 2`: drafts at `draft_loops` (default 1), verifies at `loops` with lossless snapshots + `M=2` catch-up; `input_layers 0..13` are reused across draft/verify. Adaptive default: per-`M` verify graphs (`M=2..verify_n`), optional draft top1-top2 margin early stop (`LOOM_DORY2_SPEC_MARGIN`, default off), and a 3-round rolling-acceptance gate (`LOOM_DORY2_SPEC_MIN_ACCEPT` default `0.55`, `..._WINDOW=3`) that switches to AR fallback for `..._FALLBACK_WINDOW=32` tokens and probes again after replaying those tokens through the draft in batch; `LOOM_DORY2_SPEC_ADAPT=0` restores the legacy fixed-draft loop, `LOOM_DORY2_SPEC_TRACE=1` logs margins/acceptance/fallback.
  - Sampling preset id `dory2`, official vendor `NVIDIA Nemotron Labs` (`temp 1.0`, `top_p 0.95`). Chat template kind `Dory2` defaults to thinking enabled.
  - Prefix cache is hybrid-aware: `LOOMKV02` disk cache + host-RAM multi-slot LRU (`LOOM_PREFIX_CACHE_RAM_MB`, default `2048`, `0` disables, max `8` slots) keyed on loop count/draft loops/last-loop flags.
- **LFM2.5 (`lfm2_moe`) conventions:**
  - `D=64` attention, `K=3` shortconv, INT8 `lm_head` preferred, INT4 `g32/r128` stacked experts, BF16 KV only.
  - `linear_i8_w8a8` routes `M=9..15` (`gemm`, `qkv`, `gu_silu`) and `lm_head` (`M<=16`) to `wmma_m16` (eliminates `m_tile=8` double weight reads).
  - `sdpa_kv_wmma_d64_splitk` (`M=2..15`, priority `350`, below `sdpa_kv_wmma_d64` `400`, above `sdpa_kv_d64` `150`) reuses `loom_decode_d64_combine` (`1 / 16 / 32` splits).
  - `g32_a128` MoE routes `M<=15` to dynamic `rem==1/2/4` streaming `fastgrp` kernels (`cache_mod=3`, zero K-loop barriers; `gu_q8_grp`: `132` VGPRs / `2 KB` LDS / `0` spills; `down_grp`: `87` VGPRs / `0` LDS / `0` spills) and keeps `wmma` for `M>=16` prefill (`~10k tok/s` at `6.8k`). Do not replace `gu_wmma` with `BK=256` or shared `b_lds` (both regressed prefill).
- **Inkling-2-Mini conventions:**
  - `LOOM_VRAM_HEADROOM_MB` (default `1920`) clamps `expert_cache` via `hipMemGetInfo` to prevent WDDM spills at `64k`/`128k`.
  - `LOOM_LM_MAX_SLAB_MB` (default `1024`) caps `lm_prefill` pinned host slab into outer windows (fixes `64k`/`128k` `rc=719`).
  - `LOOM_NVFP4_FP8_WMMA=1` is experimental and off by default (slower + higher error on `gfx1201` than BF16 WMMA).
  - LES is disabled on Inkling (`tcfg.les_k = 0`) and bypassed under `gpu_paging=1`; active decode eviction is GPU `hLFU32`.
- **LFM3 (`VL`/`Omni`) conventions:**
  - `DraftGraphIo::linear` must honor explicit `qe->rot_kind == "none"` QMET entries instead of overriding with container-level `model.quant_rot_block`.
  - `LFM3-VL-2B` uses `DFlash2`; `LFM3-Omni-2B` runs the BF16 `.loom`/`.vloom`/`.aloom` trio (quantized companions pack via `--vision-quant`/`--audio-quant` but runtime validates BF16 trio).
- **Zaya conventions:**
  - CCA ring state (`[16, C]`, `[16, KVHALF]`) resets per request; prefix cache/disk reuse disabled.
  - Single-forward uses fixed `M = (draft_steps+1) + block_size` (`24` default), `sdpa_kv_sf` BF16 WMMA Split-K, INT8 diffusion head + `markov_i8_w8a8_chain`. `--no-draft` forces AR (`M=1`).
- **Packer rules & FP8 source packing note (`tools/loom_pack.cpp`):**
  - `--quant-rules` / `--tensor-types` accept first-match-wins ECMAScript regex overrides with per-tensor `dtype`, `group_size`, `rot_block`, `rot_seed`, `qmin`, `mse_clip`; used for mixed-precision packs.
  - Block-scaled FP8 decoding supports both `<weight>_scale_inv` (Qwen naming) and `<prefix>.weight_scale` (`compressed-tensors`, e.g. `LFM2.5-24B-A2B-FP8`) including per-member FP8 block scales for stacked MoE tensors.

## Chat templates, tool calling & `loom_serve`

`detect_chat_template_kind()` dispatches 7 kinds (`src/text/chat_template.cpp`):
- **`Dory2`**: detected via `truncate_history_thinking` + `<parameter=` in the template hint; `# Tools` `<tools><function=...><parameter=...>` block, `<|im_start|>` turns, default thinking enabled, strips thinking before the last user turn, developer role treated like system.
- **`Inkling2`**: `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`, `<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`, resolved `<|message_tool|>NAME` headers, `parse_inkling2_tool_calls`, stops `<|content_model_end_sampling|>` / `<|message_user|>`, `starts_in_reasoning = false`, inline `Inkling2` stream router in `loom_serve.cpp` splitting `<|content_thinking|>`, `<|content_text|>`, and tool invocations.
- **`Zaya`**: mandatory system turn, hybrid thinking (`<think>` / `<think></think>`), `<zyphra_tool_call>` / `<zyphra_tool_response>`.
- **`Lfm2`**: `List of tools: [...]`, Pythonic `<|tool_call_start|>[fn(k='v')]<|tool_call_end|>`, `parse_lfm2_tool_calls`, streaming hold-back/suppression in `loom_serve.cpp`.
- **`Lfm3`**: detected via `<tool_call>\n<function=`, `<parameter=`, `render_tool_calls` (must stay **before** `ChatML`!). Renders `<tools>` JSON lines (unwraps `tool.function`, skips `defer_loading`), `<tool_call><function=...><parameter=...>`, `<|im_start|>tool\n<tool_response>`, strips thinking before the last user message, and honors per-model default `enable_thinking` (`true` `<think>` on `LFM3-VL-2B`, `false` `<think></think>` on `LFM3-Omni-2B`).
- **`ChatML`**: MiniCPM5/Qwen fallback (`<function name="..."><param name="...">`, `parse_xml_tool_calls` also parses `<function=NAME><parameter=ARG>` and strips `<tool_call>`/`<zyphra_tool_call>` wrappers).
- **`Plain`**: `role: content\n`.

Validate tokenizer/template edits against Hugging Face `AutoTokenizer` (feed UTF-8 via stdin on Windows; narrow argv may mangle non-ASCII) and run `test_chat_template`, `test_stream_parser`, and `test_tokenizer`. When testing `loom_serve` live, test **both** `stream=false` and `stream=true` against `/v1/responses`.

## Perf dashboard & release workflow

- **Dashboard benchmarker (`tools/run_perf_dashboard.ps1`, schema 2):**
  - Runs sequentially: `bench_attn --json --json-out <temp>` (GPU stabilization + adaptive rounds until the median 95% CI half-width `<= --target-ci`; binary default `1.0%`, dashboard passes `1.5%`), `LFM3-VL-2B` (`Reps..MaxReps` adaptive warmed median + `--max-new 16 --profile` with `LOOM_PROFILE_SECTIONS=decode`, `LOOM_PROFILE_ABLATE=1`, `LOOM_PROFILE_ABLATE_FILTER` for the 5 decode GEMVs), and `LFM2.5-8B-A1B + DSpark` (`Reps..MaxReps` adaptive warmed median + optional `-Prompt6k` + `verify M=9` profile).
  - Clock/power robustness: warmup/stabilize (`-StabilizeMs`, default `1500`), adaptive model reps (`-Reps` default `3` .. `-MaxReps` default `7` until max throughput median 95% CI half-width `<= -AdaptiveTargetPct`, default `2.0%`), and event-free ABBA isolation metrics (`ablate_us`, `ablate_iso_us`, `ablate_iso_noise_pct`) for profiled kernels. `noise_pct` fields mean **~95% CI half-width of the reported median** = `max(t95(n) * 1.2533 * 1.4826 * MAD/median / sqrt(n), (max-min)/median / (1.5*sqrt(n)) * 100)` (second term guards against sparse outliers collapsing MAD); `spread_pct`/`iqr_pct`/`mad_pct` remain raw sample dispersion. Event-inflated profile numbers are never regression-gated once ablation is present (`-StrictTiny` restores legacy event comparison); single-rep workloads have null CI and fall back to `-UnknownNoisePct` (default `2.0%`).
  - Checks regressions against `-BaselineCommit` (or latest prior run) at `-WarnPct` (default `5.0%`) with a noise gate: require `|delta| >= max(WarnPct, 2.0 * max(cur_noise, prev_noise))`, otherwise report `[NOISY]`; supports `[SKIP]` when an event-profiled kernel has no matching ablation baseline and `[VARIANT]` when the kernel variant id changed (compares timings against the latest compatible run instead of silently skipping). Legacy history kernel entries lacking both `noise_pct` and `spread_pct` metadata are reported `[NOISY]`/`[OK]` without hard gating (unless `-StrictTiny`) because cross-session clock/power drift cannot be separated from code changes. Supports `-NoWrite`, `-FailOnRegression` (exit `2`), `-StrictTiny`, `-Notes`, `-Publish`.
  - **Keep `docs/perf/history.json` formatted as clean 2-space UTF-8 without BOM** (PowerShell 5.1 `Set-Content -Encoding UTF8` writes a BOM + 4-space-per-level indent; normalize via Python `json.dumps(..., indent=2, ensure_ascii=False) + '\n'` before committing).
  - `docs/perf/index.html` renders a live regression warning banner comparing `sel-run` vs `sel-prev`, preferring ABBA isolation and honoring the same noise gates. Pushing to `main` triggers `Deploy Perf Dashboard` (GitHub Pages).
- **PowerShell 5.1 gotcha:** with `$ErrorActionPreference = "Stop"`, capturing native stderr via `2>&1` throws `NativeCommandError`. Always wrap native capture with `Invoke-NativeCapture` (temporarily `$ErrorActionPreference = "Continue"` and check `$LASTEXITCODE`).
- **Release checklist:**
  1. Bump `VERSION` in `CMakeLists.txt` (sets `LOOM_VERSION_STRING="${PROJECT_VERSION}-alpha"`).
  2. Update `RELEASE_NOTES.md` and `README.md` (status banner, table, quick start, measured numbers, kernel count, doc link).
  3. Rebuild `loom_run loom_serve loom_pack loom_inspect loom_tokenize loom_bench` and run targeted CTest suite.
  4. Run `tools/run_perf_dashboard.ps1` (if kernels/models changed), inspect regression output, normalize `history.json`.
  5. Commit, create annotated tag `vX.Y.Z-alpha`, push `main` and tag, wait for `CI` + `Deploy Perf Dashboard` green.
  6. Pack ZIP matching prior releases: `powershell -ExecutionPolicy Bypass -File ".\tools\package_release.ps1" -IncludeHipRuntime` (verifies zero dynamic CRT imports and writes `.sha256`).
  7. Publish prerelease via `gh release create vX.Y.Z-alpha "dist/loom-X.Y.Z-alpha-windows-x64-gfx1201.zip" --title "Loom X.Y.Z-alpha" --prerelease --notes-file "RELEASE_NOTES.md"`.

## Git hygiene

- Keep commits focused and descriptive (`feat(...)`, `fix(...)`, `perf(...)`, `chore(release): ...`).
- Never commit `.venv/`, `build/`, `dist/`, `*.safetensors`, `*.loom`, `*.vloom`, `*.aloom`, binaries/DLLs, or generated AOT artifacts.
- Do not commit, push, or publish releases without user confirmation.
- `LICENSE` is MIT; keep alpha limitations honest in `README.md` and `RELEASE_NOTES.md`.
