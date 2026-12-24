# AGENTS.md — Working in the Loom repository

This file tells coding agents what this repository is, how it is organized, and how to build, test, and change it safely.

## What Loom is

**Loom Inference Engine** is a C++20 + HIP inference engine for AMD GPUs. GPU kernels are written in FlyDSL (`@flyc.kernel` / `@flyc.jit`) and compiled **ahead of time (AOT)** into native `.obj` files with embedded HSACO. Production binaries (`loom_run`, `loom_serve`, etc.) have **no Python/PyTorch/FlyDSL dependency at runtime**.

Current status: **alpha**, focused on autoregressive (AR) and single-forward self-speculative diffusion inference for Zaya-1.5-8B on `gfx1201` (RX 9070 XT), while retaining earlier MiniCPM5/DSpark paths.

Read `README.md` first for user-facing usage and alpha limitations. `docs/DESIGN.md` is a historical v0 design document (some details are stale); `docs/LOOM_CONTAINER_SPEC.md` describes the `.loom` file format; `docs/SLOW_KERNELS_CHECKLIST.md` tracks known kernel performance gaps.

## Environment (Windows dev box)

- Platform: Windows x64, ROCm 7.2 at `C:/Program Files/AMD/ROCm/7.2`.
- Primary build directory: `build/windows-release` (Ninja + clang-cl). Configured by `CMakePresets.json`.
- Repo Python venv: `.venv/Scripts/python.exe` (Python 3.12) with FlyDSL, CPU PyTorch, NumPy. **Use `.venv` for anything importing `flydsl` or running build/pack scripts.**
- FlyDSL wheel in this environment is a local dev wheel (`flydsl 0.5.4.dev359`) from `C:/flyb/wheels`, not PyPI. Do not blindly upgrade FlyDSL/LLVM without rebuilding/testing the AOT pipeline.
- System Python has CPU Torch + Transformers 5.27.1; it is useful for Hugging Face reference/tokenizer comparisons (`.venv` does not have Transformers).
- Model checkpoints and packed `.loom` files live outside the repo (for example `G:\Models Hip Inference\Zaya-1.5-8b`). Never commit models, `.loom` files, `build/`, or `MiniCPM5-Raw/`.

## Build and test

```powershell
# Build everything in the configured release preset
cmake --build build\windows-release -j 8

# Build one target
cmake --build build\windows-release --target loom_run -j 8

# Targeted tests (fast path while iterating)
ctest --test-dir build\windows-release --output-on-failure `
  -R "test_tokenizer|test_chat_template|test_loom_pack_cli|test_loom_container|test_opset|test_engine_session|test_flydsl_gpu|test_linear_i8_w8a8|test_moe_v2|test_stream_parser|test_sampler"

# Full CTest suite
ctest --preset windows-release --output-on-failure

# CPU-only build preset
cmake --preset windows-cpu
cmake --build --preset windows-cpu --parallel
ctest --preset windows-cpu --output-on-failure
```

Notes:
- On Windows, prefer `-j 8` rather than unbounded parallelism.
- **Never run two GPU jobs in parallel**: loading two 9 GB models or benchmarking simultaneously causes VRAM spill/contention and invalid timings.
- For benchmark numbers, run sequentially with no competing GPU processes. Rotate/pollute weight buffers or use adequate batch sizes when microbenchmarking small kernels (see `docs/SLOW_KERNELS_CHECKLIST.md`).

## Zaya quick commands

Pack the real checkpoint (requires ~17 GB source safetensors and ~9.3 GB output):

```powershell
.\build\windows-release\loom_pack.exe `
  --model-dir "G:\Models Hip Inference\Zaya-1.5-8b" `
  --out "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-ar-int8.loom" `
  --embed-tokenizer --no-checksums
```

Run a clean chat completion:

```powershell
.\build\windows-release\loom_run.exe `
  --model "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-ar-int8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 `
  --prompt "The capital of France is" --no-thinking --max-new 24 --temperature 0
```

Serve:

```powershell
.\build\windows-release\loom_serve.exe `
  --model "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-ar-int8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --port 8000
```

`loom_run --prompt` applies the embedded/model chat template automatically; `--raw-prompt` bypasses it, and `--no-thinking`/`--enable-thinking` control Zaya's `enable_thinking` template mode.

Synthetic tiny Zaya test model and reference logits live in `build/zaya_tiny/` (generated locally, not tracked).

## Code map

- `include/loom/`: public runtime headers — `engine.hpp`, `weight_store.hpp`, `loom_container.hpp`, `tokenizer.hpp`, `chat_template.hpp`, graph/opset/registry headers.
- `src/runtime/engine.cpp`: engine lifecycle, weight/KV/state allocation, graph builders (`build_decoder_graph`, `build_zaya_decoder_graph`, `build_lm_head_graph`), prefill/decode/speculative loops, profiling.
- `src/opset/core_v1.cpp`, `src/opset/core_v2.cpp`: versioned op schemas and shape/dtype verification. Ops are additive: add v2 ops/attrs without breaking v1.
- `src/io/`: safetensors + `.loom` container reading/writing, config parsing.
- `src/text/`: tokenizer (BPE, byte fallback, literal split, ChatML), chat template rendering, tool parsing, streaming parsers.
- `kernels/flydsl/`: FlyDSL kernels. `core_v1_kernels.py`, `moe_v2.py`, `linear_i8_w8a8.py`, `linear_i4_w4a8.py`, `kv_i8.py`, `zaya.py`, etc.
- `kernels/flydsl/manifest.json`: AOT kernel specializations (op, variant, dtype, params, matching dtypes, internal-only flag).
- `tools/compile_aot.py`: compiles manifest entries with `flyc.compile(...).export_to_c(...)`, emits generated headers/objects and `register_kernels_<arch>.cpp`. Also emits custom wrappers for composite/workspace ops (including Zaya and INT8 MoE).
- `tools/loom_pack.cpp`: native C++ safetensors → `.loom` packer (default `--quant auto` mixed INT8/INT4 policy, expert stacking, synthetic tied LM head, tokenizer/chat template embedding).
- `tools/loom_pack_i4.py`: deprecated Python reference packer retained for parity checks (prints a deprecation warning; use `loom_pack`).
- `tools/loom_run.cpp`, `tools/loom_serve.cpp`: CLI generation and HTTP server.
- `tests/unit/`: C++ CTests. `tests/parity/`: CPU Torch parity scripts.

## AOT kernel workflow

When adding or changing a kernel:

1. Define the kernel/factory in `kernels/flydsl/<file>.py`.
2. Import and expose it in `FACTORIES` in `kernels/flydsl/core_v1_kernels.py`.
3. Add the manifest entry in `kernels/flydsl/manifest.json` (`id`, `domain`, `op_name`, `since_version`, `factory`, `dtype`, `abi_kind`, `in_dtypes`, `out_dtypes`, `params`).
4. Add the kernel ID to `LOOM_AOT_KERNEL_IDS` in `CMakeLists.txt`.
5. Add any new source file to both the CMake custom-command `DEPENDS` list in `CMakeLists.txt` and `dep_files` in `tools/compile_aot.py` (otherwise AOT cache will miss changes).
6. Implement/update the op schema in `src/opset/core_v2.cpp` and engine wiring in `src/runtime/engine.cpp`.
7. For ops with custom wrappers/workspace/registration (e.g., Zaya ops, INT8 MoE), update `_emit_zaya_cpp` / `_emit_zaya_reg` or the appropriate `_emit_*` functions in `tools/compile_aot.py`. Remember to set `workspace_fn` on `KernelEntry` when a wrapper uses `ctx.workspace`.
8. Rebuild `loom_run` (AOT recompilation is driven by CMake). Check the AOT compile log for warnings/cache hits.
9. Test correctness on a tiny model or focused GPU test, then benchmark.

AOT cache notes:
- Content-hash caching skips unchanged entries based on dependency files + manifest params. If you edit a kernel helper (e.g., `zaya.py`), the dependency hash changes and affected entries recompile.
- Generated files under `build/windows-release/aot/gfx1201/` are build artifacts. Do not hand-edit them; fix the generator/kernel instead.
- Stale `dispatch_v2.json` hash warnings are informational unless you are retuning; do not silently rewrite tuning tables.

## Model/runtime conventions

- C++20, exceptions disabled in runtime paths; use `Status::error(StatusCode::..., "message")` and propagate.
- Ops should be model-agnostic where practical (`affine_scale`, `residual_merge`, `rmsnorm_mixed`, `sdpa_kv`, generic MoE ops, etc.). Zaya-only semantics belong behind explicit ops/graphs only when needed.
- Keep model definitions outside the core executor; graph builders construct ops and bind external buffers/weights.
- Fabricated/quantized tensors use `WeightStore` names and QMET descriptors; e.g., tied Zaya embeddings keep BF16 `model.embed_tokens.weight` while a separate quantized `lm_head.weight` is preferred by `choose_lm_head_weight_name()`.
- INT8 linear ops (`linear_i8_w8a8`) expect BF16 activation input, BF16/weight buffers as declared, and produce BF16 output. Wrapper handles activation A8 quantization and workspace.
- Zaya experts are stacked 3D tensors `[E, N, K]` INT8 with FP16 per-row scales `[E, N]`, no rotation. The `moe_gu_i8`/`moe_down_i8` wrappers quantize BF16 activations to A8, then run vectorized sdot4 kernels with `rows_per_warp=4`.
- Zaya has CCA recurrent state buffers (`state_conv` ring `[16,C]`, `state_v` ring `[16,KVHALF]` per layer) reset per request; prefix cache/disk prefix reuse is disabled for Zaya. Single-forward mixed steps use ring state indexed by absolute position so rejected drafts do not require rollback; canvas rows branch from the anchor row's CCA state and never write state/KV.
- Single-forward graph: fixed `M = (draft_steps+1) + block_size` rows per request (24 at defaults), custom `sdpa_kv_sf` mask (verify rows causal; canvas rows bidirectional with prefix through anchor and skip drafts), `cca_mix/cca_state` attrs `verify_rows/canvas_rows`/`write_rows`, INT8 diffusion head + `markov_i8_w8a8_chain` seeded from the newly committed token. AR fallback graph remains `M=1` with ring state.
- Zaya requires `--kv-dtype bf16`; single-forward diffusion uses `draft-heads.safetensors` packed into the main `.loom` (`draft.single_forward` metadata; `diffusion_output_layer.weight` INT8, `diffusion_markov_head.w1` BF16, `diffusion_markov_head.w2` transposed `[vocab,256]` INT8). `--no-draft` forces AR; `--draft-cap N` sets drafts/step (1..7). Companion `--draft` DSpark models are still unsupported for Zaya.

## Tokenizer/chat template notes

- Zaya tokenizer requires: normalizer `Replace(" " -> "▁")`, `Split(" ", MergedWithPrevious)`, byte fallback, `fuse_unk`, added special tokens, BOS template prefix, and decode replacements (`▁` -> space, byte fallback).
- `render_chat_prompt` supports `ChatML` (MiniCPM5) and `Zaya` (mandatory system block, `enable_thinking` hybrid/true/false, `<zyphra_tool_call>` / `<zyphra_tool_response>`). Keep template detection (`detect_chat_template_kind`) aligned with the real `chat_template.jinja`.
- If you change tokenizer/chat behavior, validate IDs against Hugging Face `AutoTokenizer` on several ASCII/non-ASCII strings (feed UTF-8 via stdin on Windows; narrow argv may mangle non-ASCII).

## Zaya alpha limitations to preserve/document

- AR fallback works; companion DSpark/diffusion draft-head models are not used for Zaya (self-drafting single-forward only; no double-forward / AR-seed / confidence head). Sampled draft verification uses one-hot greedy drafts on host (correct, slower); greedy draft is the fast path. Naive attention kernel scales poorly past ~1k context; mixed 24-row kernel numerics can differ from AR M=1 near ties.
- BF16 KV only.
- Prefill uses `--chunk-size 1024` with grouped INT8 WMMA MoE kernels (`moe_gu_i8_preq`, `moe_down_i8`) for prefill; Zaya prompt tails use padded tail buckets (64/256/512 tokens) so short prompts do not fall back to per-token M=1 steps. Measured ~11.4k tok/s at 1k tokens (was ~2.7k at chunk 64 scalar MoE).
- Tool calling: generic parser exists; full Zaya tool behavior is not complete.
- Full logit parity against HF on the real 8B checkpoint is not automated; synthetic Zaya parity + coherent real generations are current validation.

## Useful debugging commands

```powershell
# Per-node GPU profile (prefill M=chunk + decode M=1)
.\build\windows-release\loom_run.exe --model <model.loom> --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 `
  --prompt "What is 2+2? Answer briefly." --no-thinking --max-new 3 --temperature 0 --profile

# Inspect a .loom container
.\build\windows-release\loom_inspect.exe <model.loom> --verify --tensors

# Tokenizer encode/decode parity check
.\build\windows-release\loom_tokenize.exe --tokenizer <tokenizer.json> encode --text "hello"
```

When comparing timings, always run one GPU process at a time and report whether the run is cold (first process/request) or warm.

## Git / release hygiene

- Keep commits focused and descriptive (e.g., `perf(zaya): ...`, `docs: ...`).
- Do not commit: `.venv/`, `build/`, `*.safetensors`, `*.loom`, `*.vloom`, model directories, binaries/DLLs, or generated AOT artifacts.
- `LICENSE` is MIT; keep documentation/alpha limitations honest in `README.md`.
