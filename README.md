# Loom Inference Engine

**Loom** is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Model weights are packed into a single `.loom` container with quantization metadata, tokenizer, and chat template embedded. Production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

> **Status: 0.0.2-alpha.** Current focus is Zaya-1.5-8B (AR + single-forward diffusion), MiniCPM5-15B-A2.5B (AR + DSpark), and MiniCPM5-2B (Llama-style dense transformer) on AMD RDNA 4 (`gfx1201`, RX 9070 XT). See [Known limitations](#known-limitations) before using in production.
>
> *Note: Loom is an independent project and is not affiliated with AMD's HRX ("Loom") compiler/IR stack.*

---

## Highlights

- **AOT FlyDSL kernels:** `@flyc.kernel` / `@flyc.jit` kernels are compiled ahead of time via `tools/compile_aot.py` into native `.obj` files with embedded HSACO (`153` kernel objects).
- **Zero-runtime-Python execution:** `loom_run` and `loom_serve` are standalone statically-linked (`/MT`) binaries (~4.4–4.6 MB). No Python, FlyDSL, or VC++ Redistributable required at runtime — only `amdhip64_7.dll` (bundled in the release ZIP or from ROCm 7.2) and the AMD GPU driver.
- **Single-file `.loom` models:** Metadata, tensor index, quant descriptors, tokenizer, chat template, and aligned tensor data in one file.
- **Quantized weights:** Symmetric INT8 (per-row scales, optional offline RWHT-128 rotation) and grouped INT4 W4A8 kernels, plus vectorized INT8 MoE and quantized LM head paths.
- **HIP Graph decode:** Static graph capture/replay for decode; chunked prefill with padded-tail graph reuse.
- **Built-in serving:** OpenAI Responses-compatible HTTP/SSE server with chat templates, streaming, stop sequences, and reasoning/answer splitting.
- **Zaya support (AR + single-forward diffusion):** CCA projection/ring state, fused router with cross-layer EDA state, top-1 MoE experts, partial RoPE, custom chat template, INT8 experts/attention/LM head, plus Zaya single-forward self-speculative decoding (16-row mask canvas, 8 causal verify rows, INT8 diffusion head + rank-256 Markov chain).

---

## Supported models

| Model | Architecture | Typical `.loom` file(s) | Speculative decoding | Status (`0.0.2-alpha`) |
|---|---|---|---|---|
| **Zaya-1.5-8B** | Zaya decoder (CCA + router EDA + top-1 MoE) | `zaya-1.5-8b-mtp-i8.loom` (~10.0 GiB) or `zaya-1.5-8b-ar-i8.loom` (~9.3 GiB) | Built-in single-forward diffusion (16-row canvas, 8 verify rows) | Tested (AR + MTP) |
| **MiniCPM5-15B-A2.5B** | Generic Llama-style MoE decoder (RMSNorm, RoPE, GQA, SwiGLU) | `minicpm5-15b-a2.5b-i4.loom` (~8.7 GiB) + `minicpm5-15b-a2.5b-dspark-i8.loom` (~441 MiB) | Optional companion DSpark draft (`--draft`) | Tested (AR + DSpark) |
| **MiniCPM5-2B** | Generic Llama-style dense transformer (RMSNorm, RoPE, GQA, SwiGLU) | `minicpm5-2b-i8.loom` (~2.6 GiB) + `minicpm5-2b-dspark-i8.loom` (~341 MiB) | Optional companion DSpark draft (`--draft`) | Tested (AR + DSpark) |

Other Llama/Qwen-style dense or MoE checkpoints matching the generic decoder's metadata and tensor layout can also run, though only the three models above are validated for `0.0.2-alpha`.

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

### Prebuilt binaries (`0.0.2-alpha`)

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

## Measured performance (`0.0.1-alpha`)

RX 9070 XT (`gfx1201`), `--kv-dtype bf16`, `--chunk-size 1024`, greedy (`--temperature 0`), sequential runs with no competing GPU processes:

### Zaya-1.5-8B (`zaya-1.5-8b-mtp-i8.loom` / optional `zaya-1.5-8b-ar-i8.loom`)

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

---

## Known limitations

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
  -R "test_tokenizer|test_chat_template|test_loom_pack_cli|test_loom_container|test_flydsl_gpu|test_linear_i8_w8a8|test_moe_v2"
```

Parity scripts live in `tests/parity/`.

---

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md) — original architecture/design document (historical v0 draft; some sections predate current model/runtime work)
- [docs/LOOM_CONTAINER_SPEC.md](docs/LOOM_CONTAINER_SPEC.md) — `.loom` binary container specification
- [docs/SLOW_KERNELS_CHECKLIST.md](docs/SLOW_KERNELS_CHECKLIST.md) — performance notes and remaining kernel gaps

## License

MIT — see [LICENSE](LICENSE).
