# Loom Inference Engine

**Loom** is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Model weights are packed into a single `.loom` container with quantization metadata, tokenizer, and chat template embedded. Production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

> **Status: alpha.** Current focus is Zaya-1.5-8B autoregressive and single-forward diffusion decoding on AMD RDNA 4 (`gfx1201`, RX 9070 XT). See [Known limitations](#known-limitations) before using in production.

---

## Highlights

- **AOT FlyDSL kernels:** `@flyc.kernel` / `@flyc.jit` kernels are compiled ahead of time via `tools/compile_aot.py` into native `.obj` files with embedded HSACO. The 124 current kernel objects total only ~2.4 MB.
- **Zero-runtime-Python execution:** `loom_run` and `loom_serve` are standalone binaries (~3.3 MB excluding system HIP/runtime DLLs).
- **Single-file `.loom` models:** Metadata, tensor index, quant descriptors, tokenizer, chat template, and aligned tensor data in one file.
- **Quantized weights:** Symmetric INT8 (per-row scales, optional offline RWHT-128 rotation) and grouped INT4 W4A8 kernels, plus vectorized INT8 MoE and quantized LM head paths.
- **HIP Graph decode:** Static graph capture/replay for decode; chunked prefill with padded-tail graph reuse.
- **Built-in serving:** OpenAI Responses-compatible HTTP/SSE server with chat templates, streaming, stop sequences, and reasoning/answer splitting.
- **Zaya support (AR + single-forward diffusion):** CCA projection/ring state, fused router with cross-layer EDA state, top-1 MoE experts, partial RoPE, custom chat template, INT8 experts/attention/LM head, plus Zaya single-forward self-speculative decoding (16-row mask canvas, 8 causal verify rows, INT8 diffusion head + rank-256 Markov chain).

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

### Prebuilt binaries

- Windows x64
- AMD GPU with ROCm 7.2 runtime DLLs installed (tested on RX 9070 XT / `gfx1201`)
- No Python/FlyDSL required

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
  --out "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-mtp-int8.loom" `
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
  --model "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-mtp-int8.loom" `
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
  --model "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-mtp-int8.loom" `
  --kv-dtype bf16 --max-seq 4096 --chunk-size 1024 --port 8000
```

Endpoint: `POST http://127.0.0.1:8000/v1/responses`

```powershell
curl.exe http://127.0.0.1:8000/v1/responses `
  -H "Content-Type: application/json" `
  -d '{"model":"zaya","input":"The capital of France is","max_output_tokens":96,"temperature":0}'
```

Set `"reasoning":{"effort":"none"}` to skip reasoning, or start the server with `--enable-thinking` / `--no-thinking`.

---

## Zaya measured performance

RX 9070 XT (`gfx1201`), packed INT8 model, `--chunk-size 1024`, BF16 KV, sequential run with no competing GPU processes:

| Workload | Result |
|---|---:|
| Prefill 62 tok (64-token tail bucket) | 19.8 ms (~3,137 tok/s) |
| Prefill 202 tok (256-token tail bucket) | 30.1 ms (~6,709 tok/s) |
| Prefill 1,002 tok (1024-token chunk) | 88.2 ms (~11,362 tok/s) |
| Decode, short context | ~5.1 ms/tok (~196 tok/s) |
| Decode, ~207–270 context | ~5.2 ms/tok (~193 tok/s) |
| INT8 LM head node (1x2048→262272) | 0.894 ms |

Single-forward diffusion (`zaya-1.5-8b-mtp-int8.loom`, greedy, same GPU):

| Prompt | AR | Single-forward | Acceptance |
|---|---:|---:|---:|
| Python prime checker, 120 tok | 5.11 ms/tok | 3.03 ms/tok (1.7x) | 4.55 drafts/round |
| List first 20 primes, 70 tok | 5.10 ms/tok | 2.05 ms/tok (2.5x) | 6.10 drafts/round |
| `def fibonacci(n):`, 100 tok | 5.05 ms/tok | 3.63 ms/tok (1.4x) | 3.55 drafts/round |
| Short prose paragraph | 5.1 ms/tok | ~6.1–6.9 ms/tok (slower) | ~1.3 drafts/round |

Single-forward is bandwidth-bound on the 16 mask canvas rows through all 40 layers: the MoE expert subset needed for ~22 rows dominates each pass (~12.7 ms main graph vs ~4.7 ms AR), so high-entropy prose with ~2 tokens committed per pass is slower than AR on RX 9070 XT while code/list/repeated-agent text wins clearly.

Prefill profile at `M=1024`: 91.3 ms total (sum of events), led by `sdpa_kv` (29.2 ms), `cca_mix` (18.8 ms), grouped WMMA `moe_gu_i8_preq` (15.5 ms), and `moe_down_i8` (8.6 ms).

---

## Known limitations

### Zaya alpha
- **Diffusion scope:** single-forward self-speculative decoding (8 verify rows + 16 mask canvas rows + INT8 draft output layer + rank-256 Markov chain) is supported; double-forward / AR-seeded 15-draft mode and confidence truncation are not.
- **Draft precision / sampling:** draft heads are INT8 (BF16 w1); sampled requests verify one-hot greedy drafts through host rejection sampling, which is correct but slower than greedy decode (host vocab scan per draft).
- **Numerical parity:** the 22–24-row mixed forward uses different WMMA accumulation/activation-quant kernels than AR `M=1`, so greedy sequences can diverge from AR on near ties; both remain coherent.
- **Long context:** `sdpa_kv_sf` is a simple warp-per-(row,head) online-softmax kernel; attention grows linearly with context and becomes significant above ~1k tokens.
- **BF16 KV only:** `kv_dtype=int8` is rejected for Zaya.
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
