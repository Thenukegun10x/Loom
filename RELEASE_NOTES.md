# Loom 0.0.6-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This release adds **LFM2.5-8B-A1B + DSpark** support (`lfm2_moe`, `D=64`/`K=3` kernels, INT8 `lm_head`, and zero-dtype-change `M=9..15` verify/draft speedups), **native tool-call / thinking / streaming support** in `loom_serve` across **LFM2/LFM2.5**, **LFM3-VL/Omni**, and **Inkling-2-Mini**, a **multi-threaded HIP device selection fix** (`rc=-2` in `loom_serve`), and **faster 128k INT8 KV decode attention** (`361 → 255 µs`).

---

## Highlights

### LFM2.5-8B-A1B + DSpark & `M=9..15` Verify/Draft Speedups (`a0ce80e`, `a35f366`)
- **Architecture & kernels (`a0ce80e`):** added `lfm2_moe` model support, `D=64` attention and `K=3` shortconv kernels, INT8 `lm_head` default, and companion DSpark draft support (`rope_interleaved=true`).
- **Zero-dtype-change `M=9..15` optimizations (`a35f366`):**
  - Routed INT8 `gemm`, `qkv`, and `gu_silu` (`M=9..15`) plus `lm_head` (`M<=16`) to `wmma_m16`, eliminating `m_tile=8` double weight reads.
  - Added `flydsl_sdpa_kv_wmma_d64_splitk_bf16` (`M=2..15`, `D=64`, priority `350`), reusing `flydsl_loom_decode_d64_combine_bf16` (`1 / 16 / 32` splits).
  - Added dynamic `rem==1/2/4` streaming grouped `g32_a128` MoE kernels (`fastgrp`, `cache_mod=3`) for `M<=15` (`gu_q8_grp`: `132` VGPRs / `2 KB` LDS / `0` spills; `down_grp`: `87` VGPRs / `0` LDS / `0` spills), keeping `wmma` for `M>=16` prefill (`~9.9–10.1k tok/s` at `6.8k`).
  - Cold `M=9` MoE microbenchmark (`I=1792, K=2048`): `GU` **`528.9 → 185.5 µs` (`489.8 GB/s`, `2.85×`, `97.4%` of `hipMemcpy`)**, `DN` **`290.3 → 82.8 µs` (`548.5 GB/s`, `3.51×`)**.
  - End-to-end round latency is nearly flat from `14` → `6,848` tokens (`draft 1.38 → 1.44 ms`, `verify 6.47 → 6.49 ms`).

### Tool-Call, Thinking & Streaming Fixes Across 3 Families (`451181c`, `c9ccf33`, `ad5da67`)
- **LFM2 / LFM2.5 (`451181c`):** added `ChatTemplateKind::Lfm2`, Pythonic `<|tool_call_start|>[...]<|tool_call_end|>` rendering/parsing (`parse_lfm2_tool_calls`), and streaming hold-back/suppression in `loom_serve`.
- **LFM3-VL-2B / LFM3-Omni-2B (`c9ccf33`):** added `ChatTemplateKind::Lfm3` (fixing fallback to MiniCPM5 ChatML), native `<tools>` JSON lines (unwrapping nested `tool.function`, skipping `defer_loading`), `<tool_call><function=...><parameter=...>`, `<|im_start|>tool\n<tool_response>`, thinking-stripping before the last user turn, and template-default `<think>` (`LFM3-VL`) vs `<think></think>` (`LFM3-Omni`).
- **Inkling-2-Mini (`ad5da67`):** added `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`, `<|message_model|>NAME<|content_invoke_tool_json|>`, resolved `<|message_tool|>NAME` headers, `parse_inkling2_tool_calls`, stop sequences (`<|content_model_end_sampling|>`, `<|message_user|>`), and an inline `Inkling2` stream router splitting thinking/text/tool segments without leaking control tags.

### Bug Fix: Multi-Threaded HIP Device Selection (`8378b55`)
- Added `hipSetDevice(s.dev_idx)` at the start of `LoomEngine::generate()` (matching `generate_audio()`). Previously, `loom_serve` worker threads defaulted to device `0` on multi-GPU systems (e.g., iGPU + dGPU), causing eager AOT launches such as Inkling's layer-major `epi_exec` to fail with `flydsl_rmsnorm_bf16 launch failed (rc=-2)`.

### INT8 KV Decode Attention & Benchmark Harness (`2487866`–`a985471`)
- **`kv_i8` decode split-K (`06a2b9e`, `a985471`):** added `lazy_k=4`, `_fast_exp2`, double-buffered prefetch, and `cache_mod=1` (`dec_sdpa_i8_128k`: **`361 → 255 µs`**, **`-29.4%`**).
- **Deterministic attention microbenchmark (`3486131`, `dd9ec30`, `1bbc1c2`, `49c353a`):** added `tools/bench_attn.cpp`, fixed prefill chunk profiling, and updated the GitHub Pages perf dashboard with warmed 3× median runs.
- **CI portability (`2487866`):** replaced `_Float16` with portable FP16 conversion in `test_cpu_w8a8`.

---

## Measured Performance (RX 9070 XT `gfx1201`, `v0.0.6-alpha`)

### LFM2.5-8B-A1B + DSpark (INT8 attn/dense/conv/`lm_head`, INT4 `g32/r128` experts, BF16 KV, `--max-seq 65536`)
| Workload | Draft | Markov | Verify | Ctx | Round Total | `tok/s` (acc) | Prefill `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `capital` (`in=14`, AR `M=1`) | — | — | — | — | — | `302.81` | `298.7` |
| `capital` (`in=14`, before, `--profile`) | `1.66 ms` | `0.39 ms` | `7.46 ms` | `0.44 ms` | `9.95 ms` | `282.31` (`1.82`) | `255.8` |
| `capital` (`in=14`, `v0.0.6-alpha`) | **`1.38 ms`** | `0.40 ms` | **`6.47 ms`** | `0.47 ms` | **`8.72 ms`** | **`349.79`** (`2.30`) | `256.0` |
| `python` (`in=23`, before) | `1.87 ms` | `0.40 ms` | `7.76 ms` | `0.42 ms` | `10.45 ms` | `334.27` (`2.51`) | `278.2` |
| `python` (`in=23`, `v0.0.6-alpha`) | **`1.38 ms`** | `0.43 ms` | **`6.58 ms`** | `0.45 ms` | **`8.84 ms`** (`-15.4%`) | `327.45` (`1.92`) | `275.2` |
| `1k` (`in=1209`, before, `--profile`) | `3.64 ms` | `0.39 ms` | `10.07 ms` | `0.43 ms` | `14.53 ms` | `203.99` (`2.00`) | `5,777.2` |
| `1k` (`in=1453`, `v0.0.6-alpha`) | **`1.38 ms`** | `0.40 ms` | **`6.34 ms`** | `0.43 ms` | **`8.55 ms`** (`-41.2%`) | **`412.09`** (`2.53`) | **`7,607.1`** |
| `6k` (`in=6848`, post-splitK+lmh8) | `1.42 ms` | `0.44 ms` | `7.94 ms` | `0.58 ms` | `10.38 ms` | `451.32` (`3.70`) | `10,031.5` |
| `6k` (`in=6848`, `v0.0.6-alpha`) | **`1.44 ms`** | `0.43 ms` | **`6.49 ms`** | `0.64 ms` | **`9.00 ms`** (`-13.3%`) | `427.35` (`2.85`) | **`9,908.5`** |

### LFM3-VL-2B & `kv_i8` Check (`v0.0.6-alpha`)
| Workload | Prefill | Decode | Notes |
|---|---:|---:|---:|
| LFM3-VL-2B Short Code · BF16 AR (`56` tok) | `4,425.3 tok/s` | **`268.00 tok/s`** (`3.73 ms/tok`) | `192.00 MB` KV |
| LFM3-VL-2B Short Code · INT8 AR (`106` tok) | `4,410.3 tok/s` | **`270.51 tok/s`** (`3.70 ms/tok`) | `102.00 MB` KV |
| LFM3-VL-2B Short Code · BF16 DFlash2 (`56` tok) | `4,237.4 tok/s` | **`1,064.43 tok/s`** (`0.94 ms/tok`) | `6.25 tok/round`, `41.7%` acc |
| `bench_attn` `dec_sdpa_i8_128k` (`06a2b9e`) | — | **`255 µs`** (was `361 µs`) | **`-29.4%`** |

---

## Known Limitations

- **LFM2.5-8B-A1B:** BF16 KV only; single-prompt DSpark `tok/s` varies with greedy acceptance near FP accumulation ties while per-round latency stays flat (`8.55–9.00 ms/round`).
- **Inkling-2-Mini DFlare MTP:** with `--expert-cache-gb 0.42` (`13` slots), `draft_cap` is capped `8 → 0`; omit `--draft` (AR mode) to avoid running a zero-proposal draft pass.
- `LOOM_NVFP4_FP8_WMMA=1` remains experimental and off by default (`125.70 ms` vs `99.11 ms` BF16 WMMA, `relL2=0.0378` vs `0.0023`).
- LES remains disabled on Inkling (`tcfg.les_k = 0`) and bypassed under `gpu_paging=1`.
- LFM3-Omni remote `http(s)` image URLs, compressed non-WAV audio, interleaved text+speech, and quantized `.vloom`/`.aloom` execution are not wired yet.
- Tested on Windows x64 + ROCm 7.2 + `gfx1201` (RX 9070 XT) only.
