# Loom 0.0.5-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This release adds **Inkling-2-Mini DFlare MTP speculative decoding**, **zero-copy AVX-512 `--cpu-miss` expert compute**, **128k (`131,072` max-seq) no-spill INT8 KV support for Inkling-2-Mini**, **faster Zaya-1.5-8B AR & single-forward MTP**, **NVFP4 `96×128` WMMA prefill upgrades**, and fixes a **DFlash2 `rot=none` rotation-override regression** on `LFM3-VL-2B`.

---

## Highlights

### Inkling-2-Mini: `--cpu-miss`, DFlare MTP & 128k INT8 KV
- **Zero-copy AVX-512 `--cpu-miss` (`1cc91f9`, `147a3ed`):** computes missed offloaded `L20–23` INT8 experts directly on CPU from row-major weights, with fused `parallel_for`, masked `w2` skip, and repeat-miss promotion (`--cpu-miss`, `--cpu-miss-threads <N>`).
- **DFlare MTP (`486433d`–`b98a887`):** wired `inkling2_loop_mtp` speculative decoding with group-staged `lm_prefill` (freeing `973 MiB` `pf_stage`), GPU `dflare_emb_i8` + fused Markov step, tuned `M=3` verify block (`cap=1`, `83.16–86.26 tok/s` on code), and fused shortconv generalized to `M=1..16`.
- **Clean 128k (`131,072` max-seq) INT8 KV (`d9315d4`–`e10d051`):**
  - Skipped `s_rp` barriers when `rp_active=false` in `i8` decode SDPA (`+9.6%` decode at 20.7k).
  - Hoisted `kv_cap` modulo + 64 splits for `i8` decode SDPA and interior fast-path for `i8` prefill WMMA SDPA.
  - Capped `lm_prefill` pinned host slab to `1 GiB` outer windows (`LOOM_LM_MAX_SLAB_MB`, fixing `64k`/`128k` `rc=719` crashes).
  - Added `hipMemGetInfo` VRAM headroom guard (`LOOM_VRAM_HEADROOM_MB`, default `1920 MiB`), eliminating WDDM spilling (`20.7k` prefill at `131k` jumped **`968 → 4,130.5 tok/s`**, **4.26×**).
- **NVFP4 WMMA upgrades (`4cfd15f`, `0352899`, `0e6d451`):** hoisted packed-scale metadata, `v_bfi_b32` decode, and `96×128` tile for `M>=384` (`102.31 → 99.1–99.8 ms` across 44 layers). An opt-in native FP8 WMMA kernel (`LOOM_NVFP4_FP8_WMMA=1`) is also included behind a flag (`125.70 ms`, `116/115` VGPRs, 0 spills, `relL2=0.03782`; BF16 WMMA remains default).

### Bug Fix: LFM3-VL-2B DFlash2 `rot=none` Override (`8b12eca`)
- Fixed `DraftGraphIo::linear` overriding explicit `qe->rot_kind == "none"` QMET entries with container-level `model.quant_rot_block` (`128`), which had broken `LFM3-VL-2B-DFlash2` draft acceptance (`0.0% → 41.7%` code / `52.8%` JSON).

### Performance Dashboard & CI
- Static kernel-wise performance dashboard live via GitHub Pages (`docs/perf/history.json`, schema 2) tracking timings, TFLOP/s, GB/s, and model-level throughput across commits.
- Fixed MSVC CPU-only build (`_Float16`, AVX-512 flags, `_mm_pause`).

---

## Measured Performance (RX 9070 XT `gfx1201`, `v0.0.5-alpha`)

| Model / Workload | Baseline (`3d3a89e`) | `v0.0.5-alpha` | Delta |
|---|---:|---:|---:|
| **Zaya-1.5-8B INT8 AR (short)** | 225.0 tok/s | **253.0 tok/s** (3.95 ms/tok) | **+12.4%** |
| **Zaya-1.5-8B Single-Forward MTP (`prime_py`)** | 379.7 tok/s | **438.5 tok/s** (2.28 ms/tok, `89.3%` acc) | **+15.5%** |
| **LFM3-VL-2B Short Code · BF16 AR** | 262.4 tok/s | **270.3 tok/s** (3.70 ms/tok) | **+3.0%** |
| **LFM3-VL-2B Short Code · INT8 KV AR** | 265.7 tok/s | **271.7 tok/s** (3.68 ms/tok) | **+2.3%** |
| **LFM3-VL-2B Short Code · BF16 DFlash2** | 1,037.8 tok/s (`41.7%`) | **1,084.6 tok/s** (0.92 ms/tok, `41.7%`) | **+4.5%** |
| **LFM3-VL-2B Short JSON · BF16 DFlash2** | 1,298.9 tok/s (`52.8%`) | **1,359.2 tok/s** (0.74 ms/tok, `52.8%`) | **+4.6%** |
| **LFM3-VL-2B 108k ctx · INT8 KV AR** *(108,814 tok)* | — | **18,758.5 pf / 184.5 dec** (3.26 GB KV) | `1.30×` pf, `1.15×` dec vs BF16 |
| **Inkling-2-Mini Short AR** *(0.42 GB, 13 slots)* | — | **69.3 tok/s** (14.44 ms/tok) | `98.84 ms` NVFP4 WMMA `M=1024` |
| **Inkling-2-Mini 128k · INT8 KV** *(125,815 tok)* | — | **2,988.6 pf / 50.3 dec** (2.29 GiB KV) | Clean no-spill |

---

## Known Limitations

- `LOOM_NVFP4_FP8_WMMA=1` is experimental and off by default (`125.70 ms` vs `99.11 ms` BF16 WMMA, `relL2=0.0378` vs `0.0023`).
- LES remains disabled on Inkling (`tcfg.les_k = 0`) and bypassed under `gpu_paging=1`.
- LFM3-Omni remote `http(s)` image URLs, compressed non-WAV audio, interleaved text+speech, and quantized `.vloom`/`.aloom` execution are not wired yet.
- Tested on Windows x64 + ROCm 7.2 + `gfx1201` (RX 9070 XT) only.
