# Loom 0.0.4-alpha

Loom is a small C++20 + HIP inference engine for AMD GPUs with an AOT-first FlyDSL kernel stack. Packed `.loom` models carry weights, quantization metadata, tokenizer, and chat template in one file, and production binaries have **zero Python, PyTorch, or FlyDSL dependency at runtime**.

This release adds **end-to-end LFM3-Omni-2B multimodal inference** (vision, audio input, and 24 kHz speech output), **LFM3-VL-2B DFlash2 tree speculative decoding** with BF16 WMMA Split-K draft/verify, **sliding-window INT8 KV cache** for LFM3, and **260** AOT-compiled `gfx1201` kernel objects.

---

## Highlights

### End-to-end LFM3-Omni-2B multimodal (`/v1/responses`)

- **Vision (`.vloom`):** WIC image decoding (PNG/JPEG/BMP/GIF/TIFF/WebP), `smart_resize_lfm3`, merge-block patchify (`T=2`), and 14-layer hybrid conv/attention vision tower with axial 2D RoPE and multimodal projector.
  - Added 4 AOT BF16 ops: `core.layernorm@v2`, `core.bias_gelu@v2`, `core.bias_add@v2`, `core.lfm3_vision_conv2d@v2`.
  - PyTorch FP32 parity: preprocess `0/393216` diffs (bit-exact); tower + E2E PNG `cos=0.99965835` (`rel_l2=0.0261`).
- **Audio input (`.aloom`):** RIFF/WAVE decoding (PCM 8/16/24/32 & float32, resampled to 16 kHz mono), exact Slaney 128-bin log-mel frontend, 3-stage stride-2 downsampler, and 17-layer LFM2 encoder with sliding-window causal attention (`D=96`, `sliding_window=32`).
  - Added 2 AOT BF16 ops: `core.lfm3_audio_shortconv@v2` and `core.lfm3_audio_sdpa@v2`.
  - PyTorch FP32 parity: mel `mean_abs=0.000069`; E2E WAV `cos=0.99998331` (`rel_l2=0.0073`).
- **Audio output (`.aloom`):** 3-layer bidirectional `Lfm3OmniDepthDecoder` (`MaskGIT [4,4,4]`, `temp=0.4`, `top_k=64`, `rep_penalty=1.2`), `codebook_embedding` sum, and 8-layer causal `LiquidCodecDecoder` (`iSTFT` → 24 kHz 16-bit PCM WAV) via `modalities: ["audio"]` — **zero new FlyDSL kernels**.
  - PyTorch FP32 parity: depth logits `cos=0.99992758`; codec interior PCM `cos=0.99974441`.
  - Closed-loop TTS → STT round-trip matches verbatim and stops cleanly on audio EOS, faster than real time (`28–46` frames = `2.24–3.68 s` audio in `1.62–2.66 s` decode + `0.23–0.38 s` codec).
- **Split companion packing:** `loom_pack` splits multimodal checkpoints into UUID-linked `.loom` / `.vloom` / `.aloom` files with optional `--vision-quant` / `--audio-quant`.
- **Multi-GPU HTTP thread safety:** Fixed `hipSetDevice(s.dev_idx)` in `LoomEngine::generate_audio` so HTTP worker threads always target the selected discrete GPU.

### LFM3-VL-2B & DFlash2 speculative decoding

- **LFM3 tri-hybrid text backbone** (`13` conv / `6` full / `5` sliding attention, sandwich norms, tied 128k embeddings) with INT8 projections + INT8 `lm_head`, fused decode `qkv` and `gu_silu`, coalesced INT8 GEMV loads, and padded tail buckets.
- **BF16 WMMA FlashAttention prefill** with `cache_mod=2` temporal hint.
- **Sliding-window INT8 KV (`g32_fp16`)** for LFM3 prefill and decode (`1.88×` smaller KV: `3,264 MB` vs `6,144 MB` at 128k).
- **DFlash2 tree verification & sampling:** dynamic conv op, exact `M=1`/`M=16` parity across near ties, base-offset KV compaction, and **BF16 WMMA Split-K** draft & verify kernels (up to `15.3×` faster draft at 128k).

---

## Measured performance (RX 9070 XT `gfx1201`, `3d3a89e`)

### LFM3-VL-2B (`lfm3-vl-2b-i8.loom`)

| Workload | Prefill | Decode | KV / Notes |
|---|---:|---:|---:|
| Short code, BF16 AR (`56` tok, `ms=4096`, `c768`) | 4,359.4 tok/s (6.9 ms) | 262.4 tok/s (3.81 ms/tok) | 192.00 MB KV |
| Short code, INT8 AR (`84` tok, `ms=4096`, `c768`) | 4,379.8 tok/s (6.8 ms) | 265.7 tok/s (3.76 ms/tok) | 102.00 MB KV (`1.88×`) |
| Short code, BF16 DFlash2 (`56` tok, `ms=4096`) | 3,878.9 tok/s (7.7 ms) | **1,037.8 tok/s** (0.96 ms/tok) | `6.25 tok/round`, 41.7% accept (**3.96×** vs AR) |
| Short JSON, BF16 DFlash2 (`105` tok, `ms=4096`) | 4,790.6 tok/s (7.1 ms) | **1,298.9 tok/s** (0.77 ms/tok) | `7.92 tok/round`, 52.8% accept |
| 128k ctx (`128,713` tok, BF16 AR, `ms=131072`, `c768`) | 12,635.6 tok/s (10,186.5 ms) | 149.3 tok/s (6.70 ms/tok) | 6,144.00 MB KV |
| 128k ctx (`128,713` tok, INT8 AR, `ms=131072`, `c768`) | **16,722.3 tok/s** (7,697.1 ms) | **169.0 tok/s** (5.92 ms/tok) | 3,264.00 MB KV (`1.32×` pf, `1.13×` dec) |
| 128k ctx (`128,713` tok, BF16 DFlash2, `ms=131072`) | 12,462.4 tok/s (10,328.1 ms) | 129.2 tok/s (7.74 ms/tok) | 6,144.85 MB KV (`5.5%` accept on repeated filler) |

### LFM3-Omni-2B multimodal (`lfm3-omni-2b.{loom,vloom,aloom}` BF16 trio)

- Trio load time: `~715–760 ms` (`capabilities: {"vision": true, "audio": true}`).
- **Vision** (`256×256` PNG → 64 tok): pf `153.7 ms`, dec `152.7 tok/s`.
- **Audio input** (WAV STT, 75 tok): pf `340.9 ms`, dec `159.4 tok/s`.
- **Audio output** (`28–46` frames / `2.24–3.68 s` 24 kHz WAV): pf `~68 ms`, decode `1.62–2.66 s`, codec `0.23–0.38 s`.

---

## Known limitations

- Remote `http(s)` image URLs are not fetched yet (send base64 data URIs).
- Non-WAV compressed audio formats (mp3/flac/ogg) are not decoded yet.
- Interleaved text+speech (`<|mixed_start|>`) and streaming audio output chunks are not implemented yet.
- Runtime multimodal execution currently validates the matching BF16 companion trio; quantized `.vloom`/`.aloom` execution is not wired yet.
- On repeated-filler extreme-context prompts (128k+), INT8 KV can suffer quantization collapse in NIAH retrieval; diverse text prompts match BF16.
- `LiquidAI/LFM3-VL-2B-DFlash2` targets `LFM3-VL-2B`, not `LFM3-Omni-2B`.
- Tested on Windows x64 + ROCm 7.2 + `gfx1201` (RX 9070 XT) only.
