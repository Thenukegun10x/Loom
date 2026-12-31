# Loom Binary Container Specification (`.loom`, v0.1 Draft)

> Status: Draft v0.1 (pre-implementation)  
> Endianness: Little-endian throughout  
> Default tensor alignment: `256` bytes (GPU buffer / DirectStorage friendly)  
> Extensions: `.loom` (backbone / all-in-one / general shard), `.vloom` (vision tower / multimodal projector companion), `.aloom` (audio encoder / depthformer / codec companion)

---

## 1. Design Goals

1. **All-in-one single file by default (GGUF-style):** One `model.loom` can carry metadata, tokenizer, chat template, declarative graph IR, quantization metadata, and 256B-aligned tensor bytes.
2. **Clean split & multimodal vision support:** Large models can split across shards (`*-00001-of-00002.loom`), and vision/audio/projector/draft/LoRA packs live in separate companion `.loom` files bound by `model_uuid` and `split.role` — so you never duplicate or repack the LLM backbone when swapping a vision tower.
3. **Self-describing logical graph inside — *never* baked runtime state:** An optional `GRAPH` section embeds Loom's **opset-versioned declarative DAG** (tiny, portable, readable) so a loader doesn't need hardcoded C++ model switches for every new architecture. **Never** embed `hipGraphExec_t`, live GPU virtual addresses, or baked HSACO/PTX/dispatch winners — those stay arch-local at runtime.
4. **Zero-copy ready:** Every tensor starts at a `tensor_align`-byte boundary (default `256` B, optionally `4096` B for DirectStorage / page-aligned DMA), enabling single-slab `hipMemcpy` or direct `mmap`/GPU staging without padding copies.
5. **Safe & additive forward compatibility:** Mirrors Loom's opset rules — unknown sections, unknown metadata keys, and unknown optional flags are skipped cleanly. No executable code or pickle is ever allowed in a `.loom` file.

---

## 2. `.safetensors` vs GGUF vs `.loom`

| Capability | `.safetensors` | GGUF | `.loom` |
|---|---|---|---|
| Magic + single-file KV metadata | No (header JSON only) | Yes | Yes |
| Embedded tokenizer / chat template | External files | Yes | Yes (optional section) |
| Split shards | External `index.json` | Yes (name convention) | Yes (UUID + role + index) |
| Separate vision / projector / audio file | External | Partial (`mmproj-*.gguf`) | Yes (`split.role="vision"/"projector"/"audio"`, UUID-linked) |
| **Embedded model DAG / graph IR** | No | No (hardcoded in C++) | **Yes (optional opset-versioned logical DAG)** |
| **Guaranteed 256B/4K tensor alignment** | No (unaligned raw pack) | 32 B default | **256 B default (4096 B optional)** |
| Grouped/packed quant + `RWHT` / `smooth_k` meta | Awkward (extra tensors) | Fixed enum types | **Explicit `QUANT_META` descriptors** |
| Zero-copy loading into Loom C++ core | Needs external `config.json` | Needs GGUF→Loom mapping | Native |

*(For **M5**, Loom can still read `MiniCPM5-Raw/*.safetensors` directly behind a thin `WeightStore` interface and add a `.safetensors → .loom` packer once we want quantized/fused weights and embedded graphs.)*

---

## 3. Binary Layout Overview

```text
+--------------------------------------------------+  offset 0
| Fixed File Header (64 bytes)                     |
+--------------------------------------------------+  offset 64
| Section Directory (section_count * 32 bytes)     |
+--------------------------------------------------+  aligned per section
| Section Payload: META          (tag 0x4154454D)  |  required
| Section Payload: TENSOR_INDEX  (tag 0x58444E54)  |  required (if has tensors)
| Section Payload: TOKENIZER     (tag 0x4B4F5454)  |  optional
| Section Payload: GRAPH         (tag 0x48505247)  |  optional (logical DAG IR)
| Section Payload: QUANT_META    (tag 0x544E5551)  |  optional (codec descriptors)
| Section Payload: TENSOR_DATA   (tag 0x41544144)  |  aligned to tensor_align (>=256B)
| ... future optional sections (skip if unknown)   |
+--------------------------------------------------+  EOF == file_size
```

---

## 4. Fixed File Header (64 bytes)

```c
struct LoomFileHeader {
    uint8_t  magic[8];          // "LOOM\x00\x01\r\n" -> 4C 4F 4F 4D 00 01 0D 0A
    uint16_t version_major;     // 0 (breaking layout change bumps major)
    uint16_t version_minor;     // 1 (additive sections / KV types / codecs)
    uint32_t header_flags;      // bit 0: has_checksums (CRC32C), bit 1: multi_shard,
                                // bit 2: companion_only (no text backbone; e.g. vision/lora/audio),
                                // bit 3: vision_tower (identifies a .vloom vision/projector companion),
                                // bit 4: audio_tower (identifies an .aloom audio companion)
    uint64_t file_size;         // Exact total byte length (validated on open)
    uint32_t section_count;     // Number of 32-byte entries immediately following header
    uint32_t tensor_align;      // Power of two, >= 256 (default 256; 4096 for DirectStorage)
    uint8_t  model_uuid[16];    // Random/UUIDv4 linking shards + vision/draft companions
    uint64_t dir_offset;        // Offset of Section Directory (always 64 in v0.1)
    uint64_t header_crc32c;     // CRC32C of bytes [0..55] if header_flags & 1, else 0
};
static_assert(sizeof(LoomFileHeader) == 64);
```

Rules:
- Readers MUST reject mismatched `magic`, unsupported `version_major`, non-power-of-two `tensor_align < 256`, or `file_size != actual_file_size`.
- Every section offset/size MUST be checked for integer overflow and lie strictly inside `[dir_end, file_size]`.

---

## 5. Section Directory Entry (32 bytes)

```c
struct LoomSectionEntry {
    uint32_t tag;               // 4-ASCII-byte identifier (e.g. 'META', 'GRPH')
    uint32_t flags;             // bit 0: compressed (zstd, metadata sections only; NEVER TENSOR_DATA),
                                // bit 1: required (reader fails if tag unknown)
    uint64_t offset;            // Byte offset from start of file
    uint64_t byte_size;         // Stored byte length in file (compressed if flag bit 0)
    uint64_t crc32c;            // Optional CRC32C of stored bytes (0 if unchecked)
};
static_assert(sizeof(LoomSectionEntry) == 32);
```

### Standard Section Tags
| Tag | ASCII | Required | Purpose |
|---|---|---|---|
| `0x4154454D` | `META` | Yes | Typed key/value metadata (model params, split info, lineage) |
| `0x58444E54` | `TNDX` | If weights | Array of tensor descriptors & byte offsets into `DATA` |
| `0x41544144` | `DATA` | If weights | Contiguous raw/packed tensor payload aligned to `tensor_align` |
| `0x48505247` | `GRPH` | No | Declarative opset-versioned graph template(s) (see §7) |
| `0x544E5551` | `QMET` | No | Extended quantization/codec metadata (`smooth_k`, `RWHT`, group scales) |
| `0x4B4F5454` | `TTOK` | No | Embedded tokenizer (`tokenizer.json`, special token IDs, chat template) |
| `0x4749534C` | `LSIG` | No | Optional SHA-256 digest + Ed25519 signature over file sections |

Forward compatibility: if an entry's `tag` is unknown and `(flags & 2) == 0`, readers skip it silently.

---

## 6. `META` Section (Typed Key/Value Store)

Format:
- `uint32_t entry_count`
- Repeated `entry_count` times:
  - `uint16_t key_len`, UTF-8 `key[key_len]` (no null terminator)
  - `uint8_t value_type`:
    - `1 = u64`, `2 = i64`, `3 = f64`, `4 = bool (u8)`, `5 = string (u32 len + UTF-8 bytes)`, `6 = array (u8 elem_type, u32 count, elements...)`, `7 = bytes (u32 len + raw bytes)`
  - encoded value payload

### Standard Metadata Keys
| Key | Type | Example / Notes |
|---|---|---|
| `model.name` | string | `"openbmb/MiniCPM5-2B"` |
| `model.arch` | string | `"llama"` / `"minicpm"` / `"qwen2"` / `"siglip_vision"` |
| `model.context_length` | u64 | `131072` |
| `model.hidden_size` | u64 | `2048` |
| `model.intermediate_size` | u64 | `6144` |
| `model.num_layers` | u64 | `42` |
| `model.num_attention_heads` | u64 | `16` |
| `model.num_kv_heads` | u64 | `2` |
| `model.head_dim` | u64 | `128` |
| `model.rms_norm_eps` | f64 | `1e-6` |
| `model.rope_theta` | f64 | `5000000.0` |
| `model.vocab_size` | u64 | `130560` |
| `model.tie_word_embeddings` | bool | `false` |
| `split.role` | string | `"all"` \| `"text"` \| `"vision"` \| `"audio"` \| `"projector"` \| `"draft"` \| `"adapter"` |
| `split.index` | u64 | `0`-based shard index within `split.role` |
| `split.count` | u64 | Total shards for `split.role` (`1` = single file) |
| `split.companion_uuid` | string | Optional UUID linking e.g. `mmproj.vloom` → `model.loom` |
| `split.companions` | string[] | Optional default companion filenames (e.g. `["mmproj.vloom"]`) |
| `vision.arch` | string | Vision encoder architecture (e.g. `"siglip"`, `"clip_vit"`, `"qwen2_vl"`) |
| `vision.image_size` | u64 | Input image resolution (square, e.g. `384`, `448`) |
| `vision.patch_size` | u64 | Patch size (e.g. `14`, `16`) |
| `vision.num_channels` | u64 | Input channels (default `3`) |
| `vision.hidden_size` | u64 | Vision tower hidden dim |
| `vision.intermediate_size` | u64 | Vision tower MLP intermediate dim |
| `vision.num_layers` | u64 | Vision encoder layer count |
| `vision.num_attention_heads` | u64 | Vision encoder head count |
| `vision.projector_type` | string | Optional projector kind (e.g. `"mlp2x_gelu"`, `"resampler"`) |
| `audio.arch` | string | Audio companion architecture (e.g. `"lfm3_omni_audio"`) |
| `audio.encoder.*` | scalar | Audio encoder metadata (e.g. `model_type`, hidden size, layer count) |
| `audio.depth.*` | scalar | Depthformer/codebook decoder metadata |
| `audio.codec.present` | bool | Whether `.aloom` includes audio-codec weights (e.g. Liquid Codec) |
| `audio.codec.source` | string | Original codec weights path (e.g. `"audio_tokenizer/model.safetensors"`) |
| `audio.codec.tensors` | u64 | Number of codec tensors packed in the `.aloom` |
| `build.source_format` | string | `"safetensors"` / `"gguf"` / `"quantized"` |
| `build.created_by` | string | `"loom-pack 0.1"` |

---

## 7. `GRPH` Section — Why the *Logical* Graph Lives Inside

The `GRPH` section stores **one or more declarative, opset-versioned Loom graph templates** (e.g., `"prefill"`, `"decode"`, `"vision_encode"`), **NOT** compiled GPU artifacts:

| Lives **inside** `.loom` (`GRPH`) | Stays **outside** (runtime / arch-local) |
|---|---|
| Opset domain + version (`core@v2`) | `hipGraph_t` / `hipGraphExec_t` (live GPU virtual addrs) |
| Logical DAG nodes, edges, attrs | `dispatch_v1.json` kernel winners (arch-specific!) |
| Weight tensor references (by name or `TNDX` ID) | Compiled FlyDSL `.obj` / HSACO binaries |
| Symbolic batch/KV dims (`"M"`, `"KV_CAP"`, `"IMG_TILES"`) | Scratch arena offsets (computed at `compile()` time) |
| External state declarations (KV cache shapes, `pos_ids`, `seq_len`) | Actual VRAM allocations |

**Why this split wins:**
1. **True portability & tiny size:** A 42-layer Llama graph is only a few KB. The exact same `model.loom` runs on `gfx1201`, `gfx1151`, or future GPUs and automatically gets faster when Loom upgrades FlyDSL kernels or autotuner tables.
2. **Zero hardcoded model code for standard ops:** Any new model built from `core@v1/v2` ops runs immediately without adding a new C++ class to the runtime.
3. **Optional:** A pure-weights or vision-only `.loom` file may omit `GRPH`; an external C++ model builder can still bind its tensors by name.

### `GRPH` Payload Encoding (v0.1)
UTF-8 **JSON** (optionally zstd-compressed via section flag bit 0) — human-inspectable with `loom_inspect --dump-graph` and easy to evolve before freezing a binary encoding:

```json
{
  "schema_version": 1,
  "graphs": [
    {
      "name": "decode",
      "domain": "core",
      "opset_version": 2,
      "symbolic_dims": { "M": 1, "KV_CAP": "runtime" },
      "inputs": [
        { "id": 0, "name": "token_ids", "dtype": "int32", "shape": ["M"] },
        { "id": 1, "name": "pos_ids",   "dtype": "int32", "shape": ["M"] },
        { "id": 2, "name": "seq_len",   "dtype": "int32", "shape": [1] }
      ],
      "weights": [
        { "id": 100, "tensor": "model.layers.0.input_layernorm.weight" }
      ],
      "state": [
        { "id": 200, "name": "layer0.k_cache", "dtype": "bf16", "shape": ["KV_CAP", 2, 128] },
        { "id": 201, "name": "layer0.v_cache", "dtype": "bf16", "shape": ["KV_CAP", 2, 128] }
      ],
      "nodes": [
        { "op": "rmsnorm", "inputs": [3, 100], "outputs": [4], "attrs": { "eps": 1e-6 } }
      ],
      "outputs": [ { "id": 999, "name": "logits" } ]
    }
  ]
}
```
*(Or compact template loops `"repeat_layers": { "count": 42, "layer_var": "i", ... }` in v0.2 so 42-layer graphs stay ~2 KB instead of ~40 KB.)*

---

## 8. `TNDX` (Tensor Index) & `DATA` (Aligned Payload)

### `TNDX` Binary Layout
- `uint32_t tensor_count`
- `uint32_t reserved` (`0`)
- Repeated `tensor_count` times:
  - `uint16_t name_len`, UTF-8 `name[name_len]`
  - `uint32_t dtype` (matches `loom::DType` for dense `1..5`; packed codec IDs `>= 100`, never renumbered):
    - Dense: `1 = FP32`, `2 = FP16`, `3 = BF16`, `4 = INT8`, `5 = INT32`
    - Packed/quantized codecs: `100 = FP8_E4M3`, `101 = FP8_E5M2` (reserved), `102 = INT4_SYM_G`, `103 = UINT4_ASYM_G` (reserved), `104 = MXFP4_E2M1` (reserved), `105 = NVFP4` (E2M1 + FP8 E4M3 g16 + per-expert outer scale), `106 = INT3` (user-facing name; internal codec `LLOYD3NZ`: 3-bit sign-magnitude Lloyd-Max, 4 positive FP32 magnitudes + E4M3FN g32/g64 scale + optional FP16 `channel_smooth`; variants `INT3-G32` / `INT3-G64`, stored as `lloyd3nz_g32_*` / `lloyd3nz_g64_*` in QMET)
  - `uint32_t layout_kind` (`0 = DenseContiguous`, `1 = Strided`, `100 = PackedI4NibbleK`, `101 = PackedNVFP4K`, `102 = PackedFP8RowDelta`, `103 = PackedLloyd3NZK`)
  - `uint32_t rank` (`<= 8`), `int64_t dims[8]` (logical shape)
  - `uint32_t quant_meta_idx` (`0xFFFFFFFF` if dense / none; else index into `QMET`)
  - `uint32_t shard_index` (`0` for single-file; matches `split.index` for multi-shard)
  - `uint64_t data_offset` (relative to start of `DATA` section; MUST be multiple of `tensor_align`)
  - `uint64_t byte_size` (exact packed byte length in `DATA`, excluding alignment tail padding)

### `DATA` Rules
- The `DATA` section's file offset MUST be aligned to `tensor_align`.
- Every tensor starts at `DATA.offset + tensor.data_offset`, also aligned to `tensor_align` (`>= 256` B).
- Padding bytes between tensors MUST be zeroed (deterministic hashes and clean diffs).
- **Never** compress `DATA` in v0.1 — direct DMA / `mmap` straight into VRAM is the priority.

---

## 9. `QMET` Section (Quantization & Calibration Metadata)

JSON (or compact binary in v0.2) indexed by `tensor.quant_meta_idx`:
- `codec`: e.g. `"uint4_asym_g16_fp8meta"`, `"int8_per_ch"`, `"int4_sym_g32"`
- `group_size`: e.g. `16`, `32`, `64`, `128`
- `scale_tensor`, `zero_or_min_tensor`: tensor names in `TNDX` (zero duplication!)
- `codebook_tensor`: optional codebook tensor name in `TNDX` (e.g. `FP32[4]` or `[E, 4]` positive magnitudes for `INT3` / LLOYD3NZ codec)
- `rotation`: optional `{ "kind": "rwht", "block": 128, "seed": 1337, "folded_offline": true }`
- `channel_smooth`: optional tensor name for `smooth_k` / `smV` scale/mean vectors
- `sink_tokens_hint`: optional integer (e.g. `4` BF16 sink tokens for KV cache policy)

This maps 1-to-1 onto `TensorDesc::ext` (`QuantDesc*`) reserved in [DESIGN.md](DESIGN.md).

---

## 10. `TTOK` Section (Embedded Tokenizer)

Optional self-contained tokenizer bundle:
- `uint32_t format` (`1 = HuggingFace tokenizer.json`, `2 = raw BPE/SentencePiece`)
- `uint32_t bos_id`, `eos_id`, `pad_id` (plus `uint32_t extra_eos_count` + array for models like MiniCPM5 with `[1, 130073]`)
- `uint32_t tokenizer_bytes` + payload
- `uint32_t chat_template_bytes` + Jinja UTF-8 payload

---

## 11. Split Shards & Companion Vision Layout

### Case A: Single-file text model (default for `MiniCPM5-2B`)
- `minicpm5-2b-bf16.loom`: `split.role = "all"`, `split.index = 0`, `split.count = 1`
- Contains `META` + `TTOK` + `GRPH` + `TNDX` + `DATA`.

### Case B: Sharded large model
- `bigmodel-00001-of-00003.loom`: `split.role = "text"`, `split.index = 0`, `split.count = 3` (carries `META`, `TTOK`, `GRPH`, full merged `TNDX` or per-shard `TNDX`, and shard 0's `DATA`).
- `bigmodel-00002-of-00003.loom`, `...-00003-of-00003.loom`: same `model_uuid`, `split.index = 1, 2`.

### Case C: Split Vision / Multimodal Companion (`.vloom`)
- Uses the **same binary format and magic** (`LOOM\x00\x01\r\n`) so one hardened parser, inspector, and verifier handles both `.loom` and `.vloom`.
- `model.loom`: `split.role = "text"`, `model_uuid = U_TEXT`, `split.companions = ["mmproj.vloom"]`.
- `mmproj.vloom`: `header_flags |= companion_only | vision_tower` (bits 2 and 3), `split.role = "vision"` (or `"projector"`), `split.companion_uuid = U_TEXT`.
- Contains its own `META` (`vision.*` keys: image size, patch size, hidden size, layers, projector type), optional `GRPH` (`"vision_encode"`), `TNDX`, and `DATA`.

### Case D: Split Audio Companion (`.aloom`)

- Same binary format/magic as `.loom` / `.vloom`; uses `header_flags |= companion_only | audio_tower` (bits 2 and 4), `split.role = "audio"`, and `split.companion_uuid = U_TEXT`.
- Carries audio-side weights: encoder/projector, depth decoder/codebook embeddings, and optional codec weights (e.g. Liquid Codec from `audio_tokenizer/model.safetensors`) plus `audio.*` metadata, `TNDX`, and `DATA`.
- Packer: `loom_pack --model-dir <dir> --model text.loom --vision vision.vloom --audio audio.aloom` splits one multimodal checkpoint into text/vision/audio companions in one pass (text dense BF16), and auto-records companion basenames in the backbone's `split.companions`.
- `--vision-quant` / `--audio-quant` (`none|int8|int4|auto`) quantize eligible 2-D companion weights independently; quantized companions add standard `QMET` descriptors and `.scales` tensors while keeping norms, embeddings/codebooks, convs, and odd-K projections BF16.
- Runtime loads both independently (text-only users never map or allocate VRAM for the vision tower!).

---

## 12. Security & Safe-Loading Guarantees

Unlike legacy `.pt` / `.bin` (`pickle`) or TorchScript archives, `.loom` is designed so **loading an untrusted model file can never execute arbitrary code** — and so C++ parser bugs don't become the next attack vector.

### No Code Execution
1. **Pure data only:** `.loom` MUST NEVER contain Python bytecode, `pickle`, TorchScript, native libraries, LLVM/MLIR bitcode, or shader/HSACO binaries.
2. **Closed op allowlist for `GRPH`:** The graph loader resolves every node strictly against ops already compiled into the runtime's `OpsetRegistry`. A `.loom` file cannot register new ops, load external DLLs/SOs, or invoke host callbacks.
3. **Sandboxed chat templates (`TTOK`):** Jinja templates are rendered through a restricted, non-exec template subset (no imports, no filesystem/env access, no arbitrary object traversal, hard loop-step and output-length caps).
4. **No path traversal in `split.companions`:** Companion filenames MUST be plain single-directory basenames (reject `..`, `/`, `\`, drive letters, or symlinks escaping the model directory) and are never auto-loaded without caller opt-in + matching `companion_uuid`.

### Memory-Safety & Parser Limits (C++ Hardening)
5. **Header & bounds checks:** Verify `magic`, `version_major == 0`, `tensor_align` power of two `>= 256`, and `file_size` == OS file size. Reject overlapping sections and any integer overflow in `offset + byte_size` or `numel * elem_size` (64-bit checked math).
6. **Hard pre-allocation caps:** Enforce configurable ceilings *before* allocating (`max_section_count`, `max_tensor_count`, `max_key_len`, `max_string_bytes`, `max_json_depth`, `max_graph_nodes`, `rank <= 8`).
7. **Decompression-bomb guard:** If section flag bit 0 (`zstd`) is set on `META`/`GRPH`/`TTOK`, stream-decompress with a strict output-byte cap (`DATA` is never compressed).
8. **Tensor & GPU bounds checks:** Verify every `data_offset % tensor_align == 0`, `[DATA.offset + data_offset, +byte_size)` fits inside `DATA`, no duplicate tensor names exist in merged `TNDX`, and `GRPH` passes `Graph::validate(opset)` with exact dtype/shape matches against `TNDX` before binding or DMA.
9. **Fuzz before trusting external files:** Run the C++ container parser under ASan + libFuzzer against malformed headers, truncated sections, bad UTF-8, and huge dimensions.

### Integrity & Authenticity
10. **Corruption vs. tampering:** CRC32C (`header_flags & 1`) catches bit rot only. Optional `LSIG` (`SHA-256` manifest + `Ed25519` signature over header, directory, and all non-`LSIG` sections) protects against tampered weights or maliciously edited graphs when verifying signed releases.

---

## 13. Next Implementation Milestones (When Ready)

1. **M5 (first token from `MiniCPM5-Raw`):** Load `model-00000-of-00001.safetensors` directly behind a `WeightStore` interface (fast path to real inference!).
2. **M5.5 (`.loom` packer & reader):** Implement `tools/pack_loom.py` (`.safetensors` + `config.json` + `tokenizer.json` + `GRPH` → single 256B-aligned `.loom`) and `src/io/loom_container.cpp` (`LoomContainer` implementing the same `WeightStore` interface + `loom_inspect`).
3. **M6 (quantized & multimodal `.loom`):** Add `QMET` codecs (`int4`/`fp8`/`rwht`), fused `QKV`/`Gate+Up` pre-packing, and `mmproj-vision.loom` companion loading.
