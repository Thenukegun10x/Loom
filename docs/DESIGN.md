# Loom Inference Engine Design Document (v0)

> Status: Historical v0 design draft (pre-implementation; some details predate current model/runtime work). See [../README.md](../README.md) for current status, build/run instructions, and alpha limitations.  
> Target: Windows x64 · ROCm 7.2 · AMD `gfx1201` (RDNA 4, wave32) primary  
> Toolchain: C++20 · FlyDSL `3c3b692` (LLVM/MLIR `941a04e`, preserved in `C:\flyb`) · CPU-only PyTorch (correctness tests only)

---

## 1. Goals & Non-Goals

### Goals
1. **Clean separation of concerns:** Keep model definitions, KV cache management, offloading, tokenization, sampling, and HTTP serving completely *outside* the core runtime.
2. **AOT-first FlyDSL integration:** Compile FlyDSL kernels ahead of time via `flyc.compile(...).export_to_c(...)` into native `.obj` + `.h` files with embedded HSACO code objects. **Zero Python and zero PyTorch at runtime.**
3. **Additive, versioned opset:** Start with a small opset (`core` v1) and evolve by adding new ops or new op versions without breaking existing opsets or previously serialized graphs.
4. **First-class graph execution + eager mode over one opset:** Support both compiled static DAG execution (with static memory planning and HIP Graph capture/replay) and single-op eager dispatch using the exact same op schemas and kernel registry.
5. **Predictable execution:** Static lifetime-planned intermediate arena + caller-owned external I/O buffers. **Zero `hipMalloc` during `execute`.**
6. **Day-0 autotuner:** Benchmark parameterized FlyDSL (and optional HIP C++) kernel variants directly through the C++ runtime harness, gate on CPU-Torch correctness, and emit a versioned dispatch table consumed by the AOT build.
7. **Easy embedding:** Pure C++20 core behind a thin, versioned, stable C ABI (`loom.h`).
8. **99% FlyDSL, clean `.hip` escape hatch:** Plug hand-written `.hip` kernels into the same kernel registry interface only when squeezing out the last few percent of performance.

### Non-Goals for v0
- Real model weight loading, tokenizers, sampling loops, chat/HTTP APIs.
- Paged KV cache allocation policies or CPU/disk weight offloading inside the core executor (these live in a higher layer that passes pre-allocated tensor buffers into the graph).
- Quantized/packed codecs (`int4`/`int6`/`fp8`/grouped scales) in v0 kernels — dense dtypes come first, with an explicit extension point reserved for later.
- Dynamic shape reallocation or multi-stream scheduling in v0.
- Full multi-vendor GPU abstraction (design stays arch-tagged for AMD targets; no speculative CUDA/Vulkan layers).

### Pain Points Eliminated (Lessons from `hip_inference`)
| Legacy pain point | Design constraint in this engine |
|---|---|
| Tightly coupled model code and kernels | Core only knows ops, tensors, graphs, and kernels. Models are external graph builders above `loom.h`. |
| KV cache / offload / server logic tangled in executor | Executor only binds external caller-owned buffers to graph input/output slots. State buffers (KV, routing tables) are just tensors. |
| Ad-hoc kernel launches without graph execution | Every op runs through the same `OpSchema` + `KernelRegistry`; compiled graphs emit a linear schedule eligible for HIP Graph replay. |

---

## 2. Layered Architecture

```text
┌────────────────────────────────────────────────────────────────────┐
│  Higher Layers (future, outside core)                              │
│  Model builders · KV/pool manager · Offload scheduler · CLI/Server │
└───────────────────────────────┬────────────────────────────────────┘
                                │  loom.h (stable C ABI)
┌───────────────────────────────▼────────────────────────────────────┐
│  Runtime & Graph Executor (C++20, zero Python / zero Torch)        │
│   • GraphBuilder / immutable Graph IR                              │
│   • Validator + Shape/DType Inference + Dead-Node Pruning          │
│   • Static Lifetime Arena Planner (aligned offsets + aliasing)     │
│   • Eager Runner (single-op) & Compiled Executable                 │
│   • HIP Graph Capture / Replay Manager                             │
└───────────────────────────────┬────────────────────────────────────┘
                                │  OpSchema + KernelEntry ABI
┌───────────────────────────────▼────────────────────────────────────┐
│  Versioned Opset & Arch-Tagged Dispatch                            │
│   • Opset Registry (core v1 -> v2 -> ... additive only)            │
│   • KernelRegistry keyed by (op_id, arch, dtypes, config/bucket)   │
│   • Tuned Dispatch Table (loaded from tuning/<arch>/dispatch.json) │
└──────────────────┬─────────────────────────────┬───────────────────┘
                   │                             │
┌──────────────────▼──────────────┐ ┌────────────▼───────────────────┐
│  FlyDSL AOT Kernel Library      │ │  HIP C++ Escape Hatch (.hip)   │
│  export_to_c -> .obj + .h       │ │  (same packed void** ABI,      │
│  embedded HSACO, links amdhip64 │ │   used only where justified)   │
└─────────────────────────────────┘ └────────────────────────────────┘
```

---

## 3. FlyDSL AOT Pipeline & Toolchain Strategy

### Current Pinned Toolchain
- **Build-time Python venv:** `.venv/` (Python 3.12.10, matching `cp312` MLIR bindings in `C:\flyb\toolchain`).
- **FlyDSL checkout:** `C:\flyb\src\FlyDSL` at commit `3c3b692` — the latest upstream commit compatible with the prebuilt LLVM/MLIR `941a04e` install (preserving the ~45–52 min MLIR build).
  - Includes commit `bc612cc`: `export_to_c` returns a schema-versioned metadata dict and names raw-bits scalar types in generated headers.
  - Note: FlyDSL `v0.5.5`, `v0.6.0`, and `main` all bump LLVM to `e2ce52c885` with breaking MLIR C++ API changes (`useStrictPropertiesInAssemblyFormat`, `InlineAsmOp::create`). Upgrading past `3c3b692` is deferred until we explicitly choose to rebuild LLVM.
- **ROCm SDK:** `C:\Program Files\AMD\ROCm\7.2` (system `HIP_PATH`, links `amdhip64`).
- **PyTorch (CPU-only):** Installed strictly in `.venv` for two reasons: (1) golden numerical reference ops during parity tests and autotuning, and (2) satisfying FlyDSL's single unguarded top-level `import torch` in `python/flydsl/compiler/jit_argument.py:12` without maintaining a fork/patch of FlyDSL.

### AOT Codegen Flow
1. Kernel definitions live in `kernels/flydsl/` as `@flyc.kernel` + `@flyc.jit` launchers.
2. `kernels/flydsl/manifest.json` (plus tuned winner entries from `tuning/<arch>/dispatch_v1.json`) declares each specialization to export: `(op_id, variant_id, arch, dtypes, constexpr_params)`.
3. `tools/compile_aot.py` runs `flyc.compile(...)` and `compiled_fn.export_to_c(...)` for each spec, writing into `build/aot/<arch>/`:
   - `<sym>.obj` — position-independent host object with embedded HSACO and FlyDSL backend adapter.
   - `<sym>.h` — C declarations for packed entry point (`void **args`), module load/unload hooks, and ABI info.
   - `<sym>.meta.json` — returned metadata dict + specialization key, launch grid/block policy, alignment requirements, workspace bytes, and content hash (so unchanged kernels are skipped on rebuild).
4. `tools/compile_aot.py` generates `register_kernels_<arch>.cpp`, which registers every compiled kernel into `KernelRegistry` and wires module init/unload into engine context lifetime.
5. CMake links all `.obj` files and `amdhip64` directly into the engine library. **Production binaries have zero dependency on Python, FlyDSL, or PyTorch.**

### `.hip` Escape Hatch
Any hand-written `.hip` kernel compiles into `src/backends/hip/` and registers a `KernelEntry` implementing the exact same packed ABI (`status (*launch)(void* const* args, void* stream, void* workspace, const LaunchMeta*)`). Both FlyDSL and `.hip` candidates compete fairly in the day-0 autotuner.

---

## 4. Tensor, DType, Layout & Shape Model

### DTypes (v0 Dense-First)
Fixed enum values (never renumbered):
- `FP32` (32-bit IEEE float)
- `FP16` (16-bit IEEE float)
- `BF16` (16-bit brain float)
- `INT8` (8-bit signed integer)
- `INT32` (32-bit signed integer)

### `TensorDesc`
```cpp
enum class DType : uint32_t {
    Invalid = 0,
    FP32 = 1,
    FP16 = 2,
    BF16 = 3,
    INT8 = 4,
    INT32 = 5,
};

enum class LayoutKind : uint32_t {
    DenseContiguous = 0,
    Strided = 1,
    // Reserved for future opsets (e.g., BlockQuantized = 100+).
};

struct TensorDesc {
    DType dtype;
    LayoutKind layout = LayoutKind::DenseContiguous;
    uint32_t rank = 0;
    int64_t dims[8] = {};
    int64_t strides[8] = {};     // element strides; derived when DenseContiguous
    uint32_t align_bytes = 256;  // guaranteed buffer base alignment
    const void* ext = nullptr;   // reserved (nullptr in v0); future QuantDesc*
};
```
`ext` gives future quantized layouts a clean, zero-overhead hook without polluting v0 kernels or runtime branches with codec switches.

### Static Shapes & How MoE / Variable Lengths Fit (LiteRT-style)
v0 uses **static compiled shapes** (e.g., separate compiled buckets such as `M=1` decode and `M=128` prefill). Static shapes unlock:
- Exact compile-time memory planning (single arena, zero `hipMalloc`).
- Full FlyDSL `Constexpr` specialization for tiling/vectorization/LDS layout.
- Frictionless HIP Graph capture and replay with zero host synchronization.

**How MoE and variable-length KV fit cleanly without breaking static opsets:**
1. **Bucketed outer shapes:** Higher layers pick from a small set of compiled static token-count buckets (e.g., `M ∈ {1, 8, 32, 128, 512}`) and pad inputs up to the bucket boundary.
2. **Fixed-capacity padded expert dispatch (MoE):** Rather than returning data-dependent tensor shapes, routing ops emit fixed-capacity static buffers (e.g., `packed_tokens[E * C, H]` or `sorted_idx[M * K]`) plus small **device-resident `INT32` metadata tensors** (`expert_offsets[E + 1]`, `token_counts[E]`, `overflow_flag[1]`).
3. **GPU-side masked/grouped execution:** A grouped FlyDSL MoE GEMM kernel reads `expert_offsets` / `token_counts` directly on device and early-exits empty tiles. **No D2H sync, no dynamic shape propagation, fully HIP-Graph-capturable.**
4. **Overflow signal instead of hidden reallocation:** If a real batch exceeds static capacity `C`, the kernel writes `overflow_flag[0] = 1` to an output tensor; the *higher layer* (not the core executor) decides whether to fall back to a larger bucket.
5. **Variable sequence length / paged KV:** Exact same contract — KV buffers are fixed max-capacity external tensors, while `seq_len`, `pos_ids`, or `block_table` are small device `INT32` tensors passed as normal graph inputs.

---

## 5. Additive Versioned Opset System

### Compatibility Rules (Strict, ONNX-Style)
1. Every op is identified by `(domain, name, since_version)` (e.g., `core.rmsnorm@v1`) and mapped internally to a stable integer `OpId`.
2. **Released op schemas are immutable.** Never reorder inputs/outputs, change attribute meaning, or mutate dtype rules in an existing `since_version`.
3. **Three safe evolution paths:**
   - **New op:** Add `core.new_op@v2`. All `v1` graphs remain completely unaffected.
   - **Backward-compatible extension (optional attr/input with default):** Add `core.op@v2`; keep `core.op@v1` registered (usually delegating to the same kernel implementation with the default value).
   - **Breaking semantic change:** Add a new `since_version` (`@v2`) while keeping `@v1`'s verifier, shape inference, and dispatch entry intact.
4. Every `Graph` records its `opset_version` (per domain). Resolution selects the highest `since_version <= graph.opset_version` for each op name — so an old `opset v1` graph compiles identically even after `v2`, `v3`, ... are added.

### `OpSchema` Contract
Each registered op provides:
- `domain`, `name`, `since_version`, stable `OpId`.
- Input/output slot definitions (`min/max` count, allowed `DType` bitmask, optional flags, shape constraints).
- Attribute schema (typed POD/tagged values: `i64`, `f64`, `bool`, `i64[]`, interned string ID) with defaults and validation ranges.
- `verify(NodeView, TensorTable) -> Status`
- `infer_outputs(NodeView, TensorTable, OutDescs&) -> Status`
- `aliasing_hints` — declares safe in-place input→output buffer reuse for the static arena planner (e.g., residual add).
- `flags` — `Pure`, `SideEffect`, `HipGraphSafe`, `DataDependentTail` (reserved for MoE overflow metadata).

### Starter Opset: `core` v1 (minimal set for a synthetic transformer block)
| Op (`core@v1`) | Inputs | Outputs | Key Attrs | Notes |
|---|---|---|---|---|
| `copy` | `x` | `y` | — | Explicit copy / view materialization |
| `cast` | `x` | `y` | `to_dtype` | Dense dtype conversion |
| `add` | `a, b` | `y` | — | Residual add; allows in-place alias |
| `mul` | `a, b` | `y` | — | Elementwise multiply |
| `silu_mul` | `gate, up` | `y` | — | Fused SwiGLU activation (`silu(gate) * up`) |
| `rmsnorm` | `x, weight` | `y` | `eps` | Row-wise RMSNorm |
| `linear` | `x, weight[, bias]` | `y` | `trans_b` | Dense GEMV/GEMM (`FP32/FP16/BF16/INT8`) |
| `rope` | `q, k, cos, sin, pos_ids` | `q_out, k_out` | `head_dim`, `interleaved` | Device `pos_ids` (`INT32`) keeps shapes static |
| `sdpa` | `q, k, v[, attn_mask, seq_len]` | `y` | `scale`, `causal` | Dense prefill + decode attention |

*(No MoE, KV-paging, or quantization ops in `core` v1; they land cleanly in `core` v2+ once v0 is solid.)*

---

## 6. Graph Execution, Memory Planner & HIP Graph Replay

### One Opset, Two Paths
- **Eager single-op mode (`loom_eager_run`):** Validates node against `OpSchema`, picks kernel from `KernelRegistry` (using active dispatch table), allocates transient scratch from a reusable context workspace if needed, launches on the caller's HIP stream. Ideal for kernel unit tests, parity checks, and debugging.
- **Compiled static DAG (`GraphBuilder` → `Graph` → `Executable`):**

#### Compile Pipeline
1. **Opset resolution & verification:** Resolve every node against `graph.opset_version`; verify topology (acyclic DAG), operand counts, dtypes, alignments, and attributes.
2. **Shape & dtype inference:** Propagate `TensorDesc` to all intermediate and output edges.
3. **Canonicalization & DCE:** Drop unreachable `Pure` nodes; compute deterministic topological order (tie-breaking to minimize peak live bytes).
4. **Static Lifetime Analysis & Arena Planning:**
   - Compute `[def_step, last_use_step]` for every intermediate tensor (excluding external graph inputs and outputs).
   - Apply `aliasing_hints` when an input's `last_use_step == current_step` and shapes/dtypes match.
   - Assign 256-byte-aligned byte offsets inside **one contiguous intermediate device arena** (greedy largest-first interval packing; deterministic across runs).
   - Compute `workspace_bytes = max_node(kernel.workspace_bytes)` (single shared transient scratch region for sequential kernels).
5. **Kernel Binding & Pre-packed Args:**
   - Resolve best `KernelEntry` for `(op_id, arch, dtypes, shape_key, attrs_key)` from the loaded dispatch table, falling back deterministically to the highest-priority registered default.
   - Pre-build each node's launch record with buffer slot descriptors (`ExtInput[i]`, `ExtOutput[i]`, `Arena + offset`, `Workspace`) so runtime dispatch performs **zero hash lookups and zero allocations**.
6. **HIP Graph Capture (optional, on by default when all nodes are `HipGraphSafe`):**
   - **Rule baked in:** anything that changes per step (position ID, sequence length, routing offset, active token count) must be **data in a device buffer**, never a baked scalar kernel argument — otherwise replay silently uses stale values.
   - On first `run(bindings, stream)` (or explicit `loom_exec_capture`), record the linear launch sequence into a `hipGraph_t` and instantiate `hipGraphExec_t`.
   - Cache keyed by exact external I/O pointer tuple (common case: steady-state decode reuses the same buffers every step → pure `hipGraphLaunch`). If external pointers change, either update/re-capture or fall back to the direct pre-packed launch loop without failing.
   - Completion waits poll `hipEventQuery` with a bounded wall-clock timeout (never spin purely on mapped host memory, which can starve driver command submission).

- **Runtime Execution Contract (`Executable::run`):**
  - Caller owns external input/output device pointers inside `Bindings`.
  - Engine owns the pre-allocated static intermediate arena + shared workspace (allocated once at `compile()` / `prepare()`).
  - **Zero `hipMalloc`, zero Python, zero schema lookups, zero mutexes on the hot path.**
- **Weights vs. Graph Plan (Decoupled, NOT Monolithic TensorRT `.engine` Blobs):**
  - **Weights stay separate** (`.safetensors` directly at first; optional packed format later) — single copy on disk, bound as external inputs (never duplicated per shape bucket).
  - **Graph plan is lightweight** (optional tiny JSON/binary plan later: opset version, DAG nodes, arena offsets, winning variant IDs from `dispatch_v1.json`).
  - **`hipGraphExec_t` is captured at startup/warmup** (since live GPU virtual addresses cannot be serialized across runs), giving steady-state TensorRT-like single-`hipGraphLaunch` replay without monolithic engine rebuilds.
- **Human-Readable Textual IR (`Graph::dump()` / `Executable::dump()` / `loom_graph_dump` / `loom_exec_dump`):**
  - MLIR-inspired SSA format showing opset version, external inputs/outputs, inferred tensor shapes/dtypes, attrs, resolved kernel variants, exact buffer slot bindings (`ext_in[i]`, `ext_out[i]`, `arena+offset`), and arena lifetime/alias intervals for effortless debugging.

---

## 7. Stable C ABI (`include/loom/loom.h`)

Design rules:
- Pure C99-compatible header — **no C++ types, no STL, no HIP headers leaked** (`stream` passed as `void*`).
- Opaque handles: `loom_context_t`, `loom_graph_builder_t`, `loom_graph_t`, `loom_executable_t`, `loom_bindings_t`.
- Every config/desc struct begins with `{ uint32_t struct_size; uint32_t abi_version; }` for additive ABI evolution.
- Explicit `loom_status_t` return codes + `loom_last_error(ctx)` thread-local/context message; **no C++ exceptions cross the boundary**.
- Core functions grouped into:
  - Context & device (`loom_context_create`, `loom_context_destroy`, `loom_load_dispatch_table`, `loom_list_ops`)
  - Eager dispatch (`loom_eager_run`)
  - Graph building (`loom_graph_builder_create`, `loom_graph_add_input`, `loom_graph_add_node`, `loom_graph_mark_output`, `loom_graph_finalize`)
  - Compilation & execution (`loom_graph_compile`, `loom_exec_arena_bytes`, `loom_exec_capture`, `loom_exec_run`)
  - Bindings (`loom_bindings_create`, `loom_bindings_set_input`, `loom_bindings_set_output`)

---

## 8. Day-0 Autotuner

Built *before* any model exists so every kernel enters the engine with measured numbers and a correctness proof.

### Pipeline (`tools/autotune.py` + `tools/loom_bench`)
1. **Candidate generation:** Each tunable kernel exposes a compact search space of valid FlyDSL `Constexpr` configs (e.g., `BM/BN/BK`, warps/CTA, LDS pipeline stages, split-K, vector width, wave/WMMA layout) plus any `.hip` escape-hatch candidate registered for the same op.
2. **Compile & cache:** `tools/autotune.py` compiles candidates via `flyc.compile(...).export_to_c(...)` into a persistent cache keyed by `(op_id, arch, dtypes, shape_bucket, config_hash)` and links them into a tuning runner / plugin consumed by `loom_bench`.
3. **Accuracy gate (CPU-only PyTorch):** Before timing, `loom_bench` runs each candidate on deterministic synthetic inputs and compares output against CPU `torch` FP32/FP64 reference (`max_abs`, `max_rel`, `cosine_sim`). Any candidate failing tolerance is rejected.
4. **Native HIP timing (`loom_bench`):** Times directly in C++ (no Python launch overhead!) using `hipEvent` around warmup + repeated runs, reporting median / p10 / p90 latency (µs), **ms/window and passes/s** (never tok/s alone when speculative decoding is involved), effective bandwidth (GB/s), and achieved TFLOP/s. Records the **GPU power limit and clocks**, supports optional L2 flush and HIP Graph replay timing mode for decode-size kernels (`M=1`), and runs A/B comparisons in **ABBA alternating order** in the same session to prevent thermal/clock drift.
5. **Static ISA hazard gate (post-v0 / M2+):** Follow the pattern of automated compiled-binary checks by inspecting lowered AMDGPU ISA / FlyDSL metadata for unexpected spills, barrier/load-ordering hazards, or register blowups before a variant can become a dispatch winner.
6. **Versioned dispatch manifest:** Writes winners to `tuning/<arch>/dispatch_v1.json`:
   ```json
   {
     "schema_version": 1,
     "arch": "gfx1201",
     "rocm_version": "7.2",
     "flydsl_commit": "3c3b692",
     "entries": [
       {
         "op": "core.linear@v1",
         "dtypes": ["fp16", "fp16", "fp16"],
         "shape_key": "M=1,N=4096,K=4096",
         "attrs_key": "trans_b=1",
         "winner_variant": "flydsl_gemv_w4_k128_v8",
         "backend": "flydsl",
         "median_us": 0.0,
         "metric": { "gb_s": 0.0, "tflops": 0.0 },
         "max_abs_err": 0.0
       }
     ]
   }
   ```
7. **Production feedback loop:**
   - The AOT build reads `dispatch_v1.json` and exports **only the winning variants** into the production binary (small binary, fast builds).
   - At runtime, `LOOM_DISPATCH_TABLE=<path>` (or `loom_load_dispatch_table`) allows instant A/B testing of alternate tables without recompiling.

---

## 9. Verification Strategy

1. **C++ unit tests (`tests/unit/`, CTest):**
   - Opset compatibility: register `v1` + mock `v2` (new op + updated op with optional attr); verify a `v1` graph still resolves and executes identically under `v1` rules.
   - Graph validator: cycle detection, missing inputs, invalid dtypes, shape mismatches, unknown op version.
   - Arena planner: verify zero overlap across simultaneously live tensors, strict 256-byte alignment, deterministic offsets, valid in-place aliasing only when safe.
   - Runtime invariants: verify zero `hipMalloc` calls during `Executable::run`.
   - C ABI smoke test compiled strictly as C (verifies header cleanliness).
2. **CPU-Torch parity suite (`tests/parity/`):**
   - Drives the compiled engine through `loom.h` via Python `ctypes` (no Python inside engine).
   - Tests all v0 dtypes (`FP32`, `FP16`, `BF16`, `INT8`, `INT32`) across eager, compiled linear, and HIP Graph replay modes (confirming all three agree within tolerance / bit-exact where expected).
3. **v0 Milestone ("Done" Before Any Real Model):**
   - Full synthetic single transformer block in `core@v1`:
     `RMSNorm → QKV Linear → RoPE → SDPA → O Linear → Residual Add → RMSNorm → Gate Linear + Up Linear → SiLU-Mul → Down Linear → Residual Add`
   - Compiled as one static DAG into one arena, captured & replayed as a HIP Graph, autotuned via `tools/autotune.py` for `M=1` (decode) and `M=128` (prefill), and validated end-to-end against CPU Torch.

---

## 10. Repository Layout (Single CMake Monorepo)

```text
New Inference Engine/
├── CMakeLists.txt
├── CMakePresets.json
├── docs/
│   └── DESIGN.md
├── include/
│   └── engine/
│       ├── loom.h              # stable C ABI (pure C, no HIP/STL leaks)
│       ├── opset.hpp             # C++20 opset, OpSchema, versioning
│       ├── graph.hpp             # GraphBuilder, Graph, Plan, Executable
│       └── registry.hpp          # arch-tagged KernelRegistry & dispatch
├── src/
│   ├── core/                     # TensorDesc, Status, interval arena planner, IR
│   ├── opset/                    # core v1 schemas, verifiers, shape inference
│   ├── exec/                     # eager runner, compiled executor, HIP Graph
│   ├── capi/                     # thin loom.h wrapper
│   └── backends/
│       └── hip/                  # optional .hip escape-hatch kernels
├── kernels/
│   └── flydsl/                   # @flyc.kernel specs + AOT manifest.json
├── tuning/
│   └── gfx1201/                  # dispatch_v1.json (autotuner output)
├── tools/
│   ├── compile_aot.py            # FlyDSL export_to_c CMake driver
│   ├── autotune.py               # day-0 autotuner (calls loom_bench + CPU torch)
│   └── loom_bench.cpp             # native C++ benchmark & parity CLI
└── tests/
    ├── unit/                     # C++ CTest suite
    └── parity/                   # CPU-Torch golden parity tests via ctypes
```

---

## 11. Phased Roadmap

| Phase | Deliverable | Exit Criterion |
|---|---|---|
| **M0 — Setup** | `.venv` (Py 3.12), FlyDSL `3c3b692` (LLVM `941a04e` preserved), CPU-only `torch`, `docs/DESIGN.md` | `import flydsl` + `export_to_c` verified; `torch.cuda.is_available() == False` |
| **M1 — Core & Opset v1** | CMake skeleton, `loom.h`, `TensorDesc`, versioned `Opset`, `GraphBuilder`/`Graph`, arena planner, eager + compiled executor | Unit tests pass (including `v1`/`v2` compatibility & zero-overlap arena) |
| **M2 — FlyDSL AOT Path** | `tools/compile_aot.py` + CMake codegen target + first FlyDSL kernel (`copy`/`add`/`rmsnorm`) | Zero-Python C++ binary runs kernel, matches CPU Torch, passes HIP Graph replay |
| **M3 — Day-0 Autotuner** | `loom_bench` + `tools/autotune.py` + `dispatch_v1.json` feedback into AOT build | Tuning sweep rejects bad configs, picks fastest winner, rebuild links only winners |
| **M4 — v0 Complete** | Full `core@v1` ops + additive `core.reshape@v2` + synthetic MiniCPM5-shaped transformer block (`M=1` decode & `M=128` prefill) | **Done:** Compiled == HIP Graph (mutated `x`/`pos_ids`) == CPU Torch; zero-copy reshape aliasing verified in `exec.dump()`; baseline perf recorded |
| **M5 — First Real Model** | External model graph builder, external KV cache buffers, `core@v2` (MoE grouped dispatch / future `LayoutKind` quant hooks) | First model runs with zero changes to the v0 executor contract |

---

## 12. Open Items to Confirm Before M1 Implementation
1. **Engine name / C ABI prefix:** Locked in as **Loom** (`loom_` / `loom::` / `loom.h` / `loom_core` / `loom_bench`).
2. **Default `INT8` `linear` semantics in `core@v1`:** Symmetric per-tensor vs per-channel scale input (`INT32` accumulator) — keep minimal for v1.
3. **Tolerance policy:** Exact `atol`/`rtol`/`cosine_sim` thresholds per dtype (`FP32`, `FP16`, `BF16`, `INT8`, `INT32`) for autotuner accuracy gating.
4. **Graph serialization timing:** Defer binary/JSON graph persistence until M5 (keeping `GraphBuilder` C++ / C ABI first), or include a tiny JSON dump/load in M4 for debugging.
5. **LLVM `e2ce52c885` upgrade trigger:** Only pay the ~50 min MLIR rebuild when a specific FlyDSL `v0.6.0+` feature/fix is needed for `gfx1201`.
