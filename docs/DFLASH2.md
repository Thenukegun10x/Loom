# DFlash2 draft companion support (in progress)

Reference checkpoint: `LiquidAI/LFM3-VL-2B-DFlash2` (also usable as a draft candidate for
`LiquidAI/LFM3-Omni-2B`: both share the same 24-layer LFM3 text backbone configuration).

## What DFlash2 is

- A 5-layer **block-diffusion drafter** conditioned on hidden states from target layers
  `[2, 6, 10, 18, 22]` (`fc.weight` is `[H, 5*H]`, split into `fc.weight.0..4` at pack time).
- Block size 16 = 1 verified anchor + 15 predicted positions.
- Each layer: LFM3-style attention (Q/K/V, per-head RMSNorm, full RoPE, GQA 16/4),
  SwiGLU MLP (`mlp.w1/w2/w3`), and **two-tap grouped dynamic causal convolutions**
  (`attention_conv`, `mlp_conv`) around the attention and MLP sublayers.
- Output: `lm_head` is shared with the target (token embeddings/output head are not in the
  draft checkpoint). `candidate_selector` keeps top-16 candidates per drafted position and
  scores adjacent transitions with rank-256 predecessor/successor codebooks plus a hidden
  projection, yielding a draft tree instead of independent top-1 tokens.

## Done

1. **Packer support** (`tools/loom_pack.cpp`)
   - Recognizes `lfm3_dflash2_draft` / `DFlash2Draft*` and config keys
     `conv_kernel_size`, `conv_group_size`, `selector_rank`, `selector_top_k`,
     `prediction_tokens`, `verified_anchor_tokens`, `norm_eps`.
   - Emits `draft.dflash2=true`, `draft.conv_*`, `draft.selector_*`,
     `draft.prediction_tokens`, `draft.verified_anchor_tokens` META.
   - Uses `<|pad|>` (`124893`) as `draft.mask_token_id` when a DFlash2 checkpoint omits it.
   - Splits `fc.weight` into `fc.weight.0..4` and quantizes DFlash2 `self_attn.*`,
     `mlp.w1/w2/w3`, and `*_conv.kernel_projection` when `--quant int8|int4`.
   - Packed artifact:
     `G:\Models Hip Inference\LFM3-VL-2B-DFlash2\lfm3-vl-2b-dflash2-i8.loom`
     (135 tensors, 50 INT8 matrices, 0.38 GB).

2. **Runtime metadata recognition** (`src/runtime/engine.cpp`, `include/loom/engine.hpp`)
   - Parses the new `draft.*` fields into `DSparkConfig` / `DraftInfo`
     (`dflash2`, selector rank/top-k).
   - Validates `conv_kernel_size=2`, `conv_group_size=16`, valid selector and prediction fields.
   - Currently returns a clear `Unsupported` error when a DFlash2 companion is supplied to
     `loom_run`; the speculative runtime loop is the next milestone.

3. **Dynamic causal conv primitive**
   - New op `core.dflash2_dconv@v2` + AOT kernel `flydsl_dflash2_dconv_bf16`
     (`kernels/flydsl/dflash2.py`).
   - Semantics:
     `y[m,c] = (base[side,0,c] + dyn[m,side,0,g]) * x[m,c]
             + (base[side,1,c] + dyn[m,side,1,g]) * x[m-1,c]`,
     `g = c / group_size`, row 0 has no predecessor.
   - Exact BF16 parity tested by `tests/unit/test_dflash2_gpu.cpp`.

## Next steps

1. Drafter context/block graph (`build_dflash2_...` / extend draft graph builders):
   - Context: split target tap tensors via `fc.weight.{0..4}`, add, `hidden_norm`,
     project context K/V per layer with `k_layernorm` and full RoPE.
   - Block: embed `[anchor, mask x (B-1)]` from target embeddings, run 5 layers:
     `input_layernorm -> attention_conv(side0) -> QKV -> q/k norm + RoPE -> attention
     (context K/V + block K/V, bidirectional block) -> o_proj -> attention_conv(side1)
     -> add residual -> post_attention_layernorm -> mlp_conv(side0) -> SwiGLU -> w2 ->
     mlp_conv(side1) -> add residual`, then `norm.weight`.
   - Attention needs a variant that attends block queries to context+block keys with the
     DFlash2 mask; evaluate reusing `rope`/`kv_append`/`sdpa` or adding a dedicated
     `dflash2_attn` kernel.
2. Selector kernels: per-row top-16 over draft logits (LM head shared), rank-256 lattice
   scoring, and best-first tree construction (`df2_top`/`df2_lattice`/`df2_tree` reference in
   `Liquid4All/lfm3-metal/lfm.metal`).
3. Target verification integration for LFM3:
   - Expose target hidden taps `[2,6,10,18,22]` from LFM3 decode/prefill/verify graphs.
   - Add a tree-verify graph for LFM3 (anchor + tree nodes as rows, per-row KV slots, causal
     tree mask) and speculative acceptance loop in `LoomEngine::generate`.
4. Prefill/context KV management for the drafter and prefix reuse; benchmark acceptance
   length and draft latency (target: LFM3-Omni-2B decode >2x).
