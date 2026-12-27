# DFlash2 draft companion support

Reference checkpoint: `LiquidAI/LFM3-VL-2B-DFlash2` (also usable as a draft candidate for
`LiquidAI/LFM3-Omni-2B`: both share the same 24-layer LFM3 text backbone configuration).
Runtime reference: `Liquid4All/lfm3-metal` (`lfm.mm` / `lfm.metal` and `lfm.py`).
The drafter weights are exported from the Hugging Face checkpoint directly; no
`tile8` conv-projection row permutation is needed because Loom's `dflash2_dconv` uses the
checkpoint's native `[side][tap][group]` coefficient layout.

## What DFlash2 is

- A 5-layer **block-diffusion drafter** conditioned on hidden states from target layers
  `[2, 6, 10, 18, 22]` (`fc.weight` is `[H, 5*H]`, split into `fc.weight.0..4` at pack time).
- Block size 16 = 1 verified anchor + 15 predicted positions.
- Each layer: LFM3-style full attention (Q/K/V, per-head RMSNorm, interleaved RoPE, GQA 16/4),
  SwiGLU MLP (`mlp.w1/w2/w3`), and **two-tap grouped dynamic causal convolutions**
  (`attention_conv`, `mlp_conv`) around the attention and MLP sublayers.
- Output: `lm_head` is shared with the target (token embeddings/output head are not in the
  draft checkpoint). `candidate_selector` keeps top-16 candidates per drafted position and
  scores adjacent transitions with rank-256 predecessor/successor codebooks plus a hidden
  projection, yielding a draft path/tree instead of independent top-1 tokens.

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

2. **DFlash2 AOT kernels** (`kernels/flydsl/dflash2.py`, `manifest.json`)
   - `core.dflash2_dconv@v2` / `flydsl_dflash2_dconv_bf16`: block-local dynamic causal conv
     `y[m,c] = (base[side,0,c] + dyn[m,side,0,g]) * x[m,c]
             + (base[side,1,c] + dyn[m,side,1,g]) * x[m-1,c]`, `g = c / group_size`.
   - `core.dflash2_topk@v2` / `flydsl_dflash2_topk_bf16`: exact per-row top-16 BF16 logits
     (ties: lower token id), returning candidate ids and unary logits.
   - `core.dflash2_lattice@v2` / `flydsl_dflash2_lattice_bf16`: rank-256 predecessor/successor
     transition scores across candidate paths.
   - `core.lfm3_shortconv_commit@v2` / `flydsl_lfm3_shortconv_commit_bf16`: rebuilds LFM3 conv
     state from a pre-verify backup plus the accepted gated prefix after speculative verify.
   - Exact/near-exact parity tests in `tests/unit/test_dflash2_gpu.cpp` (`test_dflash2_gpu`).

3. **Runtime graph builders** (`src/runtime/engine.cpp`)
   - `build_dflash2_ctx_graph`: concatenates target taps via `fc.weight.{0..4}` + add,
     `hidden_norm`, per-layer context K/V projection with `k_layernorm` + interleaved RoPE.
     Context K/V is written at absolute positions; invalid/padded positions are masked by
     `rope_kv_append` via `-1` positions.
   - `build_dflash2_block_graph`: embeds `[anchor, mask x 15]` from the target embedding,
     runs 5 layers with the DFlash2 attention/MLP dynamic convolutions, full bidirectional
     block attention over context + block KV, and final `norm.weight`.
   - `build_dflash2_head_graph`: shared target INT8/BF16 LM head on block hidden rows 1..15,
     `candidate_selector.hidden_projection`, `dflash2_topk`, and `dflash2_lattice` anchored
     at the current anchor token.
   - `build_dflash2_commit_graph`: commits LFM3 short-conv state for the accepted verify rows.
   - `build_lfm3_decoder_graph` can emit target hidden taps and per-conv-layer gated inputs;
     `build_lfm3_lm_head_m_graph` runs `embedding_norm` + INT8/BF16 lm_head + argmax over
     verify rows.

4. **LFM3 speculative loop (greedy chain path)**
   - Prefill/context: context K/V graphs run after every prefill chunk/tail bucket using the
     target taps from the same prefill pass.
   - Decode: drafter block + selector proposes the greedy chain through the 16-candidate
     lattice; LFM3 verifies the 16-row chain (anchor + 15 drafts), accepts the longest matching
     prefix, emits the target's next token, commits conv state and target/draft context K/V for
     the accepted prefix.
   - Outputs are exact with respect to the target model (speculative verify only; rejected
     drafts are discarded). Supports `--draft-cap`, `--no-draft`, and `--raw-prompt` like
     other draft paths.
   - Sampling requests currently fall back to plain AR (`--draft-mode ForceOn` returns
     `Unsupported`).

5. **Greedy output parity with plain AR**
   - M=16 verify rows use the same A8 quantizer variant as M=1 (`compile_aot.py`), the same
     WMMA output scaling order as GEMV/fused kernels (`linear_i8_w8a8.py`), fused QKV/GU
     paths for `M<=16`, and the base per-row SDPA kernel (`tiled=false` attr on `sdpa_kv`)
     so verify hidden states match M=1 decode closely.
   - `core.dflash2_top2@v2` / `flydsl_dflash2_top2_bf16` returns per-row argmax plus the
     top1-top2 logit margin. If any row used by a speculative round has margin below `0.5`,
     the round is discarded and the target state is restored from the last exact target
     snapshot (`dflash2_kv_k/v_snap`, `dflash2_conv_snap`), the already-emitted tokens since
     that snapshot are replayed with M=1 decode, and the anchor is decoded with one exact
     M=1 step. The exact snapshot is then advanced to the current position. This fixes
     near-tie divergence caused by M=16 vs M=1 kernel rounding without changing normal AR
     output.

## Packed artifacts for matching-target validation

- Downloaded `LiquidAI/LFM3-VL-2B` to `G:\Models Hip Inference\LFM3-VL-2B` and packed
  `lfm3-vl-2b-i8.loom` (441 tensors, 154 INT8 matrices, 2.12 GB) with
  `loom_pack --model-dir ... --model ... --text-quant int8 --embed-tokenizer --no-checksums`.
- Repacked `LFM3-VL-2B-DFlash2` linked to that target:
  `G:\Models Hip Inference\LFM3-VL-2B-DFlash2\lfm3-vl-2b-dflash2-vl-i8.loom`
  (UUID matches the VL-2B target; the earlier `lfm3-vl-2b-dflash2-i8.loom` remains linked
  to the Omni-2B target).

## Current validation notes

- On the matching pair (`LFM3-VL-2B` + `LFM3-VL-2B-DFlash2`), greedy output is token-identical
  to plain AR for the tested prompts, including forced 64-token generation with
  `--ignore-eos` (where M=16/M=1 near ties previously diverged at token 18). The chain
  selector accepts multiple drafts per round (e.g. the short `The capital of France is`
  prompt accepted 8 drafts in the first round and reproduced the AR token sequence).
- On the mismatched pair (`LFM3-Omni-2B` target + `LFM3-VL-2B-DFlash2` companion), the runtime
  still loads and produces token-identical greedy output to AR, but acceptance is ~0% because
  the Omni text backbone weights differ from the VL-2B target the drafter was trained on
  (confirmed by comparing target taps and running the reference DFlash2 math in Python with
  the real checkpoint). There is no LiquidAI Omni-2B DFlash2 release at the time of writing.
- Chain selection currently accepts fewer tokens per round than the reference tree selector;
  tree verification + sampling remain the next performance/runtime milestones.

## Next steps

1. Full DFlash2 tree selection (`df2_tree`) + LFM3 tree verification (per-row tree KV slots,
   tree attention mask, per-row depth RoPE, conv tree commit, KV/tap compaction) to turn the
   current greedy chain into the intended tree path.
2. Sampling verification for DFlash2 (target logits already produced by the verify LM-head
   graph; wire rejection sampling like Zaya single-forward).
3. Prefill context overlap/chunk optimization and benchmark acceptance on a matching target +
   drafter pair (target: LFM3 decode >2x with high acceptance).
