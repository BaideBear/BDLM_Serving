# DiffusionGemma 26B / B=256 Mixed-Q first stage

**Status:** the host-side contract/preflight remains fail-closed at the SGLang
execution boundary. A separate real-GPU HF/frozen decoder reference now exists:
[`gemma-reference.md`](gemma-reference.md). That reference is **not** an SGLang
`ModelRunner` forward; the pinned SGLang checkout still has no
DiffusionGemma model entry. This module itself does not allocate GPU memory or
run a model forward.

This stage adds:

- a parser for the real `DiffusionGemmaForBlockDiffusion` text config;
- a per-layer encoder/decoder attention contract;
- a bounded B=256 sparse receipt/plan whose top-level field names mirror
  [`mixedq_plan.py`](../../bdlm_serving/runtime/mixedq_plan.py), plus an
  explicitly labelled dense reference;
- an architecture/runtime preflight that separates “the config is the verified
  host contract” from “the pinned SGLang checkout can execute it.”

This module does not add a model entry, a scheduler, an encoder/decoder loop, a
CUDA kernel, or a performance result. The separate reference module adds the
real dense/selected-row B=256 numeric and timing evidence.

## Verified checkpoint and source

Read-only inspection on `n164`:

| Item | Value |
|---|---|
| checkpoint | `/data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195` |
| `config.json` SHA-256 | `13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506` |
| architecture | `DiffusionGemmaForBlockDiffusion` |
| model type | `diffusion_gemma` / `diffusion_gemma_text` |
| canvas | 256 |
| text layers | 30 |
| layer pattern | 5 sliding + 1 full, repeated; full at `5, 11, 17, 23, 29` |
| sliding layers | `head_dim=256`, `num_key_value_heads=8`, `sliding_window=1024` |
| full layers | `head_dim=512`, `num_global_key_value_heads=2` |
| q/k/v norms | all present, including a scale-free `v_norm` |
| attention scale | `1.0` (not `head_dim**-0.5`) |
| full-layer RoPE | proportional, `partial_rotary_factor=0.25`, theta `1e6` |
| sliding-layer RoPE | default, theta `1e4` |
| MoE | 128 experts, top-8, `moe_intermediate_size=704` |
| logits | `final_logit_softcapping=30.0` |
| dtype | BF16 |

The implementation is present in the vendored Transformers 5.12 tree:

`/data1/project_data/gx-erqw-20261123/runtime/diffusiongemma-native-20261125/deps/transformers/models/diffusion_gemma/`

The ordinary runtime venv has Transformers 4.57.1 and no
`transformers.models.diffusion_gemma`. That is already a practical blocker for
reusing the SGLang env without a deliberate Transformers upgrade/vendor step.

## Model semantics that the executor must preserve

### Encoder / decoder

- The text encoder is causal for this checkpoint:
  `use_bidirectional_attention == "vision"`.
- The decoder is non-causal within one 256-token canvas. Across canvases the
  frozen request uses block-causal visibility: a head cannot read a later
  tail, while a tail can read the head.
- The decoder reads the encoder KV cache and the live canvas K/V set
  (selected writes plus resident rows). It does **not** append to the
  persistent encoder cache.
- After a canvas is accepted, generation runs another encoder forward over that
  canvas; the next decoder then reads the extended encoder cache. This is a
  separate physical encoder call and must be accounted separately.

### Frozen sparse request vs dense reference

The frozen implementation is not “project all 256 rows and mask some out.”  It
is a selected-row decoder with a request-local K/V bank:

- `experiments/t2t/serving_slots/gemma_strict_request.py` projects only the
  rows returned by `StrictRows.plan` and records exactly one physical decoder
  call per step.
- `gemma_strict_rows.py` carries the `accepted`, `dirty`, and `initialized`
  row sets.  It plans mandatory dirty debt plus cold/U rows and optional clean
  prefix rows; it does not synthesize the absent rows.
- `gemma_strict_project.py` passes `ids.index_select(1, idx)` and the matching
  `decoder_position_ids`, so Q is only the selected rows.
- `gemma_wave_kv.py` writes K/V for those selected rows at every decoder layer
  and reuses the stored K/V of previously initialized rows.  Rows not yet
  initialized are U holes and are absent from the K/V view; they are not
  zero-filled.
- A row whose decoder input changed, whose acceptance state flipped, or whose
  debt survived is dirty.  Dirty rows are mandatory refreshes and must be in
  the next selected/written set.
- The “writes” counted by some frozen audits (for example
  `gemma_v5_b256.py`) are token/input changes and acceptance transitions, not
  the K/V write set.  `WaveKV` still writes K/V for every selected Q row on
  every decoder layer; only unselected resident rows are reused.
- A successful sparse forward visits every decoder layer; `CanvasProjector`
  rejects partial layer coverage.  The host contract therefore treats a
  resident canvas row as resident in every layer.  A partial-layer bank state
  belongs to a failed transaction, not a reusable receipt.
- Same-block attention is bidirectional over the **live** set
  (`writes ∪ resident`), not over all 256 nominal canvas positions.  Block-causal
  visibility applies across head/tail canvases.
- The host plan exposes the packed K/V read set per layer:
  `encoder_positions/slots`, visible `write_positions/slots`,
  `own_write_positions/slots`, `resident_positions/slots`, and explicit
  `uninitialized_positions` (U holes).
- Only the frozen `causal=True` block-causal visibility is modelled.  The
  `WaveKV` A/B `causal=False` all-live variant is rejected by
  `GemmaLayerSemantics`; it is not silently treated as the frozen request.

Therefore, “bidirectional” does not mean every nominal canvas row needs its
K/V recomputed at every sparse step.  Only the selected Q rows are projected
and written at each layer; previously resident rows are read from the bank.
A dense reference that writes all 256 rows is still useful for native
equivalence tests, but it must be labelled `dense_reference` and is not the
frozen sparse contract.

The sparse bank is the frozen execution state, not a claim that a fresh dense
recomputation would produce identical resident K/V.  Mixing the two in one
receipt or plan is rejected.

### Per-layer attention

“Global” here means the model’s full-attention layer, not a global mask that
covers all history.

| Layer type | Head dim | KV heads | Encoder read | Canvas read | RoPE |
|---|---:|---:|---|---|---|
| sliding | 256 | 8 | last ~1024 causal tokens | visible live set | default, theta 1e4 |
| full | 512 | 2 | all encoder tokens | visible live set | proportional, partial 0.25, theta 1e6 |

For the non-compiled HF decoder mask, a full sliding cache is sliced as
`[valid_cache - sliding_window + 1, valid_cache)`: the decoder sees 1023
encoder tokens plus the live canvas set for the sliding layers. The module exposes
that distinction as `decoder_encoder_window_start()` rather than pretending
there is one uniform “Gemma mask.”  The canvas side is the same per-layer live
set from `WaveKV`; the encoder prefix length is what differs by layer.

### Q tiers

The registered B=256 tiers are:

| tier | B/8 | B/4 | B/2 | B | 2B |
|---|---:|---:|---:|---:|---:|
| requested Q | 32 | 64 | 128 | 256 | 512 |

The host contract supports a 512-row, two-canvas sparse transaction with the
same block-causal visibility evidenced by `gemma_wave_kv.py` and the fixed-dual
request: head sees head, tail sees head+tail.  This is a host-shape contract,
not an execution claim.  A head-only step may leave a parked tail resident;
the head group excludes it.  The pinned SGLang runtime remains blocked.

## Host contract

The new module is
[`bdlm_serving/runtime/mixedq_gemma.py`](../../bdlm_serving/runtime/mixedq_gemma.py).

### Receipt compatibility

`GemmaRequestReceipt` and `GemmaReceipt` intentionally have the same field
names as `mixedq_plan.RequestReceipt` and `mixedq_plan.MixedQReceipt`:

- `GemmaRequestReceipt`: request id, requested Q, query positions, block start,
  head/tail ends, prefix end, KV epoch, writes, resident rows, tail state,
  dirty-read permission, sampler eligibility, next op, model id.
- `GemmaReceipt`: requests, block size 256, and the same bounded limits.
- The plan reuses `QCheck`, `ResidentSlot`, `WriteSlot`, and `TailState`.
- `GemmaMixedQPlan` carries all top-level field names of `MixedQPlan`.

The important semantic difference is the K/V state:

- Sparse `writes` are exactly the selected Q rows.  `WaveKV` writes those rows
  at every decoder layer; unselected initialized rows come from `resident`.
- `resident` has two scopes: encoder-prefix rows before `block_start` are
  read-only and clean; current-canvas rows in
  `[block_start, canvas_end)` are the writable `WaveKV` bank and may be dirty.
- U holes are absent from both `writes` and `resident`.  They are not padded.
- Dirty canvas rows must be in `writes`; `allow_dirty_reads` does not waive
  this debt.
- Selected Q rows must be sorted by absolute position, matching
  `CanvasProjector.project`'s frozen input check.
- If a caller supplies all 256 canvas rows in `writes` while selecting fewer Q
  rows, the plan is labelled `dense_reference` and must not be described as the
  frozen sparse request.

Thus a valid B/8 request normally has 32 write rows, some resident rows, and
many U holes.  The test suite asserts that sparse shape and separately asserts
the `dense_reference` label.

### Preflight

`preflight_config(config)` returns:

- `host_contract_ok`: the config matches the verified 30-layer DiffusionGemma
  text contract;
- `execution_ok`: always false in this stage;
- `runtime_issues`: concrete SGLang blockers;
- `warnings`: image inputs are not modelled, and the `Q=512` host contract is
  not an execution claim.

`require_host_contract()` raises on architecture drift.
`require_execution()` raises `GemmaExecutionBlocked` with every runtime blocker.

## True upstream SGLang restrictions at the pin

The pinned checkout is
`/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/sglang-pinned`
(SHA `5c8bd8b51b53b9b39eb1edec582ee43b21002106`, as recorded in
[source-map.md](source-map.md)).

1. **No DiffusionGemma entry.** The model registry discovers `EntryClass`
   definitions. The Gemma entries are `GemmaForCausalLM`, `Gemma2ForCausalLM`,
   `Gemma3ForCausalLM`, and `Gemma3nForCausalLM`; there is no
   `DiffusionGemmaForBlockDiffusion`. The `TransformersForCausalLM` fallback
   does not provide the block-diffusion forward or the encoder/decoder state.

2. **Encoder/decoder is not recognized.** `is_encoder_decoder_model()` at this
   pin returns true only for `MllamaForConditionalGeneration`. DiffusionGemma
   would not be classified as encoder/decoder by `ModelConfig`, so the standard
   runner would not build the cross-attention state.

3. **Triton rejects cross-attention.** `create_triton_backend()` asserts that
   the runner is not encoder/decoder. The existing `mixedq` hook is explicitly
   Triton-only, so it cannot be used for DiffusionGemma’s encoder-KV
   cross-attention.

4. **Gemma3 is a different architecture.** `gemma3_causal.py` reads one
   `config.head_dim` and one `config.num_key_value_heads` for every layer. It
   has q/k norm but no `v_norm`; it uses
   `query_pre_attn_scalar**-0.5` rather than scale `1.0`; it does not implement
   per-layer proportional partial RoPE; and its MLP is dense rather than a
   128-expert top-8 MoE. Copying the file would silently change the model.

5. **No sparse resident canvas bank.** SGLang’s `RadixAttention` and paged KV
   paths are built around causal extend/append semantics. The frozen Gemma
   request needs a `WaveKV`-style per-layer bank: selected rows written at every
   layer, prior rows reused, U holes absent, dirty writes enforced, same-block
   bidirectional reads, and block-causal head/tail visibility. DiffusionGemma’s
   decoder also reads encoder KV without appending decoder KV. A new attention
   path is required, not a mask tweak.

## What the tests prove

Run:

```bash
python3 -m pytest -q tests/test_mixedq_gemma.py
```

The tests cover:

- parsing the real config values and the exact 30-layer pattern;
- rejecting architecture drift (head dims, layer types, bidirectional mode,
  canvas size, dtype, model type);
- B=256 tiers and labels;
- sparse write sets equal to selected Q, reuse of canvas residents, U holes,
  dirty-write enforcement, stale-epoch holes, and the explicitly labelled
  dense reference;
- encoder-prefix/read-only and canvas-bank writable resident scopes;
- per-layer encoder windows (full vs sliding) with the same live canvas set;
- block-causal head/tail visibility, parked tails, and all-canvas dense labels;
- group packing, request-order projection, and group permutations;
- field-name compatibility with the real `mixedq_plan` dataclasses.

They do **not** prove:

- that a real Gemma forward produces correct logits;
- that the SGLang model registry can load the checkpoint;
- that an attention kernel supports head dim 512, GQA 16/2, non-causal canvas
  attention, or the encoder/decoder split;
- that Q=512 or a multi-canvas transaction executes in SGLang;
- any speed, TPF, quality, or memory result.

## Concrete next implementation

1. **Add a real model entry.** Implement a `DiffusionGemmaForBlockDiffusion`
   class under `python/sglang/srt/models/` with an `EntryClass`, or a dedicated
   DiffusionGemma runner. Do not register it as Gemma3 or as a generic causal
   LM. Make `ModelConfig` classify it as encoder/decoder (and fix the
   `is_encoder_decoder_model()` predicate), or keep it on a separate runner
   that never enters the standard causal path.

2. **Build the encoder state separately.** Implement the text encoder forward
   with causal/sliding semantics, persistent encoder KV, and a separate
   “encode accepted canvas” call. Account that call as a physical encoder
   forward, not as decoder work.

3. **Build a sparse resident canvas path.** Port the `WaveKV` contract rather
   than starting from a dense all-row mask: per-layer K/V bank, selected-row
   writes, resident reuse, U holes, dirty mandatory refreshes, same-block
   bidirectional reads, and block-causal head/tail visibility.  A dense
   all-row path can be kept only as a separately labelled correctness
   reference.  Then map the sparse read set to a backend; Triton extend needs
   an explicit non-causal same-block range, and FlashInfer/FA candidates need
   paged/varlen plus head-dim 512 support.

4. **Implement per-layer geometry and norms.** Full layers: 16 Q heads,
   2 KV heads, head dim 512, proportional partial RoPE 0.25. Sliding layers:
   16 Q heads, 8 KV heads, head dim 256, default RoPE. Apply q/k/v RMSNorm and
   scale 1.0. Then add the 128-expert top-8 MoE.

5. **Connect the B=256 receipt.** Use `GemmaRequestReceipt` as the host shape.
   A normal sparse step writes only selected Q rows and reuses current-epoch
   canvas residents; it does not require 256 writes.  Preserve U holes and
   enforce dirty debt.  If a dense reference is run, label it separately.

6. **Evidence order.** CPU unit tests first, then a single-request real forward
   on one authorized GPU comparing native HF hidden/logits against the adapted
   path. Only after that should Q tiers, `Q=512`, multi-request packing, and
   timing be considered. No performance comparison is meaningful before the
   non-causal canvas and encoder/decoder contract match.
