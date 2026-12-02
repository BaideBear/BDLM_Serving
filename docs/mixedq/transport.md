# Native SGLang transport for a frozen Mixed-Q step

Patch `0002` follows `0001` at SGLang `5c8bd8b51b53b9b39eb1edec582ee43b21002106`. It hands off a caller-selected LLaDA decoder step through `ScheduleBatch.get_model_worker_batch()` and `ForwardBatch.init_new()`. It does not introduce a scheduler policy or use native append allocation for sparse writes.

## Driver contract

Finish request filtering and merging first. For each physical decoder forward, construct a fresh, dedicated `ScheduleBatch` over the active SGLang `Req` objects and their already allocated request and token slots. The external frozen driver supplies every request's budget, selected absolute positions, write slots, resident read state, epoch, and one token ID per `(req_id, absolute_position)`. The transport does not infer tokens from `fill_ids`, pick a budget, advance the epoch, open a block, or allocate a slot.

```python
from functools import partial

from bdlm_serving.runtime.mixedq_srt import bind
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

step = schedule_batch.prepare_for_bdlm_mixedq(
    mixedq_receipt,
    tokens_by_req_id_and_position,
    bind=partial(bind, backend=selected_grouped_backend),
)
worker_batch = schedule_batch.get_model_worker_batch()
forward_batch = ForwardBatch.init_new(worker_batch, runner)
logits, used_graph = runner.forward(forward_batch)
```

The final call is for the external driver, which still owns frozen sampling, result scatter, write-debt bookkeeping and EOS. The stock `TpModelWorker.forward_batch_generation` rejects the transported payload before invoking its diffusion algorithm or sampler. Nothing automatically routes scheduler requests to the new path. The `0001` direct binder remains available for existing callers that do not opt into `0002`.

## Row identity and lifetime

- Receipt IDs must cover the final live request list exactly and uniquely. Receipt request order may differ: the planner is rebuilt in native scheduler order. Within each request, the exact selected row order is preserved. Grouped attention may reorder its own work via the existing plan permutations; it must return to request order for logits.
- Native `input_ids`, `out_cache_loc`, extend lengths and positions describe the same rows. `extend_start_loc` is the exclusive prefix sum of actual Q. `seq_lens` is the maximum read end per request; `extend_prefix_lens = seq_lens - actual_q` is SGLang bookkeeping, **not** the attention read range and not a selected-position formula. The patched branch bypasses both DLLM contiguous-block positions and generic append position generation. Missing input or adapter is an error, not a fallback. Untagged batches retain upstream position generation.
- Publish and consume each batch once. Filtering, merging, native prepare, result-copy and retraction of a frozen `ScheduleBatch` are rejected; rebuild from current requests and a fresh receipt. A descriptor cannot be replayed on a copy or different batch. Handoffs check exact request object, ID and pool row, along with selected token, physical write and native length tensors. Releasing/clearing request rows or preparing a newer step invalidates earlier leases even when the numeric indices are identical. Just before forwarding, the runner also checks that the installed adapter, actual positions and request-to-token mapping still agree with the receipt.
- This is synchronous, in-process eager transport. Keep SGLang request rows and KV pinned from receipt capture through forward completion, and do not concurrently mutate the same requests. A receipt made stale **before** preparation by reusing the same external request ID or mutating state without a changed observable identity cannot be authenticated from the receipt alone. The driver must use unique request IDs for live lifetimes and capture fresh state for each step. The checks read tensors and may synchronize; CPU tests do not certify timing overhead.

This path is limited to the existing LLaDA B32 receipt semantics and `0001` eager Triton adapter. It does not establish Gemma semantics, speculative/overlap execution, DP padding, pipeline transport, multimodal or encoder-decoder support. Unsupported configurations are not converted to the plain B32 route.

## H800 full-request check

The following two-prompt comparisons used the **legacy head-only smoke controller**,
not the sealed Request v1: MASK `.90`, no optional prefix, unpaid dirty rows
readable, different EOS handling. Its numbers are valid only for that controller.
See [the frozen five-tier experiment](#frozen-request-v1-five-tiers) for v1.

On n164/H800-4 the two-patch checkout loaded the actual LLaDA 2.1 checkpoint. Two real prompts shared a batch at Q8 and Q16. Every decoder wave went through a fresh `ScheduleBatch`, `ModelWorkerBatch`, `ForwardBatch.init_new`, and a single `ModelRunner.forward`. The external head-only driver handled prefill and sampling. Both requests reached EOS with zero outstanding KV debt and restored the allocator; all 20 layers were checked for writes to exactly the requested KV rows. Of 8 decoder waves, 2 had unequal actual Q in the same physical forward. This is not a public serving endpoint or a latency benchmark.

The same checkout and card ran a direct-binder control from fresh model/request/KV state. Exact JSON comparison of `prefill_waves`, `decoder_waves`, `requests`, and `tokenizer_sha256` found no difference. This covers selected positions, sampled positions, token changes, debt and retirement for both requests. It does not compare every logit. Independently, the [Transformers native request control](precision-baseline.md) returned identical tokens through EOS for these two prompts.

Reproduce with `MIXEDQ_ENTRY=tools.mixedq_request_smoke` on the guarded H800 runner, passing `transport direct` as the two labels. Both files and the per-run code hashes are in `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/request-transport-1796144368/`. Direct control SHA-256: `577979a70daaf43e2711bad03242ba12d03116c6dd22b4e78e20268ec7b28a3b`.

### Does a faster attention backend also finish these requests faster?

On 2026-12-02, H800-4, the same LLaDA model instance ran an audited cohort with SGLang Triton and one with FlashInfer Unified. Native Triton prefill did not change. The decoder backend changed in all 20 layers; the same external Request driver used real `ScheduleBatch` transport in both arms. Both completed both prompts with EOS. Prefill tokens, decoder positions, sampled token changes, physical Q, final token IDs and allocator reclaim matched across arms. Each answer also matched the independent Transformers `generate()` baseline including EOS and the input token IDs.

| Decoder backend | Median for the two requests | Min–max | Decoder waves | Sum of physical decoder Q |
|---|---:|---:|---:|---:|
| SGLang Triton | 166.78 ms | 166.07–169.16 ms | 8 | 88 |
| FlashInfer Unified | 163.89 ms | 162.91–166.10 ms | 8 | 88 |

After the two audits and one discarded warmup per backend, ten paired rounds alternated which backend ran first. Each cohort used fresh request state. The timed path did not poison or snapshot KV. It kept the same planning, transport, finite-logit checks, sampling and reclaim, synchronizing around the cohort. Every timed execution matched its own audited trajectory. Unified finished first in 10/10 pairs (median times differ by 2.89 ms, or 1.73% of Triton's time). This is a warm synchronous two-request measurement, not server latency, not a comparison with HF speed, and not evidence about all five budgets. Q8 contributed 60 physical rows and Q16 contributed 28; both requests were active in the first two waves.

Reproduce with guard label `transport-paired`. Raw receipt: `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/request-backends-h4-1796182105/transport-paired.json`, SHA-256 `79e3bbd348113ca287f6ff8c8e3c738e7ca9b04f1a03b048a0d642221e252716`.

## Frozen Request v1: five tiers

**Question.** Can the bound SGLang model run the original LLaDA Request's five
actual widths in one forward, and do two fast attention backends produce the
same decisions? On H800-4, the first answer was yes; the second was no.

`FrozenState` asks the original `CombinedRequest` for its next projection,
then passes the returned logits back to the same controller. The controller
still owns the `.85/.50` decisions, `p=1/8`, one-shot joint-block resampling,
promotion, clipping and EOS settlement. Prefill is one unpadded forward, with
queries grouped by physical B32. Decoder groups see only earlier/current blocks
and fresh or clean KV. No budget picker or FlowBlock mother-path gate is involved.

**Fixture.** Five independent copies of “List the integers from 1 to 50 in
increasing order.”, 32 prompt tokens, cap 96. Both grouped backends produced
the five actual widths `[4,8,16,32,64]` in waves 1–3. The Q64 request then
consumed 32 head + 32 tail rows with 64 vs 96 readable keys in wave 1. The
audits checked both K and V in all 20 layers; the allocator returned to its
initial counts. All five stopped at cap, not EOS. These are five configurations
of **one** prompt, not five test cases or a quality benchmark.

| Fixed Q | Transformers serial frozen F / physical Q | SGLang Triton F / physical Q | FlashInfer Unified F / physical Q |
|---:|---:|---:|---:|
| 4 | 50 / 195 | 50 / 195 | 50 / 195 |
| 8 | 29 / 200 | 29 / 200 | 29 / 200 |
| 16 | 18 / 222 | 19 / 238 | 17 / 213 |
| 32 | 10 / 259 | 8 / 247 | 12 / 339 |
| 64 | 9 / 515 | 6 / 352 | 58 / 2913 |

`F` is the number of real decoder forwards in which that request participated;
the prefill is excluded. Do not sum F down a column to count batch launches.
The physical batches had 50 and 58 decoder waves for Triton and Unified,
respectively. Separately, unmodified Transformers `generate()` used **11 model
forwards**, with input row counts `[64,64,64,64,64,64,64,96,96,128,128]`.
It is a single native control, not a different native baseline for each Q.

**Where the difference starts.** Q4 and Q8 matched the serial frozen edits
and output token IDs in both backends. At Q16 Triton matched the serial final
tokens despite a different first step; Unified matched native final tokens,
not the serial frozen output. At Q32 and Q64 neither backend matched the
serial final token IDs. The effect is not confined to whitespace: at Q64
Unified's tenth printed integer is 4, whereas native prints 10. The native
output itself hits the length cap after 26; this is not a scored enumeration
test. In the direct Triton-vs-Unified comparison the first **decoder** step
already differed at Q16/Q32/Q64 despite identical selected rows.

| Prefill → decoder | Q64 decoder F | Q64 physical Q |
|---|---:|---:|
| Triton → Triton | 6 | 352 |
| Unified → Triton | 13 | 679 |
| Triton → Unified | 14 | 737 |
| Unified → Unified | 58 | 2913 |

Changing either stage altered this trajectory. The crossover does not identify
a defective kernel, isolate MoE amplification, or measure matched-work
latency. It does rule out treating the old two-prompt speed result as a backend
selection for all requests.

**Reproduce.** The guarded SRT entry `tools.mixedq_request_smoke` accepts
`transport-v1`, `transport-v1-unified`, `transport-v1-tu`, `transport-v1-ut`.
HF entry `tools.mixedq_llada_hf_reference five` runs *unmodified* native
generate first, then installs the reference's rectangular mask for serial
frozen offers only. `compare-five --reference five.json --candidate
transport-v1.json --out comparison.json` checks matching prompt IDs and cap
and emits per-tier trace/output differences with both receipt hashes.

Raw files under `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/`:
`frozen-five-h4-1796184748/` (both diagonal arms),
`frozen-five-cross-h4-1796185078/` (crossovers),
`frozen-five-hf-h4-1796185257/five.json` (native and serial).
`frozen-five-hf-h4-1796184963/five.log` is the retained failed first attempt:
serial prefill lacked the reference mask adapter; it is not a scored run.

**Short endpoints and EOS.** After clipping the read endpoint to the frozen
request's actual `call.end`, both diagonal arms reproduced their own five-tier
traces and output IDs. `frozen-five-ends-h4-1796185397/transport-v1-edges.json`
also exercises two non-aligned prompts on H800-4. On the 34-token prompt, Q8
ran eight ordinary rows, then eight `paid_eos` rows (answer: Paris). On the
50-token prompt, Q64 ran 14 head + 32 tail rows, then paid EOS with the same
row counts (answer: down). Each request prefills once, drains its KV debt, and
matches the native HF output IDs including EOS. These two fixtures test
lifecycle edges; they are not a quality estimate. Receipt SHA256:
`cee556175fbc250a21247ebff6525adbd939c0f427e2a3883999f93dc11a6035`.
The pinned transport test suite passed all 11 cases, including a 2-key read
with a 1-key prefix. The related local regression suites passed 81 tests.

## FA2 controls on H800-4

In the earlier two-request Q8/Q16 smoke, FlashInfer FA2 and Unified agree on
audited prefill, decoder waves, and final request records. Ten interleaved pairs
give median cohort wall times of 165.740 ms and 164.749 ms respectively.
Unified finished first in 6 of 10 pairs.

The frozen five-tier path uses an identical 32-token counting prompt at each
of the five tiers and a 96-token generation cap. With FA2 for prefill and
decoder, all five requests reach the cap. The 66 physical decoder waves
include five fully populated, full-budget waves numbered 1, 2, 3, 4, and 8.
The per-request table counts appearances in those model waves and sums actual Q.
All allocator slots return to the pre-run count.

| Budget | Request forwards | Actual Q across forwards |
|---:|---:|---:|
| 4 | 51 | 196 |
| 8 | 29 | 200 |
| 16 | 17 | 213 |
| 32 | 13 | 344 |
| 64 | 66 | 3,169 |

For this Q64 prompt, the Triton, Unified, and frozen serial HF controls used
6/352, 58/2913, and 9/515 (F / actual Q). Backend comparisons on live trajectories
must account for these different amounts of work. This repeats one prompt
across budgets and provides no benchmark accuracy estimate.

Raw receipts in `llada-fa2-requests-h4-1796205202/`:
`transport-paired-fa2.json` SHA-256 `72e9436086f740c15ce8f75f6d7d5ed9ae22f6c249c7a596dacf4b5f2d74042b` and
`transport-v1-fa2.json` SHA-256 `39e139b9c586d65be8710c849b069634c0e9f4e190e06eea02cbfc65c02f2914`.

## CPU verification

Create a new checkout; the source checkout is only read. Use the pinned environment with its SGLang dependency overlay, not the active checkout in `PYTHONPATH`:

```bash
repo=/path/to/bdlm-mixedq
checkout=/path/to/new/transport-checkout
bash "$repo/integrations/sglang/prepare-upstream.sh" "$checkout" "$D/sglang-pinned"

CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SGLANG_USE_CPU_ENGINE=1 \
  PYTHONPATH="$repo:$checkout/python:$D/srt-overlay/python:$DEPS/lib/python3.12/site-packages" \
  "$D/venv/bin/python" "$repo/integrations/sglang/test_transport.py" -v

python3 "$repo/integrations/sglang/test_hook.py" "$checkout"
```

The transport suite imports the actual patched `Req`, `ReqToTokenPool`, `ScheduleBatch`, `ModelWorkerBatch` and `ForwardBatch` and uses real CPU Torch tensors. It substitutes a minimal runner, a single-rank world-size query and an attention binder that checks the CPU read map without executing attention. Cases include heterogeneous 3/5-row input with disjoint head/tail ranges, reversed receipt order, unsorted selected positions, the unchanged native B32 path, filtering, request-pool reuse, stale table/row mutation and an absent adapter. The hook suite is the existing extracted-definition control-flow check. Neither suite loads a checkpoint or proves a CUDA launch, BF16 logits, sampler equivalence, GPU timing or online scheduler integration.
