# SGLang Mixed-Q P0 hook

This source map records the first opt-in attention hook and the subsequent queue adapters. The patches use the official [`sgl-project/sglang` checkout at `5c8bd8b51b53b9b39eb1edec582ee43b21002106`](https://github.com/sgl-project/sglang/tree/5c8bd8b51b53b9b39eb1edec582ee43b21002106). Both `HEAD` and the peeled `v0.5.6.post2` tag resolved to that SHA in the fresh clone. Line numbers below refer to the unpatched commit.

## Native execution path

| Stage | Pinned source | What the hook does not replace |
| --- | --- | --- |
| Admission and batching | [`managers/scheduler.py:980`, `:1649`, `:1728`, `:1877`, `:1968`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/managers/scheduler.py#L1649) | The scheduler admits requests from the waiting queue, creates a `ScheduleBatch`, prepares a prefill batch or continues the running decode batch, and `run_batch` calls the worker. |
| Batch preparation and handoff | [`managers/schedule_batch.py:1320`, `:1528`, `:1720`, `:1906`, `:2018`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/managers/schedule_batch.py#L1320) | `prepare_for_extend` flattens request suffixes in request order, sets per-request lengths, and allocates native KV locations. `get_model_worker_batch` packages those inputs as `ModelWorkerBatch`. `MIXED` is upstream chunked prefill combined with one-token decode rows; it is not this project's Mixed-Q mode. |
| Worker and forward inputs | [`managers/tp_worker.py:357`, `:369`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/managers/tp_worker.py#L357), [`model_executor/forward_batch_info.py:227`, `:388`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/model_executor/forward_batch_info.py#L388) | The TP worker calls `ForwardBatch.init_new` unless handed a `ForwardBatch` directly. It attaches the runner's pools and backend; extend positions are built from native lengths unless overridden, and native DLLM positions come from per-request block offsets and a configured block size. No stock producer attaches the new field. |
| Runner and backend selection | [`model_executor/model_runner.py:2051`, `:2577`, `:2668`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/model_executor/model_runner.py#L2577), [`layers/attention/attention_registry.py:87`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/layers/attention/attention_registry.py#L87) | The runner selects the backend (and may wrap it), chooses between full graph replay and normal forward dispatch, then the extend path may use piecewise replay instead of metadata init plus `model.forward`. The registered `triton` backend rejects encoder-decoder models and may select a different implementation for double sparsity. |
| Layer dispatch and Triton | [`layers/radix_attention.py:95`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/layers/radix_attention.py#L95), [`layers/attention/base_attn_backend.py:79`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/layers/attention/base_attn_backend.py#L79), [`layers/attention/triton_backend.py:229`, `:790`, `:861`, `:982`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/layers/attention/triton_backend.py#L790) | `RadixAttention` calls the backend, whose base dispatch separates idle/decode from extend. Native Triton extend computes query offsets (`qo_indptr`) from extend lengths and indexes cached prefixes via `kv_indptr`/`kv_indices`. It writes `out_cache_loc` when requested, then uses the two-stage kernel or the deterministic unified kernel, which combines prefix and extend indices. Ragged native extend does not encode arbitrary per-query resident KV visibility or selected-position overwrites by itself. |
| KV allocation, storage, and reclamation | [`mem_cache/common.py:321`, `:421`, `:466`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/mem_cache/common.py#L321), [`mem_cache/memory_pool.py:73`, `:522`, `:759`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/mem_cache/memory_pool.py#L73) | `ReqToTokenPool.req_to_token` maps request positions to token slots. `alloc_for_extend` allocates slots (including a paged branch) and writes the table. `MHATokenToKVPool.set_kv_buffer` stores layer K/V at given locations. Result processing and `release_kv_cache` manage upstream cache ownership; none of these calls implement Mixed-Q validity, epochs, retirement, or rollback. |
| Results | [`managers/scheduler.py:2110`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/managers/scheduler.py#L2110), [`managers/scheduler_output_processor_mixin.py:64`, `:284`, `:314`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/managers/scheduler_output_processor_mixin.py#L284) | Upstream routes results to decode, DLLM, or regular prefill processing. The hook changes neither result handling nor the row selection performed by the model's logits processor. |

## What the patch changes

- `forward_batch_info.py`: `ForwardBatch.bdlm_mixedq` defaults to `None`. An in-process caller attaches one `BdlmMixedQMetadata` object to the final `ForwardBatch` before execution. There is no request API, `ScheduleBatch` or `ModelWorkerBatch` propagation, or CLI flag. Non-speculative `EXTEND` and `DLLM_EXTEND` are the only accepted tagged modes.
- `model_runner.py`: `ModelRunner.forward` rejects a tagged batch unless it uses the runner's own direct `TritonAttnBackend`, with no MLP-sync padding or attention-TP input scattering. Tagged batches bypass full graph replay and piecewise CUDA graph replay; otherwise those paths can use static batches that do not carry the Python adapter. Direct use of graph runners or wrapped backends is outside the hook's contract.
- `triton_backend.py`: tagged `init_forward_metadata` clears any previous native metadata and skips construction of append-style KV indices. The caller must prepare the sidecar before the forward; this is not a sidecar initialization callback. `forward_extend` returns `forward_batch.bdlm_mixedq.run_triton_layer(q, k, v, layer, forward_batch, save_kv_cache)` before native output allocation, KV writes, or either kernel path. Non-`None` attention sinks are rejected because the callback has no sinks argument. Adapter errors propagate; there is no silent fallback.
- [`models/utils.py:31`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/models/utils.py#L31): tagged batches disable the shared fused RoPE/KV write helper. Without this guard, upstream LLaDA2 can write BF16 KV via `out_cache_loc` before reaching the hook. Untagged batches retain native initialization, caching, masks, kernels, and graph selection.

The adapter must return the same output layout, device, and dtype as the original layer expects, in input query-row order. It must honor `save_kv_cache` and use valid caller-owned pool slots, without assuming that native `out_cache_loc` describes Mixed-Q writes. It owns attention semantics for any tagged layer (for example, visibility, scale/cap, sliding window, and any cache sharing) and must reject layouts or options it cannot support. Selecting deterministic inference upstream does not make the callback deterministic. Constructing correct batch tensors and absolute positions, validating ownership/ranges/slots, and accounting for any model-side writes that do not use the shared helper remain caller responsibilities.

## Native DLLM and remaining adapters

- **LLaDA2:** [`dllm/config.py`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/dllm/config.py#L23) recognizes `LLaDA2MoeModelLM`, defaults to block size 32 (configurable), and selects a mask token. [`models/llada2.py:483`, `:517`, `:813`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/models/llada2.py#L483) routes attention through `RadixAttention` with `ENCODER_ONLY` attention type; [`dllm/algorithm/low_confidence.py:22`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/dllm/algorithm/low_confidence.py#L22) iterates over masked rows with a final forward. Neither is a port of this repository's [frozen budgeted request logic](../../bdlm_serving/methods/t2t/llada_budget_request.py). A producer still needs selected absolute positions, per-request budgets, state and sampler updates, paid writeback, and correct cache publication.
- **DiffusionGemma:** The pin lacks the DiffusionGemma model entry and DLLM configuration. The fourth patch registers the dedicated loader under the same worker process and enables the Gemma queue adapter under `BDLM_MIXEDQ_BACKEND=gemma`. Its actual attention route is specified by layer independently of the worker's `torch_native` bootstrap backend. [Service source and H800 verification](gemma-service.md).

Patch `0001` defines the hook. The companion [worker adapter](../../bdlm_serving/runtime/mixedq_srt.py) binds a [host plan](../../bdlm_serving/runtime/mixedq_plan.py) to the actual pool. Its H800 layer results and limitations are documented in the [screening report](README.md). The [ModelRunner smoke](model-smoke.md) tests the physical model call independently.

The opt-in third patch adds the [LLaDA queue adapter](../../bdlm_serving/runtime/mixedq_scheduler.py)
to SGLang's synchronous event loop. It consumes the native waiting queue and returns final results
through the native detokenizer. Requests carry one external `bdlm_q_budget` in custom sampling
parameters. The adapter admits requests with enough private-KV credit and packs their frozen
selected rows in the existing worker transport. The `BDLM_MIXEDQ_BACKEND` route is explicit.
The validated envelope is TP1 BF16 eager, page size one and final-only greedy text.
[H800 HTTP validation and workload](workload/README.md#把真实题面放进运行时).

## External budget vectors

The normal HTTP budget selects a fixed offer at admission. The optional
`BDLM_MIXEDQ_BUDGET_TRACE` loads a sealed test schedule at server startup. At each decoder
boundary, after prompt prefill and admission, the runtime aligns a `BudgetVector` to the
current wave and ready order. Each grant carries `(RID, state revision, Q)`. A stale,
missing, duplicate, or unsupported entry rejects the entire vector before the decoder
forward. The file-backed test mode reports the validation error and releases leases
through the existing error path. A successful wave advances the request revisions
and records the submitted Q and actual execution. No allocation rule chooses Q.

The JSON schema is `mixedq-budget-trace-v1`. Each entry of `requests` uses its HTTP RID
and supplies a `prefix` array indexed by committed decoder revision, plus an explicit
`after` tier for subsequent revisions. A registered 2B offer may use the inherited
head-only result only with the opt-in `permit_head_only_2b`. The physical planner and
budget-state trace retain both the nominal grant and the one-block result. Normal
fixed requests retain their existing behavior. [Wave input parser](../../bdlm_serving/runtime/mixedq_budget_input.py).

| Model | Reuse the frozen behavior | Cases that need a separate transition contract |
| --- | --- | --- |
| LLaDA | An immutable quote binds the offer to these selected rows and their later payment. Existing joint rounds populate the successor. A later head-only round can leave that successor allocated with its token versions and debt intact. Resume joint computation against the current head and successor identity. | Paid EOS can choose parked tail rows even below Q64. That quote exceeds the current head-only layout scope and is rejected before projection. A supplied legal Q64 settles those rows through the existing paid EOS path. |
| DiffusionGemma | The default service consumes a constant external vector at the original offer. It retains the same stop observer, sampler, private RNG, verification cursor and encoder epoch. | Use the explicitly selected dynamic contract below for a different offer. |

The LLaDA regression compares five constant vectors with the original path and tests a
paid Q64 joint call, a Q4 round in the same head, and Q64 resumption against the existing
controller. HTTP replay records the live group geometry and physical slots. The
DiffusionGemma regression compares constant vectors to fixed HTTP requests at each offer.
[Project acceptance §6.1–6.3](plan-2026-12-01.md#61-预算输入与执行回放).

### DiffusionGemma dynamic contract

Specify `"request_contract": "gemma-dynamic-v1"` at the root of the replay JSON.
The frozen service and fixed request entry points keep their original behavior.
Each decoder wave validates every external grant before launching any request
thread. A valid step uses the caller's exact tier. The runtime records the
requested Q, physical planning tier, actual Q, encoder epoch and visible rows.

- A single-canvas offer parks the successor in the same epoch. Its physical
  slots and sampler, random state, self-conditioning and dirty ledger remain
  attached to the request. The parked canvas contributes no query, read map,
  sampling step or write this round. A new Q512 resumes the same successor with
  two full expert groups when two canvases are legal.
- Head debt exceeding the grant yields an existing drain-only action. It pays
  at most Q rows and advances neither the sampler nor the verification cursor.
  The active read view omits the unpaid rows even though their slots remain
  allocated. The frozen planner's mandatory-write check continues to apply to
  every dirty row in its active receipt.
- At Q256, the existing processed-score observer runs only on eligible complete
  head sampling. Other budgets break its observation window. A latched stop
  continues through debt payment and verification. Verification keeps its
  initial minimum prefix for checking early EOS. With a parked successor,
  verification completes the head before it drops or promotes that successor.
- Q512 is rejected while the verification cursor is nonzero. After promotion
  the old physical canvas is invalid and the new encoder epoch starts with an
  empty bank. A Q below 256 is rejected on the first required rebuild. These
  checks precede sampling, opening or projection, and record the original grant.

[Dynamic state machine](../../bdlm_serving/runtime/mixedq_gemma_dynamic.py) ·
[Packed projection adapter](../../integrations/sglang/gemma_fixed.py).

In real HTTP replay, both FA2 and FA3 ran **512 → 32 → 512 → 64 → 128 → 256**
at the start of a switching request. The Q32 worked only on head debt and hid
224 head addresses. Resuming Q512 wrote the original head and successor slots
in the same encoder epoch. The Q64 and Q128 calls in these traces were also
drains, while Q256 returned to dense head sampling. The later request joined
38 and 33 mixed-offer waves, respectively. Both switching requests ended at EOS.

| Sliding route (full uses Triton) | Device | HTTP physical waves, all seven requests | Switching request decoder F / Q | Constant-offer equivalence against fixed |
| --- | --- | ---: | ---: | --- |
| FA2 | H800-0 | 478 | 41 / 19,424 | 5/5 |
| FA3 | H800-4 | 450 | 52 / 25,056 | 5/5 |

The constant pairs compare actual group traces, output IDs, stop reasons,
decoder F/Q and generation encoder F on each device and route. The change of
route can change the trajectory, so the two HTTP rows do not give a paired
speed comparison. A separate serial versus one-request rendezvous on H800-0
with FA2 produced identical steps and tokens through EOS, with real Q
`512,32,512,64,128,64` in both paths. The last three calls consume a
non-overlapping verification sequence across three external offers. That
reference uses a pretokenized chat template. The HTTP fixture supplies raw
text, so its stopping trajectory is reported separately.

The HTTP runs preceded the refinement that locks the early-EOS minimum to
the first verify grant. Both the paired serial test and the pinned state
tests include that refinement. The pinned tests also exercise parked
promotion with the same sampler, an empty new bank, and rejection of a
nonzero-cursor Q512 or underfunded new epoch. The switching HTTP requests
above finish in their initial epoch. A separate long prompt exercised parked
successor promotion and the new epoch on both H800 routes. Every serial and
rendezvous step and the final output IDs matched within each route.

| Sliding route | Decoder F / Q to cap 512 | Promotion step (zero-based) | Fresh epoch step |
| --- | ---: | ---: | ---: |
| FA2 on H800-0 | 14 / 3,872 | 8 | 9 |
| FA3 on H800-4 | 13 / 3,616 | 7 | 8 |

The first `512,32,512` offers opened, parked, and resumed the same successor.
Promotion paid encoder Q256. At the next step, Q128 was rejected with the bank,
sampler, and forward counter intact. A paid Q256 then imported the encoder
cache into epoch 2 with no visible prior canvas KV.
[Receipts, digests and comparative results](gemma-dynamic-v1.json).

Reproduce HTTP with `MIXEDQ_ENTRY=tools.mixedq_scheduler_smoke`,
`SCHEDULER_FAMILY=gemma` and the guard label `flashinfer_fa2:budget-dynamic`
or `sgl_fa3:budget-dynamic`. Reproduce the same-card serial comparison with
`MIXEDQ_ENTRY=integrations.sglang.gemma_runner_probe` and `dynamic-reference`
using `GEMMA_SLIDING_BACKEND=flashinfer_fa2 GEMMA_FULL_BACKEND=sglang_triton`.
Use `dynamic-promotion` for the long prompt and encoder epoch check.

### H800 replay evidence

| Model and route | Paired or changing offers | Observed execution |
| --- | --- | --- |
| LLaDA, H800-4, FA2 | HTTP Q64 → Q4 → Q64 within the same head | Actual Q was 42 → 4 → 42. The middle call read only the head. The two joint calls wrote the same successor slots. The asynchronously admitted second request shared three mixed-offer waves. The two requests reached EOS, with 25 and 4 logical decoder forwards in 25 physical waves. |
| LLaDA, H800-4, FA3 | Same HTTP changing offers | Actual Q was again 42 → 4 → 42. The two requests reached EOS, with 26 and 4 logical decoder forwards in 26 physical waves and three mixed-offer waves. |
| LLaDA, H800-4, FA3 | Five constant offers, fixed-arrival ModelRunner reference | All 179 waves, including 104 with successor computation, had identical logical receipts and output IDs. The audit checked physical writes and untouched KV in each of the 20 layers per execution. |
| DiffusionGemma, H800-0, FA2 sliding + Triton full | Five constant offers, serial HTTP, fixed vs. external | The five pairs matched output IDs, stop reason, decoder F/Q, encoder F, and every observed group. Q32/64/128/256/512 used 77/84/190/35/41 decoder forwards and 2,464/5,376/24,318/8,960/20,992 rows. Q128 reached cap 512 on both arms and used one generation encoder forward. The other four reached EOS. |

LLaDA HTTP measured 638 decoder Q on the switching request with FA2 and 671 with FA3.
These two routes execute different trajectories, so they are unsuitable for a matched speed
comparison. The two HTTP modes and the in-process audit recovered the allocator, and the device
holders were restored. The portable tests exercise stale revisions, invalid 2B, attempted low-Q
EOS settlement with tail debt, and rejection before row allocation. The full 90-case quality
regressions use the existing fixed-offer runs. The external replay above is a semantic smoke test.

With the normal checkpoint, checkout, device and runner variables set, run
`tools/mixedq_h800_screen.sh flashinfer_fa2:budget-external` with
`MIXEDQ_ENTRY=tools.mixedq_scheduler_smoke`. Use `SCHEDULER_FAMILY=gemma` and run
`flashinfer_fa2:budget-fixed flashinfer_fa2:budget-external` for the Gemma pair. For the
LLaDA constant audit, use `MIXEDQ_ENTRY=tools.mixedq_request_smoke` and `dynamic-fa3-vector`
with the frozen `WORKLOAD_CORPUS`.
[Compact evidence and source digests](external-vector.json).

## Reproduce and check

From the BDLM repository root, pass a new path outside the project checkout:

```bash
integrations/sglang/prepare-upstream.sh /path/to/new/sglang-p0
python3 integrations/sglang/test_hook.py /path/to/new/sglang-p0
```

The script clones the official tag, verifies the full SHA, creates the local `bdlm-mixedq-transport` branch at the pin, and checks and applies patches `0001` through `0004` as uncommitted changes. The CPU tests compile the patched source and use extracted upstream definitions with mocks. The H800 service links above cover real workers and GPU execution.
