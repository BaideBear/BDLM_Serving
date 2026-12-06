# DiffusionGemma: mixed-budget serving

Run on n164 H800 0 and 4, with the existing per-device `mixedq_h800_screen.sh` process/UUID checks and holder restoration. All raw measurements remain on n164 under `gx-erqw-20261123/runtime/mixedq-srt-1201`. Do not edit the archived LLaDA runner.

## Measurement contract

Compare SGLang native Gemma, Optimus IBS (scale the original 32-token block's budget tiers by 8), and Mixed-Q at maximum concurrent requests 2, 4, 8, 16, 32, 64. Target the archived **finite FIFO** measurement, not the earlier 32-wave window: 2,048 completed requests, `max(256, 2*BS)` separate warmup requests, seed 20261206, extension90, including refill and final queue drain. Keep each method's real model execution; do not label a different model, standalone attention measurement or fixed offline Q replay as native serving. All three arms must use identical Gemma tokenized input, caps and request seed schedule.

Report decoder M2T per physical decoder forward, committed non-special tokens per wall-clock second, and physical decoder Q divided by total request participations in decoder forwards. Separately report Q/F, actual occupancy, encoder calls, truncations and OOM. A nominal 64-slot limit is not evidence of a full 64-request wave.

Mixed-Q policy reference: `mixedq-llada-edge-r2-20261206` (base `f632bffd1e`), fixed-batch interpolation/extrapolation and the +10% headroom policy allowing zero immediate gain; keep model-specific legal actions and real state transitions. No row-map or other opt-in performance experiment is implicit.

**Four-arm Gemma completion criterion (2026-12-07).** Run 10%, then control (0%),
then 20%, then 30%, each at BS 2, 4, 8, 16, 32 and 64. Control disables the
upgrade pass; positive margins allow zero immediate gain. The only changed
parameter is the headroom arm/margin. All four use the same 256 warmup and
2,048 measured requests, 512-token cap, frozen response atlas and timing file.
Retain upgrades, zero-gain upgrades, extra physical rows, M2T/F, delivered
token/s and Q/participation. Do not reuse legacy drainfix rows or retry an
actual OOM for the same configuration. `margin_sweep.sh` runs the 24 cells;
`audit_speed.py --headroom-percent P` checks the setting in both phases.
The queue can share the same 24 cells across H800 0 and 4: use
`GEMMA_FROZEN_CODE=/path/to/sealed/tree bash margin_sweep.sh GPU [CELL_LIMIT]`
after the previous owner returns the card. The optional limit releases a helper
worker after that many cells. Each cell has a separate lock and completion
record; neither worker advances to the next margin until every earlier cell
is complete or has an observed OOM. An unsealed prior attempt stops the
queue for inspection. These completion records do not replace the FIFO audits.

From the local checkout, `bash experiments/gemma-serving/fetch_margin.sh 20 8`
audits this cell on n164 and retrieves its small summary and, if both cells
were measured, its matched 0% comparison. Reruns check existing receipts
byte-for-byte. An unfinished cell writes nothing. No request text, token
sequences, weights or trace logs are transferred.

### What qualifies as Optimus IBS

Use the original Optimus controller at `7343a37b2a69337caa452f17b59727dc6665f039`.
Only adapt the Gemma model interface and multiply the original chunk offer
by eight. Examples: `4/8/16/32` become `32/64/128/256`. These are not the
only outputs of the native elastic scheduler: it considers each integer
from 1 through 32. Preserve a decision of 17 as 136, including during drain.
There is no IBS 512 tier in this comparison. Use `optimus_budget_units.py`
with the original LLaDA speed baseline's two calibration files to preserve
its decisions, and load the scheduler source itself from the clean checkout.
This is a scaled LLaDA-calibrated controller, not a Gemma-calibrated latency
model. The row selector downstream of the budget must remain native.
The offers are not hard limits on physical rows. Do not add a budget policy,
fallback, token filter, or early EOS rule. The FIFO driver supplies the common
workload and records events; it is not a token selector.

**Prefill is not synonymous with encoder-only.** `optimus_prefill.py` built
fresh upstream `SchedulerSequenceDLLM` objects for all 90 distinct tokenized
texts on n164. True prompt lengths were 52–440. All 90 native prefill views
had a suffix of generation MASKs (4–248 positions) up to the next block
boundary. `get_prefill_dllm_mask()` distinguishes prompt and generated slots.
Only the real prompt is encoder input. Record any physical decoder call and
its observed generated MASK-to-token changes, even in a prefill dispatch;
count neither prompt tokens nor untouched alignment slots as generated tokens.
This source/fixture check does not establish numerical parity or GPU speed.
For timed serving, run the original Optimus scheduling and batching path.
Reproducing its decisions inside our SGLang runner is not an Optimus speed
baseline. A serial replay of the original controller is useful for checking
rows and transitions, but cannot supply throughput for a multi-request batch.

On n164, use `runtime/mixedq-srt-1201/optimus-native-source-7343a37-1204`
as the model adapter's source base. Both `sequence.py` and `unmasking.py`
there match `third_party/controls.json`. Do not base the adapter on
`optimus-t2t-ibs-7343a37-calibration-1204-v3`: it records the same upstream
commit but its `sequence.py` SHA starts with `8ca5da87`, and its
`t2t_confirmed` branch can override the block-completion decision. Before
timing, verify the files actually imported by the worker, not only those in
the intended source directory.

The historical Gemma reference is `bdlm_serving/runtime/diffusiongemma_optimus.py`
in IBS mode with `caps=()`. It loads the hash-locked Optimus `sequence.py` and
`unmasking.py`. For each request, `DelayedCacheState.fill_processing_buffers`
produces the ordered block-local positions. Feed all of `buf[:n]` to the
decoder (with the Gemma offsets); the original sparse unmasker and
`update_from_mask` determine acceptance and the next controller state.
Batch packing may translate addresses, but must preserve every request's row
sequence. Hashes for our own adapter files alone do not establish this.

Before publishing any new FIFO Optimus result, verify the original controller
sources and compare its ordered positions against the rows actually presented
to the decoder at all four offers, including cache refresh, partial windows
and block completion. Check acceptance and frontier updates with the same
logits. Previously generated FIFO pilots using `DynamicGemmaRequest`, and the
subsequent `CombinedRequest._execute_offer` path, are diagnostics only:
exclude both from baseline tables and plots. This exclusion is scoped to the
proxy runs, not the separately audited historical single-request results.

### Reproduce the Optimus worker construction check

For the integrated Gemma/Optimus BS2 smoke, `optimus_gemma_smoke_deploy.py`
packages the model bridge, native FIFO driver and controller hash checks in a
new release directory. On n164, run `optimus_gemma_smoke_bootstrap.py --mode
check --release <release> --report <deployment.json>` using the configured
native interpreter. This checks the real LMDeploy configuration and frozen
tokenized workload **without running a GPU forward**. For release v5 the
native scheduler offers 128 Gemma rows at BS2 (16 original rows times 8).
See `archive/gemma-serving-fifo/diagnostics/optimus-gemma-deployment-v5.json`.

`optimus_gemma_smoke_handoff.py` runs the separate two-request smoke after a
successful deployment check. It requires the configured holder interpreter,
an explicit GPU index and matching UUID, and a new run directory. A complete
handoff must verify the restarted holder. A smoke receipt is never a formal
timing result, even when both model requests finish.

For Gemma the worker sets LMDeploy's native `LMDEPLOY_SKIP_WARMUP=1`.
This skips the internal `make_dummy()` startup forwards: these synthetic
inputs have neither a sequence identity nor a request-local Gemma canvas.
Real requests still require native identities, and formal throughput still
requires the separate 256-request FIFO warmup followed by 2048 timed requests.

Set `OPTIMUS` to the clean Gemma adapter checkout, `CHECKPOINT` to the pinned
Gemma checkpoint, and `HF_DEPS` to the directory containing the matching
Transformers package. Use the native Optimus Python environment. The adapter
imports `packed_batch` as an LMDeploy sibling: on a **new adapter copy**, install
`experiments/gemma-serving/optimus_packed.py` as
`$OPTIMUS/engine/lmdeploy/pytorch/models/packed_batch.py`. No upstream controller
file needs to change. From this repository's root, run:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$HF_DEPS:$OPTIMUS/engine" \
  python experiments/gemma-serving/optimus_gemma_config_test.py \
  --checkpoint "$CHECKPOINT" --native-source "$OPTIMUS" \
  --adapter-file experiments/gemma-serving/optimus_diffusion_gemma_adapter.py
```

This constructs LMDeploy's `UniExecutor` and model worker using CPU/meta
tensors, and checks checkpoint headers against the model. It does **not**
transfer checkpoint weights, qualify the final packed serving bridge, or
measure GPU capacity or throughput. The compact receipt is
`archive/gemma-serving-fifo/diagnostics/optimus-native-worker-construction.json`.

## Profile and response evidence

- The P256 spread TimeDB and its exact retests contain no 64-request slice. Other historical n64 uniform forward probes are capacity/latency evidence only. Do not combine them with the TimeDB or use them as measured TPF.
- `profile.sh GPU BS ROW_LIMIT SHAPES LABEL` uses the existing state-restored spread sampler: model forward and sampler settlement inside the timed iteration, KV snapshot restore outside. Both physical row count and CUDA forward time are retained. Host-stored snapshots are not host-offloaded serving KV.
- Initial qualification command: `bash experiments/gemma-serving/profile.sh 0 64 2304 4 gm-fifo64-pilot-v1`. Record actual coverage and OOM separately. Four selected shapes are only a pilot; `--requests 64` is opt-in and does not expand the historical default grid.
- Inputs: `TIMEDB_SEED=20261203`, 64 train + 64 holdout, each exactly 256 tokens. The expanded manifests preserve every old prompt and sampler seed in the 32+32 manifest. Only train states build the initial time slice.
- **Do not resample single-request TPF at any BS.** Reuse the Gemma 180-question response index on n164 (`results/response-extension-20261201/index-180.json`, SHA-256 `a90ddb595f59dd41273b7bf6e970a576257b587fba385596f29d150c4b5dcb65`). All 540 indexed file hashes were verified; all recorded decision snapshots were settled, nonterminal, marked mother unchanged, and had exactly the four base probes plus 512 iff open-legal or tail-usable. Frozen90: 5,499 states / 22,224 probes / 228 Q512; extension90: 1,224 / 4,902 / 6. Archive verification did not invoke a model. Measure realized batch M2T during the normal FIFO run from existing counters, without counterfactual probes.
- **FIFO input authority:** n164 `fixed-batch-edge-r2-include-zero-n64-h4/b64/n64/1-tuned_decoder_moe/{environment,summary}.json`. Use exactly the registered extension90 corpus (`samples.json` SHA-256 `316dad3b6584e48322e4ae9dd78dd1f87b00ab6cfa03f0d622880da7a73a9818`). Replay the same ordered user texts at every BS: one `Random(20261206).shuffle` in original corpus order, cyclic, starting at ordinal zero separately for warmup and measurement. SHA-256 of the 90 task indices in compact JSON: `b9d2da03e78e0cde17df49f9c16d259adef2e2a250e740d8c9e0ac621747ed65`. All serving arms share the native Gemma template and token IDs, not LLaDA vocabulary IDs. Stop at model EOS or 512 generated tokens; do not pad or truncate the text to the TimeDB fixture's 256-token prompt. This 512 output cap is unrelated to the archived Gemma single-request response trajectory cap of 1024.
- Status: no verified finite-FIFO three-arm results yet; do not plot historical single-request TPF as serving TPF.

Before timing, run `python experiments/gemma-serving/qualify_inputs.py CORPUS CHECKPOINT REFERENCE`
using the registered `samples.json`, the local DiffusionGemma checkpoint, and the BS64
`environment.json` containing `prompt_order`. The native tokenizer and processor
must agree on every ID. The 90 ordered Gemma prompts span 52 to 440 tokens;
the compact JSON list of token-ID lists has SHA-256
`45eb744f247f15455a34d6d559f46d42479a663a010f8a10df3bba62bfe76b3f`.

`mixedq_quotes.py` constructs the online physical-row menus without executing a
decoder, advancing an RNG, or allocating a prospective tail sampler. After a wave,
compare the current head's accepted set with its pre-wave snapshot. A new tail
requires at least 80% new accepts among previously unaccepted positions; an
existing tail does not require another signal. Both routes require space in the
generation cap, no accepted head EOS, and a zero verification cursor. A promotion
clears the previous head's signal. For ordinary projections use the frozen
`ordinary_call`; on verification use the frozen `close_call` and zero expected
M2T. These are execution eligibility and accounting checks, not new TPF samples.
Run `PYTHONPATH=. python experiments/gemma-serving/test_mixedq_quotes.py` in the
pinned Gemma environment. The checks compare address tuples and sampling eligibility
with the actual frozen `step` up to its projection boundary; they do not measure speed.

Speed fixture parity on H800-4: `check_speed_replay.py` compared
`gemma-timedb-host-exact-retest-h4-1204-run/profile` against
`gm-sampling-parity-1206-h4/profile`, using
`gm-sampling-parity-h4-two-shapes-1206.jsonl`. Inputs, per-request offers
and actual Q, state IDs, visibility, transition hashes and forward counts
matched on all 13 repeats of both shapes. Median times below exclude warmup;
these are timing-fixture checks, not FIFO throughput results.

| BS32 case | Actual Q | Decoder forward old / replay (ms) | Whole iteration old / replay (ms) |
|---|---:|---:|---:|
| S-773 joint writeback | 4322 | 382.42 / 380.90 | 1038.48 / 1036.55 |
| S-698 head | 4357 | 382.83 / 382.44 | 1013.45 / 1040.22 |

### BS64 timing evidence (not FIFO throughput)

H800-0, P256, 200 selected shapes, nominal total-Q ceiling 4096:
`bash experiments/gemma-serving/profile.sh 0 64 4096 200 gm-bs64-timedb-spread-1206`.
Ten shapes completed all 3 warmups + 10 measured iterations (100 timed repeats).
Their actual total Q ranged from 2048 to 2154. Case S-010 (head, quoted 2160 Q)
and S-133 (joint writeback, quoted 2528 Q) ran out of memory before producing
a physical-Q receipt. The remaining 188 shapes were skipped by the profiler's
capacity guard, not individually run or observed OOMs. Do not transfer that
guard to a different serving implementation as a measured FIFO capacity.

| Actual total Q | 2048 | 2070 | 2080 | 2092 | 2102 | 2114 | 2125 | 2137 | 2148 | 2154 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Median whole iteration, ms | 1283.80 | 1291.96 | 1294.34 | 1270.96 | 1259.71 | 1250.78 | 1254.58 | 1250.08 | 1269.45 | 1292.84 |

On n164 these run files are under `gm-bs64-timedb-spread-1206-h0/profile`;
the SHA-256 of `raw_iterations.jsonl` is
`bdd485c0172c1ef54a69361251f8ea9d88c6cbffe2ad59ff8970a59ba44a5b24`.

### TimeDB input for the serving comparison

At fixed batch size, `tools/mixedq_timedb_spread.py` seeds the extrema and
uniform-offer anchors, then fills gaps in log2 physical query rows within
each execution phase. The ceiling is 200 shapes per batch size, not 200
linear intervals or 200 timed repeats. At BS64 the manifest has 133 head
and 67 joint-writeback candidates, covering 197 distinct planned physical
Q totals. The ten successful shapes above are all head shapes. There is no
measured BS64 joint-writeback time.

`timing_inputs.py ROOT OUTPUT` assembles the static P256 input from sealed
raw iterations on n164. It replaces 234 corrected cases by original run
and case ID. A sample is the median of ten timed whole-iteration records;
OOMs and skipped shapes are not timings. Accepted shape counts by batch:

| Batch | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shapes | 5 | 15 | 53 | 200 | 200 | 200 | 200 | 10 |

The serialized input SHA-256 is
`c3c1016e7abd43877606b583b85c45aa72ea4148a30ed93dac03ca3c301b3515`.
These counts are not finite-FIFO throughput results or a count of distinct
total-Q values after pooling phases.

### Validating serving measurements

On the cluster, `python -m experiments.gemma-serving.audit_speed METHOD BS RUN
CORPUS CHECKPOINT` reads a complete native (`METHOD=native`) or Mixed-Q
(`METHOD=mixedq`) run. It rebuilds the ordered tokenized requests, checks
warmup and measurement separately, replays FIFO admission/refill/drain from
the dispatch log, and reconciles request counters with physical decoder
counters. Only the measurement phase supplies the three reported ratios.
The command prints aggregates; raw token IDs stay on the cluster. It does
not accept Optimus proxy runs, qualification runs, partial runs or OOMs.

Use `python -m experiments.gemma-serving.plot_speed SUMMARIES.jsonl OUT` to
render audited summaries as three panels and a CSV. Supply a failure receipt
instead of zero metrics for observed OOM (see `archive/gemma-serving-fifo`).
By default the plot requires every method and concurrency; `--partial` marks
the figure as partial and leaves missing points blank. Never fill those points
from a sequential reference or an old single-request response curve.

On n164, `python -m experiments.gemma-serving.collect_margin ROOT CORPUS CHECKPOINT
--paired --pct 0 10 20 30 --bs 2 4 8 16 32 64` compares each measured candidate
to the measured 0% arm at the same BS. Unfinished and OOM cells have no paired
record. This is a post-run audit: it uses no GPU. It checks both measurement
hashes and the request manifest, compares full output token IDs by request ID,
and compares FIFO admission, active set and completion by dispatch ordinal.
After the first divergence the wave counters describe different trajectories,
not necessarily independent scheduler decisions. Token-ID disagreement is
not a task quality score.
