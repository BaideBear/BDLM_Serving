# Serving speed matrix: Gemma first, then SDAR B32

## Order and acceptance

1. Finish the [Gemma FIFO matrix](../gemma-serving/README.md) first. The six
   concurrency limits are 2, 4, 8, 16, 32, 64. Record actual OOMs without
   retries. Do not replace the archived 180-question response atlas. Missing
   TimeDB bins, capacity skips and OOMs are not zero-time measurements.
2. For SDAR, freeze the model, tokenizer, generation options, Mixed-Q policy
   revision and input manifest before any measurements. Use the exact text
   and ordering from the LLaDA BS64 speed workload, render it with SDAR's own
   chat template, then compare the tokenized workload **across all three SDAR
   arms**. Input hashes need not match those of a different tokenizer.
3. Qualify the three SDAR model execution paths. Confirm `SDARForCausalLM`
   actually runs on SGLang for the native baseline; a Transformers runner or
   an unrelated AR architecture is not a substitute. Optimus must use its
   original IBS selector, scheduler, batched forward, and acceptance pipeline.
   The native upstream checkout contains `pytorch/models/sdar.py` and
   `pytorch/configurations/sdar.py` under `engine/lmdeploy/`. File presence
   alone does not qualify a serving run. Check block promotion, EOS and actual
   Q rows against per-step traces. Do not add LLaDA-specific edit steps.
4. Collect an SDAR-specific TPF atlas: the original 90 items plus the frozen
   30 MBPP and 60 randomly selected MMLU extension items. Use the established
   B32 native, W2, and random legal single-block-budget paths. Probe the same
   restored state, count that forward's MASK-to-token transitions, and
   retain 2B only where the back block can open or is already open.
5. Collect the SDAR runtime database at fixed batch sizes, using the archived
   shape selection protocol (up to 200 points **per batch**, not 200 requests).
   Record physical Q, timed full forward/settlement and unsupported shapes
   explicitly. Include small active batches needed during FIFO drain.
6. Run the native SGLang, native Optimus, and archived-policy Mixed-Q FIFO
   measurements for maximum live requests 16, 32, 64, 128 and 256. Request
   budgets for Mixed-Q are 4/8/16/32 and conditional 64. Keep the same
   warmup/measurement split, seed, EOS/output cap and refill/drain timing
   protocol as the matched LLaDA run; archive the resolved values and hashes.
7. Report three distinct ratios for each completed measurement: observed M2T
   / physical decoder forwards; delivered nonspecial tokens / measured FIFO
   wall seconds; physical decoder Q / request participations in those forwards.
   Exclude warmup. Audit counters from source artifacts and publish aggregate
   tables, plots, code and hashes; keep raw traces on n164.

## SDAR configuration evidence

The n164 checkpoint is `models/SDAR-8B-Chat-b32` under the project root.
`config.json` identifies `SDARForCausalLM` (SHA-256
`41cd57f096e860c654353d7aa6f4e19285159879e30d0bb984c3434d803e2f74`).
`generation_config.json` specifies `do_sample=true`, temperature `0.6`,
top-k `20`, top-p `0.95`, and EOS `[151645,151643]`. Pin and test the resolved
EOS set, not just the single ID in `config.json`.

At Optimus `7343a37`, `scripts/run_offline_eval.py:344` passes
`dllm_confidence_threshold=0.9` to the engine. The script SHA-256 on n164 is
`c9edfa5e2c472e47fc58bdce5d0830355f75fe3d4e6a7e1f63e751d32725c9a6`.
This is direct evidence for the **Optimus confidence threshold**, not the
FlowBlock opening condition or a claim that the checkpoint recommends 0.9.
The checkpoint README's B4 greedy setting is for its SDAR-vs-Qwen table.
It does not override this experiment's B32.

The authors' `JetAstra/SDAR` README (blob
`ffdb8cd00d0777abd54db2227f16b118e82cbfef`) also sets the dynamic
threshold to `0.9` in its JetEngine and LMDeploy examples, including the
8B chat example. Those examples use B4; this corroborates the threshold
choice, not a B32-specific tuning result. Their reference `generate.py`
(blob `a24d2a824bf2b3e4469d6404acf0d5a0f256fb73`) computes acceptance
confidence using the sampled token's probability **after** temperature,
top-k and top-p. Record the actual score definition per arm: equal numeric
thresholds do not imply equal acceptance on different probability vectors.

### Frozen serving inputs

Run `python -m experiments.sdar-serving.qualify_inputs CORPUS CHECKPOINT
LLADA_BS64_ENVIRONMENT` before timing. On n164 the 90 ordered texts produced
50 to 438 SDAR input IDs per prompt. Their ordered token-ID list hashes to
`8ebfa62af96cd5551805b5f36dd02e49ace365f0178496128f84f529ebf32310`.
The operative special token is `<|MASK|>` (`151669`); `<MASK>` as written
in `added_tokens.json` encodes as three ordinary tokens with the actual
checkpoint tokenizer. Use `tokenizer.mask_token_id`, not the file's literal.
This check verifies serving **inputs** only; it does not run the model or
qualify any SDAR throughput/TPF result.

For the SGLang, Optimus and Mixed-Q **client admission** plans, run
`python -m experiments.sdar-serving.check_fifo_replay CORPUS CHECKPOINT LLADA_BS64_ENVIRONMENT`.
Both phases restart at the head of the same 90-text order. The 256 warmup
requests and the 2,048 timed requests have separate per-request seeds and
identities. The verifier compares `(rid, input_ids, seed, max_new_tokens)`
for every client and checks both phase hashes against the n164 preflight.
Use `fixed-batch-edge-r2-include-zero-n64-h4/b64/n64/1-tuned_decoder_moe/environment.json`
under the Mixed-Q runtime root for that reference. The n164 receipt
`sdar-three-clients-o7mYxd/three-clients.json` has SHA-256
`ee4cc88fc5dd487d61cbfcbcd0976176a20f1c4bf88cb70aabef4c3135207d52`.
It verifies all three input plans, not actual GPU dispatch or stopping.
Mixed-Q uses `mixedq_fifo.phase_plan` to create an `Admission`. Its `admit`
method preserves the request ID, input tokens, cap and RNG seed. It rounds
the KV capacity up to a full block but keeps the raw output cap at 512.
Mixed-Q now prefills the complete unpadded prompt and projects only valid
generated rows in its first and last decode blocks. The native SDAR reference
still prefills complete prefix blocks only. The TimeDB entry
requires exactly 32 prompt tokens. The serving loop must verify its paid
prefill rows and actual GPU dispatch against this input contract.
Native SGLang uses the argmax token's unfiltered softmax confidence; the
SDAR atlas uses sampled-token confidence after filtering. Label these
separately even when their numeric thresholds match.

### Mixed-Q policy for SDAR B32

The SGLang adapter uses `FrozenAtlasRequest`; the legacy `AtlasRequest` is
not interchangeable with it. The former calls the same `ordinary()` as
the frozen LLaDA request, with `p=1/8`. Dirty rows are paid first. Cold rows
do not take precedence over an earlier MASK. Optional clean right-edge
prefix rows get fresh KV but are not edited. On a sampling call Q32 covers
the valid head; a pure single-block drain pays only the debt. With a legal
Q64 both valid blocks are projected, with at most one weak fallback in the
earliest sampled block containing MASK. Natural threshold hits may write
both blocks. A contiguous head EOS stops sampling and all outstanding dirty
rows are settled. Projecting a row, sampling a MASK and delivering a token
are three separate events.

Regression witness (zero-based positions in a full block): 0..7 decoded,
8..31 MASK, 0..15 resident, no dirty rows, Q8. The frozen physical rows
are 7..14, the SDAR draw rows are 8..14. The old cold-first policy projected
16..23. Do not merge pre-alignment pilots into this configuration's TimeDB.

To inspect a live sweep, run `timedb_coverage.py PROFILE --points` on the
cluster. Use its small JSON output (not `raw_iterations.jsonl`) with
`python tools/mixedq_timedb_slices.py . report.html --model sdar --sdar-coverage snapshot.json`.
Each marker is one complete physical `(batch, actual Q, phase)` timing
coordinate. Missing batches and missing dual-block cases are unmeasured,
not zero latency. This report does not authorize online scheduler lookup.

The ordinary timing sweep starts from the first Q32 payment. A snapshot
without an open signal has no Q64 timing, not a zero timing. For a separate
joint-only diagnostic set `TIMEDB_SDAR_FIRST_OPEN=1` in the same H800 guard.
It advances the same registered input cohort with real, untimed Q32 payments
until at least one request is legally eligible for Q64. Only vectors including
an actual tail are timed; the gate counts and number of preparation steps go
in each receipt. If a request terminates first, that batch has no paired
anchor and is recorded as unavailable. Keep this cohort's hash, limits and
timings separate from the first-warm-head spread.

SDAR Optimus observes the inputs maker returned by the native engine factory.
The engine starts once, on the same event loop as warmup, measurement and
session release. The client supplies the frozen seed and output cap, both
generation EOS IDs, and SDAR's generation options. These settings do not
replace the native IBS controller or prove which options its sampler uses.
A missing per-forward or per-request M2T observation invalidates the result;
an observed zero is a valid measurement. The entry is still diagnostic:
qualify the *packed SDAR model rows* on GPU before reporting TPF or average
Q. In delayed-cache decode, upstream `StepContext` replaces `seq_length`
with `processing_q_lens` and gathers `input_ids` before model execution.
The earlier, pre-gather input length is not evidence for the physical Q.
`optimus_counters.py` checks the returned packed lengths, position order,
per-request ownership, and hidden-state row count. On prefill, generated
suffix rows count as decoder work and true prompt positions are reported
separately. On decode, even a prompt-position refresh counts as decoder work.
`python -m experiments.sdar-serving.check_optimus_rows` exercised the pinned
Optimus `ModelInputs.to_device`, position builder and native gather on n164
with GPUs hidden: two B32 input windows, packed positions `[2,6,9,32]`,
request Q counts `3+1` rather than `32+32`. This is a software check, not a
model forward or timed sample. The per-position GPU reads belong to
qualification; their wall time is not an uninstrumented speed measurement.

### Atlas inputs (separate from the serving FIFO)

Run `python -B -m experiments.sdar-serving.atlas_inputs ORIGINAL EXTENSION CHECKPOINT`
on the cluster. Use `runtime/t2t-native-1125/prefix90/samples.json` and
`runtime/response-extension-20261201/samples.json` in that order. This uses the
registered original 30/90 and extension manifests, checks both tokenization
paths, rejects duplicate inputs and checks the ordered 180-input digest.

The n164 CPU preflight found 30 GSM8K, 30 MATH-500, 30 HumanEval, 30 MBPP
and 60 MMLU inputs, spanning 31 to 438 prompt tokens. The ordered token-ID
digest is `78eb5cb4bb009f2fc188ed5386aa4bc6abe75d4aba1c0a769e60b1f06ee0a493`.
The cluster-side per-item receipt `sdar-atlas-inputs-1207-v1/entries.json`
under the Mixed-Q runtime directory hashes to
`197a6b2b540601c37fe93b954fe771c109ab29c5a5989e87648fe393b017afe4`.
It contains IDs, hashes, lengths and seeds, not prompts or answers. The
540 trajectories (180 inputs times three paths) are planned, not measured.

For the first GPU qualification, after Gemma has finished, run from the
staged repository with the holder's Python. `HOLDER_PY` is the registered
`dbo-v0112/venv/bin/python` (also the SDAR atlas interpreter). Use fresh
output directories and absolute paths:

```bash
"$HOLDER_PY" -m experiments.sdar-serving.gpu_handoff atlas \
  --gpu 0 --python "$HOLDER_PY" --run-dir "$FRESH_RUN" --execute -- \
  --original "$ORIGINAL90" --extension "$EXTENSION90" --checkpoint "$SDAR" \
  --flowblock-source "$FLOWBLOCK_CONTROLS" --indices 0
```

The guard acquires the same per-device lock as `gpu-hold`. Both the sampler
and the SDAR Optimus smoke require its inherited, already-locked descriptor
and verify the physical CUDA UUID on logical device zero. Qualify the three
paths on one input before scheduling the census. In `optimus` mode,
use the native Optimus interpreter and supply the frozen
corpus and reference; this entry only launches a smoke, never a formal FIFO
run. Guard restoration is not proof that a numerical qualification passed.

On n164, the committed sampler and exporter were staged from `f2a5ba7`
under `runtime/mixedq-srt-1201/sdar-atlas-f2a5ba7`. To repeat the
input-only preflight without holding a GPU:

```bash
cd /data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/sdar-atlas-f2a5ba7
PY=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "$PY" -B -m experiments.sdar-serving.atlas_sampler \
    --mode check --original ../../t2t-native-1125/prefix90/samples.json \
    --extension ../../response-extension-20261201/samples.json \
    --checkpoint ../../../models/SDAR-8B-Chat-b32
```

This preflight reproduced the ordered digest above with Torch 2.9.0+cu128
and Transformers 4.57.1; `../venv/bin/python` in this staging directory
does not supply Torch on its own. The three archived control files in
`/data1/project_data/gx-erqw-20261123/sources/flowblock-controls` match
`third_party/controls.json`; pass that directory via `--flowblock-source`
for stock W2 GPU qualification. A successful input check does not load
the weights or establish GPU numerical parity.

### Exporting measured M2T probes

Run these commands on the cluster after every sampling shard has completed:

```bash
index=$(python -m experiments.sdar-serving.atlas_export --out response-sdar.json shard-*/)
python -m bdlm_serving.runtime.mixedq_gain_table response-sdar.json gain-sdar.npz \
    --model sdar --index-sha256 "$index"
```

The export checks the frozen 180-input registry, requires one GPU trajectory
per input and path, and checks physical probe F/Q against the trajectory
summary. Native and uniform records pair scans with the pre-mother state;
stock W2 records pair scans with the post-mother state. An unscanned
bootstrap or terminal record is not a zero. Each retained outcome is the
probe's own physical M2T, not the mother's M2T or final token delivery.
The exported corpus includes both cohorts; the archived estimator fits only
`frozen90`. Keep the raw traces for replay; the compact file is for fitting,
not for reconstructing tokens. Export checks do not establish GPU numerical
parity with the reference model.

For the first GPU question, run
`python -m experiments.sdar-serving.atlas_replay SHARD --index 0` on n164.
This separately replays the raw mother and candidate writes from the frozen
prompt. It checks physical rows, per-layer projection counts, token hashes,
MASK transitions, M/U/D, padding and the first EOS or length cap. The W2
mother's virtual slots and terminal EOS writes are checked separately. A
pass checks token and position accounting, not KV tensor values or logits;
it does not qualify a one-question shard as a full atlas.

### TimeDB inputs (separate from the atlas and FIFO)

Run `python -m experiments.sdar-serving.timedb_inputs CHECKPOINT NEW_DIRECTORY`.
This uses the LLaDA profiler's prompt generator, length 32, cap 512, seed
20261203 and two independent pools of 256 prompts. Do not copy the LLaDA
input IDs: those start with BOS 156891, outside SDAR's 151936-token
vocabulary. The SDAR tokenizer has no BOS. The registered SDAR manifest
on n164 is `sdar-timedb-reg1207/inputs-v1/input_manifest.jsonl` under
the Mixed-Q runtime directory. CPU validation checks every row and its
digest, both split sizes, and the digest of the full manifest:
`cca1d4bf7e0305f91bcac4936d2b003d7b2d0bb291b25698967e34f2f66ee2ef`.
The 256 prompts per split supply cohorts; they are not 256 timing points.
Keep the limit at 200 measured shapes per batch size.

### Mixed-Q SGLang model plugin (not the native baseline)

`stage_mixedq_model.py UPSTREAM_SDAR_PY NEW_PARENT` creates a separate
external model package for the archived Mixed-Q SGLang checkout. It accepts
only the pinned SGLang 0.5.9 SDAR model file. Put `NEW_PARENT` on `PYTHONPATH`
and set `SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models` for this arm only.
It uses SGLang's eager per-head RMSNorm path and omits the newer communicator's
`is_next_layer_sparse=False` argument (all 36 SDAR layers are dense). The
weight loader, attention types, rotary embedding, dense MLP, and logits code
come from the pinned upstream model. Do not set this variable on a native
baseline run. Staging does not establish that model loading or forward works.

### SDAR TimeDB replay

Preview the batch grid without starting a GPU:

```bash
python -m tools.mixedq_timedb_profile sdar --suite spread --per-batch-case-limit 200 --preview
```

After the mixed-Q GPU smoke passes, use the same arguments without `--preview`,
adding `--input-manifest`, `--checkout`, `--checkpoint`, `--project-sources` and
`--out` through the H800 guard. Each cohort starts from its real prompt prefill
and one full Q32 denoising step. A Q64 quote is included only when this state
permits it. The profiler restores the first two blocks' KV, token/debt state,
and each request's sampler RNG outside the measured interval. It reports CUDA
time for one packed SGLang model forward and wall time for selection, forward
and settlement. Three warmup and ten measured repeats are required. The
14 batch sizes and 200-point ceiling are not claims of measured coverage.
## SDAR FIFO measurement boundary

`mixedq_fifo.MixedQBackend` uses the same finite FIFO and observed-wave
accounting as the native client. Use exactly 256 separate warmup requests
and 2,048 measured requests, including at BS256. The measured interval
contains admission, prompt prefill, planning, decoder forwards, release,
refill and final drain. One packed forward is one F, irrespective of how
many requests participated. Count Q from the rows actually forwarded;
count M2T from observed transitions and delivered tokens after removing
special IDs. A writeback can contribute F and Q without contributing M2T.
`test_mixedq_fifo.py` checks staggered EOS, refill and drain; it is a driver
contract test, not a GPU performance result.

Build the SDAR scheduling cost input on the cluster after both kinds of
profile are sealed:

```bash
python -m experiments.sdar-serving.policy_timing \
  /path/to/post-Q32/profile /path/to/first-observed-open/profile \
  --batches 16 32 64 128 256 --out /path/to/timing-sdar.json
```

The input is for the finite FIFO experiment and is not online service
qualification. The compiler uses the median of ten measured full-iteration
times after three warmups, keyed by active requests and physical total Q.
It checks the registered SDAR prompts, paid Q, number of forwards, state and
transition identity across repetitions. A successor observation must include a
real open-gate witness for each request offered Q64. A missing measurement is
not a zero cost. The digest printed by the compiler identifies the file for
`load_policy_time`. Use the same file across all headroom arms.

`python -m experiments.sdar-serving.mixedq_cli --help` lists the finite FIFO
entry arguments. Default `--mode check` checks the gain file (model, atlas
identity, five budget columns and file digest), the measured cost file
(digest, checkpoint and configured concurrency), the frozen prompt token IDs,
and the patched SGLang checkout, without starting GPU inference. In run mode
the child must inherit the authorized n164 GPU lease and the SDAR plugin.
Warmup and measurement use separate request IDs, KV leases and planner
history but share the loaded model and allocator. Keep the per-phase `.json.gz`
ledgers on the cluster; use the small `measurement-summary.json` for reporting.
A failed or OOM run is not a throughput observation.

For the guarded mixed-budget FIFO launcher, set `SDAR_ROOT`, `SDAR_RUNTIME`,
`SDAR_MIXEDQ_SOURCE`, and the approved `SDAR_TIMING`, `SDAR_GAINS` files.
Use the frozen `SDAR_TIMING_SHA256`, `SDAR_GAINS_SHA256` and
`SDAR_ATLAS_SHA256` values from the build receipts (the atlas hash is the
exported JSON byte digest, not the trajectory-index digest). Run
`bash experiments/sdar-serving/run_mixedq_fifo.sh check 0 16 10 NEW_ABSOLUTE_DIR`
for configuration and input validation without GPU acquisition. Use `run`
instead of `check` for the measured experiment. The same qualified inputs
must be used across the five batch sizes; the guard restores the holder.

For the upstream SGLang native baseline, `run_native_smoke.sh GPU NEW_RUN_DIR`
runs the first two measured requests to EOS or the output cap. It uses the
cluster paths `SDAR_ROOT`, `SDAR_RUNTIME`, and `SDAR_NATIVE_SOURCE`.
`audit_native_smoke` checks the physical GPU and holder restoration, excludes
warmup request IDs, and reconciles every physical forward and M2T event by
request against the archived report. Two requests sharing a forward count as
one batch F, not two. The smoke does not measure formal throughput.
With `GPU NEW_RUN_DIR PASSED_SMOKE_DIR BS` the same wrapper verifies the
smoke receipt before starting the formal 256/2048 FIFO in a fresh process.
`native_fifo_summary RUN BS` (via `python -m experiments.sdar-serving.native_fifo_summary`)
reconstructs the timed point directly from physical ledger events and both
request rosters. The native matrix continuation verifies each result before
starting the next concurrency. It does not combine warmup or prompt-only
forwards with decoder measurements.

### Two-path SDAR sampling checkpoint (2026-12-07)

| SGLang sampling path | Requests | Scanned states | Q64 offers | Physical probe forwards | Actual probe Q |
|---|---:|---:|---:|---:|---:|
| Native parent trajectory | 180 | 5,112 | 773 | 21,221 | 295,217 |
| Uniform-budget parent trajectory | 180 | 7,592 | 1,465 | 31,833 | 472,209 |

The cluster receipt `sdar-native-uniform-180-attribution-r1.json` lists the
360 individual files under `runtime/mixedq-srt-1201`. The request registry
digest is the same `78eb5cb4...0a493` specified above. The counts come from
scans in these files and the `probe_F`/`probe_Q` trajectory summaries;
they exclude the parent forwards. Attribution and coverage are verified;
this is not numerical replay qualification, a stock W2 result, or a
serving throughput measurement.

### Mixed-Q 10% FIFO after sampling

`run_h10_after_sampling.sh` is the n164 continuation for the buffered SDAR
comparison. Run it once with a new cluster output directory, `SDAR_ROOT`,
`SDAR_RUNTIME`, `SDAR_MIXEDQ_SOURCE`, and the live W2 and TimeDB controller
PIDs (`SDAR_W2_PID`, `SDAR_TIME_PID`). A controller exiting is not success:
the next stage verifies its manifest or handoff before consuming its files.
The time table requires single-block and legal two-block samples at all five
batch sizes on the same runtime. The staggered supplement for BS16 and BS256
uses the same `expandable_segments:True` allocator as the original profiles.

For the 360 native/uniform trajectories, pass the cluster attribution receipt
above to `atlas_export --attribution`. Its SHA-256 pins the file choices.
For the historical shard that failed at index 16, only its 14 fully completed
trajectories (indices 9–15) are listed; index 16 comes from its successful
replacement. SGLang files start with the bootstrap forward, not a synthetic
start record. Verify request identity, input length, final EOS or length cap,
and physical counters before merging. The 180 stock-W2 traces are separate
inputs; only the complete 540-trajectory atlas may produce a serving table.
After the inputs are sealed, the FIFO matrix runs BS16/64/256 on GPU0 and
BS32/128 on GPU4. Keep OOM receipts and do not retry them.
