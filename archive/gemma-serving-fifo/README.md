# DiffusionGemma: how much time should Mixed-Q spend on a larger Q budget?

This is a serving-speed comparison, not a new quality evaluation or a
reconstruction of the 180-question TPF atlas. The independent variable is the
allowed increase in **predicted round time**, not a percentage increase in Q.
At 0% the planner still chooses its base budgets; only the additional upgrades
are disabled. The positive-margin arms may upgrade requests with zero predicted
immediate gain.

The four sweeps ran in order: 10%, 0%, 20%, 30%. For each cell, the FIFO
workload uses the same ordered input texts, seed `20261206`, EOS stopping and
512-token output cap. There are 256 real warmup requests before 2,048 timed
requests. The batch dimension is the maximum number of active requests; the
final drain is included. Output length and the number of decoder forwards are
outcomes, not fixed inputs.

## Measured throughput

Delivered nonspecial tokens per wall-clock second. Bold marks the highest
**measured Mixed-Q** value in each row, not a statistically established winner.

| Maximum active requests | Mixed-Q 0% | Mixed-Q 10% | Mixed-Q 20% | Mixed-Q 30% | SGLang native |
|---:|---:|---:|---:|---:|---:|
| 2 | 53.60 | 53.43 | 53.92 | **63.38** | 92.03 |
| 4 | 65.05 | 64.83 | 73.02 | **77.99** | 99.22 |
| 8 | 74.95 | 75.96 | 78.21 | **84.80** | 99.68 |
| 16 | 80.86 | 80.76 | **90.82** | 87.60 | 99.36 |
| 32 | 80.87 | 83.41 | 90.48 | **92.33** | 98.75 |
| 64 | OOM (timed) | OOM (warmup) | OOM (warmup) | OOM (warmup) | OOM (warmup) |

All 24 Mixed-Q cells have terminal receipts: 20 complete measurements and
four serving OOMs. In the BS64 30% run the float32 logits allocation requested
5.71 GiB with 5.00 GiB free. No shortened run or inferred throughput is
substituted for an OOM.

Increasing the margin is not uniformly beneficial. At BS2 the 10% policy
did not grant a single upgrade. At BS16, increasing the margin from 20% to
30% raised M2T per forward from 380.58 to 438.32, but delivered throughput
fell from 90.82 to 87.60. Check both the numerator and denominator before
interpreting a change: [paired metrics versus 0%](figures/versus-zero-margin.csv).

## Reading the evidence

Native Optimus BS2 integration check (`gm-optimus-native-bs2-smoke-v7l`,
n164, not a timing result): the first request has a 122-token prompt. On
decode the native controller sends positions 0 through 255; the adapter
expected positions 122 through 377. The native history lengths were `[0,0]`
and the two physical Q lengths `[256,179]`. Prompt rows and new canvas rows
share the first native physical block. The adapter rejected it; the first
unmask observation also fell before its canvas origin. The probe recorded
one completed decoder call, but not a complete request or valid M2T count.
Do not count the missing transitions as zeros, drop native-selected prompt
rows, or change the workload to align prompt lengths.

The subsequent `gm-optimus-native-bs2-smoke-v7n` check passed on n164 H800
GPU 0: two native requests, 17 physical decoder forwards, packed BS2
verified, holder restored. Release manifest SHA-256:
`d064acf15692f5d52d769760c1cf9f7cb175592ff4bbfc45af2040827ff9791a`.
The model adapter handles mixed prompt/generation rows in the first physical
block and returns logits at the original controller's `processing_mask_row_indices`.
The model's own self-conditioning still observes the physical decoder rows.
This is an integration check, **not** a formal FIFO speed measurement and
not evidence of bounded memory use over 2,304 requests.

The `v7o` BS2 formal run was interrupted in warmup: the Gemma adapter
redrew noise for unselected MASK rows. In native sparse IBS, the returned
mask spans the full physical block, but `processing_mask_dense_offsets`
identifies the rows actually sampled. Updating noise on all unresolved rows
changes future model inputs and consumes extra RNG draws. Do not include
this run in the curves or classify it as OOM. The `v7p` adapter consumes the
engine's offsets directly. The paired-request test checks both the resulting
canvas and RNG state against an explicit selected-row update.

`v7p` subsequently finished all 256 warmup and 2,048 measured BS2 clients,
but is **not a valid speed result**. The low-level client did not supply the
checkpoint's generation EOS IDs `[1,106,50]`. All measured streams reached
512 raw IDs; 2,039 continued past an EOS (255 of 256 in warmup). Filtering
special IDs at delivery cannot undo those model calls. Independently, 98.47%
of measured wall time had two clients in flight, whereas only 1,538 of
33,331 physical decoder forwards contained two requests. The strict physical
occupancy check rejected wave 9 with 2,046 clients still queued. Do not
publish this arm by relaxing the occupancy check. n164 raw result SHA-256:
`60adfedb90d12609a83ef5661c964291790b81e9680ea393154793e3c1e013a1`.

**Gemma EOS qualification, 2026-12-07, n164 H800 GPU 0.** Supplying
the checkpoint stop IDs alone (`v7q`) did not fix the first block.
`gm-optimus-native-bs2-smoke-v7r/stop-observation.json` shows that native
stopping received `[1,50,106]` but ignored offsets below 256 in the first
block (history 0). The first frozen request produced EOS 106 at raw output
index 5 and 129 trailing IDs. The Gemma adapter now supplies the frozen
unpadded prompt length as `output_start_pos` of the native stopping criteria;
the input IDs, seed, selection and unmask policy are unchanged. The client
rejects post-EOS output rather than truncating it. In
`gm-optimus-native-bs2-smoke-v7s` both streams finished at the first EOS 106:
6 and 79 raw IDs, 3 and 76 delivered non-special IDs. The sealed H800 smoke
recorded 8 physical forwards and restored the holder. Release SHA-256:
`b260a7ed0ecf90b9a88ac3575854573e7a9f79a1fbfcf37fd5b07c3ea01b0cf9`.
This checks first-block stopping on two inputs, not rolling FIFO occupancy,
EOS versus length-cap precedence, or the six formal throughput cells.

**Rolling refill qualification (8 frozen requests, BS2, not timed for
comparison).** n164 `gm-optimus-native-bs2-smoke-v7t` finished all eight at
their first EOS (raw lengths 6, 79, 6, 224, 6, 74, 6, 6). With six requests
initially in reserve, the native ledger reported:

| At native input creation | Decoder forwards with 1 participant | With 2 |
|---|---:|---:|
| Client queue still had requests | 30 | 1 |
| No requests left in client queue | 2 | 0 |

Two clients were in flight for 99.27% of the smoke phase wall clock, using
each request's actual arrival and finish timestamps. The sole BS2 forward
was initial prefill. Thus underfill was not confined to drain. The native
async loop prefetches before consuming its current output; BS2's native
decode prefetch threshold is zero ready requests (the check is `> 0`).
This is consistent with the physical underfill; no prefetch rule was changed.
Run `collect_optimus.refill_diagnostic(smoke["phase"])` on the raw ledger.
The smoke ledger SHA-256 is
`0f8152b75c4cfc8a76ebe1a0cab6ed0dbbf29e876d85d462fd3f654fee7ce472`.
The guard restored GPU 0. No speed cell was promoted.

**Acceptance discrepancy:** `audit_speed.audit_phase` for native SGLang
and Mixed-Q checks client dispatch refill, decoder occupancy never above
the limit, and at least one physical forward at the target. The Optimus
`fifo_contract._validate_occupancy` additionally rejects *any* partial
physical decoder forward while the client queue is nonempty. These are not
equivalent tests. Preserve this distinction when comparing maximum-request
concurrency; keep physical occupancy separately visible.

**Formal maximum-live-request protocol (v7v).** Leave the native IBS
scheduler intact. Record the client admissions, completions, active count
and pending count at every asynchronous refill. Replay those events against
the frozen order: fill every vacancy before waiting, never exceed the cap,
and drain every request. Report the physical width histogram independently;
include all decoder forwards in TPF even if the native scheduler splits a
backlogged batch. Keep the old physical-full validator as a separate mode.
Neither EOS-invalid runs nor diagnostic smoke runs are speed results.
The final code qualified on eight frozen requests on GPU 4. The formal jobs
use 256 warmup and 2,048 distinct request IDs per cell (repeated frozen
texts), EOS or 512 raw tokens, same seed protocol across methods.

Under the n164 Mixed-Q runtime directory, `gm-optimus-live-v7v-1207` has
release digest `ee122d7fcec30f640bc61dbda0e14bf7089ca493a0b5f9f9d649d7b24c86826f`.
Smoke `gm-optimus-native-bs2-smoke-v7v/smoke-receipt.json` has digest
`d6e283a8abdd1195772ed5238558452152e511b938d664dded03aa693efbc103`.
Launch `bash experiments/gemma-serving/optimus_formal_shard.sh RELEASE
SMOKE_RECEIPT NEW_RUN_ROOT GPU EXPECTED_UUID` once per card. The recorded
run roots are `gm-optimus-fifo-v7v-gpu0` (2, 8, 32) and
`gm-optimus-fifo-v7v-gpu4` (4, 16, 64). Each shard stops on an error.
Queue membership does not certify a completed cell.

**EOS regressions and retest (v7w).** Neither v7v shard passed warmup.
At BS2 request `gemma-fifo-warm-00019` produced EOS 106 at zero-based
index 5 followed by 153 raw tokens. At BS4 `gemma-fifo-warm-00014`
produced EOS 1 at index 489 followed by 22 raw tokens (512 total).
These were errors, not OOMs. No measurement was started. The upstream
DLLM stop checker prefers a length stop when both conditions hold; this
explains how the BS4 symptom can occur, but is not proof of the BS2 cause.
The v7w Gemma adapter checks the new-token suffix of every fully unmasked
block before native sequence publication. It passes the earlier inclusive
stop position to the native sequence update, without changing IBS selection,
acceptance, batching or the client's raw output. The phase audit still rejects
any trailing output. Release `gm-optimus-live-v7w-1207` has manifest SHA-256
`a192a63b344976bceb681b3624e686b4b2613ecb67fd5133164558e03b1e6fe6`.
The GPU 4 smoke passed (`gm-optimus-native-bs2-smoke-v7w`, receipt SHA-256
`e88d0b1d42d5738a2954c96496e5515a4db6265f18ac398b2cb6490ae23ac35a`).
Formal shard roots: `gm-optimus-fifo-v7w-gpu0` and `gm-optimus-fifo-v7w-gpu4`.
The first audited measurements are BS2 (TPF 34.67, 76.79 delivered token/s,
mean Q 125.94) and BS4 (49.00, 90.06, 125.15). At BS4, 92 of 7,423
physical decoder forwards had four participants; the mean was 1.50.
Maximum live requests is not the per-forward physical width. Both metrics
include drain; TPF counts M2T, not final delivered output. See
`optimus-bs{2,4}.jsonl` for the independent reconstruction and wall times.

The same release completed BS8 and BS16. The table compares the highest
measured Mixed-Q throughput at each concurrency with native IBS and SGLang.
All runs used the same 2,048 measured requests and include the final drain.

| Max requests | Method | M2T per physical forward | Delivered token/s | Q per participation |
|---:|---|---:|---:|---:|
| 8 | Optimus IBS | 55.80 | 99.42 | 125.37 |
| 8 | Mixed-Q 30% | 219.22 | 84.80 | 110.53 |
| 8 | SGLang native | 574.12 | 99.68 | 256.00 |
| 16 | Optimus IBS | 56.66 | 95.26 | 124.82 |
| 16 | Mixed-Q 20% | 380.58 | 90.82 | 92.76 |
| 16 | SGLang native | 1136.00 | 99.36 | 256.00 |

For Optimus BS8, there were 10,980 request participations in 6,528 decoder
forwards (mean width 1.68). At BS16 the counts were 11,450 and 6,393 (1.79).
Neither result implies a fully packed decoder. BS64 stopped **before GPU
launch**: estimated reservation 107,267,703,512 bytes versus 85,899,345,920
allowed. This is not a measured OOM and supplies no throughput point.

At BS32 the original Optimus run completed both request phases but its
summary rejected a peak physical decoder width of 22. An [independent audit
of that sealed run](diagnostics/optimus-bs32-v7w-max-live.md) verified peak
**client** concurrency of 32, 256 warmups and 2,048 timed requests. The
point in the figure is **60.42 TPF, 99.24 delivered tokens/s, 122.41 actual
Q per participation**. The original failed guard is unchanged. At BS64 the
[preflight receipt](optimus-bs64-capacity.json) has no TPF or speed value.
Rebuild the complete status matrix and figure with
`python -m experiments.gemma-serving.plot_speed archive/gemma-serving-fifo archive/gemma-serving-fifo/figures`.

Input audit with the frozen FIFO contract and checkpoint tokenizer: prompt
lengths are 52 to 440 tokens in both phases. No prompt is an exact multiple
of the 256-token physical block. The warmup contains 24 of 256 requests
longer than one block, and measurement contains 184 of 2,048. These are
request counts, including repetitions, not distinct prompt counts.

- [Three-metric comparison](figures/serving.png) and [full matrix](figures/matrix.csv):
  TPF counts M2T per physical decoder forward across the batch. Mean Q is
  physical decoder Q divided by request participations, not by the nominal
  batch size. Neither measure is delivered tokens per second.
- [Upgrade counts](figures/headroom.csv) record how many requests were
  upgraded, including those with zero predicted immediate gain.
- `mixedq-h<P>-bs<B>.jsonl` is a verified per-cell receipt, including
  the stage and error digest for an observed OOM. A missing cell is never
  interpreted as OOM. [Paired diagnostics](diagnostics/) compare the same
  ordered inputs against 0%, without assuming identical generated tokens.
- [Runner, auditor and plot scripts](../../experiments/gemma-serving/).
  The aggregate figure only draws methods with measured cells; a missing
  Optimus row is not an estimate of Optimus performance.
