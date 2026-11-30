# Gemma Q128: same-H0 fixed endpoints

Reuse the historical Optimus `ibs_cap_128` at
`/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1`.
The hash-pinned handoff dispatched `gemma 0`, the launcher restricted CUDA
to `GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb`, and the logs show the H0
handoff, 90 `ibs_cap_128` completion lines and verified finish. The
standalone candidate at
`/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.q128.oWm7WLQl`
sealed all 90 cases on the same UUID. Neither endpoint was rerun.

The CPU reducer matched all frozen IDs, seeds and candidate input tensor
hashes, using the IBS launcher's exact pinned snapshot and tokenization
recipe. The IBS run did not save full input tensors or hash them live;
matching was reconstructed from that recipe and checked against its
observed prefill widths. IBS outputs were rescored using the same scorer
bytes and Math Verify 0.8.0; original scores and bills matched 90/90.
The IBS trace validates an offer of 128 on every decoder call, including
actual positions, dirty payment, re-encode boundaries and first EOS. The
cap cut 129 proposed rows to 128 in 47 calls on 42 cases. Both endpoints
ended at EOS on every request.

| Cohort | Candidate / IBS correct | Gain / loss | Delta N | Delta F | Delta decoder Q |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 90 | 82 / 79 | 7 / 4 | +1,073 | +559 | +65,087 |
| Original 30 | 26 / 25 | 3 / 2 | +139 | +135 | +18,221 |
| New 60 | 56 / 54 | 4 / 2 | +934 | +424 | +46,866 |

Deltas and quality flips are candidate minus IBS. All-90 macro TPF is
12.8716 vs 16.4082, and pooled decoder TE is 11.6016% vs 14.6899%.
`F` includes real generation re-encodes and excludes prompt prefill.
There were 81 re-encodes for the candidate and 78 for IBS, each 256 rows.
This is an endpoint comparison, not a single-factor attribution or a
replacement for the Q128 candidate's original published score.

Reproduce on n164 using the staged CPU reducer:

```bash
base=/data1/project_data/gx-erqw-20261123
rt=$base/runtime
ref=$base/results/gemma-combined-sparse-h0.q128.oWm7WLQl/source
audit=$base/results/gemma-h0-ibs-q128-audit.930J78bw
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 \
PYTHONPATH="$ref:$rt/diffusiongemma-native-20261125/deps:$rt/fixed-baseline-deps" \
"$rt/venv/bin/python" -Bu "$audit/gemma_h0_ibs_q128.py" /path/to/new-compact.json
```

The compact SHA-256 is `eb97dee24b774788417b091059e1c8f3a5f988dccd7e773c2cbac6487137e4c1`.
It contains the 90 paired bills, correctness and evidence hashes, not
tokens, answers or raw logs.

## Why the fixed candidate has lower TPF

Fixed minus IBS, measured on the same H0. For each request, split the
observed difference in `N/F` symmetrically. The length term is
`(N_v - N_i) * (1/F_v + 1/F_i) / 2`. The other two terms are the
decoder and encoder forward-count differences multiplied by
`-(N_v + N_i) / (2 * F_v * F_i)`, respectively. The three terms sum
exactly to the observed difference before taking the 90-request mean.
These are accounting terms, not effects of interventions.

| Group | Cases | Length term | Decoder-call term | Encoder-call term | Net TPF | V1 faster / slower by TPF | Quality gains / losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 90 | +0.593 | -4.105 | -0.025 | -3.537 | 12 / 78 | 7 / 4 |
| GSM8K | 30 | +0.519 | -3.667 | 0.000 | -3.149 | 7 / 23 | 0 / 1 |
| MATH500 | 30 | +0.445 | -3.053 | -0.018 | -2.626 | 3 / 27 | 3 / 0 |
| HumanEval | 30 | +0.815 | -5.593 | -0.056 | -4.835 | 2 / 28 | 4 / 3 |

The extra delivered length partially *offsets* the forward penalty.
Of the 559 additional generation forwards, 556 are decoder calls and
3 are encoder calls. The original 30 and new 60 both have a positive
length term and a negative decoder-call term. The drop is not just a
few net-wrong answers: among the 10 pairs with the same delivered `N`,
all ten took more forwards with v1. Three produced exactly the same
output IDs (including EOS): indices 1, 75 and 82. These three alone
used 11 extra forwards with no difference in grade or delivered token
count. The other seven produced different sequences of the same
non-special length and used 32 extra forwards. These small groups are
sanity checks, not estimates for the other 80 pairs.

The candidate Q128 run kept a physical trace hash, not the raw
per-forward sampler/verification frames in each case receipt. Those
receipts cannot tell us which extra decoder calls are safe to remove.
In particular, do not attribute the entire -4.105 to EOS or writeback.
The verified [Q64 phase counts](gemma_h0_ibs_q64_compact.json) are
evidence about a different budget.

[Machine-readable results](fixed_request_v1_results/gemma-q128-ibs-tpf-gap.json)
and [reducer](../../../../tools/gemma_q128_tpf_gap.py). Run
`python3 -B tools/gemma_q128_tpf_gap.py` on n164. It verifies the
published pair receipt plus all 180 case hashes, compares output ID
digests, and exports only counts and indices. No new inference.

## Physical phase replay

The frozen standalone runner can [replay Q128 on H0](gemma_q128_phase_replay.py)
with the `q128-phase-replay` launcher mode. The identical passive hooks run
as in the original qualification. After a request ends, its receipt must
match every field of the original, including the full physical frame hash.
Only then does the observer record role counts. IBS is not rerun: each of
its sealed 90 traces records the selected rows and admissions on every call.
Both sides exclude prompt prefill and count generation encoders separately.

Decoder calls belong to exactly one class. **Sample** means at least one
position went through the selection/sampling logic, possibly in the same
call as some mandatory writes. **Payment only** means every projected row
paid outstanding debt and no position was sampled or explicitly verified.
**Other no-sample** includes unsampled projections that are not exclusively
debts. Verification of the ordered contiguous prefix is subdivided into
calls with and without a debt payment. A row can be both paid and verified
but a forward is never counted twice. IBS inspects finished tokens for EOS;
it does not make a separate decoder call to verify a prefix using new
logits. A difference in these counts is not the effect of dropping a class.

All 90 replayed physical hashes, outputs, scores and bills matched the
original. Fixed v1 still scored 82/90, TPF 12.872, TE 11.60%, versus
79/90, 16.408 and 14.69% for IBS. This is the same evaluation, not a
second independent set of 90 observations.

| Decoder role | Fixed F | IBS F | Fixed minus IBS F | Fixed Q | IBS Q | Contribution to macro TPF gap |
|---|---:|---:|---:|---:|---:|---:|
| Sample, including mixed payment | 1,790 | 1,804 | -14 | 189,349 | 200,497 | -0.164 |
| Payment only | 359 | 73 | +286 | 45,952 | 4,644 | -2.089 |
| Other no-sample | 0 | 100 | -100 | 0 | 4,622 | +0.808 |
| Verify with payment | 168 | 0 | +168 | 21,504 | 0 | -1.208 |
| Verify without payment | 216 | 0 | +216 | 18,045 | 0 | -1.451 |
| All decoder calls | 2,533 | 1,977 | **+556** | 274,850 | 209,763 | **-4.105** |

The forward contribution is computed **within each request**, so its sign
need not be the opposite of the pooled call-count difference. Decoder,
encoder (-0.025) and delivered length (+0.593) reconcile to -3.537 TPF
before rounding. Both original30 and new60 show the same principal costs:
pure payment (-2.079 / -2.094 TPF), and ordered verification including
fused calls (-2.637 / -2.669 TPF).

All 359 pure-payment calls used **128/128** rows for debt. There are no
spare slots in those calls for new MASK rows under a strict 128 offer.
168 calls already combine verification with debt payment. A follow-on
design would have to change how debt accumulates or which already-paid
rows can do useful work, or prove earlier logits valid for final verification.
Counting verification calls alone is not a license to delete them.

The specific rule that postpones EOS in a short first verification slice
affected four requests (50, 73, 74, 88). If the same sequences ended one
call sooner at that already verified EOS, the upper bound on these **fixed
paths** is four decoder forwards, 512 rows and **+0.0141 macro TPF**.
This is not a new policy score and only covers this one rule.

[Exact counts, both cohort splits and the three identical-output pairs](fixed_request_v1_results/gemma-q128-ibs-phases.json).
The replay stage on n164 is
`/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.phase128.1kTIvdEv`.
Run `python3 -B tools/gemma_q128_tpf_gap.py --phase-replay STAGE` to
rebuild the compact table after worker and launcher exit and holder restoration.
