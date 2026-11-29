# Two paid observations on the same unresolved row

## Only accept extras inside this tick's native span

The stock IBS sampler and its EOS rule are unchanged. After two consecutive votes for the same token with both probabilities above .5, the restricted arm accepts an extra candidate only at or to the left of the rightmost measured unresolved position newly accepted by stock on this tick. If stock accepts none, it accepts no extras. This gates **admission**, not attention or the decoder Q cap. The observe-only arm reproduces stock; the direct comparator for the restriction is unrestricted two-vote admission.

Frozen screening indices: 7, 13, 25, 33, 55, 71. Each request's four arms ran on one GPU with the same seed. Values below are **correct / 6 · macro TPF · pooled decoder TE**; the last column counts requests where the restriction actually removed a candidate on the common trajectory.

| Fixed hard Q | Stock IBS | Two votes unrestricted | Two votes restricted | First restriction |
|---:|---:|---:|---:|---|
| [32](gemma-q32-native-span-six.json) | 6 · 6.289 · 11.45% | 6 · 6.947 · 22.96% | 6 · 6.369 · 20.07% | 4/6: #7, 13, 25, 55 |
| [64](gemma-q64-native-span-six.json) | 5 · 12.406 · 21.08% | 5 · 13.286 · 22.52% | 5 · 13.286 · 22.53% | 2/6: #13, 25 |
| [128](gemma-q128-native-span-six.json) | 6 · 15.271 · 12.87% | 6 · 17.447 · 16.00% | 6 · 16.816 · 15.19% | 1/6: #13 |

No correctness label changed at any of the three budgets; Q64 still missed #71. Against the unrestricted rule, total generation forwards changed from 207 to 261, 103 to 103, and 83 to 86 respectively. Q64 saved just three decoder rows. At Q32/Q128, the pilot has no stock errors to rescue. Therefore this is screening evidence only: the restriction shows no reason yet to budget another 84 requests, and does not establish preservation of the Live Q128 quality advantage.

Q32 and Q128 use the shared `NativeSpanLedger` and `tools/reduce_gemma_span_screen.py`; Q64 used an independent four-arm audit. Full receipts are on n164 in `results/gemma-q32-native-span-a1-six-v1`, `results/gemma-q64-stock-native-bound-v2`, and `results/gemma-q128-native-span-a3-six-v1`.

## Three fixed Gemma budgets with the original Optimus IBS stopping rule

Each point uses the same frozen 90 requests, including the original 30. Stock, observe-only, and apply use the same device and seed for each request. Only apply may additionally accept a previously rejected MASK after two matching proposals with both probabilities above .5. TPF is mean per-request delivered tokens per generation forward (including generation-time encoder calls); decoder TE is pooled delivered tokens divided by selected decoder queries.

| Fixed Q | Correct / 90, stock → apply | Macro TPF | Decoder TE |
|---:|---:|---:|---:|
| [32](gemma-q32-stock-eos90.json) | 75 → 74 | 6.681 → 6.991 | 18.28% → 21.47% |
| [64](gemma-q64-stock-eos90.json) | 83 → 77 | 10.715 → 11.803 | 17.46% → 18.24% |
| [128](gemma-q128-stock-eos90.json) | 78 → 79 | 15.349 → 17.952 | 13.24% → 16.27% |

![Gemma at fixed Q32, Q64 and Q128. Dashed lines are measured stock IBS.](gemma-stock-eos32-64-128.png)

At Q32 the observer reproduced stock on all 90. Applying the votes rescued six answers and lost seven: original 30 stayed 26→26; new 60 went 49→48. The pilot six explained 691 of the 1,226 fewer forwards. The remaining 84 still needed 535 fewer forwards, despite delivering 159 more tokens. Thus the efficiency change is not solely due to shorter outputs, but the candidate does not dominate IBS. The 270-row, three-arm ledger and raw receipts remain on n164; the compact JSON records their digests. This sweep does not test Q256, Q512 or switching budgets.

## Raising the confidence floor: paired six-request screens

Keep the original IBS closing rule. Both consecutive measurements on a rejected MASK must exceed the stated floor before accepting it. These pilots use the same six indices and seeds; each row is stock vs treatment on the same A1, not a comparison with stock measured on another GPU. The observer-only arm reproduced its own stock arm exactly.

| Fixed Q / floor | Requests with an extra acceptance | Correct | Macro TPF | Decoder TE | Total generation F |
|---|---:|---:|---:|---:|---:|
| [64 / .70](gemma-q64-floor070-six.json) | 4/6 | 5 → 5 | 12.406 → 11.458 | 21.08% → 20.33% | 102 → 154 |
| [64 / .85](gemma-q64-floor085-six.json) | 1/6 | 5 → 5 | 12.406 → 12.298 | 21.08% → 20.86% | 102 → 103 |
| [128 / .85](gemma-q128-floor085-six.json) | 0/6 | 6 → 6 | 15.271 → 15.271 | 12.87% → 12.87% | 103 → 103 |

Neither Q64 pilot earns a confirmation run; Q128/.85 did not change a single request and is not evidence of a useful quality-preserving speedup. These are not 90-case estimates. The Q64 .5 full-panel result below illustrates why six unchanged correctness labels do not suffice. Raw and exact launch receipts remain on n164 in `results/gemma-q64-stock-ibs-agreement-floor{070,085}-a1-six-v1` and `results/gemma-q128-stock-ibs-agreement-floor085-a1-six-v3`; the abandoned A3 attempt had no requests. All three use the [same vote rule](../../../../../../bdlm_serving/methods/t2t/paid_agreement.py).

## Q64 with stock IBS closing, frozen 90

| Cohort | Stock IBS: correct · TPF · TE | Stock IBS + agreement | Rescued / lost |
|---|---:|---:|---:|
| All 90 | 83/90 · 10.715 · 17.46% | 77/90 · 11.803 · 18.24% | 1 / 7 |
| Original 30 | 29/30 · 10.545 · 17.56% | 29/30 · 11.256 · 18.63% | 0 / 0 |
| Added 60 | 54/60 · 10.800 · 17.41% | 48/60 · 12.076 · 18.09% | 1 / 7 |
| Outside the six pilot cases | 78/84 · 10.595 · 17.34% | 72/84 · 11.697 · 18.11% | 1 / 7 |

Each triplet used the same A0 and seed; simply observing the votes preserved stock outputs, physical Q widths, and termination for all 90. This is a **negative quality result**, despite higher TPF. Whole-cohort `N/F/Q` totals changed from `33704/3503/193074` to `35467/3521/194417`. A higher macro TPF and pooled TE do not establish a lower total compute bill. The historical verified-EOS Live Q64 scored 83/90 at 8.176 TPF and 13.96% TE; it was not a fresh arm. Do not enable this rule by default at Q64.

[Verified Q64 metrics and sources](gemma-q64-stock-eos90.json) · [Paired Q64 uncertainty and TPF decomposition](gemma-q64-stock-eos-tpf-breakdown.json) · [Plot script](plot.py).

![Gemma Q64 and Q128 on the same 90 frozen questions, compared with their own IBS controls](gemma-stock-eos64-128.png)

## Q128 with stock IBS closing, frozen 90

Does agreement still help when the baseline keeps the original IBS block completion and EOS logic? Yes for TPF and decoder TE. The two experiment arms have the same hard Q128 ceiling. A third arm recorded votes without applying them and matched stock on every request, including output IDs, widths, and termination. Each three-arm comparison used the same GPU and seed. A2 ran the six pilot cases and 42 new cases; A0 ran the other 42.

| Frozen cohort | Stock IBS: correct · TPF · TE | Stock IBS + agreement | Rescued / lost |
|---|---:|---:|---:|
| All 90 | 78 · 15.349 · 13.24% | 79 · 17.952 · 16.27% | 5 / 4 |
| Original 30 | 27 · 15.263 · 12.59% | 28 · 17.794 · 15.87% | 1 / 0 |
| Added 60 | 51 · 15.392 · 13.56% | 51 · 18.032 · 16.46% | 4 / 4 |
| Outside the six pilot cases | 72/84 · 15.355 · 13.26% | 73/84 · 17.989 · 16.28% | 5 / 4 |

Both stock runs used 2,495 generation forwards; applying the extra admissions used 2,074. Decoder Q fell from 248,692 to 210,026. This is not a claim of wall-clock speedup. The separately measured [Live Q128](q128-same-card-live-point.json) still answers nine more correctly (88/90 at 13.047 TPF, 11.97% TE). Do not mix this experiment with the paid-EOS A3 experiment below. [Verified metrics, cohorts and receipt hashes](gemma-q128-stock-eos90.json) · [Plot script](plot.py).

![Q128 stock EOS, paired quality, TPF and decoder token efficiency](gemma-q128-stock-eos90.png)

### Does the TPF gain reflect fewer forwards?

| Fixed Q and cohort | Correct, stock → apply | Macro TPF | Decoder TE | Contribution to ΔTPF: output length / forwards | Requests with fewer / same / more forwards |
|---|---:|---:|---:|---:|---:|
| Q128, frozen 90 | 78 → 79 | 15.349 → 17.952 | 13.24% → 16.27% | +0.496 / +2.108 | 58 / 14 / 18 |
| Q128, independent 84 | 72 → 73 | 15.355 → 17.989 | 13.26% → 16.28% | +0.572 / +2.062 | 54 / 12 / 18 |
| Q64, six-case pilot only | 5 → 5 | 12.406 → 13.286 | 21.08% → 22.52% | +0.506 / +0.373 | 4 / 1 / 1 |
| Q32, six-case pilot only | 6 → 6 | 6.289 → 6.947 | 11.45% → 22.96% | −2.912 / +3.570 | 3 / 0 / 3 |

For each paired request, split `N'/F' - N/F` symmetrically between the changes in delivered length and reciprocal forwards, then average the two terms separately. These are accounting identities, not causal effects. At Q64, the six requests used 102 → 103 forwards in total even though four requests used fewer; the macro ratio and the total count answer different questions. Do not infer a budget trend from a pilot and a full cohort. At Q128, stratified paired bootstrap descriptive 95% intervals are +1.84 to +3.39 TPF, +1.84 to +4.16 percentage points TE, and −5.56 to +7.78 points accuracy. The evidence is stronger for efficiency than accuracy.

[Q128 breakdown](gemma-q128-stock-eos-tpf-breakdown.json) · [Q64 pilot receipts](gemma-q64-stock-eos-six.json) · [Q64 pilot breakdown](gemma-q64-stock-eos-six-tpf-breakdown.json) · [Receipt-based analysis script](../../../../../tools/stock_eos_tpf_breakdown.py).

For the [Q32 pilot on A2](gemma-q32-stock-eos-six.json), all 18 runs obeyed a hard physical decoder cap of 32. The observer matched stock for all six requests. Stock → apply: 3,068 → 1,442 delivered tokens, 898 → 207 generation forwards (decoder plus encoder), and 26,804 → 6,281 decoder Q. Half the requests nevertheless used more forwards. This small sample motivates checking long outputs and paired scores on the remaining 84; it does not establish equivalent quality or a wall-clock speedup.

[本轮阶段版本：四档正式结果、LLaDA Q16 限额的 90 题确认、两模型的六题消融](admission-checkpoint.md) (`paid-agreement-admission-20261128`).

[四档阶段归档：90 题同卡主表、带数值的图、六题消融与未测档说明](four-slot-checkpoint.md) (`paid-agreement-four-slot-20261128`).

[Paid Agreement v1: frozen results, figure and reproduction](v1.md) (`paid-agreement-v1`). Archived as an experimental version, not a default policy.

**After v1: [four measured points with numerical labels](fixed-budget90-with-q8.png).**
The [new LLaDA Q8 point](llada-q8/README.md) uses the unchanged admission
rule. On the same A1, paid IBS → agreement: **70→71/90, 2.450→2.555
macro TPF, 30.31%→29.95% pooled TE**. Delivered N rose 42,570→44,609,
F 19,054→20,278 and Q 140,426→148,924. Six cases were rescued and five
lost; original 30 scored 22→22, new 60 scored 48→49. The favorable
six-question development result did not predict the increase in paid work.

For the unchanged candidate on these frozen questions, LLaDA Q8→16
was 71→72 correct and 2.555→3.833 TPF; Gemma Q64→128 was 77→79 and
13.635→18.747. These are comparisons **across devices and fixed runs**.
Only each candidate versus its own paid IBS is a matched device contrast.
With only two offers measured per model this is neither a ten-slot
monotonicity result nor a state-conditioned response curve.

To reproduce the four-point supplement without changing the v1 figure:

```sh
d=experiments/t2t/serving_slots/controls/paid-agreement
python3 tools/plot_paid_budget_points.py "$d/llada-q8/all90-summary.json" \
  "$d/llada-q16-frozen90.json" "$d/gemma-q64-frozen90.json" "$d/gemma-q128-frozen90.json" \
  --historical "$d/../fixed-request-comparison/metrics.csv" \
  --matched-live "$d/q128-same-card-live-point.json" --out /tmp/paid-agreement-four-points.png
```

## Fixed-offer decision: reject this as the unified default

The treatment admits a usually rejected ordinary MASK proposal after two
consecutive measured votes above 0.5 for the same token on the same row.
Each new ID still incurs a real writeback. Each arrow compares stock paid
IBS to this treatment at the same fixed offer on the same device.

| Model, physical Q | Correct / 90 | Macro TPF | Pooled TE | Total F | Selected decoder Q | Rescues / losses |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1, 16 (H0) | 72 → 72 | 3.406 → 3.833 | 20.65% → 23.39% | 15,407 → 14,150 | 205,841 → 187,569 | 6 / 6 |
| Gemma, 64 (A2) | 83 → 77 | 12.704 → 13.635 | 20.84% → 21.61% | 2,930 → 2,997 | 161,762 → 164,152 | 1 / 7 |
| Gemma, 128 (A3) | 78 → 79 | 16.451 → 18.747 | 14.63% → 17.07% | 2,234 → 1,991 | 225,115 → 200,177 | 5 / 4 |

| Model, Q | Original 30: correct; TPF; TE (%) | Added 60: correct; TPF; TE (%) |
|---|---|---|
| LLaDA, 16 | 23 → 25; 3.226 → 3.712; 19.42 → 23.22 | 49 → 47; 3.496 → 3.894; 21.28 → 23.48 |
| Gemma, 64 | 29 → 29; 12.674 → 13.386; 20.89 → 22.59 | 54 → 48; 12.718 → 13.759; 20.81 → 21.24 |
| Gemma, 128 | 27 → 28; 16.419 → 19.166; 13.79 → 16.79 | 51 → 51; 16.467 → 18.537; 15.04 → 17.20 |

On Gemma Q64, N increased from 33,704 to 35,467. The symmetric per-request
decomposition of TPF attributes +1.054 to output length and -0.122 to call
count: the +0.931 does **not** mean less work. Seven scores were lost and only
one rescued, all on the added 60. The stratified paired 95% interval for
accuracy is [-12.22, -1.11] percentage points (descriptive, not adjusted for
multiple comparisons). LLaDA Q16 instead saved 1,257 calls and 18,272 rows;
the +0.428 macro TPF decomposes into +0.085 from length and +0.343 from calls.
Its net score conceals twelve flips; #75 failed to converge in all three arms
and remains charged with zero delivery. Historical LLaDA Live got 75/90 at Q16.
**Gemma Q128 Live was subsequently rerun on the same A3.** It scored 88/90
at 13.047 TPF and 11.97% TE (`N=30,351, F=2,384, Q=253,634`), reproducing the
historical point. The A3 gap versus the repeat treatment is nine correct
answers, with 393 additional forwards. This is an end-to-end method comparison:
both methods use the same board, prompts and scorer, but their native/sparse
acceptance, writeback and closing rules differ. See the [plot data and source
digests](q128-same-card-live-point.json). These three paired registrations
are not a ten-tier curve or evidence for a mixed-budget policy.

Breaking down the Q64 result explains the increase in total computation:

| Dataset (30 each) | Correct, stock → repeat | Change in total N | Change in total F | Change in selected Q |
|---|---:|---:|---:|---:|
| GSM8K | 30 → 29 | -162 | -138 | -8,750 |
| MATH500 | 28 → 27 | -136 | -174 | -10,400 |
| HumanEval | 25 → 21 | +2,061 | +379 | +21,540 |

On frozen index 72 (`HumanEval/9`), stock delivered 176 tokens in 10 F
and passed. The treatment delivered 2,046 in 320 F and failed. At the
first difference (block 0, decoder tick 5) it additionally accepted rows
139 and 166. The later quality change cannot be attributed to either one
of those rows individually. Index 88 also went from passing to failing:
391 → 926 tokens and 45 → 206 F. Both are in the primary 90, not removed
as outliers; neither implies a serving-time policy for code prompts.

At each A2 request's **first additional acceptance**, a row is a verified
out-of-order write if a lower-position row was measured on that same tick
and remained rejected by native **and** treatment. Among 7 lost-score cases
all extras were behind such a hole on 5; among 82 same-score cases this also
happened on 30 (74 had any fork). The one rescued case had a fork but no
such observed hole. For #72 both extras were after still-rejected row 136.
Only measured rows are tested: absence of a witness does not prove a fully
resolved physical prefix. This post-hoc association is neither a cause nor
evidence that a frontier filter would improve quality.

[Budget figure with numeric values](fixed-budget90.png) ·
[Replot script](../../../../../tools/plot_paid_budget_points.py) ·
[LLaDA Q16](llada-q16-frozen90.json) · [Gemma Q64](gemma-q64-frozen90.json) ·
[Gemma Q128](gemma-q128-frozen90.json). The per-model panel includes the
historical nominal IBS, native and Flow W1/W2 where measured. No estimate is
filled in for an unmeasured offer. Clean Q64 receipts match all six A2 pilot
triples as well as all 90 tokenized inputs from the archived A0 Q64 encoder
prefills. Only the inputs, not outputs or scores, are borrowed from A0.

### Can the right edge of Q hide already built K on a sampling tick?

On the A0 paid-IBS control (same 90 questions at each offer) compare the
largest projected row to the set previously initialized in that physical
block. Read the actual sampler event; do not classify every decoder call as
sampling. Resolved and paid rows are separate from unresolved rows, which can
change noise even without admission debt.

| Gemma Q | Sampling ticks hiding any initialized right K / all sampling ticks | Payment-only ticks hiding such K / all payment-only ticks |
|---:|---:|---:|
| 32 | 0 / 5,168 | 5 / 213 |
| 64 | 0 / 2,658 | 3 / 177 |
| 128 | 0 / 1,867 | 3 / 176 |

**All eleven retreats were the final decoder call of the request**: no later
sampler used its writes. Extending this particular read horizon cannot change
an earlier sampling decision on these tapes. This is not proof that the
existing KV is always current, or applies to Live or OBS. No treatment GPU
run is justified for this rule. [Counters and raw hashes](gemma-k-horizon.json) ·
[Audit code](../../../../../tools/audit_gemma_resident_horizon.py).

## First full confirmation: DiffusionGemma Q128

Fixed Q128, same A3, same prompt/seed/scorer and paid IBS stopping rule in
both arms. No change to which rows the planner selects before the first
additional admission. Native resolved-row T2T is not implemented by the IBS
adapter. This is a sampler result, not a complete ten-tier request kernel.

| Cohort | Correct, IBS / candidate | Request TPF | Pooled token efficiency |
|---|---:|---:|---:|
| Original 30 | 27 / 28 | 16.419 / 19.166 | 13.79% / 16.79% |
| Additional 60 | 51 / 51 | 16.467 / 18.537 | 15.04% / 17.20% |
| All 90 | 78 / 79 | 16.451 / 18.747 | 14.63% / 17.07% |
| Excluding the six screening cases (84) | 72 / 73 | 16.508 / 18.797 | 14.69% / 17.09% |

N: 32,931 to 34,166; actual F (decoder plus generation encoder): 2,234 to
1,991; decoder Q: 225,115 to 200,177. 59 requests took fewer calls, 16 the
same and 15 more. Five answers changed to correct and four to incorrect.
This is an efficiency result on this workload, not evidence of general quality
improvement. For each paired N/F, symmetrically averaging the two possible
orders of changing N and F attributes +0.752 macro TPF to output length and
+1.544 to call count. This arithmetic attribution is not a causal model.
Historical Live Q128 got 88/90 at 13.047 TPF, a different point on the
quality-throughput trade-off, not an arm of this experiment.

[Verified cohorts, flips and receipt hashes](gemma-q128-frozen90.json) ·
[Figure](gemma-q128-frozen90.png) · [Plotter](plot.py) ·
[Independent scorer of the completed paired bills](../../../../../tools/agreement_fixed90_comparison.py).
The original 90 A3 receipts are on n164 in `results/gemma-paid-agreement-q128-frozen90-01`.
Its original controller's aggregate reader failed after all three arms were
measured. Four first-fork checks also used absolute positions to look up
block-local sampler rows (indices 26, 80, 83, 89). These are **not** decoder
failures. All failed checks were rerun on A3 at the original seeds and arm
order. A failed first repair compared Python tuples with JSON arrays; that
attempt remains separate and is not scored. The four successful replays in
`results/gemma-q128-fork-audit-v3` verified the local-to-absolute map, raw
proposals/probabilities, RNG, input IDs, unchanged base admissions and ensuing
payment. All arm bills, scores and original compact arm objects agreed exactly.
Use `--replay-dir` with that directory for the independent comparison. Replay
compute is validation overhead, not a free generator step or a fourth arm.

This experiment asks whether a repeated measured proposal can earn acceptance
before the strict IBS confidence threshold fires. It does **not** predict
T2T from unobserved logits, change the selection of Q at the first differing
step, or eliminate the next payment on the new token. See the
[shared rule](../../../../../bdlm_serving/methods/t2t/paid_agreement.py) and
[registration and background](../flow-writeback/boundary-sensitivity.md).

## Development screen, not the frozen90 result

Same six tasks (`7,13,25,33,55,71`); run both policies on the same GPU per
model. The comparator is capped IBS with certified paid-EOS. Each pair uses
the same seed, endpoint and scorer. The stock and observation-only arm agree
on all six outputs in each model. The two models use one common rule with
the same floor of 0.5. No finding here implies increasing quality with Q.

| Model and fixed Q | Arm | Correct | Mean request TPF | Pooled TE | Delivered N | Actual F | Decoder Q |
|---|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1 Q16 | Paid IBS | 6/6 | 3.862 | 26.37% | 1,379 | 399 | 5,229 |
| LLaDA 2.1 Q16 | Also accept agreement | 6/6 | 4.156 | 27.62% | 1,384 | 371 | 5,010 |
| DiffusionGemma Q128 | Paid IBS | 6/6 | 15.653 | 13.46% | 1,444 | 100 | 10,725 |
| DiffusionGemma Q128 | Also accept agreement | 6/6 | 18.034 | 16.66% | 1,375 | 79 | 8,252 |

These are half-block offers throughout each request. LLaDA used fewer F on
five cases; index 13 used eight more. Gemma used fewer F on four and the
same F on two; index 13 alone saved 11 of the 21 F. Its answer also shortened
from 274 to 251 nonspecial tokens and required no generation encoder call
instead of one. Neither seed-level attribution nor six ceiling-quality cases
establish a general quality or speed result.

Verified compact sources on n164 under `/data1/project_data/gx-erqw-20261123/results/`:
`llada-ibs-q16-paid-agreement-h0-v1/receipts.ndjson` and
`gemma-paid-agreement-q128-01/summary.compact.json`.
Compute TPF as `mean(N_i/F_i)` and TE as `100*sum(N_i)/sum(decoder_Q_i)`.
LLaDA uses the ticket's `arms[arm]`; Gemma uses `per_case[i].arms[arm]`,
with F/Q inside its `bill`. The six IDs must match before computing metrics.

## Decision recorded before full confirmation

Freeze the algorithm, threshold, seed and cohorts. Confirm independently on
the same 90 questions per model, preserving original30/new60, six-screen and
remaining-84 slices. Check physical Q on every decoder projection, the first
additional acceptance, and its actual payment. Failed requests remain in the
denominator. Report paired correctness gains/losses, IDs, N/F/Q, individual
F gains/losses, macro TPF and pooled TE. Compare to same-device paid IBS;
any native/Flow/Live points from other registrations are references, not
matched interventions. Neither a quality loss with more TPF nor a TPF gain
caused solely by longer output is a joint win. Do not promote to all ten
offers, schedule mixed budgets, or stack another factor on the six-case result.

With matched task IDs and seeds, the historical Live / A3 paid IBS / A3
candidate scores were 30/29/28 on GSM8K, 28/24/27 on MATH500, and 30/25/24
on HumanEval (each out of 30). Of the nine Live successes missed by the
candidate, five were already missed by IBS and four were lost at treatment.
Both Live failures remained failures under both A3 arms. These are outcome
overlaps across executors and devices, not causal evidence about T2T.
[Join and per-task counts](q128-live-gap.json) ·
[Same-dose A3 placement ablation](equal-dose.md).

Resampling the **same paired requests** within each of the three datasets
(4,000 draws, [reproducible intervals](q128-paired-intervals.json)) gives
descriptive 95% intervals for candidate minus same-card IBS: accuracy
**−5.56 to +7.78 percentage points**, macro TPF **+1.66 to +2.90**,
pooled TE **+1.28 to +3.47 points**. Mean F/request has a wider interval
of **−6.06 to +0.16** despite the measured total F falling. The intervals
reflect case variability on this frozen panel, not device or seed variability.

## Is the repeat signal picking different positions from confidence alone?

On the unchanged GPU **observer** trajectory, take each step with `k>0` extra
agreement votes. Select exactly `k` of the currently measured, ordinary,
native-rejected proposals with probability `>0.5`, sorted by current
confidence (absolute row ascending on ties). Both policies are charged the
same number of admissions at each such state; this is a replay, not a
second decoding run.

| Six fixed cases | Positive steps | Equal dose, row-events | Same rows | Replaced by current-confidence top-k | Steps with any difference |
|---|---:|---:|---:|---:|---:|
| LLaDA Q16 | 109 | 221 | 174 | 47 | 35 |
| Gemma Q128 | 24 | 81 | 34 | 47 | 17 |

On LLaDA's complete observer tape we followed **only the differing rows** to
the next native admission of that same absolute position and block. The
earlier proposed ID matched 38/47 for repeat-only versus 39/47 for
confidence-only (no censoring here). The unit is a row-event; repeat visits
are not independent examples. This proxy does not establish correct tokens
or downstream answer quality, and it does not support a claim that the vote
is a more reliable ranking. Gemma kept the positive observation steps, not
the entire unresolved trajectory; row-set comparison is possible, the same
future-label comparison is not. The shared-row counts are not counts of
the applied arm's admissions after its trajectory changes.

[Raw digests and six per-case counters](dose-screen.json) ·
[Replay](../../../../../tools/audit_agreement_dose.py). Reproduce by passing
the n164 result root; no model and no new generation are needed.
