# LLaDA fixed budgets: implementation parity and paid EOS

Two distinct questions: does a single fixed-request entry point reproduce the
previous controller, and can it stop a terminal physical block earlier? These
experiments do not switch budgets within a request.

**Entry-point qualification.** H800 0 and 4, four fixed prompts (indices 0, 1,
30, 31), five offers (4/8/16/32/64), 20/20 exact matches on tokens, forward
geometry, writes and bills. Q4/8/16 use the same-device archived S; Q32 uses a
fresh same-device `RequestB(S)`; Q64 uses the same-device `single` arm, which
keeps a below-threshold MASK fallback only in the earliest block still
sampling MASK. Comparing JSON arrays to in-memory tuples initially flagged
16 update lists despite identical values and ordering. The independent
verifier reconciles the original serialized receipts, preserving both verdicts.
[Qualification](paired_results/llada-fixed-parity.json). Four questions do
not establish 90-question parity, nor the safety of switching Q.

**Single change.** After each paid forward, examine the current head block's
actual token IDs from its generated left boundary. The first MASK blocks a
stop; the first EOS before any MASK ends sampling. Freeze this output prefix
and physically recompute every still-dirty KV row in absolute order, at most
Q rows per forward, including rows after the output endpoint. Do not sample
or retire a block during settlement. The pre-signal sampler, `.85/.50`
thresholds, ordered MASK selection, right-edge prefix policy (`p=1/8`), layer
masks and direct 2B policy are unchanged.

### What the sealed GPU traces predict

Both columns for the candidate below are **trace replay**, not measured
execution of the new stop. Replay never consulted a later token to decide
when to stop. All 90 output ID sequences matched the parent at each tier.

| Q | Correct, both | Parent → replay macro TPF | Parent → replay decoder TE | Total F saved | Original 30 / new 60 F saved |
|---:|---:|---:|---:|---:|---:|
| 4 | 73/90 | 1.5903 → 1.6534 | 40.29% → 41.11% | 610 | 201 / 409 |
| 8 | 76/90 | 2.5777 → 2.6492 | 33.38% → 33.77% | 244 | 73 / 171 |
| 16 | 77/90 | 3.7048 → 3.7954 | 24.81% → 25.00% | 136 | 47 / 89 |
| 32 | 76/90 | 5.1061 → 5.1089 | 13.03% → 13.03% | 5 | 3 / 2 |
| 64 | 71/90 | 7.6190 → 7.6194 | 7.82% → 7.82% | 1 | 0 / 1 |

Q4/8/16 use the H0/H4 S receipts, Q32 the A1 small-policy-extension
control, Q64 both H shards of the no-second-fallback experiment. In
particular Q32 is **not** the stronger `.45` W1 control. At Q64 F only
falls by one and total selected Q actually rises by 372; do not pursue
this change as a solution to the 2B gap. The checked five-tier reproduction
under n164 `results/ordered-mask-right-prefix-1130-v1/llada-paid-eos-checked.vul985kQ`
rejects any trace event above the offered width, pins the small-budget file
digests and checks the Q32 log bytes against its seal. [Q4–32 and cohort
summaries](paired_results/llada-eos-small.json) · [Q64](paired_results/llada-eos-q64-replay.json).

**Q4 real GPU qualification.** A0/A1/A2/A3 each handled one pair (respectively
0/1/30/31). Their two complete outputs matched, and the paid variant saved
2/4/5/0 generation forwards. All four workers and relays exited zero in
`llada-paid-eos-a.eqfrmYrE` ([four paired receipts](paired_results/llada-paid-eos-q4-gate.json)); a prior admission attempt returned 75 before
generation and contributes no samples. This is not an independently held-out
quality test. The official comparison reruns paired S and paid EOS at Q4
on all frozen 90 in their usual six 15-case shards; it includes no-trigger
requests and scores both outputs. The four qualification pairs are not
additional formal samples.

### Measured Q4, paired frozen 90

Every request ran both S (no early block) and the paid terminal stop on the
same physical card with the same prompt and seed. Each of H0/H4/A0/A1/A2/A3
ran 15 pairs. No request was filtered by whether its EOS triggered the change.
No special token or T2T edit was counted as a second delivery. Forward counts
include settlement; decoder Q counts actual projections, not offered slots.

| Cohort | Correct, both | S → paid macro TPF | S → paid decoder TE | S → paid total F | S → paid selected Q |
|---|---:|---:|---:|---:|---:|
| All 90 | 75/90 | 1.5956 → 1.6604 | 40.89% → 41.80% | 29,368 → 28,744 | 112,543 → 110,080 |
| Original 30 | 25/30 | 1.5627 → 1.6377 | 40.65% → 41.71% | 9,480 → 9,245 | 36,301 → 35,375 |
| Added 60 | 50/60 | 1.6121 → 1.6718 | 41.00% → 41.84% | 19,888 → 19,499 | 76,242 → 74,705 |

All 90 delivered token sequences matched; neither arm had a failed request.
83 requests used the new stop, paying 83 final calls and 243 decoder rows.
With those calls included, TPF rose on 77 requests, tied on 13, and fell on
none. Total delivery remained 46,014 tokens. The 4.06% improvement in macro
TPF is an algorithmic work result, not a measured latency gain. This isolates
the terminal stop, not `p`: at Q4 the optional `floor(remaining / 8)` is zero.

On the same panel, historical capped IBS Q4 scored 69/90, TPF 1.3951, TE
35.66%. Native Q32 scored 75/90, TPF 5.6770, TE 15.56% at a different budget.
Those references were measured in separate executions; the treatment effect is
the six-card S → paid pair, not a comparison with either reference or with the
earlier H800-only S (73/90). Adopt the terminal stop **at Q4**; Q8 and Q16 are
independently validated below. Q32/Q64 remain replay-only for this modification.

[Verified per-request bills and hashes](paired_results/llada-paid-eos-q4.json)
· [Fixed-budget baseline table and chart](paired_results/README.md).
The raw streams are in `llada-paid-eos-h.QLmyfAhl` and `llada-paid-eos-a.HDG7XQe4`
under the n164 ordered-mask results root. Only the compact sealed comparison
is in Git. Regenerate the charts from the repository root with
`python -m tools.ordered_request_matrix`.

### Q8 and Q16: same rule, measured independently

These are additional GPU runs, not the historical H800 replay above. For
each offer there were 90 paired requests with the same prompt, seed and
physical A800 for both arms. The protocol, share and thresholds were unchanged.
Each target tier had its own two 45-pair shards (A0/A1 for Q8; A2/A3 for Q16).

| Q | Cohort | Correct, both | S → paid TPF | S → paid decoder TE | Net saved F / actual Q |
|---:|---|---:|---:|---:|---:|
| 8 | Original 30 | 23/30 | 2.501 → 2.582 | 31.73% → 32.10% | 90 / 619 |
| 8 | Added 60 | 52/60 | 2.584 → 2.655 | 34.35% → 34.86% | 191 / 1,309 |
| 8 | All 90 | 75/90 | 2.556 → 2.631 | 33.37% → 33.82% | 281 / 1,928 |
| 16 | Original 30 | 24/30 | 3.624 → 3.687 | 23.26% → 23.41% | 38 / 417 |
| 16 | Added 60 | 51/60 | 3.791 → 3.870 | 25.49% → 25.68% | 82 / 785 |
| 16 | All 90 | 75/90 | 3.735 → 3.809 | 24.65% → 24.82% | 120 / 1,202 |

All 90 output token sequences matched **within each budget**. No request failed.
Q8 paid 82 final forwards / 459 rows and improved/tied/lost TPF on 65/25/0
requests; Q16 paid 83 / 854 and improved/tied/lost on 63/27/0. Together with
Q4 this supports the same terminal rule at the three small offers. The gain
shrinks from 4.06% to 2.92% to 1.99% macro TPF. Accuracy is flat across
these offers, not increasing. The matched controls, not an earlier H-only
measurement or a different budget, identify the effect of changing the stop.
Against the separate capped IBS references on the same panel, all three small
offers have higher accuracy, macro TPF and decoder TE. This says nothing
about elapsed time or whether the Q64 gap to Flow W2 has closed.

[Q8 per-request bills](paired_results/llada-paid-eos-q8.json) ·
[Q16 per-request bills](paired_results/llada-paid-eos-q16.json) ·
[Closing-only chart with native/IBS/Flow controls](paired_results/closing-policy.png).
Raw streams: n164 ordered-mask results, `llada-paid-eos-a.wNRn3UU7`;
both worker and relay exited zero on all four lanes.
