# LLaDA: what the first early OPEN can see

The frozen L request opens the full successor in a separate decoder call.
Rows last written in its predecessor but not yet refreshed are excluded
from the readable KV. This experiment asks whether that exclusion changes
the *first writes on the successor*, not whether an alternative yields
more correct final answers.

For every frozen request at Q4, Q8 and Q16, replay the full L trajectory
up to its first tail OPEN on the same H800. Restore KV, initialized rows,
and RNG between four forward calls. Stock reproduces the sealed writes.
The next three use the same physical rows (parent debt plus all 32 cold
successor positions) and the same block-causal/MoE geometry: hide refreshed
debt from successor queries, expose it, then hide it again. Hiding is applied
at the input to each of the 20 actual attention layers. Repeated hidden
logits and writes, and head KV/logits across the matched intervention,
must be exactly equal. Whole-block dirty debt may exceed normal Q after a
boundary OPEN. It is not clipped; these extra rows are diagnostic, not an
achievable fixed-budget policy.

| Regular Q | Requests with early OPEN / 90 | Hidden: stock logits match | Hidden: stock writes match | Writes change when KV exposed | Writes change AND hidden writes match stock |
|---:|---:|---:|---:|---:|---:|
| 4 | 89 | 86 | 88 | 79 | 78 |
| 8 | 88 | 88 | 88 | 74 | 74 |
| 16 | 87 | 87 | 87 | 74 | 74 |

The unit is one exposed request per Q, not every OPEN, and the same 90
requests recur across budgets. Q4 had three non-bitwise bridges between
stock and the hidden, wider shape, including one with different writes.
On 76 Q4 cases the visible/hidden write difference also holds with a
bitwise stock/hidden logit bridge. This experiment does not score whether
the changed token is better, project later TPF, or attribute the entire
end-to-end quality gap to the missing KV.

The unmodified runs live on n164 under
`/data1/project_data/gx-erqw-20261123/results/ordered-open32-visibility-v5-r2`;
the suffix-free attempt hit an incorrect assumption that debt never exceeded
ordinary Q, and is excluded in its entirety. The
[compact result including original30/new60](paired_results/llada-first-open-visibility.json)
binds both lane seals and the source hash. From the staged runtime run
`python -B -m experiments.t2t.serving_slots.ordered_p.llada_open_visibility_seal <result-directory>`
to check every fork and its corresponding sealed original L trace.

## End-to-end follow-up

The separate C arm at Q4/Q8/Q16 admits the same successor on the same tail
criterion as L. While head debt remains it refreshes at most the normal Q
rows of debt, in ascending order, without sampling or changing the head.
Once the debt is clear it spends exactly 32 Q on the originally requested
successor and samples immediately. All these forwards count. The same-shape
fork above performs a different operation; its numbers are not C results.
Validate the complete unchanged pre-divergence trajectory against L and
report paired quality, macro TPF, and decoder efficiency on the full panel.

### Fixed Q8 result

| Strategy | Correct / 90 | Original 30 | Added 60 | Macro TPF | Decoder TE |
|---|---:|---:|---:|---:|---:|
| S, no early or boundary grant | 76 | 25 | 51 | 2.578 | 33.38% |
| D, grant at boundary | 72 | 24 | 48 | 3.127 | 29.13% |
| L, grant at tail | 42 | 15 | 27 | 2.310 | 21.02% |
| C, pay head KV then grant at tail | 50 | 18 | 32 | 2.421 | 21.42% |

Same 90 prompts and seeds, `p=1/8`, MASK .85, T2T .50. C required
1,657 prepayment calls (5,368 physical decoder rows) across 88 exposed
requests; the 27,615 generation forwards and 251,661 decoder rows charged
to C include all of them. Against L, C alone was correct on 11 tasks
and L alone on 3. Against S, C alone was correct on **none**, and S alone
on 26. Against D these counts were 2 and 24. Clearing head debt improves
this early-opening implementation but does not justify using it at Q8.

To localize the remaining discrepancy, replay the **last actual token write**
for the earliest differing delivered ID between C and S. For 19 of the 26
S-only wins, this ID was written by a successor and never sampled again
as a head token; in 1 more it was sampled again without a change, and in
6 the final write was made as head. The same never-resampled pattern occurs
on **53 of all 90** requests. It is not specific to incorrect outputs, and
the first different token is not necessarily the token that causes an error.
Comparing C against boundary-only D instead gives 17 of the 24 D-only wins.

Of those 19 S-only first differences written as successor, only **1**
was projected after promotion; the other 18 provided no already-paid
logit at that position. Across all 53 matching witnesses the corresponding
count is 4. This rules out broad *direct coverage of these positions* by
reusing previously unconsumed logits, not indirect effects on the trajectory.
Across all 3,626 delivered positions last changed early, 948 were later
projected without sampling, 74 sampled, and 2,604 not projected as head.
The trace records the LM-head row exposure, not its top-token logits.
[Opportunity counts](llada_promotion_opportunity_q8.json) and
[receipt replay](llada_promotion_opportunity.py).

[Compact per-request comparisons and first-difference witnesses](paired_results/llada-clean-q8-pairs.json).
Raw C receipts: `ordered-open32-clean-open-v5/{H0,H4}` in the n164 results
directory. The executed runner and source hashes are recorded in its
`RUN-MANIFEST.json`; `AUDIT-Q8-PANEL.json` independently checked 45 + 45
receipts with no audit failures. Rebuild the compact report with
`python -m experiments.t2t.serving_slots.ordered_p.llada_open_work
C_ROOT STOCK_ROOT FROZEN_DATA 8 --clean-audit AUDIT_PATH`.

### Fixed Q16 result

| Strategy | Correct / 90 | Macro TPF | Decoder TE |
|---|---:|---:|---:|
| S, no early or boundary grant | 77 | 3.705 | 24.81% |
| D, grant at boundary | 72 | 4.280 | 23.61% |
| L, grant at tail | 50 | 3.662 | 17.26% |
| C, pay head KV then grant at tail | 61 | 3.772 | 17.43% |

C got 20/30 and 41/60 on the two cohorts. Compared with L it rescued
18 answers and lost 7. Compared with S it rescued 3 and lost 19.
The 87 requests needing payment spent 1,302 extra calls on 6,120 rows;
these are already included in C's 17,977 forwards and 283,651 decoder Q.
Although C slightly exceeds S on macro TPF, the quality loss is 16
answers and decoder efficiency is lower. The two hardware shards have
different questions: even indices used 17,265 more total Q than L, odd
indices 22,720 fewer. This is not a measured hardware effect.

The first different output ID was last changed as a successor and not
re-sampled as head on 7 of the 19 S-only wins (19/26 at Q8).
That trace pattern alone cannot explain all the Q16 regressions.
[Paired results, cohort splits and first-difference witnesses](paired_results/llada-clean-q16-pairs.json).
The n164 receipts are in `ordered-open32-clean-open-v5-q16`; both 45-task
shards passed independent checks. Q8 and Q16 used the same algorithm SHA,
but different runner versions. The Q16 runner SHA was
`b80cd786dfe9df9de34a639ef9b3f0082ea88f2eca9336ca945353f6e5e89707`
(the earlier Q8 runner was `c689cbf148a166ed3eda6c9a3e94f4fa44d2afbcd6640183fcb15e14cc788d8d`).

### Q4 comparison protocol

| Strategy | Correct / 90 | Original 30 | Added 60 | Macro TPF | Decoder TE |
|---|---:|---:|---:|---:|---:|
| S, H800 frozen reference | 73 | 24 | 49 | 1.590 | 40.29% |
| L, A800 same-device control for C | 40 | 12 | 28 | 1.388 | 24.55% |
| C, A800 pay head KV before OPEN | 47 | 17 | 30 | 1.495 | 25.13% |

Of 90 paired A800 tasks, C alone was correct on 13 and L alone on 6.
89 requests triggered prepayment: 1,644 forwards and 2,954 decoder rows.
C's complete bill was 39,240 generation forwards, 196,000 decoder rows
and 49,250 delivered non-special tokens. Against the frozen H800 S, C alone
was correct on 1 and S alone on 27. The H800 L point in the main matrix
(38/90) is not the 40/90 A800 control. [Per-request results and both
cohorts](paired_results/llada-clean-A-q4.json).

Each A800 runs L and C on the same GPU, same prompt and same seed: A2 owns
the 45 even indices and A3 the 45 odd indices. The S comparator is the
already measured H800 reference with the same tokenized inputs. It is
not a same-device S rerun. Resuming an interrupted stream changes only
which registered indices remain. A2 carried forward cases 0, 2, 4 and
A3 case 1; the repeated full L/C execution of case 1 on A3 reproduced the
same receipt and is not a second observation or a choice between scores.
That extra execution itself cost 118 forwards and 601 selected decoder rows.
No sample is replaced or given a different policy.

The two archived `v8.q7x2` shard directories under the n164
`ordered-mask-right-prefix-1130-v1` result root contain the source snapshot,
preflight, and `run.log` / `rest.log`. Validate each lane's 45 indices and
physical identity before comparing. `llada_open_work.py` can rederive all
three cohorts from the final seal and the two lane compacts:

```sh
python -m experiments.t2t.serving_slots.ordered_p.llada_open_work \
  "$A2_COMPACT" "$A3_COMPACT" "$FROZEN_DATA" 4 --a4-final "$FINAL_SEAL"
```
