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

The separate C arm at Q4/Q8 admits the same successor on the same tail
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

[Compact per-request comparisons and first-difference witnesses](paired_results/llada-clean-q8-pairs.json).
Raw C receipts: `ordered-open32-clean-open-v5/{H0,H4}` in the n164 results
directory. The executed runner and source hashes are recorded in its
`RUN-MANIFEST.json`; `AUDIT-Q8-PANEL.json` independently checked 45 + 45
receipts with no audit failures. Rebuild the compact report with
`python -m experiments.t2t.serving_slots.ordered_p.llada_open_work
C_ROOT STOCK_ROOT FROZEN_DATA 8 --clean-audit AUDIT_PATH`.
