# Fixed-Q request comparison

[Focused chart: the two frozen policies vs. native, IBS and Flow](selected-policy.png). Only measured operating points are shown; the native reference has one budget.

Each reported point uses the same frozen 90 questions. Each cell is **correct/90 · macro TPF · decoder token efficiency**. An empty cell is not an estimate or a zero.

![Fixed budget comparison](matrix.png)

TPF is the mean of per-request delivered non-special tokens / generation forwards. Generation encodes, verify, rebuild and OPEN forwards are charged. Efficiency is total delivered non-special tokens / total selected decoder Q; encoder Q is excluded. Neither is elapsed time.

[Closing-only figure with numerical labels and the reference baselines](closing-policy.png). LLaDA stops sampling at the known EOS and pays all pending KV; Gemma uses slack in the final KV writeback to verify part of the prefix. Each change has its own same-device S control. Do not read this as a shared sampling rule or a timing benchmark.

## LLaDA 2.1

| Method | Q4 | Q8 | Q16 | Q32 | Q64 |
|---|---:|---:|---:|---:|---:|
| S p=0 | 73/90 · 1.590 · 40.29% | 75/90 · 2.657 · 33.24% | 75/90 · 3.981 · 26.68% |  |  |
| **S p=1/8** | 73/90 · 1.590 · 40.29% | 76/90 · 2.578 · 33.38% | 77/90 · 3.705 · 24.81% | 76/90 · 5.106 · 13.03% | 65/90 · 7.120 · 6.68% |
| S p=1/4 | 72/90 · 1.569 · 40.38% | 75/90 · 2.392 · 31.32% | 74/90 · 3.452 · 23.36% |  |  |
| S p=3/8 | 74/90 · 1.479 · 37.49% | 75/90 · 2.302 · 29.70% | 73/90 · 3.405 · 22.58% |  |  |
| L (tail OPEN) | 38/90 · 1.399 · 24.57% | 42/90 · 2.310 · 21.02% | 50/90 · 3.662 · 17.26% | 67/90 · 4.671 · 10.64% |  |
| D (boundary OPEN) | 70/90 · 2.028 · 34.55% | 72/90 · 3.127 · 29.13% | 72/90 · 4.280 · 23.61% |  |  |
| Direct 2B |  |  |  |  | 68/90 · 6.470 · 6.48% |
| IBS capped | 69/90 · 1.395 · 35.66% | 72/90 · 2.364 · 29.36% | 72/90 · 3.375 · 20.54% | 71/90 · 4.495 · 15.23% |  |
| IBS nominal |  |  |  |  | 72/90 · 4.397 · 14.56% |
| Native |  |  |  | 75/90 · 5.677 · 15.56% |  |
| Flow W1/W2 |  |  |  | 75/90 · 7.111 · 17.30% | 74/90 · 10.006 · 11.61% |
| S at B |  |  |  | 79/90 · 7.176 · 17.70% |  |
| L at B |  |  |  | 72/90 · 6.202 · 14.74% |  |
| D at B |  |  |  | 79/90 · 7.176 · 17.70% |  |
| C (refresh then OPEN) | 47/90 · 1.495 · 25.13% | 50/90 · 2.421 · 21.42% | 61/90 · 3.772 · 17.43% |  |  |
| No second fallback |  |  |  |  | 71/90 · 7.619 · 7.82% |
| Stock fallback (H) |  |  |  |  | 62/90 · 7.099 · 6.58% |
| S (EOS control) | 75/90 · 1.596 · 40.89% | 75/90 · 2.556 · 33.37% | 75/90 · 3.735 · 24.65% |  |  |
| Paid EOS | 75/90 · 1.660 · 41.80% | 75/90 · 2.631 · 33.82% | 75/90 · 3.809 · 24.82% |  |  |
| Writeback T2T |  |  |  |  | 73/90 · 7.726 · 8.16% |
| Single writeback (H4) |  |  |  | 77/90 · 5.332 · 14.22% |  |
| Single post-edit (H4) |  |  |  | 76/90 · 5.331 · 14.18% |  |

## DiffusionGemma

| Method | Q32 | Q64 | Q128 | Q256 | Q512 |
|---|---:|---:|---:|---:|---:|
| S p=0 | 78/90 · 4.278 · 13.35% | 82/90 · 7.012 · 11.58% | 81/90 · 10.971 · 10.01% |  |  |
| S p=1/8 | 85/90 · 4.879 · 15.63% | 83/90 · 8.176 · 13.96% | 85/90 · 12.650 · 11.98% |  |  |
| **S p=1/4** | 83/90 · 4.846 · 15.53% | 85/90 · 8.068 · 13.48% | 88/90 · 13.047 · 11.97% | 83/90 · 24.252 · 8.69% | 84/90 · 25.344 · 4.98% |
| S p=3/8 | 84/90 · 4.720 · 15.21% | 81/90 · 7.971 · 13.42% | 83/90 · 12.767 · 11.58% |  |  |
| L (tail OPEN) | 83/90 · 4.690 · 14.60% | 84/90 · 7.686 · 12.48% | 86/90 · 12.400 · 11.18% | 83/90 · 22.676 · 8.97% |  |
| D (boundary OPEN) |  | 83/90 · 8.094 · 13.53% | 86/90 · 12.727 · 11.57% | 83/90 · 23.520 · 9.02% |  |
| Direct 2B |  |  |  |  | 84/90 · 21.776 · 5.63% |
| IBS capped | 79/90 · 6.840 · 19.33% | 81/90 · 11.050 · 17.65% | 79/90 · 16.408 · 14.69% | 79/90 · 23.656 · 11.10% |  |
| IBS nominal |  |  |  |  | 79/90 · 23.656 · 11.10% |
| Native |  |  |  | 85/90 · 25.510 · 9.31% |  |
| Flow W1/W2 |  |  |  | 85/90 · 25.510 · 9.31% | 84/90 · 25.390 · 4.51% |
| S at B |  |  |  | 84/90 · 25.829 · 9.25% |  |
| L at B |  |  |  | 84/90 · 23.582 · 9.08% |  |
| L sparse steps only |  | 84/90 · 7.753 · 12.89% |  |  |  |
| S (EOS control) | 79/90 · 4.804 · 15.50% | 85/90 · 8.068 · 13.48% | 88/90 · 13.047 · 11.97% |  |  |
| Fused verify | 82/90 · 4.846 · 15.42% | 85/90 · 8.210 · 13.52% | 88/90 · 13.418 · 11.97% |  |  |

S is the no-early-opening four-share ablation at the three small tiers. Bold S is the single share selected per model. L receives an independent OPEN32 at the tail; D receives it at a block boundary. OPEN is billed in both F and decoder Q, so equal regular Q does not imply equal total work.

S/L/D at B use a separately qualified parent: strong Flow W1 on LLaDA (MASK .45, T2T .50, post-16), same-device native argmax on Gemma. On Gemma the native parent still computes all 256 head rows on ordinary steps; the comparison isolates a separate 32-row early open, including the cost of rebuilding those rows after a head commit. The Gemma Q256 same-device S is not numerically identical to the previously archived native control. LLaDA D labels the existing boundary call; it is not an additional forward. The separate at-B controls are not evidence that small-budget thresholds extrapolate. The Gemma `S p=1/4` point at Q256 instead uses the small-tier verified-EOS sampler with a full head and counts its terminal verification. The matched `L (tail OPEN)` at Q256 uses this same sampler, charges stand-alone OPEN32 and post-commit rebuilds, and reuses S only when no early opening occurs. No additional shares were searched there. At Q512 the `S p=1/4` series uses two whole block-causal canvases on ordinary calls and verification whenever both fit, without an OPEN grant. This common top-budget rule is measured once, not counted as two independent S/L or four prefix-share ablations. Full-block controls are shown only at their own budgets. Direct 2B is the separately qualified two-block experiment, not an extrapolation of the small-budget rule. Gemma Q64 'L sparse steps only' lends spare rows on ordinary sparse steps but not on dirty-row drain steps. It is a separate diagnostic, not the full L policy. The nominal 2B IBS point is a one-block saturation control, not a two-block update. The Gemma W1 and native points coincide. Horizontal marker offsets separate coincident markers; the printed Q is the actual regular offer.

[Numeric CSV: full 90, original 30 and new 60](matrix.csv). [Regeneration script](../../../../../tools/ordered_request_matrix.py).

Q64 writeback T2T, paired on H4: control → treatment 71 → 73/90, macro TPF 7.619 → 7.726, decoder TE 7.82% → 8.16%. Both arms project two full blocks when available. Only the treatment samples resolved dirty rows on a block's first eligible writeback, and any edit incurs new debt. [Same-device receipts](llada_joint_factor_q64_compact.json).

At LLaDA Q64 the highlighted policy uses both physical blocks when eligible (MASK .85, T2T .50). It has no separate OPEN and no optional prefix rows. Its position on the `S p=1/8` line identifies the policy family, not an effect of p. Flow W2 and the earlier Direct 2B are separate measurements.

On the 90 paired items, only this Q64 policy was correct on 5, and only Flow W2 was correct on 14. The Q64 policy had higher / equal / lower TPF on 14 / 2 / 74 items. [Paired results and original 30 / new 60 splits](llada21-v5-2b-pairs.json).

The same-H800 Q64 fallback control is **62/90, TPF 7.099, TE 6.58%**. Without a second below-threshold fallback, 14 questions changed from wrong to right and 5 from right to wrong. 83/90 requests reached a differing write. Both arms still compute two whole blocks and accept all ordinary threshold-passing writes. The A800 point on the S line is not the matched control. [Paired data](llada-joint-fallback-q64.json).

[Follow-up: natural successor writes](../llada_successor_fork.md). The 90-case parent audit and eight new same-device, one-write counterfactual pairs are separate from the 90-case score curves. In all eight probes the next measured MASK proposal agreed and still passed the original threshold.

[Follow-up: fixed Q4–64 request parity and terminal KV payments](../paid_eos.md). The four-prompt implementation check and five-budget stop replay are not new 90-task points.

Q4 paid EOS vs S (EOS control) is a separate six-card comparison on all 90: 83 triggers, 90 identical delivered sequences. The paid arm won / tied / lost on per-task TPF on 77 / 13 / 0 tasks. Do not use the historical H800-only S grid as its matched arm. [Receipts](llada-paid-eos-q4.json).

Q8 paid EOS vs S (EOS control) is a separate two-A800 comparison on all 90: 82 triggers, 90 identical delivered sequences. The paid arm won / tied / lost on per-task TPF on 65 / 25 / 0 tasks. Do not use the historical H800-only S grid as its matched arm. [Receipts](llada-paid-eos-q8.json).

Q16 paid EOS vs S (EOS control) is a separate two-A800 comparison on all 90: 83 triggers, 90 identical delivered sequences. The paid arm won / tied / lost on per-task TPF on 63 / 27 / 0 tasks. Do not use the historical H800-only S grid as its matched arm. [Receipts](llada-paid-eos-q16.json).

Gemma Q64: S and D ran on the same A0 GPU on all 90 tasks. D changes the first ordinary call after a continuing encoder commit to a paid 32-row call and then resumes Q64. 58/90 requests crossed a boundary; 83 boundary calls. D alone was correct on 2, S alone on 4. [Paired bills and split cohorts](gemma-boundary64-d.json).

Gemma Q128: S and D ran on the same A1 GPU on all 90 tasks. D changes the first ordinary call after a continuing encoder commit to a paid 32-row call and then resumes Q128. 55/90 requests crossed a boundary; 77 boundary calls. D alone was correct on 0, S alone on 2. [Paired bills and split cohorts](gemma-boundary128-d.json).

Gemma Q32 boundary-only D replaces the first 32-row ordinary call on the new head. It reuses S: **83/90, TPF 4.846, TE 15.53%**. All 5 GPU gate pairs agreed. The original 90 have 79 such calls already charged. There is no second independently measured D90 point. [Proof and run details](../gemma_boundary32.md).

LLaDA Q32 at the fixed .85/.50 thresholds likewise has no separate D90 point: replay verified 1,357 boundary calls already paid by S. This is not the .45 strong W1 measurement. [Evidence](../llada_boundary32.md).

[Q256 fixed-parent OPEN: paired scores, actual work, and provenance](../gemma_q256_open.md).

The LLaDA Q4 C point uses two A800 shards. Its **same-card L comparator** scored 40/90, macro TPF 1.388, decoder TE 24.55%. C alone was correct on 13 tasks, L alone on 6. The plotted L and S curves are the original H800 series, not re-labelled A800 results. [Paired data](llada-clean-A-q4.json).

LLaDA Q16 C pays outstanding head KV after the same tail signal, then decodes on the independent OPEN32. 87/90 requests triggered the change (1,302 extra writeback calls, 6,120 rows, all charged). Relative to L, only C is correct on 18 and only L on 7. [Matched C/L/S and both cohorts](llada-clean-q16-pairs.json).

LLaDA Q8 C pays outstanding head KV after the same tail signal, then decodes on the independent OPEN32. 88/90 requests triggered the change (1,657 extra writeback calls, 5,368 rows, all charged). Relative to L, only C is correct on 11 and only L on 3. [Matched C/L/S and both cohorts](llada-clean-q8-pairs.json).

The archived H800 native reference and the A800 Q256 no-open parent agree on all 90 task IDs, inputs and seeds. Output token IDs agree on 10/90; 5 scores change. This is a comparison across executions, not an estimate of the effect of early opening or proof of a hardware cause. [Compact receipt comparison](gemma-q256-native-receipt-comparison.json).

### What do the extra calls cost?

The last two columns are accounting diagnostics, not measured algorithms. They remove specific calls from **each request's** measured denominator, keeping its exact output and all other calls unchanged. They cannot tell what quality or speed an implementation without those calls would achieve.

| Contrast (90 tasks) | S TPF | L TPF | L, waive early OPEN | L, waive all OPEN and rebuild |
|---|---:|---:|---:|---:|
| LLaDA 2.1 Q32 (strong W1) | 7.176 | 6.202 | 6.728 | 6.728 |
| DiffusionGemma Q256 (S at B) | 25.829 | 23.582 | 24.521 | 25.558 |
| DiffusionGemma Q64 (S p=1/4) | 8.068 | 7.686 | 7.802 | 8.006 |
| DiffusionGemma Q128 (S p=1/4) | 13.047 | 12.400 | 12.706 | 13.125 |
| LLaDA 2.1 Q4 (S p=1/8) | 1.590 | 1.399 | 1.459 | 1.469 |
| LLaDA 2.1 Q8 (S p=1/8) | 2.578 | 2.310 | 2.468 | 2.519 |
| LLaDA 2.1 Q16 (S p=1/8) | 3.705 | 3.662 | 4.000 | 4.258 |

[Counts and original 30 / new 60 breakdown](open-cost-diagnostic.json).
