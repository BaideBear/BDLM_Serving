# Full successor admission: fixed-budget requests

## Freeze decision: do not adopt full successor admission

The candidate keeps the ordinary Live policy and changes one event: on the first projection of a successor, add every valid row in that block and let eligible rows sample immediately. It is a **fixed rolling offer**, not a hard per-call budget. All ten fixed-offer runs have produced 90 outcomes and passed independent cohort verification. Only LLaDA Q16 and Gemma Q512 match or exceed every designated baseline on both observed accuracy and TPF. Q16 permits oversized admission calls; Q512 never exercised the added mechanism. We do not freeze this algorithm or proceed to response-curve modeling.

## LLaDA 2.1: complete fixed-offer panel

| Rolling Q | Correct / 90 (original 30 + new 60) | Macro TPF | Token efficiency | Decoder Q per forward: mean / peak | Rows above rolling offers | Reference: correct / TPF / TE |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 68 (20 + 48) | 1.886 | 32.05% | 5.28 / 32 | 40,447 | Capped IBS: 69 / 1.395 / 35.66% |
| 8 | 71 (24 + 47) | 2.868 | 27.39% | 8.85 / 32 | 32,913 | Capped IBS: 72 / 2.364 / 29.36% |
| 16 | 73 (25 + 48) | 3.642 | 20.35% | 13.63 / 32 | 21,303 | Capped IBS: 72 / 3.375 / 20.54% |
| 32 | 75 (26 + 49) | 5.793 | 18.06% | 22.92 / 32 | 0 | Capped IBS: 71 / 4.495 / 15.23%; native: 75 / 5.677 / 15.56%; Flow W1: 75 / 7.111 / 17.30% |
| 64 | 68 (21 + 47) | 7.636 | 10.01% | 44.86 / 64 | 0 | Flow W2: 74 / 10.006 / 11.61% |

TPF is the mean of each request's final non-special token count divided by its actual generation forwards; TE is the pooled final non-special tokens divided by actual history-reading decoder Q. These are not wall-clock throughput measurements. Peak and total work must both accompany nominal Q. The below-B overages were exclusively admission calls. At Q32 all three aggregate metrics equal the measured earlier Live profile; its advantage over IBS is not evidence that full admission created the advantage. At Q64 all 90 same-H4 strict-parent replays matched on trajectory, output IDs and N/F/Q. None of 1,354 admission calls added or removed any sampled row. The Q64 deficit against Flow W2 is not an effect of the full opening. Receipt: `n164:results/llada21-strict-q64-vs-full-h4-v2/complete.json` under the project data root.

[Budget plot with exact readings](llada21-full-admission-frozen90.png) · [Machine-readable verdicts, originals and held-out additions](full-admission-status.json) · [Render the figure](../../../../../tools/plot_full_admission.py).

Separate diagnostics, not candidate scores: [six paired LLaDA requests per small budget, three first-admission widths](../llada-small-admission-width/README.md) and [Gemma strict-parent first-successor exposure on all 90 requests](../gemma-parent-first-projection/README.md).

Follow-up at hard Q64: [confirming repeated proposals in an already resident successor](../llada-successor-confirmation/README.md) changes sampling, not opening width. On frozen90 this raised the strict parent's 68/90, 7.636 TPF to 71/90, 7.750 TPF; it still falls short of Flow W2 (74/90, 10.006).

## Gemma candidate protocol

The [registered executor](../../gemma_full_admission.py) is the file from `6175e24` (SHA-256 `5681908c23b5549b8fbf26b75aea0bb3fc15947337bd672aff8e0b149adc8530`). The first block uses the unchanged `dense_stop_joint_verified_eos` parent. When a later, fresh block would first receive only a proper subset of its rows, project the whole block and sample in that forward. Do not add a second forward if the parent already chose all rows. Afterward use the ordinary planner. Keep the parent's self-conditioning, writeback, encoder commit and EOS verification. Certificates store block-relative row IDs; billing checks the pre-forward block ordinal even if the same forward advances to the next block.

Evaluate rolling Q = 32, 64, 128, 256 and 512 from the prompt on the same 90 task IDs and seeds. In the small tiers a single admission can physically project 256 rows: report over-offer work separately. Count generation-time encoder forwards in TPF, but not their rows in the history-reading decoder-Q denominator for TE. The earlier `c60824c` failed same-device cross-block checks and is excluded. A parent replay or a qualification pair is not a completed candidate panel.

## Gemma: independently verified results

| Rolling Q | GPU | Correct / 90 (original 30 + new 60) | Macro TPF | Pooled TE | Decoder peak Q | Q above offer, total | Reference: correct / TPF / TE |
|---:|---|---:|---:|---:|---:|---:|---|
| 32 | A1 | 84 (28 + 56) | 5.081 | 15.08% | 256 | 18,144 | Capped IBS: 79 / 6.840 / 19.33% |
| 64 | A3 + A0 | 82 (29 + 53) | 8.459 | 13.71% | 256 | 15,552 | Capped IBS: 81 / 11.050 / 17.65% |
| 128 | H0 | 81 (27 + 54) | 12.822 | 11.58% | 256 | 10,240 | Capped IBS: 79 / 16.408 / 14.69% |
| 256 | H4 | 85 (29 + 56) | 23.792 | 8.90% | 256 | 0 | Native / Flow W1: 85 / 25.510 / 9.31%; capped IBS: 79 / 23.656 / 11.10% |
| 512 | A2 | 84 (28 + 56) | 25.596 | 7.42% | 512 | 0 | Flow W2: 84 / 25.390 / 4.51% |

Q64 used two disjoint 45-case shards (A3: 0–44; A0: 45–89). The merged report covered exactly the frozen task IDs and seeds. The full Q512 cohort counted its two predeclared qualification requests once each; its execution and return stream both exited zero. The earlier A2 setup with a missing original-30 manifest produced no case and contributes nothing.

[Gemma budget figure](gemma-full-admission-frozen90.png) · [Single-block cohort verification](../../../../../tools/gemma_fixed90_cohort.py) · [Q64 two-shard verification](../../../../../tools/gemma_fixed90_q64.py) · [Q512 joint-block verification and per-case ledger](../gemma-q512-joint/README.md). All five independent checks bound the complete native input tensor digest, replayed the official scorer, and reconstructed the request F/Q bills from the underlying GPU tapes. They did not replay model inference offline.

### How much work to do on the first successor projection?

Two same-card diagnostics changed only one aspect of opening the successor. These six-prompt results are **not** substitutes for any fixed90 row.

| Model and fixed ordinary offer | Successor opening | Correct | Total generation F | Macro TPF | Pooled TE |
|---|---|---:|---:|---:|---:|
| Gemma Q64, A2 | Original 64 | 6/6 | 227 | 8.931 | 15.16% |
| Same | 128, sample all projected rows | 6/6 | 225 | 8.807 | 14.44% |
| Same | 256, sample all projected rows | 6/6 | 228 | 8.895 | 14.57% |
| Gemma Q128, H0 | Original parent | 5/6 | 136 | 11.112 | 11.24% |
| Same | 256, sample only the original parent rows | 5/6 | 138 | 10.965 | 10.88% |
| Same | 256, sample all projected rows | 5/6 | 136 | 11.120 | 11.07% |

A2 used fixed IDs 0/7/13/30/60/75; only 0/13/60 reached a successor. On #60, 128 opening rows produced 689 final non-special tokens versus 756 at width 64, despite saving two F on that request. H0 used 7/13/25/33/55/71; only 13/55 hit the intervention. Neither diagnostic warrants a 90-case expansion of its new arm. n164 run names: `gemma-q64-width-control-a2-1129-v1` and `gemma-q128-admission-parent-mask-h0-six-v2`.

The three below-block offers trade better measured quality against lower TPF and TE relative to capped IBS, even with the additional opening rows fully paid. At Q128 the **same-device strict parent** got 83/90, 12.535 TPF, 11.59% TE; full admission saved 73 F but changed two previously correct answers to incorrect. At Q256 all 90 same-card parent/candidate pairs matched exactly. At Q512 the candidate never added rows, the two same-device physical qualification trajectories matched, and the three aggregate metrics match the archived Live values. That does not prove bitwise equality on all 90 parent outputs. The Q512 comparison with Flow is a property of this executor, not evidence for the admission change. Neither model is promoted to variable-budget trajectory experiments.

| Fixed offer | Same-card strict parent: correct / macro TPF / TE | Full opening: correct / macro TPF / TE | Change in generation F | Change in actual decoder Q | Correctness flips: gains / losses |
|---:|---|---|---:|---:|---:|
| 32 | 85 / 4.879 / 15.63% | 84 / 5.081 / 15.08% | -399 | +5,834 | 1 / 2 |
| 64 | 83 / 8.176 / 13.96% | 82 / 8.459 / 13.71% | -192 | +3,102 | 1 / 2 |

The Q32 A1 control reused two original same-card parent runs and measured the other 88. At Q64 each prompt was kept on its original card: A3 measured 42 new parents and reused 3; A0 measured 43 and reused 2. All 90 Q64 pairs matched their prompt/seed, 58 reached an actual expansion, all pre-expansion event sequences matched, and all 32 unexposed pairs matched on final IDs and work. Original30 had no correctness flips; on new60, #67 improved and #57/#62 regressed. [Rebuild the Q64 paired comparison on the receipt host](../../../../../tools/gemma_q64_opening_pairs.py).

## LLaDA evidence notes

Q32 used three disjoint GPU shards of 30 tasks. All 90 physical tapes and seals passed verification, and independent reconstruction of emitted IDs and rescoring matched 90/90. The third producer and receiver both emitted exhaustive terminal receipts, but the orchestrating local shell exited 2 after the pipeline and did not persist its per-stage exit codes. [The reconciliation](llada-q32-shard-reconciliation.json) leaves those codes null; they were not synthesized. Q4 uses two attempts reconciled per index; Q8 preserves both received and reconstructed producer digests where serialization order differed.

## Q16 paired detail

| LLaDA 2.1, fixed Q16 | Correct / 90 | Macro TPF | Token efficiency | Final N | Generation F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| Full successor admission | 73 | 3.642 | 20.35% | 42,581 | 15,350 | 209,234 |
| Optimus IBS, hard cap | 72 | 3.375 | 20.54% | 42,500 | 15,480 | 206,927 |
| Optimus IBS, nominal window | 73 | 3.371 | 20.51% | 44,079 | 16,152 | 214,873 |
| Strict Live, same H4 as full opening | 71 | 3.255 | 25.59% | 44,622 | 17,706 | 174,346 |
| Previous strict Live, historical environment | 75 | 3.356 | 25.60% | 44,943 | 17,583 | 175,591 |

The matched H4 strict run scored 24/30 on the original subset and 47/60 on the additions.
Against that control, allowing the oversized opening gained four cases and lost two,
used 2,356 fewer forwards and paid 34,888 more decoder Q. Against capped IBS, **strict H4**
was one answer and 0.120 macro TPF lower, despite higher TE. Use the H4 pair for the
opening ablation; the 75/90 historical run remains a descriptive reference. The strict
receipts and per-request first divergences are sealed on n164 in
`results/llada21-live-strict-fixed90-q16-h4-v1/report.json`.

The candidate gained **8** correct cases and lost **7** vs capped IBS. Original 30: 25 vs 23; new 60: 48 vs 49. Candidate minus capped IBS: +0.268 macro TPF, +1/90 correct, -0.19 percentage points TE. Descriptive paired 95% bootstrap intervals (4,000 resamples stratified by dataset) are [+0.042,+0.534] TPF, [-6.67,+10.00] percentage points accuracy and [-2.00,+1.45] percentage points TE. This is evidence of a TPF improvement on this panel, not proof of higher or equivalent quality. Against previous Live the tradeoff is +0.286 TPF, -2 correct, -5.24 points TE.

All 90 candidate outputs were reconstructed and re-scored on the receipt host: 85 EOS, 5 reached cap, 0 failures. Capped IBS request #75 failed in generation and remains in that baseline's 90-case denominator. Prompt IDs agree, but IBS prefills only complete blocks: in 88/90 cases it and the candidate bill different amounts as prefill. TPF excludes each executor's actual prefill. In 1,335 real admission forwards the candidate projected 42,657 new-block rows; 21,303 were above the nominal offers. These are included in total Q, not additional to it. Ordinary peak never exceeded 16; admission peak was 32. Compared with capped IBS the candidate used 130 fewer generation F and 2,307 more decoder Q. Cross-stack comparisons do not establish same-device latency.

[All 90 audited cases](llada-full-admission-q16-frozen90.json) · [Paired intervals](llada-q16-full-paired-intervals.json) · [Ten-tier matrix, including subgroup deltas](full-admission-status.json).

## What qualifies

LLaDA Q4/8/16/32/64 and Gemma Q32/64/128/256/512 must each finish the **same 90 prompts and seeds**, starting fresh at a fixed offer. The first 30 and additional 60 are reported separately from the same run. No sampled subsets, strict controls or branch suffixes can fill missing tiers. Do not skip failed model requests or substitute a different sample. A genuine model failure must be scored wrong and retain its actual work; an infrastructure interruption without a valid terminal receipt is incomplete. Any new emitting adapter needs an independent audit before its compact ledger is eligible.

`python -m experiments.t2t.serving_slots.fixed90_gate --require-ready` reads the registered full-cohort ledgers and the measured baselines, and exits nonzero if coverage or any required metric is missing. `ready_to_compare` certifies evidence, not an algorithm. `meets_performance` checks observed accuracy and macro TPF against **each** designated control at the same nominal offer; TE and actual peak are separate. A positive point estimate is not a significant win, an equivalence claim or a hard-cap result. For all regular budgets up to B the primary control is capped IBS; at B also include native and Flow W1, at 2B use Flow W2. Nominal IBS and previous Live are additional references. Do not switch to trajectory modeling based on one passing tier.

The matrix reports the actual Q bill alongside each comparison. `mean_decoder_Q` is pooled history-reading Q divided by decoder forwards (not all generation forwards). `extra_history_Q` is candidate minus baseline total history-reading Q over the same cases, **not** the sum of per-call excess above the offer. `both_observed_within_offer` is false if a measured peak exceeds the offer, true if both measured peaks fit, and null if the baseline peak is unavailable and the candidate fits. Even true does not imply equal total work.

## LLaDA 2.1, Q16: original 30

All three runs use constant rolling Q16, the same original 30 frozen prompts/seeds and the 2048 generation cap. Only the candidate permits a full successor's first projection to exceed the rolling offer. Comparisons with published controls describe the same tasks, not a same-runtime causal ablation. In particular, the previous H4 gate on #7 and the historical strict Live control on #7 have different trajectories. Don't mix the three-request response forks into any curve or denominator here.

| Original 30 | Correct | Macro TPF | Pooled token efficiency | Output N | Generation F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| Full admission, H4 | 25 | 3.436 | 20.37% | 14,285 | 5,093 | 70,135 |
| Strict Live | 25 | 3.183 | 23.00% | 15,466 | 6,836 | 67,253 |
| Hard-capped Optimus IBS | 23 | 3.189 | 19.32% | 13,620 | 5,278 | 70,484 |

Against strict Live, #14 becomes correct and #4 becomes incorrect; 22/30 requests use fewer generation forwards. The candidate spends 2,882 more actual Q overall while emitting 1,181 fewer final tokens. Against capped IBS, aggregate Q is 349 lower despite peaks of 32 instead of 16. Neither comparison establishes throughput at fixed wall time or a win under a per-forward hard cap. The original 30 are a predefined subset, not an independent test set or a freeze decision.

| Exclusive Q role (H4 candidate) | Actual rows | Share of decoder Q |
|---|---:|---:|
| Previous writes being repaid | 14,887 | 21.23% |
| First full projection of a successor MASK block | 14,321 | 20.42% |
| Other projected MASK positions | 32,338 | 46.11% |
| Other, already decoded positions | 8,589 | 12.25% |

448 admission calls used **7,153 rows above the rolling offers**. These are included in the 70,135 decoder Q; they must not be added a second time. The planner explicitly labelled 3,258 of the 8,589 clean decoded rows as optional prefix. Those rows were sampled on all 3,258 visits and edited on seven. Of all 102 non-MASK to different non-MASK edits, 66 occurred on mandatory writeback rows and 36 on clean decoded rows (including those seven). These are row **visits**, not unique positions. An unchanged token can still acquire different KV; seven edits are not evidence that refreshing the rest is useless.

[Candidate audit and per-request metrics](llada-full-admission-q16-original30.json) · [Frozen controls](metrics.csv) · [Row reconstruction](../../../../../tools/fixed_admission_rows.py).

On n164 the case seals and full physical tapes are under `results/llada21-live-fullblock-fixed90-v1/Q16` in the project data directory. Run `python3 tools/fixed_admission_rows.py RUN_DIR benchmarks/frozen90/manifest.json original30`; use `new60` or `frozen90` for subsequent cohorts. The program checks the raw SHA for each seal, per-layer projection sizes, observed token transitions, continuity of debt, exact full-admission rows, terminal and bill reconstruction. It only emits performance and role shares for complete cohorts. No raw model outputs or logits are archived in this branch.
