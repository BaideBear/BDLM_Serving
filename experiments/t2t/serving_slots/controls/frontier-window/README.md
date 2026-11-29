# Prefer unresolved rows within one local frontier window

## Gemma Q128: partial ordered verification at close

On the **final mandatory writeback** of a fully resident B256 head, project the dirty rows and use only the remaining Q128 slots to verify a contiguous prefix from row zero. Continue verification from that cursor; no extra sampler draw. The per-call cap is unchanged. Using both kinds of rows in one forward changes which K/V are refreshed together inside a bidirectional block. This is not mathematically guaranteed to be output-equivalent.

Same 90 requests and seeds; each new-vs-parent pair was collected on one A800. Six registered pairs plus the disjoint 84-case follow-up. Cells: correct / macro TPF / pooled decoder TE.

| Cohort | Live Q128 parent | Partial close Q128 | Optimus IBS Q128, capped | Default native Q256 |
|---|---:|---:|---:|---:|
| Frozen 90 | 88 · 13.047 · 11.97% | **88 · 13.418 · 11.97%** | 79 · 16.408 · 14.69% | 85 · 25.510 · 9.31% |
| Original 30 | 30 · 12.424 · 11.44% | 30 · 12.835 · 11.44% | 25 · 16.470 · 14.33% | 28 · 24.284 · 8.87% |
| Added 60 | 58 · 13.359 · 12.23% | 58 · 13.709 · 12.23% | 54 · 16.377 · 14.88% | 57 · 26.123 · 9.52% |

The candidate kept every parent answer's correctness. Decoder F went 2,310 to 2,276; generation encoder F stayed at 74. N went 30,351 to 30,354, decoder Q 253,634 to 253,578; TE moved **11.9665% to 11.9703%** before rounding. The candidate kept all the correct historical IBS answers and gained 9; against default native it kept all correct answers and gained 3 (indices 16, 23, 86). It reached **81.8% of same-cap IBS TPF and 52.6% of native TPF**. IBS and native are archived comparisons, not concurrent treatment arms. Only IBS obeys Q128; native Q256 is a target level, not a same-cap Q128 run. No wall-clock or generalization claim.

**Strict output-equivalence gate: failed.** The 90 fresh controls reproduced the historical parent; 8 candidates changed delivered IDs and 5 changed sampling/encoder records. First changed output was localized to the fused prefix on 2 cases, later verification in the same head on 5, and a later head on 1. These are temporal observations, not verified per-layer numerical causes. Retain the candidate for quality-first evaluation, not as an exact implementation change.

**How far could packing the same work take us?** For request `i`, keep its delivered `N_i`, total decoder rows `Q_i`, and generation encoder call count `E_i` fixed. Even dropping *all* ordering/dependency constraints, the actual forward count must satisfy `F_i >= ceil(Q_i/128) + E_i`. Applied to the measured treatment, the sum of those floors is 2,100 (versus 2,350 actual); the mean of `N_i / (ceil(Q_i/128) + E_i)` is **14.755 TPF**, only **57.8%** of native Q256 and below **16.408** for same-cap IBS. This is an optimistic bound for unchanged work, not a second execution or a limit on different algorithms. Closing the rest of the gap requires changing the per-request work/output relationship, not merely packing it more tightly.

[Compact per-case counts and source fingerprints](gemma-live-q128-partial-close90.json) · [Exact measured optional adapter](../../gemma_partial_close.py) · [Receipt reducer, run on n164](../../../../../../tools/summarize_gemma_partial_close.py) · [Historical native per-case endpoint](../fixed-step-endpoints/frozen90.json). Full ID sequences and logs stay on n164 in `results/gemma-live-q128-close-prefix-confirm84-v1`. There, `sha256sum -c archive.sha256` and `python3 -B verify.py | cmp - verified90.json` reproduce the seal.

Two independent screens: [Gemma Q32 prefix dose 1/8 to 1/4](gemma-q32-prefix-quarter-six.json) stayed **6/6**, TPF **4.876 to 4.727**, TE **15.71% to 15.25%**; [LLaDA Q64 omitting one clean distant row](llada-w2-far-one-six.json) stayed **6/6**, TPF **10.154 to 9.659**, TE **18.54% to 16.76%** even though F fell **213 to 183** (N fell **1,703 to 1,349**). Neither advances on these data. The latter's control is fresh same-card compact W2, not pooled with historic H800 outputs.

## Why the two-block Q64 planners diverge immediately

For all 90 frozen prompts, compare the logged first generation forward of compact Flow W2 (physical row IDs and widths on all 20 layers) with a replay of the sparse planner on the same input. Compact W2 projects only complete B32 blocks in pure prefill; its first generation forward opens the head block alone and includes any prompt suffix in that block **for the first time**. The sparse planner first prefills the entire prompt, then selects generated head rows plus 32 successor rows. The first row sets differ on **90/90** requests. Even disabling the successor in the replay leaves a difference on **88/90**: 1,573 prompt-tail rows move between prefill and generation. At Q64 the original planner schedules 2,880 additional successor rows across these first calls. This identifies two independent changes to test, not the cause of the 19-answer quality gap. [Aggregate and cohort receipt](llada-q64-first-geometry90.json); reproduce with `python -m tools.audit_llada_first_geometry <compact-W2-receipts> <frozen90-manifest>`.

An independent [paired W1 six-case screen](llada-w1-mask05-vs08-six.json) held the physical rows fixed and changed only MASK admission from .5 to .8. Both scored 6/6, but TPF fell from 7.997 to 6.410, TE from 23.15% to 17.48%, and F rose from 176 to 251. That does not establish a quality improvement or justify expanding this threshold change. Both GPU workers returned zero; the H0 holder required a separate recovery receipt.

The [Q64 six-case follow-up](llada-q64-prompt-tail-six.json) **moved**, rather than repeated, the 88 prompt-tail projections from prefill to the first generation call. The 32 successor rows and all head sampling positions still fit, with no row displaced. Every generation call stayed within 64 rows; prompt rows were read-only. On each request the two arms used the same card (A1 or A3). Correctness rose **4/6 to 5/6** (rescued #55; no loss); macro TPF **8.510 to 8.310**, pooled TE **19.43% to 18.69%**, F **177 to 203**. On these same six the historical compact W2 reference is **6/6, 11.937, 21.94%**. The first-call change matters on some inputs but does not close the gap on this panel. A1 released normally. A3 returned its six arm receipts and later the worker was absent and the locks available; its formal release check did not pass. Not a new 90-case quality point. Raw source: `results/llada-q64-frontier08-crossstage-a1a3-six-v1` on n164.

## What the high-quality parents actually spend on prefix

Recount the real decoder rows of **two distinct fixed-budget 90-request runs**, not a matched intervention between models. Within each physical block, compute the first unresolved position **before** the forward. Classify each projected row exactly once: immutable prompt first, mandatory writeback next, then remaining verifier work, unresolved rows, clean prefix strictly before the first unresolved, clean resolved islands after it, or an already resolved block with no frontier. `T2T` here is a strict token-to-different-token edit of an already resolved position; Gemma revocations and changes to still-unresolved inputs are not T2T.

| Measured parent | Decoder Q | Mandatory writeback Q | Other unresolved Q | Clean prefix Q | Strict T2T: all / on debt / on clean prefix |
|---|---:|---:|---:|---:|---:|
| LLaDA compact W2, Q64 (78/90) | 241,952 | 45,919 (18.98%) | 97,230 (40.19%) | 45,210 (18.69%) | 3,429 / 1,852 / 780 |
| Gemma Live, Q128 (88/90) | 253,634 | 130,447 (51.43%) | 74,486 (29.37%) | 13,092 (5.16%) | 42 / 18 / 24 |

LLaDA's other rows are prompt (4,311), islands (7,048, including 276 edits) and already resolved blocks (42,234, including 521 edits). Gemma's balance is 35,609 verification rows not already counted as debt. All its explicit prefix selections equal the counted clean prefix on this run; 41 such selections revoked an acceptance, separately from 24 strict edits. These shares use all decoder Q, not only the discretionary budget. An edit is not automatically a corrected answer.

| Clean prefix distance from first unresolved (within the same block) | LLaDA projections / strict edits | Gemma projections / strict edits |
|---|---:|---:|
| 1–2 | 3,577 / 159 | 1,469 / 11 |
| 3–8 | 13,555 / 346 | 3,903 / 6 |
| 9 or more | 28,078 / 275 | 7,720 / 7 |

Only observed positions count. The data do not identify edits on unselected rows, hidden-state drift without an edit, or the accuracy effect of omitting even one row. They argue against declaring distant prefix rows redundant. Screen a bounded change in true physical selection while keeping debt paid and resident KV readable; do not choose the row using logits from that forward. [Totals and original-30/new-60 split](strong-parent-row-mix.json). Reproduce on the archived GPU tapes using `python -m tools.strong_parent_row_mix <compact-W2-directory> <A3-Live-raw.log> benchmarks/frozen90/manifest.json`.

## Q32: filling spare Q with KV refresh

On H4, hold the `.8` frontier and sampling positions fixed. During an ordinary step, if the remaining Q slots fit all other valid current-block rows, evaluate those rows and refresh their KV without accepting any additional proposals that step. The cap is 32 for both arms.

| Frozen pilot, same six requests | Correct | Macro TPF | Decoder token efficiency | Delivered tokens | Forwards | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| Frontier only | 6/6 | 5.948 | 27.90% | 1,418 | 277 | 5,083 |
| Frontier + spare-slot refresh | 6/6 | 5.724 | 18.48% | 1,388 | 277 | 7,510 |

The output token IDs changed on all six requests, but none changed score. Across the two trajectories, they used 2,427 more decoder Q for the same aggregate forward count. This is evidence against filling spare slots indiscriminately on this pilot, not against selective prefix refresh. No 90-case claim. The [verified six-case receipt](llada-q32-slack-kv-six.json) combines the preserved first pair and five different resumed pairs after fixing the scorer environment.

## Five fixed budgets: does looser MASK admission beat the baseline?

![Frozen 90; five fixed offers, including actual two-block Q64](llada-admission-family90.png)

The `.8` policy uses the same MASK threshold across offers. Q4–32 use the one-block frontier; Q64 makes a real second B32 available under a causal block mask. This is not a lookup of per-budget winners. Each cell is correct / 90 · macro TPF · pooled decoder TE. IBS uses the same tasks/seeds; it is historical, not a third fresh paired arm.

| Fixed Q | Fresh `.9` parent | Fresh `.8` | Optimus IBS within budget |
|---:|---:|---:|---:|
| [4](llada-q4-admission-content90.json) | 74 · 1.567 · 39.45% | 75 · 1.637 · 41.89% | 69 · 1.395 · 35.66% |
| [8](llada-q8-admission90.json) | 75 · 2.518 · 31.70% | 74 · 2.774 · 35.22% | 72 · 2.364 · 29.36% |
| [16](llada-q16-admission90.json) | 76 · 3.620 · 23.99% | 72 · 4.231 · 28.13% | 72 · 3.375 · 20.54% |
| [32](llada-q32-admission90.json) | 72 · 4.702 · 17.97% | 73 · 5.575 · 21.83% | 71 · 4.495 · 15.23% |
| [64](llada-q64-admission90.json) | 57 · 6.479 · 12.26% | 59 · 8.343 · 15.15% | 72 · 4.397 · 14.56% |

At Q4–32, `.8` has higher macro TPF and no lower correct count than capped IBS, but quality does not rise monotonically with budget. At Q32, `.8` trails both Flow W1 references in TPF; **the quality ordering changes with the choice of reference**. Native scored 75 · 5.677 · 15.56%. At Q64, `.8` is faster per forward than IBS but loses 13 correct answers. Q64 IBS was the original C64 implementation, not a hard-cap rerun: [audit of all 14,004 generation forwards](llada-ibs64-width90.json) found that every one used at most 32 real rows inside one physical block. One failed generation (#75) remains in the denominator. For the Q4 evidence limitation see the content-replay section. Reproduce the chart with `tools/plot_frontier_confirmation.py <this-directory> <output.png> --admission-family --title <title>`.

**Q64 does not meet the Flow W2 target.** Original W2 scored **74 · 10.006 · 11.61%**; compact W2 scored **78 · 9.988 · 16.73%**. Compared with the fresh `.9` parent, `.8` changed the original 30 from 15 to 21 and the new 60 from 42 to 38 (11 rescues and 9 losses overall). Its 7,779 forwards include 7,311 with real rows in both blocks; it processed 185,956 successor rows out of 283,568 total. This is not a one-block implementation accidentally labeled Q64. Neither the historical comparison nor the role counts isolate whether admission timing, row selection or sampling in the successor caused the quality drop. Do not promote this two-block policy or move it to budget-switching tests. The Q64 [compact receipt](llada-q64-admission90.json) contains the 90 pairs, including the prior six and 28 new pairs on each of H0/A1/A3. On n164 the raw source is `results/llada-q64-frontier-m2t08-confirm84-v1`; the pinned closeout entry point is `runtime/llada-q64-frontier-m2t08-confirm84-v1/merge_llada_q64_frontier_m2t_confirm84.py`. To repeat the separate IBS width audit, run `python tools/audit_llada_ibs_ticks.py <archived-llada21-ibs-c64-run> benchmarks/frozen90/manifest.json --nominal64`.

| Q32, identical tasks and seeds | Correct: original 30 + new 60 | Correct / 90 | Macro TPF | Pooled TE | Candidate gains / losses vs reference |
|---|---:|---:|---:|---:|---:|
| Frontier `.8` on A2 | 23 + 50 | 73 | 5.575 | 21.83% | — |
| Flow W1, archived | 26 + 49 | 75 | 7.111 | 17.30% | 6 / 8 |
| Flow W1, stock/step rerun | 25 + 47 | 72 | 7.152 | 17.78% | 10 / 9 |

Neither Flow result is a W1 arm run alongside the candidate on A2. The rerun used A1 for 29 tasks, H0 for 34 and H4 for 27. The two W1 runs yielded identical output IDs on 65/90; on two of those 65, they used different numbers of forwards. The comparison is paired by task, not hardware. [Cohort, board and per-task discordances](llada-q32-flow-w1-sensitivity.json) · [Reproduce the join](../../../../../../tools/frontier_flow_sensitivity.py).

At Q8 the `.8` change lost two correct answers on the original 30 and gained one on the new 60 relative to its fresh `.9` control. In a separate experiment the [`.85` six-case pilot](llada-q8-midpoint6.json) was extended to all 90, with the 84 additional cases divided equally between A1 and A3. The table below uses its own same-card `.9` arm. Do not treat the difference between the two experiments' `.9` arms as a threshold effect.

| Q8 cohort | `.9`: correct · TPF · TE | `.85` | Historical capped IBS |
|---|---:|---:|---:|
| All 90 | 71 · 2.499 · 30.81% | 73 · 2.659 · 34.26% | 72 · 2.364 · 29.36% |
| Original 30 | 22 · 2.437 · 30.27% | 23 · 2.562 · 33.71% | 25 · 2.265 · 28.36% |
| Added 60 | 49 · 2.531 · 31.09% | 50 · 2.707 · 34.53% | 47 · 2.414 · 29.87% |
| Outside the pilot (84) | 65 · 2.489 · 30.67% | 67 · 2.644 · 34.13% | 66 · 2.349 · 29.24% |

[Counts, physical Q and matched score changes](llada-q8-midpoint90.json). The improvement in total correct over historical IBS does not extend to the original 30. The same `--admission` plot option as Q16 reproduces the figure.

![Q8 midpoint, fresh paired control and capped IBS](llada-q8-midpoint90.png)

![One full-width frontier policy versus capped IBS on 90 tasks per fixed offer](llada-fixed-low-frontier90.png)

In this figure LLaDA uses the **same** policy at all three budgets: width = Q, no optional prefix, no early opening. TPF increases at every step; quality does not (74, 71, 76). Against capped IBS the frontier scores +5, −1, +4 correct at Q4, Q8, Q16 respectively. See the per-budget sections below for exact counts and the original 30. Reproduce with `tools/plot_frontier_confirmation.py <this-directory> <output.png> --llada-frontier --title <title>`.

Fixed-offer screen on the same six frozen cases (7, 13, 25, 33, 55, 71). On every common planner state the two arms use the same number of MASK seats per physical block, same debt, same prefix and same admission. Only MASK identity changes. `prefix_share=0`, `open_at=0`. The comparison uses real decoder execution, not a trace replay. For Gemma, two completed pairs from before a scoring-sandbox interruption and four resumed pairs are included per offer. No sample was substituted.

All cells are **correct out of 6 · macro TPF · pooled decoder token efficiency**. Stock and window are fresh pairs on the same A800 at each offer. The last column was reconstructed from historical capped IBS on the very same tasks/seeds with the frozen scorer; it is not a same-card treatment arm.

| Model and fixed budget | Cold-first (stock) | Local window | Historical capped IBS |
|---|---:|---:|---:|
| LLaDA 2.1 Q8 | 5 · 2.112 · 23.52% | 6 · 2.639 · 35.09% | 6 · 2.576 · 33.57% |
| LLaDA 2.1 Q16 | 6 · 3.739 · 27.10% | 5 · 3.935 · 28.57% | 6 · 3.855 · 26.21% |
| DiffusionGemma Q32 | 5 · 3.834 · 12.91% | 5 · 4.562 · 14.90% | 6 · 5.882 · 12.18% |
| DiffusionGemma Q64 | 6 · 6.158 · 10.83% | 6 · 7.537 · 13.21% | 6 · 12.100 · 21.02% |

**Decision:** confirm Q8 and Q64 with the 84-case complement; these pairs do not lose a previously correct answer on the screen. Q16 loses case 55. Gemma Q32 gains case 13 but loses 71. Do not expand either losing configuration in this round. Gemma Q64 has not matched IBS in throughput: validating the advance over its own control is separate from beating a baseline. Neither the six-case results nor an endpoint from another version establish one passing ten-budget algorithm.

[Per-case data](six.json) · [Reducer and historical IBS checks](../../../../../../tools/frontier_screen_baselines.py) · [Exact selector](../../../../../../bdlm_serving/methods/t2t/frontier_window.py).

### Does reserving a quarter of the remaining seats for prefix refresh help?

The same full-width frontier and debt-first policy ran on six paired LLaDA requests per offer. After mandatory writes, the treatment offered 1/4 of the remaining seats to already resident positions in the current physical block's decoded prefix, rightmost first. It did not open a successor. The controls had zero optional prefix seats. The runner executed the control first for every request; these are algorithmic counts, not timing measurements.

| Fixed Q | Prefix share | Correct / 6 | Macro TPF | Pooled TE | Delivered N | Forwards | Decoder Q | Optional prefix seats used |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 6 | 2.6391 | 35.09% | 1,806 | 725 | 5,147 | 0 |
| 8 | 1/4 | 6 | 2.3921 | 32.51% | 1,349 | 582 | 4,150 | 402 |
| 16 | 0 | 5 | 3.9355 | 28.57% | 1,310 | 379 | 4,586 | 0 |
| 16 | 1/4 | 6 | 3.5478 | 26.06% | 1,320 | 401 | 5,065 | 691 |

Q8 took fewer total forwards but delivered fewer tokens, predominantly on case 55 (718 → 257). Its TPF fell on all six requests. At Q16 only case 55 changed correctness, from wrong to correct. Actual per-layer widths stayed within the offers. This screen does **not** support making a constant quarter-share the default or claiming a 90-case quality improvement.

Evidence: `n164:results/llada-frontier-prefix-dose-six-v1/{A1-q8,A2-q16}/progress.ndjson` and `summary6.json`. SHA-256 of the two summaries, respectively: `ccaf21381891a8941ee31540a65dc0b52a2419d5dfed22d522e32b9c67acccc5`, `849b10b4916f067288c3a9a79cce8bd699d835a84b2af97e08d6651fa5765269`.

## DiffusionGemma: sample paid unresolved rows at three fixed budgets

The treatment samples unresolved rows that are already being projected for writeback, only when the head is fully resident. It adds no Q to that forward. Each control/treatment pair ran on the same device. IBS and Live are separate historical runs. Cells: **correct / 90 · macro TPF · pooled decoder token efficiency**.

| Q | Writeback only | Sample paid rows | Capped Optimus IBS | Live profile |
|---:|---:|---:|---:|---:|
| [32](gemma-q32-paid-resample90.json) | 82 · 4.518 · 14.43% | 81 · 4.645 · 14.81% | 79 · 6.840 · 19.33% | 85 · 4.879 · 15.63% |
| [64](gemma-q64-paid-resample90.json) | 85 · 7.192 · 12.10% | 84 · 7.525 · 12.47% | 81 · 11.050 · 17.65% | 83 · 8.176 · 13.96% |
| [128](gemma-q128-paid-resample90.json) | 82 · 9.894 · 9.86% | 82 · 11.715 · 10.83% | 79 · 16.408 · 14.69% | 88 · 13.047 · 11.97% |

![Three fixed offers, with numerical values below each panel](gemma-paid-resample-fixed90.png)

Q32 lost #16: original 30 went 30→29, added 60 stayed at 52. Q64 lost #80: original 30 stayed at 29, added 60 went 56→55. Q128 gained #51 and lost #16: original 30 went 29→28, added 60 went 53→54. Generation forwards fell at every offer (7,621→7,271; 4,865→4,399; 3,455→2,793). The candidate delivers fewer tokens per forward than IBS at every offer despite more correct answers on this panel; Live beats it on all three metrics at Q32 and Q128. **Do not promote this family or infer a dynamic response curve from these endpoints.** Native Q256 is an off-budget reference (85/90 · 25.510 · 9.31%).

Q64 provenance: A0's original SSH pipeline status file is **missing**, and the transport is not reported as confirmed. The [receiver replay](../../../../../../tools/replay_paid_receiver.py) regenerated all 129 files (84 raw arms, 42 pairs, three bookkeeping files) byte-identically; the reducer revalidated physical row counts, token IDs and all cohorts. The Q64 JSON records this exception. Q32 has all original pipeline receipts. The chart uses the [formal90 reference file](../shared-request/formal90/metrics.csv); regenerate with `tools/plot_frontier_confirmation.py <this-directory> <output.png> --paid-family --title <title>`.

### Removing only the full-head-residency condition

Same six cases and same physical Q upper bound per offer. Only one active head is eligible, the native sampler must still be able to draw, and the unresolved dirty rows must already be in the paid projection. The ordinary warm-head behavior is active in both arms. The treatment adds eligibility on a partially resident head; it does not make missing KV columns visible or allow unpaid writes.

| Q | Fully resident only: score / TPF / TE | Also partially resident: score / TPF / TE | Generation F | Physical decoder Q |
|---:|---:|---:|---:|---:|
| 32 | 5/6 · 4.704 · 15.04% | 6/6 · 4.780 · 15.59% | 297→317 | 9,042→9,316 |
| 64 | 6/6 · 8.078 · 13.52% | 6/6 · 9.146 · 15.15% | 178→154 | 10,479→8,938 |
| 128 | 6/6 · 11.094 · 10.27% | 6/6 · 12.063 · 11.83% | 136→122 | 14,012→12,270 |

All 18 pairs encountered the additional opportunity. Q32 fixed #71 and produced more tokens, but also took more forwards. Q64 and Q128 both did less work; neither six-case result establishes the corresponding 90-case score. Each offer has its own registered 84-case complement. [Compact screen receipts](gemma-residency-screen6.json) · [Single-factor adapter](../../../../../../tools/paid_residency_screen.py) · [Verifier](../../../../../../tools/residency_confirmation.py).

### Partial head residency: frozen 90

All three offers now have 90 paired requests (six above plus their 84-case complement). Each cell below is correct / 90, macro TPF, and pooled token efficiency. The two residency rules ran on the same card within each pair; IBS and Live are archived references, not newly paired interventions. IBS was joined by task, prompt digest, dataset and seed; its physical decoder maximum is within each offer.

| Fixed Q | Full head only | Also partially resident | Capped Optimus IBS | Live profile |
|---:|---:|---:|---:|---:|
| [32](gemma-q32-residency90.json) | 81 · 4.645 · 14.81% | 76 · 5.119 · 16.15% | 79 · 6.840 · 19.33% | 85 · 4.879 · 15.63% |
| [64](gemma-q64-residency90.json) | 84 · 7.525 · 12.47% | 82 · 8.517 · 14.28% | 81 · 11.050 · 17.65% | 83 · 8.176 · 13.96% |
| [128](gemma-q128-residency90.json) | 82 · 11.715 · 10.83% | 82 · 12.180 · 11.77% | 79 · 16.408 · 14.69% | 88 · 13.047 · 11.97% |

![Budget vs score, TPF and token efficiency; dashed historical references with numerical values](gemma-residency-fixed90.png)

| Q | Original 30 correct, full→partial | Added 60 correct, full→partial | Gained / lost answers (all 90) | Generation F, full→partial | Actual decoder Q, full→partial | TPF wins / ties / losses vs IBS |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 29→26 | 52→50 | 3 / 8 | 7,271→7,034 | 221,146→212,465 | 13 / 0 / 77 |
| 64 | 29→28 | 55→54 | 3 / 5 | 4,399→3,827 | 250,875→217,000 | 8 / 1 / 81 |
| 128 | 28→27 | 54→55 | 2 / 2 | 2,793→2,789 | 283,313→267,530 | 9 / 2 / 79 |

**Decision: do not promote this change to the common algorithm.** All 90 requests at each offer exposed the new behavior. At Q32 the six-case net gain did not generalize: outside the screen the candidate gained two and lost eight. Capped IBS beats the Q32 candidate on all three metrics. At Q64 the candidate trades one correct answer over IBS for lower TPF and efficiency; at Q128 Live beats it on all three. Only four forwards were saved on aggregate at Q128 while output length rose (30,680→31,482 nonspecial tokens). Higher macro TPF here does not imply a similar reduction in forward count or elapsed time.

Reproduce with `tools/residency_confirmation.py <screen-root> --confirm <main-root> --assist <assist-root> --offers <q> --ibs-history <gemma-quarantine90.json> --ibs-ledger <ledger90.ndjson>`, once per offer. All original exit receipts for this study are present. Regenerate the chart with `tools/plot_frontier_confirmation.py <this-directory> <output.png> --residency-family --title <title>`. Native Q256 is an off-budget reference: 85/90 · 25.510 · 9.31%.

## DiffusionGemma Q128: sample unresolved rows during mandatory writeback

![Same-card paired Q128 comparison and archived IBS reference](gemma-q128-paid-resample90.png)

On an otherwise writeback-only forward, a single fully resident head can reuse the positions already selected for physical projection to sample unresolved rows. It adds no Q to **that decision**. New changes still incur normal writeback; the intervention can change the trajectory. The frontier selector, seed, cap, and scorer are unchanged. Both arms of each request ran on the same device. Historical IBS is the archived hard-cap variant, not a synchronous third arm.

| Frozen cohort | Writeback only: correct · TPF · TE | Sample paid rows: correct · TPF · TE | Historical capped IBS: correct · TPF · TE |
|---|---:|---:|---:|
| All 90 | 82 · 9.894 · 9.86% | 82 · 11.715 · 10.83% | 79 · 16.408 · 14.69% |
| Original 30 | 29 · 9.868 · 9.79% | 28 · 11.516 · 10.49% | 25 · 16.470 · 14.33% |
| Added 60 | 53 · 9.907 · 9.90% | 54 · 11.815 · 11.00% | 54 · 16.377 · 14.88% |
| Outside screen (84) | 76 · 9.890 · 9.87% | 76 · 11.760 · 10.86% | 73 · 16.248 · 14.68% |

85 of 90 requests used this rule, for 486 forwards. Aggregate delivered N: 30,493 → 30,680; generation F (decoder + post-prefill encoder): 3,455 → 2,793; decoder Q: 309,262 → 283,313. Only 42 requests returned identical token IDs; #51 improved and #16 regressed. Useful over its paired parent, but not a throughput win over IBS. All three extra correct answers relative to IBS come from the original 30, not the added 60.

The older [Live Q128 execution](../paid-agreement/q128-same-card-live-point.json) produced **88/90 · 13.047 · 11.97%** on the same benchmark, against **82/90 · 11.715 · 10.83%** here. It was run separately, not as a paired intervention in this study. The new candidate does not displace that operating point on any of the three metrics.

Reproduce from `n164:results/gemma-q128-pay-unaccepted-confirm84-v1`: run `python3 -B merge-recovery-v1.py` to produce a sealed merge only after validating the registered six and all four disjoint 21-pair shards. The first A0/A3 attempts supplied 5 and 4 complete pairs respectively; unfinished attempts with no pairs contribute nothing. Pass the sealed merge and `gemma-quarantine90.json` to `tools/paid_resample_confirmation.py`; the [compact report](gemma-q128-paid-resample90.json) records both input digests. Use `tools/plot_frontier_confirmation.py <compact-report> <figure> --paid-resample --title <title>` to plot.

### Same paid-row sampler at two smaller offers: six-case screen

| Actual Q cap | Writeback only: correct / 6 · TPF · TE | Sample paid rows: correct / 6 · TPF · TE | Historical capped IBS, same six | Candidate triggers | F, control → treatment |
|---:|---:|---:|---:|---:|---:|
| 32 | 5 · 4.562 · 14.90% | 5 · 4.704 · 15.04% | 6 · 5.882 · 12.18% | 7 in 4 cases | 306 → 297 |
| 64 | 6 · 7.537 · 13.21% | 6 · 8.078 · 13.52% | 6 · 12.100 · 21.02% | 11 in 5 cases | 190 → 178 |

Only the offer and device changed across these screens; the actual sampler implementation was byte-identical to the Q128 experiment. TPF increased over the paired parent at both offers but not over historical IBS. These are screens, not 90-case confirmations. Both exclude prompt prefill and include decoder and post-prefill encoder forwards in F. `n164:results/gemma-pay-unaccepted-q32q64-six-v1/{A1-main-v4,A2-main-v4}/complete.json`, SHA-256 `6c195907f7547a845cdb6efa1633c0dcfeb1fb8f80f0c4f879367ee5832fee92` and `f4a2f1fc0857001dd7456a11e058f0ba95eda8f384d4a9ace162163e03ab2103`.

### LLaDA Q4: change only MASK admission on the full-width frontier

The same A3 ran both `>0.9` and `>0.8` on the prespecified six; T2T stays `>0.5`, with the native per-block fallback, no optional prefix and no successor. The candidate changed a real write on every case. Both scored 6/6. Macro TPF went **1.572→1.673**, pooled TE **40.26%→42.98%**, total N **1,407→1,372**, generation F **914→830**, and actual decoder Q **3,495→3,192**. Both peak widths were 4; each step's width is verified on all 20 layers. **Screen only**, not a 90-case claim.

The unchanged evaluation arms run on the complementary 84 in two predeclared shards: sort indices excluding 7,13,25,33,55,71; A1 takes alternate entries starting at offset 0, A3 takes offset 1. Raw pairs remain on `n164:results/llada-q4-frontier-admission-confirm84-v1/{A1,A3}`. [Screen receipt](llada-q4-admission-screen6.json) · [Worker and physical replay](../../../../../../tools/llada_frontier_threshold.py) · [Launcher](../../../../../../tools/launch_llada_frontier_confirmation.sh) · [90-case verifier](../../../../../../tools/merge_llada_frontier_threshold.py). Use Python 3.10+ for replay. The original receiver's system Python lacked `zip(strict=True)`; replay under the project interpreter passed on the original unchanged screen bytes, with all three transport exit codes zero.

### LLaDA four-budget screen: what the refresh actually does

These are the **same six** requests (7, 13, 25, 33, 55, 71) at each offer, not 24 independent inputs. Both arms of each pair are on the same board. IBS is the **historical hard-capped** implementation on the same tokenized prompts, seeds and task IDs. TPF is the mean per-request delivered tokens per generation forward; TE is pooled delivered tokens divided by measured decoder query rows reading historical KV. Thresholds below apply to MASK admission, not editing.

| Q | Correct /6 (.9 → .8) | TPF (.9 → .8) | TE (.9 → .8) | Capped IBS TPF / TE | Mandatory writeback / actual Q at .8 | IBS writes on decoded rows (of which on dirty rows) |
|--:|--:|--:|--:|--:|--:|--:|
| 4 | 6 → 6 | 1.572 → 1.673 | 40.26% → 42.98% | 1.506 / 38.02% | 1,480 / 3,192 (46.37%) | 5 (4) |
| 8 | 6 → 6 | 2.623 → 2.921 | 35.14% → 39.17% | 2.576 / 33.57% | 1,448 / 3,482 (41.59%) | 3 (3) |
| 16 | 5 → 5 | 3.651 → 4.554 | 26.53% → 34.72% | 3.855 / 26.21% | 1,448 / 3,977 (36.41%) | 8 (8) |
| 32 | 6 → 6 | 4.702 → 5.714 | 23.12% → 27.52% | 4.929 / 18.46% | 1,480 / 5,119 (28.91%) | 10 (7) |

**No decoded row was even eligible for T2T in either frontier arm at any of these offers.** With optional prefix share zero, only unresolved, non-dirty rows are sampled; the logits for mandatory writeback rows are not used for editing. Accordingly, the configured 0.5 edit threshold does not explain a single changed output. IBS did write on decoded positions; its event counter does not distinguish edits to another token from revocations to MASK. These traces neither show that the models cannot edit nor demonstrate a causal benefit of editing. The Q16 tie hides an answer lost and another rescued. Do not infer quality equivalence or a production default from this screen.

[Compact counts and source digests](llada-admission6-roles.json) · [Role and edit verifier](../../../../../../tools/frontier_threshold_bill.py) (Python 3.10+, `--q Q --history PREFIX90 RAW...` on the archive host). The four actual role counts are mutually exclusive; the recorded answer and digest use the unmodified GPU output. See the [older cold-MASK-only dirty edit test](../llada-q4-first-fork/README.md#follow-up-existing-single-factor-evidence-no-new-h4-inference) before treating more edit eligibility as a new intervention.

### LLaDA Q16 admission: frozen 90

| Fixed Q16, correct / TPF / TE | Parent (>0.9) | Candidate (>0.8) | Capped IBS (historical) |
|---|---:|---:|---:|
| All 90 | **76 · 3.620 · 23.99%** | 72 · **4.231 · 28.13%** | 72 · 3.375 · 20.54% |
| Original 30 | 26 · 3.436 · 24.32% | 24 · 4.122 · 27.67% | 23 · 3.189 · 19.32% |
| Added 60 | 50 · 3.713 · 23.83% | 48 · 4.286 · 28.36% | 49 · 3.468 · 21.17% |
| Outside the six-case screen (84) | 71 · 3.618 · 23.91% | 67 · 4.208 · 27.96% | 66 · 3.341 · 20.39% |

The lower threshold saves 2,282 F and 25,985 Q (15,010 → 12,728 F; 183,213 → 157,228 Q), with no failed generation, but loses seven correct answers and rescues three. Historical Q16 Live is **75/90 · 3.356 · 25.60%**. Native is a different offer (Q32: **75/90 · 5.677 · 15.56%**). Count correct answers and delivered N independently: the lower threshold delivered 44,234 nonspecial tokens, the parent 43,946. The candidate made **45,461 mandatory writeback row visits; none of its decoded rows could edit**, versus 328 changes from a resolved row in capped IBS, 213 on mandatory rows. This difference in eligibility is not proof it caused the correctness losses. Keep the higher threshold as the quality reference at this offer. Do not promote the faster threshold as a joint improvement over its parent.

![LLaDA Q16 admission; correct, TPF and token efficiency on paired cohorts](llada-q16-admission90.png)

[Cohorts, row roles, rescues/losses and hashes](llada-q16-admission90.json). On n164, replay `tools/frontier_threshold_bill.py --q 16 --full --history "$H" --ibs-scores "$H/llada21-q16-ibs-original-vs-capped-paired.csv" "$R/llada-q16-frontier-m2t08-h0-six-v1/worker.ndjson" "$R/llada-q16-frontier-m2t08-h0-formal84-v1/worker.ndjson"`, where `$H` is `runtime/t2t-native-1125/prefix90` and `$R` is `results` under the experiment root. `tools/plot_frontier_confirmation.py` takes the compact JSON, output filename, `--admission` and `--title`.

**Midpoint follow-up.** On A0, `.9 → .85` at Q16 scored **5/6 → 6/6**, TPF **3.935 → 4.162**, TE **28.57% → 31.74%**, with 379 → 336 F and 4,586 → 4,172 Q. This is a paired development screen. The A0 `.9` trajectory is not numerically the same as H0 `.9`; do not subtract the A0 `.85` outcome from H0 `.8` to infer a threshold effect. [Screen receipt](llada-q16-midpoint6.json). The remaining 84 are registered in ascending order excluding the screen; A0/A1/A3 own offsets 0/1/2 with stride 3 (28 unique pairs per card). All three wrote complete pairs. A1 and A3 started after independent content replay of their previous Q4 shards and fresh GPU-idle checks; the previous shell exit codes remain unknown. Archive: `results/llada-q16-frontier-admission085-{a0-six-v1/run,confirm84-v1}`. The [launcher](../../../../../../tools/launch_llada_frontier_confirmation.sh) runs each new worker from an immutable private copy. No waiting supervisor occupies an A800.

### LLaDA Q16 midpoint: frozen 90

Paired single-request measurements on A800, same input, seed and board within each pair. The four audited streams cover the six pilot IDs plus three disjoint 28-pair shards. Figures are correct / macro TPF / pooled decoder TE.

| Cohort | MASK > 0.9 | MASK > 0.85 | Capped IBS (historical) |
|---|---:|---:|---:|
| Frozen 90 | 74/90 · 3.665 · 23.76% | 75/90 · 4.044 · 26.28% | 72/90 · 3.375 · 20.54% |
| Original 30 | 24/30 · 3.485 · 22.84% | 24/30 · 3.848 · 24.22% | 23/30 · 3.189 · 19.32% |
| Added 60 | 50/60 · 3.755 · 24.26% | 51/60 · 4.143 · 27.67% | 49/60 · 3.468 · 21.17% |
| Outside the pilot (84) | 69/84 · 3.646 · 23.64% | 69/84 · 4.036 · 26.15% | 66/84 · 3.341 · 20.39% |

The independent 84 retained the same number correct, not the same answers. Across all 90, four answers were rescued and three lost. All the **net** gain comes from the pilot. The candidate spent 1,268 fewer forwards and 14,654 fewer decoder Q than the fresh parent. Historical Q16 Live is 75/90 · 3.356 · 25.60%; native Q32 is 75/90 · 5.677 · 15.56% at twice the budget. Keep `.85` as a Q16 operating point: it outperformed capped IBS on this sample and preserved Live's correct count. It does not demonstrate statistical quality equivalence, the value of T2T (zero eligible resolved rows), or superiority to `.8` in a paired test. The 90-case `.8` experiment ran on H800 with a different fresh `.9` trajectory.

[Physical counts, evidence hashes and split results](llada-q16-midpoint90.json) · [Plot source](../../../../../../tools/plot_frontier_confirmation.py).

![Q16 midpoint on all 90, original 30, new 60, and the 84 outside the pilot](llada-q16-midpoint90.png)

### Q16: should a row already paid for KV refresh also vote for an edit?

With the `.8` MASK gate fixed, the edit arm allows an already-scheduled dirty row in the current physical block to change from one decoded token to another on an ordinary MASK sampling round (`edit confidence > .5`). It adds no rows to that round and does not change native MASK votes. It does not make future edits or their required repayments free. Each request/control pair ran on the same H800. The last column is an archived same-cap reference, not a third freshly executed arm.

| Cohort | Refresh only: correct · TPF · TE | Refresh and allow edits | Capped IBS |
|---|---:|---:|---:|
| All 90 | 72 · 4.231 · 28.13% | 73 · 4.100 · 26.40% | 72 · 3.375 · 20.54% |
| Original 30 | 24 · 4.122 · 27.67% | 25 · 3.958 · 26.14% | 23 · 3.189 · 19.32% |
| Added 60 | 48 · 4.286 · 28.36% | 48 · 4.171 · 26.54% | 49 · 3.468 · 21.17% |
| Outside the six-case screen (84) | 67 · 4.208 · 27.96% | 67 · 4.072 · 26.21% | 66 · 3.341 · 20.39% |

The extra votes produced 143 edits across 48 requests. The full treatment trajectories consumed 1,442 more forwards and 17,789 more decoder Q. Cases 7 and 43 changed from wrong to right, and case 60 from right to wrong. The net gain in correct answers comes entirely from the original screen; keep editing optional, not the default. [Matched case counters and seal hashes](llada-q16-paid-dirty-edit90.json) · [Plot script](../../../../../../tools/plot_frontier_confirmation.py) (`--dirty-edit`).

![Frozen Q16 refresh and edit ablation](llada-q16-paid-dirty-edit90.png)

At hard Q4 the same toggle did not pass the six-case screen on H0. Six fresh paired requests gave **6 → 5 correct, 1.675 → 1.656 macro TPF, and 42.97% → 42.60% decoder TE**. Case 33 regressed, with no rescue. The edit arm used fewer total forwards (890 → 865) and fewer decoder Q (3,419 → 3,319), but delivered fewer tokens (1,469 → 1,414). The separate A2 attempt produced no verifiable pairs and contributed nothing. [H0 measured pairs and provenance](llada-q4-paid-dirty-edit-six.json).

### LLaDA Q4 admission: frozen 90, content replay

Same fixed cap of four actual decoder rows. Correct / macro TPF / pooled decoder TE:

| Cohort | MASK > 0.9 | MASK > 0.8 | Capped IBS (historical) |
|---|---:|---:|---:|
| Frozen 90 | 74/90 · 1.567 · 39.45% | 75/90 · 1.637 · 41.89% | 69/90 · 1.395 · 35.66% |
| Original 30 | 25/30 · 1.551 · 39.13% | 24/30 · 1.619 · 41.95% | 23/30 · 1.382 · 33.42% |
| Added 60 | 49/60 · 1.575 · 39.60% | 51/60 · 1.646 · 41.86% | 46/60 · 1.402 · 36.70% |
| Outside the pilot (84) | 68/84 · 1.566 · 39.42% | 69/84 · 1.634 · 41.85% | 64/84 · 1.387 · 35.57% |

All 90 frozen IDs are present once. The candidate rescued #60, #66 and #69 and lost #22 and #80. It spent 27,980 forwards and 107,484 decoder Q, versus 31,729 and 121,412 for the parent. Its 46,396 mandatory dirty-row visits were writeback only; it had no eligible resolved row. In measured IBS, 441 of 455 changes from a resolved row were on dirty rows; its six progress-limit cases still contribute their full F and Q. At Q4 historical Live was 72/90 · 1.504 · 37.68%. Native uses **Q32**, not Q4 (75/90 · 5.677 · 15.56%). The threshold is promising at Q4, not a common winner: at Q16 it lost four answers to its parent.

**Evidence limitation:** the original six have a verified zero exit. The two 42-pair streams were complete, but their launcher was edited in place while Bash was reading it; it failed before persisting the pipeline exit codes. Those codes are unknown. We did not rerun, replace any case or fabricate a zero exit. Independent per-case replay plus the [billing reducer](../../../../../../tools/frontier_threshold_bill.py) check both original byte streams against their frozen registrations, prompts, proposals, writes, debt and all 20 measured projection widths. The nonzero recovery flag is opt-in and restricted to these two exact outputs. [Compact counts, cohorts and evidence hashes](llada-q4-admission-content90.json).

![Q4 measured metrics; content replay, two original transport exits missing](llada-q4-admission-content90.png)

**Q64 is two B32 blocks, not one wide block.** In the [same-H0 six-case risk test](llada-q64-admission6.json) `.9 → .8` gives **5/6 → 5/6**, TPF **6.684 → 7.751**, TE **15.33% → 17.37%**. Of 299 → 212 forwards, **271 → 192** contained rows in both blocks; just **20 → 19** used all 64 rows. The successor accounted for 6,769 → 4,929 paid rows. The actual two-block mask and physical widths were instrumented at all 20 layers, with the earlier block forbidden from seeing later KV. The [subsequent full 90-case confirmation](#five-fixed-budgets-does-looser-mask-admission-beat-the-baseline) rejected this version at Q64.

### Gemma Q64: move a single admission to the unresolved prefix

When exactly one slot would be accepted, this intervention can replace it by the earlier, first unresolved position in the same physical block. Both rows must have been sampled this round and in the immediately preceding sampling round: the native winner's proposal changed, the earlier row's proposal repeated, and neither proposal is special. The memory is reset at each new block. The [measured policy](../../../../../../bdlm_serving/methods/t2t/singleton_prefix.py) **does not** add query rows, and is not prefix KV refresh. Both arms use capped IBS **plus a separate paid EOS check**. Identical EOS semantics within the pair are necessary: this parent is not the stock capped IBS reported in the reference table.

| Cohort | EOS-check parent: correct · TPF · TE | Change one admission: correct · TPF · TE |
|---|---:|---:|
| All 90 (descriptive) | 76 · 12.510 · 20.43% | 78 · 12.619 · 20.77% |
| Independent 84 (primary) | 73 · 12.584 · 20.65% | 73 · 12.666 · 20.88% |
| Selected development 6 | 3 · 11.472 · 17.68% | 5 · 11.951 · 19.46% |

The pilot was **enriched by past trigger and outcome**. Its two rescues (#52, #74) are the only score changes in the full 90. On the other 84, the rule had an opportunity in 12 requests; no answer changed correctness, total F fell 2,692 → 2,654 and Q fell 148,395 → 145,943. At the same Q64 offer the historical capped IBS is **81/90 · 11.050 · 17.65%**, Live **83/90 · 8.176 · 13.96%**. Native Q256, a different budget, is **85/90 · 25.510 · 9.31%**. The result supports a small efficiency improvement against its parent in the independent sample; it does not establish higher quality, or dominance over IBS.

[Sealed aggregate and raw hashes](gemma-q64-singleton90.json). Reproduction: n164 `results/gemma-ibs-q64-singleton-prefix-confirm84-v1/OPERATIONS.md` and `merge.py` with `main-run` and `second-run`; the final checksum manifest covers all three cohorts. CPU only replays the signed-off outputs and physical bills, no CPU model inference.

[Matched stock IBS by cohort, actual widths and EOS bills](gemma-q64-singleton-cohorts.json). For the original 30, parent / treatment / stock IBS are **25 · 12.794 · 21.59% / 25 · 12.931 · 22.12% / 28 · 10.918 · 15.55%**. For the added 60 they are **51 · 12.368 · 19.94% / 53 · 12.463 · 20.22% / 53 · 11.116 · 19.07%**. The added 60 include the two enriched pilot rescues; do not equate this split with the independent 84.

## LLaDA 2.1 fixed Q4: 90 paired requests

| Cohort | Cold-first | Frontier window | Capped IBS (historical) |
|---|---:|---:|---:|
| Frozen 90 | 22/90 · 1.256 · 27.93% | **74/90 · 1.567 · 39.45%** | 69/90 · 1.395 · 35.66% |
| Original 30 | 6/30 · 1.229 · 27.73% | 25/30 · 1.551 · 39.13% | 23/30 · 1.382 · 33.42% |
| Added 60 | 16/60 · 1.270 · 28.03% | 49/60 · 1.575 · 39.60% | 46/60 · 1.402 · 36.70% |
| Outside screen (84) | 20/84 · 1.249 · 27.87% | 68/84 · 1.566 · 39.42% | 64/84 · 1.387 · 35.57% |
| Screen (6) | 2/6 · 1.356 · 29.62% | 6/6 · 1.572 · 40.26% | 5/6 · 1.506 · 38.02% |

Only unresolved-row rank changed. At most four actual decoder rows per call; fresh arms were paired on A1 or A2, with no sample substitutions. Against its same-card parent the window rescued 52 answers and lost none. Against historical capped IBS it rescued eight and lost three. Six IBS requests hit their registered progress limit: each scores zero with zero delivered tokens, **retaining** every executed forward and projected row. They are not dropped or retried. Both subsets independently show the same direction against IBS.

Window produced 47,892 tokens in 31,729 forwards and 121,412 decoder rows vs IBS's 37,754 in 27,397 and 105,885. Higher per-request TPF here does **not** mean fewer total forwards or lower wall-clock time than IBS. This is evidence for Q4 only, not for a single winning ten-offer algorithm.

![Q4: full set and subsets, quality, macro TPF and pooled decoder TE](llada-q4-confirm90.png)

[Per-case counts and raw receipt hashes](llada-q4-confirm90.json) · [Reducer (use `--q 4`)](../../../../../../tools/frontier_llada_confirmation.py) · [Figure script](../../../../../../tools/plot_frontier_confirmation.py).

## LLaDA 2.1 fixed Q8: 90 paired requests

![Quality, macro TPF and pooled token efficiency by cohort at hard Q8](llada-q8-confirm90.png)

| Cohort | Cold-first | Frontier window | Capped IBS (historical) |
|---|---:|---:|---:|
| Frozen 90 | 44/90 · 1.964 · 19.13% | 71/90 · 2.499 · 30.81% | 72/90 · 2.364 · 29.36% |
| Original 30 | 18/30 · 1.915 · 19.02% | 22/30 · 2.437 · 30.27% | 25/30 · 2.265 · 28.36% |
| Added 60 | 26/60 · 1.989 · 19.18% | 49/60 · 2.531 · 31.09% | 47/60 · 2.414 · 29.87% |
| 84 outside the six-case screen | 39/84 · 1.953 · 19.03% | 65/84 · 2.489 · 30.67% | 66/84 · 2.349 · 29.24% |

Window rescued 27 and lost none against its paired parent. Against IBS it rescued five and lost six, with a net loss of three on the original 30. Its 5.7% higher macro TPF vs IBS is not fewer total forwards or a wall-clock speedup: the window produced 49,155 tokens in 22,372 forwards with 159,551 decoder rows; IBS produced 42,667 in 19,692 with 145,324 rows. Cold-first used 37,532 forwards. **Keep the rank as a fix for cold-first, not as a quality win over IBS.**

Both fresh arms used the same board per request, fixed seed and scorer. Their per-step meter checked all 20 layers and every request stayed within eight decoder Q. Six exploratory pairs, 42 new A1 pairs, 36 initial A3 pairs and six resumed A3 pairs cover 90 distinct inputs. The first A3 process timed out; six copies in the merged directory are hash-verified against the resume and counted only once. Unfinished attempt overhead is not a completed-request bill. Output IDs were not retained in these paired LLaDA receipts; this experiment does not establish token-by-token equivalence. The historical IBS scores come from the archived frozen scorer table, matched to the task and seed; its N, F and physical Q were separately checked against every raw request.

[Compact paired counts](llada-q8-confirm90.json) · [Receipt and historical IBS reducer](../../../../../../tools/frontier_llada_confirmation.py) · [Figure script](../../../../../../tools/plot_frontier_confirmation.py).

## LLaDA 2.1 fixed Q16: frontier width 16 versus 8

Both arms have the **same hard offer of 16**, debt policy, MASK seat count at the same planner state, zero prefix share and the same block-opening rule. Width only controls which unresolved rows get priority. The six screening cases are included in the 90 but are not independent validation.

| Cohort | Full frontier (16) | Half frontier (8) | Capped IBS (historical) |
|---|---:|---:|---:|
| Frozen 90 | **76/90 · 3.627 · 23.55%** | 71/90 · 3.632 · 20.86% | 72/90 · 3.375 · 20.54% |
| Original 30 | 26/30 · 3.460 · 23.70% | 24/30 · 3.426 · 19.93% | 23/30 · 3.189 · 19.32% |
| Added 60 | 50/60 · 3.711 · 23.48% | 47/60 · 3.735 · 21.35% | 49/60 · 3.468 · 21.17% |
| Outside screen (84) | 71/84 · 3.605 · 23.42% | 65/84 · 3.598 · 20.68% | 66/84 · 3.341 · 20.39% |
| Screen (6) | 5/6 · 3.935 · 28.57% | 6/6 · 4.108 · 30.32% | 6/6 · 3.855 · 26.21% |

The six-case screen favored the half window, but across all 90 it rescued three answers and lost eight against width 16. It also increased total work: N/F/decoder Q were 49,107/19,196/235,415 vs 42,899/14,904/182,158 for width 16. **Retain width 16.** It beats historical IBS in all three metrics on this set, including on the 84 outside the screen. The two fresh arms of each pair were run on one GPU; the A2 shard was split before launch with 14 pairs handed to H0. The verifier checks every forward's 20 actual decoder-layer widths, task/seed/prompt and receipt identities, and the union of the registered cards. No case was substituted.

![Fixed Q16 macro TPF, quality and token efficiency by cohort](llada-q16-half-confirm90.png)

[Paired receipts](llada-q16-half-confirm90.json) · [Verifier](../../../../../../tools/frontier_half_confirmation.py) · [Figure script (`--half-window`)](../../../../../../tools/plot_frontier_confirmation.py).

## DiffusionGemma fixed Q64: 90 paired requests

![Frozen 90 and three overlapping subsets; values labelled](gemma-q64-confirm90.png)

Each cell is correct answers, macro TPF, pooled decoder TE. No failures or substitutions. Stock and window were run on the same physical card per case. IBS is a historical same-task/seed comparison, not a third randomized or same-device arm.

| Cohort | Cold-first | Frontier window | Capped IBS |
|---|---:|---:|---:|
| Frozen 90 | 82/90 · 6.468 · 11.11% | 85/90 · 7.192 · 12.10% | 81/90 · 11.050 · 17.65% |
| Original 30 | 26/30 · 6.304 · 10.56% | 29/30 · 6.950 · 11.96% | 28/30 · 10.918 · 15.55% |
| Added 60 | 56/60 · 6.550 · 11.40% | 56/60 · 7.313 · 12.16% | 53/60 · 11.116 · 19.07% |
| 84 outside the six-case screen | 76/84 · 6.490 · 11.12% | 79/84 · 7.167 · 12.05% | 75/84 · 10.975 · 17.53% |

The treatment rescued #16, #22, #26 and #61, and lost #78 relative to stock. Its added-60 score did not increase. Compared with historical IBS it gained seven and lost three. The fixed-Q64 Live profile is another engineering reference (83/90, 8.176, 13.96%); native at **Q256** is a different budget (85/90, 25.510, 9.31%). Matching native's number correct on these 90 is not equivalent to matching its answers or generalization. See [baseline matrix](../shared-request/formal90/README.md).

### What bought 457 fewer forwards relative to stock?

| Measured cost across 90 | Cold-first | Frontier window |
|---|---:|---:|
| Sample F | 2,281 | 2,055 |
| Writeback-only F | 2,281 | 2,055 |
| Ordered verification F | 680 | 676 |
| Post-prefill encoder F | 80 | 79 |
| All generation F | 5,322 | 4,865 |
| Selected history-reading decoder Q | 287,644 | 265,522 |
| Delivered nonspecial tokens | 31,946 | 32,126 |

The window used **226 fewer sampling calls and 226 fewer writeback calls**. The latter still cost 111,129 decoder rows: 43,264 paid admissions, and 67,865 paid new noise IDs at still-unaccepted positions. Of 2,055 writeback calls, 1,784 paid both types and 271 paid admissions only; none paid only noise. The noise rows represent possible capacity, **not 2,055 removable calls**. The window had no edits/revocations in its receipts; this experiment has no optional prefix seats, and this is not a statement about the model's edit capability. IBS paid 3,409 decoder plus 89 encoder F; its admission-only debt, sampling and close differ, so the 1,367-F gap is not causally attributable to any single phase.

**Decision:** retain local MASK ranking as a measured improvement on the cold-first control, not the chosen Q64 production policy. It is still slower per forward than both historical IBS and Live. [Compact score and cost receipts](gemma-q64-confirm90.json) · [Physical ledger reducer](../../../../../../tools/frontier_gemma_cost.py) · [Figure script](../../../../../../tools/plot_frontier_confirmation.py).

## Does the same ranking improve the stronger Live parent?

**No on this six-case screen; do not expand it.** On the same H800, with the verified-EOS Live request as parent and the same frozen six IDs, stock scored **6/6, 8.586 TPF, 14.03% TE**, versus **5/6, 6.852 TPF, 13.26% TE** with frontier ranking. The candidate lost #13. Historical capped IBS on these cases scored **6/6, 12.100, 21.02%**. The treatment used fewer decoder Q (10,054 to 8,575) yet needed more forwards (168 to 194) and delivered fewer nonspecial tokens (1,411 to 1,137). The H800 stock output on #7 differed from the archived Live run; use the fresh same-card stock as the causal control. This test is distinct from the cold-first comparison above. [Sealed metrics and per-case bills](gemma-q64-live-six.json).

## Can an unaccepted row wait for its next actual selection?

Only a position that was unaccepted both before and after a draw, and whose native noise ID changed, can wait. The sampler keeps the **new** ID. Until its next physical projection, the old K/V column is removed from the tensors used by attention in all 30 layers. A real admission, edit or revocation still incurs immediate hard writeback. Any remaining hidden positions must be paid under the fixed cap before ordered close.

| Fixed offer, same six cases | Frontier parent | With noise-only KV isolation | Historical capped IBS |
|---:|---:|---:|---:|
| 32 | 5/6 · 4.562 · 14.90% | 6/6 · 4.727 · 15.30% | 6/6 · 5.882 · 12.18% |
| 64 | 6/6 · 7.537 · 13.21% | 6/6 · 10.161 · 17.21% | 6/6 · 12.100 · 21.02% |

**Exposure only, not a passed #7 gate or a 90-case result.** The original gate required ordinary repayment, continued physical isolation and forced pre-close repayment on the same real request. #7 did not cover all three at either offer. Across the six real requests, 2/6 at Q32 and 1/6 at Q64 actually had a stale column excluded while another row was projected; other quarantined rows could be selected and refreshed immediately. Neither offer needed a forced pre-close refresh on these six. The separately registered synthetic GPU tests covered the ordinary and pre-close boundaries on both boards (30 layers, real CUDA operations), not language-model quality. Any 90-case confirmation must report these separately and keep the original six distinct from the remaining 84. [Exposure receipts](gemma-quarantine-six.json) · [Request adapter](../../gemma_reject_kv_quarantine.py) · [GPU boundary test](../../../../../../tests/gemma_reject_kv_quarantine_boundary.py).

### Frozen 90: delayed noise-only writes

Same-card treatment/control pairs; historical IBS uses the same cases, seeds and decoder cap. Cells show correct / macro TPF / pooled decoder TE. The native Q256 reference (85/90, 25.510, 9.31%) is not a same-budget comparator.

| Fixed Q | Cohort | Frontier parent | Defer + isolate KV | Capped IBS |
|---:|---|---|---|---|
| 32 | Frozen 90 | 82 / 4.518 / 14.43% | 77 / 5.585 / 18.22% | 79 / 6.840 / 19.33% |
| 32 | Original 30 | 30 / 4.326 / 13.92% | 24 / 5.139 / 16.71% | 28 / 6.745 / 20.20% |
| 32 | Added 60 | 52 / 4.614 / 14.68% | 53 / 5.809 / 19.09% | 51 / 6.888 / 19.02% |
| 32 | Outside screen (84) | 77 / 4.515 / 14.41% | 71 / 5.647 / 18.38% | 73 / 6.908 / 20.50% |
| 64 | Frozen 90 | 85 / 7.192 / 12.10% | 82 / 9.543 / 16.61% | 81 / 11.050 / 17.65% |
| 64 | Original 30 | 29 / 6.950 / 11.96% | 27 / 9.192 / 16.03% | 28 / 10.918 / 15.55% |
| 64 | Added 60 | 56 / 7.313 / 12.16% | 55 / 9.719 / 16.91% | 53 / 11.116 / 19.07% |
| 64 | Outside screen (84) | 79 / 7.167 / 12.05% | 76 / 9.499 / 16.58% | 75 / 10.975 / 17.53% |
| 128 | Frozen 90 | 82 / 9.894 / 9.86% | 82 / 14.708 / 14.19% | 79 / 16.408 / 14.69% |
| 128 | Original 30 | 29 / 9.868 / 9.79% | 30 / 14.618 / 14.38% | 25 / 16.470 / 14.33% |
| 128 | Added 60 | 53 / 9.907 / 9.90% | 52 / 14.752 / 14.10% | 54 / 16.377 / 14.88% |
| 128 | Outside screen (84) | 76 / 9.890 / 9.87% | 76 / 14.735 / 14.17% | 73 / 16.248 / 14.68% |

![Same-budget comparison on frozen 90](gemma-quarantine90.png)

Do not adopt this as a lossless default. Q32 lost six of the parent's correct answers on the original 30 (net), despite scoring one more on the added 60. At Q64, the candidate scored one more than IBS, but its macro TPF was lower even with 3,483 total generation forwards versus IBS's 3,498: N also differed (32,348 versus 34,605) and the reported TPF is a per-request mean. At Q128 the candidate matched the parent's correct count, with two rescued and two lost; it traded higher score for lower TPF versus IBS. Formal confirmation does not retroactively pass the separate original #7 boundary gate.

[Counts, exposure and matched gains/losses for each cohort](gemma-quarantine90.json) · [Physical recheck of 90 cases per offer](../../../../../../tools/verify_gemma_quarantine90.py) · [Plotter](../../../../../../tools/plot_frontier_confirmation.py) (`--quarantine`).

## DiffusionGemma Q256: fill the current head on a partial writeback

Only when one head is active, its context is fully available, the original call would only repay partial writeback, and the whole valid head fits in Q256, fill its remaining rows and sample it in that same forward. This is not the earlier switch that only makes already-projected full-block writes eligible for sampling.

| Frozen cohort | Writeback control | Fill head | Native Q256 (historical) |
|---|---:|---:|---:|
| All 90 | 86/90 · 12.708 · 8.54% | 84/90 · 19.645 · 8.32% | 85/90 · 25.510 · 9.31% |
| Original 30 | 29/30 · 11.897 · 8.05% | 28/30 · 19.177 · 7.98% | 28/30 · 24.284 · 8.87% |
| Added 60 | 57/60 · 13.114 · 8.78% | 56/60 · 19.879 · 8.48% | 57/60 · 26.123 · 9.52% |
| Outside screen (84) | 80/84 · 12.802 · 8.54% | 78/84 · 19.759 · 8.38% | 79/84 · 25.777 · 9.36% |
| Screen (6) | 6/6 · 11.390 · 8.39% | 6/6 · 18.049 · 7.22% | 6/6 · 21.776 · 8.33% |

Fill head reduces total generation F from 2,972 to 1,679 vs its paired parent, while decoder Q rises from 368,130 to 369,055. Native used 1,397 F and 336,896 decoder Q. **Do not adopt fill head as a substitute for native Q256.** The historical native endpoint is not a third fresh run on every card. The first six paired arms ran on the same H0 in separate runs; each subsequent case used fresh control and treatment on one card.

![Q256 quality, macro TPF and pooled decoder TE](gemma-q256-fill90.png)

[Per-case counters and hashes](gemma-q256-fill90.json) · [Verifier](../../../../../../tools/gemma_fill_confirmation.py) · [Plotter (`--fill-head`)](../../../../../../tools/plot_frontier_confirmation.py). The verifier checks physical forward counts/widths, distinguishes prompt from generation encoder, and includes only the registered three 28-case shards and the original six.

### Q256 follow-up: combine the final writeback and the required verification

All 90 paired requests returned exactly the same delivered token IDs and verification-logit hashes; all 167 full-head verifications were retained. Generation F fell from 1,679 to 1,512 and decoder Q from 369,055 to 365,727. The result was **84/90 · 22.283 TPF · 8.39% TE** versus **84/90 · 19.645 · 8.32%** before fusion. Native Q256 remains stronger (**85/90 · 25.510 · 9.31%**). The verification implementation was constant; the visibility *audit* used its original certificate for 77 cases and a layer-aware certificate for the 13 cases completed on A3. This is not evidence that every case passed both checks. [Full comparison, plot and evidence](q256-verify/README.md).
