# Prefer unresolved rows within one local frontier window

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
