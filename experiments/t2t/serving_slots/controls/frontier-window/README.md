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
