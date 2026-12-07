# SDAR GSM8K, greedy decoding on both arms

Measured on n164 H800. Full GSM8K test set, 5-shot, cap 512. BS16 is
the maximum number of concurrent requests. Exclude 256 warmup requests.
Speed counts all 1,328 timed requests; score only the first 1,319 unique
questions. No scoring or text normalization runs inside the timer.

| BS16 | Native SGLang | Mixed-Q (0% time margin) |
|---|---:|---:|
| Delivered non-special tokens/s | 383.59 | 525.03 |
| M2T per decoder forward | 21.59 | 34.37 |
| Actual Q per decoder forward | 507.60 | 140.66 |
| T2T count | unavailable | 0 |
| Official strict correct | 136 | 194 |
| Numeric audit v1 correct (not official) | 1,188 | 1,148 |

The two arms use argmax over unfiltered logits, the associated softmax
probability, strict `p > 0.9`, and one `topk(1)` fallback per eligible B32
block with no hit. Mixed-Q alone limits eligible positions to its paid
rows. Its existing gain and time tables are unchanged, not recalibrated on
greedy trajectories. These results do not establish that the remaining
quality difference comes from any specific component.

Official scores call the pinned `grade-school-math` scorer directly.
`audit_numeric.py` instead normalizes only the completion and then calls the
same pinned scorer. Tiers in order: `####`, numeric `\boxed{}`, `answer is`,
last numeric literal; take the last match within the first matching tier.
The auditable v1 count for native differs by one from an earlier exploratory
extractor. Use the same audit version for both arms.

Input receipts under n164's `gx-erqw-20261123/runtime`:

- `gsm8k-sdar-r2-ikjKfMjb/native/bs16/sdar-gsm/receipt.json`
- `gsm8k-sdar-greedy-mDF5kBp7/mixedq/bs16/sdar-gsm/receipt.json`

Per-question records on n32 in `~/sdar-gsm-score-2pKqKpPh`:
`audit-v1-sdar-dec08/0-rows.jsonl` and
`audit-v1-sdar-greedy-bs16/0-rows.jsonl`, with hashes in their summaries.
Older stochastic Mixed-Q runs are not comparable formal arms.
