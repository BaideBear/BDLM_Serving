# SDAR on GSM8K: sealed KV prefix at BS16

Historical runtime control only. Both Mixed-Q rows used temperature 0.6,
top-k 20, top-p 0.95, and multinomial draws; the native row used greedy
LowConfidence. Do not use these Mixed-Q scores, throughput, or TPF as the
greedy-vs-greedy baseline. The old/new Mixed-Q token identity check below
remains valid as a same-decoder KV optimization comparison.

H800, full GSM8K 5-shot; maximum 512 output tokens; 256 warmup requests
excluded. All 1,328 timed requests contribute to speed and decoder counts;
the official `grade-school-math:dataset.py:is_correct` score counts each of
the 1,319 first-pass questions once. Scores were computed on n32, not on the
timed H800 host. Mixed-Q kept its 0% time headroom. Native was not modified.

| Arm | Delivered tokens/s | Wall seconds | M2T/F | Actual Q/F | Q/request participation | T2T | Official correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native SGLang | 383.59 | 560.85 | 21.59 | 507.60 | 32.00 | unavailable | 136/1319 |
| Prior Mixed-Q | 337.42 | 647.02 | 45.62 | 140.48 | 8.89 | 0 | 173/1319 |
| Sealed Mixed-Q | 578.59 | 377.32 | 45.62 | 140.48 | 8.89 | 0 | 173/1319 |

All 1,328 old/new Mixed-Q outputs, stops and per-request F, Q, M2T and T2T
match. Both paid 5,044 forwards and 708,581 Q for 230,121 M2T and delivered
218,316 non-special tokens. This measures a runtime improvement, not
faster progress per decoder forward. Each arm has one formal whole-queue
measurement; no run-to-run error bar is available. The comparison is within
this benchmark configuration, not a claim about checkpoint-level accuracy.

Evidence under n164 `/data1/project_data/gx-erqw-20261123/runtime/`:
`gsm8k-sdar-r2-ikjKfMjb/{native,mixedq}/bs16/sdar-gsm` and
`gsm8k-sdar-sealed-LilkHfAL/mixedq/bs16/sdar-gsm`. Pass these three
directories in that order to `release/sdar_gsm/compare_sealed.py`.
The official score files on n32 are in `/home/gx/sdar-gsm-score-2pKqKpPh/`
(`old-native.json`, `old-mixedq.json`, `new-mixedq.json`).
