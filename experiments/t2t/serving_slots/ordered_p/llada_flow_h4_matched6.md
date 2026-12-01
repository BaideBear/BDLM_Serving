# H4 matched six: combined vs same-card stock Flow W1/W2

Indices **68, 72, 76, 80, 84, 88**; frozen seeds 17068…17088; combined input
hash equals both Flow prompt hashes on every case (`all_same_input=true`,
`all_same_seed=true`). W1 was missing for these six on H4, so only stock W1
was run fresh on H4 (six instances, existing W1 port/adapter unchanged;
`exact_history=true` on all six). W2 used the complete H4 per-question
reference. The combined candidate was not rerun. Six cases only; not a 90
result and not an algorithm search.

## Q64 combined (2B) vs stock Flow W2 — the 2B vs Flow gap

| # | combined N / F / Q | flow N / F / Q | TPF c / f | gap | N effect | F effect | dN / dF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 68 | 2048 / 814 / 51908 | 2048 / 452 / 28928 | 2.516 / 4.531 | -2.015 | +0.000 | -2.015 | +0 / +362 |
| 72 | 169 / 8 / 479 | 169 / 10 / 640 | 21.125 / 16.900 | +4.225 | +0.000 | +4.225 | +0 / -2 |
| 76 | 63 / 4 / 170 | 63 / 4 / 256 | 15.750 / 15.750 | +0.000 | +0.000 | +0.000 | +0 / +0 |
| 80 | 591 / 41 / 2608 | 577 / 29 / 1856 | 14.415 / 19.897 | -5.482 | +0.483 | -5.965 | +14 / +12 |
| 84 | 250 / 20 / 1216 | 250 / 12 / 768 | 12.500 / 20.833 | -8.333 | +0.000 | -8.333 | +0 / +8 |
| 88 | 212 / 15 / 958 | 212 / 12 / 768 | 14.133 / 17.667 | -3.533 | +0.000 | -3.533 | +0 / +3 |

Aggregate: mean TPF combined **13.406**, W2 **15.930**, gap **-2.523**.
N effect **+0.080**, F effect **-2.604**; sums dN **+14**, dF **+383**, dQ **+24123**.

**Answer for 2B vs Flow W2:** the TPF deficit is **not from delivering fewer N** — the
combined delivers slightly more N (N effect positive; +14 N over six). It is
from **extra F**: the F effect is -2.604 of the -2.523 gap
(≈103% of the negative gap; the small positive N effect
offsets ≈3%). The extra +383 F over six carries
+24123 extra decoder Q.

## Q32 combined vs stock Flow W1

| # | combined N / F / Q | flow N / F / Q | TPF c / f | gap | N effect | F effect | dN / dF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 68 | 2048 / 645 / 18919 | 2048 / 891 / 28512 | 3.175 / 2.299 | +0.877 | +0.000 | +0.877 | +0 / -246 |
| 72 | 169 / 14 / 376 | 169 / 15 / 480 | 12.071 / 11.267 | +0.805 | +0.000 | +0.805 | +0 / -1 |
| 76 | 63 / 6 / 138 | 63 / 6 / 192 | 10.500 / 10.500 | +0.000 | +0.000 | +0.000 | +0 / +0 |
| 80 | 587 / 56 / 1514 | 577 / 45 / 1440 | 10.482 / 12.822 | -2.340 | +0.222 | -2.562 | +10 / +11 |
| 84 | 250 / 32 / 764 | 275 / 43 / 1376 | 7.812 / 6.395 | +1.417 | -0.581 | +1.999 | -25 / -11 |
| 88 | 212 / 32 / 912 | 222 / 25 / 800 | 6.625 / 8.880 | -2.255 | -0.400 | -1.855 | -10 / +7 |

Aggregate: mean TPF combined **8.444**, W1 **8.694**, gap **-0.249**.
N effect **-0.127**, F effect **-0.123**; sums dN **-25**, dF **-240**, dQ **-10177**.
At Q32 the combined uses fewer F but also delivers fewer N; both contribute
roughly half of the small TPF loss. This is not the 2B-vs-Flow question.

## Actual-record counts

- W1 stock six: `dirty_closes=0`, `dirty_close_rows=0`, `step_bound=0` on all six;
  terminal closes 1 each; paid M2T/T2T are in `counts.w1`.
- W2 six: every tick has `physical_width=64`; multi-block (`open=2`) ticks
  68:98, 72:8, 76:3, 80:21, 84:10, 88:8;
  single-block ticks
  68:354, 72:2, 76:1, 80:8, 84:2, 88:4.
  W2 ticks do not expose a dirty-only flag; not inferred.
- Combined Q64: `dense_joint_F` / `dense_joint_Q`, `wb_sample_F` / `wb_sample_rows`,
  `wb_edits`, `wb_blocks` per case in `counts.combined`. Q32 combined has
  `ordinary_F/Q` only and `wb_sample_F=0`.

## Handoff / files

- W1 fresh run: `/data1/project_data/gx-erqw-20261123/results/llada-flow-w1-port-h4-matched6-v1`
  (`case-68..88.json`, `complete.json`, `w1-worker.jsonl`); H4 holder restored
  `--timeout 180`, sole PID 3775435, receipt `holder-restore-independent.json`.
- W2 source: `/data1/project_data/gx-erqw-20261123/results/llada-flow-active-w2-h4-v1`.
- Combined source: `.../llada-combined-move-H4.Eh3Bii1h/H4/worker.jsonl`.
- This file: `llada_flow_h4_matched6.json`; runner `llada_flow_h4_matched6.py`;
  launcher `llada_flow_h4_matched6.sh`.
