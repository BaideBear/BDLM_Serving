# HumanEval: full-set throughput and quality

SDAR-8B-Chat-b32, H800, 0-shot, 512 new-token cap. Runtime includes every
request in the formal FIFO. Offline pass@1 uses only the first occurrence of
each of the 164 tasks; no code evaluation takes place during timing.

| Arm | Maximum BS | Warmup requests | Timed requests | Non-special tokens/s | M2T/forward | Q rows/forward | Total T2T | Official pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Native SGLang | 16 | 256 | 176 | 483.13 | 16.54 | 467.02 | n/a | Pending |
| Native SGLang | 32 | 256 | 192 | 499.82 | 31.02 | 951.35 | n/a | Pending |
| Native SGLang | 64 | 256 | 256 | 510.17 | 48.92 | 1590.12 | n/a | Pending |
| Native SGLang | 128 | 256 | 512 | 499.73 | 89.25 | 3067.48 | n/a | Pending |
| Native SGLang | 256 | 256 | 1024 | 485.96 | 157.71 | 5530.07 | n/a | Pending |
| Mixed-Q greedy, 0% | 16 | 256 | 176 | 821.13 | 30.60 | 138.64 | 0 | Pending |
| Mixed-Q greedy, 0% | 32 | 256 | 192 | 1000.84 | 54.05 | 238.81 | 0 | Pending |
| Mixed-Q greedy, 0% | 64 | 256 | 256 | 1027.81 | 80.71 | 397.09 | 0 | Pending |
| Mixed-Q greedy, 0% | 128 | 256 | 512 | 1002.66 | 131.90 | 704.34 | 0 | Pending |
| Mixed-Q greedy, 0% | 256 | 256 | 1024 | 1041.76 | 290.81 | 1544.28 | 0 | Pending |

Source: n164 `runtime/other-eval-sdar-LIk9JJFs/humaneval-mixedq/bs*/sdar-gsm/receipt.json`,
`summary.measurement`. The directory name is historical; check
`caliber.dataset`, `caliber.k_shot`, and the workload hash to identify the test.
Native uses the sibling `humaneval-native` directory. At BS16 through BS256,
Mixed-Q delivered 1.70x, 2.00x, 2.01x, 2.01x and 2.14x the matching native
throughput. All ten offline input bundles contain the 164 unique first-pass
answers. These are speed comparisons only; official pass@1 is pending.

## LLaDA2.1-mini

| Arm | Maximum BS | Warmup requests | Timed requests | Non-special tokens/s | Official pass@1 |
|---|---:|---:|---:|---:|---|
| Native SGLang | 16 | 256 | 176 | 1084.05 | Pending |
| Native SGLang | 32 | 256 | 192 | 1416.39 | Pending |

Source: n164 `runtime/other-eval-llada-T60sGQ3P/humaneval-native/bs*/native-gsm/summary.json`.
This native runner does not export physical forward, M2T, T2T or Q counters.
