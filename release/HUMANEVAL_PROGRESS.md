# HumanEval: full-set throughput and quality

SDAR-8B-Chat-b32, H800, 0-shot, 512 new-token cap. Runtime includes every
request in the formal FIFO. Offline pass@1 uses only the first occurrence of
each of the 164 tasks; no code evaluation takes place during timing.

| Arm | Maximum BS | Warmup requests | Timed requests | Non-special tokens/s | M2T/forward | Q rows/forward | Total T2T | Official pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mixed-Q greedy, 0% | 16 | 256 | 176 | 821.13 | 30.60 | 138.64 | 0 | Pending |
| Mixed-Q greedy, 0% | 32 | 256 | 192 | 1000.84 | 54.05 | 238.81 | 0 | Pending |

Source: n164 `runtime/other-eval-sdar-LIk9JJFs/humaneval-mixedq/bs*/sdar-gsm/receipt.json`,
`summary.measurement`. The directory name is historical; check
`caliber.dataset`, `caliber.k_shot`, and the workload hash to identify the test.
These are measurements, not speedups against a native baseline.
