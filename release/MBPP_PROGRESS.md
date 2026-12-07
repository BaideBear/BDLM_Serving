# MBPP: full-set throughput and quality

500 unique test tasks, frozen 3-shot prompts, 512 new-token cap. The timed FIFO
includes repeats. Official code scoring uses the first answer for each task and
runs separately. No paired speedup or quality claim is available yet.

| Model | Arm | Maximum BS | Timed requests | Non-special tokens/s | M2T/forward | Q rows/forward | Total T2T | Official score |
|---|---|---:|---:|---:|---:|---:|---:|---|
| SDAR | Mixed-Q greedy, 0% | 16 | 512 | 411.82 | 28.78 | 140.59 | 0 | Pending |

Source: n164 `runtime/other-eval-sdar-LIk9JJFs/mbpp-mixedq/bs16/sdar-gsm/receipt.json`.
