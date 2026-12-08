# HumanEval: full-set throughput and quality

SDAR-8B-Chat-b32, H800, 0-shot, 512 new-token cap. Runtime includes every
request in the formal FIFO. Offline pass@1 uses only the first occurrence of
each of the 164 tasks; no code evaluation takes place during timing.

| Arm | Maximum BS | Warmup requests | Timed requests | Non-special tokens/s | M2T/forward | Q rows/forward | Total T2T | Official pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Native SGLang | 16 | 256 | 176 | 483.13 | 16.54 | 467.02 | n/a | 90/164 |
| Native SGLang | 32 | 256 | 192 | 499.82 | 31.02 | 951.35 | n/a | 87/164 |
| Native SGLang | 64 | 256 | 256 | 510.17 | 48.92 | 1590.12 | n/a | 87/164 |
| Native SGLang | 128 | 256 | 512 | 499.73 | 89.25 | 3067.48 | n/a | 86/164 |
| Native SGLang | 256 | 256 | 1024 | 485.96 | 157.71 | 5530.07 | n/a | 86/164 |
| Mixed-Q greedy, 0% | 16 | 256 | 176 | 821.13 | 30.60 | 138.64 | 0 | 74/164 |
| Mixed-Q greedy, 0% | 32 | 256 | 192 | 1000.84 | 54.05 | 238.81 | 0 | 74/164 |
| Mixed-Q greedy, 0% | 64 | 256 | 256 | 1027.81 | 80.71 | 397.09 | 0 | 79/164 |
| Mixed-Q greedy, 0% | 128 | 256 | 512 | 1002.66 | 131.90 | 704.34 | 0 | 78/164 |
| Mixed-Q greedy, 0% | 256 | 256 | 1024 | 1041.76 | 290.81 | 1544.28 | 0 | 76/164 |

Source: n164 `runtime/other-eval-sdar-LIk9JJFs/humaneval-mixedq/bs*/sdar-gsm/receipt.json`,
`summary.measurement`. The directory name is historical; check
`caliber.dataset`, `caliber.k_shot`, and the workload hash to identify the test.
Native uses the sibling `humaneval-native` directory. At BS16 through BS256,
Mixed-Q delivered 1.70x, 2.00x, 2.01x, 2.01x and 2.14x the matching native
throughput. All ten offline input bundles contain the 164 unique first-pass
answers. All were scored offline by the pinned official HumanEval evaluator,
using the unmodified completion string. The benchmark counts code that does
not run as a failure, including prose or markup in the completion. This is
not a code-block extraction metric. Per-task results and hashes are in
`results/humaneval/sdar/`. Mixed-Q passes 8 to 16 fewer tasks at matched BS.

## LLaDA2.1-mini

| Arm | Maximum BS | Warmup requests | Timed requests | Non-special tokens/s | M2T/forward | Q rows/forward | Official pass@1 |
|---|---:|---:|---:|---:|---:|---:|---|
| Native SGLang | 16 | 256 | 176 | 1084.05 | n/a | n/a | 0/164 |
| Mixed-Q, 10% | 16 | 256 | 176 | 1860.30 | 50.75 | 318.84 | 0/164 |
| Native SGLang | 32 | 256 | 192 | 1416.39 | n/a | n/a | 0/164 |
| Mixed-Q, 10% | 32 | 256 | 192 | 2585.82 | 87.55 | 439.51 | 0/164 |
| Native SGLang | 64 | 256 | 256 | 1672.78 | n/a | n/a | 0/164 |
| Mixed-Q, 10% | 64 | 256 | 256 | 3570.64 | 164.23 | 796.32 | 0/164 |
| Native SGLang | 128 | 256 | 512 | 2038.29 | n/a | n/a | 0/164 |
| Mixed-Q, 10% | 128 | 256 | 512 | 3997.15 | 287.97 | 1449.76 | 0/164 |
| Native SGLang | 256 | 512 | 1024 | 2092.97 | n/a | n/a | 0/164 |
| Mixed-Q, 10% | 256 | 512 | 1024 | 4531.70 | 541.65 | 2616.87 | 0/164 |

Source: n164 `runtime/other-eval-llada-T60sGQ3P/humaneval-native/bs*/native-gsm/summary.json`.
This native runner does not export physical forward, M2T, T2T or Q counters.
Mixed-Q speed is from the sibling `humaneval-mixedq/bs*/b*/n*/1-tuned_decoder_moe/summary.json`;
T2T is not exported. Quality is based on the original generated token IDs in
both arms. At each batch size, all 164 completions were nonempty. Joining the raw
completion to the problem and tests produced a Python syntax error in every
case (`ast.parse`, no code execution in this diagnostic). Between 153 and 158
completions per configuration included Markdown fences. Official pass@1 is
zero for these raw completions; it does not establish that every extracted
algorithm is incorrect. No answer was cleaned or rescored to replace this metric.
See `results/humaneval/llada/` for scores, FIFO hashes and score guest hashes.
