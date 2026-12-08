# MBPP: full-set throughput and quality

500 unique test tasks, frozen 3-shot prompts, 512 new-token cap. The timed FIFO
includes repeats. Official code scoring uses the first answer for each task and
runs separately. All five SDAR throughput pairs are complete. At BS256 Mixed-Q
delivers 1.49x native throughput; the BS256 quality comparison is not included
in this timing run.

| Model | Arm | Maximum BS | Timed requests | Non-special tokens/s | M2T/forward | Q rows/forward | Total T2T | Official score |
|---|---|---:|---:|---:|---:|---:|---:|---|
| SDAR | Mixed-Q greedy, 0% | 16 | 512 | 411.82 | 28.78 | 140.59 | 0 | Pending |
| SDAR | Native | 16 | 512 | 268.01 | 14.76 | 482.17 | n/a | Pending |
| SDAR | Mixed-Q greedy, 0% | 32 | 512 | 444.50 | 55.72 | 271.79 | 0 | Pending |
| SDAR | Native | 32 | 512 | 303.42 | 29.16 | 1003.88 | n/a | Pending |
| SDAR | Mixed-Q greedy, 0% | 64 | 512 | 462.10 | 91.13 | 438.65 | 0 | Pending |
| SDAR | Native | 64 | 512 | 318.02 | 49.87 | 1773.68 | n/a | Pending |
| SDAR | Mixed-Q greedy, 0% | 128 | 512 | 435.58 | 144.40 | 795.74 | 0 | Pending |
| SDAR | Native | 128 | 512 | 308.56 | 75.77 | 2762.30 | n/a | Pending |
| SDAR | Mixed-Q greedy, 0% | 256 | 1,024 | 468.97 | 313.35 | 1719.86 | 0 | Pending |
| SDAR | Native | 256 | 1,024 | 315.04 | 135.11 | 5069.66 | n/a | Pending |

### SDAR capacity follow-up

The original largest-prompt times batch estimate blocked BS128 before GPU
execution. Using the largest resident subset of the exact frozen FIFO (all
items budgeted up to the full 512-token cap), the two BS128 arms completed
with a shared 171,168-row pool.

At BS256 the exact FIFO still requires 342,304 rows, exceeding the old
325,812-row estimate. The original failure was a preflight rejection, not an
observed CUDA OOM. The BS256 pair keeps the memory check and increases
the configured fraction from 0.80 to 0.835 on both arms. Each requests
342,304 KV rows; both receipts confirm the effective allocation before warmup.
The estimate at 79.64 GiB with the existing 4 GiB reserve is 344,012 rows.
Both use the existing 2 GiB FlashInfer workspace setting and the same
frozen queue of 256 warmup and 1,024 timed requests (`batch=256`, `cap=512`).
Both exported all 1,024 timed outputs. Mixed-Q finished in 129.51 s and
delivered 60,737 non-special tokens; native finished in 180.65 s and delivered
56,911. Throughput improved by 48.86%, while wall time for the same queue fell
by 28.31%. The throughput ratio includes the difference in output length.
Full-width decoder forwards were 132/237 for Mixed-Q and 286/555 for native,
including the drain period in the denominators. Native does not expose T2T
counts in this receipt; `n/a` is not an observed zero.

The BS256 launch uses `SDAR_PAIRED_FIFO_KV_POOL=1`,
`SDAR_MEM_FRACTION_STATIC=0.835`, `SDAR_GPU_MEMORY_GB=79.64`, and
`SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648` with
`release/sdar_gsm/run_lane.sh <arm> <gpu> <new-lane-dir> 256`.

Receipts under n164 `runtime/`:

- BS16/32/64: `other-eval-sdar-LIk9JJFs/mbpp-{mixedq,native}/bs{16,32,64}/sdar-gsm/receipt.json`
- BS128: `realbench-missing-LxikE4QS/mbpp-{mixedq,native}-bs128/bs128/sdar-gsm/receipt.json`
- BS256: `realbench-sdar-mbpp-bs256-6lKbvxbP/{mixedq,native}/bs256/sdar-gsm/receipt.json`,
  with per-arm `handoff.json` one directory above. Both confirmed holder
  restoration (Mixed-Q GPU 0, native GPU 4). Queue SHA-256:
  `9b5d3a69037b60787220731fd59f80ffb6ad0ff986c367c0c5e89c1689e4bb7a`.
