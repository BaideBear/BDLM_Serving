# BDLM Serving TP2 Mixed-Q efficiency

This release records the TP2 speed matrix for `n164` physical GPUs 0 and 4
(NVLink pair) after the 2026-12-17 Mixed-Q runtime optimization pass.

## Scope

- Workloads: ShareGPT-1024, LongBench-1024, WildChat-1024.
- Models: SDAR-30B-A3B and LLaDA 2.1-mini. LLaDA 2.0-mini is intentionally
  excluded from TP2; its historical single-card results remain part of the
  frozen TP1 main matrix.
- Methods: optimized Mixed-Q and unmodified upstream SGLang 0.5.9 native.
- Batch sizes: `1, 2, 4, 8, 16, 32, 64, 128, 256`.
- Metrics: global and rank-0 decode CUDA throughput, delivered tokens per
  decode forward (TPF), and delivered tokens per executed query row
  (token efficiency). The CSV retains the runtime's M2T-based TPF separately.

The ShareGPT native baselines for SDAR-30B and LLaDA 2.1 reuse the unchanged
upstream SGLang measurements from the 2026-12-16 TP2 archive. Every Mixed-Q
point and every LongBench/WildChat native point was measured in this release.
The historical LLaDA 2.1 Mixed-Q rows in the 2026-12-16 archive recorded 10%
time headroom and are not used as 0% controls.

**Time headroom is fixed at 0% for every formal run.** SDAR invokes the runner
with `--headroom-percent 0` and records `headroom_percent=0`. LLaDA exports
`BDLM_ABLATION_HEADROOM_PERCENT=0` and `SCHEDULER_PRICE_TIME_HEADROOM=1.00`,
and each summary records `time_headroom=1.0`.

### Queue and warmup

Every formal arm measures 256 requests at BS1–8 and 1,024 requests at
BS16–256 with output cap 512. Warmup requests are inherited from the frozen
main-table protocol:

| Arm | BS1–8 | BS16 | BS32 | BS64 | BS128 | BS256 |
|---|---:|---:|---:|---:|---:|---:|
| SDAR Mixed-Q | 4×BS | 4×BS | 4×BS | 4×BS | 256 | 256 |
| SDAR native | 64 | 256 | 256 | 256 | 256 | 512 |
| LLaDA Mixed-Q | 4×BS | 4×BS | 4×BS | 4×BS | 256 | 512 |
| LLaDA native | 64 | 256 | 256 | 256 | 256 | 512 |

## Optimization summary

1. **Vocabulary-parallel sampled logits** (`bdlm_serving/runtime/tp_logits.py`):
   each TP rank projects only its local vocabulary shard, then exchanges packed
   per-row max/sum/token-id statistics. The implementation follows the SGLang
   shard layout, including added vocabulary and padding, and scales to TP2,
   TP4 and larger TP groups.
2. **Fused RoPE/KV cache write** (`mixedq_srt.py` /
   `mixedq_request_srt.py`): supported TP2/TP4 paths use SGLang's fused set-KV
   operation for the bound Mixed-Q write-before-read plan and skip the
   duplicate explicit KV write.
3. **Piecewise MLP CUDA Graph** (`mixedq_mlp_graph.py`): captures the static
   MLP portion of sampled decoder waves in fixed row buckets while leaving
   dynamic Mixed-Q attention eager. It is enabled through BS8 for the MoE
   models and disabled for BS16+ and dense SDAR-8B after measured regressions.

The core optimizations do not hard-code TP2. The logits reduction accepts an
arbitrary TP world size, and the graph wrapper uses the active SGLang TP
communication group and graph-capture context.

## Artifacts

- `artifacts/tp2-speed-results.csv`: the complete 108-row machine-readable
  matrix.
- `artifacts/zero-headroom-ab-summary.csv`: paired 0%-headroom optimization
  confirmation.
- `artifacts/audit.json`, `artifacts/SHA256SUMS`: final consistency audit and
  artifact digests.
- `artifacts/results.html`: self-contained charts and exact tables for all datasets,
  models, methods and batch sizes.
- `collect_all.py`, `report.py`, `verify_speed.py`, `build_artifacts.sh`:
  collection, HTML rendering and final audit.

Raw request ledgers, outputs, logs and TP2 TimeDB inputs remain on
`n164` under
`/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261217-efficiency-v1/`.

## Zero-headroom optimization confirmation

Short paired runs use the same frozen queue, cap 512, and 0% time headroom.
BASE disables MLP CUDA Graph, distributed sampled logits, and fused KV write;
OPTIMIZED uses the registered defaults.

| Model | BS | Base 全局 | Opt 全局 | 全局加速 | Base Decode CUDA | Opt Decode CUDA | Decode 加速 | 输出 SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LLaDA 2.1-mini | 1 | 75.38 | 175.78 | 2.332× | 80.58 | 204.33 | 2.536× | 相同 |
| LLaDA 2.1-mini | 8 | 527.80 | 680.02 | 1.288× | 613.56 | 834.98 | 1.361× | 相同 |
| LLaDA 2.1-mini | 64 | 2,034.59 | 2,043.38 | 1.004× | 2,975.74 | 2,997.89 | 1.007× | 相同 |

LLaDA 2.1 三点的计数和输出哈希完全一致。SDAR-30B 的 ShareGPT 九档交付
序列与旧版逐条一致。

## Full-matrix summary

The complete 108-row matrix is in `artifacts/tp2-speed-results.csv`. Every
Mixed-Q row passed the 0% time-headroom audit and records `ranks_agree=true`.
Mixed-Q beats native SGLang in global throughput at 52 of the 54 points; the
two exceptions are SDAR-30B at BS1 on ShareGPT and WildChat. The final audit
has no errors.

| Model | Dataset | Points | Mixed-Q global speedup range | Geomean global | Geomean Decode CUDA | BS1 global | BS256 global |
|---|---|---:|---:|---:|---:|---:|---:|
| SDAR-30B-A3B | ShareGPT | 9 | 0.938–2.467× | 1.598× | 1.654× | 77.35 tok/s | 1,931.23 tok/s |
| SDAR-30B-A3B | WildChat | 9 | 0.755–2.302× | 1.512× | 1.581× | 75.43 tok/s | 1,884.42 tok/s |
| SDAR-30B-A3B | LongBench | 9 | 1.671–2.406× | 2.078× | 1.848× | 74.59 tok/s | 1,110.73 tok/s |
| LLaDA 2.1-mini | ShareGPT | 9 | 1.337–2.532× | 1.914× | 2.390× | 170.80 tok/s | 3,876.61 tok/s |
| LLaDA 2.1-mini | WildChat | 9 | 1.287–2.534× | 1.949× | 2.421× | 155.99 tok/s | 3,452.22 tok/s |
| LLaDA 2.1-mini | LongBench | 9 | 1.318–2.580× | 1.933× | 2.723× | 144.18 tok/s | 2,369.91 tok/s |

The biggest remaining gap is SDAR-30B BS1: its WildChat decode CUDA path is
slower than native, while LongBench’s Mixed-Q global throughput still wins
through lower host overhead. The ShareGPT tables below give the batched
trajectory; `artifacts/results.html` contains all three workloads.

## Residual low-batch gap and rejected fusion

At SDAR-30B BS1, Mixed-Q forwards are still about 17.0–17.6 ms of decode CUDA
time versus 11.4–11.7 ms for native SGLang. The remaining gap is in the
forward execution path: Mixed-Q has a piecewise MLP graph while dynamic
attention and inter-layer communication stay eager, whereas native SGLang
replays its full diffusion graph.

A short TP2 ShareGPT BS1 smoke A/B tested FlashInfer
`enable_flashinfer_allreduce_fusion` (FlashInfer workspace creation succeeded).
With the same four measured requests and one warmup request, the control and
fusion arms measured 10.762 / 10.609 s wall time, 10.070 / 9.957 s forward
CUDA, 587 / 553 decode forwards and 17,176 / 16,011 query rows. Per-forward
CUDA time was 17.15 / 18.00 ms. Three of the four output token sequences
changed; their first differences occurred at tokens 30, 53 and 186. The experiment
is rejected and the default stays off. No result is selected from this smoke
test; the published 108-row matrix is the frozen concurrent sweep above.

## ShareGPT results

All Mixed-Q points record `time_headroom_pct=0` (LLaDA internal
`time_headroom=1.0`) and `ranks_agree=true`.

### SDAR-30B-A3B

| BS | Mixed-Q 全局 | Native 全局 | 加速 | Mixed-Q Decode CUDA | Native Decode CUDA | 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 77.35 | 82.45 | 0.938× | 82.79 | 118.11 | 0.701× |
| 2 | 143.24 | 123.96 | 1.156× | 156.45 | 139.11 | 1.125× |
| 4 | 248.08 | 183.67 | 1.351× | 278.56 | 202.47 | 1.376× |
| 8 | 370.49 | 242.38 | 1.529× | 427.41 | 271.07 | 1.577× |
| 16 | 562.06 | 357.28 | 1.573× | 671.13 | 412.13 | 1.628× |
| 32 | 916.46 | 504.50 | 1.817× | 1,205.61 | 610.61 | 1.974× |
| 64 | 1,270.98 | 660.15 | 1.925× | 1,796.60 | 844.43 | 2.128× |
| 128 | 1,644.37 | 735.39 | 2.236× | 2,528.12 | 948.74 | 2.665× |
| 256 | 1,931.23 | 782.79 | 2.467× | 2,972.22 | 1,002.18 | 2.966× |

### LLaDA 2.1-mini

| BS | Mixed-Q 全局 | Native 全局 | 加速 | Mixed-Q Decode CUDA | Native Decode CUDA | 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 170.80 | 94.38 | 1.810× | 198.51 | 96.85 | 2.050× |
| 2 | 317.82 | 156.98 | 2.025× | 379.81 | 163.00 | 2.330× |
| 4 | 508.13 | 248.56 | 2.044× | 620.81 | 262.31 | 2.367× |
| 8 | 751.69 | 391.94 | 1.918× | 944.32 | 424.86 | 2.223× |
| 16 | 1,095.38 | 819.44 | 1.337× | 1,414.58 | 969.23 | 1.459× |
| 32 | 1,703.65 | 1,048.57 | 1.625× | 2,489.66 | 1,298.84 | 1.917× |
| 64 | 2,411.75 | 1,291.29 | 1.868× | 4,013.78 | 1,663.85 | 2.412× |
| 128 | 3,365.10 | 1,442.38 | 2.333× | 6,870.42 | 1,931.64 | 3.557× |
| 256 | 3,876.61 | 1,530.89 | 2.532× | 8,856.57 | 2,100.77 | 4.216× |

## Reproduction

The launcher `release/tp2_20261216/run_tp2.sh` preserves the atomic two-card
`tp2_handoff` protocol. The registered TP2 matrix covers `sdar30b` and
`llada21` only.
One holder transaction wraps each multi-batch sweep so that holder state and
kernel execution transition together.
