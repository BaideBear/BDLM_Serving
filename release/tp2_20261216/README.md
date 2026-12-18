# TP2 serving experiments: SDAR-30B-A3B and LLaDA 2.1

> Historical note: the archived LLaDA 2.1 Mixed-Q runs below actually record
> `time_headroom=1.1` (10%). The launcher exported 0%, but `llada.py` then
> hard-coded 1.10. The SDAR-30B rows are 0%, and the native SGLang baselines
> are unaffected. The superseding 0%-headroom and optimized TP2 matrix is in
> [`release/tp2_20261217/`](../tp2_20261217/).

This release records the complete TP2 ShareGPT speed sweep on n164 physical GPUs 0 and 4
(NVLink pair). It compares the Mixed-Q runner with native SGLang for both models at
BS `1, 2, 4, 8, 16, 32, 64, 128, 256`.

The machine-readable result is [artifacts/sharegpt-tp2-results.csv](artifacts/sharegpt-tp2-results.csv).
The plot and exact-table report is [results.html](results.html).

## Runtime and inputs

| Item | Configuration |
|---|---|
| Host / GPUs | n164, physical GPU 0 + 4, TP2 over NVLink |
| Runtime | torch `2.9.1+cu128`, transformers `4.57.1`, FlashInfer `0.5.3`, sgl-kernel `0.3.19` |
| SDAR-30B | `JetLM/SDAR-30B-A3B-Chat-b32`, revision `c351bbc37d240aa6871f167e8f92d694281b0c22`, 61.08 GB / 64 verified files |
| LLaDA 2.1 | `/data1/model/LLaDA2.1-mini` |
| Workload | ShareGPT frozen queue, cap 512 |
| BS ≤ 8 | 256 measured requests per configuration |
| BS ≥ 16 | 1,024 measured requests per configuration |
| Native SGLang | fixed upstream 0.5.9, TP2, FlashInfer diffusion DLLM path |

The SDAR-30B checkpoint was downloaded through the registered cluster proxy and every
file was checked against the Hugging Face repository digest. Weights remain on the
cluster under `/data1/project_data/gx-erqw-20261123/models/SDAR-30B-A3B-Chat-b32`.

## Sampling design

### SDAR-30B-A3B

- Response atlas: 180 registered prompts × `native/uniform` = 360 TP2 trajectories.
  11,477 decision-state records and 48,170 budget probes were exported.
- Gain table: `(33, 33, 33, 5)` for offers `4/8/16/32/64`; invalid `u+d>32` cells are
  stored as `-1`.
- Speed TimeDB: 14 concurrency levels
  `1,2,4,8,12,16,24,32,48,64,96,128,192,256`, 1,842 valid p50 points.
  Each point used 3 warmup iterations plus 10 timed repetitions.
- The registered prompt32 cohort never produced a legal Q64 gate under
  `SDAR_SINGLE_BLOCK=1`, so joint and staggered tables are empty and serving uses the
  head-only TimeDB.
- Mixed-Q warmup is `4×BS` through BS64 and 256 at BS128/256. Native warmup is 64 below
  BS16, 256 through BS128, and 512 at BS256.

### LLaDA 2.1

- Response TPF and gain table are reused from the existing TP1 180-prompt archive.
- TP2 speed TimeDB was resampled over 31 concurrency levels from 1 to 256, with up to
  200 `(head/joint, total_q)` cells per level. The final table has 5,430 valid cells:
  3,487 head and 1,943 joint.
- Each cell used one warmup and three timed repetitions, for 21,720 raw iterations.
- The TP2 run retains the validated paired MoE config. No TP1 closing table is applied;
  closing waves are priced from the ordinary TP2 phases.
- Mixed-Q used decode threshold 0.85 and T2T threshold 0.50. The archived
  LLaDA 2.1 summaries record 10% time headroom (`time_headroom=1.1`) despite
  the launcher's 0% instruction; these historical rows are superseded by the
  0% matrix in `release/tp2_20261217/`. Mixed-Q also used the
  registered TP2 queue warmups. Native SGLang uses JointThreshold B32 with threshold
  0.5 and edit threshold 0.

## Results

All 36 rows completed with exit code 0. Mixed-Q rows report `ranks_agree=true`; native
rows use the rank-0 scheduler CUDA-event ledger so forwards are not double counted.

### SDAR-30B-A3B

| BS | Mixed-Q global tok/s | Native global tok/s | Global speedup | Mixed-Q decode CUDA tok/s | Native decode CUDA tok/s | Decode speedup | Mixed-Q TPF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36.79 | 82.45 | 0.446× | 38.08 | 118.11 | 0.322× | 1.518 |
| 2 | 80.80 | 123.96 | 0.652× | 85.34 | 139.11 | 0.614× | 2.997 |
| 4 | 156.27 | 183.67 | 0.851× | 168.80 | 202.47 | 0.834× | 6.024 |
| 8 | 288.29 | 242.38 | 1.189× | 324.12 | 271.07 | 1.196× | 11.816 |
| 16 | 547.99 | 357.28 | 1.534× | 657.78 | 412.13 | 1.596× | 24.372 |
| 32 | 873.62 | 504.50 | 1.732× | 1,157.17 | 610.61 | 1.895× | 47.636 |
| 64 | 1,206.27 | 660.15 | 1.827× | 1,721.44 | 844.43 | 2.039× | 89.528 |
| 128 | 1,540.33 | 735.39 | 2.095× | 2,393.12 | 948.74 | 2.522× | 156.425 |
| 256 | 1,783.73 | 782.79 | 2.279× | 2,826.68 | 1,002.18 | 2.821× | 258.812 |

![SDAR-30B TP2 comparison](artifacts/sdar30b-sharegpt-tp2-comparison.png)

The low-batch Mixed-Q slowdown is dominated by the eager forward path. At BS1 the CUDA
event wraps `driver.forward`, including exposed host submission gaps. Mixed-Q disables
CUDA Graph and applies a custom per-layer grouped-attention hook, while native SGLang
replays the FlashInfer diffusion graph. The per-forward times are 36.86 ms for Mixed-Q
and 11.55 ms for native at BS1, while both execute about 30–32 physical Q rows.

### LLaDA 2.1

| BS | Mixed-Q global tok/s | Native global tok/s | Global speedup | Mixed-Q decode CUDA tok/s | Native decode CUDA tok/s | Decode speedup | Mixed-Q TPF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 74.34 | 94.38 | 0.788× | 79.92 | 96.85 | 0.825× | 1.508 |
| 2 | 166.95 | 156.98 | 1.063× | 185.00 | 163.00 | 1.135× | 3.078 |
| 4 | 314.07 | 248.56 | 1.264× | 360.35 | 262.31 | 1.374× | 6.081 |
| 8 | 549.19 | 391.94 | 1.401× | 669.44 | 424.86 | 1.576× | 11.909 |
| 16 | 1,015.99 | 819.44 | 1.240× | 1,382.93 | 969.23 | 1.427× | 25.174 |
| 32 | 1,553.05 | 1,048.57 | 1.481× | 2,448.35 | 1,298.84 | 1.885× | 49.238 |
| 64 | 2,230.21 | 1,291.29 | 1.727× | 3,988.48 | 1,663.85 | 2.397× | 92.477 |
| 128 | 3,203.39 | 1,442.38 | 2.221× | 7,042.56 | 1,931.64 | 3.646× | 165.823 |
| 256 | 3,611.58 | 1,530.89 | 2.359× | 8,804.62 | 2,100.77 | 4.191× | 292.347 |

## Archived artifacts

`artifacts/SHA256SUMS` contains the local digest of every sealed artifact:

- `sharegpt-tp2-results.csv`: all 36 final result rows.
- `sdar30b-sharegpt-tp2-results.csv`, comparison PNG/SVG: SDAR-30B result and figure.
- `sdar30b-tp2-atlas-manifest.json`, attribution and response: TP2 360-trajectory atlas.
- `sdar30b-tp2-gains.npz`: estimator table keyed by the response digest.
- `sdar30b-tp2-time.json`: 1,842-point TP2 head-only TimeDB.
- `llada21-tp2-timedb.json`: 5,430-cell TP2 TimeDB.

Raw trajectories, per-request outputs, and full logs remain on n164 under:

```text
/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261216-v1/
```

The final result CSV is at `speed/sharegpt-tp2-20261217/results.csv` under that root.

## Reproduction entry points

- `tools/mixedq_timedb_profile.py`: TP2 spread profiling.
- `experiments/sdar-serving/policy_timing.py`: SDAR head-only TimeDB compilation.
- `release/tp2_20261216/run_atlas_sdar.sh`: SDAR response atlas.
- `release/tp2_20261216/finish_atlas_sdar30.sh`: seal atlas, export response and gains.
- `release/tp2_20261216/run_tp2.sh`: one TP2 configuration with atomic two-card handoff.
- `release/tp2_20261216/run_sweep_arm.sh`: one holder transaction for an entire nine-BS arm.
- `release/tp2_20261216/collect.py`: produce the unified CSV.
- `release/tp2_20261216/report.py`: render the self-contained HTML report.

All GPU runs release and restore both registered holders on success, failure, timeout,
or interrupt. No n33 resources were used for these final TP2 measurements.
