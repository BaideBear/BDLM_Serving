# LLaDA TP1 throughput and SLO retest

The two Mixed-Q models run on a single H800 per job. The registered matrix
covers LLaDA 2.0-mini and LLaDA 2.1-mini on ShareGPT, WildChat, and LongBench.
The historical FOCUS, FlowBlock, and original SGLang results supply the paper
baselines.

| Setting | LLaDA 2.0-mini | LLaDA 2.1-mini |
| --- | --- | --- |
| M2T threshold | 0.95 | 0.85 |
| T2T threshold | Off | 0.50 |
| Time headroom | 0% | 0% |
| Soft Q cap | Off | Off |
| Cross-block gate | h=0 | h=0 |

Fixed-speed runs cover BS1–256 on the nine power-of-two batch sizes. They
measure 256 requests at BS1–8 and 1,024 requests at BS16–256. The piecewise MLP
CUDA Graph is enabled through BS8 with a query-row ceiling of 256. Higher
batch sizes use eager MLP execution.

Online runs replay the frozen Poisson schedules at 1–10 req/s with a
concurrency cap of 128. Each rate uses a same-load prewarm and a formal
60-second measurement window. Both models use the `slo-pd-burst` policy and
the same graph ceiling of 256. The SLO threshold is 100 ms/token on LongBench
and 50 ms/token on ShareGPT and WildChat. The wait-inclusive metric starts
from the scheduled request arrival. The historical LLaDA 2.1 SLO series
used 10% time headroom, so that series comparison includes the decrease
to 0%.

The short ShareGPT BS1 graph comparison uses 16 measured requests and four
warmup requests. The graph reduced elapsed time by about 2.03× for each
model. Output hashes and execution counts changed in both paired comparisons.

## Reproduce the results

1. Use `run_tp1_speed_lane.sh` for fixed-speed points and
   `run_tp1_slo_lane.sh` for the online panels. Both accept a model slug,
   physical GPU UUID, and one or more workload slugs.
2. From a host with the configured cluster SSH aliases, run
   `python3 release/tp1_retest_20261218/finalize.py OUTPUT_DIR`.
   The collector verifies the 54 offline points and 60 formal online
   windows, then writes the two CSVs, audit, exact comparison tables,
   charts, and paired graph receipts.
3. The `source` column refers to the raw receipt on the host recorded in
   the same row. The artifact checksums refer to the published files.

TP2 measurements for SDAR-30B-A3B and LLaDA 2.1-mini are archived in the
[TP2 release](../tp2_20261217/README.md).
