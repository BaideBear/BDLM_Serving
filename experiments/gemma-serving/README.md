# DiffusionGemma: mixed-budget serving

Run on n164 H800 0 and 4, with the existing per-device `mixedq_h800_screen.sh` process/UUID checks and holder restoration. All raw measurements remain on n164 under `gx-erqw-20261123/runtime/mixedq-srt-1201`. Do not edit the archived LLaDA runner.

## Measurement contract

Compare SGLang native Gemma, Optimus IBS (scale the original 32-token block's budget tiers by 8), and Mixed-Q at maximum concurrent requests 2, 4, 8, 16, 32, 64. Target the archived **finite FIFO** measurement, not the earlier 32-wave window: 2,048 completed requests, `max(256, 2*BS)` separate warmup requests, seed 20261206, extension90, including refill and final queue drain. Keep each method's real model execution; do not label a different model, standalone attention measurement or fixed offline Q replay as native serving. All three arms must use identical Gemma tokenized input, caps and request seed schedule.

Report decoder M2T per physical decoder forward, committed non-special tokens per wall-clock second, and physical decoder Q divided by total request participations in decoder forwards. Separately report Q/F, actual occupancy, encoder calls, truncations and OOM. A nominal 64-slot limit is not evidence of a full 64-request wave.

Mixed-Q policy reference: `mixedq-llada-edge-r2-20261206` (base `f632bffd1e`), fixed-batch interpolation/extrapolation and the +10% headroom policy allowing zero immediate gain; keep model-specific legal actions and real state transitions. No row-map or other opt-in performance experiment is implicit.

## Profile and response evidence

- The P256 spread TimeDB and its exact retests contain no 64-request slice. Other historical n64 uniform forward probes are capacity/latency evidence only. Do not combine them with the TimeDB or use them as measured TPF.
- `profile.sh GPU BS ROW_LIMIT SHAPES LABEL` uses the existing state-restored spread sampler: model forward and sampler settlement inside the timed iteration, KV snapshot restore outside. Both physical row count and CUDA forward time are retained. Host-stored snapshots are not host-offloaded serving KV.
- Initial qualification command: `bash experiments/gemma-serving/profile.sh 0 64 2304 4 gm-fifo64-pilot-v1`. Record actual coverage and OOM separately. Four selected shapes are only a pilot; `--requests 64` is opt-in and does not expand the historical default grid.
- Inputs: `TIMEDB_SEED=20261203`, 64 train + 64 holdout, each exactly 256 tokens. The expanded manifests preserve every old prompt and sampler seed in the 32+32 manifest. Only train states build the initial time slice.
- A request's response curve depends on state and legal budget, not the batch-size label. To qualify BS64 for planning, check the coverage of its observed `(M,U,D,k,q)` and record predicted and observed M2T for the actual waves; do not interpret a timing cell as a response sample.
- Status: no verified finite-FIFO three-arm results yet; do not plot historical single-request TPF as serving TPF.
