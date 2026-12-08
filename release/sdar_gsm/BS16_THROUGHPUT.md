# SDAR BS16: decoder progress versus delivered throughput

Comparisons use native SGLang with buffered admission and Mixed-Q with
0% headroom (soft Q target retained). All values below use the measurement
phase only; the 256 warmup requests, model startup and offline scoring are excluded.

| Workload | Method | Timed requests | Decoder F | Actual Q/F | M2T/F | Mean width | Wall ms/F | Delivered tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Historical extension90 | Native | 2048 | 6172 | 330.43 | 10.74 | 10.33 | 41.63 | 124.98 |
| Historical extension90 | Mixed-Q | 2048 | 1338 | 139.31 | 45.03 | 15.66 | 58.18 | 478.18 |
| GSM8K 5-shot | Native | 1328 | 11072 | 507.60 | 21.59 | 15.86 | 50.65 | 383.59 |
| GSM8K 5-shot | Mixed-Q | 1328 | 5044 | 140.48 | 45.62 | 15.81 | 128.27 | 337.42 |

Wall ms/F is end-to-end elapsed time amortized over decoder forwards. It
includes prefill, admission, scheduling and drain; it is not model kernel
latency. The current runs used the same formal input digest. Historical
Mixed-Q averaged 119.12 prefill rows/request, versus 1013.72 on GSM8K
(1,346,218 rows / 1,328). The two workloads also produce different lengths:
18.18 versus 164.39 delivered non-special tokens/request for Mixed-Q.

`delivered/s = (M2T/F) * (F/wall_seconds) * (delivered/M2T)`.
On GSM8K, the Mixed-Q/native ratios of the three factors are 2.113, 0.395
and 1.054. The workload-level slowdown is not a decoder-Q increase, a
loss of average batch occupancy, or a reduced delivered/M2T ratio.

## Source-level findings, not a timing attribution

- The GSM8K Mixed-Q `_Driver` leaves `prefill_kv_only=False`. Its prompt
  `pay_prompt_jobs` calls `forward`, which requires full vocabulary logits,
  runs a finite check and reads the check back; `pay_prompt_jobs` discards
  those logits. This workload pays that path for 1,346,218 prompt rows
  independently of its 708,581 decoder rows. A change to avoid prompt
  logits must verify identical decoder input KV and output trajectories.
- Native captured CUDA Graphs for BS1/2/4/8/12/16; its log reports graph
  use, not just configuration. The Mixed-Q runner explicitly requires eager
  forwards. No per-kernel CUDA trace was captured for these throughput runs.
- Native LowConfidence uses argmax. Mixed-Q's registered SDAR sampler is
  stochastic: temperature 0.6, top-k 20, top-p .95 and multinomial. Its
  top-p implementation sorts the full vocabulary even after top-k; request
  settlement reads probabilities/indices back separately. Do not change to
  argmax as a performance fix: that would change the algorithm.
- The menu is built per request and the winning row plan is reconstructed;
  after settlement, `srt_wave.execute` scans initialized KV positions to check
  debt. These operations can cost more with long prefixes even at fixed Q.

First diagnostic: use the same GSM8K requests and seeds in a separate short
replay. Break out prompt prefill, CPU planning/layout, model forward and
sampling/settlement; tag waves with and without newly admitted inputs.
Check per-request M2T/Q, output IDs and stop reasons before comparing any
optimized replay. No percentages of wall time are attributed without that
measurement.

Evidence: historical `archive/mixedq-margin-sweep/verified.jsonl`,
`archive/sdar-serving-fifo/buffered/verified.jsonl` and the cluster
`sdar-llada-margin-sweep-r1/h0-bs16/mixedq-fifo/measurement.json.gz`;
current `gsm8k-sdar-r2-ikjKfMjb/{native,mixedq}/bs16/sdar-gsm/receipt.json`,
`outputs.jsonl` and native `bs16/run.log`. Per-request outputs stay on n164.
