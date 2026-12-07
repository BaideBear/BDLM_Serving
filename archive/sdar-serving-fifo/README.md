# SDAR B32: serving measurements

The [BS16 native receipt](native-bs16.json) covers 2,048 completed requests
after 256 separate warmups on one H800. Input order matches the LLaDA BS64
speed corpus; SDAR uses its own tokenizer and a 512-token output limit.

| Native SGLang max requests | M2T / batch forward | Delivered token/s | Q / request participation |
|---:|---:|---:|---:|
| 16 | 8.573 | 62.723 | 32.00 |
| 32 | 14.151 | 124.792 | 32.00 |
| 64 | 26.471 | 241.109 | 32.00 |

The [BS32 native receipt](native-bs32.json) uses the same measured input
digest as BS16. It records 66,214 M2T, 4,679 batch forwards, and 32,021
delivered tokens in 256.59 seconds.
The [BS64 receipt](native-bs64.json) records 66,150 M2T, 2,499 batch
forwards, and 31,979 delivered tokens in 132.63 seconds.

This is observed FIFO wall time, including the observer, refill, and drain,
not isolated GPU time or an instrumentation-free throughput estimate.
For BS16, 66,182 MASK transitions and 32,177 delivered non-special tokens are different
numerators. 7,720 physical decoder forwards are not 58,663 individual request
participations. Checkpoint-specific Mixed-Q and Optimus scores cannot be
inferred from this row. See the [runner and sampling
protocol](../../experiments/sdar-serving/README.md) for the semantics of
the upstream `LowConfidence` baseline.
