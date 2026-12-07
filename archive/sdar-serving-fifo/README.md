# SDAR B32: serving measurements

The [BS16 native receipt](native-bs16.json) covers 2,048 completed requests
after 256 separate warmups on one H800. Input order matches the LLaDA BS64
speed corpus; SDAR uses its own tokenizer and a 512-token output limit.

| Native SGLang max requests | M2T / batch forward | Delivered token/s | Q / request participation |
|---:|---:|---:|---:|
| 16 | 8.573 | 62.723 | 32.00 |
| 32 | 14.151 | 124.792 | 32.00 |
| 64 | 26.471 | 241.109 | 32.00 |
| 128 | 49.024 | 240.730 | 32.00 |
| 256 | OOM during CUDA Graph capture | n/a | n/a |

![Native SDAR: TPF, throughput and actual Q by concurrency](native.png)

Rebuild with `python -m experiments.sdar-serving.plot_native` from the repository root.

The [BS32 native receipt](native-bs32.json) uses the same measured input
digest as BS16. It records 66,214 M2T, 4,679 batch forwards, and 32,021
delivered tokens in 256.59 seconds.
The [BS64 receipt](native-bs64.json) records 66,150 M2T, 2,499 batch
forwards, and 31,979 delivered tokens in 132.63 seconds.
The [BS128 receipt](native-bs128.json) records 66,182 M2T, 1,350 batch
forwards, and 31,952 delivered tokens in 132.73 seconds. At BS64 and BS128,
delivered throughput was nearly equal despite the reduction in forwards.
This is one observation per configuration, not proof of a hardware bottleneck.

BS16/32/64 used the default FlashInfer workspace (384 MiB). At BS128 the
default workspace allocation failed before measurement; BS128 and BS256
were launched with `SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648` (2 GiB).
BS256 then failed on an actual CUDA allocation: 2.25 GiB requested with
1.26 GiB free. It was not retried with a smaller graph or altered workload.
Log SHA-256: `bf528db365fb043e0f8a31a644fc9b3be0c54518fb74cef039046331e613fd06`;
cluster run: `sdar-native-bs256-ws2g-r1`.

This is observed FIFO wall time, including the observer, refill, and drain,
not isolated GPU time or an instrumentation-free throughput estimate.
For BS16, 66,182 MASK transitions and 32,177 delivered non-special tokens are different
numerators. 7,720 physical decoder forwards are not 58,663 individual request
participations. Checkpoint-specific Mixed-Q and Optimus scores cannot be
inferred from this row. See the [runner and sampling
protocol](../../experiments/sdar-serving/README.md) for the semantics of
the upstream `LowConfidence` baseline.

### Native Optimus IBS comparison

![Three serving metrics by concurrency; missing measurements are left blank](comparison.png)

| Max requests | M2T / batch forward | Delivered token/s | Q / participation | Ordinary tokens before first EOS | Ordinary tokens after first EOS |
|---:|---:|---:|---:|---:|---:|
| [16](optimus-bs16.json) | 3.931 | 77.113 | 29.32 | 80,100 | 59,679 |
| [32](optimus-bs32.json) | 4.712 | 88.009 | 28.19 | 91,335 | 61,508 |
| [64](optimus-bs64.json) | 7.168 | 101.696 | 24.99 | 83,954 | 61,161 |
| [128](optimus-bs128.json) | 15.675 | 152.883 | 18.59 | 80,152 | 61,032 |
| [256](optimus-bs256.json) | 48.511 | 306.829 | 8.67 | 65,089 | 52,026 |

The frozen upstream engine returns `generated_ids`, and its streaming API slices
at `output_offset`. These are incremental **generated** IDs, not repeated streams
or the prompt. Count ordinary IDs strictly before the first configured generation
EOS (151645 or 151643); keep the entire measured wall interval, physical Q and
M2T. No upstream selection or stopping code was changed. The native SGLang rows
above had zero ordinary IDs following EOS across all 8,192 timed request outputs.

For IBS, 1,177/2,048 (BS16) and 1,175/2,048 (BS32) timed streams returned
ordinary IDs after EOS. In 340 and 335 requests respectively, an ordinary ID was
at least 32 positions beyond the first EOS; same-block overgeneration alone
does not explain this. These points measure useful delivered tokens per second
of the **unmodified** engine. They do not estimate how fast a hypothetical engine
that stopped earlier would be. The ledger does not timestamp each streamed ID;
the number of post-EOS forwards is unknown. The two larger batches also show
post-EOS output: 1,176 requests at BS64 and 1,196 at BS128. Respectively,
303 and 262 of those requests have an ordinary ID at least 32 positions beyond
the first EOS. The compact receipts retain both
counts and the digest of the complete raw run on n164.
At BS256, 1,189 streams contained ordinary tokens after EOS; 244 contained
an ordinary token at least 32 positions past EOS. All 3,741 forwards and
212.135 seconds are included. Native SGLang ran out of memory at this batch
size, so there is no measured native-to-Optimus throughput ratio at BS256.
