# GSM8K: full-set throughput and quality

H800, full GSM8K test (1,319 unique questions), frozen 5-shot prompts, 512
new-token cap. Measure the full finite FIFO after a separate warmup. Repeated
requests fill the final batch and count for speed but not quality. TPF is
MASK-to-token transitions per physical decoder forward, not block delivery.
Q/F is actual decoder query rows per physical forward. Quality columns are
correct counts out of 1,319. Strict uses the pinned scorer directly; audit v1
applies numeric normalization before the same scorer and is not official.

| Model | Arm | BS | Timed requests | token/s | TPF | Q/F | T2T count | Strict | Audit v1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SDAR | Native | 16 | 1328 | 383.59 | 21.59 | 507.60 | n/a | 136 | 1188 |
| SDAR | Mixed-Q greedy, 0% | 16 | 1328 | 525.03 | 34.37 | 140.66 | 0 | 194 | 1148 |
| SDAR | Native | 32 | 1344 | 465.03 | 39.61 | 1001.09 | n/a | 135 | 1194 |
| SDAR | Mixed-Q greedy, 0% | 32 | 1344 | 571.20 | 67.44 | 272.96 | 0 | 195 | 1162 |
| SDAR | Native | 64 | 1344 | 493.89 | 72.86 | 1973.06 | n/a | 136 | 1193 |
| SDAR | Mixed-Q greedy, 0% | 64 | 1344 | 570.95 | 129.19 | 514.89 | 0 | 188 | 1152 |
| SDAR | Native | 128 | 1408 | 491.22 | 133.09 | 3837.70 | n/a | 139 | 1183 |
| SDAR | Mixed-Q greedy, 0% | 128 | 1408 | 564.93 | 243.08 | 1029.24 | 0 | 196 | 1161 |
| SDAR | Native | 256 | 1536 | 492.47 | 226.97 | 6819.52 | n/a | 147 | 1184 |
| SDAR | Mixed-Q greedy, 0% | 256 | 1536 | 549.13 | 455.95 | 1997.09 | 0 | 192 | 1156 |
| LLaDA2.1-mini | Native | 16 | 1328 | 565.48 | 30.92 | 508.28 | 40983 | 1186 | 1191 |
| LLaDA2.1-mini | Native | 32 | 1344 | 728.19 | 49.59 | 1006.06 | 41724 | 1181 | 1188 |
| LLaDA2.1-mini | Native | 64 | 1344 | 990.15 | 86.86 | 1984.92 | 41231 | 1180 | 1193 |
| LLaDA2.1-mini | Native | 128 | 1408 | 1202.66 | 144.69 | 3792.20 | 43626 | 1180 | 1193 |
| LLaDA2.1-mini | Native | 256 | 1536 | 1430.80 | 240.05 | 6448.37 | 46675 | 1182 | 1192 |
| LLaDA2.1-mini | Mixed-Q, 10% | 16 | 1328 | 1284.17 | 47.14 | 331.74 | n/a | 1162 | 1173 |
| LLaDA2.1-mini | Mixed-Q, 10% | 32 | 1344 | 1632.81 | 83.84 | 468.77 | n/a | 1173 | 1177 |
| LLaDA2.1-mini | Mixed-Q, 10% | 64 | 1344 | 1866.66 | 144.30 | 805.77 | n/a | 1168 | 1170 |
| LLaDA2.1-mini | Mixed-Q, 10% | 128 | 1408 | 2078.13 | 265.00 | 1488.51 | n/a | 1162 | 1171 |
| LLaDA2.1-mini | Mixed-Q, 10% | 256 | 1536 | 2215.98 | 447.37 | 2451.42 | n/a | 1150 | 1158 |

At SDAR Mixed-Q BS128 the prompt-prefill finite-logits check requested 2.33 GiB
with 2.07 GiB free. The registered holder was restored. BS256 was an
independent registered configuration, not a retry of BS128. It also failed at
`torch.isfinite(logits).all()` requesting 2.33 GiB, with only 540.62 MiB free.
Both historical failures are retained. The formal BS128/256 replacement keeps
the prompt microbatch limit at 16 and projects the last vocabulary row per
request on prompt-only forwards. It still computes all prompt KV rows.
Decoder concurrency, native-greedy selection, 0% headroom, and the BS256 KV
pool (320,000 rows) did not change. The wall clock includes prefill. The
earlier runs that reduced the microbatch limit from 16 to 4 were rejected as
formal comparisons and are retained only as diagnostics.

The [large-batch profile](sdar_gsm/GSM8K_LARGE_BATCH_PROFILE.md) keeps timed
replays separate from this table and compares prefill and decode at BS128/256.

**LLaDA native counter source.** Throughput and scores refer to the original
uninstrumented runs. TPF, Q/F and T2T use a separate same-queue JointThreshold
replay (post-warmup decoder only, including KV-persistence forwards).
All 6,960 measured request outputs match the originals token-for-token.
For prompt length `P`, completion length `L` including stop, and `r=P mod 32`,
the request decodes `K=ceil((r+L)/32)` blocks and opens `32*K-r` MASK positions.
In every replay block zero positions remained MASK and none returned to MASK,
so the sum of these reconstructed positions equals the measured M2T count
(including positions in the final block beyond the delivered suffix).
`Q=32*sum(width_f)` uses actual decoder batch widths; T2T and physical forwards
were counted, not estimated from output length. Matching completions do not
prove identical internal scheduling in the historical run.
[Per-batch reconciliation](results/gsm8k/llada-native-counters.json);
[SDAR historical microbatch diagnostics and scores](results/gsm8k/sdar-prefill-retest.json).

Throughput counts non-special tokens delivered during the formal FIFO. Recounting
every LLaDA Mixed-Q `outputs.jsonl` (including repeated requests) with the
checkpoint tokenizer reproduced its `committed` counters exactly: 267409,
273103, 274090, 287051, 311567. Dividing each by its measured formal duration
reproduced `committed_tps`. Native counts the same non-special output IDs after
stopping its clock. Missing counters are not zero.

Evidence roots (relative to the n164 runtime directory):

- SDAR native: `gsm8k-sdar-r2-ikjKfMjb/native` and `gsm8k-sdar-native-ws2g-GNqXhEbA/native`.
- SDAR greedy BS16/32/64 table entries: `gsm8k-sdar-greedy-mDF5kBp7/mixedq`.
  BS128/256: `gsm8k-sdar-lastlogits-HCqEM6/{bs128/bs128,bs256}/sdar-gsm`.
  Older stochastic runs are excluded.
- LLaDA: `gsm8k-llada-edge-X74yLVuC/qualified-bs*/b*/n*`. The outer summary proves
  the first-pass export; `1-tuned_decoder_moe/summary.json` contains the measurements.
- LLaDA native: `gsm8k-llada-native-6OF3s8e7/native/bs*/native-gsm`. At BS16:
  After 256 warmup requests, 264,393 non-special tokens were delivered in
  467.558 s. Forward and transition counters were not exported by this run.
  At BS256 the formal FIFO delivered 304,820 non-special tokens in 213.042 s,
  after a separate 512-request warmup. All five batches used the same speed numerator.
- n32 `~/sdar-gsm-score-2pKqKpPh/audit-v1-*`: per-question audit, hash of the
  scored output and of the diagnostic extractor. Raw generations remain off Git.
