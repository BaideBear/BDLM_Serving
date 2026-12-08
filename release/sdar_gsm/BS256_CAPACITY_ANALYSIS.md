# SDAR GSM8K BS256 KV analysis (CPU only)

This note is an independent, CPU-only analysis.  It does not change the
adapter, start a GPU, or use a model forward.

## Inputs

- Workload: `gsm8k-release-inputs-20261207-kf356bf1/manifest.json`
- Unique items: 1,319
- Formal queue: `measurement_count(1319, 256) = 1536`; first pass is
  0..1318, padding 1319..1535
- Tokenizer: `SDAR-8B-Chat-b32`, native chat template applied
- Checkpoint geometry: 36 layers, 8 KV heads, `head_dim=128`, bf16
- KV cost: `2 * 36 * 8 * 128 * 2 = 147,456 bytes/token`
- 80 GB / `mem_fraction_static=0.80` / 4 GB activation reserve:
  **325,812 estimated KV tokens**

## Templated prompt distribution

| statistic | value |
|---|---:|
| min | 631 |
| median | 1,002 |
| mean | 1,013.8 |
| p90 | 1,226 |
| p95 | 1,291 |
| p99 | 1,441 |
| max | 1,618 |
| raw max | 1,610 |
| template prefix | 8 |

The current adapter's conservative check is:

```
native: 256 * 1,618 + 256 * 512 + 64 = 545,344
mixedq: 256 * round_up(1,618 + 512, 32) + 32 = 548,896
```

Both exceed 325,812.  That check is deliberately an upper bound, not the
allocator's live footprint.

## Actual memory managers

### Native SGLang

- `ServerArgs.max_total_tokens` sizes the shared `TokenToKVPool`.
- `TokenToKVPoolAllocator.alloc(need_size)` returns `None` when the pool cannot
  satisfy the request; it does not reserve `prompt + max_new_tokens` at
  admission.
- Native extend/decode allocation is based on the current `seq_lens` /
  generated rows, so the live footprint is the sum of active requests'
  current prompt+generated tokens, not `BS * max_prompt`.

Reference: `sglang/srt/server_args.py:327`,
`sglang/srt/mem_cache/allocator.py:117-153`.

### SDAR Mixed-Q

- `ServingRequest` computes `capacity = round_up(origin + 512, 32)` for the
  controller's logical addressable bank; this is not a preallocation.
- `_Driver.admit` allocates one request-pool row only.
- `_Driver.reserve(live, end)` allocates `end - len(live.slots)` slots from the
  SGLang KV allocator as the controller advances.
- `reserve_wave` batches those incremental leases; it does not allocate the
  full per-request capacity.

References: `experiments/sdar-serving/srt_wave.py:65`,
`bdlm_serving/runtime/mixedq_request_srt.py:575`,
`bdlm_serving/runtime/mixedq_request_srt.py:604`,
`bdlm_serving/runtime/mixedq_request_srt.py:1297`.

Therefore the correct live-memory quantity is:

```
sum over active requests of current (prompt + generated rows),
plus B32/allocator granularity
```

not `BS * (max_prompt + 512)`.

## Unverified output-length metadata (not accepted as evidence)

Independent check using the completed native BS16 GSM8K measurement
(`gsm8k-sdar-r2-ikjKfMjb/native/bs16`, `outputs.jsonl` and `queue-manifest.jsonl`):
the 1,319 first-pass model continuations average 163.03 output IDs, p95 264,
max 512. In BS256 formal queue order (1,536 slots), the maximum over contiguous
windows of 256 of `sum(prompt_len + output_len)` is 307,427 rows. Rounding each
request up to a multiple of 32 gives 311,872. These are replay estimates, not
measurements at BS256, and non-contiguous live sets may require more memory.

`optimus-pinned/dataset/gsm8k_gen.json` contains per-question
`output_lens.sdar-8b-lmdeploy` values and names a source response path
(`.../predictions/sdar-8b-lmdeploy/gsm8k.json`).  That source response file is
**not present** under the project tree, so these numbers cannot be confirmed as
actual model outputs.

Two weak observations are consistent with model output rather than standard
answers, but are not proof:

- only 4 / 1,319 values equal the tokenized reference-answer lengths;
- output lengths have mean 174.6 and max 1,024, while reference answers have
  mean 124.2 and max 413; correlation is 0.497.

We therefore mark this data **unverified** and do not use it to authorize a
BS256 run.  Capped at the formal 512-token limit, the unverified values are:

| statistic | value |
|---|---:|
| mean | 174.1 |
| median | ~164 |
| p95 | 289 |
| p99 | 391 |
| max | 512 |
| truncated-at-512 cases | 4 / 1,319 |

These are not accepted evidence.  They remain useful only as a hypothesis to be
replaced by a sealed native/Mixed-Q output-length distribution.

### Footprints at BS256

| quantity | native tokens | Mixed-Q rounded tokens |
|---|---:|---:|
| 256 * max prompt + 256 * 512 (hard cap bound) | 545,344 | 548,896 |
| top 256 prompt+response (unverified arbitrary subset) | 371,603 | 375,712 |
| max contiguous queue window, unverified prompt+response | 309,494 | 313,632 |
| first 256 queue window, unverified prompt+response | 308,917 | 313,024 |
| available at 0.80 | 325,812 | 325,812 |

The unverified queue-order windows would fit under 325,812 with roughly
12–16k token headroom, but that is not a publishable proof.  The arbitrary
top-256 subset does not fit.  FIFO admission does not guarantee that the active
set is exactly one contiguous 256-window: long requests can remain active while
later requests pass through, so the active set can contain requests spread over
more than 256 ordinals.

## Conclusion

1. The `BS * 全题最长` estimate is **too conservative as a live-pool estimate**
   because both engines allocate KV dynamically per request.
2. Replacing it with **prompt distribution only while still reserving 512
   output tokens for every request** is **not enough**: the prompt-only
   BS256 window plus 256*512 is 396,589 (native), still above 325,812.
3. The `output_lens` data is **unverified** and cannot be used to authorize a
   BS256 pool.  A 256-in-flight run with a pool around 314–320k remains only a
   hypothesis until a sealed native/Mixed-Q output-length distribution exists.
4. There is **no hard guarantee** for BS256 + cap512 + no truncation under
   80 GB at 0.80: even the arbitrary top-256 prompt+512 bound is 451,339, and
   the maximum memory fraction still does not cover the absolute worst case.
5. BS256 should be treated as a **measured-risk option**, not an accepted
   default.  If the allocator exhausts, native/Mixed-Q raise an allocation
   error; they do not silently truncate the prompt.

## Optional bounded BS256 entry (implemented in the adapter)

The adapter exposes one optional, explicit BS256-only pool:

```bash
--bs256-kv-pool TOKENS
```

or the launcher:

```bash
bash release/sdar_gsm/run_gsm_bs256_pool.sh native 0 320000 /fresh/run
bash release/sdar_gsm/run_gsm_bs256_pool.sh mixedq 0 320000 /fresh/run
```

It is rejected for every batch other than 256.  Its bounds are:

- floor: largest contiguous 256-prompt queue window + `256 * 64` decode tokens
  = `265,517 + 16,384 = 281,901`;
- ceiling: the memory-feasibility estimate, currently 325,812;
- valid range: `281,901 .. 325,812`.

The floor is an **admission floor plus a small decode reserve**, not a
512-token-cap guarantee.  A pool of 320,000 is inside the range but still
requires the usual allocator-exhaustion check.

## Launch options (no source changes)

Native, using the explicit pool and the existing overflow override:

```bash
--bs256-kv-pool 320000 --mem-fraction-static 0.80
```

Mixed-Q (pool only; this arm's ModelRunner pins `mem_fraction_static=0.80`):

```bash
--bs256-kv-pool 320000
```

`320,000` is below the 325,812 estimate and above the prompt-window floor
281,901.  It is not justified by the unverified response lengths.  A native
run may use `0.90` for more absolute memory, but Mixed-Q cannot change its
pinned fraction without editing the registered runner.  In either case, an
allocator-exhaustion receipt means BS256 is not accepted; it is not a
successful 256-in-flight measurement.
