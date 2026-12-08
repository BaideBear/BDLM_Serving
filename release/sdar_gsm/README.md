# SDAR formal GSM8K serving entry

This directory adapts **SDAR-8B-Chat-b32** to the formal GSM8K workload in
[`release/benchmark-protocol.md`](../benchmark-protocol.md) for both:

* native SGLang (`LowConfidence`, B32, threshold 0.9);
* SDAR Mixed-Q (`mixedq_sdar_models` + the registered `_Driver`).

Only `release/sdar_gsm/` is added.  The historical 90-task 256/2048 replay,
its source contracts, and its validators are imported unchanged.  The old
protocol is not disabled or reinterpreted; it is simply not the formal GSM8K
queue.

## 1. Workload JSON contract

The workload file has one top-level `samples` list.  The registered
`release/gsm8k_workload.py` `gsm8k-workload/v1` manifest satisfies this shape.
Every row must contain:

```json
{
  "samples": [
    {
      "task_id": "gsm8k-main-test-0001",
      "prompt": "<complete fixed five-shot GSM8K prompt>",
      "reference": "#### 42",
      "seed": 20261207
    }
  ]
}
```

* `prompt` is the **complete** prompt supplied by the benchmark producer.  It
  is not the historical 32-token/short-input profile and is never truncated.
  The adapter does not add five-shot examples; the producer must already have
  rendered them.
* `seed` is bridged unchanged to every request occurrence of that task.  It is
  not re-derived from ordinal or phase.
* `reference` is used only by offline scoring.
* Duplicate `task_id`, missing fields, non-string prompts, or an out-of-range
  seed reject the workload before a GPU is touched.

After loading the text, the adapter applies the checkpoint's registered SDAR
chat template (`experiments/sdar-serving/native_fifo.apply_sdar_chat_template`).
Both arms therefore receive identical token IDs.  The template adds a prefix;
all KV sizing uses the **templated** length, not `len(prompt)`.

## 2. Formal queue

The request count is read from the registered source:

```python
from release.benchmark_queue import measurement_count, measurement_rows
```

The current table for GSM8K `main/test`, 1,319 unique items, is:

| BS | measurement_count | first complete pass | padded tail |
|---:|---:|---:|---:|
| 16 | 1,328 | 1,319 | 9 |
| 32 | 1,344 | 1,319 | 25 |
| 64 | 1,344 | 1,319 | 25 |
| 128 | 1,408 | 1,319 | 89 |
| 256 | 1,536 | 1,319 | 217 |

Rules enforced by `workload.build_queue`:

* `queue_index = ordinal % 1319`;
* ordinals `0..1318` are the first complete pass and are the only quality
  denominator;
* later ordinals are complete-batch padding/load and are never substituted for
  a missing first-pass answer;
* no fixed 2,048 queue is run;
* warmup is exactly 256 separate requests, excluded from quality and timing
  interpretation.

## 3. Measurement and scoring separation

The formal measurement callback contains **no new** per-request decode,
`.cpu()`, `.item()`, CUDA synchronize, or file write.  It calls the registered
`run_fifo` and reuses the engine's original output IDs and counters.

After `run_fifo` has returned (wall clock stopped and the backend synchronized),
the entry exports:

* `outputs.jsonl` — one row per measurement request with the real
  `output_ids`, M2T/T2T/Q/F, stop reason and request timing.  No decoded text
  is produced here;
* `queue-manifest.jsonl` — the frozen queue identities;
* `receipt.json`, `caliber.json`, `capacity.json`.

If output IDs cannot be exported, the quality status is `unaccepted`; no score
is published.  A score never feeds back into the measured interval.

Decoding happens only in `--mode score`, after the score-exclusive gate is
held.  The scorer loads the tokenizer on CPU, decodes the sealed first-pass
token IDs, and calls the official shared scorer.  The measurement process does
not call `tokenizer.decode`, `.cpu()`, `.item()`, or an extra CUDA sync for
scoring.

The measurement process and the scorer are mutually exclusive under
`release/phase_gate.py`: both formal measurement launchers execute
`python -m release.phase_gate measure -- <foreground command>`.  Sealing and
scoring execute under `python -m release.phase_gate score -- ...`, which holds
the exclusive score lock and clears `CUDA_VISIBLE_DEVICES`.  The run process
does **not** grade in-band; it leaves `quality_status="not_scored"`.

Counter provenance:

* `M2T` — native scheduler `MASK→token`, and Mixed-Q controller M2T;
* `T2T` — Mixed-Q controller event; the native DLLM observer has no equivalent
  and reports `unavailable`, never zero;
* `Q` — physical decoder query rows;
* `TPF` — model-local `M2T / physical decoder forward`.

## 4. Native prefix and KV capacity

`capacity.py` reads the checkpoint geometry and computes:

```
KV bytes/token = 2 * layers * kv_heads * head_dim * dtype_bytes
```

For each batch it reports, separately:

* native requirement: `BS × (templated_prompt_max + 512) + 64`;
* Mixed-Q requirement: `BS × round_up(templated_prompt_max + 512, 32) + 32`;
* the raw prompt maximum and the template prefix maximum.

If the estimate says the requirement exceeds the available KV token budget,
the plan/run refuses unless `--allow-capacity-overflow` is explicitly passed.
The estimate is an estimate: it subtracts checkpoint weight bytes and an
operator-supplied activation reserve from `gpu_memory_gb × mem_fraction_static`.
On the cluster, use the real checkpoint directory so weight bytes are read from
the safetensors files.

## 5. Commands

These are the actual staged-cluster forms.  Replace the staged source paths and
`GSM_WORKLOAD` with the registered paths for the run; do not point them at the
historical 90-task corpus.

```bash
export SDAR_ROOT=/data1/project_data/gx-erqw-20261123
export SDAR_RUNTIME=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
export SDAR_NATIVE_SOURCE=/data1/project_data/gx-erqw-20261123/runtime/gsm8k-serving-code-nqUmipFl
export SDAR_MIXEDQ_SOURCE=/data1/project_data/gx-erqw-20261123/runtime/gsm8k-serving-code-nqUmipFl
export GSM_WORKLOAD=/data1/project_data/gx-erqw-20261123/runtime/gsm8k-release-inputs-20261207-kf356bf1/manifest.json
export SDAR_TIMING=$SDAR_RUNTIME/sdar-mixedq-buffered-h10-r1/time.json
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_GAINS=$SDAR_RUNTIME/sdar-mixedq-buffered-h10-r1/gains.npz
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
export GSM_SCORER=/data1/project_data/gx-erqw-20261123/runtime/gsm8k-release-inputs-20261207-kf356bf1/dataset.py
```

CPU plan and KV/caliber preflight (no GPU):

```bash
bash release/sdar_gsm/run_gsm_plan.sh native  16 /tmp/sdar-gsm-plan-native-bs16
bash release/sdar_gsm/run_gsm_plan.sh mixedq 16 /tmp/sdar-gsm-plan-mixedq-bs16
```

Native formal run (holder lease; GPU 0 or 4):

```bash
bash release/sdar_gsm/run_gsm_native.sh 0 16 /tmp/sdar-gsm-native-bs16
```

Mixed-Q formal run (this round pins 0% headroom; soft Q budget retained):

```bash
bash release/sdar_gsm/run_gsm_mixedq.sh 0 16 /tmp/sdar-gsm-mixedq-bs16
```

Repeat BS 16/32/64/128/256 with fresh output directories.  Do not reuse a run
directory.  The holder command is the same registered n164 lease used by the
historical scripts; this adapter adds only the two GSM8K entry names.

Seal the post-timing export, then score it independently:

```bash
bash release/sdar_gsm/run_gsm_seal.sh \
  "$GSM_WORKLOAD" /tmp/sdar-gsm-native-bs16/sdar-gsm/outputs.jsonl \
  /tmp/sdar-gsm-native-bs16/seal.json
bash release/sdar_gsm/run_gsm_score.sh \
  "$GSM_WORKLOAD" /tmp/sdar-gsm-native-bs16/sdar-gsm/outputs.jsonl \
  /tmp/sdar-gsm-native-bs16/score.json \
  /tmp/sdar-gsm-native-bs16/seal.json
```

`run_gsm_score.sh` hashes the output export, verifies the seal when supplied,
and never imports CUDA.  `GSM_SCORER` is required; there is no local
fallback:

```bash
export GSM_SCORER=/data1/project_data/gx-erqw-20261123/runtime/gsm8k-release-inputs-20261207-kf356bf1/dataset.py
```

Scoring calls the upstream
`grade-school-math/dataset.py:is_correct` entrypoint from
`release/gsm8k_workload.py`.  A missing scorer or a bare non-manifest workload
is an error, not a reduced metric.

CPU verification:

```bash
bash release/sdar_gsm/run_gsm_verify.sh
```

## 6. Availability conclusions

BS256 KV evidence and the separate CPU analysis are in
[`BS256_CAPACITY_ANALYSIS.md`](BS256_CAPACITY_ANALYSIS.md).

Local CPU checkout (the environment used to add this entry):

* `release/benchmark_queue.py` is present and returns
  `1328/1344/1344/1408/1536` for BS 16/32/64/128/256;
* `release/sdar_gsm/tests` passes (27 CPU tests);
* `transformers`, `torch`, `sglang`, the SDAR checkpoint, and a GPU are not
  present locally, so no token-length, KV-fit, model-load, or speed claim is
  made here;
* no GPU was started.

Real CPU preflight on n164 (using the output-only adapter overlay, no GPU):

* workload: `gsm8k-release-inputs-20261207-kf356bf1/manifest.json`, 1,319
  unique items, `samples_sha256=94f86063…`;
* tokenizer: `SDAR-8B-Chat-b32`, templated prompt max **1,618** tokens, raw
  max 1,610, template prefix 8; queue count BS16 = 1,328;
* KV geometry: 36 layers, 8 KV heads, head_dim 128, bf16, **147,456
  bytes/token**; estimated available 325,812 tokens at 80 GB / 0.80 /
  4 GB activation reserve;
* fit result: BS16/32/64/128 true; **BS256 false** for both arms
  (native needs 545,344; Mixed-Q needs 548,896 KV tokens).
  This is the conservative `BS × max_prompt` check.  The optional bounded
  BS256 entry below is the only supported way to test a smaller explicit pool;
  it does not turn BS256 into a guaranteed/default configuration.

### Optional bounded BS256 pool

The adapter has one optional, explicit BS256-only entry:

```bash
--bs256-kv-pool TOKENS
```

It is rejected for any batch other than 256.  The valid range for the current
workload / 80 GB / 0.80 preflight is **281,901 .. 325,812** tokens:

- floor = largest contiguous 256-prompt queue window (265,517) + `256 × 64`
  decode tokens = 281,901;
- ceiling = estimated available KV tokens = 325,812.

The floor is an admission floor plus a small decode reserve.  It is **not** a
proof that every request can reach the 512-token cap.  The `gsm8k_gen.json`
`output_lens` values are **unverified**: the named source response file is not
present, the values differ from tokenized references, and they are not used to
authorize BS256.

Example BS256 launch flags:

```bash
# native
--bs256-kv-pool 320000 --mem-fraction-static 0.80
# Mixed-Q (its registered runner pins 0.80)
--bs256-kv-pool 320000
```

The optional launcher is:

```bash
bash release/sdar_gsm/run_gsm_bs256_pool.sh native 0 320000 /tmp/sdar-gsm-native-bs256-pool
bash release/sdar_gsm/run_gsm_bs256_pool.sh mixedq 0 320000 /tmp/sdar-gsm-mixedq-bs256-pool
```

If the allocator exhausts, the run is not accepted as a successful 256-in-flight
measurement; it is not silently truncated.

The actual aggregate score pipeline was also exercised on n164 with 1,319
synthetic token-ID rows: seal under the score gate, then official
`dataset.py:is_correct` scoring under the same exclusive gate (accuracy 1.0
on the synthetic correct completions).  That is a plumbing check, not model
quality.

Cluster availability requirements:

* the staged repository must contain the registered `release/benchmark_queue.py`
  (the adapter refuses to invent a fallback);
* native needs `sglang-upstream-native-059-v1` and its bootstrap Python;
* Mixed-Q needs `sglang-llada-prefill-kv-1204-v1`,
  `sdar-mixedq-model-v2`, the registered timing/gain/atlas digests, and
  `SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models`;
* both need the checkpoint `models/SDAR-8B-Chat-b32` and the holder lease.

Until a cluster plan prints `native_fits`/`mixedq_fits` for the actual
templated prompt maximum, the KV verdict is **unconfirmed**.  Do not report a
BS256 run as available merely because BS16 passed.

## 7. Independent comparison caliber

`caliber.py` records only model-independent facts: workload SHA-256, per-sample
prompt SHA-256, seed list, queue count and index rule, cap, template hash,
raw/templated prompt lengths, and first-pass coverage.  Another model's adapter
can recompute these hashes without using this model's speed or answers.

Do not compare TPF, Q/forward, or delivered tokens/s across models with
different tokenizers or samplers.  Compare quality only on the same workload
hash and first-pass set; compare speed only after each model's own caliper and
KV-fit audit pass.
