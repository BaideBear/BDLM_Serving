# LLaDA 2.1 Q4 strict 6+84: complete fixed90 audit

Strict-only audit. No model was loaded, no inference was run, no raw tape was
copied, and no full-block / admission / half-acceptance comparison was made.
This arm is independent of the published Q8 audit and does not touch it.

## Result: complete90

The six-case strict qualification and the 84-case complement are both complete
and released on A3. All 90 cases passed registered-split, producer-seal, raw
writeback, 20-layer Q, output-ID, N, official-score, prompt/seed/native checks.

| Cohort | Correct | N | F | Q | Macro TPF | TE | Peak | Terminals |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Original 30 | 25/30 | 15,426 | 10,891 | 41,196 | 1.48930 | 37.4454% | 4 | 28 eos / 2 cap |
| New 60 | 47/60 | 31,130 | 21,667 | 82,376 | 1.51096 | 37.7901% | 4 | 56 eos / 4 cap |
| Frozen 90 | 72/90 | 46,556 | 32,558 | 123,572 | 1.50374 | 37.6752% | 4 | 84 eos / 6 cap |

## Paired control against the sealed Q4 full-block arm

Same board, same bundle modulo `fixed90.py`/`transport.py`, same checkpoint,
scorer, samples and native references. Only the sampler mode differs.

| Arm | Original 30 | New 60 | Frozen 90 | Peak Q |
|---|---:|---:|---:|---:|
| Q4 full-block (`llada21-live-fullblock-fixed90-v1/Q4`) | 20/30 | 48/60 | **68/90** | 32 |
| Q4 strict (this audit) | 25/30 | 47/60 | **72/90** | 4 |
| Δ strict − full | **+5** | **−1** | **+4** | |

The 68 was therefore a full-block artifact on the original-30 cohort, not a
Q4 capacity limit: under strict execution Q4 reaches 72/90, equal to the strict
Q8 point (72/90) and to the full-block Q8 point. The original-30 cohort carries
the entire gain (+5); the new-60 cohort moves −1.

Registered split:

```text
six        = [7, 13, 25, 33, 55, 71]   complete 6  / launcher exit 0 0 0
complement = 0..89 minus six           complete 84 / launcher exit 0 0 0
union      = 0..89                     exact, no overlap
verified   = 90 / 90
missing    = original30 0; new60 0; frozen90 0
```

## What was checked per case

- Registered strict scope: the six worker registration is exactly the six IDs;
  the complement registration is exactly the other 84; the union is 0..89 with
  no overlap and each arm carries its own `bundle_sha256`/`runner_sha256`.
- Producer seals: each arm's `complete.json` matches every case SHA;
  `worker.ndjson` has `transport_sealed` and `sealed` for every case; no
  `case_error`; both `pipeline.exit = 0 0 0`.
- Raw physical work: every tick has `response_mode=strict`, `offer=4`, `q<=4`,
  `layer_physical_q == [q]*20`, `decoder_F=1`, `encoder_F=encoder_Q=0`, no
  admission rows, no `admission_start`, and `over_offer_Q=0`. Peak is 4.
- Writeback: `dirty_before` equals prior debt; `dirty` equals `rows & debt`;
  `written_absolute` equals the written map keys and is a subset of sampled;
  `dirty_after = (debt - rows) | written`.
- Token IDs: output is rebuilt from `written` positions starting at
  `prefill.decoder_q`; its digest equals `ids_sha`; length equals `output_ids`;
  MASK/EOS placement is terminal-correct.
- Official score/N: the decoded output is rescored with the pinned
  `bdlm_serving.evaluation.scoring`; N is recomputed from the tokenizer special
  set; both match the compact row.
- Prompt/seed/native: task identity and seed come from frozen `samples.json`;
  `reference/<i>-native32.json` is hash-checked; `AutoTokenizer` chat-template
  replay must equal native `prompt_ids`; `prompt_sha256` and prefill width are
  checked.

## Execution notes (reproducibility)

- A3 only, single process, exclusive `flock` on `/dev/shm/gpu-a3.lock`; two
  exact zero-memory / zero-compute-PID guards before load; `RELEASE` after exit.
- `TMPDIR=/tmp`. The code-eval sandbox binds its temp folder into `bwrap`; a
  `/dev/shm` temp dir makes that source unresolvable and kills the first
  humaneval case. The sealed Q4 full-block attempt 163518Z died exactly there
  and its `-resume` fixed it with `TMPDIR=/tmp`. This arm preflights a real
  `score()` call and prints `BWRAP_SCORE_PREFLIGHT_OK` before the GPU.
- The 84-case case set is rendered as a comprehension, not a literal tuple: the
  Q4 transport rewrites every int literal `16` to `4`, so a literal tuple would
  have silently re-indexed case 16 as case 4. The transport's shape guard
  refused the first attempt for exactly this reason.

## Source evidence

```text
six bundle manifest      8beff49dea94fdeae11b86f90e548bbb76cfc3e3f126678fefe0be6798bcb831
comp bundle manifest     57594f9589fe6155fd0f3aa0e565ab8cecc06b58333f919745e506250638c85e
sealed Q4 full bundle    00176188a04430a5ed805dbdc387b0e7fcff5b6c58725a40dddf6db85646e7ed
six runner              77f400074e9e67656c1b45a0edc0a30b378b9605fd9f5a1a80511b08851c1d95
comp runner             e17757e9ec9280a9eec72e264eb4bfcd53ef1398f2d3d72936b42684cd2467d8
checkpoint              d4b48682fb49b315db221a96e288fb01ea20499f6aa4e4ef705ec9a2b328a918
scorer                  a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692
samples                 bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed
uuid                    GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c

six  complete            b38da8683de31c3f8272660fabc33fbd1fa1e4e4bf009852f57da21dbcbc4878
six  worker              fbf9e5dfb838f03a9e1d1e47b3061253168188b9e19c6769ea43db1ebe93246f
comp complete            39f638240c4930b81db3e60a98b5fc514d52efb44b74d8102225f24f8ce04393
comp worker              a7ec328736d2ac7951b9a495ed18a19d1cba4f4127e0be99bb513602d155f0ac
```

Each arm's bundle differs from the sealed Q4 full-block manifest in exactly two
lines (`fixed90.py`, `transport.py`); the other 545 of 547 entries are
byte-identical.

## Files / merge paths

- **Audit cases:** `stage90.json` — 90 per-case rows plus source state and
  aggregates.
  SHA-256: `753ad423bfd7c6967384648b6dc23b60aa3e5d9625c277204683bf941323bf94`.
- Compact CSV: `cases90.csv` — 90 rows plus header, same columns as the Q8
  control, TPF left unrounded for plotting.
  SHA-256: `e2775a912ddb2d38fd8d3847a77e6d68e0d7173dfc623abe63314d7a227f408a`.
- Auditor: `tools/llada_q4_strict_fixed90_stage.py`.
  SHA-256: `98b6c38b4fe0341acdd9df0fc34c6dd2703c705b69f142c397080d62d3c701f7`.
- CSV emitter: `tools/llada_q4_strict_cases_csv.py`.
  SHA-256: `763e0a5b74c3e0e88d8b1ea253e7001108aee1e26855fb8b7033a84c498ce654`.

No raw `case-*.ndjson` or `cases/*.json` files are copied into this worktree.

## Rerun on n164

```bash
V=/data1/project_data/gx-erqw-20261123/runtime/venv/bin/python
D2=/data1/project_data/gx-erqw-20261123/runtime/fixed-baseline-deps
R=/data1/project_data/gx-erqw-20261123/results

CUDA_VISIBLE_DEVICES= PYTHONPATH="$D2" \
$V tools/llada_q4_strict_fixed90_stage.py \
  --six-root $R/llada21-live-strict-fixed90-q4-a3-v1-six/attempt-20261128T195005Z-a3 \
  --complement-root $R/llada21-live-strict-fixed90-q4-a3-v1-comp/attempt-20261128T195302Z-a3 \
  --out /tmp/llada-q4-strict-stage.json
```

The script is CPU-only and does not load model weights. It emits `complete90`
only when both sources are complete and released and all 90 cases pass; it
never emits a partial 90 as successful.

## Retained negative attempts

Kept for provenance, not part of the result:

```text
…-six/.discard/dryrun-attempt-20261128T194308Z-a3          receiver stub, no GPU
…-six/.discard/aborted-launcher-attempt-20261128T194820Z-a3 killed process group
…-six/attempt-20261128T194401Z-a3                          0 1 0; bwrap TMPDIR under /dev/shm
                                                           (2 seals retained: 07, 13; died on 25)
…-comp/.discard/shape-drift-attempt-20261128T195212Z-a3     0 1 0; refused before GPU
```
