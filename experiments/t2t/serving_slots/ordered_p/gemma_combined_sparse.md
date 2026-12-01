# H0 fixed sparse Gemma acceptance

Run only on n164 H0 UUID `GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb`.
Offers run separately in order 64, 32, 128. Every request has one fixed
offer throughout. Both arms use the same frozen inputs, seeds, scorer,
model, backend and generation cap. The parent uses the sealed p=1/4,
right-edge, no-early-open and fused-closing implementation. Q64 parent
bills must additionally match the frozen H0 compact, not the A2 result.

The first three requests (#1, #10, #20) at each offer are part of the 90.
Neither an output-only match nor a hook that saw no EOS qualifies the
offer. The harness compares measured decoder addresses and widths,
all-layer KV payment, real decoder IDs and self-conditioning input,
sampler RNG and updated self-conditioning, admissions, edits, revocations,
sampled positions, and encoder inputs. It reconstructs the contiguous
terminal prefix from physical top-1, enforces no further projection after
verified EOS, and checks full IDs, scoring and exact generation bills.
The comparison ignores private debug representation. First mismatch stops
the remaining work; already completed receipts retain their status.

H0 handoff uses `/data1/project_data/gx-erqw-20261123/runtime/shared-formal-H0.lock`;
the original holder must be the sole matching owner, with stable PID/start
ticks and increasing heartbeat. The exit guard restores with
`--timeout 180` and rechecks exclusive ownership plus heartbeat progress.

Deployed stage:
`/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.0ERJQb17`.
Manifest SHA-256:
`a322af01e7bd6e107f8e61a936a938c02951d725c6860e953ebbdf6e710b8b8b`.
The deployed source overlay is the legacy H0 physical snapshot plus the
combined-contract snapshot; the fused audit and factor are byte-for-byte
from the H0 ordered-payment stage. Inputs and the local unified entry
were checked before the holder was released. Read compact per-case files
under `H0/Q64`, `H0/Q32`, and `H0/Q128`: `qualification.json` is the gate,
`complete.json` is the full separated cohort result, and `failure.json`
is written for a compared first fork. Do not infer success from a
worker's absence or count partial output as frozen90.

Q64 qualification SHA-256:
`20e921fbb16eb520221d3609d6800a95305eb31c2f2fe1eb5cc60d027d1cb6f4`.
All three qualification cases passed exact comparison and measured EOS:

| Index | Dataset / case | Decoder tick | Head | Final verified chunk | Actual Q | EOS ID | Full output IDs |
|---:|---|---:|---:|---|---:|---:|---:|
| 1 | GSM8K / 251 | 17 | 0 | `[102,166)` | 64 | 106 | 124 |
| 10 | MATH / precalculus 807 | 42 | 1 | `[61,125)` | 64 | 1 | 377 |
| 20 | HumanEval / 6 | 19 | 0 | `[238,256)` | 18 | 106 | 241 |

The launcher is PID 3301141 and the worker is PID 3305248. The Q64
frozen90 run started after the gate sealed; the same launcher advances
to Q32 then Q128 only after the preceding tier finishes successfully.

Q64 is now complete: 90/90 pairs passed exact comparison. Both arms
scored 81/90 (29/30 original, 52/60 added), with 4,122 generation forwards,
243,490 decoder rows, macro TPF 8.121, and pooled decoder TE 13.50%.
`H0/Q64/complete.json` SHA-256:
`559a54165b5ee36b50f4bd59eec55f466a3dc0d5d2b5a515302130c4f33cf39c`.
Q32 subsequently passed all three EOS anchors (#1, #10, #20); its formal
run is in progress. `H0/Q32/qualification.json` SHA-256:
`3dd315a3258b89801b20a934e0ec5a642fbb7c241a0bd0576ae44b5d6effbb20`.
These tier receipts do not certify launcher exit or holder restoration.

This queue remains H0-only, with no A800 fallback or permission to
interfere with another task. Physical A800 0 and 1 are withdrawn;
physical A800 2 and 3 remain outside this queue.

The read-only verifier is staged alongside (not inside) the sealed source.
On n164 it returns only compact status, EOS gates, final cohorts, and exit
and holder receipts:

```sh
stage=/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.0ERJQb17
PYTHONPATH="$stage/source" CUDA_VISIBLE_DEVICES="" \
  /usr/bin/python3 -B "$stage/gemma_combined_sparse_receipt.py" "$stage"
```

## Q128 independent measurement

The old Q128 pair stopped at frozen case #1 before any decoder step in
the parent. The archived parent auditor asserted `req.law == Law(1,8)`,
but `VerifiedEOSRequest` constructs Q128 with `Law(1,4)`. The candidate
was not called; the old run provides no physical first fork and no Q128
pair. The original exits, log, source, and completed Q32/Q64 were not
modified.

The separate H0 Q128 run is
`/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.q128.oWm7WLQl`.
The new source manifest SHA-256 is
`8afddb07a53906f8006575703ebf4343e400975d73fd7571a784df3a4a7e5c8a`.
It copies the old physical source snapshot, replacing only the guard and
adding a Q128-only runner. The candidate request itself remains
`79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655`.
`H0/first-blocked.json` pins the original failure, including the old log
and traceback hashes, without labeling it a semantic divergence.

The new run uses the original frozen inputs, seeds, scoring, Q128,
p=1/4, EOS policy and cap, without a parent arm. It observes actual rows
at all projection sites and checks actual KV writes in all 30 layers,
sampler/payment consistency, EOS from the measured ordered prefix,
full delivered IDs and generation encoder work. Its final receipt says
`pairs: 0`; publish new candidate scores only from `measured_cases: 90`
with full cohort accounting. It cannot establish parent equivalence.

On n164, use the same read-only verifier with `--standalone-q128` and the
new stage. The H0 shared lock and heartbeat guard remain in force; Q32
and Q64 are not scheduled by this mode.

Launcher PID `3557616`; CUDA worker PID `3560650`. The original holder
`3537194` was sole on H0 with advancing heartbeat before handoff.
The new `H0/first-blocked.json` SHA-256 is
`1873e427450729fcdc1fd4332b17afc9821206b94d3138b96acd6b9156344455`.
The standalone physical EOS gate passed on all three anchors; its
`H0/Q128/qualification.json` SHA-256 is
`4069e27fa2302ac0fed0f35a8bc634514199ee222074f2fed9a355f7aa1ea7f0`.

| Index | Head | Decoder tick | Measured verification chunk | Actual Q | EOS ID | Full output IDs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 9 | `[0,128)` | 128 | 106 | 124 |
| 10 | 1 | 30 | `[0,128)` | 128 | 1 | 306 |
| 20 | 0 | 11 | `[127,255)` | 128 | 1 | 241 |

Case #50 also exercised the delayed EOS stop: EOS 106 was measured in
the initial fused prefix of head 2 (local end 49); stopping required the
next actual 128-row verification of `[124,252)`. The run delivered 561
full IDs, with no post-EOS encoder. The offline verifier recognizes
this case from the recorded stopping chunk and the worker's independent
full-prefix verification; no worker or algorithm change was made.

The read-only verifier checked all 90 case hashes and recomputed the
three cohorts. The formal standalone receipt is `H0/Q128/complete.json`,
SHA-256 `f990db7f405a32844714117caba59494c9a8d447fd140869fbd8edab9f4a6f11`.

| Cohort | Correct | N | Generation F | Decoder Q | Macro TPF | Pooled decoder TE |
|---|---:|---:|---:|---:|---:|---:|
| All 90 | 82/90 | 31,887 | 2,614 | 274,850 | 12.872 | 11.602% |
| Original 30 | 26/30 | 10,547 | 849 | 90,848 | 13.074 | 11.610% |
| Added 60 | 56/60 | 21,340 | 1,765 | 184,002 | 12.770 | 11.598% |

All 90 requests stopped at verified EOS; none ended at the cap. The
generation bill includes 2,533 decoder and 81 encoder calls. Both worker
and launcher exited 0. H0 holder PID `3638823` (start ticks `2056649992`)
was restored and verified sole, with heartbeat advancing from 0 to
78,832. This is a measured fixed Q128 candidate result, with zero
parent pairs; neither Q32 nor Q64 was rerun.
