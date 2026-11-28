# Gemma strict Live: three consecutive native rejections

Fixed six 7,13,25,33,55,71. A2/Q64 and A3/Q128 independently ran the same `run.py`, same checkpoint, prompts, seeds, cap 2048 and scorer. The factor takes a still-unaccepted position only after identical ordinary **drawn** IDs, all actively projected and natively rejected, each FP32 drawn-token probability strictly greater than 0.5 on three adjacent physical decoder calls of the same block. A skipped call, changed token, native admission, special, low confidence, or changed block breaks the streak. No measured-frontier filter, row swaps, allowance, stale logits or extra sampler clock. Both native draws (including renoise) finish before merging extras; ordinary acceptance and ID debt, native T2T, revocation, verification, encoder and EOS are retained. Verified equivalence is only before the first treatment fork, not after.

Historical `gemma-q128-live-frontier-a3-YuyGIbSQ` applies a filtered two-call policy; `gemma-q128-live-agreement-a3-QM86IUzQ` only observes. Historical paid IBS, including Q64 repeat-cut, is a different sampler and not a matched Live control. The old Live Q128 observer gives 17 opportunity row-events on 12 ticks in four cases. Reproduced on A3 including draws, probabilities, IDs, physical positions, events and encoder. On both boards six bare/observer executions match before enabling treatment. The subsequent comparison is within board and budget, not between devices.

| Board | Arm | Correct | N | Decoder F + encoder F | Selected decoder Q | Macro TPF | Pooled TE |
|---|---|---:|---:|---:|---:|---:|---:|
| A2 Q64 | Strict Live | 6 | 1433 | 176+2 | 10457 | 8.079 | 13.70% |
| A2 Q64 | Triple | 6 | 1402 | 186+2 | 10937 | 7.763 | 12.82% |
| A3 Q128 | Strict Live | 6 | 1420 | 117+3 | 12451 | 12.160 | 11.40% |
| A3 Q128 | Triple | 6 | 1419 | 117+3 | 12559 | 12.278 | 11.30% |

F excludes initial prompt prefill and includes generation-time encodes. TE is total N / total selected history-reading decoder Q. Physical hooks verified the position tape and 85 projection widths per forward; peaks 64/128 respectively. At every first fork, compare current row geometry, native draws/decisions, local RNG state, clock, SC membership, initial debt, all 30 generated-KV layers' live-slot bytes, and the common history. This is not a bytewise claim about all encoder cache tensors. Every extra generated admission was physically paid with the new ID on the next forward.

| Index | A2 parent opportunities / actual extras | A2 first tick | A2 delta F / Q | A3 parent opportunities / actual extras | A3 first tick | A3 delta F / Q |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 2 / 1 | 11 | +1 / -12 | 7 / 5 | 8 | -2 / -67 |
| 13 | 3 / 1 | 13 | +15 / +876 | 4 / 45 | 6 | +1 / +103 |
| 25 | 0 / 0 | none | 0 / 0 | 0 / 0 | none | 0 / 0 |
| 33 | 15 / 3 | 10 | -1 / -57 | 1 / 1 | 6 | 0 / +13 |
| 55 | 4 / 2 | 13 | -5 / -327 | 5 / 3 | 7 | +1 / +59 |
| 71 | 0 / 0 | none | 0 / 0 | 0 / 0 | none | 0 / 0 |

A2: parent 24 hits / 5063 measured unresolved row-events (11 ticks); treatment 7 / 5457 (6 ticks), all 7 paid. A3: parent 17 / 6033 (12 ticks); treatment 54 / 6188 (10 ticks), all 54 paid. Both unexposed cases are exact including IDs, event tape and bill; the four exposed cases changed delivered IDs at both budgets. Six tasks, eight exposed budget/case pairs, no accuracy inference beyond these cases. Do not promote either or expand to 90: Q64 costs more and macro TPF falls; Q128 has no total F saving and consumes more Q. Most Q128 extras occur in one diverged request (#13), not 45 independent exposures.

Q32: no new GPU run. Archived native Live traces (`gemma-q32-lastmiss-a3-g6O5gxK5`, indices 0/10/20) *do* contain drawn-token confidence. Exact triple row-events 16/1/0 on 7/1/0 ticks, denominators 1132/1048/415 measured unresolved rows. Different three cases, no matched six or performance conclusion.

Raw, sealed registration, audit and release receipts: n164 `/data1/project_data/gx-erqw-20261123/results/gemma-live-paid-triple-a23-six-v1/`. `A2/raw.log` and `A3/raw.log` remain there. Registration SHA256 `25dcb40dbb7b08c1e474523bf876756a67d5e1f68d58b6befd74706c9c68ba48`; both relays exited 0 and GPUs were independently checked at 0 MiB, no PID. No further run scheduled.

`preregister.py` rebuilds the compact reference on n164. `launch.sh BOARD OFFER REG_SHA` consumes that registration on stdin; source pins for the reused Live runner, native observer/merge, historical fork checker and runtime are enforced by the launcher. `audit.py A2` and `audit.py A3` run on the n164 archive with its existing Python 3.10+ runtime and no model. The per-case compact files here are `a2-q64.json`, `a3-q128.json`; `source.sha256` is the immutable prelaunch manifest, not a hash of post-run reports.
