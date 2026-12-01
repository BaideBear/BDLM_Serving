# LLaDA 2.1 response-sampling smoke (A800 physical GPU 2/3)

Real-GPU smoke of the Q-response sampler, 2026-11-30. One task (`gsm8k/167`,
index 0) walked to EOS (cap 2048) unless stated. No H800 was touched, no holder
was taken, and the stage lived in `/dev/shm`; only the small receipts below were
copied out.

## What was exercised

| Path | Mother policy | Forward budget |
|---|---|---|
| `native` | fixed-request v1 candidate | `Q=B` every decision |
| `random` | fixed-request v1 candidate | `q ~ U{4,8,16,32}` per decision, 2B excluded |
| `flow2` | official FlowBlock packed W=2 | 32 first, 64 once a second block spawns |
| `native_ref` | original generator (`runtime/serial.SerialKernel`) | full block 32, `.5/.5`, 16 post-edit steps |
| `suffix` | one budget once, then `B/2` to EOS | paired complete suffixes |

The candidate paths support scans at successive decisions; each candidate
forks the live KV bank (one D2D copy) and runs one paid decision. Original
native and W2 are timing references here, not complete scanned mother paths.

## Cold start and full-path cost (A2, A800 GPU 2)

| Run | load | prefill | decode | mother F | mother Q | N | TPF | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native, no scan | 12.3 s | 0.79 s (58 rows) | 7.11 s | 53 | 1,386 | 258 | 4.868 | 36.3 |
| native, scan each decision | 13.3 s | 0.77 s | 38.07 s | 53 | 1,386 | 258 | 4.868 | 6.8 |
| random, scan (gate-fixed) | 13.5 s | 0.79 s | 62.65 s | 86 | 984 | 269 | 3.128 | 4.3 |
| FlowBlock W=2 (A3) | 12.8 s | 0.63 s | 8.97 s | 41 | 1,888 | 330 | 8.049 | 36.8 |

The scan costs 5.4x the mother decode on the native path (235 extra forwards).
FlowBlock's 1.65x TPF is bought with 1.63x longer forwards: tokens/s is the same.

## Gate: observed lower bound is not the native spawn signal

The first version divided observed confident masks by *all* masks and treated
missing masks as below tau. That is a lower bound. Fixed:

* a tick's gate is `complete` only when every mask of the block was projected;
  otherwise `fired=None` and the menu says `2b_gate_unknown`;
* ambiguous sparse ticks get a **shadowed full-block observation of the same
  pre-update state**, charged as `shadow_F`/`shadow_Q`;
* gates are keyed by block start and dropped when that block stops being head
  or successor (retirement invalidation).

Random path with the fix: 86 decisions, 47 shadow forwards (1,504 Q), 26
mother-complete gates, 4 explicit unknowns; `2b_spawn_signal` 40,
`2b_gate_unknown` 4. Native (`q=32`) needs no shadow (0/53) because a full-block
tick observes every mask; a retirement immediately empties the gate record.
9 retirements produced 9 empty records, and the next sparse decision rebuilt the
successor's gate by shadow. Runs made before the fix (`random0`, `native1/2`)
stay diagnostic; `q=32` rows are unaffected because every mask is observed.

## Isolated vs candidate-packed projection

One batch row per candidate, query rows padded to the widest candidate,
per-candidate KV, MoE groups split per candidate at exact row counts.

| Decision | isolated (4 calls) | packed (1 call) | physical rows / useful |
|---|---:|---:|---:|
| cold 6-row block | 308 ms | 251 ms | 24 / 22 |
| full 32-row block, 4 dirty | 424 ms | 368 ms | 128 / 47 |

* Sampling decisions agreed in **32/32** budget-state comparisons.
* Logits were **never bitwise equal** (max |d| up to 2.5): the batched call
  changes BF16 results even though MoE groups are exact by construction. Which
  sublayer first differs is not measured.
* A candidate packed alone (`q=32` in a split pack) *is* bitwise equal to its
  isolated forward, which localises the drift to batch/padding shape, not the
  adapter.
* A wide forward also changes a sparse candidate's context: at the cold block,
  projecting all 6 rows instead of the 4 selected rows changes the 4 rows'
  logits by up to 2.5.

## Paired complete suffixes (ETA basis)

Task 0, anchors at decisions 8 and 20; each anchor runs every offered budget
once, then `B/2` to EOS. All 10 suffixes completed.

| Anchor | q4 | q8 | q16 | q32 | q64 |
|---|---:|---:|---:|---:|---:|
| 8 | 6.22 s | 8.43 s | 5.96 s | 7.44 s | 6.72 s |
| 20 | 4.94 s | 4.63 s | 4.31 s | 4.90 s | 4.58 s |

58.1 s covers **2 anchors per task**: a cost probe, not the protocol. The
protocol scans every decision of three paths, so this cannot be scaled into a
panel ETA. What is measured: 1 anchor x 5 budgets ~ 29 s, 2 anchors ~ 58 s;
native mother with per-decision scans 38 s (53 decisions), random 63 s (86
decisions), FlowBlock mother ~10 s (its scan is not wired). A protocol ETA
needs the per-task decision counts of all 90 tasks plus the native/FlowBlock
scan bridges; an earlier "~2 h" figure that assumed 2 anchors was wrong and is
withdrawn.

## Sibling continuations as a batch (legal 4-arm anchor)

Anchor: decision 4 of the native path, state `M/U/D = 32/32/0`, menu
`[4,8,16,32]` with `2b_not_offered` (same state as the gated native run, so no
instrument-only 2B arm). Four siblings take `q=4/8/16/32` once, then continue at
`B/2=16`; serial runs them one at a time, batched runs all live lanes in one
model call per step.

| | serial | batched |
|---|---:|---:|
| end-to-end (4 suffixes) | 32.98 s | 30.32 s |
| speedup | 1.00x | **1.09x** |
| branch logical F/s, excluding the shared mother | 9.31 | 10.65 |
| branch logical F, including the four first actions | 307 | 323 |

The original timing printer counted four already-paid mother forwards in
each of the four lanes; the corrected rates above exclude all 16. Work
amounts differ between the runs. Their final trajectories differ; that is
not the acceptance test requested for this protocol. See the paired
single-step decisions below. These four suffixes are timing probes only.

## Single-step width controls (identical snapshot)

One decision on the same snapshot, four projections of the same plan: solo
(batch 1, exact width), batch 1 padded to 32 query rows, a batch of four
identical lanes, and a mixed batch of the four tiers. A2: task 0, anchors
0/4/10. A3: task 1, anchor 4. **16 tier-cases = 4 anchors x 4 tiers**; one
decision each.

| Control | logits bitwise | max abs | writes equal | action counts |
|---|---|---|---|---:|
| padB1 | 3/16 | 0.0-2.375 | **16/16** | M2T = writes, T2T = 0 |
| homogeneous batch x4 | 0/4 | 0.25-2.375 | **4/4** | lanes identical to each other (4/4) |
| mixed 4-tier batch | 0/16 | 0.25-2.875 | **16/16** | per tier as solo |

Totals over the 16 cases: **188 selected rows, 173 sampled, 39 writes
(39 M2T, 0 T2T), 1 no-op step**. Mixed writes are identical in 16/16.

* **Padding alone changes logits** (batch stays 1). The three bitwise-equal
  padB1 cases are q32 with 32/32/31 rows (pad 0/0/1 row); everything padded by
  more than one row differed (max abs up to 2.375).
* Four identical lanes are bitwise identical *to each other* but not to solo:
  batch size is the second shape knob.
* **First differing decoder layer is layer 0 in every anchor** (max abs
  0.00098-0.0156, mean ~1e-5), so no accumulation through 20 layers is needed.
  The hook is on the decoder-layer output: it does **not** separate attention
  from the MLP, and no "dense GEMM" attribution is made.
* No write mismatch in 16/16 tier-cases, including the no-op tier (d10 q4:
  4 selected rows, 0 sampled, 0 writes). Closest-to-threshold margin was not
  recorded; `min_p1` at anchor d4 is 0.9995/0.4169/0.1657/0.0994 for
  q4/q8/q16/q32 (the low values are rejected writeback rows, not near-flips).

Exact fallback: **batch 1 at the plan's exact width**. Any padded or multi-lane
projection is decision-equivalent in this sample but not bitwise.

## Native parity: not established on A800

`native_ref` is the original generator, not the candidate at Q=32. Prompt ids
match the archive exactly; the output diverges at token 2
(285 vs 237 tokens, F 51 vs 45, Q 1,632 vs 1,440). A same-GPU repeat is
bit-identical, so the run is deterministic; the archive row was produced on the
other stack (n164/H800). Token parity must be re-established on that stack and
is **not claimed** here.

## Open gaps

1. Per-decision scans on the FlowBlock and native_ref mothers need a KV
   transplant; only the kernel paths are scanned today.
2. Sparse-tick gates are exact only through the charged shadow forward. Whether
   a shadow every ambiguous tick is affordable at 90 tasks is open.
3. Packed equality is decision-level, not bitwise. Any use that needs bitwise
   parity must run that candidate alone.
4. Suffix ETA uses the mechanical menu (2B whenever executable), an upper bound
   relative to the gate rule.
