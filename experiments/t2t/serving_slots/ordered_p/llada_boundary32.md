# LLaDA v5 Q32: boundary-only D is a relabel of S

This is fixed `.85/.50`, `p=1/8`, `Q=B=32`, batch one, cap 2048.
The result reuses A1 S. It is neither a new D90 nor a result for the `.45`
W1 sampler, L's early tail OPEN, or a scheduler that varies the grant.

## Why the next forward is identical

1. Start from the same framed prompt, model, resident cache and private
   request RNG trajectory. `RequestB` only prefills in its constructor. It
   sets `q=B` before the first decoder step. No OPEN is pending at prefill.
2. `_retire` advances the head only after all valid rows are resident, with
   no remaining MASK or dirty row. EOS or the generation limit stops the
   request. D signals only after advancement to a **full, aligned, cold**
   head, not on the initial prompt span, a short final span, or a drain.
   With a fixed grant of 32 it dispatches one boundary OPEN *instead of* the
   next ordinary call. S's `ordinary_call` already selects the dense native
   path: `rows == sampled == range(start, start+32)`, no optional prefix.
3. Both dispatches invoke the same `_call`. The label is attached outside
   `backend.project` and `backend.sample`: same ordered positions and IDs,
   visible keys, cache scatter, model route and sampler arguments. The
   CUDA backend therefore has the same inputs and operations, including
   temperature zero, `.85` MASK admission, within-block fallback and `.50`
   edits. There is no extra sampler call, draw or seed reset. Equal writes
   imply equal debt, residency, retirements, delivery, stall count and stopping.
4. The metadata is **not** byte-identical. D records the current head in
   `opened` and logs a signal/decision. It never opens a future block.
   After every step `opened` contains only current or older starts. Both
   the leftover-budget tail check and promotion/discard check look for the
   *successor*, which is absent. The tag cannot feed later sampling or KV.
   This preserves the execution-state invariant for the next step.

## What was checked

The [CPU verifier](llada_boundary32.py) reran the A1 sealer on n164 and
checked the exact frozen prompt for every index 0..89. It drove the two
controllers in lockstep with the **recorded S edits**, not regenerated logits.
The D replay enables the inherited D dispatch after the common prefill;
it does not implement a second selector. Eligibility is derived separately
from S retirement, EOS and remaining span. Every decoder event was compared
to sealed S after removing only the boundary tag, including the 20 layer
Q and KV-write widths, LM-head width, sampled order, actual edits and debt.
Both controllers reconstructed every delivered token ID and per-request bill.

| A1 S replay, all 90 | Verified result |
|---|---:|
| Requests with an eligible boundary | 90 |
| Cold complete first calls; physically projected and sampler-eligible rows each | 1,357; 32 / 32 |
| Boundary work already paid by S | 1,357 F / 43,424 decoder Q |
| Remaining ordinary work under D labeling | 10,294 F / 289,626 decoder Q |
| Total decoder work, either label | 11,651 F / 333,050 Q |
| Unchanged prefill, excluded from decoder bill | 90 F / 10,853 Q |
| Short post-retirement heads (ordinary, no OPEN) | 5 |
| Terminal requests (EOS / cap without EOS) | 85 / 5 |

**Independent physical evidence already on A1:** in 43 tasks, L actually
ran 128 tagged boundary calls before its first tail OPEN (or without any
tail OPEN). The common prefix agrees with same-device S on every trace
field after label removal. Three such S/L pairs had no tail exposure at all:
outputs, final RNG hash, score and bills agreed through termination. No
post-tail L event is used as a D witness. The replay does not assert an
independently measured D CUDA logit or RNG hash for the other trajectories.
No A2 gate or new GPU generation was needed.

**Reused S score:** 76/90, macro TPF 5.106108, 43,391 delivered /
333,050 decoder Q = 13.0284% TE. D adds **0 F / 0 Q**; score and RNG
continuity follow from dispatch equivalence, not a newly scored run.

## Reproduce (read-only, n164 CPU)

From the review worktree, stream the verifier into the frozen source tree.
The [compact receipt](llada_boundary32_receipt.json) binds the archive, formal
seal and ordered per-case evidence. No raw prompts or answers are copied out.

```sh
ssh n164 '
  base=/data1/project_data/gx-erqw-20261123
  run=$base/results/ordered-mask-right-prefix-1130-v1/llada-v5-b32-A1-r3.rGG52I
  cd "$run/source" &&
    CUDA_VISIBLE_DEVICES= "$base/runtime/venv/bin/python" -B - "$run" \
      "$base/runtime/t2t-native-1125/frozen90-native/llada21"
' < experiments/t2t/serving_slots/ordered_p/llada_boundary32.py
```
