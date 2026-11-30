# What can same-work packing fix?

These are diagnostics on the frozen 90, not new model runs or timings. Use
the selected Gemma fused-verification results (`p=1/4`, no early opening)
against capped IBS, and the H800 LLaDA no-second-fallback Q64 against stock
Flow W2. Each comparison uses the same task indices and seeds; the baseline
and candidate executions need not be on the same device. They need not
produce the same response.

| Method minus reference | Correct | TPF gap | From length | From forward count | More F (of 90) | TPF gap on jointly correct tasks |
|---|---:|---:|---:|---:|---:|---:|
| Gemma Q32 vs IBS | 82 vs 79 | -1.994 | -0.185 | -1.808 | 78 | -2.004 (72) |
| Gemma Q64 vs IBS | 85 vs 81 | -2.841 | -0.445 | -2.396 | 77 | -2.979 (78) |
| Gemma Q128 vs IBS | 88 vs 79 | -2.991 | -0.048 | -2.943 | 64 | -2.826 (79) |
| LLaDA Q64 vs W2 | 71 vs 74 | -2.387 | -0.124 | -2.263 | 69 | -1.982 (65) |

For each pair, put `u=1/F_candidate`, `v=1/F_reference`. The length term is
`(N_candidate-N_reference)*(u+v)/2`, and the forward term is
`(N_candidate+N_reference)*(u-v)/2`. They add exactly to the observed
per-request TPF difference; average the terms over requests. This symmetric
split describes arithmetic, not causality. The jointly correct subset is a
sensitivity check, never a replacement panel.

**Constant-work upper bound.** Keep each candidate's own delivered `N`,
total selected decoder rows `D`, regular budget `q` and number of generation
encodes `E`. Even ignoring dependencies and packing every decoder call
perfectly, generation requires at least `ceil(D/q) + E` forwards per
request. Average `N/(ceil(D/q)+E)` over the 90 before comparing with the
reference. Pure prompt prefill is not generation. Do not pool requests into
one perfectly packed job; this is a single-request objective.

| Fixed operating point | Measured TPF | Ideal same-work upper bound | Reference |
|---|---:|---:|---:|
| Gemma Q32 | 4.846 | 4.911 | 6.840 |
| Gemma Q64 | 8.210 | 8.508 | 11.050 |
| Gemma Q128 | 13.418 | 14.755 | 16.408 |
| LLaDA Q64 | 7.619 | 8.128 | 10.006 |

**Is the deficit concentrated in a handful of requests?** Hold each candidate
answer length `N` and generation encoder count `E` fixed. To match *that
request's* reference TPF, at most `floor(N * F_ref / N_ref) - E` decoder
calls are available. Even with perfect packing, this gives a lower bound on
the number of selected rows that would have to disappear. A zero-delivery
reference imposes no target; fewer than one available decoder call makes a
positive target unattainable at fixed `N,E` (no such case on this panel).

| Contrast | Requests needing fewer real decoder rows | Of those, both answers correct | Minimum rows to remove / current decoder rows |
|---|---:|---:|---:|
| Gemma Q32 vs IBS | 81/90 | 66 | 58,717 / 212,127 |
| Gemma Q64 vs IBS | 80/90 | 70 | 62,822 / 251,435 |
| Gemma Q128 vs IBS | 55/90 | 46 | 26,539 / 253,578 |
| LLaDA Q64 vs Flow W2 | 70/90 | 47 | 179,369 / 507,501 |

This answers a stronger question than tying the *mean* TPF, where gains on
some requests can offset losses on others. The row counts do not identify
safe rows to drop, predict scores after changing the algorithm, or measure
latency.

For the exact **fused** Gemma candidate at Q64, the 4,252 measured calls
break down into 2,726 ordinary samples, 741 pure writebacks, 515 pure
verifications, 179 joint writeback/verifications, and 91 generation
encodes. Only 18 of the joint calls use the original joint mode; 161 use
the partial-prefix variant. [Case-level counts for all three budgets](gemma-fused-roles.json)
include the six original pilot pairs where they were part of the sealed
90. The Q64 route breakdown does not fill the previously unavailable route
column for the *different*, close-off S control.

As a separate, deliberately unrealistic bound, leave `N` and all other
calls unchanged and make just one role free. Deleting **every** pure
verification leaves a TPF deficit of 1.125/1.666/1.757 versus IBS at
Q32/64/128. Deleting every pure writeback leaves 0.613/0.920/0.466.
Neither calculation grants a real algorithm permission to skip a dirty row
or use stale logits. It is not a performance claim for either intervention.

**Decision:** to match these references, changing only batch packing or only
removing terminal verification is insufficient under the stated assumptions.
Keep the ordinary MASK order, right-edge clean prefix and paid dirty
semantics fixed. Look for a change to the trajectory that reduces required
work at comparable output quality. Report paired N, F, decoder Q and
quality so a change in answer length is not mistaken for less work.

Reproduce the table and its original30/new60 splits with
`python -m tools.fixed_gap_components`. For the cluster-only route extraction,
use `--extract-routes /data1/project_data/gx-erqw-20261123/results` on n164;
the producer checks the three frozen seals and reconciles the per-case
bills and, for the two historical tiers, physical decoder widths. The
compact JSON contains counts and digests, no generated text or model traces.
