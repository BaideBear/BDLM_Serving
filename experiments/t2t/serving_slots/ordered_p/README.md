# Ordered MASK, right-edge prefix, frozen 90

**2026-11-30: `p` is searched only with early block opening disabled.**

[Fixed-budget comparison: both models, charts, exact values and cohort CSV](paired_results/README.md).
Only completed frozen-90 observations enter the chart. The direct 2B route
is a separate experiment, not the fourth-share curve continued past B.

**Gemma boundary-only reproduction.** [Runner](gemma_next_boundary.py),
[boundary authorization and physical-row checks](gemma_next_boundary_common.py),
[90-pair sealer](gemma_next_result.py). In the D arm, the first fresh-head
decoder call *after* a continuing encoder commit projects 32 rows; no
successor is opened during the previous block. The first block of the request
is unchanged. Subsequent ordinary calls use the fixed offer. S is generated
on the same physical GPU as D and must match the archived stock control.
This does not imply that the archived control was generated on this GPU.
The six gate pairs are not added to the formal 90.

Under n164 `results/ordered-mask-right-prefix-1130-v1/` the exact Q128
run directory is `gemma-next-Q128-A1-v2.20261130b` and the Q64 run directory
is `gemma-next-Q64-A0-v6.20261130f`. Use the run's deployment registration
and source snapshot for exact historical reproduction; the unified runner in
Git includes the later Q64 adapter. From the results root, run
`python gemma_next_result.py <run-directory>` to verify a finished run.
This reads the exit receipt, source hashes, frozen control, qualification and
formal streams; it does not launch inference.

**Current controls.** [Gemma's fixed Q256 OPEN comparison](gemma_q256_open.md)
and [Q512 against W2](gemma_q512_s.md) use the frozen request sampler.
For smaller Q, see the [same-panel S / capped-IBS audit](gemma_ibs_gap.md).
For LLaDA see the [first-tail-OPEN visibility experiment](llada_open_visibility.md)
and its separately metered end-to-end writeback-before-OPEN treatment.

**OPEN32 progress, 2026-11-30.** The previous frontier searches are off.
Do not restart them. The H0/H4 queue completed LLaDA Q8, Q4, then Q16 on the same
90 tasks. No-open vs early-open accuracy at Q4 is 73 vs 38: 24 vs 12 on
the original 30 and 49 vs 26 on the added 60. Q8 is 76 vs 42; Q16 is 77
vs 50. The strong Q32 W1 control uses a different threshold; it is not the Q32 extension of
these small-budget runs. On the completed Q32 extension of the small-budget
policy, S scored 76/90 (TPF 5.106, TE 13.03%) and L scored 67/90
(4.671, 10.64%). The [two-model focused chart](paired_results/selected-policy.png)
shows the measured fixed policy at all ten regular budgets against its controls.

On Gemma Q32 both arms scored 83/90 (one answer rescued, one lost); OPEN
reduced TPF from 4.846 to 4.690. Its 73 mixed drain calls used 1,890
successor rows, of which 738 were selected for sampling. On Gemma Q64
the sparse-step-only control had 3,168 eligible drain rows
on its recorded trajectories. The full policy actually borrowed 3,046 rows
in 55 drain calls (2,139 sample candidates and 907 refreshes). This did not
improve the old control's 84/90: TPF went from 7.753 to 7.686, versus 8.068
and 85/90 for no OPEN. At Q128, L borrowed 3,684 drain rows, including 2,477
selected for sampling. It lost 2 tasks and rescued none against S (86 vs
88). Its 74 OPEN and 103 rebuild calls were real and billed. Both
quality losses were in the original 30; measured TPF fell in both cohorts.
The [matrix](paired_results/README.md) reports measured results separately
from the what-if calculation that waives OPEN/rebuild charges on the same
outputs. No A800 holder is used. Full generation receipts remain on n164.

Gemma Q64 files: [frozen parent](q64_parent.py),
[early open and normal/drain loan](q64_parent_open.py),
[90-case pair driver](q64_parent_90.py),
[eligibility replay and treatment qualification](q64_parent_drain.py),
[post-run accounting](q64_parent_audit.py). The `sparse-only` and
`sparse-plus-eligible-drain` receipts are different protocols.

Gemma Q32 uses the [paired runner](gemma_stock_open_parent_a2.py),
[complete request](gemma_stock_open_parent_full.py) and
[physical accounting](gemma_stock_open_parent_full_verify.py). Its
[reporter](gemma_stock_open_parent_brief.py) checks that the 5 qualification
trajectories recur unchanged in the 90. The [Q32 compact](paired_results/gemma-q32.json)
separates mixed sparse and mixed drain calls, including sampled and refreshed
successor rows. All 9 staged files match the n164 `src-r2/stage.sha256`.

Gemma Q128 uses a [stock parity gate](q128_parent_gate.py),
[cross-block policy](q128_parent_open.py), [runner](q128_parent_run.py) and
[independent audit](q128_parent_audit.py). The [Q128 compact](paired_results/gemma-q128.json)
identifies the completed `A3-v3` stream, scorer, reference and both exit
codes. The archived worker's 11 Python file hashes match `bundle.sha256`.
Reproduce with its registered base checkout as well as that overlay:
on A3 `bdlm_serving/methods/t2t/serving_profiles.py` under
`/gs/work/gemma-paid-agreement-q128` had SHA-256
`fc03939e45e5a8343d30b08b2db0e581e1762a0181a04f6e78e3c0c487f7819d`.
That exact file is available at Git commit `a3b56dc`; a later base passes
the additional `continuous_rng` keyword, absent from the archived interface.
Do not replace the base with the latest checkout when replaying the overlay.
Earlier qualification attempts are not part of any denominator.

| Stage | Independent variable | Arms | Fixed settings |
|---|---|---|---|
| P | Clean-prefix share `p` | 0, 1/8, 1/4, 3/8 | No successor, no OPEN grant. LLaDA Q4/8/16, Gemma Q32/64/128. No search of sampling thresholds or optional close behavior. |
| OPEN32 | Early opening | S: do not open; L: tail-open | Same frozen `p` rule, scorer, seeds, 90 IDs and native sampling. Compare L to S directly. |
| Attribution | Timing of the extra 32 | D: use the same grant only at the ordinary boundary | Compare L to D in addition to, not in place of, S. No E/eager arm. |

Tail means the preceding ordinary forward ended with `0 < unresolved <=
floor(valid_span/4)`. A legal independent 32-row call may be granted once per
new physical block. Never require that the ordinary forward have 32 rows of
slack. All cross-block calls use a physical block-causal mask. The independent
call counts in F and Q. Regular calls after opening use only ordinary Q. At 2B,
evaluate both entire adjacent blocks, not a partial OPEN.

Do not multiply OPEN arms by the P grid. Reuse the frozen S arm only when its
policy, input IDs, scorer and accounting match exactly. A successful yes/no
comparison needs a complete paired 90; if a model cannot execute OPEN32
correctly, report that limitation rather than omitting the S results or using
an old gated profile as L.

`freeze_s.py` registers **one constant share per model across its three
sub-block budgets** for the paired opening comparison. After worker completion
the script verifies all 1,080 distinct `(case, q, p)` keys, frozen identities,
and projection bills, then ranks the four constants by worst-tier number
correct, sum of the three numbers correct, geometric mean of same-tier macro
TPF relative to `p=0`, then smaller `p`. Short or failed worker streams cannot
seal a result. The evidence includes full90, original30, new60 and individual
datasets. Freezing the comparison parameter is not acceptance of the algorithm,
an independent validation set, or a claim that a baseline was beaten.

**Does one question decide the frozen share?** Reapplying the same ranking
after dropping one question (all of its shares and budgets together) keeps
LLaDA at 1/8 for 83 of 90 omissions; the other seven pick 3/8. Gemma keeps
1/4 for 87 of 90; the other three pick 1/8. Original30 alone would select 0
and 1/8 respectively, while new60 alone reproduces both full-panel choices.
Dropping HumanEval changes both rankings (to 3/8 and 1/8); dropping GSM8K
or MATH does not. These counts describe sensitivity on this panel, not
probabilities of winning on held-out data. The OPEN experiments retain the
registered full-panel shares. [Exact evidence](share-stability.json) and
[receipt-only reproduction](share_stability.py).

## LLaDA 2.1: frozen S-only grid

H0 and H4 completed 1,080 distinct `(task, budget, share)` measurements.
The registered ranking selects **p=1/8**. Its worst tier (73 correct)
ties both 0 and 3/8, and its three tier scores sum to 226, versus 223
and 222 respectively. The geometric mean of TPF relative to p=0 is 0.967:
this was a quality-first choice, not the fastest setting.

| Regular Q | S at p=1/8: correct, TPF, TE | Same-Q Optimus IBS (capped): correct, TPF, TE | S-only correct / IBS-only correct |
|---:|---:|---:|---:|
| 4 | 73/90, 1.590, 40.29% | 69/90, 1.395, 35.66% | 5 / 1 |
| 8 | 76/90, 2.578, 33.38% | 72/90, 2.364, 29.36% | 7 / 3 |
| 16 | 77/90, 3.705, 24.81% | 72/90, 3.375, 20.54% | 10 / 5 |

Compared with S at p=0, Q4 has identical scores and bills; Q8 gains
one correct and Q16 gains two, both at lower TPF. On the original 30
the selected share ties p=0 at Q4/Q8 and loses one at Q16; on the
added 60 it ties at Q4 and gains one and three at Q8/Q16. Against IBS,
the original-30 score margins are +1, 0, +1. These are paired descriptive
results on the selection set, not a held-out test of the share.

The full-block references use other budgets: native Q32 is 75/90,
5.677 TPF, 15.56% TE; stock Flow W1 at Q32 is 75/90, 7.111, 17.30%;
stock Flow W2 at Q64 is 74/90, 10.006, 11.61%.

![LLaDA four shares vs same-budget IBS](llada21-s-grid.png)

[All four shares, including original 30 and additional 60](llada21-s-grid.csv) ·
[Per-budget paired wins, losses and costs](llada21-s-pairs.json).
Frozen S evidence SHA-256: `501143c6814e3807fc32dca07d623528dcc16bdc5dd8b789be563e55a9f84b15`.

### How much optional prefix is actually selected?

`p` is a share of the remaining budget after mandatory work, subject to
integer rounding and available prefix positions. It is **not** the share of
all selected decoder rows. The denominator below is actual selected Q, not
the nominal offer multiplied by F.

| Model | Regular Q | Optional prefix Q / all decoder Q | Actual share | T2T at optional prefix positions |
|---|---:|---:|---:|---:|
| LLaDA, p=1/8 | 4 | 0 / 119,398 | 0.00% | 0 |
| LLaDA, p=1/8 | 8 | 688 / 145,273 | 0.47% | 0 |
| LLaDA, p=1/8 | 16 | 9,010 / 174,689 | 5.16% | 22 |
| Gemma, p=1/4 | 32 | 8,888 / 207,728 | 4.28% | 264 |
| Gemma, p=1/4 | 64 | 11,328 / 247,314 | 4.58% | Not recorded in compact S |
| Gemma, p=1/4 | 128 | 13,092 / 253,634 | 5.16% | 24 |

In LLaDA Q4, `floor(remaining/8)` is always zero. Q8's difference from
`p=0` cannot be attributed to directly editing an optional prefix token:
it made no such edits. Changes to cached representations and which MASK
rows were selected remain possible explanations; the grid does not separate
them. [Counts and bills](selected-prefix-use.json) · [Reproduce](selected_prefix_use.py).

## Reused single-block control

`gemma_q32_reuse.py` reads three sealed n164 archives and joins each of the
90 indices on identity, seed, and prompt digest, using the common 1/8 arm
as a per-case accounting control. Only Q32 with extra close optimization off
is reused. Summary (`macro TPF = mean(N/F)`, `TE = sum(N)/sum(decoder Q)`):

| Clean prefix share | Correct | TPF | Token efficiency | Output N | Selected decoder Q |
|---:|---:|---:|---:|---:|---:|
| 0 | 78/90 | 4.278 | 13.35% | 32,260 | 241,572 |
| 1/8 | 85/90 | 4.879 | 15.63% | 32,774 | 209,689 |
| 1/4 | 83/90 | 4.846 | 15.53% | 32,269 | 207,728 |
| 3/8 | 84/90 | 4.720 | 15.21% | 33,238 | 218,564 |

The 360 reused measurements are distinct from the new 720 Q64/Q128
measurements. Do not freeze a model-wide rule from Q32 alone.
Consolidated n164 receipt: `gemma-q32-S-reused.json`, SHA-256
`8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d`.

## Gemma: frozen S-only grid

Both Q64/Q128 workers returned successfully. Together with the independently
verified Q32 reuse, the grid contains 1,080 distinct `(task, budget, share)`
observations, 90 at each point. The preregistered rule selects **p=1/4**:
its worst tier and that of 1/8 both score 83; the three scores sum to 256
vs 253. At Q32 alone 1/8 scores two more correct. This selection is for the
paired OPEN experiment; it does not validate OPEN or the final algorithm.

| Regular Q | S at p=1/4: correct, TPF, TE | Same-Q Optimus IBS (capped): correct, TPF, TE |
|---:|---:|---:|
| 32 | 83/90, 4.846, 15.53% | 79/90, 6.840, 19.33% |
| 64 | 85/90, 8.068, 13.48% | 81/90, 11.050, 17.65% |
| 128 | 88/90, 13.047, 11.97% | 79/90, 16.408, 14.69% |

Native and Flow W1 use Q256 (85/90, 25.510 TPF, 9.31% TE).
They are not same-budget baselines for the three rows above. See also the
[separate paired Q512 versus packed Flow W2 report](gemma_full2b_report/README.md).

![Frozen Gemma S vs same-budget IBS](gemma-s-grid.png)

[Four-share table for full 90, original 30 and new 60](gemma-s-grid.csv).
[Plot/export script](../../../../tools/ordered_s_report.py).
S-only evidence SHA-256 `e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad`;
frozen share manifest `bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9`.
All raw receipts remain on n164.

### What changed on the same tasks?

Candidate = no early successor, `p=1/4`. Each pair uses the same prompt and
seed. IBS is the archived, decoder-capped implementation, not a simultaneous
run. A quality win means only the candidate answered correctly; a loss means
only the comparator did. TPF wins compare each request's `N/F`.

| Q | Quality wins/losses vs IBS | TPF wins/losses/ties vs IBS | Median extra F vs IBS | Quality wins/losses vs p=0 | TPF wins/losses/ties vs p=0 |
|---:|---:|---:|---:|---:|---:|
| 32 | 8/4 | 9/81/0 | +18 | 6/1 | 72/11/7 |
| 64 | 7/3 | 9/81/0 | +10 | 4/1 | 73/11/6 |
| 128 | 9/0 | 16/73/1 | +4 | 7/0 | 80/5/5 |

Allocating some rows to the clean prefix improves on zero share in both
metrics across the three tiers. It does not close the TPF gap to IBS: at
Q32/64/128, 40/35/27 requests used more forwards without producing more
output. The median change in output length was zero at each tier. This
localizes part of the deficit to forward count; it does not establish which
operation caused the extra calls. At Q32 the net quality difference vs IBS
was +1 GSM8K, +6 HumanEval and -3 MATH; do not infer a uniform quality gain
from the aggregate. Q128 had nine gains with no losses on this panel, not
an estimate on an independent holdout.

[Paired counts and cost deltas, including original 30 and new 60](gemma-s-pairs.json)
and [receipt reconciliation](paired_s.py).

### How much budget could a successor inherit?

On the same 90 S trajectories at frozen `p=1/4`, sum `offer - selected`
over **decoder** forwards only. These are unused decoder slots, not
token efficiency, predicted output or savings in forwards. The partition by
final block is retrospective; the planner does not know whether it will stop.

| Regular Q | All decoder F | Underfilled F | Unused / offered slots | Unused in blocks actually followed by another |
|---:|---:|---:|---:|---:|
| 32 | 6,713 | 428 | 7,088 / 214,816 (3.30%) | 4,051 |
| 64 | 4,139 | 551 | 17,582 / 264,896 (6.64%) | 10,372 |
| 128 | 2,310 | 692 | 42,046 / 295,680 (14.22%) | 21,258 |

At Q32 the full stock step tapes separate 2,986 unused slots in ordinary
sparse rounds, 4,102 in drain and zero in verification. Among blocks with a
real successor those numbers are 1,985, 2,066 and zero. All these unused
rows appeared *after* a sampled step had left 1..64 unresolved rows in the
same head. This checks the mask-count gate, not the live EOS guard (the
archive lacks the intermediate sampled IDs for that check). Exposing a
successor during ordinary sparse rounds alone cannot use the drain slots.
The independent 32-row OPEN would itself cost one forward; only a paired L
run can establish net TPF and quality.

At Q128 all 90 **control** trajectories in the historical close study reproduce
the registered S prompt, output, projection positions, per-step hashes and bills.
They attribute 28,830 unused slots to sparse rounds, 13,216 to drain and
zero to verification. Of the 21,258 unused slots in continued blocks, 11,606
were in ordinary sparse rounds after the mask-count gate and 7,831 in drain
after that gate. At Q64 the exact total is verified; phase attribution is not.

[Compact counts](gemma-s-headroom.json) and [regeneration script](gemma_s_headroom.py).

### Gemma at the physical block size

For Q256 the full-head control is the
[native-argmax step](../controls/gemma-factors/native-argmax-q256/README.md)
qualified against upstream `model.generate`. A fixed *offer* of 256 to a
sparse `StrictRequest` does not make it the same parent. Do not promote a
bridge using that label or compare it as the L half of a native/S pair.
Use a same-device parent parity check; do not require different machines to
generate exactly the same IDs.

On the H0 native reference all 1,316 decoder calls used 256 rows (336,896
decoder Q); 81 generation encoders are charged separately. Therefore an
ordinary forward can donate **zero** residual rows on its unchanged path.
On 85/90 requests a non-hit step reached `0<U<=64` with room under the
generation cap. This happened in 76/81 blocks followed by another and 73/90
final blocks. The former had 227 head decoder calls left after their first
such signal (2.99 on average); the latter had 189. These are mask-count
opportunities on S, ignoring live sampled EOS, not actual L opens. In the
Q256 L arm, any benefit must pay for its independent OPEN32 forward and
survive the encoder context change; do not report these rows as free.

[Checked source hashes and all cohorts](gemma-q256-s-maskgate.json) ·
[Reproduce from the original 90 paired H0 receipts](gemma_b_gate.py).

**Same-device bridge S gate on A1, 2026-11-30.** The actual no-OPEN
`bridge_step()` was metered against literal `model.generate` on indices
0, 10, 20, 1, 11 and 21. All six matched on input, delivered IDs, every
sample-step input and argmax digest, hit IDs, generation encoder input, and
the physical bill. Three traversed an encoder boundary. In the stated order,
decoder forwards were 14/18/4/5/13/4 and generation encoders 1/1/0/0/1/0
for **both** arms. There was no extra verify step. This qualifies the S
parent of the Q256 pair; it does not qualify L or replace the frozen90.
The exact runner and its bridge binding are archived on n164 under
`ordered-mask-right-prefix-1130-v1/gemma-q256-true-native-A1-r1/`.
`qualification.log` SHA-256: `ad313d4d307c96eb2c897b888531ab34587537521ab402e400336632011ecb72`.

## GPU qualification, not evaluation

On 2026-11-30 the two legacy A800 frontier-search workers were explicitly
stopped. Preserve their partial receipts separately; do not mix them with the
ordered MASK experiment. H0/H4 and A1/A3 initially ran the S-only grid;
A0/A2 were used for protocol checks and the independent 2B endpoints.

The A0 LLaDA OPEN32 counterfactual first **failed** even with the intended
attention masks on all 20 layers. Repeating an identical input and perturbing
an excluded dirty key were both bit-identical. Changing only a future token
first changed the head at zero-based layer 2's MLP (max `0.00048828125`);
final logit max difference `0.125`. In the corrected mixed-block call, native
attention and QKV remain joint, but MoE dispatch is grouped by physical block.
Single-block calls and prompt prefill keep native dispatch. Extra expert calls
are counted in the trace; this check is **not** evidence of wall-time speedup.
With unchanged zero tolerances, all three counterfactuals passed. The S path
also matched 12 successive steps of the frozen single-block parent. The
qualifying arguments were ordinary `q=8,p=0`, not a selected performance point.

Evidence on n164 below `results/ordered-mask-right-prefix-1130-v1/`:

| Receipt | SHA-256 |
|---|---|
| `qualification-r2/A0/stderr`, first-divergence trace | `fc1ddf72fb24863bebb8732705be9b654c32cb103ddc6d8b2b7c938ed74ace82` |
| `qualification-r3/A0/receipt.json`, passing execution | `c820ee41909671f591ccb25a1f71cc9df11913ed849a8838b97db7a37829a285` |
| `qualification-r3/A0/stderr`, bitwise controls | `40cd0816bd818cff5890ab92d18e35131d3f191a8b3a6851473f57d5fca023a5` |

A2 separately qualified the native direct Q64 joint path on case 0: 26 dual
events, 9 before the comparison tail gate would allow them, 560 layer-mask
checks with no violations. This was an attention-mask check only. The
[subsequent frozen90 and separate same-shape counterfactual](full2b_A2_RESULTS.md)
are now available. Dense Q64 scored 66/90, TPF 6.476 and TE 6.33%; stock
Flow W2 scored 74/90, 10.006 and 11.61%. The dense run used 4,814 more
generation forwards for 356 fewer output tokens. The per-layer physical
masks passed, but changing only the second block changed first-block logits
in the separate fixed-width test. The magnitude and effect on decoded tokens
are not established by that boolean test. Do not use this endpoint as a
verified full-model causal implementation or attribute the quality gap to
one mechanism from this comparison.

**Corrected Q64 (complete):** A second 90 on A2 used block-isolated MoE.
The same-shape future-token perturbation now left head logits unchanged;
changing the head affected the successor. The run logged 9,529 mixed calls
and 181,469 block-split layer invocations (19 per mixed call). It scored
**68/90, 6.470 TPF, 6.48% TE** against stock Flow W2 **74/90, 10.006,
11.61%**. On the original 30 the scores were 24 vs 23; on the added 60,
44 vs 51. Across all 90, six were correct only for direct Q64, twelve only
for W2. Direct Q64 won on TPF on 7 tasks, lost on 81, and tied on 2.
The corrected run spent 304,476 selected rows on the successor and carried
22,381 of its writes to final output positions without a head rewrite. For
stock W2 the corresponding counts are 64,032 and 23,559. This comparison
does not isolate a threshold or prove that every remaining refresh was wasted.

[Corrected paired results](direct64-isolated-pairs-verified.json) ·
[Replay of decoder work](direct64-isolated-work-verified.json) ·
[Full experiment and counterfactual](full2b_A2_RESULTS.md).

### Where did the fixed-policy Q64 work go?

The `.85/.50` endpoint on the highlighted Q curve is a different experiment
from the corrected Direct 2B above. On the same 90 tasks its quality / macro
TPF / decoder efficiency were **65/90 / 7.120 / 6.68%**, compared with
**74/90 / 10.006 / 11.61%** for stock Flow W2. Replaying the sealed GPU
traces gives:

| Full 90 | `.85` Q64 | Stock Flow W2 |
|---|---:|---:|
| Generation forwards | 10,517 | 5,594 |
| Selected decoder Q, including padding actually projected | 654,608 | 358,016 |
| Forwards with a live successor | 10,161 | 2,001 |
| Q spent on a live successor | 325,152 | 64,032 |
| Projected padding before a successor opens | 0 | 114,976 |
| Joint forwards with no successor token change | 605 | 185 |
| Delivered positions last changed as successor, not rewritten as head | 24,948 | 23,559 |

The fixed policy projected about five times as many **live successor rows**,
not five times as many total rows. The two executions also have different
outputs. The last row counts positions (including special IDs), not correct
tokens or tokens added to the TPF numerator. In all 605 no-change joint
forwards of the fixed policy, the successor had no sampled row. Absence of
a token change does not establish that the KV writes could safely be
removed. Flow W2's `.80` acceptance rule controls window admission, not the
sampling threshold for a block already open.

[Matched quality and TPF](paired_results/llada21-v5-2b-pairs.json) ·
[Work counts by cohort and dataset](llada_v5_2b_work_compact.json) ·
[Trace replay and projection checks](llada_v5_2b_work.py).
