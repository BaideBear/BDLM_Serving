# A2 LLaDA Q64 direct full A+B: frozen90 result

Status: completed on A2 (host `n1`, UUID
`GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5`). No holder was taken and no other
card was moved.

## Corrected final (physical-block MoE isolation)

Counterfactual receipt:
`n164:.../full2b-llada-q64-counterfactual-a2-r4/counterfactual.json`
(SHA-256 `f8655813050b172698b641757c3380c8a249d42378f3acbb2ff8ee32f72fd660`).
Geometry is origin 32, adjacent A=32..63 and C=64..95, on the formal
`full2b_exec.llada_request_class()._project(32..96, 64)` path with
`full2b_moe.moe_physical_isolation` using
`llada_open32_cuda._isolated_experts` (source SHA-256
`2ee9ba35c598085c7435f10154635bb1a932986c7c32924c19a4a4c89e981593`, 76 split
calls, 20/20 masks):

| Counterfactual | max abs | changed elements | top-1 changes | verdict |
|---|---:|---:|---:|---|
| identical repeat, all 64 rows | 0 | 0 | 0 | bitwise exact |
| change only C, A logits | 0 | 0 | 0 | A invariant |
| change only C, C's own logits | 26.4296875 | 5,022,317 | 32 | C responds |
| change only A, C logits | 14.375 | 4,994,583 | 1 | A→C positive |

Corrected 90:
`n164:.../full2b-llada-q64-a2-moe-r1/run/complete.json`
(SHA-256 `7a7af2af437ec07116c1020510a42fe11aa647dbcf33167e46eafbf2de2c69e2`).

| Cohort | Correct | Macro TPF | Pooled TE | N | F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| original30 | 24/30 | 6.196041 | 6.414091% | 13,080 | 3,248 | 203,926 |
| new60 | 44/60 | 6.606583 | 6.511258% | 26,658 | 6,567 | 409,414 |
| **full90** | **68/90** | **6.469736** | **6.478951%** | **39,738** | **9,815** | **613,340** |

`attention_mask_verified=90/90`; `split_calls=181,469`; wrapper/source/driver
fingerprints are in `run.json` and `complete.json`. The earlier 66/90 run is
diagnostic only and is kept separately.

## Qualification

- Archive: `n164:/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/qualification-r2/A2`
- `exit = 0 0`; `receipt.json` SHA-256
  `cc5c1d25e529598bec9cf29eaae550e068e3a0a3bccd86fc9412e2718ba70eb7`.
- Probe: 27 `dense_joint` forwards, 26 dual/full A+B, 9 gate witnesses,
  all 20 layers mask-verified, case 0 correct.

## Naive diagnostic (no MoE wrapper, not final)

Archive: `n164:/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/full2b-llada-q64-a2-r2`

| Cohort | Correct | Macro TPF | Pooled TE | N | F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| original30 | 25/30 | 6.664770 | 6.835736% | 13,488 | 3,149 | 197,316 |
| new60 | 41/60 | 6.382350 | 6.114213% | 27,709 | 7,259 | 453,190 |
| full90 | **66/90** | **6.476490** | **6.333070%** | **41,197** | **10,408** | **650,506** |

- `attention_mask_verified = 90/90`; `probe_ok = true`.
- `dual_events = full_ab_events = 10,121`; `gate_witness = 4,776`.
- `logits_checked = 0`: this run makes no full-model logits bitwise claim.
- `complete.json` SHA-256 `ad468df5d2656720e850450641016a508da42bd424d67db0178b7c5f7c4e45a4`.
- `verify.json` SHA-256 `132c2cd8f1dfb2ed154e39edc10bb46f338ebc78b6b4909099b83de43f524c9e`.
- `stream.ndjson` SHA-256 `7cd044d50b876746be96781cf9a3156debdd593e97e96df42d741380003a124c`.
- `archive.sha256` SHA-256 `938420ade430028f1a4344abd282296dfadc9b7662c5cafdcb25f66d38918dba`.

The 90 cases were streamed and validated to n164 one-by-one while the job ran
(`full2b_stream.py`); the archive was not deferred to the end. All 90 case
hashes match `stream.ndjson`, `complete.json` is `status=complete`, and the
recomputed metrics equal the sealed summary.

## Stock W2 comparison

Source: `experiments/t2t/serving_slots/controls/fixed-request-comparison/metrics.csv`
row 40 and `experiments/t2t/serving_slots/controls/llada-flow-active-w2/summary.json`
(SHA-256 `8fc9ffd15eb305ba887b59716058a55d81618b8e5acfc7da16b1c7ac62785a15`).

| Arm | Correct | Macro TPF | Pooled TE | N | F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| Naive A2, no wrapper (diagnostic) | 66/90 | 6.476490 | 6.333070% | 41,197 | 10,408 | 650,506 |
| Corrected A2, MoE isolation (final) | 68/90 | 6.469736 | 6.478951% | 39,738 | 9,815 | 613,340 |
| Stock FlowBlock W2 | **74/90** | **10.006237** | **11.606465%** | 41,553 | 5,594 | 358,016 |
| Corrected A2 minus stock | **-6** | **-3.536501** | **-5.127513 pp** | -1,815 | +4,221 | +255,324 |

The corrected direct 2B arm is not competitive with stock W2 on this frozen90
panel under either quality or TPF/TE.  This is the measured result, not a
mask-only inference.  The corrected run adds +2 correct over the naive
diagnostic but changes TPF by −0.006754 and TE by +0.001459.

### Paired outcomes, including native

The [paired receipt audit](llada_2b_pairs.py) verifies the raw IDs, measured
Q widths, frozen quality scores and output lengths. Native is the stock Q32
reference, not a same-budget W2 rival. Its full90 is **75/90, TPF 5.677,
TE 15.56%**. The ungrouped direct Q64 exceeds its macro TPF but not its
quality or TE; it wins on per-request TPF on 42 tasks and loses on 48.

| Direct Q64 vs stock W2 | Direct correct | W2 correct | Only direct correct | Only W2 correct | Direct TPF wins / losses / ties |
|---|---:|---:|---:|---:|---:|
| Original 30 | 25 | 23 | 4 | 2 | 5 / 25 / 0 |
| Added 60 | 41 | 51 | 1 | 11 | 6 / 52 / 2 |
| All 90 | 66 | 74 | 5 | 13 | 11 / 77 / 2 |

The quality ordering on the original subset reverses on the larger panel.
Relative to W2, 40 requests used more forwards without yielding more output;
the median request used 20 extra forwards. These observations do not identify
MoE rounding as the cause of the quality gap. [Numbers by cohort and dataset](llada-direct64-pairs.json).
The corrected comparison must use a complete second run on the same A2 and
pass the independent directional probe and formal split-call reconciliation.

### Is eager successor work retained?

Replaying all token writes reconstructs the full delivered IDs of each of the
90 requests in all three arms. A carried position was written while in the
successor and was never rewritten in the head. This diagnostic counts output
**positions including special IDs**, not the nonspecial TPF numerator.

| Fixed Q64 offer | Decoder F | F with an open successor | Active successor Q | Unopened padding Q | Carried positions / final ID positions |
|---|---:|---:|---:|---:|---:|
| Eager direct (ungrouped) | 10,408 | 10,121 | 322,835 | 0 | 22,865 / 41,281 |
| Stock dense W2 | 5,594 | 2,001 | 64,032 | 114,976 | 23,559 / 41,637 |
| Compact W2 | 5,558 | 2,003 | 64,096 | 0 | 23,555 / 40,565 |

Direct performs 5.04x the **active successor projections** of stock W2 but
does not carry more token positions through unchanged. Only 9,798 of its
322,835 successor rows were beyond the eventual final output. The measured
difference is therefore not simply speculation past EOS. None of these
ratios is a speedup or proves that a projection without a token write is
unnecessary; it can change KV and other positions' later proposals. The
arms also differ in the sampler (`.90/.50` direct vs `.50/.50` stock), the
post-edit logic and admission. This is not an isolated gate comparison.

[Cohorts, work and output accounting](llada-direct64-work.json) ·
[Receipt replay and validation](llada_2b_work.py).

## Mask visibility vs full-model logits

Separate receipt: `n164:.../full2b-llada-q64-logits-a2-r3/logits.json`
(SHA-256 `1adedefd0500b4d7fdadaf2cbf873b6158d33ebbecf559c26d888425525db2bc`).

| Check | Result |
|---|---|
| Per-layer physical mask, 20 layers / 160 observations | **true** |
| Joint 64-row head logits == A-only 32-row head logits, bitwise | **false** |
| Same 64-row joint forward: change only B values, A logits unchanged, bitwise | **false** |
| Same 64-row joint forward: change A values, B logits change | **true** |

Conclusion with evidence: the physical block mask is correct (A never receives
a visible B key), and B is sensitive to A.  However, the full model is **not**
bitwise causal at the logits level: changing only B token values changes A's
logits in the same 64-row forward.  This is consistent with MoE batch/grouping
coupling, not a mask violation.  Therefore the frozen90 receipt claims only
`attention_mask_verified`; it does not claim full-model logits bitwise
equality.

## Preserved failed receipts

- `full2b-llada-q64-a2-r1-fail1`: first 90 attempt stopped at case 3 on a
  generic terminal-tail debt audit.  Its valid cases 00–02 are preserved under
  `run_fail1/`; no old valid receipt was overwritten.
- `full2b-llada-q64-logits-a2-r1-fail1`, `...-r2-fail2`: logits-probe
  implementation errors, preserved separately.

The terminal-tail fix is generic (tail rows are allowed only when they are
captured write debt); no question index was patched.
