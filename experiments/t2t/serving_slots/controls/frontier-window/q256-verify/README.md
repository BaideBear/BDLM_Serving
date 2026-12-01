# DiffusionGemma Q256: fuse paid writeback with verification

At a fixed decoder cap of 256, `verify_paid` folds the pending writeback into
the next full-head verification when the single-head state and visibility
checks allow it. It neither samples in that call nor removes the verification.
Against the same-card `fill_head` control, all 90 delivered token sequences
and scores were unchanged. The candidate eliminated 167 generation forwards
(1,679 to 1,512, **-9.95%**) while retaining all 167 full-head verifications.
It is a faster implementation of this control on the frozen panel, not a
replacement for native Q256 or a throughput win over capped IBS.

![Quality, macro TPF and decoder token efficiency by frozen cohort](comparison.svg)

## Frozen panel

Cells show **correct / cases · macro TPF · pooled decoder token efficiency**.
Only `fill_head` and `verify_paid` are same-card paired arms. Native Q256 and
Q256-capped IBS are historical, matched by frozen case and seed, not additional
fresh same-card arms. Original 30 means indices 0–29; added 60 means 30–89.
The screen is 7, 13, 25, 33, 55 and 71; outside-screen 84 is its complement
and is a different split from original 30 / added 60.

| Frozen cohort | Fill head | Verify paid | Native Q256 (historical) | Capped IBS Q256 (historical) | v1 / v2 |
|---|---:|---:|---:|---:|---:|
| All 90 | 84/90 · 19.645 · 8.32% | **84/90 · 22.283 · 8.39%** | 85/90 · 25.510 · 9.31% | 79/90 · 23.656 · 11.10% | 77 / 13 |
| Original 30 | 28/30 · 19.177 · 7.98% | **28/30 · 21.615 · 8.01%** | 28/30 · 24.284 · 8.87% | 27/30 · 23.045 · 9.74% | 30 / 0 |
| Added 60 | 56/60 · 19.879 · 8.48% | **56/60 · 22.617 · 8.58%** | 57/60 · 26.123 · 9.52% | 52/60 · 23.961 · 11.85% | 47 / 13 |
| Outside screen (84) | 78/84 · 19.759 · 8.38% | **78/84 · 22.405 · 8.45%** | 79/84 · 25.777 · 9.36% | 73/84 · 23.644 · 11.06% | 71 / 13 |
| Screen (6) | 6/6 · 18.049 · 7.22% | **6/6 · 20.570 · 7.33%** | 6/6 · 21.776 · 8.33% | 6/6 · 23.817 · 12.04% | 6 / 0 |

On all 90, the candidate gained one answer versus native (#16) and lost two
(#24, #50). Against IBS it gained seven (#14, #16, #40, #51, #69, #78,
#89) and lost two (#23, #50). The equal score versus native on the
original 30 does not imply equal answers. The compact ledger preserves the
historical IBS output hash, but its token-filter alignment was not established;
do not compare IBS and candidate output-ID hashes as a parity test.

| Paired physical bill | Fill head | Verify paid |
|---|---:|---:|
| Generation F (`D + E`) | 1,679 | 1,512 |
| Decoder F `D` | 1,602 | 1,435 |
| Actual decoder rows `D_Q` | 369,055 | 365,727 |
| Generation encoder F `E` | 77 | 77 |
| Generation encoder rows `E_Q` | 19,712 | 19,712 |
| Delivered tokens `N` | 30,689 | 30,689 |

`TPF = mean(N / F)` over requests. The displayed efficiency is
`sum(N) / sum(D_Q)`, not efficiency including encoder rows. The JSON also
reports pooled efficiency against `Q = D_Q + E_Q`. Neither cost includes
prompt prefill. Generation F decreases by 53 on original 30 and 114 on added
60; decoder rows decrease by 523 and 2,805, respectively.

## What each certificate proves

- **v1: 77 pairs, 136 retained verifications.** The original guard checked the
  full ordered head, Q256, the all-visible column layout it supported, unchanged
  K/V, and complete 30-layer traversal. Pairing checked full verification logits
  and exact output IDs and score. These receipts do not carry the v2 layerwise
  physical visibility digests.
- **v2: 13 pairs, 31 retained verifications.** Fresh same-A3 `fill_head`
  matched the sealed A3 historical replay before comparison with the fresh
  candidate. The certificate checks exact native physical K/V and effective
  mask for all 30 layers on both arms, plus full logits, sampler state and
  delivered IDs. All 13 are in the added 60. The sealed merge is mixed, not an
  all-v2 validation.
- **Case #51:** A3 v1 stopped on the `fill_head` control before its candidate
  arm. In the independent H0 diagnostic, the first offending sliding layer
  saw 1,023 physical prefix columns plus 256 head columns, not the 1,122
  logical prefix plus 256 assumed by the v1 guard. No H0 diagnostic pair
  was substituted. The separate fresh A3 v2 replay matched its original A3
  anchor and retained six of six verifications, saving six forwards and
  427 decoder rows. The original failure and its 15 previously accepted A3
  v1 pairs were kept.

## Reproduce

Start from this directory. The offline commands require Python 3.9+ and
no packages, GPU or access to the original RAW files:

```sh
python3 -B reduce.py compact-verified90.json --summary-out comparison.json
python3 -B plot.py comparison.json comparison.svg
shasum -a 256 -c SHA256SUMS
```

To regenerate the compact ledger from the original sealed merge (authorized
`n164` access required), stream that merge to the reducer. It matches its SHA256,
checks the per-case physical bill and retained verification records, and
compares all recomputed cohort aggregates with the sealed merge:

```sh
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 \
  'cat /data1/project_data/gx-erqw-20261123/results/gemma-q256-verify-merge90-v1.ubJfsDbw/mixed-verified90.json' |
  python3 -B reduce.py - --compact-out compact-verified90.json --summary-out comparison.json
```

[Compact ledger](compact-verified90.json) contains the 90 case identities, four
arms' physical bills, paired output and source hashes, 167 retained full-logits
hashes and references to the sealed submissions. Each v2 event summarizes its
physical column spans and binds the canonical 30-layer receipt with SHA256
(sorted keys, compact JSON separators). The full layer receipts remain in
the hashed n164 merge. The published files contain no prompts, output tokens,
tensor values or RAW traces. [Comparison JSON](comparison.json) holds the
derived summaries and exact per-cohort gains and losses.
