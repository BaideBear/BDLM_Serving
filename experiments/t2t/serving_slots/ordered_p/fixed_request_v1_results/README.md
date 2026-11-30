# Fixed Request v1: frozen 90

Each cell is **correct / cases · macro TPF · decoder token efficiency**. Pending means no formal release receipt is included, not zero or a reused parent score.

IBS at 2B is the archived **nominal** IBS point. It is not a new hard-cap run. Native and Flow are shown only at their actual budgets. No wall-clock claims.

For [Gemma IBS with offered Q512](gemma-ibs-q512-width-audit.json), all 1,481 measured decoder calls used 1–256 rows; none entered a second block. A ceiling of 512 would not have intervened on this panel. For [original LLaDA IBS C64](../../controls/frontier-window/llada-ibs64-width90.json), all 14,004 generation forwards used at most 32 rows in a single physical block. The run had no hard-cap flag, but a ceiling of 64 would not have clipped any observed call. The failed request (#75) remains in the denominator. This is independent of the [separate hard-capped Q32 run](../llada_ibs_2b_saturation_evidence.json).

The new Gemma Q128 run measures the fixed candidate alone. Its earlier parent comparison stopped before candidate execution: the old driver asserted p=1/8, not the registered p=1/4. After correcting that audit assertion, the [unaltered parent closing module](../gemma_combined_sparse_q128_parent.md) accepted only Q32 and Q64. It made no decoder calls at Q128. No parent equivalence is claimed for this tier.

![Fixed-budget curves and exact values for the frozen 90 tasks](fixed-budget-90.png)

Rebuild from the repository root: `python -m tools.fixed_request_v1_table --plot` (plotting requires matplotlib).

LLaDA Q32 and Q64 each contain 84 A800 and 6 H800 requests. Every contrast uses the same physical card for both arms of a given question. The six additional small-tier probes do not enter either score.

## all90

| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |
|---|---:|---|---|---|---|
| LLaDA 2.1 | 4 | [75/90 · 1.664 · 41.82%](llada-small-complete.json) | 69/90 · 1.395 · 35.66% | — | — |
| LLaDA 2.1 | 8 | [75/90 · 2.631 · 33.82%](llada-small-complete.json) | 72/90 · 2.364 · 29.36% | — | — |
| LLaDA 2.1 | 16 | [75/90 · 3.809 · 24.82%](llada-small-complete.json) | 72/90 · 3.375 · 20.54% | — | — |
| LLaDA 2.1 | 32 | [76/90 · 5.124 · 13.24%](llada-large-complete.json) | 71/90 · 4.495 · 15.23% | 75/90 · 5.677 · 15.56% | 75/90 · 7.111 · 17.30% |
| LLaDA 2.1 | 64 | [75/90 · 7.638 · 8.10%](llada-large-complete.json) | 72/90 · 4.397 · 14.56% | — | 74/90 · 10.006 · 11.61% |
| DiffusionGemma | 32 | [82/90 · 4.846 · 15.42%](gemma-q32-complete.json) | 79/90 · 6.840 · 19.33% | — | — |
| DiffusionGemma | 64 | [81/90 · 8.121 · 13.50%](gemma-q64-complete.json) | 81/90 · 11.050 · 17.65% | — | — |
| DiffusionGemma | 128 | [82/90 · 12.872 · 11.60%](gemma-q128-complete.json) | 79/90 · 16.408 · 14.69% | — | — |
| DiffusionGemma | 256 | [85/90 · 23.792 · 8.90%](gemma-q256-complete.json) | 79/90 · 23.656 · 11.10% | 85/90 · 25.510 · 9.31% | 85/90 · 25.510 · 9.31% |
| DiffusionGemma | 512 | [83/90 · 24.777 · 4.77%](gemma-q512-complete.json) | 79/90 · 23.656 · 11.10% | — | 84/90 · 25.390 · 4.51% |

## original30

| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |
|---|---:|---|---|---|---|
| LLaDA 2.1 | 4 | [25/30 · 1.644 · 41.91%](llada-small-complete.json) | 23/30 · 1.382 · 33.42% | — | — |
| LLaDA 2.1 | 8 | [23/30 · 2.582 · 32.10%](llada-small-complete.json) | 25/30 · 2.265 · 28.36% | — | — |
| LLaDA 2.1 | 16 | [24/30 · 3.687 · 23.41%](llada-small-complete.json) | 23/30 · 3.189 · 19.32% | — | — |
| LLaDA 2.1 | 32 | [26/30 · 4.755 · 11.71%](llada-large-complete.json) | 25/30 · 4.271 · 13.34% | 26/30 · 5.728 · 15.55% | 26/30 · 7.042 · 17.87% |
| LLaDA 2.1 | 64 | [26/30 · 6.829 · 7.50%](llada-large-complete.json) | 24/30 · 4.228 · 13.74% | — | 23/30 · 9.721 · 11.81% |
| DiffusionGemma | 32 | [28/30 · 4.774 · 15.10%](gemma-q32-complete.json) | 28/30 · 6.745 · 20.20% | — | — |
| DiffusionGemma | 64 | [29/30 · 8.110 · 13.25%](gemma-q64-complete.json) | 28/30 · 10.918 · 15.55% | — | — |
| DiffusionGemma | 128 | [26/30 · 13.074 · 11.61%](gemma-q128-complete.json) | 25/30 · 16.470 · 14.33% | — | — |
| DiffusionGemma | 256 | [29/30 · 22.658 · 8.18%](gemma-q256-complete.json) | 27/30 · 23.045 · 9.74% | 28/30 · 24.284 · 8.87% | 28/30 · 24.284 · 8.87% |
| DiffusionGemma | 512 | [29/30 · 24.667 · 4.76%](gemma-q512-complete.json) | 27/30 · 23.045 · 9.74% | — | 29/30 · 23.893 · 4.33% |

## new60

| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |
|---|---:|---|---|---|---|
| LLaDA 2.1 | 4 | [50/60 · 1.674 · 41.77%](llada-small-complete.json) | 46/60 · 1.402 · 36.70% | — | — |
| LLaDA 2.1 | 8 | [52/60 · 2.655 · 34.86%](llada-small-complete.json) | 47/60 · 2.414 · 29.87% | — | — |
| LLaDA 2.1 | 16 | [51/60 · 3.870 · 25.68%](llada-small-complete.json) | 49/60 · 3.468 · 21.17% | — | — |
| LLaDA 2.1 | 32 | [50/60 · 5.309 · 14.15%](llada-large-complete.json) | 46/60 · 4.607 · 16.48% | 49/60 · 5.652 · 15.56% | 49/60 · 7.146 · 17.04% |
| LLaDA 2.1 | 64 | [49/60 · 8.043 · 8.42%](llada-large-complete.json) | 48/60 · 4.481 · 15.02% | — | 51/60 · 10.149 · 11.51% |
| DiffusionGemma | 32 | [54/60 · 4.882 · 15.57%](gemma-q32-complete.json) | 51/60 · 6.888 · 19.02% | — | — |
| DiffusionGemma | 64 | [52/60 · 8.127 · 13.62%](gemma-q64-complete.json) | 53/60 · 11.116 · 19.07% | — | — |
| DiffusionGemma | 128 | [56/60 · 12.770 · 11.60%](gemma-q128-complete.json) | 54/60 · 16.377 · 14.88% | — | — |
| DiffusionGemma | 256 | [56/60 · 24.359 · 9.28%](gemma-q256-complete.json) | 52/60 · 23.961 · 11.85% | 57/60 · 26.123 · 9.52% | 57/60 · 26.123 · 9.52% |
| DiffusionGemma | 512 | [54/60 · 24.833 · 4.78%](gemma-q512-complete.json) | 52/60 · 23.961 · 11.85% | — | 55/60 · 26.139 · 4.60% |

## Offered vs measured decoder work

All 90, excluding prompt prefill. Mean rows = actual decoder Q / decoder forwards. Budget use is mean rows / offered Q, not token efficiency or GPU utilization. Generation encoder calls enter TPF but not the decoder-row average.

| Model | Offered Q | Delivered N | Decoder forwards | Encoder forwards | Actual decoder Q | Mean rows | Budget use |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1 | 4 | 46,114 | 28,797 | 0 | 110,275 | 3.83 | 95.73% |
| LLaDA 2.1 | 8 | 47,688 | 19,996 | 0 | 140,993 | 7.05 | 88.14% |
| LLaDA 2.1 | 16 | 43,800 | 14,218 | 0 | 176,491 | 12.41 | 77.58% |
| LLaDA 2.1 | 32 | 43,391 | 11,480 | 0 | 327,617 | 28.54 | 89.18% |
| LLaDA 2.1 | 64 | 39,784 | 7,878 | 0 | 491,133 | 62.34 | 97.41% |
| DiffusionGemma | 32 | 32,711 | 6,792 | 84 | 212,127 | 31.23 | 97.60% |
| DiffusionGemma | 64 | 32,881 | 4,036 | 86 | 243,490 | 60.33 | 94.26% |
| DiffusionGemma | 128 | 31,887 | 2,533 | 81 | 274,850 | 108.51 | 84.77% |
| DiffusionGemma | 256 | 31,305 | 1,374 | 80 | 351,744 | 256.00 | 100.00% |
| DiffusionGemma | 512 | 32,144 | 1,316 | 84 | 673,792 | 512.00 | 100.00% |

## LLaDA Q64: what changes on the same requests?

Fixed v1 vs each reference. Identical input token IDs and seeds, not necessarily identical hardware. Quality counts are questions that only one method got right.

| Reference | Cohort | Only v1 / only reference | TPF higher / tied / lower |
|---|---|---:|---:|
| Original IBS C64 | all90 | 6 / 3 | 87 / 0 / 3 |
| Original IBS C64 | original30 | 3 / 1 | 29 / 0 / 1 |
| Original IBS C64 | new60 | 3 / 2 | 58 / 0 / 2 |
| Original Flow W2 | all90 | 4 / 3 | 16 / 3 / 71 |
| Original Flow W2 | original30 | 3 / 0 | 4 / 1 / 25 |
| Original Flow W2 | new60 | 1 / 3 | 12 / 2 / 46 |

The two-block Flow reference used 64.00 decoder rows per forward, v1 used 62.34, and single-block IBS used 20.93. Thus the IBS comparison matches an upper limit, not the actual work performed. Against Flow, v1 used 2,284 more forwards while delivering 1,769 fewer tokens. Only the 6 H4 Flow pairs are certified same-card (TPF: 1 higher, 1 tied, 4 lower). [Sealed paired counts and bills](llada-q64-paired-baselines.json).

## Gemma: paired full-block and two-block comparisons

Same frozen tasks, seeds and prefill lengths; not a hardware-controlled speed test. None of the three original references retained prompt IDs; the fixed arm's input digests match the reconstructed processor inputs. All differences are v1 minus reference. The length, decoder-F and encoder-F terms sum to the mean per-request TPF difference before rounding; they describe the bills and do not identify a causal change in the algorithm.

| Offer | Reference | Only v1 / only ref correct | TPF higher / tied / lower | Median TPF difference | Mean TPF difference | Length / decoder-F / encoder-F terms |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Native | 2 / 2 | 32 / 3 / 55 | -1.439 | -1.718 | +0.094 / -1.854 / +0.042 |
| 512 | Flow W2 | 0 / 1 | 32 / 8 / 50 | -0.811 | -0.613 | +0.061 / -0.677 / +0.003 |
| 512 | IBS (nominal) | 7 / 3 | 56 / 1 / 33 | +1.811 | +1.122 | +0.058 / +1.109 / -0.045 |

Length split uses the 23 longest *reference* outputs (N), breaking ties by frozen index. The last column counts only deficits, not the net after gains on other requests.

| Offer | Reference | Mean difference, longest 23 | Mean difference, other 67 | TPF higher / tied / lower, other 67 | Share of total deficits from longest 23 |
|---:|---|---:|---:|---:|---:|
| 256 | Native | -1.894 | -1.658 | 27 / 2 / 38 | 21.1% |
| 512 | Flow W2 | +0.504 | -0.996 | 21 / 8 / 38 | 17.3% |
| 512 | IBS (nominal) | +2.776 | +0.554 | 39 / 1 / 27 | 7.4% |

Fixed Q512 and Flow W2 produced identical output token IDs on 38 requests. Even within these pairs, fixed Q512 had higher TPF on 7, tied on 7, and had lower TPF on 24 (mean difference -2.617).

[Cohort counts, decoder and encoder bills, and input fingerprints](gemma-dense-paired-baselines.json).

## LLaDA: paired EOS and writeback ablations

All contrasts use all 90 questions. Quality flips are gains/losses; deltas are treatment minus control. TPF is a per-question macro mean; F and decoder Q are pooled counts. A token edited during writeback is not a new delivered token.

| Q | Single change | Quality flips | Δ macro TPF | Δ decoder TE (pp) | Δ delivered N | Δ F | Δ decoder Q |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | Paid EOS | 0/0 | +0.003 | +0.00 | +0 | -5 | -102 |
| 64 | Paid EOS, no writeback sampling | 0/0 | +0.001 | -0.01 | +0 | -2 | +411 |
| 64 | Paid EOS, writeback sampling on | 0/0 | +0.002 | -0.01 | +0 | -2 | +394 |
| 64 | First writeback T2T, paid EOS off | 4/1 | +0.103 | +0.01 | -275 | -70 | -4,210 |
| 64 | First writeback T2T, paid EOS on | 4/1 | +0.103 | +0.01 | -275 | -70 | -4,227 |

[Full paired data and cohort splits](llada-large-complete.json).
