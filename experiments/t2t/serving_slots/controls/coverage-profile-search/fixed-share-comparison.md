# Fixed KV refresh share: 24 configurations on the same 90 requests

![All configurations and references](fixed-share-comparison.png)

![Values: correct cases, macro TPF and token efficiency](fixed-share-values.png)

Ratios are shares of the slots **remaining after mandatory writes**, not fractions of all Q. Each Request point is an independent fixed-budget run. Only the share changes within a given tier. Lines join identical shares, not a trajectory or a causal estimate of changing budget: for example, Gemma uses closing off at Q32, on at Q64/Q128. The fraction sweep concerns Q<B; B and 2B are shown for reference, not extrapolated Request results.

Quality counts exact scorer passes; TPF is the mean of per-request delivered tokens / generation forwards (including generation encoder and verification; prefill excluded). Token efficiency is pooled delivered non-special tokens / actual decoder Q reading historical KV. Native is measured only at B. IBS at 2B is a nominal single-block window, not a measured 2B update. Flow W1/W2 use nominal B/2B; the denominator is measured, not inferred from the window.

[Numeric CSV, including sources](fixed-share-comparison.csv)

## Quality-first readings at the six sparse budgets

Rank on the same 90 requests by correct count, then macro TPF. Tied values on all three metrics are listed together. These are descriptive, in-sample selections, not held-out gains. Quality differences count questions; TE differences are percentage points.

| Model | Q | Share | Correct | TPF | TE | Correct vs control | TPF vs control | TE vs control |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1 | 4 | 0, 1/8 | 64/90 | 1.665 | 41.65% | -5 | +0.269 | +5.99 |
| LLaDA 2.1 | 8 | 1/4 | 57/90 | 2.420 | 30.19% | -15 | +0.055 | +0.83 |
| LLaDA 2.1 | 16 | 0 | 58/90 | 4.009 | 24.70% | -14 | +0.634 | +4.16 |
| DiffusionGemma | 32 | 1/8 | 85/90 | 4.879 | 15.63% | +6 | -1.961 | -3.70 |
| DiffusionGemma | 64 | 5/16 | 86/90 | 8.226 | 13.63% | +5 | -2.825 | -4.02 |
| DiffusionGemma | 128 | 1/4 | 88/90 | 13.418 | 11.97% | +9 | -2.991 | -2.72 |

Primary control: capped IBS up to B, Flow W2 at 2B. Native and available Flow references are also listed in the full tables.

## frozen90

| Model | Q | Method | Optional share | Correct | TPF | Token efficiency |
|---|---:|---|---:|---:|---:|---:|
| LLaDA 2.1 | 4 | Request | 0 | 64/90 | 1.665 | 41.65% |
| LLaDA 2.1 | 4 | Request | 1/8 | 64/90 | 1.665 | 41.65% |
| LLaDA 2.1 | 4 | Request | 1/4 | 56/90 | 1.613 | 40.26% |
| LLaDA 2.1 | 4 | IBS capped | - | 69/90 | 1.395 | 35.66% |
| LLaDA 2.1 | 8 | Request | 0 | 56/90 | 2.742 | 31.38% |
| LLaDA 2.1 | 8 | Request | 1/8 | 52/90 | 2.489 | 29.60% |
| LLaDA 2.1 | 8 | Request | 1/4 | 57/90 | 2.420 | 30.19% |
| LLaDA 2.1 | 8 | IBS capped | - | 72/90 | 2.364 | 29.36% |
| LLaDA 2.1 | 16 | Request | 0 | 58/90 | 4.009 | 24.70% |
| LLaDA 2.1 | 16 | Request | 1/16 | 52/90 | 3.689 | 22.82% |
| LLaDA 2.1 | 16 | Request | 1/8 | 52/90 | 3.743 | 24.02% |
| LLaDA 2.1 | 16 | Request | 1/4 | 53/90 | 3.538 | 24.14% |
| LLaDA 2.1 | 16 | IBS capped | - | 72/90 | 3.375 | 20.54% |
| LLaDA 2.1 | 32 | Flow W1 | - | 75/90 | 7.111 | 17.30% |
| LLaDA 2.1 | 32 | IBS capped | - | 71/90 | 4.495 | 15.23% |
| LLaDA 2.1 | 32 | Native | - | 75/90 | 5.677 | 15.56% |
| LLaDA 2.1 | 64 | Flow W2 | - | 74/90 | 10.006 | 11.61% |
| LLaDA 2.1 | 64 | IBS nominal | - | 72/90 | 4.397 | 14.56% |
| DiffusionGemma | 32 | Request | 0 | 78/90 | 4.278 | 13.35% |
| DiffusionGemma | 32 | Request | 1/8 | 85/90 | 4.879 | 15.63% |
| DiffusionGemma | 32 | Request | 3/16 | 82/90 | 4.867 | 15.62% |
| DiffusionGemma | 32 | Request | 1/4 | 83/90 | 4.846 | 15.53% |
| DiffusionGemma | 32 | IBS capped | - | 79/90 | 6.840 | 19.33% |
| DiffusionGemma | 64 | Request | 0 | 84/90 | 7.156 | 11.72% |
| DiffusionGemma | 64 | Request | 1/8 | 83/90 | 8.314 | 13.96% |
| DiffusionGemma | 64 | Request | 3/16 | 80/90 | 8.219 | 13.60% |
| DiffusionGemma | 64 | Request | 1/4 | 85/90 | 8.210 | 13.52% |
| DiffusionGemma | 64 | Request | 5/16 | 86/90 | 8.226 | 13.63% |
| DiffusionGemma | 64 | IBS capped | - | 81/90 | 11.050 | 17.65% |
| DiffusionGemma | 128 | Request | 0 | 81/90 | 11.258 | 10.02% |
| DiffusionGemma | 128 | Request | 1/8 | 85/90 | 13.007 | 11.96% |
| DiffusionGemma | 128 | Request | 3/16 | 85/90 | 13.200 | 11.86% |
| DiffusionGemma | 128 | Request | 1/4 | 88/90 | 13.418 | 11.97% |
| DiffusionGemma | 128 | Request | 5/16 | 85/90 | 13.377 | 11.73% |
| DiffusionGemma | 128 | IBS capped | - | 79/90 | 16.408 | 14.69% |
| DiffusionGemma | 256 | Flow W1 | - | 85/90 | 25.510 | 9.31% |
| DiffusionGemma | 256 | IBS capped | - | 79/90 | 23.656 | 11.10% |
| DiffusionGemma | 256 | Native | - | 85/90 | 25.510 | 9.31% |
| DiffusionGemma | 512 | Flow W2 | - | 84/90 | 25.390 | 4.51% |
| DiffusionGemma | 512 | IBS nominal | - | 79/90 | 23.656 | 11.10% |

## original30

| Model | Q | Method | Optional share | Correct | TPF | Token efficiency |
|---|---:|---|---:|---:|---:|---:|
| LLaDA 2.1 | 4 | Request | 0 | 23/30 | 1.624 | 41.34% |
| LLaDA 2.1 | 4 | Request | 1/8 | 23/30 | 1.624 | 41.34% |
| LLaDA 2.1 | 4 | Request | 1/4 | 16/30 | 1.571 | 39.62% |
| LLaDA 2.1 | 4 | IBS capped | - | 23/30 | 1.382 | 33.42% |
| LLaDA 2.1 | 8 | Request | 0 | 18/30 | 2.750 | 33.35% |
| LLaDA 2.1 | 8 | Request | 1/8 | 16/30 | 2.544 | 29.90% |
| LLaDA 2.1 | 8 | Request | 1/4 | 18/30 | 2.392 | 28.82% |
| LLaDA 2.1 | 8 | IBS capped | - | 25/30 | 2.265 | 28.36% |
| LLaDA 2.1 | 16 | Request | 0 | 19/30 | 4.137 | 24.52% |
| LLaDA 2.1 | 16 | Request | 1/16 | 17/30 | 3.841 | 24.36% |
| LLaDA 2.1 | 16 | Request | 1/8 | 17/30 | 3.602 | 22.51% |
| LLaDA 2.1 | 16 | Request | 1/4 | 18/30 | 3.553 | 23.62% |
| LLaDA 2.1 | 16 | IBS capped | - | 23/30 | 3.189 | 19.32% |
| LLaDA 2.1 | 32 | Flow W1 | - | 26/30 | 7.042 | 17.87% |
| LLaDA 2.1 | 32 | IBS capped | - | 25/30 | 4.271 | 13.34% |
| LLaDA 2.1 | 32 | Native | - | 26/30 | 5.728 | 15.55% |
| LLaDA 2.1 | 64 | Flow W2 | - | 23/30 | 9.721 | 11.81% |
| LLaDA 2.1 | 64 | IBS nominal | - | 24/30 | 4.228 | 13.74% |
| DiffusionGemma | 32 | Request | 0 | 27/30 | 4.243 | 13.26% |
| DiffusionGemma | 32 | Request | 1/8 | 29/30 | 4.832 | 15.34% |
| DiffusionGemma | 32 | Request | 3/16 | 29/30 | 4.764 | 15.09% |
| DiffusionGemma | 32 | Request | 1/4 | 28/30 | 4.708 | 14.99% |
| DiffusionGemma | 32 | IBS capped | - | 28/30 | 6.745 | 20.20% |
| DiffusionGemma | 64 | Request | 0 | 29/30 | 7.019 | 11.31% |
| DiffusionGemma | 64 | Request | 1/8 | 29/30 | 8.202 | 13.64% |
| DiffusionGemma | 64 | Request | 3/16 | 28/30 | 8.060 | 13.23% |
| DiffusionGemma | 64 | Request | 1/4 | 29/30 | 8.233 | 13.47% |
| DiffusionGemma | 64 | Request | 5/16 | 29/30 | 7.948 | 13.08% |
| DiffusionGemma | 64 | IBS capped | - | 28/30 | 10.918 | 15.55% |
| DiffusionGemma | 128 | Request | 0 | 28/30 | 10.905 | 9.96% |
| DiffusionGemma | 128 | Request | 1/8 | 30/30 | 12.821 | 11.45% |
| DiffusionGemma | 128 | Request | 3/16 | 29/30 | 12.736 | 11.15% |
| DiffusionGemma | 128 | Request | 1/4 | 30/30 | 12.835 | 11.44% |
| DiffusionGemma | 128 | Request | 5/16 | 28/30 | 12.756 | 11.00% |
| DiffusionGemma | 128 | IBS capped | - | 25/30 | 16.470 | 14.33% |
| DiffusionGemma | 256 | Flow W1 | - | 28/30 | 24.284 | 8.87% |
| DiffusionGemma | 256 | IBS capped | - | 27/30 | 23.045 | 9.74% |
| DiffusionGemma | 256 | Native | - | 28/30 | 24.284 | 8.87% |
| DiffusionGemma | 512 | Flow W2 | - | 29/30 | 23.893 | 4.33% |
| DiffusionGemma | 512 | IBS nominal | - | 27/30 | 23.045 | 9.74% |

## new60

| Model | Q | Method | Optional share | Correct | TPF | Token efficiency |
|---|---:|---|---:|---:|---:|---:|
| LLaDA 2.1 | 4 | Request | 0 | 41/60 | 1.685 | 41.80% |
| LLaDA 2.1 | 4 | Request | 1/8 | 41/60 | 1.685 | 41.80% |
| LLaDA 2.1 | 4 | Request | 1/4 | 40/60 | 1.635 | 40.58% |
| LLaDA 2.1 | 4 | IBS capped | - | 46/60 | 1.402 | 36.70% |
| LLaDA 2.1 | 8 | Request | 0 | 38/60 | 2.737 | 30.49% |
| LLaDA 2.1 | 8 | Request | 1/8 | 36/60 | 2.461 | 29.44% |
| LLaDA 2.1 | 8 | Request | 1/4 | 39/60 | 2.434 | 30.92% |
| LLaDA 2.1 | 8 | IBS capped | - | 47/60 | 2.414 | 29.87% |
| LLaDA 2.1 | 16 | Request | 0 | 39/60 | 3.946 | 24.79% |
| LLaDA 2.1 | 16 | Request | 1/16 | 35/60 | 3.613 | 22.18% |
| LLaDA 2.1 | 16 | Request | 1/8 | 35/60 | 3.814 | 24.90% |
| LLaDA 2.1 | 16 | Request | 1/4 | 35/60 | 3.530 | 24.42% |
| LLaDA 2.1 | 16 | IBS capped | - | 49/60 | 3.468 | 21.17% |
| LLaDA 2.1 | 32 | Flow W1 | - | 49/60 | 7.146 | 17.04% |
| LLaDA 2.1 | 32 | IBS capped | - | 46/60 | 4.607 | 16.48% |
| LLaDA 2.1 | 32 | Native | - | 49/60 | 5.652 | 15.56% |
| LLaDA 2.1 | 64 | Flow W2 | - | 51/60 | 10.149 | 11.51% |
| LLaDA 2.1 | 64 | IBS nominal | - | 48/60 | 4.481 | 15.02% |
| DiffusionGemma | 32 | Request | 0 | 51/60 | 4.295 | 13.40% |
| DiffusionGemma | 32 | Request | 1/8 | 56/60 | 4.902 | 15.77% |
| DiffusionGemma | 32 | Request | 3/16 | 53/60 | 4.918 | 15.88% |
| DiffusionGemma | 32 | Request | 1/4 | 55/60 | 4.915 | 15.82% |
| DiffusionGemma | 32 | IBS capped | - | 51/60 | 6.888 | 19.02% |
| DiffusionGemma | 64 | Request | 0 | 55/60 | 7.225 | 11.94% |
| DiffusionGemma | 64 | Request | 1/8 | 54/60 | 8.370 | 14.13% |
| DiffusionGemma | 64 | Request | 3/16 | 52/60 | 8.299 | 13.79% |
| DiffusionGemma | 64 | Request | 1/4 | 56/60 | 8.198 | 13.55% |
| DiffusionGemma | 64 | Request | 5/16 | 57/60 | 8.365 | 13.90% |
| DiffusionGemma | 64 | IBS capped | - | 53/60 | 11.116 | 19.07% |
| DiffusionGemma | 128 | Request | 0 | 53/60 | 11.434 | 10.04% |
| DiffusionGemma | 128 | Request | 1/8 | 55/60 | 13.100 | 12.22% |
| DiffusionGemma | 128 | Request | 3/16 | 56/60 | 13.433 | 12.24% |
| DiffusionGemma | 128 | Request | 1/4 | 58/60 | 13.709 | 12.23% |
| DiffusionGemma | 128 | Request | 5/16 | 57/60 | 13.687 | 12.10% |
| DiffusionGemma | 128 | IBS capped | - | 54/60 | 16.377 | 14.88% |
| DiffusionGemma | 256 | Flow W1 | - | 57/60 | 26.123 | 9.52% |
| DiffusionGemma | 256 | IBS capped | - | 52/60 | 23.961 | 11.85% |
| DiffusionGemma | 256 | Native | - | 57/60 | 26.123 | 9.52% |
| DiffusionGemma | 512 | Flow W2 | - | 55/60 | 26.139 | 4.60% |
| DiffusionGemma | 512 | IBS nominal | - | 52/60 | 23.961 | 11.85% |
