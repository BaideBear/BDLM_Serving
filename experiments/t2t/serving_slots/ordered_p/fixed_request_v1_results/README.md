# Fixed Request v1: frozen 90

Each cell is **correct / cases · macro TPF · decoder token efficiency**. Pending means no formal release receipt is included, not zero or a reused parent score.

IBS at 2B is the archived **nominal** IBS point. It is not a measured hard cap. Native and Flow are shown only at their actual budgets. No wall-clock claims.

![Fixed-budget curves and exact values for the frozen 90 tasks](fixed-budget-90.png)

Rebuild from the repository root: `python -m tools.fixed_request_v1_table --plot` (plotting requires matplotlib).

## all90

| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |
|---|---:|---|---|---|---|
| LLaDA 2.1 | 4 | Pending | 69/90 · 1.395 · 35.66% | — | — |
| LLaDA 2.1 | 8 | Pending | 72/90 · 2.364 · 29.36% | — | — |
| LLaDA 2.1 | 16 | Pending | 72/90 · 3.375 · 20.54% | — | — |
| LLaDA 2.1 | 32 | Pending | 71/90 · 4.495 · 15.23% | 75/90 · 5.677 · 15.56% | 75/90 · 7.111 · 17.30% |
| LLaDA 2.1 | 64 | Pending | 72/90 · 4.397 · 14.56% | — | 74/90 · 10.006 · 11.61% |
| DiffusionGemma | 32 | [82/90 · 4.846 · 15.42%](gemma-q32-complete.json) | 79/90 · 6.840 · 19.33% | — | — |
| DiffusionGemma | 64 | [81/90 · 8.121 · 13.50%](gemma-q64-complete.json) | 81/90 · 11.050 · 17.65% | — | — |
| DiffusionGemma | 128 | Pending | 79/90 · 16.408 · 14.69% | — | — |
| DiffusionGemma | 256 | [85/90 · 23.792 · 8.90%](gemma-q256-complete.json) | 79/90 · 23.656 · 11.10% | 85/90 · 25.510 · 9.31% | 85/90 · 25.510 · 9.31% |
| DiffusionGemma | 512 | [83/90 · 24.777 · 4.77%](gemma-q512-complete.json) | 79/90 · 23.656 · 11.10% | — | 84/90 · 25.390 · 4.51% |

## original30

| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |
|---|---:|---|---|---|---|
| LLaDA 2.1 | 4 | Pending | 23/30 · 1.382 · 33.42% | — | — |
| LLaDA 2.1 | 8 | Pending | 25/30 · 2.265 · 28.36% | — | — |
| LLaDA 2.1 | 16 | Pending | 23/30 · 3.189 · 19.32% | — | — |
| LLaDA 2.1 | 32 | Pending | 25/30 · 4.271 · 13.34% | 26/30 · 5.728 · 15.55% | 26/30 · 7.042 · 17.87% |
| LLaDA 2.1 | 64 | Pending | 24/30 · 4.228 · 13.74% | — | 23/30 · 9.721 · 11.81% |
| DiffusionGemma | 32 | [28/30 · 4.774 · 15.10%](gemma-q32-complete.json) | 28/30 · 6.745 · 20.20% | — | — |
| DiffusionGemma | 64 | [29/30 · 8.110 · 13.25%](gemma-q64-complete.json) | 28/30 · 10.918 · 15.55% | — | — |
| DiffusionGemma | 128 | Pending | 25/30 · 16.470 · 14.33% | — | — |
| DiffusionGemma | 256 | [29/30 · 22.658 · 8.18%](gemma-q256-complete.json) | 27/30 · 23.045 · 9.74% | 28/30 · 24.284 · 8.87% | 28/30 · 24.284 · 8.87% |
| DiffusionGemma | 512 | [29/30 · 24.667 · 4.76%](gemma-q512-complete.json) | 27/30 · 23.045 · 9.74% | — | 29/30 · 23.893 · 4.33% |

## new60

| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |
|---|---:|---|---|---|---|
| LLaDA 2.1 | 4 | Pending | 46/60 · 1.402 · 36.70% | — | — |
| LLaDA 2.1 | 8 | Pending | 47/60 · 2.414 · 29.87% | — | — |
| LLaDA 2.1 | 16 | Pending | 49/60 · 3.468 · 21.17% | — | — |
| LLaDA 2.1 | 32 | Pending | 46/60 · 4.607 · 16.48% | 49/60 · 5.652 · 15.56% | 49/60 · 7.146 · 17.04% |
| LLaDA 2.1 | 64 | Pending | 48/60 · 4.481 · 15.02% | — | 51/60 · 10.149 · 11.51% |
| DiffusionGemma | 32 | [54/60 · 4.882 · 15.57%](gemma-q32-complete.json) | 51/60 · 6.888 · 19.02% | — | — |
| DiffusionGemma | 64 | [52/60 · 8.127 · 13.62%](gemma-q64-complete.json) | 53/60 · 11.116 · 19.07% | — | — |
| DiffusionGemma | 128 | Pending | 54/60 · 16.377 · 14.88% | — | — |
| DiffusionGemma | 256 | [56/60 · 24.359 · 9.28%](gemma-q256-complete.json) | 52/60 · 23.961 · 11.85% | 57/60 · 26.123 · 9.52% | 57/60 · 26.123 · 9.52% |
| DiffusionGemma | 512 | [54/60 · 24.833 · 4.78%](gemma-q512-complete.json) | 52/60 · 23.961 · 11.85% | — | 55/60 · 26.139 · 4.60% |
