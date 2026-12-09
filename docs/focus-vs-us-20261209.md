# FOCUS vs our Mixed-Q, SDAR 8B, ShareGPT 1024 requests, BS256

## Measured

| metric | ours (best) | FOCUS | gap |
|---|---:|---:|---:|
| wall clock | 147.33 s | 123.15 s | +24.2 s (+19.6%) |
| GPU total (CUDA) | ~85 s (89.6 ms x 951 forwards, in-run probe) | 73.5 s (prefill 7.6 + decode 15.5 + mixed 50.4) | +11.5 s |
| host + other | ~62 s | ~49.7 s | +12.7 s |
| forwards | 951 | not recorded | ? |
| Q rows | 1,505,055 | not recorded | ? |
| delivered tokens | 249,371 M2T (239,671 non-special) | 230,477 | +8.2% |
| rows / delivered token | 6.04 | ? | ? |
| GPU us / delivered token | ~341 | 319 | +7% |
| tokens per forward | 262 | ? | ? |

Where the 24.2 s sits: **11.5 s is GPU, 12.7 s is host/other**. The GPU part is
7% per delivered token; the host part is a 20% cut of our own host budget,
which is spread over a dozen 2-6 ms/wave items (see host-perf-20261209.md).

## Our GPU profile (torch.profiler, 40 waves, 97 ms/forward)

| category | share |
|---|---:|
| GEMM (`nvjet_*`) | 68% |
| attention (`flashinfer` paged KV) | 8.0% |
| RMSNorm + FusedAddRMSNorm | 7.7% |
| elementwise / copy / abs / index | 6.6% |
| SiLU gate | 3.2% |

lm_head alone at M=2300: 5.3 ms (542 TFLOP/s). Model projections run at
~500 TFLOP/s, i.e. ~55% MFU - ordinary serving efficiency.

## Missing numbers needed for the algorithm comparison

FOCUS's run manifest stores wall/CUDA/token totals but not its scheduler's
forward and row counts. To compare strategies directly we need, from the FOCUS
lane: `decoder_forwards`, `decoder_q` (total rows), and therefore
`rows/token` and `tokens/forward`. With those three the comparison becomes:
rows/token (strategy efficiency) vs GPU us/row (kernel efficiency), which
separates "FOCUS pays fewer rows" from "FOCUS runs the same rows faster".
