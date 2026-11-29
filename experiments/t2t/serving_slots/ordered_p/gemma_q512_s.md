# Gemma fixed S at Q512

This is a new fixed-S experiment, not a rerun of direct512 or a Q256 OPEN
arm. The frozen S grid on Q32/Q64/Q128 selects `p=1/4` and right-edge
optional prefix priority. At 2B the common `ordinary_call` takes its full-fit
branch: no optional prefix rows, full physical coverage, and the same
first-visit sampling rule. Each eligible sampler consumes only its own
measured logits. The pinned small-S constructor, temperature/entropy law,
SC writes, multinomial and rejected-row noise are reused. Its private RNG
starts at `seed + ordinal` modulo 2^64; no continuous RNG is enabled.

## Why old direct512 is not evidence for this run

On n164, under `results/ordered-mask-right-prefix-1130-v1`,
`gemma-q512-A0.YMcdoQbV/run.json.gz` declares `full2b-v1`, `top_gate='eager'`,
and `dense_joint`. Its lane calls `full2b_exec.eval_gemma` with `Law()`
(1/8) rather than the frozen 1/4. Counting route and Q in the 90 bound
`{00..89}.json.gz` receipts yields 824 `dense_joint` at Q512, 81
`rebuild` at Q256 (across 59 requests), 174 `verify` at Q256, and
`drain` at Q1 through Q334 (observed min/max, not every width). Those
receipts verify the old attention mask but explicitly do not claim
full-model bitwise causality, and the old path dispatches packed experts.
The old and new runners share a sampler family and encoder commit
primitive; that does not make the routes, sampler exposure, or bill equal.

## What must be observed on A2

* Physical calls: all 85 actual Q/K/V sites, the decoder input positions,
  and the LM-head width agree. All 30 live masks are checked every tick.
  The mixed call keeps native router decisions and splits grouped expert
  dispatch by B256 (60 group calls, still one decoder forward). Same-state
  repeat/head/tail perturbations must prove bitwise head isolation on
  cold/cold, warm/warm, and warm-head/cold-tail input.
* Sampler: for the panel, check view identity with the paid decoder output,
  consume position, clock, SC cohort and block seed. Replay selected cold
  and warm consumes from the incoming state and compare IDs, acceptance,
  RNG, and cached SC. Verify/writeback advances neither sampler.
* EOS and encoder: only the first EOS of the physically measured head
  argmax can truncate publication. A sampled/accepted EOS is only logged.
  A nonterminal verified block must equal the observed encoder input;
  only the promoted sampler/rows survive, and the next tick refreshes
  the whole new-epoch geometry with a fresh decoder KV bank. A terminal
  request cannot encode the head or publish the successor.
* Work: ordinary and verify ticks use Q512 whenever two full canvases fit,
  including the tick that observes a real EOS. Q256 is permitted only for
  the final physical block. No standalone OPEN, no separate paid rebuild.
  `F = decoder_F + encoder_F`; prefill is excluded; `Q` includes encoder
  rows and decoder TE uses decoder Q.
* The formal cohort is the unchanged frozen 90. Its gate links the
  source/stack receipt, frozen scorer SHA, `math-verify==0.8.0`, HumanEval
  sandbox pass/fail (exit 0/1), the exact 2B causal diagnostics, the
  separately billed B256 last-block diagnostic, and qualified requests
  0/10/20. Diagnostics are not counted as formal cases.

The worker refuses any card except A800-80g-2 GPU 2, including a busy
GPU 2. Source and weights stay on A800; the detached relay streams the
receipts one way to n164 and writes no result copy on the Mac. A
`formal_start` record is required to claim launch. The run is complete
only with a `complete` record bound to all 90 formal rows and `exit=0 0`.

## Qualified A2 run

The November 30, 2026 (UTC+08) attempt is archived at
`n164:/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-q512-s-A2.tJN8dxwR`.
Worker PID `2375906`, start ticks `50381640`. Qualification receipt SHA-256
`1227fb24e043b48d412c4db76f28d1042f22ebe530ce9f0f9777f3d79a28b1cd`
was independently recomputed from archived NDJSON and matches `formal_start`.

| Case | Decoder F / Q | Encoder F / Q | Verified EOS end in head | Frozen sampler replays |
|---|---:|---:|---:|---:|
| 0 | 21 / 10,752 | 1 / 256 | 151 | 4 |
| 10 | 16 / 8,192 | 1 / 256 | 136 | 4 |
| 20 | 6 / 3,072 | 0 / 0 | 241 | 4 |

All 43 panel decoder calls physically used Q512 at all 85 projection
sites and passed all 30 layer masks (1,290 checks). There were 9 ticks
with a sampled head EOS and two fully billed blocks. All three 2B
counterfactual regimes passed bitwise head isolation; the separately
billed last-block diagnostic made 6 Q256 calls. The sandbox fixtures
returned 0 and 1 on the frozen scorer, and the Math500 fixture passed on
`math-verify==0.8.0`.

## Sealed frozen90 results

Worker and relay exited `0 0`. The n164 archive holds all 102 stream
records, including the 90 formal cases, plus `exit`, `stderr`, `queued`
and `archive-seal.json`. The seal SHA-256 is
`18ba68be92ca6d3242d268621b893d61e0a63fea110d97025adb2e2c883f31c9`;
the ordered formal row digest is
`e3673dc502469bf2aea173595b584ddbcc7c93c23abff03255bfcd92df209f31`.
The CPU seal independently replayed each bill and encoder/EOS tape,
retokenized the prompts, and re-scored all 90 outputs with the pinned
scorer and exact sandbox fixtures. It did not run generation on CPU or
restart the GPU worker.

Each cell lists correct count, macro tokens per forward, and pooled
decoder token efficiency. Generation forwards include encoders but
exclude prompt prefill. Decoder token efficiency excludes encoder rows.

| Cohort | Q512 fixed S (A2) | Upstream native Q256 | Packed Flow W2 Q512 |
|---|---:|---:|---:|
| Original 30 | 28/30, 24.417, 4.775% | 28/30, 24.284, 8.872% | 29/30, 23.893, 4.326% |
| New 60 | 56/60, 25.807, 5.088% | 57/60, 26.123, 9.518% | 55/60, 26.139, 4.597% |
| Full 90 | 84/90, 25.344, 4.984% | 85/90, 25.510, 9.306% | 84/90, 25.390, 4.509% |

Against same-budget packed W2, S used 145 fewer generation forwards and
70,144 fewer decoder rows: -0.046 macro TPF and +0.475 percentage points
decoder efficiency. Accuracy tied, with three rescued and three
regressed requests. Against off-budget native Q256, S lost one net
correct, 0.166 macro TPF, and 4.323 percentage points of decoder
efficiency. These matched-request references are archived comparisons,
not same-device timing measurements. All 1,271 formal S decoder calls
were Q512; the separate last-block diagnostic is not in the metrics.

[Compact integration JSON](paired_results/gemma-q512-s-A2.json) includes
the three cohorts, compact per-case numbers and row hashes, and exact
baseline provenance. Regenerate it with `bash gemma_q512_s_seal.sh` from
this directory. Only the compact JSON returns from n164.
