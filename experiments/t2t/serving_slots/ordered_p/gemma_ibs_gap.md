# Gemma IBS gap: reproducibility and attribution

## Status

This is a read-only accounting audit of **official frozen Gemma S at fixed
`p=1/4`** against historical capped IBS. It does not run a model or GPU, generate
text, or alter benchmark results.
Raw source logs and trajectories remain on `n164`.

## Exclusive archive files

| File | SHA-256 | Purpose |
|---|---|---|
| `experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_squarter_input.json` | `6e28dcc61c4c5456ec99f77e866f79a83ec34c6e73801aea3a28617e96d6a999` | Compact per-case observables, per-record hashes, and source manifest |
| `experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_squarter90.json` | `0f6afa75401b510b58a4f9752f539fe0a790167047bf8dd9ff48b6c4a9defe45` | Recomputed aggregate, paired deltas, route availability, and attribution scope |
| `experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_audit.py` | checksummed by repository test invocation; not duplicated here | Strict validator for the compact input and result |
| `tests/test_gemma_ibs_gap_audit.py` | checksummed by repository test invocation; not duplicated here | Reproducibility, attribution, and accounting tests |

The compact input contains only N, F, decoder Q, correctness, panel identity,
record hashes, and route availability. It does not contain logits, KV state, raw
trajectories, prompts, or output text.

## Reproduction

From the worktree root:

```bash
python3 -m experiments.t2t.serving_slots.ordered_p.gemma_ibs_gap_audit \
  experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_squarter_input.json \
  --output experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_squarter90.json
python3 -m pytest -q tests/test_gemma_ibs_gap_audit.py
```

The archived compact input is sufficient to recompute the audit result. Source
files must be checked on `n164` to reproduce the compact input itself.

## True read-only n164 inputs

These are the pinned inputs in the compact-input manifest. Paths are read only
in this workflow.

| Role | Path on n164 | SHA-256 |
|---|---|---|
| frozen policy | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-frozen-p.json` | `bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9` |
| S evidence | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-S-evidence.json` | `e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad` |
| Q32 S reuse | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-q32-S-reused.json` | `8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d` |
| Q64/Q128 progress | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma/A1/progress.jsonl` | `dd1bfbb163d7fd8234d13ed9be92e2738d9f7cf66b491c488825bc395416a6ac` |
| Q64/Q128 progress | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma/A3/progress.jsonl` | `d0eb06af09e847d51c364a6c18732fe1e3188693a7ed31edc5f581d2cf19f203` |
| Q64/Q128 progress | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-r2/A1/progress.jsonl` | `2b2f22c51ed9a87701bbfea5d251e7549779a0e9ab17d9996fbf1e6ae5dcbdda` |
| Q64/Q128 progress | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-r2/A3/progress.jsonl` | `3bc8817346dbf872c7f3158a5422d34d596d2bc0ffe137446048a57c191fbffd` |
| Q32 route manifest | `/data1/project_data/gx-erqw-20261123/results/gemma-live-q32-close-off-prefix-dose-grid90-v1/verified90-grid.json` | `fd62a2421093ff8aca3a7d95e3b0ccf2153c1457262d9c5346eb1bdcb2c72f5e` |
| Q32 route raw log | `/data1/project_data/gx-erqw-20261123/results/gemma-live-q32-close-off-prefix-dose-grid90-v1/A0/raw.log` | `c345dd4c5e3259374a12c6babacbafdca558835ef60165d2926e9980b4bf059c` |
| Q32 route raw log | `/data1/project_data/gx-erqw-20261123/results/gemma-live-q32-close-off-prefix-dose-grid90-v1/A2/raw.log` | `68f6a56542e48171e9962d4ef97767a7d0d13db696e179bb63286ec83594335b` |
| Q128 route manifest | `/data1/project_data/gx-erqw-20261123/results/gemma-live-q128-close-prefix-confirm84-v1/verified90.json` | `4ade4ef8e01c4942ef4c27488589d6618a012742750cb7fba1437e7771990ef2` |
| IBS case ledger | `/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/fixed-family-reference-case-ledger-v1.json` | `ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce` |
| IBS Q32/Q64 registration | `/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/gemma-fixed-caps-q32q64-v1/run.json` | `c390d5e7c02ecc608592448e19cb9ab8d2125241be38d1ee59cd728716277855` |
| IBS Q32 completion | `/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/gemma-fixed-caps-q32q64-v1/complete-ibs_cap_32.json` | `ff2dd78ab7faa4eae54b81aa260032a1862a660883ad975e648a736fb3ae3b0d` |
| IBS Q64 completion | `/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/gemma-fixed-caps-q32q64-v1/complete-ibs_cap_64.json` | `ef82053b6cf2eb5d606fcce4b6b052082053947ce5b53902f7039fc827b03825` |
| IBS Q128 registration | `/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1/run.json` | `8675ed5de76a4b24e70dac0213a1e275840f4fa3bee7a8e2fa16d5845b187b9a` |
| IBS Q128 completion | `/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1/complete-ibs_cap_128.json` | `a09e2c6331e88da8ce5bc00b0c3d6fc9cf154f01f986665d0a11bca10eb562ca` |
| route replay code | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/report-src/experiments/t2t/serving_slots/ordered_p/gemma_s_headroom.py` | `72e51831b6ece696e818214ad02e0ed0528c36d548c0094b6f3d83c61fdbef20` |
| route replay dependency | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/report-src/experiments/t2t/serving_slots/ordered_p/gemma_q32_mother.py` | `2e22d57617008c77cdf86698bfc70cd2a9091c0bc7b0a429f013c8eb67e6700c` |
| route replay dependency | `/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/report-src/experiments/t2t/serving_slots/ordered_p/freeze_s.py` | `beb4811c7e8ef1f1c0981439111114ae1ac4cec22276e3feb4ff7e6618f80f88` |

The 270 per-case IBS receipt hashes are inside the compact input. Their roots
are the three versioned `ibs_cap_{32,64,128}` receipt sets registered in the
same manifest. The frozen panel hash `bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed`
is carried by both S evidence and the IBS ledger; no separate samples file was
copied or rewritten.

The matched-route intermediate is:

`experiments/t2t/serving_slots/ordered_p/gemma-s-headroom.json`,
SHA-256 `591a516d0c6eaaf0caac0383be434678634f0b3d6c950fd14e88ac88b93585e7`.
Its raw inputs are the Q32 and Q128 entries above. Q64 has no strict all-90
per-case route replay and is left explicitly unavailable.

## Fixed `p=1/4` versus matched route

**Fixed `p=1/4` attribution (primary):**

- Applies to Q32, Q64, and Q128.
- Each pair is the same frozen-90 index/task/seed.
- S is the official sealed `p=1/4` grid; IBS is the historical capped reference.
- This is observational accounting, not a same-card simultaneous randomized run.
- It is **not route-dependent**: route rows do not enter the TPF gap or
  acceptance decision.

**Matched route description (secondary):**

- Applies only to Q32 and Q128, whose route rows are matched to the same
  official S output/bills through `gemma-S-headroom-v1`.
- Q64 route decomposition is unavailable and remains empty.
- Route roles are descriptive S role accounting; they are not a causal
  decomposition of the IBS gap and there is no IBS route counterpart.
- There is **no arithmetic de-expensing** and no claim that removing drain,
  verify, or encoder calls would produce an algorithm with these outputs.

## Audited result

| Q | S correct / N / F / Q / TPF | IBS correct / N / F / Q / TPF | Delta TPF |
|---:|---:|---:|---:|
| 32 | 83 / 32,269 / 6,792 / 207,728 / 4.846 | 79 / 36,118 / 6,287 / 186,829 / 6.840 | -1.994 |
| 64 | 85 / 33,344 / 4,228 / 247,314 / 8.068 | 81 / 34,605 / 3,498 / 196,051 / 11.050 | -2.982 |
| 128 | 88 / 30,351 / 2,384 / 253,634 / 13.047 | 79 / 30,814 / 2,055 / 209,763 / 16.408 | -3.361 |

All three fixed-`p=1/4` tiers have higher correctness than IBS, but all three
have lower TPF. This does not support TPF acceptance.

Matched-route forward counts, when available:

| Q | ordinary sparse | mandatory drain | verify only | joint verify/writeback | encoder | Route replay |
|---:|---:|---:|---:|---:|---:|---|
| 32 | 4,114 | 1,540 | 1,053 | 6 | 79 | available |
| 64 | — | — | — | — | — | unavailable |
| 128 | 1,567 | 461 | 239 | 43 | 74 | available |

Historical shared-ordinary and prior per-slot stack decompositions are excluded;
they are not inputs to this fixed-`p=1/4` audit.
