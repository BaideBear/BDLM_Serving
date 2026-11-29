# full2b evidence, source hashes and handoff

Status: A2 work is closed.  No further process was started on A2 after the
corrected run.  The card is idle, no holder was taken, and no other card was
moved.  The next Q32 slot belongs to Newton.

## Results

| Arm | Correct | Macro TPF | Pooled TE | N | F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| Naive Q64, no MoE wrapper (diagnostic) | 66/90 | 6.476490 | 6.333070% | 41,197 | 10,408 | 650,506 |
| Corrected Q64, MoE isolation (final causal) | **68/90** | **6.469736** | **6.478951%** | 39,738 | 9,815 | 613,340 |
| Stock FlowBlock W2 | **74/90** | **10.006237** | **11.606465%** | 41,553 | 5,594 | 358,016 |
| Corrected − naive | +2 | −0.006754 | +0.1459 pp | −1,459 | −593 | −37,166 |
| Corrected − W2 | −6 | −3.536501 | −5.127513 pp | −1,815 | +4,221 | +255,324 |

Corrected cohorts:

| Cohort | Correct | Macro TPF | Pooled TE | N | F | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| original30 | 24/30 | 6.196041 | 6.414091% | 13,080 | 3,248 | 203,926 |
| new60 | 44/60 | 6.606583 | 6.511258% | 26,658 | 6,567 | 409,414 |
| full90 | 68/90 | 6.469736 | 6.478951% | 39,738 | 9,815 | 613,340 |

`attention_mask_verified=90/90`; `dual_events=full_ab_events=9,529`;
`gate_witness=4,481`; `split_calls=181,469`.

Conclusion with evidence: corrected Q64 is the final causal result; naive 66/90
is diagnostic only.  Corrected still loses to stock W2 on quality, TPF and TE.

## Counterfactual (adjacent A+C, formal path)

Receipt: `n164:.../full2b-llada-q64-counterfactual-a2-r4/counterfactual.json`
(SHA-256 `f8655813050b172698b641757c3380c8a249d42378f3acbb2ff8ee32f72fd660`,
`exit=0 0`).

Geometry: prompt origin 32; adjacent A=32..63, C=64..95; projection is
`full2b_exec.llada_request_class()._project(32..96, 64)`, not a standalone
empty-middle-block backend.  Wrapper:
`full2b_moe.moe_physical_isolation` using
`llada_open32_cuda._isolated_experts`; source SHA-256
`2ee9ba35c598085c7435f10154635bb1a932986c7c32924c19a4a4c89e981593`,
driver SHA-256 `d0883e23627fd61feb1dbe23c4b8660f0b8ecedca921a259de9470007a92b3d3`,
`split_calls=76`.

| Control | max abs | changed elements | top-1 changes | Verdict |
|---|---:|---:|---:|---|
| identical repeat, all 64 rows | 0 | 0 | 0 | bitwise exact |
| change only C, A logits | 0 | 0 | 0 | A invariant |
| change only C, C own logits | 26.4296875 | 5,022,317 | 32 | C responds |
| change only A, C logits | 14.375 | 4,994,583 | 1 | A→C positive |

Mask: 20/20 layers, 160 layer checks, `ok=true`, no violations.

The previous ungrouped negative is kept at
`n164:.../full2b-llada-q64-logits-a2-r3/logits.json`, SHA-256
`1adedefd0500b4d7fdadaf2cbf873b6158d33ebbecf559c26d888425525db2bc`.
It showed A-not-invariant without the wrapper; the adjacent formal-path receipt
above shows the wrapper restores A invariance.

## Receipt paths

- Corrected run root:
  `n164:/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/full2b-llada-q64-a2-moe-r1`
  - `exit = 0 0`
  - `run/complete.json` SHA-256
    `7a7af2af437ec07116c1020510a42fe11aa647dbcf33167e46eafbf2de2c69e2`
  - `verify.json` SHA-256
    `f6b170de10c9973e31eacf9bbf301cf10d832f9f4c5f540b2ad7a7222c4b75a9`
  - `stream.ndjson` SHA-256
    `93f550d1fb19dc9d8a041d2b15b149d5fe37ee99bcd03c1f7d0f4607223c0e5d`
  - `archive.sha256` SHA-256
    `b988de12c5f493e08570123020af195d80566b3ee5a62252dcb103f29971f3e6`
  - `summary-vs-stock-w2.json` SHA-256
    `d577955ed4dcd3dca3574b2abea53aad6cfc55e340a37847a971bca913cda2f6`
  - `receipts.json` indexes the above plus naive/counterfactual/ungrouped.
- Naive diagnostic:
  `.../full2b-llada-q64-a2-r2/run/complete.json`, SHA-256
  `ad468df5d2656720e850450641016a508da42bd424d67db0178b7c5f7c4e45a4`.
- Preserved failures:
  `full2b-llada-q64-a2-r1-fail1`,
  `full2b-llada-q64-counterfactual-a2-r1-fail1`,
  `full2b-llada-q64-counterfactual-a2-r2` (old empty-middle geometry),
  `full2b-llada-q64-counterfactual-a2-r3-stale`,
  `full2b-llada-q64-logits-a2-r1-fail1`,
  `full2b-llada-q64-logits-a2-r2-fail2`.

## Source hashes

Machine-readable list:
`experiments/t2t/serving_slots/ordered_p/full2b_source_hashes.json`
(this file includes current local working-tree hashes, the exact corrected-run
sources from `run.json`, and receipt hashes).

Corrected-run sources from `run.json`:

| Path | SHA-256 |
|---|---|
| `full2b_common.py` | `76461461cff32070e5df3ad2231e3921a552a0f3db9a70453f44912e44279172` |
| `full2b_exec.py` | `75f7b2f2ff7230c8ec1742e37040846d214c7924d68d6683fbcc97e8b5fb3ef5` |
| `full2b_probe.py` | `46554bb32d1ec1a6ed86bbd912848156a76770a532c0da916049d5a3cad98f3f` |
| `full2b_runner.py` | `2018fa943d53d991ac9a8af23213a6ee37f8ad492218d8496c041e06e2aee3ff` |
| `full2b_moe.py` | `d0883e23627fd61feb1dbe23c4b8660f0b8ecedca921a259de9470007a92b3d3` |
| `llada_open32_cuda.py` (shared) | `2ee9ba35c598085c7435f10154635bb1a932986c7c32924c19a4a4c89e981593` |

Other current source hashes are in the JSON file:
`full2b_counterfactual.py`, `full2b_logits_probe.py`, `full2b_stream.py`,
the A2/probe/relay shell scripts, README/results docs and the three
`tests/test_full2b_*.py` files.

## Local acceptance

- `pytest -q tests/test_full2b_common.py tests/test_full2b_probe.py tests/test_full2b_runner_contract.py`
  → 20 passed.
- `full2b_runner reference` → 38 checks, `ok=true`.
- `py_compile` and `flake8 --select=F` → clean.

## Commit candidates (not committed)

New/changed full2b package:

- `experiments/t2t/serving_slots/ordered_p/full2b_common.py`
- `full2b_exec.py`
- `full2b_probe.py`
- `full2b_runner.py`
- `full2b_moe.py`
- `full2b_counterfactual.py`
- `full2b_logits_probe.py`
- `full2b_stream.py`
- `full2b_a2_probe.sh`
- `full2b_a2_90.sh`
- `full2b_a2_90_moe.sh`
- `full2b_a2_counterfactual.sh`
- `full2b_a2_logits.sh`
- `relay_full2b_90.sh`
- `relay_full2b_90_moe.sh`
- `relay_full2b_counterfactual.sh`
- `relay_full2b_logits.sh`
- `full2b_README.md`
- `full2b_A2_RESULTS.md`
- `full2b_EVIDENCE.md`
- `full2b_source_hashes.json`
- `tests/test_full2b_common.py`
- `tests/test_full2b_probe.py`
- `tests/test_full2b_runner_contract.py`

Shared dependencies, not claimed as this package's source:
`ordered_p/llada_open32_cuda.py` (validated OPEN32 wrapper, synced to stage),
`ordered_p/idle_probe.sh` and `ordered_p/relay_probe.sh` (shared OPEN32/A0
qualification scripts, not edited by this package).

Nothing was committed or pushed.
