# Gemma small-tier close-off vs closing fusion evidence alignment

Date: 2026-11-30. Worktree HEAD: `ace12b9c3454d676113022acf834bea737210e9d`.
Scope: frozen `p=1/4`, Q32/64/128, ordinary right-prefix S, fixed seeds and unchanged
ordinary/verified-EOS protocol. Q32 is a new paired H800 run; Q64/Q128 reuse
the sealed A800 pairs. Every off/on pair ran on the same physical device.

`n164 results root` below is:

```text
/data1/project_data/gx-erqw-20261123/results
```

## Verdict

| Q | Same-protocol existing 90 pair? | Card relationship | Result |
|---:|---|---|---|
| 32 | Yes, **new** at `p=1/4` | H0/H4, 45 pairs each | Quality 79→82/90; TPF 4.804→4.846; TE 15.50%→15.42%. |
| 64 | Yes | same-card per pair (`A2`) | Existing 90 is reusable with explicit disclosure. |
| 128 | Yes | same-card per pair (`A0`/`A2`) | Existing 90 is reusable with explicit disclosure. |

The Q64/Q128 pairs have the intended single scheduling difference: the last
closing-drain slack is spent on an ordered verified prefix in the close-on arm.
They are not "no change" replays: output IDs change on some tasks, while paired
correctness is unchanged. The old `confirmed84`/`confirmed` booleans are false
for these stricter deployment gates; that does not invalidate the measured
physical pairs, but they must not be presented as passing those gates.

## Q64: reusable same-card 90 pair

Source: `<results>/gemma-live-q32q64-close-prefix-confirm84-v1/verified90-both.json`,
lane `A2`: `q=64`, `den=4`, GPU
`GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5`; `physical_verified=true`.

Three metrics are correctness/90, macro TPF, and pooled decoder TE.

| Cohort | close-off | close-on | Paired deltas |
|---|---|---|---|
| original30 | 29, 8.055563578429211, 13.477133911615255% | 29, 8.233310940687549, 13.470220079002718% | correct +0, TPF +0.177747362258338, TE -0.006913832612537 pp |
| new60 | 56, 8.074855068226999, 13.484903944929214% | 56, 8.197810117155724, 13.548710676051953% | correct +0, TPF +0.122955048928725, TE +0.063806731122739 pp |
| frozen90 | 85, 8.068424571627737, 13.48245550191255% | 85, 8.209643724999665, 13.524370115536818% | correct +0, TPF +0.141219153371928, TE +0.041914613624268 pp |

Paired safety details from the same receipt:

- rescues/losses: `[] / []` in all three cohorts;
- changed output IDs: original30 1/30, new60 9/60, all90 10/90;
- the all90 aggregate changes are F `4228 -> 4252` and decoder Q
  `247314 -> 251435`; close-on costs extra aggregate physical work.

## Q128: reusable same-card 90 pair

Source: `<results>/gemma-live-q128-close-prefix-confirm84-v1/verified90.json`,
profile `dense_stop_joint_verified_eos`, `q=128`; confirm84 on `A0` GPU
`GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1` and `A2` GPU
`GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5`; six on the same two GPUs.
The receipt has `physical_verified=true`, `expected=90`, `valid_pairs=90`,
and `missing=[]` for all90.

| Cohort | close-off | close-on | Paired deltas |
|---|---|---|---|
| original30 | 30, 12.424388459821785, 11.438055188055188% | 30, 12.834688100649377, 11.442680275966355% | correct +0, TPF +0.410299640827592, TE +0.004625087911167 pp |
| new60 | 58, 13.358542366458225, 12.231178023174614% | 58, 13.709230395162532, 12.234653406736518% | correct +0, TPF +0.350688028704307, TE +0.003475383561904 pp |
| frozen90 | 88, 13.047157730912744, 11.966455601378365% | 88, 13.41771629699148, 11.970281333554172% | correct +0, TPF +0.370558566078736, TE +0.003825732175807 pp |

Paired safety details from the same receipt:

- rescues/losses: `[] / []` in all three cohorts;
- equal output IDs on 8/90; therefore 82/90 changed IDs;
- the all90 aggregate changes are F `2384 -> 2350` and decoder Q
  `253634 -> 253578`.

## Q32: fresh `p=1/4` pair

| Cohort | Correct, off → on | Macro TPF, off → on | Decoder TE, off → on |
|---|---|---|---|
| Original 30 | 28 → 28 | 4.7084 → 4.7738 | 15.1042% → 15.1019% |
| Added 60 | 51 → 54 | 4.8517 → 4.8822 | 15.6813% → 15.5666% |
| Frozen 90 | 79 → 82 | 4.8040 → 4.8461 | 15.4996% → 15.4205% |

Both arms executed on the same H800 per question, with 45 unique pairs per
device. The only switch was whether to verify an ordered prefix using spare
rows in the final KV writeback (max 32 real decoder Q). 89 requests triggered;
27 outputs changed, 3 previously wrong answers became correct, and none went
the other way. All three rescues were in the added 60. Total F went from
6,915 to 6,876, selected decoder Q from 211,560 to 212,127, and delivery N
from 32,791 to 32,711. Fewer forwards did **not** mean fewer decoder rows.
Capped IBS Q32 is a separate 79/90, 6.840 TPF, 19.33% TE reference.

The Q32 receipt is `<results>/gemma_q32_closing_h.IkLHcgvf/verified90.json`
(`c0d4c32ecec37f3c7f3e21db80e72f1b96d636f5a54514fd89ae976cffe323d7`).
`cpu-rescore.json` independently checks the 180 generated outputs; it is not
CPU inference. The stage's `source/` holds the runner, factor, archive and H
launcher, pinned by `source.sha256`; its raw output and weights stay on n164.
For a fresh stage, `gemma_q32_closing_archive.py` and
`gemma_q32_closing_factor.py` are exact copies of `run.py` and `factor.py`
from `<results>/gemma-live-q32-close-off-prefix-dose-grid90-v1/`. This factor
admits `(32,1/4)`; its last-write and prefix verification logic is unchanged
from the Q64 control. Rebuild the compact three-tier packet with
`python -m tools.gemma_closing_panel RESULTS_ROOT benchmarks/frozen90/manifest.json --q32 RESULTS_ROOT/gemma_q32_closing_h.IkLHcgvf/verified90.json`.
[Three-budget compact pairs](paired_results/gemma-closing-small.json) ·
[Numerical figure and reference baselines](paired_results/closing-policy.png).

### Why the historical Q32 results were not combined

Close-off `p=1/4` exists:

`<results>/gemma-live-q32-close-off-prefix-dose-grid90-v1/verified90-grid.json`,
group `1/4`, `closing_enabled=false`, `physical_verified=true`.

| Cohort | close-off `p=1/4` |
|---|---|
| original30 | 28, 4.707953874735236, 14.98607712429331% |
| new60 | 55, 4.914881663191197, 15.81956053929821% |
| frozen90 | 83, 4.845905733705877, 15.53425633520758% |

The older Q32 close-on 90 receipt was lane `A0` in
`<results>/gemma-live-q32q64-close-prefix-confirm84-v1/verified90-both.json`
with `q=32`, `den=8`. That is `p=1/8`, not the frozen `p=1/4` scope and is
explicitly excluded. The old A800 close-off at 83/90 is not the control for the
new H800 close-on; the matched H800 close-off scored 79/90.

Do not pair Q32 `p=1/4` close-off with Q32 `p=1/8` close-on, and do not merge
or impute across the different share.

## Frozen p evidence

`<results>/ordered-mask-right-prefix-1130-v1/gemma-frozen-p.json`:

```json
{"model":"gemma","p":[1,4],"status":"frozen","selection_arms":["S"]}
```

- manifest SHA-256: `bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9`
- referenced S-only evidence SHA-256:
  `e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad`
- sample SHA-256:
  `bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed`

## Key source SHA-256

| Evidence | Path under `<results>` | SHA-256 |
|---|---|---|
| Q32/Q64 close pair receipt | `gemma-live-q32q64-close-prefix-confirm84-v1/verified90-both.json` | `0926efdde6945a8556494f5d1aaf9a841350a53ebc1cb88c1e235dc82f0f03b9` |
| Q32/Q64 close registration | `gemma-live-q32q64-close-prefix-confirm84-v1/registration.json` | `8225be1595d04cdceaec4076244c735fec6496ebe285508c3ccc1f6af4b44f9d` |
| Q32/Q64 close factor | `gemma-live-q32q64-close-prefix-confirm84-v1/factor.py` | `f2d7f4275e61502ad1a8319adc5054a3f039319b2505065698ba7dd024d17a8e` |
| Q32/Q64 close runner | `gemma-live-q32q64-close-prefix-confirm84-v1/run.py` | `98dd77ded893fd53f5de1098892285938e53af997f93adcbd3926bcba44e7157` |
| Q128 close pair receipt | `gemma-live-q128-close-prefix-confirm84-v1/verified90.json` | `4ade4ef8e01c4942ef4c27488589d6618a012742750cb7fba1437e7771990ef2` |
| Q128 close registration | `gemma-live-q128-close-prefix-confirm84-v1/registration.json` | `9395c41c7d562c57a6675609263582f11538f35f842cd62a649f8d33218d03bf` |
| Q128 close factor | `gemma-live-q128-close-prefix-confirm84-v1/factor.py` | `296d01fabad262d9cf71e181609d40914c9ef67f4bbd0b0e410030d082fb8b9f` |
| Q128 close runner | `gemma-live-q128-close-prefix-confirm84-v1/run.py` | `9f9b135113243f8ba792d459c64949d1b77237ce216474e2a5dea42c93231300` |
| Q32 close-off grid receipt | `gemma-live-q32-close-off-prefix-dose-grid90-v1/verified90-grid.json` | `fd62a2421093ff8aca3a7d95e3b0ccf2153c1457262d9c5346eb1bdcb2c72f5e` |
| Q32 close-off grid registration | `gemma-live-q32-close-off-prefix-dose-grid90-v1/registration.json` | `ef7a9da6a141a2e75385f13994422c9f82bec34d961c84a080df67e344f18e2d` |
| Q32 compact S reuse | `ordered-mask-right-prefix-1130-v1/gemma-q32-S-reused.json` | `8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d` |
| Gemma S-only evidence | `ordered-mask-right-prefix-1130-v1/gemma-S-evidence.json` | `e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad` |

## Minimal read-only checks

1. Check the two close receipts exist and their SHA-256 values match the table.
2. From `verified90-both.json`, require lane `A2` has `q=64`, `den=4`,
   `physical_verified=true`, all90 pairs 90, and compare the control/treatment
   metrics above.
3. From Q128 `verified90.json`, require `physical_verified=true`,
   `cohorts.all90.valid_pairs=90`, `missing=[]`, then compare the control and
   treatment metrics above.
4. For Q32 use the new `verified90.json`: verify the digest above, the two
   45-pair H lanes and `0/0` exits. Do not substitute either older A800 arm.
