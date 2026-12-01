# Gemma Q512: direct full blocks vs packed Flow W2

On the same 90 frozen requests, both arms answer **84/90** correctly.
Direct Q512 uses fewer decoder rows (574,670 vs 720,896), but more paid
forwards (1,586 vs 1,494). Its macro tokens/forward falls 14.24%, while
pooled decoder token efficiency rises 24.89% relative (+1.1224 percentage
points). These are work counts, not wall-clock speedups.

![Three metrics and per-request paired wins, ties and losses](comparison.svg)

| Cohort (indices, inclusive) | Correct, direct / W2 | Direct-only / W2-only correct | Macro TPF, direct / W2 | Pooled decoder TE, direct / W2 |
|---|---:|---:|---:|---:|
| Original 30 (0..29) | 29 / 29 | 0 / 0 | 21.509 / 23.893 | 5.147% / 4.326% |
| New 60 (30..89) | 55 / 55 | 3 / 3 | 21.909 / 26.139 | 5.890% / 4.597% |
| Frozen 90 (0..89) | 84 / 84 | 3 / 3 | 21.776 / 25.390 | 5.631% / 4.509% |

The original and new cohorts are disjoint; the full cohort includes both.
On correctness, direct wins indices **41, 51, 81**, loses **53, 59, 78**;
81 are correct on both arms and 3 wrong on both. Counting individual tasks,
direct wins/loses/ties 19/69/2 on TPF and 71/19/0 on decoder efficiency.

### Where the macro TPF gap occurs

On the signed contrast **historical direct Q512 minus W2**, the observed
gap of -3.614 TPF decomposes as +0.161 for delivered token count, -3.787
for decoder call count, and +0.011 for encoder call count. These are not
speedup predictions. For each task, split the difference in the product
`N * (1/F)` symmetrically across both factors, then split the difference
in `1/F` by the exact decoder and encoder call-count differences. Average
the signed contributions across the 90 requests, just as for reported TPF.
Pooled count differences are -143 delivered tokens, +94 decoder calls and
-2 encoder calls; the count totals need not have the sign of the macro terms.

Direct used 824 joint dense calls, 240 single dense calls, 35 head-debt
calls, 148 drains, 174 verifications and 81 rebuilds. W2 logs its active
block count but not corresponding drain/verify/rebuild labels: 1,245 of
its 1,408 decoder calls had one active block; 163 had two. These counts
identify where to instrument the unified two-block implementation; they
do not identify what would happen to its output or quality if a call were
removed. The comparison does not qualify the historical arm as the
large-budget continuation of the small-budget runner.

[All three cohorts](route_bills.json) and [archive-checked extractor](route_bills.py).

## Data and units

- [pairs.csv](pairs.csv): one row per frozen task, both scored outcomes, work
  counts, and each raw receipt's SHA-256. No prompts, completions or traces.
- [cohorts.csv](cohorts.csv): totals and the three metrics for each arm/cohort.
  `N` is delivered, non-special output tokens. Prefill is excluded.
  `F = decoder_F + encoder_F` counts all post-prefill forwards.
  Macro TPF is `mean_i(N_i/F_i)`, **not** `sum(N)/sum(F)`.
  Pooled TE is `sum(N)/sum(decoder_Q)`, **not** the legacy raw W2 field
  `token_efficiency`, whose denominator also includes encoder rows. For
  reconciliation `Q = decoder_Q + encoder_Q` remains in the CSV.
- [paired_outcomes.csv](paired_outcomes.csv): win/loss/tie counts and win/loss
  indices, always from direct Q512's perspective. For efficiency and TPF
  the pairing compares **per-task** ratios by exact integer cross-products.
- [provenance.json](provenance.json): ordered raw SHA-256, frozen manifest,
  scorer, biller and compact CSV digests. The ordered digest is SHA-256 of
  the 90 concatenated **binary** SHA-256 digests, in index order, not the
  concatenated hex strings or a hash of re-serialized JSON.

### Raw archives (n164 only)

Under `/data1/project_data/gx-erqw-20261123`:

| Role | Location | SHA-256 |
|---|---|---|
| Direct, stored gzip receipts | `results/ordered-mask-right-prefix-1130-v1/gemma-q512-A0.YMcdoQbV/{00..89}.json.gz` | `10526e4a83cd5eea52d3482e605710b17b3590ab7ee91da2e150e354962ac235` (ordered) |
| Direct, decompressed JSON bytes | same 90 receipts | `3bc6d49f9627b3e324b038e92ccf83aa51dab3c943f51bfd4cfc474d0447cd89` (ordered) |
| Direct, verified completion seal | same directory, `complete.json.gz` | `7db2fc662bc993390094a31901f9ab7b8a7267e28040f92b0d6c039f8b8760d0` (one file) |
| W2, stored JSON | `runtime/t2t-native-1125/prefix90/gemma-fixed512-active-w2/{00..89}-flow_w2.json` | `cbf117abab137ca09135078298dcb0d5516954ef13b92e6aac5192243d330ab7` (ordered) |
| W2, independent archive cross-check | `runtime/t2t-native-1125/prefix90/gemma-wave-reference90/{00..89}-flow_w2.json` | same ordered digest |

The folder name contains `active-w2`; **only `*-flow_w2.json` is opened** for
the baseline's per-task data. `tools/w2_decoder_bills.py:bill` verifies actual
forward events and fixed 512 decoder rows, even when only one block is
active. Both archives must contain identical parsed W2 rows. Identities
match the frozen manifest on index, dataset, task ID and seed. Direct
correctness is the original scored receipt bound by the completion seal.
Formal W2 raw files have no correctness field: the extractor re-scores their
actual output text with the same frozen scorer (`math-verify==0.8.0`,
HumanEval in `bwrap`), and also checks every original-30 W2 score and bill
against the published `archive/diffusiongemma-wave/requests.csv`.

## Reproduce

From the repository root:

```sh
R=experiments/t2t/serving_slots/ordered_p/gemma_full2b_report
bash "$R/rebuild.sh"                       # n164 CPU rescoring; emits only the compact CSV
python3 -B "$R/report.py" "$R/pairs.csv" "$R"  # offline regeneration; no SSH, model or scorer
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -q tests/test_gemma_full2b_report.py
```

Full rebuild requires SSH access to `n164` and its archived inputs and frozen
scoring environment. It reads one request at a time and returns only counts,
identities and digests. It never connects to A800. The offline command uses
the Python standard library and checks the W2 totals against the repository's
published decoder bills.
