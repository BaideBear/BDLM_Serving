# Native budget targets on frozen90

This chart/ledger treats the measured default-native endpoints as targets, not as a
candidate method:

- **LLaDA-2.1 Q32 Native**: 75/90, macro TPF 5.677017, TE 15.5578%.
- **DiffusionGemma Q256 Native**: 85/90, macro TPF 25.510006, TE 9.3061%.

Those two endpoints define the dashed target lines for their model. Other Q
levels use the same model/cohort target only as a yardstick; they are not
claimed to be native at those budgets. `quality_delta_correct`,
`quality_ratio`, `TPF_retention_vs_default_native`, and `TE_delta_pp` are
computed against that target.

## What is plotted

The figure has one row per model and one column per score:

1. correct requests /90;
2. macro TPF;
3. token efficiency (%).

Each model uses its own five sealed fixed budgets.

- **Live v1** is the connected five-point line:
  - LLaDA Q4/8/16/32/64;
  - Gemma Q32/64/128/256/512.
- **IBS capped** and **IBS nominal** are reference markers.
- **Flow W1** appears at LLaDA Q32 and Gemma Q256.
- **Flow W2** appears at LLaDA Q64 and Gemma Q512.
- The measured default-native endpoints are diamonds.
- A dashed line is the target, not a measured native budget curve.

At LLaDA Q64 and Gemma Q512, nominal IBS is explicitly marked as a 2B run
that saturates to one physical block.

## Additional measured configurations

These are plotted as separate yellow stars and are **not connected** to Live v1
or to each other:

| Model | Q | receipt method | correct | macro TPF | TE | source |
|---|---:|---|---:|---:|---:|---|
| DiffusionGemma | 128 | Close-prefix partial90 | 88/90 | 13.417716 | 11.9703% | `frontier-window/gemma-live-q128-partial-close90.json:cohorts.all90.treatment` |
| LLaDA-2.1 | 16 | Full candidate window | 76/90 | 3.626935 | 23.5504% | `frontier-window/llada-q16-half-confirm90.json` |
| LLaDA-2.1 | 64 | Compact W2 | 78/90 | 9.988482 | 16.7302% | `fixed-step-endpoints/llada-q64.json` |
| DiffusionGemma | 64 | Live prefix 1/4 | 85/90 | 8.068425 | 13.4825% | `frontier-window/gemma-subblock-pressure.json` |
| DiffusionGemma | 512 | EOS open guard | 85/90 | 26.338550 | 9.3928% | `fixed-step-endpoints/gemma-q512-open-cost.json` |

The Gemma Q128 partial-close receipt also supplies original30/new60 rows in
`points.csv`. `cohort_n` counts valid pairs, with expected and valid counts also reported separately:

- frozen90/all90: expected=90, valid_pairs=90, 88 correct;
- original30: expected=30, valid_pairs=30, 30 correct;
- new60: expected=60, valid_pairs=60, 58 correct.

## Files and reproduction

- `points.csv` — each measured configuration, for frozen90, original30 and new60. Source paths are repository-relative.
- `frozen90.png` — rendered comparison.
- `tools/plot_native_budget_targets.py` — renderer and ledger builder.

Rebuild from the repository root:

```bash
python tools/plot_native_budget_targets.py
```

The reducer fails closed if the partial-close JSON lacks all90, original30, or
new60. It also asserts that all three rendered/reported partial-close cohorts
survive in `points.csv`.

## Primary sealed inputs

- Frozen source ledger:
  `../fixed-request-comparison/metrics.csv`
- Default-native endpoints:
  `block-history90-matrix.csv:method=Native`
- Capped IBS:
  `fixed-family-references.csv`
- Nominal IBS:
  `block-history90-matrix.csv`
- Flow W1:
  - LLaDA: `fixed-request-comparison/llada-flow-w1-calls90.json`
  - Gemma: `fixed-request-comparison/gemma-flow-w1-events90.json`
- Flow W2:
  - LLaDA: `llada-flow-active-w2/summary.json`
  - Gemma: `llada-flow-active-w2/gemma-decoder-bills.json`
- Gemma Q128 close-prefix partial90:
  `../frontier-window/gemma-live-q128-partial-close90.json`
