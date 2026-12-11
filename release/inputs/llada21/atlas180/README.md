# LLaDA 2.1 180-question response atlas (2026-12-11)

This directory holds the TPF response atlas rebuilt from the 180-question
resampling (frozen90 + extension90), replacing the 90-question
`../response-llada21.json` for serving experiments that opt in.

## Provenance

- Traces: `runs/tpf-llada-{frozen90,extension90}-{native,flow2,uniform}` on n33
  (90 questions x 3 paths x 2 cohorts = 540 path files; `extension90` covers
  MBPP 30 + MMLU 60, sampled with the frozen random draw).
- Index: `index.json` (`response-extension-index-v1`), sha256
  `22a9306a559178cf854dfbbe96b5f604601190eeb758f5240124e82ddb1fe9fe`.
  180 questions, 540 paths, 23,640 decision states, 99,086 legal arms.
- Atlas: `response-llada21-180.json`, exported by
  `tools/response_atlas180/export.py` with the index hash above.
- Gain table: `gain-table-180.npz`, built by
  `python -m bdlm_serving.runtime.mixedq_gain_table <atlas> <out>
  --index-sha256 22a9306... --model llada21`; it stores the atlas export hash
  and refuses to load against a different atlas.

## How the scheduler consumes it

```
--atlas release/inputs/llada21/atlas180/response-llada21-180.json
--atlas-index-sha256 22a9306a559178cf854dfbbe96b5f604601190eeb758f5240124e82ddb1fe9fe
--paired-gain-table release/inputs/llada21/atlas180/gain-table-180.npz
```

`MUDResponse` admits both `frozen90` and `extension90` path labels, so all 540
paths feed the estimator.

## Validation (2026-12-11)

- `GainTable` loads and agrees with `MUDResponse.estimate` on spot states.
- BS64 / 256-request smoke on n33: 1,343 decoder waves, `fallback_waves = 0`
  (the previous code/stale-table run had 3,216 of 4,322 waves on
  `no_supported_runtime`), TPF 71.2, 1,545.8 token/s, 784 rows/forward.
  The 256-request mix is not comparable to the 1,024-request protocol.
