# TimeDB pricing: interpolation, extrapolation, closing band (2026-12-11)

## What changed

`bdlm_serving/runtime/mixedq_timedb.py`

- The batch axis (`n`) and row axis (`S`) are both interpolated inside the
  measured knots (`interp_S`, `interp_nS`).
- Outside the measured `S` range the price is no longer `unsupported`: the
  nearest edge knot is scaled through the origin (`t = t_edge * S/S_edge`),
  which stays positive and monotone on both sides. `n` outside the measured
  range clamps to the nearest level. Known-failure cells and uncovered
  `(context, phase)` bands still refuse.
- Rationale: two-point slopes are unstable on the sparse closing table, whose
  last knots can be adjacent and noisy.

`tools/mixedq_scheduler32.py`

- The closing table is only used when the query is inside its measured
  `(n, S)` box (exact or interpolated). Outside that box, or when the band has
  no cells (n <= 96), the wave is priced on the ordinary phase (`head` /
  `joint`) instead of collapsing to `no_supported_runtime`.
- `--atlas-index-sha256` selects the response-atlas identity (default keeps the
  frozen 90-question hash).
- `successor_offer` mirrors `BDLM_2B_HEAD_MASK_GATE` so the live reference lane
  and the packed numeric columns agree on `k`.
- The no-price-search path initialises `best = None`, fixing an
  `UnboundLocalError` in the DP-only path.

`bdlm_serving/methods/t2t/mud_response.py`

- Admits `extension90` paths, so the 180-question atlas uses all 540 paths.

## Data

- TimeDB: `docs/mixedq/timedb/per-batch-200-step4-16/{llada21,sdar}` (31 batch
  levels, 200 samples per level, r3).
- TPF atlas: `release/inputs/llada21/atlas180/` (index sha `22a9306a...`).

## Observed effect (BS64, 256 requests, n33)

| | stale branch + old tables | this integration |
|---|---|---|
| fallback waves | 3,216 / 4,322 (74%) | 0 / 1,343 |
| TPF | 93.2 | 71.2 |
| token/s | 1,224.3 | 1,545.8 |
| rows/forward | 1,707 | 784 |

The 256-request mix differs from the 1,024-request protocol; use the protocol
runs for throughput claims.
