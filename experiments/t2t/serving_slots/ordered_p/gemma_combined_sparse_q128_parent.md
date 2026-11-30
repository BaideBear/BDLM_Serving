# H0 Q128 parent comparison: pre-decoder stop

The sealed standalone candidate supplied 90 checked per-case hashes (input,
canonical physical trace, output, EOS and physical bill); the planned
comparison was parent-only on `[1, 10, 20]`, then the remaining cases only
if those matched. The auditor recompiled just its `arm` function with
`req.law == Law(num, den)` at the registered `p=[1,4]`, preserving assertions
and keeping both request implementations and the fused closing factor
byte-identical. The old `p=1/8` failure was not a physical divergence.

Case #1, with a 56-row prompt, passed the corrected law assertion and
stopped at the next assertion in sealed `gemma_q32_closing_factor.py:20`:
`q in (32,64)`. Actual observations: one prompt encoder, zero decoder
calls, zero sampling/argmax frames, and no EOS comparison. No candidate
replay was needed to establish this protocol mismatch. No qualification or
pair rows were emitted and no other case ran. Although a distinct stock
`VerifiedEOSRequest(q=128, early=True)` exists, dropping the registered
partial-prefix closing factor would compare a different parent. Do not
substitute it silently, expand the inference factor's Q support, or claim
that the sealed candidate passed or failed physical parity.

Run on n164:

`/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.q128-parent.K9QvQu2i`

- H0 physical UUID `GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb`.
- Supervisor `3724824`, timeout `3728699`, verifier worker `3728700`.
- Source manifest `f329e56b53035c0a7619c5649f3f16afa9d07ac8421d5670219d91e63914fbea`.
- `H0/registration.json`: `dc14a1595ba67d5db960f436a67a1163fe374207125232aba6d0972c2c620f6f`.
- `H0/Q128-parent/failure.json`: `116b41d0088f486466d334c12eefa46cc4534ccebab0783ad830fb9b8e273ec6`.
- `H0/Q128-parent/first-divergence.json.gz`: `27a1a553ae28872a423c7076423af9baf44c7af0251fcd24c42649761b290597`.
- Worker exit `1`; supervisor exit `1`; H0 holder restored with
  `--timeout 180`: sole verified PID `3735258`, start ticks `2056747601`,
  receipt heartbeat `0 -> 63080` and subsequent read `133976`.

The compressed witness stays on n164 and contains the stopped parent's
partial tape and the sealed reference receipt for that case. The standalone
Q128 frozen90 measurement was not altered.
