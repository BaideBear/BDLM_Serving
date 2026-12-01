# LLaDA 2.1 Q32: strong Flow W1 and early OPEN32

Frozen on A3 (`n1`) on November 30, 2026. Protocol:
`llada-b32-strong-stock-w1-tail-only-v1`. All 90 formal indices `0..89`
passed the receipt audit. The result is a qualified negative for this L
policy: retain strong S. This is a standalone full-block comparison, not
a fourth small-budget prefix-share point or a two-block dense point.

## Contract

| Arm | Physical schedule and attribution |
| --- | --- |
| S | The measured stock Flow W1 parent (`.45` mask threshold, `.50` edit threshold, post16). No ordinary forward loses any of its 32 rows. Preserve the stock normal first forward at block boundaries. |
| D | Label the existing stock dense first forward at a legal cold full-block boundary as boundary OPEN. Its physical rows, mask, samples, and bill are identical to S. This is a timing/attribution control, not an extra forward. |
| L | Signal after an ordinary head round with a positive unresolved count at most one quarter of the valid rows. On the next head round, an independent full `OPEN32` immediately samples the cold successor using the legal visible keys, excluding the preceding round's dirty head columns. The current head still gets its full stock projection. |

An early successor must be a full 32-row interval wholly inside the generation
range. A partial prompt head can signal using its valid generation rows as the
denominator, but cannot turn a partial successor into a legal OPEN. Otherwise
the stock sequential single-block path handles the head, including ragged
intervals; physical padding is paid separately in the accounting with no
residual OPEN. L's missed-tail boundary remains `ordinary`, not a D
replacement, and is not a v5 D-fallback result.

Promotion transfers sampler state, never speculative KV: the successor's first
stock head projection writes authoritative KV. The early forward is billed
even when EOS prevents promotion. Every formal case gates stock and S against
the original strong-parent receipt before L/D. The meter checks actual QKV
width and the mask passed to SDPA on all 20 layers, preserves prompt tokens,
and checks S/L equality through the first still-live parent after exposure.

## Verified result

| Arm | Correct | Decoder F | Decoder Q | Macro TPF | Pooled TE |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 79/90 | 7,208 | 230,656 | 7.176 | 17.70% |
| L | 72/90 | 8,291 | 265,312 | 6.202 | 14.74% |
| D | 79/90 | 7,208 | 230,656 | 7.176 | 17.70% |

Macro TPF is mean per-request delivered non-special tokens per generation
forward. Pooled TE is total delivered non-special tokens divided by total
physical decoder Q. Neither is wall time.

- L rescued index `23` and lost `22, 25, 27, 66, 78, 83, 86, 88`.
  Original 30: S/L `26/24`; additional 60: `53/48`. L added 1,083 F
  (729 early plus 354 ordinary) and 15.0% decoder Q.
- L exposed 85 cases: 729 paid OPENs, 727 promotions, 2 paid discards
  (64 Q). Its no-early-open boundary visits were 495 full and 4 partial.
  D relabeled 1,270 paid stock calls, with **zero incremental cost**.
- The separate real qualification on `#1` exercised an OPEN that sampled and
  promoted, plus a dirty-KV value perturbation with unchanged OPEN logits and
  trajectory. Its missed tail at position `128` uses the ordinary boundary.
  `#71` was terminal-only in the earlier diagnosis and remained in frozen90:
  the formal L receipt records a signal after round 7 (`5/32` unresolved)
  and a paid OPEN at round 8 that was discarded without promotion.
  S/D paid `9 F / 288 Q`; L paid `10 F / 320 Q`.

## Code and evidence

- [State machine and parity gates](llada_bridge32.py)
- [Pinned W1 integration and physical mask/bill checks](llada_bridge32_cuda.py)
- [Preflight, qualification, and formal runner](llada_bridge32_run.py)
- [CPU-only archive verifier](llada_bridge32_seal.py)
- [The sole repository compact result for the combined figure](paired_results/llada21-bridge-b.json)

Compact seal SHA-256:
`feaa1fb8f56812d49d5aac7f7de39725d1830239c4533e272c6689932d84e011`.
Qualified runtime source identity:
`0d90b77e12191044a85906fd089c24eab93320f9e3309deac05b7dc2bdead4b2`.
The measured A3 modules are pinned; the archive verifier is separate from
the runtime. The preflight anchors the original
`llada-q32-stock-flow-w1-mask-a1a3-grid90-v1` registration, both raw
parent streams, the pinned Flow sources, and the frozen samples.

Raw receipts, the `exit` file (`0 0`), and the source snapshot are on n164.
Read-only verification on n164, with no CUDA and no new result file:

```sh
cd /data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/llada-bridge32-qual-A3-idx01
python3 -B llada_bridge32_seal.py "$PWD"
```

Expect `status: complete`, `verified_count: 90`, and `missing: []`.
The earlier `#71` diagnosis and source snapshot are in the sibling
`llada-bridge32-qual-A3` archive.

Run the state-machine and CPU fixture tests from the repository root.
The fixture needs CPU PyTorch, Transformers, and the same hash-pinned
FlowBlock sources. Use `LLADA_BRIDGE32_TEST_UPSTREAM` to point at that
directory when the submodule is not present.

```sh
python3 -B -m pytest -q -p no:cacheprovider \
  tests/test_llada_bridge32.py tests/test_llada_bridge32_cpu.py
```
