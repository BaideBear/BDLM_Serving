# Ordered MASK, right-edge prefix, frozen 90

**2026-11-30: `p` is searched only with early block opening disabled.**

| Stage | Independent variable | Arms | Fixed settings |
|---|---|---|---|
| P | Clean-prefix share `p` | 0, 1/8, 1/4, 3/8 | No successor, no OPEN grant. LLaDA Q4/8/16, Gemma Q32/64/128. No search of sampling thresholds or optional close behavior. |
| OPEN32 | Early opening | S: do not open; L: tail-open | Same frozen `p` rule, scorer, seeds, 90 IDs and native sampling. Compare L to S directly. |
| Attribution | Timing of the extra 32 | D: use the same grant only at the ordinary boundary | Compare L to D in addition to, not in place of, S. No E/eager arm. |

Tail means the preceding ordinary forward ended with `0 < unresolved <=
floor(valid_span/4)`. A legal independent 32-row call may be granted once per
new physical block. Never require that the ordinary forward have 32 rows of
slack. All cross-block calls use a physical block-causal mask. The independent
call counts in F and Q. Regular calls after opening use only ordinary Q. At 2B,
evaluate both entire adjacent blocks, not a partial OPEN.

Do not multiply OPEN arms by the P grid. Reuse the frozen S arm only when its
policy, input IDs, scorer and accounting match exactly. A successful yes/no
comparison needs a complete paired 90; if a model cannot execute OPEN32
correctly, report that limitation rather than omitting the S results or using
an old gated profile as L.
