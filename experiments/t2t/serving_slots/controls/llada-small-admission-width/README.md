# LLaDA Live: width on first successor admission

## Rolling Q8: complete frozen90 comparison

All arms use the same 90 prompts, seeds, generation cap and scorer. The column
labels describe first-opening width; the regular offer stays at 8. Only strict
Live and capped IBS have a hard limit of 8. The other two sample eligible
newly projected rows immediately, with real writes billed on subsequent calls.

| Method | Correct (original 30 + new 60) | Macro TPF | Pooled TE | N | F | History Q | Mean / peak Q | Rows above offer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Capped Optimus IBS | 72 (25 + 47) | 2.364 | 29.36% | 42,667 | 19,692 | 145,324 | 7.38 / 8 | 0 |
| Strict Live | 72 (24 + 48) | 2.300 | 29.94% | 45,996 | 22,684 | 153,616 | 6.77 / 8 | 0 |
| Opening 16 | 71 (25 + 46) | 2.434 | 28.60% | 46,657 | 22,521 | 163,133 | 7.24 / 16 | 11,674 |
| Opening 32 | 71 (24 + 47) | 2.868 | 27.39% | 43,932 | 18,133 | 160,393 | 8.85 / 32 | 32,913 |

![Q8 opening width with a capped IBS reference](q8-opening-widths.png)

Opening 16 gained four scores and lost five against strict. Opening 32 vs
16 held total accuracy but rescued four cases and lost four different cases;
it used 4,388 fewer forwards, 2,740 fewer Q and produced 2,725 fewer output
tokens. Opening wider can *reduce total Q* on a changed trajectory, despite
its larger instantaneous budget and lower pooled token efficiency. Neither
oversized arm is a win against IBS at the same physical limit. Strict ties
IBS on accuracy but trails it on TPF. Do not freeze an arm on these results.

For opening 16 the 163,133 measured Q are 48,078 mandatory writebacks,
23,354 first-opening MASK rows, 75,895 other MASK rows and 15,806 other
decoded rows. The 1,460 builds include clipped final blocks; `1460*16`
would overcount by six. Strict and full were on A1; opening 16 was
sharded over A2/A0/A3. Outputs were independently reconstructed and
rescored. Each opening-16 arm matched the archived opening-32 tape until
the first widened call on identical inputs. This is not a claim that any
two boards or software stacks are generally bit-identical.

Reproduce from the repo root with `python -m tools.llada_q8_width_comparison
STRICT HALF --plot FIGURE`, where [STRICT](q8-opening8-90.json) and
[HALF](q8-opening16-90.json) are the compact bills here. The tool reads the
[full-opening arm](../fixed-request-comparison/llada-full-admission-q8-frozen90.json)
and frozen IBS reference and emits every split and paired change. Original
sources are under `n164:/data1/project_data/gx-erqw-20261123/results/`:
`llada21-live-strict-fixed90-q8-a1` (6), `llada-q8-strict-a1-complement-84-v1`
(84; both pipeline stages exited 0), and `llada-q8-2q-a800-half-frozen90`
(three disjoint groups of 30). The first six have a final worker seal but no
launcher exit file. `tools/llada_strict_fixed90_stage.py` and
`tools/llada_q8_half_audit.py` audit raw records on n164.

## Earlier same-H4 six-case screen

H4 only, six frozen indices 7/13/25/33/55/71 (three original, three added).
Two fixed rolling offers, three arms per offer, all 36 fresh and scored on
H4. No other GPU, no 90-case extension. The rule truncates the contiguous
new successor rows to min(valid,32,2q) on the first physical visit, samples
those measured rows, and leaves the subsequent planner untouched. It does
not limit fully charged mandatory work in other rows. No exact previous
pair was found on this Live controller; H0 Q64 Flow first16 and strict
capped IBS Q8 tail overlap have different parent algorithms.

| q | Arm | Correct | N | F | Decoder Q | Peak | Macro TPF | Pooled TE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | strict | 6/6 | 1353 | 897 | 3380 | 4 | 1.5425 | 40.03% |
| 4 | full | 6/6 | 1412 | 787 | 4254 | 32 | 1.9354 | 33.19% |
| 4 | 2q | 5/6 | 1340 | 836 | 3326 | 8 | 1.6351 | 40.29% |
| 8 | strict | 6/6 | 1344 | 585 | 3995 | 8 | 2.3394 | 33.64% |
| 8 | full | 6/6 | 1310 | 475 | 4191 | 32 | 3.0879 | 31.26% |
| 8 | 2q | 6/6 | 1387 | 547 | 4020 | 16 | 2.7117 | 34.50% |

Compared with full, 2q reduced total Q at both offers but increased F and
reduced macro TPF. Q4 lost #7 (no rescues); Q8 had no correctness flips.
Q8 sits between strict and full on mean TPF, but costs 25 more rows than
strict on the six and is not hard-Q8. No recommendation to replace full
or claim preserved population accuracy from six cases.

All 12 triplets had the first divergence on admission, on matching
parent-selected rows and common input tokens after identical observed
history. Strict/full/2q widths at #7: 4/32/8 at Q4 tick 20; 8/32/16 at
Q8 tick 15. Q8 #7 alone shows why the first-call difference is not a
request-level saving: 600 to 651 total Q, 72 to 89 F. The independent
audit checked actual decoder rows in all 20 layers, debt payments,
write identities, IDs reconstructed from writes, empty terminal debt
and the per-request seal. TPF excludes actual prefill; TE pools final
nonspecial N over measured history-reading decoder Q (no encoder).

Frozen historical inputs match. Historical exact final IDs vs fresh H4:
Q4 strict 1/6, full 1/6; Q8 strict 0/6, full 2/6. The historical arms
are descriptive references, not substitutable for the same-H4 causal
pair. Their paths and bills are included with each row in `compact.json`.

Source and raw tapes:
`n164:/data1/project_data/gx-erqw-20261123/results/llada-live-first-2q-h4-six-v1/`;
one `q{4,8}-{ix:02}-{strict,full,limit}.ndjson` per request. The
`registration.json`, `source.sha256`, `complete.json`, `handoff.ndjson`,
`worker.ndjson`, compact report and code are in the same directory.
The `.preparation-only` sibling did not touch the holder and is not a
result source. Guard 3831652 and worker 3832239 exited; sole returned
H4 holder 3866431, start ticks 2043341829.
