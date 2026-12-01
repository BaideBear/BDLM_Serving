# LLaDA v5 Q=B=32

Protocol: `llada21-tail-open32-v5-b32-p1of8`. This is the `.85/.50`, fixed
`p=1/8` continuation of the small-budget ordered-MASK, right-edge-prefix
comparison. It is **not** the separate `.45/.50/post16` Flow W1 bridge.
There is no new prefix search and no change to the frozen Q4/Q8/Q16 source.

## Reuse decision

`llada-single-ordinary-q32q64-h0h4-frozen90-v1` has complete Q32 receipts,
but its lane registrations use `.45/.50` and `prefix=0`. `actual.law=[1,8]`
in an individual record is not its registered planner profile. Those
receipts are not the S baseline here. `ordered-open32-paired-h-v1` has
tagged OPEN evidence for small offers, not a Q=B frozen90 pair. Its Q8
registration pins the unchanged v5 source, weights, scorer, and software
stack used by this extension; no old result is substituted for a B-arm.

## Execution and gates

- `ordinary_call` at `q>=b` takes the native dense sampling branch when the
  admitted valid span fits. This includes a short prompt/end span and
  produces no optional prefix seats. Pure debt drains only pay their rows
  and do not sample. The independent S parent runs this dense planner
  through `LLaDAOrdinaryRequest`; each case checks rows, samples, physical
  widths, optional prefix, dirty debt, actual token writes, retirement,
  visibility, output, score and RNG before running L.
- The existing v5 controller signals from the preceding ordinary round
  and uses one independently charged B-row target OPEN, sampling those
  logits on that same call. The target has to be a cold, complete aligned
  block. Later ordinary successor work can use only leftover budget after
  the registered head plan. EOF discards are charged including speculative
  rows in any residual calls.
- A v5 boundary OPEN on L is a tag on the normal dense first forward, not
  a tail exposure. The wrapper checks the exact ordinary head rows and
  sample set during the call, and the pair gate removes only the label when
  comparing the common pre-tail trajectory. A short boundary stays
  ordinary; there is no primary D arm here.
- CUDA qualification requires the inherited mixed-shape gate and the
  full-width OPEN gate: a KV perturbation at a blocked dirty column must
  leave logits bit-identical, perturbing a permitted parent value must
  affect the result, and a rightward successor token must affect its own
  block without affecting the subsequent head read. A real frozen case
  must also execute, sample, and promote a paid tail OPEN before the formal
  stream can start.

## A1 receipts

The accepted launch is on A1 (`n1`, worker `2352736`). Failed diagnostic
attempts are kept in separate directories and contributed no formal rows.
The qualification is independent of the formal cohort: `#1` passed, with
one actual sampled and promoted L tail OPEN.

Read-only verification on n164:

```sh
run=/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/llada-v5-b32-A1-r3.rGG52I
cd "$run/source"
python3 -B -m experiments.t2t.serving_slots.ordered_p.llada_v5_b32_seal "$run"
```

Only terminal `complete`, verified cases `0..89`, and worker/relay `0 0`
permit a formal seal. A partial stream is not a benchmark point.

## Sealed result

Both arms completed the same 90 tasks, with no failed requests.

| Arm | Correct (original 30 + new 60) | Macro TPF | Delivered / selected decoder Q |
|---|---:|---:|---:|
| No early OPEN (S) | 76 (26 + 50) | 5.106 | 43,391 / 333,050 = 13.03% |
| Tail OPEN (L) | 67 (23 + 44) | 4.671 | 41,974 / 394,360 = 10.64% |

Early OPEN occurred on 87 tasks. Of 929 early openings, 927 successors
became the head and 2 were discarded. L rescued 3 previously incorrect
answers but lost 12 that S got right. Promotion alone is therefore not
a useful success criterion for this intervention. The comparison holds
the sampler fixed; it does not measure the effect of a threshold change.
[Sealed results and paired IDs](paired_results/llada21-v5-b32.json)
(SHA-256 `bfa2bd0138b404d17ba4d9be8400c7ba26c97c166ac772a36adda6c745ebc657`).
