# Confirming a repeated proposal in a resident successor

## Fixed Q64: the six-case gain mostly disappears on the other 84

All 90 requests are complete. The six screening requests are included **once**;
the remaining 84 were generated on H4 from their frozen prompts. Accuracy and
macro TPF rise slightly over the strict parent, but Flow W2 still leads on
all three metrics. This change does not qualify as the fixed-budget algorithm.

| LLaDA 2.1 on frozen90 | Correct (original 30 + new 60) | Macro TPF | Pooled token efficiency | Final N | Generation F | History-reading Q | Mean / peak Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strict parent | 68 (21 + 47) | 7.636 | 10.01% | 43,249 | 9,629 | 431,951 | 44.86 / 64 |
| Also confirm in resident successor | 71 (24 + 47) | 7.750 | 10.03% | 44,150 | 9,736 | 440,076 | 45.20 / 64 |
| FlowBlock W2 reference | 74 (23 + 51) | 10.006 | 11.61% | 41,553 | 5,594 | 358,016 | 64.00 / 64 |

The six requests suggested 40 fewer forwards; the other 84 actually used
**147 more** (9,361 to 9,508), scored 63 to 65, and moved only from 7.644 to
7.658 macro TPF and from 9.918% to 9.899% token efficiency. All three net
rescues on the full set came from the original 30; on the new 60, #55 improved
and #68 regressed. A separate H0 run reproduced the six strict and treatment
N/F/Q/quality results; this was a reproducibility check, not six new tasks.
Flow is an external same-ID reference, not a single-factor paired intervention.

This is not a zero-exposure result: 74/90 requests visited the changed
condition. Across 654 forwards, 2,059 extra writes were made and all 2,059
were read back as changed inputs on the next forward. Of those rows, 78
underwent a native edit on that payment. The full request-level F and Q
increased; confirming a token earlier does not necessarily finish its block
earlier. All 20 decoder layers agree on projected widths; no call exceeded 64.

[All splits, gains/losses, payment checks and per-request counts](q64-frozen90.json).
Rebuild with `tools/llada_successor_vote_screen.py --frozen90 RECEIPT_ROOT`,
using `n164:/data1/project_data/gx-erqw-20261123/results/llada21-q64-successor-vote-h4-fixed90-v1`.

## Original screen

On six prespecified requests, extending the current block's confirmation rule
to the next block improves all three metrics against its strict parent. It does
**not** beat Flow W2 on these same requests. This is a screen for a full
fixed-offer evaluation, not a frozen algorithm.

| LLaDA 2.1, fixed Q64 | Correct / 6 | Macro TPF | Token efficiency | Final tokens | Generation forwards | Decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| Strict parent | 5 | 7.516 | 13.32% | 1,592 | 268 | 11,953 |
| Also confirm in resident successor | 6 | 9.035 | 15.65% | 1,596 | 228 | 10,201 |
| FlowBlock W2, same six IDs | 6 | 11.249 | 15.88% | 1,250 | 123 | 7,872 |

**What changed.** Native acceptances are unchanged. A successor MASK position
that native sampling did not decode can additionally accept a token if two
consecutive sampling calls already projected that position, both proposed
the same non-MASK token with probability greater than 0.5, and the existing
rules did not accept it on either call. The successor must already be fully
resident at the start of both calls. A drain, skipped visit, or change of head
invalidates the corresponding previous observation. The extension does not
select extra Q, predict missing logits, bypass KV writeback, or change T2T.
The rolling offer is also a hard per-call cap in both experimental arms.

**Interpretation.** The paired H4 experiment alternated run order and reset
each request to its registered seed. Five of six requests improved in TPF;
index 55 changed from wrong to correct. The sixth had no eligible event in the
strict replay. Compared with the parent, the candidate produced four more
final tokens in 40 fewer forwards using 1,752 fewer decoder rows. Flow W2 is a
measured same-ID reference; its shorter completions are one reason to report
actual N, F and Q as well as the ratios. No statistical or cross-model claim
follows from these six.

[Per-request counts and registration](q64-six.json) ·
[Reproduce the export](../../../../../tools/llada_successor_vote_screen.py) ·
[Full90 results for the previous algorithm](../fixed-request-comparison/full-admission.md).
Raw tapes and the registered H4 intervention are under
`n164:/data1/project_data/gx-erqw-20261123/results/llada21-q64-successor-vote-h4-six-v1`.
