# Confirming a repeated proposal in a resident successor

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
