# Require a half-block contiguous head prefix before speculative opening?

**Decision: do not adopt or expand this gate.** The same opening restriction
cost forwards in both six-request screens. It saved decoder rows on Gemma,
not on LLaDA. This tests a veto on speculative opening, not the value of
overlap itself or the value of keeping prefix KV.

When the parent's existing rule would open an optional successor, require
that the leftmost `ceil(valid_head_rows / 2)` generated rows are already
accepted. Keep the parent's ordinary sampling, mandatory sequential
promotion, resident successors and block attention mask. A later unresolved
or changed row still follows the parent's rules. LLaDA tested compact
Flow W2 on H0; Gemma tested strict Live on A0. Each comparison is to
its own parent on the same card. They are not comparisons between cards.

| Model / fixed cap | Correct | Macro TPF | Pooled token efficiency | Final N | Generation F | History-reading decoder Q |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1 Q64: compact Flow W2 | 6/6 | 11.937 | 21.94% | 1,306 | 121 | 5,952 |
| LLaDA 2.1 Q64: add gate | 6/6 | 11.765 | 21.84% | 1,307 | 125 | 5,984 |
| DiffusionGemma Q512: strict Live | 6/6 | 23.014 | 6.56% | 1,360 | 67 | 20,736 |
| DiffusionGemma Q512: add gate | 6/6 | 22.649 | 7.59% | 1,360 | 72 | 17,920 |

The same six indices (7, 13, 25, 33, 55, 71) were evaluated in all four rows;
there are not 24 distinct tasks. In LLaDA four requests hit the gate. On #25
it saved 32 Q without changing output IDs or F. On #7 and #55 it cost two
F each, and both changed output IDs. In Gemma only #33 and #55 hit the gate.
The latter already had 144/256 accepted rows but an uninterrupted prefix of
only 5. Waiting suppressed its speculative opening, changed its output, and
cost five F (26 to 31). All six scores stayed the same; this is not evidence
of equivalent quality on frozen90. The difference between fraction accepted
and contiguous fraction accepted matters operationally.

[Per-request costs and receipt hashes](comparison.json) ·
[Shared gate](../../../../../bdlm_serving/methods/t2t/close_overlap.py).
On n164, run `python3 audit.py "$R/results/llada-flow-prefix-open-half-h0-six-v1" "$R/results/gemma-q512-a0-prefix-open.CRdAqIeb"`.
The audit checks the raw trace digests for all 30 arms (including six
LLaDA observer runs), reconciles N/F/Q with the producer receipts, and
recomputes macro TPF and pooled TE. It does not rerun the model or grader.
