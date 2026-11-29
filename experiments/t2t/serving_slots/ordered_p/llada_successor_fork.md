# Are high-confidence successor writes unstable?

This is a mechanism check at LLaDA Q64, not a search of `p`, confidence,
OPEN signals, or budget paths. The 90-case `p` and OPEN matrix is unchanged.
The same-H800 `single` parent suppresses the successor's below-threshold
fallback while the head still has sampleable MASKs. It does not suppress
natural successor writes.

**One intervention.** On the first forward on which both the head has a
sampleable MASK and the successor naturally accepts a MASK above `.85`,
pick the leftmost such successor row. Run the parent on the same GPU, then
compare it to a request where *only that one write* is withheld once. Arm
order alternates with index parity. Next time the row is actually sampled,
record its input ID, proposal, confidence, head identity and paid head
writes. Continue both arms with the original algorithm through EOS/cap or
registered nonconvergence. No forced second confirmation or extra verification
is added. The other writes, including T2T, keep their original rules.

**Panel.** Indices 0–3 and 30–33 are fixed in advance; each arm on each item
uses the same card, prompt IDs, seed and model. H0/H4 each run two items
and must reproduce the complete archived `single` trajectory on that GPU.
A0–A3 each run one independent pair; their parents are not historical H800
reproductions. No replacement of ineligible or failed cases. All six lanes
run the original physical causality/row qualification before scoring.

**Interpretation.** Separate four outcomes: never triggered, not measured
again, same proposal (with/without passing `.85`), different proposal.
A post-write T2T or a token past EOS is not a counterfactual second MASK
vote. Report quality and work as pilot diagnostics only. If proposals remain
stable, this pilot does not justify delaying *every* natural write or
starting a second-vote 90-case sweep. If there are flips, examine actual
head payment and denominators before choosing a broader preregistered test.
Eight positions cannot estimate stability across every successor row, and
the frozen 90-task panel is not an independent validation set.
