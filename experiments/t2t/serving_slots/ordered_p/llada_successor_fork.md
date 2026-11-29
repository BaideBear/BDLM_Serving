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

## What the parent actually wrote (90 tasks)

In 6,785 joint calls with at least one sampleable head MASK, the parent
made 13,770 first natural successor writes. The counts below describe a
row's first write while it was the successor and its later disposition;
they are **not** second predictions from a MASK.

| Row KV at first write | First writes | In final output | Same token, never revised | Revised then restored | Different final token | Outside final output |
|---|---:|---:|---:|---:|---:|---:|
| Cold | 4,823 | 3,670 | 3,576 | 8 | 86 | 1,153 |
| Resident | 8,947 | 8,668 | 8,060 | 33 | 575 | 279 |

Among delivered positions, 86/3,670 (2.34%) cold vs. 575/8,668 (6.63%)
resident ended with a different token. The 1,432 positions outside the
delivered span are not wrong answers. [Per-case counts, original30/new60
and source hashes](paired_results/llada-q64-successor-writes.json).

## Same-device one-write intervention (8 tasks; complete)

All eight chosen positions were measured again as MASK after at least one
head write had been paid; **all eight** kept the same top token and passed
`.85` again. Seven were resident, one cold. The four H800 controls exactly
reproduced their archived parent trajectories. Six of eight full output
sequences matched across arms despite removing the first write.

| Arm | Correct | Macro TPF | Decoder TE | Failed requests |
|---|---:|---:|---:|---:|
| Parent, immediate natural write | 8/8 | 4.794 | 6.72% | 0 |
| Defer exactly one natural write | 8/8 | 4.974 | 7.27% | 0 |

These are eight diagnostic pairs, not the frozen-90 operating point.
Case 2 alone saved 38 forwards (91 to 53); together the other seven used
three more forwards. Removing a write can change later trajectories even
when the row's next prediction agrees. This sample does not justify a
blanket second confirmation or a claim of faster decoding. Keep natural
successor writes. Removing the *below-threshold* second fallback remains a
separate 90-case result.

[Verified six-lane receipt](paired_results/llada-q64-successor-fork-pilot.json).
The source streams are on n164, under `ordered-mask-right-prefix-1130-v1`:
`llada-q64-successor-fork-h-v1` (H0/H4) and `llada-fork-a.OCkxrOLM`
(A0–A3). Both H holders were restored and A0–A3 were released.
