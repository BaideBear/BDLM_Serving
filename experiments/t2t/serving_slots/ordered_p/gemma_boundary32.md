# Gemma Q32 boundary-only D

Protocol: `gemma-q32-p1of4-boundary-only-v1`. This is an attribution
control for the frozen sparse verified-EOS S/L pair, not an at-B native
baseline and not a test of pre-commit early opening.

## Equivalence argument

1. Only a nonterminal, fully verified head commit authorizes D. The stock
   commit publishes the sealed head, encodes its 256 IDs into the prefix
   cache, increments the ordinal, and starts the new head. Prompt prefill,
   verified EOS (including an early verify exit), and the output cap do not
   authorize D. The grant is consumed once, on the next tick.
2. With no tentative successor, the new head has fresh rows and sampler,
   no accepted or dirty rows, no self-conditioning, no generated K/V,
   and cursor zero. Its encoder epoch is `origin + 256 * ordinal`.
   The pinned stock planner sees all 256 rows as cold, no debt or eligible
   prefix, and offer 32. The cold branch therefore selects and samples
   the first 32 absolute positions in ascending order. The share `1/4`
   does not participate in this call. Boundary OPEN32 independently
   specifies precisely those same 32 rows, samples all of them, and
   supplies an empty optional prefix.
3. On this sparse call the disabled stock factor and verified-EOS shim
   delegate without a change. D invokes the same `FixedFamilyRequest._apply`
   used by the paid early OPEN32, but on the already-created live head
   after the encoder commit. The two enter the same projection with the
   same current encoder cache, empty generated bank, positions and initial
   IDs, and no self-conditioning. The same sampler object consumes the
   same 32 logits in the same order, once, with the same private generator.
   The same row transaction records acceptance, self-conditioning, debt,
   residency, clocks and K/V. Both advance the stock tick once and use
   its ordinary post-call bookkeeping. D's label is kept outside that
   state. All later calls use stock behavior until the next genuine
   commit, so the argument repeats at each boundary.

Consequently a boundary OPEN32 **replaces** this paid first ordinary
forward; it does not insert a second forward or resample the 32 rows.
It has one decoder F and 32 decoder Q, all already charged in S.
This does not apply to L: L opens a separate tentative canvas before
the parent is committed, and its promotion can require rebuilding K/V.

## Evidence scope

The read-only archive audit checks the sealed A2 S/L stream SHA and every
stock S trace/output hash, then validates the ordinary first call after
every continuing encoder commit. The existing S90 has 55 exposed requests
and 79 such calls (2,528 selected decoder rows), already in its totals.
Reusing this panel creates zero new formal D90 observations.

The separate A2 gate compares both complete trajectories with the archived
S identity and compares recorded S/D outputs and bills. For each real
boundary, it also compares full logits bitwise by digest; all 30 masks and
generated K/V writes; encoder K/V; before/after token, sampler, RNG, row,
and KV state. The stock observer independently checks the physical
forward and all 85 projection sites. The gate is a qualification, not a
new accuracy report.

### A2 gate passed

The same preselected indices `0, 13, 14, 20, 76` completed. Indices
`0, 13, 14` exercised `1, 1, 2` real boundaries respectively. The two
HumanEval cases, `20` and `76`, ran the original scorer and terminated
at verified EOS with no boundary grant. All five S trajectories matched
the archived references, and all five D trajectories matched their
re-run S arms. Worker and relay both exited zero; A2 was idle afterward.

The earlier attempt `gemma-boundary32-A2.gNSTWY3e` did not qualify:
the frozen scorer's `bwrap` could not bind a temporary directory below
the newly mounted `/dev`. The passed attempt used a private per-run
`/run` tmpfs directory for `TMPDIR`; the scorer, `bwrap` options, and
permissions were unchanged. No case was skipped or replaced.

The n164 receipt is
`/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-boundary32-A2.LcKMAsUX/seal.json`
(SHA-256 `7f1b53b448dfe134f057c2659521021dc161c1dbdb8031be40359c786a06e49b`).
The archived S panel is still **83/90**, macro TPF **4.846**, decoder
TE **15.53%**. D adds **0 F and 0 decoder Q** by equivalence; there is
no separately measured D90 point.
