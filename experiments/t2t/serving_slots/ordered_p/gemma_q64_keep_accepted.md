# Gemma Q64: retain accepted IDs on native revocation

## Decision and frozen gate

Use the same H0 fused Q64 executor as the ordered payment study. Borrow only
Optimus IBS's monotone acceptance property. In an ordinary warm sampling
call, when a row that was already accepted is rejected by the native
entropy decision, keep its previous accepted bit and token ID. Keep all
native random draws, MASK admissions, accepted-to-accepted edits, scores
and self-conditioning updates. No rejected unresolved token is retained
or deferred. Every prior dirty row must still be physically projected in
the next call. A retained row creates no new write because its ID and
acceptance did not change. Q64, ordered MASK seats, right-edge p=1/4,
thresholds, first visits, opening, closing and output verification stay stock.

Historical stock capped IBS: 90 cases, 81 correct, TPF 11.050, 3,498 total
F, 196,051 decoder Q. A read-only trace reconstruction found all previous
MASK-pass-written addresses physically selected on the next call, but
26,286 clean resolved rows at or to the right of the first unresolved
row across 1,086 calls; stock IBS is not a right-edge-only prefix parent.
The prior IBS singleton treatment's only quality rescues came from its
outcome-enriched pilot, not its independent 84. IBS right-edge slack refresh
at Q64 had no quality gain, and the Q64 paid-agreement experiment lost six
correct answers. None qualifies for reuse here. The selected change is
different from removing accepted dirty rows from sampling: those rows
still take part in native sampling and can be edited.

Pairs alternate order, starting at fixed frozen indices 0, 10, 20, 30, 50,
70. Each freshly run control must reproduce the same physical H0's sealed
per-request input, ID, trajectory, encoder and physical work receipts.
Fail on any accounting, output, or first-fork parity violation. Extend to 90
only if at least two gate cases actually override native revocation, no
gate case loses correctness, macro TPF does not decline, and both F and
decoder Q decrease, overall and on ordinary calls. Count the six once.
For retention also require no correctness decline in either cohort, lower
real work on all four counters, and at least +0.30 TPF vs matched H0 stock.
Do not call this close to capped IBS unless TPF reaches 95% of the historical
IBS reference (10.498). H0 only; lock and verify the sole holder before
handoff and require advancing heartbeat after restoration with timeout 180.

## H0 result: stopped at the six-pair gate

Four requests triggered the factor, with eight revocations overridden.
The controls matched their sealed H0 per-case receipts and the first
forks passed same-work and sampler RNG checks. Score stayed 5/6 (original
anchors 3/3; added anchors 2/3). Ordinary F and decoder Q decreased,
but macro TPF fell from 9.5866 to 9.5523. The added-cohort anchors supplied
the aggregate work reduction; the original anchors' work increased.
Do not run the remaining 84 or recommend the factor from these six.
The capped IBS number above is historical, not a matched H0 arm.

The worker exited 0 and the lane verifier sealed the six-pair gate.
`gpu-hold start 0 --timeout 180` returned running PID 2795353. The early
restore check failed (`launcher.exit=70`; startup status shows heartbeat
iteration 0). A separate two-snapshot read-only check then established
that the same PID was sole on H0 and its heartbeat advanced from 354856
to 433672. Preserve both facts and the original exit. See the
[compact readout](gemma_q64_keep_accepted_h0_compact.json) for the run
handle, physical bills and source/receipt hashes.

## Deployed snapshot

Snapshot ID: `gemma_q64_keep_accepted.IOn0bp2B`, under
`/data1/project_data/gx-erqw-20261123/results` on n164. The deployed
`source.sha256` has SHA-256
`58d40a6f959ce054802a0b60761e1ef53bf3c950f5b2f16dc56f5efb0c2ec6c7`;
all seven entries were verified read-only from `source/`. The compact
receipt pins the individual files and the inherited runtime manifest.

- `source/gemma_ordinary_factor_audit_base.py` is byte-identical to the
  checked-in `gemma_q32_closing_run.py` in this directory. The alias was
  used for module resolution, not to change the executor.
- `gemma_q32_closing_archive.py` and `gemma_q32_closing_factor.py` match
  the sealed sibling `gemma_q32_closing_h.IkLHcgvf/source/` byte for byte.
- The local factor `.py`, runner and launcher match the deployment.
  The deployed `.md` was the prelaunch note; this file also contains the
  readout, so use the remote manifest to identify the exact old note.

The six tested requests are three original and three added anchors;
the other 84 were not run. This is a gate result, not a frozen90
accuracy or TPF estimate. The earlier out-of-protocol tile run is excluded.

## IBS fast-path follow-up: no eligible arm

The historical capped IBS point is a target, not a lawful drop-in H0
control: its ordinary calls can project clean resolved rows beyond the
contiguous prefix. The closest published candidates do not clear the
screen for a new ordinary-round intervention:

- [Singleton prefix admission](../controls/frontier-window/README.md#gemma-q64-move-a-single-admission-to-the-unresolved-prefix):
  independent 84 stayed 73/84 (TPF 12.584 to 12.666, F 2,692 to 2,654);
  both rescues were in the outcome-enriched pilot. Its parent also has a
  paid-EOS check. Do not treat it as a quality gain over stock IBS.
- [Q64 right-edge prefix bridge](../controls/gemma-factors/ibs-prefix-bridge/README.md#independent-runner-check-on-n164-h0):
  the six H0 pairs kept output and F, with more Q.
- [Two paid votes](../controls/paid-agreement/README.md#q64-with-stock-ibs-closing-frozen-90):
  the closest stock-IBS intervention with higher TPF lost six net correct
  answers (83 to 77), with more total F and Q. Restricting to the native
  span saved only three Q against unrestricted voting on six cases;
  neither variant warrants repeating.
- [Neighbor seat](../controls/gemma-factors/ibs-q64-neighbor-seat/README.md):
  zero eligible exchanges on the paid IBS tapes; this was not a treatment
  run. Paid EOS is already measured and changes stopping, not ordinary
  sampling.

No new treatment was registered or launched. Any next intervention must
first isolate ordinary work on a compliant same-card parent; neither
moving a MASK seat nor reinterpreting the passive observation as saved
KV meets that requirement.
