# LLaDA combined fixed-Q qualification

The tested request comes from `16322b64a74279ca23d281cde9683fe5c79ddd5b`.
`llada_combined_a.sh` accepts only A2 and A3 on `n1`; it checks UUIDs,
cooperative locks, and three idle samples before binding one device. A0/A1
are permanently revoked; all references to them below are archival. A2/A3 must individually finish
the small release in `llada-small-release90.a5oQMeIR` and be idle before recovery.
No holder is needed. Raw traces and stderr belong on n164. The Mac is a
transport endpoint, not a raw results store.

**Plan.** Each large tier uses frozen90, lane `index % 4`. At Q32 `fixed` vs
`combined` isolates paid EOS; two probes also run `paid`. At Q64 the four
arms (`fixed`, `paid`, `wb`, `combined`) provide both conditional single-factor
contrasts. Compare the same question, seed, card and scorer. A sampled dirty
row is already projected: count new sampler rows, actual edits, changed
delivered IDs, score flips and F/Q costs separately. Q4/Q8/Q16 each use two
historical-lane full-trajectory probes rather than rerunning the historical
90. Those historical 90 are never measured combined scores.

**Driver.** On a fresh authorized run, set `A800_SSH_SOCKET` to a verified
live master. Invoke `bash llada_combined_a.sh deploy`, `archive`, then
`snapshot STAGE ARCHIVE`. `relay STAGE ARCHIVE LANE [NUMBER_OF_COMPLETE_CASES]`
executes one lane, retaining all three transport statuses. Start relays
under a detached terminal; don't reuse an existing archive/lane directory.
Never infer a completed case from an `arm` record. A recovery replays the
entire unclosed case with the original arm order; retain the old attempt.

**2026-11-30 A0/A1 recovery.** Under n164
`/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1`,
the original archive is `llada-combined.HmQoyexi` and the continuation is
`llada-combined.ptNGgTLx`. Both original relays exited `255 255 0`.
A0 retained 7 closed cases, restarting Q64/index 8; A1 retained 9,
restarting Q64/index 13. Those prefixes were physically revalidated in
`A0/verified-prefix.json` and `A1/verified-prefix.json` in the new archive.
The partially written original arms are not used. The continuation only
changes runner slicing, registration and relay; not the request or its audit.

**Verification on n164.** Extract each `source.tgz` under its own `verify/`,
verify `source.sha256` relative to `verify/source`, and place the independent
`llada_combined_reduce.py` next to the archived worker modules. From the
original `verify/source`, with `$old` and `$new` absolute archive paths:

```sh
CUDA_VISIBLE_DEVICES= python3 -B -m experiments.t2t.serving_slots.ordered_p.llada_combined_reduce \
  "$old" --only-lane A0 --resume A0 "$new" 7
CUDA_VISIBLE_DEVICES= python3 -B -m experiments.t2t.serving_slots.ordered_p.llada_combined_reduce \
  "$old" --only-lane A1 --resume A1 "$new" 9
```

`--prefix-only` verifies interrupted evidence without crediting it as a
completed lane. A full lane needs a zero-status continuation, its complete
hash list, the same runtime fingerprint, and an exact original plan with no
overlap. A full-tier seal also needs the other two verified lanes. Report
macro TPF as mean per-case N/F, and decoder TE as pooled N/Q; keep original30
and new60 separate. The launch, prefix reports and CPU tests are not tier seals.

**Successor and cap evidence.** `llada_combined_eos_positive.json` rechecks
the original A1/Q64/index 1 complete case. It records head EOS at absolute
154, successor starting at 160, the actual head/tail payments on forward 24,
and both same-card arm receipts. `wb` still emits EOS: having no early-stop
rule is not the same as an output with no EOS. The separately registered
short diagnostic uses the identical A1 input, seed, Q64 and stack, changing
only the cap from 2048 to 64 (see `llada_combined_eos_witness.py`). Its two
same-card arms must both reach 64 non-MASK, non-EOS IDs with identical traces
and zero EOS settlement. Never include it in frozen90. Its raw n164 archive
is `llada-combined.rEUSKWcz`.

**Follow-on workers.** `llada_combined_handoff.sh A2|A3` waits for the matching
small lane's `complete` hash chain and verifies idle state before asking the
original guarded worker to run. The prior verified prefix lengths on A2/A3
are 3 and 1. The old cap-after and seal-after entry points are disabled.
The A1 cap diagnostic finished with a zero exit and is archived; do not rerun.
Only the twelve missing A0 groups (68,72,76,80,84,88 at Q32 and Q64) have a new
physical registration on n164 H4. No partial arm or score transfers from A0.

**Final mixed-device seal.** A2/A3 completed their original tails; H4 did not
take any A3 rows. Each large tier has 90 distinct indices: A0 17, A1 23,
A2 22, A3 22, H4 6. All arms of each case were measured on a single UUID.
The 186 closed groups include 180 large-tier measurements and six small-tier
equivalence probes. Do not report this as an all-A800 panel or the probes as
three new 90-case small-tier runs.

The n164 audit directory under the results root above is `llada-combined-audit.44haS2gZ`.
`panel.json` SHA-256: `5f9179ed23a62a1e68c742cd7a06cb8b9a9a735ca30db8ce362ad58a6f89d6ed`.
The cluster export `llada_combined_mixed_device_v1.json`, archived as the
[chart input](fixed_request_v1_results/llada-large-complete.json), has SHA-256
`5bfd9b2a6b80cd13a9b11ad4268973272f21661e8d48b83a3c708f4b963b38d4`.
`llada_combined_large_mechanism.json` is the byte-identical local copy of the
audit's `compact.json`; it separates triggered EOS from no-signal cases and
writeback exposure from actual edits. Neither compact file includes raw traces.
`llada-combined-move-H4.Eh3Bii1h` is the measured H4 source; `llada-combined-move-H4.EZ5oaPTG`
failed its directory fingerprint gate before any measured arm and supplies no results.
