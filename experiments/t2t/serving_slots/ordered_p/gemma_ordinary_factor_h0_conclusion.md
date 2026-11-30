# Ordered Q64 H0: terminal outcome

**Worker complete; original launcher acceptance failed.** All 90 passive
observer/control pairs matched on H0, including the original 30. The
independent n164 reducer checked staged source bytes, the physical-code
manifest and historical fused receipt, frozen registration, all 90 pair
records, the completion digest and independent cohort totals. The exact
terminal evidence is pinned in `gemma_ordinary_factor_h0_result.json`
(SHA-256 `627d6738ed478a11cb0046cb66c2f429797c9ead474ebee54456f31fce7cab30`).
No raw stream was copied or published. The rejected tile run is excluded.

`worker.exit=0`, `launcher.exit=70`. After the worker completed, the legacy
guard invoked `verify-lane`, which the diagnostic runner did not implement;
`verified.ndjson` is empty. The EXIT trap then attempted holder start, which
reported GPU readiness timeout, sent TERM and set the final exit to 70. Its
subsequent instantaneous status/compute check saw PID `2434423` and wrote
`holder-verified.json`, but an independent read-only recheck found that PID
stopped, no running project holder, and no compute PID on H0. The trap
receipt is not proof of durable restoration. No holder or diagnostic was
restarted during this audit, and no remote evidence was altered.

The original `final` reducer still rejects the nonzero launcher exit. To
reproduce this **worker-complete, launcher-failed** receipt, use the exact
stage and read-only command from `gemma_ordinary_factor_stage.md` with
`h0-worker-complete` in place of `qualification`. This mode is pinned to the
single stage and its original evidence hashes; it does not change acceptance
for any run.

## Frozen90 result, not a new algorithm

| Execution | Correct | Macro TPF | Pooled decoder TE | Total F | Decoder Q |
|---|---:|---:|---:|---:|---:|
| H0 stock and observer, exact parity on all 90 | 81/90 | 8.121 | 13.504% | 4,122 | 243,490 |
| Historical A2 ordered Q64 close-off | 85/90 | 8.068 | 13.482% | 4,228 | 247,314 |
| Historical A2 ordered Q64 fused close-on | 85/90 | 8.210 | 13.524% | 4,252 | 251,435 |
| Historical capped IBS Q64 | 81/90 | 11.050 | 17.651% | 3,498 | 196,051 |

H0 correctness was 29/30 original and 52/60 added; 89 requests ended at EOS
and one at cap. The historical rows are references, not H0 matched arms.
The diagnostic changed neither MASK order, right-edge p=1/4, thresholds,
opening nor closing. TPF is a macro average per request; decoder TE excludes
encoder Q. See `gemma_closing_evidence.md` and `gemma_ibs_gap.md` for reference
provenance.

Matching the H0 and A2 fused receipts by frozen index gives 80 jointly
correct, 4 jointly incorrect, 5 A2-only and 1 H0-only. The original 30
have one exclusive success on each side (both score 29); the added 60
have four A2-only successes and none the other way. This comparison localizes
the score difference, not its cause. It is not a hardware-only ablation.

## Paid rows and follow-up

| Cause of paid dirty event | First raw top-1 differs from paid input | Next projection observed | No next projection | Same-input next projection: top-1 agrees with first |
|---|---:|---:|---:|---:|
| Admission | 333 / 45,483 | 36,642 | 8,841 | 35,969 / 36,200 |
| Edit | 16 / 189 | 187 | 2 | 166 / 169 |
| Revocation | 427 / 427 | 427 | 0 | 2 / 2 |
| Cold noise | 32,678 / 32,678 | 32,678 | 0 | 17,336 / 32,678 |
| Warm noise | 38,288 / 38,289 | 38,289 | 0 | 899 / 1,022 |
| All causes | 71,742 / 117,066 | 108,223 | 8,843 | 54,372 / 70,071 |

The denominator is paid row-events, not unique addresses or independent
samples. Only the next actual projection of that row in the same head
counts; 8,843 events had none, and 38,152 observed revisits changed the input
and are excluded from same-input agreement. The two same-input revocations
are too few to generalize. Noise accounts for 70,967 payments, but its
near-universal first-top mismatch compares a predicted token with an input
noise ID, not with a correct answer. Even a repeated top-1 on the same input
does not establish equal self-conditioning, KV, or later outputs. These are
observations after the real writes were paid, not evidence that any payment
can be skipped or treated as free KV.
