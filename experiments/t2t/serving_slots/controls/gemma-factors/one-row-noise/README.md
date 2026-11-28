# Gemma: one writeback row, two different interventions

Both use a fixed hard offer for the whole request, with no prompt or sample substitutions. A row rejected both before and after denoising may still get a new noise ID. When the next writeback would fill the offer and an unvisited row exists, two different choices are possible:

- **Retain ID** ([executed factor](cold_debt_one.py)): keep one rejected row's old noise ID; no new ID debt for that row. This changes the native noise process.
- **Defer payment** ([executed factor](runner.py)): keep the native new ID, physically exclude the stale KV column at all 30 decoder layers for one call, use its seat to sample one cold position, and reproject the delayed row on the immediately following call. Admissions, revocations and T2T edits are not exempt.

## Fixed-offer decision: do not enable deferred payment by default

![Matched controls, intervention and historical capped IBS at three fixed decoder offers](deferred-by-budget.png)

Each entry is **correct / 90, macro TPF, pooled token efficiency**. All three offers have 90 scored pairs. Only the strict parent and treatment were paired on the same physical GPU per request.

| Fixed decoder Q | Strict parent | Defer one write | Capped IBS (historical) | Correct, parent to treatment: original 30; new 60 |
|---:|---|---|---|---|
| 32 | 85, 4.879, 15.63% | 76, 4.897, 15.66% | 79, 6.840, 19.33% | 29 to 26; 56 to 50 |
| 64 | 83, 8.176, 13.96% | 85, 8.043, 13.71% | 81, 11.050, 17.65% | 29 to 29; 54 to 56 |
| 128 | 83, 12.535, 11.59% | 83, 12.868, 11.57% | 79, 16.408, 14.69% | 27 to 28; 56 to 55 |

- **Q64:** Two new correct answers and no losses, but 193 more generation forwards (3,949 to 4,142). Original-30 TPF rose from 8.030 to 8.231; on the 60 additions it fell from 8.249 to 7.949. All 90 were exposed, for 171 total deferrals. The three nonoverlapping 28-case shards and the original six pairs were rechecked against the raw bills and physical Q widths.
- **Q128:** Two gains and two losses. The 0.333 macro TPF gain is not a reduction in forward count: the treatment used 2,716 rather than 2,631 forwards and produced 32,955 rather than 31,638 nonspecial tokens. With no net gain in correct answers and lower efficiency than its parent, it is not an across-metric improvement. The Q128 parent here is the one rerun for this ablation, **not** the historical 88/90 Live Profile point.
- Capped IBS has higher TPF and efficiency at all three offers. There is no evidence here for enabling this feature across budgets. These results concern delaying writeback, not the separate retained-ID intervention below.

See [all split metrics, N/F/Q](deferred-by-budget.csv) and the compact [Q64](q64-deferred-frozen90.json) and [Q128](q128-deferred-frozen90.json) audits. Regenerate the combined CSV and numeric figure with [`budget_report.py`](budget_report.py). The generator checks that the original 30 plus the new 60 reproduce the pooled counts and that efficiency agrees with the measured denominator.

## Fixed Q32: formal 90, defer payment

![Q32 on all 90, including capped IBS](q32-frozen90.png)

Regenerate with [`plot.py`](plot.py).

| Method | Frozen 90 | Original 30 | New 60 | Macro TPF | Token efficiency | All generation F | History-reading decoder Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strict parent | 85 | 29 | 56 | 4.879 | 15.63% | 6,874 | 209,689 |
| Defer payment | 76 | 26 | 50 | 4.897 | 15.66% | 6,985 | 213,308 |
| Capped Optimus IBS (historical reference) | 79 | 28 | 51 | 6.840 | 19.33% | 6,287 | 186,829 |

**Reject at Q32.** Eleven previously correct requests became wrong; two wrong ones became correct. The loss occurs in both splits. The six-case screen had suggested 5 to 6 correct, 4.719 to 4.907 TPF. Its quality gain did not reproduce. The treatment fired 173 times across 90 requests. The two paired arms used the same card per request; IBS used the identical panel and seed schedule but is not a same-card intervention. TPF is mean final nonspecial tokens per generation forward, including post-prefill encoder calls. Efficiency is pooled final nonspecial tokens divided by measured decoder Q reading history KV.

The [sealed aggregate](q32-deferred-frozen90.json) contains the split metrics and the holdout excluding reused screening cases. The [formal reducer](formal_reduce.py) checks the 6 reused A0 pairs, 42 new pairs on A0 and 42 on A3 against the registration and raw receipts. On n164 from this folder:

```sh
r=/data1/project_data/gx-erqw-20261123/results/gemma-q32-one-tick-debt-formal90-v1/attempt-E2BCgzxL
python3 formal_reduce.py "$r/formal-registration.json" "$r/A0/attempt-AbYILaBD" "$r/A3/attempt-aEA4IcqM"
```

## Retain ID: same six requests per offer

| Hard Q | Correct (parent to retained ID) | Macro TPF | Token efficiency | All generation F | Decoder Q |
|---:|---:|---:|---:|---:|---:|
| 32 | 5 to 6 | 4.719 to 4.608 | 15.10% to 14.67% | 313 to 316 | 9,504 to 9,780 |
| 64 | 6 to 6 | 8.079 to 6.989 | 13.70% to 11.84% | 178 to 205 | 10,457 to 12,021 |
| 128 | 6 to 6 | 12.160 to 13.223 | 11.40% to 11.48% | 120 to 117 | 12,451 to 12,960 |

Each pair used the same physical GPU: A0 for Q32, A1 for Q64, A2 for Q128. Each run used the *same* verified A0 collector with the actual offer, isolated per-request hooks, and the same official scoring environment. Preflight failures and earlier unaudited runs contribute no rows. At Q128, total decoder Q rose and output length changed: the TPF gain is not evidence of lower wall time or universal dominance. These are screens, not 90-request scores.

See the [numeric totals and receipt hashes](retained-six.json). From the repository root on n164:

```sh
r=/data1/project_data/gx-erqw-20261123/results
python3 tools/gemma_retained_noise_screen.py \
  "$r/gemma-cold-debt-one-q32-a0-six-v1/attempt-xZZu1XrN" \
  "$r/gemma-cold-id-retained-verified-six/A1-q64.a0DC2361" \
  "$r/gemma-cold-id-retained-verified-six/A2-q128.j6UTvdzI"
```

## Retain ID: Q128 confirmation on all 90

![Fixed Q128, retained old ID versus its paired parent and capped IBS](q128-retained-frozen90.png)

**Reject retaining the old ID at Q128.** It lost five correct answers and rescued none. The three A800 shards contributed 28 new matched pairs each, in addition to the six previously measured pairs on A2. All 90 requests triggered the intervention, 166 times total. No request failed. The confirmed parent is the **88/90** path, not the **83/90** parent of the separate delayed-writeback experiment.

| Cohort | Quality, strict to retained | Macro TPF, strict to retained | Token efficiency, strict to retained |
|---|---:|---:|---:|
| Frozen 90 | 88 to 83 | 13.047 to 12.344 | 11.97% to 10.95% |
| Original 30 | 30 to 27 | 12.424 to 12.035 | 11.44% to 11.09% |
| New 60 | 58 to 56 | 13.359 to 12.499 | 12.23% to 10.89% |
| 84 outside the six-case screen | 82 to 77 | 13.111 to 12.282 | 12.00% to 10.93% |

The treatment used **326 more generation forwards** (2,384 to 2,710) and **35,168 more history-reading decoder rows** (253,634 to 288,802). Avoiding a local write did not save work across the request. Capped IBS on the same frozen 90 was 79/90, 16.408 TPF, 14.69% TE (historical, not a paired intervention). See the [audited totals and hashes](q128-retained-frozen90.json); the [figure script](plot.py) uses those counts.
