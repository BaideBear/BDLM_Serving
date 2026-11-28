# Gemma: one writeback row, two different interventions

Both use a fixed hard offer for the whole request, with no prompt or sample substitutions. A row rejected both before and after denoising may still get a new noise ID. When the next writeback would fill the offer and an unvisited row exists, two different choices are possible:

- **Retain ID** ([executed factor](cold_debt_one.py)): keep one rejected row's old noise ID; no new ID debt for that row. This changes the native noise process.
- **Defer payment** ([executed factor](runner.py)): keep the native new ID, physically exclude the stale KV column at all 30 decoder layers for one call, use its seat to sample one cold position, and reproject the delayed row on the immediately following call. Admissions, revocations and T2T edits are not exempt.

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
