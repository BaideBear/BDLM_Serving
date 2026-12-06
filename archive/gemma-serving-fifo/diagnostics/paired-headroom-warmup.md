# Gemma 0% versus 10%: warmup only

Each comparison matched the ordered request IDs and the input manifest across
both arms, then compared the 256 request ledgers (including full output IDs)
on n164. The following counts do not enter the formal throughput matrix.

| BS | Upgraded waves (0% / 10%) | Physical forwards (0% / 10%) | Requests differing in output IDs | Stop | Physical Q | Request forwards | M2T |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 / 0 | 1607 / 1607 | 0 | 0 | 0 | 0 | 0 |
| 8 | 0 / 89 | 420 / 408 | 57 | 0 | 207 | 205 | 45 |

The last five columns count requests, not tokens. Changes in output IDs do
not measure quality. Evidence: `gm-mixedq-quoted-v2-h{pct}-bs{bs}/{bs}-warmup.json`.

| BS | Arm | Warmup report SHA-256 |
|---:|---:|---|
| 2 | 0% | `b0cbf7570b8d5b320c56160335a83348a7a498d2838ba92fd95e3f922f63ab40` |
| 2 | 10% | `e55722715bd6241d286fea23832f6d4515aac3c7549cf193caacf4d211d649d5` |
| 8 | 0% | `6598cdd4b53ea003a4232850642cb4c2f4d31f2069e372fa4344f1ad7b017044` |
| 8 | 10% | `a3709f6ede2dff62ef587d3e82d3210a581552227c082c25a3f68a8ded101a21` |
