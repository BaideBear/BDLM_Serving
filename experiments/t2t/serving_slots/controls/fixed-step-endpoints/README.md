# One step per physical forward: fixed whole-block endpoints

One pair per frozen case; both arms of a pair ran on the same physical GPU. These are interface-equivalence results, not speedups, proofs for smaller budgets, or evidence for switching. Both arms give the numbers shown in each row.

| Model, offer | Pair | Cohort | Correct | Macro TPF | Pooled token efficiency |
|---|---|---|---:|---:|---:|
| LLaDA 2.1, 32 | Flow W1 vs step | 90 | 72/90 | 7.152 | 17.78% |
| | | Original 30 | 25/30 | 7.128 | 18.72% |
| | | Added 60 | 47/60 | 7.163 | 17.33% |
| LLaDA 2.1, 64 | Compact `active_w2` vs step | 90 | 78/90 | 9.988 | 16.73% |
| | | Original 30 | 27/30 | 9.815 | 16.84% |
| | | Added 60 | 51/60 | 10.075 | 16.68% |
| DiffusionGemma, 256 | Native vs step | 90 | 85/90 | 25.510 | 9.31% |
| | | Original 30 | 28/30 | 24.284 | 8.87% |
| | | Added 60 | 57/60 | 26.123 | 9.52% |
| DiffusionGemma, 512 | Compact `active_w2` vs step | 90 | 85/90 | 26.250 | 8.74% |
| | | Original 30 | 28/30 | 24.816 | 8.18% |
| | | Added 60 | 57/60 | 26.967 | 9.01% |

![Same-card endpoint checks](frozen90.png)

- LLaDA: the delivered IDs, per-tick behavior and physical call ledger matched in all 90 pairs. The current mixed-board stock W1 is **not** the [historical W1](../fixed-request-comparison/README.md) (75/90, 7.111, 17.30%). We compared historical and current delivered IDs: 0/61 differed on H800, 25/29 on A800. This associates the differences with the A800 shard/stack; it does not isolate a cause to GPU hardware. Do not use the old W1 score to judge this paired interface experiment.
- Gemma: the sampler, output IDs, encoder inputs and physical bills matched on all 90 pairs on H0; 59 cases used more than one block. TPF includes all 1,397 post-prefill forwards (1,316 decoder + 81 encoder). TE counts only decoder rows reading history KV: `31,352 / 336,896 = 9.31%`; including 20,736 encoder rows would produce 8.77%, a different definition.
- TPF is the arithmetic mean of per-request nonspecial output tokens divided by post-prefill forwards, **not** pooled N/F. TE is pooled N/decoder Q. T2T is not counted as additional output.

**Q512 successor attribution.** We used the compact two-slot `active_w2` control, not native Q256 and not the historical `flow_w2` row. All 90 same-H0 pairs agreed on delivered IDs, masks, sampler and physical call bills. There were 1,108 single-block and 155 dual-block decoder calls, plus 82 encoder calls; TE is `31,714 / 363,008`. Of 99 projected successors, 43 eventually contributed output and 56 were discarded. Of the 155 dual projections, 102 were on successors ultimately discarded. These measured opportunities are not 102 removable forwards: the head used those same forwards. The experiment does not establish that suppressing a successor is free, or that batching is faster. The [pinned step implementation](../../gemma_flow_w2_step.py) accepts only Q512; it is a reference endpoint, not an implementation of cross-budget switching. [Per-case receipts and downstream successor outcomes](gemma-q512.json).

[Compact evidence and per-case metrics](frozen90.json) · [Reducer](../../../../../../tools/fixed_step_endpoints.py) · [Figure script](../../../../../../tools/plot_fixed_step_endpoints.py). Run the reducer where the cluster receipts, frozen dataset and official tokenizer are installed; it rescored delivered LLaDA IDs without loading model weights. The figure needs only the compact JSON.
For the two-block addition, use the same reducer with `--w2-only --root <cluster-results>`. To include the third row in the figure, pass `--w2 gemma-q512.json` to the plotting script in addition to the original input and output paths.

**LLaDA Q64.** All 90 pairs used H4. The compact `active_w2` and the step port delivered the same IDs and per-forward decoder widths; every generation forward projects 32 or 64 rows. From 40,479 delivered nonspecial tokens, 5,558 generation forwards and 241,952 selected decoder Q, pooled TE is 16.73%. The mean of the **90 per-request** `N/F` values is 9.988. The six-case screen and the 84-case complement were disjoint. On the six, we cross-checked the archived source, step and fresh stock receipts, with five fresh stock runs in the schema-checked follow-up and one earlier stock receipt. The stock and step ledgers use two schemas: prefill is verified and excluded in both. These are comparisons with **compact W2**, not claims of equality with historical Flow W2 or cross-budget speedups. [Compact receipts and per-case values](llada-q64.json). Run the reducer with `--llada-q64 --root <results> --samples <frozen samples> --tokenizer <checkpoint>`, and the plotting script with `--llada-w2 llada-q64.json --w2 gemma-q512.json` to show both B and 2B for each model.

## Gemma Q512: defer opening on an accepted head EOS

At an optional successor opening, defer it for this tick if an EOS is present **and accepted** in the current head draft. Recheck on the next opportunity. This neither terminates the request early nor revokes a resident block. The comparison is against compact W2 at the same Q512 offer; native Q256 is a reference at a **different** budget. Each table cell gives correct / macro TPF / pooled TE.

| Cohort | Compact W2 Q512 | With EOS open guard Q512 | Native Q256 |
|---|---:|---:|---:|
| Frozen 90 | 85 / 26.250 / 8.74% | 85 / 26.339 / 9.39% | 85 / 25.510 / 9.31% |
| Original 30 | 28 / 24.816 / 8.18% | 28 / 24.581 / 8.68% | 28 / 24.284 / 8.87% |
| Added 60 | 57 / 26.967 / 9.01% | 57 / 27.217 / 9.75% | 57 / 26.123 / 9.52% |
| 84 not used in the six-case screen | 79 / 26.242 / 8.83% | 79 / 26.336 / 9.47% | 79 / 25.401 / 9.31% |

![Quality, TPF and efficiency by cohort](gemma-q512-open-cost.png)

Decoder Q fell from 363,008 to 337,664 (6.98%). Both arms delivered 43 successors, but discarded successors fell from 56 to zero. The head still ran: total forwards **increased** from 1,345 to 1,348. N changed from 31,714 to 31,716. The small *macro* TPF gain does not imply fewer total forwards or lower wall time.

The original exact-output gate **failed**: correctness agreed on every case, but delivered IDs changed on frozen indices 1, 8, 35 and 46 (zero-based). The six-case screen and 84 follow-up are disjoint; the latter are not independent of all prior research on this panel. These results describe the instrumented H0 GPU experiment. The opt-in step wrapper expresses the same admission rule; the 90 cases do not certify that wrapper or a cross-budget algorithm.

Separately, on A800 GPU 3, the public `FlowW2Request(veto_eos_open=True)` wrapper and the instrumented **guard-enabled** control matched on all six frozen screen cases (IDs, masks, sampled rows, encoder inputs and physical bills); two cases exercised the guard. This checks the port on six cases, not 90, and does not contradict the four differences between **guard-off and guard-on** above. Cluster receipt: `results/gemma-w2-step-eos-66aa247-a3-v1/attempt-GFN8Tvc3/A3/complete.json`, SHA-256 `5e8f3f135f666b9161d1ccdb70a3b298f685b3ee2047fef7be14a72f6e517981`.

[Compact per-case counts and receipt hashes](gemma-q512-open-cost.json) · [Receipt verifier](../../../../../../tools/gemma_w2_open_cost.py) · [Plotter](../../../../../../tools/plot_frontier_confirmation.py) (`--eos-open`).
