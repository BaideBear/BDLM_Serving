# One step per physical forward: fixed whole-block endpoints

One pair per frozen case; both arms of a pair ran on the same physical GPU. These are interface-equivalence results, not speedups, proofs for smaller budgets, or evidence for switching. Both arms give the numbers shown in each row.

| Model, offer | Pair | Cohort | Correct | Macro TPF | Pooled token efficiency |
|---|---|---|---:|---:|---:|
| LLaDA 2.1, 32 | Flow W1 vs step | 90 | 72/90 | 7.152 | 17.78% |
| | | Original 30 | 25/30 | 7.128 | 18.72% |
| | | Added 60 | 47/60 | 7.163 | 17.33% |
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
