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

![Same-card endpoint checks](frozen90.png)

- LLaDA: the delivered IDs, per-tick behavior and physical call ledger matched in all 90 pairs. The current mixed-board stock W1 is **not** the [historical W1](../fixed-request-comparison/README.md) (75/90, 7.111, 17.30%). We compared historical and current delivered IDs: 0/61 differed on H800, 25/29 on A800. This associates the differences with the A800 shard/stack; it does not isolate a cause to GPU hardware. Do not use the old W1 score to judge this paired interface experiment.
- Gemma: the sampler, output IDs, encoder inputs and physical bills matched on all 90 pairs on H0; 59 cases used more than one block. TPF includes all 1,397 post-prefill forwards (1,316 decoder + 81 encoder). TE counts only decoder rows reading history KV: `31,352 / 336,896 = 9.31%`; including 20,736 encoder rows would produce 8.77%, a different definition.
- TPF is the arithmetic mean of per-request nonspecial output tokens divided by post-prefill forwards, **not** pooled N/F. TE is pooled N/decoder Q. T2T is not counted as additional output.

[Compact evidence and per-case metrics](frozen90.json) · [Reducer](../../../../../../tools/fixed_step_endpoints.py) · [Figure script](../../../../../../tools/plot_fixed_step_endpoints.py). Run the reducer where the cluster receipts, frozen dataset and official tokenizer are installed; it rescored delivered LLaDA IDs without loading model weights. The figure needs only the compact JSON.
