# DiffusionGemma Q256: tail OPEN against the fixed request algorithm

The parent is the fixed `p=1/4` request sampler at a full 256-row head,
not native argmax. Its ordinary step leaves no Q to lend. The previous
ordinary update signals the next decision when 1 through 64 head masks
remain and there is no accepted EOS. L spends one separate 32-row decoder
forward on the successor and samples it immediately. Each promoted
successor pays for rebuilding those 32 rows under the new encoder context.
S never grants an early OPEN. No threshold or ratio was searched in L.

| Cohort | S: correct, macro TPF, decoder TE | L: correct, macro TPF, decoder TE |
|---|---:|---:|
| Original 30 | 28/30, 23.258, 8.065% | 28/30, 22.412, 8.536% |
| New 60 | 55/60, 24.749, 9.012% | 55/60, 22.808, 9.184% |
| All 90 | 83/90, 24.252, 8.688% | 83/90, 22.676, 8.968% |

One must not interpret the TE increase as a forward reduction. S charged
1,520 generation forwards and 368,384 decoder rows for 32,006 delivered
tokens. L charged 1,598 and 354,144 respectively for 31,761 tokens. L
used 75 fewer full-width decoder calls and two fewer encoder calls, but
added 78 OPEN and 77 rebuild calls. One opened successor was discarded.
Lower projected width and more forwards are compatible. TPF is the mean
of individual request ratios, not the ratio of those totals.

Both arms have the same score on every case, although 43 output sequences
changed. For 34 no-open requests the experiment reuses their exact sealed
S receipt. On the remaining 56 requests L checked the replayed pre-OPEN
prefix against S and ran the treatment, including scoring its final output.
This is not 90 independent new generations or a demonstration of quality
equivalence beyond this panel. No wall-time claim is made.

Run: `n164:/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-v5-b256-l-A3-q7x2`.
Both qualification and formal exit codes were zero. From `seal/`, run
`sha256sum -c SHA256SUMS`. The digest of the
[published L receipt](paired_results/gemma-v5-b256-l.json) is
`d9fb2b0002b2699a6097d20e26ab1f171b58d3a8d7f8b10503940e78802c7744`.
Its parent digest is bound to the [sealed S](paired_results/gemma-v5-b256.json).
See the [matrix](paired_results/README.md) for native, IBS and FlowBlock.
