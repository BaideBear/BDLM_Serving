# Full first projection: Gemma 30% headroom

Paired serving ablation against `gm-mixedq-quoted-v2-h30-bs{N}`. Only
`GEMMA_FIRST_BLOCK_FULL=1` enables the new behavior. Before a physical head
has been visited, quote only its B=256 ordinary sampling action. A first
successor visit within a legal joint 512 offer must sample all its 256 rows;
a writeback-only step cannot open it. Track physical ordinals per request,
not per slot or encoder epoch. A previously visited promoted successor is
not forced a second time, but epoch-rebuild obligations are unchanged.
Every actual first projection checks both row sets against all 256 offsets.
The planner sees the restricted menu, so the mandatory rows are included in
base cost, including fallback. The 30% overlay applies to the resulting base.

Hardware: n164 H800 GPU 0 and 4 with the existing checked holder handoff.
Frozen baseline release: `gemma-serving-quoted-v2`. Trial release:
`gemma-fullfirst-h30-v1`, in `/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201`.
Sibling formal results use `gm-firstB30-formal-bs{N}-v1`. Raw logs and
request outputs remain on the cluster. Run `fullfirst_run.sh 0` and
`fullfirst_run.sh 4` in this release after the checked BS8 pilot. Trial
launches do not overwrite old results or change the atlas or the TimeDB.
BS2, 4, 8, 16, and 32 have comparable completed historical controls.
BS64 is omitted due to the control OOM, not called a trial OOM.

Same 256 warmup and 2,048 measured FIFO clients, seeds, EOS, 512-token
cap and order as the control. Each formal receipt is checked against
the frozen input contract. `fullfirst_compare.py` grades the first 90
distinct measured questions (30 MBPP, 60 MMLU), using the existing
checkpoint tokenizer and repository scorer. Questionnaire grades are not
inferred from throughput or repeated clients. Wall time includes drain.
`TPF` counts M2T per physical decoder forward. `Q/D` divides actual
decoder rows by nonspecial delivered tokens. Length subgroups use the
control's delivered length for both members of every paired request;
their forward counts are request participations, not physical batch calls.

GPU pilot BS8: 9 measured clients after 2 warmup clients, 9 first blocks,
2,304 first rows, 1,678 first-step M2T. The first wave billed 2,048 rows.
This is a correctness check, not a throughput measurement.

First completed warmups (256 clients; old 30% -> first-B 30%):

| BS | Physical decoder forwards | Actual decoder Q | Delivered non-special tokens | New physical blocks first sampled at B |
|---:|---:|---:|---:|---:|
| 8 | 352 -> 210 | 274727 -> 255353 | 7853 -> 7785 | 260 |
| 16 | 177 -> 127 | 272053 -> 262729 | 8298 -> 7893 | 261 |

These counters describe work performed, not formal throughput or quality.
Delivered lengths changed; evaluate the policy using the timed queue
including drain and matched-question grades.

### Reading the formal results

![Paired FIFO results](figures/fullfirst.png)

All five paired cells completed. Arrows compare original Mixed-Q at 30%
headroom with first-B at the same headroom.

| BS | Delivered tokens/s | Change | M2T / batch forward | Actual Q / participating request | Correct / 90 |
|---:|---:|---:|---:|---:|---:|
| 2 | 63.38 -> 72.39 | +14.2% | 53.97 -> 70.90 | 102.39 -> 134.34 | 75 -> 77 |
| 4 | 77.99 -> 87.76 | +12.5% | 116.38 -> 151.14 | 110.84 -> 146.07 | 75 -> 76 |
| 8 | 84.80 -> 97.44 | +14.9% | 219.22 -> 313.56 | 110.53 -> 153.06 | 76 -> 77 |
| 16 | 87.60 -> 103.10 | +17.7% | 438.32 -> 607.62 | 113.42 -> 148.53 | 76 -> 76 |
| 32 | 92.33 -> 102.00 | +10.5% | 891.27 -> 1122.49 | 116.53 -> 143.33 | 76 -> 76 |

Physical forward counts fell at every concurrency: 9903 -> 7559,
4598 -> 3547, 2453 -> 1707, 1228 -> 887, and 606 -> 482 in ascending
BS order. Actual Q per delivered token rose slightly at BS2/4, but fell at
BS8/16/32. A speed gain is therefore not synonymous with reducing total Q.
This is one timed queue per configuration and the same questions recur
across batch sizes. It is not five independent quality replications.

`fullfirst-bsN.json` is the original paired audit, including the original
unfiltered grade. For quality use **`fullfirst-answers-bsN.json`**. Gemma
can emit the exact token prefix `<|channel>thought\n<channel|>` before
the visible answer. Decoding the entire sequence with special tokens
skipped retains the word `thought`; for instance a visible `B` no longer
matches the repository's whole-answer regex. Neither of the BS8 or BS16
arms originally matched a single MMLU answer out of 60.

`fullfirst_grade.py` removes only the exact tokenized empty channel at
offset zero, then applies the same tokenizer and original scorer to both
arms. No extraction of a letter from arbitrary prose; nonempty or malformed
channels are not stripped. The 90 questions are the first occurrence of
each measured task, **not** 2,048 independently graded questions. Use
`quality_pairs` in the answers receipt for corrected item-level transitions.
This is an offline correction: no changes were made to requests, sampling,
timed outputs, measured wall time, or the planner.

From the release directory, run the following after `comparison.json`
exists (environment and argument paths are the same as `fullfirst_run.sh`):

```sh
python -m experiments.gemma-serving.fullfirst_grade "$old" "$trial" "$corpus" "$checkpoint" "$bs"
```

To regenerate the figure from compact archived receipts:

```sh
python experiments/gemma-serving/plot_fullfirst.py
```
