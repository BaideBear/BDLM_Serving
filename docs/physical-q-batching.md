# Fixed-budget evaluation: choosing a real batch

This opt-in calibration is separate from the running batch-1 ablation. Never
replace sealed cases with pilot outputs. Each resident request keeps its own
offer, RNG, attention mask, KV, termination and edit state. There is no
serving scheduler or mixed-budget policy in this experiment.

Group decoder calls by actual selected width, not by nominal offer. One physical
call on `n` lanes of padded width `w` costs `n*w` projected Q rows; log both this
number and the sum of valid widths. Aim near 512 rows without unnecessarily
padding dissimilar widths. An indivisible oversize call runs alone. Gemma's
native encoder calls run separately. A batch is a cohort, so a long last
request can lower the mean rows far below 512.

`packed_pilot.py MODEL CARD NEW_DIR` uses the same cluster GPU handoff as the
formal run. Compare warm timings, peak reserved CUDA memory and estimated
device headroom. Only admit a candidate that reproduces the sealed output token
IDs, per-step selected positions, per-request forwards and total useful Q
for every calibration case. Stop growing on OOM or low headroom (less than
8% of device memory or 4 GiB, whichever is larger). Never replay partially
modified KV; any smaller pilot must start with fresh requests.

For the first Gemma Q128 arm 00 trial (four identical tasks per batch setting):

| Resident requests | Decoder rows, mean / max | Wall seconds | Peak reserved GiB | Exact trajectories |
|---:|---:|---:|---:|---:|
| 1 | 105.7 / 128 | 19.57 | 49.40 | 4/4 |
| 2 | 159.1 / 256 | 26.94 | 50.56 | 0/4 |
| 4 | 207.5 / 512 | 29.18 | 52.87 | 0/4 |

No OOM. One of four final token sequences matched at each larger setting,
but no entire trajectory matched. These runs do not establish a quality
difference, numerical root cause, or speed at equal work. Keep batch 1 for
this setting pending further qualification. Do not infer other offers or
models from this pilot.

For future **independent single-request** workers, use prior generation F to
spread long cases across equal-capacity GPUs. This changes only where and in
what order a request runs, not its batch, seed, offer or algorithm. Generate a
plan before running any treatment with `python tools/fixed90_partition.py plan
PRIOR_COMPACT.json --workers 3`; copy its `rank_indices`, `prior_sha256` and
`prior_F_loads` into the new sealed registration. Give every paired arm for a
case the same GPU/stack. Worker, receiver, close and offline verification use
the same index lists and reject incomplete or overlapping shards. Existing
registrations without a new plan keep their original round-robin order.

Example from the completed LLaDA Q8 full-opening prior: three consecutive
30-question chunks had 6,660 / 6,194 / 5,279 forwards. The precomputed
longest-first split, also 30 tasks per worker, assigns 6,039 / 6,048 / 6,046.
These are totals from the prior arm, **not** a measured speedup or a guarantee
that the treatment or heterogeneous GPUs take equal time. Do not repartition
running pairs, let the least busy worker select test examples, or count a
partial receipt as complete.

For a new confirmation that can reuse the six qualified pairs
`7,13,25,33,55,71`, plan only the other 84:
`python tools/fixed90_partition.py plan84 PRIOR_COMPACT.json --workers 3 --manifest benchmarks/frozen90/manifest.json`.
The planner checks every prior task ID and seed, uses only the prior forward counts for balancing, and emits
`complement_indices` separately from a complete `rank_indices` registration. It does not launch jobs or
certify that the six are reusable. Check that evidence (including parent/treatment, source,
actual device and runtime) before dispatch. Cohort workers and receivers must enforce the new
lists, and final verification must find the six plus all 84 exactly once. Do not change
in-flight registrations. On the same Q8 prior this gives 28 requests per lane, with
5,838 / 5,828 / 5,845 prior forwards; these are not elapsed times.

For LLaDA2.1 Q64 arm 00, all four settings used the same eight requests:

| Resident requests | Decoder rows, mean / max | Wall seconds | Peak reserved GiB | Same final IDs | Exact trajectories |
|---:|---:|---:|---:|---:|---:|
| 1 | 60.2 / 64 | 50.55 | 30.88 | 8/8 | 8/8 |
| 2 | 95.0 / 128 | 32.87 | 31.03 | 0/8 | 0/8 |
| 4 | 136.2 / 256 | 32.84 | 31.34 | 1/8 | 0/8 |
| 8 | 302.9 / 512 | 21.33 | 31.95 | 0/8 | 0/8 |

None ran out of memory. Larger batches completed sooner on this pilot but
did not reproduce the work or outputs. They are not drop-in replacements for
the sealed single-request measurements. A suitable diagnostic before any
rollout is to replay identical per-lane inputs through a short fixed trace
and locate the first changed logit, selection or cache write.

The formal CSV `experiments/t2t/serving_slots/controls/block-ablation-gemma-v1.csv`
is unrelated to these timings. Regenerate it with:

```sh
python summarize_sealed_ablation.py gemma "$D/block-ablation-gemma-v1/complete.json" "$D/native-gemma.csv"
```

For each frozen cohort, the main TPF column (`macro_tpf`) is the unweighted
mean of per-request TPF, as in the native reference. `pooled_tpf` is
`sum(N)/sum(F)`. Token efficiency is `sum(N)/sum(Q)`.
