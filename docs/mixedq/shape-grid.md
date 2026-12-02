# Mixed-Q Attention shape grid and saturation audit

## What the existing measurements establish

The archived LLaDA B32 measurements are full decoder forward (`T_fwd`), not
Attention saturation data. This tool reads [the archived CSV](h800-capacity.csv)
by run and prefix. It does not merge overlapping `n=96,128` observations from
independent short-prefix runs, or infer Gemma results from LLaDA.

| LLaDA prefix | Source run | Observed S at >=90% of that run's peak | S used to place Attention targets |
| --- | --- | --- | --- |
| 512 | `capacity-high-1796141883` | 4096, 5120, 6144, 7168, 8192 | 6144 |
| 2048 | `uniform-forward-1796141473` | 2048, 3072, 4096 | 3072 |
| 8192 | `capacity-long-1796141757` | 768, 1024 | 1024 |

These are measured-band design anchors, **not** capacity `s_90`. Prefix 512 has
locally flat tail throughput (224 to 256 requests: 61.45k to 61.57k physical
Q rows/s), but the high run does not cover the low grid, the independently
measured overlaps do not agree exactly, and there is no demonstrated upper
limit or NCU bottleneck. Prefix 2048 still increased near the observed edge;
prefix 8192 stopped at `n=32` and its highest observed rate is also at the
edge. None establishes a compute-bound Attention region. The existing
matched Attention screen is useful for choosing smoke cases, not a uniform
capacity curve. Gemma's [BF16 reference and single-layer probe](gemma-reference.md)
cover correctness at specific shapes, not a sweep or capacity; the listed
SGLang probe is not a full Gemma model entry.

The separate Gemma full-256 decoder sweep is useful for discovering a
promising region. Its quick classifier breaks runs at recorded failures but
cannot distinguish omitted points from an intentionally coarse grid;
`plateau_at_max_config` alone is not a completed-grid result. For the
formal call, keep the per-shape raw timing samples and failure locations,
and audit the planned grid rather than importing the quick classifier's
anchor. An OOM tagged `encoder_or_decoder` is also not isolated evidence
for the decoder's own maximum.

## How to measure capacity without misclassifying it

1. Use a separate [capacity manifest](capacity-protocol.md) per model, fixed Q,
   timer scope, backend, device/clock, graph/cache regime and effective KV
   condition. The manifest can carry all five fixed-Q curves; never join them
   to make one plateau. LLaDA uses 4/8/16/32/64; Gemma uses 32/64/128/256/512.
   For Gemma, measure full and sliding layers independently using their
   actual head geometry and visibility. Report resident and cold/holed
   states separately. Measure the real full model with its own timer and
   allocation limits where a valid entry exists; otherwise report blocked
   at that scope, not at the Attention scope.
2. Cover the A1 `n` grid per tier, then add adjacent `n` at steps and extend
   above the highest observation while legal. Re-measure overlap in the same
   session if an extension requires a new run. Record unsupported shapes,
   OOM, correctness failures and unattempted points distinctly. A single OOM
   is not a monotonic bound. Do not turn a cohort allocation failure into
   per-shape OOMs. Run near-edge candidates more than once; check sample
   noise, clocks/temperature and the sensitivity of the apparent plateau.
3. Validate actual rows, write/visibility state and the work numerator. Use
   QK/PV useful FLOPs or query-head-visible pairs for Attention and actual
   Q rows/s for full Forward. Keep timer scopes separate. For a real double
   block, score its two group lengths and two actual read sets; do not
   substitute a flat `64*(prefix+64)` or multiply a head-only rate.
4. Run `audit-sweep` below. Report the observed peak and maximum observed
   feasible S even when the envelope is open. The capacity rules require a
   closed grid, a continuous high-load tail of at least three points at
   >=90% of the measured peak, >=1.5x S span and <=5% rate spread across the
   last three points. Without that evidence use `not_reached`. Only report
   an exact maximum when a validated measurement meets the independently
   justified upper bound.
5. Calibrate dense BF16 GEMM and HBM roofs on the same GPU, but use actual
   workload counters to classify a plateau: validated executed FLOPs and
   DRAM traffic, achieved tensor/SM activity and stalls at the onset and
   next supporting point, with more high-tail evidence when possible.
   Without counters (including permission errors), report bottleneck
   `unresolved`. An estimated ridge crossing, memory bandwidth plateau or
   launch/occupancy limit is not a confirmed compute-bound limit.

```bash
python -B -m tools.mixedq_shape_grid audit-sweep manifest.json uniform_sweep.jsonl \
  --out capacity-audit.json
```

## What gets paired

The manifest covers prefixes 512/2048/8192 separately. For each A3 ratio and
uniform Q in 8/16/32 it rounds to an integer `n` (ties up), emits observed
rounding gaps, and records unreachable targets rather than clamping to the
design cap (`--max-n`, default 512). This identifies **planned** shapes, not
measured feasibility. Prefix 512 needs `n=384` on the strict Q16 curve to
reach its `S=6144` design center.
Uniform Q4 and Q64 are A1 controls, but cannot have a nontrivial same-n,
same-S mixture at the minimum and maximum of the tier menu. Within a
`(prefix,n,S)` cell the generator samples exact histograms, prioritizing
variance and top-share extremes, neighbor, bimodal, few-large,
large-dominant and maximum tier support. It fills by seeded CV/top-share/
entropy/maximum-tier-fraction strata. Histograms and orderings are counted
separately. It emits unique ascending, descending, seeded, and for the
strongest skews interleaved orders when distinct. `core` prioritizes
representatives; `expanded` targets 48 histograms near the anchor, 24
elsewhere, or all feasible ones when fewer exist. The coverage records
report category availability and omissions.

| Lane | Uniform arm | Mixed arm | Permitted conclusion |
| --- | --- | --- | --- |
| `head_only` | One head group/request | Head-only Q4/8/16/32, same n and S | `strict_match` only after observed matching and numerical checks |
| `real_2b_geometry` | Head-only, same n and S | Includes Q64 with 32 head + 32 tail rows | `semantic_partial_match`; never a strict ratio |

For prefix `L`, head rows see `[0,L+32)`, and only tail rows see
`[0,L+64)`. Every Q64 in the mixed arm adds `16*32*32` query-head-visible QK
pairs and `32*2048` unique BF16 K+V bytes for the pinned LLaDA geometry.
The useful QK+PV FLOPs delta is `4*128` times the pair delta. This is not HBM
traffic or tile work. Do not change the head range or use invisible tail
slots to force equality. The Q64 lane is a synthetic open-tail state for
operator work only; a runtime claim requires evidence that the real request
can legally open and execute its tail.

## Running the grid

From the repo root, use the existing pinned backend environment. For
Optimus, also provide the validated `OPTIMUS_ROOT`. This tool will not select
a GPU, take over a holder, install dependencies or change the checkout.

```bash
python -B -m tools.mixedq_shape_grid plan --out "$OUT/shape-grid.json"
CUDA_VISIBLE_DEVICES="$GPU" python -B -m tools.mixedq_shape_grid run \
  "$OUT/shape-grid.json" --backend flashinfer_fa2 --prefix 512 \
  --lane head_only --region near --limit 6 --out "$OUT/short-fa2-smoke.jsonl"
```

Run each prefix and lane independently; choose `--pair-id` for exact
reproducibility or `--all` explicitly for the chosen scope. The JSONL header
lists the selected IDs; missing results after the header are unfinished,
not successes. Select the same IDs across backends. Start with a few
strong-skew, multi-tier and head/tail cases before scaling. Do not report a
paired cross-backend ratio from separately timed runs merely because round
IDs happen to match; a shared interleaved cross-backend run is a separate
experiment.

The runner uses the actual `GroupedAttention` wrappers, shared immutable
K/V buffers and separate packed Q views of the same synthetic Q bank.
Permutations of one histogram reuse the same input seed. The runner
validates an independent FP32 explicit block-mask oracle before timing,
records the submitted groups/absolute positions, and passes observed work
and CUDA-event rounds to `capacity.analyse_mixed_pair`. Timings include
output creation but exclude plan, KV writes, metadata materialization
before prepare, and all validation. This is `T_attn`, not `T_path`,
`T_fwd`, model accuracy or real transport execution. The Q64 lane's
descriptive ratio is intentionally not a matched-work slowdown.

### Strong skew on H800-4

Prefix 512; 384 requests; uniform Q16 versus mixed Q4/8/16/32 with
218/1/1/164 requests respectively. Both arms have 6,144 physical Q rows,
544 visible keys per row and no cross-block tail. All eight within-backend
comparisons passed the numerical and strict-work checks. Times are CUDA
event medians (ms); ratios are medians of paired mixed/uniform observations.

| Request order | FA2 uniform / mixed | FA2 ratio | Optimus uniform / mixed | Optimus ratio |
|---|---:|---:|---:|---:|
| Ascending | .29203 / .33363 | 1.141 | .64979 / .68376 | 1.052 |
| Descending | .29266 / .33859 | 1.151 | .64957 / .68728 | 1.057 |
| Seeded | .29394 / .33072 | 1.123 | .65277 / .67461 | 1.034 |
| Interleaved | .29342 / .33011 | 1.122 | .65226 / .67602 | 1.036 |

The tested FA2 calls were faster in absolute time; Optimus had a smaller
within-backend penalty from skew. Each backend was timed separately; these
are not paired cross-backend latency or end-to-end throughput results.
Raw receipts: `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/shape-skew-h4-1796188068/`,
`flashinfer_fa2.jsonl` SHA256 `c88097b721c382d1ec96495d6a31e36233b46f53568a1faa5994ab135d0130f4`,
`optimus_native_ragged_paged.jsonl` `f29a06677f6dd16203735e662ded78a061fd2ae64c5b4e2c47ac23c6d97747ab`.
To replay the same manifest subset, set `GRID_PAIR_IDS` to
`7463e1d03b321c89b32c 8dbcbe82f5a641a2b8b2 c1ca29cccac0571b6cfb a76d5e3ecc868bdbe653`.

### Five distributions at a 2,048-token prefix

H800-4, 192 requests, 3,072 physical Q rows, with the same 2,080 visible keys
per row. The uniform arm is 192 × Q16. Each row below is one manifest ordering
of a different histogram. All ten comparisons passed strict work matching and
the numerical check. Each ratio uses 200 interleaved mixed/uniform pairs
within one backend. Times are medians in microseconds, excluding KV writeback.

| Mixed request counts (Q4/Q8/Q16/Q32) | Pair ID | FA2 uniform / mixed | Paired ratio | Optimus uniform / mixed | Paired ratio |
|---|---|---:|---:|---:|---:|
| 0 / 2 / 189 / 1 | `2ff2883836abcc61d9e6` | 483.17 / 483.31 | 0.9997 | 764.64 / 764.30 | 0.9997 |
| 108 / 2 / 0 / 82 | `bf26385f63752e148421` | 488.35 / 516.30 | 1.0567 | 759.58 / 855.14 | 1.1268 |
| 44 / 44 / 49 / 55 | `68a5bf1d59e92712c4ff` | 486.43 / 516.99 | 1.0615 | 764.11 / 789.68 | 1.0334 |
| 4 / 28 / 143 / 17 | `20a2ad32820671b55db5` | 486.21 / 483.63 | 0.9950 | 764.82 / 765.28 | 1.0008 |
| 0 / 128 / 0 / 64 | `722b4f1ebc4ea8e194f5` | 486.69 / 512.22 | 1.0515 | 764.08 / 759.55 | 0.9944 |

FA2 has the lower absolute median in all five mixed cases. The skew penalty
does not favor the same backend for all histograms. No Q64, full-model latency,
or cross-backend paired speedup is claimed. Raw receipts in
`n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/shape-2048-skews-h4-1796197434/`:
`flashinfer_fa2.jsonl` (`73ba47730c5e3787599c544f2facf6a7230e01b6d6bed676ae91284e688353f5`),
`optimus_native_ragged_paged.jsonl` (`2447db1c8379e0d79f3232f96c2da4cfffaa6ef288f38df78d22e3ecbca7c584`).

### Five tiers including an open successor

H800-4, prefix 512, 384 requests, 6,144 physical Q rows. Q64 reads a second
block using the real block-causal mask. For each ordering the uniform arm was
384 × Q16; the mixed arm used all five tiers. Below are absolute mixed medians
in microseconds, not strict mixed/uniform ratios.

| Counts Q4 / Q8 / Q16 / Q32 / Q64 | Visible QK pairs (including heads) | FA2, by manifest order | Optimus, same order |
|---|---:|---|---|
| 304 / 2 / 1 / 1 / 76 | 54,722,560 | 358.91, 369.41, 344.90, 362.69 | 724.62, 714.08, 687.57, 701.62 |
| 112 / 104 / 84 / 58 / 26 | 53,903,360 | 331.60, 332.03, 320.37 | 674.58, 675.49, 661.18 |

The uniform arm has 53,477,376 visible pairs. All 14 numerical checks passed;
all comparisons correctly report `semantic_partial_match` and `strict_ratio=null`
because both visible pairs and unique KV bytes differ. FA2's lower absolute
latency here is not an end-to-end speed claim. Reproduction: lane
`real_2b_geometry`, region `near`, pair IDs in the `selected_pair_ids` header
of `shape-five-open-h4-1796199043/flashinfer_fa2.jsonl`
(`812e5328395129500a44742d0d7fb63c46bfdcd57b9a81e2ec6e24cf180d3730`);
`optimus_native_ragged_paged.jsonl` (`2cdc87ea73932e93c0de2e24d1034bf1f63d3a67b0bcba5dcc32c2ff313d8a5b`).
