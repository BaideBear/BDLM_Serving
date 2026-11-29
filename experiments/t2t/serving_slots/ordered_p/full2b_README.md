# Direct two-block (2B) arm: full A+B, no tail gate

Work package orthogonal to OPEN32.  OPEN32 searches the ordered `p` parameter
only in the mode that forbids early successor opening (`llada_h.py`,
`gemma_a.py`, `relay_gemma.sh` in this directory).  Its main S vs L comparison
is run only after `p` is frozen; the 1/4 tail signal belongs to that later
boundary/attribution control, not to the `p` search.  The 2B direct dual-block
endpoint is independent of that sweep, and is the arm implemented here:

* LLaDA 2.1 at `Q = 2B = 64`;
* DiffusionGemma at `Q = 2B = 512`;
* every denoising forward projects **both complete physical canvases**
  (`A` and `B`), including already accepted/clean rows and outstanding debt;
* the successor is opened as soon as it exists: no 1/4, 1/2 or 0.80 threshold;
* attention is genuinely physical-block causal: head rows never see successor
  rows, successor rows see the head, and same-block attention is bidirectional;
* no FlowBlock W2 executor and no W2 spawn threshold is substituted.

Files are restricted to this work package:

```
experiments/t2t/serving_slots/ordered_p/full2b_common.py
experiments/t2t/serving_slots/ordered_p/full2b_exec.py
experiments/t2t/serving_slots/ordered_p/full2b_probe.py
experiments/t2t/serving_slots/ordered_p/full2b_runner.py
experiments/t2t/serving_slots/ordered_p/full2b_README.md
tests/test_full2b_common.py
tests/test_full2b_probe.py
tests/test_full2b_runner_contract.py
```

The two-block executor is separate from the OPEN32 small-budget controller.
Gemma now has a [verified Q512 frozen-90 result and W2 comparison](gemma_full2b_report/README.md);
the next section describes the reference search **before** the new runs.

## Read-only receipt search

Search roots: `/tmp/bdlm-p-only-1130` (this worktree) and `n164`
`/data1/project_data/gx-erqw-20261123/results` (read-only).

The pre-run search found no verified frozen90 receipt for the direct full A+B,
no-gate arm on either model. The nearest old receipts and why they do not qualify:

| Receipt | What it actually is | Why it is not full A+B no-gate |
|---|---|---|
| `n164:results/llada21-live-fullblock-fixed90-v1/Q64` (`complete.json`, 90/90) | Live v1 parent with a `full_block` **admission** on the first successor projection; 1,354 admission forwards; 68/90, 431,951 decoder Q | Parent profile is `quarter_window_repeat64_paid16_frontier32` and the admission fires only after the sucessor is already opened; not every-round full A+B and still gated |
| `n164:results/llada21-live-fullblock-fixed90-q32-20261129T0100` | Q32 registration/claim only | Wrong offer |
| LLaDA `progress80-causal` (`llada21-q64-progress80-mask-gpu90-v1`, also `controls/llada21-q64-progress80-*`) | 90/90, block-causal, 73/90, 296,168 decoder Q | Fixed 0.80 spawn gate; it is a gated tail experiment, not eager full A+B |
| `n164:results/llada-2b-q64-threshold-six-v1` | Six-index preflight + frozen planner copy (`open_at=0`) | Six indices only; no terminal 90-case receipt |
| `n164:results/llada-2b-maskcheck-tool-v1` | CPU reference mask report (A/B, non-aligned C/D) | Mask reference only; no model run |
| `experiments/.../controls/llada21-q64-admission-mask-pilot3.json` | 3-case CPU `eager-causal` pilot | Three cases only |
| `n164:results/llada21-q64-spawn-frozen-v1` | Registered eager/progress80 pair | No result directory exists on n164 |
| `n164:results/gemma-q512-fit-open-grid-h0h4-frozen90-v1` | 90/90 verified `.75/.80/.85` grid, 84–85/90 | It is guarded FlowBlock W2 driven by `flowblock_spawn_threshold`; explicitly the gated W2 that must not be relabelled |
| `n164:results/gemma-q512-flow-w2-step-h0-formal84-v1` | Flow W2 step, 84 cases | Gated W2 and 84 cases |
| `n164:results/gemma-q512-admission-a2-6175e24-v2` | 90-case full-admission candidate | Parent is `dense_stop_joint_verified_eos` with `top_gate="half"`; Q512 never exercised the added mechanism.  Not eager full A+B |
| Fixed-family Q512 matrix (`EXPANDED.md`, `design_race/cross_block_deepseek.md` §2.2) | Q512 dispatch-v1 / native SDPA, same IDs as Q256 | Not two physical canvases at all |

The direct branch itself exists in code (LLaDA `_ablation_plan` at `q == 2B`
returns `dense_joint`; Gemma `AblationRequest(top_gate="eager")` returns
`dense_joint`), but no 90-case receipt for it was found.  Therefore this
package supplies a deployable runner and admission probe rather than a
relabeled old result.

## Contracts enforced by the probe

For every forward on the arm:

1. Route is `dense_joint`; `sparse`, `build_sample`, `flowblock_w2`, W2 step
   and any spawn threshold are hard failures.
2. Rows are exactly `complete A + complete B + outstanding debt`.  Missing
   tail rows, a head-only call with a legal successor, or extra unplanned rows
   abort.
3. For LLaDA, all 20 decoder layers receive the additive mask
   `position//32 >= key//32`; for Gemma, all `WaveKV` layers receive the
   boolean mask `(key-origin)//256 <= (query-origin)//256`.
4. The successor is present on the first dense tick.  `quarter_would_block`
   records whether a 1/4 gate would have blocked that opening; at least one
   such witness is expected on a healthy probe.

`full2b_common.py` is stdlib-only so the rules can be audited without torch.

## Run

### 1. CPU contract (no weights, no GPU)

From the repository root:

```bash
python -m experiments.t2t.serving_slots.ordered_p.full2b_runner reference
pytest -q tests/test_full2b_common.py tests/test_full2b_probe.py \
  tests/test_full2b_runner_contract.py
```

### 2. One real GPU admission probe

Use a card you already own.  The command does not reserve a holder.

LLaDA:

```bash
export CUDA_VISIBLE_DEVICES=<GPU-UUID>
python -m experiments.t2t.serving_slots.ordered_p.full2b_runner probe \
  --model llada21 \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --samples /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json \
  --reference /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/frozen90-native/llada21 \
  --index 0 \
  --out /tmp/full2b-llada-probe.json \
  --gpu-uuid <GPU-UUID> --confirm-own-card \
  --gate-control
```

Gemma:

```bash
export CUDA_VISIBLE_DEVICES=<GPU-UUID>
python -m experiments.t2t.serving_slots.ordered_p.full2b_runner probe \
  --model gemma \
  --checkpoint /data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195 \
  --samples /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json \
  --index 0 \
  --out /tmp/full2b-gemma-probe.json \
  --gpu-uuid <GPU-UUID> --confirm-own-card \
  --gate-control
```

`--gate-control` runs the registered gated control on the same prompt and
requires it to reach `dense_joint` strictly later (or never), proving the arm
is not a relabeled gated W2/tail run.

### A2 probe command (host `n1`, board `A800-80g-2`)

A2 is GPU index 2 with the UUID sealed in
`n164:results/gemma-q512-admission-a2-6175e24-v2/complete.json`:
`GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5`.  Use the checkout and data mounts
that already exist on `n1`; the defaults below match the n164 paths and are
only placeholders if `n1` mounts a different root.

```bash
export A2_UUID=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
export A2_REPO=<checkout containing experiments/t2t/serving_slots/ordered_p>
export A2_DATA=/data1/project_data/gx-erqw-20261123
export PYTHONPATH="$A2_REPO"
export CUDA_VISIBLE_DEVICES="$A2_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

# Gemma Q512 probe
/gs/env/venv-gemma/bin/python -m \
  experiments.t2t.serving_slots.ordered_p.full2b_runner probe \
  --model gemma \
  --checkpoint "$A2_DATA/models/diffusiongemma-cd40195" \
  --samples "$A2_DATA/runtime/t2t-native-1125/prefix90/samples.json" \
  --index 0 --out /tmp/full2b-gemma-a2-probe.json \
  --gpu-uuid "$A2_UUID" --confirm-own-card --gate-control

# LLaDA Q64 probe
LLADA_CKPT=${LLADA_CKPT:-/data0/ysy/models/LLaDA2.1-mini}
/gs/env/venv-llada/bin/python -m \
  experiments.t2t.serving_slots.ordered_p.full2b_runner probe \
  --model llada21 \
  --checkpoint "$LLADA_CKPT" \
  --samples "$A2_DATA/runtime/t2t-native-1125/prefix90/samples.json" \
  --reference "$A2_DATA/runtime/t2t-native-1125/frozen90-native/llada21" \
  --index 0 --out /tmp/full2b-llada-a2-probe.json \
  --gpu-uuid "$A2_UUID" --confirm-own-card --gate-control
```

The probe does not reserve a holder; it checks that the UUID has no compute
processes before importing torch.  A busy A2 aborts without allocating.
The same handoff is packaged as `full2b_a2_probe.sh` (set `A2_REPO`,
`A2_DATA`, `A2_UUID`, `A2_VENV`, `A2_MODEL`, `A2_CKPT`, optionally
`A2_REFERENCE` / `A2_OUT`).

### 3. Frozen90 run

The runner first checks that the chosen UUID has no compute processes, refuses
an existing output directory, seals `run.json`, one `NN.json` per request and
`complete.json`.  It never starts a background job or pushes.

```bash
python -m experiments.t2t.serving_slots.ordered_p.full2b_runner run \
  --model llada21 \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --samples /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json \
  --reference /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/frozen90-native/llada21 \
  --indices 0-89 \
  --gpu-uuid <GPU-UUID> \
  --confirm-own-card \
  --out /data1/project_data/gx-erqw-20261123/results/full2b-llada-q64-v1
```

Swap `--model gemma --checkpoint .../models/diffusiongemma-cd40195` for the
Q512 arm and use a different output directory.  `--indices` accepts subsets
(`0,10,20` or `0-29`) for a smoke shard; only `0-89` writes
`status="complete"`.

## Output

`complete.json` reports `original30`, `new60` and `full90` separately:

* `correct`, `N`, `F`, `Q`, decoder Q;
* macro `N/F` TPF and pooled `N/decoder_Q` TE;
* `probe_ok`, `dual_events`, `full_ab_events` and `gate_witness`.

A run with any probe violation aborts before writing a case seal.  A run that
does not use `--gate-control` is still protected by the per-forward route,
row and mask checks; `--gate-control` is the additional real-GPU
discrimination against a gated W2/1/4 arm.
