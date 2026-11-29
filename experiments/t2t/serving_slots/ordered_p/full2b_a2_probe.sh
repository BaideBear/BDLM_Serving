#!/usr/bin/env bash
# Direct 2B admission probe on an already-owned A2 card.
# Nothing here reserves a holder, starts a daemon or pushes.
set -euo pipefail

: "${A2_REPO:?checkout containing experiments/t2t/serving_slots/ordered_p}"
: "${A2_DATA:?project data root}"
: "${A2_UUID:?GPU UUID}"
: "${A2_VENV:?python environment root}"
: "${A2_MODEL:?llada21 or gemma}"
: "${A2_CKPT:?checkpoint directory}"

out=${A2_OUT:-/tmp/full2b-${A2_MODEL}-a2-probe.json}
index=${A2_INDEX:-0}
if [[ -e "$out" ]]; then
  echo "refusing existing output: $out" >&2
  exit 73
fi

apps=$(nvidia-smi -i "$A2_UUID" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
  echo "A2 is busy: $apps" >&2
  exit 75
fi

export CUDA_VISIBLE_DEVICES="$A2_UUID"
export PYTHONPATH="$A2_REPO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

cd "$A2_REPO"
args=(
  probe
  --model "$A2_MODEL"
  --checkpoint "$A2_CKPT"
  --samples "$A2_DATA/runtime/t2t-native-1125/prefix90/samples.json"
  --index "$index"
  --out "$out"
  --gpu-uuid "$A2_UUID"
  --confirm-own-card
  --gate-control
)
if [[ "$A2_MODEL" == "llada21" ]]; then
  args+=(--reference "${A2_REFERENCE:-$A2_DATA/runtime/t2t-native-1125/frozen90-native/llada21}")
fi

exec "$A2_VENV/bin/python" -B -m \
  experiments.t2t.serving_slots.ordered_p.full2b_runner "${args[@]}"
