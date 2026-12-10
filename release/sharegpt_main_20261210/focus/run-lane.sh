#!/usr/bin/env bash
set -euo pipefail
umask 077
d=${1:?workspace}
host=${2:?cluster alias}
gpu=${3:?physical GPU}
manifest=${4:?frozen ShareGPT manifest}
shift 4
[[ $# -gt 0 ]]
model=${FOCUS_MODEL:-llada}

cd "$d"
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$d/venv/bin:$CUDA_HOME/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FOCUS_CLUSTER=$host FOCUS_GPU_INDEX=$gpu
FOCUS_GPU_UUID=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export FOCUS_GPU_UUID
export CUDA_VISIBLE_DEVICES=$FOCUS_GPU_UUID
case "$model" in
  llada)
    checkpoint=/data1/model/LLaDA2.1-mini
    config=$d/FOCUS/SGLangFOCUS/configs/llada2_focus.yaml
    runs=$d/runs
    logs=$d/logs
    ;;
  sdar)
    checkpoint=/data1/model/SDAR-8B-Chat-b32
    config=$d/configs/sdar_focus_0p9.yaml
    runs=$d/runs/sdar
    logs=$d/logs/sdar
    ;;
  *) printf 'Unknown FOCUS model: %s\n' "$model" >&2; exit 2 ;;
esac
mkdir -p "$runs" "$logs"
exec 9>"$d/logs/gpu-$gpu.lock"
if [[ ${FOCUS_WAIT_LOCK:-0} == 1 ]]; then
  flock -w 7200 9
else
  flock -n 9
fi

p=$d/venv/bin/python
if [[ $host == n164 ]]; then
  holder=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
  trap '"$holder" start "$gpu"' EXIT
  "$holder" stop "$gpu"
fi

compute_apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
if [[ -n $compute_apps ]]; then
  printf 'GPU %s has active compute PIDs; not launching FOCUS.\n' "$gpu" >&2
  exit 1
fi

overall=0
for bs in "$@"; do
  args=()
  label=bs$bs
  if [[ $bs == smoke ]]; then
    bs=16
    label=smoke-gpu$gpu
    args+=(--smoke)
  fi
  out=$runs/$label
  if [[ -e $out ]]; then
    printf 'Run output already exists: %s\n' "$out" >&2
    overall=1
    continue
  fi
  printf '%s launching %s GPU %s %s %s\n' "$(date -Is)" "$host" "$gpu" "$model" "$label"
  if "$p" "$d/scripts/focus_native_runner.py" \
      --model "$model" --manifest "$manifest" --checkpoint "$checkpoint" \
      --focus-root "$d/FOCUS/SGLangFOCUS" \
      --algorithm-config "$config" \
      --batch "$bs" --output "$out" \
      --expected-manifest-sha256 1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29 \
      "${args[@]}" >"$logs/$label.log" 2>&1; then
    printf '%s complete %s\n' "$(date -Is)" "$label"
  else
    rc=$?
    printf '%s failed %s exit=%s\n' "$(date -Is)" "$label" "$rc" >&2
    overall=$rc
  fi
done
exit "$overall"
