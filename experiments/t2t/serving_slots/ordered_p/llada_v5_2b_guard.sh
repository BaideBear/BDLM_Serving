#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?private stage required}
[[ "$stage" =~ ^/dev/shm/llada-v5-2b-A0\.[a-zA-Z0-9]+$ && "$(hostname -s)" == n1 ]]
[[ $(stat -f -c %T "$stage") == tmpfs ]]

uuid=GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1
old=/dev/shm/llada-q64-confirm-v1.vEMiNmZE
r="$stage/cache"
mkdir -m 700 -p "$r/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$r/tmp" TMP="$r/tmp" TEMP="$r/tmp"
export HF_HOME="$r/hf" XDG_CACHE_HOME="$r/xdg" CUDA_CACHE_PATH="$r/cuda"
export TRITON_CACHE_DIR="$r/triton" TORCHINDUCTOR_CACHE_DIR="$r/inductor"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PACKED_FULL_CACHE=0
export PYTHONPATH="$stage/source:$old/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
cd "$stage/source"
sha256sum --quiet -c "$stage/source.sha256"
py=/gs/env/venv-llada/bin/python
mod=experiments.t2t.serving_slots.ordered_p.llada_v5_2b_run
args=(--v5-stack "$stage/v5-stack.json" --frozen-p "$stage/frozen-p.json" --samples /gs/code/samples.json
      --reference /dev/shm/llada-refs/llada21)
env CUDA_VISIBLE_DEVICES= "$py" -B -m "$mod" "${args[@]}" --preflight >/dev/null

[[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
exec 9</dev/shm/gpu-a0.lock
exec 8</dev/shm/formal-7a38ffc-A0.lock
exec 7</dev/shm/gemma-full-admission-a0.lock
for fd in 9 8 7; do
  flock -n "$fd" || { printf 'BUSY lock_fd=%s\n' "$fd" >&2; exit 75; }
done
for trial in 1 2 3; do
  apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
  read -r mem util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  if [[ -n "$apps" || "$mem" -gt 4 || "$util" != 0 ]]; then
    printf 'BUSY compute_or_utilization\n' >&2
    exit 75
  fi
  if [[ "$trial" != 3 ]]; then sleep 1; fi
done
export CUDA_VISIBLE_DEVICES="$uuid"
printf 'START worker_pid=%s host=n1 gpu=A0 uuid=%s utc=%s\n' "$$" "$uuid" "$(date -u +%FT%TZ)" >&2
exec "$py" -Bu -m "$mod" "${args[@]}" --checkpoint "$old/checkpoint"
