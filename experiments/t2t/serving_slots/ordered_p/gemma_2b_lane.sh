#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?stage}
[[ "$stage" =~ ^/dev/shm/gemma-2b-A0\.[A-Za-z0-9]+$ && "$(hostname -s)" == n1 ]]
cd "$stage"
[[ "$(stat -f -c %T .)" == tmpfs ]]
sha256sum --quiet -c source.sha256
uuid=GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1
[[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
[[ "$(stat -c %i /dev/shm/gpu-a0.lock)" == 3563 && "$(stat -c %i /dev/shm/formal-7a38ffc-A0.lock)" == 2310 ]]
idle() {
  local app mem util
  app=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
  read -r mem util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  [[ -z "$app" && "$mem" -le 4 && "$util" == 0 ]]
}
exec 9</dev/shm/gpu-a0.lock 8</dev/shm/formal-7a38ffc-A0.lock
while ((SECONDS < 43200)); do
  if idle && flock -n 9; then
    if flock -n 8; then
      if idle && sleep 2 && idle; then break; fi
      flock -u 8
    fi
    flock -u 9
  fi
  sleep 15
done
((SECONDS < 43200)) || exit 75
export CUDA_VISIBLE_DEVICES=$uuid PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -m 700 cache
export TMPDIR="$stage/cache" TMP="$stage/cache" TEMP="$stage/cache" HF_HOME="$stage/cache/hf"
export TRITON_CACHE_DIR="$stage/cache/triton" CUDA_CACHE_PATH="$stage/cache/cuda" XDG_CACHE_HOME="$stage/cache/xdg"
export TORCHINDUCTOR_CACHE_DIR="$stage/cache/inductor" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$stage:/gs/env/deps:/gs/env/fixed-baseline-deps"
ulimit -f 131072
exec timeout -k 20s 12h /root/miniconda3/envs/rl/bin/python -Bu -m \
  experiments.t2t.serving_slots.ordered_p.gemma_2b_lane worker 2>worker.err
