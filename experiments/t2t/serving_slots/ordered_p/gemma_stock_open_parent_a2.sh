#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $(hostname -s) == n1 && $PWD == /dev/shm/gemma-q32-a2-qual.* ]]
[[ $(stat -f -c %T .) == tmpfs && ($1 == s || $1 == l || $1 == op14 || $1 == expert-fix || $1 == full-qual || $1 == full90) ]]
limit=12m
if [[ $1 == full90 ]]; then
    [[ -s qualified.json ]]
    limit=120m
fi
sha256sum --quiet -c stage.sha256
hist=/gs/work/gemma-paid-agreement-q128
manifest=/gs/work/gemma-live-q128-a3-7iDh2EqM/live-runtime.sha256
printf '%s  %s\n' 5a1e9c122d5c9b4c850d896b6608554c1ce85e7c729d6686d0a44be4fc19b2b1 "$manifest" | sha256sum --quiet -c -
(cd "$hist" && sha256sum --quiet -c "$manifest")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" XDG_CACHE_HOME="$PWD/xdg" CUDA_CACHE_PATH="$PWD/cuda"
export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TMPDIR=/tmp
export PYTHONPATH="$hist:/gs/work/gemma-strict-ibs-shadow-sf:/gs/env/deps:/gs/env/fixed-baseline-deps"
uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
exec 9</dev/shm/gpu-a2.lock 8</dev/shm/formal-7a38ffc-A2.lock
flock -n 9 && flock -n 8 || exit 75
nvs=(nvidia-smi -i "$uuid" --format=csv,noheader,nounits)
for j in 1 2 3; do
    [[ -z $("${nvs[@]}" --query-compute-apps=pid) ]]
    read -r mem util < <("${nvs[@]}" --query-gpu=memory.used,utilization.gpu | tr -d ,)
    (( mem <= 1 && util == 0 ))
    [[ $j == 3 ]] || sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid"
exec timeout -k 15s "$limit" /root/miniconda3/envs/rl/bin/python -Bu gemma_stock_open_parent_a2.py "$1"
