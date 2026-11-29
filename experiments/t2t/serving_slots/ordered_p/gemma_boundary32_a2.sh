#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${2:?stage}
[[ "$stage" =~ ^/dev/shm/gemma-boundary32-A2\.[A-Za-z0-9]+$ ]]
if [[ ${1:?} == relay ]]; then
    archive=${3:?archive}
    [[ "$archive" =~ ^/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-boundary32-A2\.[A-Za-z0-9]+$ ]]
    a=(ssh -o BatchMode=yes -o ServerAliveInterval=15 -S /tmp/gs-a800-c114aaaba8d6c568871380ca7246c8e0c96127dc A800-80g-2)
    n=(ssh -o BatchMode=yes -o ServerAliveInterval=15 n164)
    set +e
    "${a[@]}" -n "bash '$stage/gemma_boundary32_a2.sh' worker '$stage' 2>&1" |
        "${n[@]}" "umask 077; set -C; cat > '$archive/gate.stream'"
    result=("${PIPESTATUS[@]}")
    set -e
    "${n[@]}" -n "umask 077; set -C; printf '%s\n' '${result[*]}' > '$archive/exit'"
    [[ "${result[*]}" == "0 0" ]]
    exit
fi

[[ "$1" == worker && "$(hostname -s)" == n1 ]]
cd "$stage"
[[ "$(stat -f -c %T .)" == tmpfs ]]
sha256sum --quiet -c boundary32.sha256
printf '%s  stage.sha256\n' caf7e80425bb11bbdf31b930e2a735fce49a8c018d8bc9988f988458723fd8af | sha256sum --quiet -c -
sha256sum --quiet -c stage.sha256
hist=/gs/work/gemma-paid-agreement-q128
runtime=/gs/work/gemma-live-q128-a3-7iDh2EqM/live-runtime.sha256
printf '%s  %s\n' 5a1e9c122d5c9b4c850d896b6608554c1ce85e7c729d6686d0a44be4fc19b2b1 "$runtime" | sha256sum --quiet -c -
(cd "$hist" && sha256sum --quiet -c "$runtime")
uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
exec 9</dev/shm/gpu-a2.lock 8</dev/shm/formal-7a38ffc-A2.lock
for lock in 9:3179 8:3485; do
    fd=${lock%:*}
    [[ "$(stat -Lc %i "/proc/$$/fd/$fd")" == "${lock#*:}" ]] || exit 75
    flock -n "$fd" || exit 75
done
nvs=(nvidia-smi -i "$uuid" --format=csv,noheader,nounits)
for j in 1 2 3; do
    [[ -z $("${nvs[@]}" --query-compute-apps=pid) ]] || exit 75
    read -r mem util < <("${nvs[@]}" --query-gpu=memory.used,utilization.gpu | tr -d ,)
    [[ "$mem" =~ ^[0-9]+$ && "$mem" -le 4 && "$util" == 0 ]] || exit 75
    [[ $j == 3 ]] || sleep 1
done
mkdir -m 700 "$stage/cache"
# HumanEval's unchanged bwrap mounts /dev anew; its bind source must not
# reside under /dev/shm. Use /run for temporary scorer files, still on tmpfs.
[[ "$(stat -f -c %T /run)" == tmpfs ]]
scratch=$(mktemp -d "/run/$(basename "$stage").XXXXXXXX")
trap 'rmdir "$scratch" || true' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch" HF_HOME="$stage/cache/hf"
export TRITON_CACHE_DIR="$stage/cache/triton" XDG_CACHE_HOME="$stage/cache/xdg"
export CUDA_CACHE_PATH="$stage/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$stage/cache/inductor"
export PYTHONPATH="$hist:/gs/work/gemma-strict-ibs-shadow-sf:/gs/env/deps:/gs/env/fixed-baseline-deps"
timeout -k 15s 20m /root/miniconda3/envs/rl/bin/python -Bu gemma_boundary32_run.py gate
