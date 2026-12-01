#!/usr/bin/env bash
# Run on n1 inside the verified RAM code snapshot; stdout is archived on n164.
set -euo pipefail
umask 077
stage=$1
lane=$2
skip=${3:-}
[[ $stage =~ ^/dev/shm/llada-small-release90\.[A-Za-z0-9]+$ ]]
[[ $(hostname -s) == n1 && $(stat -f -c %T "$stage") == tmpfs && -O "$stage" ]]
case "$lane" in
 A2) uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5 ;;
 A3) uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c ;;
 *) exit 64 ;;
esac
cd "$stage/source"
sha256sum --quiet -c "$stage/base.sha256"
sha256sum --quiet -c "$stage/release.sha256"
idx=${lane#A}
[[ $(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
exec 9<"/dev/shm/gpu-a${idx}.lock"; flock -n 9 || exit 75
exec 8<"/dev/shm/formal-7a38ffc-${lane}.lock"; flock -n 8 || exit 75
if [[ $lane == A3 ]]; then
    exec 7<"/dev/shm/gemma-full-admission-a3.lock"; flock -n 7 || exit 75
fi
for i in 1 2 3; do
    [[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) ]] || exit 75
    statline=$(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    [[ $statline =~ ^([0-9]+),[[:space:]]*0$ && ${BASH_REMATCH[1]} -le 4 ]] || exit 75
    [[ $i == 3 ]] || sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:/dev/shm/llada-q64-confirm-v1.vEMiNmZE/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PACKED_FULL_CACHE=0
export BDLM_LLADA_REFERENCE=/dev/shm/llada-refs/llada21 TMPDIR=/run
export XDG_CACHE_HOME="$stage/cache-$lane" HF_HOME="$stage/cache-$lane/hf"
export TRITON_CACHE_DIR="$stage/cache-$lane/triton" CUDA_CACHE_PATH="$stage/cache-$lane/cuda"
exec /gs/env/venv-llada/bin/python -Bu -m experiments.t2t.serving_slots.ordered_p.llada_small_release90 "$lane" --skip "$skip"
