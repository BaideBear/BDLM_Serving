#!/usr/bin/env bash
# Run one qualification, after an existing job releases its GPU and both locks.
set -euo pipefail
umask 077
lane=${1:?A0 or A2}
root=${2:?staged code in tmpfs}
[[ $(hostname -s) == n1 && "$root" =~ ^/dev/shm/request-qual\.[A-Za-z0-9]+$ ]]
[[ $(stat -f -c %T "$root") == tmpfs ]]
case $lane in A0) idx=0;; A2) idx=2;; *) exit 64;; esac
cd "$root"
(sha256sum --quiet -c SHA256SUMS)
# Poll without locking while somebody is using the GPU. Never evict or hold.
uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
nvs=(nvidia-smi -i "$uuid" --format=csv,noheader,nounits)
idle() {
    local ap mem util
    ap=$("${nvs[@]}" --query-compute-apps=pid)
    read -r mem util < <("${nvs[@]}" --query-gpu=memory.used,utilization.gpu | tr -d ,)
    [[ -z "$ap" && $mem -le 4 && $util -eq 0 ]]
}
exec 9<"/dev/shm/gpu-a${idx}.lock" 8<"/dev/shm/formal-7a38ffc-${lane}.lock"
started=$SECONDS
while (( SECONDS-started < 43200 )); do
    if idle && flock -n 9; then
        if flock -n 8; then
            if idle && sleep 2 && idle; then break; fi
            flock -u 8
        fi
        flock -u 9
    fi
    sleep 30
done
(( SECONDS-started < 43200 )) || exit 75
temp="$root/.tmp-$lane"
mkdir -m 700 "$temp"
export HF_HOME="$temp/hf" TMPDIR="$temp" TMP="$temp" TEMP="$temp" XDG_CACHE_HOME="$temp/xdg"
export CUDA_CACHE_PATH="$temp/cuda" TRITON_CACHE_DIR="$temp/triton" TORCHINDUCTOR_CACHE_DIR="$temp/inductor"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export BDLM_LLADA_REFERENCE=/dev/shm/llada-refs/llada21 PACKED_FULL_CACHE=0 CUDA_VISIBLE_DEVICES="$uuid"
export PYTHONPATH="$root:/dev/shm/llada-q64-confirm-v1.vEMiNmZE/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
py=/gs/env/venv-llada/bin/python
ckpt=/gs/models/LLaDA2.1-mini
out="$root/$lane-receipt.json"
printf 'START %s %s %s\n' "$lane" "$uuid" "$(date -u +%FT%TZ)" >&2
if [[ $lane == A0 ]]; then
    args=(llada_open32_run probe --q 8 --p 0/1)
else
    args=(full2b_runner probe --model llada21 --samples /gs/code/samples.json --reference "$BDLM_LLADA_REFERENCE" --index 0 --gpu-uuid "$uuid" --confirm-own-card --gate-control)
fi
mod=${args[0]}
timeout -k 20s 40m "$py" -Bu -m "experiments.t2t.serving_slots.ordered_p.$mod" "${args[@]:1}" \
    --checkpoint "$ckpt" --out "$out" >&2
[[ -s "$out" ]]
cat "$out"
