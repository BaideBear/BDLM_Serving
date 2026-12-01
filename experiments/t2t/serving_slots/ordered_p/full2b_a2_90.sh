#!/usr/bin/env bash
# Dedicated A2-only LLaDA Q64 full2b frozen90 run.
# Foreground only: no holder, no reservation, no other card is touched.
set -euo pipefail
umask 077

root=${1:?staged code in tmpfs}
[[ $(hostname -s) == n1 ]]
[[ "$root" =~ ^/dev/shm/request-qual\.[A-Za-z0-9]+$ ]]
[[ $(stat -f -c %T "$root") == tmpfs ]]
cd "$root"
sha256sum --quiet -c SHA256SUMS

idx=2
uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5" ]]
nvs=(nvidia-smi -i "$uuid" --format=csv,noheader,nounits)
idle() {
    local ap mem util
    ap=$("${nvs[@]}" --query-compute-apps=pid)
    read -r mem util < <("${nvs[@]}" --query-gpu=memory.used,utilization.gpu | tr -d ,)
    [[ -z "$ap" && $mem -le 4 && $util -eq 0 ]]
}

exec 9<"/dev/shm/gpu-a${idx}.lock" 8<"/dev/shm/formal-7a38ffc-A2.lock"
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

temp="$root/.tmp-A2-90-$(date +%s)"
mkdir -m 700 "$temp"
export HF_HOME="$temp/hf" TMPDIR="$temp" TMP="$temp" TEMP="$temp" XDG_CACHE_HOME="$temp/xdg"
export CUDA_CACHE_PATH="$temp/cuda" TRITON_CACHE_DIR="$temp/triton" TORCHINDUCTOR_CACHE_DIR="$temp/inductor"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PACKED_FULL_CACHE=0
export BDLM_LLADA_REFERENCE=/dev/shm/llada-refs/llada21
export CUDA_VISIBLE_DEVICES="$uuid"
export PYTHONPATH="$root:/dev/shm/llada-q64-confirm-v1.vEMiNmZE/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"

py=/gs/env/venv-llada/bin/python
ckpt=/gs/models/LLaDA2.1-mini
out="$root/A2-90"
[[ ! -e "$out" ]]
printf 'RUN START A2 %s %s %s\n' "$uuid" "$(date -u +%FT%TZ)" "$out" >&2
timeout -k 30s 10h "$py" -Bu -m \
  experiments.t2t.serving_slots.ordered_p.full2b_runner run \
  --model llada21 \
  --checkpoint "$ckpt" \
  --samples /gs/code/samples.json \
  --reference "$BDLM_LLADA_REFERENCE" \
  --indices 0-89 \
  --out "$out" \
  --gpu-uuid "$uuid" \
  --confirm-own-card \
  --skip-idle-check
printf 'RUN DONE A2 %s\n' "$(date -u +%FT%TZ)" >&2
