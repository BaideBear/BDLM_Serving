#!/usr/bin/env bash
# A2/A3 per-lane guard.  No local log; stdout/stderr are the relay stream.
set -euo pipefail
umask 077
lane=${1:?A2 or A3}; stage=${2:?stage}; mode=${3:?preflight|run}; pre=${4:-}; limit=${5:-}; rest=${6:-}
case $lane in
  A2) idx=2; uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5 ;;
  A3) idx=3; uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c ;;
  *) echo "unknown lane $lane" >&2; exit 64 ;;
esac
[[ "$stage" =~ ^/dev/shm/llada-clean-open-A[23]\.[a-zA-Z0-9]+$ ]] || exit 64
[[ "$(hostname -s)" == n1 ]]
[[ $(stat -f -c %T "$stage") == tmpfs ]]
r="$stage/cache"; mkdir -m 700 -p "$r/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$r/tmp" TMP="$r/tmp" TEMP="$r/tmp"
export HF_HOME="$r/hf" XDG_CACHE_HOME="$r/xdg" CUDA_CACHE_PATH="$r/cuda"
export TRITON_CACHE_DIR="$r/triton" TORCHINDUCTOR_CACHE_DIR="$r/inductor"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
old=/dev/shm/llada-q64-confirm-v1.vEMiNmZE
export PYTHONPATH="$stage/source:$old/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=/dev/shm/llada-refs/llada21
cd "$stage/source"
sha256sum --quiet -c "$stage/source.sha256"
py=/gs/env/venv-llada/bin/python
mod=experiments.t2t.serving_slots.ordered_p.llada_clean_open_run
args=(--lane "$lane" --checkpoint /gs/models/LLaDA2.1-mini
      --frozen-p "$stage/frozen-p.json" --samples /gs/code/samples.json
      --reference /dev/shm/llada-refs/llada21)
env CUDA_VISIBLE_DEVICES= "$py" -B -m "$mod" check "${args[@]}" >/dev/null
[[ "$(nvidia-smi -i "$uuid" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
exec 9<"/dev/shm/gpu-a${idx}.lock"; flock -n 9 || { echo "BUSY gpu-a${idx}" >&2; exit 75; }
exec 8<"/dev/shm/formal-7a38ffc-${lane}.lock"; flock -n 8 || { echo "BUSY formal-${lane}" >&2; exit 75; }
for trial in 1 2 3; do
  apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
  read -r mem util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  if [[ -n "$apps" || "$mem" -gt 4 || "$util" != 0 ]]; then echo "BUSY compute=$apps mem=$mem util=$util" >&2; exit 75; fi
  [[ "$trial" == 3 ]] || sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid"
printf 'START lane=%s gpu=%s physical_index=%s pid=%s mode=%s rest=%s utc=%s\n' \
  "$lane" "$uuid" "$idx" "$$" "$mode" "$rest" "$(date -u +%FT%TZ)" >&2
if [[ "$mode" == preflight ]]; then
  exec "$py" -Bu -m "$mod" preflight "${args[@]}"
elif [[ "$mode" == run ]]; then
  [[ -n "$pre" && -f "$pre" ]] || { echo "missing preflight" >&2; exit 64; }
  if [[ -n "$rest" ]]; then
    exec "$py" -Bu -m experiments.t2t.serving_slots.ordered_p.llada_clean_open_run_rest \
      run "${args[@]}" --preflight-json "$pre" --rest "$rest"
  elif [[ -n "$limit" ]]; then
    exec "$py" -Bu -m "$mod" run "${args[@]}" --preflight-json "$pre" --limit "$limit"
  else
    exec "$py" -Bu -m "$mod" run "${args[@]}" --preflight-json "$pre"
  fi
fi
exit 64
