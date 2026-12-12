#!/usr/bin/env bash
# SDAR Mixed-Q formal GSM8K, under the registered n164 holder lease.
set -euo pipefail
umask 077
gpu=${1:?0|4}; bs=${2:?16|32|64|128|256}; out=${3:?absolute new run directory}
[[ $gpu =~ ^(0|4)$ && $bs =~ ^(1|2|4|8|16|32|64|128|256)$ && $out == /* && ! -e $out ]]
root=${SDAR_ROOT:?}
runtime=${SDAR_RUNTIME:?}
src=${SDAR_MIXEDQ_SOURCE:?staged repository root}
workload=${GSM_WORKLOAD:?absolute workload JSON}
workload_dir=$(dirname "$workload")
checkout=$runtime/sglang-llada-prefill-kv-1204-v1
model=$runtime/sdar-mixedq-model-v2
deps=/data1/project_data/gx-loopep-20261119/fastenv
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
cd "$src"
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$deps/bin:$PATH"
export PYTHONPATH="$src:$workload_dir:$model:$checkout/python:$deps/lib/python3.12/site-packages"
export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SDAR_SINGLE_BLOCK="${SDAR_SINGLE_BLOCK:-1}"
export SDAR_RIGHT_KV_REFRESH="${SDAR_RIGHT_KV_REFRESH:-0}"
export SDAR_GC_OFF="${SDAR_GC_OFF:-1}" SDAR_FAST_VALIDATE="${SDAR_FAST_VALIDATE:-1}"
export SCHEDULER_SDAR_FAST="${SCHEDULER_SDAR_FAST:-1}" SCHEDULER_SDAR_BATCH_SAMPLE="${SCHEDULER_SDAR_BATCH_SAMPLE:-1}"
export SDAR_LAZY_QUOTE="${SDAR_LAZY_QUOTE:-1}" SDAR_PLAN_DP="${SDAR_PLAN_DP:-0}"
unset CXX LD_LIBRARY_PATH
args=(--workload "$workload" --checkpoint "$root/models/SDAR-8B-Chat-b32"
      --checkout "$checkout" --batch "$bs" --cap 512
      --timing "${SDAR_TIMING:?}" --timing-sha256 "${SDAR_TIMING_SHA256:?}"
      --gains "${SDAR_GAINS:?}" --gains-sha256 "${SDAR_GAINS_SHA256:?}"
      --atlas-sha256 "${SDAR_ATLAS_SHA256:?}"
      --headroom-percent 0
      --gpu-memory-gb "${SDAR_GPU_MEMORY_GB:-80}"
      --mem-fraction-static "${SDAR_MEM_FRACTION_STATIC:-0.80}")
[[ ${SDAR_HEADROOM_PERCENT:-0} == 0 ]] || {
    echo "this round pins SDAR Mixed-Q headroom at 0% (soft Q budget retained)" >&2
    exit 2
}
if [[ -n ${MIXEDQ_WARMUP_COUNT:-} ]]; then
    args+=(--warmup-count "$MIXEDQ_WARMUP_COUNT")
fi
if [[ ${SDAR_ALLOW_CAPACITY_OVERFLOW:-0} == 1 ]]; then
    args+=(--allow-capacity-overflow)
fi
if [[ -n ${SDAR_BS256_KV_POOL:-} ]]; then
    [[ "$bs" == 256 && "$SDAR_BS256_KV_POOL" =~ ^[0-9]+$ ]]
    args+=(--bs256-kv-pool "$SDAR_BS256_KV_POOL")
elif [[ ${SDAR_PAIRED_FIFO_KV_POOL:-0} == 1 ]]; then
    args+=(--paired-fifo-kv-pool)
fi
"$runtime/venv/bin/python" -m release.phase_gate measure -- \
  "$holder" -B -u -m release.sdar_gsm.holder sdar-gsm-mixedq \
    --gpu "$gpu" --python "$runtime/venv/bin/python" \
    --run-dir "$out" --timeout "${SDAR_TIMEOUT:-86400}" --execute -- "${args[@]}"
