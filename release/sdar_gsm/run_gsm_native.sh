#!/usr/bin/env bash
# Native SDAR SGLang formal GSM8K, under the registered n164 holder lease.
set -euo pipefail
umask 077
gpu=${1:?0|4}; bs=${2:?16|32|64|128|256}; out=${3:?absolute new run directory}
[[ $gpu =~ ^(0|4)$ && $bs =~ ^(1|2|4|8|16|32|64|128|256)$ && $out == /* && ! -e $out ]]
root=${SDAR_ROOT:?}
runtime=${SDAR_RUNTIME:?}
src=${SDAR_NATIVE_SOURCE:?staged repository root}
workload=${GSM_WORKLOAD:?absolute workload JSON}
workload_dir=$(dirname "$workload")
native=$runtime/sglang-upstream-native-059-v1
deps=/data1/project_data/gx-loopep-20261119/fastenv
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
cd "$src"
export CUDA_HOME=/usr/local/cuda
export PATH="$deps/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$src:$workload_dir:$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset SGLANG_EXTERNAL_MODEL_PACKAGE
if [[ -x $native/gcc10/usr/bin/g++-10 ]]; then
    export CXX="$native/gcc10/usr/bin/g++-10" CC="$native/gcc10/usr/bin/gcc-10"
    export NVCC_CCBIN="$CXX"
fi
args=(--workload "$workload" --checkpoint "$root/models/SDAR-8B-Chat-b32"
      --sglang-root "$native/site/sglang" --batch "$bs" --cap 512
      --gpu-memory-gb "${SDAR_GPU_MEMORY_GB:-80}"
      --mem-fraction-static "${SDAR_MEM_FRACTION_STATIC:-0.80}")
if [[ ${SDAR_ALLOW_CAPACITY_OVERFLOW:-0} == 1 ]]; then
    args+=(--allow-capacity-overflow)
fi
if [[ ${SDAR_PAIRED_FIFO_KV_POOL:-0} == 1 ]]; then
    args+=(--paired-fifo-kv-pool)
fi
"$runtime/venv/bin/python" -m release.phase_gate measure -- \
  "$holder" -B -u -m release.sdar_gsm.holder sdar-gsm-native \
    --gpu "$gpu" --python "$native/bootstrap/bin/python" \
    --run-dir "$out" --timeout "${SDAR_TIMEOUT:-86400}" --execute -- "${args[@]}"
