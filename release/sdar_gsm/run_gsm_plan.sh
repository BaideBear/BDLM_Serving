#!/usr/bin/env bash
# CPU-only plan/capacity/caliber preflight.  Never starts CUDA.
set -euo pipefail
umask 077
arm=${1:?native|mixedq}; bs=${2:?16|32|64|128|256}; out=${3:?absolute new directory}
[[ $arm == native || $arm == mixedq ]]
[[ $bs =~ ^(16|32|64|128|256)$ ]]
[[ $out == /* && ! -e $out ]]
root=${SDAR_ROOT:?}
runtime=${SDAR_RUNTIME:?}
src=${SDAR_NATIVE_SOURCE:-${SDAR_MIXEDQ_SOURCE:?}}
workload=${GSM_WORKLOAD:?absolute workload JSON}
workload_dir=$(dirname "$workload")
native=$runtime/sglang-upstream-native-059-v1
deps=/data1/project_data/gx-loopep-20261119/fastenv
cd "$src"
export PYTHONPATH="$src:$workload_dir:$deps/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
args=(--mode plan --arm "$arm" --batch "$bs" --cap 512
      --workload "$workload" --checkpoint "$root/models/SDAR-8B-Chat-b32"
      --output "$out" --gpu-memory-gb "${SDAR_GPU_MEMORY_GB:-80}"
      --mem-fraction-static "${SDAR_MEM_FRACTION_STATIC:-0.80}")
if [[ $arm == native ]]; then
    args+=(--sglang-root "$native/site/sglang")
fi
"${SDAR_PYTHON:-/data1/project_data/gx-loopep-20261119/fastenv/bin/python}" \
    -B -m release.sdar_gsm.cli "${args[@]}"
