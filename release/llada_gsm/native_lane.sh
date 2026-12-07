#!/usr/bin/env bash
# Foreground n164 lane. Each configuration takes and restores its own lease.
set -euo pipefail
umask 077
gpu=${1:?physical GPU}; lane=${2:?new lane directory}; shift 2
[[ $gpu =~ ^(0|4)$ && $lane == /* && ! -e $lane && $# -gt 0 ]]
workload=${GSM_WORKLOAD:?registered manifest}
runtime=${SDAR_RUNTIME:?runtime directory}
native=$runtime/sglang-upstream-native-059-v1
deps=/data1/project_data/gx-loopep-20261119/fastenv
repo=$(cd "$(dirname "$0")/../.." && pwd)
export PATH="$deps/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTHONPATH="$repo:$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps/lib/python3.12/site-packages"
export LLADA_GSM_PY="$native/bootstrap/bin/python" LLADA_GSM_MEM_FRACTION=0.80
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export LLADA_GSM_TIMEOUT=86400
unset SGLANG_EXTERNAL_MODEL_PACKAGE
if [[ -x $native/gcc10/usr/bin/g++-10 ]]; then
    export CXX="$native/gcc10/usr/bin/g++-10" CC="$native/gcc10/usr/bin/gcc-10" NVCC_CCBIN="$native/gcc10/usr/bin/g++-10"
fi
mkdir "$lane"
for b; do
    [[ $b =~ ^(16|32|64|128|256)$ ]]
    export LLADA_GSM_NATIVE_RUN_DIR="$lane/bs$b"
    if [[ $b == 256 ]]; then export SGLANG_FLASHINFER_WORKSPACE_SIZE=1073741824; fi
    if bash "$repo/release/llada_gsm/run.sh" --arm native --batch "$b" --gpu "$gpu" \
        --workload "$workload" --checkpoint /data0/ysy/models/LLaDA2.1-mini --output "$lane/bs$b"; then
        printf '%s complete\n' "$b"
    elif grep -Eq 'torch\.(cuda\.)?OutOfMemoryError|CUDA out of memory' "$lane/bs$b/run.log" &&
         python -c 'import json,sys; assert json.load(open(sys.argv[1]))["holder_restored"]' "$lane/bs$b/handoff.json"; then
        printf '%s OOM\n' "$b"
    else
        exit 1
    fi
done
