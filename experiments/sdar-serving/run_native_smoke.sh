#!/usr/bin/env bash
# Default is qualification; a formal FIFO requires a successful smoke receipt.
set -euo pipefail
umask 077
gpu=${1:?physical GPU}; run=${2:?absolute new run directory}; kind=native-smoke; bs=16; seconds=1800
if [[ $# == 4 ]]; then
    smoke=$3; bs=$4
    [[ $smoke == /* && $bs =~ ^(16|32|64|128|256)$ ]]
    kind=native-fifo; seconds=86400
else
    [[ $# == 2 ]]
fi
[[ $gpu == 0 || $gpu == 4 ]]
[[ $run == /* && ! -e $run ]]
root=${SDAR_ROOT:?experiment root}
d=${SDAR_RUNTIME:?runtime root}
src=${SDAR_NATIVE_SOURCE:?staged source}
native=$d/sglang-upstream-native-059-v1
deps=/data1/project_data/gx-loopep-20261119/fastenv
cd "$src"
export PYTHONPATH="$src:$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH="$deps/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
if [[ -x $native/gcc10/usr/bin/g++-10 ]]; then
    export CXX="$native/gcc10/usr/bin/g++-10" CC="$native/gcc10/usr/bin/gcc-10"
    export NVCC_CCBIN="$CXX"
fi
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
if [[ $kind == native-fifo ]]; then
    "$holder" -B -m experiments.sdar-serving.audit_native_smoke "$smoke"
fi
graph_args=()
case "${SDAR_DISABLE_CUDA_GRAPH:-0}" in
    0) ;;
    1) graph_args+=(--disable-cuda-graph) ;;
    *) exit 2 ;;
esac
if [[ -n ${SDAR_MEM_FRACTION_STATIC:-} ]]; then
    graph_args+=(--mem-fraction-static "$SDAR_MEM_FRACTION_STATIC")
fi
"$holder" -B -u -m experiments.sdar-serving.gpu_handoff "$kind" --gpu "$gpu" \
    --python "$native/bootstrap/bin/python" --run-dir "$run" --timeout "$seconds" --execute -- \
    --corpus "$root/runtime/response-extension-20261201/samples.json" \
    --checkpoint "$root/models/SDAR-8B-Chat-b32" --sglang-root "$native/site/sglang" --batch-size "$bs" \
    --client-backlog "${SDAR_CLIENT_BACKLOG:-0}" "${graph_args[@]}"
if [[ $kind == native-smoke ]]; then
    "$holder" -B -m experiments.sdar-serving.audit_native_smoke "$run"
fi
