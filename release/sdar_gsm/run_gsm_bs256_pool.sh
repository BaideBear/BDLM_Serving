#!/usr/bin/env bash
# Optional BS256-only bounded KV pool.  Not a default/qualified configuration.
set -euo pipefail
umask 077
arm=${1:?native|mixedq}; gpu=${2:?0|4}; pool=${3:?KV token pool}; out=${4:?absolute new run directory}
[[ $arm == native || $arm == mixedq ]]
[[ $gpu =~ ^(0|4)$ && $pool =~ ^[0-9]+$ && $out == /* && ! -e $out ]]
root=${SDAR_ROOT:?}
runtime=${SDAR_RUNTIME:?}
src=${SDAR_NATIVE_SOURCE:-${SDAR_MIXEDQ_SOURCE:?}}
workload=${GSM_WORKLOAD:?absolute workload JSON}
test "$(sha256sum "$workload" | cut -d' ' -f1)" = ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67
workload_dir=$(dirname "$workload")
native=$runtime/sglang-upstream-native-059-v1
deps=/data1/project_data/gx-loopep-20261119/fastenv
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
cd "$src"
export CUDA_HOME=/usr/local/cuda
export PATH="$deps/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ $arm == native ]]; then
    export PYTHONPATH="$src:$workload_dir:$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps/lib/python3.12/site-packages"
    unset SGLANG_EXTERNAL_MODEL_PACKAGE
    if [[ -x $native/gcc10/usr/bin/g++-10 ]]; then
        export CXX="$native/gcc10/usr/bin/g++-10" CC="$native/gcc10/usr/bin/gcc-10"
        export NVCC_CCBIN="$CXX"
    fi
    args=(--workload "$workload" --checkpoint "$root/models/SDAR-8B-Chat-b32"
          --sglang-root "$native/site/sglang" --batch 256 --cap 512
          --bs256-kv-pool "$pool" --gpu-memory-gb "${SDAR_GPU_MEMORY_GB:-80}"
          --mem-fraction-static "${SDAR_MEM_FRACTION_STATIC:-0.80}")
    py=$native/bootstrap/bin/python
else
    checkout=$runtime/sglang-llada-prefill-kv-1204-v1
    model=$runtime/sdar-mixedq-model-v2
    export PYTHONPATH="$src:$workload_dir:$model:$checkout/python:$deps/lib/python3.12/site-packages"
    export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
    unset CXX LD_LIBRARY_PATH
    args=(--workload "$workload" --checkpoint "$root/models/SDAR-8B-Chat-b32"
          --checkout "$checkout" --batch 256 --cap 512
          --bs256-kv-pool "$pool" --headroom-percent 0
          --timing "${SDAR_TIMING:?}" --timing-sha256 "${SDAR_TIMING_SHA256:?}"
          --gains "${SDAR_GAINS:?}" --gains-sha256 "${SDAR_GAINS_SHA256:?}"
          --atlas-sha256 "${SDAR_ATLAS_SHA256:?}"
          --gpu-memory-gb "${SDAR_GPU_MEMORY_GB:-80}"
          --mem-fraction-static 0.80)
    py=$runtime/venv/bin/python
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
CUDA_VISIBLE_DEVICES="" "$py" -B -m release.sdar_gsm.cli \
    "${args[@]}" --mode plan --arm "$arm" --output "$tmp/plan" >/dev/null
rm -rf "$tmp"
trap - EXIT
exec "$runtime/venv/bin/python" -m release.phase_gate measure -- \
    "$holder" -B -u -m release.sdar_gsm.holder "sdar-gsm-$arm" \
    --gpu "$gpu" --python "$py" --run-dir "$out" \
    --timeout "${SDAR_TIMEOUT:-86400}" --execute -- "${args[@]}"
