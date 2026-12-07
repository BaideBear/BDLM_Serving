#!/usr/bin/env bash
# Validate the pinned control/input/checkout before releasing a holder.
set -euo pipefail
umask 077
(( $# >= 4 ))
mode=$1; gpu=$2; out=$3; shift 3
[[ $mode == check || $mode == run ]]
[[ $gpu =~ ^(0|4)$ && $out == /* && ! -e $out ]]
cd "${SDAR_ATLAS_SOURCE:?}"
d=${SDAR_RUNTIME:?}
r=${SDAR_ROOT:?}
checkout=$d/sglang-llada-prefill-kv-1204-v1
export CUDA_HOME=/usr/local/cuda
export PATH="$d/venv/bin:$CUDA_HOME/bin:/data1/project_data/gx-loopep-20261119/fastenv/bin:$PATH"
export PYTHONPATH="$PWD:$d/sdar-mixedq-model-v2:$checkout/python:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages"
export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CXX LD_LIBRARY_PATH
args=(--original "$r/runtime/t2t-native-1125/prefix90/samples.json"
      --extension "$r/runtime/response-extension-20261201/samples.json"
      --checkpoint "$r/models/SDAR-8B-Chat-b32" --checkout "$checkout"
      --source "$r/sources/flowblock-controls" --indices "$@")
CUDA_VISIBLE_DEVICES="" "$d/venv/bin/python" -B -m experiments.sdar-serving.sglang_stock_w2 \
    --mode check "${args[@]}"
if [[ $mode == run ]]; then
    exec /data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python \
        -B -u -m experiments.sdar-serving.gpu_handoff stock-w2 --gpu "$gpu" \
        --python "$d/venv/bin/python" --run-dir "$out" --timeout 7200 --execute -- "${args[@]}"
fi
