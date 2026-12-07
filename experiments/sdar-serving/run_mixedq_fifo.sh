#!/usr/bin/env bash
# MODE GPU MAX_REQUESTS MARGIN OUTPUT: check on CPU, run under the holder lease.
set -euo pipefail
umask 077
[[ $# == 5 ]]
mode=$1; gpu=$2; bs=$3; pct=$4; out=$5
[[ $mode == check || $mode == run ]]
[[ $gpu =~ ^(0|4)$ && $bs =~ ^(16|32|64|128|256)$ && $pct =~ ^(0|10|20|30)$ ]]
[[ $out == /* && ! -e $out ]]
root=${SDAR_ROOT:?}; runtime=${SDAR_RUNTIME:?}; src=${SDAR_MIXEDQ_SOURCE:?}
cd "$src"
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:/data1/project_data/gx-loopep-20261119/fastenv/bin:$PATH"
checkout=$runtime/sglang-llada-prefill-kv-1204-v1
export PYTHONPATH="$src:$runtime/sdar-mixedq-model-v2:$checkout/python:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages"
export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CXX LD_LIBRARY_PATH
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
py=$runtime/venv/bin/python
args=(--batch "$bs" --headroom-percent "$pct" --checkpoint "$root/models/SDAR-8B-Chat-b32"
      --checkout "$checkout" --corpus "$root/runtime/response-extension-20261201/samples.json"
      --reference "$runtime/fixed-batch-edge-r2-include-zero-n64-h4/b64/n64/1-tuned_decoder_moe/environment.json"
      --timing "${SDAR_TIMING:?}" --timing-sha256 "${SDAR_TIMING_SHA256:?}"
      --gains "${SDAR_GAINS:?}" --gains-sha256 "${SDAR_GAINS_SHA256:?}"
      --atlas-sha256 "${SDAR_ATLAS_SHA256:?}")
CUDA_VISIBLE_DEVICES="" "$py" -B -m experiments.sdar-serving.mixedq_cli \
    "${args[@]}" --mode check --output "$out"
if [[ $mode == run ]]; then
    exec "$holder" -B -u -m experiments.sdar-serving.gpu_handoff mixedq-fifo \
        --gpu "$gpu" --python "$py" --run-dir "$out" --timeout 86400 --execute -- "${args[@]}"
fi
