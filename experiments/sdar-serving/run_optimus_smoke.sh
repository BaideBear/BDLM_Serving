#!/usr/bin/env bash
# Launch two frozen requests to EOS/cap with the actual Optimus engine and scheduler.
set -euo pipefail
umask 077
gpu=${1:?physical GPU}; out=${2:?fresh absolute run folder}
[[ $gpu =~ ^(0|4)$ && $out == /* && ! -e $out ]]
root=${SDAR_ROOT:?}; runtime=${SDAR_RUNTIME:?}; src=${SDAR_OPTIMUS_SOURCE:?}
upstream=$runtime/optimus-native-source-7343a37-1204
py=$runtime/optimus-native-venv-7343a37-1204/bin/python
cd "$upstream"  # Native scheduler resolves its unmodified estimator JSONs against cwd.
export PYTHONPATH="$src:$upstream/engine:$upstream" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
reference=$runtime/fixed-batch-edge-r2-include-zero-n64-h4/b64/n64/1-tuned_decoder_moe/environment.json
test "$(sha256sum "$reference" | cut -d' ' -f1)" = 2099a0157df50f9b39dc8938512c836599ded7e7f5860029350d1adbb0eb25ec
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
"$holder" -B -u -m experiments.sdar-serving.gpu_handoff optimus --gpu "$gpu" \
    --python "$py" --run-dir "$out" --timeout 1800 --execute -- \
    --batch-size 16 --corpus "$root/runtime/response-extension-20261201/samples.json" \
    --reference "$reference" --model-path "$root/models/SDAR-8B-Chat-b32" --upstream "$upstream"
