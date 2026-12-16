#!/usr/bin/env bash
# SDAR TPF atlas (180 registered inputs, native + uniform paths) on the n164 NVLink pair (TP2).
# The 8B atlas used the same SGLang traversal; paths and inputs are identical, the model differs.
#
#   run_atlas_sdar.sh CHECKPOINT OUTPUT_PARENT [FIRST LAST]
set -euo pipefail
umask 077
checkpoint=${1:?checkpoint}; out=${2:?fresh absolute output parent}; first=${3:-0}; last=${4:-179}
[[ "$out" == /* && ! -e "$out" && "$first" =~ ^[0-9]+$ && "$last" =~ ^[0-9]+$ && "$last" -lt 180 && "$first" -le "$last" ]]
code=$(cd "$(dirname "$0")/../.." && pwd)
cluster=/data1/project_data/gx-erqw-20261123
runtime=$cluster/runtime/mixedq-srt-1201
checkout=$runtime/sglang-llada-prefill-kv-1204-v1
deps=$runtime/deps-1216/site-packages
deps_path="$deps:$deps/nvidia_cutlass_dsl/python_packages"
package=$runtime/sdar-mixedq-model-v3
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
original=$cluster/runtime/t2t-native-1125/prefix90/samples.json
extension=$cluster/runtime/response-extension-20261201/samples.json
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$runtime/deps-1216:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True SGLANG_FLASHINFER_WORKSPACE_SIZE="${TP2_WORKSPACE:-2147483648}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models MIXEDQ_TP_SIZE=2
export PYTHONPATH="$code:$(dirname "$original"):$package:$checkout/python:$deps_path"
export SDAR_SINGLE_BLOCK=1 SDAR_RIGHT_KV_REFRESH=0 SDAR_GC_OFF=1 SDAR_FAST_VALIDATE=1
export SDAR_LAZY_QUOTE=1 SDAR_PLAN_DP=0 SCHEDULER_SDAR_FAST=1 SCHEDULER_SDAR_BATCH_SAMPLE=1
cd "$code"
mkdir -p "$out"
mapfile -t indices < <(seq "$first" "$last")
args=(-B -u -m experiments.sdar-serving.sglang_atlas --original "$original" --extension "$extension"
      --checkpoint "$checkpoint" --checkout "$checkout" --indices "${indices[@]}"
      --paths native uniform --output "$out/atlas" --device cuda:0 --mode run --allow-gpu)
printf '%s START atlas sdar %s..%s out=%s\n' "$(date -Is)" "$first" "$last" "$out/atlas"
rc=0
"$runtime/venv/bin/python" -m release.phase_gate measure -- \
    "$holder" -B -u -m experiments.sdar-serving.tp2_handoff --python "$runtime/venv/bin/python" \
    --run-dir "$out.holder" --timeout "${TP2_TIMEOUT:-28800}" --execute -- "${args[@]}" \
    >"$out/atlas.launch.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"$out.exit"
printf '%s END   atlas sdar %s..%s rc=%s\n' "$(date -Is)" "$first" "$last" "$rc"
exit "$rc"
