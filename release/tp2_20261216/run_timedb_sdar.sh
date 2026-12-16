#!/usr/bin/env bash
# SDAR speed sampling (TimeDB) on the n164 NVLink pair (TP2), same flow as SDAR 8B.
#
#   run_timedb_sdar.sh CHECKPOINT OUTPUT_PARENT [WARMUP] [REPEATS]
#
# Three independent spread profiles, up to 200 cases per batch each:
#   head       ordinary snapshot after the first Q32 payment (head / writeback phases)
#   joint      --sdar-first-open: only vectors with a legal tail (first observed Q64)
#   staggered  --sdar-first-open --sdar-staggered-open: frozen head requests while others
#              progress to a legal gate (closing phase)
# The four profiles are compiled with tools.mixedq_timedb build and policy_timing.
set -euo pipefail
umask 077
checkpoint=${1:?checkpoint}; out=${2:?fresh absolute output parent}; warmup=${3:-3}; repeats=${4:-10}
[[ "$out" == /* && ! -e "$out" ]]
code=$(cd "$(dirname "$0")/../.." && pwd)
cluster=/data1/project_data/gx-erqw-20261123
runtime=$cluster/runtime/mixedq-srt-1201
checkout=$runtime/sglang-llada-prefill-kv-1204-v1
deps=$runtime/deps-1216/site-packages
deps_path="$deps:$deps/nvidia_cutlass_dsl/python_packages"
package=$runtime/sdar-mixedq-model-v3
manifest=$runtime/sdar-timedb-reg1207/inputs-v1/input_manifest.jsonl
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$runtime/deps-1216:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True SGLANG_FLASHINFER_WORKSPACE_SIZE="${TP2_WORKSPACE:-2147483648}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models MIXEDQ_TP_SIZE=2
export PYTHONPATH="$code:$(dirname "$manifest"):$package:$checkout/python:$deps_path"
export SDAR_SINGLE_BLOCK=1 SDAR_RIGHT_KV_REFRESH=0 SDAR_GC_OFF=1 SDAR_FAST_VALIDATE=1
export SDAR_LAZY_QUOTE=1 SDAR_PLAN_DP=0 SCHEDULER_SDAR_FAST=1 SCHEDULER_SDAR_BATCH_SAMPLE=1
cd "$code"
mkdir -p "$(dirname "$out")"
(cd "$code" && sha256sum tools/mixedq_timedb_profile.py tools/mixedq_timedb.py tools/mixedq_llada_runner.py \
    bdlm_serving/runtime/mixedq_request_srt.py bdlm_serving/runtime/mixedq_backends.py \
    bdlm_serving/runtime/mixedq_srt.py bdlm_serving/runtime/mixedq_tp.py \
    experiments/sdar-serving/timedb_case.py experiments/sdar-serving/srt_wave.py \
    experiments/gemma-serving/native_fifo.py "$package/mixedq_sdar_models/sdar.py" \
    "$package/mixedq_sdar_models/sdar_moe.py" > "$out.code.sha256")
digest=$(sha256sum "$out.code.sha256" | cut -d' ' -f1)

run_one() {
    local name=$1; shift
    local target=$out/$name
    local args=(-B -u -m tools.mixedq_timedb_profile sdar --checkpoint "$checkpoint" --checkout "$checkout"
        --out "$target" --project-sources "$digest" --suite spread --seed 20261203 --case-limit 100
        --prompt-length 32 --warmup "$warmup" --repeats "$repeats" --input-manifest "$manifest"
        --per-batch-case-limit 200 "$@")
    printf '%s START timedb sdar %s warmup=%s repeats=%s out=%s\n' "$(date -Is)" "$name" "$warmup" "$repeats" "$target"
    local rc=0
    "$runtime/venv/bin/python" -m release.phase_gate measure -- \
        "$holder" -B -u -m experiments.sdar-serving.tp2_handoff --python "$runtime/venv/bin/python" \
        --run-dir "$target.holder" --timeout "${TP2_TIMEOUT:-28800}" --execute -- "${args[@]}" \
        >"$target.launch.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$target.exit"
    printf '%s END   timedb sdar %s rc=%s\n' "$(date -Is)" "$name" "$rc"
    return "$rc"
}

run_one head
run_one joint --sdar-first-open
run_one staggered --sdar-first-open --sdar-staggered-open
