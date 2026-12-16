#!/usr/bin/env bash
# LLaDA 2.1 TimeDB speed sampling on the n164 NVLink pair (TP2).
#
#   run_timedb_llada.sh OUTPUT_DIR [WARMUP] [REPEATS]
#
# The grid is the 12-11 supplement: n<=64 at 1,2,3 and step 4 from 4 to 64; n>64 step 16 to
# 256 (31 batches). Up to 200 spread cases per batch (<= 200), fixed prompts from seed
# 20261203 with prompt length 32 and generation cap 512. The response atlas (TPF) is unchanged.
set -euo pipefail
umask 077
out=${1:?fresh absolute output directory}; warmup=${2:-3}; repeats=${3:-10}
[[ "$out" == /* && ! -e "$out" ]]
code=$(cd "$(dirname "$0")/../.." && pwd)
cluster=/data1/project_data/gx-erqw-20261123
runtime=$cluster/runtime/mixedq-srt-1201
checkout=$runtime/sglang-llada-prefill-kv-1204-v1
deps=$runtime/deps-1216/site-packages
deps_path="$deps:$deps/nvidia_cutlass_dsl/python_packages"
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
checkpoint=${LLADA_CHECKPOINT:-/data1/model/LLaDA2.1-mini}
batches=(1 2 3 4 8 12 16 20 24 28 32 36 40 44 48 52 56 60 64 80 96 112 128 144 160 176 192 208 224 240 256)
export CUDA_HOME=/usr/local/cuda
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$runtime/deps-1216:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True SGLANG_FLASHINFER_WORKSPACE_SIZE="${TP2_WORKSPACE:-2147483648}"
unset SGLANG_EXTERNAL_MODEL_PACKAGE
cd "$code"
mkdir -p "$(dirname "$out")"
(cd "$code" && sha256sum tools/mixedq_timedb_profile.py tools/mixedq_timedb.py tools/mixedq_llada_runner.py \
    bdlm_serving/runtime/mixedq_request_srt.py bdlm_serving/runtime/mixedq_backends.py \
    bdlm_serving/runtime/mixedq_srt.py bdlm_serving/runtime/mixedq_request.py bdlm_serving/runtime/mixedq_tp.py \
    experiments/sdar-serving/timedb_case.py experiments/gemma-serving/native_fifo.py \
    release/quality_recovery_20261211/llada.py > "$out.code.sha256")
digest=$(sha256sum "$out.code.sha256" | cut -d' ' -f1)
export PYTHONPATH="$code:$checkout/python:$deps_path" MIXEDQ_TP_SIZE=2
args=(-B -u -m tools.mixedq_timedb_profile llada21 --suite spread --per-batch-case-limit 200
      --requests "${batches[@]}" --checkpoint "$checkpoint" --checkout "$checkout" --out "$out"
      --project-sources "$digest" --seed 20261203 --prompt-length 32 --warmup "$warmup" --repeats "$repeats")
printf '%s START timedb llada21 warmup=%s repeats=%s out=%s\n' "$(date -Is)" "$warmup" "$repeats" "$out"
rc=0
"$runtime/venv/bin/python" -m release.phase_gate measure -- \
    "$holder" -B -u -m experiments.sdar-serving.tp2_handoff --python "$runtime/venv/bin/python" \
    --run-dir "$out.holder" --timeout "${TP2_TIMEOUT:-28800}" --execute -- "${args[@]}" \
    >"$out.launch.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"$out.exit"
printf '%s END timedb llada21 rc=%s\n' "$(date -Is)" "$rc"
exit "$rc"
