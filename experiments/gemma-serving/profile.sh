#!/usr/bin/env bash
# n164: handed-off H800, real Gemma decoder, private CPU snapshots.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?GPU} n=${2:?batch} rows=${3:?row ceiling} cases=${4:?shape count} label=${5:?run name}
[[ $gpu == 0 || $gpu == 4 ]]
[[ $n =~ ^(2|4|8|16|32|64)$ && $label =~ ^[a-zA-Z0-9_-]+$ ]]
d=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
r=/data1/project_data/gx-erqw-20261123
deps=/data1/project_data/gx-loopep-20261119/fastenv
export GPU="$gpu" MIXEDQ_PY="$d/venv/bin/python" MIXEDQ_ENTRY=tools.mixedq_timedb_profile
export CHECKPOINT="$r/models/diffusiongemma-cd40195" SGLANG_CHECKOUT="$d/sglang-gemma-index-slots-1203-v1"
export PATH="$deps/bin:$PATH" PYTHONPATH="$SGLANG_CHECKOUT/python:$r/runtime/diffusiongemma-native-20261125/deps:$deps/lib/python3.12/site-packages"
export BACKEND_TIMEOUT=7200 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang PYTORCH_ALLOC_CONF=expandable_segments:True
export TIMEDB_SUITE=spread TIMEDB_REQUEST_COUNTS="$n" TIMEDB_PER_BATCH_CASE_LIMIT="$cases"
export TIMEDB_PROMPT_LENGTH=256 TIMEDB_SETTLE_GEMMA_HEAD=1 TIMEDB_REUSE_COHORT=1 TIMEDB_PREPARE_BATCH=8
export TIMEDB_PROFILE_ROW_LIMIT="$rows" TIMEDB_HIGH_LOAD_ABORT_MS=8000 TIMEDB_SEED=20261203
export TIMEDB_CONDITIONING_WORKSPACE_ROWS="$rows" TIMEDB_CONDITIONING_CHUNK_ROWS=256 TIMEDB_SNAPSHOT_STORAGE=cpu
export TIMEDB_WARMUP=3 TIMEDB_REPEATS=10 RESULT_DIR="$d/$label-h$gpu"
if [[ -n ${TIMEDB_SHAPE_MANIFEST:-} ]]; then
    : "${TIMEDB_INPUT_MANIFEST:?exact replay requires the original inputs}"
    export TIMEDB_SUITE=smoke
    unset TIMEDB_REQUEST_COUNTS TIMEDB_PER_BATCH_CASE_LIMIT
fi
bash tools/mixedq_h800_screen.sh gemma
"$MIXEDQ_PY" -m tools.mixedq_timedb build "$RESULT_DIR/profile" --out "$RESULT_DIR/stats"
