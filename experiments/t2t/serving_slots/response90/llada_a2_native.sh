#!/usr/bin/env bash
# A2 (physical GPU 2) kernel sampling: native/random paths with per-decision scans.
set -euo pipefail
stage=${1:?stage dir under /dev/shm/response90}
shift
uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
[[ "$(hostname -s)" == n1 ]]
[[ "$stage" == /dev/shm/response90/* ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="$stage/tmp" TMP="$stage/tmp" TEMP="$stage/tmp"
export HF_HOME="$stage/hf" XDG_CACHE_HOME="$stage/xdg" CUDA_CACHE_PATH="$stage/cuda"
export TRITON_CACHE_DIR="$stage/triton" TORCHINDUCTOR_CACHE_DIR="$stage/inductor"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
expected=$(nvidia-smi -i "$uuid" --query-gpu=uuid --format=csv,noheader)
[[ "$expected" == "$uuid" ]]
apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$apps" ]] || { echo "BUSY pid=$apps" >&2; exit 75; }
export CUDA_VISIBLE_DEVICES="$uuid"
cd "$stage/source"
export PYTHONPATH="$stage/source:/gs/env/fixed-baseline-deps"
exec /gs/env/venv-llada/bin/python -B -m \
  experiments.t2t.serving_slots.response90.llada_smoke A2 "$@"
