#!/usr/bin/env bash
# After an existing n33 lane exits, reuse its card for one unassigned SLO panel.
# Usage: run_n33_backfill.sh WAIT_PID GPU_UUID MODEL CORPUS
set -euo pipefail
wait_pid=${1:?waiting process id}
gpu=${2:?gpu UUID}
model=${3:?model}
corpus=${4:?corpus}
root=${TP1_ROOT:-/data0/gs/tp1-20261218}
code="$root/code"
runtime=/data0/gs/mixedq-n33-20261209
export TMPDIR="$root/tmp" TMP="$root/tmp" TEMP="$root/tmp"
export TRITON_CACHE_DIR="$root/triton-cache"
export TP1_ROOT="$root" TP1_CODE="$code" TP1_RUNTIME="$runtime"
export TP1_DEPS="$runtime/venv/lib/python3.12/site-packages"
export TP1_CHECKOUT="$runtime/sglang-llada-prefill-kv-1204-v1"
export TP1_CUDA_HOME=/usr/local/cuda-12.6
export TP1_SHAREGPT="$runtime/sharegpt/manifest.json"
export TP1_WILDCHAT="$runtime/runs/longbench-1024-20261211/input/wildchat-1024.json"
export TP1_LONGBENCH="$runtime/runs/longbench-1024-20261211/input/longbench-1024.json"
export TP1_TPF20="$runtime/runs/llada-threshold-sweep-20261212.76lfLW/llada20/atlas180"
case "$model" in
    llada20) export TP1_CHECKPOINT="${TP1_CHECKPOINT:-/data0/gs/models/LLaDA2.0-mini}" ;;
    llada21) export TP1_CHECKPOINT="${TP1_CHECKPOINT:-/data1/model/LLaDA2.1-mini}" ;;
    *) exit 2 ;;
esac
case "$gpu" in
    GPU-8eed03be-71c2-fa8a-5d9e-a883e41b75c5|GPU-5116e707-63e1-5d46-e5cf-9732d39f793b) ;;
    *) exit 2 ;;
esac
while kill -0 "$wait_pid" 2>/dev/null; do sleep 2; done
marker="$root/lanes/backfill-${gpu}.started"
[[ ! -e "$marker" ]] || exit 1
touch "$marker"
bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
    "$model" "$gpu" "$corpus"
