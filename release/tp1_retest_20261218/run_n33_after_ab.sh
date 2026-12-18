#!/usr/bin/env bash
# Keep n33 GPU3/4 continuously busy after the short graph A/B. Both lanes
# are direct TP1 runs and do not use gpu-hold.
set -euo pipefail
root=${TP1_ROOT:-/data0/gs/tp1-20261218}
code="$root/code"
runtime=/data0/gs/mixedq-n33-20261209
read -r p3 p4 < "$root/ab/pids"
while kill -0 "$p3" 2>/dev/null || kill -0 "$p4" 2>/dev/null; do sleep 2; done
[[ "$(tr -d '[:space:]' < "$root/ab/llada20/on.exit")" == 0 ]]
[[ "$(tr -d '[:space:]' < "$root/ab/llada21/on.exit")" == 0 ]]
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
gpu3=GPU-8eed03be-71c2-fa8a-5d9e-a883e41b75c5
gpu4=GPU-5116e707-63e1-5d46-e5cf-9732d39f793b
mkdir -p "$root/lanes"
[[ ! -e "$root/lanes/started" ]] || exit 1
touch "$root/lanes/started"

(
    export TP1_CHECKPOINT=/data0/gs/models/LLaDA2.0-mini
    bash "$code/release/tp1_retest_20261218/run_tp1_speed_lane.sh" \
        llada20 "$gpu3" sharegpt wildchat
    export TP1_CHECKPOINT=/data1/model/LLaDA2.1-mini
    bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
        llada21 "$gpu3" longbench
) > "$root/lanes/gpu3.log" 2>&1 &
echo "$!" > "$root/lanes/gpu3.pid"

(
    export TP1_CHECKPOINT=/data1/model/LLaDA2.1-mini
    bash "$code/release/tp1_retest_20261218/run_tp1_speed_lane.sh" \
        llada21 "$gpu4" sharegpt wildchat
    export TP1_CHECKPOINT=/data0/gs/models/LLaDA2.0-mini
    bash "$code/release/tp1_retest_20261218/run_tp1_speed_lane.sh" \
        llada20 "$gpu4" longbench
) > "$root/lanes/gpu4.log" 2>&1 &
echo "$!" > "$root/lanes/gpu4.pid"
