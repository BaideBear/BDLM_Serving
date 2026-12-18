#!/usr/bin/env bash
# After the validated TP2 two-model queue exits, release the n164 holders
# immediately and keep GPU0/4 busy with direct single-GPU TP1 retests.
set -euo pipefail
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp1-20261218
tp2=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261217-efficiency-v1
code="$tp2/code"
handoff=${TP2_HANDOFF_PID:-219636}
while kill -0 "$handoff" 2>/dev/null; do sleep 2; done
grep -q "END wildchat-llada21-native rc=0" "$tp2/sweeps-v1/progress.log"
(
    cd /data1/project_data/gx-megrez-20261122/gpu-holders
    ./gpu-hold stop 0
    ./gpu-hold stop 4
)
u0=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb
u4=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
for _ in $(seq 1 120); do
    m0=$(nvidia-smi -i "$u0" --query-gpu=memory.used --format=csv,noheader,nounits)
    m4=$(nvidia-smi -i "$u4" --query-gpu=memory.used --format=csv,noheader,nounits)
    if (( m0 < 64 && m4 < 64 )); then break; fi
    sleep 1
done
export TP1_ROOT="$root" TP1_CODE="$code"
mkdir -p "$root/lanes"
[[ ! -e "$root/lanes/started" ]] || exit 1
touch "$root/lanes/started"

(
    bash "$code/release/tp1_retest_20261218/run_tp1_speed_lane.sh" \
        llada21 "$u0" longbench
    bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
        llada20 "$u0" sharegpt
    bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
        llada21 "$u0" sharegpt
) > "$root/lanes/gpu0.log" 2>&1 &
echo "$!" > "$root/lanes/gpu0.pid"

(
    bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
        llada21 "$u4" wildchat
    bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
        llada20 "$u4" longbench
    bash "$code/release/tp1_retest_20261218/run_tp1_slo_lane.sh" \
        llada20 "$u4" wildchat
) > "$root/lanes/gpu4.log" 2>&1 &
echo "$!" > "$root/lanes/gpu4.pid"
