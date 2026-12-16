#!/usr/bin/env bash
# n33 GPU2, no holder. The running dispatcher finishes the first batch (0.75, 0.70, 0.80 of
# the four extra tasks); the next dispatcher runs the extension tail (0.80 remainder, 0.75,
# 0.70 of GSM8K / HumanEval / MBPP / IFEval); then the BS16 / BS64 threshold speed arms.
set -u
quality=/data0/gs/mixedq-n33-20261209/runs/threshold-plateau-quality-20261216-v1
stage=/data0/gs/mixedq-n33-20261209/runs/threshold-plateau-speed-20261216-v1
pid=$(cat "$quality/lanes/dispatch-gpu2.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
while pgrep -f "launch.sh n33 2 " >/dev/null; do sleep 10; done
cd "$quality"
nohup bash dispatch.sh n33 2 >lanes/dispatch-gpu2-ext.log 2>&1 </dev/null &
pid=$!
echo "$pid" > lanes/dispatch-gpu2-ext.pid
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
while pgrep -f "launch.sh n33 2 " >/dev/null; do sleep 10; done
cd "$stage"
rc=0
for attempt in $(seq 1 90); do
    rc=0
    bash run-threshold-lane.sh n33 2 >>n33-gpu2.threshold.log 2>&1 || rc=$?
    ((rc == 15)) || break
    printf '%s GPU2 busy, waiting\n' "$(date -Is)" >>n33-gpu2.threshold.log
    sleep 60
done
echo "$rc" > n33-gpu2.threshold.exit
