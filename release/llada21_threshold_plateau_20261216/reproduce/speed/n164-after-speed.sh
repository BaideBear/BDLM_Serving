#!/usr/bin/env bash
# When the n164 GPU4 speed lane ends, the same card joins the quality plan from the far end.
set -u
stage=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-speed-20261216-v1
quality=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-quality-20261216-v1
pid=$(cat "$stage/n164-gpu4.threshold.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
cd "$quality"
setsid nohup bash dispatch.sh n164 4 >lanes/dispatch-gpu4.log 2>&1 </dev/null &
echo $! > lanes/dispatch-gpu4.pid
