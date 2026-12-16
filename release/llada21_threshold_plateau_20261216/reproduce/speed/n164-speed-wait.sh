#!/usr/bin/env bash
# After the quality dispatcher of one n164 card exits, the same card runs its remaining
# ShareGPT batch sizes (BS16 / BS32 / BS8 on GPU0, BS64 / BS128 / BS2 on GPU4).
set -u
gpu=$1
case "$gpu" in
    0) stamp=dispatch-gpu0-ext ;;
    4) stamp=dispatch-gpu4 ;;
    *) exit 2 ;;
esac
quality=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-quality-20261216-v1
stage=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-speed-20261216-v1
while [[ ! -s "$quality/lanes/$stamp.pid" ]]; do sleep 20; done
pid=$(cat "$quality/lanes/$stamp.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
while pgrep -f "launch.sh n164 $gpu " >/dev/null; do sleep 10; done
cd "$stage"
bash run-extra-lane.sh n164 "$gpu" >>"n164-gpu$gpu.extra.log" 2>&1
echo $? > "n164-gpu$gpu.extra.exit"
