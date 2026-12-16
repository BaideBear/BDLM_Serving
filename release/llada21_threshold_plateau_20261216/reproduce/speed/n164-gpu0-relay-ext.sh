#!/usr/bin/env bash
# n164 GPU0: when the running dispatcher (0.95 / 0.90 of the four extra tasks) exits, the same
# card takes the extension head from plans/n164-gpu0.txt.
set -u
quality=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-quality-20261216-v1
pid=$(cat "$quality/lanes/dispatch-gpu0.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
while pgrep -f "launch.sh n164 0 " >/dev/null; do sleep 10; done
cd "$quality"
setsid nohup bash dispatch.sh n164 0 >lanes/dispatch-gpu0-ext.log 2>&1 </dev/null &
echo $! > lanes/dispatch-gpu0-ext.pid
