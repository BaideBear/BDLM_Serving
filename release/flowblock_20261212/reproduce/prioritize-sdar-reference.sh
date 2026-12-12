#!/usr/bin/env bash
set -euo pipefail
umask 077
p=/data1/project_data/gx-erqw-20261123
lane="$p/runtime/mixedq-v2-1211/flowblock-w2-20261211"
queue=${1:?our SDAR scheduler PID}
supervisor=$(cat "$lane/sdar-srt-tiny.pid")
expected="bash $lane/run-n164-flowblock.sh sdar tiny "
test "$(tr '\0' ' ' <"/proc/$queue/cmdline")" = "$expected"
test "$(ps -o ppid= -p "$queue" | tr -d ' ')" = "$supervisor"
queue_start=$(awk '{print $22}' "/proc/$queue/stat")
paused=0
resume() {
  if ((paused)) && [[ -r /proc/$queue/stat ]] &&
      [[ $(awk '{print $22}' "/proc/$queue/stat") == "$queue_start" ]]; then
    kill -CONT "$queue"
  fi
}
trap resume EXIT
trap 'exit 130' HUP INT TERM
kill -STOP "$queue"
paused=1
ps -o pid,ppid,stat,args --ppid "$queue" >"$lane/sdar-reference-priority.children"
holder=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
for ((i=0; i<600; i++)); do
  if [[ -s "$lane/results/sdar-sharegpt-bs1/fifo/summary.json" ]] &&
      "$holder" status 4 | python3 -c 'import sys,json; [x]=json.load(sys.stdin); sys.exit(not(x["running"] and x["phase"]=="running"))'
  then
    break
  fi
  sleep 2
done
((i < 600))
cd "$lane/code"
export GPU=4 RESULT_DIR="$lane/results/reference-sdar-sharegpt-bs2" MIXEDQ_ENTRY=tools.mixedq_flowblock_sdar_reference
export MIXEDQ_PY="$p/runtime/venv/bin/python" CHECKPOINT="$p/models/SDAR-8B-Chat-b32"
export WORKLOAD_CORPUS="$p/runtime/sharegpt-serving-v1/input/manifest.json"
export FLOWBLOCK_REQUEST_COUNT=8 BACKEND_TIMEOUT=1500 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
rc=0
bash tools/mixedq_h800_screen.sh 2 || rc=$?
printf '%s\n' "$rc" >"$RESULT_DIR.exit"
exit "$rc"
