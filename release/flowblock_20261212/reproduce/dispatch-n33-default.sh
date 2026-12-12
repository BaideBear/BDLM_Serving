#!/usr/bin/env bash
set -euo pipefail
base=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-default-20261211
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "test -s '$base/llada-reference.exit' && test -s '$base/sdar-reference.exit' && grep -qx 0 '$base/llada-reference.exit' && grep -qx 0 '$base/sdar-reference.exit'"
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 bash -s <<'REMOTE'
set -e
stage=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-default-20261211
for item in 'sharegpt 2 2' 'longbench 3 1'; do
  read -r dataset gpu batch <<<"$item"
  stem="$stage/results/llada-$dataset-bs$batch"
  if test -e "$stem.pid"; then continue; fi
  nohup bash -c '
    rc=0
    bash "$1" "$2" "$3" "$4" || rc=$?
    printf "%s\n" "$rc" >"$5"
    exit "$rc"
  ' _ "$stage/run-n33-default.sh" "$dataset" "$gpu" "$batch" "$stem.exit" >"$stem.launch.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$stem.pid"
  printf '%s BS%s gpu=%s pid=%s\n' "$dataset" "$batch" "$gpu" "$!"
done
REMOTE
