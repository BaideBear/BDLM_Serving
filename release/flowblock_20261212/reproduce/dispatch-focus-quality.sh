#!/usr/bin/env bash
set -euo pipefail
stage=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
state=$(dirname "$0")/latest.json
python3 - "$state" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    accepted = json.load(f)
assert accepted["preset"] == "physical" and accepted["completed"] == accepted["expected"] == 54
assert not accepted["failures"]
PY
ssh -o BatchMode=yes -o ConnectTimeout=8 n164   "grep -qx 0 '$stage/llada-srt-large.exit' && grep -qx 0 '$stage/sdar-srt-large.exit'"
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 bash -s <<'REMOTE'
set -e
stage=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-20261211
umask 077
printf 'All 54 corrected FlowBlock serving cells accepted on n164 and n33.\n' >"$stage/stage1.ok"
for item in 'llada 2' 'sdar 3'; do
    read -r model gpu <<<"$item"
    label="$stage/$model-focus-quality"
    if test -e "$label.pid"; then continue; fi
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 64 || -n "$apps" ]]; then
      printf 'FOCUS %s waiting for idle n33 GPU%s\n' "$model" "$gpu"
      continue
    fi
    nohup bash -c '
      rc=0
      bash "$1" "$2" "$3" || rc=$?
      printf "%s\n" "$rc" >"$4"
      exit "$rc"
    ' _ "$stage/run-n33-focus-quality.sh" "$model" "$gpu" "$label.exit" >"$label.launch.log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$label.pid"
    printf '%s %s\n' "$model" "$!"
done
REMOTE
