#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
phase=${1:?large|tiny}
[[ "$phase" == large || "$phase" == tiny ]]
n164=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
n33=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
witness="$here/stage2-accepted.json"
if [[ $phase == tiny ]]; then
  witness2="$here/quality-speed-large-accepted.json"
fi
python3 - "$witness" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    score = json.load(stream)
assert score['status'] == 'complete' and len(score['scores']) == 16
PY
if [[ $phase == tiny ]]; then
  python3 - "$witness2" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    audit = json.load(stream)
assert audit['phase'] == 'large' and audit['accepted'] == 120
PY
fi
stage_copy() {
  local host=$1 dir=$2 input=$3 file=$4
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "set -e; umask 077; cd '$dir'; cat > '$file.next'; test -s '$file.next'; mv '$file.next' '$file'" <"$input"
}
stage_copy n164 "$n164" "$witness" stage2.ok
stage_copy n33 "$n33" "$witness" stage2.ok
if [[ $phase == tiny ]]; then
  stage_copy n164 "$n164" "$witness2" quality-speed-large.ok
  stage_copy n33 "$n33" "$witness2" quality-speed-large.ok
fi
stage_copy n164 "$n164" "$here/run-n164-quality-speed.sh" run-n164-quality-speed.sh
stage_copy n33 "$n33" "$here/run-n33-quality-speed.sh" run-n33-quality-speed.sh

for host in n164 n33; do
  if [[ $host == n164 ]]; then root=$n164; else root=$n33; fi
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" bash -s -- "$root" "$host" "$phase" <<'REMOTE'
set -euo pipefail
umask 077
root=$1 host=$2 phase=$3
for item in 'llada 2' 'sdar 3'; do
  read -r model gpuno <<<"$item"
  label="$root/$model-quality-speed-$phase"
  if [[ -e "$label.pid" ]]; then
    continue
  fi
  if [[ "$host" == n164 ]]; then
    args=("$model" "$phase")
  else
    used=$(nvidia-smi -i "$gpuno" --query-gpu=memory.used --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$gpuno" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 64 || -n "$apps" ]]; then
      printf '%s %s skipped while GPU%s is busy\n' "$host" "$model" "$gpuno"
      continue
    fi
    args=("$model" "$gpuno" "$phase")
  fi
  nohup bash -c '
    label=$1; shift
    rc=0
    bash "$@" || rc=$?
    printf "%s\n" "$rc" > "$label.exit"
    exit "$rc"
  ' _ "$label" "$root/run-$host-quality-speed.sh" "${args[@]}" >"$label.launch.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$label.pid"
  printf '%s %s %s PID %s\n' "$host" "$model" "$phase" "$!"
done
REMOTE
done
