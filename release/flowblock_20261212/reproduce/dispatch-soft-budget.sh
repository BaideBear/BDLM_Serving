#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$0")
base=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
n33=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
witness="$here/quality-speed-all-accepted.json"
python3 - "$witness" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    summary = json.load(stream)
assert summary['phase'] == 'all' and summary['accepted'] == 216
PY
if ! ssh -o BatchMode=yes -o ConnectTimeout=8 n33 bash -s -- "$n33" <<'REMOTE'
cd "$1" || exit 1
for label in llada-quality-speed-tiny sdar-quality-speed-tiny llada-focus-tiny-gpu3; do
  [[ ! -e "$label.pid" || -s "$label.exit" ]] || exit 1
done
REMOTE
then exit 0; fi
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 \
  "set -e; umask 077; cd '$base'; cat >quality-speed-all.ok.next; mv quality-speed-all.ok.next quality-speed-all.ok" <"$witness"
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 bash -s -- "$base/soft-budget" <<'REMOTE'
set -euo pipefail
umask 077
stage=$1
for label in llada-quality-speed-tiny sdar-quality-speed-tiny llada-quality-speed-tiny-gpu4; do
  [[ ! -e "$stage/../$label.pid" || -s "$stage/../$label.exit" ]] || exit 0
done
for gpu in 0 4; do
  label="$stage/gpu$gpu"
  if [[ -e "$label.pid" ]]; then continue; fi
  nohup bash -c '
    rc=0
    bash "$1" "$2" || rc=$?
    printf "%s\n" "$rc" >"$3"
    exit "$rc"
  ' _ "$stage/run-n164-soft-budget.sh" "$gpu" "$label.exit" >"$label.launch.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$label.pid"
  printf 'Mixed-Q soft-budget GPU%s PID %s\n' "$gpu" "$!"
done
REMOTE
