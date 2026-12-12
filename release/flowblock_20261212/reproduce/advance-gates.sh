#!/usr/bin/env bash
set -euo pipefail
umask 077

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
results=${FLOWBLOCK_RESULTS_DIR:?set FLOWBLOCK_RESULTS_DIR to a writable output directory}
mkdir -p "$results"
n164=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
n33_quality=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-20261211

if [[ -s "$here/quality-speed-all-accepted.json" && -s "$results/bdlm-quality-workload-throughput.csv" ]]; then
  bash "$here/dispatch-soft-budget.sh"
  python3 "$here/collect-soft-budget.py" --csv "$results/bdlm-mixedq-soft-budget.csv"
  exit 0
fi

all_ok() {
  local host=$1 root=$2
  shift 2
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" bash -s -- "$root" "$@" <<'REMOTE'
set -euo pipefail
base=$1
shift
for stamp in "$@"; do
  [[ -s "$base/$stamp.exit" && $(cat "$base/$stamp.exit") == 0 ]] || exit 1
done
REMOTE
}

bash "$here/register-n33-default.sh"
python3 "$here/collect.py" --repo "$repo" --state "$here/latest.json" \
  --csv "$results/bdlm-flowblock-serving.csv" >"$here/physical-serving.log"
head -n 1 "$here/physical-serving.log"
if [[ ! -s "$here/physical-n33-large.dispatched" ]] &&
   all_ok n164 "$n164" llada-srt-tiny sdar-srt-tiny; then
  if ! all_ok n164 "$n164" llada-srt-large sdar-srt-large; then
    bash "$here/dispatch-n33-large.sh"
  fi
  date '+%Y-%m-%d %H:%M:%S %z' >"$here/physical-n33-large.dispatched"
fi
if ! all_ok n164 "$n164" llada-srt-large sdar-srt-large; then exit 0; fi
python3 - "$here/latest.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
assert result['preset'] == 'physical' and result['completed'] == 54 and not result['failures']
PY
if [[ ! -s "$results/bdlm-flowblock-serving.png" ]]; then
  "${FLOWBLOCK_PLOT_PYTHON:-python3}" "$here/plot-serving.py" --state "$here/latest.json" \
    --repo "$repo" --output "$results/bdlm-flowblock-serving.png" \
    --as-of "$(TZ=Asia/Shanghai date '+%b %d %H:%M')"
fi

if [[ ! -s "$here/stage2-accepted.json" ]]; then
  bash "$here/dispatch-focus-quality.sh"
  if ! all_ok n164 "$n164" llada-flowblock-quality sdar-flowblock-quality; then exit 0; fi
  if ! all_ok n33 "$n33_quality" llada-focus-quality sdar-focus-quality; then exit 0; fi
  bash "$here/collect-and-score-quality.sh"
  python3 "$here/collect-quality.py" --csv "$results/bdlm-flowblock-quality.csv" \
    --witness "$here/stage2-accepted.json"
fi

bash "$here/dispatch-quality-speed.sh" large
if [[ ! -s "$here/quality-speed-large-accepted.json" ]]; then
  bash "$here/share-quality-flowblock.sh"
fi
python3 "$here/collect-quality-speed.py" large --witness "$here/quality-speed-large-accepted.json"
if [[ ! -s "$here/quality-speed-large-accepted.json" ]]; then exit 0; fi

bash "$here/dispatch-quality-speed.sh" tiny
if [[ ! -s "$here/quality-speed-all-accepted.json" ]]; then
  bash "$here/share-n33-focus-tiny.sh" || printf 'n33 small-batch offload check will retry\n'
  bash "$here/share-n164-quality-tiny.sh" || printf 'n164 small-batch offload check will retry\n'
fi
python3 "$here/collect-quality-speed.py" all --csv "$results/bdlm-quality-workload-throughput.csv" \
  --witness "$here/quality-speed-all-accepted.json"
if [[ ! -s "$here/quality-speed-all-accepted.json" ]]; then exit 0; fi

bash "$here/dispatch-soft-budget.sh"
python3 "$here/collect-soft-budget.py" --csv "$results/bdlm-mixedq-soft-budget.csv"
