#!/usr/bin/env bash
# Relay one A2/A3 lane to n164.  Neither A800 nor the caller keeps a run log.
set -euo pipefail
lane=${1:?A2 or A3}; archive=${2:?n164 archive}; stage=${3:?A800 stage}; socket=${4:?socket}
mode=${5:?preflight|run|rest}; limit=${6:-}; rest=${7:-}
[[ "$archive" =~ ^/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/llada-clean-open-A[23]-q4-v[0-9]+\.[a-zA-Z0-9]+$ ]]
[[ "$stage" =~ ^/dev/shm/llada-clean-open-A[23]\.[a-zA-Z0-9]+$ ]]
a=(ssh -S "$socket" -o BatchMode=yes A800-80g-2)
n=(ssh -o BatchMode=yes n164)
"${n[@]}" -n "test \"\$(cat '$archive/stage')\" = '$stage'"
if [[ "$mode" == preflight ]]; then
  out=preflight.ndjson
  "${n[@]}" -n "test ! -e '$archive/preflight.ndjson'"
elif [[ "$mode" == run ]]; then
  out=run.log
  "${n[@]}" -n "test -s '$archive/preflight.ndjson' && test ! -e '$archive/run.log'"
elif [[ "$mode" == rest ]]; then
  out=rest.log
  "${n[@]}" -n "test -s '$archive/preflight.ndjson' && test \"\$(grep -c '\\\"kind\\\":\\\"case\\\"' '$archive/run.log')\" -ge 1 && test ! -e '$archive/rest.log'"
else
  exit 64
fi
if [[ "$mode" != preflight ]]; then
  "${n[@]}" "python3 - '$archive/preflight.ndjson' '$archive/preflight.json'" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
rows = []
for line in open(src, 'rb'):
    line = line.strip()
    if not line.startswith(b'{"kind":'):
        continue
    try:
        row = json.loads(line)
    except Exception:
        continue
    if row.get('kind') == 'preflight':
        rows.append(line)
if len(rows) != 1:
    raise SystemExit('need exactly one kind=preflight')
open(dst, 'wb').write(rows[0] + b'\n')
PY
  "${n[@]}" "cat '$archive/preflight.json'" | "${a[@]}" "umask 077; cat > '$stage/preflight.json'"
fi
guard_mode=$mode; [[ "$mode" == rest ]] && guard_mode=run
set +e
"${a[@]}" -n "bash '$stage/source/experiments/t2t/serving_slots/ordered_p/llada_clean_open_guard.sh' '$lane' '$stage' '$guard_mode' '$stage/preflight.json' '$limit' '$rest'" \
  2>&1 | "${n[@]}" "umask 077; set -C; cat > '$archive/$out'"
status=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "umask 077; set -C; printf '%s\n' '${status[*]}' > '$archive/$out.exit'"
if [[ "${status[*]}" != '0 0' ]]; then printf 'worker/relay exits: %s\n' "${status[*]}" >&2; exit 1; fi
if [[ "$mode" == rest ]]; then
  "${n[@]}" -n "cd '$archive/source'; PYTHONPATH='$archive/source' python3 -B -m experiments.t2t.serving_slots.ordered_p.llada_clean_open_seal '$archive' --write-compact --lane '$lane' --expect 45 --run-log '$archive/run.log' --run-log '$archive/rest.log'"
fi
