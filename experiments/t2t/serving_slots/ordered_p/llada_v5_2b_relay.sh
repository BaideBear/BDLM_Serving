#!/usr/bin/env bash
# Local, foreground relay. No output or lease is retained on A0 after inference.
set -euo pipefail
umask 077
archive=${1:?n164 archive path}
stage=${2:?A0 private stage}
socket=${3:?existing A0 SSH control socket}
[[ "$archive" =~ ^/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/llada-v5-2b-A0-v[0-9]+\.[a-zA-Z0-9]+$ ]]
[[ "$stage" =~ ^/dev/shm/llada-v5-2b-A0\.[a-zA-Z0-9]+$ ]]
a=(ssh -S "$socket" -o BatchMode=yes A800-80g-2)
n=(ssh -o BatchMode=yes n164)
"${n[@]}" -n "test -s '$archive/preflight.ndjson' && test \"\$(cat '$archive/stage')\" = '$stage' && test ! -e '$archive/run.log'"
set +e
"${a[@]}" -n "bash '$stage/source/experiments/t2t/serving_slots/ordered_p/llada_v5_2b_guard.sh' '$stage'" \
    2>&1 | "${n[@]}" "umask 077; set -C; cat > '$archive/run.log'"
status=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "umask 077; set -C; printf '%s\n' '${status[*]}' > '$archive/exit'"
if [[ "${status[*]}" != '0 0' ]]; then
    printf 'Worker/relay exits: %s\n' "${status[*]}" >&2
    exit 1
fi
"${n[@]}" -n "set -e; umask 077; cd '$archive/source'; python3 -B -m experiments.t2t.serving_slots.ordered_p.llada_v5_2b_seal '$archive' --write-compact"
