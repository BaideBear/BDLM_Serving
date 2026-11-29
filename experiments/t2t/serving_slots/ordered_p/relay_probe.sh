#!/usr/bin/env bash
set -euo pipefail
umask 077
lane=${1:?A0 or A2}
[[ "$lane" = A0 || "$lane" = A2 ]]
: "${A800_HOST:?}" "${A800_SSH_SOCKET:?}" "${ARCHIVE_HOST:?}" "${ARCHIVE_RUN:?}" "${A800_STAGE:?}"
[[ "$A800_STAGE" =~ ^/dev/shm/request-qual\.[A-Za-z0-9]+$ && "$ARCHIVE_RUN" =~ ^/[a-zA-Z0-9/_-]+$ ]]
a=(ssh -o BatchMode=yes -S "$A800_SSH_SOCKET" "$A800_HOST")
n=(ssh -o BatchMode=yes "$ARCHIVE_HOST")
target="$ARCHIVE_RUN/$lane"
"${n[@]}" -n "umask 077; mkdir '$target' && date -u +%FT%TZ > '$target/queued'"
set +e
"${a[@]}" -n "bash '$A800_STAGE/experiments/t2t/serving_slots/ordered_p/idle_probe.sh' '$lane' '$A800_STAGE'" \
    2> >("${n[@]}" "umask 077; cat > '$target/stderr'") |
    "${n[@]}" "umask 077; cat > '$target/receipt.json'"
status=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "printf '%s\n' '${status[*]}' > '$target/exit'"
[[ "${status[*]}" == "0 0" ]]
