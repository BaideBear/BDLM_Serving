#!/usr/bin/env bash
# Local relay for the corrected A2 Q64 90-case run with MoE isolation.
set -euo pipefail
umask 077
: "${A800_HOST:?}" "${A800_SSH_SOCKET:?}" "${ARCHIVE_HOST:?}" "${ARCHIVE_RUN:?}" "${A800_STAGE:?}"
[[ "$A800_STAGE" =~ ^/dev/shm/request-qual\.[A-Za-z0-9]+$ ]]
[[ "$ARCHIVE_RUN" =~ ^/[a-zA-Z0-9/_-]+$ ]]
a=(ssh -o BatchMode=yes -S "$A800_SSH_SOCKET" "$A800_HOST")
n=(ssh -o BatchMode=yes "$ARCHIVE_HOST")
"${n[@]}" -n "umask 077; mkdir '$ARCHIVE_RUN' && date -u +%FT%TZ > '$ARCHIVE_RUN/queued'"
set +e
"${a[@]}" -n "bash '$A800_STAGE/experiments/t2t/serving_slots/ordered_p/full2b_a2_90_moe.sh' '$A800_STAGE'" \
    2> >("${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/stderr'") |
    "${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/stdout'"
status=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "printf '%s\n' '${status[*]}' > '$ARCHIVE_RUN/exit'"
[[ "${status[*]}" == "0 0" ]] || exit 1
"${a[@]}" -n "tar -C '$A800_STAGE/A2-90-moe' -cf - ." |
    "${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/run.tar'"
"${n[@]}" -n "set -e; mkdir -p '$ARCHIVE_RUN/run'; tar -xf '$ARCHIVE_RUN/run.tar' -C '$ARCHIVE_RUN/run'; test -s '$ARCHIVE_RUN/run/complete.json'; date -u +%FT%TZ > '$ARCHIVE_RUN/archived_at'"
