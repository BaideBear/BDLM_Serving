#!/usr/bin/env bash
# Local relay: run the dedicated A2 90-case job and archive its output on n164.
set -euo pipefail
umask 077
: "${A800_HOST:?}" "${A800_SSH_SOCKET:?}" "${ARCHIVE_HOST:?}" "${ARCHIVE_RUN:?}" "${A800_STAGE:?}"
[[ "$A800_STAGE" =~ ^/dev/shm/request-qual\.[A-Za-z0-9]+$ ]]
[[ "$ARCHIVE_RUN" =~ ^/[a-zA-Z0-9/_-]+$ ]]
a=(ssh -o BatchMode=yes -S "$A800_SSH_SOCKET" "$A800_HOST")
n=(ssh -o BatchMode=yes "$ARCHIVE_HOST")

"${n[@]}" -n "umask 077; mkdir '$ARCHIVE_RUN' && date -u +%FT%TZ > '$ARCHIVE_RUN/queued'"
set +e
"${a[@]}" -n "bash '$A800_STAGE/experiments/t2t/serving_slots/ordered_p/full2b_a2_90.sh' '$A800_STAGE'" \
    2> >("${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/stderr'") |
    "${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/stdout'"
status=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "printf '%s\n' '${status[*]}' > '$ARCHIVE_RUN/exit'"
[[ "${status[*]}" == "0 0" ]] || exit 1

# Pull the complete case directory to n164.  The remote job is already done.
"${a[@]}" -n "tar -C '$A800_STAGE/A2-90' -cf - ." |
    "${n[@]}" "umask 077; mkdir -p '$ARCHIVE_RUN/run'; cat > '$ARCHIVE_RUN/run.tar'"
"${n[@]}" -n "set -e; cd '$ARCHIVE_RUN/run'; test -s complete.json; sha256sum complete.json run.json > ../archive.sha256; find . -type f | wc -l > ../file_count; date -u +%FT%TZ > ../archived_at"
