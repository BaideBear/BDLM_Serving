#!/usr/bin/env bash
# Local relay for the separate A2 full-model logits causality probe.
set -euo pipefail
umask 077
: "${A800_HOST:?}" "${A800_SSH_SOCKET:?}" "${ARCHIVE_HOST:?}" "${ARCHIVE_RUN:?}" "${A800_STAGE:?}"
[[ "$A800_STAGE" =~ ^/dev/shm/request-qual\.[A-Za-z0-9]+$ ]]
[[ "$ARCHIVE_RUN" =~ ^/[a-zA-Z0-9/_-]+$ ]]
a=(ssh -o BatchMode=yes -S "$A800_SSH_SOCKET" "$A800_HOST")
n=(ssh -o BatchMode=yes "$ARCHIVE_HOST")

"${n[@]}" -n "umask 077; mkdir '$ARCHIVE_RUN' && date -u +%FT%TZ > '$ARCHIVE_RUN/queued'"
set +e
"${a[@]}" -n "bash '$A800_STAGE/experiments/t2t/serving_slots/ordered_p/full2b_a2_logits.sh' '$A800_STAGE'" \
    2> >("${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/stderr'") |
    "${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/stdout'"
status=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "printf '%s\n' '${status[*]}' > '$ARCHIVE_RUN/exit'"
if "${a[@]}" -n "test -s '$A800_STAGE/A2-logits.json'"; then
  "${a[@]}" -n "cat '$A800_STAGE/A2-logits.json'" |
      "${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/logits.json'"
  "${n[@]}" -n "sha256sum '$ARCHIVE_RUN/logits.json' > '$ARCHIVE_RUN/logits.sha256'"
fi
[[ "${status[*]}" == "0 0" ]]
