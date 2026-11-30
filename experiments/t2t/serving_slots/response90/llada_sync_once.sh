#!/usr/bin/env bash
# Stream finalized receipts through SSH; the relay never writes answer data.
set -euo pipefail
stage2=${1:?A2 stage under /dev/shm}; stage3=${2:?A3 stage under /dev/shm}
root=${3:-/data1/project_data/gx-erqw-20261123/results/response90-formal-20261130}
[[ $root =~ ^/data1/project_data/[a-zA-Z0-9_/-]+/results/[a-zA-Z0-9_/-]+$ ]]
for stage in "$stage2" "$stage3"; do
  [[ $stage =~ ^(response90/)?[a-zA-Z0-9_][a-zA-Z0-9_.-]+$ ]]
done
a=(ssh -o BatchMode=yes -o ConnectTimeout=12)
[[ -z ${RESPONSE90_SSH_SOCKET:-} ]] || a+=(-S "$RESPONSE90_SSH_SOCKET")
a+=("${RESPONSE90_A_HOST:-A800-80g-2}")
h=(ssh -o BatchMode=yes -o ConnectTimeout=12 "${RESPONSE90_H_HOST:-n164}")
copied=0
for stage in "$stage2" "$stage3"; do
  prefix="/dev/shm/$stage/formal"
  # A producer may be appending to the last JSONL. Do not relay until footer.
  files=$("${a[@]}" bash -s -- "$prefix" <<'REMOTE'
set -eu
shopt -s nullglob
for f in "$1"/{native,uniform,flow2}/[0-9][0-9].jsonl; do
  if tail -1 "$f" | grep -q '"kind":"end"'; then sha256sum "$f"; fi
done
REMOTE
)
  while read -r digest file; do
    [[ -n $digest ]] || continue
    [[ $digest =~ ^[0-9a-f]{64}$ && $file == "$prefix/"* ]]
    rel=${file#"$prefix/"}
    [[ $rel =~ ^(native|uniform|flow2)/[0-9][0-9]\.jsonl$ ]]
    dest=$root/$rel
    present=$("${h[@]}" "if test -f '$dest'; then sha256sum '$dest' | cut -d' ' -f1; fi")
    if [[ -z $present ]]; then
      # A no-replace hard link publishes only a fully copied, verified inode.
      "${a[@]}" "cat '$file'" | "${h[@]}" "set -eu
        umask 077; mkdir -p '${dest%/*}'
        tmp=\$(mktemp '$dest.partial.XXXXXXXX'); trap 'rm -f \"\$tmp\"' EXIT
        cat >\"\$tmp\"
        printf '%s  %s\n' '$digest' \"\$tmp\" | sha256sum -c --status
        ln \"\$tmp\" '$dest' || test -f '$dest'
        printf '%s  %s\n' '$digest' '$dest' | sha256sum -c --status"
    elif [[ $present != "$digest" ]]; then
      printf 'Refusing to remove different source for %s: %s != %s\n' "$rel" "$digest" "$present" >&2
      exit 1
    fi
    "${a[@]}" "printf '%s  %s\n' '$digest' '$file' | sha256sum -c --status && rm -- '$file'"
    ((copied+=1))
  done <<<"$files"
done
printf 'copied=%s\n' "$copied"
