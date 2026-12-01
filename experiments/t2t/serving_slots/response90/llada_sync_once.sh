#!/usr/bin/env bash
# Stream finalized receipts through SSH; the relay never writes answer data.
set -euo pipefail
stage2=${1:?A2 stage under /dev/shm}; stage3=${2:?A3 stage under /dev/shm}
root=${3:-/data1/gx/BDLM_Serving/results/response90-formal-20261130}
subdir=${RESPONSE90_ARCHIVE_SUBDIR:-formal}
case "$subdir" in
  formal) ;;
  formal-v2) [[ $# -ge 3 && $root != */response90-formal-20261130 ]] || exit 64 ;;
  *) exit 64 ;;
esac
[[ $root =~ ^/data1/(gx/BDLM_Serving|project_data/[a-zA-Z0-9_-]+)/results/[a-zA-Z0-9_-]+$ ]]
for stage in "$stage2" "$stage3"; do
  [[ $stage =~ ^(response90/)?[a-zA-Z0-9_][a-zA-Z0-9_.-]+$ ]]
done
a=(ssh -o BatchMode=yes -o ConnectTimeout=12)
[[ -z ${RESPONSE90_SSH_SOCKET:-} ]] || a+=(-S "$RESPONSE90_SSH_SOCKET")
a+=("${RESPONSE90_A_HOST:-A800-80g-2}")
h=(ssh -o BatchMode=yes -o ConnectTimeout=12 "${RESPONSE90_ARCHIVE_HOST:-${RESPONSE90_H_HOST:-n32}}")
copied=0
stages=("$stage2")
[[ $stage3 == "$stage2" ]] || stages+=("$stage3")
for stage in "${stages[@]}"; do
  prefix="/dev/shm/$stage/$subdir"
  # A producer may be appending to the last JSONL. Do not relay until footer.
  files=$("${a[@]}" bash -s -- "$prefix" "$subdir" <<'REMOTE'
set -eu
shopt -s nullglob
if [[ $2 == formal-v2 && ! -f ${1%/*}/Q64_VALIDATED ]]; then exit 0; fi
for f in "$1"/{native,uniform,flow2}/[0-9][0-9].jsonl; do
  if tail -1 "$f" | grep -q '"kind":"end"'; then sha256sum "$f"; fi
done
REMOTE
)
  # SSH may read its stdin even for noninteractive commands. Keep the list off
  # stdin so the first transfer cannot consume the rest of the pending paths.
  while read -r -u 3 digest file; do
    [[ -n $digest ]] || continue
    [[ $digest =~ ^[0-9a-f]{64}$ && $file == "$prefix/"* ]]
    rel=${file#"$prefix/"}
    [[ $rel =~ ^(native|uniform|flow2)/[0-9][0-9]\.jsonl$ ]]
    dest=$root/$rel
    present=$("${h[@]}" "if test -f '$dest'; then sha256sum '$dest' | cut -d' ' -f1; fi")
    if [[ -n $present && $present != "$digest" ]]; then
      # A superseded worker can leave an older revision under the same name.
      # Preserve it without changing the registered result or blocking other IDs.
      printf 'Quarantining conflicting %s (incoming %s; registered %s)\n' "$rel" "$digest" "$present" >&2
      dest=$root/receipts/hash-conflicts/$digest/$rel
      present=$("${h[@]}" "if test -f '$dest'; then sha256sum '$dest' | cut -d' ' -f1; fi")
    fi
    if [[ -z $present ]]; then
      # A no-replace hard link publishes only a fully copied, verified inode.
      "${a[@]}" "cat '$file'" | "${h[@]}" "set -eu
        umask 077; mkdir -p '${dest%/*}'
        tmp=\$(mktemp '$dest.partial.XXXXXXXX'); trap 'rm -f \"\$tmp\"' EXIT
        cat >\"\$tmp\"
        printf '%s  %s\n' '$digest' \"\$tmp\" | sha256sum -c - >/dev/null
        ln \"\$tmp\" '$dest' || test -f '$dest'
        printf '%s  %s\n' '$digest' '$dest' | sha256sum -c - >/dev/null"
    elif [[ $present != "$digest" ]]; then
      printf 'Refusing to remove different source for %s: %s != %s\n' "$rel" "$digest" "$present" >&2
      exit 1
    fi
    "${a[@]}" "printf '%s  %s\n' '$digest' '$file' | sha256sum -c - >/dev/null && rm -- '$file'"
    ((copied+=1))
  done 3<<<"$files"
done
printf 'copied=%s\n' "$copied"
