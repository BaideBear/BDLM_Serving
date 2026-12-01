#!/usr/bin/env bash
# Relay sealed LLaDA receipts to n32. Nothing is written to the relay host.
set -Eeuo pipefail
root=/dev/shm/response90/extension-20261201
history=/data1/gx/BDLM_Serving/results
out=$history/response-extension-20261201
a=(ssh -o BatchMode=yes -o ConnectTimeout=8)
[[ -z ${RESPONSE90_SSH_SOCKET:-} ]] || a+=(-S "$RESPONSE90_SSH_SOCKET" -o ControlMaster=no)
a+=("${RESPONSE90_A_HOST:-A800-80g-2}")
n=(ssh -o BatchMode=yes -o ConnectTimeout=8 n32)

transfer() {
  local list
  list=$("${a[@]}" bash -s -- "$root" <<'SOURCE'
set -euo pipefail
cd "$1"
shopt -s nullglob
if [[ -s pilot-audit.json ]]; then
  files=(pilot2-A2/{native,flow2,uniform}/[0-9]*.jsonl formal/formal-{A2,A3}/{native,flow2,uniform}/[0-9]*.jsonl)
  for p in "${files[@]}"; do sha256sum -- "$p"; done
fi
SOURCE
)
  [[ -n $list ]] || return 0
  while read -r sum file; do
    [[ $sum =~ ^[0-9a-f]{64}$ && $file =~ ^(pilot2-A2|formal/formal-A[23])/(flow2|uniform|native)/[0-9]{2,3}\.jsonl$ ]]
  done <<< "$list"
  printf '%s\n' "$list" | "${a[@]}" "set -euo pipefail; cd '$root'; cut -d' ' -f3- | tar -cf - -T -" |
    "${n[@]}" "set -euo pipefail
      umask 077
      mkdir -p '$out/data'
      cd '$out/data'
      temp=\$(mktemp -d .transfer.XXXXXXXX)
      trap 'rm -rf -- \"\$temp\"' EXIT
      tar --no-same-owner -xf - -C \"\$temp\"
      printf '%s\n' '$list' > \"\$temp/checksums\"
      (cd \"\$temp\"; sha256sum --strict -c --status checksums)
      while read -r sum f; do
        mkdir -p \"\${f%/*}\"
        if [[ ! -e \$f ]]; then ln -- \"\$temp/\$f\" \"\$f\"; fi
      done < \"\$temp/checksums\"
      sha256sum --strict -c --status \"\$temp/checksums\""
  printf '%s\n' "$list" | "${a[@]}" "set -euo pipefail
    cd '$root'
    tmp=\$(mktemp .verified.XXXXXXXX)
    trap 'rm -f -- \"\$tmp\"' EXIT
    tee \"\$tmp\" | sha256sum --strict -c --status
    while read -r sum f; do rm -- \"\$f\"; done < \"\$tmp\""
  printf 'archived=%s\n' "$(printf '%s\n' "$list" | wc -l)"
}

while true; do
  transfer
  exit_code=$("${a[@]}" "if [[ -s '$root/queue.exit' ]]; then cat '$root/queue.exit'; fi")
  if [[ -n $exit_code ]]; then
    transfer
    [[ $exit_code == 0 ]]
    break
  fi
  sleep 30
done

"${n[@]}" "set -euo pipefail
  cd '$out/source'
  python3 -B -m tools.response_extension_index llada21 \
    --new-root '$out/data' --history-root '$history' \
    --history-checksums '$history/response90-llada-uniform-fullgate-r3/analysis/llada-three-paths-final-270.sha256' \
    > '$out/index-180.json.partial'
  mv '$out/index-180.json.partial' '$out/index-180.json'"
