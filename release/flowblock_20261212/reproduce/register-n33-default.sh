#!/usr/bin/env bash
set -euo pipefail
n33=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
n164=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
tags=(llada-sharegpt-bs2 llada-longbench-bs1 llada-wildchat-bs1 llada-wildchat-bs2 llada-longbench-bs2
      llada-sharegpt-bs4 llada-longbench-bs4 llada-wildchat-bs4 llada-longbench-bs8
      llada-sharegpt-bs8 llada-wildchat-bs8 llada-wildchat-bs64 llada-wildchat-bs128
      llada-wildchat-bs256 llada-longbench-bs64 llada-longbench-bs128
      llada-longbench-bs256 sdar-wildchat-bs8 sdar-longbench-bs8
      sdar-wildchat-bs128 sdar-wildchat-bs256 sdar-longbench-bs128 sdar-longbench-bs256
      llada-sharegpt-bs64 llada-sharegpt-bs128 llada-sharegpt-bs256 llada-longbench-bs32
      sdar-sharegpt-bs128 sdar-sharegpt-bs256)
read_stamps() {
  local host=$1 directory=$2
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" bash -s -- "$directory/results" "${tags[@]}" <<'REMOTE'
set -euo pipefail
cd "$1"
shift
for tag; do
  if [[ -s "$tag.exit" ]]; then
    read -r status <"$tag.exit" || status=
    [[ "$status" =~ ^[0-9]+$ ]] && printf '%s %s\n' "$tag" "$status"
  elif [[ -d "$tag" ]]; then
    printf '%s started\n' "$tag"
  fi
done
REMOTE
}
source_stamps=$(read_stamps n33 "$n33")
destination_stamps=$(read_stamps n164 "$n164")
while read -r tag status; do
  [[ -n "$tag" && "$status" != started ]] || continue
  if [[ $status != 0 ]]; then
    if [[ -n $status ]]; then printf '%s n33 exit %s\n' "$tag" "$status"; fi
    continue
  fi
  if [[ "$destination_stamps" == *"$tag 0"* || "$destination_stamps" == *"$tag started"* ]]; then
    continue
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "
      cd '$n33/results/$tag' || exit
      files=(code.sha256 gpu.uuid flowblock.log fifo)
      if [[ -s pytorch-allocator.txt ]]; then files+=(pytorch-allocator.txt); fi
      tar -cf - \"\${files[@]}\"" |
    ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "
      set -euo pipefail
      dest='$n164/results/$tag'
      test ! -e \"\$dest\" && test ! -e \"\$dest.exit\"
      incoming=\$(mktemp -d '$n164/.n33-$tag.XXXXXX')
      tar -xf - -C \"\$incoming\"
      cd '$n164/code'
      sha256sum --check --status \"\$incoming/code.sha256\"
      test -s \"\$incoming/fifo/summary.json\" && test -s \"\$incoming/fifo/outputs.jsonl\"
      printf '%s\\n' n33 >\"\$incoming/runner_host\"
      mv -T -n \"\$incoming\" \"\$dest\"
      test ! -e \"\$incoming\"
      printf '%s\\n' 0 >\"\$dest.exit\"
    "
  printf '%s registered from n33\n' "$tag"
done <<<"$source_stamps"
