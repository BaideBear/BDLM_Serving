#!/usr/bin/env bash
set -euo pipefail
base=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
dest=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
here=$(dirname "$0")
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "grep -qx 0 '$base/llada-srt-tiny.exit' && grep -qx 0 '$base/sdar-srt-tiny.exit'"
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "umask 077 && printf '%s\\n' 'Both n164 formal small lanes verified.' > '$dest/stage1-tiny.ok'"
for entry in 'wildchat 2' 'longbench 3'; do
  read -r dataset gpu <<<"$entry"
  last="llada-$dataset-bs8"
  for batch in 64 128 256; do
    key="llada-$dataset-bs$batch"
    if ! ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "test -s '$dest/results/$key.pid'"; then
      bash "$here/enqueue-n33-default.sh" "$dataset" "$batch" "$gpu" "$last"
    fi
    last="$key"
  done
done
