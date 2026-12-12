#!/usr/bin/env bash
set -euo pipefail
n33=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-20261211
n164=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-20261211
for tag in llada-wildchat-bs2 llada-longbench-bs2 llada-longbench-bs1; do
  status=$(ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "if test -s '$n33/results/$tag.exit'; then cat '$n33/results/$tag.exit'; fi")
  if [[ $status != 0 ]]; then
    if [[ -n $status ]]; then printf '%s n33 exit %s\n' "$tag" "$status"; fi
    continue
  fi
  existing=$(ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "if test -s '$n164/results/$tag.exit'; then cat '$n164/results/$tag.exit'; fi")
  [[ $existing != 0 ]] || continue
  ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "cd '$n33/results/$tag' && tar -cf - code.sha256 gpu.uuid flowblock.log fifo" |
    ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "
      set -euo pipefail
      dest='$n164/results/$tag'
      test ! -e \"\$dest\" && test ! -e \"\$dest.exit\"
      incoming=\$(mktemp -d '$n164/.n33-$tag.XXXXXX')
      tar -xf - -C \"\$incoming\"
      cd '$n164/code'
      if ! sha256sum --check --status \"\$incoming/code.sha256\"; then
        grep -v ' experiments/gemma-serving/native_fifo.py$' \"\$incoming/code.sha256\" | sha256sum --check --status
        (
          cd '$n164/qualified-old'
          grep ' experiments/gemma-serving/native_fifo.py$' \"\$incoming/code.sha256\" | sha256sum --check --status
        )
      fi
      test -s \"\$incoming/fifo/summary.json\" && test -s \"\$incoming/fifo/outputs.jsonl\"
      printf '%s\\n' n33 >\"\$incoming/runner_host\"
      mv -T -n \"\$incoming\" \"\$dest\"
      test ! -e \"\$incoming\"
      printf '%s\\n' 0 >\"\$dest.exit\"
    "
  printf '%s registered from n33\n' "$tag"
done
