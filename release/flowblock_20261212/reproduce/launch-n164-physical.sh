#!/usr/bin/env bash
set -euo pipefail
local_run=$(dirname "$0")
lane=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
for file in run-n164-default.sh run-n164-default-quality.sh; do
  ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "umask 077; cat >'$lane/$file'; bash -n '$lane/$file'" <"$local_run/$file"
done
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 bash -s -- "$lane" <<'REMOTE'
set -euo pipefail
umask 077
lane=$1
for model in llada sdar; do
  for phase in tiny large quality; do
    if [[ $phase == quality ]]; then tag="$model-flowblock-quality"; else tag="$model-srt-$phase"; fi
    label="$lane/$tag"
    [[ ! -e "$label.pid" ]]
    nohup bash -c '
      lane=$1; model=$2; phase=$3; label=$4
      if [[ $phase != tiny ]]; then
        gate=tiny; [[ $phase != quality ]] || gate=large
        for peer in llada sdar; do
          stamp="$lane/$peer-srt-$gate.exit"
          until [[ -s "$stamp" ]]; do sleep 7; done
          if [[ $(cat "$stamp") != 0 ]]; then printf "%s\n" 10 >"$label.exit"; exit 10; fi
        done
      fi
      rc=0
      if [[ $phase == quality ]]; then
        bash "$lane/run-n164-default-quality.sh" "$model" || rc=$?
      else
        bash "$lane/run-n164-default.sh" "$model" "$phase" || rc=$?
      fi
      printf "%s\n" "$rc" >"$label.exit"
      exit "$rc"
    ' _ "$lane" "$model" "$phase" "$label" >"$label.launch.log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$label.pid"
    printf '%s %s\n' "$tag" "$!"
  done
done
REMOTE
