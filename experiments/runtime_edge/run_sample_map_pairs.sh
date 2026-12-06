#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?expected physical H800 index}
case "$gpu" in
  0) modes=(on off off on) ;;
  4) modes=(off on on off) ;;
  *) exit 2 ;;
esac
python3 experiments/runtime_edge/check_sample_map.py .. >/dev/null
export MIXEDQ_CARRY_TOKENS=1
unset MIXEDQ_SAMPLE_MAP_WITNESS MIXEDQ_CARRY_HITS
for i in "${!modes[@]}"; do
  mode=${modes[i]}
  export MIXEDQ_SHARE_SAMPLE_MAP=0
  if [[ $mode == on ]]; then export MIXEDQ_SHARE_SAMPLE_MAP=1; fi
  bash experiments/runtime_edge/run_gpu_packet.sh "$gpu" resident "rowmap-c1-r$((i/2+1))-$mode"
done
