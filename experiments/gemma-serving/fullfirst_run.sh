#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
r=/data1/project_data/gx-erqw-20261123
gpu=$1
case "$gpu" in
  0) sizes=(8 32) ;;
  4) sizes=(16 4 2) ;;
  *) exit 2 ;;
esac
pilot="$d/gm-firstB30-pilot-bs8-v1"
python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="pilot_complete" and x["planning"]["request_first_blocks"]==9 and x["dispatches"][0]["decoder_q"]==2048' "$pilot/8-measurement.json"
exec 9>"$d/gemma-serving-gpu${gpu}.queue.lock"
flock -w 120 9
for bs in "${sizes[@]}"; do
  tag="gm-firstB30-formal-bs${bs}-v1"
  test ! -e "$d/$tag"
  GEMMA_HEADROOM_PERCENT=30 GEMMA_FIRST_BLOCK_FULL=1 bash experiments/gemma-serving/mixedq_run.sh "$gpu" "$bs" formal "$tag" >"$d/$tag.launch.log" 2>&1
  grep -q '^restored holder ' "$d/$tag.launch.log"
  # Grade outside timing; an unavailable scoring dependency must not strand the GPU queue.
  if PYTHONPATH="$PWD:$r/runtime/diffusiongemma-native-20261125/deps:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages" \
    CUDA_VISIBLE_DEVICES='' "$d/venv/bin/python" -m experiments.gemma-serving.fullfirst_compare \
    "$d/gm-mixedq-quoted-v2-h30-bs$bs" "$d/$tag" "$r/runtime/response-extension-20261201/samples.json" \
    "$r/models/diffusiongemma-cd40195" "$bs" >"$d/$tag/comparison.tmp" 2>"$d/$tag/comparison.log"; then
    mv "$d/$tag/comparison.tmp" "$d/$tag/comparison.json"
  else
    echo "Quality/audit needs attention: $tag" >&2
  fi
done
