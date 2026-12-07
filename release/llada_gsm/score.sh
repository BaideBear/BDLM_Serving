#!/usr/bin/env bash
# Offline decode and official scoring under the exclusive benchmark phase lock.
set -euo pipefail
TARGET=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$TARGET/../.." && pwd)
while [[ $# -ge 2 ]]; do
  case "$1" in
    --workload) WORKLOAD=$2;;
    --inputs) INPUTS=$2;;
    --batch) BATCH=$2;;
    --output) OUTPUT=$2;;
    --scorer) SCORER=$2;;
    --checkpoint) CHECKPOINT=$2;;
    *) echo "unknown $1" >&2; exit 2;;
  esac
  shift 2
done
[[ -n ${WORKLOAD:-} && -n ${INPUTS:-} && -n ${BATCH:-} && -n ${OUTPUT:-} && -n ${SCORER:-} ]] || {
  echo "usage: score.sh --workload FILE --inputs DIR --batch B --output FILE --scorer dataset.py [--checkpoint DIR]" >&2
  exit 2
}
cd "$REPO"
CHECKPOINT_ARGS=()
if [[ -n ${CHECKPOINT:-} ]]; then CHECKPOINT_ARGS=(--checkpoint "$CHECKPOINT"); fi
python -m release.phase_gate score -- \
  env CUDA_VISIBLE_DEVICES= python -B -u -m release.llada_gsm.cli --mode score \
    --workload "$WORKLOAD" --inputs "$INPUTS" --batch "$BATCH" --output "$OUTPUT" \
    --scorer "$SCORER" "${CHECKPOINT_ARGS[@]}"
