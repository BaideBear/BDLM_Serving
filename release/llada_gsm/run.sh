#!/usr/bin/env bash
# Foreground one-configuration launcher.  It starts a GPU only without --dry-run.
set -euo pipefail
TARGET=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$TARGET/../.." && pwd)

usage() {
  cat >&2 <<'EOF'
usage: run.sh --arm native|mixedq --batch 16|32|64|128|256 --workload FILE \
  --checkpoint DIR --output DIR [--gpu 0|4] [--gpu-uuid UUID] [--dry-run]

Mixed-Q requires a separate edge-r2 directory produced by stage_sealed.
EOF
}
ARM="" BATCH="" WORKLOAD="" CHECKPOINT="" OUTPUT="" GPU="${LLADA_GSM_GPU:-0}" GPU_UUID="${LLADA_GSM_GPU_UUID:-}" DRY_RUN=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM=$2; shift 2;;
    --batch) BATCH=$2; shift 2;;
    --workload) WORKLOAD=$2; shift 2;;
    --checkpoint) CHECKPOINT=$2; shift 2;;
    --output) OUTPUT=$2; shift 2;;
    --gpu) GPU=$2; shift 2;;
    --gpu-uuid) GPU_UUID=$2; shift 2;;
    --dry-run) DRY_RUN=true; shift;;
    -h|--help) usage; exit 0;;
    *) echo "unknown argument $1" >&2; usage; exit 2;;
  esac
done
[[ $ARM == native || $ARM == mixedq ]] || { usage; exit 2; }
[[ $BATCH =~ ^(1|2|4|8|16|32|64|128|256)$ ]] || { usage; exit 2; }
[[ $GPU == 0 || $GPU == 4 ]] || { usage; exit 2; }
[[ -n $WORKLOAD && -n $CHECKPOINT && -n $OUTPUT ]] || { usage; exit 2; }
[[ -f $WORKLOAD ]] || { echo "workload is not a file: $WORKLOAD" >&2; exit 2; }
# Canonicalize a regular file.  Do not cd into it.
WORKLOAD_DIR=$(cd "$(dirname "$WORKLOAD")" && pwd)
WORKLOAD_ABS=$WORKLOAD_DIR/$(basename "$WORKLOAD")
CHECKPOINT_ABS=$(cd "$CHECKPOINT" && pwd)
OUTPUT_ABS=$(mkdir -p "$(dirname "$OUTPUT")" && cd "$(dirname "$OUTPUT")" && pwd)/$(basename "$OUTPUT")
if [[ $ARM == mixedq ]]; then
  root=${LLADA_GSM_MIXEDQ_CODE_ROOT:?set to the stage_sealed output}
  [[ -s "$root/.gsm-sealed-v1" ]] || { echo "missing sealed edge-r2 copy" >&2; exit 2; }
  export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
  COUNT=$(python -B -c 'import sys; from release.llada_gsm.launch_contract import formal_count; print(formal_count(sys.argv[1], int(sys.argv[2])))' "$WORKLOAD_ABS" "$BATCH")
  export LLADA_GSM_MIXEDQ_ROOT="$root" LLADA_GSM_TARGET="$TARGET" LLADA_GSM_REPO="$REPO"
  export LLADA_GSM_WORKLOAD="$WORKLOAD_ABS" LLADA_GSM_CHECKPOINT="$CHECKPOINT_ABS" LLADA_GSM_OUTPUT="$OUTPUT_ABS"
  export LLADA_GSM_MIXEDQ_SHADOW=1 MIXEDQ_SPEED_REQUEST_COUNT="$COUNT" MIXEDQ_HEADROOM_ARM=include_zero
  if $DRY_RUN; then
    exec python -B -m release.llada_gsm.launch_contract --arm mixedq --batch "$BATCH" --gpu "$GPU" \
        --code-root "$root" --workload "$WORKLOAD_ABS" --output "$OUTPUT_ABS" --checkpoint "$CHECKPOINT_ABS"
  fi
  exec python -m release.phase_gate measure -- bash "$root/tools/mixedq_serving_speed_matrix.sh" gsm-sealed "$GPU" "$BATCH"
fi
if $DRY_RUN; then
  if [[ $ARM == native ]]; then
    PY=${LLADA_GSM_PY:?set LLADA_GSM_PY to the native child interpreter}
    [[ $PY = /* && -x $PY ]] || { echo "LLADA_GSM_PY must be an executable absolute path" >&2; exit 2; }
    PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -B -m release.llada_gsm.launch_contract \
      --arm native --workload "$WORKLOAD_ABS" --checkpoint "$CHECKPOINT_ABS" \
      --output "$OUTPUT_ABS" --batch "$BATCH" --gpu "$GPU" --python "$PY" \
      --mem-fraction-static "${LLADA_GSM_MEM_FRACTION:-0.85}" \
      ${LLADA_GSM_MAX_TOTAL_TOKENS:+--max-total-tokens "$LLADA_GSM_MAX_TOTAL_TOKENS"}
  fi
  exit
fi

if [[ $ARM == native ]]; then
  PY=${LLADA_GSM_PY:?set LLADA_GSM_PY to the native child interpreter}
  [[ $PY = /* && -x $PY ]] || { echo "LLADA_GSM_PY must be an executable absolute path" >&2; exit 2; }
  HOLDER_PY=${LLADA_GSM_HOLDER_PY:-/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python}
  HOLDER_RUN=${LLADA_GSM_NATIVE_RUN_DIR:-$OUTPUT_ABS/holder-$(date +%Y%m%dT%H%M%S%z)}
  TIMEOUT=${LLADA_GSM_TIMEOUT:-2700}
  cd "$REPO"
  LLADA_GSM_REQUIRE_PHASE_GATE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
    python -m release.phase_gate measure -- \
    "$HOLDER_PY" -m release.llada_gsm.holder --gpu "$GPU" --python "$PY" \
      --run-dir "$HOLDER_RUN" --timeout "$TIMEOUT" --execute -- \
      --workload "$WORKLOAD_ABS" --checkpoint "$CHECKPOINT_ABS" --batch "$BATCH" \
      --mem-fraction-static "${LLADA_GSM_MEM_FRACTION:-0.85}" \
      ${LLADA_GSM_MAX_TOTAL_TOKENS:+--max-total-tokens "$LLADA_GSM_MAX_TOTAL_TOKENS"}
  exit
fi

echo "Unreachable: the mixedq arm was rejected before execution." >&2
exit 75
