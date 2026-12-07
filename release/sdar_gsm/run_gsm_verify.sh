#!/usr/bin/env bash
# CPU-only verification: adapter tests plus environment availability.
set -euo pipefail
cd "${SDAR_NATIVE_SOURCE:-${SDAR_MIXEDQ_SOURCE:?}}"
python=${SDAR_PYTHON:-python3}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
"$python" -B -m pytest release/sdar_gsm/tests -q
args=(--mode doctor)
[[ -n ${GSM_WORKLOAD:-} ]] && args+=(--workload "$GSM_WORKLOAD")
[[ -n ${SDAR_ROOT:-} ]] && args+=(--checkpoint "$SDAR_ROOT/models/SDAR-8B-Chat-b32")
"$python" -B -m release.sdar_gsm.cli "${args[@]}"
