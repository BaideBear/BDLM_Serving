#!/usr/bin/env bash
# Hold GPUs 0 and 4 once while one model/method arm runs all ShareGPT batches.
#
#   run_sweep_arm.sh MODEL ARM RESULTS_DIR
#
# MODEL is sdar30b, llada20, or llada21; ARM is mixedq or native.  FAILED runs without a
# zero .exit marker block restart; completed batches are skipped on resume.
set -euo pipefail
model=${1:?model}
arm=${2:?arm}
results=${3:?absolute fresh-or-resumable results directory}
[[ "$results" == /* ]]
[[ "$model" =~ ^(sdar30b|llada20|llada21)$ && "$arm" =~ ^(mixedq|native)$ ]]
code=$(cd "$(dirname "$0")/../.." && pwd)
runtime=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
cd "$code"
mkdir -p "$results"
run_id=${TP2_SWEEP_ID:-$(date +%Y%m%d-%H%M%S)}
run_dir="$results/sweep-$model-$arm-$run_id.holder"
launch_log="$results/sweep-$model-$arm-$run_id.launch.log"
printf '%s START sweep %s %s results=%s\n' "$(date -Is)" "$model" "$arm" "$results"
rc=0
"$runtime/venv/bin/python" -m release.phase_gate measure -- \
    "$holder" -B -u -m experiments.sdar-serving.tp2_handoff \
    --python /bin/bash --run-dir "$run_dir" \
    --timeout "${TP2_SWEEP_TIMEOUT:-86400}" --execute -- \
    "$code/release/tp2_20261216/run_sweep_inner.sh" \
    "$model" "$arm" "$results" "$code" >"$launch_log" 2>&1 || rc=$?
printf '%s END   sweep %s %s rc=%s\n' "$(date -Is)" "$model" "$arm" "$rc"
exit "$rc"
