#!/usr/bin/env bash
# CPU-only, independent scoring after the wall clock and export are complete.
set -euo pipefail
umask 077
workload=${1:?absolute workload JSON}; inputs=${2:?run outputs.jsonl}; score=${3:?new score.json}
seal=${4:-}
[[ $workload == /* && $inputs == /* && $score == /* && ! -e $score ]]
src=${SDAR_NATIVE_SOURCE:-${SDAR_MIXEDQ_SOURCE:?}}
deps=/data1/project_data/gx-loopep-20261119/fastenv
python=${SDAR_PYTHON:-$deps/bin/python}
scorer=${GSM_SCORER:?pinned upstream dataset.py}
root=${SDAR_ROOT:?checkpoint root for offline decoding}
workload_dir=$(dirname "$workload")
cd "$src"
export PYTHONPATH="$src:$workload_dir:$deps/lib/python3.12/site-packages:${PYTHONPATH:-}"
args=(--mode score --workload "$workload" --inputs "$inputs" --output "$score"
      --official-scorer "$scorer" --checkpoint "$root/models/SDAR-8B-Chat-b32")
[[ -n $seal ]] && args+=(--seal "$seal")
exec "$python" -B -m release.phase_gate score -- \
    "$python" -B -m release.sdar_gsm.cli "${args[@]}"
