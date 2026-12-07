#!/usr/bin/env bash
# Seal the post-timing export under the exclusive score gate.  No GPU, no decode.
set -euo pipefail
umask 077
workload=${1:?absolute workload JSON}; outputs=${2:?run outputs.jsonl}; seal=${3:?new seal.json}
[[ $workload == /* && $outputs == /* && $seal == /* && ! -e $seal ]]
src=${SDAR_NATIVE_SOURCE:-${SDAR_MIXEDQ_SOURCE:?}}
deps=/data1/project_data/gx-loopep-20261119/fastenv
python=${SDAR_PYTHON:-$deps/bin/python}
workload_dir=$(dirname "$workload")
cd "$src"
export PYTHONPATH="$src:$workload_dir:$deps/lib/python3.12/site-packages:${PYTHONPATH:-}"
args=(--mode seal --workload "$workload" --inputs "$outputs" --output "$seal")
manifest=$(dirname "$outputs")/queue-manifest.jsonl
[[ -f $manifest ]] && args+=(--queue-manifest "$manifest")
exec "$python" -B -m release.phase_gate score -- \
    "$python" -B -m release.sdar_gsm.cli "${args[@]}"
