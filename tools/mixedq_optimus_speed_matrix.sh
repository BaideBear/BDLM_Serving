#!/usr/bin/env bash
set -euo pipefail
umask 077

[[ $# -ge 3 && $1 =~ ^[a-zA-Z0-9_-]+$ && ( $2 == 0 || $2 == 4 ) ]] || exit 2
run=$1
export GPU=$2
shift 2
for n in "$@"; do
  case "$n" in 16|32|64|128|256) ;; *) exit 2 ;; esac
done

root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
cd "$(dirname "$0")/.."
export OPTIMUS_NATIVE_SOURCE="$root/optimus-t2t-ibs-7343a37-calibration-1204-v3"
export MIXEDQ_PY="$root/optimus-native-venv-7343a37-1204/bin/python"
export PYTHONPATH="$PWD:$OPTIMUS_NATIVE_SOURCE/engine:$OPTIMUS_NATIVE_SOURCE"
export WORKLOAD_CORPUS="${root%/*}/response-extension-20261201/samples.json"
export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MIXEDQ_ENTRY=tools.mixedq_optimus_native BACKEND_TIMEOUT=2700
export SCHEDULER_COHORT=extension90 SCHEDULER_SEED=20261206
export OPTIMUS_PREFILL_ROWS=8192 OPTIMUS_REQUEST_COUNT=2048
test -r "$WORKLOAD_CORPUS"

lane="$root/$run-h$GPU"
mkdir "$lane"
trap 'rc=$?; printf "%s\n" "$rc" > "$lane/exit"' EXIT
failed=0
for n in "$@"; do
  export OPTIMUS_ELASTIC_N=$n OPTIMUS_FIFO_BACKLOG=$n RESULT_DIR="$lane/b$n"
  rc=0
  bash tools/mixedq_h800_screen.sh elastic || rc=$?
  printf '%s\n' "$rc" > "$lane/b$n.exit"
  if [[ $rc == 92 ]]; then exit 92; fi
  if [[ $rc != 0 ]]; then failed=1; fi
done
exit "$failed"
