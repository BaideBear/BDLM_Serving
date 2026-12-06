#!/usr/bin/env bash
# Native baselines under the same one-GPU request-count protocol.
set -euo pipefail
umask 077
[[ $# -ge 4 && $2 =~ ^[A-Za-z0-9_-]+$ && ( $3 == 0 || $3 == 4 ) ]] || exit 2
method=$1 run=$2
export GPU=$3
shift 3
for n in "$@"; do
  case "$n" in 16|32|64|128|256) ;; *) exit 2 ;; esac
done
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
deps=/data1/project_data/gx-loopep-20261119/fastenv
cd "$(dirname "$0")/.."
export WORKLOAD_CORPUS="${root%/*}/response-extension-20261201/samples.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export BACKEND_TIMEOUT=5400
case "$method" in
  flowblock)
    flow_site="${FLOWBLOCK_SITE:?isolated FlowBlock dependencies}"
    legacy_site=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/lib/python3.12/site-packages
    torch28="$root/optimus-native-venv-7343a37-1204"
    export MIXEDQ_ENTRY=tools.mixedq_flowblock_speed MIXEDQ_PY="$torch28/bin/python"
    export PYTHONPATH="$flow_site:$torch28/lib/python3.12/site-packages:$deps/lib/python3.12/site-packages:$legacy_site"
    export FLOWBLOCK_SOURCE="$root/flowblock-upstream-8f730a2"
    export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini FLOWBLOCK_REQUEST_COUNT=2048
    ;;
  ar)
    ar_site="${SGLANG_AR_SITE:?isolated tokenizer dependencies}"
    export MIXEDQ_ENTRY=tools.mixedq_ar_speed MIXEDQ_PY="$deps/bin/python"
    export PYTHONPATH="$ar_site:$root/sglang-pinned/python"
    export CHECKPOINT=/data0/ysy/models/lmsys/longchat-7b-v1.5-32k AR_REQUEST_COUNT=2048
    ;;
  *) exit 2 ;;
esac
lane="$root/$run-h$GPU"
mkdir "$lane"
trap 'rc=$?; printf "%s\n" "$rc" > "$lane/exit"' EXIT
failed=0
for n in "$@"; do
  export RESULT_DIR="$lane/b$n"
  rc=0
  bash tools/mixedq_h800_screen.sh "$n" || rc=$?
  printf '%s\n' "$rc" > "$lane/b$n.exit"
  if [[ $rc == 92 ]]; then exit 92; fi
  if [[ $rc != 0 ]]; then failed=1; fi
done
exit "$failed"
