#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ( $# == 4 || $# == 5 ) && $1 =~ ^(0|4)$ && $2 =~ ^(2|4|8|16|32|64)$ && $3 =~ ^(pilot|formal)$ && $4 =~ ^[a-zA-Z0-9_-]+$ ]]
cd "$(dirname "$0")/../.."
r=/data1/project_data/gx-erqw-20261123
d=$r/runtime/mixedq-srt-1201
deps=/data1/project_data/gx-loopep-20261119/fastenv
export GPU=$1 MIXEDQ_PY="$d/venv/bin/python" MIXEDQ_ENTRY=experiments.gemma-serving.mixedq_cli
case ${5:-mixedq} in
    native) [[ $2 != 64 && $3 == formal ]] || { echo "native v4: BS64 already OOM; formal only" >&2; exit 2; }
            export MIXEDQ_ENTRY=experiments.gemma-serving.native_cli ;;
    mixedq) ;;
    *) exit 2 ;;
esac
export RESULT_DIR="$d/$4" GEMMA_SERVING_INPUTS="$d/gemma-serving-inputs-1206"
export WORKLOAD_CORPUS="$r/runtime/response-extension-20261201/samples.json"
export CHECKPOINT="$r/models/diffusiongemma-cd40195" SGLANG_CHECKOUT="$d/sglang-gemma-index-slots-1203-v1"
export PATH="$deps/bin:$PATH" PYTHONPATH="$PWD:$SGLANG_CHECKOUT/python:$r/runtime/diffusiongemma-native-20261125/deps:$deps/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang PYTORCH_ALLOC_CONF=expandable_segments:True
export BACKEND_TIMEOUT=${BACKEND_TIMEOUT:-86400} GEMMA_FIFO_PILOT=0
if [[ $3 == pilot ]]; then export GEMMA_FIFO_PILOT=1; fi
[[ -r "$WORKLOAD_CORPUS" && -r "$CHECKPOINT/config.json" && -r "$GEMMA_SERVING_INPUTS/timing-gemma.json" ]]
"$MIXEDQ_PY" -m "$MIXEDQ_ENTRY" --help >/dev/null
exec bash tools/mixedq_h800_screen.sh "$2"
