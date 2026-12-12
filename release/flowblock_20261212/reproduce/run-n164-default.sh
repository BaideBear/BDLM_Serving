#!/usr/bin/env bash
set -euo pipefail
umask 077
model=${1:?llada|sdar}
phase=${2:?tiny|large|reference}
p=/data1/project_data/gx-erqw-20261123
lane="$p/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212"
r="$p/runtime/mixedq-srt-1201"
deps=/data1/project_data/gx-loopep-20261119/fastenv
holder=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
eval_inputs="$p/runtime/mixedq-v2-1211/longbench-1024-20261211/input"
cd "$lane/code"
unset FLOWBLOCK_REQUEST_COUNT FLOWBLOCK_WARMUP_COUNT FLOWBLOCK_DELIVERY_PROBE
export MIXEDQ_ENTRY=tools.mixedq_flowblock_srt MIXEDQ_PY="$r/venv/bin/python" SGLANG_CHECKOUT="$r/sglang-llada-prefill-kv-1204-v1"
export BACKEND_TIMEOUT=12000 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export PYTHONPATH="$SGLANG_CHECKOUT/python:$deps/lib/python3.12/site-packages"
export PATH="$r/venv/bin:/usr/local/cuda/bin:$deps/bin:$PATH"
export SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648
case "$model" in
  llada) export GPU=0 CHECKPOINT=/data1/model/LLaDA2.1-mini ;;
  sdar)
    export GPU=4 CHECKPOINT="$p/models/SDAR-8B-Chat-b32" SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
    export PYTHONPATH="$r/sdar-mixedq-model-v2:$PYTHONPATH" ;;
  *) exit 2 ;;
esac

if [[ $phase == reference ]]; then
  if [[ $model == llada ]]; then
    t="$r/optimus-native-venv-7343a37-1204"
    export MIXEDQ_ENTRY=tools.mixedq_flowblock_speed MIXEDQ_PY="$t/bin/python"
    export PYTHONPATH="$r/flowblock-check.QBA3XJ:$t/lib/python3.12/site-packages:$deps/lib/python3.12/site-packages:/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/lib/python3.12/site-packages"
    export FLOWBLOCK_SOURCE="$r/flowblock-upstream-8f730a2" CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini
  else
    export MIXEDQ_ENTRY=tools.mixedq_flowblock_sdar_reference MIXEDQ_PY="$p/runtime/venv/bin/python"
    unset PYTHONPATH SGLANG_EXTERNAL_MODEL_PACKAGE
  fi
  export WORKLOAD_CORPUS="$p/runtime/sharegpt-serving-v1/input/manifest.json"
  export FLOWBLOCK_REQUEST_COUNT=8 FLOWBLOCK_WARMUP_COUNT=0 FLOWBLOCK_DELIVERY_PROBE=1 BACKEND_TIMEOUT=1500
  echo "1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29  $WORKLOAD_CORPUS" | sha256sum -c --status
  mkdir -p "$lane/results"
  for batch in 1 2; do
    export RESULT_DIR="$lane/results/reference-$model-sharegpt-bs$batch"
    rc=0
    bash tools/mixedq_h800_screen.sh "$batch" || rc=$?
    printf '%s\n' "$rc" >"$RESULT_DIR.exit"
    ((rc == 0)) || exit "$rc"
  done
  exit 0
fi

case "$phase" in
  tiny)
    for name in llada sdar; do
      until test -s "$lane/$name-reference.exit"; do sleep 5; done
      [[ $(cat "$lane/$name-reference.exit") == 0 ]]
    done
    plan=(sharegpt:1 sharegpt:2 wildchat:1 longbench:1 wildchat:2 longbench:2
          sharegpt:4 wildchat:4 longbench:4 sharegpt:8 wildchat:8 longbench:8)
    ;;
  large)
    for name in llada sdar; do
      [[ $(cat "$lane/$name-srt-tiny.exit") == 0 ]]
    done
    plan=()
    for batch in 16 32 64 128 256; do
      for corpus in sharegpt wildchat longbench; do
        plan+=("$corpus:$batch")
      done
    done
    ;;
  *) exit 2 ;;
esac
mkdir -p "$lane/results"
(cd "$eval_inputs" && sha256sum --check --status checksums.sha256)
for cell in "${plan[@]}"; do
  corpus=${cell%:*}
  batch=${cell##*:}
  if [[ $corpus == sharegpt ]]; then
    export WORKLOAD_CORPUS="$p/runtime/sharegpt-serving-v1/input/manifest.json"
    echo "1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29  $WORKLOAD_CORPUS" | sha256sum -c --status
  else
    export WORKLOAD_CORPUS="$eval_inputs/$corpus-1024.json"
  fi
  export RESULT_DIR="$lane/results/$model-$corpus-bs$batch"
  if [[ -s "$RESULT_DIR.exit" && $(cat "$RESULT_DIR.exit") == 0 ]]; then
    continue
  fi
  if [[ -e $RESULT_DIR ]]; then
    echo "Existing incomplete cell requires replay with a fresh result directory: $model $corpus $batch"
    exit 10
  fi
  printf 'start %s %s BS%s %s\n' "$model" "$corpus" "$batch" "$(date -Is)"
  rc=0
  bash tools/mixedq_h800_screen.sh "$model" "$batch" || rc=$?
  printf '%s\n' "$rc" >"$RESULT_DIR.exit"
  printf 'end %s %s BS%s rc=%s %s\n' "$model" "$corpus" "$batch" "$rc" "$(date -Is)"
  ((rc == 0)) || exit "$rc"
done
