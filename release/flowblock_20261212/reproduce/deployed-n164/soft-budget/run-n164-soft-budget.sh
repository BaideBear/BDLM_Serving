#!/usr/bin/env bash
set -euo pipefail
umask 077

gpu=${1:?physical GPU 0 or 4}
case "$gpu" in
  0) plan=('llada 1' 'sdar 2' 'sdar 4' 'llada 8' 'sdar 16' 'llada 32') ;;
  4) plan=('sdar 1' 'llada 2' 'llada 4' 'sdar 8' 'llada 16' 'sdar 32') ;;
  *) exit 2 ;;
esac

project=/data1/project_data/gx-erqw-20261123
base="$project/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212"
manifest="$project/runtime/sharegpt-serving-v1/input/manifest.json"
stage="$base/soft-budget"
runtime="$project/runtime/mixedq-srt-1201"

"$runtime/venv/bin/python" - "$base/quality-speed-all.ok" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    witness = json.load(stream)
assert (witness['phase'], witness['accepted']) == ('all', 216)
PY
printf '%s  %s\n' '1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29' "$manifest" |
  sha256sum --check --status
export SDAR_ROOT="$project" SDAR_RUNTIME="$runtime"
export SDAR_HEADROOM_PERCENT=0 SDAR_SINGLE_BLOCK=1 SDAR_RIGHT_KV_REFRESH=0
export SCHEDULER_RECORD_Q64_COUNTS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDAR_TIMEOUT=14400
export SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648
export GPU="$gpu" CHECKPOINT=/data1/model/LLaDA2.1-mini
export WORKLOAD_CORPUS="$manifest" MIXEDQ_PY="$runtime/venv/bin/python"
export MIXEDQ_ENTRY=release.quality_recovery_20261211.llada BACKEND_TIMEOUT=14400
export SGLANG_CHECKOUT="$runtime/sglang-llada-prefill-kv-1204-v1"
deps=/data1/project_data/gx-loopep-20261119/fastenv
export PATH="$runtime/venv/bin:/usr/local/cuda/bin:$deps/bin:$PATH"
export PYTHONPATH="$SGLANG_CHECKOUT/python:$deps/lib/python3.12/site-packages"
export SCHEDULER_NATIVE_PRICE_LIB="$stage/code/compiled-cpu/libmixedq_price.so"
export SCHEDULER_QUOTE_EXTENSION="$stage/code/compiled-cpu/_mixedq_quote_state.so"
unset BDLM_QUALITY_SPEED_QUEUE BDLM_FIXED_Q_ARM MIXEDQ_MEASUREMENT_COUNT
unset SDAR_EXPERIMENT_SOFT_Q_TARGET LLADA_EXPERIMENT_SOFT_Q_TARGET
cd "$stage/code"
sha256sum --check --status compiled-cpu/checksums.sha256
mkdir -p "$stage/results"

for job in "${plan[@]}"; do
  read -r model batch <<<"$job"
  if [[ $model == llada ]]; then alternative=scaled; else alternative=expanded; fi
  if [[ $batch == 2 || $batch == 8 || $batch == 16 ]]; then
    arms=("$alternative" published)
  else
    arms=(published "$alternative")
  fi
  for arm in "${arms[@]}"; do
    out="$stage/results/$model-sharegpt-bs$batch-$arm"
    if [[ -s "$out.exit" && $(cat "$out.exit") == 0 ]]; then
      continue
    fi
    test ! -e "$out"
    printf '%s start %s ShareGPT BS%s %s\n' "$(date -Is)" "$model" "$batch" "$arm"
    rc=0
    case "$model:$arm" in
      llada:scaled) export LLADA_EXPERIMENT_SOFT_Q_TARGET=$((batch * 2320 / 256)) ;;
      sdar:expanded) export SDAR_EXPERIMENT_SOFT_Q_TARGET=$((32 * batch)) ;;
      *) unset SDAR_EXPERIMENT_SOFT_Q_TARGET LLADA_EXPERIMENT_SOFT_Q_TARGET ;;
    esac
    if [[ $model == llada ]]; then
      RESULT_DIR="$out" PYTHONPATH="$PWD:$PYTHONPATH" "$MIXEDQ_PY" -m release.phase_gate measure -- \
        bash tools/mixedq_h800_screen.sh "$batch" || rc=$?
    else
      PYTHONPATH="$PWD:$PYTHONPATH" bash release/quality_recovery_20261211/run_sdar.sh "$gpu" "$batch" "$manifest" "$out" || rc=$?
    fi
    printf '%s\n' "$rc" >"$out.exit"
    ((rc == 0)) || exit "$rc"
    printf '%s finished %s ShareGPT BS%s %s\n' "$(date -Is)" "$model" "$batch" "$arm"
  done
done
