#!/usr/bin/env bash
set -euo pipefail
umask 077
model=${1:?llada|sdar}
phase=${2:?large|tiny}
p=/data1/project_data/gx-erqw-20261123
r="$p/runtime/mixedq-srt-1201"
base="$p/runtime/mixedq-v2-1211"
lane="$base/flowblock-w2-physical-20261212"
deps=/data1/project_data/gx-loopep-20261119/fastenv
[[ -s "$lane/stage2.ok" ]]
case "$phase" in
  large) batches=(16 32 64 128 256) ;;
  tiny) [[ -s "$lane/quality-speed-large.ok" ]]; batches=(8) ;;
  *) exit 2 ;;
esac
export BDLM_QUALITY_SPEED_QUEUE=1
export SGLANG_CHECKOUT="$r/sglang-llada-prefill-kv-1204-v1" MIXEDQ_PY="$r/venv/bin/python"
export BACKEND_TIMEOUT=14400 SDAR_TIMEOUT=14400 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648
export SCHEDULER_NATIVE_PRICE_LIB="$lane/quality-speed-code/compiled-cpu/libmixedq_price.so"
export SCHEDULER_QUOTE_EXTENSION="$lane/quality-speed-code/compiled-cpu/_mixedq_quote_state.so"
export SDAR_ROOT="$p" SDAR_RUNTIME="$r"
export PATH="$r/venv/bin:/usr/local/cuda/bin:$deps/bin:$PATH"
export PYTHONPATH="$SGLANG_CHECKOUT/python:$deps/lib/python3.12/site-packages"
unset BDLM_FIXED_Q_ARM FLOWBLOCK_QUALITY_OUTPUT FLOWBLOCK_REQUEST_COUNT MIXEDQ_MEASUREMENT_COUNT
case "$model" in
  llada) export GPU=4 CHECKPOINT=/data1/model/LLaDA2.1-mini ;;
  sdar)
    export GPU=4 CHECKPOINT="$p/models/SDAR-8B-Chat-b32" SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
    export PYTHONPATH="$r/sdar-mixedq-model-v2:$PYTHONPATH" ;;
  *) exit 2 ;;
esac
cd "$lane/quality-speed-code"
if [[ $model == llada ]]; then
  sha256sum --check --status compiled-cpu/checksums.sha256
fi
mkdir -p "$lane/llada-quality-speed-tiny-gpu4"
for batch in "${batches[@]}"; do
  for dataset in gsm8k humaneval mbpp ifeval; do
    export WORKLOAD_CORPUS="$base/flowblock-w2-20261211/quality-inputs/$dataset.json"
    case "$dataset" in
      gsm8k) sha=ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67 ;;
      humaneval) sha=4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f ;;
      mbpp) sha=3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621 ;;
      ifeval) sha=dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11 ;;
    esac
    printf '%s  %s\n' "$sha" "$WORKLOAD_CORPUS" | sha256sum --check --status
    for arm in flowblock mixedq; do
      published="$lane/quality-speed/$arm-$model-$dataset-bs$batch"
      if [[ -e "$published" || -e "$published.exit" ]]; then continue; fi
      export RESULT_DIR="$lane/llada-quality-speed-tiny-gpu4/$arm-$model-$dataset-bs$batch"
      if [[ -s "$RESULT_DIR.exit" && $(cat "$RESULT_DIR.exit") == 0 ]]; then
        continue
      fi
      test ! -e "$RESULT_DIR"
      printf '%s start %s %s %s BS%s\n' "$(date -Is)" "$arm" "$model" "$dataset" "$batch"
      rc=0
      if [[ $arm == flowblock ]]; then
        export MIXEDQ_ENTRY=tools.mixedq_flowblock_srt
        if [[ $batch -le 64 ]]; then
          export FLOWBLOCK_WARMUP_COUNT=$((4*batch))
        elif [[ $model == llada && $batch == 256 ]]; then
          export FLOWBLOCK_WARMUP_COUNT=512
        else
          export FLOWBLOCK_WARMUP_COUNT=256
        fi
        "$MIXEDQ_PY" -m release.phase_gate measure -- bash tools/mixedq_h800_screen.sh "$model" "$batch" || rc=$?
      elif [[ $model == llada ]]; then
        export MIXEDQ_ENTRY=release.quality_recovery_20261211.llada
        "$MIXEDQ_PY" -m release.phase_gate measure -- bash tools/mixedq_h800_screen.sh "$batch" || rc=$?
      else
        unset SDAR_BS256_KV_POOL
        if [[ $dataset == gsm8k && $batch == 256 ]]; then
          export SDAR_BS256_KV_POOL=325792
        fi
        if [[ $dataset == mbpp && $batch == 256 ]]; then
          export SDAR_MEM_FRACTION_STATIC=.835 SDAR_GPU_MEMORY_GB=79.64
        else
          unset SDAR_MEM_FRACTION_STATIC SDAR_GPU_MEMORY_GB
        fi
        bash release/quality_recovery_20261211/run_sdar.sh "$GPU" "$batch" "$WORKLOAD_CORPUS" "$RESULT_DIR" || rc=$?
      fi
      if ((rc == 0)); then
        sha256sum "$WORKLOAD_CORPUS" >"$RESULT_DIR/manifest.sha256"
      fi
      printf '%s\n' "$rc" >"$RESULT_DIR.exit"
      ((rc == 0)) || exit "$rc"
      printf '%s complete %s %s %s BS%s\n' "$(date -Is)" "$arm" "$model" "$dataset" "$batch"
    done
  done
done
