#!/usr/bin/env bash
set -euo pipefail
umask 077

root=/data0/gs/mixedq-n33-20261209
stage="$root/runs/flowblock-w2-physical-20261212"
inputs="$root/runs/flowblock-w2-20261211/quality-inputs"
checkout="$root/sglang-llada-prefill-kv-1204-v1"
model=${1:?llada or sdar}
gpu=${2:?physical GPU 2 or 3}
shift 2
[[ -s "$stage/stage2.ok" && ! -e "$stage/quality-speed-large.ok" ]]
[[ $(cat "$stage/$model-quality-speed-large.exit") == 0 ]]
[[ "$gpu" == 2 || "$gpu" == 3 ]]
export BDLM_QUALITY_SPEED_QUEUE=1 CUDA_HOME=/usr/local/cuda-12.6 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="$root/venv/bin:$CUDA_HOME/bin:$PATH" PYTHONPATH="$stage/code:$checkout/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648
case "$model" in
  llada) checkpoint=/data1/model/LLaDA2.1-mini ;;
  sdar)
    checkpoint=/data1/model/SDAR-8B-Chat-b32
    export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
    export PYTHONPATH="$root/sdar-mixedq-model-v2:$PYTHONPATH" ;;
  *) exit 2 ;;
esac

cd "$stage/code"
for cell; do
  IFS=: read -r dataset batch <<< "$cell"
  [[ $batch == 128 || $batch == 256 ]]
  warmup=256
  if [[ $model == llada && $batch == 256 ]]; then warmup=512; fi
  case "$dataset" in
    gsm8k) sha=ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67 ;;
    humaneval) sha=4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f ;;
    mbpp) sha=3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621 ;;
    ifeval) sha=dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11 ;;
    *) exit 2 ;;
  esac
  corpus="$inputs/$dataset.json"
  out="$stage/quality-speed/flowblock-$model-$dataset-bs$batch"
  printf '%s  %s\n' "$sha" "$corpus" | sha256sum --check --status
  if [[ -s "$out.exit" || -e "$out" ]]; then continue; fi

  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 64 || -n "$apps" ]]; then
    echo "n33 GPU $gpu is busy before $model $dataset"
    exit 15
  fi
  mkdir "$out"
  printf '%s\n' "$uuid" >"$out/gpu.uuid"
  sha256sum tools/mixedq_flowblock_srt.py bdlm_serving/methods/flowblock/{w2,profiles}.py \
    release/benchmark_queue.py release/sdar_gsm/workload.py experiments/gemma-serving/native_fifo.py >"$out/code.sha256"
  unset PYTORCH_CUDA_ALLOC_CONF
  if [[ $model == sdar && $batch == 256 ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    printf 'PYTORCH_CUDA_ALLOC_CONF=%s\n' "$PYTORCH_CUDA_ALLOC_CONF" >"$out/pytorch-allocator.txt"
  fi
  printf '%s start FlowBlock %s %s BS%s\n' "$(date -Is)" "$model" "$dataset" "$batch"
  rc=0
  CUDA_VISIBLE_DEVICES="$uuid" timeout --kill-after=20s 14400s "$root/venv/bin/python" \
    -m release.phase_gate measure -- "$root/venv/bin/python" -u -m tools.mixedq_flowblock_srt \
    --model "$model" --checkpoint "$checkpoint" --checkout "$checkout" --corpus "$corpus" \
    --batch-size "$batch" --warmup-count "$warmup" --out "$out/fifo" >"$out/flowblock.log" 2>&1 || rc=$?
  if ((rc == 0)); then sha256sum "$corpus" >"$out/manifest.sha256"; fi
  printf '%s\n' "$rc" >"$out.exit"
  printf '%s finished FlowBlock %s %s BS%s exit %s\n' "$(date -Is)" "$model" "$dataset" "$batch" "$rc"
done
