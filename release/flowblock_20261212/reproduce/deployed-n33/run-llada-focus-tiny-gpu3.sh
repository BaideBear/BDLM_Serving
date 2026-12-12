#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/data0/gs/mixedq-n33-20261209
stage="$root/runs/flowblock-w2-physical-20261212"
inputs="$root/runs/flowblock-w2-20261211/quality-inputs"
workspace=/home/gs/.local/share/focus-sharegpt-20261208
focus="$workspace/FOCUS/SGLangFOCUS"
model=${1:?llada|sdar}
gpu=${2:?2|3}
phase=${3:?large|tiny}
code="$stage/quality-speed-code"
runner="$code/release/sharegpt_main_20261210/focus/focus_native_runner.py"
p="$workspace/venv/bin/python"
[[ "$gpu" == 2 || "$gpu" == 3 ]]
[[ -s "$stage/stage2.ok" ]]
case "$phase" in
  large) batches=(16 32 64 128 256) ;;
  tiny) [[ -s "$stage/quality-speed-large.ok" ]]; batches=(delegated) ;;
  *) exit 2 ;;
esac
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$workspace/venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$code"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True BDLM_QUALITY_SPEED_QUEUE=1
export FOCUS_CLUSTER=n33 FOCUS_GPU_INDEX="$gpu"
FOCUS_GPU_UUID=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export FOCUS_GPU_UUID
case "$model" in
  llada) checkpoint=/data1/model/LLaDA2.1-mini; config="$focus/configs/llada2_focus.yaml" ;;
  sdar) checkpoint=/data1/model/SDAR-8B-Chat-b32; config="$workspace/configs/sdar_focus_0p9.yaml" ;;
  *) exit 2 ;;
esac
cd "$code"
mkdir -p "$stage/llada-focus-tiny-gpu3"
for batch in "${batches[@]}"; do
  for job in "${@:4}"; do
    read -r dataset batch <<<"$job"
    case "$dataset" in
      gsm8k) sha=ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67 ;;
      humaneval) sha=4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f ;;
      mbpp) sha=3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621 ;;
      ifeval) sha=dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11 ;;
    esac
    published="$stage/quality-speed/focus-$model-$dataset-bs$batch"
    if [[ -e "$published" || -e "$published.exit" ]]; then continue; fi
    out="$stage/llada-focus-tiny-gpu3/focus-$model-$dataset-bs$batch"
    if [[ -s "$out.exit" && $(cat "$out.exit") == 0 ]]; then
      continue
    fi
    test ! -e "$out"
    extra=()
    if [[ "$model" == llada && "$batch" == 1 ]]; then extra=(--max-total-tokens 16384); fi
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 64 || -n "$apps" ]]; then
      echo "n33 GPU $gpu in use, stopped before $model $dataset"
      exit 15
    fi
    printf '%s start FOCUS %s %s BS%s\n' "$(date -Is)" "$model" "$dataset" "$batch"
    rc=0
    CUDA_VISIBLE_DEVICES="$FOCUS_GPU_UUID" timeout --kill-after=20s 14400s "$p" -m release.phase_gate measure -- \
      "$p" "$runner" --model "$model" --manifest "$inputs/$dataset.json" --checkpoint "$checkpoint" \
      --focus-root "$focus" --algorithm-config "$config" --batch "$batch" --expected-manifest-sha256 "$sha" \
      --output "$out" "${extra[@]}" >"$out.launch.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$out.exit"
    ((rc == 0)) || exit "$rc"
    printf '%s complete FOCUS %s %s BS%s\n' "$(date -Is)" "$model" "$dataset" "$batch"
  done
done
