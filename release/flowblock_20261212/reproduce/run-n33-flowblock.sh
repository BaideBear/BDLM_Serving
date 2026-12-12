#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/data0/gs/mixedq-n33-20261209
stage="$root/runs/flowblock-w2-20261211"
inputs="$root/runs/longbench-1024-20261211/input"
dataset=${1:?corpus}
gpu=${2:?physical GPU}
batch=${3:-2}
[[ "$batch" =~ ^(1|2|4|8)$ ]]
[[ "$gpu" == 2 || "$gpu" == 3 ]]
case $dataset in
  wildchat) sha=fe42f475ffcf1c51ab75c448ad4f24f75623bc569b5d0e64cc6f3d42e24c2cd2 ;;
  longbench) sha=f3a61322889c4726444b913c26885d5a309f336c1712146317ed797111cd9eff ;;
  *) exit 2 ;;
esac
checkpoint=/data1/model/LLaDA2.1-mini
checkout="$root/sglang-llada-prefill-kv-1204-v1"
corpus="$inputs/$dataset-1024.json"
out="$stage/results/llada-$dataset-bs$batch"
test ! -e "$out" && mkdir "$out"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$root/venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$stage/code:$checkout/python"
export SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648 CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "$sha  $corpus" | sha256sum --check --status
cd "$stage/code"
sha256sum tools/mixedq_flowblock_srt.py bdlm_serving/methods/flowblock/w2.py experiments/gemma-serving/native_fifo.py > "$out/code.sha256"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 64 || -n "$apps" ]]; then
  printf 'n33 GPU %s is in use before launch (memory %s, PIDs %s)\n' "$gpu" "$used" "$apps"
  exit 15
fi
export CUDA_VISIBLE_DEVICES="$uuid"
printf '%s\n' "$uuid" > "$out/gpu.uuid"
printf '%s n33 GPU%s start LLaDA %s BS%s\n' "$(date -Is)" "$gpu" "$dataset" "$batch"
rc=0
timeout --kill-after=20s 12000s "$root/venv/bin/python" -u -m tools.mixedq_flowblock_srt \
  --model llada --checkpoint "$checkpoint" --checkout "$checkout" --corpus "$corpus" --batch-size "$batch" \
  --out "$out/fifo" > "$out/flowblock.log" 2>&1 || rc=$?
printf '%s n33 GPU%s exit %s\n' "$(date -Is)" "$gpu" "$rc"
exit "$rc"
