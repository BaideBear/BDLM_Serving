#!/usr/bin/env bash
set -euo pipefail
from=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
to=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-20261211
for model in llada sdar; do
  ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "grep -qx 0 '$from/$model-flowblock-quality.exit'"
  ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "grep -qx 0 '$to/$model-focus-quality.exit'"
done
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "mkdir -p '$to/quality-scoring/first-pass'"
for model in llada sdar; do
  for dataset in gsm8k humaneval mbpp ifeval; do
    key="flowblock-original-$model-$dataset"
    source="$from/quality-results/$key/static/first-pass.jsonl"
    target="$to/quality-scoring/first-pass/$key.jsonl"
    ssh -o BatchMode=yes -o ConnectTimeout=8 n164 "test -s '$source' && cat '$source'" |
      ssh -o BatchMode=yes -o ConnectTimeout=8 n33 "set -e; umask 077; cat >'$target.incoming'; test -s '$target.incoming'; mv '$target.incoming' '$target'"
  done
done
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 bash -s <<'REMOTE'
set -euo pipefail
umask 077
root=/data0/gs/mixedq-n33-20261209
d="$root/runs/flowblock-w2-20261211"
cd "$d/quality-code"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in flowblock-original focus; do
  for model in llada sdar; do
    case "$model" in llada) checkpoint=/data1/model/LLaDA2.1-mini;; sdar) checkpoint=/data1/model/SDAR-8B-Chat-b32;; esac
    for dataset in gsm8k humaneval mbpp ifeval; do
      out="$d/quality-scoring/$arm-$model-$dataset"
      if [[ -s "$out/score.json" ]]; then continue; fi
      if [[ $arm == focus ]]; then
        source="$d/focus-quality/$model-$dataset/outputs.jsonl"
      else
        source="$d/quality-scoring/first-pass/$arm-$model-$dataset.jsonl"
      fi
      printf 'Scoring %s %s %s\n' "$arm" "$model" "$dataset"
      "$root/venv/bin/python" score_quality.py --dataset "$dataset" \
        --manifest "$d/quality-inputs/$dataset.json" --checkpoint "$checkpoint" \
        --outputs "$source" --gsm-scorer "$d/quality-inputs/gsm8k_dataset.py" --out "$out"
    done
  done
done
REMOTE
