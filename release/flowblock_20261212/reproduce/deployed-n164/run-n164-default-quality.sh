#!/usr/bin/env bash
set -euo pipefail
umask 077
model=${1:?llada|sdar}
p=/data1/project_data/gx-erqw-20261123
lane="$p/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212"
r="$p/runtime/mixedq-srt-1201"
deps=/data1/project_data/gx-loopep-20261119/fastenv
cd "$lane/quality-code"
for name in llada sdar; do
  [[ $(cat "$lane/$name-srt-tiny.exit") == 0 && $(cat "$lane/$name-srt-large.exit") == 0 ]]
done
export FLOWBLOCK_QUALITY_OUTPUT=1 FLOWBLOCK_WARMUP_COUNT=0 BACKEND_TIMEOUT=14400
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$model" in
  llada)
    t="$r/optimus-native-venv-7343a37-1204"
    export GPU=0 MIXEDQ_ENTRY=tools.mixedq_flowblock_speed MIXEDQ_PY="$t/bin/python"
    export PYTHONPATH="$r/flowblock-check.QBA3XJ:$t/lib/python3.12/site-packages:$deps/lib/python3.12/site-packages:/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/lib/python3.12/site-packages"
    export FLOWBLOCK_SOURCE="$r/flowblock-upstream-8f730a2" CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini ;;
  sdar)
    export GPU=4 MIXEDQ_ENTRY=tools.mixedq_flowblock_sdar_reference MIXEDQ_PY="$p/runtime/venv/bin/python"
    export CHECKPOINT="$p/models/SDAR-8B-Chat-b32"
    export FLOWBLOCK_SDAR_PREFILL_BATCH_SIZE=8 ;;
  *) exit 2 ;;
esac
mkdir -p "$lane/quality-results"
printf 'PYTORCH_CUDA_ALLOC_CONF=%s\n' "$PYTORCH_CUDA_ALLOC_CONF" \
  >"$lane/quality-results/$model-pytorch-allocator.txt"
sha256sum docs/flowblock-quality-protocol.md bdlm_serving/methods/flowblock/profiles.py \
  >"$lane/quality-results/$model-protocol.sha256"
PYTHONPATH="$PWD" "$r/venv/bin/python" - "$model" <<'PYTHON'
import sys
from bdlm_serving.methods.flowblock.profiles import WINDOW, profile_for

profile = profile_for(sys.argv[1])
if (WINDOW, profile.confidence, profile.spawn) != (2, .5, .6):
    raise RuntimeError("FlowBlock quality must use the archived default profile")
print(f"Verified shared FlowBlock quality parameters: W={WINDOW}, "
      f"decode={profile.confidence}, spawn={profile.spawn}.")
PYTHON
for dataset in gsm8k humaneval mbpp ifeval; do
  case "$dataset" in
    gsm8k)
      sha=ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67
      export WORKLOAD_CORPUS="$p/runtime/gsm8k-release-inputs-20261207-kf356bf1/manifest.json" FLOWBLOCK_REQUEST_COUNT=1319 ;;
    humaneval)
      sha=4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f
      export WORKLOAD_CORPUS="$p/runtime/other-eval-sdar-LIk9JJFs/manifests/$dataset.json" FLOWBLOCK_REQUEST_COUNT=164 ;;
    mbpp)
      sha=3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621
      export WORKLOAD_CORPUS="$p/runtime/other-eval-sdar-LIk9JJFs/manifests/$dataset.json" FLOWBLOCK_REQUEST_COUNT=500 ;;
    ifeval)
      sha=dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11
      export WORKLOAD_CORPUS="$p/runtime/other-eval-sdar-LIk9JJFs/manifests/$dataset.json" FLOWBLOCK_REQUEST_COUNT=541 ;;
  esac
  echo "$sha  $WORKLOAD_CORPUS" | sha256sum -c --status
  export RESULT_DIR="$lane/quality-results/flowblock-original-$model-$dataset"
  if [[ -s "$RESULT_DIR.exit" && $(cat "$RESULT_DIR.exit") == 0 ]]; then
    continue
  fi
  test ! -e "$RESULT_DIR"
  unset FLOWBLOCK_LLADA_ATTENTION_REQUEST_CHUNK
  if [[ $model == llada && $dataset == mbpp ]]; then
    export FLOWBLOCK_LLADA_ATTENTION_REQUEST_CHUNK=8
  fi
  printf '%s start FlowBlock original quality %s %s BS64\n' "$(date -Is)" "$model" "$dataset"
  rc=0
  "$r/venv/bin/python" -m release.phase_gate measure -- bash tools/mixedq_h800_screen.sh 64 || rc=$?
  if ((rc == 0)); then
    "$r/venv/bin/python" - "$RESULT_DIR/static/summary.json" "$model" <<'PYTHON' || rc=$?
import json
import os
from pathlib import Path
import sys

row = json.loads(Path(sys.argv[1]).read_bytes())
if sys.argv[2] == "llada":
    observed = (row["window"], row["decode_threshold"], row["spawn_threshold"])
    if row["continuation_start"] != "unpadded_prompt_width":
        raise RuntimeError("FlowBlock LLaDA first-pass answer did not start at the original prompt length")
    chunk_size = os.environ.get("FLOWBLOCK_LLADA_ATTENTION_REQUEST_CHUNK")
    if chunk_size and (row["attention_memory"]["request_chunk_size"] != int(chunk_size)
                       or row["attention_memory"]["chunked_layer_calls"] <= 0
                       or row["attention_memory"]["tail_only_writebacks"] <= 0):
        raise RuntimeError("Expected the LLaDA MBPP long-attention memory fallback")
else:
    observed = (row["controller"]["window"], row["decoder"]["confidence_threshold"],
                row["controller"]["gate_threshold"])
    if (row["batch_size"], row["prefill_batch_size"]) != (64, int(os.environ["FLOWBLOCK_SDAR_PREFILL_BATCH_SIZE"])):
        raise RuntimeError("Unexpected SDAR quality cohort or prefill microbatch size")
if observed != (2, .5, .6):
    raise RuntimeError(f"Unexpected FlowBlock quality settings: {observed}")
PYTHON
  fi
  printf '%s\n' "$rc" >"$RESULT_DIR.exit"
  ((rc == 0)) || exit "$rc"
  printf '%s complete FlowBlock original quality %s %s BS64\n' "$(date -Is)" "$model" "$dataset"
done
