#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$(cd "$(dirname "$0")" && pwd)
host=$1
GPU=$2
batch=$3
threshold=$4
attempt=${5:-}
[[ "$batch" =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
[[ "$threshold" =~ ^0\.(70|75|80|85|90|95)$ && "$attempt" =~ ^(-r[1-9][0-9]*)?$ ]]
percent=0
test -f "$stage/threshold.ready"

case "$host:$GPU" in
    n164:0|n164:4)
        project=/data1/project_data/gx-erqw-20261123/runtime
        runtime="$project/mixedq-srt-1201"
        manifest="$project/sharegpt-serving-v1/input/manifest.json"
        deps=/data1/project_data/gx-loopep-20261119/fastenv
        extra=":$deps/lib/python3.12/site-packages"
        export CUDA_HOME=/usr/local/cuda
        export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$deps/bin:$PATH"
        ;;
    n33:2|n33:3)
        runtime=/data0/gs/mixedq-n33-20261209
        manifest="$runtime/sharegpt/manifest.json"
        extra=""
        export CUDA_HOME=/usr/local/cuda-12.6
        export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$PATH"
        ;;
    *) exit 2 ;;
esac
printf '%s  %s\n' 1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29 "$manifest" | sha256sum --check --status
code="$stage/current"
cd "$code"
sha256sum --check --status compiled-cpu/checksums.sha256
unset BDLM_QUALITY_SPEED_QUEUE BDLM_FIXED_Q_ARM LLADA_RELEASE_FIXED_ARM SGLANG_EXTERNAL_MODEL_PACKAGE
unset MIXEDQ_MEASUREMENT_COUNT MIXEDQ_WARMUP_COUNT LLADA_RELEASE_PROFILE LLADA20_TPF_INPUTS
unset LLADA_MIXEDQ_EDIT_THRESHOLD LLADA_EXPERIMENT_SOFT_Q_TARGET BDLM_2B_HEAD_MASK_GATE
unset BDLM_ABLATION_2B_GATE BDLM_2B_REQUIRE_CLEAN_HEAD MIXEDQ_GAP_PROFILE
export BDLM_ABLATION_HEADROOM_PERCENT="$percent" LLADA_MIXEDQ_MASK_THRESHOLD="$threshold"
export LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP=1 SCHEDULER_RECORD_Q64_COUNTS=1
set -a
source "$stage/optimized.env" llada
set +a
export GPU CHECKPOINT=/data1/model/LLaDA2.1-mini WORKLOAD_CORPUS="$manifest"
export MIXEDQ_PY="$runtime/venv/bin/python" MIXEDQ_ENTRY=release.quality_recovery_20261211.llada
export SGLANG_CHECKOUT="$runtime/sglang-llada-prefill-kv-1204-v1"
export PYTHONPATH="$code:$SGLANG_CHECKOUT/python$extra"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE="${ABLATION_WORKSPACE:-2147483648}" PYTORCH_ALLOC_CONF=expandable_segments:True
export BACKEND_TIMEOUT=14400
export SCHEDULER_NATIVE_PRICE_LIB="$code/compiled-cpu/libmixedq_price.so"
export SCHEDULER_QUOTE_EXTENSION="$code/compiled-cpu/_mixedq_quote_state.so"
mkdir -p "$stage/results"
out="$stage/results/threshold-llada-bs$batch-t${threshold#0.}$attempt"
[[ ! -e "$out" && ! -e "$out.launch.log" && ! -e "$out.exit" ]]
export RESULT_DIR="$out"
uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]]
if [[ "$host" == n33 ]]; then
    used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    busy=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ "$used" =~ ^[0-9]+$ && "$used" -lt 64 && -z "$busy" ]] || exit 15
fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$host" "$uuid" llada "$batch" "$percent" "$SGLANG_FLASHINFER_WORKSPACE_SIZE" "$threshold" sharegpt >"$out.request.tsv"
printf '%s START threshold %s GPU%s BS%s t=%s\n' "$(date -Is)" "$host" "$GPU" "$batch" "$threshold"
rc=0
if [[ "$host" == n164 ]]; then
    "$MIXEDQ_PY" -m release.phase_gate measure -- bash tools/mixedq_h800_screen.sh "$batch" >"$out.launch.log" 2>&1 || rc=$?
else
    export CUDA_VISIBLE_DEVICES="$uuid"
    mkdir "$out"
    printf '%s\n' "$uuid" >"$out/gpu.uuid"
    "$MIXEDQ_PY" -m release.phase_gate measure -- timeout --kill-after=20s 14400s "$MIXEDQ_PY" -u -m "$MIXEDQ_ENTRY" \
        --manifest "$manifest" --checkpoint "$CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" \
        --gpu "$uuid" --batch "$batch" --output "$out/fifo" --price-library "$SCHEDULER_NATIVE_PRICE_LIB" \
        --quote-extension "$SCHEDULER_QUOTE_EXTENSION" >"$out/mixedq.log" 2>&1 || rc=$?
fi
printf '%s\n' "$rc" >"$out.exit"
printf '%s END threshold %s GPU%s BS%s t=%s rc=%s\n' "$(date -Is)" "$host" "$GPU" "$batch" "$threshold" "$rc"
exit "$rc"
