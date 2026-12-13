#!/usr/bin/env bash
set -euo pipefail
archive=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# != 3 ]]; then
    echo "usage: bash run.sh {control|prefix|optimized} BATCH OUTPUT_DIRECTORY" >&2
    exit 2
fi
arm=$1 batch=$2 output=$3
: "${CHECKOUT:?isolated checkout with the FIFO overlay}" "${MODEL:?LLaDA 2.0-mini checkpoint}"
: "${MANIFEST:?frozen workload manifest}" "${SGLANG_CHECKOUT:?patched SGLang checkout}"
: "${ATLAS:?frozen LLaDA 2.0 atlas directory}" "${NATIVE_DIR:?compiled price and quote libraries}"
: "${GPU:?physical GPU UUID}" "${PYTHON:?Python from the benchmark environment}"
[[ "$GPU" == GPU-* ]]
[[ "$batch" =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
[[ "$arm" == control || "$arm" == prefix || "$arm" == optimized ]]
case "$output" in /*) ;; *) output="$PWD/$output" ;; esac
[[ ! -e "$output" ]]

while IFS='=' read -r knob _; do unset "$knob"; done < "$archive/reproduce/ledger.env"
case "$arm" in
    prefix) set -a; source "$archive/reproduce/prefix.env"; set +a ;;
    optimized) set -a; source "$archive/reproduce/ledger.env"; set +a ;;
esac
unset LLADA_EXPERIMENT_SOFT_Q_TARGET BDLM_QUALITY_SPEED_QUEUE LLADA_RELEASE_FIXED_ARM MIXEDQ_GAP_PROFILE
unset SGLANG_EXTERNAL_MODEL_PACKAGE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_ALLOC_CONF=expandable_segments:True SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648
export SCHEDULER_RECORD_Q64_COUNTS=1
export PYTHONPATH="$CHECKOUT:$SGLANG_CHECKOUT/python${PYTHONPATH:+:$PYTHONPATH}"
(cd "$ATLAS" && sha256sum --check --status "$archive/reproduce/atlas-inputs.sha256")
cd "$CHECKOUT"
exec "$PYTHON" -u -m release.quality_recovery_20261211.llada \
    --llada-profile llada20 --tpf-inputs "$ATLAS" --manifest "$MANIFEST" \
    --checkpoint "$MODEL" --sglang-checkout "$SGLANG_CHECKOUT" --gpu "$GPU" --batch "$batch" \
    --output "$output" --price-library "$NATIVE_DIR/libmixedq_price.so" \
    --quote-extension "$NATIVE_DIR/_mixedq_quote_state.so"
