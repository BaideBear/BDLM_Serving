#!/usr/bin/env bash
# TP1 historical fixed-speed retest for one LLaDA model on one n164 card.
# No tensor parallelism and no gpu-hold are used.
set -euo pipefail
umask 077
model=${1:?model}
gpu=${2:?gpu UUID}
shift 2
if (( $# == 0 )); then set -- sharegpt wildchat longbench; fi
case "$model" in
    llada20) checkpoint=${TP1_CHECKPOINT:-/data0/gx/models/LLaDA2.0-mini} ;;
    llada21) checkpoint=${TP1_CHECKPOINT:-/data1/model/LLaDA2.1-mini} ;;
    *) exit 2 ;;
esac
root=${TP1_ROOT:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp1-20261218}
code=${TP1_CODE:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261217-efficiency-v1/code}
runtime=${TP1_RUNTIME:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201}
deps=${TP1_DEPS:-$runtime/deps-1216/site-packages}
checkout=${TP1_CHECKOUT:-$runtime/sglang-llada-prefill-kv-1204-v1}
tpf20=${TP1_TPF20:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/llada-threshold-sweep-20261212.8VvvgL/llada20/atlas180}
sharegpt=${TP1_SHAREGPT:-/data1/project_data/gx-erqw-20261123/runtime/sharegpt-serving-v1/input/manifest.json}
wildchat=${TP1_WILDCHAT:-/data1/project_data/gx-erqw-20261123/runtime/wildchat-workload-v1/input/wildchat-1024.json}
longbench=${TP1_LONGBENCH:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/longbench-1024-20261211/input/longbench-1024.json}
case "$gpu" in
    GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb|GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e|GPU-8eed03be-71c2-fa8a-5d9e-a883e41b75c5|GPU-5116e707-63e1-5d46-e5cf-9732d39f793b) ;;
    *) exit 2 ;;
esac
export CUDA_HOME=${TP1_CUDA_HOME:-/usr/local/cuda}
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$runtime/deps-1216:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648
export BDLM_ABLATION_HEADROOM_PERCENT=0 SCHEDULER_PRICE_TIME_HEADROOM=1.00
export LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP=1 LLADA_TP2_SAMPLED_LOGITS=1
export LLADA_MIXEDQ_MASK_THRESHOLD=0.85 LLADA_MIXEDQ_EDIT_THRESHOLD=0.50
export BDLM_2B_HEAD_MASK_GATE=0
unset MIXEDQ_TP_SIZE MIXEDQ_TP_RANK MIXEDQ_TP_DEVICES MIXEDQ_TP_VISIBLE MIXEDQ_TP_PORT
unset LLADA_TP2_TIMEDB LLADA_TP2_SKIP_CLOSING LLADA_TP2_SKIP_MOE_CONFIG
unset MIXEDQ_MEASUREMENT_COUNT MIXEDQ_WARMUP_COUNT TP2_SMOKE SCHEDULER_MIXEDQ_MLP_GRAPH_BUCKETS

mkdir -p "$root/speed"
for corpus in "$@"; do
    case "$corpus" in
        sharegpt) manifest=$sharegpt ;;
        wildchat) manifest=$wildchat ;;
        longbench) manifest=$longbench ;;
    esac
    for batch in 1 2 4 8 16 32 64 128 256; do
        out="$root/speed/$model/$corpus/bs$batch"
        if [[ -e "$out.exit" && "$(tr -d '[:space:]' < "$out.exit")" == 0 ]]; then
            continue
        fi
        [[ ! -e "$out" ]] || { echo "incomplete output exists: $out" >&2; exit 1; }
        mkdir -p "$out"
        # Same registered rule as the TP2 matrix: graph captures are enabled
        # for low-batch low-Q waves and disabled for higher batches.
        if (( batch <= 8 )); then max_q=256; else max_q=0; fi
        args=(
            -u -m release.quality_recovery_20261211.llada
            --manifest "$manifest" --checkpoint "$checkpoint"
            --sglang-checkout "$checkout" --output "$out/fifo"
            --gpu "$gpu" --batch "$batch"
            --price-library "$code/compiled-cpu/libmixedq_price.so"
            --quote-extension "$code/compiled-cpu/_mixedq_quote_state.so"
        )
        if [[ "$model" == llada20 ]]; then
            args+=(--llada-profile llada20 --tpf-inputs "$tpf20")
        fi
        printf '%s START tp1-speed %s %s BS%s\n' "$(date -Is)" "$model" "$corpus" "$batch" >> "$root/speed/progress.log"
        status=0
        (
            cd "$code"
            env SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q="$max_q" \
                PYTHONPATH="$code:$checkout/python:$deps" \
                timeout --signal=TERM "${TP1_RUN_TIMEOUT:-7200}" \
                "$runtime/venv/bin/python" "${args[@]}"
        ) > "$out.launch.log" 2>&1 || status=$?
        printf '%s\n' "$status" > "$root/speed/$model/$corpus/bs$batch.exit"
        printf '%s END tp1-speed %s %s BS%s rc=%s\n' "$(date -Is)" "$model" "$corpus" "$batch" "$status" >> "$root/speed/progress.log"
        if (( status != 0 )); then exit "$status"; fi
    done
done
