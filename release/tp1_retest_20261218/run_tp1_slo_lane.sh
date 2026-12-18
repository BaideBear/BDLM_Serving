#!/usr/bin/env bash
# TP1 historical SLO retest for one LLaDA model on one n164 card.
# Traces are the registered integer-rate traces used by the HTML, replayed
# twice per rate (same-load prewarm, then formal). No gpu-hold, no TP.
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
stage="$root/online"
traces_dir="$root/traces"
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
export SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q=256
export ONLINE_SLO_POLICY=slo-pd-burst ONLINE_ACTIVE_WATERMARK=128
unset MIXEDQ_TP_SIZE MIXEDQ_TP_RANK MIXEDQ_TP_DEVICES MIXEDQ_TP_VISIBLE MIXEDQ_TP_PORT
unset LLADA_TP2_TIMEDB LLADA_TP2_SKIP_CLOSING LLADA_TP2_SKIP_MOE_CONFIG
unset MIXEDQ_MEASUREMENT_COUNT MIXEDQ_WARMUP_COUNT TP2_SMOKE SCHEDULER_MIXEDQ_MLP_GRAPH_BUCKETS

mkdir -p "$root/slo"
for corpus in "$@"; do
    case "$corpus" in
        sharegpt) manifest=$sharegpt ;;
        wildchat) manifest=$wildchat ;;
        longbench) manifest=$longbench ;;
    esac
    out="$root/slo/$model/$corpus"
    if [[ -e "$out.exit" && "$(tr -d '[:space:]' < "$out.exit")" == 0 ]]; then
        continue
    fi
    [[ ! -e "$out" ]] || { echo "incomplete SLO output exists: $out" >&2; exit 1; }
    mkdir -p "$out"
    traces=()
    policies=()
    for rate in 1 2 3 4 5 6 7 8 9 10; do
        trace="$traces_dir/$model-$corpus-$rate.000-s0.json"
        [[ -f "$trace" ]] || { echo "missing trace: $trace" >&2; exit 1; }
        traces+=("$trace" "$trace")
        policies+=("slo-pd-burst" "slo-pd-burst")
    done
    export ONLINE_SLO_WINDOW_PLAN="$(IFS=,; printf '%s' "${policies[*]}")"
    args=(
        -u "$stage/run-online-llada.py"
        --model "$model" --manifest "$manifest"
        --trace "${traces[@]}"
        --checkpoint "$checkpoint" --checkout "$checkout"
        --output "$out/evaluation" --gpu-uuid "$gpu"
        --price-library "$code/compiled-cpu/libmixedq_price.so"
        --quote-extension "$code/compiled-cpu/_mixedq_quote_state.so"
        --policy slo-pd-burst --active-watermark 128
    )
    if [[ "$model" == llada20 ]]; then
        args+=(--llada20-tpf "$tpf20")
    fi
    printf '%s START tp1-slo %s %s\n' "$(date -Is)" "$model" "$corpus" >> "$root/slo/progress.log"
    status=0
    (
        cd "$code"
        env CUDA_VISIBLE_DEVICES="$gpu" \
            PYTHONPATH="$stage:$code:$checkout/python:$deps" \
            timeout --signal=TERM "${TP1_SLO_TIMEOUT:-7200}" \
            "$runtime/venv/bin/python" "${args[@]}"
    ) > "$out.launch.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$out.exit"
    printf '%s END tp1-slo %s %s rc=%s\n' "$(date -Is)" "$model" "$corpus" "$status" >> "$root/slo/progress.log"
    if (( status != 0 )); then exit "$status"; fi
done
