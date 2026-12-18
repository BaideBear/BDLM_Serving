#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$(cd "$(dirname "$0")" && pwd)
host=$1 gpu=$2 method=$3 model=$4 corpus=$5 out=$6
shift 6
(( $# > 0 ))
[[ "$method" == focus || "$method" == mixedq ]]
active_watermark="${ONLINE_ACTIVE_WATERMARK:-128}"
slo_policy="${ONLINE_SLO_POLICY:-tpot-priority}"
sdar_time="${ONLINE_SDAR_TIME:-}"
sdar_gain="${ONLINE_SDAR_GAIN:-}"
[[ "$active_watermark" == 128 || "$active_watermark" == 256 ]]
[[ "$out" == /* && ! -e "$out" ]]
traces=()
for trace in "$@"; do
    [[ -f "$trace" ]]
    traces+=("$(realpath "$trace")")
done

project=/data1/project_data/gx-erqw-20261123
case "$host:$gpu" in
    n164:0|n164:4)
        runtime="$project/runtime/mixedq-srt-1201"
        reports="$project/runtime/mixedq-v2-1211"
        deps=/data1/project_data/gx-loopep-20261119/fastenv
        inputs="$reports/longbench-1024-20261211/input"
        sharegpt="$project/runtime/sharegpt-serving-v1/input/manifest.json"
        focus="$project/runtime/focus-sharegpt-20261208"
        old="$reports/llada-threshold-sweep-20261212.8VvvgL/llada20"
        flow="$reports/flowblock-thresholds-20261212.FhIW8f/code"
        native="$runtime/sglang-upstream-native-059-v1"
        native_py="$native/bootstrap/bin/python"
        native_site="$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps/lib/python3.12/site-packages"
        base_site=":$deps/lib/python3.12/site-packages"
        export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$deps/bin:$PATH"
        checkpoint20=/data0/gx/models/LLaDA2.0-mini
        sdar="$project/models/SDAR-8B-Chat-b32"
        ;;
    n33:0|n33:1|n33:2|n33:3|n33:4|n33:5)
        runtime=/data0/gs/mixedq-n33-20261209
        reports="$runtime/runs"
        inputs="$reports/longbench-1024-20261211/input"
        sharegpt="$runtime/sharegpt/manifest.json"
        focus=/home/gs/.local/share/focus-sharegpt-20261208
        old="$reports/llada-threshold-sweep-20261212.76lfLW/llada20"
        flow="$reports/flowblock-thresholds-20261212.vtSMRx/code"
        native="$reports/longbench-1024-20261211/offload-native-059"
        native_py="$native/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
        native_site="$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$native/base-exact-overlay:$runtime/venv/lib/python3.12/site-packages"
        base_site=''
        export CUDA_HOME=/usr/local/cuda-12.6 PATH="/usr/local/cuda-12.6/bin:$PATH"
        test -f "$native/base-exact-overlay/transfer.complete"
        checkpoint20=/data0/gs/models/LLaDA2.0-mini
        sdar=/data1/model/SDAR-8B-Chat-b32
        ;;
    *) exit 2 ;;
esac

fixed="$reports/paper-mixedq-2b-20261213"
code="$fixed/current"
checkout="$runtime/sglang-llada-prefill-kv-1204-v1"
measure_py="$runtime/venv/bin/python"
py="$measure_py"
runtime_modules="$checkout/python$base_site"
case "$model" in
    llada20) checkpoint=$checkpoint20 ;;
    llada21) checkpoint=/data1/model/LLaDA2.1-mini ;;
    sdar) checkpoint=$sdar ;;
    *) exit 2 ;;
esac
case "$corpus" in
    sharegpt) manifest=$sharegpt ;;
    wildchat|longbench) manifest="$inputs/$corpus-1024.json" ;;
    *) exit 2 ;;
esac
test -f "$manifest"
test -r "$checkpoint/config.json"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE="${ONLINE_WORKSPACE_BYTES:-2147483648}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset SGLANG_EXTERNAL_MODEL_PACKAGE BDLM_QUALITY_SPEED_QUEUE SDAR_EXPERIMENT_SOFT_Q_TARGET
unset LLADA_EXPERIMENT_SOFT_Q_TARGET BDLM_FIXED_Q_ARM LLADA_RELEASE_FIXED_ARM BDLM_2B_HEAD_MASK_GATE
unset LLADA_MIXEDQ_MASK_THRESHOLD LLADA_MIXEDQ_EDIT_THRESHOLD BDLM_2B_REQUIRE_CLEAN_HEAD
options=()
case "$method:$model" in
    native:*)
        runner=run-online-engine.py
        py="$native_py"
        runtime_modules="$native_site"
        if [[ -x $native/gcc10/usr/bin/g++-10 ]]; then
            export CC="$native/gcc10/usr/bin/gcc-10" CXX="$native/gcc10/usr/bin/g++-10"
            export NVCC_CCBIN="$CXX"
        fi
        options+=(--method native --model "$model" --native-source "$native/site/sglang")
        ;;
    focus:*)
        runner=run-online-engine.py
        py="$focus/venv/bin/python"
        runtime_modules="$focus/FOCUS/SGLangFOCUS/python"
        if [[ $host == n164 ]]; then
            gcc10="$native/gcc10/usr/bin"
            test -x "$gcc10/g++-10"
            export CC="$gcc10/gcc-10" CXX="$gcc10/g++-10"
            export NVCC_CCBIN="$CXX" CUDAHOSTCXX="$CXX"
        fi
        options+=(--method focus --model "$model" --focus-root "$focus/FOCUS/SGLangFOCUS")
        ;;
    flowblock:*)
        runner=run-online-flowblock.py
        if [[ $model == llada20 ]]; then code="$old/code"; else code="$flow"; fi
        if [[ $model == sdar ]]; then
            export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
            export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
            runtime_modules="$runtime/sdar-mixedq-model-v2:$runtime_modules"
        fi
        options+=(--model "$model" --checkout "$checkout")
        ;;
    mixedq:sdar)
        runner=run-online-sdar-slo.py
        if [[ -z "$sdar_time" ]]; then sdar_time="$code/release/inputs/sdar/time.json"; fi
        if [[ -z "$sdar_gain" ]]; then sdar_gain="$code/release/inputs/sdar/gains.npz"; fi
        export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
        export SDAR_SINGLE_BLOCK=1 SDAR_HEADROOM_PERCENT=0 SDAR_RIGHT_KV_REFRESH=0 BDLM_KV_READ_POLICY=clean
        export SDAR_GC_OFF=1 SDAR_FAST_VALIDATE=1 SDAR_LAZY_QUOTE=1 SDAR_PLAN_DP=0
        export SCHEDULER_SDAR_FAST=1 SCHEDULER_SDAR_BATCH_SAMPLE=1
        set -a
        source "$fixed/optimized.env" sdar
        set +a
        runtime_modules="$runtime/sdar-mixedq-model-v2:$runtime_modules"
        options+=(--checkout "$checkout" --timing "$sdar_time" --gains "$sdar_gain"
                  --policy "$slo_policy" --active-watermark "$active_watermark")
        ;;
    mixedq:llada20|mixedq:llada21)
        runner=run-online-llada.py
        export LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP=1
        set -a
        if [[ $model == llada20 ]]; then
            code="$fixed/llada20"
            source "$fixed/llada20.env"
            options+=(--llada20-tpf "$(cat "$fixed/llada20.path")/atlas180")
        else
            source "$fixed/optimized.env" llada
        fi
        set +a
        options+=(--model "$model" --checkout "$checkout" --price-library "$code/compiled-cpu/libmixedq_price.so"
                  --quote-extension "$code/compiled-cpu/_mixedq_quote_state.so" --policy "$slo_policy"
                  --active-watermark "$active_watermark")
        ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$stage:$code:$runtime_modules"
options+=(--checkpoint "$checkpoint" --manifest "$manifest" --trace "${traces[@]}")
timeout_sec=$((480 + 105 * ${#traces[@]}))
if [[ $method == native || $method == focus ]]; then
    timeout_sec=$((240 + 285 * ${#traces[@]}))
fi
test -x "$py"
mkdir -p "$(dirname "$out")"
cd "$code"
if [[ $host == n164 ]]; then
    holder_py=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
    exec "$measure_py" -m release.phase_gate measure -- "$holder_py" -B -u "$stage/online-handoff.py" \
        --gpu "$gpu" --python "$py" --timeout "$timeout_sec" --run-dir "$out" --runner "$runner" -- "${options[@]}"
fi

uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ "$uuid" == GPU-* && "$used" =~ ^[0-9]+$ && "$used" -lt 64 && -z "$apps" ]] || exit 15
mkdir "$out"
printf '%s\n' "$uuid" > "$out/gpu.uuid"
export CUDA_VISIBLE_DEVICES="$uuid"
exec "$measure_py" -m release.phase_gate measure -- timeout --kill-after=20s "$timeout_sec" \
    "$py" -B -u "$stage/$runner" --gpu-uuid "$uuid" --output "$out/evaluation" "${options[@]}"
