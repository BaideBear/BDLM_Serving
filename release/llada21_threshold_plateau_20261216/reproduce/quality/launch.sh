#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
host=$1 gpu=$2 case_name=$3
mode=${4:-formal}
attempt=${5:-}
[[ -z "$attempt" || "$attempt" =~ ^retry[1-9][0-9]*$ ]]
project=/data1/project_data/gx-erqw-20261123
case "$host:$gpu" in
    n164:0|n164:4)
        runtime="$project/runtime/mixedq-srt-1201"
        reports="$project/runtime/mixedq-v2-1211"
        deps=/data1/project_data/gx-loopep-20261119/fastenv
        old="$reports/llada-threshold-sweep-20261212.8VvvgL/llada20"
        threshold_stage="$reports/llada-threshold-sweep-20261212.8VvvgL"
        flow="$reports/flowblock-thresholds-20261212.FhIW8f/code"
        native="$runtime/sglang-upstream-native-059-v1"
        native_py="$native/bootstrap/bin/python"
        base_site=":$deps/lib/python3.12/site-packages"
        native_site="$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages$base_site"
        focus="$project/runtime/focus-sharegpt-20261208"
        llada20=/data0/gx/models/LLaDA2.0-mini
        sdar="$project/models/SDAR-8B-Chat-b32"
        export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$deps/bin:$PATH"
        ;;
    n33:[0-5])
        runtime=/data0/gs/mixedq-n33-20261209
        reports="$runtime/runs"
        old="$reports/llada-threshold-sweep-20261212.76lfLW/llada20"
        threshold_stage="$reports/llada-threshold-sweep-20261212.76lfLW"
        flow="$reports/flowblock-thresholds-20261212.vtSMRx/code"
        native="$reports/longbench-1024-20261211/offload-native-059"
        native_py="$native/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
        native_site="$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$native/base-exact-overlay:$runtime/venv/lib/python3.12/site-packages"
        base_site=
        focus=/home/gs/.local/share/focus-sharegpt-20261208
        llada20=/data0/gs/models/LLaDA2.0-mini
        sdar=/data1/model/SDAR-8B-Chat-b32
        export CUDA_HOME=/usr/local/cuda-12.6 PATH="/usr/local/cuda-12.6/bin:$PATH"
        ;;
    *) exit 2 ;;
esac

cd "$root"
if [[ $host == n164 && $mode == formal ]]; then
    exec 6>"lanes/$case_name.lock"
    flock -n 6 || exit 0
    target="results/$case_name${attempt:+.$attempt}"
    [[ ! -e $target && ! -e $target.exit ]] || exit 0
fi
exec 9>"$root/lanes/gpu$gpu.lock"
flock -n 9
IFS=' ' read -r task profile method budget batch m2t < <(python3 -B - "$case_name" <<'PY'
import json,sys
from pathlib import Path
case=next(r for r in json.loads(Path("matrix.json").read_text()) if r["case"]==sys.argv[1])
print(case["dataset"],case["run_profile"],case["runner"],case["budget"],case["batch"],case["mask_threshold"])
PY
)
fixed="$reports/paper-mixedq-2b-20261213"
code="$fixed/current"
checkout="$runtime/sglang-llada-prefill-kv-1204-v1"
measure="$runtime/venv/bin/python"
py="$measure"
deps_path="$checkout/python$base_site"
options=()
case "$profile" in
    llada20) checkpoint="$llada20"; code="$old/code" ;;
    llada21|llada21-quality) checkpoint=/data1/model/LLaDA2.1-mini ;;
    sdar) checkpoint="$sdar" ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE="${QUALITY_WORKSPACE_BYTES:-2147483648}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset SGLANG_EXTERNAL_MODEL_PACKAGE BDLM_QUALITY_SPEED_QUEUE BDLM_FIXED_Q_ARM SDAR_EXPERIMENT_SOFT_Q_TARGET
unset LLADA_EXPERIMENT_SOFT_Q_TARGET LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP BDLM_2B_HEAD_MASK_GATE
unset LLADA_MIXEDQ_MASK_THRESHOLD LLADA_MIXEDQ_EDIT_THRESHOLD BDLM_2B_REQUIRE_CLEAN_HEAD BDLM_ABLATION_2B_GATE
case "$method:$profile" in
    mixedq:llada20)
        options+=(--atlas "$old/atlas180")
        ;;
    mixedq:llada21|mixedq:llada21-quality)
        code="$threshold_stage/code"
        if [[ "$profile" == llada21-quality ]]; then
            export LLADA_MIXEDQ_MASK_THRESHOLD=.70
        else
            [[ "$m2t" =~ ^0\.(70|75|80|85|90|95)$ ]] || exit 2
            export LLADA_MIXEDQ_MASK_THRESHOLD="$m2t"
        fi
        ;;
    mixedq:sdar)
        [[ "$host" == n164 ]]
        export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models SDAR_SINGLE_BLOCK=1 SDAR_HEADROOM_PERCENT=0
        export SDAR_RIGHT_KV_REFRESH=0 BDLM_KV_READ_POLICY=clean SDAR_GC_OFF=1 SDAR_FAST_VALIDATE=1
        export SDAR_LAZY_QUOTE=1 SDAR_PLAN_DP=0 SCHEDULER_SDAR_FAST=1 SCHEDULER_SDAR_BATCH_SAMPLE=1
        if [[ "$budget" == q32-2b ]]; then
            export SDAR_SINGLE_BLOCK=0 BDLM_2B_HEAD_MASK_GATE=0 BDLM_ABLATION_2B_GATE=0
        fi
        deps_path="$runtime/sdar-mixedq-model-v2:$deps_path"
        ;;
    flowblock:*)
        if [[ "$profile" != llada20 ]]; then code="$flow"; fi
        if [[ "$profile" == sdar ]]; then
            export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
            deps_path="$runtime/sdar-mixedq-model-v2:$deps_path"
        fi
        ;;
    native:*)
        py="$native_py"
        deps_path="$native_site"
        options+=(--native-source "$native/site/sglang")
        ;;
    focus:*)
        py="$focus/venv/bin/python"
        deps_path="$focus/FOCUS/SGLangFOCUS/python"
        options+=(--focus-root "$focus/FOCUS/SGLangFOCUS")
        ;;
    *) exit 2 ;;
esac
if [[ "$method" == native || "$method" == focus ]]; then
    if [[ -x "$native/gcc10/usr/bin/g++-10" ]]; then
        export CC="$native/gcc10/usr/bin/gcc-10" CXX="$native/gcc10/usr/bin/g++-10"
        export NVCC_CCBIN="$CXX" CUDAHOSTCXX="$CXX"
    fi
fi
export PYTHONPATH="$root:$code:$deps_path"
suffix=
manifest="$root/manifests/$task.json"
if [[ "$mode" == smoke ]]; then
    manifest="$root/manifests/$task.smoke.json"
    options+=(--smoke)
    suffix=.smoke
fi
sha=$(sha256sum "$manifest" | cut -d' ' -f1)
test -x "$py"
test -s "$checkpoint/config.json"
test -s "$code/release/phase_gate.py"
sha256sum -c --status "$root/manifests/$task$suffix.sha256"
options+=(--manifest "$manifest" --manifest-sha "$sha" --code "$code" --checkpoint "$checkpoint" --checkout "$checkout"
          --profile "$profile" --method "$method" --budget "$budget" --batch "$batch")
out="$root/results/$case_name$suffix${attempt:+.$attempt}"
test ! -e "$out"
test ! -e "$out.exit"
mkdir -p "$root/results"
timeout_seconds=14400
case "$task:$profile:$method:$batch" in
    minerva-algebra:sdar:focus:1|asdiv:sdar:focus:1) timeout_seconds=28800 ;;
esac
cd "$code"
printf '%s START %s %s GPU%s M2T=%s\n' "$(date -Is)" "$case_name" "$mode" "$gpu" "$m2t"
status=0
(
    if [[ "$host" == n164 ]]; then
        holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
        exec "$measure" -m release.phase_gate measure -- "$holder" -B -u "$root/handoff.py" \
            "$gpu" "$py" "$out" "$timeout_seconds" "${options[@]}"
    fi
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ "$used" =~ ^[0-9]+$ && "$used" -lt 64 && -z "$apps" && "$uuid" == GPU-* ]] || exit 15
    mkdir "$out"
    printf '%s\n' "$uuid" > "$out/gpu.uuid"
    export CUDA_VISIBLE_DEVICES="$uuid"
    exec "$measure" -m release.phase_gate measure -- timeout --kill-after=20s "$timeout_seconds" "$py" -B -u "$root/run_case.py" \
        "${options[@]}" --gpu "$gpu" --gpu-uuid "$uuid" --output "$out/evaluation"
) >"$out.log" 2>&1 || status=$?
printf '%s\n' "$status" >"$out.exit"
printf '%s END %s %s GPU%s rc=%s\n' "$(date -Is)" "$case_name" "$mode" "$gpu" "$status"
exit "$status"
