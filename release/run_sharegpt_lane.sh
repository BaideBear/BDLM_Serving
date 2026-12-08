#!/usr/bin/env bash
# The existing launchers own and restore the physical GPU holder per run.
set -euo pipefail
umask 077
root=${1:?isolated ShareGPT directory}
model=${2:?llada or sdar}
gpu=${3:?0 or 4}
lane=${4:?new run lane name}
shift 4
[[ $root == /* && $model =~ ^(llada|sdar)$ && $gpu =~ ^(0|4)$ && $lane =~ ^[A-Za-z0-9_-]+$ && $# -gt 0 ]]
[[ -s "$root/control/phase-sources.json" && -s "$root/input/selection.json" ]]

runtime=$(dirname "$root")
deps=/data1/project_data/gx-loopep-20261119/fastenv
export SDAR_RUNTIME="$runtime/mixedq-srt-1201"
export SDAR_ROOT="${runtime%/runtime}"
export PATH="$SDAR_RUNTIME/venv/bin:$deps/bin:$PATH"
export PYTHONPATH="$deps/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export GSM_WORKLOAD="$root/input/manifest.json"
BDLM_SHAREGPT_MANIFEST_SHA256=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$root/input/selection.json")
export BDLM_SHAREGPT_MANIFEST_SHA256 BDLM_SHAREGPT_PHASES=1
unset BDLM_FIXED_Q_ARM BDLM_KV_PHASE_TIMING SDAR_ALLOW_CAPACITY_OVERFLOW
export BDLM_KV_READ_POLICY=clean LLADA_GSM_FIFO_KV_POOL=1 SDAR_PAIRED_FIFO_KV_POOL=1
export LLADA_GSM_MIXEDQ_CODE_ROOT="$root/llada-runtime"
export SGLANG_FLASHINFER_WORKSPACE_SIZE=$((2 << 30))

base="$root/runs/$lane/$model"
mkdir -p "$base"
verify_pair() {
    local bs=$1
    local report="$base/bs$bs/pair.json"
    python "$root/control/verify_sharegpt_pair.py" "$base/bs$bs" "$model" "$bs" \
        >"$report.new"
    mv "$report.new" "$report"
    printf '%s verified %s BS%s\n' "$(date -Is)" "$model" "$bs"
}

if [[ -n ${BDLM_SHAREGPT_FOLLOW_SESSION:-} ]]; then
    [[ $BDLM_SHAREGPT_FOLLOW_SESSION == "sharegpt-$model-bs16" && $1 == 32 ]]
    while tmux has-session -t "=$BDLM_SHAREGPT_FOLLOW_SESSION" 2>/dev/null; do
        sleep 10
    done
    verify_pair 16
fi

for bs; do
    [[ $bs =~ ^(16|32|64|128|256)$ ]]
    for arm in native mixedq; do
        out="$base/bs$bs/$arm"
        mkdir -p "$(dirname "$out")"
        [[ ! -e $out && ! -e $out.launch.log ]]
        printf '%s starting %s BS%s %s on GPU%s\n' "$(date -Is)" "$model" "$bs" "$arm" "$gpu"
        rc=0
        if [[ $model == sdar ]]; then
            bash "$root/sdar/release/sdar_gsm/run_lane.sh" \
                "$arm" "$gpu" "$out" "$bs" >"$out.launch.log" 2>&1 || rc=$?
        elif [[ $arm == native ]]; then
            bash "$root/llada/release/llada_gsm/native_lane.sh" \
                "$gpu" "$out" "$bs" >"$out.launch.log" 2>&1 || rc=$?
        else
            bash "$root/llada/release/llada_gsm/run.sh" \
                --arm mixedq --gpu "$gpu" --batch "$bs" --workload "$GSM_WORKLOAD" \
                --checkpoint /data0/ysy/models/LLaDA2.1-mini --output "$out" \
                >"$out.launch.log" 2>&1 || rc=$?
        fi
        printf '%s finished %s BS%s %s exit=%s\n' "$(date -Is)" "$model" "$bs" "$arm" "$rc"
        if ((rc)); then exit "$rc"; fi
    done
    verify_pair "$bs"
done
