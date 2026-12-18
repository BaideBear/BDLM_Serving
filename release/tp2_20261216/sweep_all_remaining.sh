#!/usr/bin/env bash
# Run the remaining TP2 speed matrix under one two-card handoff.
#
# This script is intentionally executed inside tp2_handoff: each batch sets
# TP2_IN_HANDOFF=1 so the two registered holders stay leased across the whole
# matrix.  Every Mixed-Q and native run is pinned to zero time headroom.
set -u

code=${TP2_CODE:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261217-efficiency-v1/code}
old=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261216-v1
root=${TP2_RESULTS_ROOT:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/tp2-20261217-efficiency-v1/sweeps-v1}
share=/data1/project_data/gx-erqw-20261123/runtime/sharegpt-serving-v1/input/manifest.json
longbench=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/longbench-1024-20261211/input/longbench-1024.json
wildchat=/data1/project_data/gx-erqw-20261123/runtime/wildchat-workload-v1/input/wildchat-1024.json

export SDAR_TIMING="$old/timedb/sdar30b-tp2/time.json"
export SDAR_TIMING_SHA256=2440a01e379fd80eb4df1db5f360565cc77a080f038cdcd92c4ccc5d94104b01
export SDAR_GAINS="$old/atlas/gains-sdar30.npz"
export SDAR_GAINS_SHA256=e72273bbce55e4efae05341c13c6d3e8814a577be847c5f5ccd48e42fcac0983
export SDAR_ATLAS_SHA256=70525403422739571938e144975e984a1f353eca2eb83bbb3c5f1cff45114af3
export LLADA_TP2_TIMEDB="$old/timedb/llada21-tp2-build/timedb.json"
export LLADA_TP2_SKIP_CLOSING=1
export SDAR_FA2_WORKSPACE_REUSE=0
export BDLM_ABLATION_HEADROOM_PERCENT=0
export SCHEDULER_PRICE_TIME_HEADROOM=1.00
unset TP2_SMOKE MIXEDQ_MEASUREMENT_COUNT MIXEDQ_WARMUP_COUNT
unset TP2_SWEEP_BATCHES SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q

mkdir -p "$root"

run_arm() {
    label=$1
    model=$2
    arm=$3
    manifest=$4
    echo "$(date -Is) START $label" >> "$root/progress.log"
    mkdir -p "$root/$label"
    TP2_MANIFEST="$manifest" bash "$code/release/tp2_20261216/run_sweep_inner.sh" \
        "$model" "$arm" "$root/$label" "$code"
    rc=$?
    echo "$(date -Is) END $label rc=$rc" >> "$root/progress.log"
    return "$rc"
}

rc=0
run_arm longbench-sdar30b-mixedq sdar30b mixedq "$longbench" || rc=1
run_arm longbench-llada21-mixedq llada21 mixedq "$longbench" || rc=1
run_arm wildchat-sdar30b-mixedq sdar30b mixedq "$wildchat" || rc=1
run_arm wildchat-llada21-mixedq llada21 mixedq "$wildchat" || rc=1
run_arm longbench-sdar30b-native sdar30b native "$longbench" || rc=1
run_arm longbench-llada21-native llada21 native "$longbench" || rc=1
run_arm wildchat-sdar30b-native sdar30b native "$wildchat" || rc=1
run_arm wildchat-llada21-native llada21 native "$wildchat" || rc=1

# Short zero-headroom A/B confirmation for LLaDA.  BASE disables the three
# TP2 optimizations; OPTIMIZED uses the registered defaults.  The smoke queue
# keeps each arm short while preserving the same 0% headroom and cap-512 path.
run_ab() {
    condition=$1
    model=$2
    batch=$3
    manifest=$4
    label="zero-headroom-ab/${model}-bs${batch}-${condition}"
    out="$root/$label"
    if [[ -e "$out.exit" && "$(tr -d '[:space:]' < "$out.exit")" == 0 ]]; then
        echo "$(date -Is) SKIP $label" >> "$root/progress.log"
        return 0
    fi
    if [[ -e "$out" ]]; then
        echo "$(date -Is) ERROR $label output exists without successful exit" >> "$root/progress.log"
        return 1
    fi
    mkdir -p "$(dirname "$out")"
    echo "$(date -Is) START $label" >> "$root/progress.log"
    if [[ "$condition" == base ]]; then
        TP2_IN_HANDOFF=1 TP2_SMOKE=1 TP2_MANIFEST="$manifest" \
            SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q=0 \
            LLADA_TP2_SAMPLED_LOGITS=0 \
            SCHEDULER_MIXEDQ_FUSED_KV=0 \
            bash "$code/release/tp2_20261216/run_tp2.sh" \
            "$model" mixedq "$batch" "$out"
    else
        TP2_IN_HANDOFF=1 TP2_SMOKE=1 TP2_MANIFEST="$manifest" \
            bash "$code/release/tp2_20261216/run_tp2.sh" \
            "$model" mixedq "$batch" "$out"
    fi
    ab_rc=$?
    echo "$(date -Is) END $label rc=$ab_rc" >> "$root/progress.log"
    return "$ab_rc"
}

for ab_model in llada21; do
    for ab_batch in 1 8 64; do
        run_ab base "$ab_model" "$ab_batch" "$share" || rc=1
        run_ab optimized "$ab_model" "$ab_batch" "$share" || rc=1
    done
done
exit "$rc"
