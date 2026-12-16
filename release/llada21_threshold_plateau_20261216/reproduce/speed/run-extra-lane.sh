#!/usr/bin/env bash
# Supplementary batch sizes (BS2 / BS8 / BS32 / BS128) for the six-threshold ShareGPT sweep.
set -euo pipefail
umask 077
stage=$(cd "$(dirname "$0")" && pwd)
host=$1
gpu=$2
plan="$stage/$host-gpu$gpu.threshold-extra.plan"
test -s "$plan"
rc_lane=0
while read -r batch thresholds; do
    [[ -n "$batch" ]] || continue
    for t in $thresholds; do
        base="$stage/results/threshold-llada-bs$batch-t${t#0.}"
        if [[ -r "$base.exit" ]] && grep -qx 0 "$base.exit"; then continue; fi
        if [[ -e "$base.exit" || -e "$base" || -e "$base.launch.log" ]]; then
            printf '%s needs an audited retry\n' "$base"
            rc_lane=1
            break
        fi
        rc=0
        bash "$stage/run-threshold-case.sh" "$host" "$gpu" "$batch" "$t" || rc=$?
        if ((rc == 92 || rc == 15)); then exit "$rc"; fi
        if ((rc != 0)); then rc_lane=1; break; fi
    done
done <"$plan"
exit "$rc_lane"
