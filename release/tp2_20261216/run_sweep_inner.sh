#!/usr/bin/env bash
# Runs inside one TP2 handoff transaction.  Every batch is a fresh workload
# process, but the two holder leases remain held until the whole arm finishes.
set -euo pipefail
model=${1:?model}
arm=${2:?arm}
results=${3:?results directory}
code=${4:?checkout}
batches=${TP2_SWEEP_BATCHES:-"1 2 4 8 16 32 64 128 256"}

for batch in $batches; do
    [[ "$batch" =~ ^(1|2|4|8|16|32|64|128|256)$ ]] || {
        echo "invalid TP2 sweep batch $batch" >&2
        exit 2
    }
    name="$model-$arm-bs$batch"
    out="$results/$name"
    if [[ -e "$out.exit" ]]; then
        rc=$(tr -d '[:space:]' <"$out.exit")
        if [[ "$rc" == 0 ]]; then
            printf '%s SKIP completed %s\n' "$(date -Is)" "$name"
            continue
        fi
    fi
    if [[ -e "$out" ]]; then
        echo "$name has an output directory without a successful exit marker" >&2
        exit 1
    fi
    TP2_IN_HANDOFF=1 bash "$code/release/tp2_20261216/run_tp2.sh" \
        "$model" "$arm" "$batch" "$out"
done
