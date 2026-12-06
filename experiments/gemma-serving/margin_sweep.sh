#!/usr/bin/env bash
# A fresh directory per cell. Only a recorded OOM may advance past a failed run.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
d=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
[[ $# == 1 && $1 =~ ^(0|4)$ ]]
gpu=$1
exec 9>"$d/gemma-serving-gpu${gpu}.queue.lock"
flock -n 9
for pct in 10 0 20 30; do
    for bs in 8 16 32 64 4 2; do
        label="gm-mixedq-quoted-v2-h${pct}-bs${bs}"
        run="$d/$label"
        [[ ! -e $run ]]
        sha256sum --check --status "$PWD/gemma-matrix-code.sha256"
        if GEMMA_HEADROOM_PERCENT=$pct bash experiments/gemma-serving/mixedq_run.sh "$gpu" "$bs" formal "$label" 2>&1 | tee "$d/$label.launch.log"; then
            python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); p=int(sys.argv[2]); assert a["status"]=="complete" and a["completed_requests"]==2048 and a["formal_finite_fifo"] and a["latency_margin"]==p/100 and a["policy_arm"]==("include_zero" if p else "control") and (p or not a["planning"]["upgraded_requests"])' "$run/$bs-measurement.json" "$pct"
        else
            grep -q '^restored holder ' "$d/$label.launch.log"
            python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="oom_excluded"' "$run/$bs.json"
        fi
    done
done
