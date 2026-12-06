#!/usr/bin/env bash
# A fresh directory per cell. Only a recorded OOM may advance past a failed run.
set -euo pipefail
umask 077
cd "${GEMMA_FROZEN_CODE:-$(dirname "$0")/../..}"
d=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
[[ ( $# == 1 || $# == 2 ) && $1 =~ ^(0|4)$ && ${2:-24} =~ ^[1-9][0-9]*$ ]]
gpu=$1
limit=${2:-24}
done_here=0
mkdir -p "$d/gm-quoted-v2-cells"
cells="$d/gm-quoted-v2-cells"
exec 9>"$d/gemma-serving-gpu${gpu}.queue.lock"
flock -n 9
sizes=(8 16 32 64 4 2)
[[ $gpu != 0 ]] || sizes=(2 4 64 32 16 8)
for pct in 10 0 20 30; do
  while :; do
    pending=0
    for bs in "${sizes[@]}"; do
        label="gm-mixedq-quoted-v2-h${pct}-bs${bs}"
        run="$d/$label"
        [[ ! -f "$cells/$label.done" ]] || continue
        exec 8>"$cells/$label.lock"
        if ! flock -n 8; then
            pending=1
            exec 8>&-
            continue
        fi
        if [[ -f "$cells/$label.done" ]]; then
            exec 8>&-
            continue
        fi
        [[ ! -e $run && ! -e "$d/$label.launch.log" ]] || { echo "Unsealed run exists: $label; inspect before continuing" >&2; exit 1; }
        sha256sum --check --status "$PWD/gemma-matrix-code.sha256"
        if GEMMA_HEADROOM_PERCENT=$pct bash experiments/gemma-serving/mixedq_run.sh "$gpu" "$bs" formal "$label" 2>&1 | tee "$d/$label.launch.log"; then
            python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); p=int(sys.argv[2]); assert a["status"]=="complete" and a["completed_requests"]==2048 and a["formal_finite_fifo"] and a["latency_margin"]==p/100 and a["policy_arm"]==("include_zero" if p else "control") and (p or not a["planning"]["upgraded_requests"])' "$run/$bs-measurement.json" "$pct"
        else
            grep -q '^restored holder ' "$d/$label.launch.log"
            python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="oom_excluded"' "$run/$bs.json"
        fi
        grep -q '^restored holder ' "$d/$label.launch.log"
        sha256sum "$run/$bs.json" > "$cells/$label.tmp"
        mv "$cells/$label.tmp" "$cells/$label.done"
        exec 8>&-
        ((++done_here < limit)) || exit 0
    done
    ((pending)) || break
    # A peer still owns an earlier cell. Do not cross the margin barrier.
    sleep 10
  done
done
