#!/usr/bin/env bash
# Each arm owns the existing holder transaction. This lane only schedules arms.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
host=$1 gpu=$2
cd "$root"
exec 8>"$root/lanes/dispatch-gpu$gpu.lock"
flock -n 8
trap 'rc=$?; printf "%s\n" "$rc" > "$root/lanes/dispatch-gpu$gpu.exit"' EXIT
plan="$root/plans/$host-gpu$gpu.txt"
mapfile -t cases < "$plan"
((${#cases[@]} > 0))

active_case() {
    local run=$1 stamp pid
    for stamp in "$root/lanes/$run.pid" "$root/lanes/$run".retry*.pid; do
        [[ -s "$stamp" ]] || continue
        read -r _ pid < "$stamp"
        if ps -p "$pid" -o stat= | awk 'NF && $1 !~ /^Z/ {found=1} END {exit !found}'; then
            return 0
        fi
    done
    return 1
}

accepted() {
    local run=$1 receipt attempt
    for receipt in "$root/results/$run.exit" "$root/results/$run".retry*.exit; do
        [[ -s "$receipt" && $(cat "$receipt") == 0 ]] || continue
        attempt=${receipt%.exit}
        [[ -s "$attempt/evaluation/quality-evidence.json" ]] && return 0
    done
    return 1
}

while :; do
    pending=0
    launched=0
    incomplete=0
    for cell in "${cases[@]}"; do
        [[ "$cell" == [a-z0-9]*--* ]] || exit 2
        if accepted "$cell"; then continue; fi
        if active_case "$cell"; then
            pending=1
            continue
        fi
        task="${cell%%--*}"
        if [[ ! -s "$root/manifests/$task.sha256" || ! -s "$root/manifests/$task.json" ]]; then
            pending=1
            continue
        fi
        attempt=
        if [[ -e "$root/results/$cell.exit" || -e "$root/results/$cell" ]]; then
            if [[ -s "$root/plans/$cell.approve-retry" ]]; then
                read -r attempt < "$root/plans/$cell.approve-retry"
                [[ "$attempt" =~ ^retry[1-9][0-9]*$ ]]
            fi
            if [[ -z "$attempt" || -e "$root/results/$cell.$attempt.exit" || -e "$root/results/$cell.$attempt" ]]; then
                incomplete=1
                continue
            fi
        fi
        if [[ "$host" == n33 ]]; then
            used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
            apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
            if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 64 || -n "$apps" ]]; then
                pending=1
                continue
            fi
        fi
        # A standalone starter may still have the lane while we wait for its receipt.
        if ! flock -n "$root/lanes/gpu$gpu.lock" true; then
            pending=1
            continue
        fi
        launched=1
        rc=0
        bash "$root/launch.sh" "$host" "$gpu" "$cell" formal "$attempt" || rc=$?
        if ((rc==92)); then exit 92; fi
        if ((rc!=0)) && [[ ! -e "$root/results/$cell${attempt:+.$attempt}.exit" ]]; then
            printf '%s CONFIGURATION FAILED %s rc=%s\n' "$(date -Is)" "$cell" "$rc"
            exit 31
        fi
    done
    if ((launched)); then continue; fi
    if ((pending)); then sleep 25; continue; fi
    exit "$incomplete"
done
