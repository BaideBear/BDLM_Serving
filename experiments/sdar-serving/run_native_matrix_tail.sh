#!/usr/bin/env bash
# Continue after a live, explicitly identified native BS16 wrapper.
set -euo pipefail
umask 077
gpu=${1:?gpu}; smoke=${2:?passed smoke}; first=${3:?running BS16 directory}
prior_pid=${4:?BS16 wrapper PID}; batch_root=${5:?fresh matrix directory}
[[ $gpu =~ ^(0|4)$ && $prior_pid =~ ^[0-9]+$ && $batch_root == /* ]]
[[ -d $first && -d $smoke && ! -e $batch_root ]]
src=${SDAR_NATIVE_SOURCE:?staged source}
py=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
cd "$src"
if [[ -e /proc/$prior_pid/cmdline ]]; then
    grep -Fzxq -- "$first" "/proc/$prior_pid/cmdline"
    start=$(awk '{print $22}' "/proc/$prior_pid/stat")
else
    [[ -e $first/handoff.json && -e $first/native/result.json ]]
    start=
fi
mkdir "$batch_root"
while [[ -n $start && -r /proc/$prior_pid/stat ]] &&
    [[ $(awk '{print $22}' "/proc/$prior_pid/stat" 2>/dev/null) == "$start" ]]; do sleep 2; done
for bs in 16 32 64 128 256; do
    target=$first
    if [[ $bs != 16 ]]; then
        target=$batch_root/bs$bs
        bash experiments/sdar-serving/run_native_smoke.sh "$gpu" "$target" "$smoke" "$bs"
    fi
    "$py" -m experiments.sdar-serving.native_fifo_summary "$target" "$bs" >"$batch_root/bs$bs.tmp"
    mv "$batch_root/bs$bs.tmp" "$batch_root/bs$bs.json"
    printf 'sealed native BS%s\n' "$bs"
done
