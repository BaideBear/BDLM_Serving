#!/usr/bin/env bash
# Run once on n164 after handing GPU4 to this queue. Never kill a process.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
[[ $# == 2 && $1 =~ ^[0-9]+$ && $2 =~ ^[a-zA-Z0-9-]+$ ]]
guard=$1
suffix=$2
exec 9>"$root/gemma-serving-gpu4.queue.lock"
flock -n 9
if [[ -d /proc/$guard ]]; then
    grep -zFxq 'GPU=4' "/proc/$guard/environ"
    grep -zFxq "RESULT_DIR=$root/gm-mixedq-fifo-bs2-formal-v1" "/proc/$guard/environ"
    grep -zFq mixedq_h800_screen.sh "/proc/$guard/cmdline"
    tail --pid="$guard" -f /dev/null
fi
[[ -s "$root/gm-mixedq-fifo-bs2-formal-v1/2-measurement.json" ]]
for bs in 8 16 32 64 4 2; do
    label="gm-mixedq-fifo-bs${bs}-${suffix}"
    run="$root/$label"
    [[ ! -e $run ]]
    sha256sum --check --status "$root/gemma-serving-${suffix}.sha256"
    # The launcher verifies exclusive holder ownership, restores it on exit,
    # and returns failure if the restored holder PID/heartbeat isn't verified.
    if bash experiments/gemma-serving/mixedq_run.sh 4 "$bs" formal "$label"; then
        [[ -s "$run/$bs-measurement.json" ]]
    else
        [[ -s "$run/holder-restore.log" ]]
        python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "oom_excluded")' \
            "$run/$bs.json" || exit 1
        # GPU recovery failures must not be treated as successful handoffs;
        # the next launcher independently verifies the exclusive holder.
    fi
done
