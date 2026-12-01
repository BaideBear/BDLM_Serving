#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ ${1:?} == relay ]]; then
    stage=${2:?}
    archive=${3:?}
    [[ "$stage" =~ ^/dev/shm/gemma-q512-s-A2\.[a-zA-Z0-9]+$ &&
       "$archive" =~ ^/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-q512-s-A2\.[a-zA-Z0-9]+$ ]]
    a=(ssh -o BatchMode=yes -o ServerAliveInterval=15 -S /tmp/gs-a800-c114aaaba8d6c568871380ca7246c8e0c96127dc A800-80g-2)
    n=(ssh -o BatchMode=yes -o ServerAliveInterval=15 n164)
    "${n[@]}" -n "umask 077; mkdir '$archive'; date -Is > '$archive/queued'"
    set +e
    "${a[@]}" -n "bash '$stage/experiments/t2t/serving_slots/ordered_p/gemma_q512_s_a2.sh' worker '$stage'" \
      2> >("${n[@]}" "umask 077; tee '$archive/stderr' >/dev/null") |
      "${n[@]}" "umask 077; tee '$archive/receipts.ndjson' >/dev/null"
    results=("${PIPESTATUS[@]}")
    set -e
    "${n[@]}" -n "printf '%s\n' '${results[*]}' > '$archive/exit'"
    [[ "${results[*]}" == "0 0" ]]
    exit
fi

[[ $1 == worker && "$(hostname -s)" == n1 ]]
stage=${2:?}
[[ "$stage" =~ ^/dev/shm/gemma-q512-s-A2\.[a-zA-Z0-9]+$ ]]
cd "$stage"
[[ "$(stat -f -c %T .)" == tmpfs ]]
sha256sum --quiet -c q512.sha256
( cd overlay
  printf '%s  staged.sha256\n' a7c30de39bf9a31d7cd7ca4b827a47658d6194e48bda46214dd909f71883c780 |
    sha256sum --quiet -c -
  sha256sum --quiet -c staged.sha256 )
source "$stage/overlay/env.sh" A2
cd "$stage"
tmp="/tmp/$(basename "$stage")"
mkdir -m 700 "$tmp"
export TMPDIR="$tmp" TMP="$tmp" TEMP="$tmp"
export PYTHONPATH="$stage:$PYTHONPATH"
py=/root/miniconda3/envs/rl/bin/python
mod=experiments.t2t.serving_slots.ordered_p.gemma_q512_s_run
CUDA_VISIBLE_DEVICES='' timeout -k 10s 90s "$py" -Bu -m "$mod" "$stage/overlay" --preflight
uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
exec 9</dev/shm/gpu-a2.lock 8</dev/shm/formal-7a38ffc-A2.lock
for entry in 9:3179 8:3485; do
    fd=${entry%:*}
    [[ "$(stat -Lc %i "/proc/$$/fd/$fd")" == "${entry#*:}" ]] || exit 75
    flock -n "$fd" || exit 75
done
nvs=(nvidia-smi -i "$uuid" --format=csv,noheader,nounits)
for trial in 1 2 3; do
    [[ -z $("${nvs[@]}" --query-compute-apps=pid) ]] || exit 75
    read -r mem util < <("${nvs[@]}" --query-gpu=memory.used,utilization.gpu | tr -d ,)
    [[ "$mem" =~ ^[0-9]+$ && "$mem" -le 4 && "$util" == 0 ]] || exit 75
    [[ "$trial" == 3 ]] || sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid"
export PYTHONUNBUFFERED=1
exec timeout -k 20s 120m bash -c '
    printf "event=worker_exec pid=%s start_ticks=%s gpu=%s at=%s\n" \
        "$$" "$(awk "{print \$22}" "/proc/$$/stat")" "$CUDA_VISIBLE_DEVICES" "$(date -Is)" >&2
    exec "$@"
' q512-s "$py" -Bu -m "$mod" "$stage/overlay"
