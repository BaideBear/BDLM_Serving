#!/usr/bin/env bash
# Run once per lane, detached on the Mac. No polling process/holder on a GPU.
set -euo pipefail
lane=${1:?}
case "$lane" in
    A2) uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5; skip=3 ;;
    A3) uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c; skip=1 ;;
    *) exit 64 ;;
esac
root=/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1
d=$root/llada-combined.ptNGgTLx
s=/dev/shm/llada-combined.mNh1Mdtv
n=(ssh -o BatchMode=yes -o ConnectTimeout=8 n164)
a=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ProxyCommand=false -S "${A800_SSH_SOCKET:?}" A800-80g-2)
while :; do
    rc=0
    "${n[@]}" -n "python3 -B '$d/llada_combined_handoff.py' '$root/llada-small-release90.a5oQMeIR' '$lane' '$uuid'" || rc=$?
    [[ $rc == 0 ]] && break
    [[ $rc == 75 || $rc == 255 ]] || exit "$rc"
    sleep 15
done
while :; do
    rc=0
    "${a[@]}" -n "set -eu
      test \"\$(hostname -s)\" = n1
      test \"\$(nvidia-smi -i '${lane#A}' --query-gpu=uuid --format=csv,noheader)\" = '$uuid'
      test -z \"\$(nvidia-smi -i '$uuid' --query-compute-apps=pid --format=csv,noheader)\" || exit 75
      ! pgrep -f '^/gs/env/venv-llada/bin/python -Bu -m experiments.t2t.serving_slots.ordered_p.llada_small_release90 $lane( |$)' >/dev/null || exit 75
      nvidia-smi -i '$uuid' --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, 'NF==2 && \$1+0<=4 && \$2+0==0 {idle=1} END{exit idle?0:75}'" || rc=$?
    [[ $rc == 0 ]] && break
    [[ $rc == 75 || $rc == 255 ]] || exit "$rc"
    sleep 10
done
exec bash "$(dirname "$0")/llada_combined_a.sh" relay "$s" "$d" "$lane" "$skip"
