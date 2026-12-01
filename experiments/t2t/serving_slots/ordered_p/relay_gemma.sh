#!/usr/bin/env bash
# Stream output to the archive via SSH. Run one relay per lane; no A800 holder.
set -euo pipefail
lane=${1:?A1 or A3}
case $lane in A1) i=1;; A3) i=3;; *) exit 64;; esac
: "${A800_HOST:?}" "${A800_SSH_SOCKET:?}" "${ARCHIVE_HOST:?}" "${ARCHIVE_RUN:?}" "${A800_STAGE:?}"
[[ "$A800_STAGE" =~ ^/dev/shm/ordered-p\.[a-zA-Z0-9]+$ ]]
[[ "$ARCHIVE_RUN" =~ ^/[a-zA-Z0-9/_-]+$ ]]
a=(ssh -o BatchMode=yes -S "$A800_SSH_SOCKET" "$A800_HOST")
n=(ssh -o BatchMode=yes "$ARCHIVE_HOST")
"${n[@]}" -n "umask 077; mkdir '$ARCHIVE_RUN/$lane'"
run='
set -euo pipefail
cd "$stage"; source ./env.sh "$lane"; sha256sum --quiet -c staged.sha256
uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
exec 9<"/dev/shm/gpu-a${idx}.lock"; exec 8<"/dev/shm/formal-7a38ffc-${lane}.lock"
flock -n 9; flock -n 8
if [[ "$lane" = A1 ]]; then exec 7</dev/shm/gpu-a1.tail-overlap-v1.lock; flock -n 7; fi
for n in 1 2 3; do
 test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
 read -r mem util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
 test "$mem" -le 4; test "$util" = 0
 [[ "$n" == 3 ]] || sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid"
timeout --kill-after=30s 12h /root/miniconda3/envs/rl/bin/python -Bu gemma_a.py "$lane"
'
set +e
"${a[@]}" -n "stage='$A800_STAGE' lane='$lane' idx='$i' bash -c $(printf %q "$run")" \
   2> >("${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/$lane/stderr'") |
   "${n[@]}" "umask 077; cat > '$ARCHIVE_RUN/$lane/progress.jsonl'"
st=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "umask 077; printf '%s\n' '${st[*]}' > '$ARCHIVE_RUN/$lane/exit'"
[[ "${st[*]}" == "0 0" ]]
