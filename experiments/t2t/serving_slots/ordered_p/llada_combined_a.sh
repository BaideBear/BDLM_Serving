#!/usr/bin/env bash
# Local control plane. Only a private code stage is created on A800.
set -euo pipefail
umask 077
sub=experiments/t2t/serving_slots/ordered_p
base=16322b64a74279ca23d281cde9683fe5c79ddd5b
root=/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1
a=(ssh -o BatchMode=yes -o ConnectTimeout=6 -o ServerAliveInterval=15)
if [[ -n ${A800_SSH_SOCKET:-} ]]; then
    a+=(-o ProxyCommand=false -S "$A800_SSH_SOCKET")
fi
a+=(A800-80g-2)
n=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 n164)
valid_stage() { [[ $1 =~ ^/dev/shm/llada-combined\.[A-Za-z0-9]+$ ]]; }
valid_archive() { [[ $1 =~ ^$root/llada-combined\.[A-Za-z0-9]+$ ]]; }
valid_lane() { [[ $1 =~ ^A[23]$ ]] || { echo "A800 launch denied: $1 (only A2/A3 authorized)" >&2; return 64; }; }
gpus=(GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1 GPU-861c9b5d-1e73-2550-f832-b73988bc64ff
      GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5 GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c)
overlay=("$sub/llada_combined_a.sh" "$sub/llada_combined_run.py" "$sub/llada_combined_qualify.py")

case ${1:-} in
  deploy)
    cd "$(git rev-parse --show-toplevel)"
    ids=$("${a[@]}" 'set -e; test "$(hostname -s)" = n1; for i in 2 3; do nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader; done')
    [[ $ids == "$(printf '%s\n' "${gpus[@]:2:2}")" ]]
    s=$("${a[@]}" 'umask 077; mktemp -d /dev/shm/llada-combined.XXXXXXXX')
    valid_stage "$s"
    paths=()
    while IFS= read -r f; do paths+=("$f"); done < <(git ls-tree -r --name-only "$base" -- \
        bdlm_serving experiments/t2t/serving_slots tools | grep -E '\.py$')
    paths+=(benchmarks/frozen30/manifest.json benchmarks/frozen90/manifest.json
            benchmarks/checkpoints/llada21-weights-sha256.json)
    for q in 4 8 16; do paths+=("$sub/paired_results/llada-paid-eos-q$q.json"); done
    git archive "$base" "${paths[@]}" | "${a[@]}" "set -e; mkdir '$s/source'; tar -xf - -C '$s/source'"
    COPYFILE_DISABLE=1 tar -czf - "${overlay[@]}" | "${a[@]}" "tar -xzf - -C '$s/source'"
    "${a[@]}" "set -e; cd '$s/source'; find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > '$s/source.sha256'"
    printf '%s\n' "$s"
    ;;
  archive)
    "${n[@]}" "umask 077; mktemp -d '$root/llada-combined.XXXXXXXX'"
    ;;
  snapshot)
    s=$2; d=$3; valid_stage "$s"; valid_archive "$d"
    "${a[@]}" "cd '$s' && tar -czf - source source.sha256" |
        "${n[@]}" "umask 077; set -C; cat > '$d/source.tgz'"
    ;;
  cap-worker|relay-cap) echo "A1 cap launch retired" >&2; exit 64 ;;
  worker|preflight)
    mode=$1; s=$2; lane=$3; skip=${4:-0}
    [[ $skip =~ ^(0|[1-9][0-9]?)$ ]]
    export LLADA_COMBINED_COMPLETE_PREFIX=$skip
    valid_stage "$s"; valid_lane "$lane"
    [[ $(hostname -s) == n1 && -O $s && ! -L $s && $(stat -f -c %T "$s") == tmpfs ]]
    cd "$s/source"
    sha256sum --quiet -c "$s/source.sha256"
    py=/gs/env/venv-llada/bin/python
    export PYTHONPATH="$PWD:/dev/shm/llada-q64-confirm-v1.vEMiNmZE/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
    export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PACKED_FULL_CACHE=0
    export CUDA_VISIBLE_DEVICES= BDLM_LLADA_REFERENCE=/dev/shm/llada-refs/llada21
    # These are ephemeral code/runtime caches, never inference records.
    export XDG_CACHE_HOME="$s/cache-$lane" HF_HOME="$s/cache-$lane/hf"
    export TRITON_CACHE_DIR="$s/cache-$lane/triton" CUDA_CACHE_PATH="$s/cache-$lane/cuda"
    # /dev/shm can be mounted noexec. Use the registered executable runtime scratch.
    export TMPDIR=/run
    m=experiments.t2t.serving_slots.ordered_p.llada_combined_run
    if [[ $mode == preflight ]]; then exec "$py" -Bu -m "$m" preflight "$lane"; fi
    idx=${lane#A}; uuid=${gpus[idx]}
    [[ $(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
    exec 9<"/dev/shm/gpu-a${idx}.lock"; flock -n 9 || exit 75
    exec 8<"/dev/shm/formal-7a38ffc-${lane}.lock"; flock -n 8 || exit 75
    if [[ $lane == A3 ]]; then
        exec 7<"/dev/shm/gemma-full-admission-a${idx}.lock"; flock -n 7 || exit 75
    fi
    for i in 1 2 3; do
        apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
        statline=$(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
        [[ -z $apps && $statline =~ ^([0-9]+),[[:space:]]*0$ && ${BASH_REMATCH[1]} -le 4 ]] || exit 75
        [[ $i == 3 ]] || sleep 1
    done
    export CUDA_VISIBLE_DEVICES="$uuid"
    exec "$py" -Bu -m "$m" run "$lane"
    ;;
  relay)
    s=$2; d=$3; lane=$4; skip=${5:-0}; valid_stage "$s"; valid_archive "$d"; valid_lane "$lane"
    [[ $skip =~ ^(0|[1-9][0-9]?)$ ]]
    worker=worker
    "${n[@]}" "umask 077; test -s '$d/source.tgz' && mkdir '$d/$lane'"
    # Both streams are pipes only on Mac. Collect remote worker, stderr and stdout transport status.
    fd_dir=$(mktemp -d)
    mkfifo "$fd_dir/err"
    trap 'rm -f "$fd_dir/err"; rmdir "$fd_dir"' EXIT
    "${n[@]}" "umask 077; set -C; cat > '$d/$lane/stderr.log'" <"$fd_dir/err" &
    ep=$!
    exec 5>"$fd_dir/err"
    set +e
    "${a[@]}" -n "bash '$s/source/$sub/llada_combined_a.sh' '$worker' '$s' '$lane' '$skip'" 2>&5 5>&- |
        "${n[@]}" "umask 077; set -C; gzip -1 > '$d/$lane/records.jsonl.gz'" 5>&-
    rc=("${PIPESTATUS[@]}")
    exec 5>&-
    wait "$ep"; rc+=("$?")
    set -e
    "${n[@]}" "umask 077; set -C; printf '%s\n' '${rc[*]}' > '$d/$lane/exit'"
    [[ ${rc[*]} == '0 0 0' ]] || { echo "$lane incomplete: ${rc[*]}" >&2; exit 1; }
    ;;
  *) echo "usage: deploy | archive | snapshot stage archive | preflight stage lane (on A) | relay stage archive lane" >&2; exit 64 ;;
esac
