#!/usr/bin/env bash
# Foreground A800 worker and n164 relay for the registered four-case panel.
set -euo pipefail
umask 077

ready=/dev/shm/llada-v5-2b-A0.ZNxuztGy
old=/dev/shm/llada-q64-confirm-v1.vEMiNmZE
sub=experiments/t2t/serving_slots/ordered_p
mod=experiments.t2t.serving_slots.ordered_p.llada_successor_fork
archive_root=/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1
socket=${A800_SSH_SOCKET:-/tmp/gs-a800-c114aaaba8d6c568871380ca7246c8e0c96127dc}
a=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -S "$socket" A800-80g-2)
n=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 n164)

die() { local rc=$1; shift; printf '%s\n' "$*" >&2; exit "$rc"; }
valid_stage() {
    [[ "$1" =~ ^/dev/shm/llada-fork-a\.[A-Za-z0-9]+$ ]] || die 64 "Invalid A800 stage"
}
valid_archive() {
    [[ "$1" =~ ^$archive_root/llada-fork-a\.[A-Za-z0-9]+$ ]] || die 64 "Invalid n164 archive"
}
select_lane() {
    lane=$1
    case "$lane" in
        A0) idx=0; uuid=GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1; item=2 ;;
        A1) idx=1; uuid=GPU-861c9b5d-1e73-2550-f832-b73988bc64ff; item=3 ;;
        A2) idx=2; uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5; item=32 ;;
        A3) idx=3; uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c; item=33 ;;
        *) die 64 'Expected A0, A1, A2 or A3' ;;
    esac
}
locks() {
    lock1=/dev/shm/gpu-a${idx}.lock
    lock2=/dev/shm/formal-7a38ffc-${lane}.lock
    lock3=
    case "$lane" in A0|A3) lock3=/dev/shm/gemma-full-admission-a${idx}.lock ;; esac
    [[ -r "$lock1" && -r "$lock2" && ( -z "$lock3" || -r "$lock3" ) ]] ||
        die 72 "Missing existing lock for $lane"
}
binding() {
    [[ $(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]] ||
        die 72 "$lane UUID mismatch"
    locks
}
idle() {
    local apps state mem util
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || return 1
    state=$(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) ||
        return 1
    read -r mem util <<< "${state/,/ }"
    [[ -z "$apps" && "$mem" =~ ^[0-9]+$ && "$mem" -le 4 && "$util" == 0 ]]
}
setup() {
    [[ "$(hostname -s)" == n1 && "$(stat -f -c %T "$stage")" == tmpfs &&
       "$(stat -f -c %T /run)" == tmpfs && -O "$stage" && ! -L "$stage" ]] ||
        die 72 'Expected private A800 tmpfs stage'
    cd "$stage/source"
    sha256sum --quiet -c "$stage/overlay.sha256"
    py=/gs/env/venv-llada/bin/python
    ckpt="$old/checkpoint"
    samples=/gs/code/samples.json
    reference=/dev/shm/llada-refs/llada21
    frozen_p="$ready/frozen-p.json"
    [[ -x "$py" && -r "$ckpt/config.json" && -r "$ckpt/model.safetensors.index.json" &&
       -r "$samples" && -d "$reference" && -r "$frozen_p" ]]
    export PYTHONPATH="$PWD:$old/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export BDLM_LLADA_REFERENCE="$reference" PACKED_FULL_CACHE=0 CUDA_VISIBLE_DEVICES=
}
scratch_env() {
    local name=$1
    scratch=$(mktemp -d "/run/${stage##*/}.${name}.XXXXXXXX")
    trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
    local c="$stage/cache-$name"
    mkdir -m 700 -p "$c"
    export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch"
    export HF_HOME="$c/hf" XDG_CACHE_HOME="$c/xdg" CUDA_CACHE_PATH="$c/cuda"
    export TRITON_CACHE_DIR="$c/triton" TORCHINDUCTOR_CACHE_DIR="$c/inductor"
}

case "${1:-}" in
    deploy)
        # A fresh overlay; only these three files are transferred.
        local_sub=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
        for f in llada_fork_a.sh llada_successor_fork.py llada_joint_fallback.py; do
            [[ -s "$local_sub/$f" ]] || die 66 "Missing $local_sub/$f"
        done
        stage=$("${a[@]}" -n "set -eu; test \"\$(hostname -s)\" = n1; test \"\$(stat -f -c %T /dev/shm)\" = tmpfs; test -r '$ready/source.sha256'; umask 077; mktemp -d /dev/shm/llada-fork-a.XXXXXXXX")
        valid_stage "$stage"
        printf 'Staged path: %s\n' "$stage" >&2
        tar -C "$local_sub" -cf - llada_fork_a.sh llada_successor_fork.py llada_joint_fallback.py |
            "${a[@]}" "set -eu; umask 077; cp -as '$ready/source' '$stage/source'; cd '$stage/source/$sub'
                for f in llada_fork_a.sh llada_successor_fork.py llada_joint_fallback.py; do
                    test ! -e \"\$f\" && test ! -L \"\$f\" || exit 73
                done
                tar --keep-old-files -xf -
                cd '$stage/source'
                sha256sum '$sub/llada_fork_a.sh' '$sub/llada_successor_fork.py' '$sub/llada_joint_fallback.py' > '$stage/overlay.sha256'"
        printf '%s\n' "$stage"
        ;;
    check)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        "${a[@]}" -n "bash '$stage/source/$sub/llada_fork_a.sh' remote-check '$stage'"
        ;;
    remote-check)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        setup
        (cd "$ready/source" && sha256sum --quiet -c "$ready/source.sha256")
        scratch_env check
        "$py" -B -m "$mod" --help >/dev/null
        "$py" -B - "$samples" "$reference" "$frozen_p" "$ckpt" <<'PY'
from pathlib import Path
import sys
import torch, transformers, math_verify
from experiments.t2t.serving_slots import shared_llada_worker as w
from experiments.t2t.serving_slots.ordered_p import llada_v5_2b_run as v5
from experiments.t2t.serving_slots.ordered_p import llada_open32_cuda, llada_joint_fallback, llada_successor_fork

samples, reference, frozen_p, checkpoint = map(Path, sys.argv[1:])
assert len(v5.load_inputs(samples, reference)[0]) == 90
v5.freeze(frozen_p, v5.FROZEN_P_SHA)
assert all((checkpoint / shard).is_file() for shard in w.weight_manifest())
assert not torch.cuda.is_initialized()
print(f"CPU imports OK: torch={torch.__version__} transformers={transformers.__version__}")
PY
        if pgrep -af '(^|/| )python[^ ]* .*experiments[.]t2t[.]serving_slots[.]ordered_p[.]llada_(successor_fork|joint_fallback|v5_2b_run|clean_open_run)( |$)'; then
            die 75 'Existing LLaDA workers; no action taken'
        fi
        for lane in A0 A1 A2 A3; do
            select_lane "$lane"
            binding
            idle || die 75 "BUSY $lane"
            printf 'Ready snapshot: %s case=%s %s\n' "$lane" "$item" "$uuid"
        done
        cat "$stage/overlay.sha256"
        ;;
    archive-init)
        "${n[@]}" -n "umask 077; mktemp -d '$archive_root/llada-fork-a.XXXXXXXX'"
        ;;
    relay)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}; archive=${4:?n164 archive}
        valid_stage "$stage"; valid_archive "$archive"
        dir=$archive/$lane
        "${n[@]}" -n "umask 077; mkdir '$dir'"
        set +e
        "${a[@]}" -n "bash '$stage/source/$sub/llada_fork_a.sh' worker '$lane' '$stage'" |
            "${n[@]}" "umask 077; set -C; cat > '$dir/stdout.jsonl'"
        status=("${PIPESTATUS[@]}")
        set -e
        "${n[@]}" -n "umask 077; set -C; printf '%s\n' '${status[*]}' > '$dir/exit'"
        [[ "${status[*]}" == '0 0' ]] || die 1 "$lane worker/relay exit: ${status[*]}"
        "${n[@]}" "python3 - '$dir/stdout.jsonl' '$item' '$uuid'" <<'PY'
import hashlib, json, sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
index, uuid = int(sys.argv[2]), sys.argv[3]
assert raw.endswith(b"\n"), "Truncated JSONL"
registration, case, complete = (json.loads(line) for line in raw.splitlines())
assert [row["kind"] for row in (registration, case, complete)] == ["registration", "case", "complete"]
assert all(row["protocol"] == registration["protocol"] for row in (case, complete))
assert registration["indices"] == complete["indices"] == [index] and case["index"] == index
assert registration["stack"]["gpu"] == uuid and registration["gate"]["status"] == "pass"
assert case["legacy_parent_checked"] is False
payload = {key: value for key, value in case.items() if key not in ("kind", "protocol")}
digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
assert complete["cases"] == [digest.hexdigest()], "Case digest mismatch"
print(f"Verified case={index} gpu={uuid} bytes={len(raw)}")
PY
        "${n[@]}" -n "umask 077; set -C; sha256sum '$dir/stdout.jsonl' > '$dir/verified.sha256'"
        ;;
    worker)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}
        valid_stage "$stage"
        setup
        scratch_env "$lane"
        binding
        exec 9<"$lock1" 8<"$lock2"
        flock -n 9 && flock -n 8 || die 75 "BUSY $lane lock"
        if [[ -n "$lock3" ]]; then
            exec 7<"$lock3"
            flock -n 7 || die 75 "BUSY $lane additional lock"
        fi
        for trial in 1 2 3; do
            idle || die 75 "BUSY $lane compute, memory or utilization"
            [[ "$trial" == 3 ]] || sleep 1
        done
        export CUDA_VISIBLE_DEVICES="$uuid"
        printf 'START %s case=%s gpu=%s UTC=%s\n' "$lane" "$item" "$uuid" "$(date -u +%FT%TZ)" >&2
        timeout -k 20s 25m "$py" -Bu -m "$mod" --checkpoint "$ckpt" --samples "$samples" \
            --reference "$reference" --frozen-p "$frozen_p" --indices "$item" --gpu-uuid "$uuid"
        ;;
    *)
        die 64 "Usage: $0 deploy | check STAGE | archive-init | relay A[0-3] STAGE ARCHIVE"
        ;;
esac
