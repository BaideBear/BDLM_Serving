#!/usr/bin/env bash
set -euo pipefail
umask 077
board=$1 q=$2 refsha=$3
case "$board:$q" in
  2:64) uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5;;
  3:128) uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c;;
  *) exit 64;;
esac
test "$(hostname -s)" = n1
src=$(cd "$(dirname "$0")" && pwd)
parent=/gs/work/gemma-live-q128-a3-7iDh2EqM
adapter=/gs/work/gemma-q128-live-frontier-a3-YuyGIbSQ
root=/gs/work/gemma-paid-agreement-q128
(cd "$src" && sha256sum --strict -c source.sha256)
printf '%s  %s\n' \
  9244a6d1efbf89e5ad9142bc32435deb568b69592ecc736db44da478255c1a9f "$parent/run.py" \
  669b0d577aece64e5b56cf9b13d3f17b08abe8d7b4e6bfea5ceeef4285777018 "$parent/reference.py" \
  5a1e9c122d5c9b4c850d896b6608554c1ce85e7c729d6686d0a44be4fc19b2b1 "$parent/live-runtime.sha256" \
  1e7f34f8d6f983383f99cf349e293cd620faf7cdf3d838dbf6ab8de63f85c4f0 "$adapter/adapter.py" \
  d2fd5a884fa1da63f607da7c8b0f665b2e391292f0413ec6b8007b8fb488c261 "$adapter/run.py" \
  cded57b7e365f0265b1c088e993c358b5f70acdf48055fce396540b4d9d691bc /gs/env/deps/transformers/models/diffusion_gemma/generation_diffusion_gemma.py \
  9cf41b0a89a51ee3c1eab33605963cf5616579b9043edae69fecad836a876c8a /gs/runtime/gemma-ibs-prefix-bridge-a1-1128/checkpoint.json | sha256sum -c -
(cd "$root" && sha256sum --strict -c "$parent/live-runtime.sha256")
idle() {
  [[ "$(nvidia-smi -i "$board" --query-gpu=uuid,memory.used --format=csv,noheader,nounits)" == "$uuid, 0" &&
     -z "$(nvidia-smi -i "$board" --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits)" ]]
}
idle || exit 75
exec 9>>"/dev/shm/gpu-a$board.lock"
flock -n 9 || exit 75
idle || exit 75
scratch=$(mktemp -d "/dev/shm/gs-live-triple-a$board.XXXXXXXX")
release() {
  rc=$?
  trap - EXIT
  rmdir "$scratch" || rc=74
  apps=$(nvidia-smi -i "$board" --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits) || apps=UNKNOWN
  exec 9>&-
  printf 'RELEASE rc=%s board=%s apps=%q lock=closed\n' "$rc" "$board" "$apps"
  exit "$rc"
}
trap release EXIT
left=$((1795915200-$(date +%s)-15))
((left > 45)) || exit 75
((left < 2400)) || left=2400
export CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$root:/gs/work/gemma-strict-ibs-shadow-sf:/gs/env/deps:/gs/env/fixed-baseline-deps"
cd "$root"
timeout -k 10s "${left}s" unshare --mount --propagation private bash -c '
  set -euo pipefail
  mount -t tmpfs -o size=256m,mode=0700,nodev,nosuid tmpfs "$1"
  export TMPDIR="$1" HF_HOME="$1/hf" TRITON_CACHE_DIR="$1/triton" XDG_CACHE_HOME="$1/xdg"
  export TORCHINDUCTOR_CACHE_DIR="$1/inductor" CUDA_CACHE_PATH="$1/cuda"
  head -c 1048576 > "$1/registration.json"
  printf "%s  %s\n" "$5" "$1/registration.json" | sha256sum -c -
  exec /root/miniconda3/envs/rl/bin/python -Bu "$2/run.py" "$3" "$4" "$1/registration.json"
' bash "$scratch" "$src" "$board" "$q" "$refsha"
