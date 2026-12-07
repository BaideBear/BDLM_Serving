#!/usr/bin/env bash
# One finite shard. The guard releases/restores only its own holder per cell.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "usage: bash $0 RELEASE VERIFIED_SMOKE RUN_ROOT GPU EXPECTED_UUID" >&2
  exit 2
fi
release=$1 receipt=$2 root=$3 gpu=$4 uuid=$5
case "$gpu" in
  0) batches=(2 8 32) ;;
  4) batches=(4 16 64) ;;
  *) exit 2 ;;
esac
[[ -d "$release" && -f "$receipt" && ! -e "$root" ]]
runtime=$(dirname "$release")
exec 9>"$runtime/gemma-serving-gpu${gpu}.queue.lock"
flock -n 9
py=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"]["holder_python"])' "$release/release.json")
exec "$py" -B "$release/repo/experiments/gemma-serving/optimus_gemma_formal_matrix.py" \
    --release "$release" --smoke-receipt "$receipt" --run-root "$root" \
    --gpu "$gpu" --expected-uuid "$uuid" --batches "${batches[@]}" \
    --timeout-seconds 86400 --execute
