#!/usr/bin/env bash
set -euo pipefail
gpu=$1
case "$gpu" in
  0) batches=(32 128 256);;
  4) batches=(64 16);;
  *) exit 2;;
esac
cd "$(dirname "$0")/../.."
tag=$(basename "$PWD")
tag=${tag%-code}
for b in "${batches[@]}"; do
  for arm in control positive include_zero; do
    export MIXEDQ_HEADROOM_ARM="$arm"
    bash tools/mixedq_serving_speed_matrix.sh "${tag}-${arm//_/-}-n$b" "$gpu" "$b"
  done
done
