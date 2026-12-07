#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
tag=$(basename "$PWD" -code)
case "$1" in
  0) batches=(32 128 256);;
  4) batches=(64 16);;
  *) exit 2;;
esac
for n in "${batches[@]}"; do
  for arm in control include_zero; do
    MIXEDQ_HEADROOM_ARM=$arm bash tools/mixedq_serving_speed_matrix.sh "${tag}-${arm//_/-}-n$n" "$1" "$n"
  done
done
