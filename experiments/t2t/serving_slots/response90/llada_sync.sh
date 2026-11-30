#!/usr/bin/env bash
# The GPU workers do not depend on the relay's lifetime. Retry transport on the
# next pass; store transfer state only in the destination and the source files.
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
interval=${RESPONSE90_SYNC_SECONDS:-90}
stop=${RESPONSE90_STOP_FILE:?set a run-specific stop-file name}
while [[ ! -f $stop ]]; do
  if ! bash "$dir/llada_sync_once.sh" "$@"; then
    printf 'response90 transfer incomplete; source retained\n' >&2
  fi
  sleep "$interval"
done
