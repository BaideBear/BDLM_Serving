#!/usr/bin/env bash
# Both input files and the pinned human_eval package are read-only. Results go to stdout.
set -euo pipefail
source_pack=$(cd "${1:?verified upstream source pack}" && pwd)
bundle=$(cd "${2:?prepared score bundle}" && pwd)
entry=$(cd "$(dirname "$0")" && pwd)/human_container.py
repo=$(cd "$(dirname "$entry")/../.." && pwd)
image=$(docker image inspect bdlm-humaneval-scorer:locked --format '{{.Id}}')
shift 2
[[ $# == 0 || ( $# == 1 && $1 == --smoke ) ]]
PYTHONPATH="$repo" python3 -c 'import sys; from release.other_scoring.sources import VerifiedSources; VerifiedSources(sys.argv[1]).verify()' "$source_pack"
base=$(docker create --pull=never --network none "$image" true)
tmp_image=
trap 'docker rm "$base" >/dev/null; if [[ -n $tmp_image ]]; then docker image rm "$tmp_image" >/dev/null; fi' EXIT
docker cp "$source_pack/human_eval/human_eval" "$base:/human_eval"
docker cp "$entry" "$base:/entry.py"
docker cp "$bundle/problems.jsonl.gz" "$base:/problems.jsonl.gz"
tmp_image=$(docker commit "$base")
docker run -i --rm --pull=never --network none --read-only --user 65534:65534 \
  --cap-drop ALL --security-opt no-new-privileges --pids-limit 64 --memory 1g \
  --memory-swap 1g --cpus 1 --ulimit nofile=128:128 --ulimit fsize=16777216:16777216 \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777 --shm-size 16m \
  -e PYTHONPATH=/ -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 \
  "$tmp_image" timeout --kill-after=5 900 python /entry.py "$@" < "$bundle/samples.jsonl"
