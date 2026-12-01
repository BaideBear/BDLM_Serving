#!/usr/bin/env bash
# Run the full cohort only after both pilot questions pass the archive audit.
set -Eeuo pipefail
umask 077
root=${1:?deployment root}
out=${2:?output root}
model=${3:?model}
pilot=${4:?pilot subdirectory}
cd "$root/source"
trap 'rc=$?; printf "%s\n" "$rc" > "$root/queue.exit"' EXIT
case "$model" in
  gemma) lanes=(H0 H4) ;;
  llada21) lanes=(A2 A3) ;;
  *) exit 2 ;;
esac
for ((i=0; i<180; i++)); do
  [[ ! -s $root/$pilot/launcher.exit ]] || break
  sleep 5
done
[[ $(<"$root/$pilot/launcher.exit") == 0 ]]
python3 -B -m tools.response_extension_index "$model" \
  --new-root "$root/$pilot" --expect 90,120 > "$root/pilot-audit.json"
printf 'pilot passed: %s\n' "$model"
mkdir -p "$out"
pids=()
for lane in "${lanes[@]}"; do
  mkdir "$out/formal-$lane"
  bash tools/run_response_extension.sh "$out/formal-$lane" "$root/source" \
    "$lane" formal "$root/samples.json" > "$out/formal-$lane/worker.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
[[ $rc == 0 ]]
if [[ $model == gemma ]]; then
  history=/data1/project_data/gx-erqw-20261123/results
  python3 -B -m tools.response_extension_index gemma \
    --new-root "$root/$pilot" --new-root "$out" --history-root "$history" \
    --history-checksums "$history/response90-collection-analysis/gemma-three-paths-final-270.sha256" \
    > "$out/index-180.json.partial"
  mv "$out/index-180.json.partial" "$out/index-180.json"
fi
