#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?dataset}
batch=${2:?batch}
gpu=${3:?GPU}
previous=${4:?completed cell}
model=${5:-llada}
[[ "$dataset" =~ ^(sharegpt|wildchat|longbench)$ && "$batch" =~ ^(1|2|4|8|16|32|64|128|256)$ && "$gpu" =~ ^(2|3)$ ]]
[[ "$model" =~ ^(llada|sdar)$ && "$previous" =~ ^(llada|sdar)-(sharegpt|wildchat|longbench)-bs(1|2|4|8|16|32|64|128|256)$ ]]
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 bash -s -- "$dataset" "$batch" "$gpu" "$previous" "$model" <<'REMOTE'
set -e
umask 077
stage=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
dataset=$1
batch=$2
gpu=$3
previous=$4
model=$5
out="$stage/results/$model-$dataset-bs$batch"
test ! -e "$out.pid"
nohup bash -c '
  until test -s "$1"; do sleep 4; done
  if [[ $(cat "$1") != 0 ]]; then printf "%s\n" 10 >"$6"; exit 10; fi
  rc=0
  bash "$2" "$3" "$4" "$5" "$7" || rc=$?
  printf "%s\n" "$rc" >"$6"
  exit "$rc"
' _ "$stage/results/$previous.exit" "$stage/run-n33-default.sh" "$dataset" "$gpu" "$batch" "$out.exit" "$model" >"$out.launch.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$out.pid"
printf '%s %s BS%s GPU%s PID %s\n' "$model" "$dataset" "$batch" "$gpu" "$!"
REMOTE
