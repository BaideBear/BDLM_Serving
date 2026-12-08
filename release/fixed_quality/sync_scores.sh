#!/usr/bin/env bash
# Run on a trusted relay with preconfigured SSH access to n164 and n32.
set -euo pipefail
infer=${1:?n164 inference root}
score=${2:?n32 scoring root}
mode=${3:---once}
[[ "$infer" =~ ^/[A-Za-z0-9_/-]+$ && "$score" =~ ^/[A-Za-z0-9_/-]+$ ]]
[[ "$mode" == --once || "$mode" == --watch ]]
infer_ssh=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes n164)
score_ssh=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes n32)

sync_once() {
    local receipts rel model dataset name arm dir
    receipts=$("${infer_ssh[@]}" "cd '$infer/runs' && find . -type f -name '*.verified.json' | sort")
    while read -r -u 3 rel; do
        [[ -z "$rel" ]] && continue
        [[ "$rel" =~ ^\./(llada|sdar)/(gsm8k|humaneval|mbpp|ifeval)/(q4|q8|q16|q32|q32-2b)\.verified\.json$ ]]
        IFS=/ read -r _ model dataset name <<<"$rel"
        arm=${name%.verified.json}
        if "${score_ssh[@]}" -n "test -s '$score/out/$model-$dataset-$arm.json'"; then continue; fi
        dir=b64/n64
        if [[ "$model" == sdar ]]; then dir=bs64/sdar-gsm; fi
        "${infer_ssh[@]}" -n "tar -C '$infer/runs' -cf - '$model/$dataset/$arm/$dir/outputs.jsonl' '$model/$dataset/$name'" |
            "${score_ssh[@]}" "umask 077; tar -m -C '$score/incoming' -xf -"
        "${score_ssh[@]}" -n "umask 077; cd '$score/repo' && CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
            '$score/venv/bin/python' -B -m release.fixed_quality.score_cell '$score' '$score/incoming/$model/$dataset/$name'"
    done 3<<<"$receipts"
    "${score_ssh[@]}" "find '$score/out' -maxdepth 1 -type f -name '*.json' | wc -l"
}

while true; do
    count=$(sync_once | tee /dev/stderr | tail -n 1)
    if [[ "$mode" == --once || "$count" == 40 ]]; then break; fi
    sleep 60
done
