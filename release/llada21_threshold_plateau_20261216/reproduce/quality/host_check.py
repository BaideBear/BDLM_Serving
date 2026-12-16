"""Compare the same 0.85 run regenerated on n33 with the main-table n164 answers.

The threshold arms are split across the two hosts, so this check quantifies the
host effect before any cross-host comparison is interpreted.
"""
import json

from protocol import HERE, TASK_LABELS, jsonlines

WORKSPACE = HERE.parents[2]
DEST = WORKSPACE / "outputs/threshold-plateau-20261216"
PAIRS = [("math500", "math500--llada21--mixedq--q32--bs64--t85n33",
          "math500--llada21--mixedq--q32--bs64--t85")]


def document(path):
    return json.loads(path.read_bytes())


def compare(task, control, main):
    left = jsonlines(HERE / "ledgers/n33" / control / "first-pass.jsonl")
    right = jsonlines(HERE / "ledgers/main" / main / "first-pass.jsonl")
    a = document(HERE / "scores" / (control + ".json"))
    b = document(HERE / "scores" / (main + ".json"))
    assert [row["task_id"] for row in left] == [row["task_id"] for row in right]
    assert [row["task_id"] for row in left] == [row["task_id"] for row in a["rows"]] == [
        row["task_id"] for row in b["rows"]]
    verdict = {row["task_id"]: row["correct"] for row in a["rows"]}
    reference = {row["task_id"]: row["correct"] for row in b["rows"]}
    same_ids = sum(x["output_ids"] == y["output_ids"] for x, y in zip(left, right))
    same_text = sum(x["text"] == y["text"] for x, y in zip(left, right))
    table = {"both_correct": 0, "only_n33_correct": 0, "only_n164_correct": 0, "both_wrong": 0}
    for task_id in verdict:
        key = ("both_correct" if reference[task_id] else "only_n33_correct") if verdict[task_id] else (
            "only_n164_correct" if reference[task_id] else "both_wrong")
        table[key] += 1
    policy_a = document(HERE / "ledgers/n33" / control / "decode-policy.json")
    policy_b = document(HERE / "ledgers/main" / main / "decode-policy.json")
    return dict(
        task=TASK_LABELS[task], budget="Q32", mask_threshold=0.85, samples=len(left),
        identical_output_ids=same_ids, identical_text=same_text,
        n33_correct=a["correct"], n164_correct=b["correct"],
        n33_at_cap=a["at_cap"], n164_at_cap=b["at_cap"],
        n33_mean_tokens=round(sum(len(row["output_ids"]) for row in left) / len(left), 2),
        n164_mean_tokens=round(sum(len(row["output_ids"]) for row in right) / len(right), 2),
        verdict_table=table, n33_gpu=document(HERE / "ledgers/n33" / control / "quality-evidence.json")["gpu_uuid"],
        n164_gpu=document(HERE / "ledgers/main" / main / "quality-evidence.json")["gpu_uuid"],
        same_decode_policy={key: policy_a[key] == policy_b[key] for key in policy_a})


def main():
    rows = [compare(*pair) for pair in PAIRS]
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "llada21-threshold-plateau-host-check.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
