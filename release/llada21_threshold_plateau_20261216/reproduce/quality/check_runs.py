import argparse
import json
from collections import Counter
from protocol import HERE, checked_manifest, digest, jsonlines


def inspect_run(path, config):
    receipt = json.loads((path / "quality-evidence.json").read_text())
    assert receipt["cap"] == 2048 and not receipt["smoke"], path
    for field, key in (("model","run_profile"), ("method","runner"), ("budget","budget"), ("batch","batch")):
        assert receipt[field] == config[key], (path, field)
    manifest = checked_manifest(HERE / "manifests" / (config["dataset"] + ".json"), receipt["manifest_sha256"])
    answers = path / "first-pass.jsonl"
    assert digest(answers) == receipt["outputs_sha256"], path
    rows = jsonlines(answers)
    assert [r["task_id"] for r in rows] == [r["task_id"] for r in manifest["samples"]], path
    assert len(rows) == receipt["count"] == manifest["count"], path
    lengths = [len(r["output_ids"]) for r in rows]
    assert max(lengths) <= 2048 and all(r["first_pass"] for r in rows), path
    for r, length in zip(rows, lengths):
        if r["stop"] in ("cap","length","max_new_tokens"):
            assert length == 2048, (path, r["task_id"], length)
    stops = Counter(str(r["stop"]) for r in rows)
    return dict(count=len(rows), maximum=max(lengths), over512=sum(n>512 for n in lengths),
                capped=lengths.count(2048), empty=sum(not r["text"].strip() for r in rows),
                stops=stops, sha=receipt["outputs_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()
    cache = HERE / "validated.json"
    previous = json.loads(cache.read_bytes()) if args.incremental and cache.exists() else {}
    configs = {r["case"]:r for r in json.loads((HERE / "matrix.json").read_text())}
    runs = {}
    for file in (HERE / "ledgers").glob("*/*/quality-evidence.json"):
        case = file.parent.name
        assert case not in runs, case
        fingerprints = [digest(p) for p in (file, HERE / "matrix.json", HERE / "protocol.py",
                         HERE / "check_runs.py", HERE / "manifests" / (configs[case]["dataset"] + ".json"))]
        saved = previous.get(case, {})
        if saved.get("inputs") == fingerprints and saved["sha"] == digest(file.parent / "first-pass.jsonl"):
            runs[case] = saved
            continue
        runs[case] = inspect_run(file.parent, configs[case])
        runs[case]["inputs"] = fingerprints
        print(case, runs[case]["maximum"], runs[case]["over512"], runs[case]["capped"])
    print(len(runs), "/", len(configs))
    (HERE / "validated.json").write_text(json.dumps(runs, indent=2))
