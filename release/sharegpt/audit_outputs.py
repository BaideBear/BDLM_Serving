"""Audit finished ShareGPT output coverage without publishing request content."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


MODELS = ("llada", "sdar")
BATCHES = (16, 32, 64, 128, 256)
ARMS = ("native", "mixedq")
CAP = 512
COUNT = 1024
STOP = {"stop": "eos", "eos": "eos", "length": "cap",
        "max_new_tokens": "cap", "cap": "cap"}


def read_manifest(path, selection):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != selection["manifest_sha256"]:
        raise ValueError("Manifest does not match the published selection")
    data = json.loads(blob)
    samples = data["samples"]
    if (data["schema"], data["task"], data["max_new_tokens"], data["count"], len(samples)) != (
            "sharegpt-serving-workload/v1", "sharegpt", CAP, COUNT, COUNT):
        raise ValueError("Manifest has the wrong workload or size")
    if [sample["task_id"] for sample in samples] != [
            f"sharegpt/{i}" for i in selection["source_indexes"]]:
        raise ValueError("Manifest does not match the published source order")
    if len({sample["task_id"] for sample in samples}) != COUNT or len({
            sample["prompt"] for sample in samples}) != COUNT:
        raise ValueError("Manifest contains repeated requests or prompts")
    return samples


def audit_rows(path, expected, cap=CAP):
    stops = Counter()
    request_ids = set()
    lengths = []
    measurement_digest = sha256()
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            where = f"{path}:{i + 1}"
            row = json.loads(line)
            if i >= len(expected):
                raise ValueError(f"Extra output row at {where}")
            if (row["phase"], row["ordinal"], row["queue_index"], row["first_pass"],
                    row["task_id"], row["seed"]) != (
                    "measurement", i, i, True, expected[i]["task_id"], expected[i]["seed"]):
                raise ValueError(f"Output does not match the measurement queue at {where}")
            rid = row["rid"]
            if not rid or rid in request_ids:
                raise ValueError(f"Repeated or missing request ID at {where}")
            request_ids.add(rid)
            ids = row["output_ids"]
            if (row.get("max_new_tokens", cap) != cap or not isinstance(ids, list)
                    or len(ids) > cap or any(type(token) is not int or token < 0 for token in ids)):
                raise ValueError(f"Invalid or over-cap token output at {where}")
            stop = STOP.get(row.get("stop", row.get("finish_reason")))
            if stop is None:
                raise ValueError(f"Unknown termination reason at {where}")
            if stop == "cap" and len(ids) != cap:
                raise ValueError(f"Cap termination has the wrong token count at {where}")
            identity = [row[key] for key in (
                "ordinal", "queue_index", "task_id", "seed", "first_pass"
            )]
            measurement_digest.update(
                (json.dumps([*identity, cap], separators=(",", ":")) + "\n").encode()
            )
            stops[stop] += 1
            lengths.append(len(ids))
    if len(lengths) != len(expected):
        raise ValueError(f"Incomplete output coverage: {path}")
    return {
        "measured_requests": len(lengths),
        "termination": {key: stops[key] for key in ("eos", "cap")},
        "mean_output_ids": sum(lengths) / len(lengths),
        "empty_outputs": lengths.count(0),
        "measurement_output_identity_sha256": measurement_digest.hexdigest(),
    }


def output_path(pair, model, bs, arm):
    point = pair / arm
    if model == "sdar":
        return point / f"bs{bs}" / "sdar-gsm" / "outputs.jsonl"
    if arm == "native":
        return point / f"bs{bs}" / "native-gsm" / "outputs.jsonl"
    return point / f"b{bs}" / f"n{bs}" / "outputs.jsonl"


def audit(root, samples, allow_incomplete=False):
    rows, missing = [], []
    for model in MODELS:
        for bs in BATCHES:
            directory = root / model / f"bs{bs}"
            receipt = directory / "pair.json"
            if not receipt.is_file():
                missing.append({"model": model, "batch": bs})
                continue
            pair = json.loads(receipt.read_bytes())
            if (pair["model"], pair["batch"]) != (model, bs):
                raise ValueError(f"Invalid pair identity: {receipt}")
            # The full queue includes warmup, whose count may vary across BS.
            queue_hash = pair["native"]["queue_sha256"]
            if not queue_hash or queue_hash != pair["mixedq"]["queue_sha256"]:
                raise ValueError(f"Paired queue fingerprints differ: {receipt}")
            for arm in ARMS:
                rows.append(dict(model=model, batch=bs, arm=arm,
                                 **audit_rows(output_path(directory, model, bs, arm), samples)))
    if missing and not allow_incomplete:
        raise ValueError(f"{len(missing)} unverified pairs: {missing}")
    return rows, missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="directory containing llada/ and sdar/")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    selection = json.loads(args.selection.read_bytes())
    samples = read_manifest(args.manifest, selection)
    rows, missing = audit(args.run_root, samples, args.allow_incomplete)
    print(json.dumps(dict(schema="sharegpt-output-audit/v1",
                          manifest_sha256=selection["manifest_sha256"],
                          runs=rows, unverified=missing), indent=2))
