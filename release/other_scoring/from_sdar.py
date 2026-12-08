"""Build a score bundle from a completed native or Mixed-Q SDAR run (offline)."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from release.benchmark_queue import measurement_count
from .adapters import load_manifest, prepare_bundle
from .sources import json_bytes


def first_answers(manifest, receipt, rows, decode):
    caliber = receipt["caliber"]
    n = manifest["count"]
    count = measurement_count(n, receipt["batch"])
    if not (receipt["status"] == "complete" and receipt["outputs_exported"]
            and caliber["dataset"] == manifest["task"]
            and caliber["source_samples_sha256"] == manifest["samples_sha256"]
            and receipt["summary"]["measurement"]["completed_requests"] == count
            and len(rows) == count):
        raise ValueError("receipt, workload or formal output count mismatch")
    return align_answers(manifest, rows, decode)


def align_answers(manifest, rows, decode):
    n = manifest["count"]
    answers = []
    for i, row in enumerate(sorted(rows, key=lambda row: row["ordinal"])):
        sample = manifest["samples"][i % n]
        if not (row["phase"] == "measurement" and row["ordinal"] == i
                and row["queue_index"] == i % n and row["task_id"] == sample["task_id"]
                and row["first_pass"] is (i < n)):
            raise ValueError(f"unverified formal output at ordinal {i}")
        if i < n:
            ids = row["output_ids"]
            if not isinstance(ids, list) or not all(type(t) is int and t >= 0 for t in ids):
                raise ValueError(f"invalid token IDs at ordinal {i}")
            answers.append(dict(task_id=sample["task_id"], request_index=i,
                                completion=decode(ids, skip_special_tokens=True)))
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "source-dir", "run", "checkpoint", "destination"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest, args.source_dir)
    receipt_bytes = (args.run / "receipt.json").read_bytes()
    outputs_bytes = (args.run / "outputs.jsonl").read_bytes()
    receipt = json.loads(receipt_bytes)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    answers = first_answers(manifest, receipt, [json.loads(line) for line in
                            outputs_bytes.splitlines()], tokenizer.decode)
    with TemporaryDirectory() as stage:
        first = Path(stage, "first.jsonl")
        first.write_bytes(b"".join(json_bytes(a) + b"\n" for a in answers))
        prepare_bundle(args.manifest, args.source_dir, first, args.destination)
    provenance = dict(arm=receipt["arm"], batch=receipt["batch"], unique=len(answers),
                      receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
                      outputs_sha256=hashlib.sha256(outputs_bytes).hexdigest(),
                      checkpoint=str(args.checkpoint), queue_sha256=receipt["queue_sha256"])
    (args.destination / "inference.json").write_bytes(json_bytes(provenance) + b"\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
