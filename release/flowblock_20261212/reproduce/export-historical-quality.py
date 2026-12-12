"""Find all 80 December 8 runs and stream task-aligned first-pass token IDs."""

from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile


ROOT = Path("/data1/project_data/gx-erqw-20261123/runtime")
MANIFESTS = ROOT / "mixedq-v2-1211/flowblock-w2-20261211/quality-inputs"
BATCHES = (16, 32, 64, 128, 256)


def run_path(arm, model, dataset, batch):
    bs = f"bs{batch}"
    if model == "llada":
        if arm == "native":
            path = ("gsm8k-llada-native-6OF3s8e7/native" if dataset == "gsm8k"
                    else f"other-eval-llada-T60sGQ3P/{dataset}-native")
            return ROOT / path / bs / "native-gsm"
        if dataset == "gsm8k":
            path = f"gsm8k-llada-edge-X74yLVuC/qualified-{bs}"
        elif dataset == "mbpp" and batch == 256:
            path = f"realbench-llada-mbpp-sealed-XH6BAY4x/mbpp-{bs}"
        else:
            path = f"other-eval-llada-T60sGQ3P/{dataset}-mixedq/{bs}"
        return ROOT / path / f"b{batch}/n{batch}"

    if dataset == "gsm8k":
        if arm == "native":
            name = "gsm8k-sdar-r2-ikjKfMjb" if batch < 128 else "gsm8k-sdar-native-ws2g-GNqXhEbA"
            path = f"{name}/native/{bs}"
        elif batch < 128:
            path = f"gsm8k-sdar-greedy-mDF5kBp7/mixedq/{bs}"
        else:
            branch = "bs128/bs128" if batch == 128 else "bs256"
            path = f"gsm8k-sdar-lastlogits-HCqEM6/{branch}"
    elif dataset == "mbpp" and batch == 256:
        path = f"realbench-sdar-mbpp-bs256-6lKbvxbP/{arm}/{bs}"
    elif (dataset == "mbpp" and batch == 128) or (dataset == "ifeval" and arm == "mixedq" and batch >= 64):
        path = f"realbench-missing-LxikE4QS/{dataset}-{arm}-{bs}/{bs}"
    else:
        path = f"other-eval-sdar-LIk9JJFs/{dataset}-{arm}/{bs}"
    return ROOT / path / "sdar-gsm"


def add(archive, name, contents):
    entry = tarfile.TarInfo(name)
    entry.size = len(contents)
    entry.mode = 0o600
    archive.addfile(entry, io.BytesIO(contents))


def records():
    for dataset in ("gsm8k", "humaneval", "mbpp", "ifeval"):
        manifest = (MANIFESTS / f"{dataset}.json").read_bytes()
        spec = json.loads(manifest)
        task_ids = [row["task_id"] for row in spec["samples"]]
        assert len(task_ids) == len(set(task_ids)), dataset
        for model in ("llada", "sdar"):
            for arm in ("native", "mixedq"):
                for batch in BATCHES:
                    tag = f"historical-{arm}-{model}-{dataset}-bs{batch}"
                    run = run_path(arm, model, dataset, batch)
                    receipt = json.loads((run / ("summary.json" if model == "llada" else "receipt.json")).read_bytes())
                    assert receipt["status"] == "complete", tag
                    if model == "llada" and arm == "mixedq":
                        bound = receipt["_llada_gsm_audit"]
                    elif model == "llada":
                        bound = receipt
                    else:
                        bound = receipt["caliber"]
                    sample_hash = bound.get("source_samples_sha256") or bound["manifest_samples_sha256"]
                    assert sample_hash == spec["samples_sha256"], tag
                    source = run / "outputs.jsonl"
                    raw = source.read_bytes()
                    measured = [json.loads(line) for line in raw.splitlines()]
                    first = sorted((row for row in measured if row["phase"] == "measurement" and row["first_pass"]),
                                   key=lambda row: row["ordinal"])
                    assert [row["task_id"] for row in first] == task_ids, tag
                    assert [row["ordinal"] for row in first] == list(range(len(task_ids))), tag
                    assert all(isinstance(row["output_ids"], list) for row in first), tag
                    data = b"".join(
                        (json.dumps({"task_id": row["task_id"], "output_ids": row["output_ids"]},
                                    separators=(",", ":")) + "\n").encode()
                        for row in first
                    )
                    yield tag, data, dict(model=model, arm=arm, dataset=dataset, batch=batch,
                                          measured_requests=sum(row["phase"] == "measurement" for row in measured),
                                          scored_requests=len(task_ids), manifest_sha256=sha256(manifest).hexdigest(),
                                          measurement_outputs_sha256=sha256(raw).hexdigest(),
                                          first_pass_outputs_sha256=sha256(data).hexdigest(), source=str(source))


if __name__ == "__main__":
    witness = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for tag, data, receipt in records():
            add(archive, f"{tag}.jsonl", data)
            witness[tag] = receipt
        assert len(witness) == 80
        add(archive, "receipts.json", json.dumps(witness, sort_keys=True).encode() + b"\n")
