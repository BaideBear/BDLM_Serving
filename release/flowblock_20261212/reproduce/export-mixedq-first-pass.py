"""Stream the first measured continuation for each frozen task on n164."""

from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile


base = Path(sys.argv[1])
inputs = base.parent / "flowblock-w2-20261211/quality-inputs"
datasets = {"gsm8k": 1319, "humaneval": 164, "mbpp": 500, "ifeval": 541}
models = {"llada": "fifo/outputs.jsonl", "sdar": "sdar-gsm/outputs.jsonl"}
batches = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def add(archive, name, contents):
    entry = tarfile.TarInfo(name)
    entry.size = len(contents)
    entry.mode = 0o600
    archive.addfile(entry, io.BytesIO(contents))


witness = {}
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
    for dataset, count in datasets.items():
        manifest = (inputs / f"{dataset}.json").read_bytes()
        manifest_hash = sha256(manifest).hexdigest()
        task_ids = [row["task_id"] for row in json.loads(manifest)["samples"]]
        assert len(task_ids) == len(set(task_ids)) == count, dataset
        for model, relative in models.items():
            for batch in batches:
                tag = f"mixedq-{model}-{dataset}-bs{batch}"
                run = base / "quality-speed" / tag
                assert run.with_suffix(".exit").read_text().strip() == "0", tag
                assert (run / "manifest.sha256").read_text().split()[0] == manifest_hash, tag
                raw = (run / relative).read_bytes()
                measured = [json.loads(line) for line in raw.splitlines()]
                measured_count = count if batch < 16 else max(count, 512)
                # LLaDA's finite-queue export already contains only the first pass.
                assert len(measured) == (count if model == "llada" else measured_count), tag
                assert all(row.get("phase", "measurement") == "measurement" for row in measured), tag
                first_pass = [row for row in measured if row["first_pass"] is True]
                first_pass.sort(key=lambda row: row["ordinal"])
                assert [row["task_id"] for row in first_pass] == task_ids, tag
                assert [row["ordinal"] for row in first_pass] == list(range(count)), tag
                # Trim metadata only. Pass the original delivered token IDs to the frozen scorer.
                data = b"".join(
                    (json.dumps({"task_id": row["task_id"], "output_ids": row["output_ids"]},
                                separators=(",", ":")) + "\n").encode()
                    for row in first_pass
                )
                add(archive, f"{tag}.jsonl", data)
                witness[tag] = dict(model=model, dataset=dataset, batch=batch,
                                    measured_requests=measured_count, scored_requests=count,
                                    manifest_sha256=manifest_hash,
                                    measurement_outputs_sha256=sha256(raw).hexdigest(),
                                    first_pass_outputs_sha256=sha256(data).hexdigest())
    add(archive, "receipts.json", json.dumps(witness, sort_keys=True).encode() + b"\n")
