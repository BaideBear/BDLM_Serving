import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from tools.mixedq_flowblock_srt import prepare


def main():
    root = Path("/data1/project_data/gx-erqw-20261123")
    runtime = root / "runtime"
    manifests = {"sharegpt": runtime / "sharegpt-serving-v1/input/manifest.json"}
    for name in ("wildchat", "longbench"):
        manifests[name] = runtime / "mixedq-v2-1211/longbench-1024-20261211/input" / f"{name}-1024.json"
    rows = {}
    for model, checkpoint in (
        ("llada", Path("/data1/model/LLaDA2.1-mini")),
        ("sdar", root / "models/SDAR-8B-Chat-b32"),
    ):
        for dataset, corpus in manifests.items():
            args = SimpleNamespace(model=model, checkpoint=checkpoint, corpus=corpus,
                                   batch_size=1, request_count=1024)
            _, _, requests, *_ = prepare(args)
            rows[f"{dataset}:{model}"] = [
                [len(row.input_ids), hashlib.sha256(json.dumps(
                    row.input_ids, separators=(",", ":")).encode()).hexdigest()]
                for row in requests]
    print(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    main()
