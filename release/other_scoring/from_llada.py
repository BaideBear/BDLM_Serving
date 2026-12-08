"""Offline conversion from either completed LLaDA arm to the pinned scorer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from release.benchmark_queue import measurement_count
from .adapters import load_manifest, prepare_bundle
from .from_sdar import align_answers
from .sources import json_bytes


def convert(manifest_path, sources, run, destination, tokenizer):
    manifest = load_manifest(manifest_path, sources)
    summary_raw = (run / "summary.json").read_bytes()
    raw = (run / "outputs.jsonl").read_bytes()
    summary = json.loads(summary_raw)
    audit = summary.get("_llada_gsm_audit", summary)
    arm = audit["arm"]
    if arm == "mixedq_edge_r2_include_zero":
        export = audit["output_export"]
        if not (audit["headroom_percent"] == 10 and export["written_after_stop_clock"]
                and export["written"] and export["first_pass_rows"] == manifest["count"]):
            raise ValueError("not a verified Mixed-Q first-pass export")
        arm = "mixedq"
    elif arm != "native" or json.loads((run / "receipt.json").read_bytes())["status"] != "complete":
        raise ValueError("not a completed native run")
    rows = [json.loads(s) for s in raw.splitlines()]
    batch = audit["batch"]
    if not (summary["status"] == "complete" and audit["unique_count"] == manifest["count"]
            and audit["manifest_samples_sha256"] == manifest["samples_sha256"]
            and len(rows) == audit["measurement_count"] == measurement_count(manifest["count"], batch)):
        raise ValueError("wrong test set or measurement queue")
    answers = align_answers(manifest, rows, tokenizer.decode)
    with TemporaryDirectory() as tmp:
        first = Path(tmp, "first.jsonl")
        first.write_bytes(b"".join(json_bytes(a) + b"\n" for a in answers))
        prepare_bundle(manifest_path, sources, first, destination)
    record = dict(arm=arm, batch=batch, unique=len(answers), model="llada21-mini",
                  queue_sha256=audit["queue_sha256"], outputs_sha256=sha256(raw).hexdigest(),
                  summary_sha256=sha256(summary_raw).hexdigest())
    (destination / "inference.json").write_bytes(json_bytes(record) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "sources", "checkpoint", "run", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
    convert(a.manifest, a.sources, a.run, a.destination, tok)


if __name__ == "__main__":
    main()
