"""Summarize live experiment receipts without exporting model outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from datetime import datetime, timezone
import time


def lines(path):
    if path.exists():
        with path.open() as src:
            for line in src:
                if line.endswith("\n"):
                    yield json.loads(line)


def collect(root):
    completed, counts, lanes = {}, Counter(), {}
    for lane in ("H0", "H4"):
        rows = list(lines(root / lane / "worker.ndjson"))
        keys = {(r["i"], r["q"], r["p"]) for r in rows}
        if len(rows) != len(keys):
            raise ValueError(f"duplicate H receipt on {lane}")
        counts.update({"LLaDA": len(rows)})
        lanes[lane] = len(rows)
    for lane in ("A1", "A3"):
        accepted = set()
        for att in sorted(root.glob("gemma*")):
            for r in lines(att / lane / "progress.jsonl"):
                if r["kind"] != "case":
                    continue
                key = (r["i"], r["q"], *r["p"])
                assert r["close"] is False and len(r["projections"]) == r["decoder_F"]
                assert sum(map(len,r["projections"])) == r["decoder_Q"]
                assert r["F"] == r["encoder_F"] + r["decoder_F"]
                if key in accepted:
                    raise ValueError(f"duplicate Gemma receipt {lane} {key}")
                accepted.add(key)
        completed[lane] = sorted(accepted)
        lanes[lane] = len(accepted)
        counts.update({"Gemma": len(accepted)})
    return completed, dict(lanes=lanes, receipt_counts=counts)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--watch",action="store_true",help="Record compact liveness snapshots until this grid completes")
    a=p.parse_args()
    if not a.watch:
        resume,status=collect(a.root)
        print(json.dumps(resume if a.resume else status,sort_keys=True))
    else:
        if a.resume:
            p.error("--watch and --resume are mutually exclusive")
        previous = None
        while True:
            _,status=collect(a.root)
            counts=status["receipt_counts"]
            exits={str(x.relative_to(a.root)):x.read_text().strip() for x in a.root.glob("gemma*/A*/exit")}
            print(json.dumps(dict(**status,ts=datetime.now(timezone.utc).isoformat(),
                                  no_new_receipts=previous==dict(counts),exits=exits)),flush=True)
            if counts["LLaDA"]==1080 and counts["Gemma"]==720:
                break
            previous=dict(counts)
            time.sleep(1200)
