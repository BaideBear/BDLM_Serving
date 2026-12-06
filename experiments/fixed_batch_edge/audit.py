"""Read compact aggregate receipts on the cluster, never copy raw queue data."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

BATCHES = (16, 32, 64, 128, 256)
ARMS = ("control", "include-zero")


def audit(root, tag):
    rows = []
    fingerprints = set()
    for n in BATCHES:
        for arm in ARMS:
            for lane in sorted(root.glob(f"{tag}-{arm}-n{n}-h*")):
                if not (lane / "exit").exists():
                    continue
                code = (lane / "exit").read_text().strip()
                if code != "0":
                    raise RuntimeError(f"{lane.name}: exit {code}")
                d = lane / f"b{n}/n{n}/1-tuned_decoder_moe"
                s = json.loads((d / "summary.json").read_text())
                rr = [json.loads(line) for line in (d / "rounds.jsonl").open()]
                assert s["status"] == "complete" and s["request_count"] == 2048
                assert len(rr) == s["decoder_F"] and sum(r["actual_Q"] for r in rr) == s["actual_Q"]
                assert sum(r["M2T"] for r in rr) == s["M2T"]
                fingerprints.add(s["queue_sha256"])
                full = [r for r in rr if r["n_actual"] == n]
                counts = Counter(r["fallback"] or "none" for r in rr)
                for r in rr:
                    h = r["hr"]
                    assert h["arm"].replace("_", "-") == arm
                    assert h.get("actual_q", h["base_q"]) == r["actual_Q"]
                    assert not h["changed"] or (arm == "include-zero" and h["upper_fraction"] <= .100000001)
                    assert 0 <= r["closed_heads"] <= r["n_actual"]
                rows.append(dict(n=n, arm=arm, gpu=lane.name.split("-")[-1], waves=len(rr),
                    tpf=round(s["tpf"],2), tps=round(s["committed_tps"],2), qpf=round(s["actual_Q"]/len(rr),1),
                    fallback=counts, full_waves=len(full),
                    full_fallback=sum(bool(r["fallback"]) for r in full),
                    full_min_fallback=sum(r["fallback"]=="no_supported_runtime_use_minimum_legal_rows" for r in full),
                    chosen_clock=Counter(r["chosen_clock"] or "none" for r in rr),
                    full_close_any=sum(r["closed_heads"]>0 for r in full),
                    full_close_all=sum(r["closed_heads"]==n for r in full),
                    full_close_per_wave=sum(r["closed_heads"] for r in full)/len(full),
                    full_close_median=median(r["closed_heads"] for r in full),
                    full_m2t=sum(r["M2T"]>0 for r in full),
                    upgrades=sum(bool(r["hr"]["changed"]) for r in rr)))
    assert len(fingerprints) <= 1
    return dict(completed=len(rows), queue=sorted(fingerprints), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--tag", default="fixed-batch-edge-r2")
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.tag), indent=2))
