"""Decompose the sealed sparse Gemma decoder bill, without re-running a model."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def bill(events, r):
    counts = Counter()
    for e in events:
        route = e["route"]
        if e["sampled_absolute"]:
            role = "sample"
            assert route == "sparse"
        elif route == "verify":
            role = "verify_only"
        elif route in ("verify_paid", "verify_paid_prefix"):
            role = "joint_verify_writeback"
        elif route == "drain":
            role = "writeback_only"
        else:
            raise ValueError(f"Unrecognised event {route}")
        assert e["decoder_F"] == 1
        counts[role] += 1
        counts["encoder"] += e["encoder_F"]
    f, n = r["F"], r["N"]
    assert sum(counts.values()) == f and len(events) == r["decoder_F"] and counts["sample"] > 0
    assert counts["encoder"] == r["encoder_F"]
    v, j, d = (counts[k] for k in ("verify_only", "joint_verify_writeback", "writeback_only"))
    return counts, {"actual": n/f, "free_verify_only": n/(f-v), "free_all_verify": n/(f-v-j),
                    "free_writeback_only": n/(f-d), "free_all_non_sampling_decoder": n/(f-v-j-d)}


def report(root):
    summary = root/"summary.json"
    seal = json.loads(summary.read_bytes())
    if not (seal["pass"] and seal["accepted"] == 270):
        raise ValueError("Unsealed or partial result")
    groups = {}
    for q in (32, 64, 128):
        counts = Counter()
        tpf = []
        for i in range(90):
            r = seal["receipts"][f"{i}/{q}"]
            p = root/r["source"]
            raw = p.read_bytes()
            assert sha256(raw).hexdigest() == p.stem.split("-")[-1]
            x = json.loads(gzip.decompress(raw))
            assert (x["kind"], x["q"], x["index"], x["registration"]) == ("case", q, i, seal["registration"])
            c, t = bill(x["trace"]["steps"], r)
            counts.update(c)
            tpf.append(t)
        stats = seal["arms"][str(q)]["all"]
        averages = {k:mean(t[k] for t in tpf) for k in tpf[0]}
        assert sum(counts.values()) == stats["F"] and abs(averages["actual"]-stats["macro_TPF"]) < 1e-12
        groups[str(q)] = {"cases":90, "forwards":dict(counts), "macro_TPF":averages}
    return dict(scope="Fixed recorded outputs and trace only. Zero costs are hypothetical; no quality or deployability claim.",
                source=root.name, source_sha256=sha256(summary.read_bytes()).hexdigest(), tiers=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(report(p.parse_args().root), indent=2))
