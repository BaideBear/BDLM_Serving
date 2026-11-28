"""Export the same six Q64 cases for strict, successor confirmation, and Flow W2."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


IDS = (7, 13, 25, 33, 55, 71)


def read(path, digest=None):
    buf = path.read_bytes()
    if digest is not None and hashlib.sha256(buf).hexdigest() != digest:
        raise ValueError(f"Receipt changed: {path.name}")
    return json.loads(buf)


def aggregate(rows):
    n, f, q = (sum(row[k] for row in rows) for k in ("N", "F", "Q"))
    return dict(n=len(rows), correct=sum(row["correct"] for row in rows),
                N=n, F=f, Q=q, macro_TPF=mean(row["N"]/row["F"] for row in rows),
                TE=n/q)


def export(root):
    end = read(root/"complete.json")
    reg = read(root/"registration.json", end["reg_sha"])
    by_id = {r["index"]: r for r in read(root/"phase.cases.json", reg["files"]["phase.cases.json"])}
    if tuple(reg["cases"]) != IDS or tuple(end["cases"]) != IDS or reg["offer"] != 64:
        raise ValueError("Not the registered Q64 screen")
    rows = []
    for ix in IDS:
        pair = read(root/f"pair-{ix:02}.json", end["pairs"][str(ix)])
        if pair["index"] != ix:
            raise ValueError(f"Wrong pair at {ix}")
        out = dict(index=ix)
        for arm in ("strict", "vote", "flow"):
            parent = by_id[ix]["strict"]
            src = by_id[ix]["flow"] if arm == "flow" else pair[arm]
            out[arm] = {k: src[k] for k in ("correct", "N", "F", "Q")}
            if arm == "strict" and any(parent[k] != src[k] for k in out[arm]):
                raise ValueError(f"Strict replay disagreement at {ix}")
            if arm != "flow":
                out[arm]["raw_sha"] = src["raw_sha"]
        out["flow"]["raw_sha"] = by_id[ix]["flow_raw_sha"]
        rows.append(out)
    summary = {k: aggregate([r[k] for r in rows]) for k in ("strict", "vote", "flow")}
    for arm, values in end["groups"].items():
        for k in ("N", "F", "Q", "macro_TPF", "TE", "correct"):
            if not math.isclose(values[k], summary[arm][k], rel_tol=1e-12):
                raise ValueError(f"Inconsistent {arm}/{k}")
    return dict(offer=64, block_size=32, indices=IDS, registration_sha=end["reg_sha"],
                rule=reg["rule"], gate=end["gate"], summary=summary, cases=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt_root", type=Path)
    print(json.dumps(export(ap.parse_args().receipt_root), indent=2, allow_nan=False))
