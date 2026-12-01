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


def export90(root):
    audit = read(root/"payment-peak.verified.json")
    done = read(root/"complete.json", audit["complete"])
    reg = read(root/"registration.json", done["reg"])
    pairs = read(root/"pairs.json", done["pairs"])
    bills = read(root/"payment-peak.cases.json", audit["cases"])
    if (reg["offer"] != 64 or tuple(reg["reused"]) != IDS
            or reg["new_vote"] != [i for i in range(90) if i not in IDS]
            or [x["index"] for x in pairs] != list(range(90)) or len(bills) != 90):
        raise ValueError("Registration or frozen90 coverage disagreement")
    rows = []
    for i, (p, bill) in enumerate(zip(pairs, bills, strict=True)):
        if i != bill["index"]:
            raise ValueError(f"Wrong payment record at {i}")
        row = {"index": i}
        for arm in ("strict", "vote", "flow"):
            rec, phys = p[arm], bill[arm]
            if ((rec["F"], rec["Q"]) != (phys["F"], phys["Q"])
                    or not 0 < phys["peak"] <= reg["offer"] or type(rec["correct"]) is not bool):
                raise ValueError(f"Inconsistent physical bill at {i}/{arm}")
            row[arm] = {k: rec[k] for k in ("correct", "N", "F", "Q")}
        pay = bill["vote"]["counts"]
        if (pay.get("extra", 0) != pay.get("paid_next_F", 0)
                or pay.get("extra", 0) != p["vote"]["eligible_extra"]
                or pay["all_paid"] != pay["all_writes"]):
            raise ValueError(f"Unreconciled payments at {i}")
        rows.append(row)
    folds = dict(frozen90=range(90), original30=range(30), new60=range(30, 90),
                 reused6=IDS, holdout84=reg["new_vote"])
    for label, ix in folds.items():
        for arm in ("strict", "vote", "flow"):
            actual = aggregate([rows[i][arm] for i in ix])
            if any(not math.isclose(v, done["groups"][label][arm][k], rel_tol=1e-12)
                   for k, v in actual.items() if k != "n"):
                raise ValueError(f"Fold disagreement at {label}/{arm}")
    return dict(offer=64, block_size=32, groups=done["groups"], physical=audit["groups"],
                registration_sha=done["reg"], pairs_sha=done["pairs"], payment_sha=audit["cases"],
                cases=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt_root", type=Path)
    ap.add_argument("--frozen90", action="store_true")
    args = ap.parse_args()
    print(json.dumps((export90 if args.frozen90 else export)(args.receipt_root),
                     indent=2, allow_nan=False))
