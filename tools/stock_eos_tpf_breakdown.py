"""Describe stock-EOS agreement gains from verified GPU receipts; no model replay."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

from agreement_fixed90_comparison import SIX, cohorts, decompose, paired_intervals, require


def read(path):
    return json.loads(path.read_bytes())


def run(root, audit_path):
    audit = read(audit_path)
    formal = audit["n"] == 90
    require(formal or audit["n"] == 6, "expected the full cohort or frozen pilot")
    sources = ([(root / "shards" / key if (root / "shards" / key).is_dir() else root.parent / key,
                 value["receipt_sha256"]) for key, value in audit["sources"].items()] if formal
               else [(root, audit["sha256"])])
    rows, names = {}, []
    for folder, hashes in sources:
        for name, fingerprint in hashes.items():
            if not name.startswith("receipts/case-"):
                continue
            raw = (folder / name).read_bytes()
            require(sha256(raw).hexdigest() == fingerprint, (folder, name, "changed"))
            case = json.loads(raw)
            i = case["index"]
            require(i not in rows and name == f"receipts/case-{i:02}.json", (i, name))
            names.append(dict(index=i, dataset=case["dataset"]))
            rows[i] = {}
            for arm in ("stock", "apply"):
                item = case["arms"][arm]
                bill = item["bill"]
                require(bill["F"] == bill["D"] + bill["E"] and bill["peak_decoder_Q"] == audit["q"],
                        (i, arm, "budget or bill"))
                rows[i][arm] = dict(N=item["N"], F=bill["F"], Q=bill["Q"], correct=item["correct"])
    require(set(rows) == (set(range(90)) if formal else SIX), "wrong cases")
    if formal:
        group_results = {k: {key: vals[key] for key in ("d_tpf_from_N", "d_tpf_from_F",
                                                         "F_less", "F_equal", "F_more")}
                         for k, vals in cohorts(rows).items()}
    else:
        pieces = [decompose(v["stock"], v["apply"]) for v in rows.values()]
        changes = [v["apply"]["F"] - v["stock"]["F"] for v in rows.values()]
        group_results = {"screen6": dict(d_tpf_from_N=mean(x for x, _ in pieces),
                                         d_tpf_from_F=mean(y for _, y in pieces),
                                         F_less=sum(d < 0 for d in changes), F_equal=changes.count(0),
                                         F_more=sum(d > 0 for d in changes))}
    ref = audit["cohorts"]["all90"] if formal else audit["metrics"]
    whole = group_results["frozen90" if formal else "screen6"]
    require(isclose(whole["d_tpf_from_N"] + whole["d_tpf_from_F"],
                    ref["apply"]["macro_tpf"] - ref["stock"]["macro_tpf"], abs_tol=1e-10),
            "does not reproduce verified macro TPF")
    out = dict(q=audit["q"], n=audit["n"], audit_sha256=sha256(audit_path.read_bytes()).hexdigest(),
               groups=group_results)
    if formal:
        out["paired_intervals"] = paired_intervals(rows, sorted(names, key=lambda d: d["index"]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path, help="cluster merge90-verified.json or verified-six.json")
    args = p.parse_args()
    print(json.dumps(run(args.audit.parent, args.audit), indent=2))
