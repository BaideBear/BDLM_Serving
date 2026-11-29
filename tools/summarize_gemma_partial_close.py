"""Read the sealed paired GPU receipts in place; export no generated text or tokens."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unchanged_work_bound(cases, cap):
    # Disregard all row dependencies. This is an upper bound, not a schedule.
    floors = [(r["Q"] + cap - 1) // cap + r["E"] for r in cases]
    assert all(0 < lo <= r["F"] for lo, r in zip(floors, cases))
    return {"min_possible_F": sum(floors),
            "max_possible_macro_TPF": mean(r["N"]/lo for r, lo in zip(cases, floors)),
            "assumptions": "Per-case N, total decoder Q, and generation encoder F unchanged; no decoder call exceeds cap."}


def summarize(run, ibs_path):
    full = json.loads((run / "verified90.json").read_bytes())
    reg = json.loads((run / "registration.json").read_bytes())
    audit = json.loads((run / "close-divergence-audit.json").read_bytes())
    assert audit["source_verified90_sha256"] == digest(run / "verified90.json")
    assert reg["factor_sha256"] == digest(run / "factor.py")
    assert full["registration_sha256"] == digest(run / "registration.json")
    assert full["physical_verified"] and not full["invalid"] and not full["unread_lanes"]
    assert digest(ibs_path) == "122061d3fb2501cd823615967b4abd25e9cf015a0740498444702fb1207246e5"
    ibs = [json.loads(line) for line in ibs_path.read_bytes().splitlines()]
    assert len(ibs) == len(full["pairs"]) == 90 and reg["q"] == 128
    cases = []
    for i, ib in enumerate(ibs):
        r = full["pairs"][str(i)]
        task = reg["rows"][str(i)]
        ref = ib["ibs"]
        assert i == ib["index"] == r["index"] == task["index"]
        assert all(ib[k] == task[k] == ref[k] for k in ("dataset", "seed", "task_id"))
        assert ref["max_decoder_Q"] <= reg["q"] and ref["status"] == "success"
        raw = Path(ref["raw_path"])
        assert digest(raw) == ref["sha256"]
        measured = json.loads(raw.read_bytes())
        assert measured["policy"] == "ibs_cap_128" and measured["events"][0][0] == "encoder"
        calls = measured["events"][1:]
        widths = [w for kind, w in calls if kind == "decoder"]
        assert (len(calls), sum(widths), max(widths), measured["output_tokens"]) == (
            ref["F"], ref["Q"], ref["max_decoder_Q"], ref["N"])
        out = {k: r[k] for k in ("index", "historical_exact", "ids_equal", "sampled_equal",
                                  "encoder_equal", "control", "treatment")}
        out["ibs"] = {k: ref[k] for k in ("correct", "N", "F", "Q")}
        cases.append(out)
    for name, rows in (("all90", cases), ("original30", cases[:30]), ("new60", cases[30:])):
        c = full["cohorts"][name]
        for arm in ("control", "treatment", "ibs"):
            count, n, f, q = (sum(r[arm][k] for r in rows) for k in ("correct", "N", "F", "Q"))
            v = dict(correct=count, N=n, F=f, Q=q, macro_TPF=mean(r[arm]["N"]/r[arm]["F"] for r in rows), TE=n/q)
            if arm == "ibs":
                c[arm] = v
            else:
                assert all(abs(c[arm][k] - x) < 1e-10 for k, x in v.items())
        c["rescued_vs_historical_ibs"] = [r["index"] for r in rows if r["treatment"]["correct"] and not r["ibs"]["correct"]]
        c["lost_vs_historical_ibs"] = [r["index"] for r in rows if not r["treatment"]["correct"] and r["ibs"]["correct"]]
    return dict(model="DiffusionGemma", hard_decoder_q=128, run=run.name,
                hashes={f: digest(run / f) for f in (
                    "registration.json", "verified90.json", "per-case.csv", "verify.py",
                    "factor.py", "close-divergence-audit.json")},
                historical_ibs_ledger_sha256=digest(ibs_path), physical_verified=True,
                exact_gate=full["confirmed"], differences=full["differences"],
                classifications=audit["classifications"], cohorts=full["cohorts"], cases=cases,
                unchanged_work_treatment_bound=unchanged_work_bound([c["treatment"] for c in cases], reg["q"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired_run", type=Path)
    p.add_argument("historical_ibs_ledger", type=Path)
    a = p.parse_args()
    print(json.dumps(summarize(a.paired_run, a.historical_ibs_ledger), separators=(",", ":")))
