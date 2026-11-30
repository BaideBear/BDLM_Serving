"""Attribute the measured same-H0 Gemma Q128 endpoint gap; no model is loaded."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


BASE = Path("/data1/project_data/gx-erqw-20261123")
PAIRS = BASE / "results/gemma-h0-ibs-q128-audit.930J78bw/gemma_h0_ibs_q128_compact.json"
CAND = BASE / "results/gemma-combined-sparse-h0.q128.oWm7WLQl/H0/Q128"
IBS = BASE / "runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1"
PIN = "eb97dee24b774788417b091059e1c8f3a5f988dccd7e773c2cbac6487137e4c1"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read_sealed(path, digest):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, f"receipt mismatch: {path}")
    return json.loads(raw)


def decompose(a, b):
    """Symmetric, additive accounting for a minus b; no causal attribution."""
    for arm in (a, b):
        check(arm["N"] >= 0 and arm["decoder_F"] > 0 and arm["encoder_F"] >= 0
              and arm["F"] == arm["decoder_F"] + arm["encoder_F"], "bad forward bill")
    fa, fb = a["F"], b["F"]
    length = (a["N"]-b["N"]) * (Fraction(1, fa)+Fraction(1, fb)) / 2
    rate = -Fraction(a["N"]+b["N"], 2*fa*fb)
    parts = dict(length=length, decoder=rate*(a["decoder_F"]-b["decoder_F"]),
                 encoder=rate*(a["encoder_F"]-b["encoder_F"]))
    delta = Fraction(a["N"], fa)-Fraction(b["N"], fb)
    check(sum(parts.values()) == delta, "TPF terms do not reconcile")
    return {**parts, "total": delta}


def same_ids(c, b):
    # Candidate's published digest covers all returned token IDs, including EOS.
    digest = sha256(json.dumps(b["output_ids"], separators=(",", ":")).encode()).hexdigest()
    same = digest == c["output_sha256"]
    if same:
        check(c["output_length"] == len(b["output_ids"]), "equal hash with unequal length")
    return same


def summarize(rows):
    if not rows:
        return {"cases": 0}
    costs, sums, signs = Counter(), Counter(), Counter()
    for p in rows:
        a, b = p["candidate"], p["ibs"]
        costs.update(decompose(a, b))
        movement = a["N"]*b["F"]-b["N"]*a["F"]
        signs["up" if movement > 0 else "down" if movement < 0 else "equal"] += 1
        for k in ("F", "N", "decoder_F", "encoder_F", "decoder_Q"):
            sums[k] += a[k]-b[k]
    return dict(cases=len(rows), macro_delta={k:float(v/len(rows)) for k,v in costs.items()},
                counts_delta=dict(sums), tpf={k:signs[k] for k in ("up","equal","down")},
                more_forwards=sum(p["candidate"]["F"] > p["ibs"]["F"] for p in rows),
                gains=sum(p["quality"] == "gain" for p in rows),
                losses=sum(p["quality"] == "loss" for p in rows))


def run(pairs, cand, ibs):
    seal = read_sealed(pairs, PIN)
    rows = seal["pairs"]
    check(seal["q"] == 128 and [p["index"] for p in rows] == list(range(90)), "wrong panel")
    for i, p in enumerate(rows):
        a = read_sealed(cand/f"{i:02d}.json", p["candidate_receipt_sha256"])
        b = read_sealed(ibs/f"{i:02d}-ibs_cap_128.json", p["ibs_receipt_sha256"])
        check(all(a[k] == p[k] == b[k] for k in ("index", "task_id", "seed"))
              and all(a[k] == p["candidate"][k] for k in ("correct","N","F","encoder_F","decoder_F"))
              and a["q"] == 128 and b["policy"] == "ibs_cap_128", "case mismatch")
        p["exact"] = same_ids(a,b)
        check(not p["exact"] or (p["candidate"]["N"] == p["ibs"]["N"]
              and p["quality"].startswith("both_")), "same IDs but different length or grade")
    groups = dict(all90=rows, original30=rows[:30], new60=rows[30:],
                  identical_ids=[p for p in rows if p["exact"]],
                  same_N_other_ids=[p for p in rows if not p["exact"] and p["candidate"]["N"] == p["ibs"]["N"]],
                  unequal_N=[p for p in rows if p["candidate"]["N"] != p["ibs"]["N"]])
    groups.update({k:[p for p in rows if p["dataset"] == k] for k in sorted({p["dataset"] for p in rows})})
    return dict(protocol="gemma-q128-same-h0-tpf-gap-v1", pairs_sha256=PIN, direction="fixed minus IBS",
                groups={k:summarize(v) for k,v in groups.items()},
                identical_ids_indices=[p["index"] for p in groups["identical_ids"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--candidate", type=Path, default=CAND)
    parser.add_argument("--ibs", type=Path, default=IBS)
    args = parser.parse_args()
    print(json.dumps(run(args.pairs, args.candidate, args.ibs), indent=2, sort_keys=True))
