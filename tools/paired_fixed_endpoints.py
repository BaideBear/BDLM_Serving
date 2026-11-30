"""Pair sealed fixed-budget endpoints; run on the cluster, export counts only."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(root, expected):
    raw = (root / "complete.json").read_bytes()
    require(sha256(raw).hexdigest() == expected, "not the published completion receipt")
    end = json.loads(raw)
    require(end["formal"] is True and end["schema"] == "gemma-combined-h4-complete-v1"
            and len(set(end["cases"])) == len(end["cases"]) == 90, "not a sealed H4 90-case run")
    rows = []
    for i, digest in enumerate(end["cases"]):
        data = (root / f"{i:02d}.json").read_bytes()
        require(sha256(data).hexdigest() == digest, f"case {i} not in receipt")
        pair = json.loads(data)
        r = pair["combined"]
        require(pair["compare"]["ok"] and pair["index"] == r["index"] == i and r["q"] == end["q"]
                and type(r["correct"]) is bool and r["F"] == r["decoder_F"] + r["encoder_F"]
                and r["F"] > 0 and r["N"] >= 0 and r["decoder_Q"] > 0, "case identity or bill")
        rows.append(r)
    return end, rows


def compare(rows):
    gains, losses, identical = [], [], 0
    deltas = []
    for a,b in rows:
        keys = ("index", "task_id", "seed", "input_sha256", "dataset")
        require(all(a[k] == b[k] for k in keys), "not the same request")
        if a["correct"] != b["correct"]:
            (gains if b["correct"] else losses).append(a["index"])
        identical += a["output_ids_sha256"] == b["output_ids_sha256"]
        deltas.append(Fraction(b["N"],b["F"]) - Fraction(a["N"],a["F"]))
    def total(arm):
        return {k:sum(pair[arm][k] for pair in rows) for k in ("N","F","decoder_Q","encoder_F","correct")}
    return dict(n=len(rows), gained=gains, lost=losses, identical_output_count=identical,
                TPF_up=sum(x > 0 for x in deltas), TPF_equal=deltas.count(0), TPF_down=sum(x < 0 for x in deltas),
                macro_TPF_change=float(sum(deltas)/len(rows)), lower_totals=total(0), upper_totals=total(1))


def small_pairs(raw, expected):
    require(sha256(raw).hexdigest() == expected, "wrong small-tier receipt")
    seal = json.loads(raw)
    require(seal["protocol"] == "llada-fixed-small-eos-release90-v1" and seal["formal"] is True
            and len(seal["rows"]) == 270, "small tiers not sealed")
    grid = {q:{} for q in (4,8,16)}
    for row in seal["rows"]:
        i, q, score = row["index"],row["q"],row["score"]
        require(i not in grid[q], "duplicate request")
        grid[q][i] = dict(**row, **{k:score[k] for k in ("F","N","correct")},
                          decoder_Q=score["Q"], encoder_F=0, output_ids_sha256=score["ids_sha256"])
    out = {}
    for lo,hi in ((4,8),(8,16)):
        rows = [(grid[lo][i],grid[hi][i]) for i in range(90)]
        groups = [("all90",rows),("original30",rows[:30]),("new60",rows[30:]),
                  ("same_physical_card",[(a,b) for a,b in rows if a["uuid"] == b["uuid"]]),
                  ("different_physical_card",[(a,b) for a,b in rows if a["uuid"] != b["uuid"]])]
        out[f"{lo}:{hi}"] = {g:compare(p) if p else {"n":0} for g,p in groups}
    return dict(schema="paired-fixed-small-v1", receipt=expected, offers=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lower_run", type=Path)
    parser.add_argument("lower_receipt_sha256")
    parser.add_argument("upper_run", type=Path)
    parser.add_argument("upper_receipt_sha256")
    a = parser.parse_args()
    lo, left = load(a.lower_run, a.lower_receipt_sha256)
    hi, right = load(a.upper_run, a.upper_receipt_sha256)
    require(lo["q"] < hi["q"] and lo["version"] == hi["version"], "different execution stack or unordered offers")
    pairs = list(zip(left, right))
    print(json.dumps(dict(schema="paired-fixed-h4-v1", q=[lo["q"],hi["q"]],
        receipts=[a.lower_receipt_sha256, a.upper_receipt_sha256],
        cohorts={g:compare(p) for g,p in (("all90",pairs),("original30",pairs[:30]),("new60",pairs[30:]))}),
        indent=2))


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["llada-small"]:
        parser = argparse.ArgumentParser(description="Adjacent LLaDA small tiers from the 270-case seal")
        parser.add_argument("full_receipt", type=Path)
        parser.add_argument("sha256")
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(small_pairs(args.full_receipt.read_bytes(),args.sha256),indent=2))
    else:
        main()
