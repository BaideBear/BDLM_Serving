"""Pair sealed fixed-budget endpoints; run on the cluster, export counts only."""
import argparse
from collections import Counter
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


def small_grid(raw, expected):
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
    require(all(set(tier) == set(range(90)) for tier in grid.values()), "incomplete small panel")
    return seal, grid


def adjacent(grid, offers):
    out = {}
    for lo,hi in offers:
        rows = [(grid[lo][i],grid[hi][i]) for i in range(90)]
        groups = [("all90",rows),("original30",rows[:30]),("new60",rows[30:]),
                  ("same_physical_card",[(a,b) for a,b in rows if a["uuid"] == b["uuid"]]),
                  ("different_physical_card",[(a,b) for a,b in rows if a["uuid"] != b["uuid"]])]
        out[f"{lo}:{hi}"] = {g:compare(p) if p else {"n":0} for g,p in groups}
    return out


def small_pairs(raw, expected):
    _, grid = small_grid(raw, expected)
    return dict(schema="paired-fixed-small-v1", receipt=expected,
                offers=adjacent(grid, ((4,8), (8,16))))


def upper_pairs(small_raw, small_sha, large_raw, large_sha):
    small, grid = small_grid(small_raw, small_sha)
    require(sha256(large_raw).hexdigest() == large_sha, "wrong large-tier receipt")
    large = json.loads(large_raw)
    receipts = large["receipts"]
    require(large["scope"] == "all" and large["protocol"] == "llada-combined-mixed-device-v1"
            and large["case_count"] == len(large["cases"]) == 186 and
            set(receipts) == {"A0","A1","A2","A3","H4"} and
            receipts["H4"]["registration"]["candidate"] == small["candidate"]
            and all(r["registration"]["samples"] == small["samples_sha256"] for r in receipts.values()),
            "wrong frozen candidate, panel or hardware")
    for q in (32,64):
        grid[q] = {}
        for r in large["cases"]:
            if r["q"] != q:
                continue
            i, lane, s = r["index"], r["lane"], r["arms"]["combined"]
            uuid = receipts[lane]["stack"]["uuid"]
            require(i not in grid[q] and r.get("uuid",uuid) == uuid and s["F"] > 0
                    and 0 < s["Q"] <= q*s["F"], "duplicate case or invalid physical bill")
            grid[q][i] = dict(**{k:r[k] for k in ("index","task_id","seed","dataset","input_sha256","lane")},
                              uuid=uuid, N=s["N"], F=s["F"], decoder_Q=s["Q"], encoder_F=0,
                              correct=s["correct"], output_ids_sha256=s["ids_sha256"])
        require(set(grid[q]) == set(range(90)) and Counter(r["lane"] for r in grid[q].values())
                == {"A0":17,"A1":23,"A2":22,"A3":22,"H4":6}, "incomplete large panel")
        published = large["tiers"][str(q)]["all90"]["pairs"]["fixed:combined"]["candidate"]
        for src, key in (("N","N"),("F","F"),("Q","decoder_Q"),("correct","correct")):
            require(sum(row[key] for row in grid[q].values()) == published[src], "published total differs")
    require(all(grid[32][i]["uuid"] == grid[64][i]["uuid"] for i in range(90)), "Q32:Q64 device drift")
    return dict(schema="paired-fixed-llada-upper-v1", small_receipt=small_sha, large_receipt=large_sha,
                offers=adjacent(grid, ((16,32), (32,64))))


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
    elif sys.argv[1:2] == ["llada-upper"]:
        parser = argparse.ArgumentParser(description="Adjacent Q16/Q32/Q64 from the two LLaDA full receipts")
        parser.add_argument("small", type=Path)
        parser.add_argument("small_sha256")
        parser.add_argument("large", type=Path)
        parser.add_argument("large_sha256")
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(upper_pairs(args.small.read_bytes(), args.small_sha256,
                                     args.large.read_bytes(), args.large_sha256), indent=2))
    else:
        main()
