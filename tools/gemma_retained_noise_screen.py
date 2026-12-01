"""Audit the three frozen six-request retained-ID screens on the receipt host."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

PANEL = (7, 13, 25, 33, 55, 71)
FACTOR = "da52f2713c3cca2dca813bd4b70615913474072b4e150cd408c8c51319328644"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def arm(raw, q):
    r = raw["raw"]
    check(r["error"] is None and type(r["score"]["correct"]) is bool, "invalid generation or score")
    dec = [len(pos) for pos, _ in r["decoder"]]
    es = r["events"]
    check(len(dec) == len(es) > 0 and all(0 < width <= q for width in dec), "bad physical width")
    check(len(r["layers"]) == 85 and all(widths == dec for widths in r["layers"].values()), "layer widths")
    check(dec == [e["history_Q"] for e in es] == [e["decoder_Q"] for e in es], "decoder bill")
    check(all(e["decoder_F"] == 1 and e["offer"] == q for e in es), "decoder call")
    enc = len(r["encoder"]) - 1
    check(sum(e["encoder_F"] for e in es) == enc >= 0, "generation encoder bill")
    special = set(r["special"])
    return dict(N=sum(token not in special for token in r["output"]), F=len(dec) + enc, encoder_F=enc,
                decoder_Q=sum(dec), peak_Q=max(dec), correct=r["score"]["correct"])


def screen(path):
    reg = json.loads((path/"registration.json").read_bytes())
    seal = (path/"complete.json").read_bytes()
    pairs = json.loads(seal)
    q = reg["offer"]
    check(reg["factor_sha"] == FACTOR and sha256((path/"cold_debt_one.py").read_bytes()).hexdigest() == FACTOR
          and (path/"pipeline.exit").read_text().split() == ["0", "0"], "unsealed or wrong factor")
    check([r["index"] for r in pairs["pairs"]] == [r["index"] for r in reg["panel"]] == list(PANEL),
          "not the frozen panel")
    ids, summary = [], {}
    for a in ("strict", "treatment"):
        rows = []
        for p, frozen in zip(pairs["pairs"], reg["panel"]):
            i = p["index"]
            key = f"{a}-{i:02}"
            data = (path/"raw"/(key+".json")).read_bytes()
            check(data.endswith(b"\n") and sha256(data[:-1]).hexdigest() == pairs["tape_sha"][key], "raw hash")
            raw = json.loads(data)
            identity = raw["raw"]["identity"]
            check(all(identity[k] == frozen[k] for k in ("index", "seed", "dataset", "task_id"))
                  and raw["raw"]["prompt_sha256"] == frozen["prompt_sha256"], "identity")
            if a == "strict":
                ids.append(identity)
            m = arm(raw, q)
            check(all(v == p[a][k] for k, v in m.items()), "sealed metrics disagree")
            rows.append(m)
        totals = {k:sum(r[k] for r in rows) for k in ("N", "F", "decoder_Q", "encoder_F", "correct")}
        summary[a] = dict(totals, macro_TPF=sum(r["N"]/r["F"] for r in rows)/len(rows),
                          pooled_TE=totals["N"]/totals["decoder_Q"], peak_Q=max(r["peak_Q"] for r in rows))
    return ids, dict(offer=q, uuid=reg["uuid"], relative_receipt=f"{path.parent.name}/{path.name}",
                     seal_sha256=sha256(seal).hexdigest(), arms=summary, factor_sha256=FACTOR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs=3, type=Path, help="Sealed Q32, Q64 and Q128 receipt directories")
    results = [screen(p) for p in ap.parse_args().roots]
    check(all(r[0] == results[0][0] for r in results) and [r[1]["offer"] for r in results] == [32,64,128],
          "panels do not match")
    print(json.dumps(dict(panel=PANEL, screens=[r[1] for r in results]), indent=2, sort_keys=True))
