"""Summarize two same-device, six-request screens on the raw receipt host."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean


PANEL = [7, 13, 25, 33, 55, 71]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError("receipt hash mismatch: " + str(path))


def summarize(root, model):
    source = root / "complete.json"
    doc = json.loads(source.read_bytes())
    llada = model == "llada21"
    rows = doc["rows" if llada else "pairs"]
    assert [r["index"] for r in rows] == PANEL
    pairs = []
    for row in rows:
        i = row["index"]
        if llada:
            arms = row["arms"]
            assert arms["stock"] == arms["observer"]
            for arm, sha in row["hashes"].items():
                checked(root / ("%02d-%s.json" % (i, arm)), sha)
            a, b = arms["stock"], arms["treat"]
            for x in (a, b):
                assert x["failure"] is None and x["eos"]
                assert x["one"] + x["two"] == x["F"]
                assert (x["one"] + 2 * x["two"]) * 32 == x["Q"]
        else:
            for arm in ("strict", "gate"):
                key = "%s-%02d" % (arm, i)
                checked(root / (key + ".json"), doc["tapes"][key])
            a, b = row["strict"], row["gate"]
            assert (a["task_id"], a["seed"]) == (b["task_id"], b["seed"])
            for x in (a, b):
                assert x["terminal"] == "eos" and x["over_offer_Q"] == 0
                assert x["peak_Q"] <= 512 and x["decoder_F"] + x["encoder_F"] == x["F"]
        ids_key = "ids_sha256" if llada else "output_sha256"
        pair = {"index": i, "exposed": row["first"] is not None,
                "same_output_ids": a[ids_key] == b[ids_key]}
        for label, x in (("parent", a), ("gate", b)):
            pair[label] = {"N": x["N"], "F": x["F"], "Q": x["Q" if llada else "decoder_Q"],
                           "correct": x["correct"]}
        if not pair["exposed"]:
            assert pair["same_output_ids"] and pair["parent"] == pair["gate"]
        pairs.append(pair)
    out = {"complete_sha256": digest(source), "run": root.name, "pairs": pairs}
    for arm in ("parent", "gate"):
        xs = [p[arm] for p in pairs]
        totals = {k: sum(x[k] for x in xs) for k in ("N", "F", "Q", "correct")}
        native_totals = doc["totals"]["stock" if arm == "parent" else "treat"] if llada else doc["strict" if arm == "parent" else "gate"]
        for k in totals:
            assert totals[k] == native_totals["decoder_Q" if not llada and k == "Q" else k]
        totals["macro_TPF"] = mean(x["N"] / x["F"] for x in xs)
        totals["pooled_TE"] = totals["N"] / totals["Q"]
        out[arm] = totals
    return out


if __name__ == "__main__":
    h0, a0 = map(Path, sys.argv[1:])
    print(json.dumps({model: summarize(path, model) for model, path in
                      (("llada21", h0), ("gemma", a0))}, indent=2))
