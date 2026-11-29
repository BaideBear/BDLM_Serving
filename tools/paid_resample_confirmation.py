"""Compact the sealed Q128 paired merge and join the archived same-panel IBS."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


def check(flag, message):
    if not flag:
        raise ValueError(message)


def compact(merged, history):
    check(merged["status"] == "complete", "unsealed run")
    pairs = merged["pairs"]
    check([p["index"] for p in pairs] == list(range(90)), "panel mismatch")
    check(len({p["control"]["task_id"] for p in pairs}) == 90, "duplicate task")
    for p in pairs:
        a, b = (p[k] for k in ("control", "treatment"))
        check(all(a[k] == b[k] for k in ("index", "seed", "dataset", "task_id", "prompt_sha256")),
              "unpaired requests")
        check(a["index"] == p["index"] and p["extra_Q"] == 0, "wrong index or additional seats")
        for r in (a, b):
            check(r["offer"] == 128 and 0 < r["max_decoder_Q"] <= 128 and
                  r["F"] == r["decoder_F"] + r["encoder_F"] and r["F"] > 0
                  and r["decoder_Q"] > 0, "invalid generation bill")
    groups = {}
    screen = {7, 13, 25, 33, 55, 71}
    for cohort, key, hk, rows in (
            ("full", "all90", "full90", pairs), ("original30", "original30", "original30", pairs[:30]),
            ("new60", "new60", "new60", pairs[30:]),
            ("external84", "confirm84", "confirm84", [p for p in pairs if p["index"] not in screen]),
            ("screen6", "screen6", "screened6", [p for p in pairs if p["index"] in screen])):
        sealed = merged["cohorts"][key]
        arms = {}
        for arm in ("control", "treatment"):
            rs = [p[arm] for p in rows]
            s = sealed["arms"][arm]
            check(all(sum(r[k] for r in rs) == s[k] for k in
                      ("N", "F", "decoder_Q", "encoder_F", "decoder_F", "correct")), "sum mismatch")
            check(isclose(mean(r["N"] / r["F"] for r in rs), s["macro_TPF"]) and
                  isclose(s["N"] / s["decoder_Q"], s["pooled_TE"]), "ratio mismatch")
            arms[arm] = dict(s, requests=len(rows))
        ibs = history["128"]["groups"][hk]["arms"]["ibs"]
        check(ibs["requests"] == len(rows) and ibs["peak_Q"] <= 128 and
              isclose(ibs["pooled_TE"], ibs["N"] / ibs["Q"]), "incompatible IBS history")
        arms["ibs"] = ibs
        groups[cohort] = dict(arms, evidence=sealed["evidence"], improved=sealed["improved"],
                              regressed=sealed["regressed"])
    return dict(offer=128, cohorts=groups, registration_sha256=merged["registration_sha256"],
                boards={k: {fld: v[fld] for fld in ("complete_sha256", "raw_sha256", "carried", "fresh")}
                        for k, v in merged["boards"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sealed_merge", type=Path)
    ap.add_argument("archived_ibs", type=Path, help="frontier-window/gemma-quarantine90.json")
    args = ap.parse_args()
    raw, ref = args.sealed_merge.read_bytes(), args.archived_ibs.read_bytes()
    result = compact(json.loads(raw), json.loads(ref))
    print(json.dumps(dict(result, merge_sha256=sha256(raw).hexdigest(),
                          history_sha256=sha256(ref).hexdigest()), indent=2, sort_keys=True))
