"""Recheck Gemma Q256 against its paid-full parent and historical native endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

SIX = (7, 13, 25, 33, 55, 71)
SCREEN = "gemma-q256-shared-neutral-fill-head-h0-v1"
PAID = "gemma-q256-shared-neutral-paid-full-h0-v1"
SHARDS = ("gemma-q256-fill-confirm84-v1-H0-attempt3", "gemma-q256-fill-confirm84-a0.gPuwxki6",
          "gemma-q256-fill-confirm84-v1-A3")
COUNTS = ("D", "D_Q", "E", "E_Q", "F", "N", "correct")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def physical(raw, expected):
    m = raw["metrics"]
    check(all(m[k] == expected[k] for k in COUNTS), "raw versus compact counters")
    ticks = raw["physical"]
    check(ticks and ticks[0][0] == "encoder" and ticks[0][1] > 0, "missing prompt prefill")
    generation = ticks[1:]
    check(all(k in ("decoder", "encoder") and type(n) is int and n > 0 for k, n in generation),
          "invalid forward")
    d = [n for k, n in generation if k == "decoder"]
    e = [n for k, n in generation if k == "encoder"]
    check(d and (len(d), sum(d), len(e), sum(e), len(generation)) ==
          tuple(m[k] for k in ("D", "D_Q", "E", "E_Q", "F")), "generation bill")
    check(max(d) == raw["roles"]["peak_Q"] <= 256, "decoder offer")
    if "peak_Q" in expected:
        check(max(d) == expected["peak_Q"], "compact peak")
    return {**{k: m[k] for k in COUNTS}, "peak_Q": max(d)}


def confirm(root, manifest):
    tasks = load(manifest)["samples"]
    remaining = [i for i in range(90) if i not in SIX]
    cases, digests = {}, {}
    for group, ids in [(SCREEN, list(SIX))] + [(g, remaining[j::3]) for j, g in enumerate(SHARDS)]:
        directory = root/group
        regfile = directory/"registration.json"
        reg = load(regfile)
        sealed = load(directory/"compact-verified.json")
        digests[group] = sha(directory/"compact-verified.json")
        check(reg["offer"] == 256 and [t["index"] for t in reg["panel"]] == ids and
              sorted(r["index"] for r in sealed["rows"]) == ids, "wrong lane")
        for filename, digest in sealed["evidence"].items():
            check(sha(directory/filename) == digest, "stale evidence: " + filename)
        for entry, row in zip(reg["panel"], sorted(sealed["rows"], key=lambda x: x["index"])):
            i = row["index"]
            check(i not in cases and all(entry[k] == v for k, v in tasks[i].items()), "frozen task identity")
            pairfile = directory/f"{i:02}-pair.json"
            check(load(pairfile) == row, "unsealed pair")
            if group == SCREEN:
                control = root/PAID/f"{i:02}-paid.json"
                trial = directory/f"{i:02}-fill.json"
                check(sha(control) == reg["fill_controls"][str(i)]["sha"] and sha(trial) == row["raw"],
                      "screen raw hashes")
                cm, tm, nm = (row["metrics"][k] for k in ("control", "treatment", "native"))
                check(load(root/PAID/"registration.json")["gpu"] == reg["gpu"], "screen boards")
            else:
                check(row["gpu_uuid"] == reg["gpu"] and row["registration"] == sha(regfile)
                      and row["lane"] == reg["lane"] and
                      all(row[k] == entry[k] for k in entry), "lane or paired identity")
                control, trial = (directory/f"{i:02}-{arm}.json" for arm in ("paid_full", "fill_head"))
                check(sha(control) == row["raw_sha"]["paid_full"] and sha(trial) == row["raw_sha"]["fill_head"],
                      "arm hash")
                cm, tm = (row["arms"][a] for a in ("paid_full", "fill_head"))
                nr = row["native"]
                check(nr["archive"] == reg["native_archive"] and nr["raw_sha"] == row["native_raw_sha"]
                      and nr["output_ids_sha"] == row["native_output_sha"], "historical reference")
                nm = nr["metrics"]
            check(nm["D"] > 0 and nm["D_Q"] == nm["D"] * 256 and nm["F"] == nm["D"] + nm["E"],
                  "native fixed-offer bill")
            cases[i] = dict(index=i, device=reg["gpu"], pair_sha256=sha(pairfile),
                            paid_full=physical(load(control), cm), fill_head=physical(load(trial), tm),
                            native={k: nm[k] for k in COUNTS})
    check(sorted(cases) == list(range(90)), "incomplete 90")
    cohorts = {}
    for group, ids in [("full", range(90)), ("original30", range(30)), ("new60", range(30, 90)),
                       ("screen6", SIX), ("external84", remaining)]:
        cohorts[group] = {}
        for arm in ("paid_full", "fill_head", "native"):
            rows = [cases[i][arm] for i in ids]
            totals = {k: sum(r[k] for r in rows) for k in COUNTS}
            cohorts[group][arm] = dict(**totals, requests=len(rows), macro_TPF=mean(r["N"]/r["F"] for r in rows),
                                       pooled_TE=totals["N"]/totals["D_Q"])
    return dict(offer=256, sealed_sha256=digests, cohorts=cohorts, cases=[cases[i] for i in range(90)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    print(json.dumps(confirm(a.results, a.manifest), separators=(",", ":"), sort_keys=True))
