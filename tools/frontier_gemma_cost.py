"""Explain measured fixed-offer decoder work; never perform model inference."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def strict(raw):
    r = raw["result"]
    kinds = defaultdict(dict)
    counts = Counter()
    for call in raw["calls"]:
        e = call["event"]
        part, = e["parts"]  # single-block, no early open in this comparison
        key, phase = part["ordinal"], part["phase"]
        ledger = kinds[key]
        check(set(ledger) == set(part["dirty_before"]), "unknown incoming debt")
        rows = set(part["rows"])
        check(len(rows) == e["decoder_Q"] <= r["offer"] and e["decoder_F"] == 1,
              "not one capped decoder projection")
        counts[phase + "_F"] += 1
        counts[phase + "_Q"] += len(rows)
        paid = [ledger.pop(i) for i in rows if i in ledger]
        counts.update(x + "_writeback_Q" for x in paid)
        if phase == "drain":
            check(len(paid) == len(rows) and not part["sampled"], "impure drain")
            counts["drain_" + ("mixed" if len(set(paid)) == 2 else paid[0]) + "_F"] += 1
        semantic = set(part["admitted"]) | set(part["edited"]) | set(part["revoked"])
        for i in semantic | set(part["input_changed"]):
            ledger[i] = "semantic" if i in semantic else "noise"
        check(set(ledger) == set(part["dirty_after"]), "unexplained dirty rows")
        counts.update({k: len(part[k]) for k in ("sampled", "admitted", "edited", "revoked")})
    counts.update(N=r["N"], encoder_F=r["encoder_F"], F=r["F"], Q=r["decoder_Q"])
    for phase in ("sample", "verify", "drain"):
        for unit in ("F", "Q"):
            key = phase + "_" + unit
            check(counts[key] == r["roles"].get(key, 0), "role total: " + key)
    check(counts["F"] == sum(counts[p + "_F"] for p in ("drain", "verify", "sample", "encoder")),
          "missing generation forward")
    check(counts["Q"] == sum(counts[p + "_Q"] for p in ("drain", "verify", "sample")),
          "missing decoder query rows")
    return counts


def ibs(raw, r):
    check(all(raw[k] == r[k] for k in ("index", "seed", "task_id")), "IBS identity")
    pre, *events = raw["events"]
    check(pre[0] == "encoder" and len(events) == raw["generation_forwards"], "IBS prefill")
    widths = [w for kind, w in events if kind == "decoder"]
    trace = raw["trace"]
    check(widths == [s["q"] for s in trace] and max(widths) <= r["offer"], "IBS decoder ledger")
    for s in trace:
        check(len(s["admitted"]) == s["accepted"] and set(s["admitted"]) <= set(s["positions"]),
              "IBS admission trace")
    return Counter(N=raw["output_tokens"], F=len(events), Q=sum(widths), decoder_F=len(widths),
                   encoder_F=len(events)-len(widths), admitted=sum(s["accepted"] for s in trace))


def load(p):
    return json.loads(p.read_bytes())


def report(six, baseline_dir, complements):
    items = {}
    for case in load(six)["cases"]:
        arms = {}
        for a in ("stock", "window"):
            p = Path(case[a]["path"])
            check(sha256(p.read_bytes()).hexdigest() == case[a]["sha256"], "screen receipt hash")
            arms[a] = p
        items[case["index"]] = arms
    for d in complements:
        for p in sorted(d.glob("[0-9][0-9]-window.json")):
            i = int(p.name[:2])
            check(i not in items, "duplicate frozen case")
            items[i] = {"window": p, "stock": p.with_name(f"{i:02d}-stock.json")}
    expected = 90 if complements else 6
    check(len(items) == expected and (not complements or set(items) == set(range(90))),
          "incomplete cohort")
    totals, cases = defaultdict(Counter), {}
    for i, paths in sorted(items.items()):
        rows = {}
        base = load(paths["stock"])["result"]
        for a, p in paths.items():
            raw = load(p)
            r = raw["result"]
            check(r["status"] == "complete" and r["index"] == i and
                  all(r[k] == base[k] for k in ("seed", "task_id", "offer", "prompt_sha256")), "wrong pair")
            rows[a] = strict(raw)
        rows["ibs"] = ibs(load(baseline_dir / f"{i:02d}-ibs_cap_{base['offer']}.json"), base)
        for a, row in rows.items():
            totals[a].update(row)
        cases[i] = rows
    return {"cases": cases, "totals": dict(totals)}


def summarize(formal, baseline_dir):
    """Publish only counters and source digests, not IDs, text or raw traces."""
    src = load(formal)
    data = report(Path(src["screen_file"]), baseline_dir,
                  [Path(v["path"]) for v in src["sources"].values()])
    out = dict(offer=src["offer"], formal_sha256=sha256(formal.read_bytes()).hexdigest(),
               cohorts=src["aggregates"], totals=data["totals"], cases=[])
    screen_ids = {x["index"] for x in load(Path(src["screen_file"]))["cases"]}
    check(len(src["cases"]) == 90 and src["validated_arms"] == 180, "missing arms")
    for i, item in enumerate(src["cases"]):
        check(i == item["index"], "wrong case order")
        c = dict(index=i)
        for a, row in data["cases"][i].items():
            brief = item[a]
            check(all(row[k] == brief[k] for k in ("N", "F", "Q")), "formal accounting differs")
            c[a] = dict(row, correct=brief["correct"], sha256=brief["sha256"])
        out["cases"].append(c)
    for name, subset in (("full", out["cases"]), ("original30", out["cases"][:30]),
                         ("new60", out["cases"][30:]),
                         ("external84", [r for r in out["cases"] if r["index"] not in screen_ids])):
        for a in ("stock", "window", "ibs"):
            arm = [r[a] for r in subset]
            agg = out["cohorts"][name][a]
            check(sum(r["correct"] for r in arm) == agg["correct"], "score mismatch")
            check(abs(mean(r["N"]/r["F"] for r in arm) - agg["macro_TPF"]) < 1e-10, "TPF mismatch")
            check(abs(sum(r["N"] for r in arm)/sum(r["Q"] for r in arm) - agg["pooled_TE"]) < 1e-10,
                  "TE mismatch")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt", type=Path, help="frozen-six.json, or sealed formal report with --formal")
    ap.add_argument("ibs", type=Path)
    ap.add_argument("complement_dirs", type=Path, nargs="*")
    ap.add_argument("--formal", action="store_true")
    a = ap.parse_args()
    if a.formal and a.complement_dirs:
        ap.error("complement directories are taken from the sealed report")
    data = summarize(a.receipt, a.ibs) if a.formal else report(a.receipt, a.ibs, a.complement_dirs)
    print(json.dumps(data, sort_keys=True, separators=(",", ":")))
