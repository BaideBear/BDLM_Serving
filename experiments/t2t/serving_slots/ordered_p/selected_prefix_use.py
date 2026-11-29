"""Measure elective prefix refresh on the six frozen S points. No model forward."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import freeze_s as s
from .gemma_q32_mother import inventory
from .gemma_s_headroom import raw128


def audit_step(rows, sampled, elective, edits):
    arrays = (rows, sampled, elective, edits)
    s.check(all(len(x) == len(set(x)) for x in arrays), "Duplicate positions")
    rows, sampled, elective, edits = map(set, arrays)
    s.check(elective <= sampled <= rows and edits <= sampled, "Invalid sample/refresh/edit rows")
    return Counter(prefix_Q=len(elective), prefix_T2T=len(elective & edits), all_T2T=len(edits))


def gemma_steps(steps):
    c = Counter()
    for e in steps:
        part, = e["parts"]
        c.update(audit_step(part["rows"], part["sampled"], part["prefix"], part["edited"]))
    return c


def report(results):
    root = results/"ordered-mask-right-prefix-1130-v1"
    out = {}
    for model, p, tag in (("llada21", [1,8], "1/8"), ("gemma", [1,4], "1/4")):
        seal = s.read(root/f"{model}-frozen-p.json")
        s.check(seal["p"] == p and seal["selection_arms"] == ["S"], "Unregistered policy")
        ev = s.read(root/f"{model}-S-evidence.json", seal["p_only_evidence_sha256"])
        rows = {q: {} for q in s.Q[model]}

        def add(q, i, total, counts):
            s.check(i not in rows[q] and 0 <= counts["prefix_Q"] <= total, "Duplicate or overdrawn")
            rows[q][i] = dict(decoder_Q=total, **counts)

        if model == "llada21":
            for lane in ("H0", "H4"):
                for r in s.read(root/lane/"complete.json")["cases"]:
                    if r["p"] != tag:
                        continue
                    i, q = r["i"], r["q"]
                    h = ev["source_rows"][f"{i}:{q}:{tag}"]
                    a = s.read(root/lane/f"q{q}-{i:02}-1of8.json", h)["actual"]
                    c = Counter()
                    for e in a["trace"]:
                        c.update(audit_step(e["rows"], e["sampled"], e["prefix"], e["edited"]))
                        s.check(set(e["rows"]) == set(e["dirty"]) | set(e["sampled"])
                                and set(e["dirty"]).isdisjoint(e["sampled"]), "Dirty/sample partition")
                        c["mandatory_Q"] += len(e["dirty"])
                        c["mask_Q"] += len(e["sampled"]) - len(e["prefix"])
                    s.check(c["prefix_Q"] == r["optional_prefix_Q"] and c["prefix_Q"]
                            + c["mandatory_Q"] + c["mask_Q"] == a["decoder_Q"], "Wrong row count")
                    add(q, i, a["decoder_Q"], c)
        else:
            prompts, compact = {}, {}

            def visit(i, identity, record, trace):
                add(32, i, record["decoder_Q"], gemma_steps(trace["steps"]))
                prompts[i] = record["input_sha256"], trace["encoder"][0]

            inventory(results, visitor=visit)
            for attempt in ("gemma", "gemma-r2"):
                for lane in ("A1", "A3"):
                    for r, sha in s.lines(root/attempt/lane/"progress.jsonl"):
                        if r["kind"] != "case" or r["p"] != p:
                            continue
                        i, q = r["i"], r["q"]
                        s.check(sha == ev["source_rows"][f"{i}:{q}:{tag}"], "Source receipt drift")
                        add(q, i, r["decoder_Q"], {"prefix_Q": r["optional_prefix_Q"]})
                        if q == 128:
                            compact[i] = r
            totals = Counter()
            for steps in raw128(results, prompts, compact):
                totals.update(gemma_steps(steps))
            s.check(totals["prefix_Q"] == sum(r["prefix_Q"] for r in rows[128].values()),
                    "Historical tape does not reproduce the selected optional positions")

        out[model] = {}
        for q, cases in sorted(rows.items()):
            s.check(set(cases) == set(range(90)), "Incomplete frozen cohort")
            c = sum((Counter(r) for r in cases.values()), Counter())
            if model == "gemma" and q == 128:
                c.update({k:totals[k] for k in ("prefix_T2T","all_T2T")})
            total = ev["grid"][tag][str(q)]["all90"]["decoder_Q"]
            s.check(c["decoder_Q"] == total > 0, "Frozen denominator drift")
            out[model][q] = dict(c, p=tag, decoder_Q=total, prefix_Q=c["prefix_Q"],
                                 actual_prefix_share=c["prefix_Q"]/total,
                                 prefix_T2T=None if model=="gemma" and q==64 else c["prefix_T2T"],
                                 all_T2T=None if model=="gemma" and q==64 else c["all_T2T"],
                                 cases=90)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    print(json.dumps(report(p.parse_args().results), indent=2))
