"""Audit the same-device stock -> head-only -> two-block full requests."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tools.response90_m0_pair import digest, fold, tpf
from tools.response90_tpf_decomposition import decompose


ARMS = ("stock", "head_only", "cap_m0")
IDENTITY = ("index", "dataset", "task_id", "seed", "gpu", "prompt_ids_sha256")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def episodes(steps):
    opened = {}
    for s in steps:
        idx = s["ordinal"] + 1
        if s["opened"]:
            need(idx not in opened and s["mode"] == "can_open" and s["q"] == 512 and s["M"] > 0,
                 "unregistered admission")
            opened[idx] = dict(q=0, sampled=0, m2t=0, fate=None)
        if s["tail_q"]:
            r = opened[idx]
            need(r["fate"] is None and s["q"] == 512, "projection after retirement")
            r["q"] += s["tail_q"]
            r["sampled"] += s["tail_sample"]
            r["m2t"] += s["tail_m2t"]
        else:
            need(not s["tail_sample"] and not s["tail_m2t"], "unprojected tail sampled")
        for k, ids in (("promoted", [] if s["promoted"] is None else [s["promoted"]]),
                       ("discarded", s["discarded"])):
            for i in ids:
                need(i == idx and opened[i]["fate"] is None, "unknown or duplicate retirement")
                opened[i]["fate"] = k
    need(all(r["fate"] and r["q"] for r in opened.values()), "unterminated/empty successor")
    return list(opened.values())


def contrast(pairs, first, last):
    terms = Counter()
    signs = {k: Counter() for k in ("score", "tpf", "q")}
    same = 0
    for p in pairs:
        a, b = (p["arms"][k] for k in (first, last))
        terms.update(decompose(a, b))
        same += a["output_ids"] == b["output_ids"]
        for key, d in (("score", int(b["score"])-int(a["score"])), ("tpf", tpf(b)-tpf(a)),
                       ("q", b["mother_bill"]["decoder_q"]-a["mother_bill"]["decoder_q"])):
            signs[key]["higher" if d > 0 else "lower" if d < 0 else "equal"] += 1
    return dict(same_ids=same, signs=signs, **{k: v/len(pairs) for k, v in terms.items()})


def successor_stats(es):
    out = {}
    for fate in ("promoted", "discarded"):
        group = [e for e in es if e["fate"] == fate]
        out[fate] = dict(blocks=len(group), projected_Q=sum(e["q"] for e in group),
                         sampled_rows=sum(e["sampled"] for e in group), m2t=sum(e["m2t"] for e in group),
                         never_sampled=sum(not e["sampled"] for e in group))
    return out


def route_counts(rows, arm):
    counts = Counter()
    for r in rows:
        for s in r["arms"][arm]["steps"]:
            counts[s["route"]] += s["decoder_f"]
    need(sum(counts.values()) == sum(r["arms"][arm]["mother_bill"]["decoder_f"] for r in rows),
         "route counts do not reconcile")
    return counts


def run(roots, parent_roots, parent_summary):
    registered = json.loads(parent_summary.read_text())
    need(registered["schema"] == "gemma-m0-comparison-v1", "wrong parent schema")
    parent = {}
    for root in parent_roots:
        for f in root.glob("pair-*.json"):
            r = json.loads(f.read_text())
            i = r["index"]
            need(i not in parent and digest(f) == registered["paired_receipts"][str(i)], "wrong parent")
            parent[i] = r
    cases, hashes, versions = {}, {}, set()
    for root in roots:
        meta = json.loads((root/"manifest.json").read_text())
        need(meta["schema"] == "gemma-head-triple-v1" and meta["complete"] and meta["cap"] == 1024
             and meta["samples_sha256"] == registered["source_and_samples"][1], "wrong run identity")
        versions.add(meta["source_manifest_sha256"])
        for i in meta["tasks"]:
            path = root/f"pair-{i:02d}.json"
            r, old = json.loads(path.read_text()), parent[i]
            need(i not in cases and r["gpu"] == meta["gpu"] and r["index"] == i
                 and all(r[k] == old[k] for k in IDENTITY), "unpaired run")
            a, b = old["arms"]["cap_m0"], r["arms"]["cap_m0"]
            need(all(a[k] == b[k] for k in a if k != "steps") and len(a["steps"]) == len(b["steps"])
                 and all(all(x[k] == y[k] for k in x) for x, y in zip(a["steps"], b["steps"])),
                 "repeated arm differs from true parent")
            need(set(r["arms"]) == set(ARMS) and not episodes(r["arms"]["head_only"]["steps"]),
                 "unexpected head-only successor")
            r["episodes"] = episodes(b["steps"])
            cases[i], hashes[i] = r, digest(path)
    need(set(parent) == set(cases) == set(range(90)) and len(versions) == 1, "incomplete panel")
    out = {}
    for name, ids in (("full90", range(90)), ("original30", range(30)), ("new60", range(30, 90))):
        rows = [cases[i] for i in ids]
        es = [e for r in rows for e in r["episodes"]]
        out[name] = dict(
            arms={k: fold([r["arms"][k] for r in rows]) for k in ARMS},
            contrasts={f"{a}_to_{b}": contrast(rows, a, b) for a, b in
                       (("stock", "head_only"), ("head_only", "cap_m0"), ("stock", "cap_m0"))},
            decoder_f_by_route={k: route_counts(rows, k) for k in ("head_only", "cap_m0")},
            triggered=sum(bool(r["episodes"]) for r in rows),
            successor=successor_stats(es))
    return dict(schema="gemma-head-control-summary-v1", sections=out, source=versions.pop(),
                parent_summary_sha256=digest(parent_summary), receipts=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", action="append", type=Path, required=True)
    p.add_argument("--parent-root", action="append", type=Path, required=True)
    p.add_argument("--parent-summary", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.parent_root, a.parent_summary), sort_keys=True, indent=2))
