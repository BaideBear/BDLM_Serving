"""Reduce paired frozen LLaDA frontier-window shards and their hard-capped IBS."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def reduce(results, history, manifest, q=8, q4_a2=None):
    require(q in (4, 8), "unsupported registered offer")
    q4_root = results / "llada-frontier-window-q4-a1-six-v1"
    alloc = read(q4_root / "plan84.json" if q == 4 else
                 results / "llada-frontier-window-q8-confirm84-v1/allocation.json")
    screen = set(alloc["six"])
    other = "A2" if q == 4 else "A3"
    a, b = (set(alloc["allocation"][k]) for k in ("A1", other))
    require(screen == {7, 13, 25, 33, 55, 71} and len(a) == len(b) == 42
            and (screen | a | b) == set(range(90)), "allocation")
    csv_path = history / f"llada21-q{q}-ibs-original-vs-capped-paired.csv"
    with csv_path.open() as f:
        scored = [r for r in csv.DictReader(f) if r["window"] == "90"]
    marks = {int(r["index"]): r for r in scored}
    require(len(scored) == len(marks) == 90, "IBS score coverage")
    require(digest(history / "samples.json") == manifest["samples_sha256"], "different frozen set")
    if q == 8:
        order = [("a1-six", "run", screen), ("a1-42", "run", a), ("a3-42", "run", b), ("a3-42", "run-missing", b)]
        groups = [(f"{g}/{r}", results / f"llada-frontier-window-q8-{g}-v1" / r, ids) for g, r, ids in order]
        resume = groups[-1][1]
        resumed_ids = set(read(resume / "complete.json")["indices"])
        require(resumed_ids <= b and len(resumed_ids) == 6, "resume membership")
    else:
        groups = [("A1/six", q4_root/"run-six", screen), ("A1/42", q4_root/"run42", a),
                  ("A2/42", q4_a2 if q4_a2 is not None else q4_root/"run42-a2", b)]
        require(alloc["q"] == q and digest(q4_root/"frontier_window.py") ==
                alloc["provenance"]["frontier_window_sha256"], "wrong selection source")
    cases, loaders = {}, {}
    for key, directory, assigned in groups:
        loaded = read(directory / "loaded.json")
        loaders[key] = loaded
        if q == 4:
            complete = read(directory/"complete.json")
            require(set(complete["indices"]) == assigned and complete["q"] == q and
                    complete["finished"] == len(assigned) and
                    complete["frontier_window_sha256"] == alloc["provenance"]["frontier_window_sha256"]
                    and loaded["uuid"] == alloc["cards"][key.split("/")[0]], "wrong Q4 shard")
        for p in sorted(directory.glob("case-*.json")):
            r = read(p)
            i = r["index"]
            task = manifest["samples"][i]
            if q == 8 and key == "a3-42/run" and i in resumed_ids:
                require(digest(p) == digest(resume / p.name), "conflicting merged copy")
                continue
            require(i in assigned and i not in cases and p.name == f"case-{i:02d}.json", f"duplicate/off-shard: {p}")
            require(r["q"] == q and r["params"] == {"open_at": "0", "prefix_share": "0"}
                    and (r["task_id"], r["seed"]) == (task["task_id"], task["seed"]), "pair identity")
            arms = {}
            for arm in ("stock", "window"):
                row = r[arm]
                require(row["layers_ok"] and 0 < row["max_Q"] <= q
                        and row["F"] > 0 and 0 < row["Q"] <= q * row["F"], "uncapped or unbilled request")
                arms[arm] = {k: row[k] for k in ("correct", "F", "N", "Q", "max_Q")}
            require(arms["stock"]["F"] == len(r["probe"]), "missing stock tick")
            collection = "llada21-optimus-hardcap-low" if q == 4 else "llada21-optimus-hardcap-endpoints"
            bpath = history / collection / f"{i:02d}-optcap_ibs_{q}.json"
            b, m = read(bpath), marks[i]
            progress_limit = (q == 4 and b["status"] == "generation_failed"
                              and isinstance(b["request_failure"], dict)
                              and b["request_failure"].get("type") == "optimus_progress_limit"
                              and b["output_tokens"] == 0 and m["arm_correct"] == "0")
            require(((b["status"] == "success" and not b["request_failure"]) or progress_limit)
                    and (b["task_id"], b["index"], b["seed"]) == (task["task_id"], i, task["seed"])
                    and m["arm_policy"] == b["policy"] and m["task_id"] == b["task_id"]
                    and int(m["seed"]) == b["seed"], "historical identity")
            require(len(b["calls"]) == len(b["events"]), "missing IBS tick")
            widths = [c["physical_rows"] for c, e in zip(b["calls"], b["events"]) if e["phase"] != "prefill"]
            n, f, rows = b["output_tokens"], len(widths), sum(widths)
            require(0 < min(widths) <= max(widths) <= q and b["generation_forwards"] == f
                    and (n, f, rows) == tuple(int(m["arm_" + k]) for k in ("N", "F", "Q")), "IBS physical bill")
            require(m["arm_correct"] in ("0", "1"), "IBS missing score")
            arms["ibs"] = dict(correct=bool(int(m["arm_correct"])), N=n, F=f, Q=rows, max_Q=max(widths))
            if progress_limit:
                arms["ibs"]["failure"] = "optimus_progress_limit"
            cases[i] = dict(index=i, shard=key, pair_hash=digest(p),
                            ibs_hash=digest(bpath), fork=r["first_fork"] is not None, **arms)
    require(set(cases) == set(range(90)), "incomplete confirmation")
    for key in ("scorer", "checkpoint", "torch"):
        require(len({r[key] for r in loaders.values()}) == 1, "mismatched " + key)
    if q == 8:
        require(loaders["a1-six/run"]["uuid"] == loaders["a1-42/run"]["uuid"]
                != loaders["a3-42/run"]["uuid"] == loaders["a3-42/run-missing"]["uuid"], "misplaced shard")
    cohorts = {}
    subsets = [("full", range(90)), ("original30", range(30)), ("new60", range(30, 90)),
               ("external84", sorted(set(cases) - screen))]
    if q == 4:
        subsets.append(("screen6", sorted(screen)))
    for name, subset in subsets:
        cohort = {}
        for arm in ("stock", "window", "ibs"):
            rows = [cases[i][arm] for i in subset]
            totals = {k: sum(r[k] for r in rows) for k in ("correct", "N", "F", "Q")}
            cohort[arm] = dict(requests=len(rows), **totals, macro_TPF=mean(r["N"]/r["F"] for r in rows),
                               pooled_TE=totals["N"]/totals["Q"], max_Q=max(r["max_Q"] for r in rows))
        cohorts[name] = cohort
    return dict(offer=q, cohorts=cohorts, cases=[cases[i] for i in range(90)], screen=sorted(screen),
                scorer=loaded["scorer"], checkpoint=loaded["checkpoint"], historical_score_csv_sha256=digest(csv_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "history", "manifest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--q", type=int, choices=(4, 8), default=8)
    parser.add_argument("--q4-a2", type=Path, help="Sealed result directory for the registered A2 shard")
    args = parser.parse_args()
    print(json.dumps(reduce(args.results, args.history, read(args.manifest), args.q, args.q4_a2),
                     sort_keys=True, separators=(",", ":")))
