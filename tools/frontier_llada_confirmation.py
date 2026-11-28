"""Reduce the frozen LLaDA Q8 paired shards and their historical hard-capped IBS."""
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


def reduce(results, history, manifest):
    q = 8
    alloc = read(results / "llada-frontier-window-q8-confirm84-v1/allocation.json")
    screen = set(alloc["six"])
    expected = {"A1": set(alloc["allocation"]["A1"]), "A3": set(alloc["allocation"]["A3"])}
    require(len(screen) == 6 and len(expected["A1"]) == len(expected["A3"]) == 42
            and len(screen | expected["A1"] | expected["A3"]) == 90, "allocation")
    csv_path = history / "llada21-q8-ibs-original-vs-capped-paired.csv"
    with csv_path.open() as f:
        scored = [r for r in csv.DictReader(f) if r["window"] == "90"]
    marks = {int(r["index"]): r for r in scored}
    require(len(scored) == len(marks) == 90, "IBS score coverage")
    require(digest(history / "samples.json") == manifest["samples_sha256"], "different frozen set")
    groups = [("a1-six", "run", screen), ("a1-42", "run", expected["A1"]),
              ("a3-42", "run", expected["A3"]), ("a3-42", "run-missing", expected["A3"])]
    resume = results / "llada-frontier-window-q8-a3-42-v1" / "run-missing"
    resumed_ids = set(read(resume / "complete.json")["indices"])
    require(resumed_ids <= expected["A3"] and len(resumed_ids) == 6, "resume membership")
    cases, loaders = {}, {}
    for group, run, assigned in groups:
        directory = results / f"llada-frontier-window-q8-{group}-v1" / run
        loaded = read(directory / "loaded.json")
        loaders[f"{group}/{run}"] = loaded
        for p in sorted(directory.glob("case-*.json")):
            r = read(p)
            i = r["index"]
            task = manifest["samples"][i]
            if (group, run) == ("a3-42", "run") and i in resumed_ids:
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
            bpath = history / "llada21-optimus-hardcap-endpoints" / f"{i:02d}-optcap_ibs_8.json"
            b, m = read(bpath), marks[i]
            require(b["status"] == "success" and not b["request_failure"]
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
            cases[i] = dict(index=i, shard=f"{group}/{run}", pair_hash=digest(p),
                            ibs_hash=digest(bpath), fork=r["first_fork"] is not None, **arms)
    require(set(cases) == set(range(90)), "incomplete confirmation")
    for key in ("scorer", "checkpoint", "torch"):
        require(len({r[key] for r in loaders.values()}) == 1, "mismatched " + key)
    require(loaders["a1-six/run"]["uuid"] == loaders["a1-42/run"]["uuid"]
            != loaders["a3-42/run"]["uuid"] == loaders["a3-42/run-missing"]["uuid"], "misplaced shard")
    cohorts = {}
    for name, subset in (("full", range(90)), ("original30", range(30)), ("new60", range(30, 90)),
                         ("external84", sorted(set(cases) - screen))):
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
    args = parser.parse_args()
    print(json.dumps(reduce(args.results, args.history, read(args.manifest)), sort_keys=True, separators=(",", ":")))
