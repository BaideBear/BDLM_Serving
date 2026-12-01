"""Join the Q32 frontier screen/confirmation to two frozen Flow W1 references."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def summarize(rows):
    n, f, q = (sum(r[k] for r in rows) for k in ("N", "F", "Q"))
    return dict(cases=len(rows), correct=sum(r["correct"] for r in rows), N=n, F=f, Q=q,
                macro_TPF=mean(r["N"] / r["F"] for r in rows), pooled_TE=n/q)


def collect(table, admission, endpoints, manifest):
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    fam, flow, tasks = (json.loads(p.read_bytes()) for p in (admission, endpoints, manifest))
    assert digest(table) == "660d05a2f3812e3e98bb3a95d005b94c94675ef9e85eb944f4529257bacddc14"
    assert fam["sample_sha256"] == flow["evidence"]["samples"] == tasks["samples_sha256"]
    assert fam["scorer_sha256"] == flow["evidence"]["scorer"]
    tasks = {t["index"]: t for t in tasks["samples"]}
    arms = {"Frontier .8": {}, "Flow W1": {}, "Flow W1 rerun": {}}
    with table.open(newline="") as stream:
        for r in csv.DictReader(stream):
            label = r["method"]
            if label not in ("Frontier .8", "Flow W1"):
                continue
            i = int(r["index"])
            assert i not in arms[label] and r["correct"] in ("True", "False")
            assert (int(r["seed"]), r["task_id"], r["dataset"]) == tuple(
                tasks[i][k] for k in ("seed", "task_id", "dataset"))
            arms[label][i] = {k: int(r[k]) for k in ("N", "F", "Q")}
            arms[label][i]["correct"] = r["correct"] == "True"
    cards, same_ids = {}, []
    for r in flow["per_case"]["llada_q32"]:
        i = r["index"]
        assert i not in cards and isinstance(r["correct"], bool)
        cards[i] = r["card"].split("_")[0]
        arms["Flow W1 rerun"][i] = dict(N=r["N"], F=r["F"], Q=r["decoder_Q"], correct=r["correct"])
        if r["historical_ids_equal"]:
            same_ids.append(i)
    ids = sorted(tasks)
    assert ids == list(range(90)) and all(sorted(d) == ids for d in arms.values())
    for d in arms.values():
        assert all(r["F"] > 0 and r["F"] <= r["Q"] <= 32*r["F"] for r in d.values())
    for key in ("N", "correct"):
        assert all(arms["Flow W1"][i][key] == arms["Flow W1 rerun"][i][key] for i in same_ids)
    for key in ("Flow W1", "Frontier .8"):
        agg = summarize(list(arms[key].values()))
        assert all(agg[k] == fam["cohorts"]["frozen90"][key][k] for k in ("correct", "N", "F", "Q"))
    subsets = {"frozen90": ids, "original30": ids[:30], "new60": ids[30:]}
    subsets.update({f"rerun_{c}": [i for i in ids if cards[i] == c] for c in sorted(set(cards.values()))})
    report = {}
    for cohort, ix in subsets.items():
        group = {label: summarize([d[i] for i in ix]) for label, d in arms.items()}
        for label in ("Flow W1", "Flow W1 rerun"):
            candidate, ref = arms["Frontier .8"], arms[label]
            group[label]["candidate_gained"] = [i for i in ix if candidate[i]["correct"] and not ref[i]["correct"]]
            group[label]["candidate_lost"] = [i for i in ix if ref[i]["correct"] and not candidate[i]["correct"]]
            group[label]["candidate_delta_TPF"] = group["Frontier .8"]["macro_TPF"] - group[label]["macro_TPF"]
        report[cohort] = group
    return {"sources": {p.name: digest(p) for p in (table, admission, endpoints, manifest)},
            "same_output_ids_between_flow_runs": sorted(same_ids),
            "same_ids_but_different_F": [i for i in sorted(same_ids)
                                         if arms["Flow W1"][i]["F"] != arms["Flow W1 rerun"][i]["F"]],
            "cohorts": report,
            "interpretation": "Candidate ran on A2. Both W1 references are historical relative to the candidate. "
                              "Rerun card subsets are descriptive, not a hardware or method causal comparison."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("table", "admission", "endpoints", "manifest"):
        p.add_argument(key, type=Path)
    print(json.dumps(collect(**vars(p.parse_args())), indent=2))
