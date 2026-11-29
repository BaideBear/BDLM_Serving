"""Revalidate the paired Q4 screen and both confirmatory shards on the archive host."""
import argparse
import json
from pathlib import Path
from statistics import mean

if __package__:
    from . import llada_frontier_threshold as t
else:
    import llada_frontier_threshold as t


def summarize(pairs):
    arms = {}
    for arm in t.ARMS:
        rows = [p["raw"][arm] for p in pairs]
        totals = {k: sum(r[k] for r in rows) for k in ("correct", "N", "F", "Q")}
        arms[arm] = dict(**totals, macro_TPF=mean(r["N"]/r["F"] for r in rows),
                         pooled_TE=totals["N"]/totals["Q"])
    def changed(start, end):
        return [p["index"] for p in pairs if p["raw"][start]["correct"] and not p["raw"][end]["correct"]]
    return dict(n=len(pairs), arms=arms, improved=changed("treatment","control"),
                regressed=changed("control","treatment"),
                identical_ids=sum(p["raw"]["control"]["output_ids"] == p["raw"]["treatment"]["output_ids"]
                                  for p in pairs))


def merge(screen, confirm, manifest):
    read = lambda p: json.loads(p.read_bytes())
    result, receipts, code = {}, {}, {}
    tasks = read(manifest)["samples"]
    for name, folder in (("six", screen), ("A1", confirm/"A1"), ("A3", confirm/"A3")):
        reg = read(folder/"registration.json")
        parent = read(folder/"verified-summary.json")
        t.require(t.sha(folder/"llada_frontier_threshold.py") == reg["probe_sha256"]
                  and t.sha(folder/"progress.ndjson") == parent["raw_sha256"]
                  and (folder/"pipeline.status").read_text().split() == ["0"]*3,
                  "missing transport or physical evidence")
        t.require(reg["offer"] == reg["frontier_width"] == 4 and reg["editing"] == .5
                  and reg["cap"] == 2048 and reg["prefix_share"] == reg["open_at"] == 0
                  and reg["arms"] == t.ARMS, "different treatment")
        source = [reg[k] for k in ("runtime_manifest_sha256","samples_sha256","frontier_sha256")]
        if name == "six":
            code["source"] = source
            code["screen"] = t.sha(folder/"verified-summary.json")
        else:
            t.require(reg["board"] == "A800:"+name[-1] and source == code["source"]
                      and reg["parent_screen_sha256"] == code["screen"],"unrelated confirmation")
        receipts[name] = dict(registration=t.sha(folder/"registration.json"), raw=parent["raw_sha256"])
        pairs = [json.loads(line) for line in (folder/"progress.ndjson").read_bytes().splitlines()]
        t.require([p["index"] for p in pairs] == list(t.panel(reg)) and len(pairs) == parent["pairs"],
                  "unexpected panel")
        for p in pairs:
            i = p["index"]
            t.require(i not in result and p["gpu"] == reg["gpu"] and p["pid"] == parent["pid"],
                      "overlap or wrong process")
            t.require(t.audit_pair(p["raw"], p["mask_id"], 4) == p["first"], "sampler replay differs")
            t.require(all(p["raw"]["control"][k] == tasks[i][k] for k in ("index","dataset","seed","task_id")),
                      "frozen case mismatch")
            result[i] = p
    t.require(set(result) == set(range(90)), "incomplete frozen 90")
    cohorts = dict(full=range(90),original30=range(30),new60=range(30,90),screen6=t.SIX,
                   confirm84=sorted(set(result)-set(t.SIX)))
    return dict(offer=4, status="frozen90", receipts=receipts,
                cohorts={name:summarize([result[i] for i in ids]) for name,ids in cohorts.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("screen","confirm","manifest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(merge(args.screen, args.confirm, args.manifest), indent=2))
