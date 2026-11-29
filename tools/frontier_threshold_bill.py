"""Count measured row roles and edit opportunities on sealed LLaDA pairs and IBS."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

try:
    from .llada_frontier_threshold import SIX, require
except ImportError:
    from llada_frontier_threshold import SIX, require


def digest(blob):
    return sha256(blob).hexdigest()


def frontier(raw, mask):
    b = Counter(N=raw["N"], F=raw["F"], Q=raw["Q"], correct=int(raw["correct"]))
    for e in raw["trace"]:
        keys = ("rows", "dirty", "cold", "mask", "prefix", "sampled")
        roles = [set(e[k]) for k in keys]
        require(all(len(e[k]) == len(role) for k, role in zip(keys, roles)), "duplicate row")
        rows, dirty, cold, warm, prefix, sampled = roles
        require(sum(map(len, (dirty,cold,warm,prefix))) == len(rows)
                and dirty|cold|warm|prefix == rows and e["q"] == len(rows) <= raw["q"]
                and e["layer_physical_q"] == [len(rows)]*20, "roles or physical Q differ")
        proposals = dict(zip(e["sampled"], e.get("proposals", []), strict=True))
        require(sampled <= rows, "sampler is not measured")
        resolved = {p for p, proposal in proposals.items() if proposal[0] != mask}
        edits, revoke = set(e["edited"]), set(e["revoked"])
        require(edits.isdisjoint(revoke) and edits|revoke <= resolved, "unmeasured edit")
        require(all(proposals[p][1] not in (proposals[p][0], mask) for p in edits)
                and all(proposals[p][1] == mask for p in revoke), "wrong edit destination")
        b.update(mandatory=len(dirty), cold_MASK=len(cold), warm_MASK=len(warm),
                 clean_prefix=len(prefix), eligible_resolved=len(resolved),
                 eligible_resolved_dirty=len(resolved & dirty), edited_nonmask=len(edits),
                 revoked=len(revoke), changed_from_resolved=len(edits|revoke),
                 changed_on_dirty=len((edits|revoke) & dirty), drain_F=int(not sampled))
    require(b["mandatory"]+b["cold_MASK"]+b["warm_MASK"]+b["clean_prefix"] == b["Q"]
            and b["F"] == len(raw["trace"]), "billed totals differ")
    return b


def baseline(raw, q):
    # The historical IBS event does not distinguish edit-to-MASK from edit-to-token.
    origin = len(raw["prompt_ids"])
    b = Counter(N=raw["output_tokens"], F=0, Q=0)
    for c,e in zip(raw["calls"],raw["events"],strict=True):
        if e["phase"] == "prefill":
            continue
        positions = e["absolute_positions"]
        require(e["phase"] == "optimus" and c["physical_rows"] == len(positions) <= q
                and len(set(positions)) == len(positions) and e["physical_forwards"] == 1,
                "unexpected IBS rows")
        resolved = {p for p,m in zip(positions,e["selected_masked"],strict=True) if p >= origin and not m}
        edits, dirty = set(e["edited_positions"]), set(e["dirty_before"]) & set(positions)
        require(edits <= resolved and len(edits) == e["edited"], "IBS edits outside eligibility")
        b.update(Q=len(positions), F=1, mandatory=len(dirty), eligible_resolved=len(resolved),
                 eligible_resolved_dirty=len(dirty & resolved), changed_from_resolved=len(edits),
                 changed_on_dirty=len(edits & dirty))
    require(b["F"] == raw["generation_forwards"] and b["Q"] == raw["generation_query_rows"]
            and b["changed_from_resolved"] == raw["t2t_edits"],"IBS totals differ")
    return b


def compact(rows):
    require(bool(rows) and all(r["F"] > 0 and r["Q"] > 0 for r in rows), "empty billing denominator")
    total = dict(sum(rows, Counter()))
    # Counter addition drops zero-count keys; an observed zero is distinct from unavailable.
    for key in rows[0]:
        total.setdefault(key, 0)
    return dict(**total, n=len(rows),macro_TPF=mean(r["N"]/r["F"] for r in rows),
                pooled_TE=total["N"]/total["Q"], mandatory_share=total["mandatory"]/total["Q"],
                requests_with_changes=sum(bool(r["changed_from_resolved"]) for r in rows))


def verify_seal(path, blob):
    folder = path.parent
    if (folder/"complete.json").exists() and (folder/"handoff.ndjson").exists():
        seal = json.loads((folder/"complete.json").read_bytes())
        handoff = (folder/"handoff.ndjson").read_bytes()
        events = [json.loads(line) for line in handoff.splitlines()]
        require(seal["evidence"][path.name] == digest(blob) and
                seal["evidence"]["handoff.ndjson"] == digest(handoff) and
                any(e["phase"] == "worker_exit" and e["rc"] == 0 for e in events) and
                events[-1]["phase"] == "returned", "H800 seal or handoff differs")
    else:
        seal = json.loads((folder/"verified-summary.json").read_bytes())
        require(seal["raw_sha256"] == digest(blob) and
                (folder/"pipeline.status").read_text().split() == ["0"]*3, "incomplete pipeline")


def run(q, files, history, ids, n, ibs_scores=None):
    package = {4:"low",8:"endpoints",16:"endpoints",32:"anchor"}[q]
    per_case, seals = {}, {}
    for path in files:
        blob = path.read_bytes()
        if n == 90:
            verify_seal(path, blob)
        seals[path.parent.name+"/"+path.name] = digest(blob)
        for line in blob.splitlines():
            pair = json.loads(line)
            i, mask = pair["index"], pair["mask_id"]
            require(i not in per_case and i in ids, "duplicate or unexpected case")
            raw = pair["raw"]
            a,b = ((raw["control"],raw["treatment"]) if "control" in raw else
                   (raw["admission09"],raw["admission08"]))
            require(a["q"] == b["q"] == q and a["index"] == b["index"] == i, "different offer or case")
            ref = history/f"llada21-optimus-hardcap-{package}"/f"{i:02d}-optcap_ibs_{q}.json"
            historical = ref.read_bytes()
            r = json.loads(historical)
            require(r["policy"] == f"optcap_ibs_{q}" and all(r[k] == a[k] == b[k] for k in
                    ("index","dataset","seed","task_id")), "unpaired IBS")
            require(digest(json.dumps(r["prompt_ids"],separators=(",",":")).encode()) ==
                    a["input_sha256"] == b["input_sha256"], "different tokenized prompt")
            ibs = baseline(r,q)
            if ibs_scores is not None:
                mark = ibs_scores[i]
                require(mark["arm_correct"] in ("0", "1") and mark["task_id"] == r["task_id"]
                        and int(mark["seed"]) == r["seed"] and mark["arm_policy"] == r["policy"]
                        and all(int(mark["arm_"+k]) == ibs[k] for k in ("N","F","Q")), "wrong IBS score row")
                ibs["correct"] = int(mark["arm_correct"])
            per_case[i] = dict(control=frontier(a,mask), treatment=frontier(b,mask), ibs=ibs,
                               historical_sha256=digest(historical))
    require(sorted(per_case) == sorted(ids) and len(ids) == n, "incomplete panel")
    def totals(subset):
        return {k:compact([per_case[i][k] for i in subset]) for k in ("control","treatment","ibs")}
    out = dict(offer=q, requests=n, indices=sorted(ids), seals=seals,
               historical_sha256=digest("".join(per_case[i]["historical_sha256"] for i in sorted(ids)).encode()),
               arms=totals(ids))
    if n == 90:
        groups = dict(full=range(90), original30=range(30), new60=range(30,90),
                      external84=sorted(set(range(90))-set(SIX)), screen6=SIX)
        out["cohorts"] = {group:totals(subset) for group, subset in groups.items()}
        out["rescued"] = [i for i in sorted(ids) if per_case[i]["treatment"]["correct"] > per_case[i]["control"]["correct"]]
        out["lost"] = [i for i in sorted(ids) if per_case[i]["treatment"]["correct"] < per_case[i]["control"]["correct"]]
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q", choices=(4,8,16,32), type=int, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--full",action="store_true")
    p.add_argument("--ibs-scores",type=Path,help="Frozen paired score CSV; required for publishing all 90")
    p.add_argument("raw", type=Path,nargs="+")
    args=p.parse_args()
    ids=list(range(90)) if args.full else list(SIX)
    require(not args.full or args.ibs_scores is not None, "missing frozen IBS marks")
    marks = None
    if args.ibs_scores:
        with args.ibs_scores.open() as f:
            rows = [row for row in csv.DictReader(f) if row["window"] == "90"]
        marks = {int(row["index"]):row for row in rows}
        require(len(rows) == len(marks) == 90, "incomplete or duplicate historical marks")
    out = run(args.q,args.raw,args.history,ids,len(ids),marks)
    if args.ibs_scores:
        out["historical_scoring_sha256"] = digest(args.ibs_scores.read_bytes())
    print(json.dumps(out,indent=2,sort_keys=True))
