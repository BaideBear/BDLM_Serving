"""Count measured row roles and edit opportunities on sealed LLaDA pairs and IBS."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

try:
    from .llada_frontier_threshold import SIX, audit_pair, require
except ImportError:
    from llada_frontier_threshold import SIX, audit_pair, require


def digest(blob):
    return sha256(blob).hexdigest()

# The only two outputs with lost shell exit codes. Pin the original bytes and
# the independent recovery records; never convert a recovery into a zero exit.
Q4_RECOVERY = {
    "A1": ("568d3d644c04b54a23254c7fd0255823dd56a1c9d43feceace1be7aaa1fdb951",
           "57878e3529b79298d5ac8e8d6d8120ac877623dcc102764d40c224e5984a081e",
           "792f81cfd864afec75c3388cf4aa72b194538603274b94bb1c9d9492debfbb20"),
    "A3": ("cad1067b80383f275015f390f163e7a93bb932daa946e13e60c2743ff6a3086b",
           "6749b26bc6deb0f241af3a06299ba61b852ab60acf0faa40a13dde502b4bfd4c",
           "e51bbe977519243c7f1e2355fcf1c94b68d5449e06d6880862a9fba84d29d65c"),
}

MIDPOINT = {
    8: ("A800:1", "30a22eb2d8a6f81d83da8fc4e563bc713ae131a46ad7b6930e71c71ac810721e",
        "q8-midpoint84", ("A800:1","A800:3")),
    16: ("A800:0", "f70f658fc676674603b2350e9ccc189f6a45a6a6bcb725d1a75e03cdf00667b6",
         "midpoint84", ("A800:0","A800:1","A800:3")),
}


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


def verify_seal(path, blob, content_only=False, cutoff=.8):
    folder = path.parent
    if content_only and not (folder/"pipeline.status").exists() and (folder/"content-replay.json").exists():
        registration = (folder/"registration.json").read_bytes()
        recovered = (folder/"content-replay.json").read_bytes()
        require(path.name == "progress.ndjson" and Q4_RECOVERY.get(folder.name) ==
                (digest(blob), digest(registration), digest(recovered)), "not an identified Q4 recovery")
        report = json.loads(recovered)
        reg = json.loads(registration)
        require(report["ok"] and report["problems"] == [] and report["original_pipeline_exit"] is None
                and report["original_exit_observed"] is False and report["cases"] == 42
                and report["case_indices"] == reg["indices"] and reg["offer"] == 4
                and reg["arms"] == {"control":.9,"treatment":.8}
                and report["registration_sha256"] == digest((folder/"registration.json").read_bytes()),
                "wrong independent content receipt")
        pairs=[json.loads(line) for line in blob.splitlines()]
        require([p["index"] for p in pairs] == reg["indices"], "unexpected replay membership")
        for pair, observed in zip(pairs, report["per_case"], strict=True):
            require(observed["ok"] and pair["gpu"] == observed["gpu"] == reg["gpu"]
                    and pair["pid"] == observed["model_pid"] and pair["index"] == observed["index"]
                    and audit_pair(pair["raw"],pair["mask_id"],4) == pair["first"], "independent replay differs")
        return dict(original_pipeline_exit=None, content_replay_sha256=digest(recovered))
    elif (folder/"complete.json").exists() and (folder/"handoff.ndjson").exists():
        seal = json.loads((folder/"complete.json").read_bytes())
        handoff = (folder/"handoff.ndjson").read_bytes()
        events = [json.loads(line) for line in handoff.splitlines()]
        require(seal["evidence"][path.name] == digest(blob) and
                seal["evidence"]["handoff.ndjson"] == digest(handoff) and
                any(e["phase"] == "worker_exit" and e["rc"] == 0 for e in events) and
                events[-1]["phase"] == "returned", "H800 seal or handoff differs")
    else:
        seal = json.loads((folder/"verified-summary.json").read_bytes())
        reg = json.loads((folder/"registration.json").read_bytes())
        require(reg["arms"] == {"control": .9, "treatment": cutoff}, "registered thresholds differ")
        require(seal["raw_sha256"] == digest(blob) and
                (folder/"pipeline.status").read_text().split() == ["0"]*3, "incomplete pipeline")
        if cutoff == .85:
            pairs = [json.loads(line) for line in blob.splitlines()]
            require(reg["offer"] in MIDPOINT
                    and seal["pairs"] == len(pairs) and [p["index"] for p in pairs] == reg["indices"]
                    and all(p["pid"] == seal["pid"] and p["gpu"] == reg["gpu"] for p in pairs),
                    "midpoint arm, worker or membership differs")
            pilot_board, pilot_sha, wave, boards = MIDPOINT[reg["offer"]]
            if reg["wave"] == "six":
                require(reg["board"] == pilot_board and reg["indices"] == list(SIX)
                        and digest(blob) == pilot_sha,
                        "not the registered midpoint screen")
            else:
                rest = [i for i in range(90) if i not in SIX]
                require(reg["wave"] == wave and reg["board"] in boards
                        and reg["indices"] == rest[boards.index(reg["board"])::len(boards)],
                        "not a registered midpoint confirmation")


def run(q, files, history, ids, n, ibs_scores=None, content_only=False, cutoff=.8):
    require(cutoff == .8 or (cutoff == .85 and q in MIDPOINT and n == 90 and not content_only),
            "midpoint requires sealed Q8 or Q16 full panel")
    if cutoff == .85:
        require(len(files) == len(MIDPOINT[q][3])+1 and all((p.parent/"pipeline.status").exists() and
                (p.parent/"verified-summary.json").exists() and not (p.parent/"complete.json").exists()
                for p in files), "midpoint requires all independently audited shards")
        screen = [p for p in files if json.loads((p.parent/"registration.json").read_bytes())["wave"] == "six"]
        require(len(screen) == 1, "missing midpoint pilot")
        require(all(json.loads((p.parent/"registration.json").read_bytes())["offer"] == q for p in files),
                "wrong midpoint offer")
        screen_sha = digest((screen[0].parent/"verified-summary.json").read_bytes())
        require(all(json.loads((p.parent/"registration.json").read_bytes())["parent_screen_sha256"] ==
                    screen_sha for p in files if p != screen[0]), "midpoint screen changed")
    package = {4:"low",8:"endpoints",16:"endpoints",32:"anchor"}[q]
    per_case, seals, missing_transport = {}, {}, {}
    for path in files:
        blob = path.read_bytes()
        if n == 90:
            exception = verify_seal(path, blob, content_only, cutoff)
            if exception:
                missing_transport[path.parent.name] = exception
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
    out = dict(offer=q, candidate_admission=cutoff, requests=n, indices=sorted(ids), seals=seals,
               historical_sha256=digest("".join(per_case[i]["historical_sha256"] for i in sorted(ids)).encode()),
               arms=totals(ids))
    if n == 90:
        out["missing_original_transport"] = missing_transport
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
    p.add_argument("--candidate-admission",type=float,choices=(.8,.85),default=.8)
    p.add_argument("--ibs-scores",type=Path,help="Frozen paired score CSV; required for publishing all 90")
    p.add_argument("--q4-content-replay", action="store_true",help="Allow the two identified Q4 content-only recoveries; their original pipeline status remains unknown")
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
    require(not args.q4_content_replay or (args.full and args.q==4), "recovery applies to Q4 full panel only")
    out = run(args.q,args.raw,args.history,ids,len(ids),marks,args.q4_content_replay,args.candidate_admission)
    if args.ibs_scores:
        out["historical_scoring_sha256"] = digest(args.ibs_scores.read_bytes())
    print(json.dumps(out,indent=2,sort_keys=True))
