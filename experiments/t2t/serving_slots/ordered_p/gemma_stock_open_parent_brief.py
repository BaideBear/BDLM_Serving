"""Build a compact closeout from sealed n164 paired receipts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from gemma_stock_open_parent_full_verify import GPU, QUAL, BILLS, pair
from gemma_q32_mother import need, signature


PANEL_MANIFEST = "2e67d12f5045d486d1676a4b9cd35718b0791ad1b2a3c81fdec86a27bd773e62"
PANEL_SAMPLES = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"


def check_panel(root, gold):
    raw = (root / "audit" / "frozen90-manifest.json").read_bytes()
    need(sha256(raw).hexdigest() == PANEL_MANIFEST, "panel registration")
    reg = json.loads(raw)
    need(reg["samples_sha256"] == PANEL_SAMPLES and
         [r["index"] for r in reg["samples"]] == list(range(90)), "wrong frozen panel")
    for row in reg["samples"]:
        need(gold[str(row["index"])]["identity"] ==
             {k: row[k] for k in ("index", "seed", "dataset", "task_id")}, "panel identity")


def trace_costs(steps):
    """Auxiliary L counters only: never modify a pair/progress record."""
    mixed_keys = ("calls", "cases", "decoder_Q", "head_Q", "head_sampled_Q",
                  "tail_Q", "tail_sampled_Q", "tail_refresh_Q")
    costs = {name: Counter(dict.fromkeys(mixed_keys, 0)) for name in ("mixed_sparse", "mixed_drain")}
    ledger = costs["other"] = Counter(dict.fromkeys((
        "open_F", "open_Q", "rebuild_F", "rebuild_Q", "drain_F", "resident_tail_drain_F",
        "resident_tail_spare_drain_F", "resident_tail_spare_drain_Q"), 0))
    tail = None
    for e in steps:
        route, parts = e["route"], e["parts"]
        if route == "drain":
            ledger["drain_F"] += 1
            if tail is not None:
                room = e["offer"] - len(parts[0]["rows"])
                ledger["resident_tail_drain_F"] += 1
                ledger["resident_tail_spare_drain_F"] += int(room > 0)
                ledger["resident_tail_spare_drain_Q"] += room
        if len(parts) == 2:
            h, c = parts
            need(route in ("sparse", "drain") and tail == c["ordinal"] == h["ordinal"] + 1,
                 "mixed cost route/ordinals")
            hq, cq, hs, cs = (len(p[k]) for p, k in
                              ((h,"rows"), (c,"rows"), (h,"sampled"), (c,"sampled")))
            need(0 < cq <= e["offer"] - hq and hq + cq == e["decoder_Q"] and
                 all(len(set(p["sampled"])) == len(p["sampled"]) and set(p["sampled"]) <= set(p["rows"])
                     for p in parts), "mixed cost rows")
            bucket = costs["mixed_" + route]
            bucket.update(calls=1, decoder_Q=e["decoder_Q"], head_Q=hq, head_sampled_Q=hs,
                          tail_Q=cq, tail_sampled_Q=cs, tail_refresh_Q=cq-cs)
            bucket["cases"] = 1
        if route in ("open32", "rebuild"):
            prefix = "open" if route == "open32" else "rebuild"
            ledger[prefix+"_F"] += e["decoder_F"]
            ledger[prefix+"_Q"] += e["decoder_Q"]
        if route == "open32":
            tail = e["opened"]
        if e["encoded"] or e["discarded"]:
            tail = None
    return costs


def summarize_costs(records):
    result = {name: {key: sum(r[name][key] for r in records) for key in first}
              for name, first in records[0].items()}
    if result["mixed_drain"]["calls"]:
        result["drain_observation"] = "mixed drain observed"
    elif not result["other"]["resident_tail_spare_drain_F"]:
        result["drain_observation"] = "no eligible drain: no drain with both a resident successor and spare head rows"
    else:
        result["drain_observation"] = "resident successor and spare head rows observed; no actual borrowing"
    return result


def check_source(folder, expected):
    manifest = folder/"stage.sha256"
    need(sha256(manifest.read_bytes()).hexdigest() == expected, "source manifest")
    for line in manifest.read_text().splitlines():
        checksum, name = line.split()
        need(Path(name).name == name and sha256((folder/name).read_bytes()).hexdigest() == checksum,
             "source content: "+name)


def replay(root, phase, stream_name, gold, *, l_costs=None):
    seal_path = root/f"{phase}-verify.json"
    seal = json.loads(seal_path.read_bytes())
    check_source(root/"src-r2", seal["manifest"])
    indices = QUAL if phase == "full-qual" else list(range(90))
    need(seal["valid"] and indices == seal["indices"], "incomplete seal")
    seen, rows, signatures = [], [], {}
    pending = None
    raw = sha256()
    with (root/stream_name).open("rb") as f:
        for line in f:
            raw.update(line)
            if not line.startswith(b'{"kind":'):
                continue
            r=json.loads(line)
            if r["kind"]=="loaded":
                need(not seen and r["uuid"] == GPU, "GPU identity")
            if r["kind"]!="arm":
                continue
            i, side = r["index"], r["arm"]
            need(i==indices[len(seen)] and r["mode"]==phase, "sequence")
            if i in QUAL:
                signatures[i,side]=signature(r["receipt"])
            if side=="S":
                need(pending is None,"duplicate S")
                pending=r["receipt"]
            else:
                need(side=="L" and pending is not None,"no S for L")
                rows.append(pair(pending,r["receipt"],gold[str(i)]))
                if l_costs is not None:
                    l_costs[i] = trace_costs(r["receipt"]["trace"]["steps"])
                seen.append(i)
                pending=None
    need(raw.hexdigest()==seal["raw_sha256"] and seen==indices and pending is None,"raw seal mismatch")
    progress = [json.loads(line) for line in (root/f"{phase}-progress.jsonl").read_text().splitlines()]
    need(rows==progress, "progress does not replay")
    return rows, signatures, seal


def stats(group):
    out={}
    for side in ("S","L"):
        records=[r[side] for r in group]
        totals={k:sum(r[k] for r in records) for k in BILLS}
        out[side]=dict(**totals, sumN=totals["N"], accuracy=totals["correct"]/len(group),
            macro_TPF=mean(r["N"]/r["F"] for r in records),pooled_decoder_TE=totals["N"]/totals["decoder_Q"])
    out.update(cases=len(group),exposed=sum(r["exposed"] for r in group),
               L_wins=[r["index"] for r in group if r["L"]["correct"] and not r["S"]["correct"]],
               L_losses=[r["index"] for r in group if r["S"]["correct"] and not r["L"]["correct"]])
    return out


def cohort_stats(rows):
    need([r["index"] for r in rows] == list(range(90)), "expected paired frozen indices 0..89")
    cohorts = dict(all90=stats(rows), original30=stats(rows[:30]), new60=stats(rows[30:]))
    for side in ("S", "L"):
        for k in BILLS:
            need(cohorts["all90"][side][k] == cohorts["original30"][side][k] + cohorts["new60"][side][k],
                 f"cohort totals: {side}.{k}")
    return cohorts


def report(root):
    gold=json.loads((root/"sealed-controls.json").read_bytes())
    check_panel(root, gold)
    _, qual_sigs, qual=replay(root,"full-qual","full-qual-r2.stream",gold)
    l_costs = {}
    rows,sigs,formal=replay(root,"full90","full90.stream",gold,l_costs=l_costs)
    need(sigs==qual_sigs and qual["manifest"]==formal["manifest"], "qualification rerun differs")
    cohorts=cohort_stats(rows)
    all90=cohorts["all90"]
    need(all(formal["totals"][side][k]==all90[side][k] for side in ("S","L") for k in BILLS),"totals")
    return dict(valid=True,phase="formal90",qualification_repeat_equal=True,model="gemma",q=32,p=[1,4],
                panel_sha256=PANEL_SAMPLES,samples_sha256=PANEL_SAMPLES,panel_hash_subject="frozen90 samples.json bytes",
                panel_manifest_sha256=PANEL_MANIFEST,paired=all90,cohorts=cohorts,
                opening_policy="sparse-plus-eligible-drain",policy_supports_mixed_drain=True,
                cost_scope="Formal L only. Mixed route is the head route. Tail refresh = projected but not sampled. "
                           "Resident tail + spare is a necessary condition, not an EOS or plan eligibility witness.",
                costs={name:summarize_costs([l_costs[i] for i in indices]) for name,indices in
                       (("all90",range(90)),("original30",range(30)),("new60",range(30,90)))},
                datasets={d:stats([r for r in rows if gold[str(r["index"])]["identity"]["dataset"]==d])
                          for d in sorted({v["identity"]["dataset"] for v in gold.values()})},
                physical_counts=formal["counts"],full90_raw_sha256=formal["raw_sha256"],
                full90_verify_sha256=sha256((root/"full90-verify.json").read_bytes()).hexdigest())


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    result=report(parser.parse_args().root)
    print(json.dumps(result,indent=2,allow_nan=False))
