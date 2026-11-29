"""Summarize matched first-OPEN forks; require both complete lanes and sealed L parents."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from .llada_open_visibility import B, H, SAMPLES_SHA, SUITE, need, signed


def effect_ok(e, before, after):
    w=e["writes"]
    need(set(w)=={"added","removed","replaced"} and
         all(type(x) is int and 0 <= x <= B for x in w.values()) and
         before+w["added"]-w["removed"]==after and
         w["replaced"]<=before-w["removed"] and 0<=e["top1_changed"]<=B and
         isfinite(e["max_abs"]) and e["max_abs"]>=0 and
         (not e["logits_equal"] or (e["max_abs"]==e["top1_changed"]==sum(w.values())==0)),
         "Inconsistent logit or sampled-write difference")


def tally(rows):
    c=Counter(cases=len(rows), exposed=0, over_regular_q=0, debt_rows=0,
              hidden_matches_stock_logits=0, hidden_matches_stock_writes=0,
              visibility_changes_logits=0, visibility_changes_top1_cases=0,
              visibility_changes_writes=0, visibility_changes_writes_exact_logits_bridge=0,
              visibility_changes_writes_matched_writes_bridge=0, visibility_changed_top1_rows=0)
    for r in rows:
        if not r["exposed"]:
            continue
        c["exposed"]+=1
        need(r["deterministic_repeat"] is True and r["head_kv_equal"] is True
             and 0<r["debt"]<=B and r["stock_Q"]==B
             and r["hidden_Q"]==r["visible_Q"]==B+r["debt"] and
             type(r["debt_over_regular_Q"]) is bool and
             r["debt_over_regular_Q"]==(r["debt"]>r["q"]), "Invalid matched fork geometry")
        for a,b in (("stock","hidden"),("stock","visible"),("hidden","visible")):
            before,after=(r[k+"_writes"] for k in (a,b))
            need(0<=before<=B and 0<=after<=B,"Bad write population")
            effect_ok(r[a+"_to_"+b],before,after)
        shape=r["stock_to_hidden"]
        vis=r["hidden_to_visible"]
        matches=not any(shape["writes"].values())
        changed=any(vis["writes"].values())
        c.update(debt_rows=r["debt"],over_regular_q=int(r["debt_over_regular_Q"]),
                 hidden_matches_stock_logits=int(shape["logits_equal"]),
                 hidden_matches_stock_writes=int(matches),
                 visibility_changes_logits=int(not vis["logits_equal"]),
                 visibility_changes_top1_cases=int(vis["top1_changed"]>0),
                 visibility_changed_top1_rows=vis["top1_changed"],
                 visibility_changes_writes=int(changed),
                 visibility_changes_writes_exact_logits_bridge=int(shape["logits_equal"] and changed),
                 visibility_changes_writes_matched_writes_bridge=int(matches and changed))
    return dict(c)


def seal(root, parents=H):
    source=sha256(Path(__file__).with_name("llada_open_visibility.py").read_bytes()).hexdigest()
    by_q={q:[] for q in (4,8,16)}
    hashes={}
    for lane in ("H0","H4"):
        s,hashes[lane]=signed(root/lane/"complete.json")
        indices=range(0 if lane=="H0" else 1,90,2)
        need(s["schema"]==SUITE and s["lane"]==lane and s["source_sha256"]==source and
             s["sample_sha256"]==SAMPLES_SHA and
             set(s["cases"])=={f"q{q}-{i:02d}.json" for q in by_q for i in indices},
             "Wrong suite, code or incomplete lane")
        for q,rows in by_q.items():
            ps,ph=signed(parents/lane/f"q{q}"/"complete.json")
            for i in indices:
                name=f"q{q}-{i:02d}.json"
                r,_=signed(root/lane/name,s["cases"][name])
                refname=f"{i:02d}-L.json"
                p,digest=signed(parents/lane/f"q{q}"/refname,ps["cases"][refname])
                first=next((e for e in p["trace"] if e.get("open",{}).get("kind")=="tail"),None)
                need(r["parent_seal_sha256"]==ph and r["parent_sha256"]==digest and
                     (r["schema"],r["source_sha256"],r["lane"],r["index"],r["q"])==
                     (SUITE,source,lane,i,q) and p["index"]==i and
                     (first is not None)==r["exposed"] and
                     (first is None or (r["debt"]==len(first["dirty_before"]) and
                      r["stock_writes"]==len(first["updates"]) and r["open_F"]==first["F_index"])),
                     "Mismatch with sealed original first OPEN")
                rows.append(r)
    return dict(schema=SUITE+"-summary",sample_sha256=SAMPLES_SHA,source_sha256=source,
                lane_sha256=hashes,unit="one first tail OPEN per exposed request and regular Q",
                cohorts={q:{k:tally([r for r in rows if lo<=r["index"]<hi]) for k,lo,hi in
                            (("all90",0,90),("original30",0,30),("new60",30,90))}
                         for q,rows in by_q.items()})


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    print(json.dumps(seal(ap.parse_args().root),indent=2,allow_nan=False))
