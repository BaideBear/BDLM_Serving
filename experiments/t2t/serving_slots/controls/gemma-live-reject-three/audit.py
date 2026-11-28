"""Independent, token-free reduction of complete same-board six-pairs on n164."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from triple import SIX, digest

ROOT = Path("/data1/project_data/gx-erqw-20261123/results")


def audit_arm(record, excluded, applied):
    a, tape, m = record["arm"],record["tape"],record["stats"]
    assert len(tape) == len(a["events"]) == a["D"] and a["projection_widths_verified"] == 85
    window = []
    hits = []
    paid = steps = den = 0
    owed = {}
    for n,(e,t,pos) in enumerate(zip(a["events"],tape,a["physical_positions"],strict=True)):
        part, = e["parts"]
        assert n == t["tick"] == e["tick"] and t["block"] == part["ordinal"] and e["positions"] == pos == t["rows"]
        assert len(pos) == e["history_Q"] <= t["offer"] and part["dirty_before"] == t["dirty_before"]
        assert part["age_before"] == t["age"] and t["encoder_end"] == pos[0]-part["rows"][0]
        rows = set(part["rows"])
        for key,(tok,born) in list(owed.items()):
            b,r = key
            assert b == t["block"]
            if r in rows:
                assert r in part["dirty_before"]
                del owed[key]
                paid += 1
                steps += born+1 == n
        p = t["proof"]
        votes = {}
        if p:
            assert p["rows"] == part["sampled"]
            for r,old,v,prob,native in zip(p["rows"],p["old_bits"],p["drawn"],p["probs"],p["native"],strict=True):
                den += not old
                if not old and not native and v not in excluded and prob > .5:
                    votes[(t["block"],r)] = v
        window = (window + [votes])[-3:]
        agreed = {r for key,v in votes.items() if len(window)==3 and all(w.get(key)==v for w in window)
                  for _,r in [key]}
        assert agreed == set(p["extras"] if p else [])
        if agreed:
            assert p["generated_kv"][0] > 0 and len(p["generated_kv"][2]) == 64
            hits.append([n,sorted(agreed)])
            for r in agreed:
                idx = p["rows"].index(r)
                assert p["written_bits"][idx] == applied and (r in part["admitted"]) == applied
                if applied:
                    tok = p["drawn"][idx]
                    assert p["written_ids"][idx] == tok and r in part["dirty_after"]
                    owed[t["block"],r] = tok,n
    nhit=sum(len(rs) for _,rs in hits)
    assert not owed and paid == m.get("paid",0) == (nhit if applied else 0)
    assert den == m["measured_masks"] and nhit == m["opportunities"] and len(hits) == m["hit_ticks"]
    assert a["Q"] == sum(w for role,w in a["physical"] if role=="decoder")
    assert a["F"] == a["D"]+a["E"] and len(a["physical"]) == a["F"]+1
    met = record["metrics"]
    assert all(met[k]==a[k] for k in ("D","E","F","Q")) and met["N"]==sum(i not in excluded for i in a["ids"])
    return dict(metrics=met,hits=hits,paid=paid,paid_next=steps,den=den)


def main(b):
    parent=Path(__file__).resolve().parent
    path=parent/b/"raw.log"
    assert (path.parent/"relay.exit").read_text().strip()=="0"
    raw=path.read_bytes()
    data=[json.loads(l[8:]) for l in raw.splitlines() if l.startswith(b"RECEIPT ")]
    start,*records,done=data
    assert start["kind"]=="start" and start["cases"]==SIX and done["kind"]=="complete"
    assert start["reference_sha"]==sha256((parent/"registration.json").read_bytes()).hexdigest()
    assert f"RELEASE rc=0 board={start['board']} apps='' lock=closed".encode() in raw
    obs={r["index"]:r for r in records if r["kind"]=="control"}
    cases={r["index"]:r for r in records if r["kind"]=="case"}
    gate,=[r for r in records if r["kind"]=="gate"]
    assert list(obs)==SIX and list(cases)==(SIX if gate["passed"] else [])
    assert len(records)==len(obs)+len(cases)+1 and done["treatments"]==len(cases) and done["controls"]==6
    with (ROOT/"gemma-q128-live-agreement-a3-QM86IUzQ/raw.log").open() as f:
        excluded=set(next(r["excluded"] for l in f if l.startswith("RECEIPT ") and
                          (r:=json.loads(l[8:]))["kind"]=="case"))
    rows=[]
    for i in SIX:
        o=obs[i]
        row=dict(index=i,stock=audit_arm(o,excluded,False))
        if i in cases:
            c=cases[i]
            row.update(triple=audit_arm(c,excluded,True),same_ids=c["same_ids"],fork=c["fork"])
            assert c["stock"]==o["metrics"] and c["same_ids"]==(o["arm"]["ids"]==c["arm"]["ids"])
            h=row["triple"]["hits"]
            if h:
                j,rs=h[0]
                assert (j,rs)==(c["fork"]["tick"],c["fork"]["rows"]) and h[0]==row["stock"]["hits"][0]
                assert o["tape"][:j]==c["tape"][:j] and o["arm"]["events"][:j]==c["arm"]["events"][:j]
                p,q=o["tape"][j],c["tape"][j]
                assert all(p[k]==q[k] for k in p if k!="proof")
                assert all(p["proof"][k]==q["proof"][k] for k in p["proof"] if k not in ("written_bits","written_ids"))
                assert p["proof"]["generated_kv"]==q["proof"]["generated_kv"]
                row["fork"]["kv_layers"]=p["proof"]["generated_kv"][0]
            else:
                assert c["fork"] is None and row["same_ids"] and o["tape"]==c["tape"]
        rows.append(row)
    assert gate["passed"]==(sum(bool(r["stock"]["hits"]) for r in rows)>=2)
    summary={}
    for key in ("stock","triple"):
        if key not in rows[0]:continue
        arms=[r[key] for r in rows];mets=[r["metrics"] for r in arms]
        s={k:sum(m[k] for m in mets) for k in ("correct","N","D","E","F","Q")}
        s.update(macro_TPF=sum(m["N"]/m["F"] for m in mets)/len(mets),TE=s["N"]/s["Q"],
                 peak=max(m["max_q"] for m in mets),measured_masks=sum(a["den"] for a in arms),
                 exposed=sum(bool(a["hits"]) for a in arms),hit_ticks=sum(len(a["hits"]) for a in arms),
                 hit_rows=sum(len(rs) for a in arms for _,rs in a["hits"]),paid=sum(a["paid"] for a in arms),
                 paid_next=sum(a["paid_next"] for a in arms))
        summary[key]=s
    print(json.dumps(dict(start=start,gate=gate,summary=summary,rows=rows,raw_sha256=sha256(raw).hexdigest(),
                          identically_delivered=[r["index"] for r in rows if r.get("same_ids")],
                          relay_rc=0,release_confirmed=True),indent=2))


if __name__=="__main__":
    main(sys.argv[1])
