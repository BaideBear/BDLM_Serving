"""Remove OPEN charges on the recorded trajectory only; never estimate a new trajectory."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


def check(ok, why):
    if not ok:
        raise ValueError(why)


def source(path, expected=None):
    b = path.read_bytes()
    if expected is not None:
        check(sha256(b).hexdigest() == expected, f"changed receipt: {path}")
    return json.loads(b)


def project(i, s, l, early, boundary=0, rebuild=0):
    check(type(i) is int and all(type(x) is int and x >= 0 for x in (early, boundary, rebuild))
          and l["F"] > early+boundary+rebuild and s["F"] > 0
          and min(s["N"],l["N"]) >= 0, "invalid measured call partition")
    return dict(i=i, ns=s["N"], fs=s["F"], nl=l["N"], fl=l["F"],
                cs=s["correct"], cl=l["correct"], early=early, boundary=boundary, rebuild=rebuild)


def diagnostic(rows):
    s=mean(r["ns"]/r["fs"] for r in rows)
    counter={}
    for label, credit in (("measured",()),("free_early",("early",)),
                          ("free_all_open",("early","boundary")),
                          ("free_all_open_and_rebuild",("early","boundary","rebuild"))):
        ratios=[]
        win=tie=0
        for r in rows:
            f=r["fl"]-sum(r[k] for k in credit)
            ratios.append(r["nl"]/f)
            a,b=r["nl"]*r["fs"],r["ns"]*f
            win+=a>b
            tie+=a==b
        counter[label]=dict(macro_TPF=mean(ratios),wins=win,ties=tie,losses=len(rows)-win-tie)
    return dict(cases=len(rows),S_macro_TPF=s,S_correct=sum(r["cs"] for r in rows),
                L_correct=sum(r["cl"] for r in rows),
                charges={k:sum(r[k] for r in rows) for k in ("early","boundary","rebuild")},
                delta_F=sum(r["fl"]-r["fs"] for r in rows), L=counter)


def summarize(rows, controls):
    rows=sorted(rows,key=lambda r:r["i"])
    check([r["i"] for r in rows]==list(range(90)), "require unique full frozen90")
    out={}
    for co,rr in dict(all90=rows,original30=rows[:30],new60=rows[30:]).items():
        d=diagnostic(rr)
        s,l=controls(co)
        check(d["S_correct"]==s["correct"] and d["L_correct"]==l["correct"] and
              isclose(d["S_macro_TPF"],s["macro_TPF"],rel_tol=1e-12) and
              isclose(d["L"]["measured"]["macro_TPF"],l["macro_TPF"],rel_tol=1e-12),
              "did not reproduce sealed comparison")
        out[co]=d
    return out


def llada_small(pairs,q):
    proof=source(pairs/"work-reports-v1"/f"q{q}.json")
    rows=[]
    for lane,sha in proof["shard_seals"].items():
        root=pairs/lane/f"q{q}"
        seal=source(root/"complete.json",sha)
        for i in range(int(lane=="H4"),90,2):
            names=(f"{i:02}-S.json",f"{i:02}-L.json")
            s,l=(source(root/name,seal["cases"][name]) for name in names)
            check(s["index"]==l["index"]==i and s["input_sha256"]==l["input_sha256"] and
                  s["seed"]==l["seed"] and s["arm"]=="S" and l["arm"]=="L" and
                  s["OPEN_F"]==s["rebuild_F"]==l["rebuild_F"]==0 and
                  l["OPEN_F"]==l["boundary_OPEN_F"]+l["early_OPEN_F"], "unpaired LLaDA")
            rows.append(project(i,s,l,l["early_OPEN_F"],l["boundary_OPEN_F"]))
    def controls(co):
        p=proof["cohorts"][co]["paired"]["L-S"]
        return p["comparator"],p["candidate"]
    return summarize(rows,controls)


def sealed_stream(path,sha,consume):
    h=sha256()
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            if line.startswith(b'{"kind":'):
                consume(json.loads(line))
    check(h.hexdigest()==sha,"source stream differs from seal")


def llada_b(folder):
    p=source(folder/"formal-frozen90-seal.json")
    check(p["status"]=="complete" and p["verified_count"]==90 and p["exit"]==[0,0], "unsealed B")
    rows=[]
    def consume(r):
        if r["kind"]=="case":
            i=r["index"]
            check(r["case_sha256"]==p["case_hashes"][str(i)],"changed B case")
            s,l=(r["arms"][a] for a in ("S","L"))
            rows.append(project(i,s,l,l["tail_OPEN_F"],l["boundary_OPEN_F"],l["rebuild_F"]))
    sealed_stream(folder/p["raw_name"],p["raw_sha256"],consume)
    return summarize(rows,lambda co:tuple(p["cohorts"][co][a] for a in ("S","L")))


def gemma_b(folder):
    p=source(folder/"rollup.json")
    check(p["pairs"]["same_task_seed_input"]==90 and p["qa"]["diagnostics_in_formal"] is False,
          "unsealed Gemma B")
    rows=[]
    formal=False
    def consume(r):
        nonlocal formal
        if r["kind"]=="start":
            formal=r["mode"]=="frozen90"
        if r["kind"]=="case" and formal:
            s,l=(r["arms"][a] for a in ("S","L"))
            check(s["open_F"]==s["rebuild_F"]==l["counts"]["boundary"]==0, "not native paired")
            rows.append(project(r["index"],s,l,l["open_F"],rebuild=l["rebuild_F"]))
    sealed_stream(folder/"controlled-and-frozen90.log",p["receipt_sha"]["log"],consume)
    return summarize(rows,lambda co:tuple(p[a]["cohorts"][co] for a in ("S","L")))


def gemma_small(folder,q):
    """Read completed eligible-drain runs, never the sparse-only qualification."""
    rows=[]
    if q==64:
        p=source(folder/"verified.json")
        check(p["status"]=="verified" and p["opening_policy"]=="sparse-plus-eligible-drain",
              "wrong Q64 run")
        def consume(r):
            if r["kind"]=="case":
                l=r["L"]
                early=sum(e["route"]=="open32" for e in l["trace"])
                rebuild=sum(e["route"]=="rebuild" for e in l["trace"])
                check(len(l["opened"])==early and r["S"]["input_sha256"]==l["out"]["input_sha256"],
                      "Q64 open or input mismatch")
                rows.append(project(r["index"],r["S"],l["out"],early,rebuild=rebuild))
        sealed_stream(folder/"formal90.stream",p["sha256"],consume)
    elif q==128:
        p=source(folder/"seal/gemma-q128-open32-summary.json")
        check(p["exit_codes"]==dict(worker=0,archive=0) and p["policy"]=="open32+sparse-and-drain",
              "wrong Q128 run")
        def consume(r):
            if r["kind"]=="q128-L-case":
                c=r["counts"]
                early=c.get("open32_F",0)
                check(len(r["opened"])==early,"Q128 open mismatch")
                rows.append(project(r["i"],r["S"],r["L"],early,rebuild=c.get("rebuild_F",0)))
        sealed_stream(folder/"progress.log",p["stream_sha256"],consume)
    else:
        raise ValueError("unsupported receipt format")
    return summarize(rows,lambda co:tuple(p["cohorts"][co][a] for a in ("S","L")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    ordered=args.results/"ordered-mask-right-prefix-1130-v1"
    small=args.results/"ordered-open32-paired-h-v1"
    out={"llada21_Q32_strong":llada_b(ordered/"llada-bridge32-qual-A3-idx01"),
         "gemma_Q256_native":gemma_b(ordered/"gemma-q256-true-native-A1-l-r1")}
    for q,root,seal in ((64,ordered/"gemma-open32-A0-q64/formal90-r5.PjQoi4OW","verified.json"),
                        (128,ordered/"gemma-q128-open32-A3-v3","seal/gemma-q128-open32-summary.json")):
        if (root/seal).is_file():
            out[f"gemma_Q{q}"]=gemma_small(root,q)
    for q in (4,8,16):
        if (small/"work-reports-v1"/f"q{q}.json").is_file():
            out[f"llada21_Q{q}"]=llada_small(small,q)
    print(json.dumps(dict(interpretation="Accounting sensitivity at unchanged measured L outputs; "
                          "not inference performance, recovered accuracy or a bound on a changed policy.",
                          contrasts=out),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
