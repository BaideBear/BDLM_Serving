"""Reduce validated n164 closing pairs, without exporting prompts, answers or traces."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


HISTORY = {
    64: ("gemma-live-q32q64-close-prefix-confirm84-v1/verified90-both.json",
         "0926efdde6945a8556494f5d1aaf9a841350a53ebc1cb88c1e235dc82f0f03b9"),
    128: ("gemma-live-q128-close-prefix-confirm84-v1/verified90.json",
          "4ade4ef8e01c4942ef4c27488589d6618a012742750cb7fba1437e7771990ef2"),
}
Q32_SHA = "c0d4c32ecec37f3c7f3e21db80e72f1b96d636f5a54514fd89ae976cffe323d7"
PARTS = {"all90": slice(None), "original30": slice(0, 30), "new60": slice(30, None)}


def require(test, message):
    if not test:
        raise ValueError(message)


def fold(rows):
    def arm(key):
        a = [r[key] for r in rows]
        t = {k:sum(v[k] for v in a) for k in ("N","F","Q","correct")}
        require(all(v["N"] >= 0 and 0 < v["F"] and 0 < v["Q"] for v in a), "bad bill")
        return dict(t, macro_TPF=mean(v["N"]/v["F"] for v in a), decoder_TE=t["N"]/t["Q"])
    return dict(off=arm("off"), on=arm("on"), cases=len(rows),
                changed_ids=sum(r["changed_ids"] for r in rows),
                on_only=sum(r["on"]["correct"] and not r["off"]["correct"] for r in rows),
                off_only=sum(r["off"]["correct"] and not r["on"]["correct"] for r in rows))


def point(q, path, expected_sha, panel):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected_sha, f"wrong Q{q} receipt")
    data = json.loads(raw)
    if q==64:
        data = data["lanes"]["A2"]
        require((data["q"],data["den"],data["physical_verified"]) == (64,4,True), "wrong Q64 pair")
    if q==128:
        require(data["physical_verified"] and not data["invalid"] and
                data["cohorts"]["all90"]["valid_pairs"] == 90, "incomplete Q128")
    if q==32:
        require(set(data["lifecycle"]) == {"H0","H4"}, "unsealed Q32 pair")
        for lane, life in data["lifecycle"].items():
            d = path.parent/lane
            require(all((d/f"{k}.exit").read_text().strip()=="0" for k in ("worker","launcher"))
                    and sha256((d/"stdout.ndjson").read_bytes()).hexdigest()==life["stdout_sha256"],
                    "Q32 lifecycle mismatch")
            reg=json.loads((d/"preflight.ndjson").read_bytes())
            require(reg["q"]==32 and reg["p"]==[1,4] and reg["opens"] is False and
                    reg["samples"]==panel["samples_sha256"] and reg["gpu"]==life["gpu_uuid"],
                    "Q32 controls do not match")
    rows = []
    source_rows=data["rows"] if q==32 else [v for _,v in sorted(data["pairs"].items(),key=lambda t:int(t[0]))]
    require([r["index"] for r in source_rows]==list(range(90)), "not the complete panel")
    for i,r in enumerate(source_rows):
        if q==64:
            require(all(r["identity"][k]==panel["samples"][i][k] for k in ("task_id","seed","dataset")),
                    "frozen identity drift")
        def arm(k):
            a=r[k]
            return dict(N=a["N"], F=a["F"], Q=a["Q" if q==128 else "decoder_Q"], correct=a["correct"])
        same = not r["changed_ids"] if q==32 else (
            r["ids_equal"] if q==128 else r["id_sha256"]["control"]==r["id_sha256"]["treatment"])
        rows.append(dict(index=i, changed_ids=not same, off=arm("off" if q==32 else "control"),
                         on=arm("on" if q==32 else "treatment")))
    cohorts={c:fold(rows[ix]) for c,ix in PARTS.items()}
    for c,s in cohorts.items():
        reference=data["frozen90" if c=="all90" else c] if q==32 else data["cohorts"][c]
        for armname,legacy in (("off","control"),("on","treatment")):
            t=s[armname]
            a=reference[armname if q==32 else legacy]
            require(all(t[k]==a[k] for k in ("N","F","correct"))
                    and t["Q"]==a["Q" if q==128 else "decoder_Q"]
                    and isclose(t["macro_TPF"],a["TPF" if q==32 else "macro_TPF"])
                    and isclose(t["decoder_TE"],a["pooled_TE" if q==64 else "TE"]), "summary mismatch")
    return dict(q=q,p=[1,4],source=path.parent.name+"/"+path.name,sha256=expected_sha,
                cohorts=cohorts,rows=rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results",type=Path)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("--q32",type=Path)
    a=ap.parse_args()
    panel=json.loads(a.manifest.read_bytes())
    sources={q:(a.results/p,h) for q,(p,h) in HISTORY.items()}
    if a.q32:
        sources[32]=(a.q32,Q32_SHA)
    print(json.dumps(dict(samples_sha256=panel["samples_sha256"],
                          points=[point(q,*sources[q],panel) for q in sorted(sources)]),
                     separators=(",",":"),allow_nan=False))
