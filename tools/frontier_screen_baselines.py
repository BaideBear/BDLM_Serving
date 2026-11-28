"""Rebuild a common-case screen with archived hard-capped IBS and decoder-only TE."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

PANEL = (7, 13, 25, 33, 55, 71)


def read(p):
    return json.loads(p.read_bytes())


def compact(r):
    return {k:r[k] for k in ("N","F","Q","correct")}


def metrics(rows):
    return dict(correct=sum(r["correct"] for r in rows), cases=len(rows),
                macro_TPF=mean(r["N"]/r["F"] for r in rows),
                pooled_TE=sum(r["N"] for r in rows)/sum(r["Q"] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ("N","F","Q")})


def screen(a):
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.evaluation.scoring import score
    tasks = load_tasks(a.samples)
    d = a.samples.parent
    output = {}
    for model,q in (("llada",8),("llada",16),("gemma",32),("gemma",64)):
        arms = {k:{} for k in ("stock","window","historical_ibs")}
        for i in PANEL:
            policy = f"optcap_ibs_{q}" if model=="llada" else f"ibs_cap_{q}"
            dirname = "llada21-optimus-hardcap-endpoints" if model=="llada" else "gemma-fixed-caps-q32q64-v1"
            p = d/dirname/f"{i:02d}-{policy}.json"
            b = read(p)
            assert (b["index"],b["task_id"],b["seed"]) == (i,tasks[i]["task_id"],tasks[i]["seed"])
            if model == "gemma":
                pre, *calls = b["events"]
                assert pre[0] == "encoder"
                dec = [w for typ,w in calls if typ == "decoder"]
                assert len(calls) == b["generation_forwards"]
            else:
                dec = [c["physical_rows"] for e,c in zip(b["events"],b["calls"],strict=True) if e["phase"]!="prefill"]
                assert len(dec) == b["generation_forwards"]
            assert 0 < min(dec) <= max(dec) <= q
            arms["historical_ibs"][i] = dict(N=b["output_tokens"],F=b["generation_forwards"],Q=sum(dec),
                                             correct=bool(score(b["output_text"],tasks[i])["correct"]),
                                             sha256=sha256(p.read_bytes()).hexdigest())
            if model == "gemma":
                item, = (v for v in read(a.gemma/("A0" if q==32 else "A2")/"frozen-six.json")["cases"] if v["index"]==i)
                for arm in ("stock","window"):
                    arms[arm][i] = compact(item[arm])
            elif q==8:
                item = read(a.llada8/f"case-{i:02d}.json")
                for arm in ("stock","window"):
                    arms[arm][i] = compact(item[arm])
            else:
                rows = list(map(json.loads,a.llada16.read_text().splitlines()))
                for key,arm in (("cold_first","stock"),("frontier_window","window")):
                    item, = (r for r in rows if (r["index"],r["arm"])==(i,key))
                    arms[arm][i] = compact(item)
        output[f"{model}_{q}"] = dict(rows=arms, summary={k:metrics(list(v.values())) for k,v in arms.items()})
    return output


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("samples","gemma","llada8","llada16"):
        p.add_argument("--"+k,type=Path,required=True)
    print(json.dumps(screen(p.parse_args()),sort_keys=True,separators=(",",":")))
