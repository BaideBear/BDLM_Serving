"""Compare the two historical endpoints and the six GPU replays. No model execution."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys


PANEL = (16, 24, 25, 29, 41, 86)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stream(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def report(run, same_source):
    results = run.parent
    original = results/"gemma-live-q128-a3-frozen90-7iDh2EqM"
    h_old = results/"gemma-live-q128-frozen90-h0-torch29-v1-r2"
    v_old = results/"gemma-combined-sparse-h0.q128.oWm7WLQl/H0/Q128"
    reg = json.loads((original/"summary.json").read_bytes())
    logs = (original/"raw.log").read_bytes()
    require(sha256(logs).hexdigest() == reg["raw_sha256"], "original log changed")
    aa = {}
    for line in logs.splitlines():
        if line.startswith(b"RECEIPT "):
            r = json.loads(line[8:])
            if r.get("live") and r.get("index") in PANEL:
                aa[r["index"]] = r["live"]
    aa2, hh2 = ({r["index"]: r for r in stream(path)}
                for path in (run/"a2.ndjson", same_source/"H0/events.ndjson"))
    require(set(aa) == set(aa2) == set(hh2) == set(PANEL), "incomplete replay")
    scores, rows = [], []
    for i in range(90):
        a = reg["rows"][i]
        h = json.loads((h_old/f"case-{i:02d}.json").read_bytes())
        v = json.loads((v_old/f"{i:02d}.json").read_bytes())
        require(all(a[k] == h["summary"][k] == v[k] for k in ("index", "seed", "task_id")), "mismatched task")
        scores.append(tuple(int(x) for x in (a["live"]["correct"], h["score"]["correct"], v["correct"])))
        if i not in PANEL:
            continue
        s, f, z = (json.load(gzip.open(run/f"H0/{i:02d}-{arm}.json.gz")) for arm in ("S", "fused", "fixed"))
        ar, hr = aa2[i], hh2[i]
        require(ar["input_sha256"] == hr["input_sha256"] == v["input_sha256"] and
                ar["seed"] == hr["seed"] == v["seed"] and ar["task_id"] == hr["task_id"] == v["task_id"],
                "new input mismatch")
        require(ar["ids"] == digest(aa[i]["ids"]) and ar["steps"] == digest(aa[i]["events"]) and
                ar["correct"] == a["live"]["correct"], "original A3 replay differs")
        require(hr["ids"] == digest(h["output_ids"]) == digest(s["ids"]) and
                hr["steps"] == digest(h["events"]) and hr["correct"] == s["score"]["correct"],
                "identical-source H0 replay differs from archived H0 S")
        require(z["receipt"] == v and f["frames"] == z["frames"] and f["ids"] == z["ids"] and
                f["receipt"] == z["receipt"], "H0 fused and formal are not identical")
        a0, h0 = ar["first3"][0], hr["first3"][0]
        require(a0["input"] == h0["input"] == s["frames"][0]["input"] and
                aa[i]["events"][0]["positions"] == s["frames"][0]["rows"] and
                a0["rng_before"] == h0["rng_before"] == s["frames"][0]["rng_sc"][0]["before"][0] and
                h0["top"] == s["frames"][0]["top"] and len(a0["top"]) == len(h0["top"]) == 128,
                "first-forward boundary failed")
        k = next(j for j,(x,y) in enumerate(zip(aa[i]["events"],h["events"]))
                 if x["parts"][0]["admitted"] != y["parts"][0]["admitted"])
        require(aa[i]["events"][k]["positions"] == h["events"][k]["positions"], "selection changed first")
        close = next(j for j,(x,y) in enumerate(zip(s["frames"], f["frames"])) if x != y)
        row = dict(index=i, task_id=v["task_id"], seed=v["seed"], A800_S=bool(ar["correct"]),
                   H800_S=bool(hr["correct"]), H800_fused=bool(f["score"]["correct"]), H800_v1=v["correct"],
                   input_sha256=v["input_sha256"], physical_trace_sha256=v["physical_trace_sha256"],
                   first_forward_top1_mismatches=sum(x!=y for x,y in zip(a0["top"], h0["top"])),
                   first_admission_diff_tick=k, same_card_first_close_diff_tick=close,
                   first_token_diff_S_fused=next((j for j,(x,y) in enumerate(zip(s["ids"], f["ids"])) if x!=y),
                                                 min(len(s["ids"]),len(f["ids"])) if s["ids"]!=f["ids"] else None))
        if i == 29:
            row["first_block"] = dict(s_rows=len(s["frames"][close]["rows"]),
                fused_rows=len(f["frames"][close]["rows"]), verify=f["frames"][close]["verify"],
                different_tokens=[[j,x,y] for j,(x,y) in enumerate(zip(s["ids"][:256],f["ids"][:256])) if x!=y],
                S_f=s["receipt"]["F"], fused_f=f["receipt"]["F"])
        rows.append(row)
    return dict(scope="Three archived 90-question endpoints; new inference only on the six discordant items.",
                stages=[run.name, same_source.name], all90=list(map(sum, zip(*scores))),
                A_to_H_losses=[i for i,(a,h,_) in enumerate(scores) if a>h],
                A_to_H_gains=[i for i,(a,h,_) in enumerate(scores) if h>a],
                H_to_v1_losses=[i for i,(_,h,v) in enumerate(scores) if h>v],
                H_to_v1_gains=[i for i,(_,h,v) in enumerate(scores) if v>h], rows=rows)


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2))
