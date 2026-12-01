"""Contrast H0 literal generate with A1 bridge S, without rerunning inference."""
import argparse
import json
from hashlib import sha256
from pathlib import Path


def compare(h0, a1, seal):
    hbytes, abytes = h0.read_bytes(), a1.read_bytes()
    receipt = json.loads(seal.read_bytes())
    if receipt["receipt_sha"]["log"] != sha256(abytes).hexdigest():
        raise ValueError("A1 log differs from the paired seal")
    history = [json.loads(x) for x in hbytes.splitlines() if x.strip()]
    reference = {x["index"]: x for x in history}
    if sorted(reference) != list(range(90)) or len(history) != 90:
        raise ValueError("Missing or duplicate historical row")
    events = [json.loads(x) for x in abytes.splitlines() if x.startswith(b'{"kind":')]
    start, = [i for i,r in enumerate(events) if r["kind"]=="start" and r["mode"]=="frozen90"]
    rows, end = events[start+1:-1], events[-1]
    if (end["kind"], end["cases"]) != ("complete",90) or sorted(r["index"] for r in rows) != list(range(90)):
        raise ValueError("Incomplete A1 panel")
    same = {"input":0, "task":0, "seed":0, "ids":0, "F":0}
    flips = []
    for r in rows:
        i=r["index"]
        h, s = reference[i], r["arms"]["S"]
        hs = h["arms"]["native"]
        if not all(h["matches"].values()):
            raise ValueError("Unqualified H0 row")
        eq = dict(input=h["input_sha"]==s["input_sha"], task=h["task_id"]==r["task_id"],
                  seed=h["seed"]==r["seed"], ids=h["ids_sha"]["native"]==s["ids_sha"], F=hs["F"]==s["F"])
        if not all(eq[k] for k in ("input","task","seed")):
            raise ValueError(f"Panel identity differs at {i}")
        for k in same:
            same[k] += eq[k]
        if hs["correct"] != s["correct"]:
            flips.append(dict(index=i, dataset=h["dataset"], H0=hs["correct"], A1=s["correct"]))
    return dict(cases=len(rows), matches=same, score_changes=flips,
                receipts=dict(H0=sha256(hbytes).hexdigest(), A1=sha256(abytes).hexdigest()))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("h0","a1","seal"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.h0,a.a1,a.seal),indent=2,sort_keys=True))
