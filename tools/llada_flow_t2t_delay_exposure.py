"""Census first native successor admissions in sealed compact W2 GPU traces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

B, MASK = 32, 156895
SIX = (7, 13, 25, 33, 55, 71)
PARENT = "a2561d031948307b04f29b95ed9893d7f8fb309c26ba538d8d4dbe03698eb97b"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def edits(slot):
    return [j for j, (a, b, p) in enumerate(zip(slot["ids"], slot["new"], slot["prompt"], strict=True))
            if not p and a != MASK and a != b]


def admission(ticks):
    seen = set()
    for j, (last, now) in enumerate(zip(ticks, ticks[1:]), 1):
        c, r = now["commit"], now["right"]
        if now["open"] != 2 or r == last["right"]:
            continue
        if c in seen:
            continue
        seen.add(c)
        k = c - last["commit"]
        check(0 <= k < last["open"] and r == last["right"]+1 and
              now["head"] == last["head"] + B*k, "No immediately previous physical slot for native admission")
        slot = last["slots"][k]
        check(slot["frontier"] >= .8, "This is not a stock threshold admission")
        yield dict(tick=j, head=now["head"], previous_slot=k, frontier=slot["frontier"],
                   t2t=[now["head"]+p for p in edits(slot)])


def census(root):
    check(sha256((root/"registration.json").read_bytes()).hexdigest() == PARENT, "Wrong H4 parent")
    sealed = json.loads((root/"complete.json").read_bytes())
    check(sealed["pairs"] == 90 and sealed["requests"] == 180 and sealed["reg"] == PARENT, "Unsealed parent")
    cohort, hits, hashes = Counter(), {}, []
    for i in range(90):
        raw = (root/f"{i:02d}-active_w2.json").read_bytes()
        hashes.append(sha256(raw).hexdigest())
        r = json.loads(raw)
        check(r["index"] == i and r["arm"] == "active_w2" and r["cap"] == 2048 and
              r["official"][0]["spawn_threshold"] == .8, "Wrong historical case")
        xs = list(admission(r["ticks"]))
        cohort.update(first_native_admissions=len(xs))
        for x in xs:
            if x["t2t"]:
                cohort.update(qualifying_admissions=1, same_head=int(x["previous_slot"] == 0),
                              promoted_head=int(x["previous_slot"] == 1))
                hits.setdefault(i, []).append(x)
    panel = {i: hits.get(i, []) for i in SIX}
    return dict(parent=PARENT, aggregate=dict(cohort, qualifying_requests=len(hits)),
                qualifying_indices=sorted(hits), panel=panel, panel_exposed=sum(bool(v) for v in panel.values()),
                parent_raw_fingerprint=sha256("".join(hashes).encode()).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parent", type=Path)
    print(json.dumps(census(ap.parse_args().parent), sort_keys=True, separators=(",", ":")))
