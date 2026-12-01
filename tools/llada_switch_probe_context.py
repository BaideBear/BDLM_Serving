"""Recount archived Q16/Q32 same-state probes by *executed* sampler phase."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

INDEX = "response90-llada-uniform-fullgate-r3/analysis/llada-three-paths-final-270.sha256"
INDEX_SHA = "a1be30886931a6623ff9fbc6af80194a7d3c2bd221c0af28b7d4fb566e35a8c1"


def collect(root):
    index = (root / INDEX).read_bytes()
    if sha256(index).hexdigest() != INDEX_SHA:
        raise ValueError("not the sealed LLaDA index")
    counts, questions = defaultdict(Counter), defaultdict(set)
    inventory = set()
    for line in index.decode().splitlines():
        expected, rel = line.split()
        p = root / rel
        path, key = p.parent.name, int(p.stem)
        if path not in ("flow2", "native", "uniform") or (path, key) in inventory:
            raise ValueError("unexpected or duplicate path")
        inventory.add((path, key))
        check = sha256()
        with p.open("rb") as f:
            for data in f:
                check.update(data)
                e = json.loads(data)
                if e["kind"] != "decision" or e.get("terminal") or not e.get("scan"):
                    continue
                s = e["state"]
                head = s["head"] if isinstance(s["head"], dict) else s
                if head["M"] or s.get("succ_resident") or s.get("eos_confirmed"):
                    continue
                arms = {a["offer"]: a for a in e["scan"]}
                a, b = arms[16], arms[32]
                if a["F"] != 1 or b["F"] != 1:
                    raise ValueError("unexpected probe bill")
                if a["phase"] != b["phase"] or bool(a["sampled_rows"]) != bool(b["sampled_rows"]):
                    raise ValueError("budget-dependent phase; require a separate category")
                tag = (path, a["phase"], "sample" if a["sampled_rows"] else "no_sample",
                       "0" if head["D"] == 0 else "1..15" if head["D"] < 16 else "16" if head["D"] == 16 else ">16")
                c = counts[tag]
                questions[tag].add(key)
                c["states"] += 1
                c["Q16"] += a["Q"]
                c["Q32"] += b["Q"]
                c["extra_dN"] += b["dN"] - a["dN"]
                c["different_dN"] += a["dN"] != b["dN"]
        if check.hexdigest() != expected:
            raise ValueError("archive hash mismatch")
    if inventory != {(path, i) for path in ("native", "uniform", "flow2") for i in range(90)}:
        raise ValueError("incomplete panel")
    return [dict(path=tag[0], phase=tag[1], sampler=tag[2], D=tag[3],
                 questions=len(questions[tag]), **v) for tag, v in sorted(counts.items())]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(collect(p.parse_args().root), indent=2))
