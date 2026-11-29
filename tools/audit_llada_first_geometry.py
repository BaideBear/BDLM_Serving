"""Compare the shared selector's initial state with recorded compact W2 calls."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from bdlm_serving.methods.t2t.unified_rows import Block, plan_rows


def first_rows(prompt_len, cap, offer, allow_successor=True):
    b = 32
    boundary = (prompt_len // b + 1) * b
    end = prompt_len + cap
    def fresh(left, right):
        return Block(left, right-left, frozenset(range(left, right)), frozenset(), frozenset())
    head = fresh(prompt_len, min(boundary, end))
    successor = fresh(boundary, min(boundary+b, end)) if allow_successor and boundary < end else None
    return plan_rows(offer, b, head, successor)


def measure(directory, manifest):
    tasks = json.loads(manifest.read_bytes())["samples"]
    if len(tasks) != 90 or [x["index"] for x in tasks] != list(range(90)):
        raise ValueError("Expected frozen90 indices")
    groups = {k: Counter() for k in ("all90", "original30", "new60")}
    proof = sha256()
    for task in tasks:
        i = task["index"]
        raw = (directory / f"{i:02d}-active_w2.json").read_bytes()
        d = json.loads(raw)
        assert all(d[k] == task[k] for k in ("index", "dataset", "task_id", "seed"))
        p, b = len(d["prompt_ids"]), 32
        meta, tick, events = d["upstream_sources"], d["ticks"][0], d["events"]
        assert d["arm"] == "active_w2" and (meta["block_size"], meta["window"]) == (b, 2)
        lo = p // b * b
        assert (tick["head"], tick["open"], tick["physical_width"]) == (lo, 1, b)
        native = tuple(events[1]["absolute_positions"])
        assert native == tuple(range(lo, lo + b)) and events[0]["q_tokens"] == lo
        assert len(d["layers"]) == 20 and all(w[:2] == [lo,b] for w in d["layers"])
        generated = tuple(range(p,lo+b))
        head_only = first_rows(p,d["cap"],64,False)
        both = first_rows(p,d["cap"],64,True)
        assert head_only.rows == generated
        assert both.rows == generated + tuple(range(lo+b,lo+2*b))
        assert not head_only.open_next and both.open_next
        assert tuple(p0 for p0 in native if p0>=p) == generated
        c = dict(n=1, partial_prompt=int(lo!=p), reference_first_Q=len(native),
                 reference_prefill_Q=lo, sparse_prefill_Q=p, sparse_first_Q=len(both.rows),
                 reference_prompt_rows_on_first_F=p-lo, sparse_prompt_rows_on_first_F=0,
                 sparse_successor_rows_on_first_F=len(both.rows)-len(head_only.rows),
                 active_set_mismatch=int(native!=both.rows),
                 mismatch_after_forcing_head_only=int(native!=head_only.rows))
        for g in ("all90", "original30" if i<30 else "new60"):
            groups[g].update(c)
        proof.update(sha256(raw).digest())
    return dict(scope="same-prompt first-call row selection; frozen compact W2 GPU reference vs planner replay, no candidate inference",
                reference_receipt_set_sha256=proof.hexdigest(), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                cohorts=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    print(json.dumps(measure(a.directory, a.manifest), indent=2))
