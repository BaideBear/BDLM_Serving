"""Stream the R4 drain inventory, live replay, and gated R5 experiment."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


def messages(path, kind):
    prefix = '{"kind":"' + kind + '",'
    with path.open() as f:
        return [json.loads(line) for line in f if line.startswith(prefix)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(path, verified):
    seal = json.loads(verified.read_bytes())
    assert seal["status"] == "verified" and seal["opening_policy"] == "sparse-only"
    assert seal["sha256"] == digest(path)
    rows = messages(path, "case")
    assert [r["index"] for r in rows] == list(range(90))
    cases, counts = [], Counter()
    for r in rows:
        l = r["L"]
        rear = None
        observed = []
        for e in l["trace"]:
            if e["route"] == "open32":
                assert rear is None
                rear = e["opened"]
            if e["route"] == "drain":
                room = 64 - e["q"]
                counts["all_drains"] += 1
                if rear is None:
                    counts.update(unopened_drains=1, unopened_spare_Q=room)
                elif not room:
                    counts["active_full_drains"] += 1
                else:
                    counts.update(active_spare_drains=1, active_spare_Q=room)
                    observed.append(dict(tick=e["tick"], room=room, tail=rear))
            if e["encoded"]:
                rear = None
        if observed:
            cases.append(dict(index=r["index"], L=l, candidates=observed))
    counts["active_spare_tasks"] = len(cases)
    print(json.dumps(dict(r4_sha=seal["sha256"], inventory=dict(counts), cases=cases),
                     separators=(",", ":"), allow_nan=False))


def replay_r4(stream):
    import q64_parent as parent
    from q64_parent_open import build, treatment

    model, proc, tasks = parent.load()
    parent.emit("replay_start", build=build(), r4_sha=stream["r4_sha"])
    counts = Counter()
    reasons = {}
    selected = None
    selected_refresh = None
    for case in stream["cases"]:
        i, expected = case["index"], case["L"]
        parent.assert_own()
        data = parent.inputs(model, proc, tasks[i])
        offers = []
        r = treatment(model, data, tasks[i], proc,
                      dict(steps=expected["trace"][:expected["prefix_F"]]), drain_log=offers)
        assert r == expected, i
        offers = [o for o in offers if o["room"]]
        assert [{k: o[k] for k in ("tick", "room", "tail")} for o in offers] == case["candidates"]
        for o in offers:
            why = o["reason"]
            s = reasons.setdefault(why, Counter())
            lost = o["tail"] in r["discarded"]
            o["eventually_discarded"] = lost
            s.update(calls=1, spare_Q=o["room"], eligible_Q=o["rows"], sampled_Q=o["sampled"],
                     refresh_Q=o["refresh"], paid_dirty_Q=o["paid_dirty"],
                     eventual_discard_calls=int(lost), eventual_discard_eligible_Q=o["rows"] if lost else 0)
            if o["rows"]:
                if o["sampled"] and selected is None:
                    selected = i
                if selected_refresh is None:
                    selected_refresh = i
                counts.update(eligible_calls=1, eligible_Q=o["rows"], sampled_Q=o["sampled"],
                              refresh_Q=o["refresh"], eligible_discard_Q=o["rows"] if lost else 0)
        counts.update(checked_calls=len(offers), checked_Q=sum(o["room"] for o in offers),
                      eligible_tasks=int(any(o["rows"] for o in offers)))
        parent.emit("drain_replay", index=i, rows=offers)
    inv = stream["inventory"]
    assert counts["checked_calls"] == inv.get("active_spare_drains", 0)
    assert counts["checked_Q"] == inv.get("active_spare_Q", 0)
    choice = selected if selected is not None else selected_refresh
    parent.emit("drain_inventory_done", status="verified", r4_sha=stream["r4_sha"], build=build(),
                inventory=inv, counts=dict(counts), reasons={k: dict(v) for k, v in reasons.items()},
                qualification_index=choice, qualification_needs_sample=selected is not None)


def qualify(stream):
    import q64_parent as parent
    from q64_parent_open import build, treatment

    assert stream["build"] == build() and stream["counts"]["eligible_Q"] > 0
    i = stream["qualification_index"]
    model, proc, tasks = parent.load()
    data = parent.inputs(model, proc, tasks[i])
    parent.assert_own()
    s, trace, _ = parent.stock(model, data, tasks[i], proc)
    r = treatment(model, data, tasks[i], proc, trace, drain=True,
                  diagnose_drain=True if stream["qualification_needs_sample"] else "any")
    w = r["drain_witness"]
    assert w["isolated"]["pass_causal"] and w["policy_event"]["route"] == "drain"
    assert w["policy_event"]["drain_offer"]["rows"] > 0
    assert not stream["qualification_needs_sample"] or w["policy_event"]["tail_sampled_Q"] > 0
    assert r["out"]["input_sha256"] == s["input_sha256"]
    parent.emit("drain_qualified", status="pass", index=i, build=build(),
                r4_sha=stream["r4_sha"], F=r["out"]["F"], decoder_Q=r["out"]["decoder_Q"], witness=w)


def formal_input(r4, ledger, qual):
    stock = json.loads(r4.read_bytes())
    r, = messages(ledger, "drain_inventory_done")
    q, = messages(qual, "drain_qualified")
    assert ledger.read_text().splitlines()[-1] == "A0_PIPE_EXIT=0"
    assert qual.read_text().splitlines()[-1] == "A0_PIPE_EXIT=0"
    assert r["status"] == "verified" and q["status"] == "pass"
    assert r["counts"]["eligible_Q"] > 0 and r["qualification_index"] == q["index"]
    assert q["r4_sha"] == r["r4_sha"] and q["build"] == r["build"]
    assert q["witness"]["isolated"]["pass_causal"]
    stock.update(opening_policy="sparse-plus-eligible-drain", qualification_build=q["build"],
                 qualification_sha=digest(qual), replay_sha=digest(ledger))
    print(json.dumps(stock, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    assert __debug__
    mode, *args = sys.argv[1:]
    if mode == "inventory":
        inventory(*(Path(p) for p in args))
    elif mode == "replay":
        replay_r4(json.load(sys.stdin))
    elif mode == "qualify":
        qualify(json.load(sys.stdin))
    elif mode == "formal-input":
        formal_input(*(Path(p) for p in args))
    elif mode == "formal":
        from q64_parent_90 import run
        run(json.load(sys.stdin), drain=True)
    else:
        raise SystemExit("Unknown drain operation")
