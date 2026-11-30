#!/usr/bin/env python3
"""Offline derivation of single-step irrevocable delivery (dN) from a receipt.

The tape gives the pre-step block ids and flags; the arm gives written rows and
token updates. The frozen settle rule is re-applied: generation rows of the head
block retire only when every row is non-mask, none is dirty and all have KV;
delivery is the non-mask rows (EOS can only shorten it). M2T/T2T writes alone
are not delivery. No torch, no GPU, no runner import.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_tape import BlockReplay


def derive(frame, arm, mask_id):
    start, ids, flags = frame
    n, eligible, initialized = len(ids), flags[2], flags[3]
    init = {start + i for i in range(n)
            if initialized is not None and (initialized >> i) & 1}
    gen = [start + i for i in range(n)
           if eligible is not None and (eligible >> i) & 1]
    post = {start + i: t for i, t in enumerate(ids)}
    for r, _old, new in arm.get("updates") or []:
        post[r] = new
    resident = init | set(arm.get("KV_written_rows") or [])
    pre_dirty = {start + i for i in range(n)
                 if flags[1] is not None and (flags[1] >> i) & 1}
    written = set(arm.get("KV_written_rows") or [])
    dirty = (pre_dirty - written) | {r for r, _o, _n in (arm.get("updates") or [])}
    nonmask = [r for r in gen if post[r] != mask_id]
    retire = (bool(gen) and len(nonmask) == len(gen)
              and not (set(gen) & dirty) and set(gen) <= resident)
    return dict(retire=retire, candidates=len(nonmask), gen=len(gen),
                dN=arm.get("dN"), m2t=arm.get("m2t"), t2t=arm.get("t2t"),
                retired=arm.get("retired"))


def check_arm(frame, arm, mask_id, eos_settle=False):
    d = derive(frame, arm, mask_id)
    if len(d["retired"] or []) > 1:
        return d, []
    bad = []
    if d["dN"] is None:
        bad.append("dN missing")
    if not d["retire"] and d["dN"] != 0 and not eos_settle:
        bad.append(f"delivered {d['dN']} without retirement")
    if d["retire"] and d["dN"] > d["candidates"]:
        bad.append(f"dN {d['dN']} > non-mask rows {d['candidates']}")
    if d["dN"] and d["candidates"] == 0:
        bad.append("dN>0 with zero non-mask rows")
    if (d["m2t"] or d["t2t"]) and d["dN"] == 0 and d["retire"]:
        bad.append("retired with writes but dN=0")
    return d, bad


def check_file(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    mask = rows[0]["mask_id"]
    replay = BlockReplay(mask)
    stats = dict(file=str(path), arms=0, retire=0, delivered=0, multi=0, problems=[])
    for r in rows:
        if r.get("kind") != "decision" or r.get("terminal") or r.get("skip"):
            continue
        bt = r.get("block_tape") or {}
        if "head" not in bt:
            stats["problems"].append(f"d{r['decision']}: no tape")
            continue
        frame = replay.read(bt["head"], "head")
        for arm in r.get("scan") or []:
            stats["arms"] += 1
            eos = bool((r.get("state") or {}).get("eos_confirmed")) or arm.get("phase") == "paid_eos"
            d, bad = check_arm(frame, arm, mask, eos)
            if len(d["retired"] or []) > 1:
                stats["multi"] += 1
            if d["retire"]:
                stats["retire"] += 1
            if d["dN"]:
                stats["delivered"] += 1
            stats["problems"] += [f"d{r['decision']}/q{arm.get('offer')}: {b}" for b in bad]
    return stats


def self_test():
    from block_tape import BlockTape
    tape, mask = BlockTape(7), 7
    pkt = tape.capture(0, [5, 7], accepted=None, dirty=[False, False],
                       eligible=[True, True], initialized=[False, False])
    frame = BlockReplay(7).read(pkt, "head")
    ok = dict(updates=[], KV_written_rows=[0, 1], dirty_after=[],
              dN=2, m2t=0, t2t=0, retired=[0])
    frame_ok = (0, (5, 9), (0, 0b11, 0b11, 0))
    d, bad = check_arm(frame_ok, ok, mask)
    assert d["retire"] and d["candidates"] == 2 and not bad, (d, bad)
    short = dict(updates=[[1, 7, 9]], KV_written_rows=[0], dirty_after=[],
                 dN=2, m2t=1, t2t=0, retired=[])
    d2, bad2 = check_arm(frame, short, mask)
    assert not d2["retire"] and bad2, (d2, bad2)
    noop = dict(updates=[], KV_written_rows=[0], dirty_after=[],
                dN=0, m2t=0, t2t=0, retired=[])
    d3, bad3 = check_arm(frame, noop, mask)
    assert not d3["retire"] and not bad3, (d3, bad3)
    print("self-test ok: retire+deliver, write-only no delivery, no-op")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    rc = 0
    for f in a.files:
        s = check_file(f)
        print(json.dumps(s))
        rc |= 1 if s["problems"] else 0
    return rc


if __name__ == "__main__":
    sys.exit(main())
