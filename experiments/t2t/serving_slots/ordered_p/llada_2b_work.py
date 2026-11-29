"""Replay measured token updates to account for head and successor work at Q64."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import freeze_s as s
from . import llada_2b_pairs as audit


def carry(counts, origin, ids, tail_state, changed_as_head):
    end = origin+len(ids)
    counts.update(cases=1, output_id_positions=len(ids),
                  output_once_written_as_successor=sum(origin<=p<end for p in tail_state),
                  output_equal_at_last_successor_write=sum(origin<=p<end and v==ids[p-origin]
                                                           for p,v in tail_state.items()),
                  output_carried_no_head_rewrite=sum(origin<=p<end and p not in changed_as_head
                                                     for p in tail_state),
                  successor_written_positions_outside_output=sum(p>=end for p in tail_state))
    return counts


def account(raw):
    tr, ids = raw["trace"], raw["output_ids"]
    origin = tr[0]["full2b"]["lo"]
    end = origin + len(ids)
    counts, state, tail_state, changed_as_head = Counter(), {}, {}, set()
    for j, e in enumerate(tr):
        a = e["full2b"]
        rows, sampled = set(e["rows"]), set(e["sampled"])
        h = {p for p in rows if a["lo"] <= p < a["split"]}
        t = {p for p in rows if a["has_next"] and a["split"] <= p < a["end"]}
        extra = rows-h-t
        add, edit, revoke = (set(e[k]) for k in ("admitted","edited","revoked"))
        updates = dict(e["position_updates"])
        s.check(e["tick"] == j and e["q"] == len(rows) and sampled <= h|t
                and extra <= set(e["dirty_before"]) and not (add&edit or add&revoke or edit&revoke)
                and set(updates) == add|edit|revoke == set(e["written_absolute"])
                and set(updates) <= sampled and len(updates) == len(e["position_updates"]),
                "Invalid update or physical geometry")
        counts.update(F=1, head_Q=len(h), successor_Q=len(t), other_debt_Q=len(extra),
                      successor_Q_beyond_final=sum(p>=end for p in t),
                      successor_sampled=len(sampled&t), successor_admissions=len(add&t),
                      successor_edits=len(edit&t), successor_revocations=len(revoke&t),
                      joint_F=int(bool(t)), joint_F_no_successor_write=int(bool(t) and not t&updates.keys()),
                      F_zero_head_masks=int(a["head_masks"]==0),
                      F_no_sample=int(not sampled))
        for p, token in updates.items():
            s.check((p in add) == (state.get(p) is None), "Token lifecycle mismatch")
            new = None if p in revoke else token
            s.check(new != state.get(p), "Inert write in update trace")
            state[p] = new
            if p in t:
                tail_state[p] = new
            elif p in tail_state:
                changed_as_head.add(p)
    s.check(raw["failure"] is None and [state.get(p) for p in range(origin,end)] == ids
            and len(tr) == raw["F"] and
            sum(counts[k] for k in ("head_Q","successor_Q","other_debt_Q")) == raw["decoder_Q"],
            "Replayed IDs or total bill differ")
    return carry(counts, origin, ids, tail_state, changed_as_head)


def stock_account(raw):
    mask, eos = 156895, 156892
    prompt, ids = raw["prompt_ids"], raw["output_ids"]
    origin, end = len(prompt), len(prompt)+len(ids)
    state, tail, changed_as_head, c = dict(enumerate(prompt)), {}, set(), Counter()
    for tick in raw["ticks"]:
        start, slots = tick["head"], tick["slots"]
        width = tick["physical_width"]
        s.check(len(slots) == tick["open"] in (1,2) and width == tick["written_KV"]
                and width == (64 if raw["arm"] == "flow_w2" else 32*len(slots)), "Stock width drift")
        c.update(F=1, head_Q=32, successor_Q=32*(len(slots)-1),
                 unopened_padding_Q=width-32*len(slots), joint_F=int(len(slots)==2),
                 F_zero_head_masks=int(mask not in slots[0]["ids"]))
        for k, slot in enumerate(slots):
            base = start+32*k
            before, after = slot["ids"], slot["new"]
            s.check(len(before) == len(after) == 32 and
                    [state.get(base+m,mask) for m in range(32)] == before, "Stock slot replay")
            if k:
                c["joint_F_no_successor_write"] += before == after
                c["successor_Q_beyond_final"] += sum(base+m>=end for m in range(32))
            for m,(old,new) in enumerate(zip(before,after)):
                if old == new:
                    continue
                p = base+m
                s.check(p>=origin, "Changed prompt token")
                state[p] = new
                if k:
                    tail[p] = new
                    name = ("successor_admissions" if old==mask else
                            "successor_revocations" if new==mask else "successor_edits")
                    c[name] += 1
                elif p in tail:
                    changed_as_head.add(p)
    s.check([state.get(p, mask) for p in range(origin,end)] == ids and mask not in ids
            and ((eos in ids and ids.index(eos)==len(ids)-1) or len(ids)==2048), "Stock final IDs")
    return carry(c, origin, ids, tail, changed_as_head)


def stock_arms(root, data):
    path = root.resolve().parent/"llada-flow-active-w2-h4-v1"
    # The pinned compact file maps the reference per-question output to the
    # original and compact control. Reconcile the stock member against W2 too.
    digest = "3569a3fc7485afd4659dc63c5456e0a5b03b15ed775abc862f5617a3debac8ce"
    tasks, _, refs = audit.reference_arms(data)
    compact = (path/"compact.ndjson").read_bytes()
    s.check(s.digest(compact)==digest, "Stock compact control hash")
    out = {a:dict(seal=digest,cohorts={}) for a in ("flow_w2","active_w2")}
    seen = set()
    for line in compact.splitlines():
        x = json.loads(line)
        i = x["index"]
        s.check(i not in seen and x["fresh_matches_archive"], "Duplicate or stale W2 case")
        seen.add(i)
        for a in out:
            r = s.read(path/f"{i:02}-{a}.json")
            m = x[a]
            s.check(r["arm"] == a and all(r[k] == tasks[i][k] == x[k] for k in audit.ID)
                    and audit.ids_hash(r["output_ids"]) == m["ids_sha256"]
                    and r["N"] == m["N"], "Unmatched stock case")
            if a=="flow_w2":
                b = refs[i]
                s.check(r["output_ids"] == b["ids"] and m["F"] == b["F"] and m["Q"]==b["decoder_Q"]
                        and m["correct"]==b["correct"] and m["N"]==b["N"], "Wrong W2 reference")
            c = stock_account(r)
            s.check(c["F"]==m["F"] and c["head_Q"]+c["successor_Q"]+c["unopened_padding_Q"]==m["Q"],
                    "Incorrect stock work bill")
            for label in ("full90","original30" if i<30 else "new60",tasks[i]["dataset"]):
                out[a]["cohorts"].setdefault(label,Counter()).update(c)
    s.check(seen==set(range(90)), "Incomplete W2 panel")
    return out


def arm(root, data, corrected):
    path = root/(audit.R1 if corrected else audit.R0)
    _, layers = audit.isolate_gate(root) if corrected else (None,None)
    tasks = s.read(data/"samples.json", s.SAMPLE_SHA)["samples"]
    _, checked = audit.direct_arm(path, tasks, corrected, layers)
    complete = (path/"run/complete.json").read_bytes()
    seal = json.loads(complete)
    by = {}
    for i in range(90):
        name = f"{i:02}.json"
        raw = s.read(path/"run"/name, seal["cases"][name])
        c = account(raw)
        s.check(c["F"] == checked[i]["F"] and raw["index"] == i, "Source drift")
        for label in ("full90","original30" if i<30 else "new60",tasks[i]["dataset"]):
            by.setdefault(label, Counter()).update(c)
    return dict(seal=s.digest(complete), cohorts=by)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--include-corrected", action="store_true")
    args = p.parse_args()
    arms = dict(stock_arms(args.root,args.data), direct64=arm(args.root,args.data,False))
    if args.include_corrected:
        arms["direct64_isolated"] = arm(args.root,args.data,True)
    print(json.dumps(arms, indent=2, sort_keys=True))
