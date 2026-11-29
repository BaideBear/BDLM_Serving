"""Report paid opening and ordinary work for a sealed 90-request S/L/D comparison."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from . import freeze_s as s
from .paired_s import ID, LEDGER_SHA, baseline_row, read_ibs, same_stats, summarize


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def references(tasks, data, q):
    from experiments.t2t.serving_slots.ablation_native import load_native

    ledger = s.read(data/"fixed-family-reference-case-ledger-v1.json", LEDGER_SHA)
    s.check(ledger["samples"] == s.SAMPLE_SHA, "different reference panel")
    nt, native = load_native("llada21", data.parent)
    s.check(len(nt) == len(native) == len(tasks) == 90 and
            all(all(t[k] == n[k] for k in ID) for t,n in zip(tasks,nt)), "wrong native task")
    refs = {"IBS":read_ibs("llada21", q, tasks, data, ledger),
            "native32":[dict(r, decoder_Q=r["Q"]) for r in native]}
    flow = data/"llada21-reference90-wave"
    s.check(s.read(flow/"run.json")["samples_sha256"] == s.SAMPLE_SHA, "different Flow panel")
    for name, budget in (("flow_w1",32), ("flow_w2",64)):
        items = ledger["arms"]["llada21:"+name]["items"]
        s.check(len(items) == 90 and s.read(flow/("complete-"+name+".json")) ==
                dict(requests=90,policy=name), "incomplete Flow baseline")
        refs[name] = []
        for i, (task,item) in enumerate(zip(tasks,items)):
            raw = s.read(flow/f"{i:02}-{name}.json")
            ph = sha256(json.dumps(raw["prompt_ids"], separators=(",",":")).encode()).hexdigest()
            s.check(ph == native[i]["input_sha256"], "different Flow prompt")
            refs[name].append(baseline_row("llada21",budget,task,item,raw,name))
    return refs


def account(row, q):
    """Reconcile selected decoder rows, including work on a discarded successor."""
    costs = Counter()
    opens, promotions = set(), set()
    discarded = set(row["discarded"])
    for i, step in enumerate(row["trace"], 1):
        w = step["q"]
        head, tail, rows = step["head_rows"], step["tail_rows"], step["rows"]
        base = step["head_start"]
        s.check(step["F_index"] == i and step["F"] == 1 and w > 0 and
                head + tail == rows == sorted(set(rows)) and len(rows) == w and
                step["lm_head_q"] == w and step["layer_physical_q"] == [w]*20 and
                step["layer_kv_writes"] == [w]*20 and
                all(base <= p < base+32 for p in head) and
                all(base+32 <= p < base+64 for p in tail), "projection mismatch")
        phase = step["phase"]
        if phase == "open32":
            o = step["open"]
            b, k = o["block_start"], o["kind"]
            s.check(b not in opens and k in ("tail", "boundary") and
                    b == base+(32 if k == "tail" else 0) and rows == list(range(b, b+32))
                    and o["after_F"] == i-1, "not a single paid OPEN32")
            opens.add(b)
            costs["early_OPEN_F" if k == "tail" else "boundary_OPEN_F"] += 1
            costs["OPEN_F"] += 1
            costs["OPEN_Q"] += w
        else:
            s.check(phase == "ordinary" and w <= q and
                    (not tail or base+32 in opens), "unopened or over-budget ordinary call")
            costs["ordinary_F"] += 1
            costs["ordinary_Q"] += w
            costs["ordinary_tail_Q"] += len(tail)
            costs["ordinary_mixed_F"] += bool(head and tail)
            costs["ordinary_unused_Q"] += q-w
        costs["tail_Q"] += len(tail)
        if base+32 in discarded:
            costs["discarded_tail_Q"] += len(tail)
        promotions.update(step["promoted"])
    for key in ("early_OPEN_F", "boundary_OPEN_F", "OPEN_F", "OPEN_Q", "ordinary_F",
                "ordinary_Q", "ordinary_tail_Q", "tail_Q", "discarded_tail_Q"):
        s.check(costs[key] == row[key], f"mismatch: {key}")
    s.check(set(row["opened"]) == opens and set(row["promoted"]) == promotions and
            not discarded & promotions and
            row["Q"] == row["decoder_Q"] == costs["ordinary_Q"]+costs["OPEN_Q"] and
            row["F"] == row["decoder_F"] == costs["ordinary_F"]+costs["OPEN_F"] and
            row["encoder_F"] == row["rebuild_F"] == row["rebuild_Q"] == 0, "bad total")
    arm = row["arm"]
    s.check(arm in ("S", "L", "D") and (arm != "S" or not opens) and
            (arm == "L" or not costs["early_OPEN_F"] and not costs["ordinary_tail_Q"]),
            "unexpected early opening")
    costs.update(promoted_blocks=len(promotions), discarded_blocks=len(discarded),
                 delivered_N=row["N"], generation_failures=int(row["failure"] is not None))
    return dict(costs)


def report(root, parent, data, q):
    tasks = s.read(data/"samples.json", s.SAMPLE_SHA)["samples"]
    choice = parent/"llada21-frozen-p.json"
    frozen = s.read(choice)
    evidence = s.read(parent/"llada21-S-evidence.json", frozen["p_only_evidence_sha256"])
    label = str(Fraction(*frozen["p"]))
    s.check(len(tasks) == 90 and frozen["selection_arms"] == ["S"] and
            frozen["samples_sha256"] == s.SAMPLE_SHA and frozen["status"] == "frozen",
            "wrong S-only decision")
    arms = {a: {} for a in ("S", "L", "D")}
    sources, stacks = {}, []
    for lane, parity in (("H0", 0), ("H4", 1)):
        folder = root/lane/f"q{q}"
        seal = s.read(folder/"complete.json")
        reg = s.read(folder/"registration.json", seal["registration_sha256"])
        indices = list(range(parity, 90, 2))
        stack = reg["stack"]
        probe = s.read(root/lane/f"q{q}-probe.json", reg["qualification_sha256"])
        s.check(reg["indices"] == indices and reg["samples_sha256"] == s.SAMPLE_SHA and
                reg["arms"] == list(arms) and reg["primary"] == ["S","L"] and
                reg["frozen_p_sha256"] == digest(choice) and stack["q"] == q and
                stack["p"] == frozen["p"] and probe["stack"] == stack and
                probe["qualification"]["status"] == "pass" and
                set(seal["cases"]) == {f"{i:02}-{a}.json" for i in indices for a in arms},
                "missing or different arm registration")
        sources[lane] = digest(folder/"complete.json")
        stacks.append({k:v for k,v in stack.items() if k != "gpu"})
        for i in indices:
            for arm in arms:
                name = f"{i:02}-{arm}.json"
                r = s.read(folder/name, seal["cases"][name])
                s.check(r["registration_sha256"] == seal["registration_sha256"] and r["arm"] == arm and
                        all(r[k] == tasks[i][k] for k in ID) and type(r["correct"]) is bool,
                        "different task/arm")
                if arm == "S":
                    s.check(r["parent_sha256"] == evidence["source_rows"][f"{i}:{q}:{label}"],
                            "different S-only parent")
                else:
                    s.check(r["input_sha256"] == arms["S"][i]["input_sha256"], "different prompt")
                arms[arm][i] = dict(work=account(r,q), **{k:r[k] for k in
                                     ("N","F","decoder_Q","correct","input_sha256")})
    s.check(stacks[0] == stacks[1], "different runtime or policy across paired shards")
    refs = references(tasks, data, q)
    s.check(all(r["input_sha256"] == arms["S"][i]["input_sha256"]
                for i,r in enumerate(refs["native32"])), "different native prompt")
    all_arms = dict(arms, **refs)
    cohorts = dict(all90=range(90), original30=range(30), new60=range(30,90))
    by = {}
    for group, ids in cohorts.items():
        totals = {}
        for arm, rows in arms.items():
            c = Counter()
            for i in ids:
                c.update(rows[i]["work"])
            totals[arm] = dict(c)
        contrasts = [("L","S"),("L","D"), *((a,b) for a in ("S","L") for b in refs)]
        pairs = {f"{a}-{b}":summarize([(arms[a][i],all_arms[b][i]) for i in ids])
                 for a,b in contrasts}
        s.check(same_stats(pairs["L-S"]["comparator"], evidence["grid"][label][str(q)][group]),
                "S does not reproduce published metrics")
        for baseline in ("S","D"):
            delta = Counter(totals["L"])
            delta.subtract(totals[baseline])
            comp = pairs[f"L-{baseline}"]
            cand, ref = comp["candidate"], comp["comparator"]
            s.check(cand["F"]-ref["F"] == delta["OPEN_F"]+delta["ordinary_F"] and
                    cand["decoder_Q"]-ref["decoder_Q"] == delta["OPEN_Q"]+delta["ordinary_Q"],
                    "unexplained paired work")
            comp["work_delta"] = dict(delta)
        by[group] = dict(work=totals, paired=pairs)
    return dict(model="llada21", q=q, p=frozen["p"], samples_sha256=s.SAMPLE_SHA,
                reference_decoder_budgets=dict(IBS=q,native32=32,flow_w1=32,flow_w2=64),
                shard_seals=sources, cohorts=by)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "data"):
        p.add_argument(key, type=Path)
    p.add_argument("q", choices=(4,8,16), type=int)
    args = p.parse_args()
    print(json.dumps(report(**vars(args)), indent=2, allow_nan=False))
