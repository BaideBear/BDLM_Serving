"""Inventory first natural successor M2T writes in sealed Q64 receipts.

Receipt-only and CPU-only: this module never imports torch, a checkpoint, a
tokenizer or a scorer, and never opens a GPU.  It reads the sealed parent
``paired-sealed.json`` and the H0/H4 case receipts written by
``llada_joint_fallback.py``.

For each successor position the inventory takes its first natural M2T write
made while the head block still has a sampled MASK.  Writes are split by
cold/resident and by the descriptive outcome of that position: delivered or
not, and unchanged, changed away from the first value, or changed and
returned to the first value.  This is not an acceptance-rate or vote
classification.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path


MASK, B, Q = 156895, 32, 64
P = (1, 8)
THRESHOLDS = (0.85, 0.50)
PROTOCOL = "q64-secondary-fallback-v1"
STACK_PROTOCOL = "llada21-tail-open32-v5-no-E"
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
PARENT = "ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3"
SOURCE_SHA = {
    "llada_joint_fallback.py": "08e495091fc5d70555a2abf381c2fcf634969d718effc3383e365785084d1efa",
    "llada_v5_2b_run.py": "9fd503339af4cdcba3ffaaf8a06c744077b4932ed8fe4200d321f5037cbce0e5",
    "llada_v5_2b.py": "6d1d763cdeddad993b5d0902ad496008e9ae47283648bf363c2133a1b22eaf37",
}
LANES = ("H0", "H4")
SHARD = {"H0": 0, "H4": 1}
PLACES = ("cold", "resident")
BUCKETS = ("delivered", "not_delivered")
OUTCOMES = ("unchanged", "changed_final", "changed_back")
META = ("observe_calls", "proposal_calls", "suppressed_proposals",
        "eligible_calls", "tail_m2t")
GATE_TRUE = ("repeat_exact", "future_head_bitwise_equal",
             "future_changes_own_block", "legal_head_changes_successor",
             "dirty_kv_exact", "legal_cached_kv_effect")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def digest_json(value):
    return digest(json.dumps(value, sort_keys=True).encode())


def empty_stats():
    return Counter()


def stats(counter):
    """Turn the flat internal counters into a compact nested table."""
    def side(place):
        out = {}
        for bucket in BUCKETS:
            values = {k: counter[f"{place}_{bucket}_{k}"] for k in OUTCOMES}
            values["total"] = sum(values.values())
            out[bucket] = values
        out["first_writes"] = out["delivered"]["total"] + out["not_delivered"]["total"]
        return out

    cold, resident = side("cold"), side("resident")
    return {"first_writes": cold["first_writes"] + resident["first_writes"],
            "cold": cold, "resident": resident}


def expected_indices(lane, n):
    check(lane in SHARD, f"Unknown lane: {lane}")
    return list(range(SHARD[lane], n, 2))


def inventory(case, observe=None, strict=False):
    """Replay one sealed arm and count first natural successor M2T writes.

    ``observe`` is the parent arm's per-sampled-joint-call proposal record.
    In the single-fallback arm a non-null proposal was suppressed, so it must
    not appear as a tail M2T.  ``strict`` additionally checks the receipt
    ledger, block geometry, cold sets and observe alignment.
    """
    origin, ids, trace = case["origin"], case["output_ids"], case["trace"]
    check(type(origin) is int and origin > 0, "Bad origin")
    check(isinstance(ids, list) and all(type(t) is int for t in ids), "Bad output IDs")
    check(isinstance(trace, list) and trace, "Empty trace")
    if strict:
        check(case["F"] == len(trace), "F does not match trace length")
        check(case["Q"] == sum(e["q"] for e in trace), "Q does not match trace")
        check(case["prefill_Q"] == origin, "Prefill Q does not match origin")
        check(case["prefill_F"] == 1, "Prefill F is not one")
        check(case["failure"] is None, "Failed parent case")
        check(case["signals"] == [], "Unexpected OPEN signal")

    out = empty_stats()
    state = {}
    seen = set()
    first = {}
    revised = set()
    pending = iter(observe) if observe is not None else None

    for event in trace:
        rows = event["rows"]
        head, tail = event["head_rows"], event["tail_rows"]
        cold, sampled = event["cold"], event["sampled"]
        rows_set, head_set, tail_set = set(rows), set(head), set(tail)
        cold_set, sampled_set = set(cold), set(sampled)

        check(len(rows_set) == len(rows), "Duplicate row in call")
        check(head_set <= rows_set and tail_set <= rows_set
              and cold_set <= rows_set and sampled_set <= rows_set,
              "Call rows are not a superset")
        check(not (head_set & tail_set), "Head and tail overlap")

        if strict:
            check(event["head_start"] % B == 0, "Unaligned head start")
            check(cold_set == rows_set - seen, "Cold set mismatch")
            if event["phase"] == "dense_joint":
                check(len(tail_set) == B, "Dense joint tail is not one block")
                check(min(tail_set) % B == 0, "Unaligned tail block")
                check(max(head_set) + 1 == min(tail_set), "Head/tail are not adjacent")
                check(min(head_set) >= event["head_start"], "Head before head start")
                check(sorted(head_set) == list(range(min(head_set), max(head_set) + 1)),
                      "Head rows are not contiguous")
                check(sorted(tail_set) == list(range(min(tail_set), max(tail_set) + 1)),
                      "Tail rows are not contiguous")
            else:
                check(not tail_set, "Non-joint call has tail rows")
            seen |= rows_set

        eligible = event["phase"] == "dense_joint" and any(
            p in head_set and state.get(p, MASK) == MASK for p in sampled_set)
        if eligible:
            out["eligible_calls"] += 1

        if strict and event["phase"] == "dense_joint" and sampled_set and pending is not None:
            record = next(pending, None)
            check(record is not None, "Missing observe record")
            check(record["head"] == event["head_start"], "Observe head changed")
            check(record["rows"] == rows, "Observe rows changed")
            check(record["sampled"] == sampled, "Observe sampled rows changed")
            out["observe_calls"] += 1
            proposal = record["proposal"]
            if proposal is not None:
                check(isinstance(proposal, list) and len(proposal) == 3,
                      "Bad fallback proposal")
                row, token, confidence = proposal
                check(type(row) is int and type(token) is int
                      and type(confidence) in (int, float), "Bad fallback fields")
                check(row in tail_set and row in sampled_set
                      and state.get(row, MASK) == MASK and token != MASK,
                      "Fallback proposal is not a sampled tail MASK")
                check(not any(p in tail_set and old == MASK
                              for p, old, _ in event["updates"]),
                      "Treatment arm wrote a suppressed fallback proposal")
                out["proposal_calls"] += 1
                out["suppressed_proposals"] += 1

        for update in event["updates"]:
            check(isinstance(update, list) and len(update) == 3, "Bad update")
            row, old, new = update
            check(type(row) is int and type(old) is int and type(new) is int,
                  "Non-integer update")
            check(row in rows_set, "Update outside call rows")
            check(old == state.get(row, MASK), "Token replay mismatch")
            check(old != new, "No-op update")
            if row in first:
                revised.add(row)
            if eligible and row in tail_set and old == MASK:
                out["tail_m2t"] += 1
                if row not in first:
                    first[row] = (new, "cold" if row in cold_set else "resident")
            state[row] = new

    if pending is not None:
        check(next(pending, None) is None, "Extra observe record")
    check(all(state.get(origin + i, MASK) == token for i, token in enumerate(ids)),
          "Final output mismatch")

    for row, (written, place) in first.items():
        delivered = 0 <= row - origin < len(ids)
        bucket = "delivered" if delivered else "not_delivered"
        last = state[row]
        if last != written:
            outcome = "changed_final"
        elif row in revised:
            outcome = "changed_back"
        else:
            outcome = "unchanged"
        out[f"{place}_{bucket}_{outcome}"] += 1
    return out


def validate_case_pair(case):
    """Check the sealed stock/single pair and its first suppression fork."""
    check(isinstance(case, dict) and {"index", "first_fork", "stock", "single"} <= set(case),
          "Case pair is incomplete")
    index = case["index"]
    stock, single = case["stock"], case["single"]
    check(isinstance(stock, dict) and isinstance(single, dict)
          and {"case", "observe"} <= set(stock) and {"case", "observe"} <= set(single),
          "Arm is incomplete")
    a, b = stock["case"], single["case"]
    check(a["index"] == b["index"] == index, "Arm index mismatch")
    for key in ("dataset", "task_id", "seed", "input_sha256", "origin"):
        check(a[key] == b[key], f"Arm identity mismatch: {key}")
    check(a["failure"] is None and b["failure"] is None, "Failed arm")

    fork = case["first_fork"]
    if fork is None:
        check(stock == single, "Unexposed arms differ")
        return
    check(set(fork) == {"f", "row", "confidence"}, "Bad first-fork record")
    f = fork["f"]
    check(type(f) is int and 1 <= f <= len(a["trace"]) and f <= len(b["trace"]),
          "Bad first-fork index")
    check(type(fork["row"]) is int and type(fork["confidence"]) in (int, float),
          "Bad first-fork fields")
    check(a["trace"][:f-1] == b["trace"][:f-1], "Pre-fork trace mismatch")
    x, y = a["trace"][f-1], b["trace"][f-1]
    for key in ("q", "F", "sampled", "rows", "dirty_paid", "masked_kv", "layer_kv_writes"):
        check(x[key] == y[key], f"Fork geometry changed: {key}")
    row = fork["row"]
    check(row in x["tail_rows"], "Fork row is not in the tail")
    removed = [u for u in x["updates"] if u[0] == row]
    check(len(removed) == 1 and removed[0][1] == MASK and removed[0][2] != MASK,
          "Fork is not one natural tail M2T")
    check([u for u in x["updates"] if u[0] != row] == y["updates"],
          "Treatment changed more than one write")
    check(all(u[0] != row for u in y["updates"]), "Suppressed row was written")


def validate_seal(seal, n, split):
    check(seal.get("protocol") == PROTOCOL, "Wrong sealed protocol")
    check(seal.get("q") == Q, "Wrong sealed Q")
    check(seal.get("p") == list(P), "Wrong sealed p")
    check(seal.get("thresholds") == list(THRESHOLDS), "Wrong sealed thresholds")
    check(seal.get("samples_sha256") == SAMPLES_SHA, "Wrong sealed samples")
    check(seal.get("source_sha256") == SOURCE_SHA, "Wrong sealed sources")
    regs = seal.get("registration_sha256", {})
    check(set(regs) == set(LANES), "Wrong sealed lane registrations")
    check(all(isinstance(v, str) and len(v) == 64 for v in regs.values()),
          "Malformed registration digest")
    cases = seal.get("cases")
    check(isinstance(cases, list) and len(cases) == n, "Wrong sealed case count")
    check([c.get("index") for c in cases] == list(range(n)), "Wrong sealed indices")
    for case in cases:
        check({"index", "dataset", "task_id", "seed", "first_fork",
               "stock", "single"} <= set(case), "Incomplete sealed case")
        for arm in ("stock", "single"):
            check({"N", "F", "Q", "correct", "failure"} <= set(case[arm]),
                  "Incomplete sealed arm")
    check(seal.get("full90", {}).get("n") == n, "Wrong full90 count")
    check(seal.get("original30", {}).get("n") == split, "Wrong original30 count")
    check(seal.get("new60", {}).get("n") == n - split, "Wrong new60 count")


def validate_lane(root, lane, seal, n):
    base = Path(root) / lane
    indices = expected_indices(lane, n)

    raw = (base / "registration.json").read_bytes()
    reg_sha = digest(raw)
    check(reg_sha == seal["registration_sha256"][lane],
          f"{lane} registration changed")
    reg = json.loads(raw)
    check(reg.get("protocol") == PROTOCOL, f"{lane} protocol")
    check(reg.get("indices") == indices, f"{lane} shard indices")
    check(reg.get("samples") == SAMPLES_SHA, f"{lane} samples")
    check(reg.get("sources") == SOURCE_SHA, f"{lane} sources")
    check(reg["stack"].get("protocol") == STACK_PROTOCOL, f"{lane} stack protocol")
    check(reg["stack"].get("q") == Q and reg["stack"].get("p") == list(P),
          f"{lane} stack budget")
    check(reg["stack"].get("m2t") == THRESHOLDS[0]
          and reg["stack"].get("t2t") == THRESHOLDS[1], f"{lane} stack thresholds")
    check(reg["stack"].get("batch") == 1, f"{lane} stack batch")
    check(reg["gate"].get("status") == "pass", f"{lane} gate")
    check(reg["gate"].get("physical_F") == 1 and reg["gate"].get("physical_Q") == Q,
          f"{lane} gate budget")
    check(reg["gate"].get("projection_layers") == 20, f"{lane} gate layers")
    check(all(reg["gate"].get(k) is True for k in GATE_TRUE), f"{lane} gate flags")

    raw = (base / "complete.json").read_bytes()
    complete = json.loads(raw)
    check(set(complete) == {"files"}, f"{lane} complete schema")
    names = {f"{i:02d}.json" for i in indices}
    check(set(complete["files"]) == names, f"{lane} complete case set")
    actual = {p.name for p in base.glob("[0-9][0-9].json")}
    check(actual == names, f"{lane} directory case set")
    return reg, reg_sha, complete, digest(raw)


def load_case(root, lane, index, reference, complete):
    name = f"{index:02d}.json"
    raw = (Path(root) / lane / name).read_bytes()
    check(digest(raw) == complete["files"][name], f"{lane}/{name} changed")
    case = json.loads(raw)
    check(case.get("index") == index, f"{lane}/{name} index")
    check(case.get("first_fork") == reference.get("first_fork"),
          f"{lane}/{name} first fork")
    for arm in ("stock", "single"):
        c = case[arm]["case"]
        check(c["index"] == index, f"{lane}/{name} {arm} index")
        for key in ("dataset", "task_id", "seed"):
            check(c[key] == reference[key], f"{lane}/{name} {arm} {key}")
        for key in ("N", "F", "Q", "correct", "failure"):
            check(c[key] == reference[arm][key], f"{lane}/{name} {arm} {key}")
    validate_case_pair(case)
    return case


def collect(root, expected_parent=PARENT, expected_n=90, split=30):
    root = Path(root)
    raw = (root / "paired-sealed.json").read_bytes()
    sealed_sha = digest(raw)
    check(sealed_sha == expected_parent, "Not the sealed same-H Q64 parent")
    seal = json.loads(raw)
    validate_seal(seal, expected_n, split)

    lanes, registrations, cases = {}, {}, {}
    for lane in LANES:
        reg, reg_sha, complete, complete_sha = validate_lane(
            root, lane, seal, expected_n)
        registrations[lane] = reg
        lanes[lane] = {
            "indices": reg["indices"],
            "cases": len(reg["indices"]),
            "registration_sha256": reg_sha,
            "complete_sha256": complete_sha,
            "complete_files_sha256": digest_json(complete["files"]),
        }
        for index in reg["indices"]:
            cases[index] = load_case(root, lane, index, seal["cases"][index], complete)

    check(set(cases) == set(range(expected_n)), "Case coverage is not exhaustive")
    common = {
        lane: {k: v for k, v in registrations[lane]["stack"].items() if k != "gpu"}
        for lane in LANES
    }
    check(common["H0"] == common["H4"], "Lane stacks differ outside GPU")

    totals = {name: empty_stats() for name in ("all90", "original30", "new60")}
    meta = empty_stats()
    compact = []
    for index in range(expected_n):
        case = cases[index]
        single = case["single"]["case"]
        observe = case["single"]["observe"]
        check(isinstance(observe, list), "Observe is not a list")
        found = inventory(single, observe=observe, strict=True)
        meta.update({key: found[key] for key in META})
        totals["all90"].update(found)
        totals["original30" if index < split else "new60"].update(found)
        summary = stats(found)
        entry = {
            "index": index,
            "lane": "H0" if index % 2 == 0 else "H4",
            "treated": case["first_fork"] is not None,
            "first_writes": summary["first_writes"],
            "cold": summary["cold"],
            "resident": summary["resident"],
        }
        if case["first_fork"] is not None:
            entry["first_fork"] = {
                "f": case["first_fork"]["f"],
                "row": case["first_fork"]["row"],
            }
        compact.append(entry)

    check(meta["proposal_calls"] <= meta["observe_calls"], "Observe proposal ledger")
    check(meta["proposal_calls"] == meta["suppressed_proposals"],
          "Suppressed proposal ledger")

    return {
        "protocol": "q64-first-successor-write-inventory-v2",
        "scope": ("first natural successor M2T per position while the head has a "
                  "sampled MASK; cold/resident and delivered/changed/returned are "
                  "descriptive counts, not an acceptance or vote result"),
        "parent_run": root.name,
        "parent_sha256": sealed_sha,
        "sealed_sha256": sealed_sha,
        "analysis_script_sha256": digest(Path(__file__).read_bytes()),
        "validation": {
            "sealed_cases": expected_n,
            "lanes": lanes,
            "shards": {"even": "H0", "odd": "H4"},
            "protocol": PROTOCOL,
            "stack_protocol": STACK_PROTOCOL,
            "q": Q,
            "p": list(P),
            "thresholds": list(THRESHOLDS),
            "samples_sha256": SAMPLES_SHA,
            "source_sha256": SOURCE_SHA,
            "arm": "single",
            "first_fork_cases": sum(c["first_fork"] is not None for c in cases.values()),
            "observations": dict(meta),
        },
        "all90": {"cases": expected_n, **stats(totals["all90"])},
        "original30": {"cases": split, **stats(totals["original30"])},
        "new60": {"cases": expected_n - split, **stats(totals["new60"])},
        "cases": compact,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parent-sha", default=PARENT)
    parser.add_argument("--cases", type=int, default=90)
    parser.add_argument("--split", type=int, default=30)
    args = parser.parse_args(argv)
    result = collect(args.root, expected_parent=args.parent_sha,
                     expected_n=args.cases, split=args.split)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out is None:
        print(text)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(text + "\n")
    os.replace(temporary, args.out)


if __name__ == "__main__":
    main()
