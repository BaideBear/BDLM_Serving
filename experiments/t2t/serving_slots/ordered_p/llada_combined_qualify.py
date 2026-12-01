"""Offline checks for same-card frozen-offer trajectories (no CUDA imports)."""
from collections import Counter
from hashlib import sha256
import json

from .llada_eos_frontier import opportunity

B, CAP, MASK, EOS = 32, 2048, 156895, 156892
BASE = "16322b64a74279ca23d281cde9683fe5c79ddd5b"
PROTOCOL = "llada-combined-a800-v1"
GPUS = dict(zip(("A0", "A1", "A2", "A3"), (
    "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1", "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
    "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5", "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c")))
# Two registered historical probes per small tier, on their original physical lanes.
SMALL = {"A0": [(4, 2), (8, 0)], "A1": [(4, 35), (8, 40)],
         "A2": [(16, 0)], "A3": [(16, 40)]}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(v):
    return sha256(json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def plan(lane):
    j = list(GPUS).index(lane)
    big = [(q, i) for i in range(j, 90, 4) for q in ((32, 64) if j < 2 else (64, 32))]
    return big[:2] + SMALL[lane] + big[2:]


def arms(q, i):
    if q == 64:
        names = ["fixed", "wb", "paid", "combined"]
    elif q == 32:
        names = ["fixed", "combined"] + (["paid"] if i in (0, 30) else [])
    else:
        need(q in (4, 8, 16), "unregistered tier")
        names = ["paid", "combined"]
    k = i % len(names)
    return names[k:] + names[:k]


def physical(report, origin, offer, *, wb):
    """Replay resident keys, token state and actual edits. Count exposure over ALL rounds."""
    from .llada_open32 import ordinary, Law, Block
    ids = {}
    resident = set(range(origin))
    dirty, fired = set(), set()
    counts = Counter()
    for i, e in enumerate(report["trace"], 1):
        rows, samples = e["rows"], e["sampled"]
        n, head, phase = len(rows), e["head_start"], e["phase"]
        need(phase in ("ordinary", "dense_joint", "paid_eos") and 0 < n <= offer
             and rows == sorted(set(rows)) and rows[0] >= origin
             and rows[-1] < origin + CAP and e["offer"] == offer
             and e["F_index"] == i and e["F"] == 1 and e["q"] == e["lm_head_q"] == n
             and e["layer_physical_q"] == e["layer_kv_writes"] == [n] * 20,
             f"physical geometry F{i}")
        h = list(range(max(origin, head), min(origin + CAP, head + B)))
        tail = list(range(head + B, head + 2*B))
        eligible = offer == 64 and head + 2*B <= origin + CAP and not any(ids.get(r) == EOS for r in h)
        before = set(rows)
        sets = (before | resident) - (dirty - before)
        end = 1 + max(r for r in sets if r < (rows[-1]//B + 1)*B)
        need(e["visible_kv"] == end and e["masked_kv"] == sorted(set(range(end))-sets)
             and e["cold"] == sorted(before-resident) and e["dirty_before"] == sorted(dirty)
             and e["dirty_paid"] == sorted(dirty & before)
             and e["expert_extra_calls"] == 19*(len({r//B for r in rows})-1),
             f"visibility/dirty F{i}")
        extra = set()
        if phase == "paid_eos":
            need(rows == sorted(dirty)[:offer] and not samples and not e["updates"]
                 and not any(e[k] for k in ("prefix", "promoted", "retired", "discarded_debt"))
                 and e["head_rows"] == [r for r in rows if r < head+B]
                 and e["tail_rows"] == [r for r in rows if r >= head+B], f"EOS debt F{i}")
        elif eligible:
            need(phase == "dense_joint" and rows == h+tail and e["head_rows"] == h
                 and e["tail_rows"] == tail and not e["prefix"], f"two-block projection F{i}")
            normal = set()
            for block in (h, tail):
                if any(ids.get(r, MASK) == MASK for r in block):
                    normal.update(block)
                elif wb and block[0] not in fired and dirty.intersection(block):
                    fired.add(block[0])
                    extra.update(dirty.intersection(block))
                    counts["wb_blocks"] += 1
            need(samples == sorted(normal | extra), f"joint sampler F{i}")
        else:
            b = set(h)
            p = ordinary(min(B, offer), Block(h[0], len(h), {r for r in h if ids.get(r, MASK) == MASK},
                                              dirty & b, resident & b), Law(1, 8))
            need(phase == "ordinary" and rows == e["head_rows"] == list(p.rows)
                 and not e["tail_rows"] and samples == list(p.sampled)
                 and e["prefix"] == list(p.optional_prefix), f"ordered ordinary F{i}")
        resident |= before
        dirty -= before
        changed = []
        for r, old, new in e["updates"]:
            need(r in samples and ids.get(r, MASK) == old and old != new, f"edit F{i}")
            ids[r] = new
            dirty.add(r)
            changed.append(r)
        need(changed == sorted(set(changed)), f"duplicate/unordered write F{i}")
        dirty.difference_update(e["discarded_debt"])
        need(sorted(dirty) == e["dirty_after"], f"unpaid edit F{i}")
        counts[phase+"_F"] += 1
        counts[phase+"_Q"] += n
        counts["wb_sample_F"] += bool(extra)
        counts["wb_sample_rows"] += len(extra)
        counts["wb_edits"] += len(extra.intersection(changed))
    need(report["F"] == len(report["trace"]) and report["Q"] == sum(e["q"] for e in report["trace"])
         and report["prefill_F"] == 1 and report["prefill_Q"] == origin
         and all(not report[k] for k in ("signals", "OPEN_F", "OPEN_Q", "rebuild_F", "rebuild_Q")),
         "prefill/decoder bill")
    return dict(counts)


def eos_pair(control, candidate, origin, offer):
    pred = opportunity(dict(control, origin=origin, cap=CAP), offer=offer)
    k = pred["signal_F"]
    need(candidate["trace"][:k] == control["trace"][:k] and candidate["eos_signal_F"] ==
         (k if pred["triggered"] else None), "pre-EOS trace fork")
    need(all(candidate[a] == pred[b] for a, b in (
        ("F", "F"), ("Q", "Q"), ("eos_stop", "stop"), ("output_ids", "ids"),
        ("eos_settle_F", "pay_F"), ("eos_settle_Q", "pay_Q")))
        and candidate["failure"] == (None if pred["triggered"] else control["failure"]),
        "EOS outcome/bill")
    for j, e in enumerate(candidate["trace"][k:]):
        debt = pred["debt"][j*offer:]
        need(e["phase"] == "paid_eos" and e["rows"] == e["dirty_paid"] == debt[:offer]
             and e["dirty_before"] == debt and e["dirty_after"] == debt[offer:]
             and not e["updates"] and not e["sampled"], "EOS did not settle real debt")
    return {k: pred[k] for k in ("triggered", "same_ids", "signal_F", "pay_F", "pay_Q")}


def qualify(reports, origin, q, i, prompt_sha):
    from . import llada_joint_factor as factor, llada_v5_2b as fixed
    need(list(reports) == arms(q, i), "arm order or identity")
    counts = {k: physical(r, origin, q, wb=k in ("wb", "combined")) for k, r in reports.items()}
    for name in ("fixed", "wb"):
        if name in reports:
            if name == "wb":
                factor.audit(reports[name], origin, CAP, MASK, EOS, offer=q, resample_writeback=True)
            else:
                fixed.audit(reports[name], origin, CAP, MASK, EOS, offer=q)
    checks = {}
    for a, b in (("fixed", "paid"), ("wb" if q == 64 else "fixed", "combined")):
        if a in reports and b in reports:
            checks[a+":"+b] = eos_pair(reports[a], reports[b], origin, q)
    if q == 64:
        for a, b in (("fixed", "wb"), ("paid", "combined")):
            def wrap(name):
                return dict(case=dict(reports[name], origin=origin, input_sha256=prompt_sha))
            checks[a+":"+b] = factor.compare(wrap(a), wrap(b), MASK)
    elif "paid" in reports:
        need(reports["paid"] == reports["combined"], "single-block paid/combined reports differ")
        checks["paid:combined"] = "identical"
    return dict(physical=counts, contrasts=checks)
