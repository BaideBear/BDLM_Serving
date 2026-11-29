"""Reconcile the bounded first-mixed-call witness on n164; never authorize formal90.

python3 gemma_stock_open_parent_a2_verify.py RESULT_DIR
Exit 2: complete measurements but at least one gate failed. Bad/missing receipts raise.
"""
from hashlib import sha256
import json
import math
from pathlib import Path


UUID = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"
CASES = (13, 14)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stream(path, mode):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    require([e["kind"] for e in events] == ["loaded", "case", "case", "complete"], "incomplete stream")
    require(all(e["mode"] == mode for e in events) and events[0]["uuid"] == UUID, "worker identity")
    require(events[-1]["indices"] == list(CASES) == [e["index"] for e in events[1:-1]], "case order")
    return {e["index"]: e["receipt"] for e in events[1:-1]}


def prefix_digest(trace, n):
    steps = trace["steps"][:n]
    require(0 < n == len(steps), "prefix length")
    enc = sum(e["encoded"] for e in steps)
    view = dict(trace, steps=steps, positions=trace["positions"][:n],
                physical_argmax=trace["physical_argmax"][:n], encoder=trace["encoder"][:1+enc],
                physical=trace["physical"][:1+n+enc], notes=[v for v in trace["notes"] if v["tick"] < n])
    return sha256(json.dumps(view, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def visibility(c):
    diffs, logits = c["max_delta_by_layer"], c["logits_max_delta"]
    require(set(diffs) == set(logits) == {"repeat", "A", "C"}, "perturbation set")
    for k in diffs:
        require(set(diffs[k]) == set(logits[k]) == {"head", "tail"}, "side set")
        for side, vec in diffs[k].items():
            require(len(vec) == 30 and all(math.isfinite(v) and v >= 0 for v in [*vec, logits[k][side]]),
                    "invalid numerical evidence")
    def unchanged(k, side):
        return not any(diffs[k][side]) and logits[k][side] == 0
    def changed(k, side):
        return any(diffs[k][side]) and logits[k][side] > 0
    return dict(repeat_equal=all(unchanged("repeat", side) for side in ("head", "tail")),
                C_to_head_invariant=unchanged("C", "head"), C_to_tail_positive=changed("C", "tail"),
                A_to_head_positive=changed("A", "head"), A_to_tail_positive=changed("A", "tail"))


def audit(s, l, verified, i):
    check = verified["candidate"]
    require(s["gpu"] == UUID and s["identity"] == verified["reference"]["identity"]
            and s["identity"]["index"] == i and s["q"] == 32 and s["p"] == [1, 4], "wrong stock arm")
    mother_ok = all(check[k] is True for k in ("compact_equal", "recorded_trajectory_equal",
                    "same_registered_gpu", "full_ids_equal", "full_bills_equal")) and check["first_difference"] == {}
    if l["status"] != "mixed_witness":
        return dict(valid=False, status=l["status"], same_card_mother=mother_ok)
    n, trace = l["prefix_ticks"], s["trace"]
    signal = trace["steps"][n-1]
    base = len(trace["encoder"][0][0]) + 256*signal["ordinal"]
    start = base + 256
    head = signal["parts"][0]
    remaining = signal["head_mask_before"] - len(head["admitted"]) + len(head["revoked"])
    opened, post, m = l["open_event"], l["policy_post_open"], l["mixed"]
    c, g = m["causal"], m["geometry"]
    opart, = opened["parts"]
    closed = [e["parts"][0] for e in post]
    refs = trace["steps"][n:n+len(post)]
    require(len(refs) == len(closed) and closed, "unaligned post-OPEN events")
    checks = dict(same_card_mother=mother_ok, prefix_equal=l["prefix_trace_sha256"] == prefix_digest(trace, n),
        signal=(signal["tick"] == n-1 == l["signal_tick"] and 0 < remaining == l["unresolved"] <= 64
                and bool(signal["sampled_absolute"]) and l["no_accepted_eos"] is True),
        open32=(opened["tick"] == n and opened["positions"] == list(range(start, start+32))
                and (opened["decoder_F"], opened["decoder_Q"], opened["encoder_F"]) == (1, 32, 0)
                and opart["ordinal"] == signal["ordinal"]+1 and opart["rows"] == opart["sampled"] == list(range(32))
                and (opart["age_before"], opart["age_after"]) == (0, 1)),
        head_rows_and_route_equal=all(e["route"] == ref["route"] and p["rows"] == ref["parts"][0]["rows"]
                                     and e["tick"] == ref["tick"]+1 for e, p, ref in zip(post, closed, refs)),
        no_earlier_mixed=all(len(e["parts"]) == 1 and e["positions"] == ref["positions"]
                             for e, ref in zip(post[:-1], refs)),
        mixed_width=(g["tick"] == post[-1]["tick"] and g["head"] == refs[-1]["positions"]
                     and len(post[-1]["parts"]) == 2 and len(g["head"]) > 0
                     and 0 < len(g["tail"]) <= 32-len(g["head"])
                     and all(start <= p < start+256 for p in g["tail"])
                     and post[-1]["positions"] == g["head"]+g["tail"]
                     and post[-1]["decoder_F"] == 1 and post[-1]["decoder_Q"] == len(post[-1]["positions"])),
        actual_mask_all_30=m["policy_mask_all_30"] is True, replay_mask_all_30=c["mask_all_30"] is True,
        diagnostic_billing=(c["diagnostic_decoder_F"], c["diagnostic_decoder_Q"]) ==
                            (4, 4*len(post[-1]["positions"])), **visibility(c))
    diffs = c["max_delta_by_layer"]["C"]["head"]
    fields = sorted(k for k in set(closed[-1]) | set(refs[-1]["parts"][0])
                    if closed[-1].get(k) != refs[-1]["parts"][0].get(k))
    checks["stock_head_part_equal_at_mix"] = not fields
    return dict(valid=all(checks.values()) and l["valid"] is True, checks=checks,
                signal_tick=signal["tick"], unresolved=remaining, open_tick=opened["tick"],
                mixed_tick=g["tick"], head_q=len(g["head"]), tail_q=len(g["tail"]),
                first_divergent_layer_C_to_head=next((j for j, v in enumerate(diffs) if v), None),
                logits_max_delta=c["logits_max_delta"], head_fields_changed_at_mix=fields,
                diagnostic_F=c["diagnostic_decoder_F"], diagnostic_Q=c["diagnostic_decoder_Q"])


def verify(root):
    sf, lf, vf = (root / name for name in ("s-qualification.stream", "l-qualification-r1.stream", "s-verify.json"))
    s, l, v = stream(sf, "s"), stream(lf, "l"), json.loads(vf.read_text())
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (sf, lf, vf, root/"src-l1"/"stage.sha256")}
    require(v["stream_sha256"] == hashes[sf.name], "S raw digest mismatch")
    cases = {i: audit(s[i], l[i], v["cases"][str(i)], i) for i in CASES}
    return dict(scope="A2 natural first mixed call only", valid=all(row["valid"] for row in cases.values()),
                formal_authorized=False, full_L_trajectory_verified=False, sha256=hashes, cases=cases)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = verify(parser.parse_args().root)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["valid"] else 2)
