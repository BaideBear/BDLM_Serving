"""Count physical roles after an unchanged H0 Q128 request; require exact replay."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch


BASE = Path("/data1/project_data/gx-erqw-20261123")
OLD = BASE/"results/gemma-combined-sparse-h0.q128.oWm7WLQl"
PAIRS = BASE/"results/gemma-h0-ibs-q128-audit.930J78bw/gemma_h0_ibs_q128_compact.json"
IBS = BASE/"runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1"
PAIR_SHA = "eb97dee24b774788417b091059e1c8f3a5f988dccd7e773c2cbac6487137e4c1"
BUCKETS = ("sample", "payment_only", "other_no_sample", "verify_with_payment", "verify_no_payment")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sealed(path, pin):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, f"wrong receipt: {path}")
    return json.loads(raw)


def add(counts, width, sampled, paid, verify):
    need(0 < width <= 128 and 0 <= sampled <= width and 0 <= paid <= width
         and 0 <= verify <= width and not (sampled and verify), "invalid Q128 frame")
    if sampled:
        bucket = "sample"
    elif verify:
        bucket = "verify_with_payment" if paid else "verify_no_payment"
    else:
        bucket = "payment_only" if paid == width else "other_no_sample"
    for k, v in (("F",1),("Q",width),("sampled",sampled),("paid",paid),("verified",verify)):
        counts[bucket][k] += v


def empty():
    return {b: Counter() for b in BUCKETS}


def check_bill(counter, bill):
    for k in ("F","Q"):
        need(sum(v[k] for v in counter.values()) == bill["decoder_"+k], "decoder bill mismatch")


def candidate_work(frames, origin, bill):
    counts, ordinal = empty(), 0
    for f in frames:
        local = {p-origin-256*ordinal for p in f["rows"]}
        sampled, debt = set(f["sampled"]), set(f["debt_before"])
        need(len(local) == len(f["rows"]) and sampled <= local <= set(range(256)), "coordinate mismatch")
        paid = len(debt & local)
        need(paid == min(128,len(debt)), "unpaid mandatory positions")
        v = f["verify"]
        if v is not None:
            need(0 <= v[0] < v[1] <= 256 and set(range(*v)) <= local, "unprojected verification")
        add(counts,len(local),len(sampled),paid,0 if v is None else v[1]-v[0])
        ordinal += f["encoded"] is not None
    need(ordinal == bill["encoder_F"], "encoder bill mismatch")
    check_bill(counts,bill)
    return counts


def ibs_work(raw, bill):
    counts, accepted, dirty, head = empty(), set(), set(), 0
    for s in raw["trace"]:
        if s["block"] != head:
            need(s["block"] == head+1 and len(accepted) == 256 and not dirty, "invalid IBS advance")
            head, accepted = head+1, set()
        picks, admits = set(s["positions"]), set(s["admitted"])
        sampled = picks-accepted
        need(len(picks) == s["q"] and dirty <= picks and admits <= sampled
             and picks <= set(range(256*head,256*(head+1))) and not s["cross"], "invalid IBS rows")
        add(counts,len(picks),len(sampled),len(dirty),0)
        accepted.update(admits)
        dirty = admits
    need(head == bill["encoder_F"] and not dirty and len(accepted) == 256, "incomplete stock canvas")
    check_bill(counts,bill)
    return counts


def main(mode, root):
    import gemma_combined_sparse_q128 as original
    from gemma_combined_sparse import store

    pairs = sealed(PAIRS, PAIR_SHA)["pairs"]
    need([p["index"] for p in pairs] == list(range(90)), "wrong panel")
    if mode == "preflight":
        original.main(mode, root)
        return
    need(mode == "run", "wrong mode")
    out = root/"phases"
    out.mkdir()
    original_receipt = original.receipt

    def receipt(task, integrity, frames, eos, bill, ids):
        r = original_receipt(task, integrity, frames, eos, bill, ids)
        i = task["index"]
        p = pairs[i]
        need(r == sealed(OLD/f"H0/Q128/{i:02d}.json", p["candidate_receipt_sha256"]),
             f"physical frame hash, output, identity or bill changed at case {i}")
        raw = sealed(IBS/f"{i:02d}-ibs_cap_128.json", p["ibs_receipt_sha256"])
        tag, origin = raw["events"][0]
        need(tag == "encoder" and origin > 0 and raw["task_id"] == task["task_id"], "IBS identity")
        store(out/f"{i:02d}.json", dict(index=i, fixed=candidate_work(frames,origin,bill),
              ibs=ibs_work(raw,p["ibs"]), candidate_receipt_sha256=p["candidate_receipt_sha256"],
              ibs_receipt_sha256=p["ibs_receipt_sha256"], physical_trace_sha256=r["physical_trace_sha256"]))
        return r

    with patch.object(original, "receipt", receipt):
        original.main(mode, root)
    files = [out/f"{i:02d}.json" for i in range(90)]
    store(out/"complete.json", dict(protocol="gemma-q128-phase-replay-v1", pairs=PAIR_SHA,
          cases=[sha256(f.read_bytes()).hexdigest() for f in files], endpoint="unchanged"))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
