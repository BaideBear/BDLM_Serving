"""CPU-only recovery audit: validate whole groups before merging mixed physical lanes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import llada_combined_reduce as r, llada_combined_qualify as v
from . import llada_combined_move_h4 as h

REFERENCE = "58fbe363ed75c648f5ed6e0014cd55023133a09d19e8cb751c328781de6ddbea"
SKIP = dict(A0=7, A1=9, A2=3, A3=1)


def old_new(old, new, lane, meta):
    if lane != "A0":
        return r.joined(old, new, lane, meta, SKIP[lane])
    a, pre = r.joined(old, new, lane, meta, SKIP[lane], prefix_only=True)
    b, post = r.read_lane(new, lane, meta, r.receipt(new/"verify/source.sha256"),
                          skip=7, prefix=29, revoked=True)
    v.need(pre["stack"] == post["stack"] and
           pre["registration"]["reference"] == post["registration"]["reference"] == REFERENCE and
           [(x["q"], x["index"]) for x in a+b] + h.PLAN == v.plan(lane), "revoked plan coverage")
    return a+b, dict(post, interrupted=pre, missing=h.PLAN)


def h4_rows(d, first=False):
    from .llada_paid_eos_formal import arm as rescore
    from transformers import AutoTokenizer
    reg, tasks, refs = h.registration()
    out = d/"H4"
    pre = json.loads((out/"registration.json").read_bytes())
    v.need(r.receipt(out/"registration.json") == "bc569bfee9621594d96e0da7466e4adbb7882436e0fef8e2e42cf2f7589c8b92" and
           r.receipt(d/"overlay.sha256") == "699cdba17dd9c113e2bfa8b69af4d08aa0b1b63ac7488b4c0fcee2f725dd59cd",
           "not the registered replacement")
    # registration() runs in the separate CPU audit tree: check the deployed overlay separately.
    reg["overlay"] = r.receipt(d/"overlay.sha256")
    v.need(pre == dict(kind="registration", **reg) and pre["host"] == "amax", "H4 registration drift")
    tokenizer = AutoTokenizer.from_pretrained(str(h.CHECKPOINT), local_files_only=True, trust_remote_code=True)
    path = out/"worker.jsonl"
    rows, hashes = [], []
    with path.open() as f:
        def read(kind):
            s = next(f)
            v.need(s.endswith("\n"), "partial record")
            e = json.loads(s)
            v.need(e.pop("kind") == kind, "wrong event order")
            return e
        v.need(read("registration") == reg, "H4 worker re-registration drift")
        start = read("start")
        stack = json.loads(h.H4_STACK.read_bytes())["stack"]
        v.need((start["lane"], start["uuid"], start["device"], start["fingerprint"]) ==
               ("H4", stack["gpu"], stack["gpu_name"], stack["checkpoint"]) and
               all(start[k] == stack[k] for k in ("weights","scorer","torch","transformers","cuda")),
               "H4 runtime identity drift")
        for q, i in h.PLAN[:1] if first else h.PLAN:
            ident = dict(lane="H4", origin_lane="A0", uuid=h.UUID, q=q, index=i, seed=tasks[i]["seed"],
                         task_id=tasks[i]["task_id"], dataset=tasks[i]["dataset"], origin=len(refs[i]),
                         input_sha256=v.digest(refs[i]))
            reports, scores = {}, {}
            for name in v.arms(q, i):
                a = read("arm")
                report, scored, arm = a.pop("report"), a.pop("score"), a.pop("arm")
                v.need(a == ident and arm == name and rescore(report, tokenizer, tasks[i]) == scored,
                       "H4 arm identity/score drift")
                reports[name], scores[name] = report, scored
            checks = v.qualify(reports, ident["origin"], q, i, ident["input_sha256"])
            row = dict(**ident, arms=scores, checks=checks)
            hashes.append(v.digest(row))
            v.need(read("case") == json.loads(json.dumps(dict(hash=hashes[-1], **row))),
                   "H4 physical check or case digest drift")
            rows.append(row)
        if not first:
            v.need(read("complete") == dict(lane="H4", uuid=h.UUID, hashes=hashes) and f.read(1) == "",
                   "H4 completion hash chain")
            v.need((out/"worker.exit").read_text().strip() == (out/"supervisor.exit").read_text().strip() == "0"
                   and json.loads((out/"holder-after.json").read_bytes())[0]["pid"] ==
                   int((out/"holder-sole.pid").read_text()), "H4 exit/return receipt")
    rec = dict(stack=start, registration=reg, path=str(path), case_hashes=hashes, first_only=first)
    if not first:
        rec["sha256"] = r.receipt(path)
    return rows, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("revoked", "first", "h4", "all"))
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("h4", type=Path)
    a = ap.parse_args()
    meta = json.loads((r.ROOT/"benchmarks/frozen90/manifest.json").read_bytes())
    cases, receipts = [], {}
    if a.mode in ("revoked", "all"):
        for lane in (SKIP if a.mode == "all" else ("A0", "A1")):
            rows, rec = old_new(a.old, a.new, lane, meta)
            v.need(rec["registration"]["reference"] == REFERENCE, "reference mix")
            cases.extend(rows)
            receipts[lane] = rec
    if a.mode != "revoked":
        rows, receipts["H4"] = h4_rows(a.h4, a.mode == "first")
        cases.extend(rows)
    out = dict(scope=a.mode, protocol="llada-combined-mixed-device-v1", receipts=receipts, cases=cases, case_count=len(cases),
               by_device_offer=dict(Counter(f'{x["lane"]}/Q{x["q"]}' for x in cases)))
    if a.mode == "all":
        v.need(all(len({v.digest(x["stack"][k]) for x in receipts.values()}) == 1
                   for k in ("weights","scorer","torch","transformers","cuda")), "mixed software stack")
        out["tiers"] = {q:r.summarize_tier([x for x in cases if x["q"] == q], q) for q in (4,8,16,32,64)}
        out["hardware"] = "same device within each group; six indices per large tier on H800; not an all-A800 panel"
    print(json.dumps(out, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
