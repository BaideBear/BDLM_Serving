"""Independent compact witness for frozen #1, and a separate same-A1 cap=64 run."""
import argparse
import gzip
import json
from pathlib import Path
import zlib

from . import llada_combined_qualify as v

PROMPT = "389915e273844bc2e2d0b7ce752f8809566838118fd3735a45d0cfbc535617db"
TASK = dict(index=1, task_id="gsm8k/251", seed=17001, origin=65, input_sha256=PROMPT)
Q, SHORT = 64, 64


def positive(archive):
    from .llada_combined_reduce import receipt, read_lane, ROOT
    manifest = json.loads((ROOT/"benchmarks/frozen90/manifest.json").read_bytes())
    source = receipt(archive/"verify/source.sha256")
    rows, rec = read_lane(archive, "A1", manifest, source, prefix=9)
    row = next(r for r in rows if r["q"] == Q and r["index"] == 1)
    v.need(all(row[k] == val for k, val in TASK.items()), "positive input mismatch")
    group = {}
    with gzip.open(archive/"A1/records.jsonl.gz", "rt") as stream:
        for line in stream:
            a = json.loads(line)
            if a["kind"] == "arm" and (a["q"], a["index"]) == (Q, 1):
                group[a["arm"]] = a["report"]
    c = group["combined"]
    k, stop, t = c["eos_signal_F"], c["eos_stop"], c["trace"]
    split = t[k-1]["head_start"] + 32
    ids = c["output_ids"]
    joint = [e for e in t[:k] if e["phase"] == "dense_joint" and e["tail_rows"][0] == split]
    pay = t[k:]
    v.need(joint and stop <= split and stop == len(ids)+TASK["origin"]
           and ids[-1] == v.EOS and v.EOS not in ids[:-1] and v.MASK not in ids
           and any(e["tail_rows"] for e in pay) and split not in c["promoted"]
           and not c["failure"] and not pay[-1]["dirty_after"], "not a tail-debt EOS witness")
    return dict(kind="verified_head_eos_and_successor_debt", **TASK, q=Q, cap=v.CAP, lane="A1",
                uuid=rec["stack"]["uuid"], stack=rec["stack"], source=source,
                raw_path=str(archive/"A1/records.jsonl.gz"), raw_sha256=rec["sha256"],
                combined_sha256=row["arms"]["combined"]["trace_sha256"],
                physical_successor_start=split, last_dense_F=joint[-1]["F_index"],
                signal_F=k, eos_absolute=stop-1, delivered_absolute=[TASK["origin"], stop-1],
                settle=[{key: e[key] for key in ("F_index","phase","q","head_rows","tail_rows",
                        "sampled","updates","dirty_before","dirty_paid","dirty_after","promoted",
                        "retired","discarded_debt","layer_physical_q","layer_kv_writes","lm_head_q")}
                        for e in pay], cost_same_input={key:row["arms"][key] for key in ("wb","combined")},
                cost_note="wb disables early EOS but still delivered an EOS token")


def run_cap():
    raise SystemExit("A1 revoked; historical compare-cap remains read-only")


def cap_checks(runs):
    from .llada_joint_factor import audit
    x, y = runs["wb"], runs["combined"]
    audit(x, TASK["origin"], SHORT, v.MASK, v.EOS, offer=Q, resample_writeback=True)
    v.need(x["trace"] == y["trace"] and x["output_ids"] == y["output_ids"]
           and x["F"] == y["F"] and x["Q"] == y["Q"] and not x["failure"] and not y["failure"]
           and v.EOS not in y["output_ids"] and v.MASK not in y["output_ids"]
           and y["eos_signal_F"] is None and y["eos_stop"] is None
           and y["eos_settle_F"] == y["eos_settle_Q"] == 0
           and y["joint_F"] > 0 and len(y["output_ids"]) == SHORT
           and not y["trace"][-1]["dirty_after"], "not a measured no-EOS cap endpoint")
    return dict(**TASK, q=Q, cap=SHORT, F=y["F"], Q=y["Q"], joint_F=y["joint_F"],
                delivered=len(y["output_ids"]), contains_eos=False, paid_eos_F=0, paid_eos_Q=0,
                dirty_after_last=[], same_ids=True, same_trace=True, trace_sha256=v.digest(y["trace"]),
                output_sha256=v.digest(y["output_ids"]))


def compare_cap(archive, witness):
    from .llada_combined_reduce import receipt
    lane = archive/"A1"
    v.need((lane/"exit").read_text().split() == ["0","0","0"], "cap relay incomplete")
    path = lane/"records.jsonl.gz"
    with gzip.open(path, "rt") as f:
        events = [json.loads(line) for line in f]
    pos = json.loads(witness.read_bytes())
    start, wb, combined, complete = events
    v.need([r["kind"] for r in events] == ["start","arm","arm","complete"]
           and [wb["arm"], combined["arm"]] == ["wb","combined"]
           and all(start[k] == pos[k] == val for k,val in TASK.items())
           and start["stack"] == pos["stack"] and start["q"] == pos["q"] == Q
           and start["cap"] == SHORT and pos["cap"] == v.CAP, "cap witness pairing drift")
    compact = cap_checks({"wb":wb["report"], "combined":combined["report"]})
    v.need(complete["compact"] == compact, "cap compact drift")
    return dict(positive_witness=receipt(witness), raw_path=str(path), raw_sha256=receipt(path),
                uuid=start["stack"]["uuid"], **compact)


def natural(archive, q):
    """Read only newline-closed events; bind to case digest, not a live file SHA."""
    from . import llada_joint_factor as factor, llada_v5_2b as fixed
    from .llada_combined_reduce import ROOT
    raw = archive/"A0/records.jsonl.gz"
    data = zlib.decompressobj(31).decompress(raw.read_bytes()).split(b"\n")[:-1]
    events = (json.loads(line) for line in data)
    reg, start = next(events), next(events)
    v.need(reg["protocol"] == v.PROTOCOL and reg["base"] == v.BASE and reg["cap"] == v.CAP
           and reg["uuid"] == start["uuid"] == v.GPUS["A0"] and start["host"] == "n1"
           and reg["source"] == "e14865554da5ca968e65c0753652faa6481145342c9ba29ed56dd2a7ee0be7d9",
           "natural control registration")
    ident = json.loads((ROOT/"benchmarks/frozen90/manifest.json").read_bytes())["samples"][16]
    arms = {}
    for r in events:
        if r.get("index") != 16 or r.get("q") != q:
            continue
        if r["kind"] == "arm":
            v.need(r["arm"] not in arms, "duplicate arm")
            arms[r["arm"]] = r
            continue
        v.need(r.pop("kind") == "case" and v.digest({k:val for k,val in r.items() if k != "hash"}) == r["hash"],
               "case digest mismatch")
        v.need(all(r[k] == ident[k] for k in ("index","task_id","seed","dataset"))
               and all(all(a[k] == r[k] for k in ("index","task_id","seed","input_sha256","origin","q","lane"))
                       for a in arms.values()), "natural paired inputs differ")
        reports = {name:a["report"] for name,a in arms.items()}
        checks = v.qualify(reports, r["origin"], q, 16, r["input_sha256"])
        v.need(v.digest(checks) == v.digest(r["checks"]), "physical replay differs")
        control = "wb" if q == 64 else "fixed"
        c, p = reports["combined"], reports[control]
        v.need(c["trace"] == p["trace"] and c["output_ids"] == p["output_ids"]
               and q in (32, 64) and len(c["output_ids"]) == v.CAP and not c["failure"]
               and v.MASK not in c["output_ids"] and v.EOS not in c["output_ids"] and c["eos_signal_F"] is None
               and c["eos_stop"] is None and c["eos_settle_F"] == c["eos_settle_Q"] == 0
               and not c["trace"][-1]["dirty_after"], "not a true identical no-EOS cap pair")
        for n in (control, "combined"):
            score = r["arms"][n]
            v.need(score == arms[n]["score"] and score["ids_sha256"] == v.digest(reports[n]["output_ids"])
                   and score["trace_sha256"] == v.digest(reports[n]["trace"])
                   and score["F"] == reports[n]["F"] and score["Q"] == reports[n]["Q"], "score receipt mismatch")
        return dict(kind="natural_no_EOS_at_registered_cap", case_sha256=r["hash"], lane="A0",
                    uuid=start["uuid"], q=q, cap=v.CAP, input_sha256=r["input_sha256"], index=16,
                    task_id=r["task_id"], seed=r["seed"], origin=r["origin"], delivered=v.CAP,
                    contains_eos=False, same_ids=True, same_trace=True, final_dirty=[],
                    eos_settle_F=0, eos_settle_Q=0, control=control, combined=r["arms"]["combined"],
                    stack=start, source=reg["source"], raw_path=str(raw),
                    scope="verified closed case; not a whole-lane receipt")
    raise ValueError("target case not yet closed in the stream")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("positive","run-cap","compare-cap","natural"))
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--q", type=int, choices=(32,64), default=32)
    args = ap.parse_args()
    if args.mode == "run-cap":
        run_cap()
    elif args.mode == "natural":
        print(json.dumps(natural(args.paths[0], args.q), separators=(",", ":"), allow_nan=False))
    else:
        obj = (positive if args.mode == "positive" else compare_cap)(*args.paths)
        print(json.dumps(obj, separators=(",", ":"), allow_nan=False))
