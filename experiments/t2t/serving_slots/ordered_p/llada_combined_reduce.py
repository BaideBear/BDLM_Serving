"""Revalidate original per-arm JSONL on n164. Emit compact evidence only."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from . import llada_combined_qualify as v
from .llada_combined_run import HIST, ROOT, historical


def receipt(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lane(directory, lane, meta, source, *, skip=0, prefix=None, revoked=False):
    d = directory/lane
    exit_codes = (d/"exit").read_text().split()
    expected_exit = ["255", "0", "0"] if revoked else (["0", "0", "0"] if prefix is None else ["255", "255", "0"])
    v.need(exit_codes == expected_exit,
           lane+" relay did not complete with expected status")
    path = d/"records.jsonl.gz"
    p = v.plan(lane)[skip:]
    if revoked:
        v.need((lane, skip, prefix) == ("A0", 7, 29) and
               receipt(path) == "b3c8259a6eac0835870790fb9a876f50afff9a3a7cb3be66f5545443aa880a6d",
               "not the sealed A0 revocation boundary")
    v.need(0 <= skip < len(v.plan(lane)) and (prefix is None or ((not skip or revoked) and 0 < prefix < len(p))),
           "invalid segment")
    rows, hashes = [], []
    with gzip.open(path, "rt") as stream:
        def read(kind):
            row = json.loads(next(stream))
            v.need(row.pop("kind") == kind, f"{lane}: expected {kind}")
            return row
        reg, start = read("registration"), read("start")
        resume = dict(complete_prefix=skip) if skip else {}
        v.need(reg == dict(**resume, protocol=v.PROTOCOL, base=v.BASE, source=source, lane=lane,
                           uuid=v.GPUS[lane], samples=meta["samples_sha256"], p=[1, 8], cap=v.CAP,
                           thresholds=[.85, .50], history={str(k): val for k, val in HIST.items()},
                           plan=list(map(list, p)), reference=reg["reference"]), "registration drift")
        v.need((start["host"], start["lane"], start["uuid"]) == ("n1", lane, v.GPUS[lane])
               and "A800" in start["device"] and start["weights"] == json.loads(
                   (ROOT/"benchmarks/checkpoints/llada21-weights-sha256.json").read_bytes())
               and start["scorer"] == historical(8)["scorer_sha256"], "device/stack mismatch")
        for q, i in p[:prefix]:
            reports, scores = {}, {}
            identity = None
            for arm in v.arms(q, i):
                a = read("arm")
                name, r, score = a.pop("arm"), a.pop("report"), a.pop("score")
                t = meta["samples"][i]
                v.need(name == arm and a["lane"] == lane and a["q"] == q and a["index"] == i
                       and all(a[k] == t[k] for k in ("index", "seed", "task_id", "dataset"))
                       and (identity is None or a == identity), "case/arm identity drift")
                v.need(v.digest(r["trace"]) == score["trace_sha256"]
                       and v.digest(r["output_ids"]) == score["ids_sha256"]
                       and all(score[k] == r[k] for k in ("F", "Q", "failure"))
                       and type(score["correct"]) is bool and 0 <= score["N"] <= len(r["output_ids"])
                       and (not score["failure"] or not score["correct"]), "score evidence mismatch")
                reports[name], scores[name], identity = r, score, a
            checks = v.qualify(reports, identity["origin"], q, i, identity["input_sha256"])
            if q in HIST:
                h = next(r for r in historical(q)["rows"] if r["index"] == i)
                v.need(all(h[k] == identity[k] for k in ("lane", "input_sha256", "seed", "task_id")),
                       "wrong historical probe identity")
                checks["matches_historical_paid"] = h["paid"] == scores["paid"]
            case = read("case")
            want = dict(**identity, arms=scores, checks=checks)
            hashes.append(v.digest(want))
            v.need(case.pop("hash") == hashes[-1] and v.digest(case) == hashes[-1], "case digest drift")
            rows.append(case)
        if prefix is None:
            v.need(read("complete") == dict(lane=lane, hashes=hashes) and stream.read(1) == "",
                   "partial, duplicate or trailing record")
        else:
            q, i = p[prefix]
            # Discard only an unclosed case. Never hide another completed case or accept broken gzip.
            rest = [json.loads(line) for line in stream]
            v.need([r["arm"] for r in rest] == v.arms(q, i)[:len(rest)]
                   and all((r["kind"], r["lane"], r["q"], r["index"]) == ("arm", lane, q, i)
                           for r in rest), "interrupted stream did not end at stated boundary")
    return rows, dict(stack=start, registration=reg, sha256=receipt(path), preserved=len(rows),
                      exit=exit_codes, prefix_only=prefix is not None)


def summarize(rows, a, b):
    def totals(key):
        arms = [r["arms"][key] for r in rows]
        n, f, q = [sum(x[k] for x in arms) for k in ("N", "F", "Q")]
        return dict(N=n, F=f, Q=q, correct=sum(x["correct"] for x in arms),
                    failures=sum(bool(x["failure"]) for x in arms), decoder_TE=n/q,
                    macro_TPF=mean(x["N"]/x["F"] for x in arms))
    wins, losses, delta_tpf, id_changes = [], [], [], []
    for r in rows:
        x, y = r["arms"][a], r["arms"][b]
        if y["correct"] and not x["correct"]:
            wins.append(r["index"])
        if x["correct"] and not y["correct"]:
            losses.append(r["index"])
        if x["ids_sha256"] != y["ids_sha256"]:
            id_changes.append(r["index"])
        delta_tpf.append(y["N"]/y["F"] - x["N"]/x["F"])
    return dict(cases=len(rows), control=totals(a), candidate=totals(b), rescued=wins, lost=losses,
                different_ids=id_changes, mean_delta_TPF=mean(delta_tpf),
                TPF_up=sum(d > 0 for d in delta_tpf), TPF_down=sum(d < 0 for d in delta_tpf),
                TPF_equal=delta_tpf.count(0))


def summarize_tier(rows, q):
    residents = sorted(rows, key=lambda r: r["index"])
    expected = list(range(90)) if q >= 32 else sorted(i for lane in v.GPUS for n, i in v.SMALL[lane] if n == q)
    v.need([r["index"] for r in residents] == expected, f"missing/duplicate Q{q} cases")
    if q in HIST:
        match = all(r["checks"]["matches_historical_paid"] and
                    r["checks"]["contrasts"]["paid:combined"] == "identical" for r in residents)
        old = historical(q)
        return dict(measured_gate=len(rows), measured_indices=expected, historical_reuse_supported=match,
                    source="historical paid-EOS, not 90 new combined measurements", sha256=HIST[q],
                    historical={k: old[k]["paid"] for k in ("all90", "original30", "new60")},
                    gate=summarize(residents, "paid", "combined"))
    contrasts = [("fixed", "combined")]
    if q == 64:
        contrasts.extend([("fixed", "paid"), ("wb", "combined"), ("fixed", "wb"), ("paid", "combined")])
    out = {}
    for cohort, group in (("all90", residents), ("original30", residents[:30]), ("new60", residents[30:])):
        ledger = Counter()
        for r in group:
            c = r["checks"]["physical"]["combined"]
            ledger.update(c)
            for k in ("wb_blocks", "wb_edits"):
                ledger[k+"_cases"] += bool(c.get(k, 0))
            contrast = ("wb" if q == 64 else "fixed") + ":combined"
            ledger["eos_trigger_cases"] += r["checks"]["contrasts"][contrast]["triggered"]
        out[cohort] = dict(physical=dict(ledger), pairs={a+":"+b: summarize(group, a, b) for a, b in contrasts})
    return out


def joined(old, new, lane, meta, skip, *, prefix_only=False):
    def identity(directory):
        return receipt(directory/"verify/source.sha256")
    # The reviewed source snapshots differ only in transport and the case offset.
    before, after = identity(old), identity(new)
    v.need((before, after) == (
        "02bb40862f2718bd9acfc49750c62ab756cdc9ab9e23750059160e5cdd1d813a",
        "e14865554da5ca968e65c0753652faa6481145342c9ba29ed56dd2a7ee0be7d9"),
        "unknown recovery code pair")
    rows, pre = read_lane(old, lane, meta, before, prefix=skip)
    if prefix_only:
        return rows, pre
    tail, post = read_lane(new, lane, meta, after, skip=skip)
    v.need(pre["stack"] == post["stack"] and pre["registration"]["reference"] == post["registration"]["reference"]
           and [[r["q"], r["index"]] for r in rows+tail] == list(map(list, v.plan(lane))),
           "resume stack or case mismatch")
    return rows+tail, dict(post, interrupted=pre)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--resume", nargs=3, action="append", metavar=("LANE", "NEW_ARCHIVE", "SKIP"))
    ap.add_argument("--only-lane", choices=v.GPUS, help="compact shard, never a tier seal")
    ap.add_argument("--prefix-only", action="store_true", help="audit the interrupted prefix only")
    a = ap.parse_args()
    source = receipt(ROOT.parent/"source.sha256")
    meta = json.loads((ROOT/"benchmarks/frozen90/manifest.json").read_bytes())
    cases, receipts = [], {}
    resumes = {lane: (Path(path), int(skip)) for lane, path, skip in a.resume or []}
    v.need(len(resumes) == len(a.resume or []) and set(resumes) <= set(v.GPUS), "invalid resume lanes")
    if a.prefix_only:
        v.need(a.only_lane in resumes, "prefix inspection requires --only-lane and its --resume")
    for lane in ([a.only_lane] if a.only_lane else v.GPUS):
        if lane in resumes:
            new, skip = resumes[lane]
            r, rec = joined(a.archive, new, lane, meta, skip, prefix_only=a.prefix_only)
        else:
            r, rec = read_lane(a.archive, lane, meta, source)
        cases.extend(r)
        receipts[lane] = rec
    if a.only_lane:
        print(json.dumps(dict(scope="interrupted prefix" if a.prefix_only else "lane only",
                              lane=a.only_lane, receipts=receipts, cases=cases), separators=(",", ":")))
        return
    v.need(len({v.digest({k: x["stack"][k] for k in ("device", "torch", "cuda", "transformers",
                                                       "scorer", "fingerprint", "weights")})
                for x in receipts.values()}) == 1 and len({
                    x["registration"]["reference"] for x in receipts.values()}) == 1, "mixed stack")
    tiers = {q: summarize_tier([r for r in cases if r["q"] == q], q) for q in (4, 8, 16, 32, 64)}
    print(json.dumps(dict(protocol=v.PROTOCOL, source=source, receipts=receipts, tiers=tiers,
                          cases=cases), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
