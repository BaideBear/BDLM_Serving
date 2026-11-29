"""Seal one model's fixed-p S-only comparison from complete frozen90 receipts."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import time


P = ("0", "1/8", "1/4", "3/8")
Q = {"llada21": (4, 8, 16), "gemma": (32, 64, 128)}
SAMPLE_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
REUSE_SHA = "8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d"


def check(ok, why):
    if not ok:
        raise ValueError(why)


class Pending(Exception):
    pass


def encoded(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected:
        check(digest(raw) == expected, f"Digest mismatch: {path}")
    return json.loads(raw)


def lines(path):
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line), digest(line)


def require_complete(root, model):
    if model == "llada21":
        for lane in ("H0", "H4"):
            if not (root/lane/"complete.json").is_file():
                raise Pending(f"waiting for {lane} complete.json")
    else:
        for lane in ("A1", "A3"):
            exitfile = root/"gemma-r2"/lane/"exit"
            if not exitfile.exists():
                raise Pending(f"waiting for gemma-r2/{lane}/exit")
            check(exitfile.read_text().split() == ["0", "0"], f"Failed worker: {exitfile}")


def measurements(root, model, tasks):
    table, hashes = {}, {}

    def add(i, q, p, raw, identity, input_hash, source_digest):
        check(type(i) is int and 0 <= i < 90 and q in Q[model] and p in P, "Unknown S slot")
        key = (i, q, p)
        check(key not in table, f"Duplicate S receipt {key}")
        check(all(tasks[i][k] == v for k, v in identity.items()) and "seed" in identity,
              f"Wrong identity/seed for {key}")
        check(isinstance(input_hash, str) and len(input_hash) == 64, "Missing encoded prompt identity")
        check(hashes.setdefault(i, input_hash) == input_hash, f"Prompt changed across arms: {key}")
        small = {k: raw[k] for k in ("N", "F", "decoder_Q", "correct")}
        check(all(type(small[k]) is int for k in ("N", "F", "decoder_Q"))
              and type(small["correct"]) is bool and small["N"] >= 0 and small["F"] > 0
              and 0 < small["decoder_Q"] <= q*small["F"], f"Invalid paid work {key}")
        table[key] = dict(**small, receipt_sha256=source_digest)

    if model == "gemma":
        old = read(root/"gemma-q32-S-reused.json", REUSE_SHA)
        check(old["selection_arms"] == ["S"] and old["reused"] is True, "Incorrect Q32 reuse")
        for si, row in old["rows"].items():
            for p, rec in row["S"].items():
                add(int(si), 32, p, rec, {k: row[k] for k in ("index", "seed", "task_id", "dataset")},
                    row["input_sha256"], digest(encoded(row)))
        for lane in ("A1", "A3"):
            for attempt in ("gemma", "gemma-r2"):
                rows = lines(root/attempt/lane/"progress.jsonl")
                loaded, _ = next(rows)
                check(loaded["kind"] == "loaded" and loaded["close"] is False, "Expected S-only worker")
                done = False
                for r, sha in rows:
                    if r["kind"] == "done":
                        check(not done and r["cases"] == len(loaded["indices"]), "Bad done marker")
                        done = True
                        continue
                    check(not done and r["kind"] == "case" and r["close"] is False
                          and r["i"] in loaded["indices"] and r["q"] in (64, 128),
                          "Unexpected new Gemma case")
                    pos = r["projections"]
                    check(r["F"] == r["decoder_F"]+r["encoder_F"] and len(pos) == r["decoder_F"]
                          and all(0 < len(set(s)) == len(s) <= r["q"] for s in pos)
                          and sum(map(len,pos)) == r["decoder_Q"], "Gemma projection bill mismatch")
                    add(r["i"], r["q"], str(Fraction(*r["p"])), r, {"seed": r["seed"]},
                        r["input_sha256"], sha)
                check(attempt != "gemma-r2" or done, "No final done marker")
    else:
        for lane in ("H0", "H4"):
            h = root/lane
            manifest = read(h/"registration.json")
            check(manifest["manifest"] == SAMPLE_SHA and manifest["frontier_width"] == 0
                  and manifest["prefix"] == "right" and manifest["mask"] == .85
                  and manifest["t2t"] == .5 and manifest["lane"] == lane, "Not the ordered S grid")
            log = [r for r, _ in lines(h/"worker.ndjson")]
            check(read(h/"complete.json")["cases"] == log, "Final LLaDA receipt mismatch")
            for r in log:
                ix, q, p = (r[k] for k in ("i", "q", "p"))
                check(ix in manifest["indices"], "Wrong LLaDA shard")
                a, b = manifest["arms"][p]
                case = read(h/f"q{q}-{ix:02d}-{a}of{b}.json", r["sha"])
                act = case["actual"]
                check(case["p"] == p and q == act["q"] and ix == act["index"]
                      and all(r[k] == act[k] for k in ("N", "F", "correct", "decoder_Q", "failure")),
                      "LLaDA row/summary mismatch")
                trace = act["trace"]
                check(len(trace) == act["F"] and sum(e["q"] for e in trace) == act["decoder_Q"]
                      and all(not e["tail_opened"] and e["layer_physical_q"] == [e["q"]]*20
                              for e in trace), "LLaDA S path/physical bill mismatch")
                add(ix, q, p, act, {k:act[k] for k in ("index", "seed", "task_id", "dataset")},
                    act["input_sha256"], r["sha"])
    expected = {(i,q,p) for i in range(90) for q in Q[model] for p in P}
    check(set(table) == expected, f"Incomplete model grid: {len(expected-set(table))} missing")
    return table


def stats(rows):
    n, f, dq = (sum(r[k] for r in rows) for k in ("N", "F", "decoder_Q"))
    return dict(cases=len(rows), correct=sum(r["correct"] for r in rows), N=n, F=f, decoder_Q=dq,
                macro_TPF=sum(r["N"]/r["F"] for r in rows)/len(rows), pooled_TE=n/dq)


def profiles(table, model, tasks):
    cohorts = dict(all90=range(90), original30=range(30), new60=range(30, 90))
    cohorts.update({name:[i for i, t in enumerate(tasks) if t["dataset"] == name]
                    for name in sorted({t["dataset"] for t in tasks})})
    grid, ranked = {}, []
    for p in P:
        grid[p] = {q: {name:stats([table[i,q,p] for i in indices])
                       for name, indices in cohorts.items()} for q in Q[model]}
    for p, g in grid.items():
        correct = [g[q]["all90"]["correct"] for q in Q[model]]
        rel = [g[q]["all90"]["macro_TPF"]/grid["0"][q]["all90"]["macro_TPF"] for q in Q[model]]
        ranked.append(dict(p=p, worst_correct=min(correct), total_correct=sum(correct),
                           speed_geomean_vs_zero=math.prod(rel)**(1/len(rel))))
    ranked.sort(key=lambda k: (-k["worst_correct"], -k["total_correct"],
                               -k["speed_geomean_vs_zero"], Fraction(k["p"])))
    return grid, ranked


def seal(root, model, samples, out):
    require_complete(root, model)
    tasks = read(samples, SAMPLE_SHA)["samples"]
    check(len(tasks) == 90 and all(t["index"] == i for i,t in enumerate(tasks)), "Bad frozen90")
    table = measurements(root, model, tasks)
    grid, ranking = profiles(table, model, tasks)
    evidence = encoded(dict(schema="ordered-fixed-p-evidence-v1", model=model, grid=grid, ranking=ranking,
                            samples_sha256=SAMPLE_SHA, selection_arms=["S"],
                            source_rows={f"{i}:{q}:{p}":r["receipt_sha256"]
                                         for (i,q,p),r in sorted(table.items())}))
    choice = Fraction(ranking[0]["p"])
    manifest = encoded(dict(schema=f"{model}-ordered-mask-right-prefix-frozen-v1", status="frozen",
                            selection_arms=["S"], samples_sha256=SAMPLE_SHA, model=model,
                            p=[choice.numerator,choice.denominator], scope="paired-opening-ablation",
                            p_only_evidence_sha256=digest(evidence)))
    for name, raw in ((f"{model}-S-evidence.json", evidence), (f"{model}-frozen-p.json", manifest)):
        target = out/name
        with tempfile.NamedTemporaryFile(dir=out) as tmp:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                check(target.read_bytes() == raw, f"Conflicting sealed output {target}")
    return dict(model=model, ranking=ranking, evidence_sha256=digest(evidence), manifest_sha256=digest(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=Q)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--wait", action="store_true", help="wait only for absent completion receipts")
    args = parser.parse_args()
    while True:
        try:
            print(json.dumps(seal(args.root, args.model, args.samples, args.out)), flush=True)
            break
        except Pending as exc:
            if not args.wait:
                parser.exit(75, str(exc)+"\n")
            time.sleep(30)
