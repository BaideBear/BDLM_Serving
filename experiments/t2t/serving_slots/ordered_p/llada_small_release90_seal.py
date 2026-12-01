"""Validate the two GPU streams on the archive host; publish no generation text."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from ..shared_fixed_shard import DEVICES
from .llada_paid_eos_probe import CAP, EOS, MASK, digest, require, sha256_file
from .llada_small_release90 import CANDIDATE, PROTOCOL, SEALS, TIERS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
GPUS = {lane: DEVICES["A800:"+lane[1:]] for lane in ("A2", "A3")}


def inputs():
    history = {}
    for q, check in SEALS.items():
        path = HERE / "paired_results" / f"llada-paid-eos-q{q}.json"
        require(sha256_file(path) == check, "wrong historical reference")
        history[q] = {r["index"]: r for r in json.loads(path.read_bytes())["rows"]}
    return history, json.loads((ROOT / "benchmarks/frozen90/manifest.json").read_bytes())


def summarize(rows):
    scores = [r["score"] for r in rows]
    ledger = {k: sum(s[k] for s in scores) for k in ("N", "F", "Q", "correct")}
    return dict(cases=len(rows), **ledger, macro_TPF=mean(s["N"]/s["F"] for s in scores),
                decoder_TE=ledger["N"]/ledger["Q"], failures=sum(bool(s["failure"]) for s in scores),
                eos=sum(r["eos"]["early_stop"] for r in rows),
                settle_F=sum(r["eos"]["settle_F"] for r in rows),
                settle_Q=sum(r["eos"]["settle_Q"] for r in rows),
                history_card={k:dict(total=len(group), fully_equal=sum(r["agrees_with_parent"]
                                  for r in group)) for k in ("same", "different")
                              for group in [[r for r in rows if r["same_historical_device"] == (k=="same")]]})


def collect(root, *, progress=False):
    history, panel = inputs()
    weights = json.loads((ROOT / "benchmarks/checkpoints/llada21-weights-sha256.json").read_bytes())
    samples = {x["index"]: x for x in panel["samples"]}
    require(set(samples) == set(range(90)), "frozen panel is incomplete")
    got, done, stacks, refs = {}, {}, set(), set()
    for lane in ("A2", "A3"):
        plan = [(q,i) for i in samples for q in TIERS if
                (history[q][i]["lane"] if history[q][i]["lane"] in ("A2","A3")
                 else history[16][i]["lane"]) == lane]
        seen = []
        files = sorted(root.glob(lane+".try*.log"), key=lambda p:int(p.name.split(".")[1][3:]))
        done[lane] = False
        for path in files:
            require(not done[lane], "attempt after completed lane")
            reg = start = complete = False
            hashes = []
            with path.open("rb") as stream:
                for line in stream:
                    if not line.startswith(b"{") or not line.endswith(b"\n"):
                        continue
                    e = json.loads(line)
                    kind = e["kind"]
                    require(not complete, "extra record after completion")
                    if kind == "registration":
                        require(not reg and e["protocol"] == PROTOCOL and e["candidate"] == CANDIDATE
                                and e["runner"] == sha256_file(HERE/"llada_small_release90.py")
                                and e["samples"] == panel["samples_sha256"] and e["lane"] == lane
                                and e["uuid"] == GPUS[lane] and e["cap"] == CAP and e["p"] == [1,8]
                                and e["thresholds"] == [.85,.50] and e["history"] == {str(k):v for k,v in SEALS.items()}
                                and list(map(tuple,e["plan"])) == plan
                                and sorted(map(tuple,e["skip"])) == sorted(seen), "registration mismatch")
                        refs.add(e["prompt_ids_sha256"])
                        reg = True
                    elif kind == "start":
                        require(reg and not start and e["uuid"] == GPUS[lane] and e["weights"] == weights
                                and e["scorer"] == sha256_file(ROOT/"bdlm_serving/evaluation/scoring.py"),
                                "unexpected runtime")
                        stacks.add(digest({k:e[k] for k in ("cuda","torch","transformers","fingerprint")}))
                        start = True
                    elif kind == "case":
                        row = e["row"]
                        q, i = key = row["q"], row["index"]
                        require(start and digest(row) == e["sha256"] and key not in got
                                and key == plan[len(seen)], "duplicate, out of order or corrupt record")
                        s, ids, end, old = row["score"], row["output_ids"], row["eos"], history[q][i]
                        require(row["protocol"] == PROTOCOL and row["candidate"] == CANDIDATE
                                and row["lane"] == lane and row["uuid"] == GPUS[lane]
                                and all(row[k] == samples[i][k] == old[k] for k in ("index","seed","dataset","task_id"))
                                and row["input_sha256"] == old["input_sha256"] and row["origin"] > 0
                                and row["historical_lane"] == old["lane"]
                                and row["same_historical_device"] == (lane == old["lane"])
                                and row["agrees_with_parent"] == (s == old["paid"]), "identity mismatch")
                        require(len(ids) <= CAP and digest(ids) == s["ids_sha256"]
                                and type(s["correct"]) is bool and (not s["failure"] or not s["correct"])
                                and 0 <= s["N"] <= len(ids) and 0 < s["F"] <= s["Q"] <= q*s["F"]
                                and end["delivered_eos"] == (EOS in ids)
                                and (EOS not in ids or (ids[-1] == EOS and EOS not in ids[:-1]))
                                and 0 <= end["settle_F"] <= end["settle_Q"] <= q*end["settle_F"]
                                and (not end["early_stop"] or (end["delivered_eos"] and MASK not in ids
                                     and not s["failure"]))
                                and (end["early_stop"] or not end["settle_Q"]), "invalid delivery or EOS bill")
                        seen.append(key)
                        hashes.append(e["sha256"])
                        got[key] = {k:v for k,v in row.items() if k != "output_ids"}
                    else:
                        require(kind == "complete" and reg and e["lane"] == lane
                                and e["cases"] == hashes and seen == plan, "invalid completion")
                        complete = done[lane] = True
        if not progress:
            require(done[lane] and seen == plan, f"unfinished lane: {lane}")
    require(len(stacks) <= 1 and len(refs) <= 1, "mixed runtime or panel")
    if progress:
        return dict(formal=False, closed=done, cases_by_tier=dict(Counter(q for q,_ in got)))
    require(len(got) == 270 and len(stacks) == len(refs) == 1, "incomplete archive")
    return dict(protocol=PROTOCOL, candidate=CANDIDATE, formal=True,
                samples_sha256=panel["samples_sha256"], runtime=stacks.pop(), prompt_ids_sha256=refs.pop(),
                tiers={q:{name:summarize([got[q,i] for i in indices]) for name,indices in
                           (("all90",range(90)), ("original30",range(30)), ("new60",range(30,90)))}
                       for q in TIERS}, rows=[got[k] for k in sorted(got)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args()
    print(json.dumps(collect(args.archive, progress=args.progress), allow_nan=False, separators=(",",":")))
