"""Attribute the measured same-H0 Gemma Q128 endpoint gap; no model is loaded."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


BASE = Path("/data1/project_data/gx-erqw-20261123")
PAIRS = BASE / "results/gemma-h0-ibs-q128-audit.930J78bw/gemma_h0_ibs_q128_compact.json"
CAND = BASE / "results/gemma-combined-sparse-h0.q128.oWm7WLQl/H0/Q128"
IBS = BASE / "runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1"
PIN = "eb97dee24b774788417b091059e1c8f3a5f988dccd7e773c2cbac6487137e4c1"
PHASES = ("sample", "payment_only", "other_no_sample", "verify_with_payment", "verify_no_payment")
PHASE_SOURCE = "38e941b9fe884b61c6fd0289459d2679b7e2af0e04f8aea1df4f258d10365cfa"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read_sealed(path, digest):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, f"receipt mismatch: {path}")
    return json.loads(raw)


def decompose(a, b):
    """Symmetric, additive accounting for a minus b; no causal attribution."""
    for arm in (a, b):
        check(arm["N"] >= 0 and arm["decoder_F"] > 0 and arm["encoder_F"] >= 0
              and arm["F"] == arm["decoder_F"] + arm["encoder_F"], "bad forward bill")
    fa, fb = a["F"], b["F"]
    length = (a["N"]-b["N"]) * (Fraction(1, fa)+Fraction(1, fb)) / 2
    rate = -Fraction(a["N"]+b["N"], 2*fa*fb)
    parts = dict(length=length, decoder=rate*(a["decoder_F"]-b["decoder_F"]),
                 encoder=rate*(a["encoder_F"]-b["encoder_F"]))
    delta = Fraction(a["N"], fa)-Fraction(b["N"], fb)
    check(sum(parts.values()) == delta, "TPF terms do not reconcile")
    return {**parts, "total": delta}


def same_ids(c, b):
    # Candidate's published digest covers all returned token IDs, including EOS.
    digest = sha256(json.dumps(b["output_ids"], separators=(",", ":")).encode()).hexdigest()
    same = digest == c["output_sha256"]
    if same:
        check(c["output_length"] == len(b["output_ids"]), "equal hash with unequal length")
    return same


def summarize(rows):
    if not rows:
        return {"cases": 0}
    costs, sums, signs = Counter(), Counter(), Counter()
    for p in rows:
        a, b = p["candidate"], p["ibs"]
        costs.update(decompose(a, b))
        movement = a["N"]*b["F"]-b["N"]*a["F"]
        signs["up" if movement > 0 else "down" if movement < 0 else "equal"] += 1
        for k in ("F", "N", "decoder_F", "encoder_F", "decoder_Q"):
            sums[k] += a[k]-b[k]
    return dict(cases=len(rows), macro_delta={k:float(v/len(rows)) for k,v in costs.items()},
                counts_delta=dict(sums), tpf={k:signs[k] for k in ("up","equal","down")},
                more_forwards=sum(p["candidate"]["F"] > p["ibs"]["F"] for p in rows),
                gains=sum(p["quality"] == "gain" for p in rows),
                losses=sum(p["quality"] == "loss" for p in rows))


def run(pairs, cand, ibs):
    seal = read_sealed(pairs, PIN)
    rows = seal["pairs"]
    check(seal["q"] == 128 and [p["index"] for p in rows] == list(range(90)), "wrong panel")
    for i, p in enumerate(rows):
        a = read_sealed(cand/f"{i:02d}.json", p["candidate_receipt_sha256"])
        b = read_sealed(ibs/f"{i:02d}-ibs_cap_128.json", p["ibs_receipt_sha256"])
        check(all(a[k] == p[k] == b[k] for k in ("index", "task_id", "seed"))
              and all(a[k] == p["candidate"][k] for k in ("correct","N","F","encoder_F","decoder_F"))
              and a["q"] == 128 and b["policy"] == "ibs_cap_128", "case mismatch")
        p["exact"] = same_ids(a,b)
        check(not p["exact"] or (p["candidate"]["N"] == p["ibs"]["N"]
              and p["quality"].startswith("both_")), "same IDs but different length or grade")
    groups = dict(all90=rows, original30=rows[:30], new60=rows[30:],
                  identical_ids=[p for p in rows if p["exact"]],
                  same_N_other_ids=[p for p in rows if not p["exact"] and p["candidate"]["N"] == p["ibs"]["N"]],
                  unequal_N=[p for p in rows if p["candidate"]["N"] != p["ibs"]["N"]])
    groups.update({k:[p for p in rows if p["dataset"] == k] for k in sorted({p["dataset"] for p in rows})})
    return dict(protocol="gemma-q128-same-h0-tpf-gap-v1", pairs_sha256=PIN, direction="fixed minus IBS",
                groups={k:summarize(v) for k,v in groups.items()},
                identical_ids_indices=[p["index"] for p in groups["identical_ids"]])


def phase_totals(rows):
    costs = Counter()
    counts = {name:{k:Counter() for k in PHASES} for name in ("fixed","ibs")}
    for p, obs in rows:
        a, b = p["candidate"], p["ibs"]
        parts = decompose(a,b)
        rate = -Fraction(a["N"]+b["N"], 2*a["F"]*b["F"])
        for name, bill in (("fixed",a),("ibs",b)):
            work = obs[name]
            check(set(work) == set(PHASES), "incomplete phase classification")
            for key in ("Q","F"):
                check(sum(w.get(key,0) for w in work.values()) == bill["decoder_"+key], "wrong phase bill")
            for k, w in work.items():
                f, q = w.get("F",0), w.get("Q",0)
                check(0 <= f <= q <= 128*f and all(0 <= w.get(col,0) <= q for col in
                      ("paid","verified","sampled")), "invalid role counts")
                counts[name][k].update(w)
        decoder = {k:rate*(obs["fixed"][k].get("F",0)-obs["ibs"][k].get("F",0)) for k in PHASES}
        check(sum(decoder.values()) == parts["decoder"], "unaccounted decoder cost")
        costs.update(dict(**decoder, length=parts["length"],encoder=parts["encoder"],total=parts["total"]))
    return dict(n=len(rows), work=counts,
                macro_TPF_terms={k:float(v/len(rows)) for k,v in costs.items()})


def short_prefix_tail(case):
    """Count only one witnessed, post-EOS confirmation at the end of a request."""
    e = case["eos"]
    if e is None:
        return 0
    start,end = e["sealed_prefix"]
    if e["eos_local_end"] > start:
        return 0
    check(0 < e["eos_local_end"] <= start < 128 and end == start+128 and
          e["tick"] == case["decoder_F"]-1 and e["head"] == case["encoder_F"] and
          end-start == e["physical_decoder_width"] and case["F"] > 1, "not a trailing confirmation")
    return e["physical_decoder_width"]


def phase_run(stage, pairs, cand, ibs):
    replay, out = stage/"H0", stage/"H0/phases"
    endpoint = replay/"Q128"
    check(all((replay/f"{p}.exit").read_text().strip() == "0" for p in ("worker","launcher")),
          "replay has not exited cleanly")
    reg = json.loads((replay/"registration.json").read_bytes())
    manifest = sha256((stage/"source.sha256").read_bytes()).hexdigest()
    check(reg["sources"] == manifest == PHASE_SOURCE and reg["combined_sha256"] ==
          "79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655"
          and reg["q"] == 128 and reg["gpu"] == "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb", "wrong replay")
    pid, ticks, first, last = map(int,(replay/"holder-heartbeat.txt").read_text().split())
    check(pid > 0 and ticks > 0 and last > first, "holder restoration not verified")
    rows = read_sealed(pairs, PIN)["pairs"]
    seal = json.loads((out/"complete.json").read_bytes())
    end = json.loads((endpoint/"complete.json").read_bytes())
    check(seal["protocol"] == "gemma-q128-phase-replay-v1" and seal["pairs"] == PIN and
          end["sources"] == manifest and end["registration_sha256"] ==
          sha256((replay/"registration.json").read_bytes()).hexdigest()
          and end["measured_cases"] == len(seal["cases"]) == len(rows) == 90, "incomplete panel")
    panel, identical, deferred = [], [], []
    eos_delta = Fraction(0)
    for i, p in enumerate(rows):
        name = f"{i:02d}.json"
        before = read_sealed(cand/name, p["candidate_receipt_sha256"])
        after = read_sealed(endpoint/name, end["cases_sha256"][str(i)])
        obs = read_sealed(out/name, seal["cases"][i])
        stock = read_sealed(ibs/f"{i:02d}-ibs_cap_128.json", p["ibs_receipt_sha256"])
        check(after == before and obs["index"] == p["index"] == i and obs["physical_trace_sha256"]
              == before["physical_trace_sha256"] and all(obs[k+"_receipt_sha256"] == p[k+"_receipt_sha256"]
              for k in ("candidate","ibs")), "trace or identity differs")
        panel.append((p, obs))
        if same_ids(before,stock):
            identical.append((p,obs))
        width = short_prefix_tail(before)
        if width:
            deferred.append(dict(index=i, rows=width))
            eos_delta += Fraction(before["N"],before["F"]-1)-Fraction(before["N"],before["F"])
    return dict(protocol="gemma-q128-physical-phase-accounting-v1", pairs_sha256=PIN,
                phase_seal_sha256=sha256((out/"complete.json").read_bytes()).hexdigest(),
                source_sha256=manifest,
                short_verified_prefix=dict(type="fixed-path bound, not a new policy run", cases=deferred,
                    avoidable_terminal_F_at_most=len(deferred), decoder_Q_at_most=sum(p["rows"] for p in deferred),
                    macro_TPF_gain_at_most=float(eos_delta/len(rows))),
                groups={k:phase_totals(v) for k,v in (("all90",panel),("original30",panel[:30]),
                        ("new60",panel[30:]),("identical_ids",identical))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--candidate", type=Path, default=CAND)
    parser.add_argument("--ibs", type=Path, default=IBS)
    parser.add_argument("--phase-replay", type=Path, help="sealed physical Q128 replay stage on n164")
    args = parser.parse_args()
    result = (phase_run(args.phase_replay,args.pairs,args.candidate,args.ibs) if args.phase_replay
              else run(args.pairs,args.candidate,args.ibs))
    print(json.dumps(result, indent=2, sort_keys=True))
