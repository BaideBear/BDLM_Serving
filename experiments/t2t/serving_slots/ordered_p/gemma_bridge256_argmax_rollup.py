"""Read-only verification of the completed A1 paired 90 and its work ledger."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from .gemma_bridge256_argmax import B, OPEN_ROWS, require
from .gemma_bridge256_argmax_lqual import verify_qualification
from ..gemma_native_argmax_eval import ORDER, SAMPLES_SHA, SIX


GPU = "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff"
PANEL_LEDGER_SHA = "b95a7a3aec58ac20e2abe98b7ef5f4932e0a643674c6ac9469bc26096a1bdb02"


def verify(root, panel_ledger):
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    log = root / "controlled-and-frozen90.log"
    status = root / "controlled-and-frozen90.status"
    s_log = root / "s-rerun.log"
    require(status.read_text().strip() == "0 0 0 0" and digest(panel_ledger) == PANEL_LEDGER_SHA,
            "Failed pipeline or wrong frozen panel ledger")
    raw = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"kind":')]
    start, = [i for i, r in enumerate(raw) if r["kind"] == "start" and r["mode"] == "frozen90"]
    head, *rows, end = raw[start:]
    sources = head["sources"]
    require(all(head[k] == v for k, v in dict(gpu=GPU, samples_sha=SAMPLES_SHA, p="1/4").items())
            and end["kind"] == "complete" and end["mode"] == "frozen90" and end["cases"] == 90
            and end["sources"] == sources and end["causal"] is False, "Invalid completion receipt")
    verify_qualification(log=root / "qualification-only.log", s_log=s_log, sources=sources, gpu=GPU, six=SIX)
    source_dir = root / "source" / "experiments/t2t/serving_slots/ordered_p"
    for name, sha in sources.items():
        path = source_dir / name if name != "gemma_bridge256_argmax_lqual.py" else (
            root / "source-controlled" / "experiments/t2t/serving_slots/ordered_p" / name)
        require(digest(path) == sha, f"Source archive mismatch: {name}")
    s_begin = next(json.loads(line) for line in s_log.read_text().splitlines()
                   if line.startswith('{"kind":"start"'))
    require(tuple(r["index"] for r in rows) == ORDER and len({r["task_id"] for r in rows}) == 90,
            "Missing, repeated or reordered case")
    panel = {r["index"]: r for r in map(json.loads, panel_ledger.read_text().splitlines())}
    s_six = {r["index"]: r for r in (json.loads(line) for line in s_log.read_text().splitlines()
             if line.startswith('{"kind":"case"'))}
    for r in rows:
        idx = r["index"]
        known = panel[idx]
        require(r["kind"] == "case" and set(r["arms"]) == {"S", "L"}
                and r["task_id"] == known["task_id"] and r["seed"] == known["seed"],
                "Unexpected paired case identity")
        for arm, a in r["arms"].items():
            p = a["parent"]
            extra = a["open_F"] + a["rebuild_F"]
            require(a["input_sha"] == known["input_sha"] and not a["proof"]
                    and a["prefill_Q"] == p["prefill_Q"] and p["D_Q"] == B*p["D"]
                    and p["E_Q"] == B*p["E"] and p["F"] == p["D"]+p["E"]
                    and p["Q"] == p["D_Q"]+p["E_Q"]
                    and a["F"] == p["F"]+extra and a["Q"] == p["Q"]+OPEN_ROWS*extra
                    and a["open_F"] == a["rebuild_F"]+a["counts"]["early_eos_discard"]
                    and (arm == "L" or extra == 0), f"Wrong input, billing or diagnostics: {idx}/{arm}")
        if idx in s_six:
            require(r["arms"]["S"]["ids_sha"] == s_six[idx]["s_ids_sha"], "Formal S drift")
    groups = dict(all90=rows, original30=[r for r in rows if r["index"] < 30],
                  new60=[r for r in rows if r["index"] >= 30])

    def costs(a):
        dec = a["parent"]["D_Q"] + OPEN_ROWS * (a["open_F"] + a["rebuild_F"])
        return dict(N=a["N"], F=a["F"], decoder_Q=dec, encoder_Q=a["parent"]["E_Q"],
                    generation_Q=a["Q"])

    def arm_cohort(group, arm):
        a = [r["arms"][arm] for r in group]
        dec = sum(costs(r)["decoder_Q"] for r in a)
        n = sum(r["N"] for r in a)
        return dict(cases=len(a), correct=sum(r["correct"] for r in a), N=n,
                    F=sum(r["F"] for r in a), decoder_Q=dec,
                    macro_TPF=mean(r["N"]/r["F"] for r in a), pooled_TE=n/dec)

    def paired(group):
        s, l = ([r["arms"][arm] for r in group] for arm in ("S", "L"))
        deltas = {}
        for k in costs(s[0]):
            d = [costs(b)[k]-costs(a)[k] for a, b in zip(s, l)]
            deltas[k] = dict(L_less=sum(x < 0 for x in d), tied=d.count(0),
                             L_more=sum(x > 0 for x in d), median_L_minus_S=median(d),
                             sum_L_minus_S=sum(d))
        tpf = [b["N"]*a["F"] - a["N"]*b["F"] for a, b in zip(s, l)]
        return dict(cases=len(group), costs=deltas,
                    TPF=dict(L_wins=sum(x > 0 for x in tpf), tied=tpf.count(0),
                             S_wins=sum(x < 0 for x in tpf)),
                    correct_only_L=sum(b["correct"] and not a["correct"] for a, b in zip(s, l)),
                    correct_only_S=sum(a["correct"] and not b["correct"] for a, b in zip(s, l)))

    def open_cohort(group):
        a = [r["arms"]["L"] for r in group]
        opens, rebuilds = (sum(r[k] for r in a) for k in ("open_F", "rebuild_F"))
        return dict(cases_opened=sum(r["open_F"] > 0 for r in a),
                    cases_opened_gt1=sum(r["open_F"] > 1 for r in a), open_F=opens,
                    open_Q=OPEN_ROWS*opens, rebuild_F=rebuilds, rebuild_Q=OPEN_ROWS*rebuilds,
                    discarded=sum(r["counts"]["early_eos_discard"] for r in a),
                    full_successor=sum(r["counts"]["full_successor"] for r in a))

    qualifier = raw[start-1]
    safety, = [r for r in raw[:start] if r["kind"] == "controlled_safety_witness"]
    proof, = [p for r in raw[:start] if r["kind"] == "case" for p in r["arms"]["L"]["proof"]]
    require(all(proof["checks"].values()), "Causal probe failed")
    require(end["L"] == {k:sum(r["arms"]["L"]["counts"][k] for r in rows)
                        for k in ("sample", "early_eos_discard", "full_successor", "rebuilt", "boundary")},
            "Open/close completion totals mismatch")
    return dict(
        schema="gemma_q256_a1_native_argmax_open32_paired90_v1", gpu=GPU, p="1/4",
        source_sha={**s_begin["sources"], **sources, Path(__file__).name: digest(Path(__file__))},
        receipt_sha=dict(log=digest(log), panel=PANEL_LEDGER_SHA, s_gate=digest(s_log)),
        pairs=dict(cases=len(rows), same_task_seed_input=len(rows), s_gate_ids_match=len(s_six)),
        S=dict(kind="same_device_native_argmax_step256",
               cohorts={k:arm_cohort(g, "S") for k,g in groups.items()}),
        L=dict(kind="native_argmax_open32_bridge",
               cohorts={k:arm_cohort(g, "L") for k,g in groups.items()}),
        open={k:open_cohort(g) for k,g in groups.items()},
        paired={k:paired(g) for k,g in groups.items()},
        qa=dict(literal_generate_vs_bridge_S_cases=s_begin["indices"],
                qualification=qualifier["L"], D_boundary=qualifier["witnesses"]["boundary"],
                causal=proof, controlled_safety_witness=safety,
                diagnostics_in_formal=False, physical_ledger_verified_cases=len(rows)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel_ledger", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.root, a.panel_ledger), separators=(",", ":"), sort_keys=True))
