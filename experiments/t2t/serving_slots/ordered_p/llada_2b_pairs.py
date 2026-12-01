"""Pair direct Q64 against stock W2, native Q32, and optionally its isolated replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from . import freeze_s as s
from .paired_s import ID, LEDGER_SHA, baseline_row, summarize

R0 = "full2b-llada-q64-a2-r2"
R1 = "full2b-llada-q64-a2-moe-r1"
R0_SEAL = "ad468df5d2656720e850450641016a508da42bd424d67db0178b7c5f7c4e45a4"
GPU = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"


def ids_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def split_totals(events):
    """An expert is split once per mixed physical projection, not per query."""
    return sum(len({p // 32 for p in e["rows"]}) > 1 for e in events)


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def direct(r, task, isolation):
    s.check(all(task[k] == r[k] for k in ID) and r["offer"] == 64 and r["model"] == "llada21"
            and type(r["correct"]) is bool and r["attention_mask_verified"] and r["probe"]["ok"]
            and r.get("moe_isolation", {}).get("enabled", False) == isolation, "Wrong arm/task")
    ids = r["output_ids"]
    s.check(isinstance(ids, list) and ids_hash(ids) == r["output_ids_sha256"] and
            0 <= r["N"] <= len(ids) <= 2048, "Output digest/length mismatch")
    tr = r["trace"]
    for e in tr:
        pos, width = e["rows"], e["q"]
        s.check(pos == sorted(set(pos)) == e["absolute_positions"] == e["full2b"]["expected_rows"]
                and len(pos) == width == e["physical_q"] and 0 < width <= 64 and
                e["layer_physical_q"] == [width]*20 and e["F"] == 1 and
                e["phase"] == "dense_joint", "Direct route/projection differs")
    s.check(len(tr) == r["F"] == r["decoder_F"] and r["encoder_Q"] == r["encoder_F"] == 0
            and sum(e["q"] for e in tr) == r["decoder_Q"] == r["Q"], "Incorrect direct bill")
    return dict(N=r["N"], F=r["F"], decoder_Q=r["decoder_Q"], correct=r["correct"],
                ids=ids, mixed=split_totals(tr))


def direct_arm(path, tasks, isolated, layers=None):
    verify = s.read(path/"verify.json")
    seal = s.read(path/"run/complete.json", None if isolated else R0_SEAL)
    meta = s.read(path/"run/run.json", seal["run_sha256"])
    s.check(verify["valid"] and verify["cases"] == 90 and not verify["mismatch"] and
            not verify["missing"] and not verify["invalid"] and
            seal["status"] == "complete" and set(seal["cases"]) == {f"{i:02}.json" for i in range(90)}
            and meta["samples_sha256"] == s.SAMPLE_SHA and meta["gpu_uuid"] == GPU
            and meta["indices"] == list(range(90)) and meta["route"] == "dense_joint"
            and meta["block"] == 32 and meta["offer"] == 64 and meta["max_new_tokens"] == 2048,
            "Missing or nonmatching complete direct arm")
    rows = []
    for i, task in enumerate(tasks):
        name = f"{i:02}.json"
        raw = s.read(path/"run"/name, seal["cases"][name])
        row = direct(raw, task, isolated)
        if isolated:
            for key in ("source_sha256", "driver_sha256", "wrapper", "block"):
                s.check(raw["moe_isolation"][key] == meta["moe_isolation"][key], "Isolation drift")
        rows.append(row)
    st = s.stats(rows)
    for k, v in st.items():
        s.check(abs(v-seal["summary"]["full90"]["requests" if k=="cases" else k]) < 1e-12,
                f"Sealed direct metric differs: {k}")
    if isolated:
        expected = sum(r["mixed"] for r in rows)*layers
        s.check(expected > 0 and seal["moe_isolation"]["split_calls"] == expected,
                "Split execution count differs from measured geometry")
    return meta, rows


def isolate_gate(root):
    probe = s.read(root/"full2b-llada-q64-counterfactual-a2-r4/counterfactual.json")
    tests = probe["checks"]
    s.check(probe["ok"] and probe["projection"]["formal"] and probe["geometry"]["adjacent"]
            and probe["mask"]["summary"]["complete_layers"] and probe["mask"]["summary"]["ok"]
            and tests["identical_repeat"]["all"]["bitwise_equal"]
            and tests["c_to_a_negative"]["a"]["max_abs"] == 0
            and tests["c_to_a_negative"]["c_self"]["max_abs"] > 0
            and tests["a_to_c_positive"]["c"]["max_abs"] > 0,
            "Missing matched directional counterfactual")
    # The four forward calls in this fixed-geometry test each split every MoE layer once.
    n = probe["wrapper"]["split_calls"]
    s.check(n > 0 and n % 4 == 0, "Missing expert observations")
    return probe["wrapper"], n // 4


def reference_arms(data):
    from experiments.t2t.serving_slots.ablation_native import load_native

    tasks, native = load_native("llada21", data.parent)
    ledger = s.read(data/"fixed-family-reference-case-ledger-v1.json", LEDGER_SHA)
    ref = data/"llada21-reference90-wave"
    s.check(ledger["samples"] == s.SAMPLE_SHA and s.read(ref/"run.json")["samples_sha256"] == s.SAMPLE_SHA
            and s.read(ref/"complete-flow_w2.json") == dict(requests=90,policy="flow_w2"), "W2 reference")
    items = ledger["arms"]["llada21:flow_w2"]["items"]
    s.check(len(tasks) == len(items) == len(native) == 90, "Incomplete reference rows")
    w2 = []
    for i, (t, n, item) in enumerate(zip(tasks, native, items)):
        name = f"{i:02}"
        w = s.read(ref/(name+"-flow_w2.json"))
        nraw = s.read(data.parent/"frozen90-native/llada21"/(name+"-native32.json"))
        s.check(ids_hash(w["prompt_ids"]) == n["input_sha256"] and
                type(n["correct"]) is bool and n["encoder_Q"] == 0, "Different reference prompt")
        n.update(ids=nraw["output_ids"], decoder_Q=n["Q"])
        w2.append(dict(baseline_row("llada21", 64, t, item, w, "flow_w2"), ids=w["output_ids"]))
    return tasks, native, w2


def contrast(a, b, cohort):
    pairs = [(a[i], b[i]) for i in cohort]
    summary = summarize(pairs)
    diff = [common_prefix(x["ids"],y["ids"]) for x,y in pairs if x["ids"] != y["ids"]]
    return dict(summary, identical_outputs=len(pairs)-len(diff), changed_outputs=len(diff),
                median_equal_prefix_before_difference=median(diff) if diff else None)


def report(root, data, include_corrected):
    tasks, native, w2 = reference_arms(data)
    old_meta, old = direct_arm(root/R0, tasks, False)
    arms = dict(native32=native, flow_w2=w2, direct64=old)
    names = ["direct64"]
    if include_corrected:
        wrapper, count = isolate_gate(root)
        new_meta, new = direct_arm(root/R1, tasks, True, count)
        for k in ("samples_sha256", "indices", "weights", "checkpoint_fingerprint", "gpu_uuid",
                  "route", "executor", "admission", "offer", "max_new_tokens"):
            s.check(new_meta[k] == old_meta[k], f"Unpaired direct registration: {k}")
        for k,v in old_meta["sources"].items():
            if Path(k).name not in ("full2b_runner.py","full2b_exec.py"):
                s.check(new_meta["sources"].get(k) == v, f"Changed algorithm source: {k}")
        for key in ("driver_sha256","source_sha256","wrapper","block"):
            s.check(wrapper[key] == new_meta["moe_isolation"][key], "Probe differs from formal wrapper")
        arms["direct64_isolated"] = new
        names.append("direct64_isolated")
    cohorts = dict(all90=range(90),original30=range(30),new60=range(30,90))
    cohorts.update({d:[i for i,t in enumerate(tasks) if t["dataset"]==d]
                    for d in sorted({t["dataset"] for t in tasks})})
    contrasts = {f"{m}-vs-{b}":{k:contrast(arms[m],arms[b],v) for k,v in cohorts.items()}
                 for m in names for b in ("native32","flow_w2","direct64") if m!=b}
    return dict(schema="paired-real-q64-v1", frozen90=s.SAMPLE_SHA,
                complete_arms=list(arms), contrasts=contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--include-corrected", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(args.root, args.data, args.include_corrected), sort_keys=True, indent=2))
