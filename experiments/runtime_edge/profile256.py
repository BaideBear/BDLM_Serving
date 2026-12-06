"""Summarize BS256 FIFO profiles on the cluster; export no request or token records."""
import hashlib
import json
import math
from pathlib import Path
import sys


LANES = {
    "mixed_control": "rtedge-f3-fast1-n256-h0",
    "mixed_phases": "rtedge-f3-fast2-n256-h0",
    "mixed_sync": "rtprofile-mixed256-sync-h0",
    "mixed_light": "rtprofile-mixed256-light-h0",
    "opt_control": "rtprofile-opt256-control-h0",
    "opt_sync": "rtprofile-opt256-d1-h0",
    "opt_light": "rtprofile-opt256-light-h0",
    "opt_agent": "rtprofile-opt256-agent-h0",
}


def stats(v):
    a = sorted(v)
    return {k: round(x, 4) for k, x in zip(
        ("sum", "mean", "p50", "p95"),
        (sum(a), sum(a)/len(a), a[math.ceil(.5*len(a))-1], a[math.ceil(.95*len(a))-1]))}


def read(root, name, lane):
    m = name.startswith("mixed")
    base = root / lane
    assert (base/"exit").read_text().strip() == "0"
    base = base / ("b256/n256/1-tuned_decoder_moe" if m else "b256/elastic")
    s = json.loads((base/"summary.json").read_text())
    assert s["status"] == "complete" and s["request_count"] == 2048
    rows = [json.loads(z) for z in (base/"rounds.jsonl").read_text().splitlines()]
    waves, signature, last = [], [], 0
    for j, r in enumerate(rows, 1):
        assert r["round"] == j
        w = dict(n=r["n_actual" if m else "actual_n"], q=r["actual_Q" if m else "actual_q"],
                 m2t=r["M2T" if m else "m2t"], committed=r["committed"])
        signature.append(tuple(w.values()))
        if m:
            w.update(planner=r["planner_ms"], decoder=r["decoder_ms"])
            t = r.get("runtime_timing", {})
            if t:
                p = t["phases"]
                w.update(p, cuda=t["forward_cuda_ms"], initial=t["initial_ms"], refill=t["refill_ms"],
                         pre_input=w["planner"]+sum(p[k] for k in (
                             "selected_grants", "selection_and_reserve", "receipt_and_validation_plan",
                             "worker_and_bind")))
                w.update({k:v for k,v in t.get("settlement_ms", {}).items() if k.endswith("_ms")})
                w["ready_model"] = sum(p.get(k,0) for k in (
                    "prelaunch","model_submit","model_wait","finite_check","logit_checks_and_kv_ledger"))
                w["finish_output"] = sum(p[k] for k in (
                    "sample_and_commit","final_bookkeeping","stream_wait"))
                if "model_wait" in p:
                    w["sync_forward"] = p["model_submit"] + p["model_wait"]
        else:
            t = r
            if r.get("planner"):
                p = r["planner"]
                w.update({k:p[k] for k in ("model_inputs_wall_ms", "chunk_selection_ms", "physical_rows_ms")})
                w["outputs"] = r["outputs_ms"]
                if "begin_ms" in p:
                    w["before_inputs"] = p["begin_ms"] - last
                    w["inputs_to_output"] = r["output_begin_ms"] - p["begin_ms"] - p["model_inputs_wall_ms"]
                    w["observer_after_outputs"] = r["end_ms"]-r["output_begin_ms"]-r["outputs_ms"]
                    if "agent_event" in r:
                        a = r["agent_event"]
                        w.update(pre_input=a["model_begin"]-p["begin_ms"],
                                 ready_model=a["sample_begin"]-a["model_begin"],
                                 finish_output=r["end_ms"]-a["sample_begin"],
                                 native_submit=a["model_return"]-a["model_begin"],
                                 native_after_submit=a["sample_begin"]-a["model_return"],
                                 native_sample_return=a["sample_return"]-a["sample_begin"],
                                 native_post=r["output_begin_ms"]-a["sample_return"])
            if r.get("forward_profile_ms") is not None:
                w.update(sync_forward=r["forward_profile_ms"], prefill_sync=sum(r["prefill_times"]))
        if "end_ms" in t:
            w["cycle"] = t["end_ms"] - last
            assert w["cycle"] > 0
            last = t["end_ms"]
            if m:
                w["outer_other"] = w["cycle"]-w["planner"]-w["decoder"]-w["initial"]-w["refill"]
        waves.append(w)
    bins = {}
    for label, sub in (("all",waves), ("full",[r for r in waves if r["n"]==256]),
                       ("full_after8",[r for i,r in enumerate(waves) if i>=8 and r["n"]==256]),
                       ("tail",[r for r in waves if r["n"]<256])):
        bins[label] = dict(F=len(sub), **{k:stats([r[k] for r in sub]) for k in sub[0]})
        if "before_inputs" in sub[0]:
            bins[label]["negative_input_gaps"] = sum(r["before_inputs"] < 0 for r in sub)
    return dict(lane=lane, queue=s["queue_sha256"], tps=s["committed_tps"], wall=s["wall_ms"],
                tpf=s["tpf"], end_cleanup_ms=s["wall_ms"]-last if last else None,
                signature=hashlib.sha256(json.dumps(signature).encode()).hexdigest(), groups=bins)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = {k:read(root,k,v) for k,v in LANES.items()}
    assert len({d["queue"] for d in result.values()}) == 1
    for prefix in ("mixed", "opt"):
        assert len({d["signature"] for k,d in result.items() if k.startswith(prefix)}) == 1
    print(json.dumps(result, indent=2, allow_nan=False))
