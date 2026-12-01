"""H0-only paired Q64 revocation guard, using the sealed closing auditor."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import gemma_q64_keep_accepted as factor

PROTOCOL = "gemma-q64-keep-accepted-v1"
ANCHORS = (0, 10, 20, 30, 50, 70)
PANEL = ANCHORS + tuple(i for i in range(90) if i not in ANCHORS)
ROOT = Path("/data1/project_data/gx-erqw-20261123/results")
PARENT = ROOT / "gemma_q32_closing_h.orderedpay64.AgX5oNlc/H0/panel-compact.json"
PARENT_SHA = "d87d913f34318d461aa0911267c29165a1321cce59a7b36d60a381474ed5e6c2"


def run(mode, lane, out):
    import gemma_ordinary_factor_audit_base as base

    need, emit = base.need, base.emit
    need(lane == "H0", "H0 only")
    if mode == "verify-lane":
        raw = (out/"stdout.ndjson").read_bytes()
        records = list(map(json.loads, raw.splitlines()))
        start, done = records[0], records[-1]
        rows = [x for x in records if x["kind"] == "pair"]
        reg = json.loads((out/"preflight.ndjson").read_bytes())
        gate = factor.gate(rows[:6])
        size = 90 if factor.passed(gate) else 6
        need(raw.endswith(b"\n") and start["kind"] == "start" and done["kind"] == "complete"
             and start["registration"] == base.fsha(out/"preflight.ndjson")
             and reg["protocol"] == done["protocol"] == PROTOCOL
             and [r["index"] for r in rows] == list(PANEL[:size])
             and [x for x in records if x["kind"] == "gate"] == [
                 dict(kind="gate", **gate, passed=factor.passed(gate))]
             and done["pairs"] == size and done["panel_sha256"] == base.fsha(out/"panel-compact.json"),
             "incomplete paired result or invalid gate")
        panel = json.loads((out/"panel-compact.json").read_bytes())
        need(panel["rows"] == [{k:v for k,v in r.items() if k!="kind"} for r in rows],
             "pair receipt mismatch")
        print(base.encoded(dict(pairs=size, gate=gate, passed=factor.passed(gate),
                                panel_sha256=done["panel_sha256"])), flush=True)
        return

    import torch
    from transformers import DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    need(mode in ("preflight", "run") and base.fsha(PARENT) == PARENT_SHA, "historical H0 panel drift")
    old = json.loads(PARENT.read_bytes())
    need(old["registration"]["q"] == 64 and old["registration"]["p"] == [1,4]
         and old["registration"]["opens"] is False and all(r["identical"] for r in old["rows"])
         and [r["index"] for r in old["rows"]] == list(range(90)), "wrong H0 fused baseline")
    audit, proc, _, data, reg = base.preflight(lane)
    tasks = frozen90.load_tasks(base.SAMPLES)
    gpu = base.LANES[lane]
    prior = {r["index"]:r["bill"] for r in old["rows"]}
    old_cases = {r["index"]:r["input_sha256"] for r in old["registration"]["cases"]}
    cases = [dict(frozen90.register(tasks[i]), input_sha256=input_digest(data[i]),
                  order=["control","factor"] if j%2==0 else ["factor","control"])
             for j,i in enumerate(PANEL)]
    need(all(c["input_sha256"] == old_cases[c["index"]] for c in cases), "archived input drift")
    reg.update(protocol=PROTOCOL, q=64, p=[1,4], cases=cases, anchors=list(ANCHORS),
               parent_sha256=PARENT_SHA, target_tpf_ratio_to_ibs=.95, ibs_tpf=11.0503476415242)
    if mode == "preflight":
        need(torch.cuda.device_count() == 0, "preflight sees CUDA")
        emit("registration", **reg)
        return
    need(json.loads((out/"preflight.ndjson").read_bytes()) == dict(kind="registration", **reg),
         "registration changed")
    need(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
         and not audit.apps(gpu), "bad GPU handoff")
    torch.zeros(1, device="cuda:0")
    base.check_devices(gpu)
    need(str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == gpu[4:],
         "CUDA device UUID mismatch")
    emit("start", protocol=PROTOCOL, gpu=gpu, pid=os.getpid(),
         registration=base.fsha(out/"preflight.ndjson"))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        base.WEIGHTS, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == 256 and set(model.generation_config.eos_token_id) == audit.EOS
         and all(p.dtype == torch.bfloat16 and p.device == torch.device("cuda:0") for p in model.parameters()),
         "wrong loaded model")
    base.Q = 64
    stock_install = audit.install
    rows = []
    for case in cases:
        i = case["index"]
        item = data[i].to("cuda:0")
        arms, traces, notes = {}, {}, {}
        for name in case["order"]:
            base.check_devices(gpu)
            meta = notes[name] = dict(overrides=0, ordinary_F=0, ordinary_Q=0)

            def instrument(req, enabled, fingerprints, torch, q, den, **kwargs):
                stock_install(req, enabled, fingerprints, torch, q, den, **kwargs)
                factor.install(req, name == "factor", meta, torch)

            with patch.object(audit, "install", instrument):
                v, traces[name] = base.measured(audit, model, item, tasks[i], proc, True)
            need(v["input_sha256"] == case["input_sha256"] and 0 < v["N"] <= len(v["output_ids"])
                 and v["F"] == v["decoder_F"] + v["encoder_F"], f"wrong physical bill {i}")
            arms[name] = dict(**{k:v[k] for k in base.BILLS},
                              ordinary_F=meta["ordinary_F"], ordinary_Q=meta["ordinary_Q"],
                              terminal="eos" if v["output_ids"][-1] in audit.EOS else "cap",
                              ids_sha256=sha256(base.encoded(v["output_ids"]).encode()).hexdigest(),
                              tape_sha256=sha256(base.encoded(v["tape"]).encode()).hexdigest(),
                              encoder_sha256=v["encoder_digest"])
            if name == "control":
                need(all(prior[i][k] == val for k,val in arms[name].items() if not k.startswith("ordinary_")),
                     f"archived same-card H0 control mismatch {i}")
        base.check_devices(gpu)
        first = notes["control"].get("first")
        need(first == notes["factor"].get("first"), f"first same-state fork mismatch {i}")
        a, b = traces["control"], traces["factor"]
        if first is None:
            need(a == b and arms["control"] == arms["factor"], f"unexposed parity {i}")
        else:
            t = first["tick"]
            need(a["steps"][:t] == b["steps"][:t]
                 and a["positions"][:t+1] == b["positions"][:t+1]
                 and a["physical_argmax"][:t+1] == b["physical_argmax"][:t+1]
                 and a["encoder"][:first["head"]+1] == b["encoder"][:first["head"]+1],
                 f"pre-fork trace or first-call physical parity {i}")
        row = dict(index=i, first=first, overridden=notes["factor"]["overrides"], **arms)
        rows.append(row)
        emit("pair", **row)
        if len(rows) == len(ANCHORS):
            gate = factor.gate(rows)
            emit("gate", **gate, passed=factor.passed(gate))
            if not factor.passed(gate):
                break

    def fold(items):
        result = {}
        for name in ("control", "factor"):
            vs = [r[name] for r in items]
            result[name] = dict(**{k:sum(v[k] for v in vs) for k in (*base.BILLS,"ordinary_F","ordinary_Q")},
                                TPF=mean(v["N"]/v["F"] for v in vs))
        return dict(cases=len(items), **result)

    totals = {label:fold([r for r in rows if keep(r["index"])]) for label,keep in (
        ("observed", lambda i:True), ("original30", lambda i:i<30), ("new60", lambda i:i>=30))}
    gain = (totals["observed"]["factor"]["TPF"]-totals["observed"]["control"]["TPF"])
    keep = len(rows) == 90 and gain >= .3 and all(totals["observed"]["factor"][k] <
           totals["observed"]["control"][k] for k in ("F","decoder_Q","ordinary_F","ordinary_Q")) and all(
           totals[x]["factor"]["correct"] >= totals[x]["control"]["correct"] for x in ("original30","new60"))
    status = "qualified90" if len(rows) == 90 else "anchor-no-go"
    digest = base.save(out/"panel-compact.json", dict(protocol=PROTOCOL, status=status,
                       rows=rows, cohorts=totals, recommend=keep, gate=gate))
    emit("complete", protocol=PROTOCOL, pairs=len(rows), status=status, panel_sha256=digest)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
