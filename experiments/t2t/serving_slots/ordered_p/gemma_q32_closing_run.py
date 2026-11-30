"""Fresh H800 frozen90 pairs using the byte-pinned historical closing and audit."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from unittest.mock import patch


BASE = Path("/data1/project_data/gx-erqw-20261123")
SAMPLES = BASE / "runtime/t2t-native-1125/prefix90/samples.json"
WEIGHTS = BASE / "models/diffusiongemma-cd40195"
GRID = BASE / "results/gemma-live-q32-close-off-prefix-dose-grid90-v1/registration.json"
LANES = {"H0": "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb",
         "H4": "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"}
Q, DEN = 32, 4
BILLS = ("correct", "N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")
FACTOR_SHA = "c508aeedb567957ebfdcaa4a68b2fe54ebf16f0eaaf1418b9e4d3686d8d8a1cd"
AUDIT_SHA = "2d391cd05375ffc54d98e59bf6b1eee0d88ffa025457305f1e8545bfb1a0f6d8"
CHECKPOINT_SHA = "ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53"


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def fsha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def encoded(value, sort=True):
    return json.dumps(value, sort_keys=sort, separators=(",", ":"), allow_nan=False)


def emit(kind, **fields):
    print(encoded(dict(kind=kind, **fields)), flush=True)


def save(path, value, legacy_tape=False):
    raw = (encoded(value, sort=not legacy_tape) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def lane_tasks(tasks, lane):
    # Split each dataset/cohort 50/50. Alternate arms within each lane too;
    # alternating by global index would always give one order on each card.
    counts = Counter()
    result = []
    for task in tasks:
        key = (task["index"] < 30, task["dataset"])
        if counts[key] % 2 == tuple(LANES).index(lane):
            result.append(task)
        counts[key] += 1
    need(len(result) == 45 and sum(t["index"] < 30 for t in result) == 15, "bad shard")
    return result


def order(task, local_i, lane):
    return ["off", "on"] if (local_i + tuple(LANES).index(lane)) % 2 == 0 else ["on", "off"]


def check_devices(gpu):
    from gemma_q32_closing_archive import apps
    need(apps(gpu) == f"{os.getpid()}, {gpu}", "GPU not exclusive to this worker")


def legacy():
    # The two archived files are staged byte-for-byte, with only filenames changed.
    import gemma_q32_closing_factor as factor
    sys.modules["factor"] = factor
    import gemma_q32_closing_archive as audit
    need(fsha(factor.__file__) == FACTOR_SHA and fsha(audit.__file__) == AUDIT_SHA
         and audit.install is factor.install and bool(__debug__), "sealed factor/audit mismatch")
    return audit


def preflight(lane):
    import torch
    import transformers
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import frozen90, scoring
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from transformers.models.diffusion_gemma import generation_diffusion_gemma, modeling_diffusion_gemma

    audit = legacy()
    need(str(torch.__version__) == "2.9.0+cu128" and transformers.__version__ == "5.12.0"
         and version("math-verify") == "0.8.0" and hasattr(torch, "_grouped_mm")
         and callable(DiffusionGemmaForBlockDiffusion.from_pretrained), "unqualified runtime")
    need(fsha(scoring.__file__) == audit.SCORER, "scorer drift")
    need(fsha(modeling_diffusion_gemma.__file__) ==
         "69d30fd9842cdbe0c64f508e13c709ea51f2889fe694148ec7c397a038e2cdce"
         and fsha(generation_diffusion_gemma.__file__) ==
         "cded57b7e365f0265b1c088e993c358b5f70acdf48055fce396540b4d9d691bc", "model source drift")
    manifest = frozen90.MANIFEST.parents[1] / "checkpoints/diffusiongemma.json"
    need(fsha(manifest) == CHECKPOINT_SHA, "weight manifest drift")
    need(all((WEIGHTS / item["name"]).stat().st_size == item["bytes"]
             for item in json.loads(manifest.read_bytes())), "checkpoint size drift")
    need(fsha(GRID) == "ef7a9da6a141a2e75385f13994422c9f82bec34d961c84a080df67e344f18e2d",
         "historical prompt registration drift")
    code = {"dataset": "humaneval", "source": {
        "entry_point": "f", "prompt": "", "test": "def check(fn):\n    assert fn(1) == 2"}}
    good = scoring.score("def f(x):\n    return x+1", code)
    bad = scoring.score("def f(x):\n    return x", code)
    need(good["correct"] and not bad["correct"] and bad["exit_code"] == 1, "HumanEval score drift")
    need(scoring.score(r"\boxed{0.5}", dict(dataset="math500", reference=r"\frac{1}{2}"))["correct"],
         "Math Verify score drift")
    need(audit.prefix_width({31, 33}, Q) == 30 and audit.prefix_width({0, 3}, Q) == 0, "closing probe")
    refs = json.loads(GRID.read_bytes())["refs"]
    all_tasks = frozen90.load_tasks(SAMPLES)
    proc = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    data = {}
    for task in all_tasks:
        i = task["index"]
        d = proc.apply_chat_template([{"role": "user", "content": task["prompt"]}], tokenize=True,
                                     add_generation_prompt=True, return_dict=True, return_tensors="pt")
        ref = refs[str(i)]
        need(all(task[k] == ref[k] for k in ("index", "seed", "task_id", "dataset"))
             and input_digest(d) == ref["anchor"]["input_sha256"], f"frozen input differs at {i}")
        data[i] = d
    tasks = lane_tasks(all_tasks, lane)
    reg = dict(lane=lane, gpu=LANES[lane], q=Q, p=[1, DEN], cap=2048, opens=False,
               torch=str(torch.__version__), transformers=transformers.__version__, scorer=audit.SCORER,
               samples=fsha(SAMPLES), grid_input_source=fsha(GRID), checkpoint=CHECKPOINT_SHA,
               source_manifest=os.environ["GEMMA_CLOSING_SOURCE"], factor=FACTOR_SHA, audit=AUDIT_SHA,
               backend=["sdpa", "grouped_mm", "bfloat16"],
               cases=[dict(frozen90.register(t), input_sha256=input_digest(data[t["index"]]),
                           order=order(t, local_i, lane)) for local_i, t in enumerate(tasks)])
    return audit, proc, tasks, data, reg


def measured(audit, model, item, task, proc, enabled):
    from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV

    writes = defaultdict(list)
    extend = WaveKV.extend
    begin = WaveKV.begin
    ticks = []

    def recorded_begin(bank, positions, *a, **kw):
        value = begin(bank, positions, *a, **kw)
        ticks.append(tuple(bank.positions))
        return value

    def recorded_extend(bank, layer, q, k, v, *a, **kw):
        value = extend(bank, layer, q, k, v, *a, **kw)
        pos = tuple(bank.positions)
        need(not bank.bypass and q.shape[-2] == len(pos) and layer in bank.visited
             and set(pos) <= bank._written[layer], "missing or bypassed physical KV write")
        writes[len(ticks) - 1].append((layer, pos))
        return value

    with patch.object(WaveKV, "begin", recorded_begin), patch.object(WaveKV, "extend", recorded_extend):
        out, trace = audit.arm(model, item, task, Q, DEN, enabled, proc)
    need(len(ticks) == len(writes) == len(trace["positions"]), "KV count differs")
    trace["kv_writes"] = []
    for i, pos in enumerate(ticks):
        need(pos == tuple(trace["positions"][i])
             and sorted(writes[i]) == [(layer, pos) for layer in range(30)], f"wrong KV write at {i}")
        trace["kv_writes"].append([list(pos), sorted(layer for layer, _ in writes[i])])
    return out, trace


def pair(arms, case):
    a, at = arms["off"]
    b, bt = arms["on"]
    i = case["index"]
    need(a["input_sha256"] == b["input_sha256"] == case["input_sha256"], f"input drift {i}")
    for out, trace in arms.values():
        need(trace["n_projection_sites"] == 85 and len(trace["kv_writes"]) == out["decoder_F"]
             and 0 < out["F"] == out["decoder_F"] + out["encoder_F"]
             and out["decoder_Q"] == sum(map(len, trace["positions"]))
             and all(p == v[0] and v[1] == list(range(30)) and 0 < len(p) <= Q
                     for p, v in zip(trace["positions"], trace["kv_writes"], strict=True)), f"wrong bill {i}")
    need(bool(at["notes"]) == bool(bt["notes"]), f"exposure drift {i}")
    first = at["notes"][0] if at["notes"] else None
    if first is None:
        need((a, at) == (b, bt), f"no-exposure mismatch {i}")
    else:
        tick = first["tick"]
        need(all(bt["notes"][0][k] == v for k, v in first.items()), f"pre-fork state drift {i}")
        need(all(at[k][:tick] == bt[k][:tick]
                 for k in ("steps", "positions", "physical_argmax", "kv_writes"))
             and a["tape"][:tick] == b["tape"][:tick]
             and at["encoder"][:first["ordinal"]+1] == bt["encoder"][:first["ordinal"]+1],
             f"pre-fork trajectory drift {i}")
        need(at["positions"][tick] == first["prior_positions"] and bt["positions"][tick] == first["union"]
             and at["steps"][tick]["route"] == "drain" and bt["steps"][tick]["route"] == "verify_paid_prefix",
             f"wrong first fork {i}")
    for note in bt["notes"]:
        tick, k = note["tick"], note["prefix_width"]
        need(bt["steps"][tick]["route"] == "verify_paid_prefix"
             and bt["steps"][tick+1]["route"] == "verify"
             and bt["physical_argmax"][tick][:k] == note["verified_argmax"]
             and "verified_eos_end" not in bt["steps"][tick], f"bad fused EOS/argmax {i}:{tick}")
    return dict(index=i, exposed=first is not None, fork=None if first is None else first["tick"],
                changed_ids=a["output_ids"] != b["output_ids"], exposures=[len(at["notes"]), len(bt["notes"])],
                fused_prefix_Q=sum(n["prefix_width"] for n in bt["notes"]),
                prefill_Q=len(at["encoder"][0][0]),
                **{name: {**{k: out[k] for k in BILLS}, "route_F": out["route_F"], "route_Q": out["route_Q"]}
                   for name, (out, _) in arms.items()})


def run(lane, outdir):
    import torch
    from transformers import DiffusionGemmaForBlockDiffusion

    audit, proc, tasks, data, reg = preflight(lane)
    registered, = Path(outdir, "preflight.ndjson").read_text().splitlines()
    need(json.loads(registered) == dict(kind="registration", **reg), "registration changed")
    emit("registration", **reg)
    gpu = LANES[lane]
    need(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
         and not audit.apps(gpu), "bad handoff")
    torch.zeros(1, device="cuda:0")
    check_devices(gpu)
    need(str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == gpu[4:],
         "CUDA device UUID mismatch")
    emit("start", lane=lane, gpu=gpu, pid=os.getpid())
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        WEIGHTS, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == 256 and set(model.generation_config.eos_token_id) == audit.EOS
         and all(p.dtype == torch.bfloat16 and p.device == torch.device("cuda:0") for p in model.parameters()),
         "wrong loaded model")
    hashes = []
    for task, case in zip(tasks, reg["cases"], strict=True):
        i = task["index"]
        item = data[i].to("cuda:0")
        arms = {}
        for name in case["order"]:
            check_devices(gpu)
            arms[name] = measured(audit, model, item, task, proc, name == "on")
            save(outdir / f"case-{i:02}-{name}.json", arms[name], legacy_tape=True)
            if not hashes and name == "off":
                with patch.object(audit, "install", lambda *args, **kwargs: None):
                    naked, tape = audit.arm(model, item, task, Q, DEN, False, proc)
                save(outdir / "naked-S.json", [naked, tape], legacy_tape=True)
                control, trace = arms["off"]
                need(control == naked and all(tape[k] == trace[k] for k in tape if k != "notes"),
                     "tracked close-off differs from untouched same-GPU S")
                emit("qualification", lane=lane, index=i, same_gpu_naked_S=True,
                     exposed=bool(trace["notes"]), sha256=fsha(outdir / "naked-S.json"))
        check_devices(gpu)
        row = pair(arms, case)
        hashes.append([i, {n: fsha(outdir / f"case-{i:02}-{n}.json") for n in arms}])
        emit("case", **row)
    emit("complete", lane=lane, hashes=hashes)


def verified_lane(outdir, lane):
    log = (outdir / "stdout.ndjson").read_bytes()
    need(log.endswith(b"\n"), "truncated log")
    rows = list(map(json.loads, log.splitlines()))
    reg, start, qual, *body, done = rows
    need([r["kind"] for r in rows] == ["registration", "start", "qualification"] + ["case"]*45 + ["complete"]
         and reg == json.loads((outdir / "preflight.ndjson").read_bytes())
         and start["gpu"] == LANES[lane] and start["lane"] == done["lane"] == reg["lane"] == lane
         and qual["same_gpu_naked_S"], "incomplete lane")
    for row, case, (i, hashes) in zip(body, reg["cases"], done["hashes"], strict=True):
        need(i == case["index"] and set(hashes) == {"off", "on"}, "case data/order mismatch")
        arms = {}
        for arm, digest in hashes.items():
            path = outdir / f"case-{i:02}-{arm}.json"
            need(fsha(path) == digest, "receipt bytes changed")
            arms[arm] = json.loads(path.read_bytes())
        need(row == dict(kind="case", **pair(arms, case)), f"inconsistent saved pair {i}")
        if row is body[0]:
            path = outdir / "naked-S.json"
            need(fsha(path) == qual["sha256"] and qual["index"] == i, "qualification archive")
            baseline, tape = json.loads(path.read_bytes())
            control, trace = arms["off"]
            need(control == baseline and not tape["notes"]
                 and all(tape[k] == trace[k] for k in tape if k != "notes"), "naked/observed receipt drift")
    return body


def rollup(rows):
    result = {}
    for a in ("off", "on"):
        rs = [r[a] for r in rows]
        totals = {k: sum(r[k] for r in rs) for k in BILLS}
        for k in ("route_F", "route_Q"):
            routes = Counter()
            for r in rs:
                routes.update(r[k])
            totals[k] = dict(routes)
        result[a] = dict(totals, TPF=mean(r["N"]/r["F"] for r in rs), TE=totals["N"]/totals["decoder_Q"])
    return dict(result, pairs=len(rows), exposed=sum(r["exposed"] for r in rows),
                changed_ids=sum(r["changed_ids"] for r in rows), prefill_Q=sum(r["prefill_Q"] for r in rows),
                fused_prefix_Q=sum(r["fused_prefix_Q"] for r in rows),
                rescues=[r["index"] for r in rows if not r["off"]["correct"] and r["on"]["correct"]],
                losses=[r["index"] for r in rows if r["off"]["correct"] and not r["on"]["correct"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("preflight", "run", "verify-lane", "seal"))
    p.add_argument("lane", choices=tuple(LANES) + ("both",))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.mode == "preflight":
        import torch

        *_, reg = preflight(a.lane)
        need(torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), "preflight saw CUDA")
        emit("registration", **reg)
    elif a.mode == "run":
        run(a.lane, a.out)
    elif a.mode == "verify-lane":
        verified_lane(a.out, a.lane)
        emit("verified", lane=a.lane, pairs=45)
    else:
        from bdlm_serving.evaluation.frozen90 import load_tasks

        rows, lifecycle = [], {}
        tasks = load_tasks(SAMPLES)
        for lane, gpu in LANES.items():
            d = a.out / lane
            rc = [(d / f"{k}.exit").read_text().strip() for k in ("worker", "launcher")]
            holder = json.loads((d / "holder-verified.json").read_bytes())
            need(rc == ["0", "0"] and holder["gpu_uuid"] == gpu
                 and holder["before_pid"] != holder["after_pid"] == holder["sole_compute_pid"], "holder/exit")
            lane_rows = verified_lane(d, lane)
            need([r["index"] for r in lane_rows] == [t["index"] for t in lane_tasks(tasks, lane)], "shard drift")
            lifecycle[lane] = dict(holder, stdout_sha256=fsha(d / "stdout.ndjson"))
            rows.extend(lane_rows)
        rows.sort(key=lambda r: r["index"])
        need([r["index"] for r in rows] == list(range(90)), "not frozen90")
        report = dict(lifecycle=lifecycle, original30=rollup(rows[:30]), new60=rollup(rows[30:]),
                      frozen90=rollup(rows), rows=rows)
        save(a.out / "verified90.json", report)
        emit("sealed", **{k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
