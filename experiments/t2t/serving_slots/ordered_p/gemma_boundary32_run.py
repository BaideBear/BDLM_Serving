"""A2-only equivalence gate and CPU seal for Gemma Q32 boundary attribution."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

if __package__:
    from . import gemma_boundary32 as d
else:
    import gemma_boundary32 as d

MODEL = "/gs/models/diffusiongemma-cd40195"
HIST = Path("/gs/work/gemma-paid-agreement-q128")
SAMPLES = Path("/gs/code/samples.json")


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"), allow_nan=False), flush=True)


def gate():
    import torch
    import transformers
    from bdlm_serving.evaluation import frozen90, scoring
    from experiments.t2t.serving_slots import gemma_fixed_dual, gemma_verified_eos

    d.need(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == d.GPU
           and torch.cuda.device_count() == 1, "not A2-only")
    d.need(all(HIST in Path(m.__file__).resolve().parents for m in (gemma_fixed_dual, gemma_verified_eos)),
           "wrong frozen runtime")
    d.need(torch.__version__ == "2.6.0+cu124" and transformers.__version__ == "5.12.0"
           and version("math-verify") == "0.8.0", "stack drift")
    d.sealed(SAMPLES, d.SAMPLES_SHA)
    d.sealed(Path(scoring.__file__), "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692")
    controls = json.loads(d.sealed(Path("sealed-controls.json"), d.CONTROLS_SHA))
    torch.zeros(1, device="cuda:0")
    apps = subprocess.check_output(["nvidia-smi", "-i", d.GPU, "--query-compute-apps=pid,gpu_uuid",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    d.need(apps == f"{os.getpid()}, {d.GPU}", "not sole A2 worker")
    emit("worker", protocol=d.PROTOCOL, gpu=d.GPU, pid=os.getpid(), device_name=torch.cuda.get_device_name(0),
         sources=sha256(Path("boundary32.sha256").read_bytes()).hexdigest())
    proc = transformers.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = transformers.DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"}).eval()
    d.need(model.config.canvas_length == d.B and set(model.generation_config.eos_token_id) == {1, 50, 106},
           "wrong model/EOS")
    tasks = frozen90.load_tasks(SAMPLES)
    for i in d.INDICES:
        task = tasks[i]
        d.need(task["index"] == i and task["seed"] == 17000 + i, "frozen case identity")
        data = proc.apply_chat_template([{"role": "user", "content": task["prompt"]}], tokenize=True,
                                        add_generation_prompt=True, return_dict=True,
                                        return_tensors="pt").to("cuda:0")
        s, before = d.run_arm(model, data, task, proc, replace=False)
        d.check_stock(s, controls[str(i)])
        arm, after = d.run_arm(model, data, task, proc, replace=True)
        d.need(arm == s and before == after, f"non-equivalent S/D on A2 index {i}")
        terminal = s["out"]["output_ids"]
        emit("pair", index=i, archived_s_equal=True, full_s_d_equal=True,
             terminal="eos" if terminal[-1] in {1, 50, 106} else "cap",
             boundaries=after, bills={k: s["out"][k] for k in
                                      ("decoder_F", "decoder_Q", "encoder_F", "encoder_Q", "F", "N")})
    emit("complete", protocol=d.PROTOCOL, indices=list(d.INDICES), new_formal_D_cases=0)


def archived_panel(root):
    controls = json.loads(d.sealed(root / "sealed-controls.json", d.CONTROLS_SHA))
    seal = json.loads(d.sealed(root / "full90-verify.json", d.STOCK_SEAL_SHA))
    d.need(seal["valid"] and seal["indices"] == list(range(90))
           and seal["manifest"] == d.STOCK_MANIFEST_SHA, "wrong formal S/L seal")
    seen, counts, raw = [], [], sha256()
    with (root / "full90.stream").open("rb") as stream:
        for line in stream:
            raw.update(line)
            if not line.startswith(b'{"kind":'):
                continue
            rec = json.loads(line)
            if rec["kind"] != "arm" or rec["arm"] != "S":
                continue
            i, arm = rec["index"], rec["receipt"]
            d.need(i == len(seen) and rec["mode"] == "full90" and arm["gpu"] == d.GPU
                   and arm["q"] == d.Q and arm["p"] == [1, 4], "formal stock row identity")
            d.check_stock(arm, controls[str(i)])
            counts.append(len(d.trace_boundaries(arm["trace"])))
            seen.append(i)
    d.need(seen == seal["indices"] and raw.hexdigest() == seal["raw_sha256"], "incomplete archive")
    return dict(reused_S_cases=len(seen), exposed_requests=sum(bool(n) for n in counts),
                boundary_calls=sum(counts), boundary_Q=sum(counts) * d.Q,
                new_D90_cases=0, source_raw_sha256=raw.hexdigest(), reused_S_totals=seal["totals"]["S"])


def postflight(run, stock):
    d.need((run / "exit").read_text().split() == ["0", "0"], "worker or relay failed")
    raw = (run / "gate.stream").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.startswith(b'{"kind":')]
    d.need([r["kind"] for r in rows] == ["worker"] + ["pair"] * len(d.INDICES) + ["complete"],
           "incomplete or extra gate records")
    worker, *pairs, complete = rows
    d.need(worker["gpu"] == d.GPU and worker["protocol"] == complete["protocol"] == d.PROTOCOL
           and complete["indices"] == [r["index"] for r in pairs] == list(d.INDICES)
           and complete["new_formal_D_cases"] == 0, "wrong gate arm or cohort")
    d.need(all(r["archived_s_equal"] and r["full_s_d_equal"]
               and len(r["boundaries"]) == r["bills"]["encoder_F"] for r in pairs), "gate parity")
    events = [e for r in pairs for e in r["boundaries"]]
    d.need(events and all(e["mask_layers"] == 30 and e["ordinal"] > 0 and e["decoder_F"] == 1
                          and e["decoder_Q"] == len(e["positions"]) == d.Q for e in events)
           and any(r["terminal"] == "eos" for r in pairs), "missing real boundary/EOS witnesses")
    return dict(protocol=d.PROTOCOL, valid=True, worker=worker, gate_cases=list(d.INDICES),
                gate_boundary_calls=len(events), gate_boundary_requests=sum(bool(r["boundaries"]) for r in pairs),
                gate_scope="S and D full tape/output/bills; bitwise logits and state at boundaries",
                gate_raw_sha256=sha256(raw).hexdigest(), archive=archived_panel(stock),
                added_F=0, added_decoder_Q=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("gate", "archive", "seal"))
    cli.add_argument("--stock", type=Path)
    cli.add_argument("--run", type=Path)
    args = cli.parse_args()
    if args.mode == "gate":
        gate()
    elif args.mode == "archive":
        print(json.dumps(archived_panel(args.stock), indent=2))
    else:
        print(json.dumps(postflight(args.run, args.stock), indent=2))
