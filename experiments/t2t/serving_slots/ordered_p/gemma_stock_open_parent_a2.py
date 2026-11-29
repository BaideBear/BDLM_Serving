"""Foreground A2 worker. Formal mode requires the n164-validated qualification."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

UUID = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"
HIST = Path("/gs/work/gemma-paid-agreement-q128")
MODEL = "/gs/models/diffusiongemma-cd40195"
SAMPLES = Path("/gs/code/samples.json")


def need(ok, what):
    if not ok:
        raise RuntimeError(what)


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"), allow_nan=False), flush=True)


def worker(mode):
    import torch
    import transformers
    from bdlm_serving.evaluation import scoring, frozen90
    from experiments.t2t.serving_slots import gemma_fixed_dual, gemma_verified_eos
    from gemma_stock_open_parent import run_stock_s
    need(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == UUID and
         torch.cuda.device_count() == 1, "not A2-only")
    for mod in (gemma_fixed_dual, gemma_verified_eos):
        need(HIST in Path(mod.__file__).resolve().parents, "wrong stock runtime")
    need(torch.__version__ == "2.6.0+cu124" and transformers.__version__ == "5.12.0"
         and version("math-verify") == "0.8.0", "stack drift")
    need(sha256(SAMPLES.read_bytes()).hexdigest() == "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
         and sha256(Path(scoring.__file__).read_bytes()).hexdigest() ==
         "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692", "frozen data/scorer")
    torch.zeros(1, device="cuda:0")
    apps = subprocess.check_output(["nvidia-smi","-i",UUID,"--query-compute-apps=pid,gpu_uuid",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    need(apps == f"{os.getpid()}, {UUID}", "not sole A2 worker")
    processor = transformers.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = transformers.DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"":"cuda:0"}).eval()
    need(model.config.canvas_length == 256 and set(model.generation_config.eos_token_id) == {1,50,106},
         "wrong model/EOS")
    tasks = frozen90.load_tasks(SAMPLES)
    emit("loaded", uuid=UUID, pid=os.getpid(), mode=mode)
    indices = ([0,13,14,20,76] if mode == "full-qual" else list(range(90)) if mode == "full90"
               else [14] if mode == "op14" else [13, 14])
    if mode == "full90":
        gate = json.loads(Path("qualified.json").read_bytes())
        need(gate["valid"] and gate["phase"] == "full-qual" and gate["indices"] == [0,13,14,20,76]
             and gate["manifest"] == sha256(Path("stage.sha256").read_bytes()).hexdigest(), "not qualified")
    for i in indices:
        task = tasks[i]
        need(task["index"] == i and task["seed"] == 17000+i, "frozen case")
        data = processor.apply_chat_template([{"role":"user","content":task["prompt"]}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
        if mode in ("full-qual", "full90"):
            from gemma_stock_open_parent_full import run_l
            s = run_stock_s(model,data,task,processor,gpu_uuid=UUID)
            emit("arm",index=i,mode=mode,arm="S",receipt=s)
            receipt = run_l(model,data,task,processor)
            receipt["gpu"] = UUID
            emit("arm",index=i,mode=mode,arm="L",receipt=receipt)
            continue
        if mode == "s":
            receipt = run_stock_s(model, data, task, processor, gpu_uuid=UUID)
        else:
            from gemma_stock_open_parent_lqual import qualification
            repair = None
            if mode == "expert-fix":
                from gemma_stock_open_parent_experts import mixed_experts
                repair = mixed_experts
            layer = {13: 11, 14: 3}[i] if mode in ("op14", "expert-fix") else None
            receipt = qualification(model, data, task, processor, watch_layer=layer, mixed_context=repair)
        emit("case", index=i, mode=mode, receipt=receipt)
    emit("complete", mode=mode, indices=indices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["s", "l", "op14", "expert-fix","full-qual","full90"])
    worker(parser.parse_args().mode)
