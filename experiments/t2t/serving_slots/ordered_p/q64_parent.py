"""A0-only entry point for the frozen Gemma Q64, p=1/4 stock path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch


Q, NUM, DEN = 64, 1, 4
GPU = "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1"


def emit(kind, **row):
    print(json.dumps(dict(kind=kind, **row), separators=(",", ":"), allow_nan=False), flush=True)


def stock(model, data, task, proc, *, wrap_install=None):
    import run
    import zero_factor
    from experiments.t2t.serving_slots import gemma_ordinary as go

    choose = go.ordinary_call
    ordinary = []

    def checked(*args, **kw):
        assert kw["frontier_width"] == 0 and (kw["law"].num, kw["law"].den) == (NUM, DEN)
        call = choose(*args, **kw)
        block, = args[2]
        assert not call.full
        clean = set(call.rows) - set(call.paid_dirty) - set(call.optional_prefix)
        uninit = set(range(block.start, block.start + block.size)) - block.resident - block.dirty
        pool = uninit if uninit else block.masks - block.dirty
        assert sorted(clean) == sorted(pool)[:len(clean)]
        prefix = sorted((v for v in block.resident - block.dirty if block.masks and v < min(block.masks)),
                        reverse=True)
        assert sorted(call.optional_prefix) == sorted(prefix[:len(call.optional_prefix)])
        ordinary.append([list(call.rows), list(call.optional_prefix)])
        return call

    def install(req, enabled, notes, torch, *rest, **kw):
        assert not enabled and req.prefix_order == "right" and not req.shared_ordinary
        assert (req.law.num, req.law.den) == (NUM, DEN)
        req.shared_ordinary = True
        zero_factor.install(req, False, notes, torch, *rest, **kw)

    with patch.object(go, "ordinary_call", checked), patch.object(
        run, "install", install if wrap_install is None else wrap_install(install)
    ):
        out, trace = run.arm(model, data, task, Q, DEN, False, proc, num=NUM)
    assert ordinary and all(e["route"] != "verify_paid_prefix" for e in trace["steps"])
    assert out["decoder_Q"] == sum(map(len, trace["positions"]))
    assert out["F"] == out["decoder_F"] + out["encoder_F"]
    return out, trace, sum(len(row[1]) for row in ordinary)


def load():
    import bdlm_serving.methods.t2t as methods
    import experiments.t2t.serving_slots as slots

    here = str(Path(__file__).resolve().parent)
    for pkg in (slots, methods):
        pkg.__path__ = [here, *pkg.__path__]
    import torch
    import run
    from bdlm_serving.evaluation import frozen90
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU and torch.cuda.device_count() == 1
    assert not run.apps(GPU)
    assert hashlib.sha256(run.SAMPLES.read_bytes()).hexdigest() == (
        "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
    )
    torch.zeros(1, device="cuda:0")
    assert_own()
    emit("gpu", pid=os.getpid(), gpu=GPU, q=Q, p=[NUM, DEN])
    proc = AutoProcessor.from_pretrained(run.MODEL, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        run.MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"},
    ).eval()
    return model, proc, frozen90.load_tasks(run.SAMPLES)


def assert_own():
    import run

    assert run.apps(GPU) == f"{os.getpid()}, {GPU}"


def inputs(model, proc, task):
    return proc.apply_chat_template(
        [dict(role="user", content=task["prompt"])], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to(model.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(90))
    args = parser.parse_args()
    assert __debug__
    model, proc, tasks = load()
    task = tasks[args.index]
    data = inputs(model, proc, task)
    assert_own()
    out, trace, optional_prefix_q = stock(model, data, task, proc)
    emit("stock", i=args.index, q=Q, p=[NUM, DEN], seed=task["seed"],
         optional_prefix_Q=optional_prefix_q, out=out, trace=trace)


if __name__ == "__main__":
    main()
