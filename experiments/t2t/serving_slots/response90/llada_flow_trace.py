"""Disjoint per-forward trace of the W2 mother vs the original source.

Records, for every model call, the physical input width and the position-id
range, then runs (a) the archived `ActiveW2` mother and (b) Lorentz's
`llada_flow_mother.run_task` on the same prompt/cap. The mother's own ticks are
the 32/64-wide calls (scans are wider batches); their sequence and sum are
compared with the original's `events[1:].q_tokens` and with the reported Q.
"""
import json
import time

import torch

from bdlm_serving.runtime.batch import ForwardBatcher, ModelFacade


def _facade_recorder():
    """Record widths only for facade (mother) calls; scans bypass the facade."""
    rec, orig = [], ModelFacade.__call__

    def call(self, *args, **kwargs):
        emb = kwargs.get("inputs_embeds")
        if emb is not None:
            rec.append(int(emb.shape[1]))
        return orig(self, *args, **kwargs)

    ModelFacade.__call__ = call
    return rec, lambda: setattr(ModelFacade, "__call__", orig)
from bdlm_serving.methods.flowblock.llada_active_w2 import ActiveW2


def _hook(model):
    rec, handle = [], None

    def pre(module, args, kwargs):
        emb = kwargs.get("inputs_embeds")
        pos = kwargs.get("position_ids")
        if emb is None:
            return None
        row = dict(q=int(emb.shape[1]))
        if pos is not None and pos.numel():
            row["pos0"] = int(pos[0, 0])
            row["posN"] = int(pos[0, -1])
        rec.append(row)
        return None

    handle = model.register_forward_pre_hook(pre, with_kwargs=True)
    return rec, handle


def run_original(handle, prompt, cap):
    model = handle["model"]
    batch = ForwardBatcher(model, "llada21", 1)
    facade = ModelFacade(batch, "trace/orig", 0)
    eng = ActiveW2(facade, handle["mask_id"], handle["eos_id"],
                   dict(confidence_threshold=.5, editing_threshold=.5, max_post_steps=16),
                   compact=False)
    rec, restore = _facade_recorder()
    try:
        (raw, events, extra), = batch.run(
            [lambda: eng.run(torch.tensor([prompt], device=model.device), cap)])
    finally:
        restore()
    gen = raw[0, len(prompt):len(prompt) + cap].tolist()
    return dict(widths=[e["q_tokens"] for e in events], calls=rec,
                opens=[t["open"] for t in eng.ticks], ids=gen,
                prefill=events[0]["q_tokens"])


def run_mother(handle, task, prompt, cap):
    from . import llada_flow_mother as fm
    model = handle["model"]
    emitted = []
    rec, restore = _facade_recorder()
    try:
        out = fm.run_task(handle=handle, task=task, prompt=prompt,
                          emit=lambda kind, **d: emitted.append((kind, d)), cap=cap)
    finally:
        restore()
    mother = list(rec)
    return dict(mother_widths=mother, calls=rec, out=out, emitted=emitted)


def compare(orig, mother, prompt_len, cap):
    from hashlib import sha256
    # prefill is the first recorded call; drop exactly one
    mine = mother["mother_widths"][1:] if mother["mother_widths"] else []
    theirs = orig["widths"][1:]
    return dict(
        orig_ticks=len(theirs), mine_ticks=len(mine),
        orig_sum=sum(theirs), mine_sum=sum(mine),
        orig_dual=sum(1 for w in theirs if w == 64),
        mine_dual=sum(1 for w in mine if w == 64),
        same_sequence=mine == theirs,
        first_divergence=next((i for i, (a, b) in enumerate(zip(mine, theirs))
                               if a != b), None),
        output_equal=(sha256(bytes(str(orig["ids"]), "utf-8")).hexdigest()
                      == mother["out"].get("output_sha256")),
        orig_hash=sha256(bytes(str(orig["ids"]), "utf-8")).hexdigest(),
        mine_hash=mother["out"].get("output_sha256"),
        mine_end={k: mother["out"].get(k) for k in ("N", "F", "Q", "gen_len")})


def main():
    import argparse
    import socket
    from pathlib import Path
    from bdlm_serving.evaluation import frozen90
    from .llada_formal import load_handle, canonical_prompt

    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=("A2", "A3"))
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--checkpoint", type=Path, default=Path("/gs/models/LLaDA2.1-mini"))
    ap.add_argument("--samples", type=Path, default=Path("/gs/code/samples.json"))
    ap.add_argument("--reference", type=Path, default=Path("/dev/shm/llada-refs/llada21"))
    a = ap.parse_args()
    uuid = {"A2": "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5",
            "A3": "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"}[a.lane]
    if socket.gethostname().split(".")[0] != "n1" or torch.cuda.device_count() != 1:
        raise SystemExit("refusing: not the pinned A800 host")
    tasks = frozen90.load_tasks(a.samples)
    handle = load_handle(a.checkpoint)
    task = tasks[a.task]
    ref = json.loads((a.reference / f"{a.task:02d}-native32.json").read_bytes())
    prompt = canonical_prompt(handle["tok"], task, ref["prompt_ids"])
    t0 = time.perf_counter()
    orig = run_original(handle, prompt, a.cap)
    orig_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    mother = run_mother(handle, task, prompt, a.cap)
    mine_s = time.perf_counter() - t1
    out = dict(task=a.task, orig_s=round(orig_s, 1), mother_s=round(mine_s, 1),
               orig_prefill=orig["prefill"], mother_prefill=mother["mother_widths"][:1],
               compare=compare(orig, mother, len(prompt), a.cap))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
