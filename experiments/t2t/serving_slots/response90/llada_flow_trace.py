"""Same-device parity: unmodified stock W2 versus its formal observer."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import time

import torch
from transformers.cache_utils import DynamicCache

from bdlm_serving.methods.flowblock.control import FlowBlockControl, TailCache
from bdlm_serving.runtime.batch import BatchCache, ForwardBatcher, ModelFacade

from . import llada_flow_mother as flow
from .llada_packed import PackedBank


@contextmanager
def physical_calls(model):
    """Count successful top-level checkpoint invocations, not embeddings."""
    calls = []

    def hook(_module, args, kwargs, _out):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        embeds = kwargs.get("inputs_embeds")
        inp = ids if ids is not None else embeds
        cache = kwargs.get("past_key_values")
        if isinstance(cache, PackedBank):
            role = "branch"
        elif isinstance(cache, BatchCache):
            underlying = {type(j["execution_cache"]) for j in cache.jobs}
            if underlying == {DynamicCache}:
                role = "prefill"
            elif underlying == {TailCache}:
                role = "mother"
            else:
                raise RuntimeError("unclassified or mixed facade cache")
        else:
            raise RuntimeError(f"unclassified checkpoint cache: {type(cache).__name__}")
        pos, mask = kwargs.get("position_ids"), kwargs.get("attention_mask")
        if inp is None or pos is None or tuple(pos.shape) != tuple(inp.shape[:2]) or mask is None:
            raise RuntimeError("unmeasurable checkpoint call geometry")
        batch, q = map(int, inp.shape[:2])
        if role != "branch" and batch != 1:
            raise RuntimeError("stock W2 parity requires one mother lane")
        # Per-call physical geometry and the actual position vector, without
        # serializing prompt or output tokens.
        calls.append(dict(role=role, batch=batch, q=q, rows=batch*q,
                          mask_shape=list(mask.shape), positions=flow._output_hash(pos.tolist())))

    handle = model.register_forward_hook(hook, with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()


def stock_output(canvas, prompt_len, cap, eos):
    """Match the formal generated suffix: no prompt/padding, first EOS included."""
    ids = list(canvas[prompt_len:prompt_len+cap])
    if eos in ids:
        return ids[:ids.index(eos)+1]
    if len(ids) != cap:
        raise RuntimeError("stock W2 returned neither generated EOS nor full cap")
    return ids


def run_original(handle, task, prompt, cap):
    model = handle["model"]
    batch = ForwardBatcher(model, "llada21", 1)
    facade = ModelFacade(batch, "trace/stock", task["seed"])
    engine = FlowBlockControl(facade, 2, handle["mask_id"], handle["eos_id"], flow.PROFILE)

    def run():
        with torch.random.fork_rng(devices=[model.device.index]):
            torch.manual_seed(task["seed"])
            return engine.run(torch.tensor([prompt], device=model.device), cap)

    with physical_calls(model) as calls:
        (raw, events, extra), = batch.run([run])
        torch.cuda.synchronize(model.device)
    ids = stock_output(raw[0].tolist(), len(prompt), cap, handle["eos_id"])
    widths = [c["rows"] for c in calls if c["role"] == "mother"]
    metrics, = extra["official_metrics"]
    expected = [events[0]["q_tokens"], *widths]
    if ([c["role"] for c in calls] != ["prefill", *["mother"]*len(widths)]
            or [c["rows"] for c in calls] != expected
            or [e["q_tokens"] for e in events] != expected
            or [c["physical_rows"] for c in facade.calls] != expected
            or metrics["steps"] != len(widths)
            or metrics["total_forward_calls"] != len(widths)):
        raise RuntimeError("stock events/physical forwards do not reconcile")
    eos = handle["eos_id"]
    special = set(handle["tok"].all_special_ids) | {handle["mask_id"], eos}
    return dict(calls=calls, ids=ids, provenance=extra["provenance"],
                N=flow._non_special(ids, special), termination="eos" if eos in ids else "cap")


def run_mother(handle, task, prompt, cap):
    emitted = []
    provenance = {}

    def emit(kind, **d):
        if kind == "source":
            provenance.update(d["provenance"])
        if kind == "decision":
            emitted.append((d["mother"], d.get("shared_physical_calls", []),
                            bool(d.get("terminal"))))

    with physical_calls(handle["model"]) as calls:
        out = flow.run_task(handle=handle, task=task, prompt=prompt, emit=emit, cap=cap)
    # Pair every emitted physical group to an actual call. Terminal mother
    # has no candidate group and is included in the expected sequence.
    want = [("prefill", 1, None)]
    for i, (mother, groups, terminal) in enumerate(emitted):
        if terminal != (i == len(emitted)-1) or len(groups) != int(not terminal):
            raise RuntimeError("observed W2 terminal/branch chronology differs")
        if mother["F"] != 1 or any(g["physical_F"] != 1 for g in groups):
            raise RuntimeError("observed W2 event is not a single physical call")
        want.append(("mother", 1, mother["Q"]))
        want.extend(("branch", len(g["lanes"]), g["physical_rows"]) for g in groups)
    if (len(calls) != len(want) or any(
            (c["role"], c["batch"]) != (role, batch) or (q is not None and c["rows"] != q)
            for c, (role, batch, q) in zip(calls, want))):
        raise RuntimeError("observed W2 physical prefill/mother/branch sequence differs from receipts")
    return dict(calls=calls, out=out, provenance=provenance)


def first_difference(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def compare(orig, mother):
    theirs = [c for c in orig["calls"] if c["role"] == "mother"]
    mine = [c for c in mother["calls"] if c["role"] == "mother"]
    branches = [c for c in mother["calls"] if c["role"] == "branch"]
    mine_end = {k: mother["out"][k] for k in ("N", "F", "Q", "gen_len", "termination")}
    orig_hash = flow._output_hash(orig["ids"])
    mine_ids = mother["out"]["output_ids"]
    mine_hash = flow._output_hash(mine_ids)
    orig_sum, mine_sum = (sum(c["rows"] for c in arm) for arm in (theirs, mine))
    first = first_difference(theirs, mine)
    output_first = first_difference(orig["ids"], mine_ids)
    prefill_equal = orig["calls"][0] == mother["calls"][0]
    source_equal = orig["provenance"] == mother["provenance"]
    output_equal = output_first is None and mine_hash == mother["out"]["output_sha256"]
    bill_equal = (mine_end["F"] == len(mine) and mine_end["Q"] == mine_sum
                  and mine_end["gen_len"] == len(mine_ids)
                  and mine_end["N"] == orig["N"] and mine_end["termination"] == orig["termination"])
    return dict(orig_ticks=len(theirs), mine_ticks=len(mine), orig_sum=orig_sum, mine_sum=mine_sum,
                orig_dual=sum(c["q"] == 64 for c in theirs), mine_dual=sum(c["q"] == 64 for c in mine),
                same_sequence=first is None, first_divergence=first, prefill_equal=prefill_equal,
                source_equal=source_equal, output_equal=output_equal, output_first_divergence=output_first,
                orig_hash=orig_hash, mine_hash=mine_hash, mine_end=mine_end, bill_equal=bill_equal,
                branch_physical_F=len(branches), branch_physical_Q=sum(c["rows"] for c in branches),
                passed=first is None and prefill_equal and source_equal and output_equal and bill_equal)


def main():
    from bdlm_serving.evaluation import frozen90
    from .llada_formal import UUID, canonical_prompt, load_handle

    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=tuple(UUID))
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--cap", type=int, choices=(flow.CAP,), default=flow.CAP)
    ap.add_argument("--checkpoint", type=Path, default=Path("/gs/models/LLaDA2.1-mini"))
    ap.add_argument("--samples", type=Path, default=Path("/gs/code/samples.json"))
    ap.add_argument("--reference", type=Path, default=Path("/dev/shm/llada-refs/llada21"))
    a = ap.parse_args()
    uuid = UUID[a.lane]
    if (socket.gethostname().split(".")[0] != "n1" or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid
            or torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0)
            or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            != uuid.lower().removeprefix("gpu-") or os.environ.get("PACKED_FULL_CACHE", "0") == "1"):
        raise SystemExit("refusing unpinned device or cache mode")
    tasks = frozen90.load_tasks(a.samples)
    handle = load_handle(a.checkpoint)
    task = tasks[a.task]
    ref = json.loads((a.reference / f"{a.task:02d}-native32.json").read_bytes())
    prompt = canonical_prompt(handle["tok"], task, ref["prompt_ids"])
    t0 = time.perf_counter()
    orig = run_original(handle, task, prompt, a.cap)
    orig_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    observed = run_mother(handle, task, prompt, a.cap)
    result = compare(orig, observed)
    print(json.dumps(dict(task=a.task, seed=task["seed"], cap=a.cap, gpu_uuid=uuid,
                          trace_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                          orig_s=round(orig_s, 1), mother_s=round(time.perf_counter()-t1, 1),
                          orig_prefill=orig["calls"][0]["rows"],
                          mother_prefill=observed["calls"][0]["rows"],
                          provenance=orig["provenance"], compare=result), indent=1))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
