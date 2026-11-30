"""A800 smoke for the LLaDA Q-response sampler (real GPU, pinned UUID).

Paths:
  native  every decision is budget B (32)
  random  each decision draws from {B/8, B/4, B/2, B} (2B excluded by design)
  flow2   official FlowBlock W=2 packed wavefront (separate cache/decoder)

For the two kernel paths every decision is followed by a scan of the offered
budget menu. Each scan forks the live state (one KV copy) and runs one paid
decision per budget. Nothing is padded and no prompt is re-prefilled.
"""
import argparse
import faulthandler
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import socket
import time

import torch

from bdlm_serving.evaluation import frozen90

from ..ordered_p.llada_open32 import B, NONCONVERGENT
from ..ordered_p.llada_open32 import Law, OFFERS
from ..ordered_p.llada_v5_2b import CAP, P
from .llada_sampling import (CombinedRequest, MeasuredBackend, budget_menu,
                             context_probe, observed_gate, packed_compare, scan_one,
                             shadow_gate, snapshot, step_mother, _non_special,
                             clone_request)

MENU = tuple(sorted((*OFFERS, B)))


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":"),
                     allow_nan=False), flush=True)


def load_handle(checkpoint):
    from ..cross_race_llada import load_gpu
    t0 = time.perf_counter()
    tok, model = load_gpu(type("A", (), dict(checkpoint=str(checkpoint)))(), lambda: None)
    return dict(tok=tok, model=model, mask_id=tok.convert_tokens_to_ids("<|mask|>"),
                eos_id=tok.eos_token_id, load_s=time.perf_counter() - t0)


def canonical_prompt(tok, task, reference):
    text = tok.apply_chat_template([dict(role="user", content=task["prompt"])],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    if reference is not None and ids != list(reference):
        raise RuntimeError("prompt token drift vs native reference")
    return ids


def run_kernel(handle, prompt, path, seed, cap, scan, max_decisions, probe, packed):
    mask, eos, model = handle["mask_id"], handle["eos_id"], handle["model"]
    special = set(handle["tok"].all_special_ids) | {mask, eos}
    rng = random.Random(seed ^ 0x5EED)
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        be = MeasuredBackend(model, len(prompt) + cap)
        req = CombinedRequest(be, prompt, offer=B, cap=cap, law=Law(*P),
                              mask_id=mask, eos_ids=[eos])
        prefill_s = time.perf_counter() - t0
        emit("prefill", seconds=prefill_s, F=req.prefill["F"], Q=req.prefill["q"],
             width=len(prompt), block_padded=(len(prompt) + B - 1) // B * B)
        gates, decisions, mother_f, mother_q = {}, 0, 0, 0
        scan_f = scan_q = shadow_f = shadow_q = 0
        t_dec = time.perf_counter()
        while not req.done and (max_decisions is None or decisions < max_decisions):
            target = req.head + B if (req.head + B) in req.opened else req.head
            st = snapshot(req, gates.get(target))
            menu, why = budget_menu(req, st)
            row = dict(decision=decisions, path=path, state=st, menu=menu, menu_why=why)
            if probe and decisions == 0:
                row["context_probe"] = [context_probe(req, q) for q in (4, B)]
                probe = False
            if decisions in packed:
                row["packed_compare"] = packed_compare(req, menu, special)
            if scan:
                row["scan"] = [scan_one(req, q, special) for q in menu]
                scan_f += len(menu)
                scan_q += sum(c.get("Q", 0) for c in row["scan"])
                torch.cuda.empty_cache()
            pre_state = (clone_request(req) if st["succ_openable"] and not st["succ_resident"]
                         and st["head"]["M"] > 0 else None)
            if path == "native":
                q = B
            elif path == "random":
                q = rng.choice([4, 8, 16, B])
            else:
                raise ValueError(path)
            m = step_mother(req, q, special)
            row["mother"] = m
            if m.get("error"):
                emit("decision", **row)
                emit("failure", decision=decisions, error=m["error"])
                return dict(path=path, failure=m["error"], decisions=decisions,
                            prefill_s=prefill_s)
            mother_f += 1
            mother_q += m["Q"]
            last = be.last_sample
            fresh = {}
            if last:
                blocks = [(st["head"]["start"], st["head"]["mask_rows"])]
                if st["successor"]:
                    blocks.append((st["successor"]["start"], st["successor"]["mask_rows"]))
                for start, masks in blocks:
                    g = observed_gate(last, masks, start)
                    if (not g["complete"] and start == st["head"]["start"]
                            and not st["succ_resident"] and st["succ_openable"]
                            and pre_state is not None):
                        sh = shadow_gate(pre_state, start)
                        if sh:
                            g, shadow_f, shadow_q = sh, shadow_f + 1, shadow_q + sh["Q"]
                    fresh[start] = g
            keep = {req.head} | ({req.head + B} if req.head + B in req.opened else set())
            gates = {k: v for k, v in {**gates, **fresh}.items() if k in keep}
            row["gate_after"] = {str(k): {kk: v[kk] for kk in
                                         ("source", "den", "seen", "complete", "fired", "ratio")}
                                 for k, v in gates.items()}
            emit("decision", **row)
            decisions += 1
        dec_s = time.perf_counter() - t_dec
        if req.done:
            rep = req.report()
            out_ids, f_all, prefill_q = rep["output_ids"], rep["F"], rep["prefill_Q"]
        else:
            out_ids, f_all, prefill_q = list(req.tokens), len(req.records), req.prefill["q"]
        n = sum(t not in special for t in out_ids)
        return dict(path=path, decisions=decisions, prefill_s=prefill_s, decode_s=dec_s,
                    mother_F=mother_f, mother_Q=mother_q, scan_F=scan_f, scan_Q=scan_q,
                    shadow_F=shadow_f, shadow_Q=shadow_q,
                    N=n, output_ids=out_ids, done=req.done,
                    eos=bool(out_ids) and out_ids[-1] == eos,
                    tpf=n / mother_f if mother_f else None,
                    prefill_Q=prefill_q, repair_F=f_all - mother_f)


def run_flow2(handle, prompt, cap, confidence=.5):
    from bdlm_serving.methods.flowblock.llada_active_w2 import ActiveW2
    from bdlm_serving.runtime.batch import ForwardBatcher, ModelFacade
    model = handle["model"]
    batch = ForwardBatcher(model, "llada21", 1)
    facade = ModelFacade(batch, "smoke/flow2", 0)
    engine = ActiveW2(facade, handle["mask_id"], handle["eos_id"], dict(
        confidence_threshold=confidence, editing_threshold=.5, max_post_steps=16),
        compact=False)
    ids = torch.tensor([prompt], device=model.device)
    t0 = time.perf_counter()
    (raw, events, extra), = batch.run([lambda: engine.run(ids, cap)])
    wall = time.perf_counter() - t0
    gen = raw[0, len(prompt):len(prompt) + cap].tolist()
    eos = handle["eos_id"]
    special = set(handle["tok"].all_special_ids) | {eos, handle["mask_id"]}
    cut = gen.index(eos) + 1 if eos in gen else len(gen)
    out = gen[:cut]
    forwards = len(events) - 1
    widths = [e["q_tokens"] for e in events]
    return dict(path="flow2", wall_s=wall, prefill_ms=events[0].get("wall_ms"),
                forward_F=forwards, tick_F=len(engine.ticks), N=sum(t not in special for t in out),
                output_ids=out, widths=widths[:8] + ["..."] + widths[-4:],
                open_counts=[t["open"] for t in engine.ticks],
                padded_rows=[c["physical_rows"] for c in facade.calls][:8],
                tpf=sum(t not in special for t in out) / forwards if forwards else None,
                official=extra.get("official_metrics"))


def run_suffix(handle, prompt, seed, cap, anchors):
    """Paired complete suffixes: one budget once, then B/2 to EOS/cap."""
    mask, eos, model = handle["mask_id"], handle["eos_id"], handle["model"]
    special = set(handle["tok"].all_special_ids) | {mask, eos}
    out = []
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(seed)
        req = CombinedRequest(MeasuredBackend(model, len(prompt) + cap), prompt, offer=B,
                              cap=cap, law=Law(*P), mask_id=mask, eos_ids=[eos])
        d = 0
        while not req.done and d <= max(anchors):
            if d in anchors:
                st = snapshot(req, None)
                menu = list(MENU)
                if (not st["eos_in_head"] and not st["eos_confirmed"]
                        and (st["succ_resident"] or st["succ_openable"])):
                    menu.append(2 * B)
                for q in menu:
                    fork = clone_request(req)
                    fork.q = q
                    t0 = time.perf_counter()
                    err = None
                    try:
                        fork.step()
                        while not fork.done:
                            fork.q = B // 2
                            fork.step()
                    except BaseException as exc:
                        err = f"{type(exc).__name__}: {exc}"
                    torch.cuda.synchronize()
                    out.append(dict(anchor=d, q=q, wall_s=time.perf_counter() - t0,
                                    N=_non_special(fork.tokens, special), F=len(fork.records),
                                    Q=sum(e["q"] for e in fork.records), done=fork.done,
                                    error=err,
                                    tpf=(_non_special(fork.tokens, special) / len(fork.records))
                                    if fork.records else None))
                    del fork
                    torch.cuda.empty_cache()
                emit("suffix", anchor=d, state=st, menu=menu)
            req.q = B
            req.step()
            d += 1
    return dict(path="suffix", anchors=list(anchors), decisions=d, suffixes=out,
                done=req.done)


def run_lanes_anchor(handle, prompt, seed, cap, anchor_at):
    """One proven 4-arm anchor, then sibling B/2 continuations serial vs batched."""
    from .llada_lanes import run_lanes
    mask, eos, model = handle["mask_id"], handle["eos_id"], handle["model"]
    special = set(handle["tok"].all_special_ids) | {mask, eos}
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(seed)
        req = CombinedRequest(MeasuredBackend(model, len(prompt) + cap), prompt, offer=B,
                              cap=cap, law=Law(*P), mask_id=mask, eos_ids=[eos])
        while not req.done and len(req.records) < anchor_at:
            req.q = B
            req.step()
        st = snapshot(req, None)
        menu, why = budget_menu(req, st)
        if len(menu) != 4:
            raise RuntimeError(f"anchor is not a legal 4-arm point: {menu} ({why})")
        res = run_lanes(req, menu, special)
    res.update(path="lanes", anchor=anchor_at, anchor_state=st, menu_why=why)
    return res


def run_trace_anchor(handle, task, prompt, seed, cap, anchor_at):
    """First-divergent decision of the four sibling continuations, plus scores."""
    from .llada_trace import trace_lanes
    mask, eos, model = handle["mask_id"], handle["eos_id"], handle["model"]
    special = set(handle["tok"].all_special_ids) | {mask, eos}
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(seed)
        req = CombinedRequest(MeasuredBackend(model, len(prompt) + cap), prompt, offer=B,
                              cap=cap, law=Law(*P), mask_id=mask, eos_ids=[eos])
        while not req.done and len(req.records) < anchor_at:
            req.q = B
            req.step()
        st = snapshot(req, None)
        menu, why = budget_menu(req, st)
        if len(menu) != 4:
            raise RuntimeError(f"anchor is not a legal 4-arm point: {menu} ({why})")
        res = trace_lanes(req, menu, special, handle["tok"], task, mask)
    res.update(path="trace", anchor=anchor_at, anchor_state=st, menu_why=why)
    return res


def run_width_path(handle, prompt, task, seed, cap, anchors):
    """Single-step width controls at several anchors; no trajectory comparison."""
    from .llada_width import width_controls
    mask, eos, model = handle["mask_id"], handle["eos_id"], handle["model"]
    out, d = [], 0
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(seed)
        req = CombinedRequest(MeasuredBackend(model, len(prompt) + cap), prompt, offer=B,
                              cap=cap, law=Law(*P), mask_id=mask, eos_ids=[eos])
        while not req.done and d <= max(anchors):
            if d in anchors:
                st = snapshot(req, None)
                menu, why = budget_menu(req, st)
                row = dict(anchor=d, state=st, menu=list(menu), menu_why=why)
                if len(menu) == 4:
                    row.update(width_controls(req, menu, handle["tok"], mask))
                out.append(row)
            req.q = B
            req.step()
            d += 1
    return dict(path="width", decisions=d, anchors=out, done=req.done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=("A2", "A3"))
    ap.add_argument("path", choices=("native", "random", "flow2", "native_ref", "suffix",
                                    "lanes", "trace", "width"))
    ap.add_argument("--task", type=int, action="append", required=True)
    ap.add_argument("--checkpoint", type=Path, default=Path("/gs/models/LLaDA2.1-mini"))
    ap.add_argument("--samples", type=Path, default=Path("/gs/code/samples.json"))
    ap.add_argument("--reference", type=Path, default=Path("/dev/shm/llada-refs/llada21"))
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--max-decisions", type=int, default=None)
    ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--packed-at", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--anchors", default="8,20")
    ap.add_argument("--anchor-at", type=int, default=4)
    a = ap.parse_args()
    if os.environ.get("SMOKE_DUMP_AT"):
        faulthandler.dump_traceback_later(int(os.environ["SMOKE_DUMP_AT"]), repeat=True)
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    want = dict(A2="GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5",
                A3="GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c")[a.lane]
    if (socket.gethostname().split(".")[0] != "n1" or uuid != want
            or torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0)):
        raise SystemExit(f"refusing: host={socket.gethostname()} uuid={uuid} "
                         f"want={want} visible={torch.cuda.device_count()}")
    tasks = frozen90.load_tasks(a.samples)
    handle = load_handle(a.checkpoint)
    emit("start", lane=a.lane, host=socket.gethostname(), device=torch.cuda.get_device_name(0),
         torch=torch.__version__, cuda=torch.version.cuda,
         load_s=handle["load_s"], mask=handle["mask_id"], eos=handle["eos_id"],
         sampling_sha=sha256(Path(__file__).with_name("llada_sampling.py").read_bytes()).hexdigest())
    rows = []
    for i in a.task:
        task = tasks[i]
        ref = json.loads((a.reference / f"{i:02d}-native32.json").read_bytes())["prompt_ids"]
        prompt = canonical_prompt(handle["tok"], task, ref)
        emit("task", index=i, task_id=task["task_id"], dataset=task["dataset"],
             prompt=len(prompt))
        t0 = time.perf_counter()
        if a.path == "flow2":
            r = run_flow2(handle, prompt, a.cap)
        elif a.path == "native_ref":
            from .llada_native_ref import run_native
            r = run_native(handle, prompt, a.cap, task["seed"],
                           ref=json.loads((a.reference / f"{i:02d}-native32.json").read_bytes()))
        elif a.path == "suffix":
            r = run_suffix(handle, prompt, task["seed"], a.cap,
                           [int(x) for x in a.anchors.split(",") if x != ""])
        elif a.path == "lanes":
            r = run_lanes_anchor(handle, prompt, task["seed"], a.cap, a.anchor_at)
        elif a.path == "trace":
            r = run_trace_anchor(handle, task, prompt, task["seed"], a.cap, a.anchor_at)
        elif a.path == "width":
            r = run_width_path(handle, prompt, task, task["seed"], a.cap,
                               [int(x) for x in a.anchors.split(",") if x != ""])
        else:
            r = run_kernel(handle, prompt, a.path, task["seed"], a.cap,
                           not a.no_scan, a.max_decisions, a.probe,
                           {int(x) for x in a.packed_at.split(",") if x != ""})
        r.update(index=i, task_id=task["task_id"], dataset=task["dataset"], total_s=time.perf_counter() - t0)
        rows.append(r)
        emit("result", **{k: v for k, v in r.items() if k != "output_ids"},
             output_sha256=sha256(bytes(str(r.get("output_ids", [])), "utf-8")).hexdigest())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1, allow_nan=False))
    emit("complete", out=str(a.out), rows=len(rows))


if __name__ == "__main__":
    main()
