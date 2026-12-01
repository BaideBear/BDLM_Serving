"""Formal LLaDA response sampling: native (original) and uniform mothers.

cap 512, frozen 90. Every scan is POST: it runs on the state after the mother
tick has settled (retirement/promotion applied, native commit folded into the
same decision's billing), one paid decision per legal arm. Q64 is offered only
when the previous mother tick's own gate is complete and fired and a cold
successor exists; the Q64 arm projects both blocks (dense joint), not the head
alone. F/Q are the real bill of the executed records, never a constant.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import socket
import time

import torch

from bdlm_serving.evaluation import response_extension
from bdlm_serving.evaluation.scoring import score
from bdlm_serving.runtime.batch import ForwardBatcher, ModelFacade
from bdlm_serving.runtime.serial import SerialKernel

from ..ordered_p.llada_open32 import B, Law
from ..ordered_p.llada_v5_2b import P
from .llada_sampling import (CombinedRequest, MeasuredBackend, _non_special,
                             clone_request, observed_gate, scan_one, scan_refresh,
                             shadow_gate, snapshot, step_mother)
from .llada_source import bridge_native, gate_from_tick
from .llada_tape import load_tape
from .llada_probe_round import scan_menu
from .llada_uniform_gate import certify

CAP = 512
BASE_ARMS = (4, 8, 16, 32)
UUID = {"A2": "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5",
        "A3": "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"}


def emit(fh, kind, **data):
    fh.write(json.dumps(dict(kind=kind, **data), separators=(",", ":"),
                        allow_nan=False) + "\n")
    fh.flush()


def load_handle(checkpoint):
    from ..cross_race_llada import load_gpu
    tok, model = load_gpu(type("A", (), dict(checkpoint=str(checkpoint)))(), lambda: None)
    return dict(tok=tok, model=model, mask_id=tok.convert_tokens_to_ids("<|mask|>"),
                eos_id=tok.eos_token_id)


def canonical_prompt(tok, task, reference=None):
    text = tok.apply_chat_template([dict(role="user", content=task["prompt"])],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    if reference is not None and ids != list(reference):
        raise RuntimeError("prompt token drift vs native reference")
    return ids


def _q64_ok(req, gate):
    """Cold successor + complete fired gate; matches the v1 double-block rule."""
    succ = req.head + B
    if succ + B > req.end or req.eos_in(req.head) or succ in req.opened:
        return False
    if req.initialized & set(range(succ, succ + B)):
        return False
    if any(req.ids[r] != req.mask_id for r in range(succ, succ + B)):
        return False
    return bool(gate and gate.get("complete") and gate.get("fired"))


def run_native(handle, task, prompt, out):
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    special = set(tok.all_special_ids) | {mask, eos}
    tape, tape_version = load_tape(mask)
    tape_source = "block_tape"
    batch = ForwardBatcher(model, "llada21", 1)
    facade = ModelFacade(batch, f"formal/native/{task['index']}", task["seed"])
    eng = SerialKernel(facade, "llada21")
    eng.capture_logits = True
    t0 = time.perf_counter()
    state = eng.create(torch.tensor([prompt], device=model.device),
                       dict(confidence_threshold=.5, editing_threshold=.5, max_post_steps=16),
                       CAP, task["seed"], mask, [eos], cached=True)
    batch.run([lambda: eng.step(state)])                 # prefill only
    prefill = len(state.events)
    d, pending_f, pending_q = 0, 0, 0
    gate, gate_block, decide, last_phase = None, None, False, None
    while True:
        if state.phase == "done":
            emit(out, "decision", path="native", index=task["index"], decision=d,
                 terminal=True, menu=[], scan=[], gate=gate,
                 mother=dict(F=pending_f, Q=pending_q, phase="terminal"))
            d += 1
            break
        start = state.block * B
        lo = max(start, len(prompt))
        valid = max(0, min(start + B, len(prompt) + CAP) - lo)
        masks_post = [t for t in state.x[0, lo:lo + valid].tolist() if t == mask]
        if decide and pending_f > 0:
            # Decision point reached by real forwards: post-commit new head or a
            # denoise tick that left phase='denoise'. Forced-commit states have
            # decide=False and are never scanned.
            if gate_block != start:
                gate = None                      # promotion invalidates the record
            req, info = bridge_native(model, state, len(prompt), CAP, mask, eos)
            if info["prefix"] != info["head"]:
                raise RuntimeError("native prefix != block start")
            n_tape = max(0, min(B, len(prompt) + CAP - info["head"]))
            tape_ids = state.x[0, info["head"]:info["head"] + n_tape].tolist()
            tape_elig = [(info["head"] + j) >= len(prompt) for j in range(n_tape)]
            block_tape = {"head": tape.capture(
                info["head"], tape_ids, accepted=None, dirty=None,
                eligible=tape_elig, initialized=[False] * n_tape, role="head")}
            menu = list(BASE_ARMS)
            if _q64_ok(req, gate):
                menu.append(64)
            action = "ordinary" if masks_post else "refresh"
            scans, group = scan_menu(req, menu, special, refresh=(not masks_post))
            emit(out, "decision", path="native", index=task["index"], decision=d,
                 menu=menu, menu_why=f"native_post_{action}", action=action,
                 q64_admitted=64 in menu, post_steps=state.post_steps,
                 block_tape=block_tape, tape_source=tape_source,
                 shared_physical_calls=[group], gate=gate,
                 state=dict(prefix=info["prefix"], head=info["head"],
                            M=len(masks_post), U=valid, D=0, valid=valid, gen_lo=lo),
                 scan=scans,
                 mother=dict(F=pending_f, Q=pending_q, phase=last_phase,
                             post_steps=state.post_steps))
            pending_f = pending_q = 0
            d += 1
            decide = False
        pre = state.x[0, start:start + B].tolist()
        before = len(state.events)
        batch.run([lambda: eng.step(state)])
        ev = state.events[before:]
        last_phase = ev[-1]["phase"] if ev else None
        pending_f += len(ev)
        pending_q += sum(e["q_tokens"] for e in ev)
        if eng.last_logits is not None:
            gate = gate_from_tick(model, eng.last_logits,
                                  [start + j for j, t in enumerate(pre) if t == mask], start)
            gate_block = start
        if state.phase == "commit":
            decide = False                        # forced commit next, no external choice
        elif state.phase == "denoise":
            now = [t for t in state.x[0, max(start, len(prompt)):
                                      min(start + B, len(prompt) + CAP)].tolist() if t == mask]
            decide = not (not now and state.post_steps >= 16)
        else:
            decide = False
    gen = [e for e in state.events[prefill:] if e["phase"] != "prefill"]
    ids = SerialKernel.output(state)[0].tolist()
    n = _non_special(ids, special)
    return dict(decisions=d, N=n, F=len(gen), Q=sum(e["q_tokens"] for e in gen),
                eos=bool(ids) and ids[-1] == eos,
                tokens=len(ids), gen_len=min(len(ids), CAP),
                output_sha256=sha256(bytes(str(ids), "utf-8")).hexdigest(),
                score=score(tok.decode(ids, skip_special_tokens=True), task),
                wall_s=time.perf_counter() - t0, output_ids=ids)


def run_uniform(handle, task, prompt, out):
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    special = set(tok.all_special_ids) | {mask, eos}
    tape, tape_version = load_tape(mask)
    tape_source = "block_tape"
    rng = random.Random(task["seed"] ^ 0x5EED)
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        req = CombinedRequest(MeasuredBackend(model, len(prompt) + CAP), prompt, offer=B,
                              cap=CAP, law=Law(*P), mask_id=mask, eos_ids=[eos])
        d, gate = 0, None
        while not req.done:
            st = snapshot(req, gate)
            pre_clone = clone_request(req)
            head_before = req.head
            q = rng.choice(BASE_ARMS)
            m = step_mother(req, q, special)
            if req.done:
                emit(out, "decision", path="uniform", index=task["index"], decision=d,
                     terminal=True, menu=[], scan=[], mother=m, offer=q)
                d += 1
                break
            if m.get("error") or not m.get("F"):
                raise RuntimeError("uniform mother did not execute a decision")
            post = snapshot(req, None)
            gate = None
            if req.head == head_before and post["succ_openable"]:
                last = req.backend.last_sample if m["sampled"] else {"sampled": [], "conf": []}
                observed = observed_gate(last, st["head"]["mask_rows"], head_before)
                full_rows = range(max(head_before, req.origin), min(head_before + B, req.end))

                def dense_reference():
                    with torch.random.fork_rng(devices=[model.device.index]):
                        started = time.perf_counter()
                        g = shadow_gate(pre_clone, head_before)
                        torch.cuda.synchronize(model.device)
                        g["wall_ms"] = 1000 * (time.perf_counter() - started)
                        return g

                gate = certify(observed, full_rows, m["selected_rows"], dense_reference)
            post["gate"] = gate
            menu = list(BASE_ARMS)
            if _q64_ok(req, gate):
                menu.append(64)
            lo_t = req.head
            n_t = max(0, min(B, req.end - lo_t))
            block_tape = {"head": tape.capture(
                lo_t, req.ids[lo_t:lo_t + n_t], accepted=None,
                dirty=[(lo_t + j) in req.dirty for j in range(n_t)],
                eligible=[(lo_t + j) >= req.origin for j in range(n_t)],
                initialized=[(lo_t + j) in req.initialized for j in range(n_t)],
                role="head")}
            succ_t = lo_t + B
            if succ_t in req.opened and succ_t < req.end:
                n_t2 = min(B, req.end - succ_t)
                block_tape["tail"] = tape.capture(
                    succ_t, req.ids[succ_t:succ_t + n_t2], accepted=None,
                    dirty=[(succ_t + j) in req.dirty for j in range(n_t2)],
                    eligible=[(succ_t + j) >= req.origin for j in range(n_t2)],
                    initialized=[(succ_t + j) in req.initialized for j in range(n_t2)],
                    role="tail")
            scans, group = scan_menu(req, menu, special)
            emit(out, "decision", path="uniform", index=task["index"], decision=d,
                 menu=menu, menu_why="uniform_post", q64_admitted=64 in menu,
                 block_tape=block_tape, tape_source=tape_source,
                 shared_physical_calls=[group],
                 gate=gate, state=post, scan=scans, mother=m, offer=q)
            if m.get("error"):
                break
            d += 1
        n = _non_special(req.tokens, special)
        gen_len = min(CAP, req.end - req.origin)
        return dict(decisions=d, N=n, F=len(req.records),
                    Q=sum(e["q"] for e in req.records),
                    eos=bool(req.tokens) and req.tokens[-1] == eos,
                    tokens=len(req.tokens),
                    gen_len=(CAP if req.done and req.eos_stop is None else len(req.tokens)),
                    output_sha256=sha256(bytes(str(req.tokens), "utf-8")).hexdigest(),
                    score=score(tok.decode(req.tokens, skip_special_tokens=True), task),
                    wall_s=time.perf_counter() - t0, output_ids=list(req.tokens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=("A2", "A3"))
    ap.add_argument("mother", choices=("native", "uniform", "flow2"))
    ap.add_argument("--tasks", default="0-89")
    ap.add_argument("--checkpoint", type=Path, default=Path("/gs/models/LLaDA2.1-mini"))
    ap.add_argument("--samples", type=Path, default=Path("/gs/code/samples.json"))
    ap.add_argument("--cohort", choices=("frozen90", "extension90"), default="frozen90")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reference", type=Path, default=Path("/dev/shm/llada-refs/llada21"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--link-test", action="store_true")
    a = ap.parse_args()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if (socket.gethostname().split(".")[0] != "n1" or uuid != UUID[a.lane]
            or torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0)):
        raise SystemExit(f"refusing: host={socket.gethostname()} uuid={uuid}")
    indices = []
    for part in a.tasks.split(","):
        lo, sep, hi = part.partition("-")
        indices.extend(range(int(lo), int(hi if sep else lo) + 1))
    tasks = response_extension.load_tasks(a.samples, a.cohort)
    if not indices or len(indices) != len(set(indices)) or not set(indices) <= tasks.keys():
        ap.error("--tasks must select unique indices from the registered cohort")
    sample_sha = response_extension.file_sha(a.samples)
    handle = load_handle(a.checkpoint)
    _, tape_version = load_tape(handle["mask_id"])
    tape_source = "block_tape"
    a.out.mkdir(parents=True, exist_ok=True)
    for i in indices:
        task = tasks[i]
        ref = (json.loads((a.reference / f"{i:02d}-native32.json").read_bytes())["prompt_ids"]
               if a.cohort == "frozen90" else None)
        prompt = canonical_prompt(handle["tok"], task, ref)
        f = a.out / f"{i:02d}.jsonl"
        if a.resume and f.is_file():
            with f.open() as existing:
                header = json.loads(next(existing))
                last = next(existing)
                for last in existing:
                    pass
            terminal = json.loads(last)
            if (header.get("samples_sha256") != sample_sha or header["index"] != i
                    or header["path"] != a.mother or terminal["kind"] != "end"
                    or terminal["done"] is not True):
                raise RuntimeError(f"Refusing to resume unverified path: {f}")
            continue
        partial = f.with_suffix(".jsonl.partial")
        with partial.open("w") as fh:
            emit(fh, "start", path=a.mother, index=i, task_id=task["task_id"],
                 dataset=task["dataset"], seed=task["seed"], cap=CAP,
                 prompt_rows=len(prompt), base_arms=list(BASE_ARMS),
                 mask_id=handle["mask_id"],
                 tape_source=tape_source, tape_version=tape_version,
                 link_test=bool(a.link_test),
                 **({"samples_sha256": sample_sha} if a.cohort == "extension90" else {}),
                 **({"gate_policy": "full_pre_head_v1"} if a.mother == "uniform" else {}),
                 input_sha256=sha256(bytes(str(prompt), "utf-8")).hexdigest())
            t0 = time.perf_counter()
            if a.mother == "flow2":
                # Lorentz owns the W2 source bridge and billing in this module.
                try:
                    from . import llada_flow_mother as flow
                except ImportError as exc:
                    raise SystemExit(f"flow2 mother not installed: {exc}")
                r = flow.run_task(handle=handle, task=task, prompt=prompt,
                                  emit=lambda kind, **d: emit(fh, kind, **d), cap=CAP)
            else:
                r = (run_native if a.mother == "native" else run_uniform)(
                    handle, task, prompt, fh)
            emit(fh, "end", path=a.mother, index=i, done=True, link_test=bool(a.link_test),
                 **({"output_ids": r["output_ids"]} if a.cohort == "extension90" else {}),
                 **{k: r[k] for k in ("decisions", "N", "F", "Q", "eos", "tokens",
                                      "gen_len", "output_sha256", "score", "wall_s")})
            fh.flush()
            os.fsync(fh.fileno())
        if a.cohort == "extension90":
            os.link(partial, f)
            partial.unlink()
        else:
            os.replace(partial, f)
        print(json.dumps(dict(pid=os.getpid(), path=a.mother, index=i, N=r["N"],
                              F=r["F"], Q=r["Q"], eos=r["eos"], gen_len=r["gen_len"],
                              correct=r["score"].get("correct"),
                              decisions=r["decisions"], wall_s=round(r["wall_s"], 1),
                              file=str(f))), flush=True)


if __name__ == "__main__":
    main()
