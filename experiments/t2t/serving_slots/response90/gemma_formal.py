"""Formal Gemma response90 sampler: three real mothers, one candidate decision.

Native B and original FlowBlock W2 are never replaced by the V1 B executor.
They pause only at settled states.  Candidates inherit the actual encoder KV,
canvas, SC, acceptance/dirty state and RNG, execute one logical budget decision
(including compulsory new-epoch rebuild chunks), and are then discarded.
"""
import ast
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import traceback
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bdlm_serving.evaluation import scoring
from bdlm_serving.evaluation.response_extension import load_tasks
from bdlm_serving.methods.t2t.budget_family import Law
from bdlm_serving.runtime import diffusiongemma_wave as wave
from experiments.t2t.serving_slots.gemma_budget_family import FamilyRows
from experiments.t2t.serving_slots.gemma_flow_w2_step import accepted_eos_in_head
from experiments.t2t.serving_slots.gemma_fixed_dual import B, FULL, Canvas
from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV
from experiments.t2t.serving_slots.shared_gemma_worker import load
from .gemma_response import (
    OFFERS, Coordinator, ResponseRequest, arm_detail, capture_rows,
    observed_signal, request_digest, state_equal,
)
from .online import random_offer
from .block_tape import BlockTape


PATHS = ("native", "flow_w2", "uniform")
CAP = 1024
BASE = Path("/data1/project_data/gx-erqw-20261123")
CKPT = BASE/"models/diffusiongemma-cd40195"
SAMPLES = BASE/"runtime/t2t-native-1125/prefix90/samples.json"
NATIVE_ROOT = BASE/"runtime/t2t-native-1125"
WAVE_SHA = "d4179d8566fba62cf8f2a0b9891a497f05e8327f1145afc5a75da30f29e293e6"
GPUS = {0: "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb",
        4: "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"}
COUNTERS = ("decoder_f", "encoder_f", "decoder_q", "encoder_q", "m2t", "t2t")


def canonical(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def non_special(ids, special):
    return sum(t not in special for t in ids)


def delivered_delta(mother, branch, special):
    n = len(mother.tokens)
    if branch.tokens[:n] != mother.tokens or special is None:
        raise ValueError("missing special IDs or changed committed prefix")
    return non_special(branch.tokens[n:], special)


def bill(events, special=None):
    out = {k: 0 for k in COUNTERS}
    for e in events:
        out["decoder_f"] += int(e.get("decoder_F", 0))
        out["encoder_f"] += int(e.get("encoder_F", 0))
        out["decoder_q"] += int(e.get("decoder_Q", 0))
        out["encoder_q"] += int(e.get("encoder_Q", 0))
        out["m2t"] += sum(len(p.get("admitted", [])) for p in e.get("parts", []))
        out["t2t"] += sum(len(p.get("edited", [])) for p in e.get("parts", []))
    return out


def meter_bill(events):
    return dict(decoder_f=sum(tag == "decoder" for tag, _ in events),
                encoder_f=max(0, sum(tag == "encoder" for tag, _ in events)-1),
                decoder_q=sum(q for tag, q in events if tag == "decoder"),
                encoder_q=sum(q for i, (tag, q) in enumerate(events) if i and tag == "encoder"),
                m2t=0, t2t=0)


def increment_bill(events):
    return dict(decoder_f=sum(tag == "decoder" for tag, _ in events),
                encoder_f=sum(tag == "encoder" for tag, _ in events),
                decoder_q=sum(q for tag, q in events if tag == "decoder"),
                encoder_q=sum(q for tag, q in events if tag == "encoder"),
                m2t=0, t2t=0)


class Meter:
    """Batch-one mother work only; candidate calls are explicitly excluded."""
    def __init__(self, model):
        self.model, self.events, self.enabled = model, [], True

    def __enter__(self):
        def hook(phase):
            def record(module, args, kwargs):
                if self.enabled:
                    key = "input_ids" if phase == "encoder" else "decoder_input_ids"
                    self.events.append((phase, kwargs[key].shape[1]))
            return record
        self.decoder = self.model.model.decoder.register_forward_pre_hook(
            hook("decoder"), with_kwargs=True)
        self.encoder = self.model.model.encoder.register_forward_pre_hook(
            hook("encoder"), with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.decoder.remove()
        self.encoder.remove()


class PathWriter:
    def __init__(self, root, task, path, identity, mask_id):
        self.dir = Path(root)/"paths"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tape = BlockTape(mask_id)
        self.name = f"task-{task['index']:03d}-{path}.jsonl"
        self.partial = self.dir/(self.name+".partial")
        self.final = self.dir/self.name
        self.stream = self.partial.open("wb")
        self.decisions = 0
        self.mother_total = {k: 0 for k in COUNTERS}
        self.write("header", dict(
            schema="response90-gemma-path-v1", task=dict(
                index=task["index"], task_id=task["task_id"], dataset=task["dataset"],
                seed=task["seed"]), path=path, cap=CAP, identity=identity,
            mask_id=self.tape.mask_id, mask_id_source="tokenizer_mask_token",
            generator_initialization="random_vocab"))

    def write(self, kind, data):
        self.stream.write(canonical(dict(kind=kind, **data)).encode()+b"\n")
        self.stream.flush()

    def decision(self, data):
        self.decisions += 1
        for k in COUNTERS:
            self.mother_total[k] += data["mother_bill"][k]
        self.write("decision", dict(index=self.decisions-1, **data))

    def terminal(self, data):
        self.write("terminal", data)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        os.replace(self.partial, self.final)

    def fail(self, exc):
        if not self.stream.closed:
            self.stream.close()
        self.partial.rename(self.dir/(self.name+".error"))
        (self.dir/(self.name+".error.json")).write_text(canonical(dict(
            status="failed", error=repr(exc), decisions=self.decisions))+"\n")


def canvas_data(c, *, sc=None, age=None, dirty=None, ordinal=None):
    accepted = c.sampler.accepted_token_mask if hasattr(c, "sampler") else c["sampler"].accepted_token_mask
    ids = c.ids if hasattr(c, "ids") else c["ids"]
    sc = c.sc if hasattr(c, "sc") else c["sc"]
    return dict(ordinal=c.ordinal if hasattr(c, "ordinal") else c["ordinal"],
                ids=ids.detach().clone(), accepted=accepted.detach().clone(), sc=sc,
                age=c.age if age is None else age,
                dirty=set(c.debt if dirty is None else dirty),
                previous=getattr(c, "previous", None))


def install_canvas(req, c, rng_cpu, rng_cuda):
    weight = req.model.model.decoder.embed_tokens.weight
    ordinal = int(c["ordinal"])
    ids = c["ids"].detach().clone()
    accepted = c["accepted"].detach().clone()
    sc = c["sc"]
    if ids.ndim == 1:
        ids = ids[None, :]
    if accepted.ndim == 1:
        accepted = accepted[None, :]
    if sc is not None and sc.ndim == 2:
        sc = sc[None, :, :]
    sampler = SelectedRowSampler(cap=B, vocab_size=weight.shape[0], seed=req.seed+ordinal,
                                 device=weight.device, embedding_dtype=weight.dtype)
    sampler.ids = ids
    sampler.accepted = accepted
    sampler.age = int(c["age"])
    sampler.sample_q = B*sampler.age
    sampler.close_calls = 0
    sampler._sealed = {}
    sampler.phase = "sample"
    sampler.sc = {}
    if c["sc"] is not None:
        for i in range(B):
            sampler.sc[i] = sc[0, i].detach().clone()
    sampler.rng.set_state(rng_cuda if sampler.rng.device.type == "cuda" else rng_cpu)
    rows = FamilyRows(SelectedRowSampler.steps, seed=req.seed, ordinal=ordinal, law=Law(1, 4))
    rows.accepted = frozenset(i for i in range(B) if accepted[0, i])
    rows.initialized = FULL if c["sc"] is not None else frozenset()
    rows.dirty = frozenset(c["dirty"])
    rows.age = sampler.age
    rows.tick = sampler.age
    rows._stamps = [sampler.age]*B
    return Canvas(ordinal=ordinal, rows=rows, sampler=sampler)


def adopt(template, snapshot):
    """D2D copy of the real settled state into an independent V1 candidate."""
    req = deepcopy(template, {id(template.model): template.model})
    req.cache = deepcopy(snapshot["cache"])
    req.ids = snapshot["ids"].detach().clone()
    req.mask = snapshot["mask"].detach().clone()
    req.origin = snapshot["prompt_len"]
    req.ordinal = snapshot["ordinal"]
    req.max_new_tokens = CAP
    req.tokens = list(snapshot["tokens"])
    req.tick = snapshot["step"]
    req.cursor = 0
    req.status = "ready"
    req.lane = None
    req.bank = WaveKV(B)
    req.rebuild = bool(snapshot["rebuild"])
    req.fixed_q = 256
    req.request_rng = None
    req._response_batch = None
    req._response_last_signal = None
    req.stop_observer = None
    req.fullstop = False
    req.stop_at_single_b_only = req.stop_at_single_2b = req.full_head_at_b = False
    head = install_canvas(req, snapshot["head"], snapshot["rng_cpu"], snapshot["rng_cuda"])
    req.rows, req.sampler = head.rows, head.sampler
    req.tail = None if snapshot.get("tail") is None else install_canvas(
        req, snapshot["tail"], snapshot["rng_cpu"], snapshot["rng_cuda"])
    return req


def block_state(c, live):
    rows, s = c.rows, c.sampler
    paid = rows.initialized & live
    dirty = rows.dirty & paid
    return dict(valid=B, M=B-len(rows.accepted), U=B-len(paid),
                D=len(dirty), H=len(paid-dirty), ordinal=c.ordinal, age=s.age,
                cold_write_debt_hex=format(sum(1 << i for i in rows.dirty-paid), "x"))


def response_state(req, open_legal, special=None):
    bank = req.bank
    origin = req.origin+B*req.ordinal
    live = {p-origin for p in bank.live} if bank is not None and bank.live else set()
    h = SimpleNamespace(ordinal=req.ordinal, rows=req.rows, sampler=req.sampler)
    head = block_state(h, live)
    head["rebuild"] = bool(req.rebuild)
    head["start"] = origin
    tail = None
    if req.tail is not None:
        tail_origin = origin+B
        tail_live = {p-tail_origin for p in bank.live} if bank is not None and bank.live else set()
        tail = block_state(req.tail, tail_live)
        tail["rebuild"] = False
        tail["start"] = tail_origin
    fingerprint = dict(
        ids=request_digest(req, kv=False), sc_sha=hashlib.sha256(b"".join(
            req.sampler.sc[i].detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
            for i in sorted(req.sampler.sc))).hexdigest(),
        bank_live=sorted(bank.live) if bank is not None else [],
        cache_length=req.cache.get_seq_length(), rng=req.sampler.rng.get_state().numpy().tobytes().hex(),
        tokens=sha(req.tokens))
    return dict(
        terminal=req.status != "ready", settled=True, head=head, tail=tail,
        open_legal=open_legal, tail_usable=req.tail is not None and req._no_accepted_eos(h),
        epoch=req.ordinal, cache_epoch=req.cache.get_seq_length(),
        irrevocable_non_special=len(req.tokens) if special is None else non_special(req.tokens, special),
        fingerprint=sha(fingerprint))


def raw_to_snapshot(raw, open_legal, step):
    return dict(raw, open_legal=open_legal, step=step)


def run_candidate_decision(mother, q, meter, state, special):
    """Run exactly one logical decision on an independent request clone."""
    branch = deepcopy(mother, {id(mother.model): mother.model})
    fork_state = response_state(branch, state["open_legal"], special)
    if fork_state["fingerprint"] != state["fingerprint"]:
        raise RuntimeError("post-step candidate fingerprint differs from mother")
    branch.fixed_q = q
    events, details, physical = [], [], []
    meter.enabled = False
    try:
        rounds = 0
        while True:
            coord = Coordinator(mother.model, 1)
            branch._response_batch = coord
            before = capture_rows(branch)
            tokens_before = len(branch.tokens)
            result = {}
            def work():
                result["event"] = branch.step(q)
            thread = threading.Thread(target=work)
            thread.start()
            try:
                receipts = coord.execute()
            finally:
                thread.join(timeout=30)
            physical.extend(receipts)
            if "event" not in result:
                raise RuntimeError("missing candidate event")
            event = result["event"]
            events.append(event)
            details.append(arm_detail(branch, before, event, tokens_before))
            rounds += 1
            if event.get("rebuild_remaining", 0) == 0 or q >= B:
                break
            if rounds > 8:
                raise RuntimeError("new-epoch rebuild did not settle")
        torch.cuda.synchronize(mother.model.device)
    finally:
        branch._response_batch = None
    return dict(
        q=q, status="discarded_after_one_decision", events=events, details=details,
        work=bill(events), physical_calls=physical,
        final_status=branch.status, dN=delivered_delta(mother, branch, special), no_suffix=True)


def scan_serial(mother, state, meter, special=None):
    offers = (*OFFERS[:4],) + ((512,) if state["open_legal"] is True or state["tail_usable"] else ())
    before = deepcopy(mother, {id(mother.model): mother.model})
    arms = {}
    meter.enabled = False
    try:
        for q in offers:
            arms[str(q)] = run_candidate_decision(mother, q, meter, state, special)
        if not state_equal(mother, before):
            raise RuntimeError("candidate execution mutated mother state")
    finally:
        meter.enabled = True
    shared = []
    for arm in arms.values():
        for call in arm["physical_calls"]:
            call["group_id"] = len(shared)
            call["lane_used_rows"] = call["widths"][0]
            shared.append(call)
    return dict(state=state, offers=list(offers), arms=arms, mother_unchanged=True,
                shared_physical_calls=shared)


def capture_tape(req, tape):
    origin = req.origin+B*req.ordinal
    live = {p-origin for p in req.bank.live} if req.bank is not None and req.bank.live else set()
    accepted = [bool(x) for x in req.sampler.accepted[0].tolist()]
    dirty = [i in req.rows.dirty and i in req.rows.initialized and i in live for i in range(B)]
    eligible = [True]*B
    initialized = [i in req.rows.initialized and i in live for i in range(B)]
    head = tape.capture(origin, req.sampler.ids[0].tolist(), accepted, dirty, eligible,
                        role="head", initialized=initialized)
    result = {"head": head}
    if req.tail is not None:
        tail_origin = origin+B
        tail_live = {p-tail_origin for p in req.bank.live} if req.bank.live else set()
        tail_accepted = [bool(x) for x in req.tail.sampler.accepted[0].tolist()]
        tail_init = [i in req.tail.rows.initialized and i in tail_live for i in range(B)]
        result["tail"] = tape.capture(
            tail_origin, req.tail.sampler.ids[0].tolist(), tail_accepted,
            [i in req.tail.rows.dirty and tail_init[i] for i in range(B)],
            [True]*B, role="tail", initialized=tail_init)
    return result


def scan(mother, state, meter, special=None):
    from .gemma_batched_step import scan_batched
    return scan_batched(mother, state, meter, special)


def make_template(handle, task, data):
    return ResponseRequest(handle.model, data, q=256, seed=task["seed"], cap=CAP)


def native_snapshot(kwargs, before, result, prompt_len, eos_ids):
    initial = result is None
    sampler = kwargs["sampler"]
    accepted = (torch.zeros_like(kwargs["current_canvas"], dtype=torch.bool) if initial
                else sampler.accepted_token_mask.detach().clone())
    before_accepted, old_ids = before.get("accepted"), before.get("ids")
    now = accepted[0]
    eligible = torch.ones_like(now) if before_accepted is None else ~before_accepted[0]
    new = now & eligible
    strict = ((now & before_accepted[0] & (old_ids[0] != result[0][0]))
              if not initial and before_accepted is not None else torch.zeros_like(now))
    dirty = (new | strict).nonzero().flatten().tolist() if not initial else []
    ratio = None if initial else int(new.sum())/max(int(eligible.sum()), 1)
    input_ids = kwargs["input_ids"]
    origin = input_ids.shape[1]
    ordinal = (origin-prompt_len)//B
    c = dict(ordinal=ordinal, ids=(kwargs["current_canvas"] if initial else result[0]).detach().clone(),
             accepted=accepted, sc=kwargs["self_conditioning_logits"] if initial else result[2],
             age=0 if initial else SelectedRowSampler.steps-before["cur_step"]+1,
             dirty=dirty, previous=before_accepted, ratio=ratio)
    accepted_eos = bool(not initial and
                        (accepted[0] & torch.isin(result[1][0], torch.tensor(eos_ids, device=input_ids.device))).any())
    open_legal = False if initial else bool(
        c["ratio"] is not None and c["ratio"] >= .8 and ordinal+1 < CAP//B and not accepted_eos)
    return dict(cache=kwargs["past_key_values"], ids=input_ids.detach().clone(),
                mask=kwargs.get("attention_mask", torch.ones_like(input_ids, dtype=torch.bool)),
                prompt_len=prompt_len, tokens=input_ids[0, prompt_len:origin].tolist(),
                ordinal=ordinal, head=c, tail=None, rebuild=False, open_legal=open_legal,
                rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(input_ids.device))


def wave_snapshot(raw, prompt_len, cap, changed):
    active, prefix, mask = raw["active"], raw["prefix"], raw["mask"]
    def one(s):
        return dict(ordinal=s.ordinal, ids=s.ids, accepted=s.previous if s.previous is not None
                    else torch.zeros_like(s.ids, dtype=torch.bool), sc=s.sc, age=s.age,
                    dirty=changed.get(id(s.sampler), ()), previous=s.previous, ratio=s.ratio)
    h = one(active[0])
    tail = one(active[1]) if len(active) > 1 else None
    ordinal = (prefix.shape[1]-prompt_len)//B
    eos_ids = set(raw["eos"].reshape(-1).tolist())
    open_legal = bool(raw["may_open"] and len(active) < 2
                      and not accepted_eos_in_head(active[0], eos_ids))
    return dict(cache=raw["cache"], ids=prefix.detach().clone(), mask=mask.detach().clone(),
                prompt_len=prompt_len, tokens=prefix[0, prompt_len:].tolist(), ordinal=ordinal,
                head=h, tail=tail, rebuild=h["sc"] is None and ordinal > 0,
                open_legal=open_legal, rng_cpu=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state(prefix.device))


def snapshot_step(raw, prompt_len):
    return raw["step"] if isinstance(raw, dict) else raw


class NativeMother:
    def __init__(self, handle, task, data, template, meter, writer, special):
        self.handle, self.task, self.data = handle, task, data
        self.model = handle.model
        self.template, self.meter, self.writer, self.special = template, meter, writer, special
        self.prompt_len = data["input_ids"].shape[1]
        eos = handle.model.generation_config.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos or ())
        self.first = True
        self.original = self.model._denoising_step
        self.pending_promotion = False
        self.pending_bill = None
        self.edits = {"m2t": 0, "t2t": 0}
        self.meter_mark = 0

    def anchor(self, kwargs, result, before, work):
        # The encoder update between canvases belongs to the promoted head.
        measured = increment_bill(self.meter.events[self.meter_mark:])
        self.meter_mark = len(self.meter.events)
        measured.update(m2t=work["m2t"], t2t=work["t2t"])
        raw = native_snapshot(kwargs, before, result, self.prompt_len, self.eos_ids)
        raw["step"] = self.writer.decisions
        view = adopt(self.template, raw)
        state = response_state(view, raw["open_legal"], self.special)
        watch = dict(cache=deepcopy(kwargs["past_key_values"]), prefix=kwargs["input_ids"].clone(),
                     current=kwargs["current_canvas"].clone(), result=deepcopy(result))
        self.meter.enabled = False
        record = scan(view, state, self.meter, self.special)
        if (not state_equal(kwargs["past_key_values"], watch["cache"]) or
                not torch.equal(kwargs["input_ids"], watch["prefix"]) or
                not torch.equal(kwargs["current_canvas"], watch["current"]) or
                not state_equal(result, watch["result"])):
            raise RuntimeError("native mother changed during candidate scan")
        record["block_tape"] = capture_tape(view, self.writer.tape)
        self.writer.decision(dict(
            mother_offer=None,
            mother_bill=measured,
            open_reason="native_promoted_head" if result is None else "native_settled", **record))
        self.meter.enabled = True
        return raw

    @staticmethod
    def work(kwargs, before, result):
        after = kwargs["sampler"].accepted_token_mask
        old = before["accepted"]
        if old is None:
            new, strict = after, torch.zeros_like(after)
        else:
            new = after & ~old
            strict = after & old & (before["ids"][0] != result[0][0])
        return dict(decoder_f=1, encoder_f=0, decoder_q=B, encoder_q=0,
                    m2t=int(new.sum().item()), t2t=int(strict.sum().item()))

    def run(self):
        def wrapped(**kwargs):
            if self.first:
                self.first = False
                self.meter_mark = len(self.meter.events)  # prompt prefill is not a decision
            if self.pending_promotion:
                self.pending_promotion = False
                before = dict(accepted=torch.zeros_like(kwargs["current_canvas"], dtype=torch.bool),
                              ids=kwargs["current_canvas"].clone(), cur_step=kwargs.get("cur_step"))
                self.anchor(kwargs, None, before, self.pending_bill)
            before = dict(accepted=getattr(kwargs["sampler"], "accepted_token_mask", None),
                          ids=kwargs["current_canvas"].clone(), cur_step=kwargs.get("cur_step"))
            if before["accepted"] is not None:
                before["accepted"] = before["accepted"].clone()
            result = self.original(**kwargs)
            work = self.work(kwargs, before, result)
            for k in self.edits:
                self.edits[k] += work[k]
            if not bool(result[3].any()):
                self.anchor(kwargs, result, before, work)
            else:
                self.pending_promotion = True
                self.pending_bill = work
            return result
        self.meter.enabled = True
        with patch.object(self.model, "_denoising_step", wrapped):
            out = self.model.generate(**self.data, max_new_tokens=CAP)
        suffix = out.sequences[0, self.prompt_len:].tolist()
        return suffix, self.meter.events


def settled_wave(model, data, plan):
    src = Path(wave.__file__)
    text = src.read_bytes()
    if hashlib.sha256(text).hexdigest() != WAVE_SHA:
        raise RuntimeError("Wave source drift")
    fn, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "generate"]
    outer, = [n for n in fn.body if isinstance(n, ast.While)]
    fields = ("active", "cache", "prefix", "mask", "may_open", "open_next", "trace", "cap", "plen", "eos")
    expr = "yield ('settled', dict(" + ",".join(f"{k}=locals().get('{k}', None)" for k in fields) + "))"
    outer.body.insert(0, ast.parse(expr).body[0])
    fn.name = "_response_settled"
    ns = dict(vars(wave))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(src), "exec"), ns)
    return ns[fn.name](model, data, "flow_w2", plan)


def run_wave_mother(handle, task, data, template, meter, writer, special):
    plan = dict(cap=CAP, block_size=B, flowblock_spawn_threshold=.8)
    body = settled_wave(handle.model, data, plan)
    prompt_len = data["input_ids"].shape[1]
    step = 0
    original = handle.model._denoising_step
    totals = {"m2t": 0, "t2t": 0}
    while True:
        meter.enabled = True
        mark = len(meter.events)
        changes = {}
        edits = {"m2t": 0, "t2t": 0}

        def observe(**kwargs):
            sampler = kwargs["sampler"]
            old = getattr(sampler, "accepted_token_mask", None)
            old = old.clone() if old is not None else None
            ids = kwargs["current_canvas"].clone()
            result = original(**kwargs)
            now = sampler.accepted_token_mask
            if old is None:
                old = torch.zeros_like(now)
            new, edited = (now & ~old)[0], (now & old & (ids != result[0]))[0]
            changes[id(sampler)] = (new | edited).nonzero().flatten().tolist()
            edits["m2t"] += int(new.sum())
            edits["t2t"] += int(edited.sum())
            return result

        try:
            with patch.object(handle.model, "_denoising_step", observe):
                _, raw = next(body)
        except StopIteration as end:
            ids, trace = end.value
            for k in totals:
                totals[k] += edits[k]
            total_bill = meter_bill(meter.events)
            total_bill.update(totals)
            return ids, trace, meter.events, total_bill
        for k in totals:
            totals[k] += edits[k]
        meter.enabled = False
        if step == 0:
            # The initial yield is prefill, not a protocol anchor.
            step += 1
            continue
        cache_before = deepcopy(raw["cache"])
        prefix_before = raw["prefix"].clone()
        active_before = [(s.ids.clone(), s.sc.clone() if s.sc is not None else None,
                          s.previous.clone() if s.previous is not None else None) for s in raw["active"]]
        snapshot = wave_snapshot(raw, prompt_len, CAP, changes)
        snapshot["step"] = len(raw["trace"])
        view = adopt(template, snapshot)
        state = response_state(view, snapshot["open_legal"], special)
        record = scan(view, state, meter, special)
        if (not state_equal(raw["cache"], cache_before) or not torch.equal(raw["prefix"], prefix_before) or
                any(not torch.equal(s.ids, old[0]) or
                    (s.sc is None) != (old[1] is None) or
                    (s.sc is not None and not torch.equal(s.sc, old[1])) or
                    (s.previous is None) != (old[2] is None) or
                    (s.previous is not None and not torch.equal(s.previous, old[2]))
                    for s, old in zip(raw["active"], active_before))):
            raise RuntimeError("original W2 mother changed during candidate scan")
        record["block_tape"] = capture_tape(view, writer.tape)
        writer.decision(dict(
            mother_offer=None,
            mother_bill=dict(increment_bill(meter.events[mark:]), **edits),
            open_reason="original_w2_settled", **record))
        step += 1


def uniform_gate(req, signal):
    head = SimpleNamespace(ordinal=req.ordinal, rows=req.rows, sampler=req.sampler)
    room = req.ordinal+1 < req.max_new_tokens//B
    safe = req._no_accepted_eos(head)
    return (bool(signal and signal["ratio"] >= .8 and room and safe),
            dict(signal=signal, no_accepted_eos=safe, room_for_successor=room))


def run_uniform_mother(handle, task, data, template, meter, writer, special):
    req = template
    step = 0
    total = {k: 0 for k in COUNTERS}
    while req.status == "ready":
        q = random_offer(B, task["seed"], step)
        before = capture_rows(req)
        before_ordinal = req.ordinal
        events = []
        while True:
            event = req.step(q)
            events.append(event)
            if event.get("rebuild_remaining", 0) == 0 or q >= B:
                break
        before_mask = ~before[before_ordinal][1][0].bool()
        req._response_last_signal = observed_signal(req, before_mask, events[-1], before_ordinal)
        paid = bill(events)
        for k in total:
            total[k] += paid[k]
        step += 1
        if req.status != "ready":
            break
        open_legal, evidence = uniform_gate(req, req._response_last_signal)
        state = response_state(req, open_legal, special)
        record = scan(req, state, meter, special)
        record["block_tape"] = capture_tape(req, writer.tape)
        writer.decision(dict(
            mother_offer=q, mother_bill=paid, open_reason="uniform_non2b",
            gate_evidence=evidence,
            **record))
    ids = list(req.tokens)
    return ids, meter.events, total


def terminal_record(handle, task, path, ids, events, special, total_bill):
    eos = handle.model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    reason = "eos" if any(t in eos_ids for t in ids) else "cap"
    text = handle.processor.tokenizer.decode(ids, skip_special_tokens=True)
    score = scoring.score(text, task)
    return dict(path=path, terminal=True, reason=reason, final_non_special=non_special(ids, special),
                output_ids_sha256=sha(ids), score=bool(score["correct"]),
                mother_bill=total_bill, output_ids=ids, eos_token_ids=sorted(eos_ids))


class MotherMismatch(RuntimeError):
    pass


def qualify_stock(handle, task, path, data, measured_ids, measured_work):
    with torch.random.fork_rng(devices=[handle.model.device]):
        torch.manual_seed(task["seed"])
        with Meter(handle.model) as reference:
            if path == "native":
                output = handle.model.generate(**data, max_new_tokens=CAP)
                ids = output.sequences[0, data["input_ids"].shape[1]:].tolist()
            else:
                ids, _ = wave.generate(handle.model, data, "flow_w2", dict(
                    cap=CAP, block_size=B, flowblock_spawn_threshold=.8))
    src = meter_bill(reference.events)
    keys = ("decoder_f", "encoder_f", "decoder_q", "encoder_q")
    if ids != measured_ids or any(src[k] != measured_work[k] for k in keys):
        raise MotherMismatch(f"stock {path} mismatch: {sha(ids)} vs {sha(measured_ids)}; "
                             f"physical F/Q: {[(k, src[k], measured_work[k]) for k in keys]}")
    return dict(match=True, seed=task["seed"], output_ids_sha256=sha(ids),
                extra_reference_work={k: src[k] for k in keys})


@torch.inference_mode()
def run_path(handle, task, path, out, identity):
    t0 = time.perf_counter()
    data = handle.processor.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(handle.device)
    mask_id = handle.processor.tokenizer.mask_token_id
    if type(mask_id) is not int or mask_id < 0:
        raise RuntimeError("Gemma mask token is unresolved")
    writer = PathWriter(out, task, path, identity, mask_id)
    template = make_template(handle, task, data)
    meter = Meter(handle.model)
    try:
        with meter:
            # Match frozen native and wave runners: independent of path order,
            # worker start time, and random draws made while building a template.
            torch.manual_seed(task["seed"])
            if path == "native":
                mother = NativeMother(handle, task, data, template, meter, writer, handle.special_ids)
                ids, events = mother.run()
            elif path == "flow_w2":
                ids, trace, events, wave_total = run_wave_mother(
                    handle, task, data, template, meter, writer, handle.special_ids)
            elif path == "uniform":
                ids, events, uniform_total = run_uniform_mother(
                    handle, task, data, template, meter, writer, handle.special_ids)
            else:
                raise ValueError(path)
            if path == "native":
                # Includes the terminal tick, which has no following decision.
                total_bill = meter_bill(events)
                total_bill.update(mother.edits)
            else:
                total_bill = wave_total if path == "flow_w2" else uniform_total
            record = terminal_record(handle, task, path, ids, events, handle.special_ids, total_bill)
            record["decisions"] = writer.decisions
            if (task["index"] == 0 or task["index"] in identity.get("stock_check_tasks", ())) and path in ("native", "flow_w2"):
                meter.enabled = False
                record["stock_replay"] = qualify_stock(handle, task, path, data, ids, total_bill)
            if identity.get("cohort") == "extension90":
                record["wall_s"] = time.perf_counter() - t0
            writer.terminal(record)
            return record
    except BaseException as exc:
        writer.fail(exc)
        raise


def run(args):
    tasks = load_tasks(args.samples, args.cohort)
    selected = list(tasks.values()) if args.task is None else [tasks[i] for i in args.task]
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid).lower().removeprefix("gpu-") != GPUS[args.gpu].lower().removeprefix("gpu-"):
        raise RuntimeError("wrong physical GPU")
    identity = dict(
        hostname=socket.gethostname(), pid=os.getpid(), gpu=args.gpu, gpu_uuid=GPUS[args.gpu],
        torch=torch.__version__, cap=CAP, paths=list(args.paths), worker=args.worker,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        backend_sha256=hashlib.sha256(Path(__file__).with_name("gemma_response.py").read_bytes()).hexdigest(),
        samples_sha256=hashlib.sha256(args.samples.read_bytes()).hexdigest(),
        checkpoint_manifest_sha256=hashlib.sha256(Path("benchmarks/checkpoints/diffusiongemma.json").read_bytes()).hexdigest(),
        checkpoint=str(CKPT), model="diffusiongemma")
    if args.cohort == "extension90":
        identity.update(cohort=args.cohort, stock_check_tasks=[90, 120])
    handle = load(CKPT)
    manifest = dict(identity=identity, tasks=[dict(
        index=t["index"], task_id=t["task_id"], dataset=t["dataset"], seed=t["seed"]) for t in selected],
        paths=list(args.paths), cap=CAP, complete=False)
    (args.out/"manifest.json").write_text(canonical(manifest)+"\n")
    if args.ready:
        args.ready.write_text(canonical(dict(
            identity=identity, tasks=len(selected), paths=list(args.paths)))+"\n")
    if args.go:
        while not args.go.exists():
            time.sleep(.2)
    failures = []
    for task in selected:
        for path in args.paths:
            final = args.out/"paths"/f"task-{task['index']:03d}-{path}.jsonl"
            if final.exists():
                continue
            try:
                run_path(handle, task, path, args.out, identity)
                print(canonical(dict(event="path_done", index=task["index"], path=path)), flush=True)
            except BaseException as exc:
                traceback.print_exc()
                failures.append(dict(index=task["index"], path=path, error=repr(exc)))
                print(canonical(dict(event="path_failed", **failures[-1])), flush=True)
                if isinstance(exc, MotherMismatch):
                    manifest.update(complete=False, failures=failures)
                    (args.out/"manifest.json").write_text(canonical(manifest)+"\n")
                    raise
            gc.collect()
            torch.cuda.empty_cache()
    manifest.update(complete=not failures, failures=failures,
                    finished_at=time.time(), decisions_root=str(args.out/"paths"))
    (args.out/"manifest.json").write_text(canonical(manifest)+"\n")
    if failures:
        raise RuntimeError(f"{len(failures)} path(s) failed; see manifest")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    p.add_argument("--task", type=int, action="append")
    p.add_argument("--samples", type=Path, default=SAMPLES)
    p.add_argument("--cohort", choices=("frozen90", "extension90"), default="frozen90")
    p.add_argument("--paths", default="native,flow_w2,uniform")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", default="gemma-formal")
    p.add_argument("--ready", type=Path)
    p.add_argument("--go", type=Path)
    a = p.parse_args()
    a.paths = tuple(a.paths.split(","))
    if any(x not in PATHS for x in a.paths):
        p.error("unregistered path")
    run(a)
