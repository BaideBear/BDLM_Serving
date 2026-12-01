"""H0 qualification of packed Gemma Q-forks from one immutable request state.

This adapter keeps the frozen CombinedRequest planner.  At Q < 2B a resident
successor is parked: it is neither projected nor sampled and keeps its debt.
Q=2B resumes it.  This file does not invent a FlowBlock signal for sparse rows.
"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import faulthandler
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.t2t.serving_slots.gemma_fixed_dual import AblationRequest, B, Canvas, FULL
from experiments.t2t.serving_slots.gemma_fullstop import FullHeadStop, HeadTick
from experiments.t2t.serving_slots.gemma_strict_rows import RowPlan
from experiments.t2t.serving_slots.gemma_verified_eos import verified_end
from experiments.t2t.serving_slots.gemma_wave_kv import wave_attention
from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import CombinedRequest, close_call
from experiments.t2t.serving_slots.ordered_p.gemma_stock_open_parent_experts import mixed_experts
from experiments.t2t.serving_slots.packed_decode import projection_audit
from experiments.t2t.serving_slots.packed_gemma import gemma_forward
from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.unified_rows import Block


OFFERS = (32, 64, 128, 256, 512)
H0 = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
CKPT = Path("/data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195")
SAMPLES = Path("/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json")
CONTINUATION_Q = 256
CAP = 768


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(encoded(value)).hexdigest()


def progress(out, event, **fields):
    with Path(out, "progress.ndjson").open("ab") as stream:
        stream.write(encoded(dict(event=event, monotonic=time.monotonic(), **fields))+b"\n")


def _stable(value):
    if isinstance(value, torch.Tensor):
        # NumPy has no bfloat16 dtype; hash the exact physical bytes instead.
        return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return encoded(value).decode() + "\n"


def request_digest(req, *, kv=False):
    """Hash mutable request state without serializing model weights or prompts.

    Integers, RNG, tokens, all encoder cache tensors and (optionally) all bank
    KV are included.  Model modules and the transient batch coordinator are not.
    """
    h, seen = sha256(), set()

    def walk(x, path):
        if x is req.model or x is getattr(req, "_response_batch", None):
            return
        if isinstance(x, torch.Tensor):
            h.update(f"{path}:tensor:{x.dtype}:{tuple(x.shape)}\n".encode())
            if kv or not path.startswith(("req.bank.buffers", "req.sampler.sc")):
                h.update(_stable(x))
            return
        if isinstance(x, torch.Generator):
            h.update(f"{path}:generator\n".encode())
            h.update(x.get_state().cpu().numpy().tobytes())
            return
        if x is None or isinstance(x, (bool, int, float, str, bytes)):
            h.update(f"{path}:{_stable(x) if not isinstance(x, bytes) else x!r}\n".encode())
            return
        if isinstance(x, (list, tuple)):
            h.update(f"{path}:seq:{len(x)}\n".encode())
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}")
            return
        if isinstance(x, (set, frozenset)):
            h.update(f"{path}:set:{len(x)}\n".encode())
            for v in sorted(x, key=lambda z: repr(z)):
                walk(v, f"{path}/set")
            return
        if isinstance(x, dict):
            h.update(f"{path}:dict:{len(x)}\n".encode())
            for k in sorted(x, key=repr):
                walk(k, f"{path}/key")
                walk(x[k], f"{path}/{k!r}")
            return
        if id(x) in seen:
            h.update(f"{path}:shared:{type(x).__name__}\n".encode())
            return
        seen.add(id(x))
        attrs = getattr(x, "__dict__", None)
        if attrs is not None:
            h.update(f"{path}:object:{type(x).__name__}:{len(attrs)}\n".encode())
            for k in sorted(attrs):
                if k not in ("model", "_response_batch", "_response_last_signal"):
                    walk(attrs[k], f"{path}.{k}")
            return
        h.update(f"{path}:atomic:{type(x).__name__}:{x!r}\n".encode())

    walk(req, "req")
    return h.hexdigest()


def state_equal(a, b):
    """Exact recursive comparison against a D2D snapshot, without CPU tensor copies."""
    pairs = set()

    def same(x, y):
        if x is y:
            return True
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            return (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
                    and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y))
        if isinstance(x, torch.Generator) or isinstance(y, torch.Generator):
            return (isinstance(x, torch.Generator) and isinstance(y, torch.Generator)
                    and torch.equal(x.get_state(), y.get_state()))
        if type(x) is not type(y):
            return False
        if x is None or isinstance(x, (bool, int, float, str, bytes)):
            if isinstance(x, float) and isinstance(y, float):
                return x == y or (x != x and y != y)
            return x == y
        if isinstance(x, (list, tuple)):
            return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
        if isinstance(x, (set, frozenset)):
            if len(x) != len(y):
                return False
            xs, ys = sorted(x, key=repr), sorted(y, key=repr)
            return all(same(a, b) for a, b in zip(xs, ys))
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
        pair = (id(x), id(y))
        if pair in pairs:
            return True
        pairs.add(pair)
        xa, ya = getattr(x, "__dict__", None), getattr(y, "__dict__", None)
        if xa is not None or ya is not None:
            if xa is None or ya is None:
                return False
            skip = {"model", "_response_batch", "_response_last_signal"}
            return xa.keys() == ya.keys() and all(
                k in skip or same(xa[k], ya[k]) for k in xa)
        return x == y

    return same(a, b)


class ResponseRequest(CombinedRequest):
    """One mutable fork; only the owner thread calls step()."""

    def __init__(self, *args, **kwargs):
        self._response_batch = None
        super().__init__(*args, **kwargs)

    def _enable_b_stop(self):
        if self.stop_observer is None:
            cfg, unused = self.model._prepare_generation_config(None, max_new_tokens=self.max_new_tokens)
            need(not unused and (cfg.stability_threshold, cfg.confidence_threshold) == (1, .005),
                 "Unexpected native stopping configuration")
            self.stop_observer = FullHeadStop.from_model(self.model, cfg)
            need(self.stop_observer.criterion is not None, "Missing native stop")
            self.fullstop = self.stop_at_single_b_only = self.stop_at_single_2b = True
            self.full_head_at_b = True

    def step(self, q=None):
        q = self.fixed_q if q is None else q
        if self.status != "ready" or type(q) is not int or q not in OFFERS:
            raise ValueError("Expected a ready request and a Gemma response offer")
        if self.rebuild and q < B:
            event = self._rebuild_chunk(q)
            if event is not None:
                return event
        if q == B:
            self._enable_b_stop()
        self.fixed_q = q
        # Skip CombinedRequest.step's fixed-offer guard, retaining the common
        # exception -> failed transition and all transactional apply logic.
        return AblationRequest.step(self, q)

    @torch.inference_mode()
    def _rebuild_chunk(self, q):
        """Pay one mandatory new-epoch KV chunk; no sampler or token progress."""
        head = Canvas(self.ordinal, self.rows, self.sampler)
        base = self.origin+B*self.ordinal
        candidates = FULL
        missing = sorted(base+i for i in candidates if base+i not in self.bank.live)
        if not missing:
            self.rebuild = False
            return None
        take = tuple(missing[:q])
        if self.status != "ready":
            raise RuntimeError("Invalid new-epoch rebuild chunk")
        event = self._apply([head], take, set(), (), (), q, "rebuild")
        # A cold promoted canvas starts with no initialized rows.  Completion
        # must be measured over the whole block, not only rows initialized so far.
        self.rebuild = any(base+i not in self.bank.live for i in FULL)
        event.update(rebuild_chunk=True, rebuild_remaining=len(missing)-len(take),
                     decoder_Q=len(take), decoder_F=1, encoder_F=0, encoder_Q=0)
        return event

    def _project(self, states, positions):
        batch = self._response_batch
        if batch is None:
            return super()._project(states, positions)
        return batch.submit(self, states, positions)

    def _encode(self, length, *, first):
        batch = self._response_batch
        if batch is None:
            return super()._encode(length, first=first)
        # Native encoder cache is request-private.  It may not overlap the
        # globally patched decoder attention or another encoder.
        with batch.model_lock:
            result = super()._encode(length, first=first)
            batch.encoder_calls.append(dict(offer=self.fixed_q, rows=length, first=first))
            return result

    def _close(self, states, q, base, debt):
        """Bridge only the closing cases absent from the frozen fixed-offer parent."""
        parked = len(states) == 1 and self.tail is not None
        if q == 2*B and self.cursor:
            # A variable-offer fork can already have a sealed prefix. The
            # 2B projection is still real; consume only the remaining head
            # logits while paying any real participating successor debt.
            need(not any(p < base+B for p in debt), "Unpaid head during terminal sweep")
            positions = tuple(range(base, base+B*len(states)))
            verify = tuple(range(self.cursor, B))
            route = "s_full_verify"
        elif parked:
            call = close_call(q, base, 1, self.cursor, debt)
            if not call.verify or self.cursor+len(call.verify) == B:
                # In particular, keep the tail attached so _commit promotes
                # the real sampler through the normal encoder epoch change.
                return super()._close(states, q, base, debt)
            positions, verify, route = call.rows, call.verify, call.route
        else:
            return super()._close(states, q, base, debt)

        h = states[0]
        start = self.cursor
        need(h.rows.initialized == FULL and not h.can_sample and
             h.sampler.phase == ("closing" if start else "sample"), "Unready terminal head")
        logits = self._project(states, positions)
        event = dict(tick=self.tick, ordinal=h.ordinal, q=len(positions), offer=q, route=route,
                     positions=list(positions), parts=[], decoder_Q=len(positions), decoder_F=1,
                     encoded=False, encoder_F=0, encoder_Q=0, discarded=[], promoted=None)
        for c in states:
            sbase = self.origin+B*c.ordinal
            local = tuple(p-sbase for p in positions if sbase <= p < sbase+B)
            rows, sampler = c.rows, c.sampler
            before = sorted(rows.dirty)
            need(rows.dirty.issubset(local) and rows._pending is None, "Unpaid terminal write")
            if rows.dirty or q == 2*B:
                transaction = RowPlan(q, local, (), (), ())
                rows._pending = transaction
                rows.finish(transaction)
            if c is h:
                offset = positions.index(base+verify[0])
                n = len(verify)
                need(positions[offset:offset+n] == tuple(base+i for i in verify),
                     "Invalid measured prefix slice")
                if not start:
                    sampler.begin_close()
                sampler.close_chunk(verify, lambda *_: logits[:, offset:offset+n])
                self.cursor += n
            event["parts"].append(dict(ordinal=c.ordinal, phase="verify" if c is h else "drain",
                                       rows=list(local), sampled=[], prefix=[], dirty_before=before,
                                       dirty_after=sorted(rows.dirty), age_before=sampler.age,
                                       age_after=sampler.age, admitted=[], edited=[], revoked=[],
                                       input_changed=[]))
        if self.stop_observer is not None:
            self.stop_observer.observe(HeadTick(self.tick, h.ordinal, base, q), phase="verify")
        end = self.cursor
        event["verify_range"] = [start, end]
        eos = verified_end(h.sampler._sealed, 0, end, self.eos) if end >= min(q, B) else None
        if end == B:
            draft = [h.sampler._sealed[i] for i in range(B)]
            tail, bank = self.tail, self.bank
            encoded = self._commit()
            event.update(verified_head_ids=draft, verified_eos_end=eos, encoded=encoded,
                         encoder_F=int(encoded), encoder_Q=B*int(encoded))
            if encoded:
                need(self.bank is not bank and not self.bank.live and
                     self.cache.get_seq_length() == base+B, "Promotion reused a stale encoder epoch")
                if tail is not None:
                    need(self.sampler is tail.sampler and self.rows is tail.rows, "Lost promoted sampler")
                    event["promoted"] = tail.ordinal
            else:
                event["discarded"] = [tail.ordinal] if tail is not None else []
                self.bank = self.tail = None
        elif eos is not None:
            need(not h.rows.dirty, "Unpaid EOS head")
            self.tokens.extend(h.sampler._sealed[i] for i in range(eos))
            self.status = "done"
            event.update(verified_eos_end=eos, discarded=[self.tail.ordinal])
            self.lane = self.sampler = self.rows = self.bank = self.tail = None
        self.tick += 1
        return event

    def _advance(self, q):
        if q != self.fixed_q:
            raise ValueError("Changing a fixed qualification offer is not allowed")
        h = Canvas(self.ordinal, self.rows, self.sampler)
        need(h.rows.status != "incomplete", "Denoising exhausted before canvas coverage")
        base, epoch_refresh = self.origin+B*self.ordinal, self.rebuild
        admitted = q == 2*B and self.ordinal+1 < self.max_new_tokens//B and self.tail is None
        if admitted:
            self.tail = self._spawn()
        tail = self.tail
        parked = tail is not None and q < 2*B
        tail_base = base+B
        tail_dirty_before = sorted(tail_base+i for i in tail.rows.dirty) if tail is not None else []
        # Small offers are head-only, including after a resident successor.
        # self.tail stays alive so terminal commit can still promote it.
        states = [h] + ([self.tail] if self.tail is not None and q == 2*B else [])
        if epoch_refresh:
            need(q >= B and not self.bank.live and not self.cursor,
                 "First new-epoch projection needs at least B")
            self.rebuild = False
        blocks = []
        for c in states:
            off = self.origin+B*c.ordinal

            def absolute(rows, off=off):
                return frozenset(off+i for i in rows)

            blocks.append(Block(off, B, absolute(FULL-c.rows.accepted),
                                absolute(c.rows.dirty), absolute(c.rows.initialized)))
        debt = sorted(set().union(*(b.dirty for b in blocks)))
        if h.can_sample and h.sampler.phase == "sample":
            call = ordinary_call(q, B, blocks, sampling_open=True, law=self.law, frontier_width=0,
                                 separate_first_visits=True, resample_paid=True)
            cold = tuple(p for p in call.rows if p not in blocks[(p-base)//B].resident)
            sample = {p for p in call.sampled if states[(p-base)//B].can_sample}
            need(call.rows and tuple(debt[:q]) == call.paid_dirty, "Mandatory row mismatch")
            route = ("s_full_sample" if q == 2*B else "dense_single" if call.full else
                     "sparse" if sample else "drain")
            event = self._apply(states, call.rows, sample, call.optional_prefix, cold, q, route)
        else:
            event = self._close(states, q, base, debt)
        survivors = ([Canvas(self.ordinal, self.rows, self.sampler)] +
                     ([self.tail] if self.tail is not None else [])) if self.status == "ready" else []
        if tail is not None and tail.ordinal in event["discarded"]:
            need(self.status == "done" and self.tail is None, "Discarded successor remained live")
            event["discarded_tail"] = dict(
                ordinal=tail.ordinal, accepted_rows=len(tail.rows.accepted),
                dirty_before_absolute=tail_dirty_before,
                unpaid_dirty_absolute=sorted(tail_base+i for i in tail.rows.dirty),
                reason="verified_head_eos" if event.get("verified_eos_end") is not None else "cap",
                tokens_published=0)
        event.update(dirty_before_absolute=debt,
                     dirty_after_absolute=sorted(self.origin+B*c.ordinal+i
                                                  for c in survivors for i in c.rows.dirty),
                     sampled_absolute=[self.origin+B*p["ordinal"]+i for p in event["parts"] for i in p["sampled"]],
                     written_absolute=sorted({self.origin+B*p["ordinal"]+i for p in event["parts"]
                                              for k in ("input_changed", "admitted", "revoked") for i in p[k]}),
                     joint_admission=admitted, open_F=0, epoch_refresh=epoch_refresh,
                     parked_tail=parked)
        if parked:
            event["parked_tail_dirty_before_absolute"] = tail_dirty_before
        return event


@dataclass
class Call:
    req: ResponseRequest
    states: list
    positions: tuple
    done: threading.Event
    logits: object = None
    error: object = None

    @property
    def width(self):
        return len(self.positions)


class Coordinator:
    def __init__(self, model, expected, *, force_single=False, target_rows=512):
        self.model, self.expected, self.force_single = model, expected, force_single
        self.target_rows = target_rows
        self.queue = queue = __import__("queue").Queue()
        self.model_lock = threading.Lock()
        self.calls = []
        self.encoder_calls = []
        self.cancelled = threading.Event()

    def submit(self, req, states, positions):
        call = Call(req, list(states), tuple(positions), threading.Event())
        self.queue.put(call)
        if self.cancelled.is_set():
            call.error = RuntimeError("Batch cancelled before projection")
            call.done.set()
        while not call.done.wait(timeout=.5):
            if self.cancelled.is_set():
                call.error = RuntimeError("Batch cancelled before projection")
                call.done.set()
                break
        if call.error is not None:
            raise call.error
        return call.logits

    @torch.inference_mode()
    def execute(self):
        errors, calls = [], []
        deadline = time.monotonic()+600
        while len(calls)+len(errors) < self.expected:
            item = self.queue.get(timeout=max(1, deadline-time.monotonic()))
            if isinstance(item, Call):
                calls.append(item)
            else:
                errors.append(item)
                if len(calls)+len(errors) == self.expected:
                    break
                # An early failure must not leave submitters waiting forever.
                break
        if errors:
            self.cancelled.set()
            for call in calls:
                call.error = RuntimeError("Peer branch failed before projection")
                call.done.set()
            # Drain submissions that raced with the failure and release them.
            while True:
                try:
                    item = self.queue.get_nowait()
                except __import__("queue").Empty:
                    break
                if isinstance(item, Call):
                    item.error = RuntimeError("Peer branch failed before projection")
                    item.done.set()
            raise errors[0]
        calls.sort(key=lambda c: (len(c.positions), OFFERS.index(c.req.fixed_q)))
        groups = [calls] if self.force_single else _partition(calls, self.target_rows)
        print(f"COORDINATOR calls={len(calls)} groups={[len(g) for g in groups]}",
              file=sys.stderr, flush=True)
        receipts = []
        for group in groups:
            print(f"FORWARD lanes={[c.req.fixed_q for c in group]} widths={[c.width for c in group]}",
                  file=sys.stderr, flush=True)
            for call in group:
                # ResponseRequest._project hands work to the coordinator before
                # the original projector; declare this lane's exact rows here.
                call.req.bank.begin(call.positions, call.req.origin, call.req.ids.device, causal=True)
            receipt = _forward_group(self.model, group)
            receipts.append(receipt)
            for call, logits in zip(group, receipt.pop("_logits")):
                call.logits = logits
                call.done.set()
            print(f"RELEASED lanes={[c.req.fixed_q for c in group]}", file=sys.stderr, flush=True)
        self.calls = calls
        return receipts


def _partition(calls, target_rows=512):
    groups, current = [], []
    for call in calls:
        width = len(call.positions)
        padded = max(width, len(current[-1].positions)) if current else width
        if current and ((len(current)+1)*padded > target_rows or len(current) == 4):
            groups.append(current)
            current = []
        current.append(call)
    if current:
        groups.append(current)
    return groups


def _forward_group(model, calls):
    width = max(len(c.positions) for c in calls)
    group = []
    for call in calls:
        req, pos = call.req, call.positions
        selected, hist = [], []
        for c in call.states:
            base = req.origin+B*c.ordinal
            local = [p-base for p in pos if base <= p < base+B]
            if local:
                selected.append(c.sampler.ids[:, local])
                hist.extend(c.sampler.sc.get(i) for i in local)
        need(len(hist) == len(pos), "Missing selected input")
        selected = torch.cat(selected, dim=1) if selected else None
        need(selected is not None and selected.shape[1] == len(pos), "Missing selected IDs")
        group.append(SimpleNamespace(data=(req, pos, selected, hist), width=len(pos)))
    begin = time.monotonic()
    splits = []
    for call in calls:
        req, pos = call.req, call.positions
        tail_base = req.origin+B*(req.ordinal+1)
        if len(call.states) == 2:
            head = sum(p < tail_base for p in pos)
            need(0 < head < len(pos), "Invalid mixed expert geometry")
            splits.append((head, len(pos)-head, width-len(pos)))
        else:
            splits.append((width,))
    originals = [layer.experts.forward for layer in model.model.decoder.layers]
    with ExitStack() as stack:
        # The frozen two-canvas serial path dispatches head and successor
        # experts separately.  Apply the same split inside every padded lane.
        for layer, original in zip(model.model.decoder.layers, originals):
            def forward(x, topk, weights, _original=original, _splits=splits,
                        _n=len(calls), _width=width):
                need(x.ndim == 2 and x.shape[0] == _n*_width, "Unexpected expert token layout")
                out, offset = [], 0
                for lane_width, segments in zip((c.width for c in calls), _splits):
                    for size in segments:
                        out.append(_original(x[offset:offset+size], topk[offset:offset+size],
                                             weights[offset:offset+size]))
                        offset += size
                need(offset == _n*_width, "Expert split lost padded rows")
                return torch.cat(out, dim=0)
            stack.enter_context(patch.object(layer.experts, "forward", forward))
        logits = gemma_forward(model, group, width)
    torch.cuda.synchronize(model.device)
    outputs = [(logits[i:i+1, :c.width].clone()) for i, c in enumerate(calls)]
    used = sum(c.width for c in calls)
    receipt = dict(phase="decoder", lanes=[c.req.fixed_q for c in calls],
                   widths=[c.width for c in calls], batch=len(calls), qpad=width,
                   paid_rows=len(calls)*width, used_rows=used,
                   padding_rows=len(calls)*width-used,
                   row_efficiency=used/(len(calls)*width),
                   wall_s=time.monotonic()-begin, _logits=outputs)
    return receipt


def fork(mother, q):
    begin = time.monotonic()
    branch = deepcopy(mother, {id(mother.model): mother.model})
    branch.fixed_q = q
    torch.cuda.synchronize(mother.ids.device)
    return branch, time.monotonic()-begin


def observed_signal(req, before_mask, event, before_ordinal=None):
    """Exact accepted/previously-unaccepted ratio from the real head masks.

    Unsampled rows keep their prior acceptance and therefore contribute no new
    acceptance.  This is the wave runner's gate, not an unobserved-logit proxy.
    """
    if req.status != "ready" or req.rows is None:
        return None
    denominator = max(int(before_mask.sum().item()), 1)
    if before_ordinal is not None and before_ordinal != req.ordinal:
        return dict(kind="promotion_clears_old_gate", numerator=0,
                    denominator=denominator, ratio=0.0, native_flowblock_confidence=False)
    new = req.sampler.accepted[0].bool() & before_mask
    return dict(kind="exact_new_accepts_over_previously_unaccepted",
                numerator=int(new.sum().item()), denominator=denominator,
                ratio=float(new.sum().item())/denominator,
                native_flowblock_confidence=False)


def step_with_signal(req, q):
    before_mask = ~req.sampler.accepted[0].bool()
    event = req.step(q)
    req._response_last_signal = observed_signal(req, before_mask, event)
    return event, req._response_last_signal


def capture_rows(req):
    states = [Canvas(req.ordinal, req.rows, req.sampler)]
    if req.tail is not None:
        states.append(req.tail)
    return {c.ordinal: (c.sampler.ids.detach().clone(), c.sampler.accepted.detach().clone())
            for c in states}


def arm_detail(req, before, event, tokens_before):
    after = capture_rows(req) if req.status != "done" else {}
    parts = []
    for part in event.get("parts", []):
        ordinal, sampled = part["ordinal"], part["sampled"]
        row = dict(part)
        if ordinal in before:
            before_ids, _ = before[ordinal]
            row["sampled_ids_before"] = before_ids[0, sampled].tolist()
            row["canvas_opened_this_step"] = False
        else:
            row["sampled_ids_before"] = None
            row["canvas_opened_this_step"] = True
        if ordinal in after:
            after_ids, accepted = after[ordinal]
            row["sampled_ids_after"] = after_ids[0, sampled].tolist()
            row["accepted_after"] = accepted[0, sampled].tolist()
        else:
            row.update(sampled_ids_after=None, accepted_after=None,
                       unavailable_after="request completed or canvas was discarded at commit")
        parts.append(row)
    return dict(event=event, parts=parts, status=req.status,
                tokens_before=tokens_before, tokens_after=len(req.tokens))


def anchor_eligibility(req):
    if req.tail is not None:
        return dict(eligible=True, kind="eligible_resident", signal=None,
                    reason="Q2B continues an already resident successor")
    signal = getattr(req, "_response_last_signal", None)
    head = Canvas(req.ordinal, req.rows, req.sampler)
    room = req.ordinal+1 < req.max_new_tokens//B
    if (signal and signal["ratio"] >= .8 and room and req._no_accepted_eos(head)):
        return dict(eligible=True, kind="eligible_observed_signal", signal=signal,
                    reason="previous full-head accepted/previously-eligible >= 0.8")
    return dict(eligible=False, kind="instrument_only_eager", signal=signal,
                reason="no resident successor and no qualifying full-head observed signal")


@torch.inference_mode()
def action(mother, offers, *, force_single=False, allow_instrument=False):
    eligibility = anchor_eligibility(mother)
    if 2*B in offers and not eligibility["eligible"]:
        need(allow_instrument, f"Q512 is not a legal anchor: {eligibility}")
    before_state = deepcopy(mother, {id(mother.model): mother.model})
    before = request_digest(mother)
    branches, fork_s = {}, []
    for q in offers:
        branch, seconds = fork(mother, q)
        branches[q], _ = branch, None
        fork_s.append(dict(q=q, wall_s=seconds, initial_state=_summary(branch)))
    after_fork = request_digest(mother)
    need(state_equal(mother, before_state), "Fork mutated mother state")
    coord = Coordinator(mother.model, len(offers), force_single=force_single)
    for branch in branches.values():
        branch._response_batch = coord
    threads, failures, events, signals, details = [], [], {}, {}, {}

    def run(q):
        try:
            with torch.inference_mode():
                before_mask = ~branches[q].sampler.accepted[0].bool()
                before_rows = capture_rows(branches[q])
                tokens_before = len(branches[q].tokens)
                events[q] = branches[q].step(q)
                branches[q]._response_last_signal = observed_signal(branches[q], before_mask, events[q])
                signals[q] = branches[q]._response_last_signal
                details[q] = arm_detail(branches[q], before_rows, events[q], tokens_before)
        except BaseException as exc:
            failures.append((q, repr(exc)))
            coord.queue.put(RuntimeError(f"Q{q}: {exc!r}"))

    begin = time.monotonic()
    torch.cuda.synchronize(mother.model.device)
    for q in offers:
        thread = threading.Thread(target=run, args=(q,), name=f"gemma-q{q}")
        thread.start()
        threads.append(thread)
    try:
        receipts = coord.execute()
    finally:
        join_deadline = time.monotonic()+30
        for thread in threads:
            thread.join(timeout=max(0, join_deadline-time.monotonic()))
    torch.cuda.synchronize(mother.model.device)
    wall = time.monotonic()-begin
    need(not failures and all(not t.is_alive() for t in threads), f"Branch failure: {failures}")
    need(all(branches[q].status in ("ready", "done") for q in offers), "Invalid branch status")
    after_action = request_digest(mother)
    need(state_equal(mother, before_state), "Packed action mutated mother state")
    for branch in branches.values():
        branch._response_batch = None
    return dict(branches=branches, events=events, signals=signals, details=details,
                eligibility=eligibility, receipt=dict(
        mother_digest=before, mother_after_fork=after_fork, mother_after_action=after_action,
        mother_unchanged=True, mother_exact_snapshot_checked=True, forks=fork_s, decoder=receipts,
        packed_wall_s=wall, effective_branches=len(offers),
        decoder_calls=len(receipts),
        effective_batch=len(offers)/len(receipts),
        paid_rows=sum(r["paid_rows"] for r in receipts),
        used_rows=sum(r["used_rows"] for r in receipts),
        padding_rows=sum(r["padding_rows"] for r in receipts),
        row_efficiency=sum(r["used_rows"] for r in receipts)/sum(r["paid_rows"] for r in receipts)))


def _tensor_diff(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a.float()-b.float()).abs().max().item())


@torch.inference_mode()
def serial_check(mother, packed, q):
    reference, fork_s = fork(mother, q)
    before_rows = capture_rows(reference)
    tokens_before = len(reference.tokens)
    begin = time.monotonic()
    event = reference.step(q)
    torch.cuda.synchronize(reference.model.device)
    wall = time.monotonic()-begin
    branch = packed["branches"][q]
    event_equal = event == packed["events"][q]
    ids_equal = torch.equal(reference.ids, branch.ids) and torch.equal(reference.mask, branch.mask)
    detail = arm_detail(reference, before_rows, event, tokens_before)
    if reference.status == "done" or branch.status == "done":
        return dict(q=q, event_equal=event_equal, ids_equal=ids_equal,
                    completion_equal=reference.status == branch.status == "done",
                    sc_max_abs=None, kv_sample_max_abs=None, serial_wall_s=wall,
                    fork_s=fork_s, diagnostic=detail)
    logical = request_digest(reference, kv=False) == request_digest(branch, kv=False)
    sc = max((_tensor_diff(reference.sampler.sc[k], branch.sampler.sc[k])
              for k in reference.sampler.sc.keys() & branch.sampler.sc.keys()), default=0.0)
    kv = 0.0
    for layer in sorted(reference.bank.buffers.keys() & branch.bank.buffers.keys()):
        if layer in (0, 15, 29):
            for a, b in zip(reference.bank.buffers[layer], branch.bank.buffers[layer]):
                kv = max(kv, _tensor_diff(a, b))
    return dict(q=q, event_equal=event_equal, ids_equal=ids_equal, logical_rng_equal=logical,
                sc_max_abs=sc, kv_sample_max_abs=kv, serial_wall_s=wall, fork_s=fork_s,
                diagnostic=detail)


@torch.inference_mode()
def continue_to_end(branches, *, max_steps=600):
    """Continue every branch at Q=B; rounds share decoder projections."""
    begin = time.monotonic()
    live = {q: b for q, b in branches.items() if b.status == "ready"}
    per_q = {q: dict(steps=0, decoder_F=0, encoder_F=0, decoder_Q=0, encoder_Q=0,
                     mandatory_rebuild=0, finish=None, active_wall_s=0.0) for q in branches}
    for q, branch in branches.items():
        if branch.status == "done":
            per_q[q].update(finish="eos" if branch.tokens and branch.tokens[-1] in branch.eos else "cap",
                            output_tokens=len(branch.tokens), output_sha256=digest(branch.tokens))
    rounds, all_receipts = [], []
    while live and len(rounds) < max_steps:
        offers = sorted(live)
        coord = Coordinator(live[offers[0]].model, len(offers))
        for branch in live.values():
            branch._response_batch = coord
            branch.fixed_q = CONTINUATION_Q
        events, failures = {}, []

        def run(q):
            try:
                with torch.inference_mode():
                    events[q] = live[q].step(CONTINUATION_Q)
            except BaseException as exc:
                failures.append((q, repr(exc)))
                coord.queue.put(RuntimeError(f"continuation Q{q}: {exc!r}"))

        round_begin = time.monotonic()
        threads = [threading.Thread(target=run, args=(q,)) for q in offers]
        for thread in threads:
            thread.start()
        try:
            receipts = coord.execute()
        finally:
            join_deadline = time.monotonic()+30
            for thread in threads:
                thread.join(timeout=max(0, join_deadline-time.monotonic()))
        need(not failures and all(not t.is_alive() for t in threads),
             f"Continuation failed: {failures}")
        torch.cuda.synchronize(live[offers[0]].model.device)
        rounds.append(dict(round=len(rounds), offers=offers,
                           wall_s=time.monotonic()-round_begin,
                           events=[events[q] for q in offers],
                           decoder=[{k:v for k,v in r.items() if k != "_logits"} for r in receipts]))
        all_receipts.extend(receipts)
        for q, event in events.items():
            row = per_q[q]
            row["steps"] += 1
            row["decoder_F"] += int(event["decoder_F"])
            row["encoder_F"] += int(event.get("encoder_F", 0))
            row["decoder_Q"] += int(event["decoder_Q"])
            row["encoder_Q"] += int(event.get("encoder_Q", 0))
            row["mandatory_rebuild"] += int(event.get("epoch_refresh", False))
            branch = live[q]
            if branch.status == "done":
                row["finish"] = "eos" if branch.tokens and branch.tokens[-1] in branch.eos else "cap"
                row["output_tokens"] = len(branch.tokens)
                row["output_sha256"] = digest(branch.tokens)
                del live[q]
        for branch in live.values():
            branch._response_batch = None
    need(not live, f"Continuation step cap reached with {sorted(live)}")
    for branch in branches.values():
        branch._response_batch = None
    wall = time.monotonic()-begin
    paid = sum(r["paid_rows"] for r in all_receipts)
    used = sum(r["used_rows"] for r in all_receipts)
    return dict(per_q=per_q, rounds=rounds, wall_s=wall, steps=len(rounds),
                decoder_calls=len(all_receipts),
                branch_steps=sum(r["steps"] for r in per_q.values()),
                decoder_F=sum(r["decoder_F"] for r in per_q.values()),
                encoder_F=sum(r["encoder_F"] for r in per_q.values()),
                decoder_Q=sum(r["decoder_Q"] for r in per_q.values()),
                encoder_Q=sum(r["encoder_Q"] for r in per_q.values()),
                output_tokens=sum(r.get("output_tokens", 0) for r in per_q.values()),
                paid_rows=paid, used_rows=used, padding_rows=paid-used,
                row_efficiency=used/paid,
                effective_batch=sum(len(r["offers"]) for r in rounds)/len(all_receipts),
                mean_live_branches=sum(len(r["offers"]) for r in rounds)/len(rounds))


@torch.inference_mode()
def probe_invalid(mother, q):
    branch, fork_s = fork(mother, q)
    begin = time.monotonic()
    try:
        event = branch.step(q)
        torch.cuda.synchronize(branch.model.device)
        return dict(q=q, valid=True, event=event, status=branch.status,
                    wall_s=time.monotonic()-begin, fork_s=fork_s)
    except BaseException as exc:
        return dict(q=q, valid=False, error=repr(exc), status=branch.status,
                    wall_s=time.monotonic()-begin, fork_s=fork_s)


def _summary(req):
    if req.status == "done":
        return dict(status="done", tokens=len(req.tokens))
    return dict(status=req.status, tick=req.tick, ordinal=req.ordinal,
                head_masks=B-len(req.rows.accepted), head_dirty=len(req.rows.dirty),
                head_initialized=len(req.rows.initialized),
                tail=None if req.tail is None else dict(
                    ordinal=req.tail.ordinal, masks=B-len(req.tail.rows.accepted),
                    dirty=len(req.tail.rows.dirty), initialized=len(req.tail.rows.initialized)),
                rebuild=req.rebuild, bank_live=len(req.bank.live) if req.bank is not None else 0,
                cache_length=req.cache.get_seq_length())


@torch.inference_mode()
def run(out, go):
    from experiments.t2t.serving_slots.shared_gemma_worker import load
    from bdlm_serving.evaluation.frozen90 import load_tasks

    total_begin = time.monotonic()
    faulthandler.dump_traceback_later(45, repeat=True,
                                     file=open(Path(out, "stacks.log"), "wb"))
    need(torch.cuda.device_count() == 1, "Expected exactly one visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    need(str(props.uuid).lower().removeprefix("gpu-") == H0.lower().removeprefix("gpu-"),
         "Not the registered H0")
    need(socket.gethostname() == "amax", "Not n164")
    tasks = load_tasks(SAMPLES)
    task = tasks[0]
    cold_begin = time.monotonic()
    handle = load(CKPT)
    torch.cuda.synchronize(handle.device)
    cold_s = time.monotonic()-cold_begin
    tokenize_begin = time.monotonic()
    data = handle.processor.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(handle.device)
    tokenize_s = time.monotonic()-tokenize_begin
    prefill_begin = time.monotonic()
    mother = ResponseRequest(handle.model, data, q=256, seed=task["seed"], cap=CAP)
    torch.cuda.synchronize(handle.device)
    prefill_s = time.monotonic()-prefill_begin
    history_begin = time.monotonic()
    history, signal = [], None
    for _ in range(80):
        event, signal = step_with_signal(mother, 256)
        history.append(dict(event=event, signal=signal))
        if signal and signal["ratio"] >= .8:
            break
        need(mother.status == "ready", "No legal Q512 signal before EOS/cap")
    history_s = time.monotonic()-history_begin
    initial_eligibility = anchor_eligibility(mother)
    need(initial_eligibility["eligible"], "No legal initial Q512 anchor")
    identity = dict(hostname=socket.gethostname(), pid=os.getpid(), boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    gpu_uuid=H0, gpu_name=props.name, device_total_bytes=props.total_memory,
                    torch=torch.__version__, checkpoint=str(CKPT), cap=CAP,
                    source_manifest_sha256=os.environ.get("GEMMA_RESPONSE_SOURCE_SHA256"),
                    checkpoint_manifest_sha256=sha256(Path("benchmarks/checkpoints/diffusiongemma.json").read_bytes()).hexdigest(),
                    task=dict(index=task["index"], dataset=task["dataset"], task_id=task["task_id"],
                              seed=task["seed"]), samples_sha256=sha256(SAMPLES.read_bytes()).hexdigest(),
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    continuation_q=CONTINUATION_Q, offers=OFFERS)
    Path(go).parent.joinpath("ready").write_bytes(encoded(identity)+b"\n")
    progress(out, "ready", history_steps=len(history), eligibility=initial_eligibility)
    while not Path(go).exists():
        time.sleep(.2)
    begin_after_ready = time.monotonic()
    torch.cuda.reset_peak_memory_stats(handle.device)
    report = dict(identity=identity, cold_load_s=cold_s, tokenize_s=tokenize_s,
                  prefill_s=prefill_s, history_s=history_s, history_steps=len(history),
                  after_ready_s=begin_after_ready, anchors={}, serial=[], limitations=[
                      "Q512 executor admission remains frozen eager; legal-anchor gating is a separate adapter guard.",
                      "Eligibility uses observed accepted/previously-eligible on a full-head previous step; it is not native FlowBlock x0_p confidence.",
                      "Q<2B parks a resident successor and pays no successor debt that round.",
                      "Immediate promotion rejects Q<B; not exercised in this one-step diagnostic.",
                      "No EOS/cap suffix or trajectory equality is run."],
                  protocol_qualified=False,
                  scope="one-step per-arm diagnostics on legal head and resident anchors only")
    report["history"] = history
    # One-step diagnostics only.  Every branch is discarded after its audit.
    head = action(mother, OFFERS)
    progress(out, "head_action", receipt=head["receipt"])
    opened_mother = deepcopy(head["branches"][512], {id(mother.model): mother.model})
    report["anchors"]["head"] = dict(state=_summary(mother), receipt=head["receipt"],
                                     details=head["details"], eligibility=head["eligibility"])
    for q in OFFERS:
        report["serial"].append(dict(anchor="head", **serial_check(mother, head, q)))
    before_tail = deepcopy(opened_mother.tail)
    opened = action(opened_mother, OFFERS)
    progress(out, "opened_action", receipt=opened["receipt"])
    parked = all(state_equal(opened["branches"][q].tail, before_tail) for q in OFFERS[:4])
    report["anchors"]["opened"] = dict(state=_summary(opened_mother), receipt=opened["receipt"],
                                       details=opened["details"], eligibility=opened["eligibility"],
                                       parked_tail_unchanged=parked)
    for q in OFFERS:
        report["serial"].append(dict(anchor="opened", **serial_check(opened_mother, opened, q)))
    report["serial_all_equal"] = all(
        row["event_equal"] and row["ids_equal"] and row.get("logical_rng_equal", True)
        and (row.get("sc_max_abs") is None or row["sc_max_abs"] <= 0.05)
        and (row.get("kv_sample_max_abs") is None or row["kv_sample_max_abs"] <= 0.1)
        for row in report["serial"])
    head["branches"].clear()
    opened["branches"].clear()
    del head, opened, opened_mother
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    report["branches_discarded"] = True
    report["total_after_ready_s"] = time.monotonic()-begin_after_ready
    report["acceptance_total_s"] = time.monotonic()-total_begin
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(handle.device)
    report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(handle.device)
    report["status"] = "one_step_diagnostic_completed"
    faulthandler.cancel_dump_traceback_later()
    Path(out, "receipt.json").write_bytes(encoded(report)+b"\n")
    Path(out, "complete.json").write_bytes(encoded(dict(
        status="one_step_diagnostic_completed", protocol_qualified=False,
        receipt_sha256=digest(report)))+b"\n")


def preflight(out):
    need(CKPT.is_dir() and SAMPLES.is_file(), "Missing frozen checkpoint or samples")
    Path(out).mkdir(parents=True, exist_ok=False)
    Path(out, "preflight.json").write_bytes(encoded(dict(
        status="passed", gpu_uuid=H0, offers=OFFERS, cap=CAP,
        checkpoint=str(CKPT), samples=str(SAMPLES),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))+b"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--go", type=Path)
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight(args.out)
    else:
        need(args.go is not None, "--go is required")
        try:
            run(args.out, args.go)
        except BaseException as exc:
            if args.out.is_dir():
                Path(args.out, "failure.json").write_bytes(encoded(dict(status="failed", error=repr(exc)))+b"\n")
            raise
