"""Split the sealed LLaDA controller at its projection boundary for SRT batching."""
from copy import copy
from dataclasses import dataclass
from functools import cached_property
from struct import pack, unpack

import torch

from experiments.t2t.serving_slots.ordered_p.llada_combined_request import CombinedRequest
from experiments.t2t.serving_slots.ordered_p.llada_fixed_request import select_edits
from experiments.t2t.serving_slots.ordered_p.llada_open32 import B, Law, Request

from .mixedq_budget_input import InvalidBudgetVector, ReadyBudget
from .mixedq_plan import q_tiers


@dataclass(frozen=True)
class Projection:
    rows: tuple
    sampled: tuple
    phase: str
    inputs: tuple
    keys: frozenset
    end: int
    paid_dirty: tuple
    request_id: str
    revision: int
    requested_q: int

    @cached_property
    def ordered_keys(self):
        return tuple(sorted(self.keys))


@dataclass(frozen=True)
class BudgetQuote:
    rows: tuple
    sampled: tuple
    phase: str
    revision: int


class _Planned(Exception):
    pass


class _Boundary(Request):
    """After CombinedRequest adds one-shot resamples, before Request projects."""

    def _call(self, rows, sampled, phase, **kw):
        if self.backend is _ROWS_ONLY:
            raise _Planned((rows, tuple(sampled), phase))
        self.backend.sampling = (tuple(sampled), phase)
        return super()._call(rows, sampled, phase, **kw)


class _Controller(CombinedRequest, _Boundary):
    pass


class _Capture:
    def project(self, rows, inputs, clean, end):
        sampled, phase = self.sampling
        raise _Planned((rows, sampled, phase, tuple(inputs), frozenset(clean), end))


_ROWS_ONLY = object()
# Torch compares the original scalar against a float32 confidence tensor.
_MASK_THRESHOLD = unpack("=f", pack("=f", .85))[0]


@dataclass(frozen=True)
class _HostScores:
    drafts: list
    confidence: list


def _select_host_edits(sampled, old_ids, scores, mask_id):
    owner = next((pos // B for pos, old in zip(sampled, old_ids, strict=True) if old == mask_id), None)
    weak = None
    if owner is not None:
        group = [i for i, (pos, old) in enumerate(zip(sampled, old_ids, strict=True))
                 if old == mask_id and pos // B == owner]
        if not any(scores.confidence[i] > _MASK_THRESHOLD for i in group):
            weak = max(group, key=scores.confidence.__getitem__)
    return {pos: token
            for i, (pos, old, token, conf) in enumerate(zip(sampled, old_ids, scores.drafts,
                                                           scores.confidence, strict=True))
            if token != old and (i == weak or conf > (_MASK_THRESHOLD if old == mask_id else .50))}


def _draft_confidence(scores):
    scores = scores.float()
    draft = scores.argmax(-1, keepdim=True)
    return draft, scores.softmax(-1).gather(-1, draft)


def collect_sampled_scores(logits, calls, qo_indptr, *, host_edit_selection=False):
    """Stage the sampled rows' FP32 confidence and top token once per decoder wave."""
    rows = [start + call.rows.index(p) for call, start in zip(calls, qo_indptr[:-1], strict=True)
            for p in call.sampled]
    if not rows:
        return (None,) * len(calls)
    selected_rows = torch.tensor(rows, device=logits.device, dtype=torch.long)
    # Bound the temporary full-vocabulary FP32 tensors independently of physical batch size.
    drafts, confidences = zip(*(_draft_confidence(logits.index_select(0, indices))
                               for indices in selected_rows.split(128)))
    drafts = torch.cat(drafts).cpu()
    confidences = torch.cat(confidences).cpu()
    if host_edit_selection:
        drafts = drafts.flatten().tolist()
        confidences = confidences.flatten().tolist()
    scores = []
    start = 0
    for call in calls:
        end = start + len(call.sampled)
        result = None
        if end > start:
            pair = drafts[start:end], confidences[start:end]
            result = _HostScores(*pair) if host_edit_selection else pair
        scores.append(result)
        start = end
    return scores


class _Payment:
    def __init__(self, call, logits, *, prefill=False, gate_rows=(), sampled_scores=None):
        self.call, self.logits = call, logits
        self.sampling = ((), "prefill") if prefill else None
        self.used = False
        self.gate_rows = gate_rows
        self.spawn_fired = None
        self.sampled_scores = sampled_scores

    def project(self, rows, inputs, clean, end):
        c = self.call
        if (self.used or c.rows != rows or c.inputs != tuple(inputs) or c.keys != clean
                or c.end != end or self.sampling != (c.sampled, c.phase)):
            raise RuntimeError("Paid projection differs from the frozen controller")
        self.used = True
        return dict(F=1, q=len(rows), visible_kv=end), self.logits

    def sample(self, logits, rows, sampled, old_ids, mask_id):
        if not self.used or logits is not self.logits:
            raise RuntimeError("Sampler received unpaid logits")
        host_scores = isinstance(self.sampled_scores, _HostScores)
        if self.sampled_scores is None:
            token, conf = _draft_confidence(logits[[rows.index(p) for p in sampled]])
        elif tuple(sampled) != self.call.sampled:
            raise RuntimeError("Paid sampler rows differ from the frozen controller")
        elif host_scores:
            conf = self.sampled_scores.confidence
        else:
            token, conf = self.sampled_scores
        if self.gate_rows:
            observed = [sampled.index(p) for p in self.gate_rows]
            accepted = (sum(conf[i] >= .50 for i in observed) if host_scores
                        else int((conf[observed] >= .50).sum().item()))
            self.spawn_fired = 5*accepted >= 4*len(observed)
        if host_scores:
            return _select_host_edits(sampled, old_ids, self.sampled_scores, mask_id)
        return select_edits(sampled, old_ids, token.T, conf.T, mask_id)


class FrozenState:
    def __init__(self, spec, mask_id, eos_ids, vocab_size, *, observe_spawn=False):
        if (not spec.request_id or not spec.prompt_ids or mask_id in spec.prompt_ids
                or type(spec.q) is not int or spec.q not in q_tiers() or spec.max_new_tokens < 1
                or not eos_ids or mask_id in eos_ids or any(type(t) is not int or
                not 0 <= t < vocab_size for t in (*spec.prompt_ids, *eos_ids, mask_id))):
            raise ValueError("Invalid frozen request")
        self.spec, self.mask_id, self.eos_ids = spec, mask_id, tuple(eos_ids)
        self.origin = len(spec.prompt_ids)
        self.ctrl = None
        self.last_event = None
        self.observe_spawn = observe_spawn
        self.spawn_fired = None

    @property
    def ids(self):
        return self.spec.prompt_ids if self.ctrl is None else self.ctrl.ids

    @property
    def head(self):
        return self.origin // B * B if self.ctrl is None else self.ctrl.head

    @property
    def cached_end(self):
        return max(self.ctrl.initialized, default=-1) + 1 if self.ctrl else 0

    def finish_prefill(self, end):
        if self.ctrl is not None or end != self.origin:
            raise RuntimeError("Frozen request requires one paid full-prompt prefill")
        rows = tuple(range(end))
        prepaid = _Payment(Projection(rows, (), "prefill", self.spec.prompt_ids,
                                      frozenset(rows), end, (), self.spec.request_id, -1, end),
                           None, prefill=True)
        self.ctrl = _Controller(prepaid, self.spec.prompt_ids, offer=self.spec.q,
                                cap=self.spec.max_new_tokens, law=Law(1, 8),
                                mask_id=self.mask_id, eos_ids=self.eos_ids)
        if not prepaid.used:
            raise RuntimeError("Frozen controller did not consume the prefill")

    def ready_budget(self):
        c = self.ctrl
        if c.eos_stop is None:
            may_execute_2b = c.head+2*B <= c.end and not c.eos_in(c.head)
        else:
            may_execute_2b = any(p >= c.head+B for p in c.dirty)
        return ReadyBudget(self.spec.request_id, c.version, self.spec.q, may_execute_2b)

    def select(self, offer=None, *, permit_head_only_2b=False):
        return self._quote(offer, permit_head_only_2b=permit_head_only_2b, build_projection=True)

    def quote_budget(self, offer):
        """Run the frozen row and sample selection without materializing inputs or KV keys."""
        return self._quote(offer, permit_head_only_2b=False, build_projection=False)

    def _quote(self, offer, *, permit_head_only_2b, build_projection):
        if not self.ctrl or self.ctrl.done or self.ctrl.failed:
            raise RuntimeError("Cannot quote an inactive request")
        q = self.spec.q if offer is None else offer
        if type(q) is not int or q not in q_tiers():
            raise InvalidBudgetVector(f"unregistered LLaDA offer {q!r}")
        # Up to projection only CombinedRequest's one-shot resample set can change.
        # The real controller is advanced exactly once, and verifies the entire quote.
        preview = copy(self.ctrl)
        preview.resampled_blocks = self.ctrl.resampled_blocks.copy()
        preview.q = q
        preview.backend = _Capture() if build_projection else _ROWS_ONLY
        try:
            preview.step()
        except _Planned as quote:
            data = quote.args[0]
            rows, sampled, phase = data[:3]
            if offer is not None:
                uses_tail = any(p >= self.head+B for p in rows)
                if uses_tail and q <= B:
                    raise InvalidBudgetVector(f"{self.spec.request_id!r} must settle parked EOS debt with Q64")
                if q == 2*B and not uses_tail and not permit_head_only_2b:
                    raise InvalidBudgetVector(f"{self.spec.request_id!r} cannot execute a two-block projection")
            if not build_projection:
                return BudgetQuote(rows, sampled, phase, self.ctrl.version)
            inputs, keys, end = data[3:]
            return Projection(rows, sampled, phase, inputs, keys, end,
                              tuple(sorted(self.ctrl.dirty.intersection(rows))),
                              self.spec.request_id, self.ctrl.version, q)
        raise RuntimeError("Frozen step did not request a projection")

    def finish(self, call, logits, *, sampled_scores=None):
        if (call.request_id != self.spec.request_id or call.revision != self.ctrl.version
                or self.ctrl.done or self.ctrl.failed):
            raise InvalidBudgetVector("projection quote has no matching live state revision")
        head_start = self.head
        gate_rows = ()
        if self.observe_spawn:
            head = self.ctrl.block(head_start)
            full = set(range(head.start, head.start+head.size))
            if full.issubset(call.rows) and head.masks.issubset(call.sampled):
                gate_rows = tuple(sorted(head.masks))
        self.ctrl.q = call.requested_q
        self.ctrl.backend = payment = _Payment(call, logits, gate_rows=gate_rows,
                                               sampled_scores=sampled_scores)
        try:
            self.last_event = event = self.ctrl.step()
            if (not payment.used or event["rows"] != list(call.rows)
                    or event["offer"] != call.requested_q or self.ctrl.version != call.revision+1):
                raise RuntimeError("Frozen controller did not consume the paid wave")
        finally:
            # Do not pin a previous full-vocabulary batch via a sliced logits tensor.
            self.ctrl.backend = None
        self.spawn_fired = payment.spawn_fired if self.head == head_start else None
        return {p: new for p, _, new in event["updates"]}, bool(event["retired"])

    @property
    def dirty(self):
        return self.ctrl.dirty

    @property
    def done(self):
        return self.ctrl.done

    @property
    def tokens(self):
        return self.ctrl.tokens

    @property
    def stop_reason(self):
        return "eos" if self.tokens and self.tokens[-1] in self.eos_ids else "max_new_tokens"
