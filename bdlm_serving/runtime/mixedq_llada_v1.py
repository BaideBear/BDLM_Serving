"""Split the sealed LLaDA controller at its projection boundary for SRT batching."""
from copy import copy
from dataclasses import dataclass

from experiments.t2t.serving_slots.ordered_p.llada_combined_request import CombinedRequest
from experiments.t2t.serving_slots.ordered_p.llada_fixed_request import select_edits
from experiments.t2t.serving_slots.ordered_p.llada_open32 import B, Law, Request


@dataclass(frozen=True)
class Projection:
    rows: tuple
    sampled: tuple
    phase: str
    inputs: tuple
    keys: frozenset
    end: int
    paid_dirty: tuple


class _Planned(Exception):
    pass


class _Boundary(Request):
    """After CombinedRequest adds one-shot resamples, before Request projects."""

    def _call(self, rows, sampled, phase, **kw):
        self.backend.sampling = (tuple(sampled), phase)
        return super()._call(rows, sampled, phase, **kw)


class _Controller(CombinedRequest, _Boundary):
    pass


class _Capture:
    def project(self, rows, inputs, clean, end):
        sampled, phase = self.sampling
        raise _Planned((rows, sampled, phase, tuple(inputs), frozenset(clean), end))


class _Payment:
    def __init__(self, call, logits, *, prefill=False):
        self.call, self.logits = call, logits
        self.sampling = ((), "prefill") if prefill else None
        self.used = False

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
        select = [rows.index(p) for p in sampled]
        scores = logits[select].float()
        token = scores.argmax(-1, keepdim=True)
        conf = scores.softmax(-1).gather(-1, token)
        return select_edits(sampled, old_ids, token.T, conf.T, mask_id)


class FrozenState:
    def __init__(self, spec, mask_id, eos_ids, vocab_size):
        if (not spec.request_id or not spec.prompt_ids or mask_id in spec.prompt_ids
                or spec.q not in (4, 8, 16, 32, 64) or spec.max_new_tokens < 1
                or not eos_ids or mask_id in eos_ids or any(type(t) is not int or
                not 0 <= t < vocab_size for t in (*spec.prompt_ids, *eos_ids, mask_id))):
            raise ValueError("Invalid frozen request")
        self.spec, self.mask_id, self.eos_ids = spec, mask_id, tuple(eos_ids)
        self.origin = len(spec.prompt_ids)
        self.ctrl = None
        self.last_event = None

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
                                      frozenset(rows), end, ()), None, prefill=True)
        self.ctrl = _Controller(prepaid, self.spec.prompt_ids, offer=self.spec.q,
                                cap=self.spec.max_new_tokens, law=Law(1, 8),
                                mask_id=self.mask_id, eos_ids=self.eos_ids)
        if not prepaid.used:
            raise RuntimeError("Frozen controller did not consume the prefill")

    def select(self):
        if not self.ctrl or self.ctrl.done or self.ctrl.failed:
            raise RuntimeError("Cannot quote an inactive request")
        # Up to projection only CombinedRequest's one-shot resample set can change.
        # The real controller is advanced exactly once, and verifies the entire quote.
        preview = copy(self.ctrl)
        preview.resampled_blocks = self.ctrl.resampled_blocks.copy()
        preview.backend = _Capture()
        try:
            preview.step()
        except _Planned as quote:
            rows, sampled, phase, inputs, keys, end = quote.args[0]
            return Projection(rows, sampled, phase, inputs, keys, end,
                              tuple(sorted(self.ctrl.dirty.intersection(rows))))
        raise RuntimeError("Frozen step did not request a projection")

    def finish(self, call, logits):
        self.ctrl.backend = payment = _Payment(call, logits)
        try:
            self.last_event = event = self.ctrl.step()
            if not payment.used or event["rows"] != list(call.rows):
                raise RuntimeError("Frozen controller did not consume the paid wave")
        finally:
            # Do not pin a previous full-vocabulary batch via a sliced logits tensor.
            self.ctrl.backend = None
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
