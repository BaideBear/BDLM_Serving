"""Opt-in Gemma request contract for externally supplied decoder budgets."""

from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import (
    AblationRequest, B, CombinedRequest, HeadTick, TIERS,
)

from .mixedq_budget_input import InvalidBudgetVector
from .mixedq_gemma import GEMMA_DYNAMIC_CONTRACT as CONTRACT


def projected_visibility(req, states, positions):
    """Return prior physical rows visible now, and the active blocks' dirty addresses."""
    base = req.origin+B*req.ordinal
    end = base+B*len(states)
    dirty = {req.origin+B*canvas.ordinal+i for canvas in states for i in canvas.rows.dirty}
    paid = set(positions)
    visible = [p for p in req.bank.live if base <= p < end and (p not in dirty or p in paid)]
    return visible, dirty


class DynamicGemmaRequest(CombinedRequest):
    """Advance one paid step. Never chooses, expands, or retries a caller's offer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.stop_observer is None:
            self._initialize_single_b_stop()
        self.single_b_observer = self.stop_observer
        self.projection_offer = None
        self.verify_minimum = None

    def validate_offer(self, q):
        if self.status != "ready" or type(q) is not int or q not in TIERS:
            raise InvalidBudgetVector("expected a ready Gemma request and a registered Q")
        if self.rows.status == "incomplete":
            raise InvalidBudgetVector("Gemma denoising ended before full head coverage")
        if q == 2*B and self.cursor:
            raise InvalidBudgetVector("Q512 requires a zero verification cursor")
        if self.rebuild and (q < B or self.bank.live or self.cursor):
            raise InvalidBudgetVector("a promoted Gemma head requires a fresh full-canvas epoch payment")

    def step(self, q=None):
        q = self.fixed_q if q is None else q
        self.validate_offer(q)
        self.projection_offer = q
        try:
            return AblationRequest.step(self, q)
        finally:
            self.projection_offer = None

    def _advance(self, q):
        parked = self.tail is not None and q <= B
        tail = self.tail
        base = self.origin+B*self.ordinal
        self.stop_observer = self.single_b_observer if q == B else None
        if self.stop_observer is None:
            self.single_b_observer.observe(HeadTick(self.tick, self.ordinal, base, q), phase="absent")
        event = self._execute_offer(q, parked_successor=parked, verify_minimum=self.verify_minimum)
        verify = event.get("verify_range")
        if verify and verify[0] == 0 and 0 < self.cursor < B:
            self.verify_minimum = q
        if not self.cursor:
            self.verify_minimum = None
        event["parked_successor"] = tail.ordinal if parked else None
        return event

    def _project(self, states, positions):
        # Serial reference path. The SGLang adapter uses the same visibility
        # boundary against its absolute slot layout.
        bank = self.bank
        prior = bank.live
        visible, _ = projected_visibility(self, states, positions)
        bank.live = visible
        try:
            logits = super()._project(states, positions)
        except BaseException:
            bank.live = prior
            raise
        bank.live = sorted(set(prior).union(positions))
        return logits
