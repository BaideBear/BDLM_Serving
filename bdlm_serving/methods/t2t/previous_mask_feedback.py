"""Prefix quota from the previous paid MASK observations, before sampling filters."""
from dataclasses import dataclass
import math

from .budget_family import Law


def _scope(tick, scope):
    if (type(tick) is not int or tick < 0 or not isinstance(scope, tuple) or not scope
            or any(type(n) is not int or n < 0 for n in scope)):
        raise ValueError("Expected tick and a nonempty tuple of active block/context IDs")


@dataclass(frozen=True)
class MaskConfidence:
    tick: int
    scope: tuple
    count: int
    mean: float

    def __post_init__(self):
        _scope(self.tick, self.scope)
        if type(self.count) is not int or self.count < 1 or not 0 <= self.mean <= 1:
            raise ValueError("Invalid measured MASK confidence")


def mask_observation(logits, mask_offsets, *, tick, scope):
    """Offsets index already sampled paid rows; eligibility is from before this call.

    Active scope changes on head/tail membership or external encoder context changes.
    Logits must be raw, before temperature, top-k, acceptance or renoising. An
    observer must never call the model or the RNG to fill in missing rows.
    """
    _scope(tick, scope)
    ix = tuple(mask_offsets)
    if not ix:
        return None
    import torch
    if (logits.ndim != 3 or logits.shape[0] != 1 or not logits.is_floating_point()
            or any(type(i) is not int or not 0 <= i < logits.shape[1] for i in ix)
            or len(set(ix)) != len(ix)):
        raise ValueError("Invalid offsets in measured request logits")
    with torch.no_grad():
        x = logits[0].index_select(0, torch.tensor(ix, device=logits.device)).float()
        # Use centered logits: exp(max)/sum(exp) is 1/sum(exp(x-max)).
        peak = x.amax(dim=-1, keepdim=True)
        mean = (x.sub_(peak).exp_().sum(-1).reciprocal()).mean().item()
    return MaskConfidence(tick, scope, len(ix), mean)


def _room(q, b, dirty_count):
    if (type(q) is not int or type(b) is not int or b < 1 or not 0 < q <= 2*b
            or type(dirty_count) is not int or dirty_count < 0):
        raise ValueError("Invalid physical budget")
    return min(b, max(0, q-dirty_count))


def _quota(room, source):
    if room < 2 or source is None:
        return Law(0, 1)
    seats = min(room-1, math.floor(room*(1-source.mean)+.5))
    return Law(seats, room)


def law_from_previous(q, b, dirty_count, *, tick, scope, previous):
    """Strict baseline: only the immediately preceding physical forward may contribute."""
    _scope(tick, scope)
    room = _room(q, b, dirty_count)
    if previous is not None and not isinstance(previous, MaskConfidence):
        raise ValueError("Invalid feedback")
    source = previous if previous and previous.tick == tick-1 and previous.scope == scope else None
    return _quota(room, source)


class PendingMaskFeedback:
    """One request, one sampling observation, usable once in its original scope.

    Call select before ordinary allocation, observed after sampling (including
    when it sampled no unresolved rows), and invalidate after verification,
    context change or termination. A pure writeback need not clear the result.
    """
    def __init__(self):
        self._pending = None
        self._last_event = (-1, -1)

    def _event(self, tick, phase):
        if type(tick) is not int or tick < 0 or (tick, phase) <= self._last_event:
            raise ValueError("Feedback events must follow decision, observation, invalidation order")
        self._last_event = (tick, phase)

    def observed(self, observation, *, tick, scope):
        _scope(tick, scope)
        if observation is not None and (not isinstance(observation, MaskConfidence)
                or (observation.tick, observation.scope) != (tick, scope)):
            raise ValueError("Observation does not belong to this sampling call")
        self._event(tick, 1)
        self._pending = observation

    def invalidate(self, *, tick):
        # Verification, encoding and request termination may share a forward.
        if type(tick) is int and (tick, 2) == self._last_event:
            return
        self._event(tick, 2)
        self._pending = None

    def select(self, q, b, dirty_count, *, tick, scope, warm):
        _scope(tick, scope)
        room = _room(q, b, dirty_count)
        if type(warm) is not bool:
            raise ValueError("Expected warm eligibility from the request before selection")
        self._event(tick, 0)
        if self._pending and self._pending.scope != scope:
            self._pending = None
        source = None
        if warm and room >= 2:
            source, self._pending = self._pending, None
        return _quota(room, source), source
