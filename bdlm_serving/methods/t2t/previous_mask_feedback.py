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


def law_from_previous(q, b, dirty_count, *, tick, scope, previous):
    """Use this law for this call only. Cold, drain, full cover and EOS keep priority."""
    _scope(tick, scope)
    if (type(q) is not int or type(b) is not int or b < 1 or not 0 < q <= 2*b
            or type(dirty_count) is not int or dirty_count < 0
            or previous is not None and not isinstance(previous, MaskConfidence)):
        raise ValueError("Invalid physical budget or feedback")
    room = min(b, max(0, q-dirty_count))
    if room < 2 or previous is None or previous.tick != tick-1 or previous.scope != scope:
        return Law(0, 1)
    seats = min(room-1, math.floor(room*(1-previous.mean)+.5))
    return Law(seats, room)
