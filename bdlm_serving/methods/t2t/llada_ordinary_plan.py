"""Live block admission for the shared LLaDA ordinary request."""
from dataclasses import dataclass
from fractions import Fraction

from .active_coverage import ordinary_call
from .budget_family import Law, Plan

B = 32


@dataclass(frozen=True)
class LastAcceptance:
    tick: int
    head_start: int
    context: int
    sampled_masks: int
    accepted_masks: int

    def eligible(self, tick, head_start, context, at):
        if not 0 <= self.accepted_masks <= self.sampled_masks:
            raise ValueError("Invalid measured MASK acceptance counts")
        return ((self.tick, self.head_start, self.context) == (tick - 1, head_start, context)
                and self.sampled_masks > 0 and self.accepted_masks >= at * self.sampled_masks)


@dataclass(frozen=True)
class Profile:
    prefix: Law = Law(0, 1)
    open_at: Fraction = Fraction(4, 5)
    veto_generated_eos: bool = True
    open_signal: str = "cumulative"

    def __post_init__(self):
        if not isinstance(self.prefix, Law) or not isinstance(self.open_at, Fraction):
            raise ValueError("Use an explicit law and rational acceptance gate")
        if not 0 <= self.open_at <= 1 or type(self.veto_generated_eos) is not bool:
            raise ValueError("Invalid opening profile")
        if self.open_signal not in ("cumulative", "last_acceptance"):
            raise ValueError("Invalid opening signal")


def select(q, head, tail=None, *, admitted=False, generated_eos=False,
           stopping=False, profile=Profile(), previous=None, tick=0, context=0):
    """One selected plan, a measured-logit sample set, and the opening decision."""
    if q not in (4, 8, 16, 32, 64):
        raise ValueError("Unregistered physical offer")
    if admitted and tail is None:
        raise ValueError("Admitted tail must be supplied")
    open_signal = ((head.size - len(head.masks)) >= profile.open_at * head.size
                   if profile.open_signal == "cumulative" else
                   previous is not None and previous.eligible(tick, head.start, context, profile.open_at))
    sampling = not stopping
    opened_now = (
        sampling and tail is not None and not admitted and q >= head.size + tail.size
        and q == 2 * B and bool(head.masks) and len(head.resident) == head.size
        and open_signal
        and not (profile.veto_generated_eos and generated_eos)
    )
    if opened_now and (tail.dirty or tail.resident or len(tail.masks) != tail.size):
        raise ValueError("Opening must admit a fresh successor")
    blocks = (head, tail) if admitted or opened_now else (head,)
    masks = set().union(*(x.masks for x in blocks))
    resident = set().union(*(x.resident for x in blocks))
    call = ordinary_call(
        q, B, blocks, sampling_open=sampling and bool(masks), law=profile.prefix,
        frontier_width=min(q, B), separate_first_visits=False, resample_paid=False,
        allow_subblock_full=False,
    )
    dirty = set(call.paid_dirty)
    selected = set(call.rows) - dirty
    sampled_masks = selected & masks
    # Plan roles partition physical Q. Full-mode resolved rows are not optional
    # prefix seats and are reported separately in the request receipt.
    cold = tuple(sorted(sampled_masks - resident))
    warm = tuple(sorted(sampled_masks & resident))
    resolved = tuple(sorted(selected - masks))
    plan = Plan(call.rows, call.paid_dirty, cold, warm, resolved, not call.sampled)
    return plan, call, opened_now
