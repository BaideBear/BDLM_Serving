"""Request state for fixed, head-only LLaDA 2.1 ordinary offers.

The frozen selector makes the physical row and sampler decisions. This state
owns token revisions, paid KV debt, and retirement, but cannot run a model.
"""

from dataclasses import dataclass

from bdlm_serving.methods.t2t.active_coverage import OrdinaryCall
from bdlm_serving.methods.t2t.llada_ordinary_plan import B, select
from bdlm_serving.methods.t2t.unified_rows import Block

HEAD_OFFERS = (4, 8, 16, 32)
MAX_STALLED_CALLS = 8 * B + 2


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    prompt_ids: tuple[int, ...]
    q: int
    max_new_tokens: int


def ordinary_proposals(logits):
    """Checkpoint's temperature-zero draft and confidence, on measured rows."""
    import torch

    draft = logits.argmax(dim=-1, keepdim=True)
    confidence = torch.softmax(logits, dim=-1).gather(-1, draft)
    return tuple(zip(draft.flatten().tolist(), confidence.flatten().tolist()))


class RequestState:
    def __init__(self, spec, mask_id, eos_ids, vocab_size):
        if (
            not spec.request_id or not spec.prompt_ids
            or type(spec.q) is not int or spec.q not in HEAD_OFFERS
            or type(spec.max_new_tokens) is not int or spec.max_new_tokens < 1
        ):
            raise ValueError("Expected a nonempty prompt, positive cap and registered head offer")
        self.eos_ids = frozenset(eos_ids)
        if (
            not self.eos_ids or mask_id in self.eos_ids or mask_id in spec.prompt_ids
            or any(type(t) is not int or not 0 <= t < vocab_size
                   for t in (*spec.prompt_ids, *self.eos_ids, mask_id))
        ):
            raise ValueError("Invalid prompt, MASK, or EOS ids")
        self.spec = spec
        self.mask_id = mask_id
        self.vocab_size = vocab_size
        self.origin = len(spec.prompt_ids)
        self.end = self.origin + spec.max_new_tokens
        self.ids = list(spec.prompt_ids) + [mask_id] * spec.max_new_tokens
        self.head = self.origin // B * B
        self.cached_end = 0
        self.dirty = set()
        self.tokens = []
        self.stop_reason = None
        self.stalled = 0

    @property
    def done(self):
        return self.stop_reason is not None and not self.dirty

    def finish_prefill(self, end):
        if self.cached_end >= self.origin or end != min(self.cached_end + B, self.origin):
            raise RuntimeError("Prefill must project the next real prompt block")
        self.cached_end = end

    def select(self):
        if self.cached_end < self.origin or self.done or self.stalled >= MAX_STALLED_CALLS:
            raise RuntimeError("Request not ready or no head retired within 258 paid calls")
        lo, hi = max(self.origin, self.head), min(self.end, self.head + B)
        masks = {p for p in range(lo, hi) if self.ids[p] == self.mask_id}
        head = Block(lo, hi - lo, masks, self.dirty, range(lo, min(hi, self.cached_end)))
        _, call, _ = select(
            self.spec.q, head, stopping=self.stop_reason is not None,
            generated_eos=any(t in self.eos_ids for t in self.ids[lo:hi]),
        )
        if not call.rows:
            raise RuntimeError("Ready request selected no rows")
        self.next_cached_end(call)
        return call

    def next_cached_end(self, call):
        end = max(self.cached_end, call.rows[-1] + 1)
        if tuple(p for p in call.rows if p >= self.cached_end) != tuple(range(self.cached_end, end)):
            raise RuntimeError("Projection would expose an uninitialized KV hole")
        return end

    def finish_call(self, call: OrdinaryCall, proposals):
        """Publish a successful forward and apply only its measured samples."""
        if call != self.select() or len(proposals) != len(call.sampled):
            raise RuntimeError("Stale call or mismatch between measured rows and proposals")
        if any(type(t) is not int or not 0 <= t < self.vocab_size or not 0 <= c <= 1
               for t, c in proposals):
            raise RuntimeError("Invalid measured sampler output")
        old = {p: self.ids[p] for p in call.sampled}
        measured = dict(zip(call.sampled, proposals))
        masks = tuple(p for p in call.sampled if old[p] == self.mask_id)
        # One B32 block is active. Ties use the first measured MASK row.
        accepted = {p for p in masks if measured[p][1] > .9}
        if masks and not accepted:
            accepted.add(max(masks, key=lambda p: measured[p][1]))
        self.cached_end = self.next_cached_end(call)
        self.dirty.difference_update(call.rows)
        changed = {}
        for p, (draft, confidence) in measured.items():
            if draft != old[p] and (p in accepted or (p not in masks and confidence > .5)):
                self.ids[p] = changed[p] = draft
        self.dirty.update(changed)

        lo, hi = max(self.origin, self.head), min(self.end, self.head + B)
        retired = False
        if self.cached_end >= hi and not self.dirty and self.mask_id not in self.ids[lo:hi]:
            block = self.ids[lo:hi]
            eos = next((i for i, token in enumerate(block) if token in self.eos_ids), None)
            self.tokens.extend(block if eos is None else block[:eos + 1])
            self.head = hi
            retired = True
            if eos is not None:
                self.stop_reason = "eos"
            elif hi == self.end:
                self.stop_reason = "max_new_tokens"
        self.stalled = 0 if retired else self.stalled + 1
        return changed, retired
