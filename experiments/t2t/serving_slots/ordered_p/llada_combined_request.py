"""Fixed-offer candidate; paired GPU scores for the two factors remain separate."""
from .llada_fixed_eos import PaidEOSRequest
from .llada_fixed_request import OrderedBackend
from .llada_open32 import Law
from .llada_v5_2b import P


class CombinedRequest(PaidEOSRequest):
    """One KV bank and one edit ledger for ordinary, joint and EOS calls."""

    def __init__(self, *args, **kwargs):
        self.resampled_blocks = set()
        super().__init__(*args, **kwargs)

    def _call(self, rows, sampled, phase, *, head_rows=(), tail_rows=(), **kwargs):
        if phase == "dense_joint":
            take = set(sampled)
            for block_rows in (head_rows, tail_rows):
                if not block_rows or not take.isdisjoint(block_rows):
                    continue
                start = block_rows[0]
                dirty = self.dirty.intersection(block_rows)
                if dirty and start not in self.resampled_blocks:
                    take.update(dirty)
                    self.resampled_blocks.add(start)
            # Only the sampler selection changes, never the physical projection.
            sampled = tuple(r for r in rows if r in take)
        return super()._call(rows, sampled, phase, head_rows=head_rows,
                             tail_rows=tail_rows, **kwargs)


def open_combined_request(model, prompt, offer, cap, mask_id, eos_ids):
    return CombinedRequest(OrderedBackend(model, len(prompt) + cap), prompt, offer=offer,
                           cap=cap, law=Law(*P), mask_id=mask_id, eos_ids=eos_ids)
