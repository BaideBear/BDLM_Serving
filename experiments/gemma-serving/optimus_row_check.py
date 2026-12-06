"""Qualification-only comparison at the Gemma decoder input boundary."""
from operator import index


def verify_decoder_positions(*, plan_buffer, n, position_base, observed_positions):
    """Compare one request's upstream block-local plan to its packed position IDs.

    Use the unmodified output buffer of fill_processing_buffers. The second
    input must come from the decoder batch after packing, not its plan.
    position_base includes any prompt/canvas offset in the decoder's IDs.
    This check never supplies rows to the model.
    """
    n = index(n)
    if not 0 < n <= len(plan_buffer):
        raise ValueError(f"invalid upstream plan length {n}")
    expected = tuple(index(position_base) + index(p) for p in plan_buffer[:n])
    observed = tuple(map(index, observed_positions))
    if observed != expected:
        raise ValueError(f"Optimus plan {expected} != decoder positions {observed}")
