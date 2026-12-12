"""Finite FIFO: cover the evaluation split first, then cycle to full batches."""

from heapq import nlargest
import os

MIN_REQUESTS = {1: 16, 2: 16, 4: 16, 8: 16, 16: 16, 32: 32, 64: 250, 128: 500, 256: 1000}


def resident_kv_bound(prompt_lengths, batch, cap, *, alignment=1):
    """Bound any live subset of a finite FIFO, regardless of completion order."""
    if any(type(n) is not int or n <= 0 for n in (batch, cap, alignment)):
        raise ValueError("invalid live width, cap, or KV alignment")
    lengths = tuple(prompt_lengths)
    if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("expected nonempty positive prompt lengths")
    return sum(nlargest(batch, ((n + cap + alignment - 1) // alignment * alignment
                               for n in lengths)))


def quality_speed_queue():
    return os.environ.get("BDLM_QUALITY_SPEED_QUEUE") == "1"


def measurement_count(unique_count, batch):
    if type(unique_count) is not int or unique_count <= 0:
        raise ValueError("the evaluation split must be nonempty")
    if type(batch) is not int or batch not in MIN_REQUESTS:
        raise ValueError("unsupported batch")
    if quality_speed_queue():
        return unique_count if batch < 16 else max(unique_count, 512)
    if batch < 16 and os.environ.get("MIXEDQ_MEASUREMENT_COUNT"):
        count = int(os.environ["MIXEDQ_MEASUREMENT_COUNT"])
        if count <= 0 or count % batch:
            raise ValueError("tiny-batch measurement count must be a positive multiple of batch")
        return count
    count = max(unique_count, MIN_REQUESTS[batch])
    return (count + batch - 1) // batch * batch


def measurement_rows(unique_count, batch):
    """Yield (request ordinal, frozen question index, include in quality)."""
    for ordinal in range(measurement_count(unique_count, batch)):
        yield ordinal, ordinal % unique_count, ordinal < unique_count
