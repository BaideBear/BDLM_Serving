"""Finite FIFO: cover the evaluation split first, then cycle to full batches."""

MIN_REQUESTS = {16: 16, 32: 32, 64: 250, 128: 500, 256: 1000}


def measurement_count(unique_count, batch):
    if type(unique_count) is not int or unique_count <= 0:
        raise ValueError("the evaluation split must be nonempty")
    if type(batch) is not int or batch not in MIN_REQUESTS:
        raise ValueError("unsupported batch")
    count = max(unique_count, MIN_REQUESTS[batch])
    return (count + batch - 1) // batch * batch


def measurement_rows(unique_count, batch):
    """Yield (request ordinal, frozen question index, include in quality)."""
    for ordinal in range(measurement_count(unique_count, batch)):
        yield ordinal, ordinal % unique_count, ordinal < unique_count
