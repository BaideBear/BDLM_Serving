"""Drive an existing GPU FIFO with an independent clocked arrival producer."""

from collections import deque
from time import monotonic_ns

from online_stream import ArrivalFeed, StreamLedger


def run_trace(backend, trace, trace_sha256, requests, committed_ids, special_ids, *, cap, drain_end_ns):
    """Keep the backend's admission, wave advance, settlement, and release paths."""
    schedule = trace["requests"]
    times = [row["arrival_ns"] for row in schedule]
    if not times or not 0 <= times[0] <= times[-1] < drain_end_ns or times != sorted(times):
        raise ValueError("trace does not fit the FIFO window")
    if not 1 <= cap <= backend.max_active:
        raise ValueError("cap exceeds the configured FIFO")
    epoch = monotonic_ns()
    ledger = StreamLedger((row["rid"] for row in schedule), trace_sha256, special_ids, epoch)
    arrivals = ArrivalFeed(schedule, epoch, drain_end_ns)
    pending, active, emitted = deque(), {}, {}
    submitted = 0
    original_available = backend.driver.available()
    arrivals.start()
    try:
        while ledger.now() < drain_end_ns:
            if not active and not pending:
                if submitted == len(schedule):
                    break
                item = arrivals.take(wait=True)
                if item is None:
                    break
                pending.append(item)
            while (item := arrivals.take()) is not None:
                pending.append(item)
            while pending and len(active) < cap and ledger.now() < drain_end_ns:
                ordinal, at = pending.popleft()
                rid = schedule[ordinal]["rid"]
                ledger.submit(rid, at)
                submitted += 1
                active[rid] = backend.open(requests[rid])
                if ledger.now() <= drain_end_ns:
                    ledger.admit(rid)
                emitted[rid] = 0
            if not active or ledger.now() >= drain_end_ns:
                break
            wave = backend.advance(tuple(active.values()))
            at = ledger.now()
            if at > drain_end_ns:
                break
            for rid, live in active.items():
                tokens = committed_ids(live)
                start = emitted[rid]
                if len(tokens) < start:
                    raise RuntimeError(f"the backend retracted a committed prefix for {rid}")
                if len(tokens) > start:
                    ledger.emit(rid, tokens[start:], at)
                    emitted[rid] = len(tokens)
            for result in wave.completed:
                ledger.finish(result.rid, "ok", final_ids=result.output_ids, at_ns=at)
                backend.release(active.pop(result.rid))
                del emitted[result.rid]
    finally:
        arrivals.close()
        backend.synchronize()
        for live in active.values():
            backend.release(live)
        if backend.driver.available() != original_available:
            raise RuntimeError("the online window leaked an allocator lease")
    while (item := arrivals.take()) is not None:
        pending.append(item)
    for ordinal, at in pending:
        if at <= drain_end_ns:
            ledger.submit(schedule[ordinal]["rid"], at)
    for rid, row in ledger.rows.items():
        if row.finished is None:
            ledger.finish(rid, "timeout", at_ns=drain_end_ns)
    return ledger.receipt()
