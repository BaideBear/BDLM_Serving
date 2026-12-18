"""Drive an existing GPU FIFO with an independent clocked arrival producer."""

from collections import Counter, defaultdict, deque
from time import monotonic_ns

from online_stream import ArrivalFeed, StreamLedger


def advance_selected(backend, active, selected):
    if selected is None:
        return backend.advance(tuple(active.values()))
    full = backend.driver.live
    if tuple(map(id, full)) != tuple(id(live) for live in active.values()):
        raise RuntimeError("registered SDAR roster differs from allocated requests")
    shortened = [active[rid] for rid in selected]
    if not shortened or len(set(selected)) != len(shortened) or len(shortened) >= len(full):
        raise ValueError("expected a nonempty strict subset of active requests")
    backend.driver.live = shortened
    try:
        return backend.advance(tuple(shortened))
    finally:
        backend.driver.live = full


def run_trace(backend, trace, trace_sha256, requests, committed_ids, special_ids, *, cap, drain_end_ns, admission, profile=None):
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
    wave_profile = defaultdict(Counter)
    choose_decoder = getattr(admission, "decoder_group", None)
    original_available = backend.driver.available()
    def prompt_length(ordinal):
        return len(requests[schedule[ordinal]["rid"]].input_ids)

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
            now = ledger.now()
            limit, mode = admission.limit(now, pending, active, ledger.rows, prompt_length, cap - len(active))
            opened = 0
            for _ in range(limit):
                if ledger.now() >= drain_end_ns:
                    break
                ordinal, at = pending.popleft()
                rid = schedule[ordinal]["rid"]
                ledger.submit(rid, at)
                submitted += 1
                active[rid] = backend.open(requests[rid])
                if ledger.now() <= drain_end_ns:
                    ledger.admit(rid)
                emitted[rid] = 0
                opened += 1
            if not active or ledger.now() >= drain_end_ns:
                break
            track = profile is not None and profile[0] <= now < profile[1]
            if track:
                before_advance, prior_prefill = ledger.now(), profile[2]()
            selected = choose_decoder(now, active, ledger.rows) if choose_decoder is not None else None
            wave = advance_selected(backend, active, selected)
            at = ledger.now()
            if track:
                size = len(active)
                lower = 16 * ((size - 1) // 16)
                band = wave_profile[f"{lower + 1}-{lower + 16}"]
                prefill_ns = profile[2]() - prior_prefill
                band.update(waves=1, prefill_waves=int(prefill_ns > 0), opened=opened,
                            active_requests=size, queued_requests=len(pending),
                            decoder_active_requests=sum(wave.decoder_active_counts),
                            open_ns=before_advance - now, prefill_ns=prefill_ns,
                            decode_and_settle_ns=at - before_advance - prefill_ns,
                            decoder_q=wave.decoder_q, decoder_m2t=wave.decoder_m2t,
                            completions=len(wave.completed))
            admission.record(mode, opened, at - now)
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
            finished = []
            for result in wave.completed:
                ledger.finish(result.rid, "ok", final_ids=result.output_ids, at_ns=at)
                finished.append(active.pop(result.rid))
                del emitted[result.rid]
            if finished and hasattr(backend, "release_many"):
                backend.release_many(finished)
            else:
                for live in finished:
                    backend.release(live)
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
    receipt = {**ledger.receipt(), "admission_schedule": admission.report()}
    if profile is not None:
        receipt["wave_profile"] = dict(wave_profile)
    return receipt
