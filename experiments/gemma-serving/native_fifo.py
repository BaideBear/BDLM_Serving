"""Finite FIFO driver for native request backends, importable without torch.

``advance`` is a completed-work boundary, not necessarily one decoder forward.
Backends must report physical decoder calls and request participations separately.
The native Transformers request backend supports one active request; testing this
driver with a wider backend does not qualify SGLang native batching or BS64.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from time import monotonic_ns, sleep
from typing import Any, Protocol


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class NativeRequest:
    rid: str
    input_ids: tuple[int, ...]
    seed: int
    max_new_tokens: int = 512
    arrival_ns: int = 0

    def __post_init__(self):
        if not isinstance(self.rid, str) or not self.rid:
            raise ValueError("a nonempty request ID is required")
        if (not isinstance(self.input_ids, tuple) or not self.input_ids
                or any(type(x) is not int or x < 0 for x in self.input_ids)):
            raise ValueError("input_ids must be a nonempty tuple of token IDs")
        _integer(self.seed, "seed")
        if self.seed >= 1 << 63:
            raise ValueError("seed must be below 2**63")
        _integer(self.max_new_tokens, "max_new_tokens", 1)
        if self.max_new_tokens % 256:
            raise ValueError("native full-canvas accounting requires a cap divisible by 256")
        _integer(self.arrival_ns, "arrival_ns")


@dataclass(frozen=True)
class NativeResult:
    rid: str
    output_ids: tuple[int, ...]
    committed_tokens: int
    stop: str
    decoder_forwards: int
    decoder_q: int
    generation_encoder_forwards: int
    generation_encoder_q: int
    prefill_q: int
    # Native dense canvases start as random vocabulary IDs. Do not fabricate a
    # Mixed-Q MASK->token ledger from output length or accepted-canvas counts.
    decoder_m2t: int | None = None

    def __post_init__(self):
        if (not isinstance(self.rid, str) or not self.rid
                or not isinstance(self.output_ids, tuple)
                or (not self.output_ids and self.stop != "eos")
                or any(type(x) is not int or x < 0 for x in self.output_ids)):
            raise ValueError("invalid completed request identity or token IDs")
        if self.stop not in ("eos", "cap"):
            raise ValueError("only successful EOS/cap terminals count as completed")
        for name in ("committed_tokens", "generation_encoder_forwards",
                     "generation_encoder_q", "prefill_q"):
            _integer(getattr(self, name), name)
        _integer(self.decoder_forwards, "decoder_forwards", 1)
        _integer(self.decoder_q, "decoder_q", 1)
        if self.committed_tokens > len(self.output_ids):
            raise ValueError("committed token count exceeds delivered IDs")
        if self.decoder_m2t is not None:
            _integer(self.decoder_m2t, "decoder_m2t")


@dataclass(frozen=True)
class NativeWave:
    completed: tuple[NativeResult, ...]
    decoder_q: int
    # One element per *physical decoder forward*, including forwards of requests
    # that have yet to terminate. Never use client inflight count for this field.
    decoder_active_counts: tuple[int, ...]
    decoder_m2t: int | None = None

    def __post_init__(self):
        if (not isinstance(self.completed, tuple)
                or any(not isinstance(x, NativeResult) for x in self.completed)):
            raise ValueError("completed must contain NativeResult objects")
        _integer(self.decoder_q, "decoder_q")
        if (not isinstance(self.decoder_active_counts, tuple)
                or any(type(n) is not int or n < 1 for n in self.decoder_active_counts)):
            raise ValueError("one positive occupancy is required per decoder forward")
        if bool(self.decoder_q) != bool(self.decoder_active_counts):
            raise ValueError("decoder Q and physical forwards must both be present")
        if self.decoder_m2t is not None:
            _integer(self.decoder_m2t, "decoder_m2t")


class NativeBackend(Protocol):
    max_active: int
    identity: dict[str, Any]

    def open(self, request: NativeRequest) -> Any: ...
    def advance(self, active: tuple[Any, ...]) -> NativeWave: ...
    def release(self, handle: Any) -> None: ...
    def synchronize(self) -> None: ...


def run_fifo(requests, backend: NativeBackend, *, max_active=1,
             clock=monotonic_ns, sleeper=sleep, progress=None, prefill_block=None,
             prefill_min_block=False):
    """Run a finite ordered arrival queue, refilling before the next dispatch.

    Loading/tokenization happen before this function. All admission, prefill,
    generation, release/refill and drain work is inside the measurement. An
    exception invalidates the run; it is never returned as successful throughput.
    ``advance`` must return only after its reported GPU work has completed.
    """
    requests = tuple(requests)
    if prefill_block is not None:
        _integer(prefill_block, "prefill_block", 1)
    _integer(max_active, "max_active", 1)
    if max_active > backend.max_active:
        raise ValueError(f"{backend.identity['backend']} supports at most "
                         f"{backend.max_active} active request(s); requested {max_active}")
    if (not requests or any(not isinstance(r, NativeRequest) for r in requests)
            or len({r.rid for r in requests}) != len(requests)):
        raise ValueError("a nonempty queue of unique NativeRequest objects is required")
    if any(b.arrival_ns < a.arrival_ns for a, b in zip(requests, requests[1:])):
        raise ValueError("arrivals must be ordered; the driver never sorts or overtakes")
    pending = deque(requests)
    request_by_id = {r.rid: r for r in requests}
    active, records, results, dispatches = {}, {}, {}, []
    occupancy = Counter()
    total_q = participations = forwards = 0
    m2t = 0
    m2t_known = True
    backend.synchronize()
    epoch = clock()
    try:
        while pending or active:
            now = clock() - epoch
            if not active and pending[0].arrival_ns > now:
                sleeper((pending[0].arrival_ns - now) / 1e9)
                continue
            admitted = []
            while pending and pending[0].arrival_ns <= clock() - epoch and len(active) < max_active:
                request = pending.popleft()
                records[request.rid] = dict(arrival_ns=request.arrival_ns,
                                            admitted_ns=clock() - epoch)
                active[request.rid] = backend.open(request)
                admitted.append(request.rid)
            if not active:
                continue
            live_ids = tuple(active)
            wave = backend.advance(tuple(active.values()))
            if not isinstance(wave, NativeWave):
                raise TypeError("advance must return NativeWave")
            if not wave.decoder_active_counts and not (
                getattr(backend, "allow_completion_only", False) and wave.completed
            ):
                raise RuntimeError("backend made no decoder progress")
            if any(n > len(active) for n in wave.decoder_active_counts):
                raise RuntimeError("physical decoder occupancy exceeds admitted requests")
            done_ids = tuple(x.rid for x in wave.completed)
            if len(set(done_ids)) != len(done_ids) or not set(done_ids) <= active.keys():
                raise RuntimeError("duplicate or foreign completion")
            for result in wave.completed:
                request = request_by_id[result.rid]
                prompt_q = len(request.input_ids)
                if prefill_block is not None:
                    prompt_q -= prompt_q % prefill_block
                    if prefill_min_block:
                        prompt_q = max(prefill_block, prompt_q)
                if (result.prefill_q != prompt_q
                        or len(result.output_ids) > request.max_new_tokens
                        or (result.stop == "cap" and len(result.output_ids) != request.max_new_tokens)):
                    raise RuntimeError("completion differs from its prompt/cap contract")
            occupancy.update(wave.decoder_active_counts)
            total_q += wave.decoder_q
            participations += sum(wave.decoder_active_counts)
            forwards += len(wave.decoder_active_counts)
            m2t_known &= wave.decoder_m2t is not None
            m2t += wave.decoder_m2t or 0
            dispatches.append(dict(active=live_ids, admitted=tuple(admitted), completed=done_ids,
                                   decoder_forwards=len(wave.decoder_active_counts),
                                   decoder_m2t=wave.decoder_m2t,
                                   decoder_q=wave.decoder_q,
                                   decoder_participations=sum(wave.decoder_active_counts)))
            for result in wave.completed:
                # Record completion before freeing the lane; release cost is
                # still included in total wall time, and precedes the next refill.
                records[result.rid]["finished_ns"] = clock() - epoch
                backend.release(active[result.rid])
                del active[result.rid]
                results[result.rid] = result
            if progress is not None:
                progress(dict(completed=len(results), total=len(requests),
                              decoder_forwards=forwards, active=len(active),
                              pending=len(pending), wall_seconds=(clock() - epoch) / 1e9))
        backend.synchronize()
        elapsed_ns = clock() - epoch
        if elapsed_ns <= 0:
            raise RuntimeError("nonpositive measurement duration")
        if (sum(r.decoder_q for r in results.values()) != total_q
                or sum(r.decoder_forwards for r in results.values()) != participations):
            raise RuntimeError("request ledgers and physical decoder ledger disagree")
        if m2t_known and (any(r.decoder_m2t is None for r in results.values())
                          or sum(r.decoder_m2t for r in results.values()) != m2t):
            raise RuntimeError("request and wave M2T ledgers disagree")
    finally:
        # Native backend has no in-flight asynchronous work. For other backends,
        # release must cancel/wait before returning.
        try:
            backend.synchronize()
        finally:
            for handle in active.values():
                backend.release(handle)
    count = len(results)
    delivered = sum(r.committed_tokens for r in results.values())
    seconds = elapsed_ns / 1e9
    input_digest = sha256(json.dumps(
        [asdict(r) for r in requests], sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    return dict(
        schema="gemma-native-fifo-v1", backend=dict(backend.identity),
        input_manifest_sha256=input_digest,
        max_active_limit=max_active, completed_requests=count, wall_seconds=seconds,
        requests_per_second=count / seconds, committed_non_special_tokens=delivered,
        committed_tokens_per_second=delivered / seconds,
        decoder_forwards=forwards, decoder_query_rows=total_q,
        decoder_request_participations=participations,
        mean_decoder_q_per_participation=total_q / participations,
        decoder_q_per_physical_forward=total_q / forwards,
        decoder_m2t=m2t if m2t_known else None,
        decoder_m2t_per_physical_forward=m2t / forwards if m2t_known else None,
        m2t_status="observed" if m2t_known else "unavailable; no equivalent MASK->token ledger",
        request_macro_committed_tokens_per_generation_forward=sum(
            r.committed_tokens / (r.decoder_forwards + r.generation_encoder_forwards)
            for r in results.values()) / count,
        decoder_occupancy_histogram=dict(sorted(occupancy.items())),
        generation_encoder_request_forwards=sum(r.generation_encoder_forwards for r in results.values()),
        generation_encoder_query_rows=sum(r.generation_encoder_q for r in results.values()),
        prompt_prefill_query_rows=sum(r.prefill_q for r in results.values()),
        truncations=sum(r.stop == "cap" for r in results.values()),
        request_order=tuple(r.rid for r in requests), requests=records,
        results=tuple(asdict(results[r.rid]) for r in requests), dispatches=tuple(dispatches),
    )


def run_warmed_fifo(warmup, measurement, backend, *, max_active=1, **clock_options):
    """Use separate request/KV lifetimes and the matrix's warmup count contract."""
    warmup, measurement = tuple(warmup), tuple(measurement)
    if len(warmup) < max(256, 2 * max_active):
        raise ValueError("matrix warmup requires max(256, 2*BS) separate requests")
    if {r.rid for r in warmup} & {r.rid for r in measurement}:
        raise ValueError("warmup and measurement request IDs must be disjoint")
    warmed = run_fifo(warmup, backend, max_active=max_active, **clock_options)
    measured = run_fifo(measurement, backend, max_active=max_active, **clock_options)
    return dict(warmup=warmed, measurement=measured)
