"""Record visible generations at the same delivery boundary for each online adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic_ns


@dataclass
class RequestEvents:
    submitted: int | None = None
    admitted: int | None = None
    finished: int | None = None
    status: str | None = None
    chunks: list[tuple[int, int]] = field(default_factory=list)
    output: list[int] = field(default_factory=list)


class ArrivalFeed:
    """Queue submissions on the external clock while the serving loop is busy."""

    def __init__(self, schedule, epoch_ns, drain_end_ns):
        self.schedule = schedule
        self.epoch_ns = epoch_ns
        self.drain_end_ns = drain_end_ns
        self.incoming = SimpleQueue()
        self.done = Event()
        self.thread = Thread(target=self._publish, name="online-arrivals", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.done.set()
        self.thread.join()

    def _publish(self):
        for ordinal, row in enumerate(self.schedule):
            target = row["arrival_ns"] + self.epoch_ns
            while monotonic_ns() < target:
                if self.done.wait(max(0, (target - monotonic_ns()) / 1e9)):
                    return
            if self.done.is_set():
                return
            self.incoming.put((ordinal, monotonic_ns() - self.epoch_ns))

    def take(self, wait=False):
        try:
            if wait:
                remaining = self.epoch_ns + self.drain_end_ns - monotonic_ns()
                return self.incoming.get(timeout=max(0, remaining / 1e9))
            return self.incoming.get_nowait()
        except Empty:
            return None


class StreamLedger:
    """Adapters deliver irreversible token deltas and the final generated IDs."""

    def __init__(self, request_ids, trace_sha256, special_ids, epoch_ns, *, clock=monotonic_ns):
        self.rows = {rid: RequestEvents() for rid in request_ids}
        self.trace_sha256 = trace_sha256
        self.special_ids = frozenset(special_ids)
        self.epoch_ns = epoch_ns
        self.clock = clock

    def now(self):
        return self.clock() - self.epoch_ns

    def submit(self, rid, at_ns=None):
        row = self.rows[rid]
        if row.submitted is not None or row.finished is not None:
            raise ValueError(f"duplicate or late submission for {rid}")
        row.submitted = self.now() if at_ns is None else at_ns

    def admit(self, rid, at_ns=None):
        row = self.rows[rid]
        if row.submitted is None or row.admitted is not None or row.finished is not None:
            raise ValueError(f"invalid admission for {rid}")
        row.admitted = self.now() if at_ns is None else at_ns

    def emit(self, rid, token_ids, at_ns=None):
        row = self.rows[rid]
        if row.admitted is None or row.finished is not None:
            raise ValueError(f"invalid token delivery for {rid}")
        at_ns = self.now() if at_ns is None else at_ns
        before = len(row.output)
        row.output.extend(token for token in token_ids if token not in self.special_ids)
        if len(row.output) > before:
            row.chunks.append((at_ns, len(row.output) - before))

    def finish(self, rid, status, *, final_ids=None, at_ns=None):
        row = self.rows[rid]
        if row.finished is not None:
            raise ValueError(f"duplicate terminal event for {rid}")
        if status == "ok":
            if row.admitted is None or final_ids is None:
                raise ValueError(f"successful request requires admission and a final answer for {rid}")
            if row.output != [token for token in final_ids if token not in self.special_ids]:
                raise ValueError(f"streamed and final output differ for {rid}")
        elif status not in ("rejected", "timeout", "error") or final_ids is not None:
            raise ValueError(f"invalid terminal status for {rid}")
        row.status = status
        row.finished = self.now() if at_ns is None else at_ns

    def receipt(self):
        requests = []
        for rid, row in self.rows.items():
            if row.finished is None:
                raise ValueError(f"missing terminal event for {rid}")
            token_data = json.dumps(row.output, separators=(",", ":")).encode()
            requests.append({"rid": rid, "submitted_ns": row.submitted, "admitted_ns": row.admitted,
                             "chunks": [{"at_ns": at, "tokens": n} for at, n in row.chunks],
                             "finished_ns": row.finished, "status": row.status,
                             "output_tokens": len(row.output),
                             "output_ids_sha256": hashlib.sha256(token_data).hexdigest()})
        return {"trace_sha256": self.trace_sha256, "requests": requests}
