"""Protocol control-flow fixtures; no model inference."""
from contextlib import nullcontext
import queue
import threading
from types import SimpleNamespace

import pytest

from experiments.t2t.serving_slots.response90.gemma_batched_step import project_round


class Request:
    def __init__(self, q, fail=False):
        self.fixed_q = q
        self.fail = fail
        self.origin = 0
        self.bank = SimpleNamespace(begin=lambda *_args, **_kw: None)
        self.ids = SimpleNamespace(device=None)

    def step(self, q):
        if self.fail:
            raise ValueError("bad snapshot")
        c = SimpleNamespace(done=threading.Event(), error=None, positions=list(range(q)),
                            req=self, width=q, logits=None)
        self._response_batch.queue.put(c)
        while not c.done.wait(.01):
            if self._response_batch.cancelled.is_set():
                raise ValueError("cancelled")
        if c.error:
            raise c.error
        return c.logits


def round_(lanes):
    coordinator = SimpleNamespace(model=None, model_lock=threading.Lock(),
                                  queue=queue.Queue(), cancelled=threading.Event())
    return project_round(coordinator, lanes, torch=SimpleNamespace(inference_mode=nullcontext),
                         partition=lambda cs, _: [cs],
                         forward=lambda _, group: dict(paid_rows=len(group)*max(c.width for c in group),
                                                       _logits=[c.req.fixed_q for c in group]))


def test_shared_call_and_order():
    reqs = {q: Request(q) for q in (64, 32)}
    events, physical = round_(reqs)
    assert events == {32: 32, 64: 64} and physical == [dict(paid_rows=128)]
    assert all(r._response_batch is None for r in reqs.values())


def test_failure_releases_peer():
    reqs = {32: Request(32), 64: Request(64, fail=True)}
    with pytest.raises(ValueError, match="bad snapshot"):
        round_(reqs)
    assert all(r._response_batch is None for r in reqs.values())
