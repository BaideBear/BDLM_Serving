import sys
from types import SimpleNamespace

import pytest
import torch

from bdlm_serving.runtime.mixedq_budget_input import BudgetTrace
from bdlm_serving.runtime.mixedq_gemma import GEMMA_MAX_QUERY_ROWS, GEMMA_TIERS
from integrations.sglang.gemma_scheduler import GemmaScheduler


class Request(SimpleNamespace):
    def finished(self):
        return self.finished_reason is not None


@pytest.fixture
def fifo(monkeypatch):
    def abort_result(*args, **kwargs):
        return object()

    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", SimpleNamespace(FINISH_ABORT=abort_result))

    def make(offers, *, dynamic=False):
        requests = [
            Request(rid=f"request-{i:03d}", origin_input_ids=[10], q=q, to_finish=None, finished_reason=None)
            for i, q in enumerate(offers)
        ]
        scheduler = GemmaScheduler.__new__(GemmaScheduler)
        scheduler.scheduler = SimpleNamespace(waiting_queue=list(requests), max_running_requests=32,
                                              max_prefill_tokens=8192, stream_output=lambda *_: None)
        scheduler.live = {}
        scheduler.trace = None
        scheduler.dynamic = dynamic
        scheduler.capacity = dict(request_rows=32, kv_slots=16384)
        scheduler.requests = SimpleNamespace(req_to_token=torch.zeros((32, 2)), free=lambda _: None,
                                             available_size=lambda: 32 - len(scheduler.live))
        scheduler.kv = SimpleNamespace(available_size=lambda: 16384 - 2 * len(scheduler.live), free=lambda _: None)
        scheduler.bank = SimpleNamespace(release_slots=lambda *_: None)
        scheduler._controls = lambda req: (req.q, 0, 1)
        scheduler._record = lambda **_: None

        def opened(req, q, seed, cap, upper):
            req.req_pool_idx = requests.index(req)
            lease = torch.arange(2)
            return SimpleNamespace(srt=req, adapter=SimpleNamespace(slots=lease), lease=lease,
                                   offer=q, query_upper_bound=upper)

        scheduler._open = opened
        return scheduler, requests

    return make


def test_mixed_fixed_requests_fill_exact_row_limit(fifo):
    scheduler, requests = fifo([512] * 8 + [256] * 16 + [32])
    scheduler._admit()

    assert len(scheduler.live) == 24
    assert sum(x.query_upper_bound for x in scheduler.live.values()) == GEMMA_MAX_QUERY_ROWS
    assert [x.offer for x in scheduler.live.values()] == [r.q for r in requests[:24]]
    assert scheduler.scheduler.waiting_queue == requests[24:]


def test_fifo_waits_for_larger_head_and_releases_rows_on_abort(fifo):
    scheduler, requests = fifo([512] * 15 + [256, 512, 32])
    scheduler._admit()
    assert scheduler.scheduler.waiting_queue == requests[16:]

    scheduler.abort(requests[0].rid, False)
    scheduler._admit()

    assert not scheduler.scheduler.waiting_queue
    assert requests[0].rid not in scheduler.live
    assert [x.srt for x in scheduler.live.values()][-2:] == requests[-2:]
    assert sum(x.query_upper_bound for x in scheduler.live.values()) == 7968


def test_dynamic_admission_uses_later_registered_grants(fifo):
    scheduler, requests = fifo([32] * 17, dynamic=True)
    scheduler.budget_source = BudgetTrace(
        {req.rid: dict(prefix=[32], after=512) for req in requests}, GEMMA_TIERS
    )
    scheduler._admit()

    assert len(scheduler.live) == 16
    assert {x.query_upper_bound for x in scheduler.live.values()} == {512}
    assert scheduler.scheduler.waiting_queue == requests[16:]
