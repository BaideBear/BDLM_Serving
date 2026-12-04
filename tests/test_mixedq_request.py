import pytest
import torch

from bdlm_serving.runtime.mixedq_request import RequestSpec, RequestState, ordinary_proposals
from bdlm_serving.runtime.mixedq_request_srt import _Driver, _Live, _decoder_plan

MASK, EOS = 98, 99


def state(q=8, origin=30, cap=5, prompt=None):
    spec = RequestSpec("a", tuple(range(origin)) if prompt is None else prompt, q, cap)
    return RequestState(spec, MASK, [EOS], 100)


def prefill(request):
    while request.cached_end < request.origin:
        request.finish_prefill(min(request.origin, request.cached_end + 32))


def test_eos_uses_projected_prompt_and_drains_the_whole_terminal_block():
    request = state(origin=31, prompt=(EOS,) + tuple(range(30)), cap=64)
    with pytest.raises(RuntimeError, match="not ready"):
        request.select()
    prefill(request)
    first = request.select()
    assert first.rows == first.sampled == (31,)
    request.finish_call(first, [(3, 1)])
    drain = request.select()
    assert drain.rows == drain.paid_dirty == (31,) and not drain.sampled
    assert request.finish_call(drain, [])[1]
    assert request.tokens == [3] and not request.done  # Prompt EOS is not a generated EOS.
    assert request.head == 32

    # EOS lands in the second projection block but must wait until every
    # MASK in that block is resolved and every changed input is paid.
    for iteration in range(9):
        call = request.select()
        proposals = [(EOS if p == 33 else 7, .95) for p in call.sampled]
        request.finish_call(call, proposals)
        if request.done:
            break
        assert not request.tokens[1:]
    assert request.done and request.stop_reason == "eos"
    assert request.cached_end == 64
    assert request.tokens == [3, 7, EOS] and not request.dirty
    assert call.paid_dirty and not call.sampled


def test_ragged_cap_has_no_extra_rows_or_logits():
    request = state(cap=3)
    prefill(request)
    all_rows = set()
    while not request.done:
        call = request.select()
        all_rows.update(call.rows)
        request.finish_call(call, [(7, 1)] * len(call.sampled))
    assert request.stop_reason == "max_new_tokens"
    assert all_rows == {30, 31, 32}
    assert request.tokens == [7, 7, 7]
    assert request.cached_end == request.end == 33


def test_full_offer_falls_back_on_measured_mask_then_edits_at_strict_cutoff():
    request = state(q=32, cap=2)
    prefill(request)
    first = request.select()
    assert first.full and first.sampled == (30, 31)
    assert request.finish_call(first, [(5, .9), (6, .9)])[0] == {30: 5}
    again = request.select()
    assert again.paid_dirty == (30,) and again.sampled == (30, 31)
    assert request.finish_call(again, [(8, .5), (9, .91)])[0] == {31: 9}
    final = request.select()
    assert final.rows == (31,) and not final.sampled
    request.finish_call(final, [])
    assert request.tokens == [5, 9]


def test_full_offer_can_revoke_a_resolved_row():
    request = state(q=32, cap=2)
    prefill(request)
    request.finish_call(request.select(), [(5, .9), (6, .1)])
    assert request.finish_call(request.select(), [(MASK, .6), (7, .95)])[0] == {
        30: MASK, 31: 7,
    }
    assert not request.done and request.dirty == {30, 31}


def test_measured_logits_use_checkpoint_greedy_softmax_and_reject_invalid_proposal():
    logits = torch.tensor([[1.0, 1.0, -2.0], [1.0, -2.0, 2.0]])
    proposals = ordinary_proposals(logits)
    assert [token for token, _ in proposals] == [0, 2]
    assert [prob for _, prob in proposals] == pytest.approx(
        logits.softmax(dim=-1).max(dim=-1).values.tolist(),
    )
    request = state()
    prefill(request)
    call = request.select()
    with pytest.raises(RuntimeError, match="sampler"):
        request.finish_call(call, [(6, float("nan"))] * len(call.sampled))
    assert request.cached_end == request.origin and not request.dirty


def test_plan_keeps_prompt_kv_and_unpaid_dirty_visible_without_padding():
    a = state(q=4, origin=32, cap=32)
    b = RequestState(RequestSpec("b", tuple(range(40)), 16, 24), MASK, [EOS], 100)
    prefill(a)
    prefill(b)
    a.finish_call(a.select(), [(7, .99)] * 4)
    # Force a larger dirty debt, attainable with a previous larger offer in the
    # general planner. The fixed Q driver normally pays its whole debt.
    a.cached_end += 1
    a.dirty.add(36)
    ca, cb = a.select(), b.select()
    la = _Live(a, 0, slots=list(range(1, 65)))
    lb = _Live(b, 1, slots=list(range(101, 165)))
    plan = _decoder_plan([(la, ca, a.next_cached_end(ca)), (lb, cb, b.next_cached_end(cb))])
    assert plan.group_permutation == (1, 0) and plan.group_qlens == (16, 4)
    assert plan.padded_query_rows == 0
    assert plan.request_order_positions == ca.rows + cb.rows
    assert ca.rows == ca.paid_dirty == (32, 33, 34, 35) and not ca.sampled
    assert plan.groups[1].read.positions == tuple(range(37))
    assert plan.groups[1].read.slots[-1] == la.slots[36]
    assert plan.groups[0].read.positions == tuple(range(56))


def test_failure_reclaims_both_native_ownership_kinds(monkeypatch):
    from types import SimpleNamespace

    class Pool:
        req_to_token = torch.zeros((2, 64), dtype=torch.int32)
        free_rows = [0, 1]

        def available_size(self):
            return len(self.free_rows)

        def alloc(self, count):
            assert count == 1
            return [self.free_rows.pop(0)]

        def free(self, row):
            assert row not in self.free_rows
            self.free_rows.append(row)

        def write(self, where, ids):
            self.req_to_token[where] = ids

    class Allocator:
        available = set(range(1, 65))

        def available_size(self):
            return len(self.available)

        def alloc(self, size):
            slots = sorted(self.available)[:size]
            self.available.difference_update(slots)
            return torch.tensor(slots)

        def free(self, slots):
            assert self.available.isdisjoint(slots.tolist())
            self.available.update(slots.tolist())

    runner = SimpleNamespace(req_to_token_pool=Pool(), token_to_kv_pool_allocator=Allocator(),
                             device="cpu")
    report = {}
    driver = _Driver(runner, dict(vocab_size=100, num_hidden_layers=1), None, report)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)

    def fail(jobs):
        assert len(jobs) == 2
        raise RuntimeError("forward failed")

    monkeypatch.setattr(driver, "forward", fail)
    specs = (RequestSpec("a", (1, 2), 8, 1), RequestSpec("b", (3,), 16, 4))
    with pytest.raises(RuntimeError, match="forward failed"):
        driver.run(specs, MASK, [EOS])
    assert report["allocator_restored"]
    assert report["allocator_after"] == dict(request_rows=2, kv_slots=64)
    assert runner.req_to_token_pool.req_to_token.count_nonzero().item() == 0
    assert not report["prefill_waves"] and not report["decoder_waves"]


def test_prefill_request_cap_drains_same_ragged_fifo(monkeypatch):
    from types import SimpleNamespace

    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState

    runner = SimpleNamespace(req_to_token_pool=object(), token_to_kv_pool_allocator=object())
    report = {}
    driver = _Driver(runner, dict(vocab_size=100, num_hidden_layers=1), None, report,
                     frozen=True, prefill_max_requests=2)
    sizes = (7, 33, 64)
    driver.live = [_Live(FrozenState(RequestSpec(str(i), tuple(range(size)), 32, 5), MASK, [EOS], 100), i)
                   for i, size in enumerate(sizes)]
    monkeypatch.setattr(driver, "reserve_wave", lambda jobs: None)

    def fake_forward(jobs):
        for live, _, end, _ in jobs:
            live.kv_ids = live.state.ids[:end]

    monkeypatch.setattr(driver, "forward", fake_forward)
    driver.prefill()
    assert [[(r["request_id"], len(r["positions"])) for r in wave] for wave in report["prefill_waves"]] == [
        [("0", 7), ("1", 33)], [("2", 64)],
    ]
    assert [live.state.cached_end for live in driver.live] == list(sizes)
