from importlib import import_module
from itertools import accumulate
from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

from bdlm_serving.runtime.mixedq_request import RequestSpec

wave = import_module("experiments.sdar-serving.srt_wave")


class Driver:
    def __init__(self, *, resident_eos_drain=False):
        self.live = []
        self.physical_forwards = 0
        self.reverse = False
        for i in range(2):
            spec = RequestSpec(str(i), (7,) * 32, 32, 512)
            if resident_eos_drain:
                state = wave.ServingRequest(spec, i, "cpu", resident_eos_drain=True)
            else:
                state = wave.TimedRequest(spec, i, "cpu")
            state.finish_prefill(32)
            self.live.append(SimpleNamespace(state=state, kv_ids=[7] * 32 + [None] * 512))

    def forward(self, jobs, *, selected):
        self.physical_forwards += 1
        outputs, positions, counts = [], [], []
        for i, ((live, rows, _, _), (_, c, _)) in enumerate(zip(jobs, selected, strict=True)):
            positions.extend(rows)
            counts.append(len(rows))
            for r in rows:
                live.kv_ids[r] = live.state.ids[r]
            logits = torch.full((len(c.rows), 40), -30.)
            logits[:, i+3] = 30.
            outputs.append(logits)
        if self.reverse:
            positions.reverse()
        return torch.cat(outputs), SimpleNamespace(request_qo_indptr=tuple(accumulate(counts, initial=0)),
                                                  request_order_positions=tuple(positions))


def test_distinct_grants_share_one_forward_but_not_logits_or_state():
    driver = Driver()
    chosen, events, _ = wave.execute(driver, (4, 16))
    assert [e["Q"] for e in events] == [4, 16]
    assert [e["M2T"] for e in events] == [4, 16]
    assert all(e["T2T"] == 0 for e in events)
    for i, (live, call, _) in enumerate(chosen):
        assert [live.state.ids[r] for r in call.rows] == [i+3] * len(call.rows)
        with pytest.raises(RuntimeError, match="current"):
            live.state.settle(call, torch.zeros(len(call.rows), 40))
    _, paid, _ = wave.execute(driver, (4, 16))
    assert [e["M2T"] for e in paid] == [0, 0]
    assert driver.physical_forwards == 2


def test_changed_order_is_rejected_before_settlement():
    driver = Driver()
    driver.reverse = True
    with pytest.raises(RuntimeError, match="order"):
        wave.execute(driver, (4, 16))
    assert [live.state.version for live in driver.live] == [0, 0]


def test_restore_controller_and_rng_is_independent_for_every_request():
    driver = Driver()
    originals = [deepcopy(live) for live in driver.live]
    initial = originals[0].state.backend.generator.get_state().clone()
    _, first, _ = wave.execute(driver, (4, 16))
    assert torch.equal(initial, originals[0].state.backend.generator.get_state())
    assert not torch.equal(initial, driver.live[0].state.backend.generator.get_state())
    driver.live = deepcopy(originals)
    _, second, _ = wave.execute(driver, (4, 16))
    assert [e["updates"] for e in first] == [e["updates"] for e in second]
    assert all(live.state.backend is live.state.controller.backend for live in driver.live)


@pytest.mark.parametrize("length", [17, 32, 50, 438])
def test_fifo_admission_preserves_partial_prompt_and_seed(length):
    fifo = import_module("experiments.sdar-serving.mixedq_fifo")
    a = fifo.Admission("r", tuple(range(length)), 512, 123)
    state = a.admit("cpu", special_ids=(7,))
    prefix = length // 32 * 32
    state.finish_prefill(length)
    assert state.ctrl.initialized == set(range(length))
    assert state.head == prefix
    assert state.cached_end == length
    assert state.controller.ids[:length] == list(a.input_ids)
    assert state.backend.generator.initial_seed() == a.seed
    assert state.controller.end == length + 512
    assert state.ctrl.capacity == ((length + 512 + 31) // 32) * 32
    call = state.select(32)
    assert call.rows == tuple(range(length, prefix + 32))
    assert set(call.inputs) == {state.mask_id}
    assert 7 in state.controller.special
    if length != 32:
        with pytest.raises(ValueError, match="TimeDB"):
            wave.TimedRequest(a.request_spec(), a.seed, "cpu")


def test_packed_driver_prefills_complete_ragged_prompt(monkeypatch):
    from bdlm_serving.runtime.mixedq_request_srt import _Driver, _Live
    from bdlm_serving.runtime.mixedq_srt import _prompt_layout

    runner = SimpleNamespace(req_to_token_pool=object(), token_to_kv_pool_allocator=object())
    driver = _Driver(runner, dict(vocab_size=100, num_hidden_layers=1), None, {},
                     frozen=True, prefill_max_requests=2)
    sizes = (17, 50, 32, 438)
    for i, size in enumerate(sizes):
        state = wave.ServingRequest(RequestSpec(str(i), tuple(range(size)), 32, 512), i, "cpu")
        driver.live.append(_Live(state, i, slots=list(range(i*1024, i*1024+size))))
    monkeypatch.setattr(driver, "reserve_wave", lambda jobs: None)
    layout_lengths = []

    def forward(jobs, *, defer_prompt_check):
        lengths, _, _, _, reads, _ = _prompt_layout(jobs)
        layout_lengths.append(lengths)
        for live, _, end, _ in jobs:
            live.kv_ids = list(live.state.ids[:end])
            assert not set(live.slots[end:]).intersection(slot for group in reads for slot in group)

    monkeypatch.setattr(driver, "forward", forward)
    driver.prefill()
    driver.prefill()
    assert layout_lengths == [[17, 50], [32, 438]]
    for live, size in zip(driver.live, sizes, strict=True):
        end = size // 32 * 32
        assert live.kv_ids == list(live.state.spec.prompt_ids)
        assert live.state.ctrl.initialized == set(range(size))
        first = live.state.select(32)
        assert first.rows == tuple(range(size, end+32))
        assert set(first.inputs) == {live.state.mask_id}
    live = driver.live[1]
    with pytest.raises(ValueError):
        _prompt_layout([(live, tuple(range(32)), 32, 0)])


def test_paid_q8_matches_llada_and_q32_drains_only_debt():
    live = Driver().live[0]
    s = live.state
    c = s.controller
    c.ids[32:40] = [3]*8
    c.backend.bank.initialized.update(range(32, 48))
    q = s.select(8)
    assert q.rows == tuple(range(39, 47))
    assert q.sampled == tuple(range(40, 47))
    c.ids[32:64] = [3]*32
    c.backend.bank.initialized.update(range(32, 64))
    c.dirty.add(63)
    assert s.select(32).rows == (63,)
    assert s.select(32).sampled == ()


@pytest.mark.parametrize("fixed", [False, True])
def test_dual_low_confidence_only_head_fallback_eos_settles_all_dirty(monkeypatch, fixed):
    if fixed:
        monkeypatch.setenv("SDAR_RESIDENT_EOS_DRAIN", "1")
    else:
        monkeypatch.delenv("SDAR_RESIDENT_EOS_DRAIN", raising=False)
    s = Driver().live[0].state
    c = s.controller
    c.gate = dict(head=32, complete=True, fired=True)
    def weak(logits):
        return (torch.full(logits.shape[:2], 3, dtype=torch.long),
                torch.full(logits.shape[:2], .5))
    c.backend.sample = weak
    q = s.select(64)
    e = s.settle(q, torch.zeros(64, 40))
    assert e["accept_attempt_rows"] == [32] and e["M2T"] == 1
    c.ids[32] = c.primary_eos_id
    c.dirty.add(71)
    c.ids[71] = 4
    c._retire()
    if fixed:
        assert c.menu() == [64]
        with pytest.raises(wave._atlas.UnsupportedSdarAtlas):
            s.select(32)
    call = s.select(64 if fixed else 4)
    assert call.rows == (32, 71) and call.sampled == ()
    e = s.settle(call, torch.zeros(2, 40))
    assert e["M2T"] == 0 and e["done"] and c.tokens == [c.primary_eos_id]
