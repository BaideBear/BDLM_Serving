from importlib import import_module
from itertools import accumulate
from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

from bdlm_serving.runtime.mixedq_request import RequestSpec

wave = import_module("experiments.sdar-serving.srt_wave")


class Driver:
    def __init__(self):
        self.live = []
        self.physical_forwards = 0
        self.reverse = False
        for i in range(2):
            state = wave.TimedRequest(RequestSpec(str(i), (7,) * 32, 32, 512), i, "cpu")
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
    if prefix:
        state.finish_prefill(prefix)
    assert state.ctrl.initialized == set(range(prefix))
    assert state.head == state.cached_end == prefix
    assert state.controller.ids[:length] == list(a.input_ids)
    assert state.backend.generator.initial_seed() == a.seed
    assert state.controller.end == length + 512
    assert state.ctrl.capacity == ((length + 512 + 31) // 32) * 32
    call = state.select(32)
    assert call.rows == tuple(range(prefix, prefix + 32))
    assert call.inputs[:length - prefix] == a.input_ids[prefix:]
    assert 7 in state.controller.special
    if length != 32:
        with pytest.raises(ValueError, match="TimeDB"):
            wave.TimedRequest(a.request_spec(), a.seed, "cpu")
