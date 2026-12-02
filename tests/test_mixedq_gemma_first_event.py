import json
from types import SimpleNamespace

import pytest
import torch

from integrations.sglang.gemma_first_event import Q, SEED, _capture, _diagnose


class _Sampler:
    def __init__(self):
        self.rng = torch.Generator().manual_seed(SEED)
        self.ids = torch.randint(11, (1, 256), generator=self.rng)
        self.accepted = torch.zeros_like(self.ids, dtype=torch.bool)
        self.age = 0
        self.temp = None
        self.sc = {}

    def consume(self, rows, logits):
        rows = list(rows)
        draw = torch.multinomial(logits[0].softmax(-1), 1, generator=self.rng).T
        accepted = draw == 2
        noise = torch.randint(11, draw.shape, generator=self.rng)
        self.ids[:, rows] = torch.where(accepted, draw, noise)
        self.accepted[:, rows] = accepted
        for row in rows:
            self.sc[row] = True
        self.age += 1
        admitted = tuple(row for row, bit in zip(rows, accepted[0].tolist()) if bit)
        return SimpleNamespace(clock=48, admitted=admitted, edited=(), revoked=())


class _Book:
    def __init__(self):
        self._stamps = [-1] * 256
        self._pending = None
        self.dirty = frozenset()

    def finish(self, plan, *, accepted_after, input_changed):
        assert plan is not None and plan is self._pending
        self.dirty = frozenset(row for row, a, c in zip(plan, accepted_after, input_changed) if a or c)
        self._pending = None


class _Request:
    ordinal = tick = 0
    origin = 17

    def __init__(self, *, top1=2, advance_rng=False):
        self.sampler = _Sampler()
        self.rows = _Book()
        self.bank = SimpleNamespace(live=[])
        self.top1 = top1
        self.advance_rng = advance_rng
        self.forwards = 0

    def _project(self, states, positions):
        self.forwards += 1
        if self.advance_rng:
            torch.randint(11, (7,), generator=self.sampler.rng)
        logits = torch.full((1, Q, 11), -100.0)
        logits[:, :, self.top1] = 100
        return logits

    def step(self):
        selected = tuple(range(Q))
        positions = tuple(self.origin + r for r in selected)
        logits = self._project([SimpleNamespace(sampler=self.sampler)], positions)
        before = self.sampler.ids[:, :Q].clone()
        self.rows._pending = selected
        result = self.sampler.consume(selected, logits)
        self.rows.finish(selected, accepted_after=self.sampler.accepted[0, :Q].tolist(),
                         input_changed=(before != self.sampler.ids[:, :Q])[0].tolist())
        return dict(decoder_F=1, encoder_F=0, decoder_Q=Q, offer=Q, q=Q, positions=list(positions),
                    admitted=list(result.admitted), dirty=sorted(self.rows.dirty))


@pytest.mark.parametrize("advance_rng", [False, True])
def test_cross_replays_separate_logits_rng_acceptance_and_dirty(advance_rng):
    a, b = _Request(), _Request(top1=3, advance_rng=advance_rng)
    report = _diagnose({"frozen": _capture(a), "srt": _capture(b)})
    assert (a.forwards, b.forwards) == (1, 1)
    assert report["checks"]["initial_rng_equal"]
    assert report["checks"]["pre_sample_rng_equal"] is not advance_rng
    assert report["replay_matches_observed"] == {"frozen": True, "srt": True}
    assert report["first_event_difference"] == 0
    assert report["first_sampling_difference"] == ("pre_sample_rng" if advance_rng else "sampled_ids")
    assert report["logits"]["top1_different_positions"] == report["positions"]
    fixed_rng = report["differences"]["logits_with_same_rng"]["frozen"]
    assert fixed_rng["sampled_ids"] == fixed_rng["accepted_mask"] == report["positions"]
    assert not fixed_rng["renoise_ids"]
    assert fixed_rng["dirty"]
    fixed_logits = report["differences"]["rng_with_same_logits"]["srt"]
    assert not fixed_logits["sampled_ids"] and not fixed_logits["accepted_mask"]
    assert bool(fixed_logits["renoise_ids"]) is advance_rng
    assert report["replay"]["frozen"]["frozen"]["next_ids"] == [2] * Q
    json.dumps(report, allow_nan=False)


def test_equal_arms_have_no_first_difference():
    report = _diagnose({name: _capture(_Request()) for name in ("frozen", "srt")})
    assert report["first_event_difference"] is None
    assert report["first_sampling_difference"] is None
    assert report["logits"]["bitwise_equal"]


def test_rejected_candidate_difference_can_leave_frozen_event_unchanged():
    report = _diagnose({
        "frozen": _capture(_Request(top1=3)),
        "srt": _capture(_Request(top1=4)),
    })
    assert report["first_event_difference"] is None
    assert report["first_sampling_difference"] == "sampled_ids"
    assert report["first_sampling_difference_position"] == _Request.origin
    assert not report["differences"]["observed"]["next_ids"]
    assert not report["differences"]["observed"]["dirty"]
