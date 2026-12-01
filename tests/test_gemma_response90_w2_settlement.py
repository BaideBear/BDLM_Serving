"""Exercise the real sampler/row/commit state machine with synthetic logits."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments.t2t.serving_slots.gemma_fixed_dual import B, FULL, Canvas
from experiments.t2t.serving_slots.gemma_strict_rows import StrictRows
from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV
from experiments.t2t.serving_slots.response90.gemma_response import ResponseRequest


class Request(ResponseRequest):
    def __init__(self, *, eos_at=None, dirty=(60,), tail_dirty=(7, 91)):
        self.fixed_q, self.origin, self.ordinal, self.cursor, self.tick = 128, 11, 0, 0, 19
        self.status, self.max_new_tokens, self.tokens, self.eos = "ready", 3*B, [], {9}
        self.eos_at = eos_at
        self.rebuild, self.lane = False, None
        self.bank = WaveKV(B)
        self.ids = torch.zeros((1, self.origin), dtype=torch.long)
        self.mask = torch.ones_like(self.ids, dtype=torch.bool)
        self.cache = SimpleNamespace(get_seq_length=lambda: self.ids.shape[1])
        self.request_rng = torch.Generator().manual_seed(123)
        self.seed, self.stop_observer = 123, None
        h = self.canvas(0, FULL, dirty)
        self.rows, self.sampler = h.rows, h.sampler
        self.tail = self.canvas(1, frozenset({0, 7}), tail_dirty)
        self.projected, self.encoded = [], []

    def canvas(self, ordinal, accepted, dirty):
        sampler = SelectedRowSampler(cap=B, vocab_size=12, generator=self.request_rng)
        sampler.sc = {i: torch.zeros(12) for i in range(B)}
        sampler.accepted[:, list(accepted)] = True
        rows = StrictRows(48, seed=self.seed, ordinal=ordinal)
        rows.accepted, rows.initialized, rows.dirty = accepted, FULL, frozenset(dirty)
        return Canvas(ordinal, rows, sampler)

    def _project(self, states, positions):
        self.projected.append((tuple(c.ordinal for c in states), positions))
        logits = torch.zeros(1, len(positions), 12)
        for i, p in enumerate(positions):
            tok = 9 if p-self.origin == self.eos_at or p >= self.origin+B else 3
            logits[0, i, tok] = 1
        return logits

    def _encode(self, length, *, first):
        self.encoded.append((length, first))


def test_q128_verified_eos_pays_head_and_records_discarded_tail():
    req = Request(eos_at=13)
    rng = req.request_rng.get_state()
    tail = req.tail
    tail_ids = tail.sampler.ids.clone()
    e = req.step(128)
    assert req.status == "done" and req.tail is req.bank is None
    assert req.tokens == 13*[3] + [9] and e["verified_eos_end"] == 14
    assert e["verify_range"] == [0, 128] and e["parts"][0]["dirty_after"] == []
    assert req.projected == [((0,), tuple(range(11, 139)))]
    assert (e["decoder_F"], e["decoder_Q"], e["encoder_F"], e["encoder_Q"]) == (1, 128, 0, 0)
    assert req.encoded == [] and e["sampled_absolute"] == e["written_absolute"] == []
    assert e["discarded"] == [1] and e["dirty_after_absolute"] == []
    assert e["discarded_tail"] == dict(ordinal=1, accepted_rows=2,
        dirty_before_absolute=[274, 358], unpaid_dirty_absolute=[274, 358],
        reason="verified_head_eos", tokens_published=0)
    assert tail.rows.dirty == {7, 91} and torch.equal(tail.sampler.ids, tail_ids)
    assert torch.equal(req.request_rng.get_state(), rng)


def test_fused_short_prefix_does_not_enable_eos_until_parent_gate():
    req = Request(eos_at=13, dirty=(200,))
    e = req.step(128)
    assert e["verify_range"] == [0, 127] and e["decoder_Q"] == 128 and not req.rows.dirty
    assert req.status == "ready" and req.tokens == [] and e["discarded"] == []
    e = req.step(128)
    assert e["verify_range"] == [127, 255] and e["verified_eos_end"] == 14
    assert req.status == "done" and req.tokens == 13*[3] + [9]


def test_partial_close_preserves_tail_then_promotes_original_sampler():
    req = Request(dirty=())
    tail, bank = req.tail, req.bank
    tail_before = deepcopy(tail)
    bank.visited = {req.origin+B}
    rng = req.request_rng.get_state()
    first = req.step(128)
    assert req.status == "ready" and req.tail is tail and req.bank is bank
    assert tail.rows.__dict__ == tail_before.rows.__dict__
    assert torch.equal(tail.sampler.ids, tail_before.sampler.ids)
    assert all(torch.equal(v, tail_before.sampler.sc[i]) for i, v in tail.sampler.sc.items())
    assert first["decoder_Q"] == 128 and first["discarded"] == []
    assert first["dirty_after_absolute"] == [274, 358] and req.tokens == []
    second = req.step(128)
    assert req.status == "ready" and req.ordinal == 1 and req.rebuild
    assert req.tokens == B*[3] and req.sampler is tail.sampler and req.rows is tail.rows
    assert req.tail is None and req.bank is not bank and req.bank.live == []
    assert second["promoted"] == 1 and second["dirty_after_absolute"] == [274, 358]
    assert (second["decoder_Q"], second["encoder_F"], second["encoder_Q"]) == (128, 1, B)
    assert req.encoded == [(B, False)] and torch.equal(req.request_rng.get_state(), rng)


def test_q512_existing_cursor_pays_both_canvases_without_resealing_prefix():
    req = Request(eos_at=191, dirty=())
    head_sampler, tail = req.sampler, req.tail
    rng = req.request_rng.get_state()
    assert req.step(128)["verify_range"] == [0, 128]
    e = req.step(512)
    assert e["verify_range"] == [128, B] and head_sampler.close_q == B
    assert req.projected[-1] == ((0, 1), tuple(range(11, 11+2*B)))
    assert req.tokens == 191*[3] + [9] and req.status == "done"
    assert e["decoder_F"] == 1 and e["decoder_Q"] == 2*B and e["encoder_F"] == 0
    assert e["discarded_tail"]["unpaid_dirty_absolute"] == [] and not tail.rows.dirty
    assert e["discarded_tail"]["dirty_before_absolute"] == [274, 358]
    assert torch.equal(req.request_rng.get_state(), rng)


def test_head_debt_cannot_bypass_payment_to_stop():
    req = Request(eos_at=13, dirty=range(250))
    e = req.step(128)
    assert e["route"] == "drain" and e["decoder_Q"] == 128
    assert req.status == "ready" and req.cursor == 0 and req.tokens == []
    assert len(req.rows.dirty) == 122 and req.tail.rows.dirty == {7, 91}
    assert "verified_eos_end" not in e and e["discarded"] == []


def test_q512_fails_closed_for_unpaid_head_debt_after_verification_started():
    req = Request(dirty=())
    req.step(128)
    req.rows.dirty = frozenset({3})
    with pytest.raises(RuntimeError, match="Unpaid head during terminal sweep"):
        req.step(512)
    assert req.status == "failed" and len(req.projected) == 1 and req.tokens == []
