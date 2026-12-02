"""CPU-only contract tests for the frozen request's SGLang projection."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from integrations.sglang import gemma_fixed, gemma_runner


B = 256
ORIGIN = 19
VOCAB = 800
RID = "frozen-cpu"


class _EncoderCache:
    def __init__(self):
        self.length = ORIGIN

    def get_seq_length(self):
        return self.length


def _state(ordinal, first_id=100):
    return SimpleNamespace(
        ordinal=ordinal,
        sampler=SimpleNamespace(
            ids=torch.arange(first_id, first_id + B, dtype=torch.long)[None],
            sc={},
            vocab=VOCAB,
        ),
        rows=SimpleNamespace(dirty=frozenset()),
    )


class _Runner:
    def __init__(self, model):
        self.model = SimpleNamespace(hf_model=model)
        self.calls = []
        self.used_graph = False
        self.truncate = False
        self.wrong_vocab = False

    def forward(self, batch, *, skip_attn_backend_init):
        assert skip_attn_backend_init is True
        self.calls.append(batch)
        # Stamp logits with both packed absolute address and actual source ID.
        logits = torch.zeros((batch.input_ids.numel(), VOCAB))
        logits[:, 0] = batch.positions
        logits[:, 1] = batch.input_ids
        if self.truncate:
            logits = logits[:-1]
        if self.wrong_vocab:
            logits = logits[:, :-1]
        return SimpleNamespace(full_logits=logits, next_token_logits=None), self.used_graph


@pytest.fixture
def setup_projection(monkeypatch):
    # The projection may import B from the frozen sampling module. That
    # module needs the pinned Transformers sampler, which this test never runs.
    name = "experiments.t2t.serving_slots.gemma_fixed_dual"
    block_constants = ModuleType(name)
    block_constants.B = B
    monkeypatch.setitem(sys.modules, name, block_constants)

    def fake_batch(payload, input_ids):
        assert isinstance(payload, gemma_runner.GemmaForwardPayload)
        assert input_ids.dtype == torch.long and input_ids.device.type == "cpu"
        assert input_ids.shape == (payload.plan.flat_size,)
        return SimpleNamespace(
            payload=payload,
            input_ids=input_ids.clone(),
            positions=torch.tensor(payload.plan.flat_positions, dtype=torch.long),
        )

    monkeypatch.setattr(gemma_runner, "make_forward_batch", fake_batch)
    if hasattr(gemma_fixed, "make_forward_batch"):
        monkeypatch.setattr(gemma_fixed, "make_forward_batch", fake_batch)

    def setup(fixed_q=32, slot_base=0):
        model = SimpleNamespace(
            config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=VOCAB)),
            device=torch.device("cpu"),
            model=SimpleNamespace(decoder=SimpleNamespace(
                embed_tokens=SimpleNamespace(weight=torch.empty(VOCAB, 1)),
            )),
        )
        req = SimpleNamespace(
            fixed_q=fixed_q,
            ordinal=0,
            origin=ORIGIN,
            cache=_EncoderCache(),
            bank=SimpleNamespace(live=[]),
            model=model,
            # The encoder IDs never supply selected decoder inputs.
            ids=torch.full((1, ORIGIN), 7, dtype=torch.long),
        )
        runner = _Runner(model)
        return gemma_fixed.FixedRequestForward(runner, RID, slot_base=slot_base), req, runner

    return setup


def _assert_logits(logits, positions, ids):
    assert logits.shape == (1, len(positions), VOCAB)
    assert logits[0, :, 0].tolist() == list(positions)
    assert logits[0, :, 1].tolist() == list(ids)


def test_allocator_slots_preserve_logical_order_without_contiguous_addresses(setup_projection):
    _, req, runner = setup_projection()
    req.max_new_tokens = B
    slots = tuple(range(5000, 5000-2*(ORIGIN+B), -2))
    forward = gemma_fixed.FixedRequestForward(runner, RID, slots=slots)
    positions = (ORIGIN + 2, ORIGIN + 7)
    _assert_logits(forward.project(req, [_state(0)], positions), positions, (102, 107))
    plan = runner.calls[0].payload.plan
    assert plan.writes.slots == tuple(slots[p] for p in positions)
    assert plan.groups[0].layer_reads[0].encoder_slots == slots[:ORIGIN]


def test_sparse_projection_reuses_unselected_kv_and_updates_selected_dirty(setup_projection):
    forward, req, runner = setup_projection(slot_base=53)
    head = _state(0)
    first = (ORIGIN + 2, ORIGIN + 8, ORIGIN + 16)
    _assert_logits(forward.project(req, [head], first), first, (102, 108, 116))
    (initial,) = runner.calls
    cache = req.cache
    assert initial.payload.encoder_caches == {RID: cache}
    assert initial.payload.conditioning is None
    assert initial.payload.conditioning_mask is None
    assert tuple(req.bank.live) == first
    previous = initial.payload.plan.groups[0].layer_reads[0]

    # A sampler step changed one of the inputs; other old rows remain live.
    head.sampler.ids[0, 8] = 301
    head.rows.dirty = frozenset({8})
    signal = torch.arange(VOCAB, dtype=torch.float32) + 0.5
    head.sampler.sc.update({2: -signal, 8: signal})
    second = (ORIGIN + 1, ORIGIN + 8, ORIGIN + 24)
    _assert_logits(forward.project(req, [head], second), second, (101, 301, 124))

    assert len(runner.calls) == 2
    wave = runner.calls[1].payload
    (receipt,) = wave.plan.receipt.requests
    assert receipt.request_id == RID
    assert receipt.requested_q == 32
    assert receipt.kv_epoch == initial.payload.plan.receipt.requests[0].kv_epoch
    assert wave.encoder_caches == {}
    assert tuple(req.bank.live) == (ORIGIN + 1, *first, ORIGIN + 24)
    assert head.rows.dirty == {8}  # The frozen caller, not the adapter, pays sampler debt.
    assert set(head.sampler.sc) == {2, 8}
    (group,) = wave.plan.groups
    assert group.dirty_positions == (ORIGIN + 8,)
    for read in group.layer_reads:
        assert read.query_positions == second
        assert read.write_positions == second
        assert read.resident_positions == (first[0], first[2])
        assert read.resident_slots == (previous.write_slots[0], previous.write_slots[2])
        assert read.canvas_positions == tuple(req.bank.live)
        assert read.encoder_positions == tuple(range(ORIGIN))
        assert read.encoder_slots == tuple(range(53, 53 + ORIGIN))
        assert ORIGIN + 3 in read.uninitialized_positions

    # A zero *logit* vector does not yield zero conditioning after softmax.
    zero = torch.zeros_like(signal)
    torch.testing.assert_close(wave.conditioning, torch.stack((zero, signal, zero)))
    assert wave.conditioning_mask.dtype == torch.bool
    assert wave.conditioning_mask.tolist() == [False, True, False]

    # Past SC entries alone must not enable SC for a cold-only selection.
    head.rows.dirty = frozenset()
    cold = (ORIGIN + 31,)
    _assert_logits(forward.project(req, [head], cold), cold, (131,))
    third = runner.calls[2].payload
    assert third.conditioning is None
    assert third.conditioning_mask is None


def test_dual_canvas_uses_local_sampler_ids_and_block_causal_visibility(setup_projection):
    forward, req, runner = setup_projection(fixed_q=512)
    head, tail = _state(0), _state(1, first_id=500)
    positions = tuple(range(ORIGIN, ORIGIN + 2 * B))
    ids = (*range(100, 100 + B), *range(500, 500 + B))
    _assert_logits(forward.project(req, [head, tail], positions), positions, ids)
    (call,) = runner.calls
    head_group, tail_group = call.payload.plan.groups
    assert (head_group.kind, tail_group.kind) == ("head", "tail")
    assert len(head_group.layer_reads) == len(tail_group.layer_reads) == 30
    for h, t in zip(head_group.layer_reads, tail_group.layer_reads):
        assert h.query_positions == h.canvas_positions == positions[:B]
        assert t.query_positions == positions[B:]
        assert t.canvas_positions == positions
    assert tuple(req.bank.live) == positions


@pytest.mark.parametrize("has_successor", [True, False], ids=["dual", "head-only"])
def test_q512_promotion_reimports_in_place_encoder(setup_projection, has_successor):
    forward, req, runner = setup_projection(fixed_q=512)
    head, tail = _state(0), _state(1, first_id=500)
    forward.project(req, [head, tail], tuple(range(ORIGIN, ORIGIN + 2 * B)))
    old_bank = req.bank
    initial = runner.calls[0].payload.plan.receipt.requests[0]

    # The actual cache may grow in place. The promoted sampler persists, but
    # its old canvas KV does not; Q512 is still the frozen qualification offer.
    req.ordinal += 1
    req.cache.length += B
    req.ids = torch.full((1, ORIGIN + B), 13, dtype=torch.long)
    req.bank = SimpleNamespace(live=[])
    signal = torch.arange(VOCAB, dtype=torch.float32)
    tail.sampler.sc = {i: signal + i for i in range(B)}
    states = [tail]
    ids = list(range(500, 500 + B))
    if has_successor:
        states.append(_state(2))
        ids.extend(range(100, 100 + B))
    positions = tuple(range(ORIGIN + B, ORIGIN + B + len(ids)))
    _assert_logits(forward.project(req, states, positions), positions, ids)

    assert len(runner.calls) == 2
    promoted = runner.calls[1].payload
    (receipt,) = promoted.plan.receipt.requests
    assert receipt.kv_epoch > initial.kv_epoch
    assert forward.calls[-1]["offer_q"] == 512
    assert forward.calls[-1]["physical_plan_q"] == receipt.requested_q == B * len(states)
    assert forward.calls[-1]["actual_q"] == len(positions)
    assert receipt.prefix_end == ORIGIN + B
    assert promoted.encoder_caches[RID] is req.cache
    assert tuple(g.kind for g in promoted.plan.groups) == (
        ("head", "tail") if has_successor else ("head",)
    )
    assert all(not g.resident_positions for g in promoted.plan.groups)
    assert tuple(req.bank.live) == positions
    assert tuple(old_bank.live) == tuple(range(ORIGIN, ORIGIN + 2 * B))
    expected_sc = torch.stack(tuple(tail.sampler.sc.values()))
    if has_successor:
        expected_sc = torch.cat((expected_sc, torch.zeros_like(expected_sc)))
    torch.testing.assert_close(
        promoted.conditioning, expected_sc,
    )
    if has_successor:
        assert promoted.conditioning_mask.tolist() == [True] * B + [False] * B
    elif promoted.conditioning_mask is not None:
        assert promoted.conditioning_mask.tolist() == [True] * B


@pytest.mark.parametrize("offsets", [(), (4, 4), (7, 2), (-1,), (B,), tuple(range(33))])
def test_rejects_invalid_positions_before_forward(setup_projection, offsets):
    forward, req, runner = setup_projection()
    with pytest.raises((ValueError, RuntimeError)):
        forward.project(req, [_state(0)], tuple(ORIGIN + i for i in offsets))
    assert runner.calls == []
    assert not req.bank.live


def test_rejects_wrong_encoder_boundary_before_forward(setup_projection):
    forward, req, runner = setup_projection()
    req.cache.length -= 1
    with pytest.raises((ValueError, RuntimeError)):
        forward.project(req, [_state(0)], (ORIGIN,))
    assert runner.calls == []


def test_rejects_ordinary_step_that_skips_dirty_write(setup_projection):
    forward, req, runner = setup_projection()
    head = _state(0)
    forward.project(req, [head], (ORIGIN + 3, ORIGIN + 4))
    head.rows.dirty = frozenset({4})
    with pytest.raises((ValueError, RuntimeError)):
        forward.project(req, [head], (ORIGIN + 3, ORIGIN + 5))
    assert len(runner.calls) == 1
    assert tuple(req.bank.live) == (ORIGIN + 3, ORIGIN + 4)


@pytest.mark.parametrize("bad_output", ["truncate", "used_graph", "wrong_vocab"])
def test_failed_forward_does_not_publish_new_live_rows(setup_projection, bad_output):
    forward, req, runner = setup_projection()
    head = _state(0)
    forward.project(req, [head], (ORIGIN,))
    setattr(runner, bad_output, True)
    with pytest.raises((ValueError, RuntimeError)):
        forward.project(req, [head], (ORIGIN + 2,))
    assert len(runner.calls) == 2
    assert tuple(req.bank.live) == (ORIGIN,)
