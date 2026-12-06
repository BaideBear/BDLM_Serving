"""Independent step-by-step regression for the frozen LLaDA Request adapter.

The test drives the sealed ``CombinedRequest`` and the SRT-side ``FrozenState``
on the *same* synthetic logits.  ``FrozenState`` only quotes a physical call
(``select``) and then consumes the returned logits (``finish``); the reference
controller performs the same projection and sampling internally.  Every step
must therefore agree on the selected rows, sampler cohort, visible KV, token
updates, dirty debt, retirement and full controller trace.

No model, CUDA or SGLang import is required for the controller tests.  The
optional prefill-binding test is pure Python and checks the block-causal read
range assembled by ``bind_prompt`` without running attention.
"""

import math
from dataclasses import replace
from os import environ
from random import Random
from types import SimpleNamespace

import pytest

B = 32
MASK = 19
EOS = 18
VOCAB = 20

# Prompt ids deliberately avoid MASK/EOS and repeat so a clipped first/last
# block cannot accidentally look like a full block.
PROMPT = tuple((i % 13) + 1 for i in range(32))
PROMPT30 = PROMPT[:30]
assert len(PROMPT) == B


def test_set_active_visibility_preserves_window_and_dirty_guards():
    pytest.importorskip("torch")
    from bdlm_serving.runtime.mixedq_llada_v1 import _bounded_visibility

    rng = Random(11)
    for _ in range(160):
        head = rng.randrange(1, 16)*B
        end = head+rng.randrange(1, 2*B+1)
        prefix = frozenset(range(head))
        rng_mask = set(rng.sample(range(head, end), rng.randrange(end-head+1)))
        rows = tuple(sorted(rng.sample(range(head, end), rng.randrange(1, end-head+1))))
        dirty = {p for p in rng_mask if rng.randrange(2)}
        ctrl = SimpleNamespace(head=head, end=end, initialized=prefix | rng_mask, dirty=dirty)
        reference = _bounded_visibility(ctrl, rows, prefix)
        ctrl.use_set_active_visibility = True
        assert _bounded_visibility(ctrl, rows, prefix) == reference
        ctrl.dirty.add(head-1)
        assert _bounded_visibility(ctrl, rows, prefix) is None
        ctrl.dirty.clear()
        with pytest.raises(RuntimeError, match="Invalid physical query set"):
            _bounded_visibility(ctrl, (*rows, rows[-1]), prefix)


def _modules():
    """Import torch-backed modules only when torch is available."""
    torch = pytest.importorskip("torch")
    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from experiments.t2t.serving_slots.ordered_p.llada_combined_request import (
        CombinedRequest,
    )
    from experiments.t2t.serving_slots.ordered_p.llada_fixed_request import (
        select_edits,
    )
    from experiments.t2t.serving_slots.ordered_p.llada_open32 import Law

    return SimpleNamespace(
        torch=torch,
        FrozenState=FrozenState,
        RequestSpec=RequestSpec,
        CombinedRequest=CombinedRequest,
        select_edits=select_edits,
        Law=Law,
    )


def _other(token):
    """A deterministic non-MASK, non-EOS token different from ``token``."""
    token = int(token)
    nxt = 1 + (token % 17)
    if nxt == token:
        nxt = 1 + ((token + 1) % 17)
    assert nxt != token and nxt not in (MASK, EOS)
    return nxt


def _logit_row(torch, token, confidence):
    """One-hot-ish logits whose top-1 token has the requested probability."""
    assert 0.0 < confidence < 1.0
    row = torch.zeros(VOCAB, dtype=torch.float32)
    row[token] = math.log(confidence * (VOCAB - 1) / (1.0 - confidence))
    return row


def _oracle(torch, rows, inputs, decide):
    return torch.stack([_logit_row(torch, *decide(r, old)) for r, old in zip(rows, inputs)])


def _oracle_generic(torch, rows, inputs, keys, end, step):
    """Resolve every sampled MASK; leave non-MASK rows untouched."""
    del keys, end, step
    return _oracle(
        torch,
        rows,
        inputs,
        lambda r, old: ((_other(r), 0.95) if old == MASK else (old, 0.95)),
    )


@pytest.mark.parametrize("batch_sampling", [None, "tensor", "host", "host_without_logits"])
def test_runtime_spawn_uses_paid_full_head_and_same_block(batch_sampling):
    from tools.mixedq_scheduler32 import successor_offer

    m = _modules()
    from bdlm_serving.runtime.mixedq_llada_v1 import collect_sampled_scores

    for q, successor in ((4, None), (32, "spawn")):
        spec = m.RequestSpec("gate", PROMPT, q, 96)
        state = m.FrozenState(spec, MASK, (EOS,), VOCAB, observe_spawn=True)
        state.finish_prefill(len(PROMPT))
        assert successor_offer(state) is None
        call = state.select(q)
        logits = _oracle(m.torch, call.rows, call.inputs,
                         lambda row, _old: (_other(row), .95 if row < B+26 else .25))
        sampled = (collect_sampled_scores(logits, [call], [0, len(call.rows)],
                                          host_edit_selection=batch_sampling in {"host", "host_without_logits"})[0]
                   if batch_sampling else None)
        if batch_sampling == "host_without_logits":
            with pytest.raises(ValueError, match="requires paid host scores"):
                state.finish(call, None)
        state.finish(call, None if batch_sampling == "host_without_logits" else logits, sampled_scores=sampled)
        assert successor_offer(state) == successor
        assert state.spawn_fired is (True if successor else None)
        if successor:
            first_head = state.head
            for _ in range(2):
                call = state.select(32)
                state.finish(call, _oracle_generic(m.torch, call.rows, call.inputs, None, None, None))
            assert state.head > first_head
            assert successor_offer(state) is None


def test_batched_frozen_sampler_stages_only_sampled_rows_in_request_order():
    m = _modules()
    from bdlm_serving.runtime.mixedq_llada_v1 import collect_sampled_scores, sampled_decoder_rows

    calls = [SimpleNamespace(rows=tuple(range(32)), sampled=tuple(reversed(range(32))))
             for _ in range(5)]
    calls.insert(1, SimpleNamespace(rows=(50, 51), sampled=()))
    ends = [0]
    for call in calls:
        ends.append(ends[-1] + len(call.rows))
    logits = m.torch.stack([_logit_row(m.torch, i % VOCAB, .1 + i / 220) for i in range(ends[-1])])
    scores = collect_sampled_scores(logits, calls, ends)
    host = collect_sampled_scores(logits, calls, ends, host_edit_selection=True)
    packed = logits[list(sampled_decoder_rows(calls, ends))]
    assert collect_sampled_scores(packed, calls, ends, host_edit_selection=True, packed_logits=True) == host
    for compact, source in ((False, logits), (True, packed)):
        assert collect_sampled_scores(source, calls, ends, host_edit_selection=True,
                                      packed_logits=compact, finite_flag=m.torch.tensor(True)) == host
        with pytest.raises(RuntimeError, match="Expected finite vocabulary logits"):
            collect_sampled_scores(source, calls, ends, host_edit_selection=True,
                                   packed_logits=compact, finite_flag=m.torch.tensor(False))
    with pytest.raises(RuntimeError, match="Expected finite vocabulary logits"):
        collect_sampled_scores(packed[:0], [calls[1]], [0, len(calls[1].rows)], host_edit_selection=True,
                               packed_logits=True, finite_flag=m.torch.tensor(False))
    with pytest.raises(ValueError, match="one row for each requested sample"):
        collect_sampled_scores(packed[:-1], calls, ends, packed_logits=True)
    assert scores[1] is None
    assert host[1] is None
    for call, offset, pair, values in zip(calls, ends[:-1], scores, host, strict=True):
        if not call.sampled:
            continue
        original = logits[[offset + call.rows.index(p) for p in call.sampled]]
        draft = original.argmax(-1, keepdim=True)
        assert m.torch.equal(pair[0], draft)
        assert m.torch.equal(pair[1], original.softmax(-1).gather(-1, draft))
        assert values.drafts == pair[0].flatten().tolist()
        assert values.confidence == pair[1].flatten().tolist()


@pytest.mark.parametrize("natural_in_head", [False, True])
def test_host_edits_preserve_float32_cutoffs_ties_and_first_mask_block(natural_in_head):
    m = _modules()
    from bdlm_serving.runtime.mixedq_llada_v1 import _HostScores, _select_host_edits

    rows = (B+5, B+2, B+7, 2*B+1, 2*B+3, 2*B+4, 2*B+5)
    old = (MASK, MASK, MASK, MASK, MASK, 7, 8)
    draft = m.torch.tensor([[4, 5, 6, 9, 10, 11, 12]])
    prob = m.torch.tensor([[.85, .85, .85, .80, .90, .50, .50]], dtype=m.torch.float32)
    prob[0, 6] = m.torch.nextafter(prob[0, 6], m.torch.tensor(1.0))
    if natural_in_head:
        prob[0, 2] = m.torch.nextafter(prob[0, 2], m.torch.tensor(1.0))
    host = _HostScores(draft.flatten().tolist(), prob.flatten().tolist())
    assert list(_select_host_edits(rows, old, host, MASK).items()) == list(
        m.select_edits(rows, old, draft, prob, MASK).items())


def _oracle_cross_block(torch, rows, inputs, keys, end, step):
    """Force one dirty-but-sampled block into a two-block dense joint.

    Step 0 resolves the head block and leaves the tail as MASK.  Step 1 has a
    no-MASK head with dirty rows and a sampled tail, so
    ``CombinedRequest._call`` must add the head dirty rows once.  Step 2 is the
    same shape, but the one-shot ledger must suppress the second resample.
    """
    del keys, end

    def decide(r, old):
        if r >= 2 * B:  # tail block: never change it in this fixture
            return old, 0.95
        if step == 0:
            return (_other(r) if old == MASK else old), 0.95
        if step == 1:
            # Head is fully resolved, so this is a pure T2T change.  It keeps
            # the head dirty for the next dense joint and exercises the strict
            # .50 T2T cutoff rather than the .85 MASK-admission cutoff.
            return (old if old == MASK else _other(old)), 0.60
        return old, 0.95

    return _oracle(torch, rows, inputs, decide)


def _oracle_eos(torch, rows, inputs, keys, end, step):
    """Write EOS at the first generated row and dirty one tail row."""
    del keys, end

    def decide(r, old):
        if step == 0:
            if r == B:
                return EOS, 0.95
            if r == 2 * B:
                return (_other(old) if old == MASK else old), 0.95
        return old, 0.95

    return _oracle(torch, rows, inputs, decide)


class _ScriptedBackend:
    """Minimal measured backend: deterministic logits plus the sealed sampler."""

    def __init__(self, oracle, select_edits):
        self.oracle, self.select_edits = oracle, select_edits
        self.step_index = -1
        self.calls = []

    def project(self, rows, inputs, keys, end):
        logits = self.oracle(rows, inputs, keys, end, self.step_index)
        self.calls.append(
            SimpleNamespace(
                rows=tuple(rows),
                inputs=tuple(inputs),
                keys=frozenset(keys),
                end=end,
                logits=logits.clone(),
                step=self.step_index,
            )
        )
        return dict(F=1, q=len(rows), visible_kv=end), logits

    def sample(self, logits, rows, sampled, old_ids, mask_id):
        # This is exactly the frozen _Payment.sample rule.  Keeping the
        # reference on the same rule isolates adapter errors from sampler
        # semantics.
        select = [rows.index(p) for p in sampled]
        scores = logits[select].float()
        token = scores.argmax(-1, keepdim=True)
        confidence = scores.softmax(-1).gather(-1, token)
        return self.select_edits(
            sampled, old_ids, token.T, confidence.T, mask_id
        )


def _snapshot(ctrl):
    """All mutable controller state that a preview must not change."""
    return dict(
        ids=tuple(ctrl.ids),
        origin=ctrl.origin,
        end=ctrl.end,
        head=ctrl.head,
        initialized=frozenset(ctrl.initialized),
        dirty=frozenset(ctrl.dirty),
        pending=ctrl.pending,
        version=ctrl.version,
        opened=frozenset(ctrl.opened),
        promoted=frozenset(ctrl.promoted),
        discarded=frozenset(ctrl.discarded),
        tokens=tuple(ctrl.tokens),
        done=ctrl.done,
        failed=ctrl.failed,
        stall=ctrl.stall,
        q=ctrl.q,
        arm=ctrl.arm,
        law=ctrl.law,
        mask_id=ctrl.mask_id,
        eos_ids=ctrl.eos_ids,
        eos_stop=ctrl.eos_stop,
        eos_signal_F=ctrl.eos_signal_F,
        resampled_blocks=frozenset(ctrl.resampled_blocks),
        early_resident=frozenset(ctrl.early_resident),
        records_len=len(ctrl.records),
        signals_len=len(ctrl.signals),
    )


def _make_pair(m, q, prompt, cap, oracle, **state_options):
    backend = _ScriptedBackend(oracle, m.select_edits)
    ref = m.CombinedRequest(
        backend,
        prompt,
        offer=q,
        cap=cap,
        law=m.Law(1, 8),
        mask_id=MASK,
        eos_ids=[EOS],
    )
    backend.calls.clear()  # drop the constructor prefill record
    backend.step_index = 0

    spec = m.RequestSpec("frozen", tuple(prompt), q, cap)
    frozen = m.FrozenState(spec, MASK, [EOS], VOCAB, **state_options)
    frozen.finish_prefill(len(prompt))
    return ref, frozen, backend


def _assert_projection_matches(p, before, event):
    assert tuple(p.rows) == tuple(event["rows"])
    assert tuple(p.sampled) == tuple(event["sampled"])
    assert p.phase == event["phase"]
    assert p.end == event["visible_kv"]
    assert set(range(p.end)) - set(p.keys) == set(event["masked_kv"])
    assert tuple(p.paid_dirty) == tuple(event["dirty_paid"])
    assert tuple(p.inputs) == tuple(before["ids"][r] for r in p.rows)
    assert event["q"] == len(p.rows)
    assert event["F"] == 1


def _run_pair(m, q, prompt, cap, oracle, *, stop_after=None, max_steps=200, reuse_choice=False,
              retain_history=True):
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector

    torch = m.torch
    ref, frozen, backend = _make_pair(m, q, prompt, cap, oracle, reuse_ordinary_choice=reuse_choice,
                                      reuse_prewrite_head=reuse_choice, reuse_joint_choice=reuse_choice,
                                      retain_paid_history=retain_history)
    frozen.observe_planning_head = True
    frozen.audit_prewrite_head = reuse_choice

    # The frozen prefill is a paid projection of exactly the prompt; it must
    # reproduce the sealed controller's initial trace before any decode call.
    assert ref.prefill == frozen.ctrl.prefill
    assert not ref.records and not frozen.ctrl.records
    assert _snapshot(ref) == _snapshot(frozen.ctrl)
    assert frozen.cached_end == len(prompt)

    step = 0
    while True:
        if stop_after is not None and step >= stop_after:
            break
        assert step < max_steps, "request did not finish within the test budget"
        assert not ref.done and not ref.failed

        before = _snapshot(frozen.ctrl)
        assert before == _snapshot(ref)
        assert before["records_len"] == len(ref.records)

        # Repeated previews are pure: they must return the same quote and must
        # not touch ids, dirty/initialized, retirement ledgers, EOS state or the
        # one-shot resample ledger.
        first = frozen.select()
        second = frozen.select()
        assert first == second
        assert frozen.select(reuse_prefix=True) == first
        direct = frozen.select(reuse_prefix=True, direct_rows=True)
        assert direct == first
        if reuse_choice:
            first = direct
        offers = (4, 8, 16, 32, 64)
        expected = {}
        for offer in offers:
            try:
                expected[offer] = frozen.quote_budget(offer)
            except InvalidBudgetVector:
                continue
        head = frozen.ctrl.block(frozen.head)
        for _ in range(2):
            assert list(frozen.quote_budgets(offers, head=head).items()) == list(expected.items())
        from tools.mixedq_scheduler32 import settles_head

        split = frozen.head+B
        required = head.dirty | (set(range(head.start, head.start+head.size))-head.resident)
        expected_usage = {
            offer: (len(call.rows), bool(call.sampled), any(p >= split for p in call.rows),
                    settles_head(frozen, head, call),
                    call.phase != "paid_eos" and not head.masks and required.issubset(call.rows)
                    and all(p >= split for p in call.sampled))
            for offer, call in expected.items()
        }
        assert frozen.quote_budget_usage(offers, head=head) == expected_usage
        assert frozen.quote_budget_usage(offers, head=head, direct_joint=True) == expected_usage
        if frozen.ctrl.eos_stop is None:
            dirty, required, masks, prefix, joint = frozen.counted_budget_state(head, True)
            expected_state = (head.size, (len(head.masks), head.size-len(head.resident), len(head.dirty)),
                              (dirty, required, masks, min(prefix, 2), joint))
            for available in (None, head):
                assert frozen.compact_budget_state(available, True, 2) == expected_state
        assert _snapshot(frozen.ctrl) == before

        backend.step_index = step
        event = ref.step()
        call = backend.calls[-1]
        assert call.step == step
        assert call.rows == tuple(first.rows)
        assert call.inputs == tuple(first.inputs)
        assert call.keys == frozenset(first.keys)
        assert call.end == first.end

        logits = oracle(first.rows, first.inputs, first.keys, first.end, step)
        assert torch.equal(logits, call.logits)

        _assert_projection_matches(first, before, event)
        changed, retired = frozen.finish(first, logits, reuse_paid_prefix=True)
        assert frozen.reused_ordinary_choice == (
            reuse_choice and q <= B and before["head"] >= B and event["phase"] == "ordinary"
        )
        assert frozen.reused_joint_choice == (reuse_choice and event["phase"] == "dense_joint")
        observed = frozen.paid_head_for_planning()
        if observed is not None:
            assert observed == frozen.ctrl.block(frozen.head)

        assert changed == {r: new for r, _, new in event["updates"]}
        assert retired == bool(event["retired"])
        assert frozen.last_event == event
        if retain_history:
            assert ref.records == frozen.ctrl.records
        else:
            assert len(frozen.ctrl.records) == len(ref.records)
        assert _snapshot(ref) == _snapshot(frozen.ctrl)

        assert frozen.done == ref.done
        assert frozen.tokens == ref.tokens
        assert frozen.ids == ref.ids
        assert frozen.head == ref.head
        assert frozen.dirty == ref.dirty
        assert frozen.cached_end == (
            max(ref.initialized) + 1 if ref.initialized else 0
        )

        step += 1
        if stop_after is None and ref.done:
            break

    if stop_after is None:
        assert ref.done and frozen.done
    return ref, frozen, step


def _bind_rows(rows):
    return tuple(rows)


@pytest.mark.parametrize("q", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("reuse_choice", [False, True])
def test_frozen_matches_combined_on_all_five_offers(q, reuse_choice):
    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_generic(
        m.torch, rows, inputs, keys, end, step
    )
    ref, frozen, steps = _run_pair(m, q, PROMPT, 69, oracle, reuse_choice=reuse_choice)

    expected = [_other(r) for r in range(len(PROMPT), len(PROMPT) + 69)]
    assert steps > 0
    assert ref.done and frozen.done
    assert ref.tokens == frozen.tokens == expected
    assert frozen.stop_reason == "max_new_tokens"
    # Q=2B is the only tier that issues a true two-block dense joint.
    assert any(row["phase"] == "dense_joint" for row in ref.records) == (q == 64)


@pytest.mark.parametrize("reuse_choice", [False, True])
@pytest.mark.parametrize("retain_history", [False, True])
def test_cross_block_one_shot_resample_and_dirty(reuse_choice, retain_history):
    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_cross_block(
        m.torch, rows, inputs, keys, end, step
    )
    ref, frozen, steps = _run_pair(
        m, 64, PROMPT, 200, oracle, stop_after=3, reuse_choice=reuse_choice, retain_history=retain_history
    )

    assert steps == 3
    assert not ref.done and not frozen.done
    assert frozen.head == ref.head == 2 * B
    assert frozen.dirty == ref.dirty == set()
    assert frozen.ctrl.resampled_blocks == ref.resampled_blocks == {B}
    assert frozen.ctrl.early_resident == ref.early_resident == {2 * B}

    trace = ref.records
    # Step 0: both blocks are native-sampled; only the head is resolved.
    assert tuple(trace[0]["sampled"]) == tuple(range(B, 3 * B))
    assert {r for r, _, _ in trace[0]["updates"]} == set(range(B, 2 * B))
    # Step 1: the head has no MASK but is dirty.  The one-shot ledger adds its
    # dirty rows to the tail's sampler cohort.
    assert tuple(trace[1]["sampled"]) == tuple(range(B, 3 * B))
    assert {r for r, _, _ in trace[1]["updates"]} == set(range(B, 2 * B))
    assert B in trace[1]["dirty_paid"]
    # Step 2: the head is still dirty, but the ledger must not add it again.
    # Its rows are paid by the dense projection yet excluded from sampling.
    assert tuple(trace[2]["sampled"]) == tuple(range(2 * B, 3 * B))
    assert trace[2]["updates"] == []
    assert tuple(trace[2]["dirty_paid"]) == tuple(range(B, 2 * B))
    assert trace[2]["retired"] == [B]


@pytest.mark.parametrize("reuse_choice", [False, True])
@pytest.mark.parametrize("retain_history", [False, True])
def test_eos_settlement_matches_reference(reuse_choice, retain_history):
    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_eos(
        m.torch, rows, inputs, keys, end, step
    )
    ref, frozen, steps = _run_pair(m, 64, PROMPT, 200, oracle, reuse_choice=reuse_choice,
                                   retain_history=retain_history)

    assert steps == 2
    assert ref.done and frozen.done
    assert ref.tokens == frozen.tokens == [EOS]
    assert frozen.stop_reason == "eos"
    assert ref.eos_stop == frozen.ctrl.eos_stop == len(PROMPT) + 1
    assert ref.eos_signal_F == frozen.ctrl.eos_signal_F == 1
    assert frozen.dirty == ref.dirty == set()

    assert tuple(ref.records[0]["sampled"]) == tuple(range(B, 3 * B))
    assert (B, MASK, EOS) in ref.records[0]["updates"]
    # EOS settlement pays the dirty EOS row and the dirty tail row in one
    # head+tail transaction, without sampling either block.
    assert tuple(ref.records[1]["rows"]) == (B, 2 * B)
    assert ref.records[1]["phase"] == "paid_eos"
    assert ref.records[1]["sampled"] == []
    assert ref.records[1]["updates"] == []
    assert ref.records[1]["retired"] == []


@pytest.mark.parametrize("reuse_choice", [False, True])
def test_clipped_cap_matches_reference(reuse_choice):
    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_generic(
        m.torch, rows, inputs, keys, end, step
    )
    ref, frozen, steps = _run_pair(m, 8, PROMPT30, 3, oracle, reuse_choice=reuse_choice)

    expected = [_other(r) for r in range(30, 33)]
    assert steps == 4
    assert ref.done and frozen.done
    assert ref.tokens == frozen.tokens == expected
    assert frozen.stop_reason == "max_new_tokens"
    assert frozen.ctrl.end == frozen.cached_end == 33
    assert frozen.head == ref.head == 32


def test_committed_kv_descriptors_preserve_the_frozen_plan_after_head_moves():
    m = _modules()
    from bdlm_serving.runtime.mixedq_request_srt import _Live, _decoder_plan

    state = m.FrozenState(m.RequestSpec("reuse", PROMPT30, 64, 96), MASK, [EOS], VOCAB)
    state.finish_prefill(len(PROMPT30))
    live = _Live(state, row=1, slots=list(range(1, 1+len(PROMPT30)+96)))
    saw_reuse = False
    saw_prefix = False
    for _ in range(30):
        if state.done:
            break
        call = state.select()
        selected = [(live, call, call.end)]
        expected = _decoder_plan(selected, frozen=True)
        reused = _decoder_plan(selected, frozen=True, reuse_committed=True)
        repeated = _decoder_plan(selected, frozen=True, reuse_committed=True)
        prefix_plan = _decoder_plan(selected, frozen=True, use_prefix=True)
        ordered_plan = _decoder_plan(selected, frozen=True, use_prefix=True, reuse_ordered=True)
        assert ordered_plan == prefix_plan
        assert expected == reused == repeated
        assert expected == replace(prefix_plan, receipt=expected.receipt)
        assert prefix_plan.receipt.requests[0].resident == expected.receipt.requests[0].resident
        saw_prefix |= getattr(prefix_plan.receipt.requests[0], "committed_prefix", None) is not None
        for first, second in zip(reused.receipt.requests[0].resident,
                                 repeated.receipt.requests[0].resident, strict=True):
            if first.read_only and not first.dirty:
                assert first is second
                saw_reuse = True
            else:
                assert first is not second
        state.finish(call, _oracle_generic(m.torch, call.rows, call.inputs, None, None, None))
    assert state.done and saw_reuse and saw_prefix


def test_external_offer_parks_dirty_tail_and_resumes_same_head_against_reference():
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector

    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_generic(m.torch, rows, inputs, keys, end, step)
    ref, frozen, backend = _make_pair(m, 32, PROMPT, 96, oracle)
    for i, offer in enumerate((64, 4, 64)):
        before = _snapshot(frozen.ctrl)
        quote = frozen.select(offer)
        brief = frozen.quote_budget(offer)
        assert (brief.rows, brief.sampled, brief.phase, brief.revision) == (
            quote.rows, quote.sampled, quote.phase, quote.revision)
        assert _snapshot(frozen.ctrl) == before
        assert (quote.requested_q, quote.revision) == (offer, i)
        ref.q, backend.step_index = offer, i
        event = ref.step()
        _assert_projection_matches(quote, before, event)
        frozen.finish(quote, backend.calls[-1].logits)
        assert _snapshot(frozen.ctrl) == _snapshot(ref)
        assert frozen.ctrl.records == ref.records
        if i == 1:
            assert frozen.head == B and 2*B in frozen.ctrl.early_resident
            assert len(quote.rows) == 4 and max(quote.keys) < 2*B
            assert frozen.dirty & set(range(2*B, 3*B)) == before["dirty"] & set(range(2*B, 3*B))
        with pytest.raises(InvalidBudgetVector, match="state revision"):
            frozen.finish(quote, backend.calls[-1].logits)


def test_external_eos_with_parked_debt_rejects_unsupported_low_offer_before_commit():
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector

    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_eos(m.torch, rows, inputs, keys, end, step)
    _, frozen, _ = _make_pair(m, 64, PROMPT, 128, oracle)
    first = frozen.select(64)
    frozen.finish(first, oracle(first.rows, first.inputs, first.keys, first.end, 0))
    before = _snapshot(frozen.ctrl)
    with pytest.raises(InvalidBudgetVector, match="settle parked EOS debt"):
        frozen.select(4)
    with pytest.raises(InvalidBudgetVector, match="settle parked EOS debt"):
        frozen.quote_budget(4)
    assert _snapshot(frozen.ctrl) == before
    paid = frozen.select(64)
    assert paid.phase == "paid_eos" and paid.rows == (B, 2*B) and paid.sampled == ()
    brief = frozen.quote_budget(64)
    assert (brief.rows, brief.sampled, brief.phase, brief.revision) == (
        paid.rows, paid.sampled, paid.phase, paid.revision)
    frozen.finish(paid, oracle(paid.rows, paid.inputs, paid.keys, paid.end, 1))
    assert frozen.done and frozen.tokens == [EOS] and not frozen.dirty


def test_shared_menu_eos_acceptance_uses_each_offer_actual_tail_debt():
    m = _modules()

    def emit(rows, inputs, keys, end, step):
        del keys, end, step
        return _oracle(m.torch, rows, inputs,
                       lambda r, old: (EOS if r == B else _other(r) if r < B+6 or r == 2*B else old, .95))

    _, frozen, _ = _make_pair(m, 64, PROMPT, 96, emit)
    first = frozen.select(64)
    frozen.finish(first, emit(first.rows, first.inputs, first.keys, first.end, 0))
    before = _snapshot(frozen.ctrl)
    menu = frozen.quote_budgets((4, 8, 16, 32, 64), head=frozen.ctrl.block(frozen.head))
    assert list(menu) == [4, 64]
    assert menu[4].rows == tuple(range(B, B+4))
    assert menu[64].rows == (*range(B, B+6), 2*B)
    assert all(call.phase == "paid_eos" and not call.sampled for call in menu.values())
    assert _snapshot(frozen.ctrl) == before


@pytest.mark.parametrize("debt", ((32,), (32, 64), tuple(range(32, 64))+(64,), (64, 75)))
def test_terminal_debt_counts_preserve_the_mandatory_grant(debt):
    from tools.mixedq_scheduler32 import BudgetPolicy

    m = _modules()
    state = m.FrozenState(m.RequestSpec("terminal", PROMPT, B, 2*B), MASK, [EOS], VOCAB)
    state.finish_prefill(B)
    state.ctrl.eos_stop = B+1
    state.ctrl.ids[B] = EOS
    state.ctrl.initialized.update(debt)
    state.ctrl.dirty.update(debt)
    ready = (SimpleNamespace(state=state),)
    db = SimpleNamespace(config={"runtime_row_limit": 256}, config_hash="test",
                         lookup=lambda *_a, **_k: {"status": "exact", "matched_cells": [], "iter": {"p50_ms": 1.}})
    options = dict(rows_only=True, shared_quote_menu=True, quote_usage=True, price_search=True)
    reference = BudgetPolicy(None, db, **options)
    candidate = BudgetPolicy(None, db, **options, terminal_counts=True)
    before = _snapshot(state.ctrl)
    expected, _ = reference.choose(ready)
    planned, proof = candidate.choose(ready, audit_menu_reuse=True)
    assert planned == expected
    assert proof["terminal_quote_hits"] == 1
    assert _snapshot(state.ctrl) == before


@pytest.mark.parametrize("menu_mode", ("ordinary", "counted", "compact"))
def test_ordinary_menu_reuse_accounts_for_prefix_capacity_and_preserves_live_rows(menu_mode):
    from tools.mixedq_scheduler32 import BudgetPolicy

    m = _modules()
    db = SimpleNamespace(config={"runtime_row_limit": 256}, config_hash="test",
                         lookup=lambda *_args, **_kw: {"status": "unsupported", "matched_cells": []})
    atlas = SimpleNamespace(estimate=lambda *_args: {"m2t": 1.})
    options = dict(rows_only=True, shared_quote_menu=True, quote_usage=True, price_search=True)
    counted = menu_mode != "ordinary"
    cached = BudgetPolicy(atlas, db, **options, reuse_menu=True, batch_planner=counted, counted_menu=counted,
                          compact_state=menu_mode == "compact")
    control = BudgetPolicy(atlas, db, **options)
    requests = []
    for start in (0, 8, 11):
        state = m.FrozenState(m.RequestSpec(str(start), PROMPT, 16, B), MASK, [EOS], VOCAB)
        state.finish_prefill(B)
        state.ctrl.initialized.update(range(B, 2*B))
        state.ctrl.ids[B:] = [MASK if start <= i < start+8 else 1 for i in range(B)]
        requests.append(SimpleNamespace(state=state))

    rows, proof = cached.choose(requests, audit_menu_reuse=True)
    reference, _ = control.choose(requests)
    assert rows == reference
    assert proof["menu_reuse"] == {"eligible": 3, "hits": 1}
    assert [next(q[1] for q in row["alternatives"] if q[0] == 16) for row in rows] == [8, 10, 10]
    assert requests[1].state.select(16).rows != requests[2].state.select(16).rows


@pytest.mark.skipif(not environ.get("MIXEDQ_NATIVE_QUOTE_TEST"), reason="native quote extension was not built")
def test_native_wave_quotes_reuse_only_current_ordinary_menu_entries():
    from bdlm_serving.runtime.mixedq_native_planner import NATIVE_QUOTE_FIELDS, load_native_quote_state
    from tools.mixedq_scheduler32 import BudgetPolicy

    m = _modules()
    native = load_native_quote_state(environ["MIXEDQ_NATIVE_QUOTE_TEST"])
    db = SimpleNamespace(config={"runtime_row_limit": 256}, config_hash="test",
                         lookup=lambda *_a, **_k: {"status": "exact", "matched_cells": [], "iter": {"p50_ms": 1.}})
    atlas = SimpleNamespace(estimate=lambda *_a: {"m2t": 1.})
    options = dict(rows_only=True, shared_quote_menu=True, quote_usage=True, price_search=True, batch_planner=True,
                   reuse_menu=True, counted_menu=True, compact_state=True)
    candidate = BudgetPolicy(atlas, db, **options, native_quote_state=native)
    baseline = BudgetPolicy(atlas, db, **options)
    requests = []
    for start in (1, 8, 11):
        state = m.FrozenState(m.RequestSpec(str(start), PROMPT, 16, 2*B), MASK, [EOS], VOCAB)
        state.finish_prefill(B)
        state.ctrl.initialized.update(range(B, 2*B))
        state.ctrl.ids[B:2*B] = [MASK if start <= i < start+8 else 1 for i in range(B)]
        state.ctrl.dirty.update((B, B+start))
        state._paid_head = (state.ctrl.version, state.head, state.ctrl.block(state.head))
        requests.append(SimpleNamespace(state=state))
    ready = tuple(requests)
    expected, _ = baseline.choose(ready, audit_menu_reuse=True)
    cold, cold_proof = candidate.choose(ready, audit_menu_reuse=True)
    warm, proof = candidate.choose(ready, audit_menu_reuse=True)
    assert expected == cold == warm
    assert cold_proof["native_quote_hits"] == 0 and proof["native_quote_hits"] == len(ready)
    assert proof["menu_reuse"] == {"eligible": 3, "hits": 3}
    cache = candidate.request_menus
    scratch = candidate.native_quote_scratch
    assert len(scratch) == NATIVE_QUOTE_FIELDS*len(ready)
    with pytest.raises(ValueError, match="does not match"):
        native(ready, cache, scratch[:-1])
    requests[0].state.ctrl.version += 1
    requests[1].state.ctrl.early_resident.add(2*B)
    requests[2].state.ctrl.eos_stop = B
    native(ready, cache, scratch)
    assert scratch == [None]*len(scratch)
    requests[1].state.ctrl.early_resident.clear()
    requests[1].state.spawn_fired = True
    native(ready, cache, scratch)
    assert scratch == [None]*len(scratch)

    # The extended path may read current rows after the paid-head snapshot
    # expires. Joint and EOS state still use the reference path.
    live_quote = load_native_quote_state(environ["MIXEDQ_NATIVE_QUOTE_TEST"], live_head=True)
    live_quote(ready, cache, scratch)
    assert scratch[0] is not None
    assert scratch[2] == requests[0].state.ctrl.version
    assert scratch[NATIVE_QUOTE_FIELDS:] == [None]*(2*NATIVE_QUOTE_FIELDS)
    state = requests[0].state
    state.ctrl.ids[B:2*B] = [1]*B
    state._paid_head = None
    state.ctrl.initialized.remove(2*B-1)
    current = (requests[0],)
    expected, _ = baseline.choose(current, audit_menu_reuse=True)
    candidate = BudgetPolicy(atlas, db, **options, native_quote_state=live_quote)
    cold, cold_proof = candidate.choose(current, audit_menu_reuse=True)
    warm, proof = candidate.choose(current, audit_menu_reuse=True)
    assert warm == cold == expected
    assert cold_proof["native_quote_hits"] == 0 and proof["native_quote_hits"] == 1
    state._paid_head = (state.ctrl.version, state.head, state.ctrl.block(state.head))
    with_snapshot, proof = candidate.choose(current, audit_menu_reuse=True)
    assert with_snapshot == expected and proof["paid_head_hits"] == 1


@pytest.mark.skipif(not (environ.get("MIXEDQ_NATIVE_QUOTE_TEST") and environ.get("MIXEDQ_NATIVE_PRICE_TEST")),
                    reason="native quote and price libraries were not built")
@pytest.mark.parametrize("mode", ["rows", "columns", "joint", "eos", "batched", "packed"])
def test_numeric_wave_preserves_frozen_menus_and_fallbacks(mode):
    import numpy as np

    from bdlm_serving.runtime.mixedq_native_planner import (
        NativePricePlanner, load_native_paid_block, load_native_quote_state,
    )
    from tools.mixedq_scheduler32 import BudgetPolicy, OFFERS

    m = _modules()
    gains = np.tile([0.25, -1., 2., 3., 4.], (B+1, B+1, B+1, 1))
    gains.flags.writeable = False

    def gain_value(masks, unresolved, dirty, q):
        value = float(gains[masks, unresolved, dirty, OFFERS.index(q)])
        return value if value >= 0 else None

    table = SimpleNamespace(flat=memoryview(gains.reshape(-1)), get=gain_value)
    unsupported = False

    def lookup(*args, **kwargs):
        return {"status": "unsupported", "matched_cells": []} if unsupported else {
            "status": "exact", "matched_cells": [], "iter": {"p50_ms": 1. + args[1]/100}}

    db = SimpleNamespace(config={"runtime_row_limit": 192}, config_hash="test", lookup=lookup)
    columns = mode != "rows"
    joint_menu = mode in ("joint", "eos", "batched", "packed")
    eos_menu = mode in ("eos", "batched", "packed")
    batched_quote = mode in ("batched", "packed")
    packed_head = mode == "packed"
    native_quotes = load_native_quote_state(environ["MIXEDQ_NATIVE_QUOTE_TEST"], numeric_menus=True,
                                           numeric_columns=columns, numeric_joint=joint_menu, numeric_eos=eos_menu,
                                           batched_quote=batched_quote, packed_paid_head=packed_head)
    options = dict(rows_only=True, trace_alternatives=False, shared_quote_menu=True, quote_usage=True,
                   price_search=True, reuse_menu=True, counted_menu=True, compact_state=True,
                   batch_planner=True, terminal_counts=True, gain_table=table, row_target=64)
    native = BudgetPolicy(None, db, **options, numeric_menus=native_quotes, numeric_menu_columns=columns,
                          numeric_joint_menu=joint_menu, numeric_eos_menu=eos_menu, batched_quote=batched_quote,
                          packed_paid_head=packed_head,
                          native_price=NativePricePlanner(environ["MIXEDQ_NATIVE_PRICE_TEST"]))
    reference = BudgetPolicy(None, db, **options)

    def state(name, prompt, cap):
        frozen = m.FrozenState(m.RequestSpec(name, prompt, B, cap), MASK, [EOS], VOCAB)
        frozen.finish_prefill(len(prompt))
        return SimpleNamespace(state=frozen)

    cold = state("cold", PROMPT30, 39)
    warm = state("warm", PROMPT, 2*B)
    joint = state("joint", PROMPT, 2*B)
    spawn = state("spawn", PROMPT30, 39)
    def terminal(name, prompt, debt):
        live = state(name, prompt, 2*B)
        ctrl = live.state.ctrl
        eos_at = len(prompt)
        ctrl.eos_stop = eos_at+1
        ctrl.ids[eos_at] = EOS
        ctrl.initialized.update(debt)
        ctrl.dirty.update(debt)
        return live

    head_debt = terminal("eos-head", PROMPT30, (30, 31))
    tail_debt = terminal("eos-tail", PROMPT, (2*B,))
    full_head_debt = terminal("eos-both", PROMPT, (*range(B, 2*B), 2*B+1))
    terminal_states = (head_debt, tail_debt, full_head_debt)
    warm.state.ctrl.initialized.update(range(B, 2*B))
    warm.state.ctrl.ids[B:B+9] = [1]*9
    warm.state.ctrl.dirty.update((B, B+9))
    warm.state._paid_head = (0, B, warm.state.ctrl.block(B))
    if packed_head:
        capture = load_native_paid_block(environ["MIXEDQ_NATIVE_QUOTE_TEST"])
        block, snapshot = capture(warm.state.ctrl, B)
        assert block == warm.state._paid_head[2]
        warm.state._paid_head = (0, B, block, snapshot)
    joint.state.ctrl.early_resident.add(2*B)
    joint.state.ctrl.initialized.update(range(B, 3*B))
    joint.state.ctrl.ids[B:2*B] = [1]*B
    joint.state.ctrl.dirty.add(B)
    joint.state.ctrl.resampled_blocks.add(B)
    spawn.state.spawn_fired = True
    ready = (cold, warm, joint, spawn, *terminal_states)
    before = [_snapshot(live.state.ctrl) for live in ready]
    retained = []
    for fifo, audit in ((ready, True), (ready[::-1], False), (ready[:3], True), (ready, False)):
        expected, proof = reference.choose(fifo)
        chosen, receipt = native.choose(fifo, audit_menu_reuse=audit)
        assert chosen == expected and receipt["coverage"] == proof["coverage"]
        assert receipt["predicted_iter"] == proof["predicted_iter"]
        terminal_count = sum(live in terminal_states for live in fifo)
        expected_hits = 2 + sum(live in (joint, spawn) for live in fifo) * joint_menu + terminal_count * eos_menu
        assert receipt["numeric_menu_hits"] == expected_hits
        assert receipt["terminal_quote_hits"] == terminal_count
        assert receipt["numeric_eos_hits"] == terminal_count * eos_menu
        if packed_head:
            assert receipt["packed_paid_head_hits"] == 1
        terminal_grants = {row["rid"]: (row["offer"], row["quoted_rows"], row["successor_offer"])
                           for row in chosen if row["rid"].startswith("eos-")}
        if terminal_count:
            assert terminal_grants == {"eos-head": (B, 2, None), "eos-tail": (2*B, 1, "eos_debt"),
                                       "eos-both": (B, B, "eos_debt")}
        retained.append((chosen, expected))
    assert [_snapshot(live.state.ctrl) for live in ready] == before
    assert all(chosen == expected for chosen, expected in retained)

    if packed_head:
        warm.state.ctrl.version += 1
        expected, _ = reference.choose((warm,))
        chosen, receipt = native.choose((warm,), audit_menu_reuse=True)
        assert chosen == expected and receipt["packed_paid_head_hits"] == 0
        assert receipt["numeric_menu_hits"] == 1

    if batched_quote:
        # Distinguish a stale open signal from a cold block, and a tail edit
        # eligible for the one-time resample from an existing tail MASK.
        spawn.state.ctrl.initialized.add(B)
        joint.state.ctrl.ids[2*B:3*B] = [1]*B
        joint.state.ctrl.dirty.add(2*B)
        pair = (spawn, joint)
        expected, _ = reference.choose(pair)
        chosen, receipt = native.choose(pair, audit_menu_reuse=True)
        assert chosen == expected and receipt["numeric_menu_hits"] == len(pair)
        assert [(row["k"], row["successor_offer"]) for row in chosen] == [(0, None), (1, "resident")]

    # An uncovered time table still goes through the existing safe fallback.
    unsupported = True
    native.costs.clear()
    reference.costs.clear()
    expected, _ = reference.choose(ready)
    chosen, receipt = native.choose(ready)
    assert chosen == expected and receipt["numeric_wave_fallback"]
    assert all(chosen == expected for chosen, expected in retained)


@pytest.mark.skipif(not environ.get("MIXEDQ_NATIVE_QUOTE_TEST"), reason="native quote library was not built")
@pytest.mark.parametrize("sample_eos", [False, True])
@pytest.mark.parametrize("native_span", ["0", "1"])
def test_native_paid_block_follows_real_paid_retirement_and_eos(sample_eos, native_span, monkeypatch):
    from bdlm_serving.runtime.mixedq_native_planner import load_native_paid_block

    monkeypatch.setenv("SCHEDULER_NATIVE_PAID_SPAN", native_span)
    m = _modules()
    capture = load_native_paid_block(environ["MIXEDQ_NATIVE_QUOTE_TEST"])
    spec = m.RequestSpec("paid-block", PROMPT30, 8, 40)
    reference, packed = (
        m.FrozenState(spec, MASK, [EOS], VOCAB, observe_planning_head=True, paid_block_factory=factory)
        for factory in (None, capture)
    )
    for request in (reference, packed):
        request.finish_prefill(len(PROMPT30))
        assert request._paid_head is None
    packed.audit_prewrite_head = True
    packed_heads = set()
    for _ in range(64):
        expected, quoted = reference.select(), packed.select()
        assert expected == quoted
        scores = _oracle(m.torch, quoted.rows, quoted.inputs,
                         lambda pos, token: (EOS if sample_eos and pos == 33 else 1, .99))
        assert reference.finish(expected, scores) == packed.finish(quoted, scores)
        assert _snapshot(reference.ctrl) == _snapshot(packed.ctrl)
        old = reference._paid_head
        new = packed._paid_head
        if old is None:
            assert new is None
        else:
            assert new[:3] == old
            assert packed.paid_head_for_planning() == packed.ctrl.block(packed.head)
            assert len(new) == 4
            assert packed.packed_heads_built >= 1
            packed_heads.add(packed.head)
        if packed.done:
            break
    assert packed.done and packed.tokens == reference.tokens
    assert {0, B} <= packed_heads
    assert packed._paid_head is None


@pytest.mark.parametrize("invalidate", ("drop_resident", "dirty"))
def test_projection_prefix_checks_live_visibility_after_it_is_cached(invalidate):
    m = _modules()
    state = m.FrozenState(m.RequestSpec("projection-prefix", PROMPT, 32, 2*B), MASK, [EOS], VOCAB)
    state.finish_prefill(B)
    profile = []
    assert state.select(reuse_prefix=True, direct_rows=True, projection_profile=profile) == state.select()
    assert profile[0][1:] == (True, True)

    if invalidate == "drop_resident":
        state.ctrl.initialized.remove(0)
    else:
        state.ctrl.dirty.add(0)
    profile.clear()
    exact = state.select()
    assert 0 not in exact.keys
    assert state.select(reuse_prefix=True, direct_rows=True, projection_profile=profile) == exact
    assert profile[0][1:] == (False, False)


@pytest.mark.parametrize("reuse_choice", [False, True])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("fault", ["missing", "wrong-prefix", "wrong-suffix", "extra"])
def test_paid_prefix_still_rejects_an_incorrect_visibility_receipt(
        reuse_choice, partitioned, fault, monkeypatch):
    monkeypatch.setenv("SCHEDULER_PARTITIONED_PAID_KEYS", str(int(partitioned)))
    m = _modules()
    state = m.FrozenState(m.RequestSpec("wrong-visible-prefix", PROMPT, 32, 2*B), MASK, [EOS], VOCAB,
                          reuse_ordinary_choice=reuse_choice)
    state.finish_prefill(B)
    call = state.select(32, reuse_prefix=True, direct_rows=reuse_choice)
    logits = _oracle_generic(m.torch, call.rows, call.inputs, call.keys, call.end, 0)
    before = _snapshot(state.ctrl)
    extra = call.end
    bad_keys = {"missing": call.keys-{0},
                "wrong-prefix": (call.keys-{0}) | {extra},
                "wrong-suffix": (call.keys-{call.rows[-1]}) | {extra},
                "extra": call.keys | {extra}}[fault]
    with pytest.raises(RuntimeError, match="Paid projection differs"):
        state.finish(replace(call, keys=bad_keys), logits, reuse_paid_prefix=True)
    assert state.ctrl.failed and _snapshot(state.ctrl) == {**before, "failed": True}
    state = m.FrozenState(state.spec, MASK, [EOS], VOCAB, reuse_ordinary_choice=reuse_choice)
    state.finish_prefill(B)
    call = state.select(32, reuse_prefix=True, direct_rows=reuse_choice)
    profile = []
    state.finish(call, logits, reuse_paid_prefix=True, payment_profile=profile)
    assert profile == [True]
    assert state.reused_ordinary_choice == reuse_choice
    assert state.used_partitioned_paid_keys == partitioned


def test_deferred_prompt_extrema_rejects_nonfinite_before_next_forward():
    from bdlm_serving.runtime.mixedq_request_srt import _Driver, _finite_extrema

    torch = _modules().torch
    driver = _Driver.__new__(_Driver)
    for value in (float("nan"), float("inf"), -float("inf")):
        driver.pending_prompt_check = _finite_extrema(torch.tensor([[0., value]]))
        with pytest.raises(RuntimeError, match="finite hidden-state row"):
            driver.drain_prompt_check()
        assert driver.pending_prompt_check is None
    driver.pending_prompt_check = _finite_extrema(torch.tensor([[0., 1.]]))
    driver.drain_prompt_check()
    assert driver.pending_prompt_check is None


@pytest.mark.parametrize("finite,owns,error", [
    (True, True, None), (True, False, ValueError), (False, True, RuntimeError),
    (False, False, RuntimeError),
])
def test_joint_prelaunch_does_not_certify_a_failed_check(finite, owns, error):
    from types import SimpleNamespace

    from bdlm_serving.runtime.mixedq_request_srt import _Driver

    torch = _modules().torch
    driver = _Driver.__new__(_Driver)
    driver.pending_prompt_check = torch.tensor(finite)
    bound = SimpleNamespace(pending_ownership=torch.tensor(owns))
    if error is None:
        driver.drain_prelaunch_checks(bound)
        assert bound.pending_ownership is driver.pending_prompt_check is None
    else:
        with pytest.raises(error):
            driver.drain_prelaunch_checks(bound)
        assert bound.pending_ownership.item() is owns
        assert driver.pending_prompt_check.item() is finite


@pytest.mark.parametrize("reuse_prefix", (False, True))
@pytest.mark.parametrize("ordered", (False, True))
def test_bad_external_quote_in_second_request_does_not_reserve_or_consume_first_request(
        monkeypatch, reuse_prefix, ordered):
    from bdlm_serving.runtime.mixedq_budget_input import (
        BudgetGrant, BudgetVector, InvalidBudgetVector, OrderedBudgetVector,
    )
    from bdlm_serving.runtime.mixedq_request_srt import _Driver

    m = _modules()
    oracle = lambda rows, inputs, keys, end, step: _oracle_eos(m.torch, rows, inputs, keys, end, step)
    _, settling, _ = _make_pair(m, 64, PROMPT, 128, oracle)
    joint = settling.select(64)
    settling.finish(joint, oracle(joint.rows, joint.inputs, joint.keys, joint.end, 0))
    regular = m.FrozenState(m.RequestSpec("regular", PROMPT, 16, 128), MASK, [EOS], VOCAB)
    regular.finish_prefill(len(PROMPT))
    driver = _Driver.__new__(_Driver)
    driver.frozen = True
    driver.profile_projection = False
    driver.reuse_projection_prefix = reuse_prefix
    driver.direct_projection_rows = reuse_prefix
    driver.decoder_wave = 3
    driver.live = [SimpleNamespace(state=s, released=False) for s in (regular, settling)]
    monkeypatch.setattr(driver, "reserve_wave", lambda *args: pytest.fail("invalid vector reserved GPU rows"))
    before = [_snapshot(x.state.ctrl) for x in driver.live]

    def invalid_vector(wave, ready):
        return BudgetVector(wave, (BudgetGrant(ready[0].rid, ready[0].revision, 16),
                                   BudgetGrant(ready[1].rid, ready[1].revision, 4)))

    def ordered_vector():
        return OrderedBudgetVector(3, ((regular.spec.request_id, regular.ctrl.version, 16),
                                       (settling.spec.request_id, settling.ctrl.version, 4)))

    with pytest.raises(InvalidBudgetVector, match="settle parked EOS debt"):
        driver.decode(one_wave=True, budget_source=None if ordered else invalid_vector,
                      ordered_budget_source=ordered_vector if ordered else None)
    assert driver.decoder_wave == 3
    assert [_snapshot(x.state.ctrl) for x in driver.live] == before


def test_reused_slot_entries_follow_live_dirty_prefix_and_slot_ownership():
    from bdlm_serving.runtime.mixedq_request_srt import _Live, _committed_prefix, _resident_slots, _write_slots

    state = SimpleNamespace(head=2, dirty={3}, ctrl=SimpleNamespace(initialized={0, 1, 2, 3, 4}))
    live = _Live(state, 0, slots=[10, 11, 20, 21, 22])
    prefix = _committed_prefix(live)
    before = _resident_slots(live, True, False, prefix, reuse_slot_entries=True)
    assert before == _resident_slots(live, True, False, prefix)
    assert _resident_slots(live, True, False, prefix, reuse_slot_entries=True)[3] is before[3]
    writes = _write_slots(live, (3, 4), True)
    assert _write_slots(live, (3, 4), True)[1] is writes[1]
    state.dirty.clear()
    live.slots[4] = 23
    after = _resident_slots(live, True, False, prefix, reuse_slot_entries=True)
    assert after == _resident_slots(live, True, False, prefix)
    assert not after[3].dirty and after[4].slot == 23
    assert _write_slots(live, (3, 4), True) == _write_slots(live, (3, 4), False)
    state.head = 4
    prefix = _committed_prefix(live)
    assert _resident_slots(live, True, False, prefix, reuse_slot_entries=True)[3].read_only


def _private_layout_example(index, rows, q, *, dirty_prefix=False):
    from bdlm_serving.runtime.mixedq_llada_v1 import Projection
    from bdlm_serving.runtime.mixedq_request_srt import _Live

    initialized = set(range(32)) | {32, 33, 37, 63, 64, 65, 75, 95}
    dirty = {32, 37, 64}
    if dirty_prefix:
        dirty.add(1)
    ctrl = SimpleNamespace(initialized=initialized, dirty=dirty, ids=list(range(96)), end=96,
                           done=False, failed=False, version=7)
    state = SimpleNamespace(head=32, origin=32, ctrl=ctrl, dirty=dirty,
                            spec=SimpleNamespace(request_id=str(index)), may_execute_2b=lambda: True)
    live = _Live(state, index, slots=list(range(1+100*index, 97+100*index)))
    visible_end = 64 if rows[-1] < 64 else 96
    keys = frozenset(p for p in ((initialized-dirty) | set(rows)) if p < visible_end)
    call = Projection(rows, rows[:1], "test", tuple(rows), keys, max(keys)+1,
                      tuple(sorted(dirty.intersection(rows))), str(index), 7, q)
    return live, call, call.end


@pytest.mark.parametrize("reuse_prefix_facts, slot_prefix", [(False, False), (True, False), (False, True)])
def test_private_layout_matches_receipts_for_head_joint_and_tail_only(reuse_prefix_facts, slot_prefix):
    from bdlm_serving.runtime.mixedq_plan import build_plan
    from bdlm_serving.runtime.mixedq_private_layout import compile_private_layout, verify_private_layout
    from bdlm_serving.runtime.mixedq_request_srt import _committed_prefix, _decoder_receipt, _slot_prefix

    selected = (_private_layout_example(0, (32,), 64), _private_layout_example(1, (33, 64), 64),
                _private_layout_example(2, (65, 66), 64, dirty_prefix=True))
    plan = compile_private_layout(selected, committed_prefix=_slot_prefix if slot_prefix else _committed_prefix,
                                  max_slot=300,
                                  reuse_prefix_facts=reuse_prefix_facts)
    verify_private_layout(plan, build_plan(_decoder_receipt(selected, True, use_prefix=True, reuse_read_prefix=True)))
    assert plan.requests[0].requested_q == 32
    assert [g.kind for g in plan.groups] == ["head", "head", "tail", "tail"]
    assert 32 in plan.groups[0].read.positions
    assert 37 not in plan.groups[0].read.positions
    assert 64 not in plan.groups[1].read.positions and 64 in plan.groups[2].read.positions
    assert {33, 63, 65, 66}.issubset(plan.groups[3].read.positions)
    assert 1 not in plan.groups[3].read.positions
    assert plan.prefix_groups == 3
    assert plan.slot_prefix_groups == (3 if slot_prefix else 0)


@pytest.mark.parametrize("bounded_prefix_scan", [False, True])
def test_split_read_prefix_keeps_reference_positions_and_ownership_operands(bounded_prefix_scan):
    from dataclasses import replace
    from bdlm_serving.runtime.mixedq_compact_ownership import pack_ownership
    from bdlm_serving.runtime.mixedq_plan import MalformedReceipt, build_plan
    from bdlm_serving.runtime.mixedq_private_layout import (
        SplitPrefixRead, compile_private_layout, verify_private_layout,
    )
    from bdlm_serving.runtime.mixedq_request_srt import _decoder_receipt, _slot_prefix

    selected = (_private_layout_example(0, (32,), 64), _private_layout_example(1, (33, 64), 64),
                _private_layout_example(2, (65, 66), 64, dirty_prefix=True))
    opts = dict(committed_prefix=_slot_prefix, max_slot=300)
    control = compile_private_layout(selected, **opts)
    split_opts = dict(split_read_prefix=True, bounded_prefix_scan=bounded_prefix_scan, **opts)
    phases = {}
    candidate = compile_private_layout(selected, phase_profile=phases, **split_opts)
    assert candidate == compile_private_layout(selected, **split_opts)
    assert phases["requests"] == len(selected)
    assert all(phases[name] > 0 for name in ("projection", "prefix", "slots_and_aliases", "visibility",
                                             "read_groups", "request_output", "final_output"))
    verify_private_layout(candidate, build_plan(_decoder_receipt(selected, True, use_prefix=True)))
    assert sum(type(g.read) is SplitPrefixRead for g in candidate.groups) == control.slot_prefix_groups == 3
    assert pack_ownership(candidate.groups, candidate.groups, candidate.owners, 96) == pack_ownership(
        control.groups, control.groups, control.owners, 96)
    live, projection, end = selected[0]
    for dropped in (1, 32):
        wrong = replace(projection, keys=projection.keys-{dropped} | {35})
        with pytest.raises(MalformedReceipt, match="frozen projection"):
            compile_private_layout(((live, wrong, end), *selected[1:]), **split_opts)
    live.state.ctrl.initialized.add(len(live.slots) + 64)
    with pytest.raises(MalformedReceipt, match="outside the allocated lease"):
        compile_private_layout(selected, **split_opts)


def test_prefix_alias_index_matches_full_layout_across_reuse_and_rejects_parked_alias():
    from bdlm_serving.runtime.mixedq_plan import CrossRequestAlias, MalformedReceipt
    from bdlm_serving.runtime.mixedq_private_layout import PrefixAliasIndex, compile_private_layout
    from bdlm_serving.runtime.mixedq_request_srt import _slot_prefix

    first = _private_layout_example(0, (32,), 4)
    second = _private_layout_example(1, (33, 64), 64)
    options = dict(committed_prefix=_slot_prefix, max_slot=300, split_read_prefix=True)
    index = PrefixAliasIndex()

    def same(*rows):
        assert compile_private_layout(rows, prefix_alias_index=index, **options) == compile_private_layout(
            rows, **options)

    same(first, second)
    same(second, first)
    assert index.reused_slots == 64
    one, two = first[0], second[0]
    parked = one.slots[75]
    one.slots[75] = two.slots[1]
    with pytest.raises(CrossRequestAlias):
        compile_private_layout((first, second), prefix_alias_index=index, **options)
    one.slots[75] = parked

    previous = two.slots[1]
    two.slots[1] = one.slots[0]
    with pytest.raises(CrossRequestAlias):
        compile_private_layout((first, second), prefix_alias_index=index, **options)
    two.slots[1] = previous
    same(first, second)
    same(second)
    recycled = _private_layout_example(0, (32,), 4)
    same(recycled, second)
    with pytest.raises(MalformedReceipt, match="out-of-pool"):
        compile_private_layout((recycled, second), prefix_alias_index=index, **{**options, "max_slot": 31})
    same(recycled, second)


@pytest.mark.parametrize("reuse_prefix_facts, slot_prefix", [(False, False), (True, False), (False, True)])
def test_private_layout_rejects_stale_projection_and_invisible_slot_aliases(reuse_prefix_facts, slot_prefix):
    from dataclasses import replace
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
    from bdlm_serving.runtime.mixedq_plan import CrossRequestAlias, MalformedReceipt
    from bdlm_serving.runtime.mixedq_private_layout import compile_private_layout
    from bdlm_serving.runtime.mixedq_request_srt import _committed_prefix, _slot_prefix

    first = _private_layout_example(0, (32,), 4)
    second = _private_layout_example(1, (64,), 64)
    live, call, end = second
    options = dict(committed_prefix=_slot_prefix if slot_prefix else _committed_prefix, max_slot=300,
                   reuse_prefix_facts=reuse_prefix_facts)
    with pytest.raises(InvalidBudgetVector, match="current revision"):
        compile_private_layout([first, (live, replace(call, revision=6), end)], **options)
    with pytest.raises(MalformedReceipt, match="frozen projection"):
        compile_private_layout([first, (live, replace(call, keys=call.keys-{33}), end)], **options)
    live.state.may_execute_2b = lambda: False
    with pytest.raises(InvalidBudgetVector, match="legal 2B"):
        compile_private_layout([first, second], **options)
    live.state.may_execute_2b = lambda: True
    first[0].slots[75] = live.slots[64]  # Parked tail of a head-only request.
    with pytest.raises(CrossRequestAlias):
        compile_private_layout([first, second], **options)


@pytest.mark.parametrize("slot_prefix", [False, True])
def test_private_layout_prefix_facts_do_not_certify_a_changed_lease_or_pool(slot_prefix):
    from bdlm_serving.runtime.mixedq_plan import MalformedReceipt
    from bdlm_serving.runtime.mixedq_private_layout import compile_private_layout
    from bdlm_serving.runtime.mixedq_request_srt import _committed_prefix, _slot_prefix

    selected = [_private_layout_example(0, (32,), 4)]
    options = dict(committed_prefix=_slot_prefix if slot_prefix else _committed_prefix, max_slot=300,
                   reuse_prefix_facts=not slot_prefix)
    layout = compile_private_layout(selected, **options)
    with pytest.raises(MalformedReceipt, match="out-of-pool"):
        compile_private_layout(selected, **{**options, "max_slot": 31})
    live = selected[0][0]
    original = live.slot_prefix if slot_prefix else live.committed_prefix
    live.slots[1] = 250
    updated = compile_private_layout(selected, **options)
    assert layout.groups[0].read.slots[1] == 2
    assert updated.groups[0].read.slots[1] == 250
    assert (live.slot_prefix if slot_prefix else live.committed_prefix) is not original
    with pytest.raises(MalformedReceipt, match="out-of-pool"):
        compile_private_layout(selected, **{**options, "max_slot": 249})


def test_prewrite_head_is_reused_before_payment_without_hiding_new_dirty_rows():
    m = _modules()
    spec = m.RequestSpec("prewrite", PROMPT, 4, 129)
    reference, candidate = (m.FrozenState(spec, MASK, (EOS,), VOCAB, observe_spawn=True,
                                          observe_planning_head=True, reuse_prewrite_head=opt)
                            for opt in (False, True))
    for state in (reference, candidate):
        state.finish_prefill(len(PROMPT))
    candidate.audit_prewrite_head = True
    consumed = 0
    for desired in (4, 64, 4, 16, 32, 8, 64, 4, 32, 32, 32):
        if reference.done:
            break
        q = 32 if desired == 64 and not reference.may_execute_2b() else desired
        expected, actual = (state.select(q, reuse_prefix=True, direct_rows=True) for state in (reference, candidate))
        assert actual == expected
        logits = _oracle_generic(m.torch, actual.rows, actual.inputs, None, None, None)
        assert candidate.finish(actual, logits, reuse_paid_prefix=True) == reference.finish(
            expected, logits, reuse_paid_prefix=True)
        consumed += candidate.reused_prewrite_head
        assert _snapshot(candidate.ctrl) == _snapshot(reference.ctrl)
        assert candidate.last_event == reference.last_event
        assert candidate.paid_head_for_planning() == reference.paid_head_for_planning()
    assert consumed >= 3


def test_prefix_ledger_checks_token_values_dirty_debt_and_the_original_prompt():
    from bdlm_serving.runtime.mixedq_request_srt import _Live, _check_kv_ledger, _committed_prefix

    ids = [3, 4, 5, 6, 7, 8]
    dirty = {4}
    valid = set(range(6))
    state = SimpleNamespace(head=4, origin=2, ids=ids, dirty=dirty, spec=SimpleNamespace(prompt_ids=(3, 4)),
                            ctrl=SimpleNamespace(initialized=valid))
    live = _Live(state, 1, slots=list(range(11, 17)), kv_ids=[3, 4, 5, 6, 9, 8])
    prefix = _committed_prefix(live)
    assert _check_kv_ledger(live, True) == ({4}, 0)
    assert _check_kv_ledger(live, True, prefix) == ({4}, 4)
    live.kv_ids[3] = 16
    with pytest.raises(RuntimeError, match="dirty debt"):
        _check_kv_ledger(live, True, prefix)
    dirty.add(3)
    assert _check_kv_ledger(live, True, prefix) == ({3, 4}, 0)
    dirty.remove(3)
    valid.remove(3)
    assert _check_kv_ledger(live, True, prefix) == ({4}, 0)
    ids[0] = live.kv_ids[0] = 17
    with pytest.raises(RuntimeError, match="prompt"):
        _check_kv_ledger(live, True, prefix)


def test_bind_prompt_cross_block_read_ranges(monkeypatch):
    """``bind_prompt`` must read only prefix + current B32 block per query."""
    from bdlm_serving.runtime import mixedq_srt

    sentinel = object()
    captured = {}

    def fake_bind_layout(
        fb,
        backend,
        hq,
        hkv,
        dim,
        scale,
        lengths,
        positions,
        writes,
        qlens,
        reads,
        groups,
        pack,
        restore,
    ):
        captured.update(
            fb=fb,
            backend=backend,
            hq=hq,
            hkv=hkv,
            dim=dim,
            scale=scale,
            lengths=lengths,
            positions=positions,
            writes=writes,
            qlens=qlens,
            reads=reads,
            groups=groups,
            pack=pack,
            restore=restore,
        )
        return sentinel

    monkeypatch.setattr(mixedq_srt, "_bind_layout", fake_bind_layout)

    live1 = SimpleNamespace(
        state=SimpleNamespace(origin=70), slots=list(range(101, 171))
    )
    live2 = SimpleNamespace(
        state=SimpleNamespace(origin=35), slots=list(range(201, 236))
    )
    jobs = [
        (live1, _bind_rows(range(70)), 70, 0),
        (live2, _bind_rows(range(35)), 35, 0),
    ]
    fb = object()

    assert mixedq_srt.bind_prompt(fb, jobs, "sglang_triton") is sentinel
    assert captured["fb"] is fb
    assert captured["backend"] == "sglang_triton"
    assert (captured["hq"], captured["hkv"], captured["dim"]) == (16, 4, 128)
    assert captured["scale"] is None

    assert captured["lengths"] == [70, 35]
    assert captured["positions"] == tuple(range(70)) + tuple(range(35))
    assert captured["writes"] == tuple(range(101, 171)) + tuple(range(201, 236))
    assert captured["qlens"] == [32, 32, 6, 32, 3]

    reads = [
        tuple(range(101, 133)),
        tuple(range(101, 165)),
        tuple(range(101, 171)),
        tuple(range(201, 233)),
        tuple(range(201, 236)),
    ]
    groups = [
        (0, tuple(range(32))),
        (0, tuple(range(64))),
        (0, tuple(range(70))),
        (1, tuple(range(32))),
        (1, tuple(range(35))),
    ]
    assert captured["reads"] == reads
    assert captured["groups"] == groups
    assert captured["pack"] == captured["restore"] == tuple(range(105))

    # The first chunk must not see the future; the second chunk (query rows
    # 32..63) may read the whole first two blocks; the clipped third chunk
    # reads through the real prompt end only.
    assert len(reads[0]) == 32 and reads[0][-1] == 132
    assert len(reads[1]) == 64 and reads[1][-1] == 164
    assert len(reads[2]) == 70 and reads[2][-1] == 170
    assert groups[1] == (0, tuple(range(64)))
