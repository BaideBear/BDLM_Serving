"""Q128 L contracts with fake handles and pure row planning; no model or torch."""
from contextlib import ExitStack, contextmanager
import sys
from types import SimpleNamespace as Obj

import pytest

from bdlm_serving.methods.t2t import serving_profiles
from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.ordered_p import q128_parent_open as l


def req(**kw):
    args = dict(origin=10, ordinal=0, cursor=0, rebuild=False, max_new_tokens=2048,
                law=Law(1, 4), _no_accepted_eos=lambda c: not getattr(c, "eos", False),
                _clean_prefix=lambda *a: ())
    return Obj(**(args | kw))


def tail(**kw):
    args = dict(ordinal=1, can_sample=True, rows=Obj(
        initialized=set(range(32)), accepted={0}, dirty={2, 8}, status="running"))
    return Obj(**(args | kw))


@pytest.mark.parametrize("route", ["sparse", "drain"])
def test_residual_keeps_debt_first_and_samples_tail_cold_independently(route):
    r, h, t = req(), Obj(ordinal=0), tail()
    plan, sampled = l.residual(r, h, t, route, head_q=122)
    assert plan.rows == (268, 274, 298, 299, 300, 301)
    assert plan.dirty == (268, 274)
    assert sampled == plan.cold == (298, 299, 300, 301)
    assert t.rows.dirty == {2, 8} and t.rows.initialized == set(range(32))


def test_tail_can_pay_dirty_without_advancing_its_sampling_clock():
    r, h, t = req(), Obj(ordinal=0), tail(can_sample=False)
    plan, sampled = l.residual(r, h, t, "drain", head_q=127)
    assert plan.rows == plan.dirty == (268,) and sampled == ()


@pytest.mark.parametrize(("route", "head_q", "upstream", "succ"), [
    ("verify", 100, {}, {}), ("verify_paid", 100, {}, {}), ("rebuild", 100, {}, {}),
    ("drain", 128, {}, {}), ("drain", 100, {"rebuild": True}, {}),
    ("drain", 100, {"cursor": 128}, {}), ("drain", 100, {}, {"eos": True}),
    ("sparse", 100, {"max_new_tokens": 256}, {}), ("sparse", 100, {}, {"ordinal": 2}),
])
def test_no_lending_across_barriers(route, head_q, upstream, succ):
    assert l.residual(req(**upstream), Obj(ordinal=0), tail(**succ), route, head_q) == (None, ())


def test_dirty_first_selects_high_debt_but_projects_in_address_order():
    plan = l.dirty_first({240, 255}, range(256))
    assert plan == (*range(126), 240, 255)
    with pytest.raises(RuntimeError, match="Invalid new-epoch debt"):
        l.dirty_first({999}, range(256))
    with pytest.raises(RuntimeError, match="Duplicate"):
        l.dirty_first([240, 240], range(256))


def test_transaction_checks_dirty_by_physical_block():
    def part(ordinal, sampled):
        return dict(ordinal=ordinal, rows=[0], dirty_before=[0], dirty_after=sampled,
                    sampled=sampled, admitted=[], revoked=[], input_changed=sampled,
                    age_before=1, age_after=1 + bool(sampled))

    event = dict(ordinal=0, route="drain", decoder_Q=2, positions=[10, 266],
                 parts=[part(0, []), part(1, [0])], head_Q=1, tail_Q=1,
                 tail_sampled_Q=1, tail_paid_dirty_Q=1)
    assert l.check_transaction(10, event) == dict(dirty_before=2, dirty_after=1, dirty_paid=2)
    event["parts"][1]["dirty_before"].append(0)
    with pytest.raises(RuntimeError, match="Duplicate/invalid"):
        l.check_transaction(10, event)
    event["parts"][1]["dirty_before"].pop()
    with pytest.raises(RuntimeError, match="Duplicated decoder"):
        l.check_transaction(10, dict(event, positions=[10, 10]))


def test_open_signal_needs_previous_sample_in_current_head_and_space():
    r = req(rows=Obj(accepted=set(range(192))))
    h = Obj(eos=False)
    event = dict(route="sparse", sampled_absolute=[1], ordinal=0)
    assert l.open_signal(r, event, h)
    assert not l.open_signal(r, dict(event, route="drain"), h)
    assert not l.open_signal(r, dict(event, ordinal=1), h)
    assert not l.open_signal(r, event, Obj(eos=True))


def test_stock_boundary_retains_handle_without_extra_forward_or_close(monkeypatch):
    module = "experiments.t2t.serving_slots.gemma_fixed_dual"
    monkeypatch.setitem(sys.modules, module, Obj(Canvas=lambda ordinal, rows, sampler: Obj(ordinal=ordinal)))
    event = dict(route="sparse", sampled_absolute=[1], ordinal=0)

    class Handle:
        status = "ready"
        _request = req(rows=Obj(accepted=set(range(192))), sampler=object())
        calls = closes = 0

        def step(self, q):
            assert q == 128
            self.calls += 1
            return event

        def close(self):
            self.closes += 1

    h = Handle()
    monkeypatch.setattr(serving_profiles, "open_strict_gemma", lambda *a: h)

    def stock(*args):
        with ExitStack() as stack:
            handle = serving_profiles.open_strict_gemma()
            stack.callback(handle.close)
            handle.step(128)
            try:
                handle.step(128)
            except Exception:
                pytest.fail("Historical driver swallowed the handoff")
        pytest.fail("Should stop at the stock boundary")

    monkeypatch.setattr(l.parent, "stock", stock)
    actual, prefix, finished = l.stock_boundary(None, None, None, None)
    assert actual is h and prefix == [event] and finished is None
    assert (h.calls, h.closes) == (1, 0)
    assert "step" not in vars(h) and "close" not in vars(h)
    actual.close()
    assert h.closes == 1


def test_mixed_drain_calls_native_once_and_advances_only_tail(monkeypatch):
    class RNG:
        def get_state(self):
            return self

        def clone(self):
            return self

    @contextmanager
    def mask(*a):
        yield {i: True for i in range(30)}

    @contextmanager
    def expert(*a):
        yield dict(mixed_layer_calls=30, expert_group_calls=60)

    base = "experiments.t2t.serving_slots.ordered_p."
    monkeypatch.setitem(sys.modules, "torch", Obj(equal=lambda a, b: a is b))
    monkeypatch.setitem(sys.modules, base + "gemma_stock_open_parent_lqual",
                        Obj(mask_tape=mask, replay=lambda *a: pytest.fail("Unexpected diagnostic")))
    monkeypatch.setitem(sys.modules, base + "gemma_stock_open_parent_experts", Obj(mixed_experts=expert))
    r = req(tick=7, tokens=[])
    h = Obj(ordinal=0, rows=Obj(dirty=set(range(122)), initialized=set(range(256)), accepted={100}),
            sampler=Obj(age=48, rng=RNG()))
    t = tail(sampler=Obj(age=1, rng=RNG()))
    got = []

    def native(states, pos, sampled, prefix, cold, offer, route):
        got.append((list(states), pos, sampled, prefix, cold, offer, route))
        r.tick += 1
        h.rows.dirty.clear()
        t.sampler.age += 1
        return dict(route=route, encoded=False, parts=[
            dict(rows=list(range(122)), prefix=[], sampled=[], dirty_before=list(range(122)),
                 dirty_after=[], age_before=48, age_after=48),
            dict(rows=[2, 8, 32, 33, 34, 35], sampled=[32, 33, 34, 35], dirty_before=[2, 8],
                 dirty_after=[35], age_before=1, age_after=2),
        ])

    policy = l._OpenPolicy.__new__(l._OpenPolicy)
    policy.req, policy.rear, policy.diagnose, policy.native_apply = r, t, False, native
    pos = tuple(range(10, 132))
    event = policy.apply([h], pos, (), (), (), 128, "drain")
    assert got == [([h, t], pos + (268, 274, 298, 299, 300, 301), {298, 299, 300, 301}, (),
                    (298, 299, 300, 301), 128, "drain")]
    assert event["head_Q"] == 122 and event["tail_Q"] == 6 and event["tail_sampled_Q"] == 4
    assert event["tail_dirty_before_absolute"] == [268, 274] and event["tail_dirty_after_absolute"] == [301]
    assert (h.sampler.age, t.sampler.age, r.tick) == (48, 2, 8)


def test_commit_only_promotes_via_new_epoch_bank():
    r = req(tail=None, bank=Obj(live=[11, 267]))
    t = tail(sampler=Obj(age=3))
    policy = l._OpenPolicy.__new__(l._OpenPolicy)
    policy.req, policy.rear, policy.promoted, policy.discarded = r, t, set(), set()

    def native():
        assert r.tail is t
        r.ordinal, r.sampler, r.rows, r.rebuild = t.ordinal, t.sampler, t.rows, True
        r.bank = Obj(live=[])
        return True

    policy.stock_commit = native
    assert policy.commit()
    assert r.tail is None and policy.rear is None and policy.promoted == {1}
    assert r.rebuild and not r.bank.live and r.sampler.age == 3


def proof(route, *, promoted=False, rebuild=False):
    return dict(witness={route: dict(strict_equal=True, mask_all_30=True, tail_sampled_Q=1,
                                    tick=1, head_Q=80, tail_Q=1, logits_max_delta={})},
                promoted=[1] if promoted else [],
                trace=[dict(route="rebuild", positions=list(l.dirty_first({255}, range(256))),
                            dirty_before_absolute=[255], rebuild_missing=list(range(256)))] if rebuild else [])


def test_both_live_causal_routes_and_dirty_promotion_required():
    sparse = proof("sparse", promoted=True, rebuild=True)
    drain = proof("drain")
    with pytest.raises(RuntimeError, match="drain"):
        l.require_causal([sparse])
    with pytest.raises(RuntimeError, match="promotion"):
        l.require_causal([proof("sparse"), drain])
    assert l.require_causal([sparse, drain]) == dict(
        routes=["drain", "sparse"], rebuild_F=1, reordered_rebuild_F=1)


def test_s_failure_never_runs_l(monkeypatch):
    def bad(*a, **kw):
        raise ValueError("S parity failed")

    monkeypatch.setattr(l.parent, "qualify", bad)
    with pytest.raises(ValueError, match="S parity failed"):
        l.qualify_and_pair({}, None, None, lambda i: pytest.fail("L was invoked"), qualification_indices=[0])


def test_requested_formal_does_not_run_after_partial_causal_qualification(monkeypatch):
    monkeypatch.setattr(l.parent, "qualify", lambda ref, s, *, run_l, report: (s(0), run_l())[1])
    bill = dict(F=6, decoder_F=5, decoder_Q=384, encoder_F=1)
    monkeypatch.setattr(l.parent, "stock", lambda *a: bill)

    def treatment(*a, diagnose):
        assert diagnose, "formal L was invoked before both causal routes qualified"
        return dict(proof("sparse", promoted=True, rebuild=True), **bill, diagnostic_F=4, diagnostic_Q=400)

    monkeypatch.setattr(l, "treatment", treatment)
    reports = []
    with pytest.raises(RuntimeError, match="drain"):
        l.qualify_and_pair({}, None, None, lambda _: (None, None), qualification_indices=[0],
                           formal=True, report=reports.append)
    assert [r["kind"] for r in reports] == ["q128-L-qualification-case"]
    assert set(reports[0]["S"]) == set(bill)
