"""CPU tests for the DiffusionGemma OPEN32 controller.

No model, no checkpoint, no GPU and no inference.  The mixin is exercised over
a fake request base; the production AblationRequest binding is imported lazily
and is not touched here.
"""
from copy import deepcopy
from hashlib import sha256
import json
import os
import sys
from types import SimpleNamespace as NS

import pytest

from experiments.t2t.serving_slots.ordered_p import gemma_open32 as g
from experiments.t2t.serving_slots.ordered_p import gemma_open32_launch as launch
from experiments.t2t.serving_slots.ordered_p import gemma_open32_run as run


B = g.B
BASE = 10          # origin; block starts are 10, 266, 522, ...


class Rows:
    def __init__(self, accepted=(), initialized=(), dirty=()):
        self.accepted = frozenset(accepted)
        self.initialized = frozenset(initialized)
        self.dirty = frozenset(dirty)
        self.status = "running"


class Sampler:
    def __init__(self):
        self.age = 0
        self.phase = "sample"
        self.ids = [0] * B


class Canvas:
    def __init__(self, ordinal, rows=None, sampler=None):
        self.ordinal = ordinal
        self.rows = rows or Rows()
        self.sampler = sampler or Sampler()

    @property
    def can_sample(self):
        return self.rows.status == "running" and self.sampler.age < 48 and len(self.rows.accepted) < B


class Fake(g.Open32Mixin):
    """Fake base with the same surface the mixin uses on the real request."""

    def __init__(self, arm="S", p=None, q=32, accepted=None, dirty=()):
        p = p or g.P(1, 4)
        self._open32_init(arm=arm, p=p, open_q=q)
        self.status, self.tick, self.ordinal, self.origin = "ready", 0, 0, BASE
        self.max_new_tokens, self.fixed_q, self.law = 2048, q, p.law
        self.cursor, self.tokens, self.rebuild, self.tail = 0, [], False, None
        accepted = range(B) if accepted is None else accepted
        self.rows = Rows(accepted=accepted, initialized=range(B), dirty=dirty)
        self.sampler = Sampler()
        self.bank = NS(live=set(range(BASE, BASE + B)))
        self.model, self.verify_projections = None, False
        self.applied = []

    def _head_canvas(self):
        return Canvas(self.ordinal, self.rows, self.sampler)

    def _spawn(self):
        self.tail = Canvas(self.ordinal + 1, Rows(), Sampler())
        return self.tail

    def _clean_prefix(self, canvas, unresolved, start):
        return []

    def _no_accepted_eos(self, head):
        return True

    def _apply(self, states, pos, sample, prefix, cold, offer, route):
        self.applied.append((tuple(c.ordinal for c in states), tuple(pos),
                             tuple(sorted(sample)), tuple(prefix), tuple(cold), offer, route))
        for canvas in states:
            base = self.origin + B * canvas.ordinal
            local = tuple(p - base for p in pos if base <= p < base + B)
            sampled = tuple(p - base for p in sample if base <= p < base + B)
            if route == "sparse" and sampled:
                canvas.rows.initialized |= set(local)
                canvas.rows.accepted |= set(sampled)
                canvas.rows.dirty = (canvas.rows.dirty - set(local)) | set(sampled)
                canvas.sampler.age += 1
            elif route == "sparse":
                canvas.rows.initialized |= set(local)
        self.tick += 1
        event = dict(tick=self.tick - 1, ordinal=self.ordinal, offer=offer, q=len(pos),
                     route=route, positions=list(pos), parts=[], encoded=False,
                     encoder_Q=0, decoder_F=1, decoder_Q=len(pos), encoder_F=0,
                     discarded=[], promoted=None)
        for canvas in states:
            base = self.origin + B * canvas.ordinal
            local = tuple(p - base for p in pos if base <= p < base + B)
            sampled = tuple(p - base for p in sample if base <= p < base + B)
            event["parts"].append(dict(
                ordinal=canvas.ordinal, phase="sample" if sampled else "drain",
                rows=list(local), sampled=list(sampled), prefix=[], dirty_before=[],
                age_before=0, admitted=[], edited=[], revoked=[], input_changed=[]))
        return event


def test_p_validation_and_digest():
    assert g.P(1, 4).law.num == 1 and g.P(1, 4).law.den == 4
    assert g.P.parse("3/8").digest() == g.P(3, 8).digest()
    assert g.P(1, 4).digest() != g.P(1, 8).digest()
    for bad in ((1, 3), (4, 8), (0, 4)):
        with pytest.raises(ValueError):
            g.P(*bad)
    with pytest.raises(ValueError):
        g.P.parse("1/3")


def test_tail_and_boundary_predicates():
    assert g.tail_ready(64, B, eos_in_head=False, cold_full_next=True)
    assert g.tail_ready(1, B, eos_in_head=False, cold_full_next=True)
    assert not g.tail_ready(0, B, eos_in_head=False, cold_full_next=True)
    assert not g.tail_ready(65, B, eos_in_head=False, cold_full_next=True)
    assert not g.tail_ready(64, B, eos_in_head=True, cold_full_next=True)
    assert not g.tail_ready(64, B, eos_in_head=False, cold_full_next=False)
    assert g.boundary_ready(True, True)
    assert not g.boundary_ready(False, True)
    assert not g.boundary_ready(True, False)


def test_open_rejection_reasons():
    token = g.OpenToken("tail", BASE + B, BASE, 0, 0)
    kw = dict(arm="L", head_start=BASE, head_masks=64, opened=set(), done=False,
              eos_in_head=False, grant=g.OPEN_ROWS, tail_exists=False,
              cold_full=True, version=0, tick=0)
    assert g.open_rejection(token, **kw) is None
    assert g.open_rejection(token, **{**kw, "arm": "S"}) == "ineligible_arm"
    assert g.open_rejection(token, **{**kw, "arm": "D"}) == "ineligible_arm"
    assert g.open_rejection(token, **{**kw, "opened": {BASE + B}}) == "duplicate"
    assert g.open_rejection(token, **{**kw, "version": 1}) == "expired"
    assert g.open_rejection(token, **{**kw, "eos_in_head": True}) == "eos"
    assert g.open_rejection(token, **{**kw, "grant": 64}) == "short_grant"
    assert g.open_rejection(token, **{**kw, "head_masks": 65}) == "expired"
    assert g.open_rejection(token, **{**kw, "tail_exists": True}) == "expired"
    assert g.open_rejection(token, **{**kw, "cold_full": False}) == "not_full_cold_block"
    boundary = g.OpenToken("boundary", BASE, BASE - B, 0, 0)
    assert g.open_rejection(boundary, **{**kw, "cold_full": True}) is None
    assert g.open_rejection(boundary, **{**kw, "arm": "D"}) is None
    assert g.open_rejection(boundary, **{**kw, "arm": "S"}) == "ineligible_arm"


def test_cold_full_is_origin_aligned_not_modulo_block():
    fake = Fake(arm="L", accepted=())
    fake.rows = Rows(accepted=(), initialized=())
    assert fake._cold_full(BASE)
    assert fake._cold_full(BASE + B)          # next block is cold
    assert not fake._cold_full(BASE + 1)      # not a block start
    fake.opened.add(BASE)
    assert not fake._cold_full(BASE)
    fake.opened.clear()
    fake.rows.initialized = frozenset({0})
    assert not fake._cold_full(BASE)


def test_S_never_signals_or_opens_at_the_quarter_state():
    fake = Fake(arm="S", accepted=range(B - 64))
    event = fake.step(32)
    assert event["route"] != "open32"
    assert fake.pending is None and fake.signals == [] and fake.opened == set()
    assert fake.open_F == 0
    fake.status = "done"
    assert fake.report()["open_F"] == 0


def test_L_signals_at_the_quarter_tail_then_executes_exactly_32_rows():
    fake = Fake(arm="L", accepted=range(B - 64))
    fake.step(32)
    assert fake.pending is not None and fake.pending.kind == "tail"
    assert fake.pending.block_start == BASE + B and fake.pending.parent_start == BASE
    assert fake.pending.after_F == fake.tick and fake.pending.parent_version == fake.tick
    signal = [s for s in fake.signals if s["event"] == "signal"][0]
    assert signal["unresolved"] == 32 and 0 < 4 * signal["unresolved"] <= B

    event = fake.step(32)
    assert event["route"] == "open32" and event["open_kind"] == "tail"
    assert event["q"] == g.OPEN_ROWS and len(event["positions"]) == g.OPEN_ROWS
    assert event["positions"] == list(range(BASE + B, BASE + B + g.OPEN_ROWS))
    assert event["head_sampler_age_before"] == event["head_sampler_age_after"]
    assert event["head_initialized_before"] == event["head_initialized_after"]
    assert event["head_accepted_before"] == event["head_accepted_after"]
    assert fake.opened == {BASE + B} and fake.open_F == 1 and fake.open_Q == 32
    assert fake.tail is not None and fake.tail.rows.initialized == frozenset(range(32))
    assert fake.tail.sampler.age == 1

    decision = [s for s in fake.signals if s["event"] == "decision"][-1]
    assert decision["reason"] is None and decision["grant"] == g.OPEN_ROWS


def test_L_does_not_signal_outside_the_quarter_state():
    for accepted in (range(B - 129), range(B)):
        fake = Fake(arm="L", accepted=accepted)
        fake.step(32)
        assert fake.pending is None, accepted


def test_L_does_not_signal_when_the_next_block_is_not_cold():
    fake = Fake(arm="L", accepted=range(B - 64))
    fake.tail = Canvas(1, Rows(initialized=range(8)), Sampler())
    fake.step(32)
    assert fake.pending is None


def test_D_is_boundary_only_and_rejects_a_tail_grant():
    fake = Fake(arm="D", accepted=range(B - 64))
    fake.step(32)
    assert fake.pending is None, "D must not emit a tail signal"

    fake.pending = g.OpenToken("tail", BASE + B, BASE, fake.tick, fake.tick)
    event = fake.step(32)
    assert event["route"] != "open32"
    decision = [s for s in fake.signals if s["event"] == "decision"][-1]
    assert decision["reason"] == "ineligible_arm"
    assert fake.opened == set() and fake.open_F == 0

    # A fresh boundary is a legal D grant.
    fake2 = Fake(arm="D", accepted=range(B - 64))
    fake2.ordinal, fake2.rows, fake2.sampler = 1, Rows(), Sampler()
    fake2.tail = None
    fake2._after_ordinary(dict(q=32, sampled_absolute=[]), 32, 0, None, 0)
    assert fake2.pending is not None and fake2.pending.kind == "boundary"


def test_boundary_signal_is_legal_for_L_but_not_S():
    for arm, expected in (("L", True), ("S", False)):
        fake = Fake(arm=arm, accepted=range(B - 64))
        fake.ordinal, fake.rows, fake.sampler = 1, Rows(), Sampler()
        fake2_tail = None
        fake._after_ordinary(dict(q=32, sampled_absolute=[]), 32, 0, fake2_tail, 0)
        assert (fake.pending is not None) is expected


def test_ordinary_pays_head_debt_first_and_lends_only_leftover_room_to_the_tail():
    fake = Fake(arm="L", accepted=range(B), dirty={5})
    fake.tail = Canvas(1, Rows(initialized=range(32), dirty=range(32)), Sampler())
    fake.tail_opened = True
    event = fake._ordinary(32, fake._head_canvas(), BASE)
    assert event["q"] == 32 and event["route"] == "drain"
    assert BASE + 5 in event["positions"]
    assert sum(p >= BASE + B for p in event["positions"]) == 31

    # Once the tail has no debt, the leftover room samples tail cold rows.
    fake.tail.rows.dirty = frozenset()
    event = fake._ordinary(32, fake._head_canvas(), BASE)
    assert event["route"] == "sparse"
    assert BASE + 5 in event["positions"]
    assert sum(p >= BASE + B for p in event["sampled_absolute"]) == 31


def test_p_search_is_S_only_and_refuses_an_open_block():
    with pytest.raises(g.Open32Error, match="E_P_SEARCH_OPEN"):
        g.run_p_search("L", g.P(1, 4), lambda arm, p: dict(open_F=0, opened=[]))
    with pytest.raises(g.Open32Error, match="E_P_SEARCH_OPEN"):
        g.run_p_search("D", g.P(1, 4), lambda arm, p: dict(open_F=0, opened=[]))
    clean = dict(open_F=0, opened=[])
    assert g.run_p_search("S", g.P(1, 4), lambda arm, p: clean) is clean
    with pytest.raises(g.Open32Error, match="E_P_SEARCH_OPEN"):
        g.run_p_search("S", g.P(1, 4), lambda arm, p: dict(open_F=1, opened=[BASE + B]))


def test_p_search_never_constructs_an_open_arm():
    fake = Fake(arm="S", accepted=range(B - 64))
    fake.status = "done"
    tape = g.run_p_search("S", g.P(1, 4), lambda arm, p: fake.report())
    assert tape["open_F"] == 0 and tape["opened"] == []


def test_D_cannot_be_used_as_the_control():
    assert g.require_control("S") is None
    for arm in ("D", "L"):
        with pytest.raises(g.Open32Error, match="E_D_AS_CONTROL"):
            g.require_control(arm)


def test_boundary_grant_is_rejected_when_a_tail_is_parked():
    token = g.OpenToken("boundary", BASE, BASE - B, 0, 0)
    kw = dict(arm="L", head_start=BASE, head_masks=0, opened=set(), done=False,
              eos_in_head=False, grant=g.OPEN_ROWS, cold_full=True, version=0, tick=0)
    assert g.open_rejection(token, **{**kw, "tail_exists": True}) == "expired"
    assert g.open_rejection(token, **{**kw, "tail_exists": False}) is None


def synthetic_report(arm, *, p=None, opens=(), signals=(), commits=(), output=None):
    p = p or g.P(1, 4)
    trace = []
    for event in opens:
        trace.append(event)
    for event in commits:
        trace.append(event)
    return dict(arm=arm, p=str(p), p_sha=p.digest(), q=32, status="done",
                output_ids=output or [], F=len(trace), Q=sum(e["q"] for e in trace),
                ordinary_F=sum(e.get("route") != "open32" for e in trace),
                ordinary_Q=sum(e["q"] for e in trace if e.get("route") != "open32"),
                open_F=sum(e.get("route") == "open32" for e in trace),
                open_Q=sum(e["q"] for e in trace if e.get("route") == "open32"),
                max_decoder_Q=max((e["q"] for e in trace), default=0),
                opened=sorted({e["opened"] for e in trace if e.get("route") == "open32"}),
                promoted=[], discarded=[], signals=list(signals), trace=trace)


def open_event(kind="tail", q=g.OPEN_ROWS, *, head_age=(0, 0), head_init=(0, 0),
               opened=BASE + B):
    return dict(route="open32", open_kind=kind, q=q, positions=list(range(opened, opened + q)),
                sampled_absolute=list(range(opened, opened + q)), sampled_ids=[0] * q,
                head_sampler_age_before=head_age[0], head_sampler_age_after=head_age[1],
                head_initialized_before=head_init[0], head_initialized_after=head_init[1],
                commit_len=0, eos_stop=False, opened=opened)


def test_audit_report_flags_each_named_failure():
    p = g.P(1, 4)
    good = synthetic_report("L", p=p, opens=[open_event()])
    assert g.audit_report(good, arm="L", p=p) == []

    s_open = synthetic_report("S", p=p, opens=[open_event()])
    assert "E_S_OPENED" in g.audit_report(s_open, arm="S", p=p)

    d_tail = synthetic_report("D", p=p, opens=[open_event("tail")])
    assert "E_D_TAIL_OPEN" in g.audit_report(d_tail, arm="D", p=p)

    wide = synthetic_report("L", p=p, opens=[open_event(q=64)],
                            signals=[dict(event="decision", grant=64, reason=None)])
    codes = g.audit_report(wide, arm="L", p=p)
    assert {"E_NEXT_CALL_WIDTH", "E_DENSE_WIDTH", "E_OPEN_OFFER"} <= set(codes)

    age = synthetic_report("L", p=p, opens=[open_event(head_age=(0, 1))])
    assert "E_HEAD_AGE_CHANGED" in g.audit_report(age, arm="L", p=p)

    rows = synthetic_report("L", p=p, opens=[open_event(head_init=(0, 32))])
    assert "E_HEAD_ROWS_CHANGED" in g.audit_report(rows, arm="L", p=p)

    late = synthetic_report("L", p=p, opens=[open_event()],
                            signals=[dict(event="signal", kind="tail", unresolved=100)])
    assert "E_OPEN_AT" in g.audit_report(late, arm="L", p=p)

    partial = synthetic_report("L", p=p, opens=[open_event()],
                               commits=[dict(route="verify", q=256, positions=[],
                                             commit_len=128, eos_stop=False)])
    assert "E_PARTIAL_COMMIT" in g.audit_report(partial, arm="L", p=p)

    assert "E_P_MISMATCH" in g.audit_report(synthetic_report("S", p=g.P(1, 8)),
                                            arm="S", p=p)
    assert "E_ARM_MISMATCH" in g.audit_report(synthetic_report("S", p=p),
                                              arm="L", p=p)


def test_audit_pair_requires_identical_frozen_p_and_pre_open_trace():
    p = g.P(1, 4)
    ordinary = dict(route="sparse", q=32, positions=list(range(BASE, BASE + 32)),
                    sampled_absolute=list(range(BASE, BASE + 32)),
                    sampled_ids=[0] * 32, commit_len=0, eos_stop=False)
    control = synthetic_report("S", p=p, commits=[ordinary])
    opened = open_event()
    treatment = synthetic_report("L", p=p, commits=[ordinary, opened])
    failures, exposed = g.audit_pair(control, treatment, p=p)
    assert failures == [] and exposed is True

    bad = deepcopy(treatment)
    bad["trace"][0]["positions"][0] += 1
    failures, _ = g.audit_pair(control, bad, p=p)
    assert "E_PRE_OPEN_DIVERGENCE" in failures

    other = synthetic_report("L", p=g.P(1, 8), commits=[ordinary, opened])
    failures, _ = g.audit_pair(control, other, p=p)
    assert "E_P_MISMATCH" in failures

    # A legitimate negative control: L never opens, and the outputs agree.
    same = synthetic_report("L", p=p, commits=[ordinary], output=[1, 2])
    control_same = synthetic_report("S", p=p, commits=[ordinary], output=[1, 2])
    failures, exposed = g.audit_pair(control_same, same, p=p)
    assert failures == [] and exposed is False


def test_audit_pair_flags_a_short_first_open():
    p = g.P(1, 4)
    control = synthetic_report("S", p=p)
    treatment = synthetic_report("L", p=p, opens=[open_event(q=16)])
    failures, exposed = g.audit_pair(control, treatment, p=p)
    assert exposed is True and "E_NEXT_CALL_WIDTH" in failures


def test_check_report_is_cpu_only():
    report = g.check()
    assert report["block"] == B and report["open_rows"] == 32
    assert report["offers"] == [32, 64, 128]
    assert report["shares"] == ["0/1", "1/8", "1/4", "3/8"]
    assert report["arms"]["S"] == "control"
    assert report["arms"]["D"] == "attribution only"
    assert report["arms"]["L"] == "tail open"
    assert report["primary"] == ["S", "L"]
    assert "E_P_SEARCH_OPEN" in report["failure_codes"]
    assert "E_PARTIAL_COMMIT" in report["failure_codes"]


def test_cli_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gemma_open32.py", "--help"])
    with pytest.raises(SystemExit) as error:
        g.main()
    assert error.value.code == 0
    capsys.readouterr()


def test_arm_order_rotates_but_S_and_L_always_both_run():
    assert run.arm_order(0, False) == ("S", "L")
    assert run.arm_order(1, False) == ("L", "S")
    assert run.arm_order(2, True) == ("D", "S", "L")
    assert run.arm_order(3, True) == ("S", "L", "D")
    for index in range(6):
        for include_d in (False, True):
            arms = run.arm_order(index, include_d)
            assert "S" in arms and "L" in arms
            assert ("D" in arms) is include_d


def _registration(tmp_path, **changes):
    record = dict(schema=run.P_SCHEMA, status="frozen", selection_arms=["S"],
                  samples_sha256=run.SAMPLES_SHA, p=[1, 4],
                  p_only_evidence_sha256="a" * 64)
    record.update(changes)
    path = tmp_path / "frozen-p.json"
    path.write_text(json.dumps(record))
    return path, sha256(path.read_bytes()).hexdigest()


def test_freeze_accepts_only_the_S_only_p_search(tmp_path):
    path, digest = _registration(tmp_path)
    assert run.freeze(path, digest) == g.P(1, 4)

    path, digest = _registration(tmp_path, selection_arms=["S", "L"])
    with pytest.raises(ValueError, match="S-only"):
        run.freeze(path, digest)

    path, digest = _registration(tmp_path, p=[1, 3])
    with pytest.raises(ValueError, match="S-only"):
        run.freeze(path, digest)

    path, digest = _registration(tmp_path, status="draft")
    with pytest.raises(ValueError, match="S-only"):
        run.freeze(path, digest)

    path, digest = _registration(tmp_path)
    with pytest.raises(ValueError, match="SHA256"):
        run.freeze(path, "0" * 64)


def test_launch_lock_paths_match_the_p_only_worker():
    assert launch.lock_paths("A0") == [
        "/dev/shm/gpu-a0.lock",
        "/dev/shm/formal-7a38ffc-A0.lock",
    ]
    assert launch.lock_paths("A1") == [
        "/dev/shm/gpu-a1.lock",
        "/dev/shm/formal-7a38ffc-A1.lock",
        "/dev/shm/gpu-a1.tail-overlap-v1.lock",
    ]
    assert launch.lock_paths("A3") == [
        "/dev/shm/gpu-a3.lock",
        "/dev/shm/formal-7a38ffc-A3.lock",
        "/dev/shm/gpu-a3.tail-overlap-v1.lock",
    ]


def test_launch_acquire_and_release(tmp_path):
    paths = [tmp_path / "gpu.lock", tmp_path / "lane.lock"]
    handles = launch.acquire_all([str(p) for p in paths])
    assert handles is not None
    launch.release(handles)
    handles = launch.acquire_all([str(p) for p in paths])
    assert handles is not None
    launch.release(handles)


def test_launch_refuses_a_non_n1_host_and_a_missing_stage():
    with pytest.raises(SystemExit, match="refusing to run on"):
        launch.main(["qualify", "--lane", "A1", "--stage", "/nonexistent"])
    with pytest.raises(SystemExit, match="missing staged checkout"):
        launch.main(["qualify", "--lane", "A1", "--stage", "/nonexistent",
                     "--allow-other-host"])


def test_mother_parity_checks_output_f_q_and_short_prefix():
    mother = {(0, 32, (0, 1)): dict(
        i=0, q=32, p=[0, 1], ids=[1, 2, 3], F=10, Q=None, decoder_Q=74,
        encoder_F=1, decoder_F=9, input_sha256="abc", correct=True)}
    row = dict(index=0, q=32, p=[0, 1], output_ids=[1, 2, 3], F=10, Q=330,
               decoder_F=9, encoder_F=1, input_sha256="abc", correct=True)
    assert run.mother_parity(mother, row)["status"] == "pass"
    # A longer row with the same first three IDs is a short-prefix match.
    assert run.mother_parity(mother, dict(row, output_ids=[1, 2, 3, 9]))["status"] == "pass"
    # A changed prefix, F, Q or input is a failure.
    assert run.mother_parity(mother, dict(row, output_ids=[1, 2, 4]))["status"] == "fail"
    assert run.mother_parity(mother, dict(row, F=11))["status"] == "fail"
    assert run.mother_parity(mother, dict(row, Q=331))["status"] == "fail"
    assert run.mother_parity(mother, dict(row, input_sha256="zzz"))["status"] == "fail"
    assert run.mother_parity({}, row)["status"] == "missing"


def test_sampler_identity_fails_closed():
    files = {key: f"h{i}" for i, key in enumerate(run.SAMPLER_KEYS)}
    stack = {"files": files}
    assert run.check_sampler({"sampler_sha256": files}, stack)["status"] == "pass"
    assert run.check_sampler({}, stack)["status"] == "unverified"
    swapped = {**files, run.SAMPLER_KEYS[0]: "swapped"}
    assert run.check_sampler({"sampler_sha256": swapped}, stack)["status"] == "fail"


def test_load_mother_accepts_jsonl_and_json(tmp_path):
    row = dict(kind="case", i=0, q=32, p=[0, 1], ids=[1], F=1, Q=2,
               decoder_F=1, encoder_F=0, input_sha256="x", correct=True)
    path = tmp_path / "mother.jsonl"
    path.write_text(json.dumps(row) + "\n")
    rows, doc = run.load_mother(path)
    assert (0, 32, (0, 1)) in rows and doc == {}
    path = tmp_path / "mother.json"
    path.write_text(json.dumps(dict(rows=[row], sampler_sha256={})))
    rows, doc = run.load_mother(path)
    assert (0, 32, (0, 1)) in rows and doc["sampler_sha256"] == {}
