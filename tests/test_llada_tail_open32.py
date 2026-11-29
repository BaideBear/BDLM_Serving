"""Controller-only tests. The fake backend is never reachable from the CUDA CLI."""
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_open32 import (
    B, Law, Open, Request, ordinary,
)
from experiments.t2t.serving_slots.ordered_p.llada_open32_run import (
    P_SCHEMA, SAMPLES_SHA, arm_order, freeze,
)

MASK, EOS = 0, 99


class Fake:
    def __init__(self, eos_at=None):
        self.calls = []
        self.eos_at = eos_at

    def project(self, rows, ids, keys, end):
        self.calls.append((rows, ids, keys, end))
        return dict(F=1, q=len(rows), visible_kv=end), None

    def sample(self, logits, rows, sampled, old, mask):
        return {r: EOS if r == self.eos_at else 8 for r, t in zip(sampled, old) if t == mask}


def req(arm, *, cap=96, prompt=32, p=(1, 4), eos_at=None):
    return Request(Fake(eos_at), [7]*prompt, cap=cap, q=4, arm=arm,
                   law=Law(*p), mask_id=MASK, eos_ids=[EOS])


def until(request, condition):
    for _ in range(250):
        if condition():
            return
        request.step()
    raise AssertionError("test fixture did not converge")


def run(request):
    until(request, lambda: request.done)
    return request.report()


def test_clean_open_pays_before_first_open_and_charges_every_row():
    from experiments.t2t.serving_slots.ordered_p.llada_clean_open import CleanOpenRequest, audit_pair
    class Instrumented(Fake):
        def project(self, rows, ids, keys, end):
            d,logits=super().project(rows,ids,keys,end)
            n=len(rows)
            return dict(d,lm_head_q=n,layer_physical_q=[n]*20,layer_kv_writes=[n]*20),logits
    def run_arm(cls,arm):
        r=cls(Instrumented(),[7]*32,cap=96,q=4,arm="L",law=Law(1,8),mask_id=MASK,eos_ids=[EOS])
        d=run(r)
        ps=[e for e in d["trace"] if e["phase"]=="prepay"]
        return dict(d,index=0,task_id="test/0",seed=0,dataset="test",input_sha256="fixture",
                    arm=arm,prepay_F=len(ps),prepay_Q=sum(e["q"] for e in ps),
                    decoder_Q=d["Q"],decoder_F=d["F"],correct=True)
    l,c=run_arm(Request,"L"),run_arm(CleanOpenRequest,"C")
    assert audit_pair(l,c,4)["prepay_F"]>0
    assert l["output_ids"]==c["output_ids"]
    c["prepay_Q"]-=1
    with pytest.raises(RuntimeError,match="uncharged prepayment"):
        audit_pair(l,c,4)


def test_primary_pair_same_head_plan_until_first_lending_and_charge_once():
    s, l = req("S"), req("L")
    until(l, lambda: l.pending is not None)
    for a in l.records:
        b = s.step()
        assert a == b
    token = l.pending
    assert token == Open("tail", 64, 32, l.version, len(l.records))
    assert l.signals[-1]["unresolved"] == 8
    assert not s.pending and not s.opened
    initial_a = l.ids[32:64]
    dirty_a = l.dirty.copy()
    cold_a = set(range(32, 64)) - l.initialized
    e = l.step()
    assert e["F_index"] == token.after_F+1 and e["phase"] == "open32"
    assert e["q"] == 32 and e["rows"] == e["sampled"] == list(range(64, 96))
    assert e["head_rows"] == [] and l.ids[32:64] == initial_a
    assert set(e["masked_kv"]) == dirty_a | cold_a
    assert l.dirty == dirty_a | set(range(64, 96))
    e = l.step()
    assert e["tail_rows"] == [] and e["visible_kv"] <= 64
    until(l, lambda: l.head != 32)
    handoff = l.records[-1]
    assert handoff["promoted"] == [64] and 0 < len(handoff["tail_rows"]) < 4
    assert len(handoff["tail_rows"]) + len(handoff["head_rows"]) <= 4
    assert 64 in l.opened and (l.pending is None or l.pending.block_start != 64)
    left, right = run(s), run(l)
    assert left["output_ids"] == right["output_ids"] == [8]*96
    assert left["OPEN_Q"] == left["OPEN_F"] == 0 and not left["signals"]
    assert len(right["opened"]) == right["OPEN_F"] == 2
    assert right["OPEN_Q"] == right["OPEN_F"]*B
    assert right["F"] == len(l.backend.calls) - right["prefill_F"]
    assert right["Q"] == right["ordinary_Q"] + right["OPEN_Q"]
    assert right["max_decoder_Q"] == 32


@pytest.mark.parametrize("grant", [0, 31])
def test_short_grant_spends_no_open_forward_and_can_resignal(grant):
    l = req("L")
    until(l, lambda: l.pending is not None)
    pending = l.pending
    calls = len(l.backend.calls)
    e = l.step(grant)
    assert l.opened == set() and len(l.backend.calls) == calls+1 and e["q"] <= 4
    rejected = next(x for x in l.signals if x.get("reason") == "short_grant")
    assert rejected["decision_F"] == pending.after_F+1 == e["F_index"]
    assert l.pending and l.pending.after_F == e["F_index"]


def test_expiry_and_duplicate_consumption():
    l = req("L")
    until(l, lambda: l.pending is not None)
    first = l.pending
    l.pending = replace(first, parent_version=first.parent_version-1)
    assert l.step()["phase"] == "ordinary"
    assert any(x.get("reason") == "expired" for x in l.signals)
    assert l.step()["phase"] == "open32"
    l.pending = first
    assert l.step()["phase"] == "ordinary"
    assert any(x.get("reason") == "duplicate" for x in l.signals)
    assert len(l.opened) == 1


def test_boundary_d_and_ragged_successor():
    d = req("D", cap=95)
    until(d, lambda: d.pending is not None)
    assert d.head == 64 and len(d.tokens) == 32
    assert all(x < 64 for e in d.records for x in e["rows"])
    open_event = d.step()
    assert open_event["open"]["kind"] == "boundary" and open_event["head_rows"] == open_event["rows"]
    assert run(d)["opened"] == [64]
    l = req("L", cap=63)
    assert run(l)["OPEN_Q"] == 0 and not l.signals


def test_tail_threshold_uses_valid_generated_span_not_physical_or_prompt_size():
    l = req("L", cap=51, prompt=45)
    until(l, lambda: l.pending is not None)
    assert l.pending.block_start == 64
    assert l.signals[-1]["valid"] == 19 and l.signals[-1]["unresolved"] <= 19//4
    assert l.prefill["rows"] == list(range(45))


def test_eos_in_head_discards_already_paid_tail_and_no_tail_writeback_after_eos():
    l = req("L", eos_at=61)
    data = run(l)
    assert data["output_ids"] == [8]*29 + [EOS]
    assert data["opened"] == data["discarded"] == [64] and data["promoted"] == []
    assert data["discarded_tail_Q"] >= 32 and data["OPEN_Q"] == 32
    final = data["trace"][-1]
    assert final["retired"] == [32] and not final["tail_rows"] and final["discarded_debt"]
    assert not l.dirty
    assert all(x < 64 for x in final["rows"])


def test_l_uses_boundary_only_if_not_opened_early():
    l = req("L")
    until(l, lambda: l.pending is not None)
    until_boundary = []
    for _ in range(20):
        until_boundary.append(l.step(31))
        if l.head == 64:
            break
    assert l.pending.kind == "boundary" and not l.opened
    assert all(e["phase"] == "ordinary" for e in until_boundary)
    assert l.step()["open"]["kind"] == "boundary"


def test_head_rows_use_identical_frozen_p_with_or_without_resident_tail():
    l = req("L", p=(3, 8))
    until(l, lambda: l.pending is not None)
    l.step()
    for _ in range(7):
        a = l.block(l.head)
        expected = ordinary(l.q, a, l.law)
        e = l.step()
        if e["phase"] == "ordinary":
            assert e["head_rows"] == list(expected.rows)
            assert len(e["tail_rows"]) <= l.q-len(expected.rows)


def test_physical_misbill_fails_closed():
    s = req("S")
    s.backend.project = lambda rows, x, keys, end: (dict(F=1, q=len(rows)+1, visible_kv=end), None)
    with pytest.raises(RuntimeError, match="accounting"):
        s.step()
    assert s.failed and not s.records
    with pytest.raises(ValueError, match="live request"):
        s.step()


def test_freeze_declares_s_only_and_pair_never_d_only(tmp_path):
    path = tmp_path/"p.json"
    registration = dict(schema=P_SCHEMA, status="frozen", selection_arms=["S"], p=[1, 4],
                        samples_sha256=SAMPLES_SHA, p_only_evidence_sha256="a"*64)
    raw = json.dumps(registration).encode()
    path.write_bytes(raw)
    assert freeze(path, sha256(raw).hexdigest()) == Law(1, 4)
    with pytest.raises(ValueError, match="SHA256"):
        freeze(path, "0"*64)
    for changed in (dict(selection_arms=["S", "L"]), dict(status="candidate"), dict(p=[True, 4])):
        raw = json.dumps({**registration, **changed}).encode()
        path.write_bytes(raw)
        with pytest.raises(ValueError, match="S-only"):
            freeze(path, sha256(raw).hexdigest())
    for i in range(6):
        assert set(arm_order(i, False)) == {"S", "L"}
        assert set(arm_order(i, True)) == {"S", "L", "D"}


def test_formal_s_uses_the_complete_parent_not_equal_totals(tmp_path):
    from experiments.t2t.serving_slots.ordered_p.llada_open32_run import confirm_parent
    trace = [{"rows":[i], "sampled":[i], "prefix":[], "cold":[i], "dirty_before":[],
              "dirty_after":[i], "layer_physical_q":[1]*20} for i in (7, 8)]
    row = dict(index=0, dataset="demo", task_id="id", seed=11, prefill_Q=7, input_sha256="x",
               output_ids=[], correct=False, score={"correct": False}, failure="not converged",
               F=2, N=0, decoder_Q=2, trace=trace, arm="S")
    parent = tmp_path/"parent.json"
    parent.write_text(json.dumps({"actual":dict(row, q=4), "p":"1/4"}))
    expected = sha256(parent.read_bytes()).hexdigest()
    assert confirm_parent(row, parent, expected, Law(1,4), 4) == expected
    with pytest.raises(ValueError, match="t=0 rows"):
        confirm_parent(dict(row, trace=trace[::-1]), parent, expected, Law(1,4), 4)
    with pytest.raises(ValueError, match="numbers"):
        confirm_parent(dict(row, trace=trace[:1]), parent, expected, Law(1,4), 4)
