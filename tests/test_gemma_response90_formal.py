from types import SimpleNamespace

from experiments.t2t.serving_slots.response90.gemma_audit import audit_decision, expected_offers
from experiments.t2t.serving_slots.response90.gemma_formal import (
    block_state, delivered_delta, increment_bill, meter_bill, uniform_gate)
from experiments.t2t.serving_slots.response90.gemma_response import _partition
from experiments.t2t.serving_slots.response90.block_tape import BlockTape


def _tape(block):
    accepted = [i >= block["M"] for i in range(block["valid"])]
    dirty = [i < block["D"] for i in range(block["valid"])]
    initialized = [i < block["valid"]-block["U"] for i in range(block["valid"])]
    return {"head": BlockTape(4).capture(
        block["start"], [0]*block["valid"], accepted, dirty,
        [True]*block["valid"], initialized=initialized)}


def test_physical_batch_is_capped_at_512_rows():
    calls = [SimpleNamespace(positions=tuple(range(q)), width=q, req=SimpleNamespace(fixed_q=q))
             for q in (32, 64, 128, 256, 512)]
    groups = _partition(calls, 512)
    assert [[len(c.positions) for c in g] for g in groups] == [[32, 64, 128], [256], [512]]
    assert all(len(g)*max(c.width for c in g) <= 512 for g in groups)


def test_gate_unknown_is_not_false_and_2b_requires_evidence_or_resident():
    base = dict(terminal=False, settled=True, tail_usable=False, tail=None, open_legal=None)
    assert expected_offers(base) == (32, 64, 128, 256)
    assert expected_offers(dict(base, open_legal=True)) == (32, 64, 128, 256, 512)
    assert expected_offers(dict(base, tail_usable=True, tail={"valid": 256})) == (
        32, 64, 128, 256, 512)


def test_uniform_gate_excludes_eos_last_block_and_weak_signal():
    req = SimpleNamespace(ordinal=0, max_new_tokens=1024, rows=None, sampler=None,
                          _no_accepted_eos=lambda h: True)
    assert uniform_gate(req, {"ratio": .8})[0]
    assert not uniform_gate(req, {"ratio": .79})[0]
    assert not uniform_gate(req, None)[0]
    req._no_accepted_eos = lambda h: False
    assert not uniform_gate(req, {"ratio": 1})[0]
    req._no_accepted_eos = lambda h: True
    req.ordinal = 3
    assert not uniform_gate(req, {"ratio": 1})[0]


def test_physical_cache_partition_and_real_delivery():
    rows = SimpleNamespace(initialized={0, 1, 2}, dirty={1, 2}, accepted={1, 2})
    h = block_state(SimpleNamespace(rows=rows, sampler=SimpleNamespace(age=1), ordinal=0), {0, 2})
    assert (h["U"], h["D"], h["H"]) == (254, 1, 1)
    assert h["cold_write_debt_hex"] == "2"
    mother, branch = SimpleNamespace(tokens=[100]), SimpleNamespace(tokens=[100])
    assert delivered_delta(mother, branch, {17}) == 0
    branch.tokens += [11, 17]
    assert delivered_delta(mother, branch, {17}) == 1


def test_meter_and_increment_bills_exclude_only_the_prefill():
    events = [("encoder", 48), ("decoder", 256), ("encoder", 256), ("decoder", 256)]
    assert meter_bill(events) == dict(
        decoder_f=2, encoder_f=1, decoder_q=512, encoder_q=256, m2t=0, t2t=0)
    assert increment_bill(events[1:]) == dict(
        decoder_f=2, encoder_f=1, decoder_q=512, encoder_q=256, m2t=0, t2t=0)


def _arm(q, rebuild=False):
    events = []
    count = 256//q if rebuild else 1
    for _ in range(count):
        events.append(dict(
            positions=list(range(q)), q=q, offer=q, decoder_F=1, decoder_Q=q,
            encoder_F=0, encoder_Q=0, route="rebuild" if rebuild else "sparse",
            parts=[], sampled_absolute=[]))
    return dict(
        status="discarded_after_one_decision", no_suffix=True, events=events,
        work={k: sum(e.get(v, 0) for e in events) for k, v in [
            ("decoder_f", "decoder_F"), ("encoder_f", "encoder_F"),
            ("decoder_q", "decoder_Q"), ("encoder_q", "encoder_Q")]},
        physical_calls=[dict(group_id=None, batch=1, qpad=q, widths=[q], used_rows=q,
                             paid_rows=q, padding_rows=0, lane_used_rows=q)
                        for i, _ in enumerate(events)],
        details=[{"parts": []} for _ in events])


def test_audit_accepts_actual_small_q_new_epoch_rebuild():
    state = dict(terminal=False, settled=True, open_legal=False,
                 tail_usable=False, tail=None,
                 head={"rebuild": True, "valid": 256, "M": 0, "U": 256, "D": 0, "start": 0},
                 mother_unchanged=True)
    state["block_tape"] = _tape(state["head"])
    arms = {str(q): _arm(q, q < 256) for q in (32, 64, 128, 256)}
    for arm in arms.values():
        arm["work"].update(m2t=0, t2t=0)
    group_id = 0
    for arm in arms.values():
        for call in arm["physical_calls"]:
            call["group_id"] = group_id
            group_id += 1
    row = dict(
        index=0, state=state, offers=[32, 64, 128, 256], arms=arms,
        block_tape=state["block_tape"],
        mother_bill=dict(decoder_f=1, encoder_f=0, decoder_q=256, encoder_q=0, m2t=0, t2t=0),
        mother_unchanged=True)
    issues, stats = [], dict(decisions=0, arms=0, decoder_f=0, encoder_f=0,
                             decoder_q=0, encoder_q=0, m2t=0, t2t=0,
                             shared_calls=0, physical_paid_rows=0, physical_used_rows=0)
    audit_decision(row, issues, stats)
    assert not issues
    assert stats["decisions"] == 1 and stats["arms"] == 4
    assert stats["decoder_q"] == 1024
    assert stats["shared_calls"] == 15
    assert stats["physical_used_rows"] == stats["physical_paid_rows"] == 1024


def test_shared_group_is_counted_once_and_arm_work_is_not_repeated():
    state = dict(terminal=False, settled=True, open_legal=False,
                 tail_usable=False, tail=None,
                 head={"rebuild": False, "valid": 256, "M": 0, "U": 0, "D": 0, "start": 0})
    state["block_tape"] = _tape(state["head"])
    arms = {str(q): _arm(q) for q in (32, 64, 128, 256)}
    shared = dict(group_id=0, batch=4, qpad=256, widths=[32, 64, 128, 256],
                  used_rows=480, paid_rows=1024, padding_rows=544)
    for q, arm in arms.items():
        arm["physical_calls"] = [dict(shared, lane_used_rows=int(q))]
        arm["work"].update(m2t=0, t2t=0)
    row = dict(index=0, state=state, offers=[32, 64, 128, 256], arms=arms,
               block_tape=state["block_tape"],
               mother_bill=dict(decoder_f=1, encoder_f=0, decoder_q=256, encoder_q=0, m2t=0, t2t=0),
               mother_unchanged=True)
    issues, stats = [], dict(decisions=0, arms=0, decoder_f=0, encoder_f=0,
                             decoder_q=0, encoder_q=0, m2t=0, t2t=0,
                             shared_calls=0, physical_paid_rows=0, physical_used_rows=0)
    audit_decision(row, issues, stats)
    assert not issues
    assert stats["decisions"] == 1 and stats["arms"] == 4
    assert stats["shared_calls"] == 1
    assert stats["physical_used_rows"] == 480
    assert stats["physical_paid_rows"] == 1024
    assert stats["decoder_q"] == 480
