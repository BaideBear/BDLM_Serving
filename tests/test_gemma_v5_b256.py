"""Contracts for the unified fixed-budget Q=B S-recursion point (CPU only)."""

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_v5_b256 import (
    B, Q, P, NUM, DEN, CLOSE, V5Error, audit_case, audit_panel, audit_step,
    compare_native, covers_full_block, expected_positions, frozen_share,
)


ORIGIN = 48


def _step(tick, ordinal, route, *, dirty_before=(), writes=(), cursor=0,
          encoded=False):
    base = ORIGIN + B * ordinal
    verify = route in ("verify", "verify_paid")
    rows = list(range(cursor, B))
    sampled = [] if verify else list(range(B))
    owed = set(dirty_before)
    after = sorted((owed - set(rows)) | set(writes))
    return dict(
        tick=tick, ordinal=ordinal, offer=Q, q=Q, route=route,
        positions=expected_positions(ORIGIN, ordinal),
        encoded=encoded, encoder_F=int(encoded), encoder_Q=B * int(encoded),
        decoder_F=1, decoder_Q=Q, opened=None, promoted=None,
        parts=[dict(ordinal=ordinal, phase="verify" if verify else "sample",
                    rows=rows, sampled=sampled,
                    dirty_before=sorted(owed), dirty_after=after,
                    admitted=[i for i in writes if i in (0, 1)],
                    revoked=[], input_changed=[i for i in writes if i not in (0, 1)],
                    age_before=0, age_after=0 if verify else 1)],
    )


def row(index=0, steps=None):
    steps = steps or [
        _step(0, 0, "dense_single", writes=(3,)),
        _step(1, 0, "verify", dirty_before=(3,), encoded=True),
        _step(2, 1, "dense_single", writes=(9,)),
        _step(3, 1, "verify", dirty_before=(9,)),
    ]
    d = sum(e["decoder_F"] for e in steps)
    e = sum(x["encoder_F"] for x in steps)
    return dict(index=index, seed=17000 + index, dataset="gsm8k",
                task_id=f"gsm8k/{index}", input_sha="0" * 64, origin=ORIGIN,
                p=list(P), q=Q, close=CLOSE, correct=True, N=10,
                F=d + e, decoder_F=d, encoder_F=e,
                decoder_Q=sum(x["decoder_Q"] for x in steps),
                encoder_Q=sum(x["encoder_Q"] for x in steps),
                verify_D=sum(x["route"] in ("verify", "verify_paid") for x in steps),
                ids=[1, 2, 3], ids_sha="1" * 64, steps=steps)


def test_frozen_share_is_the_one_budget_rule():
    assert frozen_share(32) == 1 / 8
    assert frozen_share(64) == 1 / 4
    assert frozen_share(128) == 1 / 4
    assert frozen_share(256) == 1 / 4
    assert covers_full_block(256) and not covers_full_block(128)


def test_full_head_receipt_is_accepted_and_has_no_padding():
    got = audit_case(row())
    assert got["padding_Q"] == 0
    assert got["verify_D"] == 2
    assert got["routes"] == {"dense_single": 2, "verify": 2}
    assert got["decoder_Q"] == Q * got["decoder_F"]


def test_partial_width_is_rejected_as_padding():
    bad = row()
    bad["steps"][0]["q"] = Q - 32
    bad["steps"][0]["decoder_Q"] = Q - 32
    with pytest.raises(V5Error, match="no padding"):
        audit_case(bad)


def test_dirty_writeback_lifecycle_is_enforced():
    bad = row()
    bad["steps"][0]["parts"][0]["dirty_after"] = [0, 1, 2]
    with pytest.raises(V5Error, match="writeback lifecycle"):
        audit_case(bad)


def test_sampled_must_equal_full_head_on_dense_route():
    bad = row()
    bad["steps"][0]["parts"][0]["sampled"] = list(range(0, 255))
    with pytest.raises(V5Error, match="not sampled"):
        audit_case(bad)


def test_opened_successor_is_rejected():
    bad = row()
    bad["steps"][0]["opened"] = 1
    with pytest.raises(V5Error, match="opened or promoted"):
        audit_case(bad)


def test_panel_is_exactly_ninety_and_cohorts_are_balanced():
    rows = [row(i) for i in range(90)]
    for i, r in enumerate(rows):
        r["dataset"] = ("gsm8k", "math500", "humaneval")[i % 3]
    doc = audit_panel(rows)
    assert doc["cohorts"]["all90"]["cases"] == 90
    assert doc["cohorts"]["original30"]["cases"] == 30
    assert doc["cohorts"]["new60"]["cases"] == 60
    assert all(doc["cohorts"][n]["cases"] == 30
               for n in ("gsm8k", "math500", "humaneval"))


def test_compare_native_reports_identity_and_score_changes():
    rows = [row(i) for i in range(90)]
    old = [dict(index=i, input_sha="0" * 64, task_id=f"gsm8k/{i}",
                seed=17000 + i, ids_sha="1" * 64, F=rows[i]["F"],
                correct=(i != 4)) for i in range(90)]
    out = compare_native(rows, old)
    assert out["cases"] == 90
    assert out["same"]["input"] == out["same"]["task"] == out["same"]["seed"] == 90
    assert out["score_changes"] == [
        dict(index=4, dataset="gsm8k", old=False, s=True)]


def test_audit_step_tracks_terminal_cursor():
    assert audit_step(_step(0, 0, "verify", cursor=0), ordinal=0, cursor=0) == B
    with pytest.raises(V5Error, match="partial sweep"):
        audit_step(_step(0, 0, "verify", cursor=0), ordinal=0, cursor=32)


def test_compact_keeps_bills_but_not_outputs_or_steps():
    from experiments.t2t.serving_slots.ordered_p.gemma_v5_b256 import compact

    rows = [row(i) for i in range(90)]
    for i, r in enumerate(rows):
        r["dataset"] = ("gsm8k", "math500", "humaneval")[i % 3]
    doc = audit_panel(rows)
    c = compact(rows, doc, sources={"contract": "test"})
    assert set(c) >= {"rows", "cohorts", "sources"}
    keys = set(c["rows"][0])
    assert {"index", "seed", "dataset", "task_id", "input_sha", "ids_sha",
            "correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q",
            "encoder_Q", "verify_D", "origin"} <= keys
    assert "ids" not in keys and "steps" not in keys
