"""Contracts for the same-mother Q=B L (independent OPEN32). CPU only."""

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_v5_b256 import (
    B, Q, P, NUM, DEN, CLOSE, V5Error,
)
from experiments.t2t.serving_slots.ordered_p.gemma_v5_b256_l import (
    OPEN, _opportunities, open_signal,
)
from experiments.t2t.serving_slots.ordered_p.gemma_v5_b256_l_seal import audit, compact


ORIGIN = 48
START = {"q": Q, "p": [NUM, DEN], "close": CLOSE,
         "native_parent": False, "recomputes_s": False}


def s_row(i, decoder_F=4):
    ds = ("gsm8k", "math500", "humaneval")[i % 3]
    return dict(index=i, seed=17000 + i, dataset=ds, task_id=f"{ds}/{i}",
                input_sha="0" * 64, origin=ORIGIN, ids_sha=str(i) * 64,
                correct=True, N=10, F=decoder_F, decoder_F=decoder_F,
                encoder_F=0, decoder_Q=Q * decoder_F, encoder_Q=0, verify_D=1,
                steps=[{} for _ in range(decoder_F)], projections=[], tape=[],
                open_opportunities=1)


def l_row(i, *, open_F=1, rebuild_F=1, decoder_F=4, ids_equal=False):
    ordinary = decoder_F - open_F - rebuild_F
    ds = ("gsm8k", "math500", "humaneval")[i % 3]
    return dict(index=i, seed=17000 + i, dataset=ds, task_id=f"{ds}/{i}",
                input_sha="0" * 64, ids_sha=str(i) * 64, correct=True, N=10,
                F=decoder_F, decoder_F=decoder_F, encoder_F=0,
                decoder_Q=256 * ordinary + OPEN * (open_F + rebuild_F),
                encoder_Q=0, verify_D=1, open_F=open_F, open_Q=OPEN * open_F,
                rebuild_F=rebuild_F, rebuild_Q=OPEN * rebuild_F, prefix_F=2,
                opened=[1] * open_F, promoted=[1] * rebuild_F, discarded=[],
                ids_equal=ids_equal)


def panel(fn):
    return {i: fn(i) for i in range(90)}


def test_opportunity_counts_only_dense_tail_states():
    def step(route, admitted, revoked, ordinal=0, encoded=False):
        return dict(route=route, ordinal=ordinal, encoded=encoded,
                    parts=[dict(admitted=admitted, revoked=revoked)])
    steps = [step("dense_single", list(range(240)), []),       # U=16 -> opportunity
             step("dense_single", list(range(240, 250)), []),  # U=6 -> opportunity
             step("verify", [], [], encoded=True),
             step("dense_single", list(range(250)), [])]       # U=6 -> opportunity
    assert _opportunities(steps) == 3


def test_open_signal_requires_the_frozen_tail_state():
    class Req:
        ordinal = 0
        rebuild = False
        cursor = 0
        max_new_tokens = 2048

        class rows:
            accepted = set(range(240))  # U=16

        def _no_accepted_eos(self, head):
            return True

    event = dict(route="dense_single", ordinal=0, sampled_absolute=[1])
    assert open_signal(Req(), event, object())
    Req.rows.accepted = set(range(190))  # U=66, outside 1/4
    assert not open_signal(Req(), event, object())


def test_l_audit_accepts_independent_open_and_rebuild():
    s = panel(lambda i: s_row(i))
    l = panel(lambda i: l_row(i))
    stats = audit(l, s, START)
    assert stats["open_F"] == 90 and stats["rebuild_F"] == 90
    assert stats["opened_cases"] == 90 and stats["no_open_cases"] == 0


def test_l_audit_rejects_a_borrowed_open_width():
    s = panel(lambda i: s_row(i))
    l = panel(lambda i: l_row(i))
    l[0]["open_Q"] = 256
    with pytest.raises(V5Error, match="open Q mismatch"):
        audit(l, s, START)


def test_l_audit_accepts_reused_no_open_rows():
    s = panel(lambda i: s_row(i))
    l = panel(lambda i: l_row(i) if i == 0
              else l_row(i, open_F=0, rebuild_F=0, ids_equal=True))
    for i in range(1, 90):
        l[i].update(N=s[i]["N"], F=s[i]["F"], decoder_F=s[i]["decoder_F"],
                    encoder_F=s[i]["encoder_F"], decoder_Q=s[i]["decoder_Q"],
                    encoder_Q=s[i]["encoder_Q"], opened=[], promoted=[])
    stats = audit(l, s, START)
    assert stats["no_open_cases"] == 89 and stats["opened_cases"] == 1


def test_l_compact_keeps_bills_but_not_outputs_or_steps():
    s = panel(lambda i: s_row(i))
    l = panel(lambda i: l_row(i))
    doc = compact(l, s, {"l": "test"})
    keys = set(doc["rows"][0])
    assert {"index", "N", "F", "decoder_F", "encoder_F", "decoder_Q",
            "open_F", "open_Q", "rebuild_F", "rebuild_Q", "prefix_F"} <= keys
    assert "ids" not in keys and "steps" not in keys
