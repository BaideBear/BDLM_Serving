from collections import Counter
import csv
from pathlib import Path

import pytest

from bdlm_serving.methods.t2t.first_step_curve import FirstStepCurve
from tools.response90_block_curve import arm_counts, reduce_groups


DATA = Path(__file__).resolve().parents[1]/"docs/ablations/first-step-response"


def test_gemma_repeated_projection_is_charged_on_each_call():
    part = dict(ordinal=0, rows=[4], sampled=[4], admitted=[], edited=[], revoked=[])
    def event(**updates):
        return dict(ordinal=0, positions=[4], decoder_F=1, decoder_Q=1, parts=[dict(part, **updates)])
    events = [event(admitted=[4]), event(revoked=[4])]
    details = [dict(event=e, parts=[dict(e["parts"][0], sampled_ids_after=[8])]) for e in events]
    a = arm_counts("gemma", dict(mask_id=999), dict(state=dict(head=dict(start=0, ordinal=0))), 32,
                   dict(events=events, details=details), dict(decoder_f=2, decoder_q=2))
    assert (a["head_q"], a["head_sample"], a["head_net"], a["head_revoked"]) == (2, 2, 0, 1)


def test_equal_question_net_allows_a_negative_value():
    rows = list(reduce_groups({("full90", "resident", "tail", 64):
        {0: Counter(states=10, head_net=-10), 1: Counter(states=1, head_net=3)}}))
    assert (rows[0]["head_net_total"], rows[0]["head_net_qmean"]) == (-7, 1)


@pytest.mark.parametrize("model", ["gemma", "llada21"])
def test_frozen_tables_reconcile_all_arms_and_cohorts(model):
    with (DATA/(model+"-block-curve.csv")).open() as f:
        work = list(csv.DictReader(f))
    with (DATA/(model+".csv")).open() as f:
        base = {(r["cohort"], r["mode"], r["phase"], r["q"]):r for r in csv.DictReader(f)
                if r["phase"] != "all" and r["path"] == "all"}
    assert len(work) == len(base)
    for r in work:
        ref = base[r["cohort"],r["mode"],r["phase"],r["q"]]
        assert (r["questions"], r["states"]) == (ref["questions"], ref["anchors"])
        for k, old in (("q", "decoder_q"), ("m2t", "m2t"), ("t2t", "t2t")):
            assert sum(int(r[f"{role}_{k}_total"]) for role in ("head", "tail")) == int(ref[old])
        for role in ("head", "tail"):
            assert int(r[f"{role}_net_total"]) == int(r[f"{role}_m2t_total"])-int(r[f"{role}_revoked_total"])
        if int(r["q"]) <= (256 if model == "gemma" else 32):
            assert int(r["tail_q_total"]) == 0


def test_optional_query_returns_paired_gain_and_obeys_gate():
    curve = FirstStepCurve("gemma", DATA/"gemma.csv", block_work_csv=DATA/"gemma-block-curve.csv")
    state = dict(head=dict(valid=256, M=32, U=0, D=2), tail=None, settled=True,
                 terminal=False, open_legal=True, tail_usable=False)
    out = curve.query(**state)
    gain = out["B_to_2B_question_mean_delta"]
    assert gain["tail"]["net"] == pytest.approx(79.24, abs=.01)
    assert gain["head"]["net"] == pytest.approx(-3.68, abs=.01)
    assert gain["head"]["q"] == 0 and gain["tail"]["q"] == 256
    assert "B_to_2B_question_mean_delta" not in curve.query(**dict(state, open_legal=False))
    out = curve.query(**dict(state, head=dict(valid=256, M=200, U=0, D=1)))
    assert out["B_to_2B_question_mean_delta"] is None  # legal, no rolling/can-open observations
    with pytest.raises(ValueError):
        FirstStepCurve("gemma", DATA/"gemma.csv", block_work_csv=DATA/"llada21-block-curve.csv")
