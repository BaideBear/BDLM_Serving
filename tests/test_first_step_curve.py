from pathlib import Path

import pytest

from bdlm_serving.methods.t2t.first_step_curve import FirstStepCurve


DATA = Path(__file__).resolve().parents[1]/"docs/ablations/first-step-response"


def curve(model="gemma", cohort="full90"):
    return FirstStepCurve(model, DATA/(model+".csv"), cohort)


def state(**kwargs):
    return dict(dict(head=dict(valid=32, M=20, U=1, D=0), tail=None,
                     open_legal=False, tail_usable=False, terminal=False, settled=True), **kwargs)


def test_observed_zero_is_not_unsupported():
    arms = curve().query(**state(head=dict(valid=256, M=160, U=256, D=0)))["arms"]
    assert [a["q"] for a in arms] == [32, 64, 128, 256]
    assert all(a["states"] == 2640 and a["questions"] > 0 for a in arms)
    assert all(a["estimate"]["state_mean"]["dN"] == 0 for a in arms)
    resp = curve("llada21").query(**state(tail=state()["head"]))
    assert resp["successor_mode"] == "parked"
    assert [a["q"] for a in resp["arms"]] == [4, 8, 16, 32]
    assert all((a["estimate"], a["questions"], a["states"]) == (None, 0, 0) for a in resp["arms"])


def test_uses_matching_phase_and_separate_weighting():
    import csv
    for cohort in ("full90", "original30"):
        with (DATA/"llada21.csv").open() as f:
            ref = next(r for r in csv.DictReader(f) if (r["path"], r["mode"], r["phase"],
                       r["q"], r["cohort"]) == ("all", "can_open", "no_masks", "32", cohort))
        rows = curve("llada21", cohort).query(
            **state(head=dict(valid=32, M=0, U=0, D=1), open_legal=True))["arms"]
        assert [a["q"] for a in rows] == [4, 8, 16, 32, 64]
        a = rows[-2]
        assert a["questions"] == int(ref["questions"]) and a["states"] == int(ref["anchors"])
        assert a["estimate"]["state_mean"]["dN"] == int(ref["delivered"])/a["states"]
        assert a["estimate"]["question_mean_dN_per_F"] == float(ref["question_mean"])
        assert a["estimate"]["state_mean_dN_per_F"] != a["estimate"]["question_mean_dN_per_F"]


def test_resident_2b_and_physical_block_phase_boundary():
    c = curve("llada21")
    for m, phase in [(0, "no_masks"), (8, "tail"), (9, "rolling")]:
        h = dict(valid=11, M=m, U=0, D=1)
        r = c.query(**state(head=h, tail=h, tail_usable=True))
        assert (r["head_phase"], r["successor_mode"], r["arms"][-1]["q"]) == (phase, "resident", 64)


@pytest.mark.parametrize("overrides", [
    {"terminal": True}, {"settled": False}, {"open_legal": None}, {"tail_usable": 1},
    {"tail_usable": True}, {"tail": state()["head"], "open_legal": True},
    {"head": dict(valid=32, M=3, U=20, D=13)}, {"head": dict(valid=32, M=False, U=0, D=0)},
])
def test_refuses_invalid_states(overrides):
    with pytest.raises(ValueError):
        curve("llada21").query(**state(**overrides))


def test_rejects_other_model_table():
    with pytest.raises(ValueError):
        FirstStepCurve("gemma", DATA/"llada21.csv")
