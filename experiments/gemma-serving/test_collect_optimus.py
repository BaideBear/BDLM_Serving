from importlib import import_module

import pytest

check_rows = import_module("experiments.gemma-serving.collect_optimus").check_rows


def phase(owners):
    groups = [dict(rid=rid, q=q, q_source=source) for rid, q, source in owners]
    n = sum(g["q"] for g in groups)
    return dict(physical_forwards=1, physical_q_total=n, reconciliation={"ok": True},
                m2t_complete=True, waves=[dict(physical_forward=1, decoder_q=n,
                rows_agree=True, active=len(groups), groups=groups)])


def test_measured_row_sources():
    check_rows(phase([("a", 32, "single_request_wave")]))
    check_rows(phase([("a", 32, "decoder_ownership"), ("b", 64, "decoder_ownership")]))


@pytest.mark.parametrize("field", ["ambiguous_split", "physical_q", "physical_f",
                                   "duplicate_owner", "input_row_mismatch", "missing_m2t"])
def test_invalid_rows_are_not_exportable(field):
    p = phase([("a", 32, "decoder_ownership"), ("b", 64, "decoder_ownership")])
    w = p["waves"][0]
    if field == "ambiguous_split":
        w["groups"][0]["q_source"] = "single_request_wave"
    elif field == "physical_q":
        w["groups"][1]["q"] -= 1
    elif field == "physical_f":
        p["physical_forwards"] += 1
    elif field == "duplicate_owner":
        w["groups"][1]["rid"] = "a"
    elif field == "input_row_mismatch":
        w["rows_agree"] = False
    else:
        p["m2t_complete"] = False
    with pytest.raises(ValueError):
        check_rows(p)
