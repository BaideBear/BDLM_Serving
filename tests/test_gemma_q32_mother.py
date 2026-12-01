from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_q32_mother import (
    check_tapes, compare, inventory, sealed, signature,
)


def legacy(step, top):
    return signature([{k: v for k, v in step.items() if k != "verified_eos_end"}, top], sort=False)


@pytest.fixture
def pair():
    # Tiny observed shape: one paid verify chunk, EOS at row 2.
    pp = list(range(2, 34))
    top = [200, 201, 106] + [223]*29
    step = dict(tick=0, ordinal=0, offer=32, q=32, route="verify", positions=pp,
                parts=[dict(rows=list(range(32)), ordinal=0)], encoded=False, promoted=None, opened=None,
                decoder_F=1, decoder_Q=32, encoder_F=0, encoder_Q=0, verified_eos_end=3)
    enc = [[[22, 23], [0, 1]]]
    trace = dict(steps=[step], positions=[pp], physical_argmax=[top], notes=[], encoder=enc,
                 physical=[["encoder", 2], ["decoder", 32]], n_projection_sites=85)
    out = dict(input_sha256="a"*64, output_ids=top[:3], tape=[legacy(step, top)], correct=True,
               N=2, F=1, decoder_F=1, decoder_Q=32, encoder_F=0, encoder_Q=0,
               route_F={"verify": 1}, route_Q={"verify": 32}, encoder_digest=signature(enc, sort=False),
               hit=dict(tick=0, ordinal=0, eos_row=2, chunk_start=0, chunk_end=32,
                        theoretical_F=7, theoretical_Q=224))
    base = dict(identity=dict(index=0, seed=11, dataset="example", task_id="example/0"),
                gpu="test-device", out=out, trace=trace)
    return base, dict(deepcopy(base), arm="S", q=32, p=[1, 4])


def test_recorded_match_is_not_authorization(pair):
    base, new = pair
    same = compare(base, new)
    assert same["recorded_trajectory_equal"] and same["same_registered_gpu"] and not same["formal_authorized"]
    new["gpu"] = "other-device"
    other = compare(base, new)
    assert other["recorded_trajectory_equal"] and not other["same_registered_gpu"]


def test_compact_receipt_has_no_ids_or_trajectory(pair):
    base, new = pair
    del new["trace"]
    new["out"] = {k: new["out"][k] for k in ("N", "F", "correct", "input_sha256", "decoder_Q")}
    result = compare(base, new)
    assert result["compact_equal"] and not result["full_ids_equal"] and not result["full_bills_equal"]
    assert result["status"] == "missing_trajectory" and not result["recorded_trajectory_equal"]


@pytest.mark.parametrize("ids", [[], [200], [200, 201, 50]])
def test_no_empty_prefix_or_suffix_shortcut(pair, ids):
    base, new = pair
    new["out"]["output_ids"] = ids
    result = compare(base, new)
    assert result["compact_equal"] and not result["full_ids_equal"]
    assert result["status"] == "invalid_trajectory" and result["error"] == "physical output/EOS"


def test_paid_argmax_drift_after_eos_even_with_same_ids_and_all_bills(pair):
    base, new = pair
    top = new["trace"]["physical_argmax"][0]
    top[-1] += 1
    new["out"]["tape"][0] = legacy(new["trace"]["steps"][0], top)
    result = compare(base, new)
    assert result["compact_equal"] and result["full_ids_equal"] and result["full_bills_equal"]
    assert result["status"] == "mismatch" and result["first_difference"]["physical_argmax"] == 0


def test_eos_field_is_not_in_legacy_hash(pair):
    base, new = pair
    step = new["trace"]["steps"][0]
    step["verified_eos_end"] += 1
    assert legacy(step, new["trace"]["physical_argmax"][0]) == base["out"]["tape"][0]
    result = compare(base, new)
    assert result["status"] == "invalid_trajectory" and result["first_difference"]["steps"] == 0
    assert result["error"] == "verified EOS at tick 0"


@pytest.mark.parametrize(("field", "bad"), [("arm", "L"), ("p", [1, 8]), ("q", 64), ("identity", {})])
def test_wrong_parent_or_question_rejected(pair, field, bad):
    base, new = pair
    new[field] = bad
    with pytest.raises(ValueError, match="paired frozen S"):
        compare(base, new)


def test_missing_candidate_identity_fails_before_archive_io(tmp_path):
    with pytest.raises(ValueError, match="missing S candidate identity"):
        inventory(tmp_path, {})


def test_legacy_hash_is_order_sensitive(pair):
    _, new = pair
    step = new["trace"]["steps"][0]
    new["trace"]["steps"][0] = dict(reversed(list(step.items())))
    with pytest.raises(ValueError, match="legacy tape mismatch"):
        check_tapes(new["out"], new["trace"])


def test_prefill_is_part_of_trajectory(pair):
    base, new = pair
    new["trace"]["encoder"][0][0][1] += 1
    new["out"]["encoder_digest"] = signature(new["trace"]["encoder"], sort=False)
    result = compare(base, new)
    assert result["full_ids_equal"] and result["full_bills_equal"]
    assert result["first_difference"]["encoder"] == 0 and not result["recorded_trajectory_equal"]


def test_reject_unsealed_bytes(tmp_path):
    path = tmp_path / "raw"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source SHA mismatch"):
        sealed(path, "0"*64)
