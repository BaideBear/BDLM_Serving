import json

from experiments.t2t.serving_slots.ordered_p import full2b_probe


def test_reference_contract_passes():
    result = full2b_probe.reference()
    assert result["ok"], result["failed"]
    assert not result["failed"]
    assert all(check["ok"] for check in result["checks"])


def test_reference_is_json_serialisable():
    result = full2b_probe.reference()
    text = json.dumps(result, sort_keys=True)
    assert json.loads(text) == result
    assert "NaN" not in text and "Infinity" not in text


def test_reference_records_both_models_and_rejections():
    names = {check["name"] for check in full2b_probe.reference()["checks"]}
    assert "llada-two-full-blocks" in names
    assert "gemma-two-full-blocks" in names
    assert "llada-event-full-ab" in names
    assert "gemma-event-full-ab" in names
    assert any(name.startswith("reject-") for name in names)
