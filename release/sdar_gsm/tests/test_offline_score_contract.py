from types import SimpleNamespace

import pytest

from release import gsm8k_workload
from release.sdar_gsm.scoring import ScoringError, first_pass_rows, score_official
from release.sdar_gsm.runner_native import explicit_output_ids


def fixture():
    ids = ("a", "b")
    workload = SimpleNamespace(
        unique_count=2, task_ids=ids, manifest={}, samples=[
            SimpleNamespace(task_id=i) for i in ids])
    rows = [dict(phase="measurement", ordinal=i, queue_index=i % 2,
                 task_id=ids[i % 2], first_pass=i < 2, output_ids=[], stop="eos",
                 output_source="native-explicit-response")
            for i in range(3)]
    return workload, rows


def test_empty_response_reaches_official_scorer_without_padding(monkeypatch):
    workload, rows = fixture()

    def scorer(manifest, completions, path):
        assert completions == [{"task_id": i, "completion": ""} for i in ("a", "b")]
        return dict(metric="fixture", scorer={}, samples_sha256="fixture", count=2,
                    correct=0, accuracy=0., results=[
                        dict(task_id=i, correct=False) for i in ("a", "b")])

    monkeypatch.setattr(gsm8k_workload, "score_offline", scorer)
    result = score_official(workload, rows, "fixture", None)
    assert result["quality_publishable"] and result["scored"] == 2


def test_missing_output_is_not_an_empty_completion():
    workload, rows = fixture()
    del rows[0]["output_ids"]
    assert not score_official(workload, rows, "fixture", None)["quality_publishable"]


def test_legacy_empty_is_unverifiable():
    workload, rows = fixture()
    del rows[0]["output_source"]
    assert not score_official(workload, rows, "fixture", None)["quality_publishable"]


def test_native_absence_differs_from_explicit_empty_stop():
    response = {"meta_info": {"finish_reason": {"type": "stop"}}}
    with pytest.raises(ValueError, match="omitted"):
        explicit_output_ids(response)
    response["meta_info"]["output_ids"] = []
    assert explicit_output_ids(response) == ()
    response["text"] = "not empty"
    with pytest.raises(ValueError, match="empty"):
        explicit_output_ids(response)


def test_swapped_labels_rejected_even_with_complete_id_set():
    workload, rows = fixture()
    rows[0]["task_id"], rows[1]["task_id"] = rows[1]["task_id"], rows[0]["task_id"]
    with pytest.raises(ScoringError, match="task_id"):
        first_pass_rows(workload, rows)
