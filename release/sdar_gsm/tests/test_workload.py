from __future__ import annotations

import json

import pytest

from release.sdar_gsm.workload import WorkloadError, load_workload

from conftest import write_workload


def test_workload_requires_top_level_samples(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"rows": []}), encoding="utf-8")
    with pytest.raises(WorkloadError, match="samples"):
        load_workload(path)


def test_workload_rejects_duplicate_task_ids(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"samples": [
        {"task_id": "a", "prompt": "p", "reference": "1", "seed": 1},
        {"task_id": "a", "prompt": "q", "reference": "2", "seed": 2},
    ]}), encoding="utf-8")
    with pytest.raises(WorkloadError, match="repeated task_id"):
        load_workload(path, expected_unique=None)


def test_workload_bridges_seed_and_preserves_reference(tmp_path):
    path = write_workload(tmp_path / "good.json", 2)
    workload = load_workload(path, expected_unique=2)
    assert workload.samples[0].seed == 20261207
    assert workload.samples[1].reference == "#### 2"
    assert len(workload.payload_sha256) == 64


def test_workload_rejects_large_seed(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"samples": [
        {"task_id": "a", "prompt": "p", "reference": "1", "seed": 1 << 63},
    ]}), encoding="utf-8")
    with pytest.raises(WorkloadError, match="seed"):
        load_workload(path, expected_unique=None)
