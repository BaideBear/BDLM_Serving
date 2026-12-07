import json

import pytest

from release.llada_gsm.follow_datasets import check_native


@pytest.fixture
def finished(tmp_path):
    workload = tmp_path / "humaneval.json"
    manifest = {"count": 164, "samples_sha256": "human-samples"}
    handoff = {"command": ["runner", "--workload", str(workload)], "gpu": 0,
               "holder_restored": True, "exit_code": 0}
    path = tmp_path / "bs16"
    out = path / "native-gsm"
    out.mkdir(parents=True)
    summary = {"status": "complete", "batch": 16, "arm": "native",
               "manifest_samples_sha256": "human-samples", "measurement_count": 176}
    (path / "handoff.json").write_text(json.dumps(handoff))
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "receipt.json").write_text(json.dumps({"status": "complete"}))
    (out / "outputs.jsonl").write_text("{}\n")
    return path, manifest, workload, handoff


def test_completed(finished):
    path, manifest, workload, _ = finished
    check_native(path, manifest, 16, 0, workload)


def test_wrong_dataset(finished):
    path, manifest, workload, _ = finished
    with pytest.raises(ValueError):
        check_native(path, manifest, 16, 0, workload.with_name("mbpp.json"))
    with pytest.raises(ValueError):
        check_native(path, dict(manifest, samples_sha256="different"), 16, 0, workload)


def test_only_terminal_oom_may_advance(finished):
    path, manifest, workload, handoff = finished
    (path / "handoff.json").write_text(json.dumps(dict(handoff, exit_code=1)))
    (path / "run.log").write_text("unrelated failure")
    with pytest.raises(ValueError):
        check_native(path, manifest, 16, 0, workload)
    (path / "run.log").write_text("torch.OutOfMemoryError: allocation failed")
    check_native(path, manifest, 16, 0, workload)
    (path / "handoff.json").write_text(json.dumps(dict(handoff, exit_code=1, holder_restored=False)))
    with pytest.raises(ValueError):
        check_native(path, manifest, 16, 0, workload)
