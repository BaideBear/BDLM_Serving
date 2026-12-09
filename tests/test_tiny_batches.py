"""Unit tests for the bs=1/2/4/8 lanes and the ShareGPT workload bridge.

CPU-only: no torch, no GPU.  Kept import-light so the fastenv deps are enough.
"""
import json
import os
import tempfile
from pathlib import Path

from release import benchmark_queue
from release.llada_gsm import workload as llada_workload
from release.sdar_gsm import workload as sdar_workload


def _write_sharegpt_manifest(directory: str, count: int = 16) -> Path:
    samples = [
        {"task_id": f"sharegpt/test/{i:04d}", "prompt": f"prompt number {i}",
         "reference": {"scoring": "not_applicable"}, "seed": 20261208}
        for i in range(count)
    ]
    manifest = {
        "schema": "sharegpt-serving-workload/v1", "task": "sharegpt", "count": count,
        "max_new_tokens": 512, "samples": samples, "samples_sha256": "unchecked-by-loader",
    }
    path = Path(directory) / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class _StubTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            return_dict=False):
        return [5, 6, 7] if tokenize else "rendered"

    def encode(self, text, add_special_tokens=False):
        return [5, 6, 7]

    all_special_ids = [0]


def test_measurement_count_tiny_override():
    assert benchmark_queue.measurement_count(1319, 16) == 1328
    os.environ["MIXEDQ_MEASUREMENT_COUNT"] = "256"
    try:
        for batch in (1, 2, 4, 8):
            assert benchmark_queue.measurement_count(1319, batch) == 256
        assert benchmark_queue.measurement_count(1024, 1) == 256
    finally:
        del os.environ["MIXEDQ_MEASUREMENT_COUNT"]
    os.environ["MIXEDQ_MEASUREMENT_COUNT"] = "255"
    try:
        raised = False
        try:
            benchmark_queue.measurement_count(1319, 2)
        except ValueError:
            raised = True
        assert raised, "a count that is not a multiple of the batch must be rejected"
    finally:
        del os.environ["MIXEDQ_MEASUREMENT_COUNT"]
    assert benchmark_queue.measurement_count(1319, 2) == 1320


def test_sharegpt_manifest_loads_in_both_models():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_sharegpt_manifest(tmp, 16)
        for module in (llada_workload, sdar_workload):
            workload = module.load_workload(path)
            assert workload.unique_count == 16
            assert workload.manifest["schema"] == "sharegpt-serving-workload/v1"
            first = workload.samples[0]
            assert first.task_id == "sharegpt/test/0000"
            assert first.prompt == "prompt number 0"
            assert first.seed == 20261208


def test_sharegpt_manifest_rejects_count_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_sharegpt_manifest(tmp, 4)
        raw = json.loads(path.read_text())
        raw["count"] = 5
        path.write_text(json.dumps(raw))
        for module in (llada_workload, sdar_workload):
            raised = False
            try:
                module.load_workload(path)
            except module.WorkloadError:
                raised = True
            assert raised, f"{module.__name__} must reject a count mismatch"


def test_llada_build_queue_tiny_warmup_and_count():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_sharegpt_manifest(tmp, 64)
        workload = llada_workload.load_workload(path)
        os.environ["MIXEDQ_MEASUREMENT_COUNT"] = "8"
        os.environ["MIXEDQ_WARMUP_COUNT"] = "4"
        try:
            plan = llada_workload.build_queue(workload, _StubTokenizer(), batch=1)
        finally:
            del os.environ["MIXEDQ_MEASUREMENT_COUNT"]
            del os.environ["MIXEDQ_WARMUP_COUNT"]
        assert len(plan.warmup) == 4
        assert len(plan.measurement) == 8
        assert plan.batch == 1


def test_sdar_build_queue_tiny_warmup_and_count():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_sharegpt_manifest(tmp, 64)
        workload = sdar_workload.load_workload(path)
        os.environ["MIXEDQ_MEASUREMENT_COUNT"] = "8"
        os.environ["MIXEDQ_WARMUP_COUNT"] = "4"
        try:
            plan = sdar_workload.build_queue(workload, _StubTokenizer(), batch=2)
        finally:
            del os.environ["MIXEDQ_MEASUREMENT_COUNT"]
            del os.environ["MIXEDQ_WARMUP_COUNT"]
        assert len(plan.warmup) == 4
        assert len(plan.measurement) == 8
