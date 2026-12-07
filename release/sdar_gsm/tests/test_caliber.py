from __future__ import annotations

from release.sdar_gsm.caliber import build_caliber, verify_caliber
from release.sdar_gsm.workload import build_queue, load_workload

from conftest import write_workload


def test_caliber_is_independently_verifiable(tmp_path, tokenizer, fake_queue_module):
    workload = load_workload(write_workload(tmp_path / "gsm.json", 2), expected_unique=2)
    plan = build_queue(workload, tokenizer, batch=16)
    caliber = build_caliber(workload, plan, tokenizer=tokenizer, tokenizer_name="fake")
    assert caliber["unique_count"] == 2
    assert caliber["queue_count"] == 16
    assert caliber["seed_bridge"].startswith("workload.samples")
    assert verify_caliber(caliber, workload)["ok"] is True


def test_caliber_detects_prompt_drift(tmp_path, tokenizer, fake_queue_module):
    workload = load_workload(write_workload(tmp_path / "gsm.json", 2), expected_unique=2)
    plan = build_queue(workload, tokenizer, batch=16)
    caliber = build_caliber(workload, plan, tokenizer=tokenizer, tokenizer_name="fake")
    caliber["prompt_sha256_list"] = ["wrong", "wrong"]
    assert verify_caliber(caliber, workload)["ok"] is False
