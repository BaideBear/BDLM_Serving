"""Validate archived audited metrics, without any fresh model/TPF measurement."""
from importlib import import_module
import json
import math
import re

archive = import_module("experiments.gemma-serving.native_speed_archive")


def test_measured_native_v4_points_have_formal_counts_independent_m2t_and_artifact_digests():
    summary = archive.summary()
    assert summary["memory_mode"] == "v4" and summary["physical_gpu"] == 0
    assert summary["warmup_requests"] == 256 and summary["measurement_requests"] == 2048
    seen = set()
    for row in summary["measured_runs"]:
        bs = row["batch_size"]
        assert bs in (8, 16, 32, 4, 2) and bs not in seen
        seen.add(bs)
        audit = row["audit"]
        assert audit["method"] == "native" and audit["requests"] == 2048
        assert audit["batch_size"] == bs and audit["run"] == row["run"]
        assert math.isclose(audit["tokens_per_second"],
                            audit["delivered_tokens"] / audit["seconds"])
        assert math.isclose(audit["tpf"], audit["m2t"] / audit["decoder_F"])
        assert audit["mean_q"] == 256
        assert audit["physical_Q"] == audit["participations"] * 256
        assert 0 < audit["full_waves"] <= audit["decoder_F"]
        assert row["native_leaf_control_exact"] is True
        for value in row["artifact_sha256"].values():
            assert re.fullmatch("[a-f0-9]{64}", value)
    assert 8 in seen


def test_bs64_real_oom_has_no_fabricated_speed_and_public_copy_is_detached():
    summary = archive.summary()
    assert summary["bs64"]["status"] == "oom_excluded"
    assert summary["bs64"]["metrics"] is None and summary["bs64"]["retried"] is False
    assert all(row["batch_size"] != 64 for row in summary["measured_runs"])
    text = json.dumps(summary, allow_nan=False)
    assert '"output_ids":' not in text and "/data1/" not in text
    summary["measured_runs"][0]["audit"]["requests"] = 0
    assert archive.summary()["measured_runs"][0]["audit"]["requests"] == 2048
