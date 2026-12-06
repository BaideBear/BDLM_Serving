"""Public archive accuracy, opt-in boundary and runnable command syntax."""
from importlib import import_module
import inspect
import json
import re
import subprocess

import pytest

archive = import_module("experiments.gemma-serving.native_archive")
cli = import_module("experiments.gemma-serving.native_cli")
native = import_module("experiments.gemma-serving.native_sglang")


def test_v4_is_default_and_all_memory_changes_require_explicit_opt_in():
    assert inspect.signature(native.NativeSGLangBackend).parameters["memory_mode"].default == "v4"
    parser = cli.argument_parser()
    required = ["--checkpoint", "/unused/checkpoint", "--sglang-checkout", "/unused/sglang",
                "--out", "/unused/output"]
    assert parser.parse_args(required).memory_mode == "v4"
    assert parser.parse_args(required + ["--memory-mode", "bounded"]).memory_mode == "bounded"
    flags = ("experimental", "variable_private_leases", "deferred_vocabulary_projection",
             "bounded_conditioning", "release_borrowed_conditioning_early")
    assert all(native.memory_policy()[key] is False for key in flags)
    assert all(native.memory_policy("bounded")[key] is True for key in flags)
    with pytest.raises(ValueError, match="memory mode"):
        native.memory_policy("automatic_fallback")


def test_archive_preserves_real_oom_and_separates_short_qualification_from_performance():
    row = archive.archive_summary()
    assert row["run_id"] == "native-srt-fifo64-1207-v4"
    failure = row["bs64_failure"]
    assert failure["status"] == "oom_excluded" and failure["stage"] == "warmup"
    assert failure["performance_metrics"] is None and failure["measurement_started"] is False
    assert failure["attempted_allocation_gib"] == 16.0
    q = row["qualification"]
    assert q["native_leaf_control_exact"] is True and q["numerical_exact"] is False
    assert [(c["native_decoder_f"], c["srt_decoder_f"]) for c in q["comparisons"]] == [(3, 4), (2, 3)]
    assert q["short_check_ledger_only"]["decoder_m2t"] == 512
    assert q["short_check_ledger_only"]["physical_decoder_f"] == 4
    assert q["short_check_ledger_only"]["serving_throughput"] is None
    assert row["bounded_memory_experiment"]["gpu_validated"] is False
    # A consumer cannot mutate the historical record through the accessor.
    failure["performance_metrics"] = {"invented": 1}
    assert archive.archive_summary()["bs64_failure"]["performance_metrics"] is None


def test_public_summary_has_hashes_without_original_answers_or_private_host_paths():
    row = archive.archive_summary()
    for field in ("original_artifact_sha256", "v4_executed_source_sha256"):
        assert all(re.fullmatch(r"[a-f0-9]{64}", h) for h in row[field].values())
    text = json.dumps(row, allow_nan=False)
    assert all(secret not in text for secret in ("/data1/", "/Users/", "GPU-d3bd", '"output_ids":'))
    assert row["m2t_boundary"]["rule"] == "sum(accepted_now & ~accepted_before); None -> all False"


def test_all_six_formal_commands_keep_v4_counts_and_are_valid_bash_without_execution():
    text = archive.formal_commands()
    assert text.count(" -m experiments.gemma-serving.native_handoff") == 6
    assert text.count("--memory-mode v4") == 6
    for bs in archive.BATCH_SIZES:
        assert f"--mode fifo --batch-size {bs} --warmup-count 256 --measure-count 2048" in text
    assert "--pilot" not in text and "native-srt-fifo64-1207-v4" not in text
    # bash -n only parses stdin. No printed GPU command is executed.
    subprocess.run(["bash", "-n"], input=text, text=True, check=True, capture_output=True)


def test_bounded_commands_are_explicit_and_invalid_bs_is_rejected():
    text = archive.formal_commands((2,), memory_mode="bounded")
    assert "--memory-mode bounded" in text and "--memory-mode v4" not in text
    assert "native-bs2-${RUN_TAG}-bounded" in text
    with pytest.raises(ValueError, match="batch sizes"):
        archive.formal_commands((3,))
