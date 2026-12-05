import pytest

from tools.mixedq_scheduler_report import _summarize_row_target_abba


@pytest.fixture
def arm():
    keys = ("actual_Q", "M2T", "committed", "completed", "prefill_Q", "prefill_F", "wall_ms",
            "forward_cuda_ms", "standalone_prefill_wall_ms", "prefill_forward_cuda_ms", "decoder_bind_ms",
            "decoder_layout_ms", "decoder_sample_commit_ms", "decoder_bookkeeping_ms",
            "decoder_ledger_audit_ms", "budget_total_ms")

    def build(target):
        return dict(
            target_Q=target, underfilled=0, fallback_rounds=0,
            first_window=dict.fromkeys(("transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256",
                                        "warmup_sample_steps_sha256"), None),
            blocks=[dict.fromkeys(keys, 32), dict.fromkeys(keys, 64)], decoder_F=64,
            cases_sha256="same", committed_tps=200,
        )
    return build


def test_abba_distinguishes_timing_from_identical_physical_work(arm):
    runs = [arm(target) for target in (8, 16, 16, 8)]
    runs[3]["blocks"][1]["wall_ms"] = 96
    tasks = {1: {"dataset": "mbpp"}}
    a = {1: dict(output_sha256="a", correct=True, timeout=False)}
    b = {1: dict(output_sha256="b", correct=False, timeout=False)}
    result = _summarize_row_target_abba(runs, tasks, [a, b, b, a])
    repeat = result["repeats"][0]
    assert all(repeat["same_steady_block_counts"].values())
    assert not any(repeat["same_first_window_fingerprints"].values())
    assert repeat["timing_ms_per_wave"]["wall_ms"] == [1.5, 2.0]
    assert result["comparisons"][1]["quality"][-1]["losses_b"] == 1


def test_abba_rejects_wrong_order_and_fallback(arm):
    with pytest.raises(ValueError, match="ABBA order"):
        _summarize_row_target_abba([arm(x) for x in (8, 16, 8, 16)], {}, [])
    runs = [arm(x) for x in (8, 16, 16, 8)]
    runs[2]["fallback_rounds"] = 1
    with pytest.raises(ValueError, match="fell back"):
        _summarize_row_target_abba(runs, {}, [])
