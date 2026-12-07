"""CPU tests for the corrected elastic-IBS controller.

The model-side request classes need torch; these tests exercise the pure
offer/step/state logic and the event comparator.  The real per-round selected
positions/Q/next-canvas/EOS comparison is a GPU verification CLI run on n164.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optimus_elastic as oe  # noqa: E402
import optimus_executor as ex  # noqa: E402
import optimus_ibs as oi  # noqa: E402
import optimus_native as on  # noqa: E402
import optimus_upstream as ou  # noqa: E402
import optimus_upstream_executor as ue  # noqa: E402
import optimus_verify_ibs as ov  # noqa: E402


ROOT = HERE.parents[1]


class FakeIBS(oi.ElasticIBSStepMixin):
    def __init__(self, q=128):
        self.fixed_q = q
        self.status = "ready"
        self.stop_observer = None
        self.single_b_observer = None
        self.calls = []
        self.fail = False
        oi.ElasticIBSStepMixin.__init__(self)

    def _execute_offer(self, q):
        self.calls.append(("execute", q))
        return {"q": q}

    def _ablation_step(self, q):
        if self.fail:
            raise RuntimeError("boom")
        return self._advance(q)

    def _initialize_single_b_stop(self):
        self.stop_observer = "single-b"
        self.single_b_observer = "single-b"


def test_elastic_step_changes_offer_and_restores_fixed_q():
    request = FakeIBS(q=128)
    event = request.step(64)
    assert event == {"q": 64}
    assert request.calls == [("execute", 64)]
    assert request.fixed_q == 128
    assert request.elastic_offer is None


def test_elastic_step_restores_fixed_q_on_failure():
    request = FakeIBS(q=128)
    request.fail = True
    with pytest.raises(RuntimeError, match="boom"):
        request.step(64)
    assert request.fixed_q == 128
    assert request.elastic_offer is None


@pytest.mark.parametrize("q", oe.GEMMA_IBS_TIERS)
def test_elastic_step_accepts_only_original_ibs_tiers(q):
    request = FakeIBS(q=128)
    assert request.step(q) == {"q": q}


def test_elastic_step_rejects_mixedq_2b_tier():
    request = FakeIBS(q=128)
    with pytest.raises(ValueError, match="IBS Q"):
        request.step(512)


def test_single_b_observer_is_lazy():
    request = FakeIBS(q=128)
    assert request.stop_observer is None
    request.step(64)
    assert request.stop_observer is None
    request.step(256)
    assert request.stop_observer == "single-b"
    assert request.single_b_observer == "single-b"
    request.step(128)
    assert request.stop_observer is None


def test_advance_bypasses_combined_fixed_q_check():
    request = FakeIBS(q=128)
    # _advance is the only bypass; it must call _execute_offer with the new Q.
    assert request._advance(32) == {"q": 32}
    assert request.calls == [("execute", 32)]


def _event(**overrides):
    event = {
        "tick": 0,
        "ordinal": 0,
        "route": "sparse",
        "offer": 128,
        "q": 96,
        "decoder_Q": 96,
        "decoder_F": 1,
        "positions": [1, 2, 3],
        "encoded": False,
        "encoder_F": 0,
        "encoder_Q": 0,
        "promoted": None,
        "discarded": [],
        "parts": [
            {
                "ordinal": 0,
                "phase": "sample",
                "rows": [1, 2, 3],
                "sampled": [1, 2],
                "prefix": [],
                "dirty_before": [],
                "dirty_after": [],
                "admitted": [1, 2],
                "edited": [],
                "revoked": [],
                "input_changed": [1],
            }
        ],
    }
    event.update(overrides)
    return event


def test_compare_traces_accepts_identical_rounds():
    left = [_event(), _event(tick=1, ordinal=1)]
    right = [_event(), _event(tick=1, ordinal=1)]
    result = oi.compare_traces(
        left, right, reference_tokens=[1, 2, 50], candidate_tokens=[1, 2, 50]
    )
    assert result["match"] is True
    assert result["rounds"] == 2


def test_compare_traces_rejects_selected_position_drift():
    left = [_event()]
    right = [_event(positions=[1, 2, 4])]
    result = oi.compare_traces(
        left, right, reference_tokens=[1], candidate_tokens=[1]
    )
    assert result["match"] is False
    assert result["round"] == 0


def test_compare_traces_rejects_real_q_or_canvas_drift():
    left = [_event()]
    right = [_event(decoder_Q=95, promoted=1)]
    result = oi.compare_traces(
        left, right, reference_tokens=[1], candidate_tokens=[1]
    )
    assert result["match"] is False


def test_compare_traces_rejects_terminal_eos_drift():
    result = oi.compare_traces(
        [_event()],
        [_event()],
        reference_tokens=[1, 50],
        candidate_tokens=[1, 106],
    )
    assert result["match"] is False
    assert "terminal" in result["reason"]


def test_executor_no_longer_uses_mixedq_dynamic_controller():
    source = (HERE / "optimus_executor.py").read_text()
    assert "open_elastic_ibs_request" in source
    assert "dynamic=True" not in source
    assert "GEMMA_TIERS = oe.GEMMA_IBS_TIERS" in source


def test_ibs_module_uses_real_ibs_path_not_mixedq_visibility():
    source = (HERE / "optimus_ibs.py").read_text()
    assert "FixedRequestForward" in source
    assert "_execute_offer" in source
    assert "mixedq_gemma_dynamic" not in source
    assert "DynamicGemmaRequest(" not in source
    assert "projected_visibility(" not in source


def test_verify_parser_uses_ibs_tiers_only():
    parser = ov._parser()
    args = parser.parse_args(
        [
            "--gpu",
            "1",
            "--checkpoint",
            ".",
            "--corpus",
            ".",
            "--output",
            ".",
        ]
    )
    assert args.q == 128
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--gpu",
                "1",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                ".",
                "--q",
                "512",
            ]
        )


def test_upstream_manifest_matches_this_checkout():
    observed = ou.verify_upstream(ROOT)
    assert observed == dict(ou.UPSTREAM_SHA256)


def test_upstream_executor_uses_direct_generate_and_original_caps():
    source = (HERE / "optimus_upstream_executor.py").read_text()
    assert "ibs.generate" in source
    assert "low_confidence_dynamic_sparse" in source
    assert "caps" in source
    assert "CombinedRequest(" not in source
    assert "DynamicGemmaRequest(" not in source
    assert "def _generate" not in source


def test_upstream_executor_parser_rejects_mixedq_2b():
    parser = ue._parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--gpu",
                "1",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                ".",
                "--q",
                "512",
            ]
        )


def test_upstream_executor_full_is_fail_closed(tmp_path):
    with pytest.raises(ex.ExecutorError, match="qualification-only"):
        ue.main(
            [
                "--gpu",
                "1",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                str(tmp_path / "out"),
                "--q",
                "128",
                "--mode",
                "full",
            ]
        )
    assert not (tmp_path / "out").exists()


def test_native_optimus_batch_preflight_is_unavailable_here():
    populated = Path("/Users/lier/codes/BDLM_Serving/third_party/Optimus")
    source = populated if populated.is_dir() else ROOT
    with pytest.raises(on.NativeOptimusUnavailable) as excinfo:
        on.require_native_optimus_batch(source, check_python=False)
    message = str(excinfo.value)
    assert (
        "DiffusionGemma" in message
        or "lmdeploy" in message
        or "native engine" in message
    )


def test_native_probe_reports_patched_sequence(tmp_path):
    (tmp_path / "upstream.commit").write_text(
        "7343a37b2a69337caa452f17b59727dc6665f039\n"
    )
    dllm = tmp_path / "engine/lmdeploy/pytorch/strategies/dllm"
    dllm.mkdir(parents=True)
    (tmp_path / "engine/lmdeploy/version.py").write_text(
        "__version__ = '0.11.1'\n"
    )
    (dllm / "sequence.py").write_text("changed\n")
    (dllm / "unmasking.py").write_text("changed\n")
    report = on.probe_native_optimus(tmp_path, check_python=False)
    assert report["ok"] is False
    assert any("sequence.py is patched" in problem for problem in report["problems"])


def test_native_probe_true_control_still_lacks_gemma_adapter():
    populated = Path("/Users/lier/codes/BDLM_Serving/third_party/Optimus")
    if not populated.is_dir():
        pytest.skip("local populated Optimus checkout not available")
    report = on.probe_native_optimus(populated, check_python=False)
    assert report["controls"]["sequence.py"] == on.CONTROL_SHA256["sequence.py"]
    assert report["controls"]["unmasking.py"] == on.CONTROL_SHA256["unmasking.py"]
    assert report["commit"] == on.COMMIT
    assert report["diffusiongemma_adapter"] is None
    assert any("DiffusionGemma" in problem for problem in report["problems"])


def test_upstream_executor_is_labelled_serial_qualification():
    source = (HERE / "optimus_upstream_executor.py").read_text()
    assert '"serial_reference": True' in source
    assert '"formal_speed_baseline": False' in source
    assert '"actual_max_active": 1' in source


def test_upstream_mismatch_rejects_changed_selection_file(tmp_path):
    for relative in ou.UPSTREAM_SHA256:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ROOT / relative, target)
    changed = tmp_path / "experiments/t2t/serving_slots/gemma_fixed_dual.py"
    changed.unlink()
    changed.write_text("changed\n")
    with pytest.raises(ou.UpstreamMismatch, match="gemma_fixed_dual"):
        ou.verify_upstream(tmp_path)


def test_formal_controller_refuses_common_q_proxy():
    assert ou.require_formal_controller(ou.FORMAL_CONTROLLER) == ou.FORMAL_CONTROLLER
    with pytest.raises(ou.UpstreamMismatch, match="formal run requires"):
        ou.require_formal_controller("common_q_proxy")
    ou.assert_no_common_q_proxy(ROOT)
