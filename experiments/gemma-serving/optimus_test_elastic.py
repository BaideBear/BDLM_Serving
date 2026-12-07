"""CPU-only unit tests for the Optimus 7343a37 Gemma decision adapter.

Run explicitly because the repository pytest testpaths only collect ``tests/``::

    python3 -m pytest -q experiments/gemma-serving/optimus_test_elastic.py

No GPU, LMDeploy, torch, or model weights are used.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optimus_elastic as oe  # noqa: E402
import optimus_policy as op  # noqa: E402


@pytest.fixture(scope="module")
def calibration() -> oe.Calibration:
    return oe.load_calibration()


@pytest.fixture(scope="module")
def proxy(calibration: oe.Calibration) -> op.GemmaOptimusProxy:
    return op.GemmaOptimusProxy(calibration)


def _synthetic_forward(
    *,
    intercept: float = 1.0,
    low_slope: float = 0.0,
) -> dict:
    return {
        "artifact_type": "smooth_positive_piecewise_linear_forward_time_estimator",
        "coefficients": [intercept, low_slope, 0.0, 0.0],
        "features": ["low_intercept", "low_slope", "middle_slope", "high_slope"],
        "thresholds": {"tiny_to_small": 256.0, "small_to_large": 512.0},
        "transition_half_width": 0.0,
    }


def _synthetic_unmask(values: dict[int, float] | None = None) -> dict:
    if values is None:
        values = {chunk: chunk / 256.0 for chunk in range(257)}
    return {
        "artifact_type": "dense_unmask_estimator",
        "values": [
            {"chunk_size": chunk, "expected_unmask": value}
            for chunk, value in sorted(values.items())
        ],
    }


def _reference_schedule(
    fwd: oe.LinearForwardTimeEstimator,
    unmask: oe.InterpolatingUnmaskEstimator,
    batch_size: int,
    grid,
) -> int:
    best = max(grid)
    best_throughput = float("-inf")
    for chunk in grid:
        forward_ms = fwd(batch_size * chunk, batch_size)
        if forward_ms <= 0:
            continue
        throughput = batch_size * unmask(chunk) / forward_ms
        if throughput > best_throughput:
            best_throughput = throughput
            best = chunk
    return best


def test_default_calibration_provenance(calibration: oe.Calibration) -> None:
    assert calibration.upstream_commit == oe.OPTIMUS_COMMIT
    assert calibration.model == "llada21-mini"
    assert calibration.fwd_sha256 == (
        "1f8c2cd7eee5b06238d079d971909ab8c14637409f562ac9ec36ab54357ee4e5"
    )
    assert calibration.unmask_sha256 == (
        "cc9924ed93126e40be7e62bcde9cdba9b8935d6896bb4e1dd2ceaeaf6232e821"
    )
    assert any("SDAR" in warning for warning in calibration.warnings)


def test_unmask_interpolation_exact_and_clamped(
    calibration: oe.Calibration,
) -> None:
    unmask = calibration.unmask
    assert unmask(0) == pytest.approx(0.0)
    assert unmask(16) == pytest.approx(1.7522267206477733)
    assert unmask(17) == pytest.approx(1.75276006887849)
    assert unmask(32) == pytest.approx(1.795850622406639)
    # 16.5 is between the 16 and 17 points; the curve is monotone there.
    assert 1.7522267206477733 < unmask(16.5) < 1.75276006887849
    assert unmask(999) == pytest.approx(unmask(32))
    assert unmask(-1) == pytest.approx(unmask(0))


def test_forward_estimator_piecewise(calibration: oe.Calibration) -> None:
    fwd = calibration.fwd
    assert fwd(128) == pytest.approx(34.28691984929434, rel=1e-12)
    assert fwd(256) == pytest.approx(41.44719368379139, rel=1e-12)
    assert fwd(1024) == pytest.approx(45.84925125510463, rel=1e-12)
    assert fwd(256, 64) == pytest.approx(fwd(256), rel=1e-15)
    assert fwd(0) >= 1e-9


def test_full_grid_matches_bruteforce(calibration: oe.Calibration) -> None:
    scheduler = oe.ChunkedDecodeScheduler(
        calibration.fwd,
        calibration.unmask,
        min_chunk_size=1,
        max_chunk_size=32,
    )
    for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        expected = _reference_schedule(
            calibration.fwd, calibration.unmask, batch, range(1, 33)
        )
        assert scheduler.schedule(batch) == expected


def test_observed_llada_elastic_decisions(calibration: oe.Calibration) -> None:
    scheduler = oe.build_ibs_scheduler(calibration)
    # These are the chunks recorded in
    # docs/mixedq/scheduler32/optimus-elastic-h800.json.
    assert scheduler.schedule(8) == 16
    assert scheduler.schedule(32) == 16
    assert scheduler.schedule(64) == 16
    assert scheduler.schedule(128) == 8
    assert scheduler.schedule(256) == 8


def test_decision_switch_points_are_not_monotone(
    calibration: oe.Calibration,
) -> None:
    """The upstream estimator has real non-monotone batch-size switches."""
    scheduler = oe.build_ibs_scheduler(calibration)
    observed = []
    previous = None
    for batch in range(1, 161):
        chunk = scheduler.schedule(batch)
        if chunk != previous:
            observed.append((batch, chunk, oe.map_llada_chunk_to_gemma(chunk)))
            previous = chunk
    assert observed == [
        (1, 16, 128),
        (9, 8, 64),
        (22, 16, 128),
        (78, 8, 64),
    ]
    # Explicitly record the dip: a batch of 16 is not between 9 and 21 by
    # accident, it is the estimator's actual decision.
    assert scheduler.schedule(16) == 8


def test_ibs_schedule_always_stays_in_tiers(calibration: oe.Calibration) -> None:
    scheduler = oe.build_ibs_scheduler(calibration)
    for batch in range(1, 301):
        chunk = scheduler.schedule(batch)
        assert chunk in oe.LLADA_IBS_TIERS
        assert oe.map_llada_chunk_to_gemma(chunk) in oe.GEMMA_IBS_TIERS


def test_gemma_width_mapping() -> None:
    assert oe.map_llada_chunk_to_gemma(4) == 32
    assert oe.map_llada_chunk_to_gemma(8) == 64
    assert oe.map_llada_chunk_to_gemma(16) == 128
    assert oe.map_llada_chunk_to_gemma(32) == 256
    assert oe.llada_chunk_for_gemma_tier(128) == 16
    assert oe.llada_chunk_for_gemma_tier(512) is None
    with pytest.raises(oe.EstimatorFormatError):
        oe.map_llada_chunk_to_gemma(64)
    with pytest.raises(oe.EstimatorFormatError):
        oe.map_llada_chunk_to_gemma(0)


def test_proxy_decisions(proxy: op.GemmaOptimusProxy) -> None:
    # Includes the README serving grid 2/4/8/16/32/64.  Note the real
    # non-monotone dip at n=16; this is the upstream estimator, not a typo.
    expected = {
        2: 128,
        4: 128,
        8: 128,
        16: 64,
        32: 128,
        64: 128,
        128: 64,
        256: 64,
    }
    for batch, gemma_q in expected.items():
        decision = proxy.decide(batch)
        assert decision.gemma_q == gemma_q
        assert decision.calibration == "llada21-mini-proxy"
        assert decision.gemma_calibrated is False
        assert decision.trace_unit == "llada_tokens"
        assert len(decision.trace) == len(oe.LLADA_IBS_TIERS)
        assert decision.fwd_sha256 == (
            "1f8c2cd7eee5b06238d079d971909ab8c14637409f562ac9ec36ab54357ee4e5"
        )
        assert any("Gemma-specific" in warning for warning in decision.warnings)


def test_proxy_trace_agrees_with_schedule(
    proxy: op.GemmaOptimusProxy,
) -> None:
    for batch in (8, 32, 64, 128, 256):
        decision = proxy.decide(batch)
        best = max(decision.trace, key=lambda row: row.throughput)
        assert best.chunk == decision.llada_chunk


def test_proxy_decide_from_requests(
    proxy: op.GemmaOptimusProxy,
) -> None:
    assert proxy.decide_from_requests(64).gemma_q == 128
    requests = [{"active": True}] * 64
    assert proxy.decide_from_requests(requests).gemma_q == 128
    mixed = [{"active": index < 64} for index in range(128)]
    assert proxy.decide_from_requests(mixed).gemma_q == 128
    assert op.active_count(7) == 7
    assert op.active_count([{"active": False}, {"active": True}]) == 1


def test_nonpositive_batch(proxy: op.GemmaOptimusProxy) -> None:
    assert proxy.decide(0).gemma_q == 256
    assert proxy.decide(-1).gemma_q == 256
    assert proxy.decide(0).trace == ()
    with pytest.raises(TypeError):
        proxy.decide(True)  # type: ignore[arg-type]


def test_direct_requires_gemma_artifacts(tmp_path: Path) -> None:
    with pytest.raises(oe.MissingCalibration) as excinfo:
        op.GemmaOptimusDirect.from_directory(tmp_path)
    message = str(excinfo.value)
    assert "fwd_gemma_tp1.json" in message
    assert "unmask_gemma_sharegpt.json" in message
    assert "Do not fall back" in message


def test_resolve_does_not_silently_use_defaults(tmp_path: Path) -> None:
    # Only SDAR defaults exist; a Gemma request must still fail.
    (tmp_path / "fwd_default.json").write_text(
        json.dumps(_synthetic_forward())
    )
    (tmp_path / "unmask_default.json").write_text(
        json.dumps(_synthetic_unmask())
    )
    with pytest.raises(oe.MissingCalibration):
        oe.resolve_estimator_artifacts(
            tmp_path, model_key="gemma", require_model=True
        )
    resolved = oe.resolve_estimator_artifacts(
        tmp_path, model_key="gemma", require_model=False
    )
    assert resolved.fwd_is_default is True
    assert resolved.unmask_is_default is True
    assert resolved.fwd_path.name == "fwd_default.json"
    assert resolved.unmask_path.name == "unmask_default.json"


def test_direct_with_synthetic_gemma_artifacts() -> None:
    fwd = oe.LinearForwardTimeEstimator.from_artifact(
        _synthetic_forward(), path="synthetic-fwd.json", sha256="f" * 64
    )
    unmask = oe.InterpolatingUnmaskEstimator.from_artifact(
        _synthetic_unmask(), path="synthetic-unmask.json", sha256="u" * 64
    )
    policy = op.GemmaOptimusDirect(fwd, unmask)
    decision = policy.decide(64)
    # Constant forward time and increasing unmask -> largest legal Gemma tier.
    assert decision.gemma_q == 256
    assert decision.llada_chunk == 32
    assert decision.gemma_calibrated is True
    assert decision.calibration == "gemma-direct"
    assert decision.trace_unit == "gemma_rows"
    assert len(decision.trace) == len(oe.GEMMA_IBS_TIERS)
    assert decision.fwd_sha256 == "f" * 64
    assert decision.unmask_sha256 == "u" * 64


def test_fixed_policy_tiers() -> None:
    decision = op.FixedGemmaPolicy(64).decide(100)
    assert decision.gemma_q == 64
    assert decision.llada_chunk == 8
    assert decision.calibration == "fixed"
    assert decision.gemma_calibrated is False
    with pytest.raises(ValueError):
        op.FixedGemmaPolicy(512)
    two_b = op.FixedGemmaPolicy(512, allow_2b=True).decide(1)
    assert two_b.gemma_q == 512
    assert two_b.llada_chunk is None
    assert any("2B" in warning for warning in two_b.warnings)
    with pytest.raises(ValueError):
        op.FixedGemmaPolicy(96)


def test_artifact_type_validation() -> None:
    with pytest.raises(oe.EstimatorFormatError):
        oe.InterpolatingUnmaskEstimator.from_artifact(
            {"artifact_type": "wrong", "values": []}
        )
    with pytest.raises(oe.EstimatorFormatError):
        oe.LinearForwardTimeEstimator.from_artifact(
            {"artifact_type": "wrong", "coefficients": [1, 1, 1, 1]}
        )


def test_grid_restriction_changes_decision() -> None:
    # A non-IBS chunk 5 is globally best, but the IBS grid must not return it.
    fwd_values = _synthetic_forward()
    fwd = oe.LinearForwardTimeEstimator.from_artifact(fwd_values)
    unmask_values = {chunk: 1.0 for chunk in range(33)}
    unmask_values[5] = 10.0
    unmask = oe.InterpolatingUnmaskEstimator.from_artifact(
        _synthetic_unmask(unmask_values)
    )
    full = oe.ChunkedDecodeScheduler(fwd, unmask, min_chunk_size=1, max_chunk_size=32)
    ibs = oe.ChunkedDecodeScheduler(
        fwd,
        unmask,
        min_chunk_size=4,
        max_chunk_size=32,
        chunk_sizes=oe.LLADA_IBS_TIERS,
    )
    assert full.schedule(8) == 5
    assert ibs.schedule(8) == 4


def test_fix_scheduling_is_clamped_or_rejected() -> None:
    calibration = oe.load_calibration()
    full = oe.ChunkedDecodeScheduler(
        calibration.fwd,
        calibration.unmask,
        use_fix_scheduling=True,
        fix_chunk_size=99,
    )
    assert full.schedule(8) == 32
    with pytest.raises(oe.EstimatorFormatError):
        oe.ChunkedDecodeScheduler(
            calibration.fwd,
            calibration.unmask,
            min_chunk_size=4,
            max_chunk_size=32,
            chunk_sizes=oe.LLADA_IBS_TIERS,
            use_fix_scheduling=True,
            fix_chunk_size=5,
        )


def test_matches_upstream_scheduler_when_available() -> None:
    """Optional cross-check against the original numpy scheduler.

    The default local Python has no numpy, so this skips here.  With an
    ``OPTIMUS_SOURCE`` checkout that has numpy, it compares the full 1..32 grid
    on the SDAR default artifacts bundled with 7343a37.
    """
    pytest.importorskip("numpy")
    source = Path(
        os.environ.get(
            "OPTIMUS_SOURCE",
            "/Users/lier/codes/BDLM_Serving/third_party/Optimus",
        )
    )
    configs = source / "scheduler" / "estimator_configs"
    if not (configs / "fwd_default.json").exists():
        pytest.skip(f"no pinned Optimus checkout at {source}")
    sys.path.insert(0, str(source))
    try:
        from scheduler.estimators import (  # type: ignore
            InterpolatingUnmaskEstimator as UpstreamUnmask,
            LinearForwardTimeEstimator as UpstreamForward,
        )
        from scheduler.scheduler import (  # type: ignore
            ChunkedDecodeScheduler as UpstreamScheduler,
        )
    finally:
        sys.path.remove(str(source))
    upstream = UpstreamScheduler(
        UpstreamForward.from_json(configs / "fwd_default.json"),
        UpstreamUnmask.from_json(configs / "unmask_default.json"),
    )
    local_fwd, local_unmask = oe.load_artifact_pair(
        configs / "fwd_default.json", configs / "unmask_default.json"
    )
    local = oe.ChunkedDecodeScheduler(
        local_fwd, local_unmask, min_chunk_size=1, max_chunk_size=32
    )
    for batch in range(1, 257):
        assert local.schedule(batch) == upstream.schedule(batch)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
