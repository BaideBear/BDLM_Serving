import pytest

from tools.mixedq_gemma_capacity import (
    CapacityError,
    classify_saturation,
    compact_result,
    parse_csv_ints,
    q_rows_per_s,
    request_text,
    validate_batches,
    validate_prefixes,
)


def point(n, q, *, median_ms=100.0, p95_ms=110.0, status="ok"):
    return {
        "n": n,
        "status": status,
        "q_rows_per_s_median": q,
        "q_rows_per_s_p95": None if q is None else q * 0.9,
        "decoder_median_ms": median_ms,
        "decoder_p95_ms": p95_ms,
        "total_q": n * 256,
    }


def test_parse_and_validate_sweep_inputs():
    assert parse_csv_ints("1, 2,4", name="batches") == (1, 2, 4)
    assert validate_prefixes((512, 64)) == (64, 512)
    assert validate_batches((8, 1, 2)) == (1, 2, 8)
    with pytest.raises(CapacityError):
        parse_csv_ints("", name="batches")
    with pytest.raises(CapacityError):
        validate_prefixes((0, 64))
    with pytest.raises(CapacityError):
        validate_batches((2, 2))


def test_q_rows_per_s_uses_total_canvas_rows():
    assert q_rows_per_s(1, 256.0) == 1000.0
    assert q_rows_per_s(4, 1024.0) == 1000.0
    with pytest.raises(CapacityError):
        q_rows_per_s(0, 1.0)
    with pytest.raises(CapacityError):
        q_rows_per_s(1, 0.0)


def test_request_text_is_distinct_and_long_enough_for_short_prefix():
    texts = [request_text(i, target_tokens=64) for i in range(4)]
    assert len(set(texts)) == 4
    assert all(len(text) > 64 for text in texts)


def test_plateau_requires_three_consecutive_stable_points():
    points = [
        point(1, 100),
        point(2, 180),
        point(4, 190),
        point(8, 192),
        point(16, 193),
    ]
    result = classify_saturation(points, max_configured_batch=32)
    assert result["classification"] == "plateau"
    assert result["plateau_start_n"] == 4
    assert result["peak_n"] == 16


def test_plateau_at_max_config_when_largest_batch_is_stable():
    points = [point(1, 100), point(2, 180), point(4, 190), point(8, 192), point(16, 193)]
    result = classify_saturation(points, max_configured_batch=16)
    assert result["classification"] == "plateau_at_max_config"
    assert result["plateau_start_n"] == 4


def test_plateau_then_oom_is_not_misread_as_not_reached():
    points = [
        point(1, 100),
        point(2, 180),
        point(4, 190),
        point(8, 192),
        point(16, 193),
        point(32, None, status="oom"),
    ]
    result = classify_saturation(points, max_configured_batch=32)
    assert result["classification"] == "plateau_then_oom"
    assert result["oom_at"] == 32
    assert result["saturation_anchor_n"] == 4


def test_oom_before_plateau_is_reported_separately():
    points = [
        point(1, 100),
        point(2, 180),
        point(4, 200),
        point(8, None, status="oom"),
    ]
    result = classify_saturation(points, max_configured_batch=8)
    assert result["classification"] == "oom_before_plateau"
    assert result["oom_at"] == 8
    assert result["plateau_start_n"] is None


def test_rising_curve_is_not_reached():
    points = [point(1, 100), point(2, 180), point(4, 300)]
    result = classify_saturation(points, max_configured_batch=4)
    assert result["classification"] == "not_reached"
    assert result["peak_n"] == 4
    assert result["plateau_start_n"] is None


def test_failure_splits_peak_band_and_small_grid_tracks_actual_peak():
    rows = [point(1, 100), point(2, 101), point(4, None, status="failed"), point(8, 102)]
    assert classify_saturation(rows, max_configured_batch=8)["plateau_start_n"] is None
    rows = [point(1, 100), point(2, 50)]
    assert classify_saturation(rows, max_configured_batch=2)["peak_n"] == 1


def test_noisy_tail_blocks_false_plateau():
    points = [
        point(1, 100, p95_ms=115),
        point(2, 190, p95_ms=400),
        point(4, 200, p95_ms=500),
        point(8, 201, p95_ms=550),
    ]
    result = classify_saturation(points, max_configured_batch=8)
    assert result["classification"] != "plateau_at_max_config"
    assert result["tail_noisy_n"] == [2, 4, 8]


def test_peak_then_decline_is_not_called_plateau():
    points = [point(1, 100), point(2, 200), point(4, 150), point(8, 140)]
    result = classify_saturation(points, max_configured_batch=8)
    assert result["classification"] == "peak_then_decline"
    assert result["peak_n"] == 2


def test_insufficient_points_is_explicit():
    result = classify_saturation([point(1, 100)], max_configured_batch=8)
    assert result["classification"] == "insufficient_points"
    assert result["plateau_start_n"] is None


def test_compact_result_keeps_summary_and_drops_request_hashes():
    result = {
        "schema": "x",
        "checkpoint": "/ckpt",
        "config_sha256": "abc",
        "meta": {"gpu_name": "H800", "not_claimed": []},
        "prefixes": {
            "64": {
                "prefix": 64,
                "points": [{
                    "prefix": 64,
                    "n": 1,
                    "status": "ok",
                    "total_q": 256,
                    "decoder_median_ms": 1.0,
                    "decoder_p95_ms": 1.1,
                    "q_rows_per_s_median": 256000.0,
                    "q_rows_per_s_p95": 232727.0,
                    "peak_allocated_mib": 1,
                    "peak_reserved_mib": 2,
                    "free_mib_after": 3,
                    "logits_shape": [1, 256, 10],
                    "logits_dtype": "float32",
                    "encoder": {"median_ms": 1.0},
                    "request_sha256": ["should-drop"],
                }],
                "summary": {"classification": "insufficient_points"},
            }
        },
        "independence": [],
        "elapsed_seconds": 1.0,
    }
    compact = compact_result(result)
    point0 = compact["prefixes"]["64"]["points"][0]
    assert "request_sha256" not in point0
    assert point0["q_rows_per_s_median"] == 256000.0
    assert compact["prefixes"]["64"]["summary"]["classification"] == "insufficient_points"
