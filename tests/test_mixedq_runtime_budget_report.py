import json

from tools.mixedq_runtime_budget_report import (
    _aggregate,
    build_report,
    interpolate,
    recommend,
)


def row(actual_q, tps, *, target=None, decoder_f=2):
    return {
        "source": f"run-{actual_q}-{target}",
        "row_target": target,
        "control": target is None,
        "actual_Q_total": actual_q,
        "actual_Q_per_wave": actual_q / decoder_f,
        "decoder_F": decoder_f,
        "wall_ms_total": 1000.0,
        "wall_ms_per_wave": 500.0,
        "forward_cuda_ms_total": 400.0,
        "forward_cuda_ms_per_wave": 200.0,
        "q_per_forward_s": actual_q / 400.0 * 1000.0,
        "tpf": 1.0,
        "committed": 10,
        "committed_per_wave": 5.0,
        "committed_tps": tps,
        "fallback": 0,
        "row_target_overruns": 0,
        "legal_row_floor_range": None,
    }


def test_duplicate_actual_q_is_aggregated_before_cap_selection():
    grouped = _aggregate([
        row(100, 90, target=100),
        row(100, 110, target=120),
        row(200, 100, target=200),
    ])
    assert [item["actual_Q_total"] for item in grouped] == [100, 200]
    assert grouped[0]["repetitions"] == 2
    chosen = recommend(grouped, .99)
    assert chosen["recommended_actual_Q_total"] == 100


def test_interpolation_never_extrapolates():
    points = _aggregate([row(100, 1, target=100), row(200, 2, target=200)])
    exact = interpolate(points, 100)
    middle = interpolate(points, 150)
    outside = interpolate(points, 50)
    assert exact["status"] == "exact"
    assert middle["status"] == "interpolated"
    assert outside["status"] == "unsupported"


def test_report_preserves_quality_as_separate_evidence(tmp_path):
    source = {
        "protocol": "test",
        "reference_label": "Optimus",
        "ours": [
            {
                "n": 2, "decoder_F": 2, "actual_Q": 100, "wall_ms": 1000,
                "forward_cuda_ms": 400, "tpf": 1, "committed": 10,
                "committed_tps": 100, "row_target": 100, "source": "ours-100",
            },
            {
                "n": 2, "decoder_F": 2, "actual_Q": 200, "wall_ms": 1100,
                "forward_cuda_ms": 500, "tpf": 2, "committed": 20,
                "committed_tps": 100, "row_target": 200, "source": "ours-200",
            },
        ],
        "optimus": [],
    }
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source))
    report = build_report(source_path)
    assert report["batches"]["2"]["recommended"]["recommended_actual_Q_total"] == 100
