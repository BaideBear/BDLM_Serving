import pytest

from tools.mixedq_cost_fit import fit_segments, predict_segments, summarize_profile
from tools.mixedq_decoder_grid import geometry, reconstruct


def test_piecewise_fit_is_continuous_and_does_not_extrapolate():
    xs = list(range(4, 104, 4))
    expected = [5 + q/10 + max(0, q-44)/2 for q in xs]
    model = fit_segments(xs, expected)
    assert model["breakpoints"] == [44]
    assert [predict_segments(model, q) for q in xs] == pytest.approx(expected)
    assert predict_segments(model, 3) is None
    assert predict_segments(model, 101) is None


def test_profile_keeps_forward_fit_when_no_positive_wall_curve_exists():
    train = [dict(S=q, forward_cuda_ms=0.5, iteration_wall_ms=wall)
             for q, wall in enumerate((1, 1, 1, 1, 100), start=1)]
    fits = summarize_profile(train, [train[0]])["fits"]
    assert fits["iteration_wall_ms"] == {"status": "no_positive_fit"}
    assert fits["forward_cuda_ms"]["heldout"]["count"] == 1


def test_reconstruction_preserves_full_and_sliding_visibility_for_open_tail():
    from bdlm_serving.runtime.mixedq_gemma import build_plan

    row = dict(prefix=1047, q=(256,256), k=(1303,1559), canvas=(256,256),
               sliding=(1279,1535), offer=512)
    plan = build_plan(reconstruct([row], [range(1,1560)], 256, seed=12, max_rows=8192))
    work, _ = geometry(plan, [512], 256)
    assert [v[-1] for v in work["groups"]["full_attention"]] == [1303,1559]
    assert [v[-1] for v in work["groups"]["sliding_attention"]] == [1279,1535]
