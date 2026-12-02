import pytest

from tools.mixedq_cost_fit import fit_segments, predict_segments
from tools.mixedq_decoder_grid import geometry, reconstruct


def test_piecewise_fit_is_continuous_and_does_not_extrapolate():
    xs = list(range(4, 104, 4))
    expected = [5 + q/10 + max(0, q-44)/2 for q in xs]
    model = fit_segments(xs, expected)
    assert model["breakpoints"] == [44]
    assert [predict_segments(model, q) for q in xs] == pytest.approx(expected)
    assert predict_segments(model, 3) is None
    assert predict_segments(model, 101) is None


def test_reconstruction_preserves_full_and_sliding_visibility_for_open_tail():
    from bdlm_serving.runtime.mixedq_gemma import build_plan

    row = dict(prefix=1047, q=(256,256), k=(1303,1559), canvas=(256,256),
               sliding=(1279,1535), offer=512)
    plan = build_plan(reconstruct([row], [range(1,1560)], 256, seed=12, max_rows=8192))
    work, _ = geometry(plan, [512], 256)
    assert [v[-1] for v in work["groups"]["full_attention"]] == [1303,1559]
    assert [v[-1] for v in work["groups"]["sliding_attention"]] == [1279,1535]
