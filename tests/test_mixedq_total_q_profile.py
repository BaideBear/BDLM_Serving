from hashlib import sha256
import json

import pytest

from tools.mixedq_cost_fit import fit_segments, predict_segments, summarize_profile
from tools.mixedq_decoder_grid import cross_concurrency_profiles, geometry, observed_profiles, reconstruct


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


def test_exact_replay_uses_whole_waves_from_a_sealed_untimed_trace(tmp_path):
    small = dict(rid="small", q=32, offer=32,
                 parts=[dict(kind="head", q=32, k=296, prefix=40, sliding_k=296)])
    dual = dict(rid="dual", q=512, offer=512,
                parts=[dict(kind="head", q=256, k=324, prefix=68, sliding_k=324),
                       dict(kind="tail", q=256, k=580, prefix=68, sliding_k=580)])
    trace = tmp_path / "gemma.jsonl"
    rows = [dict(kind="decoder", turn=3, groups=[small, dual]),
            dict(kind="prefill", turn=4),
            dict(kind="decoder", turn=5, groups=[small])]
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    trace.write_bytes(raw)
    trace.with_suffix(".json").write_text(json.dumps(dict(
        status="pass", family="gemma", trace_sha256=sha256(raw).hexdigest(), stats={"waves": 2},
    )))

    waves, source = observed_profiles(trace, 256, turns=[5, 3])
    assert [[s["rid"] for s in wave] for wave in waves] == [["small"], ["small", "dual"]]
    assert waves[1][1]["q"] == (256, 256)
    assert waves[1][1]["k"] == (324, 580)
    assert source["selected_turns"] == [5, 3]
    with pytest.raises(ValueError, match="no decoder turns"):
        observed_profiles(trace, 256, turns=[4])
    with pytest.raises(ValueError, match="distinct"):
        observed_profiles(trace, 256, turns=[3, 3])
    with pytest.raises(ValueError, match="timed"):
        observed_profiles(trace, 256)


def test_cross_concurrency_keeps_qk_work_and_varies_the_number_of_resident_keys():
    heads = [dict(prefix=p, q=(64,), offer=64, k=(p+256,), canvas=(256,), sliding=(p+256,))
             for p in (34, 47, 61, 124, 203, 368)]
    batches, motif = cross_concurrency_profiles({64: heads}, 256, [(8, 128), (16, 64)], 8192)
    assert len(set(motif)) == 4
    assert [sum(s["q"][0] for s in batch) for batch in batches] == [1024, 1024]
    pair_counts = [sum(s["q"][0]*s["k"][0] for s in batch) for batch in batches]
    assert pair_counts[0] == pair_counts[1]
    assert sum(s["k"][0] for s in batches[1]) == 2*sum(s["k"][0] for s in batches[0])
