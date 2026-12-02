from types import SimpleNamespace

import pytest

from tools.mixedq_decoder_grid import (
    GemmaFixture, LLaDAFixture, fixture_options, geometry, plan_for, require_match, uniform_workload, workload,
)


def observations(width, shapes):
    prefix = 512
    slab = prefix + 2*width
    return {key: geometry(plan_for(qs, (prefix,) * len(qs), [
        range(i*slab, (i+1)*slab) for i in range(len(qs))
    ], width), qs, width) for key, qs in shapes.items()}


@pytest.mark.parametrize("width", (32, 256))
def test_strict_match_holds_for_broad_and_skewed_q(width):
    shapes = dict(workload(width, "short"))["n4"]
    rows = observations(width, shapes)
    assert require_match(rows) == "strict"
    assert {value[0]["S"] for value in rows.values()} == {width*2}


@pytest.mark.parametrize("width", (32, 256))
def test_cross_n_keeps_visible_work_and_dual_has_extra_kv(width):
    cases = dict(workload(width, "near"))
    cross_rows = observations(width, cases["cross_n"])
    assert require_match(cross_rows, cross_n=True) == "cross_n"
    assert len({tuple(w["unique_slots"] for w in row["work"].values()) for row, _ in cross_rows.values()}) == 4
    wide = observations(width, {"mixed_2b": (width//8, width//4, width//2, width, 2*width)})
    assert require_match(wide) == "unmatched"
    for parts in wide["mixed_2b"][0]["groups"].values():
        assert parts[-1][1:] == ("tail", width, 512+2*width)


@pytest.mark.parametrize(("width", "fixture"), ((32, LLaDAFixture), (256, GemmaFixture)))
def test_uniform_capacity_without_canvas_snapshot_requires_full_projection(width, fixture):
    bare_fixture = SimpleNamespace(seed=None)
    for q in (width//8, width, 2*width):
        args = SimpleNamespace(uniform_q=[q])
        options = fixture_options(args, width)
        batch = dict(uniform_workload([q], [2]))[f"uniform-q{q}-n2"]["uniform"]
        slab = 512 + options["canvas_rows"]
        plan = plan_for(batch, (512, 512), (range(slab), range(slab, 2*slab)), width)
        assert options["capture_kv"] == (q < width)
        if options["capture_kv"]:
            with pytest.raises(RuntimeError, match="reads resident writable canvas"):
                fixture.snapshot(bare_fixture, plan)
        else:
            fixture.snapshot(bare_fixture, plan)()
