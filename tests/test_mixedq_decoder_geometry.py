import pytest

from tools.mixedq_decoder_grid import geometry, plan_for, require_match, workload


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
