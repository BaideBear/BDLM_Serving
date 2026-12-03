from collections import Counter
from types import SimpleNamespace

import pytest

from tools.mixedq_decoder_grid import (
    GemmaFixture, LLaDAFixture, anchor_prefix_cohort, anchor_workload, dense_anchor_workload, fixture_options, geometry,
    match_seeds, plan_for, require_match,
    uniform_workload, workload,
)
from tools.mixedq_attention_path import LAYERS, geometry as path_geometry, matched_fixtures, visible_work


@pytest.mark.parametrize("layer", LAYERS)
def test_attention_path_matched_shapes_keep_exact_reads_and_work(layer):
    block, hq, hkv, dim, *_ = LAYERS[layer]
    for _, prefixes, shapes in matched_fixtures(layer, 2048):
        assert shapes["uniform"] != shapes["broad"] != shapes["skew"]
        assert len(set(prefixes)) > 1 or len(prefixes) == 8
        measurements = []
        for budgets in shapes.values():
            groups, reads, writes, _ = path_geometry(budgets, prefixes, block)
            assert len(set(writes)) == len(writes) == sum(groups)
            measurements.append((reads, visible_work(groups, reads, hq, hkv, dim)))
        assert measurements[0] == measurements[1] == measurements[2]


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


@pytest.mark.parametrize("width", (32, 256))
def test_plan_seed_lanes_distinguish_open_tail_work_and_cross_n(width):
    seeds = dict(workload(width, "seeds"))
    assert len(seeds) == 17
    for name, shapes in seeds.items():
        counts = {sum(qs) for qs in shapes.values()}
        assert len(counts) == 1
        if name.startswith("b1"):
            assert len({len(qs) for qs in shapes.values()}) == 1
        else:
            assert counts == {4*width}
    assert match_seeds(observations(width, seeds["b1-n8-x4"])) == {
        "uniform": "strict", "mixed_1": "strict", "mixed_2": "semantic_partial"}
    cross = observations(width, seeds["c1-s4b"])
    assert set(match_seeds(cross).values()) == {"cross_n"}
    assert {row[0]["n"] for row in cross.values()} == {2, 4, 8, 16, 32}


@pytest.mark.parametrize("width", (32, 256))
def test_anchor_cells_keep_real_q_and_isolate_extra_tail_reads(width):
    n = 29
    for q in (width//4, width//2, width):
        (_, shapes), = anchor_workload(width, [(n, q)])
        assert all(len(qs) == n and sum(qs) == q*n for qs in shapes.values())
        assert set(shapes["five_tiers"]) == {width//8, width//4, width//2, width, 2*width}
        matches = match_seeds(observations(width, shapes))
        assert matches.pop("five_tiers") == "semantic_partial"
        assert set(matches.values()) == {"strict"}
        if q == width:
            assert set(matches) == {"uniform"}


@pytest.mark.parametrize("width", (32, 256))
def test_trace_anchor_unequal_prefixes_preserve_work_in_every_head_layer_type(width):
    observations = {
        width//2: [dict(prefix=p, canvas=(width,), sliding=None, k=(p+width,)) for p in (64, 96, 128)],
        2*width: [dict(prefix=160, canvas=(width, width), sliding=None, k=(160+width, 160+2*width))],
    }
    count = 28
    cohort, details = anchor_prefix_cohort(observations, width, count, seed=42)
    assert details["matched_triple_support"] == 1
    assert cohort[:4] == [observations[2*width][0], *observations[width//2]]
    prefixes = [row["prefix"] for row in cohort]
    slots = []
    offset = 0
    for prefix in prefixes:
        stop = offset+prefix+2*width
        slots.append(range(offset, stop))
        offset = stop
    for _, shapes in anchor_workload(width, [(count, width//4), (count, width//2)], ragged=True):
        work = {kind: geometry(plan_for(qs, prefixes, slots, width), qs, width) for kind, qs in shapes.items()}
        assert match_seeds(work) == dict(uniform="strict", one_big="strict", broad="strict",
                                         five_tiers="semantic_partial")
        assert [i for i, q in enumerate(shapes["five_tiers"]) if q == 2*width] == [0]


@pytest.mark.parametrize("width", (32, 256))
def test_dense_anchors_produce_distinct_histograms_with_strict_unequal_prefix_reads(width):
    n, q = 56, width // 4
    observations = {
        q: [dict(prefix=p, canvas=(width,), sliding=None, k=(p + width,)) for p in (48, 67, 81)],
        2 * width: [dict(prefix=96, canvas=(width, width), sliding=None, k=(96 + width, 96 + 2 * width))],
    }
    cohort, _ = anchor_prefix_cohort(observations, width, n, seed=12, equal_prefix_groups=True)
    prefixes = [row["prefix"] for row in cohort]
    stride = max(prefixes) + 2 * width
    slots = [range(i * stride + 1, (i + 1) * stride + 1) for i in range(n)]
    assert len(set(prefixes)) == 3
    seen = set()
    for _, arms in dense_anchor_workload(width, [(n, q)], quota=48, seed=12):
        work = {kind: geometry(plan_for(qs, prefixes, slots, width), qs, width) for kind, qs in arms.items()}
        assert set(match_seeds(work).values()) == {"strict"}
        for kind, qs in arms.items():
            if kind != "uniform":
                seen.add(tuple(sorted(Counter(qs).items())))
            paid_by_prefix = Counter()
            for prefix, paid in zip(prefixes, qs):
                paid_by_prefix[prefix] += paid
            assert paid_by_prefix == {p: c * q for p, c in Counter(prefixes).items()}
    assert len(seen) == 48


def test_geometry_rejects_misassigned_query_rows_at_fixed_total():
    plan = plan_for((8, 16), (32, 32), (range(1, 65), range(65, 129)), 32)
    with pytest.raises(RuntimeError, match="per-request decoder rows"):
        geometry(plan, (16, 8), 32)


def test_gemma_snapshot_restores_invalidated_canvas_tags_with_kv():
    import torch

    plan = plan_for((32,), (512,), (range(1024),), 256)
    tags = {s: (rid, pos, 1) for s, rid, pos in
            zip(plan.writes.slots, plan.writes.request_ids, plan.writes.positions)}
    read = plan.groups[0].layer_reads[0]
    assert read.resident_slots
    tags.update((slot, ("grid-0", pos, 1))
                for slot, pos in zip(read.resident_slots, read.resident_positions))
    live = torch.full((1024,), -1.)
    fixture = SimpleNamespace(seed=(torch.arange(512, dtype=live.dtype),), canvas_seed=tags,
                              canvas_rows=512, prefixes=(512,), buffers=(live,),
                              model=SimpleNamespace(device="cpu"), bank=SimpleNamespace(_canvas={}))
    GemmaFixture.snapshot(fixture, plan)()
    assert fixture.bank._canvas == tags
    assert live[list(tags)].tolist() == [float(p-512) for _, p, _ in tags.values()]
    assert live[:512].eq(-1).all()


def test_llada_snapshot_restores_canvas_reads_from_other_shape_writes():
    import torch

    plan = plan_for((8,), (512,), (range(576),), 32)
    live = torch.full((576,), -1.)
    fixture = SimpleNamespace(seed=(torch.arange(64, dtype=live.dtype),), canvas_rows=64,
                              runner=SimpleNamespace(device="cpu"), buffers=(live,))
    LLaDAFixture.snapshot(fixture, plan)()
    assert len(plan.writes.slots) == 8
    assert live[512:544].tolist() == list(range(32))
    assert live[:512].eq(-1).all() and live[544:].eq(-1).all()
