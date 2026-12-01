import pytest

from tools.llada_frontier_threshold import SIX, f32, panel, votes
from tools.frontier_threshold_bill import baseline, compact, frontier, run, verify_seal


def test_lost_pipeline_exit_does_not_allow_unregistered_content(tmp_path):
    folder = tmp_path / "A1"
    folder.mkdir()
    (folder/"registration.json").write_text("{}")
    (folder/"content-replay.json").write_text('{"ok": true}')
    with pytest.raises(ValueError, match="identified Q4"):
        verify_seal(folder/"progress.ndjson", b"not the original bytes", content_only=True)


def test_midpoint_does_not_accept_a_different_offer_or_partial_shards(tmp_path):
    with pytest.raises(ValueError, match="Q16"):
        run(4, [], tmp_path, range(90), 90, cutoff=.85)
    with pytest.raises(ValueError, match="all independently"):
        run(16, [], tmp_path, range(90), 90, cutoff=.85)


def test_confirm84_no_overlap():
    rest = sorted(set(range(90))-set(SIX))
    shards = [panel(dict(board=f"A800:{i}", wave="confirm84", offer=4, indices=rest[j::2]))
              for j,i in enumerate((1,3))]
    assert sorted([*SIX,*shards[0],*shards[1]]) == list(range(90))
    with pytest.raises(ValueError, match="panel"):
        panel(dict(board="A800:1", wave="confirm84", offer=4, indices=rest[1::2]))


def test_strict_fp32_cutoff_and_fallback_order():
    # One row rounds exactly to .8f and must not gain a direct admission.
    xs = [0.81, 0.85, f32(.8)]
    e = dict(sampled=[6,2,3], proposals=[[9,11,x,True,False] for x in xs],
             admitted=[6,2], edited=[], revoked=[], written_absolute=[2,6])
    assert set(votes(e,"treatment",9)["admitted"]) == {2,6}
    stock = dict(e, admitted=[2], written_absolute=[2])
    assert votes(stock,"control",9)["fallback"] == [2]
    tie = dict(stock, proposals=[[9,11,.7,True,False] for _ in xs], admitted=[6], written_absolute=[6])
    assert votes(tie,"treatment",9)["fallback"] == [6]


def test_midpoint_shards_partition_the_complement_and_fix_the_factor():
    rest = sorted(set(range(90)) - set(SIX))
    got = []
    for j, board in enumerate(["A800:0", "A800:1", "A800:3"]):
        cfg = dict(board=board, wave="midpoint84", offer=16, indices=rest[j::3],
                   arms={"control": .9, "treatment": .85})
        got.extend(panel(cfg))
        with pytest.raises(ValueError, match="confirmation"):
            panel(dict(cfg, arms={"control": .9, "treatment": .8}))
    assert len(got) == len(set(got)) == 84
    assert sorted([*got,*SIX]) == list(range(90))


def test_q8_midpoint_pairs_do_not_repeat_the_pilot():
    rest = sorted(set(range(90)) - set(SIX))
    group = []
    for offset, board in enumerate(("A800:1","A800:3")):
        cfg = dict(offer=8,board=board,arms={"control":.9,"treatment":.85},
                   wave="q8-midpoint84",indices=rest[offset::2])
        group.extend(panel(cfg))
        with pytest.raises(ValueError):
            panel(dict(cfg, offer=16))
    assert sorted([*group, *SIX]) == list(range(90))


def test_role_bill_separates_projection_opportunity_and_edit():
    step = dict(rows=[5, 6, 7, 8], dirty=[5], cold=[6], mask=[7], prefix=[8],
                sampled=[6, 7, 8], proposals=[[99, 11], [99, 12], [20, 21]],
                q=4, layer_physical_q=[4]*20, edited=[8], revoked=[])
    row = dict(N=2, F=1, Q=4, correct=True, q=4, trace=[step])
    b = frontier(row, 99)
    assert (b["mandatory"], b["cold_MASK"], b["warm_MASK"], b["clean_prefix"]) == (1, 1, 1, 1)
    assert (b["eligible_resolved_dirty"], b["eligible_resolved"], b["edited_nonmask"]) == (0, 1, 1)
    assert compact([b])["pooled_TE"] == .5
    with pytest.raises(ValueError, match="destination"):
        frontier(dict(row, trace=[dict(step, edited=[], revoked=[8])]), 99)
    with pytest.raises(ValueError, match="duplicate"):
        frontier(dict(row, trace=[dict(step, dirty=[5, 5])]), 99)


def test_ibs_excludes_prompt_and_checks_the_physical_bill():
    event = dict(phase="optimus", absolute_positions=[0, 1, 2], selected_masked=[False, False, True],
                 edited_positions=[1], edited=1, dirty_before=[1], physical_forwards=1)
    row = dict(prompt_ids=[7], output_tokens=1, calls=[dict(physical_rows=3)], events=[event],
               generation_forwards=1, generation_query_rows=3, t2t_edits=1)
    b = baseline(row, 4)
    assert (b["eligible_resolved"], b["changed_on_dirty"], b["Q"]) == (1, 1, 3)
    with pytest.raises(ValueError, match="eligibility"):
        baseline(dict(row, events=[dict(event, edited_positions=[0])]), 4)
