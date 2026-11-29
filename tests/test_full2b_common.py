import pytest

from experiments.t2t.serving_slots.ordered_p import full2b_common as common


def test_parse_indices():
    assert common.parse_indices("0-2,5,7-8") == (0, 1, 2, 5, 7, 8)
    assert common.parse_indices("3") == (3,)
    with pytest.raises(ValueError):
        common.parse_indices("")
    with pytest.raises(ValueError):
        common.parse_indices("2-1")
    with pytest.raises(ValueError):
        common.parse_indices("90")


def test_dense_joint_rows_are_two_complete_canvases():
    assert common.dense_joint_rows(64, 64, 64 + 2048, 32) == tuple(range(64, 128))
    # A prompt ending at 5 leaves the first absolute 32-block short; the
    # successor is still complete.  The arm must not pad prompt rows.
    assert common.dense_joint_rows(0, 5, 5 + 2048, 32) == tuple(range(5, 64))
    assert common.dense_joint_rows(137, 137, 137 + 2048, 256) == tuple(range(137, 649))
    # A short final tail keeps every valid row and does not invent rows.
    assert common.dense_joint_rows(137, 137, 137 + 300, 256) == tuple(range(137, 437))


def test_dense_joint_rows_union_debt_and_terminal_head():
    rows = common.dense_joint_rows(64, 64, 64 + 2048, 32, dirty=[70, 130])
    assert set(rows) == set(range(64, 128)) | {70, 130}
    # end == split means the terminal/EOS barrier; no successor is admitted.
    assert common.dense_joint_rows(64, 64, 96, 32) == tuple(range(64, 96))


def test_block_visibility_truth_table():
    queries = [70, 71, 102, 103]
    keys = list(queries)
    mask = [[common.expected_visible(q, k, 32, 0) for k in keys] for q in queries]
    assert common.audit_bool_visibility(mask, queries, keys, 32, 0) == []
    bias = [[0.0 if v else -3.4e38 for v in row] for row in mask]
    assert common.audit_additive_visibility(bias, queries, keys, 32, 0) == []

    head_sees_tail = [list(r) for r in mask]
    head_sees_tail[0][2] = True
    bad = common.audit_bool_visibility(head_sees_tail, queries, keys, 32, 0)
    assert bad and bad[0]["query"] == 70 and bad[0]["key"] == 102
    biased = [list(r) for r in bias]
    biased[0][2] = 0.0
    bad = common.audit_additive_visibility(biased, queries, keys, 32, 0)
    assert bad and bad[0]["query"] == 70 and bad[0]["key"] == 102

    tail_blind = [list(r) for r in mask]
    tail_blind[2][0] = False
    bad = common.audit_bool_visibility(tail_blind, queries, keys, 32, 0)
    assert bad and bad[0]["query"] == 102 and bad[0]["key"] == 70


def test_gemma_blocks_are_origin_anchored():
    origin, block = 137, 256
    queries = [140, 300, 400, 500]
    keys = list(queries)
    mask = [[common.expected_visible(q, k, block, origin) for k in keys] for q in queries]
    assert common.audit_bool_visibility(mask, queries, keys, block, origin) == []
    # Absolute // 256 would merge these rows into one block and hide the error.
    absolute = [[common.expected_visible(q, k, block, 0) for k in keys] for q in queries]
    assert absolute != mask


def test_gate_evidence():
    full = common.gate_evidence(32, 32)
    assert full["quarter_would_block"] and full["open_defies_quarter_gate"]
    quarter = common.gate_evidence(8, 32)
    assert not quarter["quarter_would_block"]
    gemma = common.gate_evidence(256, 256)
    assert gemma["quarter_would_block"]


def test_gated_policy_reasons_are_explicit():
    assert common.gated_policy_reasons(route="sparse")
    assert common.gated_policy_reasons(route="flowblock_w2")
    assert common.gated_policy_reasons(top_gate="half")
    assert common.gated_policy_reasons(top_gate="quarter")
    assert common.gated_policy_reasons(spawn_threshold=0.8)
    assert common.gated_policy_reasons(policy={"flowblock_spawn_threshold": 0.8})
    assert common.gated_policy_reasons(policy={"top_gate": "half"})
    assert common.gated_policy_reasons(route="dense_joint", top_gate="eager") == []
    common.assert_not_gated_w2(route="dense_joint", top_gate="eager")
    with pytest.raises(ValueError):
        common.assert_not_gated_w2(top_gate="quarter")


def _llada_event(rows=None, has_next=True, head_masks=32):
    rows = list(range(64, 128)) if rows is None else list(rows)
    end = 128 if has_next else 96
    return dict(
        phase="dense_joint",
        rows=rows,
        full2b=dict(
            head_start=64, lo=64, split=96, end=end, has_next=has_next,
            head_masks=head_masks, head_width=32, dirty=[],
            expected_rows=list(range(64, end)), phase="dense_joint",
            rows=rows, sampled=rows, cap=64,
        ),
    )


def _gemma_event(rows=None, opened=1):
    rows = list(range(137, 649)) if rows is None else list(rows)
    return dict(
        route="dense_joint",
        ordinal=0,
        positions=rows,
        dirty_before_absolute=[],
        head_mask_before=256,
        opened=opened,
    )


def test_llada_event_audit():
    event = _llada_event()
    row = common.audit_llada_event(event, 64, 64 + 2048)
    assert row["ok"] and row["two_full_blocks"]
    assert row["gate"]["open_defies_quarter_gate"]

    row = common.audit_llada_event(_llada_event(rows=range(64, 96)), 64, 64 + 2048)
    assert not row["ok"]
    assert any(v["kind"] == "tail_not_full" for v in row["violations"])

    row = common.audit_llada_event(
        _llada_event(rows=range(64, 96), has_next=False), 64, 64 + 2048
    )
    assert row["ok"] and not row["dual"]

    # An EOS in the head discards a fresh tail, but a parked successor's
    # outstanding writes are still paid as debt and are not a new admission.
    event = _llada_event(rows=[*range(64, 96), 100, 101], has_next=False)
    event["full2b"].update(
        dirty=[100, 101],
        expected_rows=sorted([*range(64, 96), 100, 101]),
    )
    row = common.audit_llada_event(event, 64, 64 + 2048)
    assert row["ok"] and not row["dual"]
    assert row["terminal_tail_debt"] == [100, 101]

    row = common.audit_llada_event(dict(_llada_event(), phase="build_sample"),
                                   64, 64 + 2048)
    assert not row["ok"] and row["kind"] == "gated_route"


def test_gemma_event_audit():
    row = common.audit_gemma_event(_gemma_event(), 137, 137 + 2048)
    assert row["ok"] and row["two_full_blocks"] and row["tail_opened"]
    assert row["gate"]["open_defies_quarter_gate"]

    row = common.audit_gemma_event(_gemma_event(rows=range(137, 393)), 137, 137 + 2048)
    assert not row["ok"]
    row = common.audit_gemma_event(_gemma_event(opened=2), 137, 137 + 2048)
    assert not row["ok"]
    row = common.audit_gemma_event(
        dict(_gemma_event(), route="flowblock_w2"), 137, 137 + 2048
    )
    assert not row["ok"] and row["kind"] == "gated_route"


def test_aggregate_requires_dual_when_asked():
    ok = common.aggregate("llada21", [_llada_event()], 64, 64 + 2048, require_dual=True)
    assert ok["ok"] and ok["dual_events"] == 1 and ok["full_ab_events"] == 1
    bad = common.aggregate(
        "llada21", [_llada_event(rows=range(64, 96))], 64, 64 + 2048, require_dual=True
    )
    assert not bad["ok"]
    empty = common.aggregate("llada21", [], 64, 64 + 2048, require_dual=True)
    assert not empty["ok"]
