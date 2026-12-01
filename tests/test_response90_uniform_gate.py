import pytest

from experiments.t2t.serving_slots.response90.llada_uniform_gate import certify
from experiments.t2t.serving_slots.response90.llada_joint_audit import uniform_gate_issues


def measured(den, seen, num, **extra):
    return dict(den=den, num=num, seen=seen, block_start=32, complete=seen == den,
                fired=(num >= .8 * max(den, 1)) if seen == den else None, **extra)


def test_all_masks_seen_in_sparse_context_can_reverse_spawn():
    g = certify(measured(1, 1, 1), range(32, 64), [63],
                lambda: measured(1, 1, 0, source="shadow", F=1, Q=32))
    assert g["fired"] is False and g["mother_fired"] is True
    assert (g["observation_F"], g["observation_Q"]) == (1, 32)


def test_full_clipped_head_or_empty_masks_need_no_reference():
    for gate, rows in [(measured(1, 1, 1), range(60, 64)), (measured(0, 0, 0), [62])]:
        g = certify(gate, range(60, 64), rows, lambda: pytest.fail("unexpected reference"))
        assert g["observation_F"] == g["observation_Q"] == 0


def test_unsampled_nonempty_mask_still_requires_reference():
    g = certify(measured(3, 0, 0), range(32, 64), [32],
                lambda: measured(3, 3, 3, source="shadow", F=1, Q=32))
    assert g["mother_fired"] is None and g["fired"] is True
    with pytest.raises(RuntimeError, match="matching dense"):
        certify(measured(3, 0, 0), range(32, 64), [32],
                lambda: measured(2, 2, 2, source="shadow", F=1, Q=32))


def test_audit_requires_pre_not_post_masks_and_catches_missing_offer():
    obs = measured(3, 3, 0)
    ref = lambda: measured(3, 3, 3, source="shadow", F=1, Q=32, wall_ms=20.)
    row = dict(gate=certify(obs, range(32, 64), [33, 34, 35], ref),
               state=dict(head=dict(start=32, M=0), succ_openable=True),
               mother=dict(selected_rows=[33, 34, 35]), menu=[4, 8, 16, 32, 64])
    assert not uniform_gate_issues(row, 27, 512, (32, 3))
    assert uniform_gate_issues(row, 27, 512, (32, 0))
    row["menu"].pop()
    assert uniform_gate_issues(row, 27, 512, (32, 3))
