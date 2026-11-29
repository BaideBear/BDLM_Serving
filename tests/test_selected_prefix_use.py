import pytest

from experiments.t2t.serving_slots.ordered_p.selected_prefix_use import audit_step


def test_optional_refresh_is_not_the_same_as_edit():
    assert audit_step([1, 2, 3, 4], [1, 2, 3], [1, 2], [2, 3]) == {
        "prefix_Q": 2, "prefix_T2T": 1, "all_T2T": 2}
    assert audit_step([4], [], [], [])["prefix_Q"] == 0


@pytest.mark.parametrize("rows,sampled,prefix,edits", [
    ([0, 0], [0], [], []), ([0], [1], [], []), ([0], [], [0], []), ([0], [], [], [0]),
])
def test_rejects_inconsistent_row_roles(rows, sampled, prefix, edits):
    with pytest.raises(ValueError):
        audit_step(rows, sampled, prefix, edits)
