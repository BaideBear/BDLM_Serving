from collections import Counter

import pytest

from tools.strong_parent_row_mix import ROLES, account


def test_distinguishes_owed_rows_from_clean_prefix_and_islands():
    counts = Counter()
    account(counts, set(range(14)), unsettled={10, 13}, debt={2, 13}, prompt={0},
            edits={1, 2, 8, 11})
    assert counts["Q"] == sum(counts[k] for k in ROLES) == 14
    assert (counts["debt"], counts["debt_T2T"]) == (2, 1)
    assert (counts["open_prefix"], counts["open_prefix_T2T"]) == (8, 2)
    assert counts["unresolved"] == 1
    assert (counts["open_island"], counts["open_island_T2T"]) == (2, 1)
    assert counts["prefix_edit_9_plus"] == counts["prefix_edit_1_2"] == 1
    assert counts["T2T"] == 4


def test_no_frontier_and_closing_are_not_optional_prefix():
    counts = Counter()
    account(counts, {2, 3}, unsettled=set(), debt=set(), prompt=set(), edits={2})
    account(counts, {2, 3}, unsettled=set(), debt={3}, prompt=set(), edits=set(), closing=True)
    assert (counts["settled"], counts["settled_T2T"], counts["closing_check"], counts["debt"]) == (2, 1, 1, 1)
    assert counts["open_prefix"] == 0
    with pytest.raises(ValueError, match="missing paid write"):
        account(counts, {2}, unsettled=set(), debt={3}, prompt=set(), edits=set())
