from tools.response90_support import paired


def test_novelty_matches_questions_before_comparing_coarse_states():
    a = ("head_only", (False, 1, 4, 0), ())
    b = ("resident", (False, 1, 0, 2), (False, 4, 4, 0))
    c = ("head_only", (False, 2, 4, 0), ())
    other = ("parked", (True, 0, 3, 0), (True, 1, 0, 1))
    r = paired({0: {a: 1}, 1: {c: 7}, 2: {b: 1}},
               {0: {c: 2, b: 3}, 1: {c: 4}, 3: {other: 100}})
    assert r["matched_questions"] == 2
    full, head = r["full_state"], r["head_mask_only"]
    assert full["target_anchors"] == head["target_anchors"] == 9
    assert (full["shared_cells"], full["target_only_cells"]) == (1, 1)
    assert (full["unseen_in_same_question_reference"], full["unseen_in_any_paired_reference"]) == (5, 3)
    assert head["unseen_in_same_question_reference"] == 2 and head["unseen_in_any_paired_reference"] == 0
    assert full["questions_with_same_question_novelty"] == 1


def test_no_common_completed_question_means_no_denominator():
    result = paired({1: {}}, {2: {}})
    assert result["matched_questions"] == result["full_state"]["target_anchors"] == 0
