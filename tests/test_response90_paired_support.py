from tools.response90_support import joint, paired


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


def test_three_paths_are_compared_on_same_questions_and_only_joint_legal_cells():
    a = ("head_only", (False, 1, 0, 0), ())
    b = ("can_open", (False, 0, 1, 0), ())
    c = ("resident", (False, 0, 1, 0), (False, 4, 1, 0))
    d = ("parked", (False, 0, 1, 0), (False, 4, 1, 0))
    cases = dict(native={0: {a: 10}, 1: {a: 2}, 2: {c: 100}},
                 flow_w2={0: {c: 4, d: 7}, 1: {a: 3}, 2: {a: 5}},
                 uniform={0: {a: 5, b: 9}, 1: {b: 7}})
    report = joint(cases)
    assert report["matched_questions"] == 2
    all_cells, legal = report["all"], report["eligible_2b"]
    assert (all_cells["observed_cells"], all_cells["anchors"], all_cells["cells_from_one_question"]) == (4, 47, 2)
    assert (legal["observed_cells"], legal["anchors"], legal["questions_with_anchors"]) == (2, 20, 2)
    assert legal["leave_one_out"]["uniform"] == dict(cells_without_path=1, cells_unique_to_path=1,
        unique_anchors=16, unique_cells_from_one_question=0, questions_hitting_unique=2)
    assert all_cells["leave_one_out"]["flow_w2"]["unique_cells_from_one_question"] == 2
    cases["uniform"] = {}
    assert joint(cases)["all"]["observed_cells"] == 0
