from tools.response90_budget_choice import Arm, State, choose, evaluate, guard_cells, train, violation


def arm(n, q, head=0, tail=0, f=1, encq=None):
    return Arm(n, f, q, head, tail, 0, encq)


def test_same_instantaneous_rate_can_hide_tail_progress_or_extra_call():
    hi = arm(0, 64, tail=3)
    assert violation(arm(0, 32), hi)
    assert violation(arm(2, 32, tail=3, f=2), arm(1, 64, tail=3))
    assert not violation(arm(0, 32, tail=3), hi)
    assert choose({4: (1, 8), 8: (1, 6), 16:(0, 1)}) == 8


def test_leave_question_and_every_sibling_out_before_selecting():
    # Training on question 1 alone predicts a tie; even one of question 0's paths
    # in training would expose its large rate difference and defeat this test.
    def row(i, small):
        return State(i, i == 0, "can_open", "rolling", {4:small, 8:arm(1, 8, tail=3)})
    s = [row(0, arm(0, 4)), row(0, arm(0, 4)), row(1, arm(1, 4))]
    assert train(s)(0, ("can_open","rolling"), 8) == (4, 8, 1)
    table = {(r["cohort"], r["cap"], r["method"]):r for r in evaluate(s)}
    cheap = table["original30", 8, "state"]
    guard = table["original30", 8, "guard"]
    assert cheap["lower_rate"] == cheap["lower_tail"] == cheap["downshift"] == 2
    assert guard["any_violation"] == guard["downshift"] == 0
    assert guard["mean_encoder_q"] is None and guard["mean_decoder_q"] == 8


def test_no_unsupported_cell_and_no_illegal_grant_or_unpaired_baseline():
    low = {4:arm(0, 4), 8:arm(0, 8)}
    wide = dict(low)
    wide[16] = arm(0, 16)
    s = [State(i, True, "resident", "tail", wide) for i in (0, 1)]
    s += [State(0, True, "head_only", "rolling", low)]
    table = {(r["cap"], r["method"]):r for r in evaluate(s) if r["cohort"] == "full90"}
    assert table[16, "guard"]["states"] == table[16, "guard"]["eligible_states"] == 2
    assert table[8, "state"]["states"] == 2 and table[8, "state"]["eligible_states"] == 3
    assert table[16, "oracle"]["same_rate_less_q"] == 2
    cells = list(guard_cells(s))
    r, = [r for r in cells if r["cohort"] == "full90" and r["cap"] == 16]
    assert (r["mode"], r["states"], r["selected"], r["violations"]) == ("resident", 2, 4, 0)
