from bdlm_serving.methods.t2t.singleton_prefix import Policy


def test_one_native_admission_requires_opposite_stability_on_current_paid_rows():
    p = Policy(special=frozenset({0}))
    assert p.observe(3, [3, 6], [17, 4], [6]) is None
    assert p.observe(3, [3, 6], [17, 8], [6]) == dict(
        old=6, new=3, old_id=8, new_id=17, old_previous_id=4)
    assert p.observe(3, [3, 6], [17, 8], [6]) is None
    assert p.observe(3, [3, 6], [17, 0], [6]) is None
    assert p.observe(3, [3, 6], [17, 9], [3, 6]) is None
    assert p.observe(3, [6], [5], [6]) is None
    assert p.observe(3, [3, 6], [17, 1], [6]) is None
