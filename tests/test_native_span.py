from bdlm_serving.methods.t2t.native_span import inside_native_span, NativeSpanLedger


def test_current_native_edge_not_first_hole_or_previous_edge():
    assert inside_native_span((8, 10), (8, 9, 10), (False, True, False)) == (8,)
    assert inside_native_span((8,), (8,), (False,)) == ()


def test_censored_vote_retained_but_missing_tick_expires():
    ledger = NativeSpanLedger(.5)
    def vote(tick, accept, block=1):
        return ledger.observe(block=block, tick=tick, positions=[9, 7, 8], native=accept,
                              proposals=[10, 11, 12], probabilities=[.8, .7, .9], excluded_ids=set())
    assert vote(0, [False, True, False]) == ()
    assert vote(1, [False, True, False]) == ()
    assert vote(2, [True, True, False]) == (8,)
    assert vote(4, [True, True, False]) == ()
    assert vote(5, [True, True, False], 2) == ()
