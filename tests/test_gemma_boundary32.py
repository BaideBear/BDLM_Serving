from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p import gemma_boundary32 as d


def commit(**updates):
    return dict(dict(ordinal=0, tick=42, encoded=True, encoder_F=1,
                     encoder_Q=256, route="verify"), **updates)


def test_requires_real_encoded_commit_and_consumes_once():
    auth = d.Boundary()
    assert not auth.take(0, 0)
    auth.observe(commit(), ready=True, ordinal=1, complete=False)
    assert auth.take(1, 43) and not auth.take(1, 43)
    auth.observe(commit(encoded=False, encoder_F=0, encoder_Q=0, verified_eos_end=7),
                 ready=False, ordinal=1, complete=True)
    assert not auth.take(2, 44)


@pytest.mark.parametrize("event,ready,ordinal,complete", [
    (commit(encoder_Q=32), True, 1, False),
    (commit(route="sparse"), True, 1, False),
    (commit(), False, 1, True),
    (commit(), True, 2, False),
])
def test_rejects_noncontinuing_or_invalid_commit(event, ready, ordinal, complete):
    with pytest.raises(RuntimeError, match="verified encoder commit"):
        d.Boundary().observe(event, ready=ready, ordinal=ordinal, complete=complete)


def test_rejects_stale_grant_or_replaced_tick():
    auth = d.Boundary()
    auth.observe(commit(), ready=True, ordinal=1, complete=False)
    with pytest.raises(RuntimeError, match="stale"):
        auth.take(1, 44)
    with pytest.raises(RuntimeError, match="not consumed"):
        auth.observe(commit(encoded=False), ready=True, ordinal=1, complete=False)


@pytest.mark.parametrize("change", ["pos", "sample", "prefix", "cold", "offer", "route"])
def test_exact_open_geometry_required(change):
    rows = d.boundary_rows(79, 2)
    args = dict(expected=rows, pos=rows, sample=set(rows), prefix=(), cold=rows,
                offer=32, route="sparse")
    d.require_plan(**args)
    args[change] = {"pos": rows[::-1], "sample": set(rows[1:]), "prefix": rows[:1],
                    "cold": rows[1:], "offer": 64, "route": "open32"}[change]
    with pytest.raises(RuntimeError, match="differs from OPEN32"):
        d.require_plan(**args)


def test_archive_tape_does_not_count_initial_or_terminal_call():
    pos = list(d.boundary_rows(1, 1))
    step = dict(tick=1, ordinal=1, head_initialized_before=0, head_mask_before=256, offer=32,
                dirty_before_absolute=[], opened=None, promoted=None, decoder_F=1, decoder_Q=32,
                q=32, encoded=False, encoder_F=0, encoder_Q=0, route="sparse", positions=pos,
                sampled_absolute=pos, parts=[dict(ordinal=1, age_before=0, age_after=1,
                dirty_before=[], phase="sample", rows=list(range(32)), sampled=list(range(32)),
                prefix=[])])
    tape = dict(encoder=[[[99], [0]], [[1]*256, list(range(1,257))]],
                steps=[commit(tick=0), step, dict(encoded=False)], positions=[[], pos, []])
    assert d.trace_boundaries(tape) == [1]
    bad = deepcopy(tape)
    bad["steps"][1]["parts"][0]["age_before"] = 1
    with pytest.raises(RuntimeError, match="archived boundary geometry"):
        d.trace_boundaries(bad)
    assert d.trace_boundaries(dict(encoder=[[[99], [0]]], steps=[dict(encoded=False)])) == []
