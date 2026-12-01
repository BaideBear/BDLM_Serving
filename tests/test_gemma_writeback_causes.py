from copy import deepcopy

import pytest

from tools.gemma_writeback_causes import tally


def event(*, phase, rows, before=(), after=(), sampled=(), admit=(), edit=(), revoke=(), changed=()):
    return dict(encoder_F=0, parts=[dict(ordinal=0, rows=rows, sampled=sampled, phase=phase,
                dirty_before=before, dirty_after=after, admitted=admit, edited=edit,
                revoked=revoke, input_changed=changed)])


def example():
    return [
        event(phase="sample", rows=[0, 1, 2], sampled=[0, 1, 2], admit=[0, 2], changed=[1], after=[0, 1, 2]),
        event(phase="drain", rows=[0, 1, 2], before=[0, 1, 2]),
        event(phase="sample", rows=[0, 1, 2], sampled=[0, 1, 2], edit=[0], revoke=[2], changed=[0, 1],
              after=[0, 1, 2]),
        event(phase="verify", rows=[0, 1, 2], before=[0, 1, 2]),
    ]


def test_mixed_drain_does_not_buy_a_whole_forward():
    result = tally(example())
    assert (result["paid_admit"], result["paid_edit"], result["paid_revoke"]) == (2, 1, 1)
    assert result["paid_cold_noise"] == result["paid_warm_noise"] == 1
    assert (result["drain_Q"], result["drain_noise_Q"], result["noise_only_drain_F"]) == (3, 1, 0)
    assert result["mixed_drain_F"] == result["drain_F"] == 1


@pytest.mark.parametrize("missing", ["edit", "terminal_payment", "dirty_before"])
def test_incomplete_transition_refused(missing):
    rows = deepcopy(example())
    if missing == "edit":
        rows[2]["parts"][0]["edited"] = []
    elif missing == "terminal_payment":
        rows.pop()
    else:
        rows[-1]["parts"][0]["dirty_before"] = [1, 2]
    with pytest.raises(ValueError):
        tally(rows)


@pytest.mark.parametrize("block,cap,hit", [(4, 3, 1), (3, 3, 0), (4, 4, 0)])
def test_one_tick_needs_a_full_drain_and_an_unprojected_row(block, cap, hit):
    es = example()
    for j, e in enumerate(es):
        p, = e["parts"]
        e.update(route=p["phase"], head_initialized_before=0 if j == 0 else 3,
                 head_mask_before=block - (0, 2, 2, 1)[j])
        p["prefix"] = []
    out = tally(es, offer=cap, block_size=block)
    assert out["one_tick_candidate_requests"] == out["one_tick_candidate_F"] == hit
    # No noise ID changed. A full pure payment is not enough by itself.
    es[0]["parts"][0].update(admitted=[0, 1, 2], input_changed=[])
    es[1]["head_mask_before"] = block - 3
    assert tally(es[:2], offer=cap, block_size=block)["one_tick_candidate_F"] == 0
