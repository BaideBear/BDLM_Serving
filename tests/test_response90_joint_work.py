from copy import deepcopy

import pytest

from tools.response90_joint_work import block_arm, effects


def bill(q, m2t, t2t):
    return dict(decoder_f=1, decoder_q=q, encoder_q=0, encoder_f=0, m2t=m2t, t2t=t2t, dN=0)


def test_llada_absolute_rows_and_different_ids_at_equal_counts():
    def arm(rows, updates):
        return dict(actual_rows=rows, sampled_rows=rows, updates=updates)
    header = dict(mask_id=1000)
    state = dict(state=dict(head=96))
    a = {32: arm([97], [(97, 1000, 3)]),
         64: arm([97, 98, 128], [(97, 1000, 9), (98, 3, 7), (128, 1000, 4)])}
    b = {32: bill(1, 1, 0), 64: bill(3, 2, 1)}
    r = effects("llada21", header, state, a, b)
    assert r["head_net_equal"] == 1 and r["tail_net_positive"] == 1
    assert r["head_m2t_different_ids"] == 1 and r["head_m2t_changed_set"] == 0
    assert (r["two_b_head_q"], r["two_b_tail_q"], r["two_b_head_t2t"]) == (2, 1, 1)
    localized = effects("llada21", header, state, a, b, tail_offsets=True)
    assert localized["offset_0_m2t"] == 1 and localized["offset_3_m2t"] == 0
    a[64]["actual_rows"][2] = 160
    with pytest.raises(ValueError, match="outside measured block pair"):
        effects("llada21", header, state, a, b)


def test_gemma_local_geometry_revoke_and_unknown_ids():
    def arm(two):
        parts = [dict(ordinal=3, rows=[1, 5], sampled=[1, 5], admitted=[1], edited=[], revoked=[])]
        if two:
            parts[0]["revoked"] = [5]
            parts.append(dict(ordinal=4, rows=[1], sampled=[1], admitted=[1], edited=[], revoked=[]))
        event = dict(parts=parts, ordinal=3, positions=[930, 934]+([1186] if two else []))
        detail = dict(event=event, parts=[dict(p, sampled_ids_after=None if two else [3, 4]) for p in parts])
        return dict(events=[event], details=[detail])
    row = dict(state=dict(head=dict(start=929, ordinal=3)))
    arms = {256: arm(False), 512: arm(True)}
    bills = {256: bill(2, 1, 0), 512: bill(3, 2, 0)}
    r = effects("gemma", dict(mask_id=999), row, arms, bills)
    assert (r["head_m2t_common_positions"], r["head_m2t_compared_ids"]) == (1, 0)
    assert r["tail_net_positive_head_net_less"] == 1
    by_offset = effects("gemma", dict(mask_id=999), row, arms, bills, tail_offsets=True)
    assert by_offset["offset_0_sample"] == by_offset["offset_0_m2t"] == 1
    assert by_offset["offset_0_revoked"] == 0  # The revoked position belongs to the head.
    broken = deepcopy(arms[512])
    broken["events"][0]["positions"][-1] -= 1
    with pytest.raises(ValueError, match="local and absolute"):
        block_arm("gemma", 256, 929, row, broken, bills[512], 999)
