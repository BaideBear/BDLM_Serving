import pytest
import torch

from experiments.t2t.serving_slots.response90.gemma_close_control import B, DraftTap, common_close


def test_tap_requires_one_current_full_head_and_carries_no_scores():
    tap = DraftTap(lambda _draft, _scores: False)
    ids = torch.zeros(1, B, dtype=torch.long)
    with pytest.raises(ValueError):
        tap(ids[:, :-1], None)
    assert tap(ids, None) is False
    ids.fill_(1)
    assert not tap.current.any()
    with pytest.raises(ValueError):
        tap(ids, None)


def test_matched_first_closure():
    info = {"draft_delivery_sha": "abc", "post_canvas_sha": "state"}
    a = dict(initial="a", steps=[dict(close=info, q=B, delivery_sha=None)])
    b = dict(initial="a", steps=[dict(close=dict(info), q=B, delivery_sha="abc")])
    assert common_close(a, b) == 0
    b["steps"][0]["close"]["post_canvas_sha"] = "wrong"
    with pytest.raises(RuntimeError):
        common_close(a, b)
