from experiments.t2t.serving_slots.response90.gemma_switch_policy import ARMS, cell_key, grant, quotes
from tools.gemma_switch_folds import build


def test_close_plans_and_grant_cap():
    key = cell_key(128, 256, "head_only", "no_masks", "action", "partial_eos:full_verify")
    p, r = quotes({key: [12.0, 8]}, mode="head_only", m=0, u=0, warm=0, dirty=0,
                  cursor=0, rebuild=False)
    info = dict(offset=3, seen_close=0, used=False, missing=0, plans=p, delta=r[-1][0])
    assert r[-1] == [12.0, "action", 8]
    assert [grant(a, **info) for a in ARMS] == [128, 128, 128, 256]
    for a in ARMS:
        assert grant(a, **dict(info, offset=0)) == grant(a, **dict(info, used=True)) == 128
    assert grant("blind_second", **dict(info, offset=1)) == 256
    assert grant("delayed_close", **dict(info, seen_close=1)) == 256
    assert grant("curve_close", **dict(info, delta=None)) == 128
    p, _ = quotes({}, mode="head_only", m=0, u=0, warm=0, dirty=0, cursor=128, rebuild=False)
    assert grant("curve_close", **dict(info, plans=p)) == 128


def test_fold_never_learns_from_the_held_question_across_paths():
    cell = (128, 256, "head_only", "no_masks")
    x = [(i, path, cell, "zero", "key", None, float(i == 0), True)
         for i in range(90) for path in ("uniform", "native", "flow_w2")]
    folds = build(x)["folds"]
    k = cell_key(*cell, "action", "key")
    assert folds["0"][k] == [0, 89]
    assert folds["1"][k] == [1/89, 89]
