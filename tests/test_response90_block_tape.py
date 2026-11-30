import random

import pytest

from experiments.t2t.serving_slots.response90.block_tape import BlockTape, BlockReplay


@pytest.mark.parametrize("width", [32, 256])
def test_all_token_and_flag_transitions(width):
    rng = random.Random(111)
    tape, reader = BlockTape(170031), BlockReplay(170031)
    all_positions = (1 << width) - 1
    ids = [170031] * width
    for step in range(75):
        if step:
            for _ in range(step % 14):
                ids[rng.randrange(width)] = rng.choice([0, 1, 2, 170031, 262144, rng.randrange(300000)])
        dirty = [rng.random() < .1 for _ in ids]
        known = [True] * width if step % 3 else None
        packet = tape.capture(128, ids, accepted=known, dirty=dirty, initialized=[False]*width)
        start, back, flags = reader.read(packet)
        assert start == 128 and back == tuple(ids)
        assert flags == (all_positions if known is not None else None,
                         sum(1 << i for i, b in enumerate(dirty) if b), None, 0)
    p = tape.capture(128, ids, accepted=known, dirty=dirty, initialized=[False]*width)
    assert p == "="
    assert reader.read(p)[1] == tuple(ids)


def test_roles_promotion_partial_block_and_missing_baseline():
    source, replay = BlockTape(9), BlockReplay(9)
    events = [("head", 32, [3, 5, 9]), ("tail", 35, [9]*4),
              ("head", 32, [9, 5, 9]), ("tail", 35, [7, 0, 9, 9]),
              ("head", 35, [7, 0, 9, 9]), ("head", 39, [1])]
    for role, start, ids in events:
        frame = source.capture(start, ids, role=role)
        assert replay.read(frame, role)[:2] == (start, tuple(ids))
    with pytest.raises(ValueError):
        BlockReplay(9).read("=")
    with pytest.raises(ValueError):
        source.capture(35, [1, 5], dirty=[1])


def test_features_use_real_acceptance_and_follow_promoted_tail():
    from tools.response90_state_features import stream_features

    t = BlockTape(9)
    def frame(start, ids, accepted, role):
        return t.capture(start, ids, accepted=accepted, eligible=[True]*len(ids), role=role)
    rows = [dict(kind="header", mask_id=9, path="flow_w2", cap=1024),
            dict(kind="decision", index=0, block_tape={
                "head": frame(0, [7, 8], [True, True], "head"),
                "tail": frame(2, [1, 8], [False, True], "tail")}),
            dict(kind="decision", index=1, block_tape={
                "head": frame(2, [1, 4], [False, True], "head")})]
    a, b = list(stream_features(rows))
    assert a["blocks"]["tail"]["resolved_prefix"] == 0
    assert b["blocks"]["head"]["n_unresolved"] == 1
    assert b["blocks"]["head"]["resolved_ids_changed_since_previous"] == 1
    assert b["blocks"]["head"]["kv_dirty"] is None
