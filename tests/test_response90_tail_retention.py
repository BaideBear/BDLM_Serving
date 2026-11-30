from hashlib import sha256

import pytest

from experiments.t2t.serving_slots.response90.block_tape import BlockTape
from tools.response90_tail_retention import Gemma, LLaDA, missing_positions, offset_bands, score_positions
from tools.response90_empirical import summary


def test_match_requires_same_offset_and_final_eos_is_not_content():
    early = {0: (9, "tail"), 1: (9, "tail"), 2: (1, "tail"), 4: (9, "tail")}
    c = score_positions(early, [7, 9, 1], True)["all"]
    assert (c["same"], c["changed"], c["final_eos_same"], c["beyond_eos"]) == (1, 1, 1, 1)
    with pytest.raises(ValueError, match="outside cap"):
        score_positions(early, [7, 9, 1], False)


def test_llada_replays_full_output_and_keeps_first_not_last_successor_id():
    obj = LLaDA(dict(prompt_rows=31, mask_id=99, cap=3))
    def tick(h, width, updates):
        obj.observe(dict(mother=dict(physical_positions=[h], active_blocks_before=width, updates=updates)))
    tick(0, 2, [(31, 99, 3), (32, 99, 4), (33, 99, 1)])
    tick(32, 1, [(32, 4, 6)])
    footer = dict(tokens=3, gen_len=3, eos=True, output_sha256=sha256(str([3, 6, 1]).encode()).hexdigest())
    c = obj.finish(footer)["all"]
    assert (c["positions"], c["changed"], c["final_eos_same"]) == (2, 1, 1)
    with pytest.raises(ValueError, match="hash|differs"):
        obj.finish(dict(footer, output_sha256=""))


def test_gemma_joint_tick_that_promotes_tail_and_terminal_blind_tick():
    obj, tape = Gemma(dict(cap=1024, mask_id=0)), BlockTape(0)
    def frame(h, tail, accepted):
        state, packets = {"tail": None}, {}
        for role, start in (("head", h), ("tail", tail)):
            if start is None:
                continue
            flags = [start == 256 and i == 2 and accepted for i in range(256)]
            ids = [7 if v else 0 for v in flags]
            state[role] = dict(start=start, ordinal=start//256, M=256-sum(flags))
            packets[role] = tape.capture(start, ids, accepted=flags, role=role)
        obj.observe(dict(state=state, block_tape=packets))
    frame(0, 256, False)
    frame(256, None, True)
    frame(256, 512, True)
    ids = [8]*258+[7, 1]
    c = obj.finish(dict(output_ids=ids, output_ids_sha256=summary.gemma_audit.digest(ids),
                        eos_token_ids=[1], reason="eos"))
    assert c["promotion_frame"]["same"] == 1
    assert (obj.stats["joint_ticks"], obj.stats["joint_ticks_without_post_frame"]) == (2, 1)
    assert obj.stats["possible_unwitnessed_positions"] == 256
    assert obj.stats["possible_unwitnessed_before_stop"] == 0
    assert missing_positions(set(range(4)), {1: (3, "a")}, 2) == {
        "possible_unwitnessed_positions": 3, "possible_unwitnessed_before_stop": 1}


def test_band_uses_block_start_not_output_modulo_and_only_counts_valid_rows():
    # Unaligned prompt, repeated joint forwards, a clipped successor, and EOS at offset 7.
    rows = offset_bands(8, 14, {1: 3, 9: 1}, {1:(1,"x"), 7:(0,"x"), 8:(1,"x")},
                        {1, 4, 9}, [1]*9, True)
    assert [r["distinct"] for r in rows] == [4,4,3,2]
    assert [r["row_visits"] for r in rows] == [8,8,7,6]
    assert [r["same"] for r in rows] == [1,0,0,0]
    assert rows[3]["changed"] == rows[3]["final_eos_same"] == 1
    assert sum(r["unknown"] for r in rows) == 2  # Exclude already witnessed p=1.
    assert rows[1]["unknown_in_output"] == 1 and rows[0]["unknown_in_output"] == 0
    with pytest.raises(ValueError, match="outside live"):
        offset_bands(8, 10, {}, {1:(1,"x")}, set(), [0,1], False)
