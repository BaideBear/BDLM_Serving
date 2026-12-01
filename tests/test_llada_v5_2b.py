from copy import deepcopy
import json

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_open32 import Law, Request
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import FixedRequest, audit, digest
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b_seal import emitted_case

MASK, EOS = 0, 99


class Fake:
    def __init__(self, eos=None):
        self.eos = eos

    def project(self, rows, ids, keys, end):
        q = len(rows)
        return dict(F=1, q=q, visible_kv=end, lm_head_q=q, layer_physical_q=[q]*20,
                    layer_kv_writes=[q]*20, expert_extra_calls=19*(rows[0]//32 != rows[-1]//32)), None

    def sample(self, logits, rows, sampled, old, mask):
        return {r: EOS if r == self.eos else 8 for r, t in zip(sampled, old) if t == mask}


def new(origin, cap, *, offer=64, eos=None):
    return FixedRequest(Fake(eos), [7]*origin, cap=cap, law=Law(1, 8),
                        mask_id=MASK, eos_ids=[EOS], offer=offer)


def complete(req):
    while not req.done:
        req.step()
    row = dict(req.report(), failure=None)
    audit(row, req.origin, req.end-req.origin, MASK, EOS, offer=req.q)
    return row


def test_joint_from_first_round_even_when_every_row_is_mask():
    r = new(37, 91)
    first = r.step()
    assert first["rows"] == first["sampled"] == list(range(37, 96))
    assert first["head_rows"] == list(range(37, 64))
    assert first["tail_rows"] == list(range(64, 96))
    second = r.step()
    assert second["rows"] == second["dirty_paid"] == first["rows"] and not second["sampled"]
    assert second["promoted"] == [64] and second["retired"] == [32, 64]
    row = complete(r)
    assert row["output_ids"] == [8]*91 and row["early_resident"] == [64]
    assert row["joint_F"] == 2 and row["OPEN_F"] == 0


def test_eos_veto_does_not_resample_or_retrieve_parked_dirty_tail():
    r = new(32, 96, eos=35)
    e = r.step()
    assert e["q"] == 64 and e["sampled"] == e["rows"]
    e = r.step()
    assert e["phase"] == "ordinary"
    assert e["rows"] == e["dirty_paid"] == list(range(32,64)) and not e["sampled"]
    assert e["visible_kv"] == 64 and e["discarded_debt"] == list(range(64,96))
    row = complete(r)
    assert row["output_ids"] == [8]*3+[EOS]
    assert row["discarded_tail_Q"] == row["tail_Q"] == 32 and row["Q"] == 96


def test_a_block_without_masks_is_not_sampled_through_the_other_block():
    class SlowTail(Fake):
        def sample(self, logits, rows, sampled, old, mask):
            head, tail = [(p, t) for p,t in zip(sampled, old) if p < 64], [
                (p,t) for p,t in zip(sampled, old) if p >= 64 and t == mask]
            return {p: 8 for p, t in head+tail[:1] if t == mask}

    r = new(32,64)
    r.backend = SlowTail()
    r.step()
    e = r.step()
    assert e["q"] == 64 and e["sampled"] == e["tail_rows"]
    assert e["retired"] == [32] and e["promoted"] == [64]
    assert complete(r)["joint_F"] == 2


@pytest.mark.parametrize("q", [4, 8, 16])
def test_small_degenerate_matches_frozen_controller(q):
    for origin, cap in ((32, 32), (37, 11)):
        before = Request(Fake(), [7]*origin, cap=cap, q=q, law=Law(1,8),
                         arm="S", mask_id=MASK, eos_ids=[EOS])
        after = new(origin, cap, offer=q)
        while not before.done:
            assert before.step() == after.step()
            assert before.ids == after.ids and before.dirty == after.dirty
        assert after.done and before.tokens == complete(after)["output_ids"]


def test_q64_ragged_tail_stays_single_and_replay_rejects_tampering():
    row = complete(new(41, 48))
    assert not row["joint_F"]
    assert complete(new(41, 48, offer=32))["output_ids"] == row["output_ids"]
    for key, value in (("sampled", []), ("lm_head_q", 64), ("visible_kv", 89)):
        broken = deepcopy(row)
        broken["trace"][0][key] = value
        with pytest.raises(RuntimeError):
            audit(broken, 41, 48, MASK, EOS)


def test_case_digest_recovers_integer_order_after_wire_round_trip():
    row = complete(new(32, 128))
    received = json.loads(json.dumps(row))
    assert digest(row) != digest(received)
    assert digest(row) == digest(emitted_case(received))
