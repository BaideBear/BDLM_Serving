import pytest

from experiments.t2t.serving_slots.ordered_p.llada_open32 import B, Law
from experiments.t2t.serving_slots.ordered_p.llada_v5_b32 import (
    RequestB, account, pair_gate, parent_gate,
)


class Fake:
    def __init__(self, head_start, eos=False, boundary_only=False):
        self.head_start = head_start
        self.eos = eos
        self.boundary_only = boundary_only
        self.sampled_heads = 0

    def project(self, rows, ids, keys, end):
        q = len(rows)
        assert set(rows) <= keys
        return dict(F=1, q=q, visible_kv=end, lm_head_q=q, layer_physical_q=[q]*20,
                    layer_kv_writes=[q]*20, expert_extra_calls=0), None

    def sample(self, logits, rows, sampled, old_ids, mask):
        writes = {i: 3 for i, t in zip(sampled, old_ids) if t == mask}
        if sampled[0] == self.head_start:
            self.sampled_heads += 1
            if self.sampled_heads == 1 and not self.boundary_only:
                writes = {i: t for i, t in writes.items() if i < self.head_start+24}
            if self.sampled_heads == 2 and self.eos:
                writes[self.head_start+31] = 9
        return writes


def run_b(arm, origin=32, cap=96, **cfg):
    req = RequestB(Fake(origin, **cfg), [2]*origin, cap=cap, arm=arm, law=Law(1, 8),
                   mask_id=0, eos_ids=[9])
    for _ in range(100):
        if req.done:
            return account(req.report(), origin, cap, 0, arm)
        req.step()
    raise AssertionError("fixture did not complete")


@pytest.mark.parametrize("origin,width", [(32, 32), (35, 29)])
def test_dense_single_span_and_independent_sampled_tail(origin, width):
    s, l = (run_b(a, origin=origin) for a in ("S", "L"))
    assert pair_gate(s, l)
    assert l["trace"][0]["head_dense"] and l["trace"][0]["q"] == width
    assert not l["trace"][0]["prefix"]
    op = l["trace"][1]
    assert op["open"]["kind"] == "tail" and op["q"] == B
    assert op["sampled"] == op["rows"] and op["updates"]
    assert set(op["masked_kv"]) == set(l["trace"][0]["dirty_after"])
    assert l["trace"][2]["head_rows"] == s["trace"][1]["head_rows"]
    assert 64 in l["promoted"]


def test_boundary_label_does_not_change_physical_work():
    s, l = (run_b(a, boundary_only=True) for a in ("S", "L"))
    assert not pair_gate(s, l) and l["boundary_OPEN_F"] == 2
    assert (s["F"], s["Q"]) == (l["F"], l["Q"])


def test_eos_discards_paid_tail_and_ragged_successor_cannot_open():
    l = run_b("L", eos=True)
    assert l["early_OPEN_F"] == 1 and l["discarded"] == [64]
    assert l["discarded_tail_Q"] == B and not l["promoted"]
    assert not l["trace"][-1]["tail_rows"]
    l = run_b("L", cap=63)
    assert l["OPEN_F"] == 0


def test_parent_gate_compares_only_optional_prefix_without_weakening_parity():
    row = dict(rows=[32, 33], sampled=[32, 33], prefix=[], dirty_before=[],
               dirty_paid=[], dirty_after=[33], layer_physical_q=[2]*20,
               updates=[(33, 0, 3)], retired=[], visible_kv=34, head_start=32,
               masked_kv=[], head_dense=True)
    actual = dict(row, prefix=[32], written_absolute=[33],
                  proposals=[(3, 3, .95), (0, 3, .95)], retired_blocks=[])
    plan = dict(optional_prefix=[], paid_dirty=[], full=True, opened_now=False, tail_start=None)
    same = dict(output_ids=[3], correct=True, N=1, F=1, Q=2, prefill_Q=32, failure=None)
    parent = dict(same, trace=[actual], ordinary=[plan])
    s = dict(same, trace=[row])
    parent_gate(parent, s, 32)
    with pytest.raises(RuntimeError, match="rows"):
        parent_gate(parent, dict(s, trace=[dict(row, rows=[32])]), 32)
    with pytest.raises(RuntimeError, match="ordinary row roles"):
        parent_gate(dict(parent, ordinary=[dict(plan, optional_prefix=[32])]), s, 32)
