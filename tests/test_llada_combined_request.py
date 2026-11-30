import pytest

from experiments.t2t.serving_slots.ordered_p.llada_combined_request import CombinedRequest
from experiments.t2t.serving_slots.ordered_p.llada_fixed_eos import PaidEOSRequest
from experiments.t2t.serving_slots.ordered_p.llada_joint_factor import FactorRequest
from experiments.t2t.serving_slots.ordered_p.llada_open32 import Law


class Script:
    """Give the successor a writeback before the head has finished sampling."""
    def __init__(self, eos):
        self.eos = eos

    def project(self, rows, ids, keys, end):
        return dict(F=1, q=len(rows), visible_kv=end), None

    def sample(self, logits, rows, sampled, old, mask):
        edits = {}
        for r, token in zip(sampled, old):
            if token == mask:
                if r == 61 and not getattr(self, "held", False):
                    # Leave one unresolved head MASK on its first visit only.
                    self.held = True
                    continue
                edits[r] = 99 if r == self.eos else 1
            elif r == 65 and token == 1:
                edits[r] = 2
        return edits


def make(cls, offer, eos, **kwargs):
    return cls(Script(eos), [7] * 32, offer=offer, cap=64, law=Law(1, 8),
               mask_id=0, eos_ids=[99], **kwargs)


def finish(req):
    while not req.done:
        req.step()
    return req.report()


@pytest.mark.parametrize("offer", (4, 8, 16, 32))
def test_single_block_matches_paid_eos(offer):
    ref = finish(make(PaidEOSRequest, offer, 34))
    new = finish(make(CombinedRequest, offer, 34))
    assert ref == new and new["eos_settle_Q"] > 0


def test_joint_without_eos_matches_writeback_factor_and_repays():
    ref = finish(make(FactorRequest, 64, None, resample_writeback=True))
    new = finish(make(CombinedRequest, 64, None))
    for field in ("trace", "F", "Q", "output_ids"):
        assert new[field] == ref[field]
    changed = next(i for i, e in enumerate(new["trace"]) if (65, 1, 2) in e["updates"])
    assert 65 in new["trace"][changed]["dirty_paid"]
    assert 65 in new["trace"][changed + 1]["dirty_paid"]
    assert 65 not in new["trace"][changed + 1]["sampled"]


def test_joint_then_eos_settlement_on_both_blocks():
    new = finish(make(CombinedRequest, 64, 34))
    joint, pay = new["trace"]
    assert joint["q"] == 64 and joint["phase"] == "dense_joint"
    assert pay["phase"] == "paid_eos" and not pay["sampled"]
    assert pay["dirty_paid"] == joint["dirty_after"] and not pay["dirty_after"]
    assert 65 in pay["dirty_paid"] and new["output_ids"] == [1, 1, 99]
