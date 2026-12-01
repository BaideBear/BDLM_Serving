import pytest

from experiments.t2t.serving_slots.ordered_p.llada_fixed_eos import PaidEOSRequest
from experiments.t2t.serving_slots.ordered_p.llada_open32 import Law
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import FixedRequest


class Scripted:
    def __init__(self, eos_row, skip_first=False):
        self.eos_row, self.skip_first = eos_row, skip_first
        self.samples = []

    def project(self, rows, ids, keys, end):
        return dict(F=1, q=len(rows), visible_kv=end), None

    def sample(self, logits, rows, sampled, old, mask):
        self.samples.append(sampled)
        return {r: 99 if r == self.eos_row else 12 for r,t in zip(sampled, old)
                if t == mask and not (self.skip_first and len(self.samples) == 1 and r == 33)}


def start(cls, q, eos_row, **kw):
    return cls(Scripted(eos_row, **kw), [99]*32, offer=q, cap=64, law=Law(1,8),
               mask_id=0, eos_ids=[99])


@pytest.mark.parametrize("q",[4,8,16,32,64])
def test_settlement_does_not_sample_and_pays_also_beyond_eos(q):
    req = start(PaidEOSRequest, q, 34)
    req.step()
    assert req.eos_signal_F == 1 and req.eos_stop == 35 and not req.done
    debt = sorted(req.dirty)
    n_samples = len(req.backend.samples)
    while not req.done:
        e = req.step()
        assert e["rows"] == e["dirty_paid"] and not e["updates"] and not e["sampled"]
    result = req.report()
    assert len(req.backend.samples) == n_samples
    assert req.dirty == set() and result["output_ids"] == [12,12,99]
    assert result["eos_settle_Q"] == len(debt) and 35 in debt
    assert result["eos_settle_F"] == (len(debt)+q-1)//q
    assert req.records[0]["rows"] == start(FixedRequest, q, 34).step()["rows"]


def test_signal_waits_for_gap_before_eos():
    req = start(PaidEOSRequest, 4, 34, skip_first=True)
    req.step()
    assert req.eos_stop is None and not req.done
    while not req.done:
        req.step()
    assert req.report()["eos_signal_F"] > 1 and req.tokens == [12,12,99]


def test_no_eos_same_trajectory_as_fixed_parent():
    base, new = (start(cls, 8, None) for cls in (FixedRequest, PaidEOSRequest))
    while not base.done:
        assert new.step() == base.step()
    report = new.report()
    assert report["eos_signal_F"] is None and report["eos_settle_F"] == 0
    assert new.tokens == base.tokens
