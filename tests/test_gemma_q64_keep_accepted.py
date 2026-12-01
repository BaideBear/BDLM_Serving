from experiments.t2t.serving_slots.ordered_p.gemma_q64_keep_accepted import gate, passed, retain


class Flags:
    def __init__(self, values):
        self.values = values

    def __and__(self, other):
        return Flags([a and b for a,b in zip(self.values, other.values)])

    def __invert__(self):
        return Flags([not a for a in self.values])

    def logical_or_(self, other):
        self.values = [a or b for a,b in zip(self.values, other.values)]


def test_only_revocation_is_overridden():
    old = Flags([True, True, False, False])
    accepted = Flags([False, True, True, False])
    ids, proposal = [10, 11, 12, 13], [20, 21, 22, 23]
    result = retain(ids, old, accepted, proposal,
                    lambda match, x, y: [a if m else b for m,a,b in zip(match.values, x,y)])
    assert result == [10, 21, 22, 23]
    assert accepted.values == [True, True, True, False]


def test_gate_requires_real_ordinary_savings_no_loss_and_exposure():
    record = dict(overridden=1,
                  control=dict(F=3, N=6, decoder_Q=100, ordinary_F=2, ordinary_Q=80, correct=True),
                  factor=dict(F=2, N=6, decoder_Q=60, ordinary_F=1, ordinary_Q=40, correct=True))
    assert not passed(gate([record]))
    assert passed(gate([record, record]))
    lost = dict(record, factor=dict(record["factor"], correct=False))
    assert not passed(gate([record, lost]))
    closing_only = dict(record, factor=dict(record["factor"], ordinary_F=2, ordinary_Q=80))
    assert not passed(gate([closing_only, closing_only]))
