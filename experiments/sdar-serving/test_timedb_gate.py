from importlib import import_module
from types import SimpleNamespace

import pytest

from tools.mixedq_timedb_spread import Quote, TAIL, select_cases

case = import_module("experiments.sdar-serving.timedb_case")


def test_first_real_open_reuses_witness_before_next_forward(monkeypatch):
    steps = []
    gate = dict(head=32, num=4, den=5, complete=True, fired=True)
    s = SimpleNamespace(done=False, head=32, gate=gate,
                        menu=lambda: [4, 8, 16, 32] + ([64] if len(steps) == 2 else []))
    driver = SimpleNamespace(live=[SimpleNamespace(state=SimpleNamespace(controller=s))])
    monkeypatch.setattr(case.wave, "execute", lambda driver, offers: steps.append(offers))
    witness = case.first_open_anchor(driver, ValueError)
    assert witness == dict(preparation_steps=3, eligible_requests=[0], gate_evidence=[gate])
    assert steps == [[32], [32]]
    s.done = True
    with pytest.raises(ValueError, match="terminated"):
        case.first_open_anchor(driver, ValueError)


def test_only_register_reachable_joint_shapes():
    head = [Quote(q, q) for q in (4, 8, 16, 32)]
    tiers = [4, 8, 16, 32, 64]
    shapes, reachable = select_cases([head, head + [Quote(64, 64, TAIL)]],
                                     tiers, 128, 200, joint_only=True)
    assert reachable == {"joint": 4}
    assert {tuple(s["q_offers"]) for s in shapes} == {(q, 64) for q in tiers[:-1]}
    assert select_cases([head], tiers, 128, 200, joint_only=True) == ([], {})
