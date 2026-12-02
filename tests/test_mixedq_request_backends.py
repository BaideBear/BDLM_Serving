from types import SimpleNamespace

import pytest
import torch

from tools import mixedq_gemma_operator_replay as gemma
from tools import mixedq_request_smoke as llada


def test_timing_only_keeps_matched_warm_cohorts(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    calls = []

    def arm(receipt, name, audit):
        calls.append((name, audit))
        receipt.update(prefill_waves=[], decoder_waves=[1], requests={"id": name})

    report = {}
    llada._compare_requests(SimpleNamespace(device="cpu"), arm, report, ("a", "b"), 2)
    assert calls[:2] == [("a", True), ("b", True)]
    assert [x["backend"] for x in report["timed_cohorts"]] == ["a", "b", "b", "a"]
    assert report["audit_comparison"] == dict(prefill_waves=True, decoder_waves=True, requests=False)

    def changed(receipt, name, audit):
        arm(receipt, name, audit)
        receipt["decoder_waves"] = [audit]

    with pytest.raises(RuntimeError, match="trajectory"):
        llada._compare_requests(SimpleNamespace(device="cpu"), changed, {}, ("a", "b"), 2)


@pytest.mark.parametrize("additive", [False, True])
def test_decoder_only_preserves_visibility_and_restores_dispatch(monkeypatch, additive):
    from experiments.t2t.serving_slots import gemma_wave_kv

    decoder = SimpleNamespace(layer_idx=0)
    encoder = torch.nn.Sequential(torch.nn.Identity())
    model = SimpleNamespace(model=SimpleNamespace(
        decoder=SimpleNamespace(layers=[SimpleNamespace(self_attn=decoder)]), encoder=encoder))
    native = lambda *a, **kw: "native"
    registry = {"sdpa": native}
    monkeypatch.setattr(gemma_wave_kv, "_attention_functions", lambda: registry)
    received = []

    def replay(name, q, k, v, mask, kw):
        received.append((k.flatten().tolist(), v.flatten().tolist()))
        return lambda: q[0].transpose(0, 1)

    monkeypatch.setattr(gemma, "replay_op", replay)
    q = torch.zeros(1, 1, 2, 1)
    k = torch.arange(3).reshape(1, 1, 3, 1)
    visible = torch.tensor([True, False, True]).expand(1, 1, 2, 3)
    mask = torch.where(visible, 0.0, float("-inf")) if additive else visible
    visits = []
    with pytest.raises(ValueError, match="Query-dependent"):
        with gemma.generate_decoder(model, "test", visits):
            assert registry["sdpa"](encoder[0], q, k, k, mask) == "native"
            registry["sdpa"](decoder, q, k, k + 5, mask)
            bad = mask.clone()
            bad[0, 0, 1, 0] = float("-inf") if additive else False
            registry["sdpa"](decoder, q, k, k, bad)
    assert visits == [0] and received == [([0, 2], [5, 7])]
    assert registry["sdpa"] is native
