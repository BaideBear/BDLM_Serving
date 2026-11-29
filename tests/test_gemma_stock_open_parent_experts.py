from types import SimpleNamespace as NS

import pytest
import torch

from experiments.t2t.serving_slots.ordered_p import gemma_stock_open_parent_experts as fix
from experiments.t2t.serving_slots.ordered_p import gemma_stock_open_parent_ops as ops


def test_split_preserves_all_rows_and_routes():
    calls = []
    def forward(x, idx, weights):
        calls.append((x.clone(), idx.clone(), weights.clone()))
        return x*weights + idx
    inputs = (torch.randn(5, 3), torch.arange(15).reshape(5, 3), torch.randn(5, 3))
    output = fix.split_experts(forward, 2, 5)(*inputs)
    assert [v[0].shape[0] for v in calls] == [2, 3]
    for i, full in enumerate(inputs):
        assert torch.equal(torch.cat([call[i] for call in calls]), full)
    assert torch.equal(output, inputs[0]*inputs[2] + inputs[1])
    with pytest.raises(ValueError, match="geometry"):
        fix.split_experts(forward, 2, 6)(*inputs)


def test_all_layers_restored_on_exception():
    class Expert(torch.nn.Module):
        def forward(self, x, idx, weights):
            return x
    layers = [NS(experts=Expert()) for _ in range(30)]
    req = NS(origin=42, ordinal=1, model=NS(model=NS(decoder=NS(layers=layers))))
    for bad in ((298, 299), (554, 298), (297, 554)):
        with pytest.raises(ValueError):
            with fix.mixed_experts(req, bad, 554):
                pass
    with pytest.raises(RuntimeError, match="stop"):
        with fix.mixed_experts(req, [298, 299, 555], 554) as stats:
            x = torch.ones(3, 3)
            layers[0].experts(x, x.long(), x)
            assert stats == dict(head_Q=2, tail_Q=1, mixed_layer_calls=1, expert_group_calls=2)
            raise RuntimeError("stop")
    assert all("forward" not in layer.experts.__dict__ for layer in layers)


def test_comparison_reconstructs_changed_slot_with_occupancy():
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]])
    a = {"experts.topk":ids, "up.in":torch.ones(3, 2, 4), "up.out":torch.ones(3, 2, 4)}
    b = {k:v.clone() for k,v in a.items()}
    b["experts.topk"][2,1] = 4
    b["up.out"][1,1,3] += .125
    d = ops.compare(a,b,2,[100,103,372])
    assert d["first_head"] == "up.out"
    assert d["changed_expert_slots"] == [dict(abs_row=103,slot=1,expert=4,head_routes=1,
                                               tail_routes_before=0,tail_routes_after=1)]
    with pytest.raises(ValueError, match="geometry"):
        ops.compare(a, dict(b, **{"up.out": b["up.out"][1:]}), 2, [100,103,372])
