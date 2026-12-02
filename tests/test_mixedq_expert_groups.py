from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from integrations.sglang.gemma_expert_groups import expert_groups, install_expert_groups


class _Experts(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.calls = []
        self.bias = nn.Parameter(torch.tensor(float(layer)))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        self.calls.append((hidden_states, top_k_index, top_k_weights))
        return hidden_states + top_k_index * top_k_weights + self.bias


def _model(count=30):
    layers = tuple(SimpleNamespace(experts=_Experts(i)) for i in range(count))
    return SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(layers=layers))), layers


def _inputs(rows, marker=0):
    x = torch.arange(2 * rows, dtype=torch.float32).reshape(rows, 2) + marker
    topk = (x.long() * 3 + 1) % 19
    weights = (x + 1) / 13
    return x, topk, weights


def test_request_major_slices_preserve_router_choices_and_output():
    model, layers = _model()
    install_expert_groups(model)
    installed = tuple(layer.experts.forward for layer in layers)
    install_expert_groups(model)
    assert installed == tuple(layer.experts.forward for layer in layers)
    inputs = _inputs(14)

    with expert_groups(model, ((2, 3), (4, 0), (1, 4))) as stats:
        for index, layer in enumerate(layers):
            experts = layer.experts
            result = experts(*inputs)
            torch.testing.assert_close(result, inputs[0] + inputs[1] * inputs[2] + index)
            assert [len(call[0]) for call in experts.calls] == [2, 3, 4, 1, 4]
            for j, (start, end) in enumerate(((0, 2), (2, 5), (5, 9), (9, 10), (10, 14))):
                call = experts.calls[j]
                assert len(call) == len(inputs)
                for arg, source in zip(call, inputs):
                    torch.testing.assert_close(arg, source[start:end])
    assert stats.group_qlens == (2, 3, 4, 1, 4)
    assert (stats.layer_calls, stats.mixed_layer_calls, stats.expert_group_calls) == (30, 30, 150)
    assert installed == tuple(layer.experts.forward for layer in layers)


def test_single_request_single_canvas_passes_original_tensors_through():
    model, layers = _model()
    install_expert_groups(model)
    inputs = _inputs(3)
    with expert_groups(model, ((3,),)) as stats:
        for layer in layers:
            experts = layer.experts
            experts(*inputs)
            (call,) = experts.calls
            assert len(call) == len(inputs)
            assert all(got is original for got, original in zip(call, inputs))
    assert (stats.layer_calls, stats.mixed_layer_calls, stats.expert_group_calls) == (30, 0, 30)


def test_overlapping_scopes_on_same_model_do_not_share_partitions():
    model, layers = _model()
    install_expert_groups(model)
    both_active = Barrier(3, timeout=5)

    def run(layout, marker):
        with expert_groups(model, layout) as stats:
            both_active.wait()
            for layer in layers:
                layer.experts(*_inputs(6, marker=marker))
            both_active.wait()
        return stats

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(run, ((2,), (4,)), 100)
        b = pool.submit(run, ((1, 3), (2,)), 200)
        both_active.wait()
        # Unscoped calls on the same model also keep native dispatch.
        for layer in layers:
            layer.experts(*_inputs(6, marker=300))
        both_active.wait()
        assert a.result().expert_group_calls == 60
        assert b.result().expert_group_calls == 90
    for layer in layers:
        sizes = {100: [], 200: [], 300: []}
        for x, _, _ in layer.experts.calls:
            sizes[int(x[0, 0]) // 100 * 100].append(len(x))
        assert sizes == {100: [2, 4], 200: [1, 3, 2], 300: [6]}


def test_geometry_and_layer_failures_leave_no_active_scope():
    model, layers = _model()
    install_expert_groups(model)
    inputs = _inputs(4)
    with pytest.raises(ValueError, match="packed 2-D"):
        with expert_groups(model, ((2,), (2,))):
            layers[0].experts(inputs[0], inputs[1][:-1], inputs[2])
    with pytest.raises(RuntimeError, match="in order"):
        with expert_groups(model, ((2,), (2,))):
            layers[1].experts(*inputs)
    with pytest.raises(RuntimeError, match="in order"):
        with expert_groups(model, ((2,), (2,))):
            layers[0].experts(*inputs)
            layers[0].experts(*inputs)
    with pytest.raises(RuntimeError, match="incomplete"):
        with expert_groups(model, ((2,), (2,))):
            layers[0].experts(*inputs)

    with pytest.raises(LookupError, match="native failure"):
        with expert_groups(model, ((2,), (2,))):
            raise LookupError("native failure")
    layer = layers[0].experts
    layer.calls.clear()
    layer(*inputs)
    assert [len(call[0]) for call in layer.calls] == [4]


@pytest.mark.parametrize("layout", [(), ((),), ((0, 2),), ((True,),), ((1, -1),), ((1, 2, 3),)])
def test_rejects_invalid_layout(layout):
    model, _ = _model()
    install_expert_groups(model)
    with pytest.raises(ValueError, match="lengths"):
        with expert_groups(model, layout):
            pytest.fail("invalid expert geometry was accepted")


def test_requires_installed_model_with_30_experts_layers():
    model, _ = _model(count=29)
    with pytest.raises(ValueError, match="30 distinct"):
        install_expert_groups(model)
    with pytest.raises(RuntimeError, match="install_expert_groups"):
        with expert_groups(model, ((4,),)):
            pytest.fail("expert scope was not installed")
