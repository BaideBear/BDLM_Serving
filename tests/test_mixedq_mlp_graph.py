"""CPU contract checks for the piecewise Mixed-Q MLP graph wrapper."""

from types import SimpleNamespace

import torch

from bdlm_serving.runtime.mixedq_mlp_graph import (
    _MLPGraphWrapper,
    _is_sampled_decoder,
    _scalar_signature,
    _substitute_hidden,
)


def _forward_batch(sampled):
    layout = SimpleNamespace()
    if sampled:
        layout.sampled_logit_rows = torch.tensor([0, 2])
    return SimpleNamespace(
        bdlm_mixedq=layout,
        forward_mode=SimpleNamespace(is_dllm_extend=lambda: True),
    )


def test_mlp_graph_only_accepts_sampled_mixedq_decoders():
    assert _is_sampled_decoder(_forward_batch(True))
    assert not _is_sampled_decoder(_forward_batch(False))
    assert not _is_sampled_decoder(SimpleNamespace(bdlm_mixedq=None))


def test_mlp_graph_signature_rejects_dynamic_tensor_arguments():
    hidden = torch.zeros(4, 8)
    batch = _forward_batch(True)
    assert _scalar_signature(
        (hidden,), {"forward_batch": batch, "use_reduce_scatter": False}, True
    ) == (("kwarg", "use_reduce_scatter", False),)
    assert _scalar_signature(
        (hidden,), {"forward_batch": batch, "unexpected": torch.zeros(1)}, True
    ) is None


def test_mlp_graph_bucket_and_static_input_substitution():
    manager = SimpleNamespace(
        buckets=(4, 8, 12, 16),
        max_query_rows=16,
        disabled=False,
    )
    wrapper = _MLPGraphWrapper(manager, lambda *args, **kwargs: args[0])
    assert wrapper._bucket_for(1) == 4
    assert wrapper._bucket_for(8) == 8
    assert wrapper._bucket_for(13) == 16
    assert wrapper._bucket_for(17) is None

    hidden = torch.zeros(3, 8)
    static = torch.ones(8, 8)
    args, kwargs = _substitute_hidden((hidden, "tail"), {"flag": True}, static)
    assert args[0] is static and args[1] == "tail"
    assert kwargs == {"flag": True}
