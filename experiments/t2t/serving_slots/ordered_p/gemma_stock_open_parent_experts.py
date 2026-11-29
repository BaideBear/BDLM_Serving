"""Separate head and successor expert dispatches in a single mixed Gemma D call."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


def split_experts(forward, h, n):
    """Only the packed token axis is split. Router decisions and weights stay native."""
    if not 0 < h < n:
        raise ValueError("expected a mixed geometry")

    def isolated(x, topk, weights):
        if not (x.ndim == topk.ndim == weights.ndim == 2 and x.shape[0] == topk.shape[0] == n
                and weights.shape == topk.shape):
            raise ValueError("expert geometry does not match physical decoder rows")
        return torch.cat((forward(x[:h], topk[:h], weights[:h]),
                          forward(x[h:], topk[h:], weights[h:])), 0)
    return isolated


@contextmanager
def mixed_experts(req, positions, tail_base):
    """Scope around the projection, never around a prefill/commit/single-block call."""
    base = req.origin + 256*req.ordinal
    pos = tuple(positions)
    h = sum(p < tail_base for p in pos)
    if (tail_base != base+256 or not 0 < h < len(pos) or pos != tuple(sorted(set(pos)))
            or pos[0] < base or pos[-1] >= tail_base+256):
        raise ValueError("nonconsecutive or unordered physical blocks")
    layers = req.model.model.decoder.layers
    if len(layers) != 30:
        raise ValueError("wrong Gemma decoder")
    stats = {"head_Q": h, "tail_Q": len(pos)-h, "mixed_layer_calls": 0, "expert_group_calls": 0}
    with ExitStack() as stack:
        for layer in layers:
            module = layer.experts
            split = split_experts(module.forward, h, len(pos))

            def counted(x, top_k_index, top_k_weights, split=split):
                result = split(x, top_k_index, top_k_weights)
                stats["mixed_layer_calls"] += 1
                stats["expert_group_calls"] += 2
                return result
            stack.enter_context(patch.object(module, "forward", counted))
        yield stats
