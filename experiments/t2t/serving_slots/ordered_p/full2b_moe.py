"""Physical-block MoE isolation for the formal full2b projection path.

This deliberately imports and uses the validated
``ordered_p.llada_open32_cuda._isolated_experts`` wrapper.  A forward whose
positions span more than one physical block calls each MoE layer once per
block instead of one mixed-expert GEMM.  Single-block forwards and a fresh
prefill (empty KV bank) are left byte-identical to the parent.
"""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from unittest.mock import patch


@contextmanager
def moe_physical_isolation(model, block: int = 32):
    from experiments.t2t.serving_slots.ordered_p.llada_open32_cuda import _isolated_experts

    state = {"sizes": None, "split_calls": 0}

    def capture(_, args, kwargs):
        cache = kwargs.get("past_key_values")
        initialized = getattr(cache, "initialized", None)
        pos = kwargs.get("position_ids")
        if not initialized or pos is None:
            state["sizes"] = None
            return
        rows = [int(v) for v in pos[0].tolist()]
        state["sizes"] = [
            sum(1 for _ in group) for _, group in groupby(rows, key=lambda p: p // block)
        ]

    handles = [model.register_forward_pre_hook(capture, with_kwargs=True)]
    original = []
    for layer in model.model.layers:
        mlp = layer.mlp
        if not hasattr(mlp, "moe_infer"):
            continue
        base = mlp.forward

        def forward(x, base=base):
            sizes = state["sizes"]
            if not sizes or len(sizes) == 1 or sum(sizes) != x.shape[1]:
                return base(x)
            state["split_calls"] += 1
            return _isolated_experts(base, sizes)(x)

        patcher = patch.object(mlp, "forward", forward)
        patcher.start()
        original.append(patcher)

    here = Path(__file__).resolve()
    wrapper = Path(__file__).with_name("llada_open32_cuda.py")
    meta = dict(
        enabled=True,
        wrapper="ordered_p.llada_open32_cuda._isolated_experts",
        block=int(block),
        source=str(wrapper),
        source_sha256=sha256(wrapper.read_bytes()).hexdigest(),
        driver=str(here),
        driver_sha256=sha256(here.read_bytes()).hexdigest(),
        split_calls=0,
    )
    try:
        yield meta
    finally:
        for patcher in original:
            patcher.stop()
        for handle in handles:
            handle.remove()
        meta["split_calls"] = state["split_calls"]
