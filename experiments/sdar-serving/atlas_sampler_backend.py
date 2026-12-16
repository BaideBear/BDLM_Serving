"""Batch-one SDAR checkpoint projections; no model/kernel source modifications.

Reuses the existing SDAR sampling filters and SelectedResidentCache executor.
store_kv=True invokes the checkpoint's native cache.update on selected absolute
positions. Dirty/uninitialized unselected KV is masked AND neutralized.
"""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from bdlm_serving.methods.optimus.upstream import SelectedResidentCache
from bdlm_serving.runtime.batch import ModelFacade


PINNED = {
    "config.json": "41cd57f096e860c654353d7aa6f4e19285159879e30d0bb984c3434d803e2f74",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "configuration_sdar.py": "eb2830b7c5841c05ad4450b8b15a968703afc890e432e12f2b0f1eb1625720c6",
    "modeling_sdar.py": "1b274a20da0952ea3f2d07274669da8a94a70f6c3c1614366b4d8e5128c9eb7a",
    "model.safetensors.index.json": "3649bb967710edc0f995e3839a363a069482a1688216f87745248966751d0221",
}
# SDAR-30B-A3B-Chat-b32, revision c351bbc37d240aa6871f167e8f92d694281b0c22 (download-manifest.json).
PINNED_MOE = {
    "config.json": "101f148dce3a5958596500cd313553cba4ba764bbc338fc9a253f86d0582a363",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "configuration_sdar_moe.py": "cbac465692a40c9da202357a8bde7de2e4d7ee1293f57340dbbd37f5fc4f4d79",
    "modeling_sdar_moe.py": "2fc40b63c02ec2f71147e40691993e144260c3c7254cfb595d1da7d803fe6333",
    "model.safetensors.index.json": "fbc50d6960cd8c3fdc3ec70b9aabfbc4810454ab3f60cede1b6227deeda3047c",
}
REVISIONS = {"SDARForCausalLM": PINNED, "SDARMoeForCausalLM": PINNED_MOE}


def checkpoint_protocol(checkpoint):
    checkpoint = Path(checkpoint)
    cfg = json.loads((checkpoint / "config.json").read_text())
    arch = (cfg.get("architectures") or [None])[0]
    pinned = REVISIONS.get(arch)
    if not pinned:
        raise ValueError(f"unsupported SDAR architecture or unpinned checkpoint: {arch!r}")
    for name, expected in pinned.items():
        if sha256((checkpoint / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unsupported SDAR checkpoint revision: {name}")
    gen = json.loads((checkpoint / "generation_config.json").read_text())
    if (cfg.get("sliding_window") is not None
            or gen["eos_token_id"] != [151645, 151643]
            or (gen["do_sample"], gen["temperature"], gen["top_k"], gen["top_p"])
            != (True, .6, 20, .95)):
        raise ValueError("unsupported architecture, attention or sampling options")
    return dict(architectures=[arch], checkpoint_sha256=pinned, mask_id=151669, eos_ids=gen["eos_token_id"],
                threshold=.9, temperature=.6, top_k=20, top_p=.95,
                threshold_source="existing bdlm_serving/generation.py SDAR protocol; not generation_config.json",
                confidence="sampled token probability after temperature/top-k/top-p",
                acceptance="MASK & confidence > 0.9; best MASK fallback per active block",
                t2t=False)


class AtlasCache(SelectedResidentCache):
    def begin(self, rows, end, clean):
        self.selected = torch.tensor(rows, dtype=torch.long, device=self.device)
        self.visible_end = end
        self.blocked = self.selected.new_tensor(sorted(set(range(end)) - set(clean)))
        self.writes = []

    def update(self, key, value, layer_idx, cache_kwargs=None):
        q = self.selected.numel()
        if layer_idx != len(self.writes) or key.shape[-2] != q or value.shape[-2] != q:
            raise RuntimeError("unexpected layer order or widened SDAR cache write")
        if layer_idx == len(self.buffers):
            self.buffers.append(tuple(t.new_zeros(
                (*t.shape[:-2], self.capacity, t.shape[-1])) for t in (key, value)))
        self.writes.append(q)
        k, v = super().update(key, value, layer_idx, cache_kwargs)
        # Do not allow masked NaN/stale values into the attention kernel.
        return (k.index_fill(-2, self.blocked, 0), v.index_fill(-2, self.blocked, 0))

    def fork(self):
        other = type(self)(self.capacity)
        other.device = self.device
        other.buffers = [(k.clone(), v.clone()) for k, v in self.buffers]
        other.initialized = set(self.initialized)
        other.last_end, other.visible_end = self.last_end, self.visible_end
        return other


class SdarBackend:
    """Model shared; all mutable KV and sampler RNG owned by each fork."""
    def __init__(self, model, capacity, seed, *, strict_checkpoint=True):
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        self.layers = tuple(model.model.layers)
        if model.training or not self.layers or any(p.device != self.device for p in model.parameters()):
            raise ValueError("requires one eval model on one device")
        if strict_checkpoint:
            source = Path(inspect.getfile(type(model)))
            if (type(model).__name__ != "SDARForCausalLM"
                    or sha256(source.read_bytes()).hexdigest() != PINNED["modeling_sdar.py"]):
                raise ValueError("loaded SDAR model source does not match the real checkpoint")
            if self.device.type != "cuda":
                raise ValueError("real checkpoint uses CUDA FlashAttention/RMSNorm; CPU model execution unsupported")
        self.synthetic = not strict_checkpoint
        self.bank = AtlasCache(capacity)
        self.bank.device = self.device
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.calls = []

    def fork(self):
        other = object.__new__(type(self))
        other.model, other.device, other.layers = self.model, self.device, self.layers
        other.synthetic, other.bank = self.synthetic, self.bank.fork()
        other.generator = torch.Generator(device=self.device)
        other.generator.set_state(self.generator.get_state().clone())
        other.calls = []
        return other

    @torch.inference_mode()
    def project(self, rows, inputs, clean, end, phase):
        rows, clean = tuple(rows), set(clean)
        if (not rows or rows != tuple(sorted(set(rows))) or len(rows) != len(inputs)
                or not 0 <= rows[0] <= rows[-1] < end <= self.bank.capacity
                or not set(rows) <= clean <= self.bank.initialized | set(rows)
                or any(not 0 <= r < end for r in clean)):
            raise ValueError("invalid SDAR physical query/KV geometry")
        pos = torch.tensor([rows], dtype=torch.long, device=self.device)
        ids = torch.tensor([inputs], dtype=torch.long, device=self.device)
        cols = torch.arange(end, device=self.device)
        valid = torch.zeros(end, dtype=torch.bool, device=self.device)
        valid[list(sorted(clean))] = True
        visibility = ((pos[0, :, None] // 32 >= cols[None] // 32) & valid)[None, None]
        self.bank.begin(rows, end, clean)
        projected, lm_rows = [], []
        def query_hook(_module, args):
            if args[0].shape[:2] != (1, len(rows)):
                raise RuntimeError("SDAR query projection widened or batched")
            projected.append(int(args[0].shape[1]))
        def lm_hook(_module, args):
            lm_rows.append(int(args[0].shape[1]))
        with ExitStack() as stack:
            for layer in self.layers:
                stack.enter_context(layer.self_attn.q_proj.register_forward_pre_hook(query_hook))
            stack.enter_context(self.model.lm_head.register_forward_pre_hook(lm_hook))
            out = self.model(
                ids, position_ids=pos, cache_position=pos[0],
                attention_mask=visibility, past_key_values=self.bank,
                use_cache=True, store_kv=True, return_dict=True,
            )
        if (projected != [len(rows)] * len(self.layers)
                or self.bank.writes != projected or lm_rows != [len(rows)]
                or out.logits.shape[:2] != (1, len(rows))):
            raise RuntimeError("checkpoint did not execute exactly one native selected-row forward")
        self.bank.initialized.update(rows)
        bill = dict(F=1, Q=len(rows), phase=phase, rows=list(rows),
                    layer_query_rows=projected, layer_kv_writes=list(self.bank.writes),
                    lm_head_rows=lm_rows[0], visible_kv=end,
                    attention_route=("synthetic_cpu_sdpa" if self.synthetic else
                                     "flash_attn_func" if bool(visibility.all()) else "torch_sdpa_gqa"),
                    masked_kv=sorted(set(range(end)) - clean))
        self.calls.append(bill)
        return out.logits, bill

    def sample(self, logits):
        # This is the existing SDAR executor's exact 0.6/20/0.95 sampler,
        # including top-k boundary ties and sampled-token filtered confidence.
        return ModelFacade.sdar_sample(SimpleNamespace(generator=self.generator), logits)
