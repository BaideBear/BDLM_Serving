"""Candidate-batched projection adapter for the Q-response scan.

Several budgets at one decision share the pre-decision KV bank. This adapter
runs their projections as one model call:

  * one batch row per candidate, query rows padded to the widest candidate;
  * per-candidate cache copies, key length padded and masked;
  * MoE expert groups split per candidate with the candidate's exact row count,
    so each expert GEMM keeps the isolated forward's shape.

Padding rows are queries only. They are never scattered into any candidate's
KV and their logits are discarded. The function returns logits for real rows
plus the physical bill of the single call, so `compare()` can check equality
against the isolated per-candidate forwards.
"""
from contextlib import ExitStack
from itertools import groupby
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def _per_candidate_experts(original, groups, lanes, qpad):
    """Exact-shape MoE groups: one call per (lane, physical block) segment."""
    def forward(x):
        if x.shape[:2] != (lanes, qpad):
            raise RuntimeError(f"packed expert geometry {tuple(x.shape)} != {(lanes, qpad)}")
        hidden_parts, router_parts = [], []
        for i, off, n in groups:
            h, routers = original(x[i:i + 1, off:off + n].contiguous())
            hidden_parts.append((i, off, n, h))
            router_parts.append((i, off, n, routers))
        hidden = x.new_zeros(x.shape)
        for i, off, n, h in hidden_parts:
            hidden[i:i + 1, off:off + n] = h
        routers = tuple(x.new_zeros((lanes, qpad, r.shape[-1]))
                        for r in router_parts[0][3])
        for i, off, n, parts in router_parts:
            for dst, src in zip(routers, parts):
                dst[i:i + 1, off:off + n] = src
        return hidden, routers
    return forward


class PackedBank(DynamicCache):
    """Per-candidate absolute caches behind one padded batch view."""

    def __init__(self, banks, qsets, kmax):
        super().__init__()
        self.banks, self.qsets, self.kmax = banks, qsets, kmax
        self.selected = True          # patched forward takes the selected-cache path
        self.visible_end = kmax
        self.writes = []

    def get_seq_length(self, layer_idx=0):
        return self.kmax

    def update(self, key, value, layer_idx, cache_kwargs=None):
        ks, vs = [], []
        for i, bank in enumerate(self.banks):
            n = len(self.qsets[i])
            k, v = bank.update(key[i:i + 1, :, :n], value[i:i + 1, :, :n], layer_idx)
            pad = self.kmax - k.shape[-2]
            ks.append(F.pad(k, (0, 0, 0, pad)))
            vs.append(F.pad(v, (0, 0, 0, pad)))
        self.writes.append([len(q) for q in self.qsets])
        return torch.cat(ks), torch.cat(vs)


def packed_logits(model, candidates, pad_to=0):
    """One model call over all candidates; returns per-candidate real-row logits."""
    k = len(candidates)
    qpad = max(pad_to, max(len(c["rows"]) for c in candidates))
    kmax = max(c["end"] for c in candidates)
    dev = model.get_input_embeddings().weight.device
    ids = torch.zeros((k, qpad), dtype=torch.long, device=dev)
    pos = torch.zeros((k, qpad), dtype=torch.long, device=dev)
    mask = torch.zeros((k, 1, qpad, kmax), dtype=torch.bool, device=dev)
    for i, c in enumerate(candidates):
        n = len(c["rows"])
        rows = torch.tensor(c["rows"], device=dev)
        ids[i, :n] = torch.tensor([c["ids"][r] for r in c["rows"]], device=dev)
        pos[i, :n] = rows
        legal = torch.zeros(kmax, dtype=torch.bool, device=dev)
        legal[list(c["clean"])] = True
        row_block = (rows // 32)[:, None]
        col_block = (torch.arange(kmax, device=dev) // 32)[None, :]
        mask[i, 0, :n] = legal[None, :] & (col_block <= row_block)
    # per (lane, physical block) expert groups, in row order
    groups = []
    for i, c in enumerate(candidates):
        off = 0
        for _, chunk in groupby(c["rows"], key=lambda r: r // 32):
            n = len(list(chunk))
            groups.append((i, off, n))
            off += n
    banks = [c["bank"] for c in candidates]
    sizes = [len(c["rows"]) for c in candidates]
    bill = dict(qpad=qpad, kmax=kmax, candidates=k, useful_rows=sum(sizes),
                physical_rows=k * qpad, expert_groups=sum(sizes), groups=len(groups))
    with ExitStack() as stack:
        for layer in model.model.layers:
            mlp = layer.mlp
            if hasattr(mlp, "moe_infer"):
                stack.enter_context(patch.object(
                    mlp, "forward", _per_candidate_experts(mlp.forward, groups, k, qpad)))
        embeds = model.get_input_embeddings()(ids)
        cache = PackedBank(banks, [c["rows"] for c in candidates], kmax)
        out = model(inputs_embeds=embeds, position_ids=pos, attention_mask=mask,
                    past_key_values=cache,
                    use_cache=True, output_attentions=True)
    if (cache.writes != [sizes] * len(model.model.layers)
            or tuple(out.logits.shape[:2]) != (k, qpad)):
        raise RuntimeError("packed layer writes/logit geometry differ from plan")
    bill["layers"] = len(cache.writes)
    logits = [out.logits[i:i + 1, :len(c["rows"])] for i, c in enumerate(candidates)]
    return logits, bill
