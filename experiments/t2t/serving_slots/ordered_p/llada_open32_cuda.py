"""Real batch-one CUDA projections for the OPEN32 controller."""
from contextlib import ExitStack
from itertools import groupby
from unittest.mock import patch

import torch

from bdlm_serving.methods.optimus.upstream import SelectedResidentCache
from .llada_open32 import B

LAYERS = 20


def _isolated_experts(original, sizes):
    # The checkpoint groups tokens by expert before its BF16 matmuls; even a
    # masked future token can change an expert's GEMM shape for the head.
    def forward(x):
        if x.shape[:2] != (1, sum(sizes)):
            raise RuntimeError("Unsupported expert grouping geometry")
        parts = [original(chunk) for chunk in x.split(sizes, dim=1)]
        hidden = torch.cat([p[0] for p in parts], dim=1)
        routers = tuple(torch.cat(group, dim=1) for group in zip(*(p[1] for p in parts), strict=True))
        return hidden, routers
    return forward


class _Bank(SelectedResidentCache):
    """Absolute scatter; blocked slots are neutralized in the returned K/V view."""

    def begin(self, selected, end, blocked):
        self.selected, self.visible_end, self.blocked = selected, end, blocked
        self.writes = []

    def update(self, key, value, layer_idx, cache_kwargs=None):
        q = self.selected.numel()
        if (layer_idx != len(self.writes) or not key.is_cuda or not value.is_cuda
                or key.shape[-2] != q or value.shape[-2] != q):
            raise RuntimeError("Missing, widened, non-CUDA or out-of-order KV writes")
        self.writes.append(q)
        if layer_idx == len(self.buffers):
            self.buffers.append(tuple(x.new_zeros((*x.shape[:-2], self.capacity, x.shape[-1]))
                                      for x in (key, value)))
        k, v = super().update(key, value, layer_idx, cache_kwargs)
        if self.blocked.numel():
            # An additive bias alone need not prevent uninitialized/NaN values
            # contaminating some attention kernels. Do not pass stale values.
            k = k.index_fill(-2, self.blocked, 0)
            v = v.index_fill(-2, self.blocked, 0)
        return k, v


class CudaBackend:
    def __init__(self, model, capacity):
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        self.layers = tuple(layer.attention for layer in model.model.layers)
        if (self.device.type != "cuda" or model.training or len(self.layers) != LAYERS
                or any(t.device != self.device for t in model.parameters())):
            raise ValueError("Requires the raw eval 20-layer LLaDA 2.1 model on one CUDA device")
        self.bank = _Bank(capacity)

    @torch.inference_mode()
    def project(self, rows, inputs, clean, end):
        q = len(rows)
        if (not q or len(inputs) != q or rows != tuple(sorted(set(rows)))
                or not 0 <= rows[0] <= rows[-1] < end <= self.bank.capacity
                or not set(rows) <= clean <= self.bank.initialized | set(rows)
                or any(not 0 <= p < end for p in clean)):
            raise RuntimeError("Invalid physical query/visible KV geometry")
        pos = torch.tensor([rows], dtype=torch.long, device=self.device)
        ids = torch.tensor([inputs], dtype=torch.long, device=self.device)
        cols = torch.arange(end, device=self.device)
        blocked = pos.new_tensor(sorted(set(range(end)) - clean))
        legal = cols.new_ones(end, dtype=torch.bool).index_fill_(0, blocked, False)
        visibility = ((pos[0, :, None] // B >= cols[None] // B) & legal)[None, None]
        self.bank.begin(pos[0], end, blocked)
        physical, attention, logits_width = [], [], []
        sizes = [sum(1 for _ in rs) for _, rs in groupby(rows, key=lambda p: p // B)]
        # Keep the sealed ordinary single-block and initial prompt routes unchanged.
        split_experts = len(sizes) > 1 and bool(self.bank.initialized)
        split_layers = 0

        def width(t):
            if t.ndim != 3 or t.shape[:2] != (1, q) or t.device != self.device:
                raise RuntimeError(f"Unexpected CUDA query tensor {t.shape} on {t.device}")
            return t.shape[1]

        def check_attention(_, _args, kwargs, layer):
            bias = kwargs["attention_mask"]
            if (layer != len(attention) or bias.device != self.device
                    or not torch.equal(kwargs["position_ids"], pos)
                    or not torch.equal(bias, torch.zeros_like(visibility, dtype=bias.dtype)
                                       .masked_fill(~visibility, torch.finfo(bias.dtype).min))):
                raise RuntimeError(f"Layer {layer} missed physical causal/residency mask or position IDs")
            attention.append(layer)

        def check_qkv(_, args, layer):
            if layer != len(physical):
                raise RuntimeError(f"Unexpected native QKV projection order at layer {layer}")
            physical.append(width(args[0]))

        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):
                mlp = self.model.model.layers[i].mlp
                if split_experts and hasattr(mlp, "moe_infer"):
                    stack.enter_context(patch.object(mlp, "forward", _isolated_experts(mlp.forward, sizes)))
                    split_layers += 1
                stack.enter_context(layer.register_forward_pre_hook(
                    lambda m, a, kw, i=i: check_attention(m, a, kw, i), with_kwargs=True))
                stack.enter_context(layer.query_key_value.register_forward_pre_hook(
                    lambda m, a, i=i: check_qkv(m, a, i)))
            stack.enter_context(self.model.lm_head.register_forward_pre_hook(
                lambda _, args: logits_width.append(width(args[0]))))
            embeds = self.model.get_input_embeddings()(ids)
            width(embeds)
            out = self.model(inputs_embeds=embeds, position_ids=pos, attention_mask=visibility,
                             past_key_values=self.bank, use_cache=True, output_attentions=True)
        if (out.past_key_values is not self.bank or physical != [q]*LAYERS
                or self.bank.writes != physical or len(attention) != LAYERS
                or logits_width != [q] or width(out.logits) != q):
            raise RuntimeError("Native CUDA projection/cache/logit accounting failed")
        self.bank.initialized.update(rows)
        return dict(F=1, q=physical[0], visible_kv=end, layer_physical_q=physical,
                    expert_extra_calls=split_layers*(len(sizes)-1),
                    layer_kv_writes=self.bank.writes, lm_head_q=logits_width[0]), out.logits

    @torch.inference_mode()
    def sample(self, logits, rows, sampled, old_ids, mask_id):
        # Same sampler, dtype-sensitive comparisons and fallback as the p-only parent.
        selected = logits if sampled == rows else logits[:, [rows.index(r) for r in sampled]]
        draft, conf = self.model._sample_with_temperature_topk_topp(
            selected, temperature=0., top_k=None, top_p=None)
        if (draft.shape != (1, len(sampled)) or conf.shape != draft.shape
                or not bool(conf.isfinite().all()) or not draft.is_cuda or not conf.is_cuda):
            raise RuntimeError("Invalid measured sampler output")
        old = draft.new_tensor([old_ids])
        idx = draft.new_tensor(sampled)
        masked = old == mask_id
        take = masked & (conf > .85)
        for block in sorted({p//B for p in sampled}):
            group = masked & (idx//B == block)
            if group.any() and not (take & group).any():
                take[0, conf.masked_fill(~group, -torch.inf)[0].argmax()] = True
        write = (take | (~masked & (conf > .50))) & (draft != old)
        return dict(zip(idx[write[0]].tolist(), draft[write].tolist()))
