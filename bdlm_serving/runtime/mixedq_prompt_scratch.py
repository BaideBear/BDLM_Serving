"""Bounded scratch for the eager LLaDA prompt Q/K norms."""

from functools import partial


class PromptQKNormScratch:
    def __init__(self, model, *, max_rows):
        import torch
        from sglang.srt.layers import layernorm
        from sglang.srt.models.llada2 import LLaDA2MoeModelLM

        if (type(model) is not LLaDA2MoeModelLM or max_rows <= 0
                or layernorm.is_batch_invariant_mode_enabled()):
            raise ValueError("prompt scratch requires ordinary eager LLaDA2 normalization")
        self.max_rows = max_rows
        self.entries = []
        self.bytes = 0
        self.eligible_groups = 0
        self.calls = 0
        for block in model.model.layers:
            a = block.attention
            if not a.use_qk_norm:
                raise ValueError("prompt scratch requires Q/K normalization on every layer")
            for norm, width in ((a.query_layernorm, a.q_size), (a.key_layernorm, a.kv_size)):
                self._add(norm, width, layernorm.RMSNorm, layernorm.rmsnorm, torch)
        if not self.entries:
            raise ValueError("prompt scratch did not bind any normalization modules")
        self.stream = torch.cuda.current_stream(self.entries[0][0].weight.device)

    def _add(self, norm, width, norm_type, kernel, torch):
        weight = norm.weight.data
        if (type(norm) is not norm_type or norm.variance_size_override is not None
                or width % weight.numel() or weight.dtype != torch.bfloat16
                or weight.device.type != "cuda" or "forward" in norm.__dict__):
            raise ValueError("unexpected LLaDA Q/K norm for scratch")
        out = torch.empty((self.max_rows * (width // weight.numel()), weight.numel()),
                          device=weight.device, dtype=weight.dtype)
        self.bytes += out.numel() * out.element_size()
        self.entries.append((norm, partial(self._norm, norm.forward, kernel, out, weight, norm.variance_epsilon)))

    def _norm(self, original, kernel, out, weight, eps, x, residual=None):
        if (residual is not None or x.ndim != 2 or x.shape[1] != out.shape[1]
                or not 0 < x.shape[0] <= out.shape[0] or x.device != out.device or x.dtype != out.dtype
                or not x.is_contiguous()):
            return original(x, residual)
        self.calls += 1
        return kernel(x, weight, eps, out=out[:x.shape[0]])

    def run(self, forward, batch):
        import torch

        if (not getattr(batch, "bdlm_prefill_kv_only", False)
                or not 0 < batch.extend_num_tokens <= self.max_rows):
            return forward(batch)
        if (torch.cuda.current_stream(self.stream.device) != self.stream
                or torch.cuda.is_current_stream_capturing()
                or any("forward" in module.__dict__ for module, _ in self.entries)):
            raise RuntimeError("prompt scratch requires exclusive execution on its owning stream")
        self.eligible_groups += 1
        # Each Q/K site owns a disjoint buffer. RoPE, cache scatter and attention
        # consume it on this stream before a later prompt can reuse it.
        for module, replacement in self.entries:
            module.forward = replacement
        try:
            return forward(batch)
        finally:
            for module, _ in self.entries:
                del module.forward
