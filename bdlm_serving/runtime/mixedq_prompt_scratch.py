"""Bounded scratch for the eager LLaDA prompt Q/K norms."""

from functools import partial


class PromptQKNormScratch:
    method = "forward"

    def __init__(self, model, *, max_rows, pack_input=False):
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
        self.packed_copies = 0
        buffers = {}
        if pack_input:
            self.method = "_apply_qk_norm"
        for block in model.model.layers:
            a = block.attention
            if not a.use_qk_norm:
                raise ValueError("prompt scratch requires Q/K normalization on every layer")
            if pack_input:
                q, k = a.query_layernorm, a.key_layernorm
                specs = ((a.q_size, q), (a.kv_size, k))
                weights = tuple(self._check_norm(norm, width, layernorm.RMSNorm, torch)
                                for width, norm in specs)
                key = tuple((width, w.numel(), w.device, w.dtype)
                            for (width, _), w in zip(specs, weights, strict=True))
                if key not in buffers:
                    # Layer consumers finish in stream order before the next layer writes these buffers.
                    buffers[key] = tuple((self._empty(width, w, torch), self._empty(width, w, torch))
                                         for (width, _), w in zip(specs, weights, strict=True))
                bindings = tuple((src, out, w, norm.variance_epsilon)
                                 for (src, out), w, (_, norm) in zip(buffers[key], weights, specs, strict=True))
                self.entries.append((a, partial(self._packed_norms, a._apply_qk_norm,
                                               layernorm.rmsnorm, bindings)))
                continue
            for norm, width in ((a.query_layernorm, a.q_size), (a.key_layernorm, a.kv_size)):
                self._add(norm, width, layernorm.RMSNorm, layernorm.rmsnorm, torch)
        if not self.entries:
            raise ValueError("prompt scratch did not bind any normalization modules")
        self.stream = torch.cuda.current_stream(model.model.layers[0].attention.query_layernorm.weight.device)

    @staticmethod
    def _check_norm(norm, width, norm_type, torch):
        weight = norm.weight.data
        if (type(norm) is not norm_type or norm.variance_size_override is not None
                or width % weight.numel() or weight.dtype != torch.bfloat16
                or weight.device.type != "cuda" or "forward" in norm.__dict__):
            raise ValueError("unexpected LLaDA Q/K norm for scratch")
        return weight

    def _empty(self, width, weight, torch):
        out = torch.empty((self.max_rows, width), device=weight.device, dtype=weight.dtype)
        self.bytes += out.numel() * out.element_size()
        return out

    def _add(self, norm, width, norm_type, kernel, torch):
        weight = self._check_norm(norm, width, norm_type, torch)
        out = self._empty(width, weight, torch).view(-1, weight.numel())
        self.entries.append((norm, partial(self._norm, norm.forward, kernel, out, weight, norm.variance_epsilon)))

    def _packed_norms(self, original, kernel, bindings, q, k):
        if any(x.ndim != 2 or x.shape[1] != src.shape[1] or not 0 < x.shape[0] <= src.shape[0]
               or x.device != src.device or x.dtype != src.dtype
               for x, (src, _, _, _) in zip((q, k), bindings, strict=True)):
            return original(q, k)
        results = []
        for x, (src, out, weight, eps) in zip((q, k), bindings, strict=True):
            rows, head = x.shape[0], weight.numel()
            if x.is_contiguous():
                packed = x
            else:
                packed = src[:rows]
                packed.copy_(x)
                self.packed_copies += 1
            z = kernel(packed.view(-1, head), weight, eps, out=out[:rows].view(-1, head))
            results.append(z.view(x.shape))
            self.calls += 1
        return tuple(results)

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
                or any(self.method in module.__dict__ for module, _ in self.entries)):
            raise RuntimeError("prompt scratch requires exclusive execution on its owning stream")
        self.eligible_groups += 1
        for module, replacement in self.entries:
            setattr(module, self.method, replacement)
        try:
            return forward(batch)
        finally:
            for module, _ in self.entries:
                delattr(module, self.method)
