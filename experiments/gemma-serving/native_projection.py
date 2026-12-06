"""Full dense decoder rows, bounded per-request native vocabulary projection.

One SRT forward computes *all* active B256 hidden rows. Its output borrows those
hidden rows rather than allocating [BS*256, vocabulary] FP32 logits at once.
Each row is still projected exactly once for native sampling. No sparse Q,
canvas KV shortcut, CPU offload, or vocabulary truncation is used.
"""
from contextlib import contextmanager


class NativeLogitRows:
    def __init__(self, hidden, model):
        if hidden.ndim != 2 or hidden.shape[0] % 256:
            raise ValueError("dense native hidden rows must contain complete B256 canvases")
        self.hidden, self.model = hidden, model
        self.shape = (hidden.shape[0], model.config.text_config.vocab_size)
        self.projection_events = []

    def split(self, rows):
        if rows != 256:
            raise ValueError("native projection preserves one complete request canvas")
        import torch
        for hidden in self.hidden.split(rows):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            # Exactly the pinned native LM head, cast and final softcap order.
            logits = self.model.lm_head(hidden[None]).to(torch.float32)[0]
            logits = logits / self.model.final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * self.model.final_logit_softcapping
            end.record()
            self.projection_events.append((begin, end))
            yield logits


@contextmanager
def defer_native_projection(bank, model):
    original, owned = bank._project_logits, "_project_logits" in vars(bank)
    bank._project_logits = lambda hidden: NativeLogitRows(hidden, model)
    try:
        yield
    finally:
        if owned:
            bank._project_logits = original
        else:
            del bank._project_logits


def bounded_conditioning(logits, embedding, rows):
    """Native softmax/cast/embedding formula with no [totalQ, vocab] temporary."""
    import torch
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaConditioningRows
    sparse = isinstance(logits, GemmaConditioningRows)
    values = logits.values if sparse else logits
    weight = embedding.weight
    signal = weight.new_empty((1, len(values), weight.shape[1]))
    for start in range(0, len(values), rows):
        stop = min(start + rows, len(values))
        block = values[start:stop]
        if sparse:
            first = next((row for row in block if row is not None), None)
            if first is None:
                signal[:, start:stop].zero_()
                continue
            zero = torch.zeros_like(first)
            block = torch.stack([zero if row is None else row for row in block])
        probabilities = block[None].softmax(dim=-1, dtype=torch.float32).to(weight.dtype)
        signal[:, start:stop] = torch.matmul(probabilities, weight) * embedding.embed_scale.to(weight.dtype)
    if sparse:
        missing = torch.tensor([row is None for row in values], dtype=torch.bool, device=weight.device)
        signal.masked_fill_(missing[None, :, None], 0)
    return signal


@contextmanager
def native_projection_scope(bank, model):
    # Shared decoder's attention lock also guards the temporary helper binding.
    # Other source files remain unchanged; restore even if CUDA raises.
    from bdlm_serving.runtime import mixedq_gemma_packed as packed
    with packed._ATTENTION_LOCK:
        original = packed._chunked_conditioning
        packed._chunked_conditioning = bounded_conditioning
        try:
            with defer_native_projection(bank, model):
                yield
        finally:
            packed._chunked_conditioning = original
