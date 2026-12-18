"""Fixed-budget, ordered-mask Request for LLaDA 2.1. One sampler for five offers."""
import torch

from .llada_open32 import B, Law
from .llada_open32_cuda import CudaBackend
from .llada_v5_2b import FixedRequest, P


def select_edits(
    sampled,
    old_ids,
    draft,
    confidence,
    mask_id,
    *,
    mask_threshold=.85,
    edit_threshold=.50,
):
    """Keep the weak fallback only in the earliest sampled block with a MASK."""
    old = draft.new_tensor([old_ids])
    idx = draft.new_tensor(sampled)
    masked = old == mask_id
    natural = masked & (confidence > mask_threshold)
    owner = next((r//B for r,t in zip(sampled,old_ids) if t == mask_id), None)
    if owner is not None:
        group = masked & (idx // B == owner)
        if not (natural & group).any():
            natural[0, confidence.masked_fill(~group, -torch.inf)[0].argmax()] = True
    write = (
        natural | (~masked & (confidence > edit_threshold))
    ) & (draft != old)
    return dict(zip(idx[write[0]].tolist(),draft[write].tolist()))


class OrderedBackend(CudaBackend):
    def sample(self, logits, rows, sampled, old_ids, mask_id):
        selected = logits if sampled == rows else logits[:, [rows.index(r) for r in sampled]]
        draft, confidence = self.model._sample_with_temperature_topk_topp(
            selected, temperature=0., top_k=None, top_p=None)
        if (draft.shape != (1,len(sampled)) or confidence.shape != draft.shape or
                not draft.is_cuda or not confidence.is_cuda or not bool(confidence.isfinite().all())):
            raise RuntimeError("Invalid measured sampler output")
        return select_edits(sampled, old_ids, draft, confidence, mask_id)


def open_request(model, prompt, offer, cap, mask_id, eos_ids):
    """Prefill once; advance one paid forward with step() until done or nonconvergence."""
    return FixedRequest(OrderedBackend(model,len(prompt)+cap),prompt,offer=offer,cap=cap,
                        law=Law(*P),mask_id=mask_id,eos_ids=eos_ids)
