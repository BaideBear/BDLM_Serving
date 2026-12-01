"""Native-source bridge: scan the ORIGINAL generator's own states.

After every native tick the bridge copies the committed prefix K/V out of the
generator's `DynamicCache` into a fresh `_Bank`, sets the current block as
unbuilt, and exposes the state through the frozen request controller. The scan
then applies one paid decision per legal budget; nothing is replayed from a
candidate trajectory, and no candidate is called "native".
"""
import torch

from ..ordered_p.llada_combined_request import CombinedRequest
from ..ordered_p.llada_open32 import B, Law
from ..ordered_p.llada_v5_2b import P
from .llada_sampling import MeasuredBackend, observed_gate, scan_one


def _bank_with_prefix(model, legacy, capacity):
    be = MeasuredBackend(model, capacity)
    bank = be.bank
    for layer, (k, v) in enumerate(legacy):
        if layer >= len(bank.buffers):
            shape = (k.shape[0], k.shape[1], capacity, k.shape[3])
            bank.buffers.append((k.new_zeros(shape), v.new_zeros(shape)))
        kk, vv = bank.buffers[layer]
        kk[:, :, :k.shape[2]].copy_(k)
        vv[:, :, :v.shape[2]].copy_(v)
    return be, bank


def bridge_native(model, state, origin, cap, mask_id, eos_id):
    """Expose one native pre-decision state as a frozen request object."""
    prefix = int(state.cache.get_seq_length()) if state.cache is not None else 0
    legacy = state.cache.to_legacy_cache() if (state.cache is not None and prefix) else ()
    end = origin + cap
    ids = state.x[0].tolist()
    _needs(len(ids) >= end, "native canvas shorter than the request end")
    be, bank = _bank_with_prefix(model, legacy, len(ids))
    bank.initialized = set(range(prefix))
    bank.last_end = bank.visible_end = prefix
    req = object.__new__(CombinedRequest)
    req.backend, req.q, req.arm = be, B, "S"
    req.law, req.mask_id = Law(*P), mask_id
    req.eos_ids, req.origin, req.end = frozenset([eos_id]), origin, end
    req.ids = ids[:end] + [mask_id] * max(0, end - len(ids))
    req.head = state.block * B
    req.initialized, req.dirty = set(range(prefix)), set()
    req.pending, req.version, req.stall = None, 0, 0
    req.opened, req.promoted, req.discarded = set(), set(), set()
    req.resampled_blocks = set()
    req.early_resident = req.opened
    req.records, req.signals, req.tokens = [], [], []
    req.done = req.failed = False
    req.eos_stop, req.eos_signal_F = None, None
    req.prefill = dict(F=1, q=prefix, visible_kv=prefix)
    return req, dict(prefix=prefix, block=state.block, head=req.head, phase=state.phase)


def _needs(ok, why):
    if not ok:
        raise RuntimeError(why)


def native_menu(req):
    """Legal candidates on a native state: the four fixed-request tiers."""
    return [4, 8, 16, 32]


def gate_from_tick(model, logits, mask_rows, block_start):
    """FlowBlock acceptance ratio from the native tick's own block logits."""
    if logits is None:
        return None
    if not mask_rows:
        # stock acceptance_ratio divides by clamp(n_mask,1): zero masks -> 0.
        return dict(block_start=block_start, den=0, num=0, seen=0, ratio=0.0,
                    complete=True, fired=False, source="mother")
    draft, conf = model._sample_with_temperature_topk_topp(
        logits, temperature=0., top_k=None, top_p=None)
    return observed_gate(dict(sampled=list(range(block_start, block_start + logits.shape[1])),
                              conf=conf[0].tolist()),
                         mask_rows, block_start)
