"""Batch sibling B/2 continuations from one legal 4-arm anchor.

Serial baseline: after each sibling's first budget, its suffix advances alone.
Batched: all live siblings advance in one model call per step (one batch row
per lane, padded query rows, per-lane KV, exact-size MoE groups per lane).
The lane's own controller still applies its writes, settlement and retirement;
only the projection is shared.
"""
import time

import torch

from ..ordered_p.llada_open32 import B
from .llada_packed import packed_logits
from .llada_sampling import clone_request, candidate_plan, _clone_bank, _non_special

CONT = B // 2


class ReplayBackend:
    """Serves one lane's precomputed logits through the frozen `_call` path.

    The guard is the whole pre-state, not just rows/end: clean set, token ids at
    those rows, head, dirty set and EOS settlement flag must all be the ones the
    packed forward was planned on.
    """

    def __init__(self, real, bank, logits, plan, owner):
        self.real, self.model, self.device = real, real.model, real.device
        self.layers, self.bank = real.layers, bank
        self._logits, self._rows, self._end = logits, tuple(plan["rows"]), plan["end"]
        self._clean = frozenset(plan["clean"])
        self._ids = tuple(owner.ids[r] for r in plan["rows"])
        self._head, self._dirty = owner.head, frozenset(owner.dirty)
        self._eos, self._owner = owner.eos_stop, owner

    def project(self, rows, inputs, clean, end):
        if (tuple(rows) != self._rows or end != self._end
                or frozenset(clean) != self._clean or tuple(inputs) != self._ids
                or self._owner.head != self._head
                or frozenset(self._owner.dirty) != self._dirty
                or self._owner.eos_stop != self._eos):
            raise RuntimeError("lane replay pre-state drift")
        if not set(rows) <= set(clean) <= set(range(end)):
            raise RuntimeError("lane replay mask geometry")
        return dict(F=1, q=len(rows), visible_kv=end, layer_physical_q=[len(rows)] * 20,
                    layer_kv_writes=[len(rows)] * 20, expert_extra_calls=0), self._logits

    def sample(self, logits, rows, sampled, old_ids, mask_id):
        return self.real.sample(logits, rows, sampled, old_ids, mask_id)


def _first(req, q):
    fork = clone_request(req)
    fork.q = q
    fork.step()
    fork._real_backend = fork.backend
    return fork


def _batch_step(model, lanes):
    live = [r for r in lanes if not r.done]
    if not live:
        return 0
    plans = [candidate_plan(r, CONT) for r in live]
    banks = []
    for r, p in zip(live, plans):
        bank = _clone_bank(r.backend.bank)
        bank.begin(torch.tensor(p["rows"], device=r.backend.device), p["end"],
                   torch.tensor(sorted(set(range(p["end"])) - p["clean"]),
                                device=r.backend.device))
        banks.append(bank)
    cands = [dict(p, ids=r.ids, bank=b) for r, p, b in zip(live, plans, banks)]
    logs, _ = packed_logits(model, cands)
    for r, p, bank, logits in zip(live, plans, banks, logs):
        bank.initialized.update(p["rows"])
        real = getattr(r, "_real_backend", r.backend)
        r.backend = ReplayBackend(real, bank, logits, p, r)
        r.q = CONT
        r.step()
    return len(live)


def run_lanes(anchor, menu, special):
    """Serial vs batched continuation of the same siblings, to EOS/cap."""
    model = anchor.backend.model
    serial = []
    t0 = time.perf_counter()
    for q in menu:
        fork = _first(anchor, q)
        while not fork.done:
            fork.q = CONT
            fork.step()
        serial.append(fork)
    serial_s = time.perf_counter() - t0

    batched, t0, steps = [], time.perf_counter(), 0
    for q in menu:
        batched.append(_first(anchor, q))
    while any(not r.done for r in batched):
        steps += _batch_step(model, batched)
    batched_s = time.perf_counter() - t0

    rows = []
    for q, a, b in zip(menu, serial, batched):
        div = next((i for i, (x, y) in enumerate(zip(a.tokens, b.tokens)) if x != y), None)
        rows.append(dict(q=q,
                         serial=dict(N=_non_special(a.tokens, special), F=len(a.records),
                                     Q=sum(e["q"] for e in a.records), tokens=len(a.tokens)),
                         batched=dict(N=_non_special(b.tokens, special), F=len(b.records),
                                      Q=sum(e["q"] for e in b.records), tokens=len(b.tokens)),
                         output_equal=a.tokens == b.tokens, first_divergence=div))
    shared_f = len(menu) * len(anchor.records)
    lane_f = sum(len(b.records) for b in batched) - shared_f
    serial_f = sum(len(a.records) for a in serial) - shared_f
    return dict(menu=list(menu), serial_s=serial_s, batched_s=batched_s,
                steps=steps, lane_forwards=lane_f,
                shared_mother_F_excluded=shared_f, serial_lane_forwards=serial_f,
                serial_lanes_per_s=serial_f / serial_s,
                batched_lanes_per_s=lane_f / batched_s,
                speedup=serial_s / batched_s, rows=rows)
