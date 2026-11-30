"""Q-response sampling at real LLaDA 2.1 request decisions (A800 smoke).

One *decision* is the state immediately before the executor is handed the next
budget: after the previous transaction settled, before row selection and before
consuming sampler RNG. A *scan* forks that state once per candidate budget and
runs exactly one paid decision at that budget. The fork reuses the pre-decision
KV bank through a single D2D copy, so no prompt prefill is repeated.

The scan is deliberately per-candidate. Two sparse candidates with the same
budget can differ in which block rows are initialized, and LLaDA's block
bidirectional mask makes those rows visible to each other; a single wide
forward is therefore a *different* computation, not a batching detail. This
module records the measured evidence (`context_probe`) instead of assuming.

Nothing here changes the frozen request. It only observes and forks it.
"""
import copy
import time

import torch

from ..ordered_p.llada_combined_request import CombinedRequest
from ..ordered_p.llada_fixed_request import OrderedBackend, select_edits
from ..ordered_p.llada_open32 import B, NONCONVERGENT, OFFERS, allowed_keys, ordinary

Q2B = 2 * B
CAP = 2048
MENU = tuple(sorted((*OFFERS, B)))          # 4, 8, 16, 32
ACCEPT_TAU = .5                              # FlowBlock decode accept prob
SPAWN_RATIO = .8                             # FlowBlock spawn ratio gate


def observed_gate(sample, mask_rows, block_start):
    """FlowBlock `acceptance_ratio` from an actually projected tick.

    Missing masks are *unobserved*, not below tau: `fired` stays None unless
    every mask of the block was projected in this tick.
    """
    mask_rows = set(mask_rows)
    if not mask_rows:
        return dict(block_start=block_start, den=0, num=0, seen=0, ratio=0.0,
                    complete=True, fired=False, source="mother")
    got = {r: c for r, c in zip(sample["sampled"], sample["conf"])}
    seen = mask_rows & set(got)
    num = sum(1 for r in seen if got[r] >= ACCEPT_TAU)
    complete = seen == mask_rows
    ratio = num / len(mask_rows)
    return dict(block_start=block_start, den=len(mask_rows), num=num, seen=len(seen),
                ratio=ratio, complete=complete,
                fired=(ratio >= SPAWN_RATIO) if complete else None, source="mother")


def shadow_gate(req, block_start):
    """Full-block observational reference at the current (pre-update) state.

    Charged as its own forward: the caller counts `shadow_F`/`shadow_Q`.
    """
    lo, hi = max(block_start, req.origin), min(block_start + B, req.end)
    rows = tuple(range(lo, hi))
    if not rows:
        return None
    be = clone_backend(req.backend)
    clean = allowed_keys(rows, req.initialized, req.dirty) | set(rows)
    end = max(rows[-1] + 1,
              max((r for r in clean if r < (rows[-1] // B + 1) * B), default=-1) + 1)
    clean = {r for r in clean if r < end}
    ev, logits = be.project(rows, [req.ids[r] for r in rows], clean, end)
    draft, conf = req.backend.model._sample_with_temperature_topk_topp(
        logits, temperature=0., top_k=None, top_p=None)
    g = observed_gate(dict(sampled=list(rows), conf=conf[0].tolist()),
                      {r for r in rows if req.ids[r] == req.mask_id}, block_start)
    g.update(source="shadow", F=ev["F"], Q=ev["q"])
    return g


class MeasuredBackend(OrderedBackend):
    """The frozen sampler plus the confidence of the rows just projected."""

    def sample(self, logits, rows, sampled, old_ids, mask_id):
        selected = logits if sampled == rows else logits[:, [rows.index(r) for r in sampled]]
        draft, confidence = self.model._sample_with_temperature_topk_topp(
            selected, temperature=0., top_k=None, top_p=None)
        if (draft.shape != (1, len(sampled)) or confidence.shape != draft.shape
                or not draft.is_cuda or not confidence.is_cuda
                or not bool(confidence.isfinite().all())):
            raise RuntimeError("Invalid measured sampler output")
        self.last_sample = dict(rows=list(rows), sampled=list(sampled),
                                draft=draft[0].tolist(), conf=confidence[0].tolist())
        self.last_logits = selected.detach()
        return select_edits(sampled, old_ids, draft, confidence, mask_id)


def _clone_bank(bank):
    new = type(bank)(bank.capacity)
    new.buffers = [(k.clone(), v.clone()) for k, v in bank.buffers]
    new.initialized = set(bank.initialized)
    new.selected = None
    new.visible_end = bank.visible_end
    new.last_end = bank.last_end
    new.writes = []
    return new


def clone_backend(backend):
    new = object.__new__(type(backend))
    new.model = backend.model
    new.device = backend.device
    new.layers = backend.layers
    new.bank = _clone_bank(backend.bank)
    new.last_sample = None
    return new


def clone_request(req):
    """Independent token/KV/dirty/billing state; the model object is shared."""
    new = copy.copy(req)
    new.backend = clone_backend(req.backend)
    new.ids = list(req.ids)
    new.records = list(req.records)
    new.signals = list(req.signals)
    new.tokens = list(req.tokens)
    new.opened = set(req.opened)
    new.promoted = set(req.promoted)
    new.discarded = set(req.discarded)
    new.initialized = set(req.initialized)
    new.dirty = set(req.dirty)
    if hasattr(req, "resampled_blocks"):
        new.resampled_blocks = set(req.resampled_blocks)
    if hasattr(req, "early_resident"):
        new.early_resident = new.opened
    return new


def _non_special(ids, special):
    return sum(t not in special for t in ids)


def block_state(req, start):
    lo, hi = max(start, req.origin), min(start + B, req.end)
    rows = set(range(lo, hi))
    if not rows:
        return None
    masks = {r for r in rows if req.ids[r] == req.mask_id}
    clean = req.initialized - req.dirty
    return dict(start=start, size=len(rows), M=len(masks),
                U=len(rows - req.initialized), D=len(req.dirty & rows),
                H=len(rows & clean), mask_rows=sorted(masks))


def successor_flags(req):
    succ = req.head + B
    resident = succ in req.opened
    room = succ + B <= req.end
    block = set(range(succ, min(succ + B, req.end))) if room else set()
    clean_open = (room and not resident and not req.eos_in(req.head)
                  and not (req.initialized & block)
                  and all(req.ids[r] == req.mask_id for r in block))
    return dict(start=succ, resident=resident, openable=clean_open, room=room,
                W=2 if resident else (1 if clean_open else 0))


def snapshot(req, gate):
    flags = successor_flags(req)
    return dict(decision=len(req.records), head=block_state(req, req.head),
                successor=block_state(req, flags["start"]) if flags["resident"] else None,
                W=flags["W"], succ_start=flags["start"], succ_resident=flags["resident"],
                succ_openable=flags["openable"], eos_confirmed=req.eos_stop is not None,
                eos_in_head=req.eos_in(req.head), done_block=req.done,
                gate=gate)


def budget_menu(req, st):
    """2B is offered only on a spawn signal or an already resident successor."""
    if st["eos_confirmed"] or st["eos_in_head"]:
        return list(MENU), "no_2b_eos"
    gate = st["gate"]
    fired = bool(gate and gate.get("complete") and gate.get("fired"))
    if st["succ_resident"]:
        return [*MENU, Q2B], "2b_resident"
    if st["succ_openable"] and fired:
        return [*MENU, Q2B], "2b_spawn_signal"
    if st["succ_openable"] and gate is not None and not gate.get("complete"):
        return list(MENU), "2b_gate_unknown"
    return list(MENU), "2b_not_offered"


def _roles(ev, pre_ids, mask_id):
    rows, dirty = set(ev["rows"]), set(ev["dirty_before"])
    cold = set(ev["cold"])
    masks = {r for r in rows if pre_ids[r] == mask_id} - cold - dirty
    groups = dict(dirty_write=rows & dirty, uninitialized_mask=rows & cold,
                  resident_mask=masks, clean_resolved=rows - dirty - cold - masks)
    part = {k: len(v) for k, v in groups.items()}
    if rows != set.union(*groups.values()) or sum(part.values()) != len(rows):
        raise RuntimeError("Q roles do not partition the paid rows")
    return part


def _outcome(fork, ev, before_tokens, special, wall_ms, cuda_ms, offer, pre_ids):
    m2t = sum(1 for r, old, _ in ev["updates"] if pre_ids[r] == fork.mask_id)
    return dict(offer=offer, Q=ev["q"], phase=ev["phase"], rows=len(ev["rows"]),
                selected_rows=list(ev["rows"]),
                updates=[[r, old, new] for r, old, new in ev["updates"]],
                m2t=m2t, t2t=len(ev["updates"]) - m2t,
                sampled=len(ev["sampled"]), roles=_roles(ev, pre_ids, fork.mask_id),
                dN=_non_special(fork.tokens[before_tokens:], special),
                retired=ev["retired"], promoted=ev["promoted"],
                dirty_after=len(fork.dirty), done=fork.done,
                expert_extra=ev["expert_extra_calls"],
                wall_ms=wall_ms, cuda_ms=cuda_ms)


def _timed(fn):
    torch.cuda.synchronize()
    wall = time.perf_counter()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    try:
        out = fn()
        err = None
    except BaseException as exc:
        out, err = None, f"{type(exc).__name__}: {exc}"
    end.record()
    torch.cuda.synchronize()
    return out, err, (time.perf_counter() - wall) * 1000, begin.elapsed_time(end)


def scan_one(req, q, special):
    """One paid decision at `q` on a fork of the current state."""
    fork = clone_request(req)
    fork.q = q
    before = len(fork.tokens)
    nb = len(fork.records)
    pre = list(req.ids)
    ev, err, wall, cuda = _timed(fork.step)
    if err is not None:
        plan = candidate_plan(fork, q)
        return dict(q=q, offer=q, error=err, wall_ms=wall, cuda_ms=cuda,
                    head=fork.head, end=fork.end,
                    plan_rows=list(plan["rows"])[:4],
                    plan_last=(plan["rows"][-1] if plan["rows"] else None))
    out = _outcome(fork, ev, before, special, wall, cuda, q, pre)
    out["F"] = len(fork.records) - nb
    out["Q"] = sum(e["q"] for e in fork.records[nb:])
    return out


def scan_refresh(req, q, special):
    """Paid refresh/recheck of q rows at M=0 (native post-edit decision).

    Rows are the leftmost q generation rows of the current block, projected and
    sampled so non-mask rows may take T2T edits exactly as the native
    post-edit tick does.
    """
    fork = clone_request(req)
    fork.q = q
    lo, hi = max(req.head, req.origin), min(req.head + B, req.end)
    rows = tuple(range(lo, min(lo + q, hi)))
    if not rows:
        return dict(offer=q, q=q, error="empty refresh rows")
    before, nb, pre = len(fork.tokens), len(fork.records), list(req.ids)
    ev, err, wall, cuda = _timed(
        lambda: fork._call(rows, rows, "refresh", head_rows=rows))
    if err is not None:
        return dict(offer=q, q=q, error=err, wall_ms=wall, cuda_ms=cuda,
                    head=fork.head, end=fork.end)
    out = _outcome(fork, ev, before, special, wall, cuda, q, pre)
    out["F"] = len(fork.records) - nb
    out["Q"] = sum(e["q"] for e in fork.records[nb:])
    return out


def step_mother(req, q, special):
    req.q = q
    before = len(req.tokens)
    nb = len(req.records)
    pre = list(req.ids)
    ev, err, wall, cuda = _timed(req.step)
    if err is not None:
        return dict(q=q, error=err, wall_ms=wall, cuda_ms=cuda)
    out = _outcome(req, ev, before, special, wall, cuda, q, pre)
    out["F"] = len(req.records) - nb
    out["Q"] = sum(e["q"] for e in req.records[nb:])
    return out


def context_probe(req, q):
    """Same query rows, two contexts.

    `narrow` is exactly the executor's cleaned set for budget `q`; `wide`
    declares every row of the current block clean, which is the context a
    shared full-block forward would give. The gap is what a candidate-batched
    wide forward would silently inject into a sparse budget.
    """
    if q < B:
        rows = tuple(ordinary(q, req.block(req.head), req.law).rows)
    else:
        rows = tuple(range(max(req.head, req.origin), min(req.head + B, req.end)))
    if not rows:
        return None
    whole = set(range(max(req.head, req.origin), min(req.head + B, req.end)))
    a, b = clone_request(req), clone_request(req)
    narrow = allowed_keys(rows, req.initialized, req.dirty) | set(rows)
    end_n = max(rows[-1] + 1,
                max((r for r in narrow if r < (rows[-1] // B + 1) * B), default=-1) + 1)
    narrow = {r for r in narrow if r < end_n}
    wide = (narrow | whole) | {r for r in range(end_n, max(whole) + 1)}
    end_w = max(whole) + 1
    wide = {r for r in wide if r < end_w}
    _, la = a.backend.project(rows, [a.ids[r] for r in rows], narrow, end_n)
    rows_w = tuple(sorted(whole))
    _, lb = b.backend.project(rows_w, [b.ids[r] for r in rows_w], wide, end_w)
    lb = lb[:, [rows_w.index(r) for r in rows]]
    if la.shape != lb.shape:
        return None
    diff = (la.float() - lb.float()).abs()
    return dict(q=q, rows=list(rows), narrow_kv=len(narrow), wide_kv=len(wide),
                narrow_end=end_n, wide_end=end_w,
                identical=bool(torch.equal(la, lb)),
                max_abs=float(diff.max()), mean_abs=float(diff.mean()))


def candidate_plan(req, q):
    """The executor's own rows/sampled/prefix at budget q, without a forward."""
    if req.eos_stop is not None:
        rows = tuple(sorted(req.dirty)[:q])
        sampled, prefix, phase = (), (), "paid_eos"
    else:
        plan = ordinary(min(q, B), req.block(req.head), req.law)
        rows, sampled, prefix, phase = (tuple(plan.rows), tuple(plan.sampled),
                                        tuple(plan.optional_prefix), "ordinary")
    if not rows:
        return dict(q=q, rows=(), sampled=(), prefix=(), phase=phase,
                    clean=set(), end=0)
    clean = allowed_keys(rows, req.initialized, req.dirty) | set(rows)
    end = max(rows[-1] + 1,
              max((r for r in clean if r < (rows[-1] // B + 1) * B), default=-1) + 1)
    return dict(q=q, rows=rows, sampled=sampled, prefix=prefix,
                clean={r for r in clean if r < end}, end=end, phase=phase)


def _sample_ids(model, logits, rows, sampled, ids, mask_id):
    if not sampled:
        return {}
    sel = logits if sampled == rows else logits[:, [rows.index(r) for r in sampled]]
    draft, conf = model._sample_with_temperature_topk_topp(
        sel, temperature=0., top_k=None, top_p=None)
    return select_edits(sampled, [ids[r] for r in sampled], draft, conf, mask_id)


def packed_compare(req, menu, special):
    """Isolated per-budget forwards vs one candidate-batched model call."""
    from .llada_packed import packed_logits
    model = req.backend.model
    dev = req.backend.device
    plans = [candidate_plan(req, q) for q in menu if q <= B]
    for p in plans:
        p["ids"] = req.ids
    iso, packed = [], []
    def fresh(p):
        bank = _clone_bank(req.backend.bank)
        bank.begin(torch.tensor(p["rows"], device=dev), p["end"],
                   torch.tensor(sorted(set(range(p["end"])) - p["clean"]), device=dev))
        return dict(p, bank=bank)

    for p in plans:
        be = clone_backend(req.backend)
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        ev, logits = be.project(p["rows"], [p["ids"][r] for r in p["rows"]],
                                p["clean"], p["end"])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        iso.append(dict(q=p["q"], logits=logits, cuda_ms=ms, rows=len(p["rows"]),
                        sampled=_sample_ids(model, logits, p["rows"], p["sampled"],
                                            p["ids"], req.mask_id)))
    def run_pack(group):
        if not group:
            return None, None, 0.0
        torch.cuda.synchronize()
        t = time.perf_counter()
        logs, bill = packed_logits(model, [fresh(p) for p in group])
        torch.cuda.synchronize()
        return logs, bill, (time.perf_counter() - t) * 1000

    logs, bill, packed_ms = run_pack(plans)
    small = [p for p in plans if len(p["rows"]) <= 16]
    big = [p for p in plans if len(p["rows"]) > 16]
    l1, b1, m1 = run_pack(small)
    l2, b2, m2 = run_pack(big)
    split_logs = (l1 or []) + (l2 or [])
    split_bills = [b for b in (b1, b2) if b]
    split_ms = m1 + m2
    split_map = {}
    for group, logs_g in ((small, l1 or []), (big, l2 or [])):
        for p, lg in zip(group, logs_g):
            split_map[p["q"]] = lg
    for p, logits, one in zip(plans, logs, iso):
        diff = (one["logits"].float() - logits.float()).abs()
        sampled = _sample_ids(model, logits, p["rows"], p["sampled"], p["ids"], req.mask_id)
        sl = split_map[p["q"]]
        sdiff = (one["logits"].float() - sl.float()).abs()
        ssampled = _sample_ids(model, sl, p["rows"], p["sampled"], p["ids"], req.mask_id)
        packed.append(dict(q=p["q"], rows=len(p["rows"]), bitwise=bool(torch.equal(one["logits"], logits)),
                           max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                           edits_equal=sampled == one["sampled"],
                           isolated_edits=len(one["sampled"]), packed_edits=len(sampled),
                           split_bitwise=bool(torch.equal(one["logits"], sl)),
                           split_max_abs=float(sdiff.max()),
                           split_edits_equal=ssampled == one["sampled"]))
    return dict(menu=list(menu), isolated=dict(calls=len(iso), rows=sum(i["rows"] for i in iso),
                                               ms=sum(i["cuda_ms"] for i in iso)),
                packed=dict(bill=bill, ms=packed_ms),
                packed_split=dict(bills=split_bills, calls=len(split_bills), ms=split_ms),
                per_budget=packed)
