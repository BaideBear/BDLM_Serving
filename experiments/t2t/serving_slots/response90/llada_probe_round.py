"""Execute the ordinary, post-edit and stock-W2 probes in a real shared forward."""
import copy
from types import SimpleNamespace
import time

import torch

from .llada_packed import packed_logits
from .llada_sampling import B, _outcome, clone_request


class PlanSeen(Exception):
    pass


def _decision(req, refresh):
    if not refresh:
        return req.step()
    lo, hi = max(req.head, req.origin), min(req.head + B, req.end)
    if req.q == 2 * B:
        succ = req.head + B
        if succ + B > req.end or req.eos_in(req.head):
            raise RuntimeError("Q64 refresh without a legal cold successor")
        head_rows = tuple(range(lo, hi))
        tail_rows = tuple(range(succ, succ + B))
        masks = tuple(r for r in tail_rows if req.ids[r] == req.mask_id)
        # Explicit paid head sampling (native post-edit analogue) + tail masks.
        # The call must be a real dense_joint so FixedRequest._project records
        # early_resident; the successor is admitted so retirement promotes or
        # EOS-discards it through the frozen ledger. `take` already contains the
        # head, so CombinedRequest._call does not alter the sample set.
        req.opened.add(req.head + B)
        return req._call(head_rows + tail_rows, head_rows + masks, "dense_joint",
                         head_rows=head_rows, tail_rows=tail_rows)
    rows = tuple(range(lo, min(lo + req.q, hi)))
    return req._call(rows, rows, "refresh", head_rows=rows)


def _plan(req, refresh):
    # Execute only the CPU control logic on an isolated copy. Intercept the
    # first projection before a cache scatter, a sampler call or an RNG draw.
    dry = copy.deepcopy(req, {id(req.backend): req.backend})
    out = {}

    def intercept(rows, inputs, keys, end):
        out.update(rows=tuple(rows), input_ids=tuple(inputs), clean=set(keys), end=end)
        raise PlanSeen

    dry.backend = SimpleNamespace(project=intercept)
    try:
        _decision(dry, refresh)
    except PlanSeen:
        return out
    raise RuntimeError("no physical projection in registered LLaDA budget decision")


@torch.inference_mode()
def scan_menu(req, menu, special, *, refresh=False):
    """Return (per-arm rows, one shared physical bill), with no mother updates."""
    started = time.perf_counter()
    forks, plans = [], []
    device = req.backend.device
    for q in menu:
        fork = clone_request(req)
        fork.q = q
        p = _plan(fork, refresh)
        if not (0 < len(p["rows"]) <= q and set(p["rows"]) <= p["clean"]):
            raise ValueError("invalid physical probe geometry")
        bank = fork.backend.bank
        bank.begin(torch.tensor(p["rows"], device=device), p["end"],
                   torch.tensor(sorted(set(range(p["end"])) - p["clean"]),
                                dtype=torch.long, device=device))
        forks.append(fork)
        plans.append(dict(p, ids=fork.ids, bank=bank))
    if max(len(p["rows"]) for p in plans) * len(plans) > 512:
        raise ValueError("exceeds one 512-row slab")
    with torch.random.fork_rng(devices=[device]):
        torch.cuda.synchronize(device)
        begin, finish = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        logits, bill = packed_logits(req.backend.model, plans)
        finish.record()
        finish.synchronize()
    bill.update(physical_F=1, lanes=list(menu), lane_widths=[len(p["rows"]) for p in plans],
                padding_rows=bill["physical_rows"]-bill["useful_rows"],
                model_cuda_ms=begin.elapsed_time(finish))
    arms = []
    for q, fork, p, logit in zip(menu, forks, plans, logits):
        real = fork.backend
        n = len(p["rows"])
        served = []

        def consume(rows, inputs, keys, end):
            if (served or tuple(rows) != p["rows"] or tuple(inputs) != p["input_ids"]
                    or set(keys) != p["clean"] or end != p["end"]):
                raise RuntimeError("packed replay drift")
            served.append(True)
            return dict(F=1, q=n, visible_kv=end, lm_head_q=n,
                        layer_physical_q=[n]*bill["layers"], layer_kv_writes=[n]*bill["layers"],
                        expert_extra_calls=None), logit

        fork.backend = SimpleNamespace(project=consume, sample=real.sample)
        with torch.random.fork_rng(devices=[device]):
            ev = _decision(fork, refresh)
        if len(served) != 1 or len(fork.records) != len(req.records)+1:
            raise RuntimeError("candidate failed to settle exactly one projection")
        # Wall time and GPU time belong to the group, not to an individual arm.
        out = _outcome(fork, ev, len(req.tokens), special, None, None, q, req.ids)
        out.update(F=1, group_id=0, sampled_rows=ev["sampled"], KV_written_rows=ev["rows"],
                   actual_rows=ev["rows"], dirty_paid=ev["dirty_paid"], visible_kv=ev["visible_kv"],
                   masked_kv=ev["masked_kv"], layer_physical_q=ev["layer_physical_q"], lm_head_q=n)
        if q <= B and ev["phase"] != "paid_eos" and any(r >= req.head+B for r in ev["rows"]):
            raise RuntimeError("head-only budget accessed successor")
        arms.append(out)
    bill["group_id"] = 0
    bill["group_wall_ms"] = 1000*(time.perf_counter()-started)
    return arms, bill
