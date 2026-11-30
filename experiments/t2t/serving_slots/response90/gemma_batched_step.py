"""Batch sibling Gemma decisions. One real decoder row set per candidate."""
from copy import deepcopy
import queue
import threading
import time


def project_round(coordinator, requests, *, partition, forward, torch):
    """Hold outputs until all decoder partitions finish; encoders may follow."""
    active = tuple(requests)
    results, failures, calls = {}, [], []

    def work(q):
        try:
            with torch.inference_mode():
                results[q] = requests[q].step(q)
        except BaseException as exc:
            exc.add_note(f"Gemma candidate Q{q}")
            failures.append((q, exc))
            coordinator.queue.put(exc)

    threads = {}
    receipts = []
    try:
        for q in active:
            requests[q]._response_batch = coordinator
            thread = threading.Thread(target=work, args=(q,), daemon=True)
            thread.start()
            threads[q] = thread
        deadline = time.monotonic() + 120
        while len(calls) < len(active):
            try:
                item = coordinator.queue.get(timeout=max(.01, deadline-time.monotonic()))
            except queue.Empty as exc:
                raise RuntimeError("missing projection from a Gemma candidate") from exc
            if isinstance(item, BaseException):
                raise item
            calls.append(item)
        if sorted(c.req.fixed_q for c in calls) != sorted(active):
            raise ValueError("expected one projection per live candidate")
        outputs = []
        calls.sort(key=lambda c: (c.width, c.req.fixed_q))
        with coordinator.model_lock, torch.inference_mode():
            for group in partition(calls, 512):
                for c in group:
                    c.req.bank.begin(c.positions, c.req.origin, c.req.ids.device, causal=True)
                rec = forward(coordinator.model, group)
                logits = rec.pop("_logits")
                if len(logits) != len(group) or rec["paid_rows"] > 512:
                    raise ValueError("invalid packed Gemma decoder bill")
                outputs.extend(zip(group, logits))
                receipts.append(rec)
        for c, logit in outputs:
            c.logits = logit
        for c in calls:
            c.done.set()
        deadline = time.monotonic() + 120
        for thread in threads.values():
            thread.join(timeout=max(0, deadline-time.monotonic()))
        if failures:
            raise RuntimeError(f"Gemma candidate Q{failures[0][0]} failed") from failures[0][1]
        if any(t.is_alive() for t in threads.values()) or set(results) != set(active):
            raise RuntimeError("Gemma projection did not settle")
        return results, receipts
    finally:
        coordinator.cancelled.set()
        for c in calls:
            if not c.done.is_set():
                c.error = RuntimeError("Gemma sibling group cancelled")
                c.done.set()
        deadline = time.monotonic() + 2
        for q, thread in threads.items():
            thread.join(timeout=max(0, deadline-time.monotonic()))
            if not thread.is_alive():
                requests[q]._response_batch = None


def scan_batched(mother, state, meter, special=None):
    import torch
    from .gemma_formal import bill, delivered_delta, response_state
    from .gemma_response import (
        B, Coordinator, OFFERS, _forward_group, _partition, arm_detail, capture_rows,
        state_equal)

    eligible = state["open_legal"]
    if eligible is None and not state["tail_usable"]:
        raise ValueError("cannot drop Q512 for an unknown gate")
    offers = OFFERS if eligible or state["tail_usable"] else OFFERS[:4]
    old_enabled = meter.enabled
    meter.enabled = False
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=[mother.model.device]):
            before = deepcopy(mother, {id(mother.model): mother.model})
            branches, arms = {}, {}
            for q in offers:
                req = deepcopy(mother, {id(mother.model): mother.model})
                if response_state(req, eligible, special)["fingerprint"] != state["fingerprint"]:
                    raise RuntimeError("candidate snapshot differs from its mother")
                req.fixed_q = q
                branches[q] = req
                arms[str(q)] = dict(q=q, status="discarded_after_one_decision", events=[],
                                    details=[], physical_calls=[], physical_encoder_calls=[],
                                    no_suffix=True)
            active = dict(branches)
            shared = []
            while active:
                before_rows = {q: capture_rows(req) for q, req in active.items()}
                before_lengths = {q: len(req.tokens) for q, req in active.items()}
                coord = Coordinator(mother.model, len(active))
                events, calls = project_round(coord, active, partition=_partition,
                                              forward=_forward_group, torch=torch)
                for call in coord.encoder_calls:
                    arms[str(call["offer"])]["physical_encoder_calls"].append(call)
                continuing = {}
                for c in calls:
                    ident = len(shared)
                    c["group_id"] = ident
                    shared.append(c)
                    for q, width in zip(c["lanes"], c["widths"]):
                        arms[str(q)]["physical_calls"].append(dict(c, lane_used_rows=width))
                for q, event in events.items():
                    req = active[q]
                    entry = arms[str(q)]
                    entry["events"].append(event)
                    entry["details"].append(arm_detail(req, before_rows[q], event, before_lengths[q]))
                    if event.get("rebuild_remaining", 0) > 0:
                        if q >= B or len(entry["events"]) >= (B + q - 1) // q:
                            raise RuntimeError("nonterminating new-epoch rebuild")
                        continuing[q] = req
                active = continuing
            torch.cuda.synchronize(mother.model.device)
            if not state_equal(mother, before):
                raise RuntimeError("candidate changed its mother")
            for q, req in branches.items():
                entry = arms[str(q)]
                entry["work"] = bill(entry["events"])
                entry["dN"] = delivered_delta(mother, req, special)
                entry["final_status"] = req.status
                decoded, encoded = entry["physical_calls"], entry["physical_encoder_calls"]
                if (len(decoded) != entry["work"]["decoder_f"] or
                        sum(c["lane_used_rows"] for c in decoded) != entry["work"]["decoder_q"]):
                    raise RuntimeError(f"Q{q} logical F/Q differs from packed decoder work")
                if (len(encoded) != entry["work"]["encoder_f"] or any(c["first"] for c in encoded) or
                        sum(c["rows"] for c in encoded) != entry["work"]["encoder_q"]):
                    raise RuntimeError(f"Q{q} logical F/Q differs from actual encoder work")
            return dict(state=state, offers=list(offers), arms=arms, mother_unchanged=True,
                        shared_physical_calls=shared)
    finally:
        meter.enabled = old_enabled
