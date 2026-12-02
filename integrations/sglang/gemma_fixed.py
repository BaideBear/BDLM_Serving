"""Projection adapter for the serial frozen Gemma Request v1 on a packed SRT runner."""
from __future__ import annotations

import torch

from bdlm_serving.runtime.mixedq_gemma import GemmaRequestReceipt, GemmaReceipt, build_plan
from bdlm_serving.runtime.mixedq_plan import ResidentSlot, TailState, WriteSlot
from .gemma_runner import GemmaForwardPayload, make_forward_batch


class FixedRequestForward:
    """One request, private address range. An exception ends this request."""

    def __init__(self, runner, request_id, slot_base=0, *, exchange=None, slots=None):
        if not request_id or type(slot_base) is not int or slot_base < 0:
            raise ValueError("expected a request ID and a nonnegative private slot base")
        self.runner, self.rid, self.start = runner, request_id, slot_base
        self.exchange = exchange
        self.slots = None if slots is None else tuple(slots)
        if self.slots is not None and (not self.slots or min(self.slots) < 1
                                       or len(self.slots) != len(set(self.slots))):
            raise ValueError("expected distinct positive SGLang KV slots")
        self.bank = self.cache = self.ordinal = None
        self.calls = []

    def project(self, req, states, positions):
        from experiments.t2t.serving_slots.gemma_fixed_dual import B

        base = req.origin + B * req.ordinal
        positions = tuple(positions)
        if (not positions or positions != tuple(sorted(set(positions)))
                or len(positions) > req.fixed_q or len(states) not in (1, 2)
                or tuple(s.ordinal for s in states) != tuple(range(req.ordinal, req.ordinal+len(states)))
                or not base <= positions[0] <= positions[-1] < base + B*len(states)
                or req.cache.get_seq_length() != base):
            raise ValueError("invalid frozen Gemma projection/boundary")
        new = self.ordinal != req.ordinal
        if new and (req.bank.live or self.ordinal is not None and
                    (req.ordinal != self.ordinal+1 or req.bank is self.bank)):
            raise ValueError("a new encoder epoch requires a fresh canvas bank")
        if not new and (req.cache is not self.cache or req.bank is not self.bank):
            raise ValueError("encoder or canvas replaced within an epoch")
        epoch = req.ordinal+1
        live = set(req.bank.live)
        dirty = {req.origin + B*s.ordinal+i for s in states for i in s.rows.dirty}
        # On tail promotion the sampler can carry debt but the *physical*
        # old-epoch canvas is gone. The full rebuild must still pay that debt.
        if not dirty.issubset(positions):
            raise ValueError("frozen fixed offer did not cover mandatory dirty positions")
        if not new and not dirty.issubset(live):
            raise ValueError("dirty canvas row not in the physical resident set")
        dual = len(states) == 2
        # The frozen offer survives promotion even at the final canvas. It
        # does not authorize a second physical block beyond the request cap.
        physical_plan_q = min(req.fixed_q, len(states)*B)
        if self.slots is None:
            slots = range(self.start, self.start + base + B*len(states))
        else:
            slots = self.slots
            if len(slots) != req.origin + req.max_new_tokens:
                raise ValueError("SGLang KV lease differs from the request's physical span")
        residents = tuple(ResidentSlot(i, slots[i], epoch, read_only=True) for i in range(base))
        residents += tuple(ResidentSlot(i, slots[i], epoch, dirty=i in dirty) for i in sorted(live))
        r = GemmaRequestReceipt(
            self.rid, physical_plan_q, positions, base, base+B, base, epoch,
            tuple(WriteSlot(p, slots[p]) for p in positions), residents,
            tail_state=TailState.OPEN if dual else TailState.CLOSED, tail_end=base+2*B if dual else None)
        plan = build_plan(GemmaReceipt((r,)))
        if plan.flat_positions != positions:
            raise RuntimeError("packed order differs from the frozen sampler's absolute row order")
        ids, histories = [], []
        for state in states:
            off = req.origin+B*state.ordinal
            local = [p-off for p in positions if off <= p < off+B]
            if local:
                ids.append(state.sampler.ids[0, local])
                histories.extend(state.sampler.sc.get(i) for i in local)
        inputs = torch.cat(ids)
        valid = [h is not None for h in histories]
        sc = mask = None
        if any(valid):
            zero = None if all(valid) else torch.zeros_like(next(h for h in histories if h is not None))
            sc = torch.stack([h if h is not None else zero for h in histories])
            if not all(valid):
                mask = torch.tensor(valid, dtype=torch.bool, device=inputs.device)
        payload = GemmaForwardPayload(plan, {self.rid: req.cache} if new else {}, sc, mask)
        if self.exchange is None:
            batch = make_forward_batch(payload, inputs)
            output, graph = self.runner.forward(batch, skip_attn_backend_init=True)
            logits = output.full_logits
        else:
            if dual and plan.group_qlens != (B, B):
                raise ValueError("frozen dual Gemma requires two full canvas expert groups")
            logits, graph = self.exchange(payload, inputs), False
        if graph or logits is None or logits.shape != (len(positions), req.model.config.text_config.vocab_size):
            raise RuntimeError("incomplete frozen Gemma runner projection")
        req.bank.live = sorted(live.union(positions))
        self.ordinal, self.bank, self.cache = req.ordinal, req.bank, req.cache
        self.calls.append(dict(epoch=epoch, encoder_import=new, group_q=plan.group_qlens,
                               offer_q=req.fixed_q, physical_plan_q=physical_plan_q,
                               actual_q=len(positions)))
        return logits.unsqueeze(0)


def open_fixed_runner_request(runner, data, *, request_id, q, seed, cap, slot_base=0, exchange=None, slots=None):
    from experiments.t2t.serving_slots.gemma_fixed_dual import AblationRequest
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import CombinedRequest

    adapter = FixedRequestForward(runner, request_id, slot_base, exchange=exchange, slots=slots)

    if exchange is not None:
        # The single-request dual expert scope cannot span a rendezvous.
        # Its grouped dispatch and checks run once around the packed model call.
        class WaveRequest(CombinedRequest):
            def _project(self, states, positions):
                return adapter.project(self, states, positions)

        return WaveRequest(runner.model.hf_model, data, q=q, seed=seed, cap=cap), adapter

    class RunnerLeaf(AblationRequest):
        def _project(self, states, positions):
            return adapter.project(self, states, positions)

    # Preserve CombinedRequest._project, which applies and audits the separate
    # head/tail expert calls. Only its super()._project dispatch changes.
    class RunnerRequest(CombinedRequest, RunnerLeaf):
        pass

    return RunnerRequest(runner.model.hf_model, data, q=q, seed=seed, cap=cap), adapter
