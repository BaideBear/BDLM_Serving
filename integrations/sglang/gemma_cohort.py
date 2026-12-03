"""Run a fixed cohort without rewriting the frozen request's synchronous step()."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import time

import torch

from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, build_plan, is_canonical_plan
from bdlm_serving.runtime.mixedq_gemma_packed import GemmaConditioningRows
from .gemma_expert_groups import expert_groups, install_expert_groups
from .gemma_fixed import open_fixed_runner_request
from .gemma_runner import GemmaForwardPayload, make_forward_batch


class _Exchange:
    """Exactly one decoder projection per frozen step; propagate both kinds of failure."""

    def reset(self):
        self.ready, self.reply = Future(), Future()

    def __call__(self, payload, ids):
        self.ready.set_result((payload, ids))
        return self.reply.result()

    def advance(self, req, stream, offer=None):
        try:
            with torch.inference_mode(), (torch.cuda.stream(stream) if stream is not None else nullcontext()):
                event = req.step() if offer is None else req.step(offer)
            if not self.ready.done():
                raise RuntimeError("frozen step returned before projection")
            return event
        except BaseException as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            raise


def pack_wave(submissions):
    """Combine independently selected real rows, including row-wise self-conditioning."""
    if not submissions:
        raise ValueError("expected nonempty frozen cohort")
    payloads, inputs = zip(*submissions)
    if any(len(p.plan.receipt.requests) != 1 for p in payloads):
        raise ValueError("expected one request per submission")
    plan = build_plan(GemmaReceipt(tuple(p.plan.receipt.requests[0] for p in payloads)))
    if tuple((g.request_id, g.kind, g.query_positions) for g in plan.groups) != tuple(
            (g.request_id, g.kind, g.query_positions) for p in payloads for g in p.plan.groups):
        raise ValueError("frozen sampler requires request/head/tail order")
    caches = {k: v for p in payloads for k, v in p.encoder_caches.items()}
    ref = next((p.conditioning for p in payloads if p.conditioning is not None), None)
    sc = mask = None
    if isinstance(ref, GemmaConditioningRows):
        borrowed = []
        for payload in payloads:
            rows = payload.conditioning
            if rows is None:
                borrowed.extend((None,)*payload.plan.flat_size)
            elif isinstance(rows, GemmaConditioningRows) and payload.conditioning_mask is None:
                borrowed.extend(rows.values)
            else:
                raise ValueError("cannot mix dense and borrowed Gemma conditioning")
        sc = GemmaConditioningRows(tuple(borrowed))
    elif ref is not None:
        lengths = [p.plan.flat_size for p in payloads]
        sc = torch.cat([p.conditioning if p.conditioning is not None else
                        ref.new_zeros((n, ref.shape[1])) for p, n in zip(payloads, lengths)])
        if any(p.conditioning is None or p.conditioning_mask is not None for p in payloads):
            mask = torch.cat([p.conditioning_mask if p.conditioning_mask is not None else
                              torch.full((n,), p.conditioning is not None, dtype=torch.bool, device=ref.device)
                              for p, n in zip(payloads, lengths)])
    return GemmaForwardPayload(plan, caches, sc, mask), torch.cat(inputs)


def _tick(runner, active, executor, stream, observe_plan=None, *, validate_logits=False, timing=None, offers=None,
          expert_backend="hf_grouped"):
    lanes, futures, submissions = [], [], []
    try:
        # Only one host request advances at a time; a parked thread retains its
        # frozen stack. All device ops use the same stream, including commit.
        for i, (req, adapter, lane) in enumerate(active):
            lane.reset()
            lanes.append(lane)
            futures.append(executor.submit(lane.advance, req, stream, None if offers is None else offers[i]))
            submissions.append(lane.ready.result())
        if timing and timing.detail:
            timing.mark("request_selection_and_wait")
        payload, ids = pack_wave(submissions)
        observation = observe_plan(payload.plan) if observe_plan is not None else None
        batch = make_forward_batch(payload, ids)
        shapes = tuple(p.plan.group_qlens for p, _ in submissions)
        model = runner.model.hf_model
        if timing and timing.detail:
            timing.mark("pack_and_build_forward_batch")
        with expert_groups(model, shapes, backend=expert_backend) as stats:
            if timing:
                output, graph = timing.call(runner.forward, batch, skip_attn_backend_init=True)
            else:
                output, graph = runner.forward(batch, skip_attn_backend_init=True)
        if timing and timing.detail:
            timing.mark("model_submit")
        logits = output.full_logits
        if graph or logits is None or logits.shape != (payload.plan.flat_size, model.config.text_config.vocab_size):
            raise RuntimeError("invalid packed frozen logits")
        if validate_logits:
            bounds = torch.aminmax(logits)
            if not (torch.isfinite(bounds.min) & torch.isfinite(bounds.max)).item():
                raise RuntimeError(f"non-finite packed Gemma logits for {[a.rid for _, a, _ in active]}")
        if timing and timing.detail:
            timing.mark("logit_checks")
        lengths = [sum(shape) for shape in shapes]
        events = []
        for lane, future, rows in zip(lanes, futures, logits.split(lengths)):
            lane.reply.set_result(rows)
            event = future.result()
            if event["decoder_F"] != 1 or event["q"] != event["decoder_Q"] or event["q"] != rows.shape[0]:
                raise RuntimeError("sampler and projection bill disagree")
            events.append(event)
        if timing and timing.detail:
            timing.mark("sample_and_commit")
        bill = dict(request_ids=[a.rid for _, a, _ in active], actual_q=lengths,
                    group_q=list(stats.group_qlens), expert_calls=stats.expert_group_calls)
        if observation is not None:
            bill["plan_observation"] = observation
            bank = runner.model._packed_decoder
            bill["canonical_plan_reused"] = bank.reuse_canonical_plan and is_canonical_plan(payload.plan)
            bill["encoder_requirements_shared"] = bank.share_encoder_requirements
        return events, bill
    finally:
        for lane in lanes:
            if not lane.reply.done():
                lane.reply.set_exception(RuntimeError("cohort aborted; discard all touched KV"))
        # Completed futures may retain full-vocabulary tensors for the entire
        # wave. Do not let an early EOS pin the old wave's storage.
        for f in futures:
            try:
                f.result()
            except BaseException:
                pass  # The original exception propagates from the try block.
        for lane in lanes:
            lane.ready = lane.reply = None


@torch.inference_mode()
def run_fixed_cohort(runner, specs, *, observe_plan=None, arrival_ticks=None, arrival_ms=None,
                     max_active=None, validate_logits=False):
    """Each spec is (unique request ID, HF inputs, fixed Q, seed, cap); no budget policy."""
    specs = tuple(specs)
    if not specs or len({s[0] for s in specs}) != len(specs):
        raise ValueError("expected unique active request IDs")
    model = runner.model.hf_model
    install_expert_groups(model)
    if arrival_ms is not None and arrival_ticks is not None:
        raise ValueError("pick one arrival clock")
    if arrival_ms is not None:
        arrival_ticks = arrival_ms
    if arrival_ticks is None:
        arrival_ticks = (0,) * len(specs)
    if (len(arrival_ticks) != len(specs) or any(type(tick) is not int or tick < 0 for tick in arrival_ticks)
            or tuple(sorted(arrival_ticks)) != tuple(arrival_ticks)):
        raise ValueError("expected one ordered nonnegative arrival tick per Gemma request")
    pending = deque(zip(arrival_ticks, specs))
    if max_active is not None and (type(max_active) is not int or max_active < 1):
        raise ValueError("max_active must be a positive integer")
    active_limit = max_active or len(specs)
    free = deque(range(active_limit))
    # Limit the resident bank by admitted concurrency even during a long run.
    if max_active is not None:
        slab_rows = max(data["input_ids"].shape[-1] + cap for _, data, _, _, cap in specs)
        bank = runner.model._packed_decoder
        bank._reserve(slab_rows * active_limit)
    start = 0
    live, histories, waves, owners = [], {}, [], {}
    before = runner.forward_pass_id
    stream = torch.cuda.current_stream(model.device)
    tick = 0
    host_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=active_limit) as executor:
        while live or pending:
            if arrival_ms is not None:
                now = (time.monotonic() - host_start) * 1000
                if not live and pending[0][0] > now:
                    time.sleep((pending[0][0] - now) / 1000)
                    now = (time.monotonic() - host_start) * 1000
            else:
                if not live:
                    tick = max(tick, pending[0][0])
                now = tick
            added = []
            while pending and pending[0][0] <= now and len(live) < active_limit:
                offered, (rid, data, q, seed, cap) = pending.popleft()
                if max_active is not None:
                    owners[rid] = free.popleft()
                    start = owners[rid] * slab_rows
                lane = _Exchange()
                req, adapter = open_fixed_runner_request(runner, data, request_id=rid, q=q, seed=seed,
                                                          cap=cap, slot_base=start, exchange=lane)
                if max_active is None:
                    start += req.origin + cap
                elif req.origin + cap > slab_rows:
                    raise RuntimeError("Gemma prompt/cap exceeded its private slab")
                live.append((req, adapter, lane))
                histories[rid] = dict(trace=[], offer=q)
                if arrival_ms is not None:
                    histories[rid].update(arrival_ms=offered, admitted_ms=now, prompt_q=req.origin)
                added.append(rid)
            if not live:
                continue
            if len(waves) >= 1024 * len(specs):
                raise RuntimeError("frozen cohort did not finish")
            events, bill = _tick(runner, live, executor, stream, observe_plan, validate_logits=validate_logits)
            waves.append(bill)
            next_live = []
            for (req, adapter, lane), event in zip(live, events):
                h = histories[adapter.rid]
                h["trace"].append(event)
                if req.status == "ready":
                    next_live.append((req, adapter, lane))
                elif req.status == "done":
                    tokens = list(req.tokens)
                    h.update(tokens=tokens, stop="eos" if tokens and tokens[-1] in req.eos else "cap",
                             runner_calls=adapter.calls)
                    if max_active is not None:
                        bank.release_request(adapter.rid, adapter.start, adapter.start+slab_rows)
                        free.append(owners.pop(adapter.rid))
                    if arrival_ms is not None:
                        h["finished_ms"] = (time.monotonic() - host_start) * 1000
                else:
                    raise RuntimeError(f"frozen request ended with status {req.status}")
            live = next_live
            bill.update(tick=tick, admitted=added)
            tick += 1
    if runner.forward_pass_id-before != len(waves):
        raise RuntimeError("hidden or missing packed decoder call")
    if owners:
        raise RuntimeError("Gemma resident slab ownership leaked")
    return dict(waves=waves, requests=histories, model_runner_forward_calls=len(waves))
