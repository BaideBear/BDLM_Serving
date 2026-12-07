"""Execute live Mixed-Q allocations through one packed SGLang Gemma decoder call."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from bdlm_serving.runtime.mixedq_budget_solver import Action
from .mixedq_policy import archived_default_offer
from .mixedq_quotes import B, head_snapshot, mud, opening_signal, quote_menu
from .native_fifo import NativeResult, NativeWave


@dataclass
class Lane:
    source: object
    slot: int
    live: tuple
    signal: bool = False
    m2t: int = 0
    q: int = 0
    forwards: int = 0
    enc_f: int = 0
    enc_q: int = 0
    visited: set = field(default_factory=set)


def first_block_menu(quotes, req, visited):
    if req.ordinal not in visited:
        only = tuple(x for x in quotes if x.offer == B and x.sample and
                     x.positions == tuple(range(req.origin + B*req.ordinal, req.origin + B*(req.ordinal+1))))
        if len(only) != 1:
            raise RuntimeError("new Gemma head lacks a full sampled Q256 quote")
        return only
    # Do not create a successor on a writeback-only forward. Joint sampling
    # still charges the new block's B rows as part of the legal 2B action.
    return tuple(x for x in quotes if x.offer != 2*B or req.ordinal+1 in visited or x.sample)


def check_first_parts(lane, event, ledger):
    for part in event["parts"]:
        ordinal = part["ordinal"]
        if not part["rows"] or ordinal in lane.visited:
            continue
        if set(part["rows"]) != set(range(B)) or set(part["sampled"]) != set(range(B)):
            raise RuntimeError("first Gemma block projection must sample every physical row")
        lane.visited.add(ordinal)
        ledger.update(first_blocks=1, first_rows=B, first_m2t=len(part["admitted"]),
                      request_first_blocks=int(ordinal == 0))


def planner_input(quotes, coords, atlas):
    by_offer = {q.offer: q for q in quotes}
    default = by_offer[archived_default_offer(B, by_offer)]
    mandatory = not any(q.sample for q in quotes)
    menu = []
    for q in quotes:
        if mandatory and q.offer != default.offer:
            continue
        gain = 0.
        if q.sample:
            estimate = atlas.estimate(*coords, q.offer)
            if estimate is None:
                continue
            gain = estimate["m2t"]
        menu.append(Action(q.offer, len(q.positions), gain, q.flags))
    if not menu:
        raise RuntimeError("no eligible measured response or close action")
    return menu, Action(default.offer, len(default.positions), 0., default.flags)


class MixedQBackend:
    def __init__(self, runner, *, max_active, span, special_ids, atlas, policy, first_block_full=False):
        import torch
        from integrations.sglang.gemma_expert_groups import install_expert_groups, validate_expert_backend

        self.runner, self.atlas, self.policy = runner, atlas, policy
        self.first_block_full = first_block_full
        self.max_active, self.span = max_active, span
        self.special_ids = set(special_ids)
        self.free = deque(range(max_active))
        self.executor = ThreadPoolExecutor(max_workers=max_active)
        self.stream = torch.cuda.current_stream(runner.model.hf_model.device)
        self.identity = dict(backend="mixedq_sglang_gemma", policy="edge-r2-quoted-default-v2",
                             experts="sglang_fused_tanh", sliding="flashinfer_fa2", full="sglang_triton")
        if first_block_full:
            self.identity["first_block_forward"] = "full_B_with_sampling"
        self.offers = Counter()
        self.planning = Counter()
        validate_expert_backend(runner.model.hf_model, self.identity["experts"])
        install_expert_groups(runner.model.hf_model)
        bank = runner.model._packed_decoder
        bank._reserve(span * max_active)

    def open(self, request):
        import torch
        from integrations.sglang.gemma_cohort import _Exchange
        from integrations.sglang.gemma_fixed import open_fixed_runner_request

        if len(request.input_ids) + request.max_new_tokens > self.span or not self.free:
            raise ValueError("request exceeds Gemma serving slot reservation")
        slot = self.free.popleft()
        try:
            lane = _Exchange()
            ids = torch.tensor([request.input_ids], device=self.stream.device)
            req, adapter = open_fixed_runner_request(
                self.runner, {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                request_id=request.rid, seed=request.seed, cap=request.max_new_tokens,
                q=B, dynamic=True, exchange=lane, slot_base=slot * self.span)
            return Lane(request, slot, (req, adapter, lane))
        except BaseException:
            self.free.appendleft(slot)
            raise

    def advance(self, active):
        from integrations.sglang.gemma_cohort import _tick

        menus, defaults, projections, before = [], [], [], []
        for lane in active:
            req = lane.live[0]
            quotes = quote_menu(req, lane.signal)
            if self.first_block_full:
                quotes = first_block_menu(quotes, req, lane.visited)
            before.append(head_snapshot(req))
            coords = mud(req)
            projections.append({x.offer: x for x in quotes})
            menu, default = planner_input(quotes, coords, self.atlas)
            menus.append(menu)
            defaults.append(default)
        selected = self.policy.plan_menus(menus, quoted_defaults=defaults, rids=[x.source.rid for x in active])
        for decision, opt in zip(selected["actions"], projections, strict=True):
            quote = opt[decision["offer"]]
            if (decision["quoted_rows"], decision["flags"]) != (len(quote.positions), quote.flags):
                raise RuntimeError("selected rows/flags differ from physical quote")
        offers = [a["offer"] for a in selected["actions"]]
        previous = self.runner.forward_pass_id
        events, bill = _tick(self.runner, [x.live for x in active], self.executor,
                             self.stream, offers=offers, expert_backend=self.identity["experts"])
        if self.runner.forward_pass_id != previous + 1:
            raise RuntimeError("expected one physical decoder call")
        h = selected.get("headroom", {})
        self.planning.update(waves=1, fallback_waves=int(selected["fallback_reason"] is not None),
                             upgraded_waves=int(bool(h.get("changed"))), upgraded_requests=h.get("changed", 0),
                             zero_gain_upgrades=h.get("zero", 0), base_rows=selected["base_actual_q"],
                             additional_rows=selected["actual_q"] - selected["base_actual_q"])
        finished, total_m2t = [], 0
        for lane, state, opt, offer, event, charged in zip(
                active, before, projections, offers, events, bill["actual_q"], strict=True):
            req, adapter, _ = lane.live
            if tuple(event["positions"]) != opt[offer].positions or charged != len(opt[offer].positions):
                raise RuntimeError("real Gemma projection differs from selected physical quote")
            if self.first_block_full:
                check_first_parts(lane, event, self.planning)
            n = sum(len(p["admitted"]) for p in event["parts"])
            total_m2t += n
            lane.m2t += n
            lane.q += charged
            lane.forwards += 1
            lane.enc_f += event["encoder_F"]
            lane.enc_q += event["encoder_Q"]
            self.offers[offer] += 1
            lane.signal = opening_signal(state, req)
            if req.status == "done":
                ids = tuple(req.tokens)
                finished.append(NativeResult(
                    adapter.rid, ids, sum(i not in self.special_ids for i in ids),
                    "eos" if ids and ids[-1] in req.eos else "cap", lane.forwards, lane.q,
                    lane.enc_f, lane.enc_q, len(lane.source.input_ids), lane.m2t))
            elif req.status != "ready":
                raise RuntimeError(f"unfinished Gemma state {req.status}")
        self.synchronize()
        return NativeWave(tuple(finished), sum(bill["actual_q"]), (len(active),), total_m2t)

    def synchronize(self):
        self.stream.synchronize()

    def release(self, lane):
        self.runner.model._packed_decoder.release_request(
            lane.source.rid, lane.slot * self.span, (lane.slot + 1) * self.span)
        self.free.append(lane.slot)

    def close(self):
        self.executor.shutdown(wait=True)
