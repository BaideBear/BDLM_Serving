"""Frozen DiffusionGemma requests in SGLang's TP1 synchronous service loop."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
import hashlib
import json
import os
import time

import torch

from bdlm_serving.runtime.mixedq_budget_input import BudgetTrace, InvalidBudgetVector, ReadyBudget, align_vector
from bdlm_serving.runtime.mixedq_gemma import (
    GEMMA_BLOCK, GEMMA_DYNAMIC_CONTRACT, GEMMA_MAX_QUERY_ROWS, GEMMA_TIERS,
)
from bdlm_serving.runtime.mixedq_scheduler import BUDGET_FIELD, reject_ingress, request_controls
from bdlm_serving.runtime.mixedq_timing import WaveTiming
from .gemma_cohort import _Exchange, _tick
from .gemma_entry import DiffusionGemmaForBlockDiffusion
from .gemma_expert_groups import install_expert_groups, validate_expert_backend
from .gemma_fixed import open_fixed_runner_request


SEED_FIELD = "bdlm_seed"
TIERS = GEMMA_TIERS
CAPS = range(256, 2049, 256)


def validate_extent(ids, cap, prompt_limit, request_limit):
    if type(cap) is not int or cap not in CAPS:
        raise ValueError("DiffusionGemma max_new_tokens must be a multiple of 256 in [256, 2048]")
    if not ids or len(ids) > prompt_limit or len(ids) + cap >= request_limit:
        raise ValueError("DiffusionGemma request exceeds the configured prompt or reserved KV limit")


@dataclass
class _Live:
    srt: object
    frozen: object
    adapter: object
    lane: _Exchange
    lease: torch.Tensor
    query_upper_bound: int


class GemmaScheduler:
    def __init__(self, scheduler, trace=None):
        args = scheduler.server_args
        self.scheduler = scheduler
        self.runner = scheduler.tp_worker.model_runner
        if (type(self.runner.model) is not DiffusionGemmaForBlockDiffusion
                or (args.tp_size, args.pp_size, args.dp_size, args.ep_size) != (1, 1, 1, 1)
                or args.device != "cuda" or args.attention_backend != "torch_native" or args.page_size != 1
                or args.enable_multimodal or args.skip_tokenizer_init or args.enable_lora
                or not args.disable_cuda_graph or args.enable_piecewise_cuda_graph
                or not args.disable_radix_cache or not args.disable_overlap_schedule
                or not args.disable_hybrid_swa_memory or args.enable_memory_saver
                or scheduler.enable_overlap or scheduler.enable_pdmux or scheduler.require_mlp_sync
                or not scheduler.spec_algorithm.is_none() or scheduler.dllm_config is not None
                or args.disaggregation_mode != "null" or scheduler.enable_priority_scheduling
                or scheduler.enable_hierarchical_cache or scheduler.max_running_requests < 1):
            raise ValueError("Gemma requires TP1 eager text service, standard page-one allocation and private KV")
        self.model = self.runner.model.hf_model
        self.expert_backend = os.environ.get("BDLM_MIXEDQ_GEMMA_EXPERTS", "hf_grouped")
        validate_expert_backend(self.model, self.expert_backend)
        cfg = self.model.config
        self.vocab = cfg.text_config.vocab_size
        self.forbidden = {cfg.text_config.pad_token_id, cfg.image_token_id, cfg.boi_token_id, cfg.eoi_token_id}
        self.requests = scheduler.req_to_token_pool
        self.kv = scheduler.token_to_kv_pool_allocator
        self.capacity = dict(request_rows=self.requests.available_size(), kv_slots=self.kv.available_size())
        self.bank = self.runner.model._packed_decoder
        # Native slot zero is reserved; the typed Gemma backing uses the same
        # real SGLang slot IDs for every layer, with the correct layer geometry.
        self.bank._reserve(self.capacity["kv_slots"] + 1)
        route = self.bank.route
        self.backend = f"{route.sliding}/{route.full}"
        self.live = {}
        self.turn = 0
        self.trace = open(trace, "x", buffering=1) if trace else None
        self.audit_optimus_layout = os.environ.get("BDLM_MIXEDQ_OPTIMUS_LAYOUT_AUDIT") == "1"
        if self.audit_optimus_layout and not self.trace:
            raise ValueError("Gemma Optimus layout audit requires a trace destination")
        budget_path = os.environ.get("BDLM_MIXEDQ_BUDGET_TRACE")
        if budget_path and not trace:
            raise ValueError("external budget replay requires an execution trace")
        self.budget_source = BudgetTrace.from_file(budget_path, TIERS) if budget_path else None
        contract = self.budget_source.request_contract if self.budget_source else None
        if contract not in (None, GEMMA_DYNAMIC_CONTRACT):
            raise ValueError(f"unsupported DiffusionGemma request contract {contract!r}")
        self.dynamic = contract == GEMMA_DYNAMIC_CONTRACT
        self.decoder_wave = 0
        self.timing = WaveTiming.from_environment(trace, self.model.device)
        self.audit = os.environ.get("BDLM_MIXEDQ_FROZEN90") == "1"
        if self.audit and not self.trace:
            raise ValueError("Frozen Gemma audit needs a trace destination")
        self.encoder_calls = []
        if self.audit:
            self.model.model.encoder.register_forward_pre_hook(self._observe_encoder, with_kwargs=True)
        install_expert_groups(self.model)
        self.executor = ThreadPoolExecutor(max_workers=scheduler.max_running_requests)

    @property
    def active(self):
        return bool(self.live)

    def reject_unsupported_ingress(self, request):
        # The stock scheduler clamps max_new_tokens below its own limit.
        # Reject oversized input here so it cannot silently change a frozen cap.
        try:
            if request.mm_inputs is not None:
                raise ValueError("DiffusionGemma Mixed-Q only accepts text")
            validate_extent(request.input_ids, request.sampling_params.max_new_tokens,
                            self.scheduler.max_req_input_len, self.scheduler.max_req_len)
        except ValueError as exc:
            return reject_ingress(self.scheduler, request, str(exc))
        return reject_ingress(self.scheduler, request)

    def _record(self, **row):
        if self.trace:
            print(json.dumps(dict(turn=self.turn, backend=self.backend, monotonic_ns=time.monotonic_ns(),
                                  **row)), file=self.trace)

    def _observe_encoder(self, _module, _args, kwargs):
        ids = kwargs["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError("unexpected Gemma native encoder input geometry")
        self.encoder_calls.append(ids.shape[-1])

    def _pool(self):
        free = dict(request_rows=self.requests.available_size(), kv_slots=self.kv.available_size())
        if free != dict(request_rows=self.capacity["request_rows"] - len(self.live),
                        kv_slots=self.capacity["kv_slots"] - sum(x.lease.numel() for x in self.live.values())):
            raise RuntimeError("Gemma SGLang request and KV lease ledger diverged")
        return free

    def _controls(self, req):
        options = request_controls(req, SEED_FIELD)
        q, seed = options.get(BUDGET_FIELD, 256), options.get(SEED_FIELD, 20261202)
        if type(q) is not int or q not in TIERS or type(seed) is not int or not 0 <= seed < (1 << 63):
            raise ValueError("Gemma requires a registered Q budget and a nonnegative integer seed below 2^63")
        ids = req.origin_input_ids
        if any(not 0 <= tok < self.vocab or tok in self.forbidden for tok in ids):
            raise ValueError("Gemma prompt must contain only unpadded text token IDs")
        cap = req.sampling_params.max_new_tokens
        validate_extent(ids, cap, min(self.scheduler.max_prefill_tokens, self.scheduler.max_req_input_len),
                        min(self.requests.max_context_len, self.scheduler.max_req_len))
        if req.rid in self.live:
            raise ValueError("Gemma request ID is already active")
        return q, seed, cap

    def _open(self, req, q, seed, cap, query_upper_bound):
        n = len(req.origin_input_ids)
        row, = self.requests.alloc(1)
        lease = None
        try:
            lease = self.kv.alloc(n + cap)
            if lease is None:
                raise RuntimeError("SGLang KV allocator declined a reserved Gemma lease")
            req.req_pool_idx = row
            self.requests.write((row, slice(0, n+cap)), lease.int())
            ids = torch.tensor([req.origin_input_ids], dtype=torch.long, device=self.model.device)
            req.time_stats.prefill_start_time_host = time.perf_counter()
            lane = _Exchange()
            frozen, adapter = open_fixed_runner_request(
                self.runner, dict(input_ids=ids, attention_mask=torch.ones_like(ids)),
                request_id=req.rid, q=q, seed=seed, cap=cap, exchange=lane, slots=lease.tolist(),
                dynamic=self.dynamic,
            )
            return _Live(req, frozen, adapter, lane, lease, query_upper_bound)
        except BaseException:
            if lease is not None:
                self.requests.req_to_token[row, :n+cap].zero_()
                self.kv.free(lease)
            self.requests.free(row)
            req.req_pool_idx = None
            raise

    def _admit(self):
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        queue = self.scheduler.waiting_queue
        prompt_room = self.scheduler.max_prefill_tokens
        query_room = GEMMA_MAX_QUERY_ROWS - sum(x.query_upper_bound for x in self.live.values())
        added = []
        while queue and len(self.live) < self.scheduler.max_running_requests:
            req = queue[0]
            if req.to_finish is not None:
                req.finished_reason, req.to_finish = req.to_finish, None
            if not req.finished():
                try:
                    q, seed, cap = self._controls(req)
                    query_upper_bound = self.budget_source.max_offer(req.rid) if self.dynamic else q
                except ValueError as exc:
                    req.finished_reason = FINISH_ABORT(str(exc), status_code=HTTPStatus.BAD_REQUEST)
            if req.finished():
                queue.pop(0)
                self.scheduler.stream_output([req], False)
                continue
            n = len(req.origin_input_ids)
            if n + cap > self.kv.available_size() or n > prompt_room or query_upper_bound > query_room:
                break
            self.live[req.rid] = self._open(req, q, seed, cap, query_upper_bound)
            queue.pop(0)
            prompt_room -= n
            query_room -= query_upper_bound
            row = dict(rid=req.rid, q=n)
            if self.trace:
                row["prompt_ids_sha256"] = hashlib.sha256(json.dumps(req.origin_input_ids).encode()).hexdigest()
                row["query_upper_bound"] = query_upper_bound
                if self.audit:
                    row.update(seed=seed, cap=cap)
            added.append(row)
        return added

    def _release(self, live):
        req = live.srt
        self.bank.release_slots(req.rid, live.adapter.slots)
        self.requests.req_to_token[req.req_pool_idx, :live.lease.numel()].zero_()
        self.kv.free(live.lease)
        self.requests.free(req.req_pool_idx)
        req.req_pool_idx = None
        del self.live[req.rid]

    def abort(self, rid, abort_all):
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        aborted = []
        for live in tuple(self.live.values()):
            req = live.srt
            if abort_all or req.rid.startswith(rid):
                self._release(live)
                req.finished_reason = FINISH_ABORT()
                aborted.append(req)
        if aborted:
            self._record(kind="abort", rids=[req.rid for req in aborted], pool=self._pool())
            self.scheduler.stream_output(aborted, False)

    def _parts(self, plan):
        parts = {}
        layout_cache = {}
        for g in plan.groups:
            k = {p.layer_type: len(p.visible_slots) for p in g.layer_reads}
            part = dict(kind=g.kind, q=g.actual_q, k=k["full_attention"],
                        sliding_k=k["sliding_attention"], prefix=g.encoder_end)
            if self.audit_optimus_layout:
                from bdlm_serving.runtime.mixedq_optimus import OptimusLayoutBlocker, native_page_block_ids

                for read in g.layer_reads:
                    if read.layer_type != "full_attention":
                        continue
                    slots = read.visible_slots
                    if slots not in layout_cache:
                        try:
                            pages = native_page_block_ids(slots, 32)
                            reason = "page_outside_backing_view" if max(pages) >= self.bank._capacity//32 else None
                        except OptimusLayoutBlocker as exc:
                            reason = str(exc)
                        layout_cache[slots] = reason
                    reason = layout_cache[slots]
                    if reason:
                        break
                part["optimus_layout_blocker"] = reason
            parts.setdefault(g.request_id, []).append(part)
        return parts

    @torch.inference_mode()
    def tick(self):
        from sglang.srt.managers.schedule_batch import FINISH_LENGTH, FINISH_MATCHED_TOKEN, ScheduleBatch

        self.turn += 1
        self.encoder_calls.clear()
        try:
            added = self._admit()
            if not self.active:
                return False
            if added:
                self._record(kind="prefill", requests=added)
            if self.timing:
                self.timing.begin()
            live = tuple(self.live.values())
            reserved_rows = sum(x.query_upper_bound for x in live)
            budgets = ()
            if self.budget_source:
                ready = tuple(ReadyBudget(x.srt.rid, x.frozen.tick, x.frozen.fixed_q,
                                          x.frozen.tail is not None
                                          or x.frozen.ordinal+1 < x.frozen.max_new_tokens//GEMMA_BLOCK)
                              for x in live)
                vector = self.budget_source(self.decoder_wave, ready)
                budgets = align_vector(self.decoder_wave, ready, vector, TIERS)
                for x, state, grant in zip(live, ready, budgets, strict=True):
                    if grant.q > x.query_upper_bound:
                        raise InvalidBudgetVector(f"Q grant for {grant.rid!r} exceeds its admitted row bound")
                    if self.dynamic:
                        x.frozen.validate_offer(grant.q)
                    elif grant.q != state.initial_q:
                        raise InvalidBudgetVector(
                            f"frozen Gemma has no Q{state.initial_q}->Q{grant.q} transition for {grant.rid!r}")
            self.scheduler.cur_batch = ScheduleBatch(reqs=[x.srt for x in live])
            self.scheduler.forward_ct += 1
            physical_before = self.runner.forward_pass_id
            events, bill = _tick(self.runner, [(x.frozen, x.adapter, x.lane) for x in live], self.executor,
                                 torch.cuda.current_stream(self.model.device), self._parts if self.trace else None,
                                 timing=self.timing, validate_logits=self.audit,
                                 offers=tuple(g.q for g in budgets) if self.dynamic else None,
                                 expert_backend=self.expert_backend)
            if self.runner.forward_pass_id != physical_before + 1:
                raise RuntimeError("expected one physical Gemma decoder forward per scheduler wave")
            groups, finished = [], []
            terminal_ids = {}
            for i, (x, event) in enumerate(zip(live, events, strict=True)):
                req, state = x.srt, x.frozen
                call = x.adapter.calls.pop()
                if (x.adapter.calls or call["actual_q"] != event["decoder_Q"]
                        or call["actual_q"] > x.query_upper_bound):
                    raise RuntimeError("Gemma packed and request bills diverged")
                if self.trace:
                    parts = bill["plan_observation"][req.rid]
                    groups.append(dict(rid=req.rid, offer=event["offer"], q=event["decoder_Q"], parts=parts,
                                       k=[p["k"] for p in parts], epoch=call["epoch"], route=event["route"],
                                       query_upper_bound=x.query_upper_bound,
                                       encoder_f=event["encoder_F"], encoder_q=event["encoder_Q"]))
                    if budgets:
                        grant = budgets[i]
                        if event["offer"] != grant.q or state.tick != grant.revision+1:
                            raise RuntimeError("Gemma did not consume the validated wave offer")
                        groups[-1]["budget_state"] = dict(wave=self.decoder_wave, revision=grant.revision,
                            next_revision=state.tick, permit_head_only_2b=grant.permit_head_only_2b)
                        if self.dynamic:
                            groups[-1]["budget_state"].update(
                                contract=GEMMA_DYNAMIC_CONTRACT, physical_plan_q=call["physical_plan_q"],
                                parked_successor=event["parked_successor"], projection_writes=call["writes"],
                                withheld_dirty=call["withheld_dirty"], visible_canvas=call["visible_canvas"],
                                epoch_refresh=event["epoch_refresh"], promoted=event["promoted"])
                if state.status == "ready":
                    continue
                if state.status != "done":
                    raise RuntimeError(f"Gemma request ended in {state.status}")
                tokens = list(state.tokens)
                req.output_ids = tokens
                if self.audit:
                    terminal_ids[req.rid] = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                req.finished_reason = (FINISH_MATCHED_TOKEN(tokens[-1]) if tokens[-1] in state.eos
                                       else FINISH_LENGTH(len(tokens)))
                req.time_stats.completion_time = time.perf_counter()
                self.scheduler.num_generated_tokens += len(tokens)
                self._release(x)
                finished.append(req)
            timing = self.timing.finish() if self.timing else None
            audit = {}
            if self.audit:
                expected = [x["q"] for x in added] + [256] * sum(e["encoder_F"] for e in events)
                if Counter(self.encoder_calls) != Counter(expected):
                    raise RuntimeError("physical Gemma encoder calls do not match the frozen request bill")
                audit = dict(encoder_inputs=self.encoder_calls, terminal_ids_sha256=terminal_ids,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated())
            self._record(kind="decoder", groups=groups, admitted=[x["rid"] for x in added],
                         finished=[r.rid for r in finished], pool=self._pool(),
                         query_capacity=GEMMA_MAX_QUERY_ROWS, reserved_query_rows=reserved_rows,
                         remaining_reserved_query_rows=sum(x.query_upper_bound for x in self.live.values()),
                         queued=[r.rid for r in self.scheduler.waiting_queue],
                         expert_backend=self.expert_backend, expert_calls=bill["expert_calls"],
                         logit_storage=self.bank.logit_storage,
                         canonical_plan_reused=bill.get("canonical_plan_reused"),
                         encoder_requirements_shared=bill.get("encoder_requirements_shared"),
                         physical_f=self.runner.forward_pass_id, **({"timing": timing} if timing else {}), **audit)
            self.decoder_wave += 1
            if finished:
                self.scheduler.stream_output(finished, False)
            return True
        except BaseException:
            torch.cuda.synchronize(self.model.device)
            for x in tuple(self.live.values()):
                self._release(x)
            raise
        finally:
            self.scheduler.cur_batch = None
