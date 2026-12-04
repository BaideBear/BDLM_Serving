"""Opt-in LLaDA Mixed-Q execution attached to SGLang's synchronous queue."""
from __future__ import annotations

import json
import os
import time
from http import HTTPStatus

from .mixedq_budget_input import BudgetTrace
from .mixedq_llada_v1 import FrozenState
from .mixedq_plan import q_tiers
from .mixedq_request import RequestSpec
from .mixedq_request_srt import _Driver
from .mixedq_srt import bind
from .mixedq_timing import WaveTiming

BACKENDS = ("flashinfer_fa2", "sgl_fa3")
MASK_ID = 156895
EOS = 156892
BUDGET_FIELD = "bdlm_q_budget"


def install(scheduler):
    backend = os.environ.get("BDLM_MIXEDQ_BACKEND")
    if not backend:
        return None
    if backend == "gemma":
        from integrations.sglang.gemma_scheduler import GemmaScheduler

        return GemmaScheduler(scheduler, os.environ.get("BDLM_MIXEDQ_TRACE"))
    args = scheduler.server_args
    config = scheduler.model_config.hf_config
    if (
        backend not in BACKENDS
        or config.architectures != ["LLaDA2MoeModelLM"]
        or (config.num_attention_heads, config.num_key_value_heads, config.head_dim) != (16, 4, 128)
        or config.pad_token_id != EOS
        or (args.tp_size, args.pp_size, args.dp_size, args.ep_size) != (1, 1, 1, 1)
        or args.device != "cuda" or args.attention_backend != "triton" or args.page_size != 1
        or not args.disable_cuda_graph or args.enable_piecewise_cuda_graph
        or not args.disable_radix_cache or not args.disable_overlap_schedule
        or scheduler.enable_overlap or scheduler.enable_pdmux or scheduler.require_mlp_sync
        or not scheduler.spec_algorithm.is_none() or scheduler.dllm_config is not None
        or args.disaggregation_mode != "null" or args.enable_lora
        or scheduler.enable_priority_scheduling or scheduler.enable_hierarchical_cache
    ):
        raise ValueError("BDLM Mixed-Q requires TP1 eager LLaDA 2.1, private page-one KV, "
                         "Triton dispatch and an explicit FA2/FA3 route")
    trace = os.environ.get("BDLM_MIXEDQ_TRACE")
    return MixedQScheduler(scheduler, backend, trace)


def request_controls(req, *extra_fields):
    p = req.sampling_params
    custom = p.custom_params or {}
    if (not isinstance(custom, dict) or set(custom) - {BUDGET_FIELD, "__req__", *extra_fields}
            or custom.get("__req__", req) is not req):
        fields = ", ".join((BUDGET_FIELD, *extra_fields))
        raise ValueError(f"supported custom parameter fields: {fields}")
    if (
        req.return_logprob or req.stream or req.grammar is not None
        or req.lora_id or req.multimodal_inputs is not None or req.input_embeds is not None
        or req.custom_logit_processor or req.return_hidden_states
        or p.n != 1 or p.top_k != 1 or p.temperature != 1 or p.top_p != 1 or p.min_p != 0
        or p.frequency_penalty != 0 or p.presence_penalty != 0 or p.repetition_penalty != 1
        or p.stop_strs or p.stop_regex_strs or p.stop_token_ids or p.min_new_tokens
        or p.ignore_eos or p.logit_bias
    ):
        raise ValueError("BDLM Mixed-Q accepts final-only greedy text requests (temperature=0)")
    return custom


def reject_ingress(scheduler, request, message=None):
    from sglang.srt.managers.io_struct import AbortReq

    p = request.sampling_params
    if request.session_params or p.regex or p.json_schema or p.ebnf or p.structural_tag:
        message = "Mixed-Q sessions and grammar constraints are unsupported"
    if not message:
        return False
    reason = dict(type="abort", status_code=HTTPStatus.BAD_REQUEST, message=message)
    scheduler.send_to_tokenizer.send_output(AbortReq(rid=request.rid, finished_reason=reason), request)
    return True


class _QueueDriver(_Driver):
    def __init__(self, scheduler, backend, report):
        self.scheduler = scheduler
        prefill_width = os.environ.get("BDLM_MIXEDQ_PREFILL_MAX_REQUESTS")
        super().__init__(scheduler.tp_worker.model_runner, scheduler.model_config.hf_config.to_dict(),
                         bind, report, schedule_transport=True, backend=backend,
                         audit_kv=False, frozen=True, prefill_backend="sglang_triton",
                         single_schedule_plan=os.environ.get("BDLM_MIXEDQ_SINGLE_PLAN", "1") == "1",
                         batch_frozen_sampling=os.environ.get("BDLM_MIXEDQ_BATCH_SAMPLING") == "1",
                         reuse_committed_residents=os.environ.get("BDLM_MIXEDQ_REUSE_COMMITTED_RESIDENTS") == "1",
                         use_committed_prefix=os.environ.get("BDLM_MIXEDQ_COMMITTED_PREFIX") == "1",
                         reduce_logit_extrema=os.environ.get("BDLM_MIXEDQ_LOGIT_EXTREMA") == "1",
                         prefill_kv_only=os.environ.get("BDLM_MIXEDQ_LLADA_PREFILL_KV_ONLY") == "1",
                         reuse_ordered_visibility=os.environ.get("BDLM_MIXEDQ_ORDERED_VISIBILITY") == "1",
                         index_trace_groups=os.environ.get("BDLM_MIXEDQ_INDEX_TRACE_GROUPS") == "1",
                         share_joint_reads=os.environ.get("BDLM_MIXEDQ_SHARE_JOINT_READS") == "1",
                         host_edit_selection=os.environ.get("BDLM_MIXEDQ_HOST_EDIT_SELECTION") == "1",
                         reuse_read_ownership=os.environ.get("BDLM_MIXEDQ_REUSE_READ_OWNERSHIP") == "1",
                         setwise_slot_checks=os.environ.get("BDLM_MIXEDQ_SETWISE_SLOT_CHECKS") == "1",
                         reuse_projection_prefix=os.environ.get("BDLM_MIXEDQ_REUSE_PROJECTION_PREFIX") == "1",
                         direct_projection_rows=os.environ.get("BDLM_MIXEDQ_DIRECT_PROJECTION_ROWS") == "1",
                         reuse_paid_prefix=os.environ.get("BDLM_MIXEDQ_REUSE_PAID_PREFIX") == "1",
                         prefill_max_requests=None if prefill_width is None else int(prefill_width))

    def forward(self, jobs, *, selected=None):
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        # Watchdog sees the actual owners while the physical worker batch is live.
        self.scheduler.cur_batch = ScheduleBatch(reqs=[live.srt_req for live, *_ in jobs])
        self.scheduler.forward_ct += 1
        try:
            return super().forward(jobs, selected=selected)
        finally:
            self.scheduler.cur_batch = None

    def release(self, live):
        super().release(live)
        live.srt_req.req_pool_idx = None


class MixedQScheduler:
    def __init__(self, scheduler, backend, trace=None):
        self.scheduler = scheduler
        self.report = {}
        self.driver = _QueueDriver(scheduler, backend, self.report)
        self.backend = backend
        self.capacity = self.driver.available()
        self.trace = open(trace, "x", buffering=1) if trace else None
        budget_path = os.environ.get("BDLM_MIXEDQ_BUDGET_TRACE")
        if budget_path and not trace:
            raise ValueError("external budget replay requires an execution trace")
        self.budget_source = BudgetTrace.from_file(budget_path, q_tiers()) if budget_path else None
        if self.budget_source and self.budget_source.request_contract is not None:
            raise ValueError("LLaDA budget traces use the frozen request contract")
        self.timing = WaveTiming.from_environment(trace, self.driver.runner.device)
        self.driver.decoder_timing = self.timing
        self.turn = 0

    @property
    def active(self):
        return bool(self.driver.live)

    def reject_unsupported_ingress(self, request):
        """Reject grammar/session traffic before it enters a separate native queue."""
        return reject_ingress(self.scheduler, request)

    def _record(self, **record):
        if self.trace:
            print(json.dumps(dict(turn=self.turn, backend=self.backend, monotonic_ns=time.monotonic_ns(),
                                  **record)), file=self.trace)

    def _request(self, req):
        p = req.sampling_params
        custom = request_controls(req)
        q = custom.get(BUDGET_FIELD, 32)
        if type(q) is not int:
            raise ValueError("BDLM Q budget must be an integer")
        spec = RequestSpec(req.rid, tuple(req.origin_input_ids), q, p.max_new_tokens)
        if type(spec.max_new_tokens) is not int or spec.max_new_tokens <= 0:
            raise ValueError("BDLM requires a positive generation cap")
        return FrozenState(spec, MASK_ID, (EOS,), self.driver.vocab)

    @staticmethod
    def _credit(state):
        return state.origin + state.spec.max_new_tokens

    def _finish_error(self, req, message):
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        req.finished_reason = FINISH_ABORT(message, status_code=HTTPStatus.BAD_REQUEST)
        self.scheduler.stream_output([req], False)

    def _check_pool(self):
        available = self.driver.available()
        live = self.driver.live
        if available != {
            "request_rows": self.capacity["request_rows"] - len(live),
            "kv_slots": self.capacity["kv_slots"] - sum(len(item.slots) for item in live),
        }:
            raise RuntimeError("Mixed-Q SGLang request/KV ownership is inconsistent")
        return available

    def _admit(self):
        from sglang.srt.dllm.config import DllmConfig

        live = self.driver.live
        remaining = self.capacity["kv_slots"] - sum(self._credit(item.state) for item in live)
        slots = min(self.capacity["request_rows"], self.scheduler.max_running_requests) - len(live)
        prompt_room = self.scheduler.max_prefill_tokens
        queue = self.scheduler.waiting_queue
        admitted = []
        while queue and slots:
            req = queue[0]
            if req.finished():
                queue.pop(0)
                self.scheduler.stream_output([req], False)
                continue
            try:
                state = self._request(req)
                if any(item.srt_req.rid == req.rid for item in live):
                    raise ValueError("Mixed-Q request ID is already active")
                needed = self._credit(state)
                if (needed > min(self.capacity["kv_slots"], self.driver.requests.max_context_len)
                        or state.origin > self.scheduler.max_prefill_tokens):
                    raise ValueError("request exceeds the Mixed-Q private KV or prefill limit")
            except ValueError as exc:
                queue.pop(0)
                self._finish_error(req, str(exc))
                continue
            if needed > remaining or state.origin > prompt_room:
                break
            req.dllm_config = DllmConfig("bdlm_external", {}, 32, MASK_ID)
            self.driver.admit(state, req)
            queue.pop(0)
            req.time_stats.prefill_start_time_host = time.perf_counter()
            admitted.append(req.rid)
            remaining -= needed
            prompt_room -= state.origin
            slots -= 1
        return admitted

    def abort(self, rid, abort_all):
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        keep, aborted = [], []
        for live in self.driver.live:
            req = live.srt_req
            if abort_all or req.rid.startswith(rid):
                self.driver.release(live)
                self.report["requests"].pop(req.rid)
                req.finished_reason = FINISH_ABORT()
                aborted.append(req)
            else:
                keep.append(live)
        self.driver.live = keep
        if aborted:
            self._record(kind="abort", rids=[req.rid for req in aborted], pool=self._check_pool())
            self.scheduler.stream_output(aborted, False)

    def tick(self):
        from sglang.srt.managers.schedule_batch import FINISH_LENGTH, FINISH_MATCHED_TOKEN

        self.turn += 1
        try:
            admitted = self._admit()
            if not self.active:
                return False
            if admitted:
                self.driver.prefill()
                self._record(kind="prefill", kv_only=self.driver.prefill_kv_only,
                             requests=[dict(rid=live.srt_req.rid, q=live.state.origin)
                             for live in self.driver.live if live.srt_req.rid in admitted])
            if self.timing:
                self.timing.begin()
            wave = self.driver.decode(one_wave=True, budget_source=self.budget_source)
            keep, finished = [], []
            for live in self.driver.live:
                if not live.released:
                    keep.append(live)
                    continue
                req = live.srt_req
                state = live.state
                req.output_ids = list(state.tokens)
                req.finished_reason = (FINISH_MATCHED_TOKEN(req.output_ids[-1]) if state.stop_reason == "eos"
                                       else FINISH_LENGTH(len(req.output_ids)))
                req.time_stats.completion_time = time.perf_counter()
                self.scheduler.num_generated_tokens += len(req.output_ids)
                self.report["requests"].pop(req.rid)
                finished.append(req)
            self.driver.live = keep
            self.report["prefill_waves"].clear()
            self.report["decoder_waves"].clear()
            timing = self.timing.finish() if self.timing else None
            self._record(kind="decoder", admitted=admitted, finished=[r.rid for r in finished],
                         frozen_sampling="batched" if self.driver.batch_frozen_sampling else "per_request",
                         reuse_committed_residents=self.driver.reuse_committed_residents,
                         committed_prefix=self.driver.use_committed_prefix,
                         reduce_logit_extrema=self.driver.reduce_logit_extrema,
                         reuse_ordered_visibility=self.driver.reuse_ordered_visibility,
                         index_trace_groups=self.driver.index_trace_groups,
                         share_joint_reads=self.driver.share_joint_reads,
                         host_edit_selection=self.driver.host_edit_selection,
                         reuse_read_ownership=self.driver.reuse_read_ownership,
                         groups=[dict(rid=e["request_id"], offer=e["requested_q"], q=e["actual_q"],
                                      prefix=e["block_start"], phase=e["phase"],
                                      k=[g["read_count"] for g in e["groups"]],
                                      parts=[dict(kind=g["kind"], q=e[g["kind"] + "_q"], k=g["read_count"])
                                             for g in e["groups"]],
                                      **({"budget_state": e["budget_state"]} if self.budget_source else {}))
                                 for e in wave],
                         pool=self._check_pool(), **({"timing": timing} if timing else {}))
            if finished:
                self.scheduler.stream_output(finished, False)
            return True
        except BaseException:
            # Do not retry a wave whose model or sampler may have partially run.
            import torch

            try:
                torch.cuda.synchronize(self.driver.runner.device)
            finally:
                for live in self.driver.live:
                    self.driver.release(live)
                self.driver.live.clear()
            raise
