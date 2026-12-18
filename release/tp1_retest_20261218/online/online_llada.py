"""Clocked admission and committed-token accounting for the LLaDA Mixed-Q loop."""

from collections import deque
from contextlib import nullcontext
from hashlib import sha256
import json
from os import getpid
from pathlib import Path
from runpy import run_path
from time import monotonic_ns

from online_stream import ArrivalFeed, StreamLedger
from paced_admission import admission_policy
from online_window_plan import window_label, window_plan
from prompt_metadata_upload import POLICY as PINNED, PromptMetadataUpload, prove_llada
from llada_prefill_experiment import (OVERLAP, defer_prompt_validation, note_static_prefill,
                                       prove_overlap, static_audit_active)


SCHEDULE = run_path(str(Path(__file__).with_name("online-accounting.py")))
PANEL = None
WINDOW = None


class EvaluationWindow:
    def __init__(self, trace_path, trace, raw_sha, indices, prompts, special, policy, active_watermark):
        self.path = trace_path
        self.trace = trace
        self.requests = trace["requests"]
        self.prompts = [prompts[indices[row["sample_id"]]] for row in self.requests]
        self.admitted_count = 0
        self.by_scheduler_id = {}
        self.raw_sha = raw_sha
        self.special = special
        self.deadline = SCHEDULE["DRAIN_END"]
        self.feed = None
        self.pending = deque()
        self.admission = None if policy == "fifo" else admission_policy(
            100 if trace["corpus"] == "longbench" else 50, policy=policy, active_watermark=active_watermark)
        self.last_decision = None
        self.deferred_prefill_checks = 0

    def start(self):
        epoch = monotonic_ns()
        self.ledger = StreamLedger((row["rid"] for row in self.requests), self.raw_sha, self.special, epoch)
        self.feed = ArrivalFeed(self.requests, epoch, self.deadline)
        self.feed.start()

    def stop(self):
        if self.feed is not None:
            self.feed.close()

    def expired(self):
        return self.ledger.now() >= self.deadline

    def due_prompts(self, limit, *, live):
        if self.admission is not None:
            yield from self.slo_prompts(limit, live)
            return
        for position in range(limit):
            remaining = len(self.requests) - self.admitted_count
            if not remaining or self.expired():
                return
            item = self.feed.take(wait=not live and position == 0)
            if item is None:
                return
            ordinal, at = item
            if at > self.deadline:
                return
            self.ledger.submit(self.requests[ordinal]["rid"], at)
            self.admitted_count += 1
            yield ordinal, self.prompts[ordinal]

    def slo_prompts(self, slots, live):
        if not live and not self.pending and self.admitted_count < len(self.requests):
            item = self.feed.take(wait=True)
            if item is not None:
                self.pending.append(item)
        while (item := self.feed.take()) is not None:
            self.pending.append(item)
        now = self.ledger.now()
        if now >= self.deadline:
            return
        active = tuple(self.by_scheduler_id[row.state.spec.request_id] for row in live)
        if self.last_decision is not None:
            self.record_decision(now)
        limit, mode = self.admission.limit(now, self.pending, active, self.ledger.rows,
                                           lambda ordinal: len(self.prompts[ordinal][1]), slots)
        self.last_decision = (mode, limit, now)
        for _ in range(limit):
            ordinal, at = self.pending.popleft()
            self.ledger.submit(self.requests[ordinal]["rid"], at)
            self.admitted_count += 1
            yield ordinal, self.prompts[ordinal]

    def record_decision(self, at):
        if self.last_decision is not None:
            mode, opened, start = self.last_decision
            self.admission.record(mode, opened, at - start)
            self.last_decision = None

    def pay_prefill(self, driver, jobs, **kwargs):
        self.deferred_prefill_checks += int(kwargs.get("defer_prompt_check", False))
        observe = getattr(self.admission, "observe_prefill", None)
        if observe is None:
            return driver.pay_prompt_jobs(jobs, **kwargs)
        start = monotonic_ns()
        value = driver.pay_prompt_jobs(jobs, **kwargs)
        elapsed_ns = monotonic_ns() - start
        observe(sum(len(rows) for _, rows, _, _ in jobs), elapsed_ns)
        return value

    def admit(self, scheduler_id, ordinal):
        rid = self.requests[ordinal]["rid"]
        self.by_scheduler_id[scheduler_id] = rid
        if not self.expired():
            self.ledger.admit(rid)

    def decoder_group(self, ready):
        select = getattr(self.admission, "decoder_group", None)
        if select is None:
            return None
        by_rid = {self.by_scheduler_id[live.state.spec.request_id]: live for live in ready}
        chosen = select(self.ledger.now(), by_rid, self.ledger.rows)
        return None if chosen is None else tuple(by_rid[rid] for rid in chosen)

    def settle(self, ready, inputs):
        at = self.ledger.now()
        self.record_decision(at)
        if at > self.deadline:
            return
        for live, previous in zip(ready, inputs, strict=True):
            state = live.state
            rid = self.by_scheduler_id[state.spec.request_id]
            if len(state.tokens) > previous:
                self.ledger.emit(rid, state.tokens[previous:], at)
            if state.done:
                self.ledger.finish(rid, "ok", final_ids=state.tokens, at_ns=at)

    def save(self, destination, cap, settings, label=None):
        while (item := self.feed.take()) is not None:
            self.pending.append(item)
        for ordinal, at in self.pending:
            if at <= self.deadline:
                self.ledger.submit(self.requests[ordinal]["rid"], at)
        for rid, row in self.ledger.rows.items():
            if row.finished is None:
                self.ledger.finish(rid, "timeout", at_ns=self.deadline)
        receipt = self.ledger.receipt()
        if self.admission is not None:
            receipt["admission_schedule"] = self.admission.report()
        summary = SCHEDULE["summarize"](self.trace, receipt["requests"], cap,
                                        100 if self.trace["corpus"] == "longbench" else 50)
        for suffix, value in (("receipt", receipt), ("summary", summary)):
            with (destination / f"{label or self.path.stem}.{suffix}.json").open("x") as stream:
                json.dump({**value, **settings, "trace_sha256": self.ledger.trace_sha256}, stream,
                          sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
        return summary


def configure(model, manifest, manifest_rows, traces, output, gpu_uuid, policy, active_watermark):
    global PANEL
    model = "llada21" if model == "llada" else model
    manifest_sha = sha256(manifest.read_bytes()).hexdigest()
    indices = {str(row["task_id"]): i for i, row in enumerate(manifest_rows)}
    if len(indices) != len(manifest_rows):
        raise ValueError("frozen workload has duplicate request IDs")
    registered = []
    for path in traces:
        raw = path.read_bytes()
        trace = json.loads(raw)
        if (trace["schema"], trace["model"], trace["manifest_sha256"]) != (1, model, manifest_sha):
            raise ValueError(f"trace does not match {model} and its frozen manifest: {path}")
        registered.append((path, trace, sha256(raw).hexdigest()))
    PANEL = (indices, registered, output, gpu_uuid, policy, active_watermark)


def run_panel(run_window, runner, config, bind, prompts, special, cap, policy, options):
    global WINDOW
    from bdlm_serving.runtime import mixedq_llada_v1 as runtime

    if PANEL is None:
        raise ValueError("online LLaDA panel is not configured")
    indices, traces, output, gpu_uuid, online_policy, active_watermark = PANEL
    policies, interleaved = window_plan(len(traces), online_policy, extra_policies=(OVERLAP, PINNED))
    destination = output / "online"
    destination.mkdir(parents=True)
    _, warm = run_window(runner, config, bind, prompts[-4:], special, cap, policy, request_count=4, **options)
    overlap_proof = prompt_proof = prompt_upload = None
    if any(name in policies for name in (OVERLAP, PINNED)):
        sample_ids = [row["sample_id"] for row in traces[0][1]["requests"][:8]]
        cases = [prompts[indices[sample_id]] for sample_id in sample_ids]

        def replay():
            return run_window(runner, config, bind, cases, special, cap, policy, request_count=len(cases), **options)

        if OVERLAP in policies:
            overlap_proof = prove_overlap(replay)
        if PINNED in policies:
            prompt_upload = PromptMetadataUpload(wrap_driver=True)
            prompt_proof = prove_llada(prompt_upload, replay)
    latest = {}
    if hasattr(runtime, "MASK_THRESHOLD"):
        thresholds = runtime.MASK_THRESHOLD, runtime.EDIT_THRESHOLD
    else:
        # The pinned 2.1 runtime uses a float32 mask constant and an inline edit value.
        thresholds = round(runtime._MASK_THRESHOLD, 2), 0.50
    settings = {"method": "mixedq", "online_policy": online_policy, "gpu_uuid": gpu_uuid, "effective_kv": runner.max_total_num_tokens,
                "mask_threshold": thresholds[0], "edit_threshold": thresholds[1],
                "time_headroom": policy.time_headroom, "soft_row_cap_enabled": not policy.disable_soft_row_cap}
    for index, ((path, trace, digest), window_policy) in enumerate(zip(traces, policies, strict=True), 1):
        overlap = window_policy == OVERLAP
        pinned = window_policy == PINNED
        admission_name = "slo-pd-burst" if overlap or pinned else window_policy
        WINDOW = EvaluationWindow(path, trace, digest, indices, prompts, special, admission_name, active_watermark)
        window_start_ns = monotonic_ns()
        try:
            scope = defer_prompt_validation(overlap) if overlap_proof is not None else nullcontext()
            prompt_scope = prompt_upload.scope(pinned) if prompt_upload else nullcontext()
            with scope, prompt_scope:
                rounds, result = run_window(runner, config, bind, prompts, special, cap, policy,
                                            request_count=len(trace["requests"]), **options)
            window_settings = {**settings, "online_policy": window_policy}
            if prompt_upload is not None:
                window_settings["pinned_prompt_metadata"] = prompt_upload.receipt(pinned, prompt_proof)
            if overlap_proof is not None:
                count = WINDOW.deferred_prefill_checks
                if bool(count) != overlap:
                    raise RuntimeError("LLaDA online overlap did not exercise the expected prefill checks")
                window_settings["prefill_overlap"] = {**overlap_proof, "enabled": overlap, "prefill_checks": count}
            if interleaved:
                if result.get("allocator_restored") is not True:
                    raise RuntimeError("online replay leaked LLaDA state")
                window_settings["interleaved_window"] = {
                    "index": index, "trace": path.stem, "policy": window_policy,
                    "process": getpid(), "start_ns": window_start_ns, "end_ns": monotonic_ns(),
                }
            latest = WINDOW.save(destination, cap, window_settings,
                                 window_label(path.stem, index, window_policy, interleaved))
        finally:
            WINDOW = None
    return rounds, {**latest, **settings, "status": "complete", "n_target": cap, "allocator_restored": True,
                    "warmup_requests": 4, "warmup_seconds": warm["wall_ms"] / 1000}
