"""SDAR Mixed-Q FIFO admission. Allocate the request state only at admission."""
import atexit
import json
import os
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter_ns

from bdlm_serving.runtime.mixedq_request import RequestSpec

_ADVANCE_TRACE = os.environ.get("SDAR_WAVE_TIMING")
_ADVANCE_ROWS = []


def _dump_advance_rows():
    if not _ADVANCE_TRACE or not _ADVANCE_ROWS:
        return
    with open(f"{_ADVANCE_TRACE}.advance.json", "w", encoding="utf-8") as handle:
        json.dump({"rows": _ADVANCE_ROWS}, handle)


atexit.register(_dump_advance_rows)


@dataclass(frozen=True)
class Admission:
    rid: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    seed: int

    def request_spec(self):
        return RequestSpec(self.rid, self.input_ids, 32, self.max_new_tokens)

    def admit(self, device, *, special_ids, resident_eos_drain=False):
        wave = import_module("experiments.sdar-serving.srt_wave")
        return wave.ServingRequest(self.request_spec(), self.seed, device, special_ids=special_ids,
                                   resident_eos_drain=resident_eos_drain)


def phase_plan(frozen, phase):
    inputs = import_module("experiments.sdar-serving.qualify_inputs")
    if (frozen.mask_id, frozen.generation_eos_ids, frozen.output_cap) != (151669, (151645, 151643), 512):
        raise ValueError("unexpected SDAR model contract")
    return inputs.phase_requests(frozen.ordered_ids, phase, Admission)


class MixedQBackend:
    """One refillable SGLang lane per client; one packed decoder call per wave."""

    resident_eos_drain = False

    def __init__(self, driver, policy, gains, *, device, special_ids, synchronize):
        self.driver, self.policy, self.gains = driver, policy, gains
        self.device, self.special_ids = device, tuple(special_ids)
        self.synchronize = synchronize
        self.max_active = policy.configured_concurrency
        self.identity = dict(backend="sdar_sglang_mixedq", block_size=32)
        self.ledger = {}
        self.budget = import_module("experiments.sdar-serving.budget_wave")
        self.fifo = import_module("experiments.sdar-serving.native_fifo")._native_fifo

    def open(self, request):
        if request.rid in self.ledger or len(self.ledger) >= self.max_active:
            raise RuntimeError("duplicate request or full SDAR batch")
        if _ADVANCE_TRACE:
            from time import perf_counter_ns as _now
            _open_tick = _now()
        state = Admission(request.rid, request.input_ids, request.max_new_tokens, request.seed
                          ).admit(self.device, special_ids=self.special_ids,
                                  resident_eos_drain=self.resident_eos_drain)
        live = self.driver.admit(state)
        self.ledger[request.rid] = [0, 0, 0]
        if _ADVANCE_TRACE:
            self.open_ms_total = getattr(self, "open_ms_total", 0.0) + (_now() - _open_tick) / 1e6
        return live

    def advance(self, active):
        if not active or tuple(map(id, active)) != tuple(map(id, self.driver.live)):
            raise RuntimeError("FIFO and SGLang rosters differ")
        marked = _ADVANCE_TRACE is not None
        clock = perf_counter_ns
        if marked:
            t0 = clock()
        self.driver.prefill()
        if marked:
            t1 = clock()
        decision, _, events, _ = self.budget.advance(
            self.driver, self.policy, self.gains, reserve=True)
        if marked:
            t2 = clock()
        completed = []
        for live, event in zip(active, events, strict=True):
            state = live.state
            ctrl = state.controller
            rid = state.spec.request_id
            counts = self.ledger[rid]
            for i, key in enumerate(("F", "Q", "M2T")):
                counts[i] += event[key]
            if ctrl.done:
                tokens = tuple(ctrl.tokens)
                completed.append(self.fifo.NativeResult(
                    rid=rid, output_ids=tokens, committed_tokens=sum(t not in ctrl.special for t in tokens),
                    stop="eos" if ctrl.eos_stop is not None else "cap",
                    decoder_forwards=counts[0], decoder_q=counts[1], decoder_m2t=counts[2],
                    generation_encoder_forwards=0, generation_encoder_q=0, prefill_q=ctrl.prefill["Q"]))
        if marked:
            t3 = clock()
        self.synchronize()
        if marked:
            t4 = clock()
            _ADVANCE_ROWS.append(dict(forward=int(self.driver.physical_forwards),
                                      active=len(active),
                                      prefill_ms=(t1 - t0) / 1e6,
                                      execute_ms=(t2 - t1) / 1e6,
                                      settle_ms=(t3 - t2) / 1e6,
                                      sync_ms=(t4 - t3) / 1e6))
        return self.fifo.NativeWave(tuple(completed), decision["actual_q"], (len(active),),
                                    sum(event["M2T"] for event in events))

    def release(self, live):
        idx = next(i for i, entry in enumerate(self.driver.live) if entry is live)
        self.driver.release(live)
        del self.driver.live[idx]
        del self.ledger[live.state.spec.request_id]

    def run(self, frozen, *, policy_factory=None, finish_phase=None):
        native = import_module("experiments.sdar-serving.native_fifo")
        def clients(phase):
            return tuple(native.NativeRequest(rid=a.rid, input_ids=a.input_ids, seed=a.seed,
                                              max_new_tokens=a.max_new_tokens) for a in phase_plan(frozen, phase))
        if self.driver.live or self.ledger:
            raise RuntimeError("SDAR measurement must start with an empty roster")
        before = self.driver.available()
        warmup, measured = clients("warmup"), clients("measurement")
        if (len(warmup), len(measured)) != (256, 2048) or {r.rid for r in warmup} & {r.rid for r in measured}:
            raise RuntimeError("invalid SDAR FIFO split")
        report = {}
        for phase, queue in (("warmup", warmup), ("measurement", measured)):
            if policy_factory is not None:
                self.policy = policy_factory()
                if self.policy.configured_concurrency != self.max_active:
                    raise ValueError("phase changed the concurrency contract")
            result = native.run_fifo(queue, self, max_active=self.max_active)
            if self.driver.live or self.ledger or self.driver.available() != before:
                raise RuntimeError("SDAR FIFO leaked a request or KV slot")
            report[phase] = result if finish_phase is None else finish_phase(phase, result)
        return dict(schema="sdar-sglang-mixedq-fifo-v1", **report)
