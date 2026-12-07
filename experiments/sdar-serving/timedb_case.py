"""One real SDAR full-forward timing cohort; snapshot restores are not timed."""
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module

import torch

from bdlm_serving.runtime.mixedq_request import RequestSpec
from bdlm_serving.runtime.mixedq_request_srt import _Driver
from bdlm_serving.runtime.mixedq_timing import WaveTiming
from tools.mixedq_timedb_profile import CAP, fingerprint, phase_fields
from tools.mixedq_timedb_spread import TAIL, Quote

wave = import_module("experiments.sdar-serving.srt_wave")


def first_open_anchor(driver, illegal_state):
    """Advance native-width single-head steps, stopping at the first legal 2B."""
    for step in range(1, 259):
        states = [live.state.controller for live in driver.live]
        if any(state.done for state in states):
            raise illegal_state("a request terminated before the registered cohort reached a legal Q64")
        eligible = [i for i, state in enumerate(states) if 64 in state.menu()]
        if eligible:
            return dict(preparation_steps=step, eligible_requests=eligible,
                        gate_evidence=[dict(head=states[i].head, **{
                            k: states[i].gate[k] for k in ("num", "den", "complete", "fired")
                        }) for i in eligible])
        if step < 258:
            wave.execute(driver, [32] * len(states))
    raise illegal_state("no legal Q64 in 258 real Q32 mother steps")


def staggered_open_anchor(driver, inputs, admit, illegal_state):
    """Hold ready lanes; only advance every eighth lane to seek a real gate."""
    lanes = list(driver.live)
    steps = [1] * len(lanes)  # one shared Q32 warmup was actually issued
    def replace_done(i):
        old = lanes[i]
        driver.release(old)
        driver.live = [live for live in driver.live if live is not old]
        lanes[i] = admit(inputs[i])
        driver.prefill()
        steps[i] = 0  # fresh prefilled request, no reused terminal KV or RNG
    for i, live in enumerate(lanes):
        if live.state.controller.done:
            replace_done(i)
    search = set(range(0, len(lanes), 8))
    for _ in range(257):
        active = sorted(i for i in search if 64 not in lanes[i].state.controller.menu())
        if not active:
            break
        wave.execute(driver, [32]*len(active), lives=[lanes[i] for i in active])
        for i in active:
            steps[i] += 1
            if lanes[i].state.controller.done:
                replace_done(i)
                search.remove(i)
    driver.live = lanes
    eligible = [i for i, live in enumerate(lanes) if 64 in live.state.controller.menu()]
    if not eligible:
        raise illegal_state("no natural Q64 gate in staggered cohort")
    return dict(preparation_steps=max(steps), lane_q32_steps=steps, eligible_requests=eligible,
                gate_evidence=[dict(head=lanes[i].state.head, **{
                    k: lanes[i].state.controller.gate[k] for k in ("num","den","complete","fired")
                }) for i in eligible])


@contextmanager
def open_case(runner, config, bind, inputs, *, illegal_state, first_open=False, staggered=False):
    driver = _Driver(runner, config, bind, {}, schedule_transport=True, backend="flashinfer_fa2",
                     prefill_backend="sglang_triton", audit_kv=False, frozen=True, single_schedule_plan=True)
    before = driver.available()
    try:
        def admit(row):
            spec = RequestSpec(row["prompt_id"], tuple(row["token_ids"]), 32, CAP)
            state = wave.TimedRequest(spec, row["seed"], runner.device)
            live = driver.admit(state)
            driver.reserve(live, state.origin + CAP)
            return live
        for i, row in enumerate(inputs, 1):
            admit(row)
            if i % 16 == 0 or i == len(inputs):
                driver.prefill()
        wave.execute(driver, [32] * len(inputs))
        witness = (staggered_open_anchor(driver, inputs, admit, illegal_state) if staggered
                   else first_open_anchor(driver, illegal_state) if first_open else None)
        if any(live.state.controller.done for live in driver.live):
            raise illegal_state("SDAR warm anchor has already terminated")
        bases = [(deepcopy(live.state), list(live.kv_ids)) for live in driver.live]
        slots = torch.tensor([s for live in driver.live
                              for s in live.slots[live.state.head:live.state.head+64]], device=runner.device)
        buffers = [t for layer in range(driver.layers) for t in runner.token_to_kv_pool.get_kv_buffer(layer)]
        saved = [t.index_select(0, slots) for t in buffers]
        timer = driver.decoder_timing = WaveTiming(runner.device)
        quotes = []
        for state, _ in bases:
            menu = []
            for q in state.controller.menu():
                c = state.select(q)
                menu.append(Quote(q, len(c.rows), TAIL if c.rows[-1] >= state.head+32 else 0))
            quotes.append(menu)

        def execute(offers):
            for live, (original, kv_ids) in zip(driver.live, bases, strict=True):
                live.state, live.kv_ids = deepcopy(original), list(kv_ids)
            for t, snapshot in zip(buffers, saved, strict=True):
                t.index_copy_(0, slots, snapshot)
            timer.stream.synchronize()
            timer.begin()
            selected, events, plan = wave.execute(driver, offers)
            clocks = timer.finish()
            if any(c.rows[0] < e["head_before"] or c.rows[-1] >= e["head_before"]+64
                   for (_, c, _), e in zip(selected, events, strict=True)):
                raise RuntimeError("timed SDAR wave escaped restored slot window")
            return dict(actual_q=[e["Q"] for e in events], S_phys=plan.flat_size, **clocks,
                        transition_sha256=fingerprint([(e["updates"], e["retired"], e["done"]) for e in events]),
                        **({"open_anchor": witness} if first_open else {}),
                        **phase_fields({"decoder": [(len(g.query_positions), g.read.kv_len) for g in plan.groups]},
                                       [g.kind for g in plan.groups], [r.block_start for r in plan.requests],
                                       {e["phase"] for e in events}, 0, any(e["retired"] or e["done"] for e in events)))

        yield execute, quotes
    finally:
        torch.cuda.synchronize(runner.device)
        for live in driver.live:
            driver.release(live)
        if driver.available() != before:
            raise RuntimeError("SDAR TimeDB leaked an SGLang request or KV lease")
