"""Opt-in timing of one synchronous decoder iteration and its physical forward."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import os
import time


_active_forward = ContextVar("mixedq_detail_forward", default=None)
_host_nvtx = ContextVar("mixedq_host_nvtx", default=False)


def detailed_forward():
    return _active_forward.get()


@contextmanager
def capture_host_nvtx():
    token = _host_nvtx.set(True)
    try:
        yield
    finally:
        _host_nvtx.reset(token)


def host_nvtx(phase):
    if not _host_nvtx.get():
        return nullcontext()
    import torch

    return torch.cuda.nvtx.range(f"mixedq-host|{phase}")


def prime_prompt_small_pool(device, mib):
    """Populate native small-pool capacity on the current inference stream."""
    import torch

    if type(mib) is not int or mib not in (0, 2, 4, 32):
        raise ValueError("unsupported small-pool diagnostic size")
    start, page = time.perf_counter_ns(), 1 << 20
    before = torch.cuda.memory_stats(device)
    pages = [torch.empty(page, dtype=torch.uint8, device=device) for _ in range(mib)]
    live = torch.cuda.memory_stats(device)
    pages.clear()
    after = torch.cuda.memory_stats(device)
    active, reserved = "allocated_bytes.small_pool.current", "reserved_bytes.small_pool.current"
    if (live[active] - before[active] < mib * page or after[active] != before[active]
            or after[reserved] - before[reserved] < 0):
        raise RuntimeError("priming did not leave the requested space in the native small pool")
    return dict(mib=mib, setup_ms=(time.perf_counter_ns()-start)/1e6,
                transient_active_bytes=live[active]-before[active],
                reserved_small_bytes_before=before[reserved], reserved_small_bytes_after=after[reserved],
                device_allocs=after["num_device_alloc"]-before["num_device_alloc"])


class WaveTiming:
    def __init__(self, device, *, detail=False, thread_phases=False):
        import torch

        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.start_event.record(self.stream)
        self.end_event.record(self.stream)
        self.stream.synchronize()
        self.samples = 0
        self.detail = detail
        self.thread_phases = thread_phases
        self._interval_events = []

    @classmethod
    def from_environment(cls, trace, device):
        detail = os.environ.get("BDLM_MIXEDQ_PROFILE_DETAIL") == "1"
        if not detail and os.environ.get("BDLM_MIXEDQ_PROFILE") != "1":
            return None
        if not trace:
            raise ValueError("Mixed-Q profiling requires a trace destination")
        return cls(device, detail=detail)

    def begin(self):
        import torch

        self.stream = torch.cuda.current_stream(self.device)
        self.forward_count = 0
        self.start_ns = time.perf_counter_ns()
        self.phase_start_ns = self.start_ns
        self.phases = {}
        if self.thread_phases:
            self.thread_phase_start_ns = time.thread_time_ns()
            self.thread_times = {}
        self._interval_names = []
        self.decoder_bind_split = None

    def mark(self, name):
        if name in self.phases:
            raise RuntimeError(f"duplicate wave phase: {name}")
        now = time.perf_counter_ns()
        self.phases[name] = (now - self.phase_start_ns) / 1e6
        self.phase_start_ns = now
        if self.thread_phases:
            thread_now = time.thread_time_ns()
            self.thread_times[name] = (thread_now-self.thread_phase_start_ns)/1e6
            self.thread_phase_start_ns = thread_now

    def call(self, forward, *args, **kwargs):
        if self.forward_count:
            raise RuntimeError("profiled wave must have exactly one decoder forward")
        self.forward_count += 1
        self.start_event.record(self.stream)
        if self.detail:
            token = _active_forward.set(self)
            try:
                value = forward(*args, **kwargs)
            finally:
                _active_forward.reset(token)
        else:
            value = forward(*args, **kwargs)
        self.end_event.record(self.stream)
        return value

    @contextmanager
    def device_interval(self, name):
        import torch

        index = len(self._interval_names)
        if index == len(self._interval_events):
            self._interval_events.append(tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)))
        self._interval_names.append(name)
        begin, end = self._interval_events[index]
        begin.record(self.stream)
        try:
            yield
        finally:
            end.record(self.stream)

    def finish(self):
        if self.forward_count != 1:
            raise RuntimeError("profiled wave has no physical decoder forward")
        wait_start = time.perf_counter_ns()
        self.stream.synchronize()
        finished = time.perf_counter_ns()
        wall = (finished-self.start_ns)/1e6
        elapsed = self.start_event.elapsed_time(self.end_event)
        self.samples += 1
        if not 0 < elapsed <= wall:
            raise RuntimeError("invalid decoder event interval")
        result = dict(iteration_wall_ms=wall, forward_cuda_ms=elapsed, sample=self.samples)
        if self.phases:
            result["phase_wall_ms"] = dict(self.phases,
                                          final_bookkeeping=(wait_start-self.phase_start_ns)/1e6,
                                          stream_wait=(finished-wait_start)/1e6)
        if self.thread_phases:
            result["phase_thread_ms"] = self.thread_times.copy()
        if self.decoder_bind_split is not None:
            result["decoder_bind_split"] = self.decoder_bind_split
        if self.detail:
            intervals, counts = {}, {}
            for name, (begin, end) in zip(self._interval_names, self._interval_events):
                intervals[name] = intervals.get(name, 0.0) + begin.elapsed_time(end)
                counts[name] = counts.get(name, 0) + 1
            result.update(phase_device_ms=intervals, phase_device_calls=counts)
        return result


class PromptReadyProbe:
    """Observe a final prefill group's readiness without waiting for it."""

    def __init__(self, event, waves):
        self.event = event
        self.waves = frozenset(waves)
        self.active = None
        self.samples = {}

    @property
    def tracking_prompt(self):
        return self.active is not None and "prompt_q" in self.active

    def begin(self, wave):
        if self.active is not None:
            raise RuntimeError("prompt readiness probe was not closed before the next wave")
        if wave in self.waves:
            self.active = self.samples[wave] = dict(checkpoints={})

    def record(self, rows):
        if self.active is None:
            return
        if "prompt_q" in self.active:
            raise RuntimeError("prompt probe requires exactly one deferred prompt group per wave")
        self.event.record()
        self.active.update(prompt_q=rows, submitted_ns=time.perf_counter_ns())

    def mark(self, stage):
        sample = self.active
        if self.tracking_prompt:
            marks = sample["checkpoints"]
            if stage in marks:
                raise RuntimeError(f"duplicate prompt readiness checkpoint {stage}")
            ready = self.event.query()
            marks[stage] = dict(ready=ready, ms_since_submit=(time.perf_counter_ns()-sample["submitted_ns"])/1e6)

    def end(self):
        if self.active is None:
            return
        sample = self.active
        self.active = None
        if "prompt_q" not in sample:
            return
        sample.pop("submitted_ns")
        marks = sample["checkpoints"]
        if not marks.get("after_prelaunch_checks", {}).get("ready"):
            raise RuntimeError("prompt completion not observed after mandatory prelaunch validation")
        ready = [mark["ready"] for mark in marks.values()]
        if ready != sorted(ready):
            raise RuntimeError("prompt stream event became incomplete after completion")


class DecoderBindClock:
    """Host intervals; no additional device events or synchronization."""

    def __init__(self, *, prompt_pending, readiness=None):
        self.wall_start = time.perf_counter_ns()
        self.thread_start = time.thread_time_ns()
        self.data = dict(prompt_pending=prompt_pending, stages={})
        self.readiness = readiness

    def mark(self, stage):
        if self.readiness is not None and stage in {"forward_batch", "bind_host_checks", "ownership_operands",
                                                     "ownership_check_and_sync", "fa2_plan", "validate_batch"}:
            self.readiness.mark(stage)
        wall, thread = time.perf_counter_ns(), time.thread_time_ns()
        self.data["stages"][stage] = dict(wall_ms=(wall-self.wall_start)/1e6,
                                          thread_ms=(thread-self.thread_start)/1e6)
        self.wall_start, self.thread_start = wall, thread
