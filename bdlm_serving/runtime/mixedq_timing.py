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
        if self.detail:
            intervals, counts = {}, {}
            for name, (begin, end) in zip(self._interval_names, self._interval_events):
                intervals[name] = intervals.get(name, 0.0) + begin.elapsed_time(end)
                counts[name] = counts.get(name, 0) + 1
            result.update(phase_device_ms=intervals, phase_device_calls=counts)
        return result
