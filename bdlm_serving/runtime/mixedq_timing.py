"""Opt-in timing of one synchronous decoder iteration and its physical forward."""
import os
import time


class WaveTiming:
    def __init__(self, device):
        import torch

        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.start_event.record(self.stream)
        self.end_event.record(self.stream)
        self.stream.synchronize()
        self.samples = 0

    @classmethod
    def from_environment(cls, trace, device):
        if os.environ.get("BDLM_MIXEDQ_PROFILE") != "1":
            return None
        if not trace:
            raise ValueError("Mixed-Q profiling requires a trace destination")
        return cls(device)

    def begin(self):
        import torch

        self.stream = torch.cuda.current_stream(self.device)
        self.forward_count = 0
        self.start_ns = time.perf_counter_ns()
        self.phase_start_ns = self.start_ns
        self.phases = {}

    def mark(self, name):
        if name in self.phases:
            raise RuntimeError(f"duplicate wave phase: {name}")
        now = time.perf_counter_ns()
        self.phases[name] = (now - self.phase_start_ns) / 1e6
        self.phase_start_ns = now

    def call(self, forward, *args, **kwargs):
        if self.forward_count:
            raise RuntimeError("profiled wave must have exactly one decoder forward")
        self.forward_count += 1
        self.start_event.record(self.stream)
        value = forward(*args, **kwargs)
        self.end_event.record(self.stream)
        return value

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
        return result
