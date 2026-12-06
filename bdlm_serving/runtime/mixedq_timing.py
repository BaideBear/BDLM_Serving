"""Opt-in timing of one synchronous decoder iteration and its physical forward."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import os
import time


_active_forward = ContextVar("mixedq_detail_forward", default=None)
_host_nvtx = ContextVar("mixedq_host_nvtx", default=None)
PROMPT_SMALL_POOL_PRIME_MIBS = (0, 2, 4, 32)


def check_allocator_timedb(calibrated, expected, *, diagnostic=False):
    """Require the original calibration except for a traced allocator A/B."""
    configured = expected["allocator"]
    reference = calibrated.get("allocator")
    differences = {key for key, value in expected.items() if calibrated.get(key) != value}
    if diagnostic:
        modes = ("expandable_segments:False", "expandable_segments:True")
        if reference != modes[1] or configured not in modes:
            raise ValueError("allocator diagnostic requires a True calibration and explicit True/False runtime mode")
        if differences <= {"allocator"}:
            return {"diagnostic_only": True, "runtime": configured, "calibrated": reference}
    elif not differences:
        return None
    raise ValueError("mismatched LLaDA TimeDB configuration")


def detailed_forward():
    return _active_forward.get()


@contextmanager
def capture_host_nvtx():
    """Emit NVTX marks inside a capture owned by the caller."""
    token = _host_nvtx.set("nvtx")
    try:
        yield
    finally:
        _host_nvtx.reset(token)


@contextmanager
def capture_host_trace(stream):
    import torch

    stream.synchronize()
    path = os.environ.get("SCHEDULER_TORCH_TRACE")
    if path:
        profile = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
        token = _host_nvtx.set("torch")
        try:
            with profile:
                yield
                stream.synchronize()
        finally:
            _host_nvtx.reset(token)
        profile.export_chrome_trace(path)
    else:
        torch.cuda.profiler.start()
        try:
            with capture_host_nvtx():
                yield
                stream.synchronize()
        finally:
            torch.cuda.profiler.stop()


def mark_host_wave(wave):
    import torch

    label = f"mixedq-wave|{wave}"
    if _host_nvtx.get() == "torch":
        with torch.profiler.record_function(label):
            pass
    else:
        torch.cuda.nvtx.mark(label)


def host_nvtx(phase):
    mode = _host_nvtx.get()
    if mode is None:
        return nullcontext()
    import torch

    label = f"mixedq-host|{phase}"
    if mode == "torch":
        return torch.profiler.record_function(label)
    return torch.cuda.nvtx.range(label)


def _linux_thread_schedstat():
    try:
        with open("/proc/thread-self/schedstat", encoding="ascii") as stat:
            runtime, runnable_wait, slices = map(int, stat.read().split())
    except (OSError, ValueError):
        return None
    return runtime, runnable_wait, slices


def _linux_schedstats_enabled():
    try:
        with open("/proc/sys/kernel/sched_schedstats", encoding="ascii") as enabled:
            return enabled.read().strip() == "1"
    except OSError:
        return None


def _call_profile(forward, batch):
    import cProfile

    profile = cProfile.Profile()
    output = profile.runcall(forward, batch)
    return output, _profile_entries(profile)


def _profile_entries(profile):
    entries = profile.getstats()

    def label(code):
        if isinstance(code, str):
            return code
        return f"{code.co_filename}:{code.co_firstlineno}:{code.co_name}"

    def entry(row):
        return dict(call=label(row.code), calls=row.callcount,
                    self_ms=1000 * row.inlinetime, total_ms=1000 * row.totaltime)

    hottest = sorted(entries, key=lambda r: r.inlinetime, reverse=True)[:8]
    return dict(
        self=[entry(row) for row in hottest],
        callers=[
            dict(parent=label(parent.code), **entry(child))
            for child, parent in sorted(((child, parent) for parent in entries for child in parent.calls or ()
                                        if any(child.code == row.code for row in hottest)),
                                        key=lambda pair: pair[0].inlinetime, reverse=True)[:8]
        ])


class DecoderCpuProfile:
    """Profile selected host-only operations with the calling thread's CPU clock."""

    def __init__(self):
        from cProfile import Profile

        self._profiles = {name: Profile(timer=time.thread_time_ns, timeunit=1e-9)
                          for name in ("layout", "controller")}
        self.calls = dict.fromkeys(self._profiles, 0)

    def run(self, name, operation, *args, **kwargs):
        self.calls[name] += 1
        return self._profiles[name].runcall(operation, *args, **kwargs)

    def collect(self, requests):
        if self.calls != {"layout": 1, "controller": requests} or requests <= 0:
            raise RuntimeError("decoder CPU probe missed a layout or controller call")
        return {name: dict(calls=self.calls[name], **_profile_entries(profile))
                for name, profile in self._profiles.items()}


class PromptAllocatorHistory:
    """Diagnostic-only allocator stack capture for one measured prompt call."""

    max_entries = 8192

    def __init__(self, device, wave, q, output):
        import torch

        self.device = device
        self.memory = torch.cuda.memory
        self.target = wave, q
        self.output = output
        self.snapshot = None

    def call(self, forward, batch, wave, q):
        if (wave, q) != self.target:
            return forward(batch)
        if self.snapshot is not None:
            raise RuntimeError("allocator history target matches more than one prompt group")
        self.memory._record_memory_history(enabled="all", context="all", stacks="all",
                                           max_entries=self.max_entries, device=self.device,
                                           clear_history=True)
        try:
            value = forward(batch)
            self.snapshot = self.memory._snapshot(self.device)
        finally:
            self.memory._record_memory_history(enabled=None, device=self.device)
        return value

    def write(self):
        if self.snapshot is None:
            raise RuntimeError("allocator history target was not observed in the measured windows")
        traces = self.snapshot["device_traces"]
        events = [event for device in traces for event in device]
        receipt = dict(diagnostic_only=True, wave=self.target[0], q=self.target[1],
                       max_entries=self.max_entries, trace_counts=[len(device) for device in traces],
                       possibly_truncated=any(len(device) >= self.max_entries for device in traces),
                       segment_events=[dict(action=event["action"], size=event["size"])
                                       for event in events if event["action"] in ("segment_alloc", "segment_map")],
                       snapshot_file=self.output.name)
        with self.output.open("x") as file:
            json.dump(dict(receipt=receipt, snapshot=self.snapshot), file, separators=(",", ":"))
        return receipt


def prime_prompt_small_pool(device, mib):
    """Populate native small-pool capacity on the current inference stream."""
    import torch

    if type(mib) is not int or mib not in PROMPT_SMALL_POOL_PRIME_MIBS:
        raise ValueError("unsupported small-pool diagnostic size")
    start, page = time.perf_counter_ns(), 1 << 20
    before = torch.cuda.memory_stats(device)
    # Keep all pages live at once; a loop with one temporary would reuse a single page.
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


class PromptTrace:
    """Record measured prompt groups; read events after the runner's final sync."""

    allocator_counters = ("num_device_alloc", "num_device_free", "num_alloc_retries",
                          "num_sync_all_streams", "num_ooms", "reserved_bytes.all.current")

    def __init__(self, device, *, schedstat=False, profile_waves=(), memory_stats=False,
                 allocator_history=None):
        import torch

        self.stream = torch.cuda.current_stream(device)
        self.event = torch.cuda.Event
        self.rows = []
        self.events = []
        self.wave = None
        self.group = None
        self.schedstat = schedstat
        self.schedstats_enabled = _linux_schedstats_enabled() if schedstat else None
        self.profile_waves = frozenset(profile_waves)
        self.memory_stats = (lambda: torch.cuda.memory_stats(device)) if memory_stats else None
        self.allocator_history = allocator_history

    def begin_wave(self, wave):
        self.wave = dict(wave=wave, groups=[], checks=[])
        self.rows.append(self.wave)

    def end_wave(self, *, prefill_ms, wall_ms, prefill_q, decoder_q):
        self.wave.update(prefill_ms=prefill_ms, wall_ms=wall_ms, prefill_q=prefill_q, decoder_q=decoder_q)
        if [group["q"] for group in self.wave["groups"]] != prefill_q:
            raise RuntimeError("prompt trace does not match the physical prefill ledger")
        self.wave = None

    def begin_group(self, jobs):
        self.group = dict(requests=len(jobs), q=sum(len(rows) for _, rows, _, _ in jobs),
                          phases={})
        self.wave["groups"].append(self.group)
        self.tick, self.thread_tick = time.perf_counter_ns(), time.thread_time_ns()

    def mark(self, name):
        now, thread = time.perf_counter_ns(), time.thread_time_ns()
        self.group["phases"][name] = dict(wall_ms=(now-self.tick)/1e6,
                                          thread_ms=(thread-self.thread_tick)/1e6)
        self.tick, self.thread_tick = now, thread

    def call(self, forward, batch):
        begin, end = self.event(enable_timing=True), self.event(enable_timing=True)
        stat_before = _linux_thread_schedstat() if self.schedstat else None
        mem_before = self.memory_stats() if self.memory_stats is not None else None
        begin.record(self.stream)
        if self.wave["wave"] in self.profile_waves:
            value, calls = _call_profile(forward, batch)
            self.group["model_calls"] = calls
        elif self.allocator_history is not None:
            value = self.allocator_history.call(forward, batch, self.wave["wave"], self.group["q"])
        else:
            value = forward(batch)
        end.record(self.stream)
        if mem_before is not None:
            mem_after = self.memory_stats()
            self.group["model_allocator_delta"] = {
                k: mem_after[k] - mem_before[k]
                for k in self.allocator_counters if k in mem_before and k in mem_after
            }
        if stat_before is not None and (stat_after := _linux_thread_schedstat()) is not None:
            runtime, wait, slices = (b-a for a, b in zip(stat_before, stat_after))
            self.group["model_schedstat"] = dict(runtime_ms=runtime/1e6, runnable_wait_ms=wait/1e6,
                                                  slices=slices, kernel_enabled=self.schedstats_enabled)
        self.events.append((self.group, begin, end))
        return value

    def end_group(self):
        self.mark("settle_prompt")
        self.group = None

    def record_check(self, pending):
        start, thread = time.perf_counter_ns(), time.thread_time_ns()
        value = pending.item()
        self.wave["checks"].append(dict(deferred=self.group is None,
                                         wall_ms=(time.perf_counter_ns()-start)/1e6,
                                         thread_ms=(time.thread_time_ns()-thread)/1e6))
        return value

    def collect(self, expected):
        if len(self.rows) != expected or self.wave is not None:
            raise RuntimeError("prompt trace does not cover the measured windows")
        for group, begin, end in self.events:
            group["model_stream_ms"] = begin.elapsed_time(end)
        if self.allocator_history is not None:
            receipt = self.allocator_history.write()
            for row in self.rows:
                if row["wave"] == receipt["wave"]:
                    next(group for group in row["groups"] if group["q"] == receipt["q"])[
                        "model_allocator_history"] = receipt
        return self.rows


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
