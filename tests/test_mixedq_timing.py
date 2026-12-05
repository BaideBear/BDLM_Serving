import sys
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime import mixedq_timing as timing


@pytest.fixture
def fake_cuda(monkeypatch):
    state = SimpleNamespace(milliseconds=0, syncs=0, allocations=0)

    def synchronize():
        state.syncs += 1

    stream = SimpleNamespace(synchronize=synchronize)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            state.allocations += 1

        def record(self, on_stream):
            assert on_stream is stream
            self.at = state.milliseconds

        def elapsed_time(self, end):
            return end.at - self.at

    torch = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda _: stream, Event=Event))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: state.milliseconds * 1_000_000)
    return state


def test_detail_aggregates_intervals_with_one_wait_and_reuses_events(fake_cuda):
    wave = timing.WaveTiming("cuda", detail=True)

    def forward(count):
        assert timing.detailed_forward() is wave
        for _ in range(count):
            with wave.device_interval("kv_write"):
                fake_cuda.milliseconds += 2
        fake_cuda.milliseconds += 1

    for idx, count in enumerate((2, 1), 2):
        wave.begin()
        wave.call(forward, count)
        assert timing.detailed_forward() is None
        result = wave.finish()
        assert result["phase_device_ms"] == {"kv_write": 2 * count}
        assert result["phase_device_calls"] == {"kv_write": count}
        assert result["forward_cuda_ms"] == 2 * count + 1
        assert fake_cuda.syncs == idx
        assert fake_cuda.allocations == 6


def test_coarse_and_failure_clear_detail_scope(fake_cuda):
    def forward():
        assert timing.detailed_forward() is None
        fake_cuda.milliseconds += 1

    coarse = timing.WaveTiming("cuda")
    coarse.begin()
    coarse.call(forward)
    assert "phase_device_ms" not in coarse.finish()
    assert fake_cuda.allocations == 2

    detail = timing.WaveTiming("cuda", detail=True)
    detail.begin()

    def fail():
        with detail.device_interval("kv_write"):
            raise ValueError("test failure")

    with pytest.raises(ValueError, match="test failure"):
        detail.call(fail)
    assert timing.detailed_forward() is None


def test_detail_flag_enables_wave_timing_without_coarse_flag(fake_cuda, monkeypatch):
    monkeypatch.delenv("BDLM_MIXEDQ_PROFILE", raising=False)
    monkeypatch.setenv("BDLM_MIXEDQ_PROFILE_DETAIL", "1")
    assert timing.WaveTiming.from_environment("receipt.jsonl", "cuda").detail


def test_prompt_trace_reads_events_without_adding_a_sync(fake_cuda, monkeypatch):
    schedstat = iter([(1_000_000, 4_000_000, 20), (3_000_000, 9_000_000, 22)])
    monkeypatch.setattr(timing, "_linux_thread_schedstat", lambda: next(schedstat))
    monkeypatch.setattr(timing, "_linux_schedstats_enabled", lambda: False)
    trace = timing.PromptTrace("cuda", schedstat=True)
    trace.begin_wave(0)
    trace.begin_group([(None, (0, 1), 2, 0)])
    fake_cuda.milliseconds += 2
    trace.mark("reserve_slots")

    def forward(_):
        fake_cuda.milliseconds += 7
        return "same output"

    assert trace.call(forward, None) == "same output"
    trace.mark("model_submit")
    trace.end_group()
    assert trace.record_check(SimpleNamespace(item=lambda: True))
    trace.end_wave(prefill_ms=10, wall_ms=20, prefill_q=[2], decoder_q=8)
    row, = trace.collect(1)
    assert fake_cuda.syncs == 0
    assert row["groups"][0]["model_stream_ms"] == 7
    assert row["groups"][0]["model_schedstat"] == dict(runtime_ms=2, runnable_wait_ms=5, slices=2,
                                                       kernel_enabled=False)
    assert row["groups"][0]["phases"]["reserve_slots"]["wall_ms"] == 2
    assert row["checks"][0]["deferred"]
