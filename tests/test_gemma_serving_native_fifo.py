"""CPU-only queue/accounting tests. Test doubles do not qualify native GPU batching."""
from dataclasses import replace
from importlib import import_module
import json

import pytest

fifo = import_module("experiments.gemma-serving.native_fifo")
Request, Result, Wave = fifo.NativeRequest, fifo.NativeResult, fifo.NativeWave


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 1000
        return self.now

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


def request(rid, *, arrival_ns=0):
    return Request(rid, (5, 9), 123, 256, arrival_ns)


class WaveBackend:
    max_active = 64
    identity = dict(backend="cpu_test_double", sglang_native_dense=False, bs64_qualified=False)

    def __init__(self, ticks):
        self.ticks = dict(ticks)
        self.calls = {}
        self.live = set()
        self.opened = []
        self.released = []

    def synchronize(self):
        pass

    def open(self, req):
        assert req.rid not in self.live
        self.live.add(req.rid)
        self.calls[req.rid] = 0
        self.opened.append(req.rid)
        return req

    def release(self, req):
        self.live.remove(req.rid)
        self.released.append(req.rid)

    def advance(self, active):
        completed = []
        for req in active:
            self.calls[req.rid] += 1
            if self.calls[req.rid] == self.ticks[req.rid]:
                completed.append(Result(req.rid, (7, 1), 1, "eos",
                                        self.calls[req.rid], 256 * self.calls[req.rid],
                                        0, 0, len(req.input_ids)))
        return Wave(tuple(completed), 256 * len(active), (len(active),))


def run(reqs, backend, max_active=2):
    clock = Clock()
    return fifo.run_fifo(reqs, backend, max_active=max_active, clock=clock, sleeper=clock.sleep)


def test_refill_before_slow_original_request_finishes_and_drain():
    backend = WaveBackend(dict(a=4, b=1, c=1, d=2, e=1))
    report = run([request(x) for x in "abcde"], backend)
    assert [d["active"] for d in report["dispatches"]] == [
        ("a", "b"), ("a", "c"), ("a", "d"), ("a", "d"), ("e",)]
    assert backend.opened == list("abcde")
    assert backend.released == ["b", "c", "a", "d", "e"]
    assert not backend.live
    assert report["completed_requests"] == 5
    assert report["decoder_forwards"] == 5
    assert report["decoder_request_participations"] == 9
    assert report["decoder_query_rows"] == 9 * 256
    assert report["mean_decoder_q_per_participation"] == 256
    assert report["decoder_q_per_physical_forward"] == 9 * 256 / 5
    assert report["decoder_occupancy_histogram"] == {1: 1, 2: 4}
    assert report["decoder_m2t_per_physical_forward"] is None
    assert report["wall_seconds"] > 0
    assert json.loads(json.dumps(report))["results"][0]["rid"] == "a"


def test_future_head_does_not_enter_before_arrival():
    backend = WaveBackend(dict(a=1, b=1, c=1))
    report = run([request("a"), request("b", arrival_ns=1_000_000),
                  request("c", arrival_ns=1_000_000)], backend)
    assert [d["active"] for d in report["dispatches"]] == [("a",), ("b", "c")]
    assert report["requests"]["b"]["admitted_ns"] >= 1_000_000
    assert report["wall_seconds"] >= 0.001


@pytest.mark.parametrize("reqs", [
    [], [request("a"), request("a")],
    [request("a", arrival_ns=1), request("b")],
])
def test_invalid_fifo_rejected_before_backend_opens(reqs):
    backend = WaveBackend(dict(a=1, b=1))
    with pytest.raises(ValueError):
        run(reqs, backend)
    assert backend.opened == []


def test_unsupported_concurrency_fails_before_any_work():
    backend = WaveBackend(dict(a=1))
    backend.max_active = 1
    with pytest.raises(ValueError, match="at most 1"):
        run([request("a")], backend, max_active=64)
    assert backend.opened == []


@pytest.mark.parametrize("kind", ["foreign", "duplicate", "bad_q", "bad_occupancy", "bad_cap", "zero_progress"])
def test_invalid_physical_or_completion_ledger_invalidates_run_and_releases(kind):
    backend = WaveBackend(dict(a=1))
    original = backend.advance

    def invalid(active):
        wave = original(active)
        result = wave.completed[0]
        if kind == "foreign":
            return replace(wave, completed=(replace(result, rid="other"),))
        if kind == "duplicate":
            return replace(wave, completed=(result, result))
        if kind == "bad_q":
            return replace(wave, decoder_q=1)
        if kind == "bad_occupancy":
            return replace(wave, decoder_active_counts=(2,))
        if kind == "bad_cap":
            return replace(wave, completed=(replace(result, stop="cap"),))
        return Wave((), 0, ())

    backend.advance = invalid
    with pytest.raises(RuntimeError):
        run([request("a")], backend)
    assert not backend.live


def test_block_aligned_prefill_is_explicit_and_reports_physical_rows():
    req = replace(request("a"), input_ids=(5,) * 37)

    class AlignedPrefill(WaveBackend):
        def advance(self, active):
            wave = super().advance(active)
            result, = wave.completed
            return replace(wave, completed=(replace(result, prefill_q=32),))

    backend = AlignedPrefill(dict(a=1))
    with pytest.raises(RuntimeError, match="prompt/cap"):
        run([req], backend)
    assert not backend.live

    report = fifo.run_fifo([req], AlignedPrefill(dict(a=1)), prefill_block=32, clock=Clock())
    assert report["prompt_prefill_query_rows"] == 32


def test_immediate_eos_is_a_successful_zero_token_completion():
    result = Result("a", (), 0, "eos", 1, 32, 0, 0, 0)
    assert result.committed_tokens == 0
    with pytest.raises(ValueError):
        replace(result, stop="cap")


def test_failure_never_returns_a_successful_throughput_and_releases():
    backend = WaveBackend(dict(a=1, b=1))

    def fail(active):
        raise RuntimeError("test OOM")

    backend.advance = fail
    with pytest.raises(RuntimeError, match="test OOM"):
        run([request("a"), request("b")], backend)
    assert not backend.live
    assert backend.released == ["a", "b"]


def test_observed_m2t_is_accepted_only_with_matching_request_ledger():
    backend = WaveBackend(dict(a=1, b=1))
    original = backend.advance

    def observed(active):
        wave = original(active)
        return replace(wave, decoder_m2t=len(active) * 3,
                       completed=tuple(replace(r, decoder_m2t=3) for r in wave.completed))

    backend.advance = observed
    report = run([request("a"), request("b")], backend)
    assert report["decoder_m2t_per_physical_forward"] == 6
    assert report["m2t_status"] == "observed"


def test_warmup_and_measurement_have_separate_clocks_and_fresh_lifetimes():
    warmup = [request(f"warm-{i}") for i in range(256)]
    measurement = [request("measured")]
    backend = WaveBackend({r.rid: 1 for r in warmup + measurement})
    clock = Clock()
    report = fifo.run_warmed_fifo(warmup, measurement, backend, max_active=2,
                                 clock=clock, sleeper=clock.sleep)
    assert report["warmup"]["completed_requests"] == 256
    assert report["measurement"]["completed_requests"] == 1
    assert report["measurement"]["decoder_forwards"] == 1
    assert report["measurement"]["request_order"] == ("measured",)
    assert report["measurement"]["wall_seconds"] < report["warmup"]["wall_seconds"]
    assert not backend.live
    with pytest.raises(ValueError, match="disjoint"):
        fifo.run_warmed_fifo(warmup, [warmup[0]], backend)
    with pytest.raises(ValueError, match="warmup"):
        fifo.run_warmed_fifo(warmup[:2], measurement, backend)


@pytest.mark.parametrize("kwargs", [
    dict(seed=True), dict(seed=-1), dict(seed=1 << 63),
    dict(max_new_tokens=257), dict(arrival_ns=-1), dict(input_ids=[1, 2]),
])
def test_request_contract(kwargs):
    fields = dict(rid="r", input_ids=(1, 2), seed=123)
    fields.update(kwargs)
    with pytest.raises(ValueError):
        Request(**fields)


def test_input_manifest_binds_order_seed_cap_and_prompt():
    original = [request("a"), request("b")]
    report = run(original, WaveBackend(dict(a=1, b=1)))
    for changed in [
        list(reversed(original)),
        [replace(original[0], seed=124), original[1]],
        [replace(original[0], max_new_tokens=512), original[1]],
        [replace(original[0], input_ids=(6, 7)), original[1]],
    ]:
        new = run(changed, WaveBackend(dict(a=1, b=1)))
        assert new["input_manifest_sha256"] != report["input_manifest_sha256"]
