from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


fifo = import_module("experiments.sdar-serving.mixedq_fifo")
native = import_module("experiments.sdar-serving.native_fifo")
unit = import_module("experiments.sdar-serving.test_budget_wave")


def test_split_uses_exactly_256_warmup_even_at_bs256(monkeypatch):
    calls = []
    def run(requests, backend, *, max_active):
        calls.append((len(requests), max_active))
        return len(requests)
    monkeypatch.setattr(native, "run_fifo", run)
    reqs = [SimpleNamespace(rid=str(i)) for i in range(2304)]
    assert native.run_phases(reqs[:256], reqs[256:], None, max_active=256) == {
        "warmup": 256, "measurement": 2048}
    assert calls == [(256, 256), (2048, 256)]
    with pytest.raises(ValueError, match="overlap"):
        native.run_phases(reqs[:256], reqs[:2048], None, max_active=256)


def test_one_decoder_wave_per_dispatch_refills_releases_and_counts_eos_and_debt():
    class Driver(unit.Driver):
        def __init__(self):
            self.live = []
            self.physical_forwards = 0
            self.reverse = False
            self.reserved = []
            self.occupancies = []
            self.released = []

        def admit(self, state):
            r = SimpleNamespace(state=state, kv_ids=[])
            self.live.append(r)
            return r

        def prefill(self):
            for live in self.live:
                s = live.state
                if s.controller is None:
                    live.kv_ids = list(s.spec.prompt_ids)
                    s.finish_prefill(s.origin)
                    # Delayed EOS makes b survive a refill and c drain alone.
                    def sampler(z, s=s):
                        token = 7 if s.spec.request_id in ("b", "c") and not s.version else 151645
                        return torch.full(z.shape[:2], token), torch.ones(z.shape[:2])
                    s.backend.sample = sampler

        def reserve_wave(self, jobs):
            self.reserved = [(id(l), tuple(rows), end) for l, rows, end, _ in jobs]
            for live, _, end, _ in jobs:
                live.kv_ids.extend([None] * (end - len(live.kv_ids)))

        def forward(self, jobs, *, selected):
            assert self.reserved == [(id(l), tuple(rows), end) for l, rows, end, _ in jobs]
            self.reserved = []
            self.occupancies.append(tuple(live.state.spec.request_id for live in self.live))
            logits, plan = super().forward(jobs, selected=selected)
            return logits[:, :1].expand(-1, 151670), plan

        def release(self, live):
            self.released.append(live.state.spec.request_id)

    d = Driver()
    # One paid action per request, using the real planner quote and same execute path.
    def plan(menus, *, quoted_defaults, rids):
        picked = [menu[0] for menu in menus]
        return dict(actual_q=sum(a.rows for a in picked), actions=[
            dict(rid=r, offer=a.offer, quoted_rows=a.rows, flags=a.flags)
            for r, a in zip(rids, picked, strict=True)])
    b = fifo.MixedQBackend(d, SimpleNamespace(configured_concurrency=2, plan_menus=plan),
                           unit.Gains(), device="cpu", special_ids=(), synchronize=lambda: None)
    reqs = [native.NativeRequest(r, (23,)*n, 412, 512) for r, n in zip("abc", (32, 33, 17))]
    report = native.run_fifo(reqs, b, max_active=2)
    assert report["completed_requests"] == 3 and d.released == list("abc")
    assert ("b", "c") in d.occupancies and d.occupancies[-1] == ("c",)
    assert report["decoder_forwards"] == d.physical_forwards == len(d.occupancies)
    assert report["decoder_m2t"] > report["committed_non_special_tokens"] > 0
    assert report["decoder_query_rows"] > report["decoder_m2t"]
    assert report["prompt_prefill_query_rows"] == 82
    assert not d.live and not b.ledger
