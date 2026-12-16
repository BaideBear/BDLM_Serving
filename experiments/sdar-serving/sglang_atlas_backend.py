"""Forkable SDAR atlas projections paid by the SGLang ModelRunner.

The controller and sampler are the SDAR atlas ones.  A fork owns its RNG,
token-version ledger and a copy of its physical KV slots.  Only one fork is
installed in the SGLang request pool at a time.
"""
from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import torch

from bdlm_serving.runtime.batch import ModelFacade
from bdlm_serving.runtime.mixedq_llada_v1 import Projection
from bdlm_serving.runtime.mixedq_request import RequestSpec
from bdlm_serving.runtime.mixedq_request_srt import _Driver


atlas = import_module("experiments.sdar-serving.atlas_sampler")
wave = import_module("experiments.sdar-serving.srt_wave")


class _GrantedStep:
    def _project(self, rows, phase, *args, **kwargs):
        # The planned-projection arguments (keys, end) pass straight through to the request.
        if phase == "gate_observation" and self.backend.offer is None:
            if not rows or tuple(rows) != self.span() or len(rows) > 32:
                raise RuntimeError("SDAR shadow gate requires the active B32 span")
            self.backend.offer = 32
            try:
                return super()._project(rows, phase, *args, **kwargs)
            finally:
                self.backend.offer = None
        return super()._project(rows, phase, *args, **kwargs)

    def step(self, q):
        if self.backend.offer is not None:
            raise RuntimeError("nested SDAR atlas grant")
        self.backend.offer = q
        try:
            return super().step(q)
        finally:
            self.backend.offer = None


class SglangAtlasRequest(_GrantedStep, atlas.AtlasRequest):
    def fork(self):
        other = super().fork()
        other.backend.owner = other
        return other


def frozen_request(request):
    """Switch only the Mixed-Q probe arm to the shared frozen row policy."""
    cls = getattr(atlas, "FrozenAtlasRequest", None)
    if cls is None or not issubclass(cls, atlas.AtlasRequest):
        raise RuntimeError("FrozenAtlasRequest is required for Mixed-Q SDAR probes")

    class BoundFrozenRequest(_GrantedStep, cls):
        def fork(self):
            other = super().fork()
            other.backend.owner = other
            return other

    request.__class__ = BoundFrozenRequest
    request.backend.owner = request
    request.backend.padding_dirty_ignored = tuple(sorted(
        row for row in request.dirty if row >= request.end))
    request.dirty.difference_update(request.backend.padding_dirty_ignored)
    suffix = tuple(range(request.origin // 32 * 32, request.origin))
    missing = tuple(row for row in suffix if row not in request.backend.bank.initialized)
    if missing:
        if missing != suffix:
            raise RuntimeError("frozen prompt fork has a partially paid suffix")
        request.backend.offer = 32
        try:
            _, bill = request.backend.project(
                missing, [request.ids[row] for row in missing],
                set(range(request.origin)), request.origin, "prompt_suffix",
            )
        finally:
            request.backend.offer = None
        request.backend.prompt_suffix = bill
    return request


class AtlasServingRequest(wave.ServingRequest):
    """The native mother commits complete prompt blocks, not the partial head."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefill_end = self.origin // 32 * 32
        if not self.prefill_end:
            self.finish_prefill(0)

    def finish_prefill(self, end):
        if end != self.prefill_end or self.controller is not None:
            raise RuntimeError("native SDAR requires complete B32 prompt prefill")
        if end:
            rows = tuple(range(end))
            self.backend.pending = (
                (rows, self.spec.prompt_ids[:end], frozenset(rows), end),
                None, True,
            )
        self.controller = atlas.AtlasRequest(
            self.backend, self.spec.prompt_ids, cap=self.spec.max_new_tokens,
            mask_id=self.mask_id, eos_ids=(151645, 151643),
            special_ids=self.special_ids,
        )
        if self.backend.pending is not None:
            raise RuntimeError("native prompt prefill was not consumed")


class SglangAtlasBackend:
    def __init__(self, driver, live, controller, *, seed):
        self.driver, self.live, self.owner = driver, live, controller
        self.device = driver.runner.device
        self.bank = SimpleNamespace(
            capacity=len(live.slots),
            initialized=set(controller.backend.bank.initialized),
        )
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.slots = torch.tensor(live.slots, dtype=torch.long, device=self.device)
        self.buffers = tuple(
            tensor for layer in range(driver.layers)
            for tensor in driver.runner.token_to_kv_pool.get_kv_buffer(layer)
        )
        self.saved = tuple(t.index_select(0, self.slots) for t in self.buffers)
        self.kv_ids = list(live.kv_ids)
        self.calls = []
        self.offer = None
        self.prompt_suffix = None
        self.padding_dirty_ignored = ()

    def fork(self):
        other = object.__new__(type(self))
        other.driver, other.live, other.owner = self.driver, self.live, None
        other.device, other.slots, other.buffers = self.device, self.slots, self.buffers
        other.bank = SimpleNamespace(
            capacity=self.bank.capacity, initialized=set(self.bank.initialized),
        )
        other.generator = torch.Generator(device=self.device)
        other.generator.set_state(self.generator.get_state().clone())
        other.saved = tuple(t.clone() for t in self.saved)
        other.kv_ids = list(self.kv_ids)
        other.calls = []
        other.offer = None
        other.prompt_suffix = self.prompt_suffix
        other.padding_dirty_ignored = self.padding_dirty_ignored
        return other

    def sample(self, logits):
        return ModelFacade.sdar_sample(self, logits)

    def project(self, rows, inputs, clean, end, phase):
        rows, inputs, clean = tuple(rows), tuple(inputs), frozenset(clean)
        if (self.owner is None or not rows or rows != tuple(sorted(set(rows)))
                or len(rows) != len(inputs) or end > self.bank.capacity
                or not set(rows) <= clean <= self.bank.initialized | set(rows)
                or max(clean) + 1 != end):
            raise ValueError("invalid SGLang SDAR atlas projection")
        offer = self.offer
        if offer not in (4, 8, 16, 32, 64) or len(rows) > offer:
            raise ValueError("SGLang SDAR projection needs a legal grant covering actual rows")
        state = self.live.state
        state.controller, state.backend = self.owner, self
        self.live.kv_ids = list(self.kv_ids)
        for tensor, saved in zip(self.buffers, self.saved, strict=True):
            tensor.index_copy_(0, self.slots, saved)
        call = Projection(
            rows=rows,
            sampled=tuple(r for r in rows if self.owner.ids[r] == self.owner.mask_id),
            phase=phase,
            inputs=inputs,
            keys=clean,
            end=end,
            paid_dirty=tuple(r for r in rows if r in self.owner.dirty),
            request_id=state.spec.request_id,
            revision=state.version,
            requested_q=offer,
        )
        before = self.driver.physical_forwards
        logits, plan = self.driver.forward(
            [(self.live, rows, end, end - len(rows))],
            selected=[(self.live, call, end)],
        )
        if (self.driver.physical_forwards != before + 1 or plan.flat_size != len(rows)
                or tuple(plan.request_order_positions) != rows
                or tuple(plan.request_qo_indptr) != (0, len(rows))
                or logits.shape != (len(rows), self.driver.vocab)):
            raise RuntimeError("SGLang paid projection changed SDAR physical rows")
        self.bank.initialized.update(rows)
        self.kv_ids = list(self.live.kv_ids)
        self.saved = tuple(t.index_select(0, self.slots) for t in self.buffers)
        bill = dict(F=1, Q=len(rows), grant_q=offer, phase=phase, rows=list(rows),
                    visible_kv=end, attention_route=self.driver.backend,
                    model_runner="SGLang", request_id=state.spec.request_id)
        self.calls.append(bill)
        return logits.unsqueeze(0), bill


def open_request(runner, config, bind, row, *, special_ids):
    """Allocate and pay the aligned prompt prefix exactly once."""
    driver = _Driver(
        runner, config, bind, {}, schedule_transport=True,
        backend="flashinfer_fa2", prefill_backend="sglang_triton",
        audit_kv=False, frozen=True, single_schedule_plan=True,
    )
    before = driver.available()
    spec = RequestSpec(
        f"sdar-atlas-{row['index']:03d}", tuple(row["input_ids"]), 32, 512,
    )
    state = AtlasServingRequest(
        spec, row["seed"], runner.device, special_ids=special_ids,
    )
    live = driver.admit(state)
    try:
        capacity = ((state.origin + spec.max_new_tokens + 31) // 32) * 32
        driver.reserve(live, capacity)
        driver.prefill()
        original = state.controller
        if original is None:
            raise RuntimeError("SGLang prompt prefix was not settled")
        original.__class__ = SglangAtlasRequest
        backend = SglangAtlasBackend(driver, live, original, seed=row["seed"])
        original.backend = state.backend = backend
        return driver, live, original, before
    except BaseException:
        driver.release(live)
        raise


def close_request(driver, live, before):
    torch.cuda.synchronize(driver.runner.device)
    driver.release(live)
    if driver.available() != before:
        raise RuntimeError("SDAR atlas leaked an SGLang request or KV lease")
