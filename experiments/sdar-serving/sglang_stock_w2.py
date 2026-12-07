"""Stock FlowBlock W2 mother with SGLang as the only model forward.

The controller, slot decoder, gate, virtual tail and absolute KV scatter are
the pinned stock FlowBlock W2 ones from :mod:`atlas_sampler_flow2`. Only the
model call is replaced: every paid row is executed through an SGLang
``ModelRunner.forward``. There is deliberately no active_w2 substitute and no
Transformers forward fallback.

The mother and per-step side probes use separate SGLang requests. Side probes
install the stock branch KV canvas into a dedicated probe request and run the
paid sparse rows through the real SGLang driver plan; active_w2 and
Transformers fallbacks are not used.

Independent shard entry:
  python -m experiments.sdar-serving.sglang_stock_w2 --mode check \
    --original ... --extension ... --checkpoint ... --checkout ... \
    --source ... --indices 0
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from bdlm_serving.methods.flowblock import control
from bdlm_serving.runtime.batch import ModelFacade
from bdlm_serving.runtime.mixedq_llada_v1 import Projection
from bdlm_serving.runtime.mixedq_plan import (
    MixedQReceipt, RequestReceipt, ResidentSlot, WriteSlot, build_plan,
)
from bdlm_serving.runtime.mixedq_request import RequestSpec
from bdlm_serving.runtime.mixedq_request_srt import _Driver
from bdlm_serving.runtime.mixedq_srt import bind, bind_prompt

flow2 = import_module("experiments.sdar-serving.atlas_sampler_flow2")
atlas = import_module("experiments.sdar-serving.atlas_sampler")

B = 32


class SglangStockW2Unsupported(RuntimeError):
    pass


def _require(ok, message):
    if not ok:
        raise SglangStockW2Unsupported(message)


class _ZeroEmbedding:
    """The stock controller only needs the embedding shape; SGLang uses IDs."""

    def __init__(self, hidden, device):
        self.hidden, self.device = int(hidden), device

    def __call__(self, ids):
        return torch.zeros((*ids.shape, self.hidden), dtype=torch.bfloat16,
                           device=self.device)


def _model_config(runner, config):
    if config is not None:
        return dict(config)
    model = getattr(runner, "model_config", None)
    values = {
        "vocab_size": getattr(model, "vocab_size", None),
        "num_hidden_layers": getattr(model, "num_hidden_layers", None),
        "hidden_size": getattr(model, "hidden_size", None),
    }
    for name in ("num_attention_heads", "num_key_value_heads", "head_dim"):
        value = getattr(model, name, None)
        if value is not None:
            values[name] = value
    _require(values["vocab_size"] and values["num_hidden_layers"],
             "SGLang runner needs vocab_size/num_hidden_layers or an explicit config")
    return values


def _sglang_batch(runner, input_ids, positions, out_cache_loc, *, visible,
                  prefix, lengths, row):
    """One eager SGLang DLLM_EXTEND batch with explicit write slots."""
    try:
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode, ForwardBatch, ForwardMode,
        )
    except ImportError as exc:
        raise SglangStockW2Unsupported(
            "SGLang ForwardBatch is unavailable; pass batch_factory only in CPU tests"
        ) from exc

    def tensor(values, dtype=torch.int64):
        return torch.as_tensor(values, dtype=dtype, device=runner.device)

    return ForwardBatch(
        forward_mode=ForwardMode.DLLM_EXTEND,
        batch_size=1,
        input_ids=tensor(input_ids),
        positions=tensor(positions),
        req_pool_indices=tensor([row]),
        seq_lens=tensor([visible]),
        seq_lens_cpu=torch.tensor([visible], dtype=torch.int64),
        seq_lens_sum=visible,
        out_cache_loc=tensor(out_cache_loc),
        extend_num_tokens=lengths,
        extend_seq_lens=tensor([lengths], torch.int32),
        extend_prefix_lens=tensor([prefix], torch.int32),
        extend_start_loc=tensor([0], torch.int32),
        extend_seq_lens_cpu=[lengths],
        extend_prefix_lens_cpu=[prefix],
        extend_logprob_start_lens_cpu=[0],
        num_token_non_padded=tensor(lengths, torch.int32),
        num_token_non_padded_cpu=lengths,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        spec_algorithm=getattr(runner, "spec_algorithm", None),
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool=runner.token_to_kv_pool,
        attn_backend=runner.attn_backend,
    )


class SglangStockForward:
    """The SGLang adapter used by one stock W2 mother.

    The tail buffer keeps the stock physical-64 layout. Query rows write to
    ``slots[head:head+64]`` while their position IDs clamp at
    ``physical_end-1``; rows beyond the canvas therefore remain virtual even
    though each layer writes a real 64-row KV block.
    """

    def __init__(self, runner, driver, live, *, physical_end, mask_id, seed,
                 batch_factory=None, probe_live=None):
        self.runner, self.driver, self.live = runner, driver, live
        self.probe_live = probe_live
        self.device = (runner.device if isinstance(runner.device, torch.device)
                       else torch.device(runner.device))
        self.row = int(live.row)
        self.slots = tuple(int(slot) for slot in live.slots)
        self.capacity = len(self.slots)
        self.physical_end = int(physical_end)
        self.mask_id = int(mask_id)
        self.layers = int(driver.layers)
        self.vocab = int(driver.vocab)
        self.batch_factory = batch_factory or _sglang_batch
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.pending = None
        self.calls, self.audit = [], []
        self.embedding = _ZeroEmbedding(
            getattr(getattr(runner, "model_config", None), "hidden_size", 1),
            self.device,
        )
        self._verify_slots()

    def get_input_embeddings(self):
        return self.embedding

    def sample(self, logits):
        return ModelFacade.sdar_sample(SimpleNamespace(generator=self.generator), logits)

    def _verify_slots(self):
        for live in (self.live, self.probe_live):
            if live is None:
                continue
            slots = tuple(int(slot) for slot in live.slots)
            require = _require
            require(len(slots) >= self.physical_end + 64,
                    "stock W2 needs physical canvas plus 64 virtual-tail slots")
            require(len(slots) == len(set(slots)) and min(slots, default=-1) >= 0,
                    "SGLang stock W2 slot list is not unique and nonnegative")
            table = self.runner.req_to_token_pool.req_to_token
            require(table.ndim == 2 and table.shape[0] > int(live.row)
                    and table.shape[1] >= len(slots),
                    "SGLang request-to-token table cannot hold the stock canvas")
            actual = table[int(live.row), :len(slots)].tolist()
            require(actual == list(slots),
                    "SGLang request-to-token mapping disagrees with physical slots")

    def _kv(self):
        buffers = []
        for layer in range(self.layers):
            pair = self.runner.token_to_kv_pool.get_kv_buffer(layer)
            _require(len(pair) == 2 and pair[0].shape[0] > max(self.slots)
                     and pair[1].shape[0] > max(self.slots),
                     "SGLang KV pool is shorter than the stock slot canvas")
            buffers.append(pair)
        return buffers

    def _read(self, slot_ids):
        ids = torch.tensor(slot_ids, dtype=torch.long, device=self.device)
        out = []
        for k, v in self._kv():
            out.append((
                k.index_select(0, ids).transpose(0, 1).unsqueeze(0),
                v.index_select(0, ids).transpose(0, 1).unsqueeze(0),
            ))
        return out

    def _write_cache(self, cache, slot_ids):
        for layer, (k, v) in enumerate(self._read(slot_ids)):
            cache.update(k, v, layer)

    def _verify_prefix(self, cache, visible):
        data = getattr(cache, "data", None)
        _require(data is not None and data.ndim == 6
                 and data.shape[0] == self.layers and data.shape[1] == 2
                 and data.shape[5] == self._kv()[0][0].shape[-1],
                 "stock TailCache data does not have the SGLang KV layout")
        ids = torch.tensor(self.slots[:visible], dtype=torch.long, device=self.device)
        for layer, (k, v) in enumerate(self._kv()):
            actual_k = k.index_select(0, ids).transpose(0, 1)
            actual_v = v.index_select(0, ids).transpose(0, 1)
            expected_k = data[layer, 0, 0, :, :visible, :]
            expected_v = data[layer, 1, 0, :, :visible, :]
            _require(torch.equal(actual_k, expected_k)
                     and torch.equal(actual_v, expected_v),
                     f"stock W2 KV prefix diverged from SGLang slot {layer}")

    def _run(self, batch, input_ids):
        result, graph_used = self.runner.forward(batch)
        _require(not graph_used, "stock W2 requires one eager SGLang forward")
        logits = getattr(result, "full_logits", None)
        next_logits = getattr(result, "next_token_logits", None)
        target = getattr(getattr(batch, "input_ids", None), "device", self.device)
        valid = isinstance(logits, torch.Tensor) and tuple(logits.shape) == (
            len(input_ids), self.vocab)
        finite = None
        if valid:
            valid = logits.device == target and logits.dtype.is_floating_point
            if valid:
                finite = bool(torch.isfinite(logits).all().item())
                valid = finite
        _require(
            valid,
            "SGLang stock W2 full-logits contract failed: "
            f"full_logits shape={getattr(logits, 'shape', None)} "
            f"dtype={getattr(logits, 'dtype', None)} "
            f"device={getattr(logits, 'device', None)} "
            f"target={target} finite={finite} "
            f"next_token_logits shape={getattr(next_logits, 'shape', None)} "
            f"dtype={getattr(next_logits, 'dtype', None)} "
            f"device={getattr(next_logits, 'device', None)}",
        )
        return logits

    def _packed_plan(self, head, slots):
        resident = tuple(
            ResidentSlot(position, self.live.slots[position], 0)
            for position in range(head)
            if position < len(self.live.kv_ids)
            and self.live.kv_ids[position] is not None
        )
        writes = tuple(
            WriteSlot(position, slots[offset])
            for offset, position in enumerate(range(head, head + 64))
        )
        request = RequestReceipt(
            request_id=f"stock-w2-mother-{head}",
            requested_q=64,
            query_positions=tuple(range(head, head + 64)),
            block_start=head,
            head_end=head + 32,
            prefix_end=head,
            kv_epoch=0,
            writes=writes,
            resident=resident,
            tail_state="open",
            tail_end=head + 64,
            allow_dirty_reads=True,
        )
        return build_plan(MixedQReceipt((request,)))

    def prefill(self, input_ids, positions, visible, cache):
        input_ids, positions = list(input_ids), list(positions)
        q = len(input_ids)
        _require(q > 0 and len(positions) == q and visible == q
                 and positions == list(range(q)),
                 "stock W2 prefill positions/canvas drift")
        slots = list(self.slots[:q])
        _require(len(slots) == q, "stock W2 prefill exceeds the slot table")
        batch = self.batch_factory(
            self.runner, input_ids, positions, slots,
            visible=q, prefix=0, lengths=q, row=self.row,
        )
        if not isinstance(batch, SimpleNamespace):
            old_state = self.live.state
            self.live.state = SimpleNamespace(
                origin=q, prefill_end=q, ids=list(input_ids),
                head=0, dirty=set(), mask_id=self.mask_id,
            )
            try:
                bind_prompt(batch, [(self.live, tuple(range(q)), q, 0)],
                            "sglang_triton", **self.driver.attention_kwargs)
            finally:
                self.live.state = old_state
        logits = self._run(batch, input_ids)
        self._write_cache(cache, slots)
        kv_ids = self.live.kv_ids
        if len(kv_ids) < q:
            kv_ids.extend([None] * (q - len(kv_ids)))
        kv_ids[:q] = input_ids
        record = dict(phase="prefill", F=1, Q=q, rows=positions,
                      write_rows=positions, write_slots=slots,
                      visible_kv=q, prefix_kv=0, backend="SGLang",
                      model_runner=True)
        self.calls.append(record)
        self.audit.append(record)
        return logits.unsqueeze(0)

    def install_bank(self, owner):
        """Write a stock W2 KV canvas into the dedicated side-probe request."""
        live = self.probe_live
        _require(live is not None, "stock W2 side probes need a probe request")
        slots = tuple(int(slot) for slot in live.slots)
        _require(len(slots) >= self.physical_end,
                 "stock W2 probe slot canvas is too short")
        buffers = getattr(owner.backend.bank, "buffers", ())
        _require(len(buffers) == self.layers,
                 "stock W2 probe KV canvas has the wrong layer count")
        ids = torch.tensor(slots[:self.physical_end], dtype=torch.long,
                           device=self.device)
        for layer, (k, v) in enumerate(buffers):
            _require(k.shape[0] == 1 and k.shape[2] == self.physical_end
                     and v.shape == k.shape,
                     "stock W2 probe KV canvas has the wrong shape")
            pool_k, pool_v = self.runner.token_to_kv_pool.get_kv_buffer(layer)
            pool_k.index_copy_(0, ids, k[0].transpose(0, 1))
            pool_v.index_copy_(0, ids, v[0].transpose(0, 1))

    def project(self, owner, rows, inputs, clean, end, phase, *, offer):
        """Execute one sparse stock W2 side probe through SGLang."""
        rows, inputs = tuple(rows), tuple(inputs)
        clean = frozenset(clean)
        _require(self.probe_live is not None and owner is not None,
                 "stock W2 side probes need a probe request and owner")
        _require(rows == tuple(sorted(set(rows))) and len(rows) == len(inputs)
                 and 0 < len(rows) <= self.physical_end
                 and end <= self.physical_end and max(clean) + 1 == end
                 and set(rows) <= clean <= set(owner.backend.bank.initialized) | set(rows),
                 "invalid stock W2 probe projection")
        self.install_bank(owner)
        live = self.probe_live
        spec = getattr(owner, "spec", None)
        _require(spec is not None, "stock W2 probe owner has no request spec")
        live.state = SimpleNamespace(
            spec=spec, origin=owner.origin, end=owner.end, head=owner.head,
            ids=list(owner.ids), dirty=set(owner.dirty),
            mask_id=owner.mask_id, version=0,
            ctrl=SimpleNamespace(initialized=set(owner.backend.bank.initialized),
                                 version=0, early_resident=set()),
            controller=owner, cached_end=end, prefill_end=owner.origin,
        )
        live.kv_ids = list(owner.ids)
        call = Projection(
            rows=rows,
            sampled=tuple(r for r in rows if owner.ids[r] == owner.mask_id),
            phase=phase,
            inputs=inputs,
            keys=clean,
            end=end,
            paid_dirty=tuple(r for r in rows if r in owner.dirty),
            request_id=spec.request_id,
            revision=0,
            requested_q=offer,
        )
        before = self.driver.physical_forwards
        # Only poison the fork's output slots. Every selected layer must
        # replace both K and V; the mother's cache is never used as scratch.
        slots = torch.tensor([live.slots[r] for r in rows], device=self.device,
                             dtype=torch.long)
        _require(not set(self.live.slots).intersection(live.slots),
                 "stock W2 mother and probe share physical slots")
        buffers = self._kv()
        for pair in buffers:
            for buf in pair:
                buf.index_fill_(0, slots, float("nan"))
        logits, plan = self.driver.forward(
            [(live, rows, end, end - len(rows))],
            selected=[(live, call, end)],
        )
        _require(
            self.driver.physical_forwards == before + 1
            and plan.flat_size == len(rows)
            and tuple(plan.request_order_positions) == rows
            and tuple(plan.request_qo_indptr) == (0, len(rows))
            and logits.shape == (len(rows), self.vocab),
            "SGLang stock W2 side probe changed physical rows",
        )
        valid = torch.stack([buf.index_select(0, slots).isfinite().all()
                             for pair in buffers for buf in pair])
        _require(valid.all().item(), "stock W2 probe KV rows were not fully written")
        return logits.unsqueeze(0), dict(
            F=1, Q=len(rows), phase=phase, rows=list(rows),
            layer_query_rows=[plan.flat_size] * self.layers,
            layer_kv_writes=[slots.numel()] * self.layers,
            lm_head_rows=int(logits.shape[0]),
            visible_kv=end, backend=self.driver.backend,
            request_id=spec.request_id, model_runner="SGLang",
        )

    def packed(self, tokens, positions, visible, cache, head):
        tokens, positions = list(tokens), list(positions)
        q = len(tokens)
        _require(q == 64 and len(positions) == q,
                 "stock W2 packed forward must project physical64 rows")
        _require(visible >= head + q,
                 "stock W2 visible/prefix length overlaps the packed tail")
        expected = [min(head + i, self.physical_end - 1) for i in range(q)]
        _require(positions == expected,
                 "stock virtual-tail positions drift from the physical canvas")
        _require(0 <= head and head + q <= self.capacity,
                 "stock W2 packed write window exceeds the request slots")
        slots = list(self.slots[head:head + q])
        _require(len(slots) == q and len(set(slots)) == q,
                 "stock W2 packed forward needs 64 distinct write slots")
        data = getattr(cache, "data", None)
        _require(data is not None and data.shape[-2] == visible
                 and cache.get_seq_length() == visible - q,
                 "stock TailCache visible/prefix length disagrees with the batch")
        self._verify_prefix(cache, head)
        batch = self.batch_factory(
            self.runner, tokens, list(range(head, head + q)), slots,
            visible=visible, prefix=visible - q, lengths=q, row=self.row,
        )
        if isinstance(batch, SimpleNamespace):
            batch.positions = list(positions)
        else:
            bind(batch, self._packed_plan(head, slots),
                 self.driver.backend, **self.driver.attention_kwargs)
            batch.positions = torch.tensor(
                positions, dtype=torch.int64, device=batch.input_ids.device,
            )
        logits = self._run(batch, tokens)
        self._write_cache(cache, slots)
        for offset, token in enumerate(tokens):
            pos = head + offset
            if pos < self.physical_end:
                if len(self.live.kv_ids) <= pos:
                    self.live.kv_ids.extend([None] * (pos + 1 - len(self.live.kv_ids)))
                self.live.kv_ids[pos] = token
        virtual = [head + i for i in range(q) if head + i >= self.physical_end]
        pending = self.pending or {}
        record = dict(
            phase="stock_w2", F=1, Q=q, head=head, rows=positions,
            write_rows=list(range(head, head + q)), write_slots=slots,
            visible_kv=visible, prefix_kv=visible - q,
            virtual_query_rows=len(virtual),
            active_blocks=(pending.get("right", 0) - pending.get("commit", 0)),
            backend="SGLang", model_runner=True,
        )
        self.calls.append(record)
        self.audit.append(record)
        return logits.unsqueeze(0)


class SglangStockBackend:
    """Controller-facing backend for the stock W2 mother.

    ``project`` installs the branch's stock KV canvas into the dedicated
    SGLang probe request and executes the selected rows through the driver.
    """

    def __init__(self, forward, *, capacity, physical_end, seed):
        self.forward = forward
        self.device = forward.device
        self.model = forward
        self.owner = None
        self.bank = SimpleNamespace(capacity=int(capacity),
                                    initialized=set(), buffers=())
        self.physical_end = int(physical_end)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    def fork(self):
        other = object.__new__(type(self))
        other.forward, other.device, other.model = self.forward, self.device, self.model
        other.owner = None
        other.bank = SimpleNamespace(capacity=self.bank.capacity,
                                     initialized=set(self.bank.initialized),
                                     buffers=self.bank.buffers)
        other.physical_end = self.physical_end
        other.generator = torch.Generator(device=self.device)
        other.generator.set_state(self.generator.get_state().clone())
        return other

    def sample(self, logits):
        return ModelFacade.sdar_sample(SimpleNamespace(generator=self.generator), logits)

    def project(self, *args, **kwargs):
        _require(self.owner is not None,
                 "stock W2 side probe has no branch owner")
        rows = kwargs.get("rows", args[0] if args else ())
        out = self.forward.project(self.owner, *args, offer=self.owner.offer, **kwargs)
        self.bank.initialized.update(rows)
        return out


def _stock_request(backend, prompt, cap, mask_id, eos_ids, special_ids):
    request = object.__new__(atlas.AtlasRequest)
    request.backend = backend
    request.origin = len(prompt)
    request.end = request.origin + cap
    request.physical_end = (request.end + B - 1) // B * B
    request.mask_id = int(mask_id)
    request.eos_ids = frozenset(int(x) for x in eos_ids)
    request.primary_eos_id = next(iter(request.eos_ids))
    request.special = frozenset(special_ids) | request.eos_ids | {request.mask_id}
    request.ids = list(prompt) + [request.mask_id] * (request.physical_end - request.origin)
    request.head = request.origin // B * B
    request.dirty, request.opened = set(), set()
    request.gate, request.done, request.stall = None, False, 0
    request.tokens, request.events = [], []
    request.prefill = dict(F=0, Q=0, phase="prefill")
    _require(backend.bank.capacity == request.physical_end,
             "stock W2 backend capacity must be the rounded native canvas")
    return request


class _SglangScanRequest(flow2._ScanRequest):
    def fork(self):
        branch = super().fork()
        branch.backend.owner = branch
        return branch

    def step(self, q):
        self.offer = q
        return super().step(q)


class SglangStockW2(flow2.StockW2):
    scan_request_cls = _SglangScanRequest
    """Pinned stock W2 mother whose only model forward is SGLang."""

    def __init__(self, runner, prompt, *, cap, mask_id, eos_ids, seed,
                 config=None, source=None, special_ids=(), batch_factory=None,
                 observe=True, bind=None):
        _require(os.environ.get("PACKED_FULL_CACHE", "0") != "1",
                 "stock atlas requires archived compact cache mode")
        _require(observe, "SGLang stock W2 needs observe=True for the 64 query tokens")
        _require(hasattr(runner, "forward")
                 and hasattr(runner, "req_to_token_pool")
                 and hasattr(runner, "token_to_kv_pool"),
                 "stock W2 requires an SGLang ModelRunner, not a Transformers model")
        if bind is None:
            bind = import_module("bdlm_serving.runtime.mixedq_srt").bind
        _require(callable(bind), "stock W2 side probes need the SGLang bind function")
        prompt = list(prompt)
        model_config = _model_config(runner, config)
        driver = _Driver(
            runner, model_config, bind, {}, schedule_transport=False,
            backend="flashinfer_fa2", prefill_backend="sglang_triton",
            frozen=True, audit_kv=False,
        )
        before = driver.available()
        spec = RequestSpec(f"sdar-stock-w2-{seed}", tuple(prompt), B, cap)
        state = SimpleNamespace(
            spec=spec, origin=len(prompt), mask_id=int(mask_id),
            ids=prompt + [int(mask_id)] * (
                ((len(prompt) + cap + B - 1) // B * B) - len(prompt)),
            head=len(prompt) // B * B, dirty=set(),
        )
        live = driver.admit(state)
        physical_end = ((len(prompt) + cap + B - 1) // B * B)
        probe_state = SimpleNamespace(
            spec=RequestSpec(f"sdar-stock-probe-{seed}", tuple(prompt), B, cap),
            origin=len(prompt), mask_id=int(mask_id), ids=list(state.ids),
            head=len(prompt) // B * B, dirty=set(),
        )
        probe_live = driver.admit(probe_state)
        try:
            driver.reserve(live, physical_end + 64)
            driver.reserve(probe_live, physical_end + 64)
            forward = SglangStockForward(
                runner, driver, live, physical_end=physical_end,
                mask_id=mask_id, seed=seed, batch_factory=batch_factory,
                probe_live=probe_live,
            )
            backend = SglangStockBackend(
                forward, capacity=physical_end, physical_end=physical_end, seed=seed,
            )
            request = _stock_request(
                backend, prompt, cap, mask_id, eos_ids, special_ids,
            )
            self._sg_driver, self._sg_live = driver, live
            self._sg_probe_live = probe_live
            self._sg_before, self._sg_forward = before, forward
            self._sg_closed = False
            super().__init__(request, source=source, observe=observe,
                             scan_candidates=True)
        except BaseException:
            driver.release(probe_live)
            driver.release(live)
            raise

    def _forward(self, *, ids=None, embeds=None, positions, mask, cache, phase):
        q = int(positions.shape[1])
        written = []
        original = cache.update

        def update(k, v, layer, cache_kwargs=None):
            written.append((int(layer), int(k.shape[-2])))
            return original(k, v, layer, cache_kwargs)

        cache.update = update
        try:
            visible = int(mask.shape[-1])
            if ids is not None:
                out = self._sg_forward.prefill(
                    ids[0].tolist(), positions[0].tolist(), visible, cache,
                )
            else:
                _require(self.pending is not None,
                         "stock W2 packed forward has no pre-mother slot state")
                head = self.pending["head"]
                kv = torch.arange(visible, device=mask.device)
                hi = visible - q + (torch.arange(q, device=mask.device) // B + 1) * B
                expected = ((kv < head) | ((kv >= visible - q) &
                            (kv.unsqueeze(0) < hi.unsqueeze(1))))[None, None]
                _require(mask.dtype == torch.bool and torch.equal(mask, expected),
                         "upstream W2 mask differs from prefix plus block-causal tail")
                out = self._sg_forward.packed(
                    self.pending["q_tokens"], positions[0].tolist(),
                    visible, cache, self.pending["head"],
                )
        finally:
            cache.update = original
        logits = out.logits if hasattr(out, "logits") else out
        projected = [q] * self._sg_forward.layers
        _require(written == list(enumerate(projected))
                 and logits.shape[:2] == (1, q),
                 "stock SGLang physical forward drift")
        call = dict(
            F=1, Q=q, phase=phase, rows=positions[0].tolist(),
            layer_query_rows=projected,
            layer_kv_writes=[count for _, count in written],
            lm_head_rows=q, visible_kv=visible, backend="SGLang",
            model_runner=True,
        )
        self.calls.append(call)
        return SimpleNamespace(
            logits=logits,
            past_key_values=getattr(cache, "present", cache),
        )

    def before(self, *args):
        super().before(*args)
        self._sg_forward.pending = self.pending

    def bridge(self, *args, **kwargs):
        branch = super().bridge(*args, **kwargs)
        branch.backend.owner = branch
        branch.spec = RequestSpec(
            f"sdar-stock-probe-{id(branch)}",
            tuple(branch.ids[:branch.origin]), B,
            self.request.end - self.request.origin,
        )
        return branch

    def after(self, *args):
        super().after(*args)
        mother = self.events[-1]["mother"]
        audit = self._sg_forward.audit[-1]
        _require(
            mother["Q"] == 64
            and mother["rows"] == audit["rows"]
            and mother["write_rows"] == audit["write_rows"]
            and mother["virtual_query_rows"] == audit["virtual_query_rows"]
            and mother["layer_query_rows"] == [64] * self._sg_forward.layers
            and mother["layer_kv_writes"] == [64] * self._sg_forward.layers,
            "stock W2 mother path disagrees with the SGLang forward audit",
        )

    @torch.inference_mode()
    def run(self, emit=lambda _value: None):
        def marked(record):
            if record.get("kind") == "decision":
                has_scan = bool(record.get("scan"))
                record["scan_policy"] = "side_probes" if has_scan else "mother_only"
                record["estimator_eligible"] = has_scan
            emit(record)

        try:
            result = super().run(marked)
            result["sglang_stock_w2"] = dict(
                prefill=self._sg_forward.audit[0],
                packed_calls=len(self._sg_forward.audit) - 1,
                last=self._sg_forward.audit[-1],
            )
            return result
        finally:
            self.close()

    def close(self):
        if getattr(self, "_sg_closed", True):
            return
        self._sg_driver.release(self._sg_probe_live)
        self._sg_driver.release(self._sg_live)
        self._sg_closed = True
        after = self._sg_driver.available()
        _require(after == self._sg_before,
                 f"SGLang stock W2 leaked a request or KV lease: {after} != {self._sg_before}")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def collect_stock_w2(runner, prompt, emit=lambda _value: None, **kwargs):
    """Run one stock W2 mother and release the SGLang lease on exit."""
    with SglangStockW2(runner, prompt, **kwargs) as mother:
        return mother.run(emit)


def _write_jsonl(stream, record):
    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def _report(args, protocol, frozen, expected, source):
    return dict(
        schema="sdar-atlas-sampler-v1",
        status="checked",
        backend="SGLang ModelRunner stock W2 mother-only control",
        gpu_executed=False,
        numerical_gpu_qualification=False,
        cap=512,
        menu=list(atlas.MENU),
        conditional_budget=64,
        flow2_variant="stock",
        stock_w2_source_verified=True,
        stock_w2_source=str(source),
        scan_policy="side_probes",
        estimator_eligible=True,
        requested_paths=["flow2"],
        paths=["flow2"],
        requested_indices=args.indices,
        requested_trajectory_count=len(args.indices),
        completed_trajectories=[],
        inputs=frozen,
        protocol=protocol,
        checkout=str(args.checkout.resolve()),
        expected_import=str(expected),
        code_sha256={
            Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
            Path(flow2.__file__).name: sha256(Path(flow2.__file__).read_bytes()).hexdigest(),
        },
        full_input_coverage=False,
        full_atlas_coverage=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "extension", "checkpoint", "checkout"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source", type=Path, help="pinned FlowBlock control directory")
    parser.add_argument("--indices", nargs="+", type=int, default=[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("check", "run"), default="check")
    parser.add_argument("--allow-gpu", action="store_true")
    args = parser.parse_args(argv)
    if (len(set(args.indices)) != len(args.indices)
            or any(index not in range(180) for index in args.indices)):
        parser.error("unique indices in 0..179 required")

    protocol_module = import_module("experiments.sdar-serving.atlas_sampler_backend")
    runner_module = import_module("tools.mixedq_llada_runner")
    protocol = protocol_module.checkpoint_protocol(args.checkpoint)
    tok, rows, frozen = atlas.frozen_inputs(
        args.original, args.extension, args.checkpoint,
    )
    expected = runner_module.check_checkout(args.checkout, require_transport=True)
    source = flow2.source_directory(args.source)
    report = _report(args, protocol, frozen, expected, source)
    if args.mode == "check":
        print(json.dumps(report, sort_keys=True))
        return 0

    if (not args.allow_gpu or args.device != "cuda:0" or args.output is None
            or args.output.exists()
            or os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != "mixedq_sdar_models"):
        parser.error("run requires GPU opt-in, cuda:0, fresh output and SDAR model plugin")
    guard = import_module("experiments.sdar-serving.gpu_handoff")
    report["device_uuid"] = guard.verify_device(
        int(os.environ.get("SDAR_PHYSICAL_GPU", "-1")),
    )
    config = json.loads((args.checkpoint / "config.json").read_text())
    if config["architectures"] != ["SDARForCausalLM"]:
        raise ValueError("not the SDAR checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    report["status"] = "loading"
    save = lambda: (args.output / "manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    save()

    def exercise(runner, config, _report, bind):
        report["gpu_executed"] = True
        for row in rows:
            if row["index"] not in args.indices:
                continue
            trace = args.output / f"{row['index']:03d}-flow2.jsonl"
            with trace.open("x") as stream:
                emitted = lambda record: _write_jsonl(stream, record)
                _write_jsonl(stream, dict(kind="start", path="flow2",
                                          **frozen["entries"][row["index"]]))
                mother = SglangStockW2(
                    runner, row["input_ids"], cap=512,
                    mask_id=protocol["mask_id"], eos_ids=protocol["eos_ids"],
                    seed=row["seed"], config=config, source=source,
                    special_ids=tok.all_special_ids, bind=bind,
                )
                summary = mother.run(emitted)
                _write_jsonl(stream, dict(kind="summary", **summary))
            report["completed_trajectories"].append([row["index"], "flow2"])
            report["status"] = "loading"
            save()
        report["status"] = "complete"
        report["full_input_coverage"] = set(args.indices) == set(range(180))
        save()

    runner_args = SimpleNamespace(
        checkpoint=args.checkpoint, benchmark=False, backend="flashinfer_fa2",
    )
    try:
        runner_module.run(
            runner_args, config, report, expected, exercise_loaded=exercise,
            max_tokens=2048, max_requests=2,
            model_identity=("SDARForCausalLM", "mixedq_sdar_models.sdar"),
        )
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
