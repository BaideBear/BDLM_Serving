"""One-shot transport for an externally selected, frozen LLaDA decoder step."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate
from time import perf_counter_ns
from typing import Sequence, TYPE_CHECKING, Callable, Mapping
from weakref import ref

from .mixedq_plan import MixedQPlan, MixedQReceipt, build_plan

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ModelWorkerBatch, ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _require(condition, message):
    if not condition:
        raise ValueError(f"BDLM Mixed-Q transport: {message}")


def _fast() -> bool:
    """Throughput mode: skip the per-field tensor echoes (see docs/host-perf)."""
    import os
    return os.environ.get("SCHEDULER_SDAR_FAST") == "1"


class MixedQTransport:
    """An in-process handoff bound to the current SRT request-pool leases."""

    def __init__(self, batch, plan, reqs, rows, tokens, pool, bind):
        self.plan = plan
        self.positions = plan.request_order_positions
        self._reqs = reqs
        self._rids = tuple(r.request_id for r in plan.requests)
        self._rows = rows
        self._tokens = tokens
        self._slots = plan.restore_request_order(plan.writes.slots)
        self._qlens = tuple(r.actual_q for r in plan.requests)
        ends = [0] * len(reqs)
        for group in plan.groups:
            # The read range ends at a block boundary, but the resolved map
            # ends at the last readable position and includes all query writes.
            ends[group.request_index] = max(ends[group.request_index], group.read.positions[-1] + 1)
        self._ends = tuple(ends)
        self._prefix = tuple(end - q for end, q in zip(ends, self._qlens))
        self._starts = (0, *accumulate(self._qlens[:-1]))
        self._pool = pool
        self._bind = bind
        self._schedule = ref(batch)
        self._lease = object()
        self._stage = "schedule"
        self._worker = self._forward = self._adapter = None
        self.batch_field_checks = False
        self._expected_field_buffers = {}
        self.field_check_ms = None

    def _check_requests(self, reqs):
        if _fast():
            return
        _require(reqs is not None and len(reqs) == len(self._reqs) and all(
            live is expected and live.rid == rid and live.req_pool_idx == row
            and not live.finished()
            for live, expected, rid, row in zip(reqs, self._reqs, self._rids, self._rows)
        ), "live request IDs, order, or pool rows changed")
        _require(all(self._pool._bdlm_mixedq_leases.get(row) is self._lease
                     for row in self._rows), "request-pool lease was replaced or released")

    @staticmethod
    def _tensor_matches(value, expected):
        import torch

        return (isinstance(value, torch.Tensor) and value.dtype in (torch.int64, torch.int32)
                and value.shape == (len(expected),) and
                torch.equal(value, value.new_tensor(expected)))

    def _check_fields(self, batch, fields):
        if self.batch_field_checks and self._fields_match(batch, fields):
            return
        # On failure, replay the checks in the original order to identify the bad field.
        for name, expected in fields:
            _require(self._tensor_matches(getattr(batch, name), expected), f"{name} changed")

    def _fields_match(self, batch, fields):
        import torch

        groups = {}
        for name, expected in fields:
            value = getattr(batch, name)
            if (not isinstance(value, torch.Tensor) or value.dtype not in (torch.int64, torch.int32)
                    or value.shape != (len(expected),)):
                return False
            groups.setdefault(value.device, []).append((name, value, expected))
        for device, group in groups.items():
            if len(group) == 1:
                _, value, expected = group[0]
                if not self._tensor_matches(value, expected):
                    return False
                continue
            key = (device, tuple(name for name, _, _ in group))
            expected = tuple(values for _, _, values in group)
            cached = self._expected_field_buffers.get(key)
            if cached is None or any(left is not right for left, right in zip(cached[0], expected, strict=True)):
                # Never alias the carrier. Later handoffs must compare its current data.
                reference = torch.tensor([entry for values in expected for entry in values],
                                         device=device, dtype=torch.int64)
                self._expected_field_buffers[key] = expected, reference
            else:
                reference = cached[1]
            if not torch.equal(torch.cat([value for _, value, _ in group]), reference):
                return False
        return True

    def _check_rows(self, batch, qlens, prefixes, extra_fields=()):
        if _fast():
            return
        _require(batch.forward_mode.is_dllm_extend(), "requires DLLM_EXTEND")
        _require(not batch.return_logprob and batch.spec_info is None and
                 (batch.spec_algorithm is None or batch.spec_algorithm.is_none()),
                 "logprobs or speculation are unsupported")
        _require(batch.extend_num_tokens == len(self.positions) and
                 batch.seq_lens_sum == sum(self._ends) and
                 qlens is not None and tuple(qlens) == self._qlens and
                 prefixes is not None and tuple(prefixes) == self._prefix,
                 "native length metadata differs from frozen rows")
        started = perf_counter_ns() if self.field_check_ms is not None else 0
        self._check_fields(batch, (
            ("input_ids", self._tokens), ("req_pool_indices", self._rows),
            ("out_cache_loc", self._slots), ("seq_lens", self._ends), ("seq_lens_cpu", self._ends),
            *extra_fields,
        ))
        if started:
            self.field_check_ms[self._stage] = (perf_counter_ns() - started) / 1e6

    def send(self, batch: ScheduleBatch, worker: ModelWorkerBatch):
        _require(self._stage == "schedule" and self._schedule() is batch,
                 "ScheduleBatch already issued or is not the prepared batch")
        self._check_requests(batch.reqs)
        self._check_rows(worker, worker.extend_seq_lens, worker.extend_prefix_lens)
        # Native get_model_worker_batch usually aliases its req list. Freeze the order.
        worker.reqs = list(self._reqs)
        self._worker = ref(worker)
        self._stage = "worker"

    def receive(self, worker: ModelWorkerBatch, runner):
        _require(self._stage == "worker" and self._worker() is worker,
                 "ModelWorkerBatch already consumed or is not the issued batch")
        self._check_requests(worker.reqs)
        self._check_rows(worker, worker.extend_seq_lens, worker.extend_prefix_lens)
        _require(runner.req_to_token_pool is self._pool, "runner does not own this request pool")
        _require(not runner.model_is_mrope and not runner.server_args.enable_lora and
                 worker.global_num_tokens is None and worker.tbo_split_seq_index is None and
                 not worker.can_run_dp_cuda_graph and worker.input_embeds is None and
                 worker.token_type_ids is None and not worker.has_grammar and
                 not any(worker.multimodal_inputs or ()) and
                 not any(worker.lora_ids or ()) and worker.encoder_lens is None and
                 worker.extend_input_logprob_token_ids is None,
                 "unsupported padded, split, or non-text ForwardBatch")
        self._stage = "initializing"

    def set_positions(self, forward: ForwardBatch):
        import torch

        forward.positions = forward.input_ids.new_tensor(self.positions, dtype=torch.int64)
        forward.extend_start_loc = forward.input_ids.new_tensor(
            self._starts, dtype=torch.int32
        )

    def attach(self, forward: ForwardBatch):
        _require(self._stage == "initializing", "ForwardBatch construction is not active")
        # Existing P0 binder owns the GPU KV/read-map and backend checks.
        self._bind(forward, self.plan)
        _require(forward.bdlm_mixedq is not None, "adapter was not bound; native fallback forbidden")
        forward.validate_bdlm_mixedq()
        self._adapter = forward.bdlm_mixedq
        self._forward = ref(forward)
        self._stage = "ready"

    def begin_forward(self, forward: ForwardBatch):
        _require(self._stage == "ready" and self._forward() is forward and
                 forward.bdlm_mixedq is self._adapter and
                 forward.req_to_token_pool is self._pool, "ForwardBatch is stale or already used")
        self._check_requests(self._reqs)
        self._check_rows(forward, forward.extend_seq_lens_cpu, forward.extend_prefix_lens_cpu, (
            ("positions", self.positions), ("extend_seq_lens", self._qlens),
            ("extend_prefix_lens", self._prefix), ("extend_start_loc", self._starts),
        ))
        if _fast():
            # _bind validated ownership at construction; the recheck below walks
            # rows x kv_len and ends in torch.equal (a synchronisation).
            self._stage = "used"
            return
        # The P0 binder checks ownership at construction. Recheck before launch:
        # a lease can remain live even if the allocator has remapped its KV.
        table = self._pool.req_to_token
        ownership = getattr(self._adapter, "read_ownership", None)
        if ownership is None:
            owners, positions, slots = [], [], []
            for group in self.plan.groups:
                owners.extend([self._rows[group.request_index]] * group.read.kv_len)
                positions.extend(group.read.positions)
                slots.extend(group.read.slots)
            matches = (max(positions) < table.shape[1] and max(owners) < table.shape[0]
                       and self._tensor_matches(table[owners, positions], tuple(slots)))
        else:
            from .mixedq_srt import PreparedReadOwnership

            matches = (isinstance(ownership, PreparedReadOwnership) and ownership.plan is self.plan
                       and ownership.owners == self._rows and ownership.matches(table))
        _require(matches, "request-to-token ownership changed after binding")
        self._stage = "used"


def prepare_schedule_batch(
    batch: ScheduleBatch,
    receipt: MixedQReceipt,
    token_ids: Mapping[tuple[str, int], int],
    *,
    bind: Callable[[ForwardBatch, MixedQPlan], object],
) -> MixedQTransport:
    """Use exactly one caller-supplied token per receipt (request ID, position)."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    _require(batch.bdlm_mixedq_transport is None, "use a fresh ScheduleBatch for each step")
    _require(isinstance(receipt, MixedQReceipt) and callable(bind), "receipt and binder are required")
    _require(not batch.enable_overlap and batch.chunked_req is None and
             not batch.is_hybrid_swa and
             batch.forward_mode in (None, ForwardMode.DLLM_EXTEND) and
             (batch.dllm_config is None or batch.dllm_config.block_size == receipt.block_size) and
             not getattr(batch.model_config, "is_encoder_decoder", False),
             "requires a dedicated eager, decoder-only scheduling batch")
    reqs = tuple(batch.reqs)
    rids = tuple(req.rid for req in reqs)
    by_rid = {req.request_id: req for req in receipt.requests}
    _require(bool(reqs) and len(set(rids)) == len(rids) == len(by_rid) == len(receipt.requests)
             and set(rids) == set(by_rid),
             "receipt IDs must cover exactly the distinct live request IDs")
    plan = build_plan(replace(receipt, requests=tuple(by_rid[rid] for rid in rids)),
                      validate=not _fast())
    _require(all(req.actual_q > 0 for req in plan.requests), "empty request rows")
    count = sum(len(r.query_positions) for r in plan.receipt.requests)
    if isinstance(token_ids, Sequence) and not isinstance(token_ids, (str, bytes, Mapping)):
        # Row-ordered values from the caller: same order the plan walks, so no
        # (rid, position) keys are needed.
        tokens = tuple(token_ids)
        _require(len(tokens) == count, "token inputs must cover exactly the chosen rows")
    else:
        keys = tuple((r.request_id, p) for r in plan.receipt.requests for p in r.query_positions)
        _require(set(token_ids) == set(keys), "token inputs must cover exactly the chosen rows")
        tokens = tuple(token_ids[key] for key in keys)
    _require(all(type(token) is int and 0 <= token < 2**63 for token in tokens),
             "invalid selected token IDs")
    pool = batch.req_to_token_pool
    rows = tuple(req.req_pool_idx for req in reqs)
    _require(pool is not None and hasattr(pool, "_bdlm_mixedq_leases"), "requires patched request pool")
    _require(all(type(row) is int and 0 <= row < pool.size for row in rows) and
             len(set(rows)) == len(rows) and not set(rows).intersection(pool.free_slots) and
             not any(req.finished() for req in reqs), "request pool rows must be live and distinct")
    payload = MixedQTransport(batch, plan, reqs, rows, tokens, pool, bind)
    _require(all(0 < slot < 2**63 for slot in payload._slots) and
             max(payload._ends) <= pool.max_context_len,
             "dummy write slot or out-of-bounds sequence length")

    def tensor(values, *, device=batch.device):
        return torch.tensor(values, dtype=torch.int64, device=device)

    input_ids = tensor(tokens)
    req_pool_indices = tensor(rows)
    out_cache_loc = tensor(payload._slots)
    seq_lens_cpu = tensor(payload._ends, device="cpu")
    seq_lens = seq_lens_cpu.to(batch.device, non_blocking=True)
    orig_seq_lens = seq_lens.to(torch.int32)
    batch.forward_mode = ForwardMode.DLLM_EXTEND
    batch.input_ids = input_ids
    batch.req_pool_indices = req_pool_indices
    batch.out_cache_loc = out_cache_loc
    batch.seq_lens, batch.seq_lens_cpu = seq_lens, seq_lens_cpu
    batch.orig_seq_lens = orig_seq_lens
    batch.seq_lens_sum = sum(payload._ends)
    batch.extend_lens, batch.prefix_lens = list(payload._qlens), list(payload._prefix)
    batch.extend_num_tokens = count
    batch.extend_logprob_start_lens = [0] * len(rows)
    for row in rows:
        pool._bdlm_mixedq_leases[row] = payload._lease
    batch.bdlm_mixedq_transport = payload
    return payload
