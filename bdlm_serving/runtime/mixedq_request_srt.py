"""Synchronous request-to-stop driver for the real SGLang ModelRunner.

One compatible forward per wave; no scheduler, second model, or synthetic
prefix. This smoke driver audits physical KV writes instead of benchmarking.
"""

from bisect import bisect_left
import atexit
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import accumulate, islice
from os import environ
from time import perf_counter_ns, thread_time_ns

import torch

from .mixedq_budget_input import align_vector, validate_ordered_vector
from .mixedq_mlp_graph import decoder_graph_scope
from .mixedq_plan import (
    CommittedPrefix, CommittedRequestReceipt, MixedQReceipt, RequestReceipt, ResidentSlot,
    SetwiseJointReadPrefixReceipt, SetwiseJointReadReceipt, SetwiseReadPrefixReceipt,
    SetwiseSlotCheckReceipt, SharedJointReadReceipt,
    WriteSlot,
    build_plan, q_tiers,
)
from .mixedq_request import B, RequestState, ordinary_proposals
from .mixedq_timing import DecoderBindClock, host_nvtx


@dataclass
class _Live:
    state: RequestState
    row: int
    allocations: list = field(default_factory=list)
    slots: list = field(default_factory=list)
    kv_ids: list = field(default_factory=list)
    released: bool = False
    srt_req: object = None
    committed_residents: dict[int, ResidentSlot] = field(default_factory=dict)
    committed_prefix: CommittedPrefix | None = None
    slot_prefix: object = None
    active_residents: dict[int, ResidentSlot] = field(default_factory=dict)
    write_slots: dict[int, WriteSlot] = field(default_factory=dict)
    block_rounds: tuple[int, int] = (0, 0)


def _forward_batch(runner, jobs, *, layout=None, batch_uploads=False, async_uploads=False,
                   pinned_uploads=False):
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode, ForwardBatch, ForwardMode,
    )

    def tensor(data, dtype=torch.int64):
        if pinned_uploads:
            host = torch.tensor(data, dtype=dtype, device="cpu", pin_memory=True)
            return host.to(runner.device, non_blocking=True)
        if async_uploads:
            return torch.tensor(data, dtype=dtype).to(runner.device, non_blocking=True)
        return torch.tensor(data, dtype=dtype, device=runner.device)

    if layout is None:
        lengths = [len(rows) for _, rows, _, _ in jobs]
        ends = [end for _, _, end, _ in jobs]
        prefixes = [prefix for _, _, _, prefix in jobs]
        ids = [r.state.ids[p] for r, ps, _, _ in jobs for p in ps]
        positions = [p for _, ps, _, _ in jobs for p in ps]
        owners = [r.row for r, _, _, _ in jobs]
        writes = [r.slots[p] for r, ps, _, _ in jobs for p in ps]
    else:
        lengths = [r.actual_q for r in layout.requests]
        ends = list(layout.sequence_ends)
        prefixes = [end-q for end, q in zip(ends, lengths, strict=True)]
        ids, positions, owners, writes = layout.input_ids, layout.positions, layout.owners, layout.write_slots
    rows = len(positions)
    offsets = [0, *accumulate(lengths[:-1])]
    if batch_uploads:
        n = len(lengths)
        device_ids, device_positions, device_writes, device_owners, device_ends = tensor(
            (*ids, *positions, *writes, *owners, *ends)).split((rows, rows, rows, n, n))
        device_lengths, device_prefixes, device_offsets, non_padded = tensor(
            (*lengths, *prefixes, *offsets, rows), torch.int32).split((n, n, n, 1))
        non_padded = non_padded.squeeze(0)
    else:
        device_ids, device_positions, device_writes = tensor(ids), tensor(positions), tensor(writes)
        device_owners, device_ends = tensor(owners), tensor(ends)
        device_lengths, device_prefixes = tensor(lengths, torch.int32), tensor(prefixes, torch.int32)
        device_offsets, non_padded = tensor(offsets, torch.int32), tensor(rows, torch.int32)
    return ForwardBatch(
        forward_mode=ForwardMode.DLLM_EXTEND,
        batch_size=len(jobs),
        input_ids=device_ids,
        positions=device_positions,
        req_pool_indices=device_owners,
        seq_lens=device_ends,
        seq_lens_cpu=torch.tensor(ends, dtype=torch.int64),
        seq_lens_sum=sum(ends),
        out_cache_loc=device_writes,
        extend_num_tokens=rows,
        extend_seq_lens=device_lengths,
        extend_prefix_lens=device_prefixes,
        extend_start_loc=device_offsets,
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=prefixes,
        extend_logprob_start_lens_cpu=[0] * len(jobs),
        num_token_non_padded=non_padded,
        num_token_non_padded_cpu=rows,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        spec_algorithm=runner.spec_algorithm,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool=runner.token_to_kv_pool,
        attn_backend=runner.attn_backend,
    )


def _clean_prefix(live, cached):
    state = live.state
    head = state.head
    if not head or head > len(live.slots):
        return None
    positions = cached.position_set if cached is not None and len(cached.slots) == head else frozenset(range(head))
    if not positions.issubset(state.ctrl.initialized) or not positions.isdisjoint(state.dirty):
        return None
    return positions, tuple(live.slots[:head])


def _committed_prefix(live):
    cached = live.committed_prefix
    clean = _clean_prefix(live, cached)
    if clean is None:
        return None
    _, slots = clean
    if cached is not None and cached.slots == slots:
        return cached
    previous = cached.residents if cached is not None and slots[:len(cached.slots)] == cached.slots else ()
    added = tuple(ResidentSlot(p, slots[p], 0, read_only=True) for p in range(len(previous), len(slots)))
    live.committed_prefix = CommittedPrefix(previous+added, epoch=0)
    return live.committed_prefix


def _slot_prefix(live):
    if environ.get("MIXEDQ_SEALED_SLOT_PREFIX", "1") == "1":
        from .mixedq_sealed_slots import sealed_slot_prefix
        return sealed_slot_prefix(live)
    from .mixedq_plan import MalformedReceipt
    from .mixedq_private_layout import SlotPrefix

    cached = live.slot_prefix
    clean = _clean_prefix(live, cached)
    if clean is None:
        return None
    positions, slots = clean
    if cached is not None and cached.slots == slots:
        return cached
    start = len(cached.slots) if cached is not None and slots[:len(cached.slots)] == cached.slots else 0
    if any(type(slot) is not int or slot < 0 for slot in slots[start:]):
        raise MalformedReceipt("slot prefix includes an invalid resident slot")
    live.slot_prefix = SlotPrefix(slots, positions)
    return live.slot_prefix


def _resident_slots(live, frozen, reuse_committed, prefix=None, *, reuse_slot_entries=False):
    state = live.state
    if reuse_slot_entries:
        original = state.ctrl.initialized
        active = sorted(original.difference(prefix.position_set) if prefix is not None else original)
        head, dirty = state.head, state.dirty
        cached, slots = live.active_residents, live.slots
        resident = []
        for p in active:
            slot, is_dirty, read_only = slots[p], p in dirty, p < head
            entry = cached.get(p)
            if entry is None or entry.slot != slot or entry.dirty != is_dirty or entry.read_only != read_only:
                cached[p] = entry = ResidentSlot(p, slot, 0, dirty=is_dirty, read_only=read_only)
            resident.append(entry)
        return (prefix.residents if prefix is not None else ()) + tuple(resident)
    if prefix is not None:
        dirty = state.dirty
        active = sorted(state.ctrl.initialized.difference(prefix.position_set))
        return prefix.residents + tuple(ResidentSlot(p, live.slots[p], 0, dirty=p in dirty) for p in active)
    positions = sorted(state.ctrl.initialized) if frozen else range(state.cached_end)
    head, dirty = state.head, state.dirty
    if not reuse_committed:
        return tuple(ResidentSlot(p, live.slots[p], 0, dirty=p in dirty, read_only=p < head)
                     for p in positions)

    # Only immutable clean-prefix descriptors are reused. Shifting the head,
    # dropping a parked tail, or changing a current slot still follows live state.
    cached = live.committed_residents
    resident = []
    for p in positions:
        slot = live.slots[p]
        read_only = p < head
        is_dirty = p in dirty
        if read_only and not is_dirty:
            entry = cached.get(p)
            if entry is None or entry.slot != slot:
                cached[p] = entry = ResidentSlot(p, slot, 0, read_only=True)
        else:
            entry = ResidentSlot(p, slot, 0, dirty=is_dirty, read_only=read_only)
        resident.append(entry)
    return tuple(resident)


def _write_slots(live, positions, reuse_slot_entries):
    # WriteSlot is frozen and only depends on (position, slot); a full batch
    # otherwise allocates one per query row per request per wave.
    slots = live.slots
    cache = live.write_slots
    writes = []
    for p in positions:
        slot = slots[p]
        entry = cache.get(p)
        if entry is None or entry.slot != slot:
            cache[p] = entry = WriteSlot(p, slot)
        writes.append(entry)
    return tuple(writes)



_DIRTY_PROBE = {"requests": 0, "with_dirty_ctx": 0, "dirty_rows": 0, "waves": 0}


def _dirty_probe(state, stop):
    """Count dirty context rows that today's read map excludes (debug only)."""
    dirty = state.dirty
    count = sum(1 for p in dirty if p < stop)
    _DIRTY_PROBE["requests"] += 1
    _DIRTY_PROBE["dirty_rows"] += count
    if count:
        _DIRTY_PROBE["with_dirty_ctx"] += 1


def _dirty_probe_dump():
    if environ.get("SDAR_DIRTY_PROBE") == "1":
        print("dirty_probe", _DIRTY_PROBE, flush=True)


atexit.register(_dirty_probe_dump)

def _decoder_receipt(selected, frozen, *, reuse_committed=False, use_prefix=False, share_joint_reads=False,
                     setwise_slot_checks=False, reuse_read_prefix=False, reuse_slot_entries=False,
                     sealed_active_window=False):
    receipts = []
    for live, call, end in selected:
        state = live.state
        split = state.head + B
        tail = frozen and any(p >= split for p in call.rows)
        # A fixed 64 maximum with no eligible tail has a head-only transaction;
        # retain the nominal grant in the request record, not as an illegal 2B launch.
        q = call.requested_q if frozen else state.spec.q
        effective = min(q, B) if frozen and not tail else q
        if sealed_active_window:
            from .mixedq_sealed_slots import sealed_residents
            prefix, residents = sealed_residents(live, B)
        else:
            prefix = _committed_prefix(live) if use_prefix else None
            residents = _resident_slots(live, frozen, reuse_committed, prefix, reuse_slot_entries=reuse_slot_entries)
        receipt_type = RequestReceipt if prefix is None else CommittedRequestReceipt
        prefix_option = {} if prefix is None else {"committed_prefix": prefix}
        if environ.get("SDAR_DIRTY_PROBE") == "1":
            _dirty_probe(state, state.head + B)
        item = receipt_type(
            request_id=state.spec.request_id,
            requested_q=effective,
            tail_state="open" if tail else "closed",
            tail_end=split + B if tail else None,
            query_positions=call.rows,
            block_start=state.head,
            prefix_end=state.head,
            head_end=state.head + B,
            kv_epoch=0,  # No sharing, migration, or rebind within a request.
            writes=_write_slots(live, call.rows, reuse_slot_entries),
            resident=residents,
            # Legacy smoke admitted stale rows. v1 excludes unpaid dirty KV.
            allow_dirty_reads=not frozen,
            sampler_eligible=bool(call.sampled),
            **prefix_option,
        )
        if environ.get("SDAR_FAST_READS", "0") == "1" and prefix is None:
            # Resolve the head read map while the receipt is still local; the
            # planner would otherwise walk the same resident tuple again.
            from .mixedq_plan import _resolve_read
            item = replace(item, read_cache=_resolve_read(item, item.head_end))
        receipts.append(item)
    if reuse_read_prefix:
        receipt_class = SetwiseJointReadPrefixReceipt if share_joint_reads else SetwiseReadPrefixReceipt
    elif setwise_slot_checks:
        receipt_class = SetwiseJointReadReceipt if share_joint_reads else SetwiseSlotCheckReceipt
    else:
        receipt_class = SharedJointReadReceipt if share_joint_reads else MixedQReceipt
    return receipt_class(tuple(receipts))


def _check_decoder_visibility(plan, selected, frozen, *, reuse_ordered=False):
    for group in plan.groups:
        _, call, end = selected[group.request_index]
        if not frozen:
            expected = tuple(range(end))
        elif reuse_ordered:
            end_of_block = (group.query_positions[0] // B + 1) * B
            keys = call.ordered_keys
            expected = keys[:bisect_left(keys, end_of_block)]
        else:
            expected = tuple(sorted(p for p in call.keys if p // B <= group.query_positions[0] // B))
        if group.read.positions != expected:
            raise RuntimeError("Decoder visibility differs from the request's projection")


def _decoder_plan(selected, frozen=False, *, reuse_ordered=False, **resident_options):
    receipt = _decoder_receipt(selected, frozen, **resident_options)
    # Exercise the actual pack/restore path whenever two requests are live.
    n_groups = sum(len({p // B for p in r.query_positions}) for r in receipt.requests)
    plan = build_plan(receipt, group_order=tuple(reversed(range(n_groups))))
    _check_decoder_visibility(plan, selected, frozen, reuse_ordered=reuse_ordered)
    return plan


def _all_finite_logits(logits, *, reduce_extrema=False, hidden_extrema=()):
    return _finite_logits_flag(logits, reduce_extrema=reduce_extrema, hidden_extrema=hidden_extrema).item()


def _finite_logits_flag(logits, *, reduce_extrema=False, hidden_extrema=()):
    if hidden_extrema:
        return torch.isfinite(torch.stack((*hidden_extrema, *torch.aminmax(logits)))).all()
    if reduce_extrema:
        # aminmax propagates NaN and detects either sign of infinity without
        # materializing a logits-sized boolean tensor.
        return _finite_extrema(logits)
    return torch.isfinite(logits).all()


def _finite_extrema(values):
    return torch.isfinite(torch.stack(torch.aminmax(values))).all()


_native_kv_ledger = None
if environ.get("SCHEDULER_NATIVE_KV_LEDGER") == "1":
    from ._mixedq_gap_kv_ledger import scan as _native_kv_ledger


def _check_kv_ledger(live, frozen, prefix=None):
    """Compare the live token versions, scanning only the suffix of a proven clean prefix."""
    state = live.state
    cached, expected = live.kv_ids, state.ids
    dirty = state.dirty
    valid = state.ctrl.initialized if frozen else range(len(cached))
    prefix_rows = 0
    if (frozen and prefix is not None and prefix.position_set.issubset(valid)
            and prefix.position_set.isdisjoint(dirty)):
        size = len(prefix.positions)
        if len(cached) >= size and cached[:size] == expected[:size]:
            valid = valid.difference(prefix.position_set)
            prefix_rows = size
    if (_native_kv_ledger is not None and frozen and prefix is None
            and type(cached) is list and type(expected) is list):
        debt = _native_kv_ledger(cached, expected, valid, state.spec.prompt_ids)
        if debt != dirty:
            raise RuntimeError("KV token versions diverged from prompt or dirty debt")
        return debt, 0
    debt = {p for p in valid if cached[p] != expected[p]}
    if debt != dirty or tuple(cached[:state.origin]) != state.spec.prompt_ids:
        raise RuntimeError("KV token versions diverged from prompt or dirty debt")
    return debt, prefix_rows


def _attention_kwargs(config, tp_size=1):
    """Attention geometry of one tensor parallel rank: heads are split evenly over the ranks."""
    names = ("num_attention_heads", "num_key_value_heads", "head_dim")
    if not any(name in config for name in names):
        if config.get("architectures"):
            raise ValueError("checkpoint is missing attention geometry")
        return {}  # Legacy synthetic runner configurations.
    values = tuple(config.get(name) for name in names)
    if (any(type(v) is not int or v <= 0 for v in values) or values[0] % values[1]
            or type(tp_size) is not int or tp_size <= 0 or values[1] % tp_size):
        raise ValueError(f"invalid attention geometry for TP{tp_size}: {values}")
    return dict(zip(("hq", "hkv", "dim"), (values[0] // tp_size, values[1] // tp_size, values[2])))


# Historical name; the single-rank call keeps its original meaning.
_tp1_attention_kwargs = _attention_kwargs


class _Driver:
    def __init__(self, runner, config, bind, report, schedule_transport=False,
                 backend="sglang_triton", audit_kv=True, frozen=False, prefill_backend=None,
                 *, single_schedule_plan=False, batch_frozen_sampling=False,
                 reuse_committed_residents=False, use_committed_prefix=False, reduce_logit_extrema=False,
                 prefill_kv_only=False, reuse_ordered_visibility=False, index_trace_groups=False,
                 share_joint_reads=False, host_edit_selection=False, reuse_read_ownership=False,
                 batch_kv_leases=False, batch_transport_checks=False, time_transport_checks=False,
                 setwise_slot_checks=False, prefill_max_requests=None, reuse_projection_prefix=False,
                 profile_projection=False, direct_projection_rows=False, reuse_paid_prefix=False,
                 profile_settlement=False, direct_transport=False,
                 reuse_read_prefix=False, profile_decoder_plan=False, reuse_slot_entries=False,
                 use_sampled_logits=False, use_private_layout=False, batch_uploads=False,
                 host_fa2_metadata=False, packed_decoder_readback=False,
                 prefix_ledger=False, private_device_validation=False, decoder_forward=None,
                 unique_prompt_ownership=False, prefill_forward=None, batch_kv_reclaims=False,
                 sealed_active_window=False, decoder_max_query_rows=None, compact_prefix_fa2=False,
                 external_decoder_readback=False):
        if sealed_active_window and not (frozen and use_committed_prefix and setwise_slot_checks and reuse_read_prefix):
            raise ValueError("sealed active window requires frozen, private committed-prefix reads")
        self.sealed_active_window = sealed_active_window
        self.decoder_max_query_rows = decoder_max_query_rows
        self.runner, self.bind, self.report = runner, bind, report
        self.decoder_forward = decoder_forward
        self.requests = runner.req_to_token_pool
        self.allocator = runner.token_to_kv_pool_allocator
        self.vocab = config["vocab_size"]
        self.layers = config["num_hidden_layers"]
        self.attention_kwargs = _attention_kwargs(config, getattr(runner, "tp_size", 1))
        self.live = []
        self.schedule_transport = schedule_transport
        if single_schedule_plan and not (schedule_transport and frozen):
            raise ValueError("single decoder plan requires frozen SGLang transport")
        if batch_frozen_sampling and not frozen:
            raise ValueError("batched scoring requires the frozen LLaDA sampler")
        if (reuse_committed_residents or use_committed_prefix) and not frozen:
            raise ValueError("resident descriptor reuse requires frozen LLaDA leases")
        self.single_schedule_plan = single_schedule_plan
        self.fast_audits = (environ.get("SCHEDULER_SDAR_FAST") == "1"
                            and environ.get("SDAR_VIS_CHECK") != "1")
        self.batch_frozen_sampling = batch_frozen_sampling
        self.host_score_only_settlement = environ.get("SCHEDULER_HOST_SCORE_ONLY_SETTLEMENT") == "1"
        if self.host_score_only_settlement and not (frozen and batch_frozen_sampling and host_edit_selection):
            raise ValueError("host-score-only settlement requires the frozen batched host sampler")
        self.host_score_only_payments = 0
        self.reuse_committed_residents = reuse_committed_residents
        self.use_committed_prefix = use_committed_prefix
        if (reuse_projection_prefix or profile_projection) and not frozen:
            raise ValueError("projection options require frozen LLaDA")
        self.reuse_projection_prefix = reuse_projection_prefix
        if direct_projection_rows and not reuse_projection_prefix:
            raise ValueError("direct row selection requires reusable prefix projection")
        if (reuse_paid_prefix and not reuse_projection_prefix) or (profile_settlement and not frozen):
            raise ValueError("paid projection options require frozen LLaDA and a selected prefix")
        self.direct_projection_rows = direct_projection_rows
        self.reuse_paid_prefix = reuse_paid_prefix
        self.profile_projection = profile_projection
        self.decoder_projection_profile = None
        self.profile_settlement = profile_settlement
        self.decoder_settlement_profile = None
        if direct_transport and not (frozen and single_schedule_plan):
            raise ValueError("direct decoder transport requires the frozen single-plan path")
        self.direct_transport = direct_transport
        if reuse_read_prefix and not (frozen and use_committed_prefix and setwise_slot_checks):
            raise ValueError("read prefix reuse requires verified committed visibility and setwise slot checks")
        if profile_decoder_plan and not direct_transport:
            raise ValueError("decoder plan phase timing requires the synchronous direct transport")
        self.reuse_read_prefix = reuse_read_prefix
        self.profile_decoder_plan = profile_decoder_plan
        if reuse_slot_entries and not (frozen and direct_transport and reuse_read_prefix):
            raise ValueError("KV descriptor reuse requires private direct decoder receipts")
        self.reuse_slot_entries = reuse_slot_entries
        if use_sampled_logits and not (
            frozen and (batch_frozen_sampling or external_decoder_readback)
        ):
            raise ValueError("sampled logits require the frozen decoder and batched sampling")
        self.use_sampled_logits = use_sampled_logits
        if use_private_layout and not (frozen and direct_transport and reuse_read_prefix
                                       and backend == "flashinfer_fa2"):
            raise ValueError("compiled private layout requires the frozen direct decoder on FA2")
        self.use_private_layout = use_private_layout
        self.reuse_private_prefix_facts = use_private_layout and environ.get("SCHEDULER_REUSE_PRIVATE_PREFIX_FACTS") == "1"
        self.use_slot_prefix = environ.get("SCHEDULER_PRIVATE_SLOT_PREFIX") == "1"
        if self.use_slot_prefix and (not use_private_layout or self.reuse_private_prefix_facts):
            raise ValueError("slot prefix requires private layout without prefix fact reuse")
        if host_fa2_metadata and not (use_private_layout and backend == "flashinfer_fa2"):
            raise ValueError("host FA2 metadata requires the private FA2 layout")
        self.host_fa2_metadata = host_fa2_metadata
        self.compact_prefix_fa2 = compact_prefix_fa2
        self.async_joint_prelaunch = environ.get("SCHEDULER_ASYNC_JOINT_PRELAUNCH") == "1"
        self.async_joint_prelaunch_waves = 0
        if packed_decoder_readback and not (frozen and batch_frozen_sampling and host_edit_selection
                                            and reduce_logit_extrema and not audit_kv):
            raise ValueError("packed readback requires frozen batched host sampling with finite extrema")
        if external_decoder_readback and (not frozen or audit_kv or batch_frozen_sampling):
            raise ValueError("external decoder readback requires frozen logits with its own batch sampler")
        self.packed_decoder_readback = packed_decoder_readback or external_decoder_readback
        self._decoder_finite_flag = None
        self.audit_private_layout = False
        if batch_uploads and not use_private_layout:
            raise ValueError("batched layout transfers require a compiled private decoder")
        self.batch_uploads = batch_uploads
        if prefix_ledger and not use_private_layout:
            raise ValueError("prefix ledger requires a compiled private decoder")
        self.prefix_ledger = prefix_ledger
        if private_device_validation and not use_private_layout:
            raise ValueError("private device validation requires a compiled decoder layout")
        self.private_device_validation = private_device_validation
        self.compact_private_ownership = environ.get("SCHEDULER_COMPACT_PRIVATE_OWNERSHIP") == "1"
        if self.compact_private_ownership and not (use_private_layout
                                                  and (reuse_read_ownership or private_device_validation)):
            raise ValueError("compact ownership requires compiled private layout and live read checks")
        self.split_private_read_prefix = environ.get("SCHEDULER_SPLIT_PRIVATE_READ_PREFIX") == "1"
        if self.split_private_read_prefix and not (self.use_slot_prefix and self.compact_private_ownership
                                                   and reuse_read_ownership and not private_device_validation):
            raise ValueError("split read prefixes require compact separate ownership and private slot prefixes")
        self.bounded_prefix_scan = environ.get("SCHEDULER_BOUNDED_PREFIX_SCAN") == "1"
        if self.bounded_prefix_scan and not self.split_private_read_prefix:
            raise ValueError("bounded prefix scan requires split read prefixes")
        self.device_prefix_cache = None
        if environ.get("SCHEDULER_DEVICE_PREFIX_CACHE") == "1":
            if not self.split_private_read_prefix or backend != "flashinfer_fa2":
                raise ValueError("device prefix cache requires split read prefixes and FA2")
            from .mixedq_device_prefix import DevicePrefixCache

            self.device_prefix_cache = DevicePrefixCache(self.requests.req_to_token)
        self.audit_read_ownership = environ.get("SCHEDULER_COMPACT_OWNERSHIP_AB") == "1"
        self.decoder_ownership_receipt = None
        self.decoder_packed_ownership_upload = False
        self.profile_decoder_bind = environ.get("SCHEDULER_PROFILE_DECODER_BIND") == "1"
        if self.profile_decoder_bind and not (use_private_layout and (private_device_validation or reuse_read_ownership)):
            raise ValueError("decoder bind profiling requires compiled private layout and read ownership validation")
        self.decoder_compact_logits = False
        self.decoder_vocab_rows = None
        self.decoder_plan_profile = None
        self.prefix_alias_index = None
        if environ.get("SCHEDULER_PREFIX_ALIAS_INDEX") == "1":
            from .mixedq_private_layout import PrefixAliasIndex

            if not (self.split_private_read_prefix and environ.get("SCHEDULER_HOST_KV_LEASES") == "1"):
                raise ValueError("prefix alias index requires private split-prefix Host KV")
            self.prefix_alias_index = PrefixAliasIndex()
        self.decoder_cpu_profile = None
        if setwise_slot_checks and not frozen:
            raise ValueError("setwise slot checks require frozen LLaDA receipts")
        self.setwise_slot_checks = setwise_slot_checks
        self.reduce_logit_extrema = reduce_logit_extrema
        if prefill_kv_only and not frozen:
            raise ValueError("KV-only prefill requires the frozen LLaDA request")
        self.prefill_kv_only = prefill_kv_only
        if prefill_forward is not None and not prefill_kv_only:
            raise ValueError("a specialized prompt forward requires standalone KV-only prefill")
        self.prefill_forward = prefill_forward
        if prefill_max_requests is not None and (type(prefill_max_requests) is not int
                                                 or prefill_max_requests <= 0 or not frozen):
            raise ValueError("prefill request limit must be a positive integer on the frozen LLaDA path")
        self.prefill_max_requests = prefill_max_requests
        self.reuse_ordered_visibility = reuse_ordered_visibility
        self.index_trace_groups = index_trace_groups
        self.share_joint_reads = share_joint_reads
        if host_edit_selection and not batch_frozen_sampling:
            raise ValueError("host edit selection requires the batched frozen sampler")
        self.host_edit_selection = host_edit_selection
        if reuse_read_ownership and not (schedule_transport and frozen):
            raise ValueError("KV ownership reuse requires the frozen SGLang transport")
        self.reuse_read_ownership = reuse_read_ownership
        if (batch_transport_checks or time_transport_checks) and not (schedule_transport and frozen):
            raise ValueError("transport field checking options require the frozen SGLang transport")
        self.batch_transport_checks = batch_transport_checks
        self.time_transport_checks = time_transport_checks
        self.transport_field_check_ms = None
        if batch_kv_leases:
            from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator

            if not (schedule_transport and frozen and type(self.allocator) is TokenToKVPoolAllocator):
                raise ValueError("batched KV leases require the frozen page-size-one SGLang transport")
        self.batch_kv_leases = batch_kv_leases
        self.batch_kv_reclaims = batch_kv_reclaims or batch_kv_leases
        self.host_kv_leases = None
        self.batch_host_kv_clear = environ.get("SCHEDULER_BATCH_HOST_KV_CLEAR") == "1"
        if self.batch_host_kv_clear and environ.get("SCHEDULER_HOST_KV_LEASES") != "1":
            raise ValueError("batched request clears require the exclusive host KV allocator")
        self.decoder_reclaim_clear = (0, 0, 0)
        self.backend, self.audit_kv = backend, audit_kv
        self.prefill_backend = prefill_backend or backend
        self.unique_prompt_ownership = unique_prompt_ownership
        self.frozen = frozen
        self.decoder_timing = None
        self.decoder_timing_selected = False
        self.prefill_timing = None
        self.prompt_trace = None
        self.prefill_samples = []
        self.pending_prompt_check = None
        self.prompt_ready_probe = None
        self.decoder_pinned_uploads = False
        self.decoder_wave = 0
        self.physical_forwards = 0
        report["request_protocol"] = "fixed_request_v1" if frozen else "legacy_head_smoke"
        report.update(decoder_backend=backend, kv_audit=audit_kv)
        report["prefill_backend"] = self.prefill_backend if frozen else "native"
        report["decoder_transport"] = "ScheduleBatch" if schedule_transport else "direct"
        report.update(prefill_waves=[], decoder_waves=[], requests={})

    def available(self):
        host = getattr(self, "host_kv_leases", None)
        return {"request_rows": self.requests.available_size(),
                "kv_slots": host.available if host is not None else self.allocator.available_size()}

    def begin_host_kv_leases(self):
        from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator

        from .mixedq_host_kv import HostKVLeases

        native = self.allocator
        if (not self.frozen or not self.direct_transport or not self.use_private_layout
                or self.live or self.host_kv_leases is not None or self.batch_kv_leases
                or type(native) is not TokenToKVPoolAllocator or not native.is_not_in_free_group
                or native.available_size() != native.size or self.requests.available_size() != self.requests.size):
            raise ValueError("host KV leases need an exclusive empty runner and device ownership validation")
        free, released = native.backup_state()
        host = HostKVLeases(free.tolist(), released.tolist(), need_sort=native.need_sort)
        native.restore_state((free[:0], released[:0]))
        self.host_kv_leases = host

    def finish_host_kv_leases(self):
        host = self.host_kv_leases
        if host is None or self.allocator.available_size() or not self.allocator.is_not_in_free_group:
            raise RuntimeError("unexpected concurrent or missing host KV allocator")
        free, released = host.finish()
        pages = self.allocator.free_pages
        self.allocator.restore_state((pages.new_tensor(free), pages.new_tensor(released)))
        self.host_kv_leases = None

    def _reserve_host_wave(self, jobs):
        table = self.requests.req_to_token
        indices, slots = [], []
        for live, _, end, _ in jobs:
            start = len(live.slots)
            if end > table.shape[1]:
                raise RuntimeError("Invalid KV extension")
            if start >= end:
                continue
            lease = self.host_kv_leases.alloc(end-start)
            if lease is None:
                raise RuntimeError("SGLang KV allocator exhausted")
            live.allocations.append(lease)
            live.slots.extend(lease)
            indices.extend(range(live.row*table.shape[1]+start, live.row*table.shape[1]+end))
            slots.extend(lease)
        if slots:
            packed = torch.tensor((indices, slots), dtype=torch.long).to(table.device, non_blocking=True)
            table.view(-1).index_copy_(0, packed[0], packed[1].to(table.dtype))

    def reserve(self, live, end):
        if getattr(self, "host_kv_leases", None) is not None:
            self._reserve_host_wave(((live, (), end, 0),))
            return
        start = len(live.slots)
        if end > self.requests.req_to_token.shape[1]:
            raise RuntimeError("Invalid KV extension")
        if start >= end:  # A parked tail is resident beyond a subsequent head-only read.
            return
        allocation = self.allocator.alloc(end - start)
        if allocation is None:
            raise RuntimeError("SGLang KV allocator exhausted")
        live.allocations.append(allocation)
        live.slots.extend(allocation.tolist())
        self.requests.write((live.row, slice(start, end)), allocation.to(torch.int32))

    def reserve_wave(self, jobs):
        """Retain lease order while amortizing the slot download and table update."""
        if getattr(self, "host_kv_leases", None) is not None:
            self._reserve_host_wave(jobs)
            return
        if not self.batch_kv_leases:
            for live, _, end, _ in jobs:
                self.reserve(live, end)
            return
        extensions = [(live, len(live.slots), end) for live, _, end, _ in jobs if end > len(live.slots)]
        if not extensions:
            return
        table = self.requests.req_to_token
        if any(end > table.shape[1] for _, _, end in extensions):
            raise RuntimeError("Invalid KV extension")
        lengths = [end - start for _, start, end in extensions]
        total = sum(lengths)
        if len(extensions) == 1 or (self.allocator.need_sort and total > len(self.allocator.free_pages)):
            # A native sort in the middle of sequential allocations can change slot order.
            for live, _, end in extensions:
                self.reserve(live, end)
            return
        allocation = self.allocator.alloc(total)
        if allocation is None:
            raise RuntimeError("SGLang KV allocator exhausted")
        # Record each independently reclaimable lease before a device transfer or write can fail.
        for (live, _, _), lease in zip(extensions, allocation.split(lengths), strict=True):
            live.allocations.append(lease)
        host_slots = allocation.tolist()
        offset = 0
        owner_rows, positions = [], []
        for (live, start, end), length in zip(extensions, lengths, strict=True):
            live.slots.extend(host_slots[offset:offset+length])
            offset += length
            owner_rows.extend([live.row] * length)
            positions.extend(range(start, end))
        indices = torch.tensor((owner_rows, positions), device=table.device, dtype=torch.long)
        self.requests.write((indices[0], indices[1]), allocation.to(table.dtype))

    def release(self, live):
        if not live.released:
            self.requests.req_to_token[live.row, :len(live.slots)].zero_()
            self._return_cleared_lease(live)

    def _return_cleared_lease(self, live):
        if getattr(self, "device_prefix_cache", None) is not None:
            self.device_prefix_cache.invalidate(live.row)
        for allocation in live.allocations:
            if getattr(self, "host_kv_leases", None) is None:
                self.allocator.free(allocation)
            else:
                self.host_kv_leases.release(allocation)
        self.requests.free(live.row)
        live.allocations.clear()
        live.committed_residents.clear()
        live.committed_prefix = None
        live.slot_prefix = None
        live.released = True

    def release_wave(self, finished):
        if not finished:
            return
        before = self.available()
        slots = sum(len(live.slots) for live in finished)
        if getattr(self, "batch_host_kv_clear", False):
            from .mixedq_host_kv import clear_request_rows

            if self.host_kv_leases is None or any(live.released for live in finished):
                raise RuntimeError("batched request clears require retired live host leases")
            table = self.requests.req_to_token
            if len(finished) == 1:
                self.release(finished[0])
                launched = int(bool(slots))
            else:
                launched = int(clear_request_rows(table, ((live.row, len(live.slots)) for live in finished)))
                for live in finished:
                    self._return_cleared_lease(live)
            self.decoder_reclaim_clear = (len(finished), slots, launched)
        elif getattr(self, "host_kv_leases", None) is not None:
            for live in finished:
                self.release(live)
        elif len(finished) > 1:
            # The native allocator would otherwise concatenate the full free list for each lease.
            if not self.allocator.is_not_in_free_group:
                raise RuntimeError("Cannot reclaim wave leases inside another native free group")
            self.allocator.free_group_begin()
            try:
                for live in finished:
                    self.release(live)
            finally:
                self.allocator.free_group_end()
        else:
            self.release(finished[0])
        if self.available() != {"request_rows": before["request_rows"] + len(finished),
                                "kv_slots": before["kv_slots"] + slots}:
            raise RuntimeError("Wave allocator reclaim did not match its ownership")

    def drain_prompt_check(self):
        pending = self.pending_prompt_check
        self.pending_prompt_check = None
        if pending is not None:
            trace = getattr(self, "prompt_trace", None)
            valid = pending.item() if trace is None else trace.record_check(pending)
            if not valid:
                raise RuntimeError("Expected one finite hidden-state row per physical prefill input")

    def drain_prelaunch_checks(self, bound):
        ownership = bound.pending_ownership
        prompt = self.pending_prompt_check
        if ownership is None or prompt is None:
            raise RuntimeError("joint prelaunch validation requires both device flags")
        trace = getattr(self, "prompt_trace", None)
        flag = ownership & prompt
        if not (flag.item() if trace is None else trace.record_check(flag)):
            if not prompt.item():
                raise RuntimeError("Expected one finite hidden-state row per physical prefill input")
            raise ValueError("receipt does not match SGLang request-to-token ownership")
        bound.pending_ownership = self.pending_prompt_check = None

    def forward(self, jobs, *, selected=None, direct_decoder=False, prompt_jobs=(),
                defer_prompt_check=False, defer_decoder_check=False):
        async_joint = self.async_joint_prelaunch
        if async_joint and not (getattr(self, "joint_prelaunch_checks", False)
                                and self.host_fa2_metadata and self.private_device_validation
                                and not (self.compact_private_ownership or self.audit_kv or prompt_jobs)):
            raise ValueError("async joint prelaunch requires standalone private FA2 with a joint device check")
        if self._decoder_finite_flag is not None:
            raise RuntimeError("previous decoder finite check has not been consumed")
        if defer_decoder_check and (not self.packed_decoder_readback or selected is None or prompt_jobs):
            raise ValueError("deferred decoder finite check requires standalone packed decoder readback")
        if defer_prompt_check and (selected is not None or prompt_jobs or not self.prefill_kv_only
                                   or self.prefill_timing is not None or self.audit_kv):
            raise ValueError("deferred prompt validation requires unprofiled KV-only prefill")
        if prompt_jobs and (not direct_decoder or selected is None or not self.frozen):
            raise ValueError("mixed prefill requires direct frozen decoder jobs")
        plan = None
        layout = deferred_bound = None
        compact_rows = None
        async_prelaunch = False
        all_jobs = [*jobs, *prompt_jobs] if prompt_jobs else jobs
        kv_only = selected is None and self.prefill_kv_only
        # A prompt-only wave on the vocabulary path discards its logits after the
        # finite check. Only the last row of each request reaches lm_head.
        prompt_last_logits = selected is None and not kv_only
        packed_prompt = kv_only and getattr(self, "packed_prompt_metadata", False)
        timing = self.decoder_timing if selected is not None else self.prefill_timing
        prompt_trace = self.prompt_trace if kv_only else None
        ready_probe = self.prompt_ready_probe
        observe_ready = ready_probe is not None and ready_probe.tracking_prompt
        if selected is not None:
            if observe_ready:
                ready_probe.mark("before_layout")
            options = {"reuse_committed": True} if self.reuse_committed_residents else {}
            if self.sealed_active_window:
                options["sealed_active_window"] = True
            if self.use_committed_prefix:
                options["use_prefix"] = True
            if self.share_joint_reads:
                options["share_joint_reads"] = True
            if self.setwise_slot_checks:
                options["setwise_slot_checks"] = True
            if self.reuse_read_prefix:
                options["reuse_read_prefix"] = True
            if self.reuse_slot_entries:
                options["reuse_slot_entries"] = True
            if direct_decoder:
                profile = {} if self.profile_decoder_plan else None
                stamp = perf_counter_ns() if profile is not None else 0
                if self.use_private_layout and not prompt_jobs:
                    from .mixedq_private_layout import SplitPrefixRead, compile_private_layout, verify_private_layout

                    if len(jobs) != len(selected) or any(
                            live is not job[0] or call.rows != job[1] or end != job[2] or end-len(call.rows) != job[3]
                            for (live, call, end), job in zip(selected, jobs, strict=True)):
                        raise RuntimeError("compiled decoder layout and the paid jobs must share the same roster")
                    compile_layout = compile_private_layout
                    if self.decoder_cpu_profile is not None:
                        compile_layout = partial(self.decoder_cpu_profile.run, "layout", compile_private_layout)
                    layout_phases = {} if profile is not None and environ.get("SCHEDULER_LAYOUT_PHASES") == "1" else None
                    plan = layout = compile_layout(
                        selected, committed_prefix=_slot_prefix if self.use_slot_prefix else _committed_prefix,
                        max_slot=self.runner.token_to_kv_pool.size,
                        reuse_prefix_facts=self.reuse_private_prefix_facts,
                        split_read_prefix=self.split_private_read_prefix,
                        bounded_prefix_scan=self.bounded_prefix_scan, phase_profile=layout_phases,
                        prefix_alias_index=self.prefix_alias_index)
                    if profile is not None:
                        if layout_phases is not None:
                            profile["layout_thread_phases_ns"] = layout_phases
                        if self.prefix_alias_index is not None:
                            profile["indexed_prefix_reused_slots"] = self.prefix_alias_index.reused_slots
                        profile.update(compiled_layout_ms=(perf_counter_ns()-stamp)/1e6,
                                       groups=len(plan.groups), prefix_groups=layout.prefix_groups,
                                       slot_prefix_groups=layout.slot_prefix_groups)
                        if self.split_private_read_prefix:
                            profile["split_prefix_groups"] = sum(type(g.read) is SplitPrefixRead for g in plan.groups)
                    if self.audit_private_layout:
                        reference = build_plan(_decoder_receipt(selected, self.frozen, **options))
                        _check_decoder_visibility(reference, selected, self.frozen,
                                                  reuse_ordered=self.reuse_ordered_visibility)
                        verify_private_layout(layout, reference)
                        if profile is not None:
                            profile["reference_checked"] = True
                else:
                    receipt = _decoder_receipt(selected, self.frozen, **options)
                    if self.decoder_max_query_rows is not None:
                        receipt = replace(receipt, max_query_rows=self.decoder_max_query_rows)
                    if profile is not None:
                        profile["receipt_ms"] = (perf_counter_ns()-stamp)/1e6
                    plan = build_plan(receipt, profile=profile)
                    stamp = perf_counter_ns() if profile is not None else 0
                    if not (self.fast_audits and self.frozen):
                        _check_decoder_visibility(plan, selected, self.frozen,
                                                  reuse_ordered=self.reuse_ordered_visibility)
                    if profile is not None:
                        profile["visibility_check_ms"] = (perf_counter_ns()-stamp)/1e6
                        profile["groups"] = len(plan.groups)
                        profile["prefix_groups"] = sum(
                            getattr(receipt.requests[g.request_index], "committed_prefix", None) is not None
                            for g in plan.groups)
                self.decoder_plan_profile = profile
            else:
                plan = None if self.single_schedule_plan else _decoder_plan(
                    selected, self.frozen, reuse_ordered=self.reuse_ordered_visibility, **options)
                receipt = plan.receipt if plan is not None else _decoder_receipt(selected, self.frozen, **options)
            if timing:
                timing.mark("receipt_and_validation_plan")
            if observe_ready:
                ready_probe.mark("after_layout")
        if selected is not None and self.schedule_transport and not direct_decoder:
            from sglang.srt.managers.schedule_batch import ScheduleBatch
            from sglang.srt.model_executor.forward_batch_info import ForwardBatch

            reqs = [live.srt_req for live, _, _, _ in jobs]
            for req, (live, _, _, _) in zip(reqs, jobs):
                req.dllm_block_offset = live.state.head
            batch_owner = ScheduleBatch(
                reqs=reqs, device=self.runner.device, req_to_token_pool=self.requests,
                model_config=self.runner.model_config, dllm_config=reqs[0].dllm_config,
            )
            # Row-ordered values; prepare_schedule_batch consumes them directly.
            tokens = [live.state.ids[p] for live, positions, _, _ in jobs for p in positions]
            bind_options = {"reuse_read_ownership": True} if self.reuse_read_ownership else {}
            if self.compact_prefix_fa2:
                bind_options["compact_prefix_fa2"] = True
            if getattr(self, "decoder_fa2_workspace", None) is not None:
                bind_options["host_fa2_metadata"] = False
            descriptor = batch_owner.prepare_for_bdlm_mixedq(
                receipt, tokens, bind=partial(self.bind, backend=self.backend, **self.attention_kwargs, **bind_options))
            descriptor.batch_field_checks = self.batch_transport_checks
            if self.time_transport_checks:
                self.transport_field_check_ms = descriptor.field_check_ms = {}
            if plan is None:
                plan = descriptor.plan
                if not (self.fast_audits and self.frozen):
                    _check_decoder_visibility(plan, selected, self.frozen,
                                              reuse_ordered=self.reuse_ordered_visibility)
                expected_positions = tuple(p for _, positions, _, _ in jobs for p in positions)
                expected_indptr = (0, *accumulate(len(positions) for _, positions, _, _ in jobs))
            else:
                expected_positions = plan.request_order_positions
                expected_indptr = plan.request_qo_indptr
            if descriptor.positions != expected_positions or descriptor.plan.request_qo_indptr != expected_indptr:
                raise RuntimeError("Transport changed frozen request rows")
            if timing:
                timing.mark("native_plan_and_prepare")
            worker = batch_owner.get_model_worker_batch()
            batch = ForwardBatch.init_new(worker, self.runner)
            if self.frozen and batch.seq_lens_cpu.tolist() != [end for _, _, end, _ in jobs]:
                raise RuntimeError("Native sequence ends differ from the frozen projection")
        else:
            async_prelaunch = (async_joint and layout is not None and not self.audit_private_layout
                               and self.pending_prompt_check is not None)
            bind_clock = (DecoderBindClock(prompt_pending=self.pending_prompt_check is not None,
                                           readiness=ready_probe if observe_ready else None)
                          if timing and layout is not None and not self.audit_private_layout
                          and (self.profile_decoder_bind or observe_ready) else None)
            if packed_prompt:
                batch = _forward_batch(self.runner, all_jobs, batch_uploads=True, async_uploads=True)
            elif layout is None:
                batch = _forward_batch(self.runner, all_jobs)
            else:
                pinned_uploads = self.decoder_pinned_uploads and self.pending_prompt_check is not None
                batch = _forward_batch(self.runner, all_jobs, layout=layout,
                                       batch_uploads=self.batch_uploads,
                                       async_uploads=async_prelaunch, pinned_uploads=pinned_uploads)
                if observe_ready:
                    ready_probe.active["decoder_pinned_uploads"] = pinned_uploads
            if layout is not None and self.audit_private_layout:
                reference_batch = _forward_batch(self.runner, all_jobs)
                for name in ("input_ids", "positions", "req_pool_indices", "seq_lens", "out_cache_loc",
                             "extend_seq_lens", "extend_prefix_lens", "extend_start_loc", "num_token_non_padded"):
                    actual, expected = getattr(batch, name), getattr(reference_batch, name)
                    if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                        raise RuntimeError(f"compiled decoder batch changes the reference field {name}")
                del reference_batch
            if bind_clock is not None:
                bind_clock.mark("forward_batch")
            if self.frozen and plan is None:
                from .mixedq_srt import bind_prompt
                prompt_options = {"unique_ownership": True} if self.unique_prompt_ownership else {}
                if packed_prompt:
                    prompt_options["packed_metadata"] = True
                bind_prompt(batch, jobs, self.prefill_backend, **self.attention_kwargs, **prompt_options)
                if packed_prompt:
                    self.packed_prompt_groups += 1
                if kv_only:
                    batch.bdlm_prefill_kv_only = True
            elif prompt_jobs:
                from .mixedq_srt import bind_prompt_decode

                bind_prompt_decode(batch, plan, prompt_jobs, decoder_backend=self.backend,
                                   prompt_backend=self.prefill_backend, **self.attention_kwargs)
            elif plan is not None:
                options = {"reuse_read_ownership": True} if self.reuse_read_ownership else {}
                if layout is None:
                    self.bind(batch, plan, self.backend, **self.attention_kwargs, **options)
                else:
                    from .mixedq_srt import bind_private_layout

                    defer_ownership = (getattr(self, "joint_prelaunch_checks", False)
                                       and self.pending_prompt_check is not None)
                    bound = bind_private_layout(batch, layout, self.backend,
                                                device_validation=self.private_device_validation,
                                                host_fa2_metadata=self.host_fa2_metadata,
                                                defer_ownership=defer_ownership,
                                                compact_ownership=self.compact_private_ownership,
                                                split_read_prefix=self.split_private_read_prefix,
                                                bind_clock=bind_clock, async_prelaunch=async_prelaunch,
                                                device_prefix_cache=self.device_prefix_cache, **self.attention_kwargs, **options)
                    if defer_ownership:
                        deferred_bound = bound
                    if self.audit_read_ownership and bound.read_ownership is not None:
                        own = bound.read_ownership
                        self.decoder_ownership_receipt = (
                            own.representation, bound.fused_read_ownership, own.checked_rows, own.slots.numel())
                        self.decoder_packed_ownership_upload = (
                            getattr(own, "packed_upload", False)
                            and own.fields.untyped_storage().data_ptr() == own.slots.untyped_storage().data_ptr())
                    if self.decoder_plan_profile is not None and bound.read_ownership is not None:
                        self.decoder_plan_profile["typed_prefix_rows"] = getattr(
                            bound.read_ownership, "typed_prefix_rows", 0)
                        self.decoder_plan_profile.update(ownership_rows=bound.read_ownership.checked_rows,
                                                         attention_read_rows=bound.read_ownership.slots.numel())
                        if self.device_prefix_cache is not None:
                            self.decoder_plan_profile.update(bound.read_ownership.prefix_stats)
            if bind_clock is not None:
                bind_clock.mark("sample_row_metadata")
                timing.decoder_bind_split = bind_clock.data
        if selected is not None and self.use_sampled_logits:
            from .mixedq_llada_v1 import sampled_decoder_rows

            rows = sampled_decoder_rows(
                [call for _, call, _ in selected], plan.request_qo_indptr
            )
            if 0 < len(rows) <= plan.flat_size:
                compact_rows = len(rows)
                batch.bdlm_mixedq.sampled_logit_rows = (
                    torch.tensor(
                        rows, dtype=torch.long, device="cpu"
                    ).to(
                        batch.input_ids.device, non_blocking=True
                    )
                    if async_prelaunch
                    else torch.tensor(
                        rows, dtype=torch.long, device=batch.input_ids.device
                    )
                )
        if timing:
            timing.mark("worker_and_bind")
        if prompt_trace is not None:
            prompt_trace.mark("worker_and_bind")
        # Prove each K and V row is overwritten at every layer and the old
        # resident rows of all live requests (even those outside this wave)
        # stay untouched. NaNs in new rows cannot be supplied by stale KV.
        slots = batch.out_cache_loc
        if self.audit_kv:
            selected = set(slots.tolist())
            untouched = torch.tensor(
                [slot for live in self.live if not live.released
                 for slot in live.slots if slot not in selected],
                dtype=torch.long, device=self.runner.device,
            )
            buffers = [t for layer in range(self.layers)
                       for t in self.runner.token_to_kv_pool.get_kv_buffer(layer)]
            snapshots = [t.index_select(0, untouched) for t in buffers]
            for t in buffers:
                t.index_fill_(0, slots, float("nan"))
        model_forward = self.runner.forward
        # CPU planning and binding may run ahead of prompt completion. Never
        # launch a second model forward with uncertified prompt KV.
        if deferred_bound is None:
            self.drain_prompt_check()
        else:
            self.drain_prelaunch_checks(deferred_bound)
            self.joint_prelaunch_waves += 1
            self.async_joint_prelaunch_waves += int(async_prelaunch)
        if selected is not None and observe_ready:
            ready_probe.mark("after_prelaunch_checks")
        if selected is not None and self.decoder_forward is not None:
            model_forward = self.decoder_forward
        elif kv_only and self.prefill_forward is not None:
            model_forward = self.prefill_forward
        if prompt_trace is not None:
            model_forward = partial(prompt_trace.call, model_forward)
        graph_active = (
            selected is not None
            and getattr(self.runner, "_bdlm_mixedq_mlp_graph", None) is not None
        )
        with host_nvtx("prompt_model" if kv_only else "decoder_model" if selected is not None else "model"), \
                decoder_graph_scope(graph_active):
            if prompt_last_logits:
                batch.bdlm_prefill_last_logits = True
            if timing:
                outputs, graph_used = timing.call(model_forward, batch)
                timing.mark("model_submit")
            else:
                outputs, graph_used = model_forward(batch)
        if prompt_trace is not None:
            prompt_trace.mark("model_submit")
        if graph_used:
            raise RuntimeError("Expected one eager DLLM forward")
        self.physical_forwards += 1
        if kv_only:
            if (not isinstance(outputs, torch.Tensor) or outputs.ndim != 2
                    or outputs.shape != (batch.extend_num_tokens, self.runner.model.config.hidden_size)
                    or outputs.device != slots.device):
                raise RuntimeError("Expected one finite hidden-state row per physical prefill input")
            if defer_prompt_check and ready_probe is not None:
                ready_probe.record(batch.extend_num_tokens)
            self.pending_prompt_check = _finite_extrema(outputs)
            if prompt_trace is not None:
                prompt_trace.mark("finite_enqueue")
            if not defer_prompt_check:
                self.drain_prompt_check()
            logits = None
        else:
            if outputs.next_token_logits is not None:
                raise RuntimeError("Expected one eager DLLM forward with full logits")
            distributed_scores = getattr(outputs, "bdlm_token_scores", None)
            expected_rows = (len(jobs) if prompt_last_logits
                             else compact_rows if compact_rows is not None
                             else plan.flat_size if prompt_jobs else batch.extend_num_tokens)
            if distributed_scores is not None:
                from .tp_logits import SampledTokenScores

                logits = distributed_scores
                if (
                    selected is None
                    or outputs.full_logits is not None
                    or not isinstance(logits, SampledTokenScores)
                    or logits.num_rows != expected_rows
                    or logits.vocab_size != self.vocab
                    or logits.token_ids.device != slots.device
                    or logits.confidence.device != slots.device
                ):
                    raise RuntimeError(
                        "distributed decoder sampling returned an invalid result"
                    )
                if defer_decoder_check:
                    self._decoder_finite_flag = logits.finite_flag
                elif not logits.finite_flag.item():
                    raise RuntimeError(
                        "Expected finite vocabulary logits for every requested row"
                    )
                self.decoder_compact_logits = True
                self.decoder_vocab_rows = expected_rows
            else:
                logits = outputs.full_logits
                hidden_extrema = (
                    getattr(batch.bdlm_mixedq, "decoder_hidden_extrema", ())
                    if compact_rows is not None
                    else ()
                )
                if (not isinstance(logits, torch.Tensor)
                        or logits.shape != (expected_rows, self.vocab)
                        or logits.device != slots.device):
                    raise RuntimeError(
                        "prompt prefill must return one vocabulary row per request; the SGLang "
                        "checkout lacks integrations/sglang/0009-bdlm-prefill-last-logits.patch"
                        if prompt_last_logits
                        else "Expected finite vocabulary logits for every requested row")
                finite_flag = _finite_logits_flag(logits,
                                                 reduce_extrema=selected is not None and self.reduce_logit_extrema,
                                                 hidden_extrema=hidden_extrema)
                if defer_decoder_check:
                    self._decoder_finite_flag = finite_flag
                elif not finite_flag.item():
                    raise RuntimeError("Expected finite vocabulary logits for every requested row")
                if selected is not None:
                    self.decoder_compact_logits = compact_rows is not None
                    self.decoder_vocab_rows = expected_rows
        if self.audit_kv:
            if not torch.stack([torch.isfinite(t[slots]).all() for t in buffers]).all().item():
                raise RuntimeError("A model layer did not write every selected K/V row")
            # Include allocated-but-never-written slots; compare their bit patterns,
            # not floating equality (unused pool memory can already contain NaNs).
            if not all(torch.equal(t[untouched].view(torch.int16), old.view(torch.int16))
                       for t, old in zip(buffers, snapshots)):
                raise RuntimeError("A model layer touched unselected resident K/V")
        for live, positions, end, _ in all_jobs:
            live.kv_ids.extend([None] * (end - len(live.kv_ids)))
            for p in positions:
                live.kv_ids[p] = live.state.ids[p]
        if timing:
            timing.mark("logit_checks_and_kv_ledger")
        if prompt_trace is not None:
            prompt_trace.mark("validate_and_record_ids")
        return logits, plan

    def settle_prompt_jobs(self, jobs):
        for live, _, end, _ in jobs:
            live.state.finish_prefill(end)
        self.report["prefill_waves"].append([
            dict(request_id=live.state.spec.request_id, positions=rows,
                 input_ids=[live.kv_ids[p] for p in rows], kv_prefix=prefix)
            for live, rows, _, prefix in jobs
        ])

    def pay_prompt_jobs(self, jobs, *, defer_prompt_check=False):
        timing = self.prefill_timing
        trace = self.prompt_trace
        if trace is not None:
            trace.begin_group(jobs)
        if timing:
            timing.begin()
        self.reserve_wave(jobs)
        if trace is not None:
            trace.mark("reserve_slots")
        if timing:
            timing.mark("reserve_slots")
        self.forward(jobs, defer_prompt_check=defer_prompt_check)
        self.settle_prompt_jobs(jobs)
        if trace is not None:
            trace.end_group()
        if timing:
            timing.mark("settle_prompt")
            self.prefill_samples.append(dict(requests=len(jobs), q=sum(len(rows) for _, rows, _, _ in jobs),
                                             **timing.finish()))

    def prefill(self):
        from .mixedq_srt import prompt_prefill_end

        while jobs := list(islice((
            (live, tuple(range(s.cached_end, end)), end, s.cached_end)
            for live in self.live
            if not live.released and (s := live.state).cached_end < (
                end := prompt_prefill_end(s) if self.frozen else min(s.cached_end + B, s.origin)
            )
        ), self.prefill_max_requests)):
            self.pay_prompt_jobs(jobs)

    def sampled_scores(self, logits, calls, plan):
        if not self.batch_frozen_sampling:
            return (None,) * len(calls)
        from .mixedq_llada_v1 import collect_sampled_scores

        from .tp_logits import SampledTokenScores

        if isinstance(logits, SampledTokenScores):
            from .mixedq_llada_v1 import _HostScores

            expected = sum(len(call.sampled) for call in calls)
            if logits.num_rows != expected:
                raise RuntimeError("distributed score rows differ from paid sampled rows")
            finite_flag = self._decoder_finite_flag
            self._decoder_finite_flag = None
            if self.host_edit_selection:
                count = expected
                parts = []
                if finite_flag is not None:
                    parts.append(finite_flag.reshape(1).to(torch.int32))
                parts.extend((logits.token_ids.to(torch.int32),
                              logits.confidence.view(torch.int32)))
                packed = torch.cat(parts).cpu()
                offset = 0
                if finite_flag is not None:
                    if not packed[0]:
                        raise RuntimeError(
                            "Expected finite vocabulary logits for every requested row"
                        )
                    offset = 1
                drafts = packed[offset:offset+count].tolist()
                confidence = packed[offset+count:].view(torch.float32).tolist()
                result, start = [], 0
                for call in calls:
                    end = start + len(call.sampled)
                    result.append(
                        _HostScores(drafts[start:end], confidence[start:end])
                        if end > start else None
                    )
                    start = end
                return result
            result, start = [], 0
            for call in calls:
                end = start + len(call.sampled)
                result.append(
                    (
                        logits.token_ids[start:end].unsqueeze(-1),
                        logits.confidence[start:end].unsqueeze(-1),
                    )
                    if end > start else None
                )
                start = end
            return result

        scores = collect_sampled_scores(logits, calls, plan.request_qo_indptr,
                                        host_edit_selection=self.host_edit_selection,
                                        packed_logits=self.decoder_compact_logits,
                                        finite_flag=self._decoder_finite_flag)
        self._decoder_finite_flag = None
        return scores

    def take_decoder_finite_flag(self):
        flag = self._decoder_finite_flag
        if flag is None:
            raise RuntimeError("decoder finite flag was not recorded")
        self._decoder_finite_flag = None
        return flag

    def decode(self, *, one_wave=False, budget_source=None, ordered_budget_source=None, eligible=None,
               prompt_jobs=(), ordered_budget_validator=None, record_trace=True):
        external_budget = budget_source is not None or ordered_budget_source is not None
        if external_budget and not self.frozen:
            raise ValueError("external vectors require the frozen LLaDA request")
        if ordered_budget_source is not None and (not one_wave or budget_source is not None):
            raise ValueError("the ordered budget source requires one wave and exclusive control")
        if ordered_budget_validator is not None and ordered_budget_source is None:
            raise ValueError("the ordered budget validator requires an ordered budget source")
        if eligible is not None and (not one_wave or not self.frozen or not eligible):
            raise ValueError("an explicit decoder roster requires a single frozen wave")
        if prompt_jobs and eligible is None:
            raise ValueError("mixed prefill requires an explicit decoder roster")
        if not record_trace and (not one_wave or not self.frozen):
            raise ValueError("compact decoder receipts require a single frozen wave")
        while ready := eligible if eligible is not None else [r for r in self.live if not r.released]:
            profile = [] if self.profile_projection else None
            measure_grants = getattr(self, "decoder_timing_selected", False)
            time_vector = profile is not None or measure_grants
            start = perf_counter_ns() if time_vector else 0
            if ordered_budget_source is not None:
                offers = validate_ordered_vector(self.decoder_wave, ready, ordered_budget_source(), q_tiers(),
                                                 native_validator=ordered_budget_validator)
            elif budget_source is not None:
                states = tuple(r.state.ready_budget() for r in ready)
                vector = budget_source(self.decoder_wave, states)
                grants = align_vector(self.decoder_wave, states, vector, q_tiers())
            aligned = perf_counter_ns() if time_vector else 0
            if measure_grants:
                self.decoder_budget_vector_ms = (aligned-start)/1e6
            options = (dict(reuse_prefix=self.reuse_projection_prefix, projection_profile=profile,
                            direct_rows=self.direct_projection_rows)
                       if self.reuse_projection_prefix or profile is not None else {})
            if ordered_budget_source is not None:
                quotes = [r.state.select(q, **options) for r, q in zip(ready, offers, strict=True)]
            elif budget_source is not None:
                quotes = [r.state.select(g.q, permit_head_only_2b=g.permit_head_only_2b, **options)
                          for r, g in zip(ready, grants)]
            else:
                quotes = [r.state.select(**options) for r in ready]
            if profile is not None:
                after_quotes = perf_counter_ns()
                projection_ns = sum(t for t, _, _ in profile)
                self.decoder_projection_profile = dict(
                    vector_ms=(aligned-start)/1e6,
                    rows_and_quote_ms=(after_quotes-aligned-projection_ns)/1e6,
                    visibility_and_inputs_ms=projection_ns/1e6,
                    prefix_reused=sum(hit for _, hit, _ in profile),
                    direct_rows=sum(hit for _, _, hit in profile), quoted_requests=len(profile))
            selected = [(r, call, call.end if self.frozen else r.state.next_cached_end(call))
                        for r, call in zip(ready, quotes)]
            jobs = [(r, call.rows, end, end - len(call.rows)) for r, call, end in selected]
            if self.decoder_timing and self.decoder_timing_selected:
                self.decoder_timing.mark("selected_grants")
            self.reserve_wave(jobs)
            if self.decoder_timing:
                self.decoder_timing.mark("selection_and_reserve")
            defer_decoder_check = self.packed_decoder_readback and not prompt_jobs
            if eligible is None and not self.direct_transport:
                logits, plan = self.forward(jobs, selected=selected, defer_decoder_check=defer_decoder_check)
            else:
                logits, plan = self.forward(jobs, selected=selected, direct_decoder=True, prompt_jobs=prompt_jobs,
                                            defer_decoder_check=defer_decoder_check)
            if prompt_jobs:
                self.settle_prompt_jobs(prompt_jobs)
            payment_profile = [] if self.profile_settlement else None
            profile_reclaim = self.profile_settlement and getattr(self.decoder_timing, "thread_phases", False)
            reclaim_ns = reclaim_cpu_ns = reclaim_calls = reclaimed_rows = 0
            settlement_start = perf_counter_ns() if payment_profile is not None else 0
            sampled_scores = self.sampled_scores(logits, quotes, plan)
            if payment_profile is not None:
                score_ns = perf_counter_ns()-settlement_start
                commit_ns = audit_ns = 0
            payment_options = (dict(reuse_paid_prefix=self.reuse_paid_prefix, payment_profile=payment_profile)
                               if self.reuse_paid_prefix or payment_profile is not None else {})
            # Preserve the historical tail/head trace order; the worker uses the
            # canonical transport order in both modes.
            groups_by_request = None
            if record_trace:
                from .mixedq_private_layout import SplitPrefixRead

                trace_groups = plan.groups[::-1] if self.single_schedule_plan else plan.groups
                if self.frozen and self.index_trace_groups:
                    groups_by_request = [[] for _ in selected]
                    for group in trace_groups:
                        groups_by_request[group.request_index].append(group)
            wave, finished = [], []
            sampled_offset = 0
            prefix_ledger_rows = 0
            if self.batch_host_kv_clear:
                self.decoder_reclaim_clear = (0, 0, 0)
            cpu_probe = self.decoder_cpu_profile
            for i, (live, call, end) in enumerate(selected):
                state = live.state
                offset = plan.request_qo_indptr[i]
                if record_trace:
                    dirty_before = sorted(state.dirty)
                if external_budget:
                    successor = state.head+B
                    resident_tail = successor in state.ctrl.early_resident
                    tail_slots = tuple(live.slots[successor:successor+B]) if resident_tail else ()
                begin = perf_counter_ns() if payment_profile is not None else 0
                if self.frozen:
                    if self.host_score_only_settlement:
                        # The paid controller still checks its projection and sampler rows.
                        request_logits = None
                    elif self.decoder_compact_logits:
                        stop = sampled_offset+len(call.sampled)
                        request_logits = logits[sampled_offset:stop]
                        sampled_offset = stop
                    else:
                        request_logits = logits[offset:offset+len(call.rows)]
                    settle = state.finish
                    if cpu_probe is not None:
                        changed, retired = cpu_probe.run("controller", settle, call, request_logits,
                                                        sampled_scores=sampled_scores[i], **payment_options)
                    else:
                        changed, retired = settle(call, request_logits, sampled_scores=sampled_scores[i],
                                                 **payment_options)
                    if self.host_score_only_settlement:
                        self.host_score_only_payments += 1
                else:
                    proposals = (ordinary_proposals(logits[[offset + call.rows.index(p) for p in call.sampled]])
                                 if call.sampled else ())
                    changed, retired = state.finish_call(call, proposals)
                audit_start = perf_counter_ns() if payment_profile is not None else 0
                prefix = (live.slot_prefix if self.use_slot_prefix else live.committed_prefix) if self.prefix_ledger else None
                debt, prefix_rows = _check_kv_ledger(live, self.frozen, prefix)
                prefix_ledger_rows += prefix_rows
                if payment_profile is not None:
                    commit_ns += audit_start-begin
                    audit_ns += perf_counter_ns()-audit_start
                paid = dict(request_id=state.spec.request_id,
                            requested_q=call.requested_q if self.frozen else state.spec.q, actual_q=len(call.rows))
                if record_trace:
                    paid.update(positions=call.rows, read_kv=end, sampled=call.sampled, dirty_before=dirty_before,
                                paid_dirty=call.paid_dirty, changed=changed,
                                dirty_after=sorted(state.dirty), retired=retired)
                if self.frozen and record_trace:
                    request_groups = (groups_by_request[i] if groups_by_request is not None
                                      else (g for g in trace_groups if g.request_index == i))
                    paid.update(phase=call.phase, effective_offer=plan.requests[i].requested_q,
                                    block_start=plan.requests[i].block_start,
                                    head_q=plan.requests[i].head_q, tail_q=plan.requests[i].tail_q,
                                    groups=[dict(kind=g.kind, read_count=g.read.kv_len,
                                                 read_end=(g.read.last_position if type(g.read) is SplitPrefixRead
                                                           else max(g.read.positions))+1)
                                            for g in request_groups],
                                    retired_blocks=state.last_event["retired"],
                                    promoted=state.last_event["promoted"])
                elif self.frozen:
                    paid["block_start"] = plan.requests[i].block_start
                if external_budget:
                    tail_q = plan.requests[i].tail_q
                    parked = resident_tail and not tail_q
                    if parked and (tuple(live.slots[successor:successor+B]) != tail_slots
                                   or any(p >= successor for p in call.keys)):
                        raise RuntimeError("head-only execution displaced or read parked successor KV")
                    if record_trace:
                        paid["budget_state"] = dict(wave=self.decoder_wave, revision=call.revision,
                            next_revision=state.ctrl.version, successor_resident=resident_tail, parked=parked,
                            successor_slots=tail_slots, writes=[live.slots[p] for p in call.rows],
                            visible_positions=(list(call.ordered_keys) if self.reuse_ordered_visibility else sorted(call.keys)),
                            effective_q=plan.requests[i].requested_q,
                            grant_rule="head_only_2b_permitted" if call.requested_q == 2*B and not tail_q else None)
                wave.append(paid)
                if state.done:
                    slots = len(live.slots)
                    if self.batch_kv_reclaims or self.batch_host_kv_clear:
                        finished.append(live)
                    else:
                        if profile_reclaim:
                            reclaim_start, reclaim_cpu = perf_counter_ns(), thread_time_ns()
                        before = self.available()
                        self.release(live)
                        if self.available() != {"request_rows": before["request_rows"] + 1,
                                                "kv_slots": before["kv_slots"] + slots}:
                            raise RuntimeError("Per-request allocator reclaim did not match its ownership")
                        if profile_reclaim:
                            reclaim_ns += perf_counter_ns()-reclaim_start
                            reclaim_cpu_ns += thread_time_ns()-reclaim_cpu
                            reclaim_calls += 1
                            reclaimed_rows += slots
                    self.report["requests"][state.spec.request_id].update(
                        stop=state.stop_reason, output_ids=state.tokens,
                        pending_kv=len(debt), kv_slots_reclaimed=slots, request_rows_reclaimed=1,
                    )
            if finished:
                if profile_reclaim:
                    reclaim_start, reclaim_cpu = perf_counter_ns(), thread_time_ns()
                self.release_wave(finished)
                if profile_reclaim:
                    reclaim_ns += perf_counter_ns()-reclaim_start
                    reclaim_cpu_ns += thread_time_ns()-reclaim_cpu
                    reclaim_calls += 1
                    reclaimed_rows += sum(len(live.slots) for live in finished)
            if record_trace:
                self.report["decoder_waves"].append(wave)
            self.decoder_wave += 1
            if payment_profile is not None:
                total_ns = perf_counter_ns()-settlement_start
                self.decoder_settlement_profile = dict(
                    scores_ms=score_ns/1e6, controller_ms=commit_ns/1e6, ledger_audit_ms=audit_ns/1e6,
                    bookkeeping_ms=(total_ns-score_ns-commit_ns-audit_ns)/1e6,
                    paid_prefix_reused=sum(payment_profile), paid_requests=len(payment_profile))
                if self.prefix_ledger:
                    self.decoder_settlement_profile["prefix_ledger_rows"] = prefix_ledger_rows
                if profile_reclaim:
                    self.decoder_settlement_profile["reclaim"] = dict(
                        wall_ms=reclaim_ns/1e6, thread_ms=reclaim_cpu_ns/1e6, calls=reclaim_calls,
                        kv_rows=reclaimed_rows,
                        other_bookkeeping_ms=(total_ns-score_ns-commit_ns-audit_ns-reclaim_ns)/1e6)
            if self.decoder_timing:
                self.decoder_timing.mark("sample_and_commit")
            if one_wave:
                return wave
        return None

    def admit(self, state, req=None):
        if req is None and self.schedule_transport:
            from sglang.srt.dllm.config import DllmConfig
            from sglang.srt.managers.schedule_batch import Req
            from sglang.srt.sampling.sampling_params import SamplingParams

            spec = state.spec
            req = Req(spec.request_id, "", list(spec.prompt_ids), SamplingParams(),
                      dllm_config=DllmConfig("bdlm_external", {}, B, state.mask_id))
        if req is not None and (
            req.req_pool_idx is not None or req.rid != state.spec.request_id
            or tuple(req.origin_input_ids) != state.spec.prompt_ids
        ):
            raise ValueError("admission requires the matching fresh SGLang request")
        rows = self.requests.alloc(1)
        if rows is None:
            raise RuntimeError("SGLang request pool exhausted")
        live = _Live(state, rows[0], srt_req=req)
        self.live.append(live)
        if req is not None:
            req.req_pool_idx = live.row
        self.report["requests"][state.spec.request_id] = dict(
            q=state.spec.q, prompt_tokens=state.origin, max_new_tokens=state.spec.max_new_tokens,
        )
        return live

    def run(self, specs, mask_id, eos_ids, *, arrival_ticks=None, budget_source=None):
        factory = RequestState
        if self.frozen:
            from .mixedq_llada_v1 import FrozenState
            factory = FrozenState
        states = [factory(spec, mask_id, eos_ids, self.vocab) for spec in specs]
        if not states or len({s.spec.request_id for s in states}) != len(states):
            raise ValueError("Expected nonempty requests with distinct IDs")
        before = self.available()
        self.report["allocator_before"] = before
        if arrival_ticks is not None and (
            not self.frozen or not self.schedule_transport or len(arrival_ticks) != len(states)
            or any(type(tick) is not int or tick < 0 for tick in arrival_ticks)
            or tuple(sorted(arrival_ticks)) != tuple(arrival_ticks)
        ):
            raise ValueError("arrival replay requires frozen SGLang transport and ordered nonnegative ticks")
        try:
            if arrival_ticks is None:
                for state in states:
                    self.admit(state)
                self.prefill()
                self.decode(budget_source=budget_source)
            else:
                self.replay_arrivals(states, arrival_ticks, budget_source=budget_source)
        finally:
            # Even a partially executed batch is never replayed or published.
            try:
                torch.cuda.synchronize(self.runner.device)
            finally:
                for live in self.live:
                    self.release(live)
                after = self.available()
                self.report["allocator_after"] = after
                self.report["allocator_restored"] = before == after
        if before != after:
            raise RuntimeError("SGLang pools did not return to their admission baseline")
        self.report["kv_layers_audited_per_forward"] = self.layers if self.audit_kv else 0

    def replay_arrivals(self, states, arrival_ticks, *, budget_source=None):
        from collections import deque

        arrivals = deque(zip(arrival_ticks, states))
        ticks = []
        self.report["batch_ticks"] = ticks
        tick = 0
        while arrivals or self.live:
            if not self.live:
                tick = max(tick, arrivals[0][0])
            added = []
            while arrivals and arrivals[0][0] <= tick:
                _, state = arrivals.popleft()
                self.admit(state)
                added.append(state.spec.request_id)
            if added:
                self.prefill()
            rows_before = {live.state.spec.request_id: live.row for live in self.live}
            wave = self.decode(one_wave=True, budget_source=budget_source)
            if wave is None or [entry["request_id"] for entry in wave] != list(rows_before):
                raise RuntimeError("active request order differed from packed SGLang wave")
            removed = [live.state.spec.request_id for live in self.live if live.released]
            self.live = [live for live in self.live if not live.released]
            ticks.append(dict(tick=tick, admitted=added, request_rows=rows_before,
                              retired=removed, actual_q=[r["actual_q"] for r in wave]))
            tick += 1


def run_requests(runner, config, bind, specs, mask_id, eos_ids, report, *, schedule_transport=False,
                 backend="sglang_triton", audit_kv=True, frozen=False, prefill_backend=None,
                 arrival_ticks=None, single_schedule_plan=False, budget_source=None):
    """Run fixed requests on a dedicated eager runner, optionally replaying arrivals."""
    _Driver(runner, config, bind, report, schedule_transport, backend, audit_kv, frozen, prefill_backend,
            single_schedule_plan=single_schedule_plan).run(
        specs, mask_id, eos_ids, arrival_ticks=arrival_ticks, budget_source=budget_source)
