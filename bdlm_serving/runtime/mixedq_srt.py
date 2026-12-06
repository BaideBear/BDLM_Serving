"""Bind one validated LLaDA step to a patched, eager SGLang ForwardBatch."""
from contextlib import contextmanager, nullcontext
import os

from .mixedq_backends import GroupedAttention
from .mixedq_timing import detailed_forward


def bind(forward_batch, plan, backend, *, hq=16, hkv=4, dim=128, scale=None,
         reuse_read_ownership=False):
    """Validate the physical layout once, before the first model layer runs."""
    return _bind_layout(
        forward_batch, backend, hq, hkv, dim, scale,
        [r.actual_q for r in plan.requests], plan.request_order_positions,
        plan.restore_request_order(plan.writes.slots), plan.group_qlens, plan.group_read_slots,
        [(g.request_index, g.read.positions) for g in plan.groups],
        plan.flat_to_request_order, plan.request_order_to_flat,
        ownership_plan=plan if reuse_read_ownership else None)


def bind_private_layout(forward_batch, layout, backend, *, reuse_read_ownership=False, device_validation=False,
                        compact_ownership=False, split_read_prefix=False, bind_clock=None, device_prefix_cache=None,
                        checked_layout=None):
    """Bind one canonical request-ordered layout and check live device ownership."""
    if split_read_prefix and not (compact_ownership and reuse_read_ownership and not device_validation):
        raise ValueError("split read prefixes require the separate compact ownership check")
    if device_prefix_cache is not None and not (split_read_prefix and backend == "flashinfer_fa2"):
        raise ValueError("device prefix cache requires split read prefixes and FA2")
    reuse_bounds = checked_layout is not None
    if reuse_bounds and (checked_layout[0] is not layout or checked_layout[1] != forward_batch.token_to_kv_pool.size):
        raise ValueError("checked private layout or slot bound changed before binding")
    identity = None if reuse_bounds else tuple(range(layout.flat_size))
    return _bind_layout(
        forward_batch, backend, 16, 4, 128, None, [r.actual_q for r in layout.requests], layout.positions,
        layout.write_slots, tuple(len(g.query_positions) for g in layout.groups),
        tuple(g.read.slots for g in layout.groups),
        () if split_read_prefix else [(g.request_index, g.read.positions) for g in layout.groups],
        identity, identity, ownership_plan=layout if reuse_read_ownership or device_validation else None,
        private_device_validation=device_validation, compact_ownership=compact_ownership,
        bind_clock=bind_clock, device_prefix_cache=device_prefix_cache, private_bounds_checked=reuse_bounds)


def _prompt_layout(jobs, *, request_offset=0):
    lengths, positions, writes, qlens, reads, groups = [], [], [], [], [], []
    for i, (live, rows, end, prefix) in enumerate(jobs, request_offset):
        if not rows or rows != tuple(range(end)) or prefix or end != live.state.origin or end > len(live.slots):
            raise ValueError("Expected a full unpadded prompt")
        lengths.append(end)
        positions.extend(rows)
        writes.extend(live.slots[:end])
        for start in range(0, end, 32):
            stop = min(start + 32, end)
            qlens.append(stop - start)
            reads.append(tuple(live.slots[:stop]))
            groups.append((i, tuple(range(stop))))
    return lengths, tuple(positions), tuple(writes), qlens, reads, groups


def bind_prompt(fb, jobs, backend, *, hq=16, hkv=4, dim=128, unique_ownership=False):
    """One physical prefill; group Q by prompt block, never expose future KV."""
    lengths, positions, writes, qlens, reads, groups = _prompt_layout(jobs)
    identity = tuple(range(len(positions)))
    ownership = {"prompt_owners": tuple(live.row for live, _, _, _ in jobs)} if unique_ownership else {}
    return _bind_layout(fb, backend, hq, hkv, dim, None, lengths, positions,
                        writes, qlens, reads, groups, identity, identity, **ownership)


def bind_prompt_decode(fb, plan, prompts, *, decoder_backend, prompt_backend):
    """Bind old decoder rows followed by complete prompts for other requests."""
    lengths, positions, writes, qlens, reads, groups = _prompt_layout(prompts, request_offset=len(plan.requests))
    decoder_rows = plan.flat_size
    decoder_writes = plan.restore_request_order(plan.writes.slots)
    prompt_slots = set(writes)
    if not decoder_rows or not positions or len(prompt_slots) != len(writes) or (
            not prompt_slots.isdisjoint(decoder_writes)
            or any(not prompt_slots.isdisjoint(slots) for slots in plan.group_read_slots)):
        raise ValueError("mixed prefill requires separately owned prompt and decoder KV slots")
    prompt_rows = tuple(range(decoder_rows, decoder_rows+len(positions)))
    result = _bind_layout(
        fb, decoder_backend, 16, 4, 128, None, [r.actual_q for r in plan.requests] + lengths,
        plan.request_order_positions + positions, decoder_writes + writes,
        (*plan.group_qlens, *qlens), (*plan.group_read_slots, *reads),
        [(g.request_index, g.read.positions) for g in plan.groups] + groups,
        plan.flat_to_request_order + prompt_rows, plan.request_order_to_flat + prompt_rows,
        prompt_suffix=(len(plan.groups), prompt_backend),
    )
    result.decoder_logit_rows = decoder_rows
    return result


@contextmanager
def selective_decoder_logits(runner):
    """Use the native logits module on the explicitly tagged request-order rows."""
    def select_rows(_module, args):
        ids, hidden, lm_head, fb, *extras = args
        layout = fb.bdlm_mixedq
        sampled = getattr(layout, "sampled_logit_rows", None)
        if sampled is not None:
            import torch

            if (getattr(layout, "decoder_logit_rows", None) is not None
                    or fb.bdlm_mixedq_transport is not None or not fb.forward_mode.is_dllm_extend()
                    or not 0 < sampled.numel() < ids.numel() == hidden.shape[0] == fb.extend_num_tokens):
                raise RuntimeError("invalid private sampled decoder logit selection")
            # The retained logits are checked together with the extrema of all
            # hidden rows, including rows that only paid for KV.
            layout.decoder_hidden_extrema = torch.aminmax(hidden)
            return ids.index_select(0, sampled), hidden.index_select(0, sampled), lm_head, fb, *extras
        rows = getattr(layout, "decoder_logit_rows", None)
        if rows is None:
            return None
        if (not 0 < rows < ids.numel() == hidden.shape[0] == fb.extend_num_tokens
                or fb.bdlm_mixedq_transport is not None
                or not fb.forward_mode.is_dllm_extend()):
            raise RuntimeError("invalid private mixed-forward logit selection")
        return ids[:rows], hidden[:rows], lm_head, fb, *extras

    handle = runner.model.logits_processor.register_forward_pre_hook(select_rows)
    try:
        yield
    finally:
        handle.remove()


def _bind_layout(fb, backend, hq, hkv, dim, scale, lengths, positions, writes,
                 qlens, reads, groups, pack, restore, *, ownership_plan=None, prompt_suffix=None,
                 private_device_validation=False, prompt_owners=None, compact_ownership=False, bind_clock=None,
                 device_prefix_cache=None, private_bounds_checked=False):
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    if not hasattr(fb, "bdlm_mixedq") or fb.bdlm_mixedq is not None:
        raise ValueError("requires an unbound, patched ForwardBatch")
    if not isinstance(fb.attn_backend, TritonAttnBackend):
        raise ValueError("requires the direct TritonAttnBackend dispatch hook")
    pool = fb.token_to_kv_pool
    if (type(pool) is not MHATokenToKVPool or pool.page_size != 1 or
            pool.dtype != torch.bfloat16 or (pool.head_num, pool.head_dim) != (hkv, dim)):
        raise ValueError("requires the page-size-one BF16 MHA pool of the selected layer geometry")
    if hq < hkv or hq % hkv or fb.batch_size != len(lengths):
        raise ValueError("invalid GQA geometry or request count")
    rows = len(positions)
    device = fb.input_ids.device
    if device.type != "cuda" or fb.input_ids.shape != (rows,):
        raise ValueError("input_ids must contain exactly the real query rows on GPU")
    if fb.extend_num_tokens != rows:
        raise ValueError("ForwardBatch extend lengths differ from the real row counts")
    # Slot zero is SRT's dummy row. Reject all bad addresses before any write.
    if prompt_owners is None and not private_bounds_checked:
        for slots in reads:
            if min(slots) <= 0 or max(slots) > pool.size:
                raise ValueError("an attention group references a dummy or out-of-pool slot")
    elif prompt_owners is not None and (len(set(writes)) != rows or min(writes) <= 0 or max(writes) > pool.size):
        # Full prompt read groups are prefixes of these exact writes.
        raise ValueError("prompt writes alias or reference a dummy or out-of-pool slot")
    def check(t, values, label):
        if (t is None or t.device != device or t.dtype not in (torch.int32, torch.int64)
                or t.shape != (rows,) or tuple(t.tolist()) != values):
            raise ValueError(f"ForwardBatch {label} differs from the receipt")
    table = fb.req_to_token_pool.req_to_token
    packet_check = (os.environ.get("MIXEDQ_GPU_INPUT_PACKET") in ("1", "resident") and compact_ownership
                    and ownership_plan is not None and prompt_owners is None and prompt_suffix is None)
    if prompt_owners is not None:
        owners = prompt_owners
    elif private_device_validation or packet_check:
        owners = ownership_plan.owners
    elif ownership_plan is not None and os.environ.get("MIXEDQ_BIND_ONE_READ") == "1":
        cols = (fb.extend_seq_lens, fb.positions, fb.out_cache_loc, fb.req_pool_indices)
        n = fb.batch_size
        for col, size in zip(cols, (n, rows, rows, n), strict=True):
            if (col is None or col.shape != (size,) or col.device != device
                    or col.dtype not in (torch.int32, torch.int64)):
                raise ValueError("invalid decoder binding column")
        values = torch.cat(cols).tolist()
        if (values[:n] != lengths or tuple(values[n:n+rows]) != positions
                or tuple(values[n+rows:n+2*rows]) != writes):
            raise ValueError("ForwardBatch decoder columns differ from the receipt")
        owners = values[n+2*rows:]
    else:
        if fb.extend_seq_lens is None or fb.extend_seq_lens.tolist() != lengths:
            raise ValueError("ForwardBatch extend lengths differ from the real row counts")
        check(fb.positions, positions, "absolute positions")
        check(fb.out_cache_loc, writes, "write addresses")
        owners = fb.req_pool_indices.tolist()
    if (len(owners) != fb.batch_size or len(set(owners)) != len(owners)
            or min(owners) < 0 or max(owners) >= table.shape[0] or table.device != device):
        raise ValueError("invalid request rows in the SGLang request-to-token pool")
    # Validate physical ownership before writes. Host receipt validity alone cannot
    # prove this: a stale receipt can be internally consistent after pool reuse.
    if compact_ownership and not (ownership_plan is not None and prompt_owners is None and prompt_suffix is None):
        raise ValueError("compact ownership requires private decoder device validation")
    ownership = None
    if bind_clock is not None:
        bind_clock.mark("bind_host_checks")
    if prompt_owners is not None:
        matches = _check_prompt_device_ownership(fb, lengths, positions, writes, owners, table)
    elif ownership_plan is None:
        owner_rows, positions, addresses = [], [], []
        for (req, group_positions), slots in zip(groups, reads, strict=True):
            if max(group_positions) >= table.shape[1]:
                raise ValueError("absolute position outside request-to-token table")
            owner_rows.extend([owners[req]] * len(group_positions))
            positions.extend(group_positions)
            addresses.extend(slots)
        matches = torch.equal(table[owner_rows, positions],
                              torch.tensor(addresses, dtype=table.dtype, device=device))
    else:
        if device_prefix_cache is not None:
            ownership = device_prefix_cache.prepare(ownership_plan, owners, table)
        elif compact_ownership:
            from .mixedq_compact_ownership import CompactReadOwnership

            checked_groups = (_private_ownership_groups(ownership_plan.groups)
                              if private_device_validation else ownership_plan.groups)
            ownership = CompactReadOwnership(ownership_plan, owners, table, checked_groups)
        else:
            ownership = PreparedReadOwnership(ownership_plan, owners, table, deduplicate=private_device_validation)
        if bind_clock is not None:
            bind_clock.mark("ownership_operands")
        if packet_check and getattr(fb, "_mixedq_input_packet", None) is not None:
            from .mixedq_gpu_inputs import matches as packet_matches

            if fb._mixedq_packet_layout is not ownership_plan:
                raise ValueError("input packet does not belong to this decoder layout")
            matches = packet_matches(fb, ownership, table)
        elif private_device_validation or packet_check:
            matches = _check_private_device_columns(fb, lengths, positions, writes, owners, table, ownership,
                                                     bind_clock=bind_clock)
        else:
            matches = ownership.matches(table)
            if bind_clock is not None:
                bind_clock.mark("ownership_check_and_sync")
    if not matches:
        raise ValueError("receipt does not match SGLang request-to-token ownership")
    result = PreparedMixedQ()
    result.device, result.rows, result.pool = device, rows, pool
    result.backend = backend
    result.read_ownership = ownership
    result.fused_read_ownership = private_device_validation
    result.hq, result.hkv, result.dim = hq, hkv, dim
    result.scale = float(dim ** -0.5 if scale is None else scale)
    def perm(order):
        if order is None and private_bounds_checked:
            return None
        if order == tuple(range(rows)):
            return None
        return torch.tensor(order, dtype=torch.long, device=device)
    result.to_groups = perm(pack)
    result.to_request = perm(restore)
    if prompt_suffix is None:
        if bind_clock is not None:
            bind_clock.mark("adapter_fields")
        result.op = GroupedAttention(qlens, reads, device).prepare(
            backend, hq, hkv, dim, torch.bfloat16, scale=result.scale,
            read_indices=ownership.slots if ownership is not None else None, fa2_clock=bind_clock)
    else:
        offset, prompt_backend = prompt_suffix
        decoder_rows = sum(qlens[:offset])
        decoder = GroupedAttention(qlens[:offset], reads[:offset], device).prepare(
            backend, hq, hkv, dim, torch.bfloat16, scale=result.scale)
        prompt = GroupedAttention(qlens[offset:], reads[offset:], device).prepare(
            prompt_backend, hq, hkv, dim, torch.bfloat16, scale=result.scale)

        def run_mixed(q, k, v):
            return torch.cat((decoder(q[:decoder_rows], k, v), prompt(q[decoder_rows:], k, v)), dim=0)

        result.op = run_mixed
    fb.bdlm_mixedq = result
    try:
        fb.validate_bdlm_mixedq()
    except Exception:
        fb.bdlm_mixedq = None
        raise
    if bind_clock is not None:
        bind_clock.mark("validate_batch")
    return result


def _device_columns_match(fields, expected, device):
    import torch

    if any(not isinstance(field, torch.Tensor) or field.shape != (len(values),)
           or field.dtype not in (torch.int32, torch.int64) or field.device != device
           for field, values in zip(fields, expected, strict=True)):
        raise ValueError("invalid ForwardBatch device column in the ownership check")
    wanted = torch.tensor([value for values in expected for value in values], dtype=torch.int64, device=device)
    return torch.cat(fields).eq(wanted).all()


def _check_private_device_columns(fb, lengths, positions, writes, owners, table, ownership, *, bind_clock=None):
    """Check the actual device batch and the live slots in one synchronized decision."""
    match = _device_columns_match((fb.extend_seq_lens, fb.positions, fb.out_cache_loc, fb.req_pool_indices),
                                  (lengths, positions, writes, owners), table.device)
    flag = match & ownership.live_matches(table)
    if bind_clock is not None:
        bind_clock.mark("ownership_submit")
    result = bool(flag.item())
    if bind_clock is not None:
        bind_clock.mark("ownership_readback")
    return result


def _check_prompt_device_ownership(fb, lengths, positions, writes, owners, table):
    import torch

    if max(lengths) > table.shape[1]:
        raise ValueError("absolute prompt position outside request-to-token table")
    match = _device_columns_match(
        (fb.extend_seq_lens, fb.seq_lens, fb.positions, fb.out_cache_loc, fb.req_pool_indices),
        (lengths, lengths, positions, writes, owners), table.device)
    # Index with expected rows and positions even if device columns are corrupted.
    rows = [owner for owner, length in zip(owners, lengths, strict=True) for _ in range(length)]
    owner_rows, absolute_positions = torch.tensor((rows, positions), dtype=torch.long, device=table.device)
    match = match & table[owner_rows, absolute_positions].eq(fb.out_cache_loc).all()
    return bool(match.item())


def _private_ownership_groups(groups):
    """Cover each (request, position, slot) once, preserving the separate attention maps."""
    maximal = []
    for group in groups:
        if maximal and maximal[-1].request_index == group.request_index:
            head = maximal[-1]
            n = head.read.kv_len
            if (head.kind != "head" or group.kind != "tail" or head.read.positions != group.read.positions[:n]
                    or head.read.slots != group.read.slots[:n]):
                raise ValueError("private head and tail must share the same physical read prefix")
            maximal[-1] = group
        else:
            if maximal and maximal[-1].request_index >= group.request_index:
                raise ValueError("private ownership groups must be in request order")
            maximal.append(group)
    return maximal


class PreparedReadOwnership:
    """GPU operands for two independent checks against the live request table."""

    representation = "expanded"

    def __init__(self, plan, owners, table, *, deduplicate=False):
        import torch

        self.plan, self.owners = plan, tuple(owners)
        self.shape = table.shape
        rows, positions, slots = [], [], []
        groups = _private_ownership_groups(plan.groups) if deduplicate else plan.groups
        for group in groups:
            if group.read.positions[-1] >= table.shape[1]:
                raise ValueError("absolute position outside request-to-token table")
            rows.extend([self.owners[group.request_index]] * group.read.kv_len)
            positions.extend(group.read.positions)
            slots.extend(group.read.slots)
        self._indices = torch.tensor((rows, positions), dtype=torch.long, device=table.device)
        self._checked_slots = table.new_tensor(slots)
        if len(groups) == len(plan.groups):
            self.slots = self._checked_slots
        else:
            self.slots = table.new_tensor([slot for group in plan.groups for slot in group.read.slots])

    def live_matches(self, table):
        return table[self._indices[0], self._indices[1]].eq(self._checked_slots).all()

    @property
    def checked_rows(self):
        return self._checked_slots.numel()

    def matches(self, table):
        import torch

        return (table.shape == self.shape and table.device == self.slots.device
                and table.dtype == self.slots.dtype
                and torch.equal(table[self._indices[0], self._indices[1]], self._checked_slots))


class PreparedMixedQ:
    def run_triton_layer(self, q, k, v, layer, forward_batch, save_kv_cache):
        import torch

        if (forward_batch.bdlm_mixedq is not self or forward_batch.token_to_kv_pool is not self.pool
                or not save_kv_cache or k is None or v is None):
            raise ValueError("requires the bound pool and explicit current K/V for write-before-read")
        geometry = (layer.tp_q_head_num, layer.tp_k_head_num, layer.tp_v_head_num,
                    layer.qk_head_dim, layer.v_head_dim)
        if (geometry != (self.hq, self.hkv, self.hkv, self.dim, self.dim)
                or layer.scaling != self.scale or layer.is_cross_attention
                or layer.logit_cap or layer.sliding_window_size != -1
                or layer.pos_encoding_mode != "NONE" or layer.use_irope
                or layer.xai_temperature_len != -1):
            raise ValueError("layer requires attention semantics not represented by this plan")
        for t, heads in ((q, self.hq), (k, self.hkv), (v, self.hkv)):
            if (t.device != self.device or t.dtype != torch.bfloat16 or
                    tuple(t.shape) not in ((self.rows, heads * self.dim),
                                           (self.rows, heads, self.dim))):
                raise ValueError("real incoming Q/K/V geometry or dtype differs from plan")

        q3 = q.reshape(self.rows, self.hq, self.dim)
        timing = detailed_forward()
        with timing.device_interval("kv_write") if timing else nullcontext():
            self.pool.set_kv_buffer(layer, forward_batch.out_cache_loc,
                                    k.reshape(self.rows, self.hkv, self.dim),
                                    v.reshape(self.rows, self.hkv, self.dim))
        if self.to_groups is not None:
            with timing.device_interval("group_rows") if timing else nullcontext():
                q3 = q3.index_select(0, self.to_groups)
        keys, values = self.pool.get_kv_buffer(layer.layer_id)
        with timing.device_interval(f"attention.{self.backend}") if timing else nullcontext():
            out = self.op(q3, keys, values)
        if self.to_request is not None:
            with timing.device_interval("request_rows") if timing else nullcontext():
                out = out.index_select(0, self.to_request)
        return out.reshape_as(q)
