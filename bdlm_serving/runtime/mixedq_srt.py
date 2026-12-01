"""Bind one validated LLaDA step to a patched, eager SGLang ForwardBatch."""
from .mixedq_backends import GroupedAttention


def bind(forward_batch, plan, backend, *, hq=16, hkv=4, dim=128, scale=None):
    """Validate the physical layout once, before the first model layer runs."""
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    fb = forward_batch
    if not hasattr(fb, "bdlm_mixedq") or fb.bdlm_mixedq is not None:
        raise ValueError("requires an unbound, patched ForwardBatch")
    if not isinstance(fb.attn_backend, TritonAttnBackend):
        raise ValueError("requires the direct TritonAttnBackend dispatch hook")
    pool = fb.token_to_kv_pool
    if (type(pool) is not MHATokenToKVPool or pool.page_size != 1 or
            pool.dtype != torch.bfloat16 or (pool.head_num, pool.head_dim) != (hkv, dim)):
        raise ValueError("requires the page-size-one BF16 MHA pool of the selected layer geometry")
    if hq < hkv or hq % hkv or fb.batch_size != len(plan.requests):
        raise ValueError("invalid GQA geometry or request count")
    rows = len(plan.flat_positions)
    device = fb.input_ids.device
    if device.type != "cuda" or fb.input_ids.shape != (rows,):
        raise ValueError("input_ids must contain exactly the real query rows on GPU")
    lengths = [r.actual_q for r in plan.requests]
    if (fb.extend_seq_lens is None or fb.extend_seq_lens.tolist() != lengths or
            fb.extend_num_tokens != rows):
        raise ValueError("ForwardBatch extend lengths differ from the real row counts")
    # Slot zero is SRT's dummy row. Reject all bad addresses before any write.
    reads = plan.group_read_slots
    for slots in reads:
        if min(slots) <= 0 or max(slots) > pool.size:
            raise ValueError("an attention group references a dummy or out-of-pool slot")
    def check(t, values, label):
        if (t is None or t.device != device or t.dtype not in (torch.int32, torch.int64)
                or t.shape != (rows,) or tuple(t.tolist()) != values):
            raise ValueError(f"ForwardBatch {label} differs from the receipt")
    check(fb.positions, plan.request_order_positions, "absolute positions")
    check(fb.out_cache_loc, plan.restore_request_order(plan.writes.slots), "write addresses")
    table = fb.req_to_token_pool.req_to_token
    owners = fb.req_pool_indices.tolist()
    if (len(owners) != fb.batch_size or len(set(owners)) != len(owners)
            or min(owners) < 0 or max(owners) >= table.shape[0] or table.device != device):
        raise ValueError("invalid request rows in the SGLang request-to-token pool")
    # Validate physical ownership before writes. Host receipt validity alone cannot
    # prove this: a stale receipt can be internally consistent after pool reuse.
    owner_rows, positions, addresses = [], [], []
    for group in plan.groups:
        if max(group.read.positions) >= table.shape[1]:
            raise ValueError("absolute position outside request-to-token table")
        owner_rows.extend([owners[group.request_index]] * group.read.kv_len)
        positions.extend(group.read.positions)
        addresses.extend(group.read.slots)
    if not torch.equal(table[owner_rows, positions],
                       torch.tensor(addresses, dtype=table.dtype, device=device)):
        raise ValueError("receipt does not match SGLang request-to-token ownership")
    result = PreparedMixedQ()
    result.device, result.rows, result.pool = device, rows, pool
    result.hq, result.hkv, result.dim = hq, hkv, dim
    result.scale = float(dim ** -0.5 if scale is None else scale)
    def perm(order):
        if order == tuple(range(rows)):
            return None
        return torch.tensor(order, dtype=torch.long, device=device)
    result.to_groups = perm(plan.flat_to_request_order)
    result.to_request = perm(plan.request_order_to_flat)
    result.op = GroupedAttention(plan.group_qlens, reads, device).prepare(
        backend, hq, hkv, dim, torch.bfloat16, scale=result.scale)
    fb.bdlm_mixedq = result
    try:
        fb.validate_bdlm_mixedq()
    except Exception:
        fb.bdlm_mixedq = None
        raise
    return result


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
        self.pool.set_kv_buffer(layer, forward_batch.out_cache_loc,
                                k.reshape(self.rows, self.hkv, self.dim),
                                v.reshape(self.rows, self.hkv, self.dim))
        if self.to_groups is not None:
            q3 = q3.index_select(0, self.to_groups)
        keys, values = self.pool.get_kv_buffer(layer.layer_id)
        out = self.op(q3, keys, values)
        if self.to_request is not None:
            out = out.index_select(0, self.to_request)
        return out.reshape_as(q)
