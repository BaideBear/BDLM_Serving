"""Build the decoder ForwardBatch columns from one compact upload and the live KV table."""
import torch
import triton
import triton.language as tl
from os import environ


@triton.jit
def _expand(src, table, wide, narrow, rows, n, stride0, stride1, owners_max, width,
            tags, tokens, hits, carry: tl.constexpr, diagnostic: tl.constexpr, tile: tl.constexpr):
    req = tl.program_id(0)
    i = tl.arange(0, tile)
    hdr = src + 2 * rows
    owner = tl.load(hdr + req)
    end = tl.load(hdr + n + req)
    start = tl.load(hdr + 2*n + req)
    stop = tl.load(hdr + 2*n + req + 1)
    at = start + i
    pos = tl.load(src + rows + at, at < stop, other=0)
    token = tl.load(src + at, at < stop, other=0)
    ok = (at < stop) & (pos >= 0) & (pos < width) & (owner >= 0) & (owner < owners_max)
    if carry:
        generation = tl.load(src + 3*rows + 3*n + 1 + req)
        idx = owner.to(tl.int64)*64 + pos % 64
        key = generation.to(tl.int64)*width + pos
        hit = tl.load(tags+idx, ok, other=-1) == key
        token = tl.where(hit & ok, tl.load(tokens+idx, hit & ok, other=0), token)
        if diagnostic:
            tl.store(hits+req, tl.sum((hit & ok).to(tl.int32), 0))
    slot = tl.load(table + owner.to(tl.int64)*stride0 + pos.to(tl.int64)*stride1, ok, other=0)
    tl.store(wide + at, token, at < stop)
    tl.store(wide + rows + at, pos, at < stop)
    tl.store(wide + 2*rows + at, slot, at < stop)
    tl.store(wide + 3*rows + req, owner)
    tl.store(wide + 3*rows + n + req, end)
    tl.store(narrow + req, stop-start)
    tl.store(narrow + n + req, end-(stop-start))
    tl.store(narrow + 2*n + req, start)
    if req == 0:
        tl.store(narrow + 3*n, rows)


@triton.jit
def _validate(src, ids, pos, slots, owners, ends, lengths, prefixes, offsets, flags,
              rows, n, tile: tl.constexpr):
    r = tl.program_id(0)
    hdr = 2*rows
    ptr = hdr + 2*n
    start, stop = tl.load(src+ptr+r), tl.load(src+ptr+r+1)
    idx = start + tl.arange(0, tile)
    live = idx < stop
    expected = src+ptr+n+1
    bad = ((tl.load(ids+idx, live, 0) != tl.load(src+idx, live, 0)) |
           (tl.load(pos+idx, live, 0) != tl.load(src+rows+idx, live, 0)) |
           (tl.load(slots+idx, live, 0) != tl.load(expected+idx, live, 0)))
    end = tl.load(src+hdr+n+r)
    ok = ((tl.load(owners+r) == tl.load(src+hdr+r)) & (tl.load(ends+r) == end) &
          (tl.load(lengths+r) == stop-start) & (tl.load(prefixes+r) == end-(stop-start)) &
          (tl.load(offsets+r) == start) & (tl.sum(bad.to(tl.int32), 0) == 0))
    tl.store(flags+r, ok)


def matches(fb, ownership, table):
    src = fb._mixedq_input_packet
    rows, n = fb.extend_num_tokens, fb.batch_size
    cols = (fb.input_ids, fb.positions, fb.out_cache_loc, fb.req_pool_indices, fb.seq_lens,
            fb.extend_seq_lens, fb.extend_prefix_lens, fb.extend_start_loc)
    for i, col in enumerate(cols):
        if (col.shape != (rows if i < 3 else n,) or col.device != table.device or not col.is_contiguous()
                or col.dtype != (torch.int64 if i < 5 else torch.int32)):
            raise ValueError("invalid packed decoder column")
    flags = torch.empty(n, device=table.device, dtype=torch.bool)
    _validate[(n,)](src, *cols, flags, rows, n, 64)
    return bool((flags.all() & ownership.live_matches(table)).item())


def columns(layout, table, *, pinned=False, keep_reference=False, carry=None, generations=()):
    n, rows = len(layout.requests), layout.flat_size
    ptr = layout.request_qo_indptr
    if not n or max(r.actual_q for r in layout.requests) > 64:
        raise ValueError("expected a nonempty private LLaDA decoder wave with <=64 Q per request")
    host = torch.tensor((*layout.input_ids, *layout.positions, *layout.owners, *layout.sequence_ends, *ptr,
                         *(layout.write_slots if keep_reference else ()), *generations),
                        dtype=torch.int32, device="cpu", pin_memory=pinned)
    src = host.to(table.device, non_blocking=True)
    wide = torch.empty(3*rows+2*n, device=table.device, dtype=torch.int64)
    narrow = torch.empty(3*n+1, device=table.device, dtype=torch.int32)
    diagnostic = carry is not None and environ.get("MIXEDQ_CARRY_HITS") == "1"
    hits = narrow.new_empty(n) if diagnostic else src
    _expand[(n,)](src, table, wide, narrow, rows, n, *table.stride(), *table.shape,
                   *(carry if carry else (src, src)), hits, carry is not None, diagnostic, 64)
    if diagnostic:
        print(f"MIXEDQ_CARRY {hits.sum().item()} {rows}", flush=True)
    return (*wide.split((rows, rows, rows, n, n)), *narrow.split((n, n, n, 1)), src if keep_reference else None)


@triton.jit
def _settle(draft, conf, indices, ptr, ids, positions, owners, generations, tags, tokens, out,
            mask, width, tile: tl.constexpr):
    r = tl.program_id(0)
    lane = tl.arange(0, tile)
    start, end = tl.load(ptr+r), tl.load(ptr+r+1)
    t = start + lane
    live = t < end
    row = tl.load(indices+t, live, 0)
    pos = tl.load(positions+row, live, 0)
    old = tl.load(ids+row, live, 0)
    prob = tl.load(conf+t, live, -float("inf"))
    mid = live & (old == mask)
    first = tl.min(tl.where(mid, lane, 64), 0)
    first_block = tl.sum(tl.where(lane == first, pos // 32, 0), 0)
    group = mid & (pos // 32 == first_block)
    best = tl.max(tl.where(group, prob, -float("inf")), 0)
    weak = tl.min(tl.where(group & (prob == best), lane, 64), 0)
    change = (mid & ((prob > 0.85) | ((lane == weak) & (best <= 0.85)))) | (~mid & (prob > 0.50))
    new = tl.where(change, tl.load(draft+t, live, 0), old).to(tl.int32)
    idx = tl.load(owners+r)*64 + pos % 64
    tl.store(tokens+idx, new, live)
    tl.store(tags+idx, tl.load(generations+r).to(tl.int64)*width + pos, live)
    tl.store(out+t, new*2 + (prob >= 0.50).to(tl.int32), live)


def settle(drafts, conf, calls, indices, context, *, shared=None):
    from itertools import accumulate
    from .mixedq_llada_v1 import _HostScores, _WaveEdits
    (ids, positions, owners, generations, tags, tokens, width, mask) = context
    if shared:
        sm, ptr, _ = shared
        offsets = sm.offsets
    else:
        offsets = [0, *accumulate(len(c.sampled) for c in calls)]
        ptr = indices.new_tensor(offsets)
    out = drafts.new_empty(drafts.numel(), dtype=torch.int32)
    _settle[(len(calls),)](drafts, conf, indices, ptr, ids, positions, owners, generations,
                           tags, tokens, out, mask, width, 64)
    packed = out.cpu().tolist()
    result = []
    for i, c in enumerate(calls):
        start, end = offsets[i], offsets[i+1]
        if end > start:
            values = packed[start:end]
            if shared:
                olds = list(sm.old_ids[i])
            else:
                mapping = dict(zip(c.rows, c.inputs, strict=True))
                olds = [mapping[p] for p in c.sampled]
            edits = {p: v >> 1 for p, old, v in zip(c.sampled, olds, values) if old != v >> 1}
            # The paid path only reads confidence for the >=.50 spawn gate.
            result.append(_WaveEdits(_HostScores([], [v & 1 for v in values]), olds, edits, mask))
        else:
            result.append(None)
    return result
