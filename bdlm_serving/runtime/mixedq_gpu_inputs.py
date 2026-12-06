"""Build the decoder ForwardBatch columns from one compact upload and the live KV table."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expand(src, table, wide, narrow, rows, n, stride0, stride1, owners_max, width,
            tile: tl.constexpr):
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


def columns(layout, table, *, pinned=False, keep_reference=False):
    n, rows = len(layout.requests), layout.flat_size
    ptr = layout.request_qo_indptr
    if not n or max(r.actual_q for r in layout.requests) > 64:
        raise ValueError("expected a nonempty private LLaDA decoder wave with <=64 Q per request")
    host = torch.tensor((*layout.input_ids, *layout.positions, *layout.owners, *layout.sequence_ends, *ptr,
                         *(layout.write_slots if keep_reference else ())),
                        dtype=torch.int32, device="cpu", pin_memory=pinned)
    src = host.to(table.device, non_blocking=True)
    wide = torch.empty(3*rows+2*n, device=table.device, dtype=torch.int64)
    narrow = torch.empty(3*n+1, device=table.device, dtype=torch.int32)
    _expand[(n,)](src, table, wide, narrow, rows, n, *table.stride(), *table.shape, 64)
    return (*wide.split((rows, rows, rows, n, n)), *narrow.split((n, n, n, 1)), src if keep_reference else None)
