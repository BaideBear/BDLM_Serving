import triton
import triton.language as tl


@triton.jit
def check_ownership(table, slots, fields, flags, sparse_base, tiles, stride_row, stride_col, tile: tl.constexpr):
    chunk, group = tl.program_id(0), tl.program_id(1)
    header = fields + group * 5
    owner = tl.load(header)
    offset = tl.load(header + 1)
    size = tl.load(header + 2)
    dense = tl.load(header + 3)
    sparse = tl.load(header + 4)
    i = chunk * tile + tl.arange(0, tile)
    valid = i < size
    p = tl.load(fields + sparse_base + sparse + i - dense, valid & (i >= dense), other=0)
    p = tl.where(i < dense, i, p)
    current = tl.load(table + owner.to(tl.int64) * stride_row + p.to(tl.int64) * stride_col, valid, other=0)
    expected = tl.load(slots + offset + i, valid, other=0)
    mismatch = tl.sum((valid & (current != expected)).to(tl.int32), axis=0)
    tl.store(flags + group * tiles + chunk, mismatch == 0)
