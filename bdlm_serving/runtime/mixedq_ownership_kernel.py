import triton
import triton.language as tl


@triton.jit
def clear_retired_rows(table, fields, stride_row, stride_col, tile: tl.constexpr):
    row, chunk = tl.program_id(1), tl.program_id(0)
    owner = tl.load(fields + 2 * row)
    length = tl.load(fields + 2 * row + 1)
    col = chunk * tile + tl.arange(0, tile)
    tl.store(table + owner.to(tl.int64) * stride_row + col * stride_col, 0, col < length)


@triton.jit
def stage_prefix_slots(mirror, operands, width, copy_base, values_base, tile: tl.constexpr):
    chunk, group = tl.program_id(0), tl.program_id(1)
    copy = operands + copy_base + 4 * group
    owner, start, size, source = tl.load(copy), tl.load(copy + 1), tl.load(copy + 2), tl.load(copy + 3)
    i = chunk * tile + tl.arange(0, tile)
    value = tl.load(operands + values_base + source + i, i < size, other=0)
    tl.store(mirror + owner.to(tl.int64) * width + start + i, value, i < size)


@triton.jit
def assemble_prefix_slots(mirror, operands, out, width, source_base, values_base, tile: tl.constexpr):
    chunk, group = tl.program_id(0), tl.program_id(1)
    header = operands + group * 5
    owner, out_start, size = tl.load(header), tl.load(header + 1), tl.load(header + 2)
    src = operands + source_base + group * 2
    prefix_len, suffix_start = tl.load(src), tl.load(src + 1)
    i = chunk * tile + tl.arange(0, tile)
    prefix = tl.load(mirror + owner.to(tl.int64) * width + i, (i < size) & (i < prefix_len), other=0)
    suffix = tl.load(operands + values_base + suffix_start + i - prefix_len,
                     (i < size) & (i >= prefix_len), other=0)
    tl.store(out + out_start + i, tl.where(i < prefix_len, prefix, suffix), i < size)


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
