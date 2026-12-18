"""Batch the native SDAR decoder's CUDA metadata upload in an isolated replay."""

from __future__ import annotations

from contextlib import contextmanager
from inspect import getsource
from textwrap import dedent


_ORIGINAL_UPLOAD = '''    def tensor(values, *, device=batch.device):
        return torch.tensor(values, dtype=torch.int64, device=device)

    input_ids = tensor(tokens)
    req_pool_indices = tensor(rows)
    out_cache_loc = tensor(payload._slots)
    seq_lens_cpu = tensor(payload._ends, device="cpu")
    seq_lens = seq_lens_cpu.to(batch.device, non_blocking=True)'''

_PACKED_UPLOAD = '''    columns = (tokens, rows, payload._slots, payload._ends, payload.positions, payload._starts)
    sizes = tuple(map(len, columns))
    pinned = torch.tensor(tuple(entry for column in columns for entry in column), dtype=torch.int64,
                          device="cpu", pin_memory=True)
    transferred = pinned.to(batch.device, non_blocking=True)
    input_ids, req_pool_indices, out_cache_loc, seq_lens, positions, starts = transferred.split(sizes)
    seq_lens_cpu = torch.tensor(payload._ends, dtype=torch.int64, device="cpu")
    payload._packed_positions = positions
    payload._packed_starts = starts.to(torch.int32)'''


class PackedDecoderUpload:
    """Scope one coalesced, stream-ordered metadata upload to a served window."""

    def __init__(self):
        from bdlm_serving.runtime import mixedq_transport

        self.module = mixedq_transport
        self.original = mixedq_transport.prepare_schedule_batch
        self.positions = mixedq_transport.MixedQTransport.set_positions
        self.submitted = self.consumed = 0
        source = dedent(getsource(self.original))
        if source.count(_ORIGINAL_UPLOAD) != 1:
            raise RuntimeError("unexpected SDAR transport implementation")
        namespace = {}
        exec(compile("from __future__ import annotations\n" + source.replace(_ORIGINAL_UPLOAD, _PACKED_UPLOAD),
                     "<sdar-packed-native-transport>", "exec"), self.original.__globals__, namespace)
        self.packed = namespace[self.original.__name__]

    @contextmanager
    def scope(self, enabled):
        self.submitted = self.consumed = 0
        if not enabled:
            yield
            return
        target = self.module.MixedQTransport

        def prepare(*args, **kwargs):
            payload = self.packed(*args, **kwargs)
            self.submitted += 1
            return payload

        def bind_positions(payload, forward):
            forward.positions = payload._packed_positions
            forward.extend_start_loc = payload._packed_starts
            self.consumed += 1

        if self.module.prepare_schedule_batch is not self.original or target.set_positions is not self.positions:
            raise RuntimeError("SDAR decoder transport changed before entering the replay window")
        self.module.prepare_schedule_batch = prepare
        target.set_positions = bind_positions
        try:
            yield
        finally:
            self.module.prepare_schedule_batch = self.original
            target.set_positions = self.positions
