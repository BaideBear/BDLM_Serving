"""Page-size-one grouped attention. Input rows are already in attention-group order."""
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import accumulate

_fa2_workspace = ContextVar("mixedq_decoder_fa2_workspace", default=None)


class DecoderFA2Workspace:
    """One wrapper for a serial eager decoder; replan all metadata each wave."""

    def __init__(self, device):
        import torch
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        self.stream = torch.cuda.current_stream(device)
        buffer = torch.empty(128 << 20, dtype=torch.uint8, device=self.stream.device)
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(buffer, "NHD", backend="fa2")
        self.generation = 0
        self.claimed = False

    @contextmanager
    def wave(self):
        import torch

        if (_fa2_workspace.get() is not None
                or torch.cuda.current_stream(self.stream.device) != self.stream
                or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError("FA2 workspace requires its exclusive eager stream")
        token = _fa2_workspace.set(self)
        self.generation += 1
        self.claimed = False
        try:
            yield
            if not self.claimed:
                raise RuntimeError("FA2 workspace did not receive a decoder plan")
        finally:
            _fa2_workspace.reset(token)

    def claim(self):
        if _fa2_workspace.get() is not self or self.claimed:
            raise RuntimeError("expected one FA2 plan per decoder wave")
        self.claimed = True
        return self.wrapper, self.generation

    def check(self, generation):
        if _fa2_workspace.get() is not self or generation != self.generation:
            raise RuntimeError("cannot execute an expired FA2 plan")


class GroupedAttention:
    def __init__(self, qlens, reads, device):
        import torch

        if (not qlens or len(qlens) != len(reads) or
                any(n < 1 for n in qlens) or any(not r or min(r) < 0 for r in reads)):
            raise ValueError("expected nonempty query groups and readable token slots")
        self.device = torch.device(device)
        self.max_q, self.max_k = max(qlens), max(map(len, reads))
        self.qlens = tuple(qlens)
        self.reads = reads

    def _packed_triton_metadata(self):
        import torch

        qptr = (0, *accumulate(self.qlens))
        kptr = (0, *accumulate(map(len, self.reads)))
        zeros = (0,) * len(self.qlens)
        values = (*qptr, *kptr, *(slot for group in self.reads for slot in group), *zeros)
        return torch.tensor(values, dtype=torch.int32).to(
            self.device, non_blocking=True).split((len(qptr), len(kptr), kptr[-1], len(zeros)))

    def _prepare_triton_buckets(self, hq, hkv, dim, dtype, scale):
        import torch
        from sglang.srt.layers.attention.triton_ops.extend_attention import _get_block_sizes_for_extend_attention

        _, _, _, tile, _, _ = _get_block_sizes_for_extend_attention(dim, dim)
        bins = {}
        for i, q in enumerate(self.qlens):
            bins.setdefault((q + tile - 1) // tile, []).append(i)
        if len(bins) == 1:
            return self.prepare("sglang_triton", hq, hkv, dim, dtype, scale=scale)

        boundaries = (0, *accumulate(self.qlens))
        rows, calls, sizes = [], [], []
        for indices in bins.values():
            lengths = [self.qlens[i] for i in indices]
            subgroup = GroupedAttention(lengths, [self.reads[i] for i in indices], self.device)
            calls.append(subgroup.prepare("sglang_triton", hq, hkv, dim, dtype, scale=scale))
            sizes.append(sum(lengths))
            for i in indices:
                rows.extend(range(boundaries[i], boundaries[i+1]))
        gather = restore = None
        if rows != list(range(boundaries[-1])):
            inverse = [0] * len(rows)
            for target, original in enumerate(rows):
                inverse[original] = target
            gather = torch.tensor(rows, dtype=torch.long, device=self.device)
            restore = torch.tensor(inverse, dtype=torch.long, device=self.device)

        def run(q, k, v):
            packed = q if gather is None else q.index_select(0, gather)
            result = torch.cat([op(x, k, v) for op, x in zip(calls, packed.split(sizes))])
            return result if restore is None else result.index_select(0, restore)

        return run

    def prepare(self, backend, hq, hkv, dim, dtype, *, scale=None, read_indices=None,
                host_fa2_metadata=False, packed_triton_metadata=False, fa2_clock=None):
        """Prepare outside the timed attention call. No implicit backend substitution."""
        import torch

        def i32(values):
            return torch.tensor(values, device=self.device, dtype=torch.int32)

        def csr(pointer=i32):
            indptr = [0, *accumulate(map(len, self.reads))]
            indices = (i32([slot for group in self.reads for slot in group])
                       if read_indices is None else read_indices.to(torch.int32))
            if indices.device != self.device or indices.shape != (indptr[-1],):
                raise ValueError("prepared read indices differ in shape or device")
            return pointer(indptr), indices

        if backend == "sglang_triton_bucketed":
            return self._prepare_triton_buckets(hq, hkv, dim, dtype, scale)
        if backend in ("sglang_triton", "sglang_triton_compact"):
            from sglang.srt.layers.attention.triton_ops.extend_attention import extend_attention_fwd_unified

            if packed_triton_metadata:
                if backend != "sglang_triton" or read_indices is not None:
                    raise ValueError("packed Triton metadata expects standalone prompt slots")
                qptr, kptr, indices, zeros = self._packed_triton_metadata()
            else:
                qptr = i32([0, *accumulate(self.qlens)])
                kptr, indices = csr()
                zeros = torch.zeros(len(self.qlens), dtype=torch.int32, device=self.device)
            launch = {}
            if backend == "sglang_triton_compact":
                from sglang.srt.layers.attention.triton_ops.extend_attention import (
                    _get_block_sizes_for_extend_attention,
                )

                _, _, _, tile, _, _ = _get_block_sizes_for_extend_attention(dim, dim)
                counts = tuple((q + tile - 1) // tile for q in self.qlens)
                launch["q_tile_map"] = None
                if min(counts) != max(counts):
                    launch["q_tile_map"] = i32([value for i, count in enumerate(counts)
                                                for j in range(count) for value in (i, j)])

            def run(q, k, v):
                out = torch.empty_like(q)
                extend_attention_fwd_unified(q, out, k, v, qptr, kptr, indices, zeros,
                                             self.max_q, sm_scale=scale, is_causal=False, **launch)
                return out
        elif backend == "optimus_native_ragged_paged":
            from .mixedq_optimus import (
                OptimusK3Contract, OptimusK3Group, loaded_native_arm, native_page_block_ids,
            )

            page = 32
            groups = tuple(OptimusK3Group(n, len(r), native_page_block_ids(r, page))
                           for n, r in zip(self.qlens, self.reads))
            contract = OptimusK3Contract(groups=groups, block_size=page, num_heads=hq,
                                         num_kv_heads=hkv, head_dim=dim,
                                         dtype=str(dtype).removeprefix("torch."), sm_scale=scale)
            arm = loaded_native_arm(contract).prepare(self.device)

            def run(q, k, v):
                def page_view(t):
                    # SRT appends a dummy slot; only complete, addressable pages are exposed.
                    blocks = t.size(0) // page
                    return t[:blocks*page].view(blocks, page, hkv, dim)
                return arm.run(q.contiguous(), page_view(k), page_view(v))
        elif backend == "flashinfer_fa2":
            from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

            def host_i32(values):
                return torch.tensor(values, dtype=torch.int32, device="cpu")

            pointer = host_i32 if host_fa2_metadata else i32
            qptr = pointer([0, *accumulate(self.qlens)])
            kptr, indices = csr(pointer)
            ones = torch.ones(len(self.qlens), dtype=torch.int32, device=qptr.device)
            if fa2_clock is not None:
                fa2_clock.mark("fa2_metadata")
            reusable = _fa2_workspace.get()
            if reusable is None:
                ws = torch.empty(128 << 20, device=self.device, dtype=torch.uint8)
                wrapper = BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
            else:
                if qptr.is_cpu or kptr.is_cpu or indices.device != reusable.stream.device:
                    raise RuntimeError("workspace reuse requires device-side FA2 metadata and matching device")
                wrapper, generation = reusable.claim()
            if fa2_clock is not None:
                fa2_clock.mark("fa2_workspace")
            wrapper.plan(qptr, kptr, indices, ones, hq, hkv, dim, 1,
                         q_data_type=dtype, kv_data_type=dtype, causal=False, sm_scale=scale)
            if fa2_clock is not None:
                fa2_clock.mark("fa2_plan")

            def run(q, k, v):
                if reusable is not None:
                    reusable.check(generation)
                return wrapper.run(q, (k[:, None], v[:, None]))
        elif backend == "flashinfer_unified":
            from flashinfer.attention import BatchAttention

            qptr = i32([0, *accumulate(self.qlens)])
            kptr, indices = csr()
            lengths = i32([len(group) for group in self.reads])
            wrapper = BatchAttention("NHD", device=self.device)
            wrapper.plan(qptr, kptr, indices, lengths, hq, hkv, dim, dim,
                         1, causal=False, sm_scale=scale, q_data_type=dtype, kv_data_type=dtype)

            def run(q, k, v):
                return wrapper.run(q, (k[:, None], v[:, None]))[0]
        elif backend in ("sgl_fa3", "sgl_fa4"):
            from sgl_kernel.flash_attn import flash_attn_with_kvcache

            qptr = i32([0, *accumulate(self.qlens)])
            lengths = i32([len(group) for group in self.reads])
            # FA3 consumes just the index table, so it never builds the CSR copy.
            table = i32([list(r) + [0] * (self.max_k - len(r)) for r in self.reads])

            def run(q, k, v):
                return flash_attn_with_kvcache(
                    q, k[:, None], v[:, None], cu_seqlens_q=qptr, max_seqlen_q=self.max_q,
                    cache_seqlens=lengths, page_table=table, softmax_scale=scale,
                    causal=False, ver=3 if backend == "sgl_fa3" else 4)
        else:
            raise ValueError(f"unknown indexed attention backend: {backend}")
        return run
