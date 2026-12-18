"""Vocabulary-parallel greedy sampling without gathering the full logit matrix.

Mixed-Q only needs the argmax token and its softmax confidence for explicitly
sampled rows.  A tensor-parallel LM head already owns one vocabulary shard on
each rank, so gathering ``[rows, vocab]`` only to reduce it back to ``[rows]``
wastes both communication bandwidth and temporary memory.  This module keeps
the projection local and reduces the small per-row statistics instead.

The implementation follows the SGLang vocabulary-shard layout, including
padding and separately sharded added vocabulary, and uses the active tensor
parallel group.  It therefore works unchanged for TP2, TP4, and larger groups.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SampledTokenScores:
    """Device-resident top-1 token and probability for sampled decoder rows."""

    token_ids: torch.Tensor
    confidence: torch.Tensor
    finite_flag: torch.Tensor
    vocab_size: int

    @property
    def num_rows(self):
        return self.token_ids.numel()

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("SampledTokenScores only supports row slices")
        return SampledTokenScores(
            self.token_ids[key],
            self.confidence[key],
            self.finite_flag,
            self.vocab_size,
        )


def shard_token_segments(lm_head):
    """Return ``(local_start, local_end, global_start)`` for valid vocab columns."""
    indices = getattr(lm_head, "shard_indices", None)
    local_vocab = getattr(lm_head, "num_embeddings_per_partition", None)
    if indices is None or local_vocab is None:
        raise ValueError("LM head does not expose vocabulary-parallel shard indices")
    if indices.num_elements_padded != local_vocab:
        raise ValueError(
            f"LM-head shard width {local_vocab} disagrees with "
            f"{indices.num_elements_padded} indexed columns"
        )
    segments = []
    if indices.num_org_elements:
        segments.append(
            (0, indices.num_org_elements, indices.org_vocab_start_index)
        )
    if indices.num_added_elements:
        start = indices.num_org_elements_padded
        segments.append(
            (
                start,
                start + indices.num_added_elements,
                indices.added_vocab_start_index,
            )
        )
    if not segments:
        raise ValueError("LM-head shard has no valid vocabulary columns")
    for start, end, _ in segments:
        if not 0 <= start < end <= local_vocab:
            raise ValueError("invalid LM-head shard segment")
    return tuple(segments)


def _local_logits(hidden_states, lm_head, processor):
    """Run the same unquantized LM-head projection as SGLang, before all-gather."""
    if (
        hasattr(lm_head, "set_lora")
        or hasattr(lm_head, "apply_lora")
        or not hasattr(lm_head, "weight")
    ):
        return None
    weight = lm_head.weight
    if getattr(processor, "use_fp32_lm_head", False):
        logits = torch.matmul(
            hidden_states.to(torch.float32), weight.to(torch.float32).T
        )
    else:
        logits = torch.matmul(hidden_states.to(weight.dtype), weight.T)
    scale = getattr(processor, "logit_scale", None)
    if scale is not None:
        logits.mul_(scale)
    softcap = getattr(processor, "final_logit_softcapping", None)
    if softcap:
        # SGLang converts the gathered logits to FP32 before applying softcap.
        # Keep the same ordering here while each rank still owns only its shard.
        logits = logits.to(torch.float32)
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def _local_statistics(logits, segments, *, softmax_dtype=None, chunk_rows=128):
    """Compute per-row local max, top-1 id, and max-scaled exponential sum."""
    rows = logits.shape[0]
    device = logits.device
    dtype = softmax_dtype or torch.float32
    inf = float("inf")
    local_max = torch.full((rows,), -inf, device=device, dtype=dtype)
    local_sum = torch.zeros((rows,), device=device, dtype=dtype)
    local_id = torch.full(
        (rows,),
        torch.iinfo(torch.int64).max,
        device=device,
        dtype=torch.int64,
    )
    max_id = torch.iinfo(torch.int64).max
    finite = torch.tensor(True, device=device, dtype=torch.bool)
    for row_start in range(0, rows, chunk_rows):
        row_end = min(rows, row_start + chunk_rows)
        block = logits[row_start:row_end]
        count = row_end - row_start
        best_max = torch.full((count,), -inf, device=device, dtype=dtype)
        best_sum = torch.zeros((count,), device=device, dtype=dtype)
        best_id = torch.full(
            (count,), max_id, device=device, dtype=torch.int64
        )
        first = True
        for start, end, global_start in segments:
            values = block[:, start:end].to(dtype)
            low, high = torch.aminmax(values)
            finite = finite & torch.isfinite(torch.stack((low, high))).all()
            segment_max, segment_argmax = values.max(dim=-1)
            segment_sum = torch.exp(values - segment_max.unsqueeze(-1)).sum(-1)
            segment_id = segment_argmax.to(torch.int64) + global_start
            if first:
                best_max, best_sum, best_id = (
                    segment_max,
                    segment_sum,
                    segment_id,
                )
                first = False
                continue
            new_max = torch.maximum(best_max, segment_max)
            best_sum = (
                best_sum * torch.exp(best_max - new_max)
                + segment_sum * torch.exp(segment_max - new_max)
            )
            replace = segment_max > best_max
            tie = segment_max == best_max
            best_id = torch.where(
                replace,
                segment_id,
                torch.where(
                    tie,
                    torch.minimum(best_id, segment_id),
                    best_id,
                ),
            )
            best_max = new_max
        local_max[row_start:row_end] = best_max
        local_sum[row_start:row_end] = best_sum
        local_id[row_start:row_end] = best_id
    return local_max, local_sum, local_id, finite


def _merge_sharded_statistics(stats, dtype):
    """Merge ``(world, rows, 3)`` packed shard statistics on every rank."""
    world, rows, _ = stats.shape
    device = stats.device
    values = stats.view(torch.float32).reshape(world, rows, 6)
    local_max = values[..., 0]
    local_sum = values[..., 1]
    finite = values[..., 2] >= 0.5
    token_ids = stats[..., 2]

    global_finite = finite.all()
    safe_max = torch.where(
        finite,
        local_max,
        torch.full_like(local_max, float("-inf")),
    )
    global_max = safe_max.amax(dim=0)
    scaled_sum = torch.where(
        finite,
        local_sum * torch.exp(local_max - global_max),
        torch.zeros_like(local_sum),
    )
    global_sum = scaled_sum.sum(dim=0)
    max_id = torch.iinfo(torch.int64).max
    candidate = torch.where(
        finite & (local_max == global_max),
        token_ids,
        torch.full_like(token_ids, max_id),
    )
    global_id = candidate.amin(dim=0)
    return global_id, torch.reciprocal(global_sum).to(dtype), global_finite


def distributed_top1_confidence(
    logits,
    segments,
    group,
    *,
    hidden_finite=None,
    softmax_dtype=None,
    chunk_rows=128,
):
    """Reduce a vocabulary-sharded logit matrix to top-1 ids and softmax confidence."""
    rows = logits.shape[0]
    dtype = softmax_dtype or torch.float32
    device = logits.device
    local_max, local_sum, local_id, finite = _local_statistics(
        logits,
        segments,
        softmax_dtype=dtype,
        chunk_rows=chunk_rows,
    )
    if hidden_finite is not None:
        finite = finite & hidden_finite
    if rows == 0:
        return (
            torch.empty((0,), device=device, dtype=torch.int64),
            torch.empty((0,), device=device, dtype=dtype),
            finite,
        )

    if group.world_size == 1:
        global_max = local_max
        global_id = local_id
        global_sum = local_sum
        global_finite = finite
    else:
        # Pack (max, sum, finite) into two int64 words and append the token id.
        # One all-gather avoids three separate NCCL collective launches and
        # scales uniformly to TP2/TP4/larger groups.
        local_values = torch.stack(
            (
                local_max,
                local_sum,
                finite.to(dtype).expand(rows),
                torch.zeros((rows,), device=device, dtype=dtype),
            ),
            dim=1,
        )
        packed_float = local_values.contiguous().view(torch.int64)
        packed = torch.cat(
            (packed_float, local_id.unsqueeze(1).to(torch.int64)), dim=1
        )
        device_group = getattr(group, "device_group", None)
        if device_group is None:
            raise RuntimeError("tensor parallel group has no torch distributed group")
        gathered = torch.empty(
            (group.world_size, rows, 3), device=device, dtype=torch.int64
        )
        torch.distributed.all_gather_into_tensor(
            gathered, packed, group=device_group
        )
        global_id, confidence, global_finite = _merge_sharded_statistics(
            gathered, dtype
        )
        return global_id, confidence, global_finite

    confidence = torch.reciprocal(global_sum)
    return global_id, confidence.to(dtype), global_finite


class DistributedLogitsProcessor(torch.nn.Module):
    """Drop-in Mixed-Q decoder processor that samples without gathering logits."""

    def __init__(self, base, *, group=None, chunk_rows=128):
        super().__init__()
        self.base = base
        self.group = group
        self.chunk_rows = chunk_rows

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def _parallel_group(self):
        if self.group is not None:
            return self.group
        from sglang.srt.distributed.parallel_state import get_tp_group

        return get_tp_group()

    def _fallback(self, *args):
        input_ids, hidden_states, lm_head, forward_batch, *extras = args
        layout = getattr(forward_batch, "bdlm_mixedq", None)
        sampled = (
            getattr(layout, "sampled_logit_rows", None)
            if layout is not None
            else None
        )
        if sampled is not None:
            def select_rows(_module, call_args):
                ids, hidden, head, batch, *rest = call_args
                if (
                    sampled.numel() > ids.numel()
                    or ids.numel() != hidden.shape[0]
                    or batch.extend_num_tokens != hidden.shape[0]
                ):
                    raise RuntimeError(
                        "invalid sampled decoder logit row selection"
                    )
                layout.decoder_hidden_extrema = torch.aminmax(hidden)
                return (
                    ids.index_select(0, sampled),
                    hidden.index_select(0, sampled),
                    head,
                    batch,
                    *rest,
                )

            handle = self.base.register_forward_pre_hook(select_rows)
            try:
                return self.base(*args)
            finally:
                handle.remove()
        if extras:
            return self.base(
                input_ids,
                hidden_states,
                lm_head,
                forward_batch,
                extras[0],
            )
        return self.base(input_ids, hidden_states, lm_head, forward_batch)

    def forward(
        self,
        input_ids,
        hidden_states,
        lm_head,
        forward_batch,
        aux_hidden_states=None,
    ):
        layout = getattr(forward_batch, "bdlm_mixedq", None)
        sampled = (
            getattr(layout, "sampled_logit_rows", None)
            if layout is not None
            else None
        )
        args = (
            (input_ids, hidden_states, lm_head, forward_batch, aux_hidden_states)
            if aux_hidden_states is not None
            else (input_ids, hidden_states, lm_head, forward_batch)
        )
        if sampled is None:
            return self._fallback(*args)
        if (
            not getattr(self.base, "return_full_logits", False)
            or not getattr(self.base, "do_tensor_parallel_all_gather", False)
            or getattr(self.base, "use_attn_tp_group", False)
            or getattr(self.base, "do_tensor_parallel_all_gather_dp_attn", False)
            or getattr(forward_batch, "next_token_logits_buffer", None) is not None
            or not forward_batch.forward_mode.is_dllm_extend()
            or getattr(layout, "decoder_logit_rows", None) is not None
        ):
            return self._fallback(*args)
        if not (
            0 < sampled.numel() <= hidden_states.shape[0] == input_ids.numel()
        ):
            raise RuntimeError("invalid private sampled decoder logit selection")
        if sampled.device != hidden_states.device:
            raise RuntimeError("sampled decoder rows are on a different device")

        group = self._parallel_group()
        if (
            group.world_size <= 1
            or getattr(lm_head, "tp_size", group.world_size) != group.world_size
        ):
            return self._fallback(*args)

        selected_hidden = hidden_states.index_select(0, sampled)
        local_logits = _local_logits(selected_hidden, lm_head, self.base)
        if local_logits is None:
            return self._fallback(*args)
        segments = shard_token_segments(lm_head)
        vocab_size = int(self.base.config.vocab_size)
        if any(
            end > local_logits.shape[-1]
            or global_start + end - start > vocab_size
            for start, end, global_start in segments
        ):
            raise RuntimeError("LM-head logits are narrower than their shard indices")

        # Preserve the old path's check over every paid hidden row, including
        # rows that do not receive an LM-head projection.
        hidden_extrema = torch.aminmax(hidden_states)
        layout.decoder_hidden_extrema = hidden_extrema
        hidden_finite = torch.isfinite(torch.stack(hidden_extrema)).all()
        token_ids, confidence, finite = distributed_top1_confidence(
            local_logits,
            segments,
            group,
            hidden_finite=hidden_finite,
            softmax_dtype=torch.float32,
            chunk_rows=self.chunk_rows,
        )

        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        scores = SampledTokenScores(
            token_ids=token_ids,
            confidence=confidence,
            finite_flag=finite,
            vocab_size=vocab_size,
        )
        output = LogitsProcessorOutput(
            next_token_logits=None,
            full_logits=None,
        )
        output.bdlm_token_scores = scores
        return output


def distributed_tp_enabled(runner):
    """Whether the runner's model forward has a real multi-rank TP group."""
    return int(getattr(runner, "tp_size", 1)) > 1
