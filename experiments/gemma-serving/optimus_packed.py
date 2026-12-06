"""Packed-batch slicing helpers: never treat two requests as one HF sequence.

The native Optimus context provides flat ``input_ids``/``position_ids`` plus
``q_seqlens`` (and optionally ``q_start_loc``/``block_offsets``/
``history_lengths``).  This module turns that into one view per request.  A
model adapter must call the HF decoder once per view (or build a batched call
with explicit per-request masks); it must not pass ``[1, sum(Q)]`` as one HF
sequence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import torch


class PackedBatchError(ValueError):
    """The native packed layout is inconsistent or cross-request unsafe."""


@dataclass(frozen=True)
class PackedRequestView:
    index: int
    total: int
    q_start: int
    q_len: int
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    history_len: int
    block_table: torch.Tensor | None

    def slice_flat(self, tensor: torch.Tensor) -> torch.Tensor:
        """Slice a flat [sum(Q), ...] or [1, sum(Q), ...] tensor for this view."""
        if tensor is None:
            return None
        if not isinstance(tensor, torch.Tensor):
            return tensor
        if tensor.ndim >= 2 and tensor.shape[0] == 1 and tensor.shape[1] == self.total:
            return tensor[:, self.q_start:self.q_start + self.q_len]
        if tensor.ndim >= 1 and tensor.shape[0] == self.total:
            return tensor[self.q_start:self.q_start + self.q_len]
        return tensor


def _flat(value: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise PackedBatchError(f"{name} must be a tensor")
    if value.ndim == 2 and value.shape[0] == 1:
        return value[0]
    if value.ndim != 1:
        raise PackedBatchError(f"{name} must be flat or [1, N], got {tuple(value.shape)}")
    return value


def split_packed_batch(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    q_seqlens: Sequence[int] | torch.Tensor,
    *,
    q_start_loc: Sequence[int] | torch.Tensor | None = None,
    block_offsets: torch.Tensor | None = None,
    history_lengths: Sequence[int] | torch.Tensor | None = None,
) -> list[PackedRequestView]:
    """Return one absolute-position view per native request."""
    ids = _flat(input_ids, "input_ids")
    pos = _flat(position_ids, "position_ids")
    lengths = torch.as_tensor(q_seqlens, dtype=torch.long, device=ids.device)
    if lengths.ndim != 1 or lengths.numel() == 0:
        raise PackedBatchError("q_seqlens must be a nonempty 1-D vector")
    if int(lengths.sum()) != ids.numel() or pos.numel() != ids.numel():
        raise PackedBatchError(
            f"packed length mismatch: sum(q)={int(lengths.sum())}, "
            f"ids={ids.numel()}, positions={pos.numel()}"
        )
    if q_start_loc is None:
        starts = torch.cumsum(lengths, 0) - lengths
    else:
        starts = torch.as_tensor(q_start_loc, dtype=torch.long, device=ids.device)
        expected = torch.cumsum(lengths, 0) - lengths
        if starts.shape != expected.shape or not torch.equal(starts, expected):
            raise PackedBatchError(
                f"q_start_loc disagrees with q_seqlens: {starts.tolist()} != {expected.tolist()}"
            )
    if history_lengths is None:
        history = torch.zeros_like(lengths)
    else:
        history = torch.as_tensor(history_lengths, dtype=torch.long, device=ids.device)
        if history.shape != lengths.shape:
            raise PackedBatchError("history_lengths shape differs from q_seqlens")
    if block_offsets is not None:
        if block_offsets.ndim != 2 or block_offsets.shape[0] != lengths.numel():
            raise PackedBatchError(
                f"block_offsets must be [batch, max_blocks], got {tuple(block_offsets.shape)}"
            )
    total = ids.numel()
    views: list[PackedRequestView] = []
    for index, length in enumerate(lengths.tolist()):
        start = int(starts[index])
        end = start + int(length)
        if not 0 <= start < end <= total:
            raise PackedBatchError(f"request {index} slice {start}:{end} outside {total}")
        view = PackedRequestView(
            index=index,
            total=total,
            q_start=start,
            q_len=int(length),
            input_ids=ids[start:end],
            position_ids=pos[start:end],
            history_len=int(history[index]),
            block_table=(
                block_offsets[index].clone()
                if block_offsets is not None
                else None
            ),
        )
        # Absolute positions must be per-request contiguous and start at history.
        expected_pos = torch.arange(
            view.history_len, view.history_len + view.q_len,
            dtype=view.position_ids.dtype, device=view.position_ids.device,
        )
        if not torch.equal(view.position_ids, expected_pos):
            raise PackedBatchError(
                f"request {index} positions {view.position_ids.tolist()} != "
                f"{expected_pos.tolist()}"
            )
        views.append(view)
    return views


def gather_block_table(
    blocks: torch.Tensor,
    block_table: torch.Tensor,
    *,
    length: int,
    block_size: int,
) -> torch.Tensor:
    """Gather one request's paged KV blocks into a contiguous sequence."""
    if blocks.ndim < 2 or blocks.shape[1] != block_size:
        raise PackedBatchError(
            f"blocks must be [num_blocks, {block_size}, ...], got {tuple(blocks.shape)}"
        )
    if block_table is None:
        raise PackedBatchError("block table is required for paged KV")
    needed = math.ceil(length / block_size)
    if needed > block_table.numel():
        raise PackedBatchError(
            f"block table has {block_table.numel()} entries, need {needed}"
        )
    indices = block_table[:needed].to(device=blocks.device, dtype=torch.long)
    merged = blocks.index_select(0, indices).reshape(
        -1, *blocks.shape[2:]
    )
    return merged[:length]


def request_forward(
    forward_one: Callable[[PackedRequestView], torch.Tensor],
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    q_seqlens: Sequence[int] | torch.Tensor,
    **kwargs: Any,
) -> tuple[list[PackedRequestView], list[torch.Tensor]]:
    """Run the HF decoder once per request and return per-request outputs.

    The caller concatenates outputs only after the separate forward calls; the
    HF model never sees one ``[1, sum(Q)]`` sequence spanning requests.
    """
    views = split_packed_batch(
        input_ids,
        position_ids,
        q_seqlens,
        q_start_loc=kwargs.pop("q_start_loc", None),
        block_offsets=kwargs.pop("block_offsets", None),
        history_lengths=kwargs.pop("history_lengths", None),
    )
    outputs = [forward_one(view) for view in views]
    return views, outputs


def cat_request_outputs(outputs: Iterable[torch.Tensor], dim: int = 1) -> torch.Tensor:
    outputs = list(outputs)
    if not outputs:
        raise PackedBatchError("no request outputs")
    return torch.cat(outputs, dim=dim)
