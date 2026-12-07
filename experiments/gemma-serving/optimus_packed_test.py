"""Packing-contract tests for the native packed batch, pure tensors only.

No HF model, no MoE, no GPU: this runs on any torch build (including the
native venv's torch 2.8.0, whose CPU build has no ``aten::_grouped_mm``).

What it pins down:
  * ``q_start_loc`` must agree with ``q_seqlens`` -- a stale offset would make
    one request's rows bleed into another.
  * every request's ``position_ids`` must be its own absolute contiguous range
    starting at its own history length, which is what makes "same position,
    different prefix" batches legal.
  * the block table is gathered per request, so paged KV never crosses rows.
  * ``request_forward`` runs one call per request and concatenates afterwards.

Model-level batched-vs-reference equivalence lives in
``optimus_adapter_forward_test.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optimus_packed as packed


def raises(fn, exc=packed.PackedBatchError):
    try:
        fn()
    except exc:
        return True
    return False


def main() -> int:
    checks = {}

    ids = torch.tensor([[11, 12, 13, 21, 22, 23, 24, 25]], dtype=torch.long)
    positions = torch.tensor([5, 6, 7, 9, 10, 11, 12, 13], dtype=torch.long)
    table = torch.tensor([[0, 1, -1, -1], [2, 3, 4, 5]], dtype=torch.long)

    views = packed.split_packed_batch(
        ids, positions, [3, 5], q_start_loc=[0, 3],
        block_offsets=table, history_lengths=[5, 9],
    )
    checks["view_count"] = len(views) == 2
    checks["per_request_offsets"] = [
        [view.q_start, view.q_len] for view in views
    ] == [[0, 3], [3, 5]]
    checks["per_request_positions"] = [
        view.position_ids.tolist() for view in views
    ] == [[5, 6, 7], [9, 10, 11, 12, 13]]
    checks["same_position_different_prefix"] = (
        views[0].position_ids.tolist()[0] != views[1].position_ids.tolist()[0]
        and views[0].history_len == 5
        and views[1].history_len == 9
    )
    checks["block_tables_do_not_cross"] = [
        view.block_table.tolist() for view in views
    ] == [[0, 1, -1, -1], [2, 3, 4, 5]]

    # Stale q_start_loc would silently shift a request's rows.
    checks["stale_q_start_loc_rejected"] = raises(
        lambda: packed.split_packed_batch(
            ids, positions, [3, 5], q_start_loc=[0, 4],
            block_offsets=table, history_lengths=[5, 9],
        )
    )
    # A request whose positions restart mid-batch is not a legal packed batch.
    bad_positions = torch.tensor([5, 6, 7, 0, 1, 2, 3, 4], dtype=torch.long)
    checks["foreign_positions_rejected"] = raises(
        lambda: packed.split_packed_batch(
            ids, bad_positions, [3, 5], q_start_loc=[0, 3],
            block_offsets=table, history_lengths=[5, 9],
        )
    )
    checks["length_mismatch_rejected"] = raises(
        lambda: packed.split_packed_batch(ids, positions, [3, 4])
    )
    checks["block_offsets_shape_rejected"] = raises(
        lambda: packed.split_packed_batch(
            ids, positions, [3, 5],
            block_offsets=torch.zeros(3, 2, dtype=torch.long),
        )
    )

    # Paged gather: blocks are [num_blocks, block_size, head, dim].
    blocks = torch.arange(4 * 2 * 1 * 1, dtype=torch.float32).reshape(4, 2, 1, 1)
    gathered = packed.gather_block_table(
        blocks, torch.tensor([2, 3, 1], dtype=torch.long),
        length=5, block_size=2,
    )
    checks["block_table_gather"] = gathered.flatten().tolist() == [
        4.0, 5.0, 6.0, 7.0, 2.0
    ]

    # request_forward calls forward_one once per view, never one concatenated call.
    calls = []

    def forward_one(view):
        calls.append((view.index, view.q_len))
        return torch.full((1, view.q_len, 2), float(view.index))

    _, outs = packed.request_forward(
        forward_one, ids, positions, [3, 5], q_start_loc=[0, 3],
        block_offsets=table, history_lengths=[5, 9],
    )
    checks["one_call_per_request"] = calls == [(0, 3), (1, 5)]
    checks["outputs_kept_separate"] = [tuple(o.shape) for o in outs] == [
        (1, 3, 2), (1, 5, 2)
    ]
    checks["outputs_concatenated_after"] = packed.cat_request_outputs(
        outs, dim=1
    ).shape == (1, 8, 2)

    report = {
        "schema": "optimus-diffusiongemma-packed-contract-v2",
        "checks": checks,
        "ok": all(checks.values()),
    }
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
