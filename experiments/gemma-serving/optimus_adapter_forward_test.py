"""CPU adapter-level packed forward test with a tiny DiffusionGemma model.

This imports the real adapter class in an isolated temp package (no LMDeploy
source, no GPU), builds a tiny HF DiffusionGemma model, and exercises three
packed batches:

1. ``equal_q``          Q=3/3, histories 5/9, no KV cache
2. ``ragged_q``         Q=3/5, histories 5/9, no KV cache  (padding present)
3. ``ragged_q_kv``      Q=3/5, histories 14/9, synthetic paged KV whose
                        sliding window actually truncates

Case 3 is the discriminating one: HF slices the sliding window from the right
edge using the cache's single scalar sequence length, so right-padding the KV
would silently drop a short request's valid tokens.  The batched path must be
numerically equal to the per-request reference path.

Also checks that perturbing request A never changes request B, and that a
naive ``[1, sum(Q)]`` call really does contaminate B (so the test discriminates).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch


os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent


def load_adapter():
    root = Path(tempfile.mkdtemp(prefix="optimus-adapter-pkg-"))
    pkg = root / "adapter_pkg"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "utils/__init__.py").write_text("")
    (pkg / "utils/cudagraph.py").write_text("class CudaGraphMixin:\n    pass\n")
    shutil.copy(HERE / "optimus_diffusion_gemma_adapter.py", pkg / "diffusion_gemma.py")
    shutil.copy(HERE / "optimus_packed.py", pkg / "packed_batch.py")
    sys.path.insert(0, str(root))
    import adapter_pkg.diffusion_gemma as dg

    return dg


def tiny_config():
    from transformers import DiffusionGemmaConfig

    text = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        sliding_window=12,
        layer_types=["sliding_attention", "full_attention"],
    )
    cfg = DiffusionGemmaConfig(
        canvas_length=256,
        text_config=text,
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        ),
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def paged_kv(histories, block_size, kv_heads, head_dim, dtype=torch.float32):
    """Synthetic native KV: per-layer [num_blocks, block_size, heads, dim]."""
    blocks_needed = sum(-(-h // block_size) for h in histories)
    num_blocks = blocks_needed + 2
    generator = torch.Generator().manual_seed(1234)
    layers, table = [], []
    cursor = 0
    for history in histories:
        need = -(-history // block_size)
        rows = list(range(cursor, cursor + need))
        cursor += need
        table.append(rows + [-1] * (max(
            -(-h // block_size) for h in histories) - need))
    for _ in range(2):
        k = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=generator)
        v = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=generator)
        layers.append([k, v])
    return layers, torch.tensor(table, dtype=torch.long)


REF_TOL = 1e-5
SIGNAL = 1e-2
MASK_BUDGET_DEFAULT = 1 << 26


def run_case(adapter, name, ids, positions, kwargs, a_len, *, do_naive,
             budget):
    # budget=0 forces the padded-ragged fallback, otherwise packed varlen runs
    adapter.mask_element_budget = budget
    kwargs = dict(kwargs)
    past = kwargs.pop("past_key_values", None)
    with torch.inference_mode():
        base = adapter.forward(ids, positions, past, **kwargs)
        stats = dict(adapter.last_packed_stats)
        ref = adapter.forward_reference(ids, positions, past, **kwargs)

        perturbed = ids.clone()
        perturbed[0, 0] = (int(perturbed[0, 0]) + 3) % 64
        changed = adapter.forward(perturbed, positions, past, **kwargs)

        a_drift = float((base[:, :a_len] - changed[:, :a_len]).abs().max())
        b_drift = float((base[:, a_len:] - changed[:, a_len:]).abs().max())
        ref_a = float((base[:, :a_len] - ref[:, :a_len]).abs().max())
        ref_b = float((base[:, a_len:] - ref[:, a_len:]).abs().max())

        report = {
            "case": name,
            "layout": "packed_varlen" if budget else "padded_ragged",
            "output_shape": list(base.shape),
            "reference_shape": list(ref.shape),
            "batched_vs_reference_max_abs_diff": max(ref_a, ref_b),
            "batched_equals_reference": bool(
                ref_a <= REF_TOL and ref_b <= REF_TOL
            ),
            "a_drift": a_drift,
            "b_drift": b_drift,
            "packed_a_changed": a_drift > SIGNAL,
            "packed_b_unchanged": b_drift <= REF_TOL,
            "isolation_ratio": (a_drift / b_drift) if b_drift else float("inf"),
            "stats": stats,
        }

        if do_naive:
            naive_kwargs = dict(
                decoder_input_ids=ids,
                decoder_position_ids=positions[None, :],
                past_key_values=adapter._empty_cache(),
            )
            naive_base = adapter.model.model(**naive_kwargs).last_hidden_state
            naive_kwargs["decoder_input_ids"] = perturbed
            naive_changed = adapter.model.model(**naive_kwargs).last_hidden_state
            naive_drift = float(
                (naive_base[:, a_len:] - naive_changed[:, a_len:]).abs().max()
            )
            report["naive_b_drift"] = naive_drift
            report["naive_concatenated_b_contaminated"] = naive_drift > SIGNAL
    return report


def main() -> int:
    dg = load_adapter()
    torch.manual_seed(31)
    adapter = dg.DiffusionGemmaForBlockDiffusion(
        tiny_config(),
        SimpleNamespace(
            build_ctx=SimpleNamespace(dllm_config=SimpleNamespace(block_length=256))
        ),
        dtype=torch.float32,
        device="cpu",
    ).eval()

    cases = []

    # 1. equal Q, unequal history, no KV
    cases.append((
            "equal_q",
            torch.tensor([[11, 12, 13, 21, 22, 23]], dtype=torch.long),
            torch.tensor([5, 6, 7, 9, 10, 11], dtype=torch.long),
            dict(
                q_seqlens=[3, 3],
                q_start_loc=[0, 3],
                block_offsets=torch.tensor([[0, 1], [2, 3]], dtype=torch.long),
                history_lengths=[5, 9],
                block_size=1,
            ),
            3,
            True,
    ))

    # 2. ragged Q (canvas padding present), no KV
    cases.append((
            "ragged_q",
            torch.tensor([[11, 12, 13, 21, 22, 23, 24, 25]], dtype=torch.long),
            torch.tensor([5, 6, 7, 9, 10, 11, 12, 13], dtype=torch.long),
            dict(
                q_seqlens=[3, 5],
                q_start_loc=[0, 3],
                block_offsets=torch.tensor(
                    [[0, 1, -1, -1, -1], [2, 3, 4, 5, 6]], dtype=torch.long
                ),
                history_lengths=[5, 9],
                block_size=2,
            ),
            3,
            True,
    ))

    # 3. ragged Q + real paged KV with unequal history lengths, so the short
    #    request is left-padded.  Right-padding here would shift every row's
    #    effective KV window and silently drop tokens.
    histories = [14, 9]
    layers, table = paged_kv(histories, block_size=2, kv_heads=1, head_dim=8)
    cases.append((
            "ragged_q_paged_kv",
            torch.tensor([[11, 12, 13, 21, 22, 23, 24, 25]], dtype=torch.long),
            torch.tensor([14, 15, 16, 9, 10, 11, 12, 13], dtype=torch.long),
            dict(
                q_seqlens=[3, 5],
                q_start_loc=[0, 3],
                block_offsets=table,
                history_lengths=histories,
                block_size=2,
                past_key_values=layers,
            ),
            3,
            False,
    ))

    reports = []
    for name, ids, positions, kwargs, a_len, do_naive in cases:
        for budget in (MASK_BUDGET_DEFAULT, 0):
            reports.append(
                run_case(
                    adapter, name, ids, positions, kwargs, a_len,
                    do_naive=do_naive, budget=budget,
                )
            )

    ok = True
    for report in reports:
        stats = report["stats"]
        case_ok = bool(
            report["batched_equals_reference"]
            and report["packed_a_changed"]
            and report["packed_b_unchanged"]
            and report["isolation_ratio"] >= 1e3
            and stats["mode"] == report["layout"]
            and stats["physical_compute_rows"]
            == stats["useful_rows"] + stats["padded_rows"]
            and stats["useful_rows"] == sum(stats["q_lens"])
        )
        if stats["packed_varlen"]:
            # packed varlen must never pad
            case_ok = case_ok and stats["padded_rows"] == 0
            case_ok = case_ok and stats["physical_compute_rows"] == sum(
                stats["q_lens"]
            )
        else:
            case_ok = case_ok and stats["physical_compute_rows"] == (
                stats["batch"] * stats["max_q"]
            )
        if report.get("naive_concatenated_b_contaminated") is False:
            case_ok = False
        report["ok"] = case_ok
        ok = ok and case_ok

    # Budget rule at real IBS shapes (Q=256 per request, prefix roughly equal).
    layout_rule = {}
    for batch in (2, 4, 8, 16, 32, 64):
        total_q = batch * 256
        total_kv = batch * 256
        layout_rule[f"bs{batch}_q256"] = {
            "layout": dg.select_decoder_layout(total_q, total_kv),
            "mask_elements": total_q * (total_kv + total_q),
        }

    summary = {
        "schema": "optimus-diffusiongemma-adapter-forward-v2",
        "layout_rule": layout_rule,
        "formal_path": (
            "forward -> _decoder_packed (one call, packed varlen, no padding); "
            "falls back to _decoder_batched (padded ragged) over the mask budget"
        ),
        "reference_path": "forward_reference -> _decoder_reference (per request)",
        "accounting_note": (
            "padded work is always labelled: physical_compute_rows == "
            "useful_rows + padded_rows, and packed_varlen reports padded_rows == 0"
        ),
        "cases": reports,
        "ok": ok,
    }
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
