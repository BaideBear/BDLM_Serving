"""True-chain Gemma IBS executor: direct ``diffusiongemma_optimus.generate``.

This does not use ``CombinedRequest``, ``DynamicGemmaRequest`` or the packed
SGLang adapter.  It calls the archived runtime:

* ``controller(...)`` → upstream ``DelayedCacheState``;
* ``_generate(...)`` → ``ctl.fill_processing_buffers(...)`` then
  ``candidate = buf[:n]`` with ``caps=()`` (the original path);
* ``unmask.low_confidence_dynamic_sparse`` and ``ctl.update_from_mask``;
* upstream EOS/canvas loop inside ``ibs.generate``.

The FIFO here is a sequential finite queue (the upstream Gemma IBS runtime is
batch-one).  It is not a packed batch and does not claim
``fifo_contract.summarize_fifo_result`` acceptance.  The formal packed entry
remains fail-closed in ``optimus_executor.py`` until row-by-row acceptance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fifo_contract as fifo  # noqa: E402
import optimus_elastic as oe  # noqa: E402
import optimus_executor as ex  # noqa: E402
import optimus_upstream as ou  # noqa: E402


def _data_for(proc, request: fifo.FifoRequest, device):
    data = proc.apply_chat_template(
        [{"role": "user", "content": request.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    data = {k: v.to(device) for k, v in data.items()}
    observed = data["input_ids"][0].tolist()
    if observed != list(request.input_ids):
        raise RuntimeError(
            f"{request.rid}: processor input IDs differ from fifo_contract"
        )
    return data


def _run_one(ibs, model, proc, controls, unmask, request, q, special, eos):
    import torch

    data = _data_for(proc, request, model.device)
    torch.manual_seed(request.seed)
    with ibs.observe(model) as events:
        seq, trace = ibs.generate(model, data, controls, unmask, "ibs", q)
    # The archived validator checks physical width vs the planner trace and
    # that IBS stayed inside one B256 canvas.  It does not reselect rows.
    from tools.gemma_ibs512_frozen90 import validate

    validate(events, trace, data["input_ids"].shape[1])
    n = sum(token not in special for token in seq)
    forwards = len(events) - 1
    query_rows = sum(width for _, width in events[1:])
    finish = "eos" if seq and seq[-1] in eos else "length"
    if finish == "length" and len(seq) != ibs.CAP:
        raise RuntimeError(f"{request.rid}: length stop below cap")
    return {
        "rid": request.rid,
        "task_index": request.task_index,
        "seed": request.seed,
        "q": q,
        "output_ids": list(seq),
        "output_text": proc.tokenizer.decode(seq, skip_special_tokens=True),
        "output_tokens": n,
        "generation_forwards": forwards,
        "generation_query_rows": query_rows,
        "tpf": n / forwards,
        "finish_reason": finish,
        "eos": finish == "eos",
        "truncated": finish == "length",
        "events": events,
        "trace": trace,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-gpu-0-4", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q", type=int, choices=oe.GEMMA_IBS_TIERS, required=True)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--pilot-warmup", type=int, default=8)
    parser.add_argument("--pilot-requests", type=int, default=16)
    parser.add_argument("--contract-batch-size", type=int, choices=fifo.BATCH_SIZES, default=2)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    ex.validate_gpu(args.gpu, allow_gpu_0_4=args.allow_gpu_0_4)
    if args.mode == "full":
        raise ex.ExecutorError(
            "serial diffusiongemma_optimus reference is qualification-only; "
            "formal BS>1 requires native Optimus scheduler/batch execution "
            "with a DiffusionGemma adapter. Do not run this executor as full."
        )
    ou.verify_upstream(ex.ROOT)
    ou.assert_no_common_q_proxy(ex.ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    import torch
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from bdlm_serving.runtime import diffusiongemma_optimus as ibs

    contract, proc = ex.build_contract(
        checkpoint=args.checkpoint,
        corpus=args.corpus,
        batch_size=args.contract_batch_size,
    )
    if args.mode == "pilot":
        contract = ex.slice_contract(
            contract,
            warmup_count=args.pilot_warmup,
            measurement_count=args.pilot_requests,
        )
    (args.output / "contract.json").write_text(
        json.dumps(contract.to_dict(), indent=1, sort_keys=True) + "\n"
    )

    controls, strategy, hashes = ibs.load_controls()
    unmask = controls.UnmaskingProcessor(
        SimpleNamespace(
            confidence_threshold=.9,
            block_length=ibs.B,
            denoising_steps=ibs.B,
            unmasking_strategy=strategy.LOW_CONFIDENCE_DYNAMIC,
        )
    )
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
        device_map={"": "cuda:0"},
    ).eval()
    if model.config.canvas_length != ibs.B:
        raise RuntimeError("checkpoint canvas is not B256")
    eos = set(model.generation_config.eos_token_id)
    special = set(proc.tokenizer.all_special_ids) | eos | {
        model.generation_config.pad_token_id
    }

    started = time.monotonic_ns()
    warmup = [
        _run_one(ibs, model, proc, controls, unmask, request, args.q, special, eos)
        for request in contract.warmup_requests
    ]
    warm_done = time.monotonic_ns()
    rows = [
        _run_one(ibs, model, proc, controls, unmask, request, args.q, special, eos)
        for request in contract.measurement_requests
    ]
    finished = time.monotonic_ns()
    wall = (finished - started) / 1e9
    n_total = sum(row["output_tokens"] for row in rows)
    f_total = sum(row["generation_forwards"] for row in rows)
    q_total = sum(row["generation_query_rows"] for row in rows)
    result = {
        "schema": "gemma-optimus-upstream-ibs-result-v1",
        "status": "complete",
        "controller": "upstream_diffusiongemma_optimus",
        "serial_reference": True,
        "formal_speed_baseline": False,
        "packed_batch": False,
        "actual_max_active": 1,
        "fifo_contract_accepted": False,
        "qualification_only": True,
        "q": args.q,
        "contract_batch_label": contract.batch_size,
        "warmup_count": len(warmup),
        "measurement_count": len(rows),
        "wall_seconds": wall,
        "warmup_wall_seconds": (warm_done - started) / 1e9,
        "optimus": {
            "commit": ibs.COMMIT,
            "files": hashes,
            "caps": [],
            "fill_processing_buffers": "buf[:n]",
            "unmask": "low_confidence_dynamic_sparse",
            "update_from_mask": True,
        },
        "totals": {
            "N": n_total,
            "F": f_total,
            "Q": q_total,
            "tpf": n_total / f_total,
            "committed_tokens_per_second": n_total / wall,
        },
        "warmup": {
            "status": "complete",
            "separate": True,
            "rids": [request.rid for request in contract.warmup_requests],
            "input_sha256": contract.warmup_input_sha256,
        },
        "requests": rows,
    }
    (args.output / "result.json").write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n"
    )
    summary = {
        key: result[key]
        for key in (
            "status",
            "controller",
            "serial_reference",
            "formal_speed_baseline",
            "packed_batch",
            "actual_max_active",
            "fifo_contract_accepted",
            "qualification_only",
            "q",
            "contract_batch_label",
            "warmup_count",
            "measurement_count",
            "wall_seconds",
            "totals",
        )
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
