"""Run the real-GPU DiffusionGemma B=256 Mixed-Q numerical reference.

Examples:

    python -m tools.mixedq_gemma_reference preflight \
        --checkpoint /path/to/diffusiongemma-cd40195

    python -m tools.mixedq_gemma_reference run \
        --checkpoint /path/to/diffusiongemma-cd40195 \
        --out /path/to/run.json \
        --compact-out /path/to/compact.json

The run is a real HF/frozen decoder reference.  It is not an SGLang forward.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _parse_tiers(text: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in text.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("empty q-tier list")
    return values


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _summary(result: dict) -> dict:
    comparisons = {}
    for name, value in result.get("comparisons", {}).items():
        comparisons[name] = {
            "q": value.get("q"),
            "max_abs": value.get("logits", {}).get("max_abs"),
            "mean_abs": value.get("logits", {}).get("mean_abs"),
            "cosine": value.get("logits", {}).get("cosine"),
            "top1_match_fraction": value.get("top1_match_fraction"),
            "top5_overlap_fraction": value.get("top5_overlap_fraction"),
            "gate_passed": (value.get("gate") or {}).get("passed"),
            "semantic_boundary": value.get("semantic_boundary"),
        }
    timing = result.get("timing") or {}
    return {
        "schema": result.get("schema"),
        "receipt_sha256": result.get("receipt_sha256"),
        "config_sha256": result.get("config_sha256"),
        "prompt_sha256": result.get("prompt", {}).get("sha256"),
        "prompt_length": result.get("prompt", {}).get("length"),
        "gpu": result.get("meta", {}).get("gpu_name"),
        "gpu_uuid": result.get("meta", {}).get("gpu_uuid"),
        "peak_allocated_mib": result.get("meta", {}).get("peak_allocated_mib"),
        "comparisons": comparisons,
        "precision": result.get("precision"),
        "timing_ms": {
            name: {
                key: value.get(key)
                for key in ("median_ms", "p95_ms", "min_ms", "max_ms")
            }
            for name, value in timing.items()
            if isinstance(value, dict)
        },
        "sglang_probe": result.get("sglang_probe"),
    }


def generate_requests(checkpoint):
    import torch
    import transformers
    from bdlm_serving.runtime.diffusiongemma import account, check_snapshot, observe
    from bdlm_serving.runtime.mixedq_gemma_reference import load_frozen_model, tokenize_prompt
    from tools.mixedq_request_smoke import PROMPTS

    if transformers.__version__ != "5.12.0" or torch.cuda.device_count() != 1:
        raise RuntimeError("requires pinned Transformers 5.12.0 and a single authorized GPU")
    check_snapshot(checkpoint)
    native = load_frozen_model(checkpoint)
    model, processor = native["model"], native["processor"]
    tok, cfg = processor.tokenizer, model.generation_config
    if model.config.canvas_length != 256 or cfg.max_denoising_steps != 48:
        raise ValueError("native configuration differs from frozen protocol")
    meta = {**native["meta"], "device": str(model.device), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "class": type(model).__name__}
    report = dict(reference="unmodified Transformers checkpoint.generate, batch one",
                  execution=meta, max_new_tokens=256, generation_config=json.loads(cfg.to_json_string()),
                  requests={})
    for i, prompt in enumerate(PROMPTS, start=1):
        data = tokenize_prompt(processor, prompt, device=str(model.device))
        seed = 20261202
        torch.manual_seed(seed)
        with torch.inference_mode(), observe(model) as events:
            out = model.generate(**data, max_new_tokens=256)
        inputs = data["input_ids"]
        length = inputs.shape[1]
        if not torch.equal(out.sequences[:, :length], inputs):
            raise RuntimeError("native model changed prompt")
        eos = set(cfg.eos_token_id if isinstance(cfg.eos_token_id, (list, tuple)) else [cfg.eos_token_id])
        ids, counts = account(events, out.sequences[0, length:].tolist(), length, 256, 256,
                              eos, set(tok.all_special_ids), cfg.pad_token_id, out.tokens_per_forward.item())
        report["requests"][f"request-{i}"] = dict(
            prompt=prompt, seed=seed, prompt_ids=inputs[0].tolist(), output_ids=ids,
            output_text=tok.decode(ids, skip_special_tokens=True),
            stop="eos" if counts["eos"] else "max_new_tokens", events=events)
    return report


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # The shared tools/mixedq_h800_screen.sh invokes entries as
    # ``python -m ENTRY BACKEND --out ...``.  ``gemma``/``b256`` are ordinary
    # backend labels for this entry, not a second guard or holder manager.
    if raw and raw[0] in {"gemma", "b256"}:
        raw[0] = "run"
    print(f"ARGV {raw}", flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    pre = sub.add_parser("preflight", help="validate checkpoint contract and imports")
    pre.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    pre.add_argument("--out", type=Path)
    gen = sub.add_parser("generate", help="run native complete requests for later paired comparison")
    gen.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    gen.add_argument("--out", required=True, type=Path)

    run = sub.add_parser("run", help="run the real-GPU B=256 reference")
    run.add_argument(
        "--checkpoint",
        type=Path,
        default=os.environ.get("CHECKPOINT"),
        help="defaults to $CHECKPOINT; the shared screen script does not pass it",
    )
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--compact-out", type=Path)
    run.add_argument("--prompt", default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--q-tiers", type=_parse_tiers, default=(128, 64, 32))
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    run.add_argument("--experts", default="grouped_mm")
    run.add_argument("--warmup", type=int, default=3)
    run.add_argument("--repeats", type=int, default=10)
    timing_group = run.add_mutually_exclusive_group()
    timing_group.add_argument("--timing", dest="no_timing", action="store_false")
    timing_group.add_argument("--no-timing", dest="no_timing", action="store_true")
    run.set_defaults(no_timing=False)
    run.add_argument("--sglang-probe", action="store_true")

    probe = sub.add_parser("sglang-probe", help="probe reusable SGLang attention/model entry")
    probe.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    probe.add_argument("--out", type=Path)

    args = parser.parse_args(raw)

    if args.action == "generate":
        if args.checkpoint is None or args.out.exists():
            parser.error("generate requires a checkpoint and a fresh output path")
        _write(args.out, generate_requests(args.checkpoint))
        return 0

    if args.action == "run" and args.checkpoint is None:
        parser.error("run requires --checkpoint or $CHECKPOINT")

    from bdlm_serving.runtime.mixedq_gemma_reference import (
        DEFAULT_PROMPT,
        DEFAULT_SEED,
        _attention_sglang_probe,
        compact_receipt,
        preflight,
        run_reference,
    )

    if args.action == "preflight":
        if args.checkpoint is None:
            parser.error("preflight requires --checkpoint or $CHECKPOINT")
        result = preflight(args.checkpoint)
        if args.out:
            _write(args.out, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.action == "sglang-probe":
        if args.checkpoint is None:
            parser.error("sglang-probe requires --checkpoint or $CHECKPOINT")
        result = _attention_sglang_probe(args.checkpoint)
        if args.out:
            _write(args.out, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    result = run_reference(
        args.checkpoint,
        prompt=args.prompt or DEFAULT_PROMPT,
        seed=DEFAULT_SEED if args.seed is None else args.seed,
        q_tiers=args.q_tiers,
        device=args.device,
        attention=args.attention,
        experts=args.experts,
        warmup=args.warmup,
        repeats=args.repeats,
        timing=not args.no_timing,
        sglang_probe=args.sglang_probe,
    )
    _write(args.out, result)
    compact_out = args.compact_out
    if compact_out is None:
        compact_out = args.out.with_name(args.out.stem + ".compact.json")
    _write(compact_out, compact_receipt(result))
    print(json.dumps(_summary(result), indent=2, sort_keys=True))
    print(f"WROTE {args.out}")
    print(f"WROTE {compact_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
