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


def generate_requests(checkpoint, *, compare=False, trace_stop=False):
    import torch
    import transformers
    from bdlm_serving.runtime.diffusiongemma import account, check_snapshot, observe
    from bdlm_serving.runtime.mixedq_gemma_reference import load_frozen_model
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
    if not compare:
        report["requests"] = _generate_cohort(model, processor, tok, cfg, PROMPTS, account, observe)
        return report

    from bdlm_serving.runtime.mixedq_optimus import audit_optimus_source
    from tools.mixedq_gemma_operator_replay import BACKENDS

    audit = audit_optimus_source(Path(os.environ["OPTIMUS_ROOT"]))
    if not audit.native_ready:
        raise RuntimeError(audit.blockers)
    report.update(reference="same-process native Transformers generate vs decoder-only attention swap",
                  optimus=audit.as_dict(), arms={})
    del report["requests"]
    for name in ("native_sdpa", *BACKENDS):
        try:
            requests = _generate_cohort(model, processor, tok, cfg, PROMPTS, account, observe,
                                        None if name == "native_sdpa" else name,
                                        trace_stop=trace_stop)
            report["arms"][name] = dict(requests=requests, status="pass")
        except Exception as exc:
            report["arms"][name] = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(name, report["arms"][name]["status"], flush=True)
    return report


def _generate_cohort(model, processor, tok, cfg, prompts, account, observe, backend=None, *,
                     trace_stop=False, projector_context=None, cap=256):
    from contextlib import nullcontext
    import torch
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from tools.mixedq_gemma_operator_replay import generate_decoder, observe_stop

    requests = {}
    if backend and projector_context is not None:
        raise ValueError("cannot replace the decoder and its attention independently in this arm")
    for i, prompt in enumerate(prompts, start=1):
        data = tokenize_prompt(processor, prompt, device=str(model.device))
        seed = 20261202
        torch.manual_seed(seed)
        visits = []
        trace = []
        hook = generate_decoder(model, backend, visits) if backend else nullcontext()
        if projector_context is not None:
            hook = projector_context(f"request-{i}")
        with torch.inference_mode(), observe(model) as events, hook, (
                observe_stop(trace) if trace_stop else nullcontext()):
            out = model.generate(**data, max_new_tokens=cap)
        inputs = data["input_ids"]
        length = inputs.shape[1]
        if not torch.equal(out.sequences[:, :length], inputs):
            raise RuntimeError("native model changed prompt")
        eos = set(cfg.eos_token_id if isinstance(cfg.eos_token_id, (list, tuple)) else [cfg.eos_token_id])
        ids, counts = account(events, out.sequences[0, length:].tolist(), length, 256, cap,
                              eos, set(tok.all_special_ids), cfg.pad_token_id, out.tokens_per_forward.item())
        if backend and visits != list(range(len(model.model.decoder.layers))) * counts["decoder_forwards"]:
            raise RuntimeError("Decoder backend did not execute every layer of every forward")
        requests[f"request-{i}"] = dict(
            prompt=prompt, seed=seed, prompt_ids=inputs[0].tolist(), output_ids=ids,
            output_text=tok.decode(ids, skip_special_tokens=True),
            stop="eos" if counts["eos"] else "max_new_tokens", events=events)
        if backend:
            requests[f"request-{i}"]["decoder_layer_visits"] = len(visits)
        if trace_stop:
            if len(trace) != counts["decoder_forwards"]:
                raise RuntimeError("Missing native stop decision for a decoder forward")
            requests[f"request-{i}"]["stop_trace"] = trace
    return requests


def registered_projection(checkpoint, *, long_prefix=False):
    """Test the registered text entry, not SRT's scheduler or ModelRunner."""
    import torch
    from transformers import AutoProcessor
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_loader.utils import get_model_architecture
    from integrations.sglang.gemma_entry import resolve_srt_entry
    from bdlm_serving.runtime.mixedq_gemma_reference import (
        dense_forward, encode_prompt, make_canvas, tokenize_prompt,
    )
    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("requires exactly one authorized H800")
    cls = resolve_srt_entry(checkpoint)
    model_config = ModelConfig(str(checkpoint))
    if get_model_architecture(model_config) != (cls, cls.__name__):
        raise RuntimeError("loader did not resolve registered diffusion model")
    entry = cls.from_checkpoint(checkpoint, device="cuda:0")
    model = entry.hf_model
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    prompt = ("Count." + " one" * 1152) if long_prefix else "Name the capital of France."
    tok = tokenize_prompt(processor, prompt)
    with torch.inference_mode():
        ref_cache, origin = encode_prompt(model, tok)
        if long_prefix and origin <= model.config.text_config.sliding_window:
            raise RuntimeError("long fixture did not fill the sliding window")
        cache = entry.encode_text(tok["input_ids"])
        def equal_cache():
            return (origin == cache.get_seq_length()
                    and len(ref_cache.layers) == len(cache.layers) == 30
                    and all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                            for a, b in zip(ref_cache.layers, cache.layers)))
        if not equal_cache():
            raise RuntimeError("encoder cache mismatch before projection")
        canvas = make_canvas(model.config.text_config.vocab_size, seed=4179)
        native = dense_forward(model, ref_cache, canvas, explicit_mask=False)["logits"]
        steps = []
        with entry.open_canvas(cache) as lane:
            for q in (256, 128, 64, 32):
                rows = list(range(0, 256, 256 // q))
                actual = lane.project(canvas, rows, offer=q)
                ref = native[:, rows]
                if actual.shape != ref.shape or not torch.isfinite(actual).all():
                    raise RuntimeError("invalid output for selected rows")
                delta = (actual.float() - ref.float()).abs()
                top = (actual.argmax(-1) == ref.argmax(-1)).sum().item()
                steps.append(dict(q=q, top1_equal=top, max_abs=delta.max().item(),
                                  mean_abs=delta.mean().item(), layers=len(lane.bank.visited)))
                if len(lane.bank.visited) != 30 or not equal_cache():
                    raise RuntimeError(f"decoder layer count or encoder KV changed at q={q}")
                read = {}
                for i, kind in enumerate(model.config.text_config.layer_types):
                    width = lane.bank.prefix_lengths[i]
                    if width != ref_cache.layers[i].keys.shape[-2] or width != read.setdefault(kind, width):
                        raise RuntimeError(f"incorrect encoder read width at layer {i}")
                steps[-1]["encoder_read_by_layer_type"] = read
    return dict(scope="SRT registry and model resolution; HF text entry, no SRT ModelRunner",
                gpu=str(torch.cuda.get_device_properties(0).uuid), prompt_ids=tok["input_ids"][0].tolist(),
                seed=4179, native="normal dense Transformers forward, SDPA, BF16",
                origin=origin, encoder_kv_equal=True, steps=steps)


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
    entry = sub.add_parser("registered-projection", aliases=["registered-projection-long"],
                           help="registered GPU encoder/canvas vs native dense")
    entry.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    entry.add_argument("--out", required=True, type=Path)
    pair = sub.add_parser("generate-paired", aliases=["generate-stop-trace"],
                          help="native generate with only decoder attention changed")
    pair.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    pair.add_argument("--out", required=True, type=Path)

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

    if args.action in ("registered-projection", "registered-projection-long"):
        if args.checkpoint is None or args.out.exists():
            parser.error("requires a checkpoint and a fresh output path")
        receipt = registered_projection(args.checkpoint, long_prefix=args.action.endswith("-long"))
        _write(args.out, receipt)
        return int(receipt["steps"][0]["max_abs"] != 0)

    if args.action in ("generate", "generate-paired", "generate-stop-trace"):
        if args.checkpoint is None or args.out.exists():
            parser.error("generate requires a checkpoint and a fresh output path")
        result = generate_requests(args.checkpoint, compare=args.action != "generate",
                                   trace_stop=args.action == "generate-stop-trace")
        _write(args.out, result)
        return int(any(a["status"] != "pass" for a in result.get("arms", {}).values()))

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
