"""Validate the pinned Gemma ModelRunner with one explicitly selected H800."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from .gemma_entry import EXTERNAL_PACKAGE, HF_VERSION, SRT_PIN, checkpoint_architecture
from .gemma_runner import GemmaForwardPayload, make_forward_batch, open_gemma_runner


def check_environment(checkpoint, checkout):
    checkpoint_architecture(checkpoint)
    checkout = checkout.resolve(strict=True)
    head = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True,
    ).strip()
    if head != SRT_PIN:
        raise ValueError(f"expected SGLang HEAD {SRT_PIN}; found {head}")
    if os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != EXTERNAL_PACKAGE:
        raise ValueError(f"set SGLANG_EXTERNAL_MODEL_PACKAGE={EXTERNAL_PACKAGE} before launch")
    import sglang

    source = checkout / "python/sglang"
    if Path(sglang.__file__).resolve().parent != source.resolve():
        raise RuntimeError(f"PYTHONPATH must select {source}")
    return source


def _exercise(runner, case):
    import torch

    from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder
    from tools.mixedq_gemma_packed_fixture import ALL_TIER_Q, all_tier_fixture, fixture

    if case == "two-wave":
        request_ids, lengths = ("a", "b"), (1500, 700)
        plans = fixture(lengths)
    elif case == "all-tiers":
        request_ids = tuple(f"q{q}" for q in ALL_TIER_Q)
        lengths = (15, 19, 27, 34, 1100)
        plans = (all_tier_fixture(lengths),)
    else:
        raise ValueError(f"unknown probe case: {case}")
    origins = dict(zip(request_ids, lengths))
    model = runner.model.hf_model
    vocab = model.config.text_config.vocab_size
    device = model.device
    generator = torch.Generator(device=device).manual_seed(20261202)
    # Plain vocabulary IDs, not padding/multimodal placeholders.
    caches = {
        rid: runner.model.encode_text(torch.randint(1024, 4096, (1, n), generator=generator, device=device))
        for rid, n in origins.items()
    }
    direct = PackedGemmaDecoder(model)
    waves = []
    for tick, plan in enumerate(plans):
        ids = torch.randint(1024, 4096, (plan.flat_size,), generator=generator, device=device)
        # Omit encoder input in wave 2: both runners must reuse their own encoder slabs.
        wave_caches = caches if tick == 0 else {}
        batch = make_forward_batch(GemmaForwardPayload(plan, wave_caches), ids)
        output, graph = runner.forward(batch, skip_attn_backend_init=True)
        logits = output.full_logits
        if (graph or output.next_token_logits is not None or logits is None
                or logits.shape != (plan.flat_size, vocab) or logits.dtype != torch.float32
                or not logits.isfinite().all()):
            raise RuntimeError(f"invalid packed output at wave {tick + 1}")
        # Independent K/V banks, identical native decoder, Triton and inputs.
        reference = direct.project(plan, ids, wave_caches)
        exact = torch.equal(logits, reference)
        if not exact:
            delta = (logits - reference).abs().max().item()
            raise RuntimeError(f"packed logits differ from direct control at wave {tick + 1}: max_abs={delta}")
        waves.append({
            "actual_q": plan.flat_size,
            "request_tiers": [request.requested_q for request in plan.requests],
            "group_q": list(plan.group_qlens),
            "group_order": [[group.request_id, group.kind] for group in plan.groups],
            "logits_shape": list(logits.shape),
            "direct_packed_bitwise_equal": exact,
        })
        del reference, logits, output
    return waves


def _generate_control(runner, checkpoint, *, cross_epoch=False):
    """Q=B through the real native sampler, versus the untouched reference."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    from transformers import AutoProcessor
    from bdlm_serving.runtime.diffusiongemma import account, observe
    from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, GemmaRequestReceipt, build_plan
    from bdlm_serving.runtime.mixedq_plan import ResidentSlot, WriteSlot
    from tools.mixedq_gemma_reference import _generate_cohort
    from tools.mixedq_request_smoke import PROMPTS

    model = runner.model.hf_model
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    prompts = ("List the integers from 1 to 300 in order, one integer per line. Do not skip any.",) if cross_epoch else PROMPTS
    cap = 512 if cross_epoch else 256
    common = (model, processor, processor.tokenizer, model.generation_config, prompts, account, observe)
    original = _generate_cohort(*common, trace_stop=True, cap=cap)
    visits = {}

    @contextmanager
    def select(rid):
        plan = None
        cache = None
        epoch = 0
        visits[rid] = []

        def route(*, decoder_input_ids, self_conditioning_logits, decoder_attention_mask,
                  past_key_values, decoder_position_ids):
            nonlocal plan, cache, epoch
            b = model.config.canvas_length
            if (b != 256 or decoder_input_ids.shape != (1, b) or past_key_values.is_compileable
                    or decoder_attention_mask != {"full_attention": None, "sliding_attention": None}):
                raise ValueError("native probe only accepts one unpadded dynamic full canvas")
            prefix = int(past_key_values.get_seq_length())
            positions = tuple(range(prefix, prefix+b))
            if decoder_position_ids.tolist() != [list(positions)]:
                raise ValueError("native full-canvas positions do not match encoder length")
            initial = plan is None
            new_epoch = initial or plan.flat_positions != positions
            if new_epoch:
                if not initial and (not cross_epoch or cache is not past_key_values
                                    or prefix != plan.requests[0].head_end):
                    raise ValueError("unexpected encoder change instead of advancing by one full canvas")
                epoch += 1
                cache = past_key_values
                receipt = GemmaRequestReceipt(
                    request_id=rid, requested_q=b, query_positions=positions, block_start=prefix,
                    head_end=prefix+b, prefix_end=prefix, kv_epoch=epoch,
                    writes=tuple(WriteSlot(p, p) for p in positions),
                    resident=tuple(ResidentSlot(p, p, epoch, read_only=True) for p in range(prefix)))
                plan = build_plan(GemmaReceipt((receipt,)))
            elif cache is not past_key_values:
                raise ValueError("encoder changed without advancing to another canvas")
            sc = None if self_conditioning_logits is None else self_conditioning_logits[0]
            batch = make_forward_batch(GemmaForwardPayload(
                plan, {rid: cache} if new_epoch else {}, sc), decoder_input_ids[0])
            output, graph = runner.forward(batch, skip_attn_backend_init=True)
            logits = output.full_logits
            if graph or logits.shape != (b, model.config.text_config.vocab_size) or not logits.isfinite().all():
                raise RuntimeError("invalid full-canvas logits")
            visits[rid].append({"actual_q": b, "self_conditioned": sc is not None,
                                "epoch": epoch, "prefix_end": prefix, "encoder_import": new_epoch})
            return SimpleNamespace(logits=logits[None])

        # Only the outer LM entry is replaced. PackedGemmaDecoder calls the
        # underlying native decoder; sampling and adaptive stopping stay in generate.
        with patch.object(model, "forward", route):
            yield

    before = runner.forward_pass_id
    packed = _generate_cohort(*common, trace_stop=True, projector_context=select, cap=cap)
    for rid, records in visits.items():
        if not records or len(records) != len(packed[rid]["stop_trace"]):
            raise RuntimeError("runner and native sampler step counts disagree")
        if cross_epoch and (max(r["epoch"] for r in records) != 2 or any(
                sum(phase == "encoder" for phase, _ in arm[rid]["events"]) != 2
                for arm in (original, packed))):
            raise RuntimeError("fixture did not exercise two native encoder epochs in both arms")
    total = sum(map(len, visits.values()))
    if runner.forward_pass_id-before != total:
        raise RuntimeError("unaccounted ModelRunner forward")
    return dict(model_runner_forward_calls=total, scope=f"HF generate with runner decoder; Q256, cap {cap}",
                native=original, runner=packed, decoder_calls=visits,
                token_exact={k: original[k]["output_ids"] == packed[k]["output_ids"] for k in packed})


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path, required=True)
    parser.add_argument("--case", choices=("two-wave", "all-tiers", "generate-b", "generate-epoch"), default="two-wave")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = check_environment(args.checkpoint, args.sglang_checkout)
    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name(0):
        raise RuntimeError("select exactly one authorized H800 with CUDA_VISIBLE_DEVICES")
    with args.out.open("x") as out, open_gemma_runner(args.checkpoint) as runner, torch.inference_mode():
        if args.case in ("generate-b", "generate-epoch"):
            result = _generate_control(runner, args.checkpoint, cross_epoch=args.case == "generate-epoch")
        else:
            before = runner.forward_pass_id
            waves = _exercise(runner, args.case)
            forwards = runner.forward_pass_id - before
            if forwards != len(waves):
                raise RuntimeError("unexpected number of ModelRunner.forward calls")
            result = dict(model_runner_forward_calls=forwards, waves=waves)
        props = torch.cuda.get_device_properties(0)
        json.dump({
            "case": args.case,
            "sglang_sha": SRT_PIN,
            "sglang_source": str(source),
            "transformers": HF_VERSION,
            "torch": str(torch.__version__),
            "gpu": props.name,
            "gpu_uuid": str(getattr(props, "uuid", "unavailable")),
            "runner_bootstrap_backend": "torch_native (unused)",
            "packed_attention": "sglang_triton",
            **result,
        }, out, indent=2)
        out.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
