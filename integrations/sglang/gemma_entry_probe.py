"""Independent CPU acceptance stages (run from the bdlm-mixedq root).

Use an isolated Python with torch and Transformers 5.12.0 (the archived
vendored deps work). For SRT stages, prepend the pinned SGLang checkout's
``python/`` to PYTHONPATH and provide its import dependencies as well. The
pin's default Transformers 4.57.1 environment alone will not load Gemma.

    export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4
    export CKPT=/path/to/diffusiongemma-cd40195
    probe() { python -m integrations.sglang.gemma_entry_probe "$@" "$CKPT"; }
    probe hf-class
    probe hf-control                   # native HF, no SGLang, dense B256
    export PYTHONPATH="/path/to/pinned-sglang/python${PYTHONPATH:+:$PYTHONPATH}"
    export SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang
    export SGLANG_DISABLED_MODEL_ARCHS=test_hook,test_transport
    probe registry                     # only registration, no weights
    probe srt-project                  # registry -> native weights -> sparse Q

``test_hook,test_transport`` skips sibling test modules in the flat directory
scan. In the two weight-bearing stages allow at least ~50 GiB for the original
BF16 checkpoint plus runtime overhead. Neither starts a server or runs an SRT
kernel. The native dense control and the U-hole sparse steps intentionally
have different visibility; no logits-parity claim is made.

For a caller with tensors already on the model device, the explicit SRT entry
API is::

    from integrations.sglang.gemma_entry import resolve_srt_entry

    entry = resolve_srt_entry(checkpoint).from_checkpoint(checkpoint)
    cache = entry.encode_text(input_ids)  # [1, prompt], int64, unpadded text
    with entry.open_canvas(cache) as canvas:
        logits = canvas.project(canvas_ids, [0, 127, 255], offer=32)
        logits = canvas.project(canvas_ids, [127, 191], offer=32)

``canvas_ids`` is [1, 256], int64; rows are sorted, unique canvas offsets.
``from_checkpoint`` defaults to CPU/eager and supports an explicit
``device="cuda:0"`` (defaults to grouped_mm there) for a separate GPU caller.
"""

import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

import torch

from bdlm_serving.runtime.mixedq_gemma import GEMMA_BLOCK
from bdlm_serving.runtime.mixedq_gemma_reference import (
    dense_forward, encode_prompt, make_canvas, tokenize_prompt,
)

from .gemma_entry import (
    HF_VERSION, SRT_PIN, checkpoint_architecture, load_hf_model, resolve_hf_class,
    resolve_srt_entry,
)


def _class_name(cls):
    return f"{cls.__module__}.{cls.__name__}"


def _logits_shape(logits, q, vocab):
    if logits.shape != (1, q, vocab) or not bool(logits.isfinite().all()):
        raise RuntimeError(f"Invalid logits for Q={q}: {tuple(logits.shape)}")
    return list(logits.shape)


@torch.inference_mode()
def run_probe(stage, checkpoint):
    """Return a receipt for one stage; never substitute one path for another."""
    if stage not in {"hf-class", "registry", "srt-project", "hf-control"}:
        raise ValueError(f"Unknown Gemma stage: {stage}")
    checkpoint = Path(checkpoint).resolve()
    arch = checkpoint_architecture(checkpoint)
    receipt = {
        "stage": stage,
        "checkpoint": str(checkpoint),
        "config_sha256": sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
        "architecture": arch,
        "model_runner": False,
        "weights_loaded": False,
        "registry_resolved": False,
    }
    if stage in {"registry", "srt-project"}:
        entry_cls = resolve_srt_entry(checkpoint)
        from sglang.srt.models import registry

        receipt.update(
            registry_resolved=True, entry_class=_class_name(entry_cls),
            registry_path=inspect.getfile(registry), expected_srt_pin=SRT_PIN,
        )
    if stage == "registry":
        return receipt

    hf_cls = resolve_hf_class()
    receipt.update(hf_class=_class_name(hf_cls), transformers_version=HF_VERSION)
    if stage == "hf-class":
        return receipt

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    text = tokenize_prompt(processor, "Name the capital of France.", device="cpu")
    if stage == "srt-project":
        entry = entry_cls.from_checkpoint(checkpoint)
        model = entry.hf_model
        cache = entry.encode_text(text["input_ids"])
    else:
        model = load_hf_model(checkpoint)
        cache, _ = encode_prompt(model, text)

    origin = int(cache.get_seq_length())
    vocab = model.config.text_config.vocab_size
    ids = make_canvas(vocab, seed=0, device="cpu")
    receipt.update(weights_loaded=True, device=model.device.type, encoder_tokens=origin)
    if stage == "hf-control":
        logits = dense_forward(model, cache, ids, explicit_mask=False)["logits"]
        receipt["logits_shape"] = _logits_shape(logits, GEMMA_BLOCK, vocab)
    else:
        before = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
        steps = []
        with entry.open_canvas(cache) as canvas:
            for rows in ((0, 127, 255), (127, 191)):
                logits = canvas.project(ids, rows, offer=32)
                steps.append({
                    "logits_shape": _logits_shape(logits, len(rows), vocab),
                    "selected_rows": list(rows),
                    "live_rows": [pos - origin for pos in canvas.bank.live],
                    "decoder_layers": len(canvas.bank.visited),
                })
        if (
            cache.get_seq_length() != origin or len(before) != len(cache.layers)
            or not all(
                torch.equal(k, layer.keys) and torch.equal(v, layer.values)
                for (k, v), layer in zip(before, cache.layers)
            )
        ):
            raise RuntimeError("Selected-row projection mutated the encoder KV")
        receipt.update(steps=steps, encoder_kv_unchanged=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("hf-class", "registry", "srt-project", "hf-control"))
    parser.add_argument("checkpoint", help="local original DiffusionGemma checkpoint directory")
    args = parser.parse_args()
    try:
        print(json.dumps(run_probe(args.stage, args.checkpoint), sort_keys=True))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"{args.stage}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
