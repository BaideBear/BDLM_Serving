"""Registered DiffusionGemma entry for explicit projection and packed SRT P0.

Stock scheduler/loader use is unsupported. ``gemma_runner`` opts in to packed
eager DLLM execution; ``from_checkpoint`` retains the explicit HF path.
"""

from importlib import import_module
import json
from pathlib import Path

from torch import device as torch_device, inference_mode, long, nn, ones_like

from bdlm_serving.runtime.mixedq_gemma import preflight_config
from bdlm_serving.runtime.mixedq_gemma_reference import encode_prompt


ARCH = "DiffusionGemmaForBlockDiffusion"
HF_MODULE = "transformers.models.diffusion_gemma.modeling_diffusion_gemma"
HF_VERSION = "5.12.0"
EXTERNAL_PACKAGE = "integrations.sglang"
SRT_PIN = "5c8bd8b51b53b9b39eb1edec582ee43b21002106"


def checkpoint_architecture(checkpoint):
    """Validate the local checkpoint config without opening model weights."""
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    preflight_config(config).require_host_contract()
    return config["architectures"][0]


def resolve_hf_class():
    """Import the actual checkpoint class from the isolated HF environment."""
    try:
        transformers = import_module("transformers")
    except ImportError as exc:
        raise RuntimeError(f"Install Transformers {HF_VERSION} in the isolated environment") from exc
    if transformers.__version__ != HF_VERSION:
        raise RuntimeError(f"Expected Transformers {HF_VERSION}, got {transformers.__version__}")
    try:
        return getattr(import_module(HF_MODULE), ARCH)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"Cannot import {HF_MODULE}.{ARCH}") from exc


def load_hf_model(checkpoint, *, device="cpu", experts_implementation=None):
    """Load original local BF16 weights through HF, then move to one device."""
    from torch import get_default_device

    device = torch_device(device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and device.index is None):
        raise ValueError("Expected cpu or an explicit CUDA device such as cuda:0")
    if experts_implementation is None:
        experts_implementation = "eager" if device.type == "cpu" else "grouped_mm"
    if experts_implementation not in {"eager", "grouped_mm"}:
        raise ValueError("Expected eager or grouped_mm experts")
    if get_default_device().type != "cpu":
        raise RuntimeError("Load Gemma outside any non-CPU default device context")
    checkpoint = Path(checkpoint).resolve()
    checkpoint_architecture(checkpoint)
    model, info = resolve_hf_class().from_pretrained(
        str(checkpoint),
        local_files_only=True,
        use_safetensors=True,
        dtype="bfloat16",
        attn_implementation="sdpa",
        experts_implementation=experts_implementation,
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"Original checkpoint did not load cleanly: {info}")
    return (model if device.type == "cpu" else model.to(device)).eval()


def resolve_srt_entry(checkpoint):
    """Resolve through the real SRT registry, rejecting any causal fallback."""
    arch = checkpoint_architecture(checkpoint)
    from sglang.srt.models.registry import ModelRegistry

    if arch not in ModelRegistry.get_supported_archs():
        raise RuntimeError(
            f"{arch} is not registered; set SGLANG_EXTERNAL_MODEL_PACKAGE="
            f"{EXTERNAL_PACKAGE} before importing the SRT registry"
        )
    cls, registered_arch = ModelRegistry.resolve_model_cls([arch])
    if registered_arch != arch or cls is not EntryClass:
        raise RuntimeError(f"Expected the explicit Gemma entry, got {registered_arch}: {cls!r}")
    return cls


class DiffusionGemmaForBlockDiffusion(nn.Module):
    """Native text encoder, explicit canvas, and opt-in packed runner entry."""

    def __init__(self, *, hf_model=None, **runner_kwargs):
        super().__init__()
        if hf_model is None or runner_kwargs:
            raise RuntimeError(
                "Gemma P0 requires from_checkpoint/encode_text/open_canvas; "
                "the stock SRT loader and ModelRunner are unsupported"
            )
        if type(hf_model) is not resolve_hf_class():
            raise TypeError("Expected the native DiffusionGemma checkpoint class")
        self.hf_model = hf_model
        self._packed_decoder = None
        self.eval()

    @classmethod
    def load_weights(cls, checkpoint, *, device, encoder_capacity=None, canvas_capacity=None, route=None,
                     logit_storage="baseline", reuse_canonical_plan=False, share_encoder_requirements=False):
        """Explicit ModelRunner loader for original local HF safetensors.

        This intentionally takes a checkpoint directory, not the stock SRT
        tensor iterator: HF owns model instantiation and encoder/decoder ties.
        """
        from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder

        entry = cls.from_checkpoint(checkpoint, device=device, experts_implementation="grouped_mm")
        entry._packed_decoder = PackedGemmaDecoder(
            entry.hf_model, encoder_capacity=encoder_capacity, canvas_capacity=canvas_capacity,
            logit_storage=logit_storage, reuse_canonical_plan=reuse_canonical_plan,
            share_encoder_requirements=share_encoder_requirements,
            **({"route": route} if route is not None else {}),
        )
        return entry

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device="cpu", experts_implementation=None):
        return cls(hf_model=load_hf_model(
            checkpoint, device=device, experts_implementation=experts_implementation
        ))

    @inference_mode()
    def forward(self, input_ids, positions, forward_batch):
        if self._packed_decoder is None:
            raise RuntimeError("Gemma P0 ForwardBatch requires open_gemma_runner; use encode_text/open_canvas")
        from .gemma_runner import packed_payload
        from bdlm_serving.runtime.mixedq_timing import host_nvtx

        with host_nvtx("payload_validation"):
            payload = packed_payload(forward_batch, input_ids, positions)
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        logits = self._packed_decoder.project(
            payload.plan, input_ids, payload.encoder_caches,
            conditioning=payload.conditioning, conditioning_mask=payload.conditioning_mask,
        )
        return LogitsProcessorOutput(next_token_logits=None, full_logits=logits)

    @inference_mode()
    def encode_text(self, input_ids):
        """Return the native encoder KV for one unpadded text prompt."""
        if (
            input_ids.device != self.hf_model.device or input_ids.dtype != long
            or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0
        ):
            raise ValueError("Expected nonempty [1, prompt] int64 input_ids on the model device")
        config = self.hf_model.config
        invalid = (input_ids < 0) | (input_ids >= config.text_config.vocab_size)
        for token in (config.text_config.pad_token_id, config.image_token_id,
                      config.boi_token_id, config.eoi_token_id):
            invalid |= input_ids == token
        if invalid.any():
            raise ValueError("Expected unpadded text token IDs, without image placeholders")
        cache, _ = encode_prompt(
            self.hf_model, {"input_ids": input_ids, "attention_mask": ones_like(input_ids)}
        )
        return cache

    def open_canvas(self, encoder_cache):
        """Return a context-managed selected-row projector with request-local KV.

        Use ``with entry.open_canvas(cache) as canvas: canvas.project(...)``.
        Only one projector may be active per process (WaveKV's scoped HF
        attention alias). Keep it open to reuse residents between ticks and
        discard it if a projection fails. The encoder cache remains read-only.
        """
        from experiments.t2t.serving_slots.gemma_strict_project import CanvasProjector

        from bdlm_serving.runtime.mixedq_gemma_reference import _native_mask_shortcut

        origin = encoder_cache.get_seq_length()
        projector = CanvasProjector(self.hf_model, encoder_cache, origin=origin)
        # A dynamic encoder cache already limits the physical prefix per
        # layer. The shortcut tests the actual mask after that selection.
        if not encoder_cache.is_compileable:
            _native_mask_shortcut(projector.bank)
        return projector


EntryClass = DiffusionGemmaForBlockDiffusion
