"""Evidence-backed, batch-one Transformers native DiffusionGemma request backend.

Boundary: this is NOT a SGLang native dense decoder and cannot qualify BS2..64.
It delegates sampling, self-conditioning, canvas stopping and EOS to the exact
upstream ``generate`` implementation; no FixedRequest/CombinedRequest is used.
The generic native_fifo driver can test concurrent refill with a test backend,
but this real backend fails closed for more than one active request.

Evidence read on n164 (2026-12-06):
  runtime/diffusiongemma-native-20261125/deps/transformers/models/diffusion_gemma/
  generation_diffusion_gemma.py, SHA256 below. Lines 1038..1069 perform temperature
  processing, multinomial, entropy-bound acceptance/renoise, native stopping and
  self-conditioning. Lines 791..813 finalize the argmax canvas, then check EOS.
GPU output/quality/performance equivalence of this new entry is NOT validated.

API: NativeHFBackend.from_checkpoint(checkpoint, device="cuda:0", special_ids=...)
then run_fifo or run_warmed_fifo from native_fifo. Inputs are already tokenized
NativeRequest objects. These imports and source auditing do not initialize CUDA.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Lock, get_ident

if __package__:
    from .native_fifo import NativeRequest, NativeResult, NativeWave
else:
    from native_fifo import NativeRequest, NativeResult, NativeWave

TRANSFORMERS_VERSION = "5.12.0"
NATIVE_GENERATION_SHA256 = "cded57b7e365f0265b1c088e993c358b5f70acdf48055fce396540b4d9d691bc"
_GENERATE_LOCK = Lock()


def _config_snapshot(config):
    values = deepcopy(config.to_dict())
    sampler = values.get("sampler_config")
    # Pinned GenerationConfig may retain this dataclass in to_dict(); the
    # archived native runner also explicitly converts its sampler_config.
    if hasattr(sampler, "to_dict"):
        values["sampler_config"] = sampler.to_dict()
    return values


def validate_generation_config(config):
    """Check native sampler/stop parameters without altering or recreating them."""
    expected = dict(max_denoising_steps=48, stability_threshold=1,
                    confidence_threshold=0.005, t_min=0.4, t_max=0.8, pad_token_id=0)
    for key, value in expected.items():
        if getattr(config, key, None) != value:
            raise ValueError(f"native generation config mismatch: {key}")
    sampler = getattr(config, "sampler_config", None)
    if getattr(sampler, "entropy_bound", None) != 0.1:
        raise ValueError("native entropy-bound sampler config mismatch")
    eos = config.eos_token_id
    if not isinstance(eos, (list, tuple)) or tuple(eos) != (1, 106, 50):
        raise ValueError("native EOS IDs differ from the registered checkpoint")
    if getattr(config, "cache_implementation", None) not in (None, "dynamic"):
        raise ValueError("only observable eager dynamic native cache is supported")
    return _config_snapshot(config)


def verify_native_runtime(model):
    """Reject another architecture, patched generate(), or unreviewed source."""
    import inspect
    import transformers
    from transformers import DiffusionGemmaForBlockDiffusion

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"requires transformers=={TRANSFORMERS_VERSION}")
    if type(model) is not DiffusionGemmaForBlockDiffusion:
        raise TypeError("requires the native DiffusionGemmaForBlockDiffusion class")
    original = DiffusionGemmaForBlockDiffusion.generate
    if getattr(model.generate, "__func__", None) is not original:
        raise RuntimeError("native generate has been replaced")
    source = Path(inspect.getfile(inspect.unwrap(original)))
    if sha256(source.read_bytes()).hexdigest() != NATIVE_GENERATION_SHA256:
        raise RuntimeError("native generation source differs from the reviewed n164 pin")
    if model.training or model.config.canvas_length != 256 or model.device.type != "cuda":
        raise ValueError("requires eval-mode native B256 on one explicit CUDA device")
    if model.device.index is None:
        raise ValueError("select an explicit CUDA device")
    config = validate_generation_config(model.generation_config)
    return dict(
        backend="transformers_native_request", model="diffusiongemma-26B-A4B-it",
        execution="upstream generate; batch one; native request backend",
        transformers=TRANSFORMERS_VERSION, generation_source_sha256=NATIVE_GENERATION_SHA256,
        generation_config=config, max_active_supported=1,
        sampling_stop="delegated unchanged to pinned upstream; GPU qualification pending",
        sglang_native_dense=False, bs64_qualified=False,
    )


@contextmanager
def request_rng(torch, device, seed):
    """Isolate CPU and selected-device RNG; never concurrently execute generate."""
    with torch.random.fork_rng(devices=[device.index]):
        torch.random.default_generator.manual_seed(seed)
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
        yield


def generate_native(model, request, *, torch, special_ids, observer):
    """The only model call is the original complete-request native generate."""
    # fork_rng swaps process-global state. Multiple backend objects must not
    # interleave their native sampler RNG transactions, even on different GPUs.
    if not _GENERATE_LOCK.acquire(blocking=False):
        raise RuntimeError("another native request is executing in this process")
    try:
        return _generate_native(model, request, torch=torch, special_ids=special_ids,
                                observer=observer)
    finally:
        _GENERATE_LOCK.release()


def _generate_native(model, request, *, torch, special_ids, observer):
    from bdlm_serving.runtime.diffusiongemma import account

    before = validate_generation_config(model.generation_config)
    prompt = torch.tensor([request.input_ids], dtype=torch.long, device=model.device)
    with torch.inference_mode(), request_rng(torch, model.device, request.seed):
        with observer(model) as events:
            # No do_sample/argmax/temperature override, custom stopping criterion,
            # sampler patch, sparse request or cross-request cache is supplied.
            output = model.generate(input_ids=prompt, max_new_tokens=request.max_new_tokens)
        if not torch.equal(output.sequences[:, :len(request.input_ids)], prompt):
            raise RuntimeError("native generation changed the prompt")
        suffix = output.sequences[0, len(request.input_ids):].tolist()
        cfg = model.generation_config
        delivered, bill = account(
            events, suffix, len(request.input_ids), 256, request.max_new_tokens,
            set(cfg.eos_token_id), set(special_ids), cfg.pad_token_id,
            output.tokens_per_forward.item(),
        )
        if before != _config_snapshot(cfg):
            raise RuntimeError("native request mutated the shared generation config")
    return NativeResult(
        rid=request.rid, output_ids=tuple(delivered), committed_tokens=bill["output_tokens"],
        stop="eos" if bill["eos"] else "cap",
        decoder_forwards=bill["decoder_forwards"], decoder_q=bill["decoder_query_rows"],
        generation_encoder_forwards=bill["reencode_forwards"],
        generation_encoder_q=bill["reencode_query_rows"], prefill_q=bill["prefill_rows"],
        decoder_m2t=None,
    )


class NativeHFBackend:
    """One inference lane; every refill starts a fresh native generate/cache."""

    max_active = 1

    def __init__(self, model, *, special_ids):
        self.identity = verify_native_runtime(model)
        self.model = model
        self.special_ids = frozenset(special_ids)
        if any(type(x) is not int or x < 0 for x in self.special_ids):
            raise ValueError("invalid tokenizer special IDs")
        self._owner = get_ident()
        self._live = None
        self._completed = False

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device, special_ids):
        """Explicit execution API. Uses the existing verified checkpoint loader."""
        from bdlm_serving.runtime.diffusiongemma import check_snapshot
        from integrations.sglang.gemma_entry import load_hf_model

        checkpoint = Path(checkpoint).resolve(strict=True)
        check_snapshot(checkpoint)
        model = load_hf_model(checkpoint, device=device, experts_implementation="grouped_mm")
        return cls(model, special_ids=special_ids)

    def _check_owner(self):
        if get_ident() != self._owner:
            raise RuntimeError("native generation must run on its owning serial lane")

    def open(self, request):
        self._check_owner()
        if not isinstance(request, NativeRequest):
            raise TypeError("expected NativeRequest")
        if self._live is not None:
            raise RuntimeError("native request backend does not support concurrent generate")
        self._live, self._completed = request, False
        return request

    def advance(self, active):
        self._check_owner()
        if (len(active) != 1 or active[0] is not self._live
                or self._live is None or self._completed):
            raise ValueError("expected exactly the current, unfinished native request")
        import torch
        from bdlm_serving.runtime.diffusiongemma import observe

        result = generate_native(self.model, self._live, torch=torch,
                                 special_ids=self.special_ids, observer=observe)
        self.synchronize()
        self._completed = True
        return NativeWave(completed=(result,), decoder_q=result.decoder_q,
                          decoder_active_counts=(1,) * result.decoder_forwards,
                          decoder_m2t=None)

    def release(self, handle):
        self._check_owner()
        if handle is not self._live:
            raise ValueError("cannot release another request")
        self._live, self._completed = None, False

    def synchronize(self):
        self._check_owner()
        import torch

        torch.cuda.synchronize(self.model.device)
