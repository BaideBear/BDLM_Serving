"""CPU coverage of the pinned runner payload and the external entry dispatch."""
from dataclasses import dataclass
from enum import Enum, auto
import sys
from types import ModuleType, SimpleNamespace

import pytest


torch = pytest.importorskip("torch")

from integrations.sglang import gemma_entry as entry
from integrations.sglang.gemma_runner import GemmaForwardPayload, make_forward_batch, packed_payload
from tools.mixedq_gemma_packed_fixture import fixture, five_tier_fixture


def test_runner_is_not_a_second_external_registry_entry():
    from integrations.sglang import gemma_runner
    assert not hasattr(gemma_runner, "EntryClass")


class _Mode(Enum):
    DLLM_EXTEND = auto()
    EXTEND = auto()


@dataclass
class _Batch:
    forward_mode: _Mode
    batch_size: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_sum: int
    out_cache_loc: torch.Tensor
    extend_num_tokens: int
    model_specific_states: dict
    input_embeds: object = None
    global_num_tokens_cpu: object = None
    global_num_tokens_gpu: object = None
    spec_info: object = None
    return_logprob: bool = False
    req_to_token_pool: object = None
    token_to_kv_pool: object = None
    attn_backend: object = None
    bdlm_mixedq: object = None


@pytest.fixture
def srt_types(monkeypatch):
    try:
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    except ImportError:
        ForwardBatch, ForwardMode = _Batch, _Mode
        name = "sglang.srt.model_executor.forward_batch_info"
        module = ModuleType(name)
        module.ForwardBatch, module.ForwardMode = ForwardBatch, ForwardMode
        monkeypatch.setitem(sys.modules, name, module)
    return ForwardBatch, ForwardMode


@pytest.fixture
def wave(srt_types):
    plan, _ = fixture((15, 19))
    inputs = torch.arange(plan.flat_size, dtype=torch.long)
    payload = GemmaForwardPayload(plan, {"a": object(), "b": object()})
    return make_forward_batch(payload, inputs), payload


def test_payload_retains_plan_and_packed_positions(wave, srt_types):
    batch, payload = wave
    cls, mode = srt_types
    assert isinstance(batch, cls) and batch.forward_mode == mode.DLLM_EXTEND
    assert batch.batch_size == 2 and batch.extend_num_tokens == 96
    assert tuple(batch.positions.tolist()) == payload.plan.flat_positions
    assert not batch.req_pool_indices.numel() and not batch.out_cache_loc.numel()
    assert packed_payload(batch, batch.input_ids, batch.positions) is payload
    assert payload.plan.flat_request_ids[:64] == ("b",) * 64


def test_one_request_can_have_two_groups(srt_types):
    plan = five_tier_fixture(23)
    batch = make_forward_batch(GemmaForwardPayload(plan), torch.zeros(512, dtype=torch.long))
    assert batch.batch_size == 2 and batch.extend_num_tokens == 512
    assert packed_payload(batch, batch.input_ids, batch.positions).plan.request_count == 1


@pytest.mark.parametrize("key,value", [
    ("model_specific_states", None),
    ("model_specific_states", {"bdlm_gemma_packed": object()}),
    ("batch_size", 3),
    ("extend_num_tokens", 97),
    ("global_num_tokens_cpu", [96]),
    ("req_to_token_pool", object()),
    ("attn_backend", object()),
    ("bdlm_mixedq", object()),
    ("req_pool_indices", None),
    ("out_cache_loc", torch.ones(96, dtype=torch.long)),
])
def test_invalid_native_or_untagged_batches_are_rejected(wave, key, value):
    batch, _ = wave
    setattr(batch, key, value)
    with pytest.raises(ValueError, match="Gemma"):
        packed_payload(batch, batch.input_ids, batch.positions)


def test_reject_wrong_mode_and_positions(wave, srt_types):
    batch, _ = wave
    mode = srt_types[1]
    batch.forward_mode = mode.EXTEND
    with pytest.raises(ValueError, match="DLLM_EXTEND"):
        packed_payload(batch, batch.input_ids, batch.positions)
    batch.forward_mode = mode.DLLM_EXTEND
    batch.positions = batch.positions.flip(0)
    with pytest.raises(ValueError, match="positions"):
        packed_payload(batch, batch.input_ids, batch.positions)


def test_cache_map_is_snapshotted_and_names_are_checked(wave):
    _, payload = wave
    source = {"a": object()}
    snap = GemmaForwardPayload(payload.plan, source)
    source.clear()
    assert tuple(snap.encoder_caches) == ("a",)
    with pytest.raises(ValueError, match="unknown request"):
        GemmaForwardPayload(payload.plan, {"other": object()})
    with pytest.raises(ValueError, match="int64"):
        make_forward_batch(snap, torch.zeros(payload.plan.flat_size))


def test_entry_dispatches_once_and_returns_full_logits(wave, monkeypatch):
    batch, payload = wave

    class Native(torch.nn.Module):
        pass

    monkeypatch.setattr(entry, "resolve_hf_class", lambda: Native)
    model = entry.EntryClass(hf_model=Native())
    with pytest.raises(RuntimeError, match="open_gemma_runner"):
        model.forward(batch.input_ids, batch.positions, batch)

    name = "sglang.srt.layers.logits_processor"
    module = ModuleType(name)
    module.LogitsProcessorOutput = SimpleNamespace
    monkeypatch.setitem(sys.modules, name, module)
    calls = []
    logits = torch.ones((payload.plan.flat_size, 7))

    def project(plan, ids, caches, *, conditioning, conditioning_mask):
        calls.append((plan, ids, caches, conditioning, conditioning_mask))
        return logits

    model._packed_decoder = SimpleNamespace(project=project)
    conditioning, mask = logits.clone(), torch.ones(payload.plan.flat_size, dtype=torch.bool)
    batch = make_forward_batch(
        GemmaForwardPayload(payload.plan, payload.encoder_caches, conditioning, mask), batch.input_ids,
    )
    output = model.forward(batch.input_ids, batch.positions, batch)
    assert output.full_logits is logits and output.next_token_logits is None
    assert len(calls) == 1
    plan, ids, caches, signal, valid = calls[0]
    assert plan is payload.plan and ids is batch.input_ids and caches == payload.encoder_caches
    assert signal is conditioning and valid is mask


@pytest.mark.parametrize("policy", ("baseline", "shared"))
def test_explicit_load_weights_uses_native_checkpoint_and_propagates_errors(monkeypatch, policy):
    from bdlm_serving.runtime import mixedq_gemma_packed

    native = object()
    model = SimpleNamespace(hf_model=native)
    calls = []

    def load(checkpoint, **kwargs):
        calls.append((checkpoint, kwargs))
        if checkpoint == "bad":
            raise OSError("missing safetensors")
        return model

    def create(weights, **kwargs):
        return weights, kwargs

    monkeypatch.setattr(entry.EntryClass, "from_checkpoint", load)
    monkeypatch.setattr(mixedq_gemma_packed, "PackedGemmaDecoder", create)
    option = {} if policy == "baseline" else {"logit_storage": policy, "reuse_canonical_plan": True,
                                             "share_encoder_requirements": True}
    loaded = entry.EntryClass.load_weights("good", device="cuda:0", encoder_capacity=31, canvas_capacity=61, **option)
    assert loaded is model
    assert model._packed_decoder == (native, {"encoder_capacity": 31, "canvas_capacity": 61,
                                               "logit_storage": policy, "reuse_canonical_plan": policy == "shared",
                                               "share_encoder_requirements": policy == "shared"})
    with pytest.raises(OSError, match="missing safetensors"):
        entry.EntryClass.load_weights("bad", device="cuda:0")
    assert calls == [(name, {"device": "cuda:0", "experts_implementation": "grouped_mm"})
                     for name in ("good", "bad")]
