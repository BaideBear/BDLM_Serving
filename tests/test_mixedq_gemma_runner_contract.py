"""Independent CPU checks for the packed Gemma runner contract.

These tests do not import SRT or CUDA. They verify the embedding/eval
preconditions enforced by ``GemmaPackedDecoder`` and that encoder residency
tags use the plan's request/position/epoch tuple rather than a wall clock.
"""

from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")

from bdlm_serving.runtime.mixedq_gemma import build_plan, is_canonical_plan, known_architecture, known_config
from bdlm_serving.runtime import mixedq_gemma_packed
from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder
from integrations.sglang.gemma_runner import open_gemma_runner
from tools.mixedq_gemma_packed_fixture import fixture


@pytest.mark.parametrize("rows", (1, 2, 3, 7, 16))
def test_gemma_shared_logit_storage_preserves_full_output_and_lifetime(rows):
    decoder = PackedGemmaDecoder.__new__(PackedGemmaDecoder)
    head = torch.nn.Linear(5, 11, bias=False, dtype=torch.bfloat16).eval()
    decoder.model = SimpleNamespace(lm_head=head)
    decoder.softcap = 30.0
    decoder.logit_storage = "baseline"
    decoder._shared_logit_workspace = None
    hidden = (torch.arange(rows * 5).reshape(rows, 5) / 3).to(torch.bfloat16)
    with torch.inference_mode():
        baseline = decoder._project_logits(hidden)
        expected_second = decoder._project_logits(-hidden)
        decoder.logit_storage = "shared"
        shared = decoder._project_logits(hidden)
        second = decoder._project_logits(-hidden)
        assert torch.equal(shared.view(torch.int32), baseline.view(torch.int32))
        assert torch.equal(second.view(torch.int32), expected_second.view(torch.int32))


def test_scoped_gemma_logit_workspace_reuses_storage_for_variable_q():
    decoder = PackedGemmaDecoder.__new__(PackedGemmaDecoder)
    decoder.model = SimpleNamespace(lm_head=torch.nn.Linear(5, 11, bias=False, dtype=torch.bfloat16).eval())
    decoder.device = torch.device("cpu")
    decoder.softcap = 30.
    decoder.logit_storage = "shared"
    decoder._shared_logit_workspace = None
    hidden = torch.arange(35).reshape(7, 5).to(torch.bfloat16)
    with torch.inference_mode():
        expected = [decoder._project_logits(hidden[:q]) for q in (7, 3, 5)]
        with decoder.shared_logit_workspace(7):
            storage = decoder._shared_logit_workspace.data_ptr()
            for q, reference in zip((7, 3, 5), expected):
                actual = decoder._project_logits(hidden[:q])
                assert actual.data_ptr() == storage
                assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
            with pytest.raises(ValueError, match="physical Q"):
                decoder._project_logits(torch.cat((hidden, hidden)))
        assert decoder._shared_logit_workspace is None


def test_gemma_private_slab_retires_only_its_own_cache_tags():
    decoder = PackedGemmaDecoder.__new__(PackedGemmaDecoder)
    decoder._capacity = 8
    decoder._encoder = [{0: {("old", 0, 1)}, 4: {("other", 0, 2)}}]
    decoder._canvas = {1: ("old", 1, 1), 5: ("other", 1, 2)}
    decoder.release_request("old", 0, 4)
    assert decoder._encoder == [{4: {("other", 0, 2)}}]
    assert decoder._canvas == {5: ("other", 1, 2)}
    with pytest.raises(RuntimeError, match="live encoder owner"):
        decoder.release_request("old", 4, 8)


class _Config:
    def __init__(self, data, model_type="diffusion_gemma"):
        self._data = data
        self.model_type = model_type

    def to_dict(self):
        return {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in self._data.items()
        }


def _native_model(*, tied=True, training=False, model_type="diffusion_gemma"):
    architecture = known_architecture()
    weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    head = weight if tied else torch.nn.Parameter(
        torch.zeros(4, 4, dtype=torch.bfloat16)
    )
    layers = []
    for layer in architecture.layers:
        attention = SimpleNamespace(
            layer_idx=layer.index,
            layer_type=layer.layer_type,
            head_dim=layer.head_dim,
            is_causal=False,
            scaling=layer.attention_scale,
            num_key_value_groups=layer.num_q_heads // layer.num_kv_heads,
        )
        layers.append(SimpleNamespace(self_attn=attention))
    decoder = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=weight),
        layers=tuple(layers),
        training=training,
    )
    return SimpleNamespace(
        model=SimpleNamespace(decoder=decoder),
        lm_head=SimpleNamespace(weight=head),
        config=_Config(known_config(), model_type),
        training=training,
        final_logit_softcapping=30.0,
    )


def _cache(origin, fill):
    architecture = known_architecture()
    layers = []
    for layer in architecture.layers:
        base = layer.decoder_encoder_window_start(origin)
        shape = (1, layer.num_kv_heads, origin - base, layer.head_dim)
        layers.append(SimpleNamespace(
            keys=torch.full(shape, fill, dtype=torch.bfloat16),
            values=torch.full(shape, -fill, dtype=torch.bfloat16),
        ))
    return SimpleNamespace(
        is_compileable=False,
        layers=tuple(layers),
        get_seq_length=lambda: origin,
    )


def test_decoder_requires_eval_diffusion_model_and_tied_lm_head():
    decoder = PackedGemmaDecoder(_native_model())
    assert decoder.dtype == torch.bfloat16
    assert len(decoder.layers) == 30

    with pytest.raises(ValueError, match="eval-mode native DiffusionGemma"):
        PackedGemmaDecoder(_native_model(training=True))
    with pytest.raises(ValueError, match="tied LM head"):
        PackedGemmaDecoder(_native_model(tied=False))
    with pytest.raises(ValueError, match="eval-mode native DiffusionGemma"):
        PackedGemmaDecoder(_native_model(model_type="gemma"))


def test_per_layer_route_passes_exact_physical_reads_and_geometry(monkeypatch):
    from bdlm_serving.runtime import mixedq_gemma_packed as packed
    from tools.mixedq_gemma_packed_fixture import all_tier_fixture

    plan = all_tier_fixture((15, 19, 27, 34, 1100))
    route = packed.GemmaAttentionRoute(sliding="sgl_fa3", full="flashinfer_unified")
    decoder = PackedGemmaDecoder(_native_model(), route=route)
    calls = []

    class Group:
        def __init__(self, qs, reads, device):
            calls.append((qs, reads, device))

        def prepare(self, backend, hq, hkv, dim, dtype, *, scale):
            return backend, hq, hkv, dim, dtype, scale

    monkeypatch.setattr(packed, "GroupedAttention", Group)
    for layer in decoder.layers:
        reads = tuple(g.layer_reads[layer.index].visible_slots for g in plan.groups)
        op = decoder._prepare_attention(plan, layer, reads)
        assert calls[-1] == (plan.group_qlens, reads, decoder.device)
        if layer.layer_type == "sliding_attention":
            assert op == ("sgl_fa3", 16, 8, 256, torch.bfloat16, 1.)
        else:
            assert op == ("flashinfer_unified", 16, 2, 512, torch.bfloat16, 1.)
    with pytest.raises(ValueError, match="full-layer"):
        packed.GemmaAttentionRoute(full="sgl_fa3")
    with pytest.raises(ValueError, match="unknown"):
        packed.GemmaAttentionRoute(sliding="auto")


def test_runner_entry_refuses_dirty_process_or_non_single_gpu(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="fresh process"):
        with open_gemma_runner("unused"):
            pass

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="exactly one visible CUDA"):
        with open_gemma_runner("unused"):
            pass


def test_validate_inputs_rechecks_embedding_tie_and_eval_state():
    model = _native_model()
    decoder = PackedGemmaDecoder(model)
    plan = fixture((15, 19))[0]
    input_ids = torch.zeros(plan.flat_size, dtype=torch.long)

    decoder._validate_inputs(plan, input_ids, None, None)

    model.lm_head.weight = torch.nn.Parameter(
        torch.zeros(4, 4, dtype=torch.bfloat16)
    )
    with pytest.raises(ValueError, match="tied"):
        decoder._validate_inputs(plan, input_ids, None, None)

    model.lm_head.weight = model.model.decoder.embed_tokens.weight
    model.training = True
    with pytest.raises(ValueError, match="eval mode"):
        decoder._validate_inputs(plan, input_ids, None, None)


def test_encoder_residency_tags_use_plan_epoch_not_wall_clock():
    decoder = PackedGemmaDecoder(_native_model())
    plan = fixture((15, 19))[0]
    required = decoder._encoder_reads(plan)
    epochs = {
        request.request_id: request.kv_epoch
        for request in plan.receipt.requests
    }

    assert len(required) == len(decoder.layers)
    for group in plan.groups:
        for layer_read in group.layer_reads:
            for position, slot in zip(
                layer_read.encoder_positions, layer_read.encoder_slots
            ):
                tags = required[layer_read.layer_index][slot]
                assert (group.request_id, position, epochs[group.request_id]) in tags


def test_encoder_requirements_share_exact_layouts_without_sharing_live_banks():
    decoder = PackedGemmaDecoder(_native_model())
    plan = fixture((15, 1040))[0]
    control = decoder._encoder_reads(plan)
    decoder.share_encoder_requirements = True
    shared = decoder._encoder_reads(plan)
    sliding = decoder.architecture.sliding_layer_indices
    full = decoder.architecture.full_layer_indices
    assert shared == control
    assert all(shared[i] is shared[sliding[0]] for i in sliding)
    assert all(shared[i] is shared[full[0]] for i in full)
    assert shared[sliding[0]] is not shared[full[0]]
    assert decoder._encoder[sliding[0]] is not decoder._encoder[sliding[1]]
    assert type(next(iter(shared[sliding[0]].values()))) is frozenset


def test_canonical_plan_fast_path_requires_original_builder_identity(monkeypatch):
    decoder = PackedGemmaDecoder(_native_model(), reuse_canonical_plan=True)
    original = build_plan(fixture((15, 19))[0].receipt)
    copied = copy(original)
    replaced = replace(original)
    forged = replace(original, flat_positions=(original.flat_positions[0]+1, *original.flat_positions[1:]))
    explicit_arch = build_plan(original.receipt, original.architecture)
    rebuilds = []

    def rebuild(*args, **kwargs):
        rebuilds.append(args[0])
        return build_plan(*args, **kwargs)

    monkeypatch.setattr(mixedq_gemma_packed, "build_plan", rebuild)
    assert is_canonical_plan(original)
    bound = decoder._check_plan(original)
    assert not rebuilds
    for plan in (copied, replaced, explicit_arch):
        assert not is_canonical_plan(plan)
        assert decoder._check_plan(plan) == bound
    assert len(rebuilds) == 3
    with pytest.raises(ValueError, match="canonical receipt"):
        decoder._check_plan(forged)


def test_encoder_reuse_is_keyed_by_request_position_epoch_and_requires_refresh():
    decoder = PackedGemmaDecoder(_native_model())
    plan = fixture((15, 19))[0]
    needed = decoder._check_plan(plan)
    required = decoder._encoder_reads(plan)
    origins = {
        request.request_id: request.prefix_end
        for request in plan.receipt.requests
    }
    first = {request_id: _cache(origin, 1) for request_id, origin in origins.items()}
    second = {request_id: _cache(origin, 7) for request_id, origin in origins.items()}

    decoder._load_encoder(plan, first, required, needed, refresh=False)
    slots = sorted(required[0])
    before = decoder._slabs[0][0][slots].clone()

    # Same (request, position, epoch) tags are treated as resident even when
    # the caller supplied a different cache object.  This is the explicit
    # epoch contract: callers must change the plan epoch or request refresh.
    decoder._load_encoder(plan, second, required, needed, refresh=False)
    assert torch.equal(decoder._slabs[0][0][slots], before)

    decoder._load_encoder(plan, second, required, needed, refresh=True)
    assert not torch.equal(decoder._slabs[0][0][slots], before)
def test_optimus_coverage_checks_base_alignment_and_holes_separately():
    from types import SimpleNamespace
    from integrations.sglang.gemma_runner_probe import _optimus_coverage

    def group(slots):
        read = SimpleNamespace(layer_type="full_attention", visible_slots=slots)
        return SimpleNamespace(request_id="test", kind="head", query_positions=(4,), layer_reads=[read])

    unaligned, fragmented = _optimus_coverage(SimpleNamespace(groups=[
        group(tuple(range(5, 42))), group(tuple(range(32, 52)) + tuple(range(53, 71))),
    ]))
    assert not unaligned["current"]["legal"]
    assert unaligned["aligned_base_counterfactual"]["legal"]
    assert not fragmented["current"]["legal"]
    assert not fragmented["aligned_base_counterfactual"]["legal"]
